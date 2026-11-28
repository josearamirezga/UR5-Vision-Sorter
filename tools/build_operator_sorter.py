"""Build the operator release from the verified CB3 pallet program and its taught blocks."""
import ast
import gzip
import hashlib
import inspect
import json
import re
import shutil
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vision_sorter.operator_flow import Flow, FIELDS, HOME, DROP, Op
from vision_sorter.operator_routes import catalog, routes
from vision_sorter.sequence import load_manifest
from build_camera_sorter import balanced

BASE = ROOT / "robot/PalletSort_45mm"
OUT = ROOT / "robot/PalletSort_Operator"
PINS = {"pallet_45mm.script":"925fd0624dbfce20cdded7ab481a78dfe5325fd19896e6fc0ed73cc91ae21161",
        "PalletSort_45mm.urp":"2277633cfa7a7bda2e4820c463aa0d40fefb490661c475184ec054f9141ef965",
        "default.installation":"a7d22cc9c99887caf0df27097c6371c209f15a4c9738625f0d2a12e0bd32da97",
        "default.variables":"d3bfccdce2537b63f5143709a516052fc41546b19cf001ee341f76c2de867da9"}
# Names shared with the original taught actions and physical I/O.
ALIASES = dict(shape="class", belt="belt_state", sensor="sensor_state",
               commissioned="motion_commissioned", automatic="auto_commissioned")


def expression(node):
    if isinstance(node, ast.Constant):
        return str(node.value)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id=="self":
        return "vs_" + ALIASES.get(node.attr,node.attr)
    if isinstance(node, ast.Call):
        return expression(node.func)+"("+", ".join(map(expression,node.args))+")"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op,ast.Not):
        return "(not "+expression(node.operand)+")"
    ops={ast.Add:"+",ast.Sub:"-",ast.Mod:"%",ast.And:"and",ast.Or:"or",
         ast.Eq:"==",ast.NotEq:"!=",ast.Lt:"<",ast.Gt:">",ast.GtE:">=",ast.LtE:"<="}
    if isinstance(node,ast.BinOp):
        args,op=[node.left,node.right],node.op
    elif isinstance(node,ast.Compare) and len(node.ops)==1:
        args,op=[node.left,*node.comparators],node.ops[0]
    elif isinstance(node,ast.BoolOp):
        args,op=node.values,node.op
    else:
        raise ValueError(ast.dump(node))
    return "(" + (" "+ops[type(op)]+" ").join(map(expression,args)) + ")"


def statements(body, indent):
    out=[]
    for node in body:
        if isinstance(node,ast.If):
            out.append(indent+"if "+expression(node.test)+":")
            out.extend(statements(node.body,indent+"  "))
            if node.orelse:
                out.append(indent+"else:")
                out.extend(statements(node.orelse,indent+"  "))
            out.append(indent+"end")
        elif isinstance(node,ast.Assign):
            target,=node.targets
            scope="global " if isinstance(target,ast.Attribute) else "local "
            out.append(indent+scope+expression(target)+" = "+expression(node.value))
        elif isinstance(node,ast.Return) and node.value is None:
            out.append(indent+"return 0")
        elif isinstance(node,ast.Expr) and isinstance(node.value,ast.Call):
            out.append(indent+expression(node.value))
        else:
            raise ValueError(ast.dump(node))
    return out


def supervisor():
    lines=[]
    for node in ast.parse(inspect.getsource(Flow)).body[0].body:
        if isinstance(node,ast.FunctionDef):
            args=", ".join(x.arg for x in node.args.args[1:])
            lines.extend([f"def vs_{node.name}({args}):",*statements(node.body,"  "),"  return 0","end"])
    return "\n".join(lines)


def block(script,name):
    pattern=rf"^(?:def|thread) {name}\([^\n]*\):.*?^end$"
    return re.search(pattern,script,re.M|re.S)[0]


def build():
    for name,pin in PINS.items():
        if hashlib.sha256((BASE/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Unexpected baseline file: "+name)
    m=load_manifest()
    if m["build_id"]!="477e364c606a38a7":
        raise ValueError("Unexpected taught manifest")
    src=(BASE/"pallet_45mm.script").read_text()
    src=re.sub(r"\n\s*\n", "\n", src)
    parts=[src.split("def vs_visit_group")[0]]
    for key,value in FIELDS.items():
        var="vs_"+ALIASES.get(key,key)
        if not re.search(r"^global "+var+" = ",parts[0],re.M):
            parts.append(f"global {var} = {value}")
    parts.extend(["global vs_present_for = 0.0","global vs_manual_slot = -1"])
    parts.extend(block(src,"vs_"+s) for s in ("lv","la","jv","ja","kind"))
    for group,counter in [("source","vs_fed"),("cylinder","vs_cyl"),("cube","vs_cube")]:
        fn=block(src,"vs_prepare_"+group)
        assignment=re.search(r"  global (cont_\d) = "+counter,fn)[0]
        fn=fn.replace(assignment,assignment+"\n  if vs_manual_slot >= 0:\n    "+
                      assignment.strip().split(" = ")[0]+" = vs_manual_slot\n  end")
        parts.append(fn)
    action=block(src,"vs_run_action")
    inspect_block=block(src,"vs_inspect")
    inspect_block=inspect_block[:inspect_block.index("  if status == 0")] + """  if status == 0 and (shape == 1 or shape == 2):
    global vs_class = shape
  elif shape == 0 and (status == 1 or status == 2 or status == 4 or status == 9 or status == 10):
    global vs_pending_retry = status
  elif shape == 0 and status >= 1 and status <= 9 and floor(status) == status:
    global vs_error = 100 + status
  else:
    global vs_error = 123
  end
  return 0
end"""
    parts.extend([inspect_block,action])
    io=block(src,"vs_io_loop").replace("local present_for =","global vs_present_for =").replace("      present_for =", "      global vs_present_for =").replace("= present_for +","= vs_present_for +").replace("or present_for <","or vs_present_for <")
    io=io.replace("vs_visit == 0 and vs_age < 2.0 and vs_state < 4","vs_phase == 1 and vs_age < 2.0 and vs_step != 28")
    parts.append(io)
    parts.append(block(src,"vs_at_visit_origin"))
    parts.append("def vs_sensor_ready():\n  return vs_present_for >= vs_stop_delay\nend")
    telemetry=block(src,"vs_telemetry")
    telemetry=re.sub(r"local values = \[.*?\]", "local values = [vs_seq,vs_phase,vs_step,vs_last,vs_load,vs_fed,vs_cyl,vs_cube,vs_class,vs_request,vs_reason,vs_sensor_state,vs_belt_state,vs_cursor,vs_pending_retry,vs_active]",telemetry)
    parts.append(telemetry)
    abort=block(src,"vs_abort")
    abort=abort.replace("vs_state = 4","vs_phase = 8").replace("vs_state = 5","vs_phase = 9")
    parts.append(abort)
    table=routes(m)
    # All lookup lists have the same CB3 length and include a zero terminator.
    width=max(map(len,table.values()))+1
    look=["def vs_route_leg(path, leg):",f"  if leg < 0 or leg >= {width}:","    return -1","  end"]
    grouped={}
    for path,legs in table.items():
        grouped.setdefault(legs,[]).append(path)
    for i,(legs,keys) in enumerate(grouped.items()):
        look.append(("  if " if i==0 else "  elif ")+" or ".join(f"path == {k}" for k in keys)+":")
        row=list(legs)+[0]*(width-len(legs))
        look.extend([f"    local row = {row}", "    return row[leg]"])
    parts.append("\n".join([*look,"  end","  return -1","end"]))
    poses=catalog(m)
    low=" or ".join(f"target == {i}" for i,p in enumerate(poses,1) if p.low)
    parts.append(f"""def vs_valid_target(arg):
  local target = arg % 1000
  if target < 1 or target > {len(poses)}:
    return False
  end
  if {low}:
    return arg == target + 1000
  end
  return arg == target
end""")
    home="["+",".join(f"{v:.15g}" for v in m["home"]["joints"])+"]"
    # Fail closed if telemetry or a future taught action contradicts the load at this boundary.
    held_part = (7,8,9,10,17,18,19,20,35,36,37,38,43,44)
    held_camera = (25,26,27,28,29,30)
    parts.append("def vs_expected_load(n):\n  if "+" or ".join(f"n == {n}" for n in held_part)
                 +":\n    return 1\n  elif "+" or ".join(f"n == {n}" for n in held_camera)
                 +":\n    return 2\n  end\n  return 0\nend")
    parts.append((ROOT/"tools/operator_worker.script").read_text().replace("HOME_JOINTS",home))
    parts.append(supervisor())
    main=block(src,"vs_main").replace("HELLO 1 477e364c606a38a7","HELLO 2 BUILD_PLACEHOLDER")
    main=main.replace("frame[2] > 11",f"frame[2] > {int(max(Op))}").replace("vs_state < 4","vs_phase != 8 and vs_phase != 9")
    main=main.replace("  local io = run", "  global vs_origin_q = get_actual_joint_positions()\n  local io = run")
    main=main.replace("        vs_command(frame[2], frame[3])", """        local op = frame[2]
        local stationary = vs_phase == 0 or vs_phase == 3 or vs_phase == 4 or vs_phase == 7
        if stationary and op != 0 and op != 7 and not vs_at_visit_origin(vs_origin_q):
          vs_abort(18)
        elif op == 4 and stationary and vs_expected_load(vs_last) != vs_load:
          vs_abort(16)
        else:
          vs_command(op, frame[3])
        end""")
    start=main.index("    if vs_busy and vs_done:")
    main=main[:start]+"""    if vs_busy and vs_done:
      join vs_worker_handle
      global vs_busy = False
      if vs_error != 0:
        vs_abort(vs_error)
      else:
        global vs_origin_q = get_actual_joint_positions()
        vs_finished_leg(vs_active)
      end
    end
    vs_dispatch()
"""+main[main.index("    if not vs_telemetry()",start):]
    parts.append(main)
    script="\n\n".join(parts)+"\n"
    build_id=hashlib.sha256(script.encode()).hexdigest()[:16]
    script=script.replace("BUILD_PLACEHOLDER",build_id)
    balanced(script)
    tree=ET.fromstring(gzip.decompress((BASE/"PalletSort_45mm.urp").read_bytes()))
    node=tree.find(".//Script[@type='File']")
    node.find("cachedContents").text=script
    # Keep the existing canonical artifacts; deploy the distinct basenames to
    # PolyScope so an older Script file node cannot resolve the same helper name.
    deploy_name="PalletNav_"+build_id[:8]
    for folder,program,helper in ((OUT,OUT.name,"operator_controller.script"),
                                  (OUT.parent/deploy_name,deploy_name,f"nav_{build_id[:8]}.script")):
        folder.mkdir(parents=True,exist_ok=True)
        tree.set("name",program)
        node.find("file").text=helper
        (folder/helper).write_bytes(script.encode())
        xml=ET.tostring(tree,encoding="utf-8",xml_declaration=True)
        (folder/(program+".urp")).write_bytes(gzip.compress(xml,mtime=0))
        for name in ("default.installation","default.variables"):
            shutil.copyfile(BASE/name,folder/name)
    (OUT/"release.json").write_text(json.dumps(dict(build_id=build_id,base=m["build_id"],poses=len(poses),pendant_package=deploy_name),indent=2)+"\n")
    print(f"Built {deploy_name} {build_id} with {len(poses)} catalog poses")


if __name__=="__main__":
    build()
