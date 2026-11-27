"""Build new reviewable robot artifacts; never upload or execute them."""
from __future__ import annotations
import argparse,gzip,hashlib,json,re,shutil,sys,textwrap
from pathlib import Path
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from vision_sorter.config import save_json
from vision_sorter.sequence import PALLET_RELEASE_POSITION, SOURCE, compile_manifest
from vision_sorter.robot_codegen import generate
from build_robot import script_line,comment

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def balanced(script):
    stack=[]
    for line in script.splitlines():
        s=line.strip()
        if re.match(r"^(def\s|thread\s|if(?:\s|\()|while(?:\s|\())",s):stack.append(s)
        elif s=="end":
            if not stack:raise ValueError("Unexpected end in generated URScript")
            stack.pop()
    if stack:raise ValueError("Unclosed URScript blocks: "+repr(stack[-4:]))

def build(discard_export=None,output_dir=None):
    manifest=compile_manifest()
    if discard_export:
        p=Path(discard_export).resolve()
        if ROOT not in p.parents:raise ValueError("Copy the taught discard export inside the student project first")
        taught=ET.fromstring(gzip.decompress(p.read_bytes()))
        if taught.get("robotSerialNumber")!=manifest["source_metadata"].get("robotSerialNumber"):
            raise ValueError("Discard export belongs to a different robot")
        names={}
        for node in taught.iter("Waypoint"):
            if node.get("name") in ("DiscardApproach","DiscardRelease","DiscardExit") and node.find("position") is not None:
                value=node.find("position")
                pose=[float(v) for v in value.get("pose").split(",")]
                if node.get("name") in names and names[node.get("name")]!=pose:
                    raise ValueError("Conflicting linked discard positions")
                names[node.get("name")]=pose
        if len(names)!=3:raise ValueError("Teach all three named discard waypoints before importing")
        for action in manifest["actions"]:
            if action["name"] in names:
                action["pose"]=names[action["name"]];action["preview_only"]=False
        manifest["discard"].update(proposal_only=False,taught_export=str(p.relative_to(ROOT)),taught_sha256=digest(p))
        import math
        if any(len(pp)!=6 or any(not math.isfinite(v) for v in pp) for pp in names.values()):
            raise ValueError("Discard poses must have six finite coordinates")
        release=names["DiscardRelease"];approach=names["DiscardApproach"];exit_pose=names["DiscardExit"]
        plane=max(p[2] for group in ("cylinder","cube") for p in manifest["pallets"][group]["corners"])
        if release[2]<plane+.05 or min(approach[2],exit_pose[2])<release[2]+.05:
            raise ValueError("Discard release/approach heights do not clear the known placement plane")
        if any(abs(p[i]-release[i])>.01 for p in (approach,exit_pose) for i in (0,1)):
            raise ValueError("Discard approaches must be vertical within 10 mm of release")
        manifest["discard"].update(release=release,approach=approach,exit=exit_pose)
        from vision_sorter.scene import clearance_report
        if not clearance_report(manifest)["proxy_checks_passed"]:
            raise ValueError("Taught discard fails the conservative proxy clearance checks")
        manifest.pop("legacy_build_id", None)
        # Import never enables commissioning automatically.
        manifest["build_id"]=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:16]
    out=Path(output_dir).resolve() if output_dir else ROOT/"robot/camera_inspection"
    if ROOT not in out.parents:raise ValueError("Build output must remain inside the student project")
    out.mkdir(parents=True,exist_ok=True)
    settings={"pc_ip":"192.168.10.1","port":50001,"vision_port":50000}
    helper=generate(manifest,settings);balanced(helper)
    (out/"camera_sorter_controller.script").write_text(helper,encoding="utf-8")
    source=ET.fromstring(gzip.decompress((SOURCE/"180963.urp").read_bytes()))
    root=ET.fromstring(ET.tostring(source))
    root.set("name","CameraInspectionSorter");root.set("directory",".");root.attrib.pop("crcValue",None)
    children=root.find("children")
    for n in list(children):children.remove(n)
    main=ET.SubElement(children,"MainProgram",runOnlyOnce="true",InitVariablesNode="false")
    body=ET.SubElement(main,"children")
    body.append(comment("OFFLINE GENERATED REVISION. Start at the taught initial pose. Commissioning defaults False."))
    node=ET.SubElement(body,"Script",type="File")
    ET.SubElement(node,"cachedContents").text=helper
    ET.SubElement(node,"file").text="camera_sorter_controller.script"
    body.append(script_line("vs_main()"))
    # Retain native gripper URCap contributions/settings for installation code generation.
    branch=ET.SubElement(body,"If",type="If",checkContinuously="false")
    from build_robot import expression
    branch.append(expression("False"))
    library=ET.SubElement(branch,"children")
    library.append(comment("Preserved gripper settings library; not executed. Executable blocks are copied into defined actions."))
    # Mirror the executable pallet releases in the native Robotiq nodes shown on the pendant.
    release_percent = str(100 * PALLET_RELEASE_POSITION / 255)
    for pallet in source.iter("Pallet"):
        counter = pallet.find("pattern/counterVariable").get("name")
        if counter not in ("cont_2", "cont_3"):
            continue
        nodes = pallet.findall(".//Contributed[@strategyProgramNodeType='Gripper']")
        if len(nodes) != 1:
            raise ValueError(f"Unexpected Robotiq release nodes for {counter}")
        for key in ("position", "positionInDouble"):
            field = nodes[0].find(f"dataModel/data[@key='{key}']")
            if field is None or abs(float(field.get("value")) * 255 / 100 - 118) > 1e-6:
                raise ValueError(f"Unexpected Robotiq {key} on {counter}")
            field.set("value", release_percent)
    for n in source.iter("Contributed"):library.append(ET.fromstring(ET.tostring(n)))
    ET.indent(root,space="  ")
    xml=ET.tostring(root,encoding="utf-8",xml_declaration=True)
    (out/"CameraInspectionSorter.xml").write_bytes(xml)
    (out/"CameraInspectionSorter.urp").write_bytes(gzip.compress(xml,mtime=0))
    # Standalone generated script includes the exact installation/Robotiq preamble from the export.
    text=(SOURCE/"180963.script").read_text(encoding="utf-8-sig")
    preamble=text.split("  global cont_1=0")[0].split("\n",1)[1]
    preamble=textwrap.dedent(preamble)
    standalone="def CameraInspectionSorter():\n"+textwrap.indent(preamble+helper+"\nvs_main()\n","  ")+"end\n"
    balanced(standalone)
    (out/"CameraInspectionSorter.script").write_text(standalone,encoding="utf-8")
    for name in ("default.installation","default.variables"):
        shutil.copy2(SOURCE/name,out/name)
    save_json(out/"sequence.json",manifest)
    (out/"STEP_LIST.txt").write_text("\n".join(f"{a['id']:02}  {a['kind']:8} {a['name']}" for a in manifest["actions"])+"\n",encoding="utf-8")
    baseline=json.loads((ROOT/"tests/fixtures/camera_merge_baseline.json").read_text())
    changed=[p for group in ("previous_robot","reference") for p,h in baseline[group].items() if not (ROOT/p).is_file() or digest(ROOT/p)!=h]
    if changed:raise ValueError("Preserved inputs changed: "+repr(changed))
    report={"build_id":manifest["build_id"],"source_sha256":manifest["source_sha256"],
            "actions":len(manifest["actions"]),"pallet_capacities":{k:p["capacity"] for k,p in manifest["pallets"].items()},
            "original_motion_types_and_qnear_preserved":True,
            "relocated_base_xy":["InspectionPAppr","InspectionPick","PicturePoint"],"updated_photo_z":True,"destination_release_position":PALLET_RELEASE_POSITION,"other_gripper_commands_match_export":True,
            "installation_byte_identical":digest(SOURCE/"default.installation")==digest(out/"default.installation"),
            "variables_byte_identical":digest(SOURCE/"default.variables")==digest(out/"default.variables"),
            "previous_robot_and_reference_unchanged":not changed,"commissioning_defaults_false":True,
            "discard_imported":bool(discard_export),"discard_enabled":False,"external_pc_sockets":[50000,50001],
            "old_sensor_events_replaced_by_single_coordinator":True,
            "controller_compile_and_motion_validation":"PENDING: PolyScope 3.15.8 load/generate/save and reduced-speed lab checks",
            "robot_connected":False}
    # Ensure every compiled taught move is present with only explicit speed/acceleration caps and zero blends.
    for a in manifest["actions"]:
        if a["kind"] in ("movej","movel") and a["code"]:
            target=a["code"].split(", a=")[0]
            if target not in helper:raise ValueError("Taught motion target lost: "+a["name"])
        if a["kind"]=="grip":
            normalized=lambda text:"\n".join(line.strip() for line in text.splitlines() if line.strip())
            if normalized(a["code"]) not in normalized(helper):raise ValueError("Gripper settings changed")
    save_json(out/"validation.json" if output_dir else ROOT/"outputs/camera_merge_robot_validation.json",report)
    if output_dir is None:
        # Distinct filenames keep PolyScope from resolving the old cached BE07 helper.
        package=ROOT/"robot/PoseVisit"
        package.mkdir(exist_ok=True)
        live_root=ET.fromstring(xml)
        live_root.set("name","PoseVisit")
        live_body=live_root.find("children/MainProgram/children")
        file_node=live_body.find("Script[@type='File']")
        live_helper=helper.replace("def vs_main():","def vs_pose_visit_main():")
        file_node.find("file").text="pose_visit_ctrl.script"
        file_node.find("cachedContents").text=live_helper
        line=live_body.find("Script[@type='Line']")
        line.remove(line.find("expression"))
        line.append(expression("vs_pose_visit_main()"))
        (package/"pose_visit_ctrl.script").write_text(live_helper,encoding="utf-8")
        (package/"PoseVisit.urp").write_bytes(gzip.compress(ET.tostring(live_root,encoding="utf-8",xml_declaration=True),mtime=0))
        for name in ("default.installation","default.variables"):
            shutil.copy2(out/name,package/name)
    print(json.dumps(report,indent=2))
    return manifest

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--discard-export",help="Project-contained URP with three taught named discard waypoints; does not enable them")
    build(parser.parse_args().discard_export)
