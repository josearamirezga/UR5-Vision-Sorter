"""Build an editable, guarded URP from the supplied program; never edits the reference.
URP XML is proprietary. Structural validation is local; PolyScope load/save is required.
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import gzip
import json
import re
import sys
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from vision_sorter.config import save_json

def expression(text):
    node=ET.Element("expression")
    for character in text:
        ET.SubElement(node,"ExpressionChar",character=character)
    return node

def script_line(text):
    node=ET.Element("Script",type="Line")
    node.append(expression(text))
    return node

def comment(text):
    return ET.Element("Comment",comment=text)

def resolve(root,origin,path):
    parents={child:parent for parent in root.iter() for child in parent}
    current=origin
    for part in path.split("/"):
        if part in ("","."):continue
        if part=="..":
            current=parents[current]
            continue
        match=re.fullmatch(r"([^\[]+)(?:\[(\d+)\])?",part)
        if not match:raise ValueError(f"Unsupported reference: {path}")
        matches=[c for c in current if c.tag==match[1]]
        current=matches[int(match[2] or 1)-1]
    return current

def expand_references(root):
    original=deepcopy(root)
    def materialize(node,seen=None):
        seen=set() if seen is None else seen
        if id(node) in seen:raise ValueError("Cyclic XML reference")
        if "reference" in node.attrib:
            resolved=resolve(original,node,node.attrib["reference"])
            if list(resolved):
                # Preserve the shared pattern/sequence identity INSIDE each copied Pallet.
                if node.tag not in ("Pattern","AnchoredSequence","Waypoint"):
                    raise ValueError(f"Unexpected non-leaf reference: {node.tag}")
                return deepcopy(node)
            replacement=materialize(resolved,seen|{id(node)})
            replacement.attrib.update({k:v for k,v in node.attrib.items() if k!="reference"})
            return replacement
        clone=ET.Element(node.tag,node.attrib)
        clone.text,clone.tail=node.text,node.tail
        for child in node:clone.append(materialize(child,seen))
        return clone
    return materialize(original)

def rename_waypoints(node,prefix):
    # Keep deliberate within-branch linked waypoints linked, but isolate branches from each other.
    for e in node.iter():
        if e.tag in ("Waypoint","anchorWaypoint") and "name" in e.attrib:
            e.set("name",prefix+e.get("name"))

def descendants_with_name(node,tag):
    return [e for e in node.iter(tag)]

def build():
    source=ROOT/"reference"/"original.urp"
    raw=gzip.decompress(source.read_bytes())
    original=ET.fromstring(raw)
    root=expand_references(original)
    children=root.find("children")
    main=children.find("MainProgram")
    old=list(main.find("children"))
    loop=next(n for n in old if n.tag=="Loop")
    conditional=[n for n in loop.find("children") if n.tag=="If"]
    pick=conditional[0].find("children")
    feed=conditional[1].find("children")
    pick_prefix=[deepcopy(n) for n in pick if n.tag!="If"]
    routes=[deepcopy(n) for n in pick if n.tag=="If"]
    if len(routes)!=2:raise ValueError("Unexpected source route structure")
    # Remove asynchronous conveyor events; only the main sequence writes DO[4].
    for element in list(children):
        if element is not main:children.remove(element)
    for e in list(main):main.remove(e)
    main.set("runOnlyOnce","true")
    main.set("InitVariablesNode","false")
    body=ET.SubElement(main,"children")
    body.append(comment("COMMISSIONING TEMPLATE: all original coordinates/gripping/pallet patterns require reteaching. Motion is blocked until vision_commissioned is True."))
    helper=(ROOT/"robot"/"vision_client.script").read_text(encoding="utf-8")
    helper_node=ET.SubElement(body,"Script",type="File")
    ET.SubElement(helper_node,"cachedContents").text=helper
    ET.SubElement(helper_node,"file").text="vision_client.script"
    body.append(script_line("vision_startup()"))
    body.append(deepcopy(old[1]))
    home=deepcopy(old[2]);rename_waypoints(home,"HOME_REFERENCE_")
    body.append(home)
    newloop=ET.SubElement(body,"Loop",type="Counting",count="1")
    variable=ET.SubElement(newloop,"loopVariable",name="Vision_cycle_iteration",prefersPersistentValue="false")
    ET.SubElement(variable,"initializeExpression")
    cycle=ET.SubElement(newloop,"children")
    cycle.append(comment("One iteration is ONE completed feed/inspect/sort cycle. Increase this Loop count only after commissioning."))
    cycle.append(script_line("vision_before_feed()"))
    feed_copy=deepcopy(feed)
    rename_waypoints(feed_copy,"FEED_REFERENCE_")
    cycle.append(comment("FEED SOURCE: reteach source pallet and conveyor drop; existing DO[0] action is inherited from the reference."))
    for n in list(feed_copy):cycle.append(n)
    cycle.append(script_line("vision_after_feed()"))
    cycle.append(script_line("global vision_class = vision_inspect()"))
    # Two explicit checks: unknown can never fall through to the cube pallet.
    for label,code,route in (("EGG",1,routes[0]),("CUBE",2,routes[1])):
        branch=ET.SubElement(cycle,"If",type="If",checkContinuously="false")
        branch.append(expression(f"vision_class == {code}"))
        branch_body=ET.SubElement(branch,"children")
        branch_body.append(comment(f"{label}: reteach pickup height, gripping, destination pallet and clear positions for this shape."))
        container=ET.Element("children")
        for n in pick_prefix:container.append(deepcopy(n))
        for n in route.find("children"):container.append(deepcopy(n))
        rename_waypoints(container,label+"_REFERENCE_")
        for n in list(container):branch_body.append(n)
    guard=ET.SubElement(cycle,"If",type="If",checkContinuously="false")
    guard.append(expression("vision_class != 1 and vision_class != 2"))
    ET.SubElement(guard,"children").append(script_line('vision_hold("Invalid route; no pallet selected.")'))
    clear=deepcopy(old[2]);rename_waypoints(clear,"CLEAR_REFERENCE_")
    cycle.append(clear)
    cycle.append(script_line("vision_complete_cycle()"))
    body.append(script_line("vision_finish()"))
    root.set("name","VisionShapeSorter")
    root.set("directory",".")
    root.attrib.pop("crcValue",None)  # PolyScope regenerates its own program metadata on save.
    ET.indent(root,space="  ")
    xml=ET.tostring(root,encoding="utf-8",xml_declaration=True)
    robot=ROOT/"robot"
    (robot/"VisionShapeSorter.xml").write_bytes(xml)
    (robot/"VisionShapeSorter.urp").write_bytes(gzip.compress(xml,mtime=0))
    report=validate(root,helper)
    report["source_created_in"]=original.get("createdIn")
    report["source_last_saved_in"]=original.get("lastSavedIn")
    report["controller_load_validation"]="PENDING: load/save in PolyScope 3.15.8 or compatible URSim; XML checks are not compilation."
    report["source_pallet_patterns"]=[dict(e.attrib) for e in root.iter("pattern")]
    save_json(ROOT/"outputs"/"robot_structure_validation.json",report)
    (robot/"PROGRAM_TREE.txt").write_text(
        "VisionShapeSorter (PolyScope 3.15.8 commissioning template)\n"
        "  Socket helper definitions / commissioning settings\n"
        "  vision_startup() [conveyor OFF; blocks motion until commissioned]\n  Reference home\n"
        "  Loop 1 completed-object cycle [editable count]\n"
        "    vision_before_feed() [capacity + clear sensor]\n"
        "    Source pallet -> conveyor feed [reteach]\n"
        "    vision_after_feed()\n    vision_class = vision_inspect()\n"
        "    If egg: egg pickup / gripping / pallet [reteach]\n"
        "    If cube: cube pickup / gripping / pallet [reteach]\n"
        "    If unsupported: HOLD\n    Return clear [reteach]\n"
        "    vision_complete_cycle() [separate monotonic counts]\n"
        "  vision_finish() [belt OFF, close socket, halt]\n",encoding="utf-8")
    print(json.dumps(report,indent=2))

def validate(root,helper):
    if list(root.iter("Event")):raise ValueError("Old automatic conveyor events remain")
    refs=[e for e in root.iter() if "reference" in e.attrib]
    for node in refs:
        resolved=resolve(root,node,node.attrib["reference"])
        expected={"Pattern":"pattern","AnchoredSequence":"actionSequence","Waypoint":"anchorWaypoint"}.get(node.tag)
        if resolved.tag!=expected:
            raise ValueError("Broken pattern/sequence identity reference")
    if len(list(root.iter("pattern")))!=3 or len(list(root.iter("actionSequence")))!=3:
        raise ValueError("Expected exactly one shared pattern and sequence per pallet")
    contributed=list(root.iter("Contributed"))
    if not contributed:raise ValueError("Robotiq program nodes were lost")
    scripts=[]
    for n in root.iter("Script"):
        if n.get("type")=="Line":
            scripts.append("".join(c.get("character","") for c in n.find("expression")))
    order=["vision_before_feed()","vision_after_feed()","global vision_class = vision_inspect()","vision_complete_cycle()"]
    indices=[scripts.index(s) for s in order]
    if indices!=sorted(indices):raise ValueError("Incorrect feed/inspection/completion order")
    expressions=["".join(c.get("character","") for c in e) for e in root.iter("expression")]
    if any("digital_in[1]" in e for e in expressions):raise ValueError("Material classification still present")
    if not all(f"vision_class == {n}" in expressions for n in (1,2)):raise ValueError("Missing explicit shape branch")
    if "global vision_commissioned = False" not in helper:raise ValueError("Commissioning gate missing")
    if 'socket_read_ascii_float(3, "vision_socket", timeout=5.0)' not in helper:raise ValueError("Protocol read mismatch")
    # Balance script blocks without claiming to implement the proprietary UR compiler.
    blocks=[]
    for line in helper.splitlines():
        text=line.strip()
        if text.startswith(("def ","if ","while ","thread ")):blocks.append(text)
        elif text=="end":
            if not blocks:raise ValueError("Unexpected URScript end")
            blocks.pop()
    if blocks:raise ValueError("Unterminated URScript blocks")
    return {"structural_checks_passed":True,"unresolved_xml_references":0,"validated_shared_references":len(refs),
            "robot_gripper_nodes":len(contributed),"old_conveyor_events":0,
            "explicit_shape_branches":[1,2],"default_cycle_count":1,
            "motion_enabled_by_default":False,"pallet_count":len(list(root.iter("Pallet")))}

if __name__=="__main__":
    build()
