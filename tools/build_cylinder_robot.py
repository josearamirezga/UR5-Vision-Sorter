"""Create an OFFLINE label-only cylinder revision from the preserved local template.
This does not merge any newer pendant-taught export and never contacts a robot.
"""
from __future__ import annotations
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from vision_sorter.config import save_json
from build_robot import validate as validate_structure

def digest(data):
    return hashlib.sha256(data).hexdigest()

def relabel(value, reverse=False):
    pairs=(("EGG","CYLINDER"),("Egg","Cylinder"),("egg","cylinder"))
    for old,new in pairs:
        value=value.replace(new,old) if reverse else value.replace(old,new)
    return value

def canonical(node):
    # Whitespace-free representation, preserving every attribute and leaf value.
    return (node.tag,tuple(sorted(node.attrib.items())),(node.text or "").strip(),
            tuple(canonical(child) for child in node))

def restore_labels(node):
    restored=deepcopy(node)
    restored.set("name","VisionShapeSorter")
    for e in restored.iter():
        for key in ("name","comment"):
            if key in e.attrib: e.set(key,relabel(e.get(key),reverse=True))
        if e.tag=="cachedContents" and e.text: e.text=relabel(e.text,reverse=True)
        if e.tag=="file" and e.text=="cylinder_cube_client.script": e.text="vision_client.script"
    return restored

def compare(original, revised, old_helper, new_helper):
    if canonical(original)!=canonical(restore_labels(revised)):
        raise ValueError("Robot revision changed something beyond allowed labels/helper filename")
    if relabel(new_helper,reverse=True)!=old_helper:
        raise ValueError("Socket helper changed beyond cylinder labels")
    # Exact leaf/subtree preservation, including motion data and calibration metadata.
    protected={}
    for tag in ("position","poseInFeatureCoordinates","outputFlangePose","motionParameters","Contributed","pattern"):
        a=[canonical(n) for n in original.iter(tag)]
        b=[canonical(n) for n in revised.iter(tag)]
        # pattern may contain named corner waypoints; normalize only the approved labels.
        if tag=="pattern":
            b=[canonical(n) for n in restore_labels(revised).iter(tag)]
        if a!=b: raise ValueError(f"Protected robot data changed: {tag}")
        protected[tag]={"count":len(a),"sha256":digest(repr(a).encode("utf-8")),"unchanged":True}
    metadata={k:v for k,v in original.attrib.items() if k!="name"}
    if metadata!={k:v for k,v in revised.attrib.items() if k!="name"}:
        raise ValueError("Robot calibration/installation metadata changed")
    return {"only_labels_and_helper_filename_changed":True,
            "protected_data":protected,"robot_metadata":metadata,
            "ik_and_motion_unchanged":True,"pallet_geometry_unchanged":True,
            "gripper_actions_unchanged":True,"commissioning_guards_unchanged":True}

def build():
    robot=ROOT/"robot"
    source=robot/"VisionShapeSorter.urp"
    old_bytes=source.read_bytes()
    old_helper=(robot/"vision_client.script").read_text(encoding="utf-8")
    original=ET.fromstring(gzip.decompress(old_bytes))
    revised=deepcopy(original)
    if original.get("lastSavedIn")!="3.15.8.106339":
        raise ValueError("Expected the preserved 3.15.8 local commissioning template")
    for e in revised.iter():
        for key in ("name","comment"):
            if key in e.attrib:e.set(key,relabel(e.get(key)))
        if e.tag=="cachedContents" and e.text:e.text=relabel(e.text)
        if e.tag=="file" and e.text=="vision_client.script":e.text="cylinder_cube_client.script"
    revised.set("name","CylinderCubeSorter")
    helper=relabel(old_helper)
    if revised.find("./children/MainProgram/children/Script/cachedContents").text!=helper:
        raise ValueError("URP cached helper differs from separately delivered helper")
    report=validate_structure(revised,helper)
    report.update(compare(original,revised,old_helper,helper))
    report.update({"source_local_template_sha256":digest(old_bytes),
                   "source":"robot/VisionShapeSorter.urp",
                   "class_codes":{"0":"unknown","1":"cylinder","2":"cube"},
                   "destination_counters":{"cylinder":"cont_2","cube":"cont_3"},
                   "controller_load_validation":"PENDING: compatible PolyScope/URSim load/save required",
                   "pendant_export_merge":"REQUIRED before deployment if a newer taught program exists",
                   "robot_connected":False})
    xml=ET.tostring(revised,encoding="utf-8",xml_declaration=True)
    (robot/"CylinderCubeSorter.xml").write_bytes(xml)
    (robot/"CylinderCubeSorter.urp").write_bytes(gzip.compress(xml,mtime=0))
    (robot/"cylinder_cube_client.script").write_text(helper,encoding="utf-8")
    tree=(robot/"PROGRAM_TREE.txt").read_text(encoding="utf-8")
    tree=relabel(tree).replace("VisionShapeSorter","CylinderCubeSorter")
    (robot/"CYLINDER_CUBE_PROGRAM_TREE.txt").write_text(tree,encoding="utf-8")
    baseline=json.loads((ROOT/"tests/fixtures/cylinder_revision_baseline.json").read_text(encoding="utf-8"))
    changed=[name for name,expected in baseline["previous_robot"].items()
             if not (ROOT/name).is_file() or digest((ROOT/name).read_bytes())!=expected]
    if changed:raise ValueError(f"Previous robot revision changed: {changed}")
    report["previous_robot_files_unchanged"]=True
    save_json(ROOT/"outputs"/"cylinder_cube_robot_validation.json",report)
    print(json.dumps(report,indent=2))
    return report

if __name__=="__main__":build()
