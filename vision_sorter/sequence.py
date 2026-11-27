"""Immutable taught actions shared by the builder, controller UI and path preview."""
from __future__ import annotations
from copy import deepcopy
import gzip,hashlib,json,re,textwrap
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from .config import ROOT

SOURCE=ROOT/"reference/pendant_export_2026-11-17/robot_export"
ARTIFACT=ROOT/"robot/camera_inspection/sequence.json"
MOVE_IDS=set()
# Installation endpoints: 3 = 85 mm open, 230 = 0 mm closed. 110 gives 44.93 mm.
PALLET_RELEASE_POSITION = 110
def vector(text):return [float(v) for v in text.split(",")]

def transform(p):
    m=np.eye(4);m[:3,:3]=cv2.Rodrigues(np.asarray(p[3:],float))[0];m[:3,3]=p[:3]
    return m

def pose(m):
    return [*m[:3,3].tolist(),*cv2.Rodrigues(m[:3,:3])[0].reshape(3).tolist()]

def interpolate(a,b,t):
    ra,rb=transform(a),transform(b)
    delta=cv2.Rodrigues(ra[:3,:3].T@rb[:3,:3])[0]*t
    result=np.eye(4);result[:3,:3]=ra[:3,:3]@cv2.Rodrigues(delta)[0]
    result[:3,3]=ra[:3,3]*(1-t)+rb[:3,3]*t
    return pose(result)

def slot_pose(pallet,index):
    if not 0<=index<pallet["capacity"]:raise ValueError("Pallet capacity exceeded; wrapping forbidden")
    ix=index%pallet["nx"];iy=index//pallet["nx"]
    c=pallet["corners"]
    return interpolate(interpolate(c[0],c[1],ix/(pallet["nx"]-1)),
                       interpolate(c[3],c[2],ix/(pallet["nx"]-1)),iy/(pallet["ny"]-1))

def action_pose(manifest,action,counts=None):
    counts=counts or {"source":0,"cylinder":0,"cube":0}
    if action.get("pallet"):
        p=manifest["pallets"][action["pallet"]];s=slot_pose(p,counts[action["pallet"]])
        return s if action["slot_role"]=="place" else pose(transform(s)@np.linalg.inv(transform(p["anchor"]))@transform(action["pose"]))
    return action.get("pose")

def load_manifest():
    if not ARTIFACT.is_file():raise ValueError("Build the camera inspection robot package first")
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))

def compile_manifest():
    raw=(SOURCE/"180963.urp").read_bytes()
    root=ET.fromstring(gzip.decompress(raw))
    script=(SOURCE/"180963.script").read_text(encoding="utf-8-sig")
    if root.get("lastSavedIn")!="3.15.8.106339":raise ValueError("Expected taught CB3 3.15.8 export")
    waypoints={}
    for n in root.iter("Waypoint"):
        if n.find("position") is not None and n.get("name") not in waypoints:
            waypoints[n.get("name")]={"pose":vector(n.find("position").get("pose")),"joints":vector(n.find("position").get("joints")),
                                     "kinematicsFlags":n.get("kinematicsFlags")}
    # Base-frame TCP measured at the new station on 2026-11-20, in metres.
    station_x, station_y, photo_z = 0.648611831309, -0.501164017395, 0.158593190160
    taught_pick = waypoints["InspectionPick"]["pose"]
    dx, dy = station_x - taught_pick[0], station_y - taught_pick[1]
    # Nominal joints for the relocated poses on the taught elbow branch.
    inspection_joints = {
        "InspectionPick": [2.346874338861, -0.677594553357, 0.929804518021, -1.848122855294, -1.560323535195, 2.360719322538],
        "InspectionPAppr": [2.238729952177, -0.989183573443, 1.152696205621, -1.758267707364, -1.557736264927, 2.252698364613],
        "PicturePoint": [2.365628600931, -0.784016712537, 0.724988992236, -1.537067345301, -1.560806902593, 2.379638994215],
    }
    for name, joints in inspection_joints.items():
        point = waypoints[name]
        point["pose"][0] += dx
        point["pose"][1] += dy
        point["joints"] = joints
    waypoints["PicturePoint"]["pose"][2] = photo_z
    chunks={}
    labels=list(re.finditer(r'^\s*\$ \d+ "([^"]+)"[^\n]*\n',script,re.M))
    for i,m in enumerate(labels):
        chunks.setdefault(m[1],[]).append(script[m.end():labels[i+1].start() if i+1<len(labels) else len(script)])
    def motion(name,occurrence=0):
        for chunk in [chunks[name][occurrence]]:
            match=re.search(r"^\s*(move[jl]\(.+)$",chunk,re.M)
            if match:
                code = match[1]
                if name in inspection_joints:
                    axes = 3 if name == "PicturePoint" else 2
                    coordinates = ", ".join(f"{v:.12f}" for v in waypoints[name]["pose"][:axes])
                    prefix = r"p\[" + r"[^,\]]+," * axes
                    code, count = re.subn(prefix, "p[" + coordinates + ",", code, count=1)
                    if count != 1:
                        raise ValueError(f"Missing Cartesian target for {name}")
                return code
        raise ValueError(f"No compiled motion for {name}")
    def grip(label,occurrence):
        chunk=chunks[label][occurrence]
        chunk=chunk.split("# end: URCap Program Node")[0]
        return textwrap.dedent(chunk).strip()
    pallets={}
    for p in root.iter("Pallet"):
        pattern=p.find("pattern");counter=pattern.find("counterVariable").get("name")
        key={"cont_1":"source","cont_2":"cylinder","cont_3":"cube"}[counter]
        points=[vector(n.find("position").get("pose")) for n in pattern.find("children") if n.tag=="Waypoint"]
        anchor=p.find("actionSequence/anchorWaypoint")
        if anchor is None:raise ValueError("Missing native pallet anchor")
        nx,ny=int(pattern.get("firstAxisCount")),int(pattern.get("secondAxisCount"))
        setup=[line.strip() for line in script.splitlines() if re.match(rf"\s*{counter}_[xy] =|\s*pose_{counter[-1]} = interpolate_pose",line)]
        pallets[key]={"counter":counter,"nx":nx,"ny":ny,"capacity":nx*ny,"corners":points,
                      "anchor":vector(anchor.find("position").get("pose")),"prepare":setup,
                      "pattern_xml":ET.tostring(pattern,encoding="unicode"),
                      "gripper_nodes_xml":[ET.tostring(n,encoding="unicode") for n in p.iter("Contributed")]}
    actions=[]
    def add(i,name,kind,code="",**extra):
        entry={"id":i,"name":name,"kind":kind,"code":code,"barrier":kind in ("grip","inspect","sensor"),**extra}
        if kind in ("movej","movel") and "pose" not in entry:
            entry.update(deepcopy(waypoints[name]))
        actions.append(entry)
    def move(i,name,occurrence=0,**extra):
        code=motion(name,occurrence);add(i,name,"movej" if code.startswith("movej") else "movel",code,source_label_occurrence=occurrence,**extra)
    def gr(i,label,occ,load):
        add(i,label,"grip",grip(label,occ),load_after=load)
    move(1,"Pick_Approach")
    add(2,"Source DO[0] on","io","set_standard_digital_out(0, True)")
    gr(3,"Gripper Open (1)",3,"empty")
    move(4,"Acercar_1",pallet="source",slot_role="approach")
    add(5,"PuntoDePatron_1","movel","movel(pose_1, a=1.2, v=0.25)",pose=pallets["source"]["anchor"],pallet="source",slot_role="place")
    add(6,"Source payload","payload","set_payload(1.17)")
    gr(7,"Gripper Close (1)",3,"object")
    move(8,"Salir_1",pallet="source",slot_role="exit")
    move(9,"Punto_de_paso_2");move(10,"Punto_de_paso_4")
    gr(11,"Gripper Open (1)",4,"empty")
    move(12,"Punto_de_paso_5",commit="fed")
    add(13,"Wait for sensor and stopped belt","sensor")
    gr(14,"Gripper Open (1)",0,"empty")
    move(15,"Punto_de_paso_3");move(16,"Punto_de_paso_1")
    gr(17,"Gripper Close (1)",0,"object")
    move(18,"Punto_de_paso_6");move(19,"InspectionPAppr");move(20,"InspectionPick")
    gr(21,"Gripper Open (1)",1,"empty")
    move(22,"InspectionPAppr",occurrence=1);move(23,"CamPickAppr");move(24,"CamPick")
    gr(25,"Gripper Close (1)",1,"camera")
    move(26,"CamPickExit");move(27,"PicturePoint")
    add(28,"Capture and wait at PicturePoint","inspect")
    move(29,"CamPickExit",occurrence=1);move(30,"CamPick",occurrence=1)
    gr(31,"Gripper Open (1)",2,"empty")
    move(32,"CamPickExit",occurrence=2);move(33,"InspectionPAppr",occurrence=2);move(34,"InspectionPick",occurrence=1)
    gr(35,"Gripper Close (1)",2,"object")
    move(36,"InspectionPAppr",occurrence=3)
    for key,start,suffix,occ in (("cylinder",37,"3",0),("cube",43,"2",1)):
        move(start,"Acercar_"+suffix,pallet=key,slot_role="approach",route=key)
        n=int(pallets[key]["counter"][-1])
        add(start+1,"PuntoDePatron_"+suffix,"movel",f"movel(pose_{n}, a=1.2, v=0.25)",pose=pallets[key]["anchor"],pallet=key,slot_role="place",route=key)
        release = grip("Gripper Move42mm (1)", occ)
        taught_command = 'rq_set_pos(118, "1")'
        if release.splitlines().count(taught_command) != 1:
            raise ValueError(f"Unexpected taught release command on the {key} pallet")
        release = release.replace(taught_command, f'rq_set_pos({PALLET_RELEASE_POSITION}, "1")')
        add(start+2, "Gripper Move45mm (1)", "grip", release, load_after="empty", route=key)
        add(start+3,"Release payload","payload","set_payload(0.92)",route=key)
        add(start+4,"Release settling","wait","sleep(0.5)",route=key)
        move(start+5,"Salir_"+suffix,pallet=key,slot_role="exit",route=key)
    corners=np.asarray(pallets["cylinder"]["corners"]+pallets["cube"]["corners"])
    candidate=[float(corners[:,0].min()-.15),float((corners[:,1].min()+corners[:,1].max())/2),float(corners[:,2].max()+.25)]
    orientation=pallets["cylinder"]["anchor"][3:]
    for i,name,z in ((49,"DiscardApproach",candidate[2]+.1),(50,"DiscardRelease",candidate[2]),(54,"DiscardExit",candidate[2]+.1)):
        pp=[candidate[0],candidate[1],z,*orientation]
        add(i,name,"movel","",pose=pp,route="discard",preview_only=True)
    # Preserve the physical release setting from the cylinder pallet, not an invented gripper opening.
    gr(51,"Gripper Move42mm (1)",0,"empty");actions[-1]["route"]="discard"
    add(52,"Discard payload","payload","set_payload(0.92)",route="discard")
    add(53,"Discard settling","wait","sleep(0.5)",route="discard")
    move(55,"Punto_de_paso_9",commit="complete")
    add(56,"Camera live view / hold","hold")
    move(57,"CamPickAppr")
    actions.sort(key=lambda a:a["id"])
    manifest={"version":1,"source_sha256":hashlib.sha256(raw).hexdigest(),"source_metadata":root.attrib,
              "home":waypoints["Punto_de_paso_8"],"waypoints":waypoints,"pallets":pallets,"actions":actions,
              "discard":{"commissioned":False,"proposal_only":True,"clearance_margin_m":.15,
                         "release":candidate+orientation,"approach":[candidate[0],candidate[1],candidate[2]+.1,*orientation]},
              "initial_load":"empty","initial_camera":"docked","capacity":{"source":12,"cylinder":6,"cube":6},
              "source_gripper_nodes":[ET.tostring(n,encoding="unicode") for n in root.iter("Contributed")]}
    previous=dict(manifest,execution_schema_sha256="5e327ce92c2941903d3514a30818da6472881f74ef61fbbf0403d46c2b2ed2de")
    if hashlib.sha256(json.dumps(previous,sort_keys=True).encode()).hexdigest()[:16]=="be07e8a916ff85c7":
        manifest["legacy_build_id"]="be07e8a916ff85c7"
    manifest["execution_schema_sha256"]=hashlib.sha256(b"".join((ROOT/"vision_sorter"/name).read_bytes() for name in ("sequence.py","control.py","robot_codegen.py","pose_visit.py"))).hexdigest()
    manifest["build_id"]=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:16]
    return manifest
