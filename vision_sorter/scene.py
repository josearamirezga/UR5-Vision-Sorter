"""Offline TCP-path/fixture preview. Joint paths are schematic, never collision certification."""
from __future__ import annotations
import copy,os
from .config import ROOT
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"work/matplotlib_cache"))
import cv2
import numpy as np
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from .sequence import action_pose,slot_pose,load_manifest
from .geometry import decide,measure
from .vision import Status

def point_segment(p,a,b):
    delta=b-a
    t=np.clip(np.dot(p-a,delta)/max(1e-12,np.dot(delta,delta)),0,1)
    return float(np.linalg.norm(p-(a+t*delta)))

def paths(manifest):
    lookup={a["id"]:a for a in manifest["actions"]}
    result=[]
    for route,ids in (("source",list(range(1,13))),("inspection",list(range(15,28))),
                      ("camera_return",list(range(29,37))),("cylinder",list(range(37,43))+[55]),
                      ("cube",list(range(43,49))+[55]),("discard",list(range(49,55))+[55])):
        prior=(manifest["home"]["pose"] if route=="source" else
               lookup[12]["pose"] if route=="inspection" else lookup[27]["pose"] if route=="camera_return" else lookup[36]["pose"])
        count=manifest["pallets"][route]["capacity"] if route in manifest["pallets"] else 1
        for index in range(count):
            counts={"source":0,"cylinder":0,"cube":0}
            if route in counts:counts[route]=index
            previous=np.asarray(prior[:3],float)
            for i in ids:
                a=lookup[i]
                if a["kind"] not in ("movej","movel"):continue
                p=np.asarray(action_pose(manifest,a,counts)[:3],float)
                result.append({"route":route,"a":previous,"b":p,"kind":a["kind"],"name":a["name"],"step":i})
                previous=p
    return result

def keepouts(manifest):
    boxes=[]
    for name,p in manifest["pallets"].items():
        xyz=np.asarray([slot_pose(p,i)[:3] for i in range(p["capacity"])])
        lo=xyz.min(axis=0)-[.035,.035,.025];hi=xyz.max(axis=0)+[.035,.035,.1]
        boxes.append((name+" pallet / contents",lo,hi))
    for name,point,half,height in (("camera dock","CamPick",.08,.18),("inspection fixture","InspectionPick",.08,.12)):
        center=np.asarray(manifest["waypoints"][point]["pose"][:3])
        boxes.append((name,np.array([center[0]-half,center[1]-half,-.025]),np.array([center[0]+half,center[1]+half,height])))
    return boxes

def clearance_report(manifest):
    proposal=manifest["discard"]
    points={"release":np.asarray(proposal["release"][:3]),"approach":np.asarray(proposal["approach"][:3]),"exit":np.asarray(proposal.get("exit",proposal["approach"])[:3])}
    corridors=[s for s in paths(manifest) if s["route"]!="discard"]
    reports={}
    for name,point in points.items():
        nearest=min((float(np.linalg.norm(point-np.asarray(v["pose"][:3]))),k) for k,v in manifest["waypoints"].items())
        path_dist=min((point_segment(point,s["a"],s["b"]),s["name"]) for s in corridors)
        box_dist=min((float(np.linalg.norm(np.maximum(np.maximum(lo-point,point-hi),0))),label)
                     for label,lo,hi in keepouts(manifest))
        reports[name]={"nearest_taught_waypoint_m":nearest[0],"waypoint":nearest[1],
                       "nearest_schematic_path_m":path_dist[0],"path":path_dist[1],
                       "nearest_proxy_fixture_m":box_dist[0],"fixture":box_dist[1]}
    # Test the complete proposal's vertical corridor as well as its endpoints.
    vertical_min=min(point_segment(p,s["a"],s["b"]) for end in ("approach","exit") for p in np.linspace(points["release"],points[end],101) for s in corridors)
    margin=proposal["clearance_margin_m"]
    passed=all(min(v["nearest_taught_waypoint_m"],v["nearest_schematic_path_m"],v["nearest_proxy_fixture_m"])>=margin for v in reports.values()) and vertical_min>=margin
    return {"margin_m":margin,"points":reports,"proposal_vertical_to_schematic_paths_m":vertical_min,
            "proxy_checks_passed":bool(passed),"robot_execution_enabled":False,
            "full_arm_and_unmodelled_obstacle_clearance":"UNVERIFIED; pendant teaching and physical checks required",
            "joint_move_paths":"Dashed straight endpoint connections are schematic, not actual swept trajectories"}

def draw_box(ax,lo,hi,color):
    pts=np.array([[x,y,z] for z in (lo[2],hi[2]) for y in (lo[1],hi[1]) for x in (lo[0],hi[0])])
    faces=[[pts[i] for i in face] for face in ((0,1,3,2),(4,5,7,6),(0,1,5,4),(2,3,7,6),(0,2,6,4),(1,3,7,5))]
    ax.add_collection3d(Poly3DCollection(faces,alpha=.09,facecolor=color,edgecolor=color,linewidth=.6))

def figure(manifest=None,selected=0):
    manifest=manifest or load_manifest()
    fig=Figure(figsize=(10,7),dpi=110,facecolor="#f5f6f8")
    ax=fig.add_subplot(111,projection="3d")
    colors={"source":"#487da8","inspection":"#686078","camera_return":"#716677","cylinder":"#25836d","cube":"#bd7141","discard":"#c44362"}
    for s in paths(manifest):
        xyz=np.vstack([s["a"],s["b"]])
        ax.plot(xyz[:,0],xyz[:,1],xyz[:,2],color=colors[s["route"]],
                linestyle="--" if s["kind"]=="movej" or s["route"]=="discard" else "-",
                linewidth=2.8 if s["step"]==selected else .65,alpha=.9 if s["step"]==selected else .3)
    for name,p in manifest["pallets"].items():
        xyz=np.array([slot_pose(p,i)[:3] for i in range(p["capacity"])])
        ax.scatter(*xyz.T,color=colors[name],s=18,label=f"{name}: {p['capacity']} slots")
    for label,lo,hi in keepouts(manifest):draw_box(ax,lo,hi,"#a3a7ad")
    for name in ("Pick_Approach","Punto_de_paso_3","InspectionPAppr","InspectionPick","CamPickAppr","CamPick","CamPickExit","PicturePoint","Punto_de_paso_9"):
        p=manifest["waypoints"][name]["pose"]
        ax.scatter(*p[:3],s=12,color="#343c48");ax.text(*p[:3],name,fontsize=6)
    d=manifest["discard"];release=np.array(d["release"][:3]);approach=np.array(d["approach"][:3])
    ax.scatter(*release,s=95,c="#ca365b",marker="X",label="Discard proposal - DISABLED")
    ax.text(*release,"  Discard release (preview only)",fontsize=8,color="#ac1d40")
    ax.text(*approach,"  Discard approach/exit",fontsize=7,color="#ac1d40")
    draw_box(ax,release- [.07,.07,.12],release+[.07,.07,-.05],"#ca365b")
    ax.set(xlabel="Base X (m)",ylabel="Base Y (m)",zlabel="TCP Z (m)",xlim=(-.85,.85),ylim=(-.85,.3),zlim=(-.05,1.08))
    ax.set_box_aspect((1.7,1.15,1.13));ax.view_init(32,-65)
    ax.set_title("Taught TCP routes and transformed pallet slots\nDashed joint paths are schematic. Discard is not commissioned.",fontsize=11)
    ax.legend(loc="upper left",fontsize=7)
    fig.tight_layout()
    return fig

def annotated_preview(image,config,classifier):
    """Label components for viewing only; multiple components never become an actionable reply."""
    result=classifier.classify(image)
    tag=None
    if result.status==Status.NOT_CALIBRATED and result.measurements:
        label,_=decide(result.measurements,config)
        tag=label.upper()+"? (preview only)"
    display=classifier.annotate(image,result,tag_override=tag)
    if result.mask is None:return display,None,result
    x,y,w,h=result.roi
    if result.contour is None and classifier.method == "classic":
        x,y,w,h=result.roi
        contours,_=cv2.findContours(result.mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour)<w*h*config["vision"]["min_area_fraction"]:continue
            bx,by,bw,bh=cv2.boundingRect(contour)
            try:
                measurements,outline,_=measure(contour,config)
                label,_=decide(measurements,config)
            except (ValueError,cv2.error):label="unknown"
            tag=label.upper()+" - PREVIEW ONLY"
            if bx<=3 or by<=3 or bx+bw>=w-3 or by+bh>=h-3:tag="CLIPPED - PREVIEW ONLY"
            cv2.rectangle(display,(x+bx,y+by),(x+bx+bw,y+by+bh),(0,180,255),2)
            cv2.putText(display,tag,(x+bx,max(24,y+by-9)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),4)
            cv2.putText(display,tag,(x+bx,max(24,y+by-9)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,200,255),1)
    if not classifier.ready or (classifier.model and classifier.model.get("demo")):
        cv2.putText(display,"PREVIEW ONLY - NOT A ROBOT DECISION",
                    (12,image.shape[0]-16),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),2)
    return display,result.mask,result
