"""Deterministic synthetic fixtures and TCP demonstration. Never accesses hardware."""
from __future__ import annotations
import copy
import socket
import threading
import cv2
import numpy as np
from .config import ROOT, DEFAULTS, save_json
from .geometry import CLASSES
from .vision import Classifier, build_model
from .service import Inspector, Server, robot_exchange

def scene(kind, angle=0, color=(30,60,230), noise=0, seed=4012, *,
          scale=1.0, roughness=0.0, offset=(0,0)):
    image = np.full((360,480,3), 80, np.uint8)
    center = np.array([240,180], dtype=float) + offset
    theta = np.linspace(0, 2*np.pi, 720, endpoint=False)
    if kind in CLASSES or kind in ("clipped","severe_rough","deep_chip"):
        base = 62.5/np.maximum(np.abs(np.cos(theta)),np.abs(np.sin(theta))) if kind=="cube" else np.full_like(theta,70)
        amplitude = 0.35 if kind=="severe_rough" else roughness
        radius = base*scale*(1+amplitude*np.sin(37*theta+0.3))
        points = np.column_stack([radius*np.cos(theta),radius*np.sin(theta)])
        a = np.deg2rad(angle)
        points = points @ np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
        if kind=="clipped": center=np.array([15,180])
        cv2.fillPoly(image,[np.rint(points+center).astype(np.int32)],color)
        if kind=="deep_chip":
            cv2.rectangle(image,(220,90),(300,210),(80,80,80),-1)
    elif kind=="multiple":
        cv2.circle(image,(130,180),52,color,-1)
        cv2.rectangle(image,(290,125),(400,235),color,-1)
    elif kind=="triangle":
        cv2.fillPoly(image,[np.array([[240,100],[160,245],[320,245]],np.int32)],color)
    elif kind=="elongated":
        cv2.ellipse(image,(240,180),(110,44),angle,0,360,color,-1)
    elif kind!="empty":
        raise ValueError(f"Unknown synthetic shape: {kind}")
    if noise:
        rng=np.random.default_rng(seed)
        image=np.clip(image.astype(np.float32)+rng.normal(0,noise,image.shape),0,255).astype(np.uint8)
    return image

def calibration_images():
    return {label:[(f"synthetic_{label}_{i}.png",scene(label,13*i,scale=.85+.04*i,
                   roughness=.005*i,color=(25+3*i,55,230),offset=(i-3,2-i)))
                   for i in range(6)] for label in CLASSES}

def fixtures():
    c=copy.deepcopy(DEFAULTS)
    return c,build_model(c,calibration_images(),demo=True)

def run_demo():
    c,model=fixtures()
    c["network"]["port"]=0
    folder=ROOT/"outputs"/"cylinder_cube_demo"
    folder.mkdir(parents=True,exist_ok=True)
    save_json(folder/"synthetic_model.json",model)
    panels,rows=[],[]
    classifier=Classifier(c,model)
    for kind in ("cylinder","cube","empty","multiple","triangle","clipped","deep_chip","severe_rough","elongated"):
        image=scene(kind,33,roughness=.05 if kind in CLASSES else 0)
        result=classifier.classify(image)
        cv2.imwrite(str(folder/f"{kind}.png"),image)
        panels.append(classifier.annotate(image,result))
        rows.append({"fixture":kind,**result.record()})
    cv2.imwrite(str(folder/"overview.png"),np.vstack([np.hstack(panels[i:i+3]) for i in (0,3,6)]))
    class Source:
        def __init__(self): self.index=0
        def capture(self,after,timeout):
            labels=["cylinder","cube","empty","empty"]
            value=labels[min(self.index,len(labels)-1)]
            self.index+=1
            return scene(value,33,roughness=.05)
    inspector=Inspector(c,Source(),classifier,run_dir=folder/"inspections")
    server=Server(c,inspector)
    worker=threading.Thread(target=server.serve_forever,daemon=True)
    worker.start()
    if not server.ready.wait(3) or server.error:
        raise RuntimeError(f"Demo server failed: {server.error}")
    results=[]
    try:
        with socket.create_connection(server.address,timeout=5) as sock:
            for request_id in (1,2,2,3):
                reply=robot_exchange(*server.address,request_id,sock=sock,fragment=True)
                results.append({"request_id":reply.request_id,"class_code":reply.class_code,"status":int(reply.status)})
        assert [r["class_code"] for r in results]==[1,2,2,0],results
        assert inspector.inspections==3,"Duplicate request recaptured the object"
    finally:
        server.stop()
        worker.join(3)
    report={"mode":"synthetic loopback; no camera or robot used","passed":True,
            "requests":results,"actual_inspections":inspector.inspections,
            "physical_validation":"pending","geometry_results":rows}
    save_json(folder/"report.json",report)
    print("PASS: rough cylinder, rough cube, duplicate caching, and unknown hold. See outputs/cylinder_cube_demo/report.json")
    return report
