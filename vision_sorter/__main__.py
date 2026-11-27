from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import socket
import sys
import time
import cv2
from .config import ROOT, load, project_path, save_json
from .camera import Camera, ImageSource
from .vision import Classifier, Status, CalibrationError, build_model, signature, camera_profile, check_model
from .neural import NeuralClassifier
from .geometry import CLASSES
from .service import Inspector, Server, robot_exchange, write_image

def parser():
    p=argparse.ArgumentParser(description="UR5 shape inspection. All output stays inside this student project.")
    p.add_argument("--config",default="config.json")
    sub=p.add_subparsers(dest="command",required=True)
    preview=sub.add_parser("preview",help="Preview the explicitly selected camera; C confirms, R selects ROI, Q exits.")
    preview.add_argument("--select-roi",action="store_true")
    sub.add_parser("background",help="Capture an EMPTY belt and select background subtraction mode.")
    capture=sub.add_parser("capture",help="Collect labeled camera samples; SPACE saves, Q exits.")
    capture.add_argument("--label",choices=CLASSES,required=True)
    capture.add_argument("--count",type=int,default=5)
    calibration=sub.add_parser("calibrate",help="Validate five or more fresh samples per class, then save geometric bounds.")
    calibration.add_argument("--report",default="outputs/calibration_report.json")
    classify=sub.add_parser("classify",help="Inspect an image offline and save audit images.")
    classify.add_argument("image")
    classify.add_argument("--request-id",type=int,default=1)
    classify.add_argument("--allow-demo",action="store_true")
    serve=sub.add_parser("serve",help="Serve one UR5 connection at a time; never sends robot motion.")
    serve.add_argument("--host")
    serve.add_argument("--port",type=int)
    serve.add_argument("--image",help="Explicit offline image replay instead of the camera")
    serve.add_argument("--allow-demo",action="store_true")
    simulate=sub.add_parser("simulate",help="Act as a classification-only robot client; does not move equipment.")
    simulate.add_argument("--host",default="127.0.0.1")
    simulate.add_argument("--port",type=int,default=50000)
    simulate.add_argument("--count",type=int,default=1)
    simulate.add_argument("--start-id",type=int,default=1)
    simulate.add_argument("--fragment",action="store_true")
    simulate.add_argument("--duplicate",action="store_true")
    evaluate=sub.add_parser("evaluate",help="Evaluate a held-out folder with cylinder/ and cube/ subdirectories.")
    evaluate.add_argument("folder")
    evaluate.add_argument("--allow-demo",action="store_true")
    evaluate.add_argument("--report",default="outputs/validation.json")
    sub.add_parser("demo",help="Synthetic classifier + TCP loopback test; no camera/robot is used.")
    control=sub.add_parser("control",help="Single-window guided setup; offline simulation is the default.")
    control.add_argument("--live",action="store_true",help="Show explicit live camera/listener startup controls; never auto-start them")
    control.add_argument("--legacy-45mm",action="store_true",help="Open the previous interface for the PalletSort_45mm pendant release")
    scene=sub.add_parser("scene",help="Offline 3D taught-path preview; no camera or robot.")
    scene.add_argument("--save",help="Save a static image inside the student project instead of opening the rotatable viewer")
    for command in (control, classify, evaluate, serve):
        command.add_argument("--method", choices=("classic", "neural"), default="classic",
                             help="Classify silhouettes using geometry or the trained neural network")
    return p

def camera_tools(args,c):
    if args.command!="preview" and not c["camera"]["confirmed"]:
        raise ValueError("First run preview and press C to confirm the selected external camera.")
    with Camera(c["camera"]) as source:
        print(f"Starting camera {c['camera']['index']} / {c['camera']['backend']} (up to {c['camera']['startup_timeout_s']:g}s for startup/warmup)...",flush=True)
        source.wait_ready()
        if args.command=="background":
            print("Keep the ROI EMPTY. Press SPACE to save the background, Q to cancel.")
        else:
            print("C confirms camera; R selects ROI; S saves sliders; SPACE saves a sample; Q exits.")
        saved=0
        last=0.0
        preview_classifier=Classifier(c)
        sliders=(("H low",0,0,179),("S low",0,1,255),("V low",0,2,255),
                 ("H high",1,0,179),("S high",1,1,255),("V high",1,2,255))
        if args.command=="preview":
            cv2.namedWindow("Segmentation controls",cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Segmentation controls",520,300)
            for name,upper,index,maximum in sliders:
                key="hsv_high" if upper else "hsv_low"
                cv2.createTrackbar(name,"Segmentation controls",c["vision"][key][index],maximum,lambda value: None)
            cv2.createTrackbar("Background delta","Segmentation controls",c["vision"]["background_threshold"],255,lambda value: None)
        try:
            while True:
                image=source.capture(last, max(2.0,c["camera"]["timeout_s"]))
                last=time.monotonic()
                if args.command=="preview":
                    before=signature(c["vision"])
                    for name,upper,index,maximum in sliders:
                        key="hsv_high" if upper else "hsv_low"
                        c["vision"][key][index]=cv2.getTrackbarPos(name,"Segmentation controls")
                    for index in range(3):
                        if c["vision"]["hsv_high"][index] < c["vision"]["hsv_low"][index]:
                            c["vision"]["hsv_high"][index]=c["vision"]["hsv_low"][index]
                            cv2.setTrackbarPos(sliders[index+3][0],"Segmentation controls",c["vision"]["hsv_high"][index])
                    c["vision"]["background_threshold"]=max(1,cv2.getTrackbarPos("Background delta","Segmentation controls"))
                    if signature(c["vision"])!=before:preview_classifier=Classifier(c)
                    result=preview_classifier.classify(image)
                    display=preview_classifier.annotate(image,result)
                    if result.mask is not None:cv2.imshow("Inspection mask",result.mask)
                else:
                    display=image.copy()
                if c["vision"]["roi"]:
                    x,y,w,h=c["vision"]["roi"]
                    cv2.rectangle(display,(x,y),(x+w,y+h),(255,220,0),2)
                cv2.putText(display,f"CAMERA {c['camera']['index']} | {args.command}",(12,display.shape[0]-14),
                            cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
                cv2.imshow("UR5 inspection camera",display)
                key=cv2.waitKey(1)&0xff
                if args.command=="preview" and args.select_roi:
                    key=ord("r")
                    args.select_roi=False
                if key in (ord("q"),27):
                    break
                if key==ord("s") and args.command=="preview":
                    save_json(project_path(args.config),c)
                    print("Segmentation settings saved; recalibrate after changing them.")
                if key==ord("c") and args.command=="preview":
                    c["camera"]["confirmed"]=True
                    save_json(project_path(args.config),c)
                    print("Camera confirmed. Reconfirm after changing camera index/backend.")
                if key==ord("r") and args.command=="preview":
                    roi=cv2.selectROI("UR5 inspection camera",image,False,False)
                    if roi[2] and roi[3]:
                        c["vision"]["roi"]=list(map(int,roi))
                        save_json(project_path(args.config),c)
                        preview_classifier=Classifier(c)
                        print("ROI saved; recollect samples and recalibrate after geometry changes.")
                if key==32 and args.command=="background":
                    path=project_path(c["vision"]["background"])
                    path.parent.mkdir(parents=True,exist_ok=True)
                    write_image(path,image)
                    c["vision"]["mode"]="background"
                    save_json(project_path(args.config),c)
                    print("Empty background saved. Recalibrate before serving.")
                    break
                if key==32 and args.command=="capture":
                    result=Classifier(c,model={}).extract(image)
                    if result.status!=Status.OK:
                        print("Sample rejected:",result.reason)
                        continue
                    folder=project_path(c["storage"]["samples"])/args.label
                    folder.mkdir(parents=True,exist_ok=True)
                    name=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
                    write_image(folder/f"{name}.png",image)
                    save_json(folder/f"{name}.json",{"label":args.label,"camera":c["camera"],
                        "segmentation": signature(c["vision"])})
                    saved+=1
                    print(f"Saved {args.label} sample {saved}/{args.count}; reposition the object before the next capture.")
                    if saved>=args.count:
                        break
        finally:
            cv2.destroyAllWindows()

def image_sets(folder):
    result={}
    for label in CLASSES:
        result[label]=[(str(path.relative_to(folder)),cv2.imread(str(path))) for path in
            sorted((folder/label).glob("*")) if path.suffix.lower() in (".png",".jpg",".jpeg",".bmp")]
    return result

def main(argv=None):
    args=parser().parse_args(argv)
    if args.command=="demo":
        from .demo import run_demo
        run_demo()
        return 0
    if args.command=="control":
        from .gui import run
        run(args.config,live=args.live,method=args.method,legacy=args.legacy_45mm)
        return 0
    if args.command=="scene":
        from .scene import figure
        f=figure()
        if args.save:
            path=project_path(args.save);path.parent.mkdir(parents=True,exist_ok=True)
            f.savefig(path)
            print(path)
        else:
            import tkinter as tk
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg,NavigationToolbar2Tk
            w=tk.Tk();w.title("Offline UR5 taught paths - discard proposal disabled")
            canvas=FigureCanvasTkAgg(f,master=w);canvas.get_tk_widget().pack(fill="both",expand=True)
            NavigationToolbar2Tk(canvas,w).update();w.mainloop()
        return 0
    c=load(args.config)
    classifier_type = NeuralClassifier if getattr(args, "method", None) == "neural" else Classifier
    if args.command in ("preview","capture","background"):
        if args.command=="capture" and args.count<1:
            raise ValueError("count must be positive")
        camera_tools(args,c)
    elif args.command=="calibrate":
        samples=project_path(c["storage"]["samples"])
        report_path=project_path(args.report)
        try:
            # No automatic relabeling: old egg samples require a separate archive.
            if any(p.suffix.lower() in (".png",".jpg",".jpeg",".bmp") for p in (samples/"egg").glob("*")):
                raise ValueError("Old egg samples found. Archive them; collect fresh cylinder and cube samples.")
            for label in CLASSES:
                for meta in (samples/label).glob("*.json"):
                    saved=json.loads(meta.read_text(encoding="utf-8"))
                    if (saved.get("label")!=label or saved.get("segmentation")!=signature(c["vision"])
                            or any(saved.get("camera",{}).get(k)!=v for k,v in camera_profile(c).items())):
                        raise ValueError(f"Outdated sample metadata: {meta}. Archive old samples before recollecting.")
            model=build_model(c,image_sets(samples))
        except (CalibrationError,ValueError) as exc:
            report=getattr(exc,"report",{"accepted":False,"errors":[str(exc)],"results":[]})
            save_json(report_path,report)
            raise ValueError(f"{exc} Report: {report_path}") from exc
        save_json(project_path(c["vision"]["model"]),model)
        save_json(report_path,model["calibration_report"])
        for row in model["calibration_report"]["results"]:
            m=row["measurements"]
            print(f"{row['file']}: {row['label']} | C={m['circularity']:.3f} "
                  f"circle={m['circle_fill']:.3f} rect={m['rectangle_fill']:.3f} "
                  f"corners={m['corners']} solidity={m['solidity']:.3f}")
        print(json.dumps({"samples":{k:len(v) for k,v in model["samples"].items()},
                          "bounds":model["geometry"]["bounds"]},indent=2))
        print(f"Calibration saved. Measurements and every pass/fail check: {report_path}")
        print("Validate with a separate held-out set before robot sorting.")
    elif args.command=="classify":
        classifier=classifier_type(c)
        check_model(classifier,args.allow_demo)
        reply=Inspector(c,ImageSource(args.image),classifier).inspect(args.request_id,"offline")
        print(reply.encode().decode().strip())
        return 0 if reply.status==Status.OK else 2
    elif args.command=="serve":
        if args.host is not None:c["network"]["host"]=args.host
        if args.port is not None:c["network"]["port"]=args.port
        from .config import validate
        validate(c)
        classifier=classifier_type(c)
        check_model(classifier,args.allow_demo)
        if classifier.model and classifier.model.get("demo") and not args.image:
            raise ValueError("Synthetic calibration is restricted to explicit offline image replay.")
        if args.image:
            if c["network"]["host"] not in ("127.0.0.1","localhost"):
                raise ValueError("Offline image replay may bind only to loopback.")
            source=ImageSource(args.image)
            server=Server(c,Inspector(c,source,classifier))
            try:server.serve_forever()
            except KeyboardInterrupt:server.stop()
        else:
            if not c["camera"]["confirmed"]:
                raise ValueError("Run preview and press C to confirm the selected external camera.")
            with Camera(c["camera"]) as source:
                source.wait_ready()  # Startup is separate from the robot inspection deadline.
                server=Server(c,Inspector(c,source,classifier))
                try:server.serve_forever()
                except KeyboardInterrupt:server.stop()
    elif args.command=="simulate":
        if args.count<1 or args.start_id<1:raise ValueError("count and start-id must be positive")
        with socket.create_connection((args.host,args.port),timeout=5) as sock:
            for request_id in range(args.start_id,args.start_id+args.count):
                for _ in range(2 if args.duplicate else 1):
                    reply=robot_exchange(args.host,args.port,request_id,sock=sock,fragment=args.fragment)
                    print(reply.encode().decode().strip(),"SORT" if reply.class_code else "HOLD")
    elif args.command=="evaluate":
        classifier=classifier_type(c)
        check_model(classifier,args.allow_demo)
        rows=[]
        profile = classifier.model or {}
        training_hashes={r["image_sha256"] for refs in profile.get("samples", {}).values() for r in refs}
        for expected,images in image_sets(Path(args.folder).resolve()).items():
            for name,image in images:
                result=classifier.classify(image)
                rows.append({"file":name,"expected":expected,"classifier_method":classifier.method,
                             "training_overlap":None if classifier.method=="neural" else (image is not None and hashlib.sha256(image.tobytes()).hexdigest() in training_hashes),
                             **result.record()})
        counts={k:sum(r["expected"]==k for r in rows) for k in CLASSES}
        correct=sum(r["label"]==r["expected"] and r["status"]==0 for r in rows)
        wrong=sum(r["class_code"]!=0 and r["label"]!=r["expected"] for r in rows)
        accuracy=correct/max(1,len(rows))
        overlap=None if classifier.method=="neural" else sum(r["training_overlap"] for r in rows)
        passed=min(counts.values())>=20 and accuracy>=0.95 and wrong==0 and overlap in (0,None)
        report={"classifier_method":classifier.method,"configured_geometry":classifier.uses_configured_geometry,"synthetic_model":bool(profile.get("demo")),"samples":counts,"correct_fraction":accuracy,"wrong_pallet_decisions":wrong,
                "unknown":sum(r["class_code"]==0 for r in rows),"training_overlap":overlap,"accepted":passed,"results":rows}
        save_json(project_path(args.report),report)
        print(json.dumps({k:v for k,v in report.items() if k!="results"},indent=2))
        return 0 if passed else 2
    return 0

if __name__=="__main__":
    try:
        raise SystemExit(main())
    except (ValueError,OSError,RuntimeError) as exc:
        print(f"ERROR: {exc}",file=sys.stderr)
        raise SystemExit(1)
