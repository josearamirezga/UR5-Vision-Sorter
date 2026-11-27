"""Exercise actual CLI workflows on isolated synthetic data; never accesses hardware."""
from __future__ import annotations
from pathlib import Path
import copy
import json
import queue
import subprocess
import sys
import threading
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import cv2
from vision_sorter.config import DEFAULTS,save_json
from vision_sorter.demo import scene

def main():
    folder=ROOT/"outputs"/"cylinder_cube_offline_smoke"
    folder.mkdir(parents=True,exist_ok=True)
    c=copy.deepcopy(DEFAULTS)
    c["vision"]["model"]="outputs/cylinder_cube_offline_smoke/model.json"
    c["storage"]["samples"]="outputs/cylinder_cube_offline_smoke/samples"
    c["storage"]["runs"]="outputs/cylinder_cube_offline_smoke/inspections"
    save_json(folder/"config.json",c)
    for label in ("cylinder","cube"):
        training=folder/"samples"/label
        heldout=folder/"validation"/label
        training.mkdir(parents=True,exist_ok=True);heldout.mkdir(parents=True,exist_ok=True)
        for i in range(6):
            cv2.imwrite(str(training/f"{i}.png"),scene(label,13*i,scale=.85+.04*i,roughness=.005*i,offset=(i-3,2-i)))
        for i in range(20):
            cv2.imwrite(str(heldout/f"{i:02}.png"),scene(label,3+i*7.1,scale=.65+.035*i,roughness=.02+.002*i,noise=4,seed=4300+i))
    base=[sys.executable,"-B","-m","vision_sorter","--config","outputs/cylinder_cube_offline_smoke/config.json"]
    runs=[]
    def run(args):
        result=subprocess.run(base+args,cwd=ROOT,capture_output=True,text=True,timeout=15)
        runs.append({"command":args[0],"exit_code":result.returncode,"stdout":result.stdout,"stderr":result.stderr})
        if result.returncode:raise RuntimeError(f"{args[0]} failed: {result.stdout} {result.stderr}")
    server=None
    server_lines=[]
    try:
        run(["calibrate","--report","outputs/cylinder_cube_offline_smoke/calibration_report.json"])
        model=json.loads((folder/"model.json").read_text(encoding="utf-8"))
        model["demo"]=True  # This input is known to be synthetic: never let this model authorize camera serving.
        save_json(folder/"model.json",model)
        run(["classify",str(folder/"validation"/"cylinder"/"03.png"),"--allow-demo"])
        run(["evaluate",str(folder/"validation"),"--allow-demo",
             "--report","outputs/cylinder_cube_offline_smoke/validation.json"])
        server=subprocess.Popen(base+["serve","--image",str(folder/"validation"/"cube"/"03.png"),
             "--allow-demo","--port","0"],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
             text=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        ready=queue.Queue()
        def collect():
            for line in server.stdout:
                server_lines.append(line.rstrip())
                if line.startswith("Listening on "):ready.put(line.rstrip().split(":")[-1])
        reader=threading.Thread(target=collect,daemon=True);reader.start()
        port=ready.get(timeout=5)
        run(["simulate","--port",port,"--count","2","--fragment","--duplicate"])
        replies=runs[-1]["stdout"].splitlines()
        if len(replies)!=4 or any("SORT" not in line or ",2,0)" not in line for line in replies):
            raise RuntimeError("Simulator did not receive four valid cached cube responses")
        passed=True
    except Exception as exc:
        runs.append({"error":str(exc)})
        passed=False
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=5)
            reader.join(timeout=2)
    save_json(folder/"report.json",{"passed":passed,"synthetic_only":True,
             "runs":runs,"server_output":server_lines,"camera_accessed":False,"robot_connected":False})
    print("PASS: calibration, image classification, 40 held-out synthetic frames, CLI server and simulator."
          if passed else json.dumps(runs[-1]))
    return 0 if passed else 1

if __name__=="__main__":
    raise SystemExit(main())
