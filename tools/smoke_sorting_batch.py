"""Run a complete 12-object batch through both real loopback protocols. Hardware forbidden."""
from __future__ import annotations
import copy,json,sys,threading,time
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from vision_sorter.config import DEFAULTS,save_json
from vision_sorter.demo import fixtures
from vision_sorter.vision import Classifier
from vision_sorter.control import Command,State,ControlServer
from vision_sorter.control_sim import SimulatedRobot,SyntheticSource
from vision_sorter.sequence import load_manifest
from vision_sorter.service import Inspector,Server

def main():
    c,m=fixtures();c["network"].update(host="127.0.0.1",port=0)
    folder=ROOT/"outputs/camera_merge_batch_smoke"
    source=SyntheticSource();source.kind="batch"
    manifest=load_manifest();seen=[]
    def wait(condition,timeout):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if condition():return
            time.sleep(.02)
        raise TimeoutError("Batch did not reach the expected state")
    with patch("cv2.VideoCapture",side_effect=AssertionError("Camera access forbidden")):
        inspector=Inspector(c,source,Classifier(c,m),run_dir=folder/"inspections")
        vision=Server(c,inspector);vt=threading.Thread(target=vision.serve_forever,daemon=True);vt.start()
        if not vision.ready.wait(2):raise RuntimeError("Vision listener not ready")
        control=ControlServer("127.0.0.1",0,manifest["build_id"],lambda s:seen.append(s))
        control.start();robot=SimulatedRobot(manifest,control.address,vision.address,delay=.001)
        source.part_number=lambda:robot.engine.s.fed
        robot.start()
        try:
            wait(lambda:control.connected,2)
            control.send(Command.ARM,1);wait(lambda:not control.action_pending,2)
            control.send(Command.MODE,1)
            wait(lambda:control.latest.state in (State.FINISHED,State.FAULT),55)
            final=control.latest
            if (final.state,final.fed,final.cylinder,final.cube,final.discard)!=(State.FINISHED,12,6,6,0):
                raise RuntimeError(f"Unexpected batch result: {final}")
            if inspector.inspections!=12:raise RuntimeError("Batch inspected an unexpected number of objects")
            report={"passed":True,"build_id":manifest["build_id"],"fed":12,"cylinder":6,"cube":6,
                    "discard":0,"inspections":inspector.inspections,"telemetry_records":len(seen),
                    "camera_accessed":False,"robot_connected":False,"network":"two loopback-only sockets",
                    "belt_stopped":final.belt==0}
            save_json(folder/"report.json",report);print(json.dumps(report,indent=2))
        finally:
            control.stop();robot.stop();vision.stop();control.thread.join(2);robot.thread.join(2);vt.join(2)
if __name__=="__main__":main()
