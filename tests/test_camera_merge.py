"""Offline merge tests: actual protocol exchange, route boundaries and preserved geometry."""
from __future__ import annotations
import copy,gzip,json,socket,tempfile,threading,time,unittest
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np
from vision_sorter.config import ROOT,DEFAULTS
from vision_sorter.sequence import compile_manifest,load_manifest,slot_pose,action_pose
from vision_sorter.control import Engine,Command,State,Snapshot,ControlServer,command_frame,decode_command
from vision_sorter.control_sim import SimulatedRobot,SyntheticSource
from vision_sorter.demo import fixtures,scene,calibration_images
from vision_sorter.vision import Classifier,Status,build_model
from vision_sorter.service import Inspector,Server,robot_exchange
from vision_sorter.scene import clearance_report

def setUpModule():
    (ROOT / "work").mkdir(exist_ok=True)


class SequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.m=load_manifest()
    def test_exact_taught_targets_and_real_pallet_transforms(self):
        m=compile_manifest();self.assertEqual(m["build_id"],self.m["build_id"])
        self.assertEqual([a["id"] for a in m["actions"]],list(range(1,58)))
        for name,p in m["pallets"].items():
            slots=[slot_pose(p,i) for i in range(p["capacity"])]
            self.assertEqual(len(slots),12 if name=="source" else 6)
            self.assertEqual(len({tuple(x[:3]) for x in slots}),len(slots))
            with self.assertRaises(ValueError):slot_pose(p,p["capacity"])
        a=m["actions"][42] # Cube approach is transformed from its old anchor into the actual slot.
        actual=action_pose(m,a)
        self.assertLess(actual[0],.5)
        self.assertGreater(a["pose"][0],.7)
        self.assertAlmostEqual(actual[2]-slot_pose(m["pallets"]["cube"],0)[2],.06635,delta=.001)
    def test_all_camera_approaches_are_present_and_inspect_is_after_picturepoint(self):
        a=self.m["actions"]
        self.assertEqual(a[22]["name"],"CamPickAppr")
        self.assertEqual(a[26]["name"],"PicturePoint")
        self.assertEqual(a[27]["kind"],"inspect")
        self.assertEqual(a[28]["name"],"CamPickExit")
        self.assertTrue(all(a[i-1]["name"]=="InspectionPAppr" for i in (19,22,33,36)))
    def test_repeated_waypoints_keep_each_original_motion_type(self):
        expected={15:"movej",16:"movel",18:"movel",19:"movej",20:"movel",22:"movel",
                  23:"movej",24:"movel",26:"movel",27:"movej",29:"movej",30:"movel",
                  32:"movel",33:"movej",34:"movel",36:"movel"}
        for step,kind in expected.items():
            with self.subTest(step=step):
                action=self.m["actions"][step-1]
                self.assertEqual(action["kind"],kind)
                self.assertTrue(action["code"].startswith(kind+"("))
        self.assertEqual(self.m["actions"][21]["source_label_occurrence"],1)
        self.assertEqual(self.m["actions"][28]["source_label_occurrence"],1)
        self.assertEqual(self.m["actions"][35]["source_label_occurrence"],3)

    def test_discard_proposal_fails_relocated_path_clearance_and_stays_disabled(self):
        r=clearance_report(self.m)
        self.assertFalse(r["proxy_checks_passed"])
        self.assertLess(r["proposal_vertical_to_schematic_paths_m"],r["margin_m"])
        self.assertFalse(r["robot_execution_enabled"])
        self.assertFalse(self.m["discard"]["commissioned"])
        script=(ROOT/"robot/camera_inspection/camera_sorter_controller.script").read_text()
        self.assertIn("global vs_discard_commissioned = False",script)
        self.assertIn("global vs_motion_commissioned = False",script)
        self.assertIn("global vs_auto_commissioned = False",script)
        self.assertIn("socket_read_ascii_float(3",script)
        self.assertIn("timeout=5.0",script)
        self.assertNotIn("digital_in[1]",script)
        self.assertIn("kill vs_worker_handle",script)
    def test_generated_urp_has_no_old_events_and_matches_cached_helper(self):
        import xml.etree.ElementTree as E
        r=E.fromstring(gzip.decompress((ROOT/"robot/camera_inspection/CameraInspectionSorter.urp").read_bytes()))
        self.assertFalse(list(r.iter("Event")))
        self.assertEqual(r.find(".//cachedContents").text,(ROOT/"robot/camera_inspection/camera_sorter_controller.script").read_text())
        self.assertEqual(len(list(r.iter("Contributed"))),len(self.m["source_gripper_nodes"]))

class DiscardImportTests(unittest.TestCase):
    def test_imported_taught_discard_stays_disabled_and_original_programs_stay_unchanged(self):
        import xml.etree.ElementTree as E
        import importlib.util
        from contextlib import redirect_stdout
        import io
        tools=ROOT/"tools";sys_path=str(tools)
        import sys
        sys.path.insert(0,sys_path)
        try:
            import build_camera_sorter as builder
            m=compile_manifest()
            with tempfile.TemporaryDirectory(dir=ROOT/"work") as temporary:
                folder=Path(temporary);source=folder/"taught.urp"
                root=E.Element("URProgram",robotSerialNumber=m["source_metadata"]["robotSerialNumber"])
                for name,position in (("DiscardApproach",m["discard"]["approach"]),("DiscardRelease",m["discard"]["release"]),("DiscardExit",m["discard"]["approach"])):
                    w=E.SubElement(root,"Waypoint",name=name)
                    E.SubElement(w,"position",pose=",".join(map(str,position)))
                source.write_bytes(gzip.compress(E.tostring(root)))
                with self.assertRaisesRegex(ValueError,"proxy clearance"):
                    builder.build(source,output_dir=folder/"unsafe_proposal")
                # Exercise the import branch with synthetic taught points that
                # clear today's relocated station. These never reach a robot.
                for waypoint in root.iter("Waypoint"):
                    position=waypoint.find("position")
                    pose=[float(v) for v in position.get("pose").split(",")]
                    pose[2]=.30 if waypoint.get("name")=="DiscardRelease" else .40
                    position.set("pose",",".join(map(str,pose)))
                source.write_bytes(gzip.compress(E.tostring(root)))
                with redirect_stdout(io.StringIO()):
                    result=builder.build(source,output_dir=folder/"generated")
                self.assertFalse(result["discard"]["commissioned"])
                self.assertFalse(result["discard"]["proposal_only"])
                text=(folder/"generated/camera_sorter_controller.script").read_text()
                self.assertIn("global vs_discard_commissioned = False",text)
                self.assertFalse(result["actions"][48]["preview_only"])
                self.assertIn("movel(p[",text.split("elif n == 49:")[1].split("elif n == 50:")[0])
                root.set("robotSerialNumber","different_robot")
                source.write_bytes(gzip.compress(E.tostring(root)))
                with self.assertRaisesRegex(ValueError,"different robot"):builder.build(source,output_dir=folder/"refused")
        finally:sys.path.remove(sys_path)

class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.m=load_manifest()
    def new(self,mode=0,discard=False):
        e=Engine(self.m,discard=discard);e.command(1,Command.ARM,1);e.command(2,Command.CAMERA if mode==2 else Command.MODE,0 if mode==2 else mode)
        self.seq=2;return e
    def send(self,e,op,arg=0):
        self.seq+=1;return e.command(self.seq,op,arg)
    def until(self,e,target,reply=(1,0)):
        for _ in range(800):
            if e.s.step==target and not e.busy:return
            if e.s.state in (State.FAULT,State.STOPPED,State.FINISHED):self.fail(str(e.s))
            self.send(e,Command.NEXT)
            if e.busy:e.complete(reply if e.active==28 else None)
        self.fail("Route failed to terminate")
    def test_twelve_objects_no_wrapping_and_correct_counters(self):
        e=self.new(mode=1)
        seen=[]
        for _ in range(800):
            if e.s.state==State.FINISHED:break
            if not e.busy:e.start()
            seen.append(e.active)
            e.complete((1,0) if e.s.fed<=6 else (2,0))
        self.assertEqual((e.s.fed,e.s.cylinder,e.s.cube,e.s.discard),(12,6,6,0))
        self.assertEqual(seen.count(12),12);self.assertEqual(seen.count(55),12)
        self.assertFalse(e.start())
    def test_seventh_same_class_holds_at_picturepoint(self):
        e=self.new(mode=1)
        for _ in range(600):
            if e.s.state==State.FAULT:break
            e.start();e.complete((1,0))
        self.assertEqual((e.s.cylinder,e.s.fed,e.s.reason,e.s.load),(6,7,14,2))
        self.assertEqual(e.s.step,28)
    def test_unknown_discard_only_when_taught(self):
        for enabled in (False,True):
            e=self.new(discard=enabled);self.until(e,28)
            self.send(e,Command.NEXT);e.complete((0,10))
            if enabled:
                self.until(e,55);self.send(e,Command.NEXT);e.complete()
                self.assertEqual((e.s.discard,e.s.cylinder,e.s.cube),(1,0,0))
            else:
                self.assertEqual((e.s.state,e.s.step,e.s.load),(State.FAULT,28,2))
    def test_all_other_failed_inspections_hold_without_camera_return(self):
        for status in range(1,10):
            e=self.new(discard=True);self.until(e,28)
            self.send(e,Command.NEXT);e.complete((0,status))
            self.assertEqual((e.s.state,e.s.step,e.s.load),(State.FAULT,28,2))
            self.assertEqual(e.s.discard,0)
    def test_camera_hold_inspection_and_done_returns_without_regrasp(self):
        e=self.new(mode=2);self.until(e,56)
        self.assertEqual(e.s.load,2);self.assertFalse(e.should_run())
        self.send(e,Command.INSPECT);e.complete((0,7))
        self.assertEqual((e.s.step,e.s.state),(56,State.READY))
        self.send(e,Command.DONE);seen=[]
        while e.should_run():
            e.start();seen.append(e.active);e.complete()
        self.assertEqual(seen,[29,30,31,32,57,55])
        self.assertEqual((e.s.state,e.s.load,e.s.fed,e.s.cylinder),(State.FINISHED,0,0,0))
    def test_camera_goto_preserves_grip_barrier_and_cannot_cross_live_hold(self):
        e=self.new(mode=2)
        self.assertFalse(self.send(e,Command.GOTO,55))
        self.assertTrue(self.send(e,Command.GOTO,27));e.complete()
        while e.should_run():e.start();e.complete()
        self.assertEqual(e.s.step,25)
        self.send(e,Command.NEXT);e.complete()
        while e.should_run():e.start();e.complete()
        self.assertEqual((e.s.step,e.s.load),(56,2))
        self.assertFalse(self.send(e,Command.GOTO,29))

    def test_safe_previous_replays_only_the_last_motion(self):
        e=self.new();self.send(e,Command.NEXT);e.complete()
        at=e.position[:]
        self.send(e,Command.PREVIOUS);self.assertTrue(e.busy);e.complete()
        self.assertEqual(e.s.step,1);self.assertEqual(e.position,self.m["home"]["pose"])
        self.assertFalse(self.send(e,Command.PREVIOUS))
        self.send(e,Command.NEXT);e.complete()
        self.assertEqual(e.position,at)
        self.until(e,4) # Gripper opening is complete; it cannot be undone.
        self.assertFalse(self.send(e,Command.PREVIOUS))
    def test_goto_keeps_grip_checkpoints_and_cannot_choose_a_pallet_early(self):
        e=self.new();self.assertFalse(self.send(e,Command.GOTO,43))
        self.assertTrue(self.send(e,Command.GOTO,9));e.complete()
        while e.should_run():e.start();e.complete()
        self.assertEqual(e.s.step,3)
        self.send(e,Command.NEXT);e.complete()
        while e.should_run():e.start();e.complete()
        self.assertEqual(e.s.step,7)
    def test_rejected_done_does_not_change_batch_or_release_object(self):
        e=self.new();self.until(e,8)
        self.assertEqual(e.s.load,1)
        self.assertFalse(self.send(e,Command.DONE))
        self.assertFalse(e.finishing);self.assertEqual(e.s.load,1);self.assertEqual(e.s.step,8)
    def test_stop_during_action_latches_and_blocks_all_resume(self):
        e=self.new();self.send(e,Command.NEXT)
        self.assertTrue(e.busy);self.send(e,Command.STOP)
        self.assertEqual(e.s.state,State.STOPPED)
        self.assertFalse(self.send(e,Command.NEXT))
        self.assertFalse(self.send(e,Command.DONE))
    def test_duplicates_and_initial_guard(self):
        e=Engine(self.m,motion=False)
        e.command(1,Command.ARM,1);self.assertFalse(e.command(2,Command.MODE,0))
        self.assertEqual(e.s.step,0)
        e=self.new();self.send(e,Command.NEXT);e.complete();last=e.s.last
        self.assertFalse(e.command(self.seq,Command.NEXT));self.assertEqual(e.s.last,last)

class VisionMergeTests(unittest.TestCase):
    def test_black_silhouette_and_background_rejection_from_real_reference(self):
        c=copy.deepcopy(DEFAULTS);c["vision"].update(mode="hsv_or_dark",dark_value_max=50)
        image=cv2.imread(str(ROOT/"reference/pendant_export_2026-11-17/photos/WIN_20261117_11_37_00_Pro.jpg"))
        mask=Classifier(c,model={}).extract(image).mask
        self.assertGreater(np.mean(mask[650:770,830:960]>0),.99)
        self.assertLess(np.mean(mask[200:800,50:270]>0),.01)
    def test_unknown_status_requires_two_valid_unknown_frames(self):
        c,m=fixtures()
        for kinds,expected in ((["triangle","triangle"],10),(["empty","triangle"],2),(["triangle","cube"],0)):
            class Source:
                def __init__(self):self.i=0
                def capture(self,*args):
                    kind=kinds[min(self.i,1)];self.i+=1;return scene(kind)
            with tempfile.TemporaryDirectory(dir=ROOT/"work") as folder:
                reply=Inspector(c,Source(),Classifier(c,m),run_dir=Path(folder)).inspect(17,"test")
                self.assertEqual(reply.status,expected)
                if expected:self.assertEqual(reply.class_code,0)
    def test_new_mask_settings_invalidate_old_calibration(self):
        c,m=fixtures();c["vision"]["dark_value_max"]=45
        self.assertIsNone(Classifier(c,m).model)

class ControlNetworkTests(unittest.TestCase):
    def wait(self,predicate,seconds=4):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            if predicate():return
            time.sleep(.02)
        self.fail("Timed out waiting for protocol state")
    def test_real_control_socket_camera_wait_and_stop_with_no_camera(self):
        c,m=fixtures();c["network"]["port"]=0
        with tempfile.TemporaryDirectory(dir=ROOT/"work") as folder,patch("cv2.VideoCapture",side_effect=AssertionError("Hardware forbidden")):
            source=SyntheticSource();inspector=Inspector(c,source,Classifier(c,m),run_dir=Path(folder))
            vision=Server(c,inspector);vt=threading.Thread(target=vision.serve_forever,daemon=True);vt.start()
            self.assertTrue(vision.ready.wait(2))
            manifest=load_manifest();control=ControlServer("127.0.0.1",0,manifest["build_id"]);control.start()
            robot=SimulatedRobot(manifest,control.address,vision.address,delay=.04);robot.start()
            try:
                self.wait(lambda:control.connected)
                def send(op,arg=0):
                    self.wait(lambda:not control.action_pending)
                    control.send(op,arg);self.wait(lambda:not control.action_pending)
                send(Command.ARM,1);send(Command.CAMERA)
                for step in range(23,28):
                    send(Command.NEXT)
                self.wait(lambda:control.latest.step==56)
                self.assertEqual(control.latest.load,2)
                send(Command.INSPECT)
                self.assertEqual(control.latest.step,56)
                self.assertEqual(control.latest.shape,1)
                send(Command.DONE)
                self.wait(lambda:control.latest.state==State.FINISHED)
                self.assertEqual(control.latest.load,0)
            finally:
                control.stop();robot.stop();vision.stop();vt.join(2)
                if robot.thread:robot.thread.join(2)
                control.thread.join(2)
            self.assertIsNone(robot.error)
    def test_stop_preempts_an_active_motion_over_the_control_socket(self):
        manifest=load_manifest();server=ControlServer("127.0.0.1",0,manifest["build_id"]);server.start()
        robot=SimulatedRobot(manifest,server.address,("127.0.0.1",9),delay=.7);robot.start()
        try:
            self.wait(lambda:server.connected)
            for op,arg in ((Command.ARM,1),(Command.MODE,0)):
                server.send(op,arg);self.wait(lambda:not server.action_pending)
            server.send(Command.NEXT);self.wait(lambda:server.latest.state==State.BUSY)
            server.send(Command.STOP)
            self.wait(lambda:server.latest.state==State.STOPPED)
            self.assertEqual(server.latest.last,0)
            time.sleep(.8)
            self.assertEqual(robot.engine.s.state,State.STOPPED)
            self.assertEqual(robot.engine.s.last,0)
        finally:
            server.stop();robot.stop();server.thread.join(2);robot.thread.join(2)
    def test_missing_heartbeat_latches_a_robot_fault(self):
        manifest=load_manifest()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1",0));listener.listen(1)
            robot=SimulatedRobot(manifest,listener.getsockname(),("127.0.0.1",9));robot.start()
            client,_=listener.accept()
            with client:
                client.settimeout(1);client.recv(256)
                self.wait(lambda:robot.engine.s.state==State.FAULT,seconds=3)
                self.assertEqual(robot.engine.s.reason,142)
            robot.stop();robot.thread.join(2)
    def test_sensor_clearance_cannot_override_a_stop(self):
        from vision_sorter.control import Conveyor
        belt=Conveyor()
        self.assertTrue(belt.update(False,True,.1))
        self.assertTrue(belt.update(True,True,.5))
        self.assertFalse(belt.update(True,True,.6))
        self.assertTrue(belt.update(False,True,.01))
        self.assertFalse(belt.update(False,False,.01))
        self.assertFalse(belt.update(True,False,2))

    def test_bad_build_id_and_partial_hello_are_rejected(self):
        server=ControlServer("127.0.0.1",0,"expected");server.start()
        try:
            with socket.create_connection(server.address,timeout=2) as sock:
                sock.sendall(b"HELLO 1 wrong\n");sock.settimeout(2)
                self.assertEqual(sock.recv(1),b"")
            self.assertFalse(server.connected)
        finally:server.stop();server.thread.join(2)
    def test_frame_validation_and_integer_valued_robot_floats(self):
        self.assertEqual(decode_command(command_frame(17,Command.GOTO,27)),(17,Command.GOTO,27))
        with self.assertRaises(ValueError):decode_command(b"bad")
        s=Snapshot(step=27,load=2)
        frame=s.encode().replace(b",2,",b",2.0,")
        self.assertEqual(Snapshot.decode(frame).step,27)
        with self.assertRaises(ValueError):Snapshot.decode(b"(1,2)\n")
    def test_simulator_cannot_connect_to_robot_network(self):
        with self.assertRaises(ValueError):
            SimulatedRobot(load_manifest(),("192.168.10.2",50001),("127.0.0.1",50000))

if __name__=="__main__":unittest.main()
