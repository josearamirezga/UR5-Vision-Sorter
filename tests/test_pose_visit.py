"""A pose visit is a motion-only excursion, including in the pendant package."""
import gzip
import socket
import time
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import Mock, patch

from vision_sorter.config import ROOT
from vision_sorter.control import Command, ControlServer, Engine, Snapshot, State, decode_command
from vision_sorter.gui import Application
from vision_sorter.pose_visit import PATHS, SAME_POSE, script_worker
from vision_sorter.sequence import load_manifest, action_pose


class VisitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest=load_manifest()

    def engine(self,mode=0):
        e=Engine(self.manifest)
        e.command(1,Command.ARM,1)
        e.command(2,Command.CAMERA if mode==2 else Command.MODE,1 if mode==1 else 0)
        return e

    def command(self,e,op,arg=0):
        return e.command(e.s.sequence+1,op,arg)

    def test_every_published_path_only_executes_taught_motion(self):
        actions=self.manifest["actions"]
        for (_,target),legs in PATHS.items():
            for leg in legs:
                a=actions[leg-1]
                self.assertIn(a["kind"],("movel","movej"))
                self.assertFalse(a.get("preview_only"))
                self.assertTrue(a["code"].startswith(("movel(","movej(")))
            self.assertEqual(actions[target-1]["pose"],actions[legs[-1]-1]["pose"])
        for aliases in SAME_POSE:
            self.assertEqual(len({tuple(actions[i-1]["joints"]) for i in aliases}),1)

    def test_outbound_hold_reverse_and_explicit_resume(self):
        e=self.engine()
        start=list(e.position)
        self.assertTrue(self.command(e,Command.VISIT,27))
        forward=[]
        while e.busy:
            forward.append(e.active);e.complete()
        self.assertEqual(forward,[23,29,27])
        self.assertEqual(e.position,self.manifest["actions"][26]["pose"])
        self.assertEqual((e.s.step,e.s.last,e.s.load,e.s.request_id,e.s.visit),(1,0,0,0,27))
        for op,arg in ((Command.NEXT,0),(Command.DONE,0),(Command.INSPECT,0),(Command.VISIT,23),
                       (Command.PREVIOUS,0),(Command.MODE,1),(Command.RETURN_VISIT,29)):
            self.assertFalse(self.command(e,op,arg))
            self.assertFalse(e.should_run())
        self.assertTrue(self.command(e,Command.RETURN_VISIT,27))
        back=[]
        while e.busy:
            back.append(e.active);e.complete()
        self.assertEqual(back,forward[::-1])
        self.assertEqual(e.position,start)
        self.assertEqual((e.s.step,e.s.last,e.s.fed,e.s.cube,e.s.cylinder,e.s.visit),(1,0,0,0,0,0))
        self.assertFalse(e.should_run())
        self.assertFalse(self.command(e,Command.RETURN_VISIT,27))
        self.assertFalse(e.busy)
        self.assertTrue(self.command(e,Command.NEXT))
        self.assertEqual(e.active,1)

    def test_illegal_states_and_preemption(self):
        for target in (0,3,13,28,49,56,99,43):
            e=self.engine()
            self.assertFalse(self.command(e,Command.VISIT,target))
            self.assertFalse(e.busy)
        self.assertFalse(self.command(self.engine(1),Command.VISIT,27))
        for phase in ("out","hold","return"):
            e=self.engine()
            self.command(e,Command.VISIT,27)
            if phase!="out":
                while e.busy:e.complete()
            if phase=="return":self.command(e,Command.RETURN_VISIT,27)
            self.command(e,Command.STOP)
            self.assertEqual((e.s.state,e.s.visit,e.busy),(State.STOPPED,0,False))
            self.assertFalse(self.command(e,Command.RETURN_VISIT,27))
            self.assertFalse(e.should_run())

    def test_loaded_camera_and_sorted_pallet_visits_keep_process_state(self):
        e=self.engine(2)
        for _ in (23,24,25):
            self.command(e,Command.NEXT);e.complete()
        origin=list(e.position)
        self.command(e,Command.VISIT,27)
        while e.busy:e.complete()
        self.command(e,Command.RETURN_VISIT,27)
        while e.busy:e.complete()
        self.assertEqual((e.s.step,e.s.last,e.s.load,e.s.request_id,e.position),(26,25,2,0,origin))

        e=self.engine();e.s.step=36;e.s.last=35;e.s.load=1;e.route=e.s.shape=2;e.s.cube=2;e.s.fed=3
        self.assertFalse(self.command(e,Command.VISIT,38))
        self.assertTrue(self.command(e,Command.VISIT,44))
        while e.busy:e.complete()
        self.assertEqual(e.position,action_pose(self.manifest,e.actions[44],{"cube":2}))
        self.command(e,Command.RETURN_VISIT,44)
        while e.busy:e.complete()
        self.assertEqual((e.s.step,e.s.last,e.s.load,e.s.cube,e.s.fed,e.s.shape),(36,35,1,2,3,2))
        e.s.cube=6
        self.assertFalse(self.command(e,Command.VISIT,44))

    def test_generated_delivery_and_return_worker(self):
        folder=ROOT/"robot/PoseVisit"
        tree=ET.fromstring(gzip.decompress((folder/"PoseVisit.urp").read_bytes()))
        helper=(folder/"pose_visit_ctrl.script").read_text(encoding="utf8")
        node=tree.find(".//Script[@type='File']")
        self.assertEqual(tree.get("name"),"PoseVisit")
        self.assertEqual(node.findtext("file"),"pose_visit_ctrl.script")
        self.assertEqual(node.findtext("cachedContents"),helper)
        self.assertIn("def vs_pose_visit_main():",helper)
        self.assertIn(self.manifest["build_id"],helper)
        self.assertIn(script_worker(),helper)
        for f in ("default.installation","default.variables"):
            self.assertEqual((folder/f).read_bytes(),(ROOT/"robot/camera_inspection"/f).read_bytes())
        section=helper.split("def vs_finish_action():",1)[1]
        self.assertLess(section.index("if vs_visit != 0"),section.index("if vs_active == 12"))

    def test_relocated_station_rejects_previous_coordinate_builds(self):
        ctrl=ControlServer("127.0.0.1",0,self.manifest["build_id"],legacy_build_id=self.manifest.get("legacy_build_id"))
        ctrl.start()
        try:
            for old in ("be07e8a916ff85c7","c49024180dada997"):
                with socket.create_connection(ctrl.address,2) as sock:
                    sock.settimeout(2)
                    sock.sendall(f"HELLO 1 {old}\n".encode())
                    self.assertEqual(sock.recv(1),b"")
        finally:
            ctrl.stop();ctrl.thread.join(2)

    def test_existing_be07_session_accepts_original_commands_only(self):
        # The formerly compatible pair still exercises the legacy wire protocol.
        ctrl=ControlServer("127.0.0.1",0,"c49024180dada997",legacy_build_id="be07e8a916ff85c7")
        ctrl.start()
        try:
            with socket.create_connection(ctrl.address,2) as sock:
                sock.settimeout(2);sock.sendall(b"HELLO 1 be07e8a916ff85c7\n")
                stream=sock.makefile("rb")
                with stream:
                    seq,op,_=decode_command(stream.read(12))
                    self.assertEqual(op,Command.PING)
                    data=[seq]+[0]*13
                    sock.sendall(("("+",".join(map(str,data))+")\n").encode())
                    end=time.monotonic()+2
                    while ctrl.latest.sequence!=seq and time.monotonic()<end:time.sleep(.005)
                    self.assertEqual((ctrl.latest.sequence,ctrl.latest.visit_group),(seq,0))
                    with self.assertRaisesRegex(ValueError,"PoseVisit"):
                        ctrl.send(Command.VISIT,27)
                    ctrl.send(Command.ARM,1)
                    while True:
                        _,op,arg=decode_command(stream.read(12))
                        if op!=Command.PING:break
                    self.assertEqual((op,arg),(Command.ARM,1))
        finally:
            ctrl.stop();ctrl.thread.join(2)

    def test_modal_rechecks_the_session_before_sending(self):
        a=Application.__new__(Application)
        a.live=True;a.manifest=self.manifest;a.tree=Mock()
        a.tree.selection.return_value=("27",)
        a.controller=Mock(connected=True,action_pending=False,client=object(),latest=Snapshot(step=1,visit_group=58))
        def replace_client(*args,**kwargs):
            a.controller.client=object()
            return True
        with patch("tkinter.messagebox.askokcancel",side_effect=replace_client):
            with self.assertRaisesRegex(ValueError,"changed"):
                a.request_visit()
        a.controller.send.assert_not_called()
