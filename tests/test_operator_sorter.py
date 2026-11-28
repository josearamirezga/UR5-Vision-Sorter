"""Operator lifecycle, fixed routes, generated package and two-socket integration."""
from pathlib import Path
import gzip
import json
import re
import socket
import tempfile
import threading
import time
import unittest
import xml.etree.ElementTree as ET
from vision_sorter.config import ROOT, load
from vision_sorter.operator_control import OperatorServer, Report, operator_manifest
from vision_sorter.operator_flow import Op, Phase, DROP, HOME
from vision_sorter.operator_routes import catalog, routes, slot_action
from vision_sorter.operator_sim import SimFlow, OperatorRobot
from vision_sorter.protocol import Reply
from vision_sorter.service import Server
from test_urscript_compatibility import external_calls


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.m=operator_manifest()
        self.flow=SimFlow(self.m)

    def advance(self,flow,status=0):
        flow.clock+=.1
        flow.sensor=int(flow.step==13)
        flow.belt=int(flow.phase==1 and flow.conveyor_armed and not flow.sensor and flow.step!=28)
        if flow.busy:
            reply=Reply(flow.request,0 if status else 1 if flow.fed<=6 else 2,status)
            flow.complete(reply)
        flow.dispatch()

    def reach(self,condition,flow=None,status=0):
        flow=flow or self.flow
        for _ in range(2000):
            if condition(flow):
                return
            self.advance(flow,status)
        self.fail(str(flow.s))

    def test_two_batches_and_every_boundary_stop(self):
        f=self.flow
        boundaries={}
        for expected_requests in (12,24):
            f.command(Op.START,1)
            for _ in range(1800):
                self.advance(f)
                if f.phase==1 and f.busy and f.active!=28:
                    boundaries[f.active]=vars(f).copy()
                if f.phase==Phase.COMPLETE:
                    break
            self.assertEqual((f.phase,f.cyl,f.cube,f.load,f.request,f.cursor),(7,6,6,0,expected_requests,1))
        for n,saved in boundaries.items():
            with self.subTest(step=n):
                trial=SimFlow(self.m)
                vars(trial).update(saved)
                trial.command(Op.PAUSE,0)
                self.reach(lambda e:e.phase==3,trial)
                self.assertEqual(trial.belt,0)
                counts=trial.cyl,trial.cube
                trial.command(Op.END,1)
                performed=[]
                while trial.phase==Phase.RETURNING and len(performed)<15:
                    self.advance(trial)
                    if trial.busy:
                        performed.append(trial.active)
                self.assertEqual(trial.phase,7)
                self.assertEqual(trial.load,0)
                self.assertEqual((trial.cyl,trial.cube),counts)
                self.assertEqual(performed[-1],HOME)
                if n in (25,26,27,29,30):
                    self.assertIn(31,performed)
                    self.assertNotIn(DROP,performed)

    def test_operator_retry_and_real_faults(self):
        for status in (1,2,4,9,10,3,5,6,7,8):
            with self.subTest(status=status):
                f=SimFlow(self.m)
                f.command(Op.START,1)
                self.reach(lambda e:e.busy and e.active==28,f)
                self.advance(f,status)
                if status in (3,5,6,7,8):
                    self.assertEqual((f.phase,f.load,f.shape),(9,2,0))
                    continue
                self.reach(lambda e:e.phase==Phase.RETRY,f)
                self.assertEqual((f.load,f.belt,f.step,f.cyl,f.cube,f.request),(2,0,28,0,0,1))
                for op in (Op.CONTINUE,Op.VISIT,Op.START):
                    f.command(op,1)
                    self.assertEqual(f.phase,Phase.RETRY)
                f.command(Op.RETRY,1)
                self.reach(lambda e:e.phase==Phase.RETRY,f,status)
                self.assertEqual(f.request,2)
                f.command(Op.RETRY,1)
                self.reach(lambda e:e.last==28,f)
                self.assertEqual((f.request,f.shape,f.step),(3,1,29))

    def test_sensor_wait_keeps_time_and_pause_latches_inspection(self):
        f=self.flow
        f.command(Op.START,1)
        self.reach(lambda e:e.step==13)
        f.clock+=17
        f.command(Op.PAUSE,0)
        f.belt=0
        f.dispatch()
        self.assertEqual(f.phase,3)
        f.clock+=300
        f.command(Op.CONTINUE,0)
        f.sensor=0
        f.clock+=12
        f.dispatch()
        self.assertEqual(f.phase,1)
        f.clock+=2
        f.dispatch()
        self.assertEqual((f.phase,f.reason),(9,130))
        f=SimFlow(self.m)
        f.command(Op.START,1)
        self.reach(lambda e:e.busy and e.active==28,f)
        f.command(Op.PAUSE,0)
        self.reach(lambda e:e.phase==3,f)
        self.assertEqual((f.step,f.shape,f.load),(29,1,2))
        f.command(Op.VISIT,1)
        self.assertEqual(f.phase,3)
        f.command(Op.CONTINUE,0)
        self.reach(lambda e:e.cyl==1,f)
        self.assertEqual(f.request,1)

    def test_catalog_and_approach_only_manual_routes(self):
        f=self.flow
        poses=catalog(self.m)
        for i,p in enumerate(poses,1):
            if p.low:
                f.command(Op.VISIT,i)
                self.assertEqual(f.phase,0)
                self.assertEqual(f.reason,10)
            previous=f.cursor
            f.command(Op.VISIT,i+1000*p.low)
            seen=[]
            while f.phase==5:
                self.advance(f)
                if f.busy:
                    seen.append(f.active)
            self.assertEqual(tuple(seen),poses[previous-1].leave+p.enter)
            self.assertEqual((f.cursor,f.load,f.fed,f.cyl,f.cube,f.request),(i,0,0,0,0,0))
            for action in seen:
                if action==HOME:
                    continue
                if action>=1000:
                    action=(action-1000)//16
                self.assertIn(f.actions[action]["kind"],("movej","movel"))
                self.assertNotIn(action,(24,30))
        self.assertEqual(sum(p.low for p in poses),27)
        f.command(Op.START,1)
        self.reach(lambda e:e.phase==1)
        self.assertEqual((f.cursor,f.step),(1,1))

    def test_next_visits_every_listed_pose_from_its_predecessor(self):
        f=self.flow
        poses=catalog(self.m)
        observed={}
        for target,p in enumerate(poses[1:],2):
            with self.subTest(pose=p.name):
                f.command(Op.NEXT,target+1000*p.low)
                seen=[]
                while f.phase==Phase.VISITING and len(seen)<10:
                    self.advance(f)
                    if f.busy:
                        seen.append(f.active)
                self.assertEqual((f.phase,f.cursor),(Phase.IDLE,target))
                self.assertTrue(seen)
                self.assertEqual(seen[-1],p.enter[-1])
                self.assertNotIn(HOME,seen)
                for leg in seen:
                    action=(leg-1000)//16 if leg>=1000 else leg
                    self.assertIn(f.actions[action]["kind"],("movej","movel"))
                    self.assertNotIn(action,(24,30))
                self.assertEqual((f.load,f.fed,f.cyl,f.cube,f.request,f.belt),(0,0,0,0,0,0))
                observed[p.name]=seen
        self.assertEqual(observed["Source 01 · slot"],[slot_action(5,0)])
        self.assertEqual(observed["Source 01 · exit"],[slot_action(8,0)])
        self.assertEqual(observed["Source 02 · approach"],[slot_action(4,1)])
        self.assertEqual(observed["Source 05 · approach"],[1,slot_action(4,4)])
        self.assertEqual(observed["CamPickAppr · camera dock"],[22,23])
        self.assertEqual(observed["Pallet transit · Punto_de_paso_9"],[29,57,55])
        self.assertEqual(observed["Cylinder 01 · approach"],[19,slot_action(37,0)])
        self.assertEqual(observed["Cube 01 · approach"],[55,19,slot_action(43,0)])
        f.command(Op.NEXT,len(poses)+1)
        self.assertEqual((f.phase,f.cursor,f.reason),(Phase.IDLE,len(poses),10))

    def test_next_rejects_stale_targets_unconfirmed_low_poses_and_active_batches(self):
        f=self.flow
        f.cursor=3
        for target in (3,1007,4):
            f.command(Op.NEXT,target)
            self.assertEqual((f.phase,f.cursor,f.reason),(Phase.IDLE,3,10))
        for phase in (Phase.RUNNING,Phase.PAUSED,Phase.RETRY,Phase.VISITING):
            f.phase=phase
            f.command(Op.NEXT,1004)
            self.assertEqual((f.phase,f.cursor,f.reason),(phase,3,3))
        f.phase=Phase.IDLE
        f.command(Op.NEXT,1004)
        self.assertEqual(f.phase,Phase.VISITING)
        for _ in range(3):
            self.advance(f)
        self.assertEqual((f.phase,f.cursor),(Phase.IDLE,4))
        f.command(Op.NEXT,1004)
        self.assertEqual((f.phase,f.cursor,f.reason),(Phase.IDLE,4,10))

    def test_previous_walks_the_entire_list_after_a_skip(self):
        f=self.flow
        poses=catalog(self.m)
        f.command(Op.VISIT,len(poses))
        self.reach(lambda e:e.phase==Phase.IDLE)
        observed={}
        for target in range(len(poses)-1,0,-1):
            origin=poses[target]
            dest=poses[target-1]
            with self.subTest(origin=origin.name, destination=dest.name):
                f.command(Op.PREVIOUS,target+1000*dest.low)
                self.assertEqual(f.phase,Phase.VISITING)
                seen=[]
                while f.phase==Phase.VISITING and len(seen)<10:
                    self.advance(f)
                    if f.busy:
                        seen.append(f.active)
                self.assertEqual((f.phase,f.cursor),(Phase.IDLE,target))
                self.assertEqual(seen[-1],dest.enter[-1] if dest.enter else HOME)
                self.assertEqual(seen.count(HOME),int(target==1))
                for leg in seen:
                    if leg==HOME:
                        continue
                    action=(leg-1000)//16 if leg>=1000 else leg
                    self.assertIn(f.actions[action]["kind"],("movej","movel"))
                    self.assertNotIn(action,(24,30))
                self.assertEqual((f.load,f.fed,f.cyl,f.cube,f.request,f.belt),(0,0,0,0,0,0))
                observed[origin.name]=seen
        self.assertEqual(observed["Source 02 · approach"],[slot_action(8,0)])
        self.assertEqual(observed["Source 01 · exit"],[slot_action(5,0)])
        self.assertEqual(observed["Source 01 · slot"],[slot_action(4,0)])
        self.assertEqual(observed["Source 05 · approach"],[1,slot_action(4,3),slot_action(8,3)])
        self.assertEqual(observed["Conveyor feed approach · Punto_de_paso_2"],[1,slot_action(4,11),slot_action(8,11)])
        self.assertEqual(observed["Conveyor feed · Punto_de_paso_4"],[12,9])
        self.assertEqual(observed["Conveyor pickup · Punto_de_paso_1"],[18,15])
        self.assertEqual(observed["InspectionPick"],[22,19])
        self.assertEqual(observed["CamPickAppr · camera dock"],[19,20])
        self.assertEqual(observed["Pallet transit · Punto_de_paso_9"],[57,29,27])
        self.assertEqual(observed["Cube 01 · approach"],[55,19,slot_action(37,5),slot_action(42,5)])
        self.assertEqual(observed["Pick_Approach"],[HOME])
        f.command(Op.PREVIOUS,0)
        self.assertEqual((f.phase,f.cursor,f.reason),(Phase.IDLE,1,10))

    def test_previous_checks_direction_occupancy_and_mode_before_moving(self):
        f=self.flow
        f.cursor=5
        for target in (5,6,1001,4):
            f.command(Op.PREVIOUS,target)
            self.assertEqual((f.phase,f.cursor,f.reason),(Phase.IDLE,5,10))
        for phase in (Phase.RUNNING,Phase.PAUSING,Phase.PAUSED,Phase.RETRY,Phase.VISITING):
            f.phase=phase
            f.command(Op.PREVIOUS,1004)
            self.assertEqual((f.phase,f.cursor,f.reason),(phase,5,3))
        f.phase=Phase.COMPLETE
        f.command(Op.PREVIOUS,1004)
        self.reach(lambda e:e.phase==Phase.IDLE)
        self.assertEqual(f.cursor,4)
        f.command(Op.PREVIOUS,1004)
        self.assertEqual((f.phase,f.cursor,f.reason),(Phase.IDLE,4,10))

    def test_stale_reply_and_immediate_stop_never_home(self):
        f=self.flow
        f.command(Op.START,1)
        self.reach(lambda e:e.busy and e.active==28)
        f.complete(Reply(f.request+1,1,0))
        self.assertEqual((f.phase,f.reason,f.load,f.cyl),(9,122,2,0))
        for op in (Op.END,Op.START,Op.RETRY,Op.VISIT):
            f.command(op,1)
            f.dispatch()
            self.assertFalse(f.busy)
        f=SimFlow(self.m)
        f.command(Op.START,1)
        self.reach(lambda e:e.load==2,f)
        f.command(Op.STOP,0)
        self.assertEqual((f.phase,f.load,f.belt),(8,2,0))

    def test_urp_contents_and_native_nodes(self):
        folder=ROOT/"robot/PalletSort_Operator"
        old=ROOT/"robot/PalletSort_45mm"
        tree=ET.fromstring(gzip.decompress((folder/"PalletSort_Operator.urp").read_bytes()))
        base=ET.fromstring(gzip.decompress((old/"PalletSort_45mm.urp").read_bytes()))
        script=(folder/"operator_controller.script").read_text()
        self.assertEqual(tree.get("lastSavedIn"),"3.15.8.106339")
        self.assertEqual(tree.find(".//Script/file").text,"operator_controller.script")
        self.assertEqual(tree.find(".//Script/cachedContents").text,script)
        baseline=(old/"pallet_45mm.script").read_text()
        self.assertFalse(external_calls(script)-external_calls(baseline))
        normalize=lambda text: re.sub(r"\n\s*\n","\n",text)
        action=r"^def vs_run_action\(n\):.*?^end$"
        self.assertEqual(re.search(action,script,re.M|re.S)[0],
                         re.search(action,normalize(baseline),re.M|re.S)[0])
        self.assertIn("global vs_motion_commissioned = True",script)
        self.assertIn("global vs_auto_commissioned = True",script)
        self.assertIn("global vs_discard_commissioned = False",script)
        self.assertIn("reply[1] != vs_request",script)
        self.assertIn("HELLO 2 "+self.m["build_id"],script)
        self.assertIn("frame[2] > 9",script)
        release=json.loads((folder/"release.json").read_text())
        name=release["pendant_package"]
        package=folder.parent/name
        urp=ET.fromstring(gzip.decompress((package/(name+".urp")).read_bytes()))
        helper=urp.findtext(".//Script/file")
        self.assertIn(self.m["build_id"][:8],name)
        self.assertIn(self.m["build_id"][:8],helper)
        self.assertEqual(urp.get("name"),name)
        self.assertEqual(urp.findtext(".//Script/cachedContents"),script)
        self.assertEqual((package/helper).read_text(),script)
        for companion in ("default.installation","default.variables"):
            self.assertEqual((package/companion).read_bytes(),(old/companion).read_bytes())
        for name in ("default.installation","default.variables"):
            self.assertEqual((folder/name).read_bytes(),(old/name).read_bytes())
        self.assertEqual([ET.tostring(n) for n in tree.iter("Contributed")],
                         [ET.tostring(n) for n in base.iter("Contributed")])


class SessionTests(unittest.TestCase):
    def wait(self,cond,timeout=12):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            if cond():
                return
            time.sleep(.01)
        self.fail("Timed out waiting for robot state")

    def test_two_batches_same_sockets_and_pendant_replay(self):
        m=operator_manifest()
        config=load()
        config["network"].update(host="127.0.0.1",port=0)
        inspections=[]
        class Inspection:
            def inspect(self,r,cid):
                inspections.append((r,cid))
                return Reply(r,1 if (r-1)%12<6 else 2,0)
        vision=Server(config,Inspection())
        vt=threading.Thread(target=vision.serve_forever,daemon=True)
        vt.start()
        self.assertTrue(vision.ready.wait(2))
        control=OperatorServer("127.0.0.1",0,m["build_id"])
        control.start()
        robot=None
        try:
            with socket.create_connection(control.address) as wrong:
                wrong.sendall(b"HELLO 1 477e364c606a38a7\n")
                self.wait(lambda:bool(control.events))
            robot=OperatorRobot(m,control.address,vision.address,delay=0)
            robot.start()
            self.wait(lambda:control.connected and control.latest.sequence)
            client=control.client
            for last_request in (12,24):
                control.send(Op.START,1)
                self.wait(lambda:control.latest.phase==1)
                self.wait(lambda:control.latest.phase==7)
                self.assertEqual((control.latest.cylinder,control.latest.cube,control.latest.request_id),(6,6,last_request))
                self.assertIs(control.client,client)
            self.assertEqual([row[0] for row in inspections],list(range(1,25)))
            self.assertEqual(len(set(row[1] for row in inspections)),1)
            robot.stop()
            robot.thread.join(2)
            self.wait(lambda:not control.connected)
            robot=OperatorRobot(m,control.address,vision.address,delay=0)
            robot.start()
            self.wait(lambda:control.connected and control.latest.sequence)
            self.assertIsNot(control.client,client)
            self.assertEqual((control.latest.phase,control.latest.step,control.latest.fed),(0,0,0))
            with self.assertRaises(ConnectionError):
                control.send(Op.START,1,client=client)
        finally:
            control.stop()
            if robot:
                robot.stop()
                robot.thread.join(3)
            vision.stop()
            vt.join(3)
            control.thread.join(3)
