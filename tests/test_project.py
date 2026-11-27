"""Hardware-free behavioral tests. All temporary artifacts stay under project/work."""
from __future__ import annotations
import copy
import gzip
import importlib.util
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from vision_sorter.camera import Camera, CameraError
from vision_sorter.config import ROOT, DEFAULTS, load, project_path
from vision_sorter.demo import fixtures, scene, calibration_images
from vision_sorter.protocol import Reply, decode_reply, parse_request
from vision_sorter.service import Inspector, Server, robot_exchange
from vision_sorter.vision import Classifier, Status, build_model

class ProjectCase(unittest.TestCase):
    def setUp(self):
        (ROOT/"work").mkdir(exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(prefix="test_",dir=ROOT/"work")
        self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)
        self.config,self.model=fixtures()
        self.classifier=Classifier(self.config,self.model)

    def start_server(self,inspector):
        config=copy.deepcopy(self.config)
        config["network"]["port"]=0
        config["network"]["partial_request_timeout_s"]=0.1
        server=Server(config,inspector)
        worker=threading.Thread(target=server.serve_forever,daemon=True)
        worker.start()
        self.assertTrue(server.ready.wait(2))
        self.assertIsNone(server.error)
        def cleanup():
            server.stop()
            worker.join(2)
            self.assertFalse(worker.is_alive(),"Server did not shut down")
        self.addCleanup(cleanup)
        return server

    def inspector(self,source):
        return Inspector(self.config,source,self.classifier,run_dir=self.folder)

class VisionTests(ProjectCase):
    def test_rotated_noisy_shapes(self):
        for kind in ("cylinder","cube"):
            for angle in (7,33,58,90,121,170):
                with self.subTest(kind=kind,angle=angle):
                    result=self.classifier.classify(scene(kind,angle,noise=5))
                    self.assertEqual(result.label,kind,result.record())
                    self.assertEqual(result.status,Status.OK)

    def test_different_saturated_colors(self):
        for color in ((230,30,30),(20,220,30),(30,30,230),(20,200,220)):
            for kind in ("cylinder","cube"):
                self.assertEqual(self.classifier.classify(scene(kind,12,color=color)).label,kind)

    def test_empty_multiple_clipped_and_unseen(self):
        for kind,status in (("empty",Status.NO_OBJECT),("multiple",Status.MULTIPLE_OBJECTS),
                            ("clipped",Status.CLIPPED),("triangle",Status.UNRECOGNIZED_OBJECT)):
            result=self.classifier.classify(scene(kind))
            self.assertEqual(result.status,status,result.record())
            self.assertEqual(result.code,0)

    def test_no_calibration_never_classifies(self):
        c=copy.deepcopy(self.config)
        c["vision"]["model"]=str((self.folder/"missing.json").relative_to(ROOT))
        result=Classifier(c).classify(scene("cylinder"))
        self.assertEqual(result.status,Status.NOT_CALIBRATED)
        self.assertEqual(result.code,0)

    def test_geometry_change_invalidates_calibration(self):
        config=copy.deepcopy(self.config)
        config["geometry"]["solidity_min"]=0.81
        result=Classifier(config,self.model).classify(scene("cylinder"))
        self.assertEqual(result.status,Status.NOT_CALIBRATED)
        self.assertEqual(result.code,0)

    def test_roi_change_invalidates_calibration(self):
        c=copy.deepcopy(self.config)
        c["vision"]["roi"]=[0,0,480,360]
        self.assertEqual(Classifier(c,self.model).classify(scene("cube")).status,Status.NOT_CALIBRATED)

    def test_camera_profile_change_invalidates_model(self):
        c=copy.deepcopy(self.config)
        c["camera"]["index"]=2
        self.assertEqual(Classifier(c,self.model).classify(scene("cylinder")).status,Status.NOT_CALIBRATED)

    def test_frame_dimension_change_invalidates_model(self):
        image=cv2.resize(scene("cube"),(640,480))
        result=self.classifier.classify(image)
        self.assertEqual((result.code,result.status),(0,Status.NOT_CALIBRATED))

    def test_background_replacement_invalidates_model(self):
        c=copy.deepcopy(self.config)
        path=self.folder/"background_identity.png"
        cv2.imwrite(str(path),scene("empty"))
        c["vision"]["mode"]="background"
        c["vision"]["background"]=str(path.relative_to(ROOT))
        model=build_model(c,calibration_images())
        cv2.imwrite(str(path),np.full((360,480,3),150,np.uint8))
        self.assertIsNone(Classifier(c,model).model)

    def test_nonzero_status_never_has_an_actionable_class(self):
        for status in Status:
            if status!=Status.OK:
                self.assertEqual(decode_reply(Reply(1,0,status).encode(),1).class_code,0)
                with self.assertRaises(ValueError):Reply(1,1,status).encode()

    def test_invalid_roi_and_image(self):
        c=copy.deepcopy(self.config)
        c["vision"]["roi"]=[470,350,200,200]
        self.assertEqual(Classifier(c).classify(scene("cube")).status,Status.CAMERA)
        self.assertEqual(self.classifier.classify(None).status,Status.CAMERA)

    def test_background_mode_handles_pale_shapes(self):
        c=copy.deepcopy(self.config)
        background=self.folder/"background.png"
        cv2.imwrite(str(background),scene("empty"))
        c["vision"]["mode"]="background"
        c["vision"]["background"]=str(background.relative_to(ROOT))
        samples={k:[(str(i),scene(k,11*i,color=(245,245,245),scale=.8+.05*i)) for i in range(5)] for k in ("cylinder","cube")}
        classifier=Classifier(c,build_model(c,samples))
        for label in samples:
            self.assertEqual(classifier.classify(scene(label,20,color=(245,245,245))).label,label)

    def test_calibration_requires_both_classes(self):
        with self.assertRaises(ValueError):
            build_model(self.config,{"cylinder":[("cylinder",scene("cylinder"))]})

    def test_outputs_cannot_escape_project(self):
        with self.assertRaises(ValueError):
            project_path("../outside.txt")

class ProtocolTests(unittest.TestCase):
    def test_request_frames(self):
        self.assertEqual(parse_request(b"CAPTURE 17\n"),17)
        for line in (b"CAPTURE 0\n",b"CAPTURE 2147483647\n",b"CAPTURE 1",b"CAPTURE 1\r\n",
                     b"MOVE 1\n",b"CAPTURE 1\nCAPTURE 2\n"):
            with self.subTest(line=line),self.assertRaises(ValueError):
                parse_request(line)

    def test_reply_frames_and_stale_results(self):
        self.assertEqual(decode_reply(b"(17,2,0)\n",17),Reply(17,2,0))
        for line,expected in ((b"(16,1,0)\n",17),(b"(17,0,0)\n",17),
                              (b"(17,1,3)\n",17),(b"(17,nan,0)\n",17),
                              (b"(17,3,0)\n",17),(b"(17,1,99)\n",17),
                              (b"(17,1.5,0)\n",17),(b"(17,1,0,2)\n",17)):
            with self.subTest(line=line),self.assertRaises(ValueError):
                decode_reply(line,expected)

class ServiceTests(ProjectCase):
    def test_fragmentation_and_duplicate_cache(self):
        class Source:
            calls=0
            def capture(self,after,timeout):
                self.calls+=1
                return scene("cylinder")
        source=Source()
        inspector=self.inspector(source)
        server=self.start_server(inspector)
        with socket.create_connection(server.address,timeout=2) as sock:
            first=robot_exchange(*server.address,17,sock=sock,fragment=True)
            duplicate=robot_exchange(*server.address,17,sock=sock)
        self.assertEqual(first,duplicate)
        self.assertEqual(first.class_code,1)
        self.assertEqual(source.calls,1)
        self.assertEqual(inspector.inspections,1)

    def test_retry_then_success_and_complete_audit(self):
        class Source:
            calls=0
            def capture(self,after,timeout):
                self.calls+=1
                return scene("empty" if self.calls==1 else "cube")
        source=Source()
        reply=self.inspector(source).inspect(1,"test")
        self.assertEqual(reply.class_code,2)
        self.assertEqual(source.calls,2)
        audit=next(self.folder.glob("*/inspection.json"))
        self.assertEqual(len(json.loads(audit.read_text())["attempts"]),2)
        self.assertTrue((audit.parent/"attempt_2_original.png").exists())
        self.assertTrue((audit.parent/"attempt_2_mask.png").exists())
        self.assertTrue((audit.parent/"attempt_2_annotated.png").exists())

    def test_camera_failure_retries_then_holds(self):
        class Source:
            calls=0
            def capture(self,after,timeout):
                self.calls+=1
                raise CameraError("simulated disconnected external camera")
        source=Source()
        inspector=self.inspector(source)
        server=self.start_server(inspector)
        reply=robot_exchange(*server.address,1)
        self.assertEqual((reply.class_code,reply.status),(0,Status.CAMERA))
        self.assertEqual(source.calls,2)
        record=json.loads(next(self.folder.glob("*/inspection.json")).read_text())
        self.assertEqual(record["class_code"],0)

    def test_request_deadline_holds(self):
        self.config["network"]["inspection_deadline_s"]=0.02
        class Source:
            def capture(self,after,timeout):
                time.sleep(0.03)
                return scene("cube")
        reply=self.inspector(Source()).inspect(1,"slow")
        self.assertEqual((reply.class_code,reply.status),(0,Status.TIMEOUT))

    def test_invalid_and_abandoned_partial_messages_close_connection(self):
        class InspectorStub:
            def inspect(self,*args):
                raise AssertionError("Malformed input reached inspection")
        server=self.start_server(InspectorStub())
        for payload in (b"MOVE 1\n",b"CAPTURE "+b"1"*70+b"\n",b"CAP"):
            with socket.create_connection(server.address,timeout=2) as sock:
                sock.settimeout(1)
                sock.sendall(payload)
                self.assertEqual(sock.recv(10),b"")

    def test_disconnect_does_not_stop_server(self):
        class Stub:
            def inspect(self,request_id,connection_id):
                return Reply(request_id,2,0)
        server=self.start_server(Stub())
        with socket.create_connection(server.address,timeout=2) as sock:
            sock.sendall(b"CAP")
        self.assertEqual(robot_exchange(*server.address,2).class_code,2)

    def test_old_uncached_id_is_rejected(self):
        class Stub:
            def inspect(self,request_id,connection_id):
                return Reply(request_id,1,0)
        server=self.start_server(Stub())
        with socket.create_connection(server.address,timeout=2) as sock:
            self.assertEqual(robot_exchange(*server.address,5,sock=sock).class_code,1)
            result=robot_exchange(*server.address,4,sock=sock)
            self.assertEqual((result.class_code,result.status),(0,Status.INVALID_REQUEST))

    def test_delayed_response_times_out_on_robot_client(self):
        listener=socket.socket()
        listener.bind(("127.0.0.1",0));listener.listen(1)
        def delayed():
            with listener:
                client,_=listener.accept()
                with client:
                    client.recv(64)
                    time.sleep(0.12)
                    try:client.sendall(b"(1,1,0)\n")
                    except OSError:pass
        worker=threading.Thread(target=delayed,daemon=True);worker.start()
        with self.assertRaises(socket.timeout):
            robot_exchange(*listener.getsockname(),1,timeout=0.03)
        worker.join(1)

class CameraTests(unittest.TestCase):
    def test_wait_uses_frames_read_after_trigger(self):
        camera=Camera(DEFAULTS["camera"])
        camera.frame=scene("cylinder")
        camera.started_at=time.monotonic()-1
        with self.assertRaises(CameraError):
            camera.capture(time.monotonic(),0.01)
        camera.started_at=time.monotonic()+1
        result=camera.capture(time.monotonic(),0.01)
        self.assertIsNotNone(result)
        self.assertIsNot(result,camera.frame)

    def test_camera_error_is_reported_without_device_fallback(self):
        camera=Camera(DEFAULTS["camera"])
        camera.error="camera 1 disconnected"
        with self.assertRaisesRegex(CameraError,"camera 1"):
            camera.capture(0,0.01)

class RobotTemplateTests(unittest.TestCase):
    def test_generated_program_structure(self):
        root=ET.fromstring(gzip.decompress((ROOT/"robot"/"VisionShapeSorter.urp").read_bytes()))
        self.assertEqual(root.get("lastSavedIn"),"3.15.8.106339")
        self.assertEqual(len(list(root.iter("Event"))),0)
        self.assertEqual(len(list(root.iter("Pallet"))),3)
        self.assertEqual(len(list(root.iter("pattern"))),3)
        self.assertEqual(len(list(root.iter("actionSequence"))),3)
        self.assertEqual(len(list(root.iter("Pattern"))),3)
        self.assertEqual(len(list(root.iter("AnchoredSequence"))),3)
        self.assertEqual(root.find("./children/MainProgram/children/Loop").get("count"),"1")
        helper=(ROOT/"robot"/"vision_client.script").read_text()
        self.assertEqual(root.find("./children/MainProgram/children/Script/cachedContents").text,helper)
        self.assertIn("global vision_commissioned = False",helper)
        self.assertIn("cont_1 != vision_fed",helper)
        self.assertIn("cont_2 != vision_egg_count",helper)
        self.assertIn("cont_3 != vision_cube_count",helper)
        self.assertIn("timeout=5.0",helper)
        self.assertNotIn("rq_",helper)  # Gripper code remains in editable native URCap nodes.

if __name__=="__main__":
    unittest.main()
