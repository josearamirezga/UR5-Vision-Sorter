"""Regressions for cameras whose open/configure/warmup exceeds preview's old deadline."""
from __future__ import annotations
from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock, patch
import numpy as np
from vision_sorter.camera import Camera, CameraError
from vision_sorter.config import DEFAULTS
from vision_sorter.demo import fixtures,scene
from vision_sorter.vision import Classifier
from vision_sorter.__main__ import camera_tools,main

class CameraStartupTests(unittest.TestCase):
    def test_slow_driver_and_warmup_use_startup_budget(self):
        settings=deepcopy(DEFAULTS["camera"])
        settings.update(startup_timeout_s=0.6,timeout_s=0.01,warmup_frames=2)
        class Device:
            released=False
            def isOpened(self):return True
            def set(self,*args):
                time.sleep(0.01)
                return True
            def read(self):
                time.sleep(0.005)
                return True,np.zeros((24,32,3),np.uint8)
            def release(self):self.released=True
        device=Device()
        def open_camera(*args):
            time.sleep(0.04)
            return device
        with patch("vision_sorter.camera.cv2.VideoCapture",side_effect=open_camera) as opening:
            with Camera(settings) as source:
                # The short inspection budget must not hide startup or silently extend itself.
                with self.assertRaises(CameraError):
                    source.capture(time.monotonic(),settings["timeout_s"])
                source.wait_ready()
                self.assertEqual(source.warmup_remaining,0)
                self.assertGreaterEqual(source.frames_read,3)
                frame=source.capture(time.monotonic(),0.1)
                self.assertEqual(frame.shape,(24,32,3))
            opening.assert_called_once()
            self.assertEqual(opening.call_args.args[0],settings["index"])
            self.assertTrue(device.released)

    def test_startup_timeout_explains_current_driver_stage(self):
        source=Camera(DEFAULTS["camera"])
        source._state("configuring frame rate")
        with self.assertRaises(CameraError) as raised:
            source.wait_ready(timeout=0.01)
        message=str(raised.exception)
        self.assertIn("startup",message)
        self.assertIn("configuring frame rate",message)
        self.assertIn("camera index 1 / DSHOW",message)
        self.assertIn("warmup frames remaining",message)

    def test_open_failure_does_not_try_another_camera(self):
        device=Mock()
        device.isOpened.return_value=False
        with patch("vision_sorter.camera.cv2.VideoCapture",return_value=device) as opening:
            with Camera(DEFAULTS["camera"]) as source:
                with self.assertRaisesRegex(CameraError,"Cannot open camera index 1"):
                    source.wait_ready()
            self.assertEqual(opening.call_count,1)

    def test_startup_setting_does_not_invalidate_existing_shape_model(self):
        config,model=fixtures()
        config["camera"]["startup_timeout_s"]=30.0
        self.assertEqual(Classifier(config,model).classify(scene("cylinder")).label,"cylinder")

    def test_preview_waits_for_readiness_before_first_frame(self):
        events=[]
        image=np.zeros((24,32,3),np.uint8)
        class Source:
            def __enter__(self):events.append("open");return self
            def __exit__(self,*args):events.append("close")
            def wait_ready(self):events.append("ready")
            def capture(self,*args):events.append("capture");return image
        classifier=Mock()
        classifier.classify.return_value=SimpleNamespace(mask=None)
        classifier.annotate.return_value=image
        ui=("namedWindow","resizeWindow","createTrackbar","setTrackbarPos",
            "imshow","destroyAllWindows","putText")
        with ExitStack() as stack:
            stack.enter_context(patch("vision_sorter.__main__.Camera",return_value=Source()))
            stack.enter_context(patch("vision_sorter.__main__.Classifier",return_value=classifier))
            for name in ui:stack.enter_context(patch("vision_sorter.__main__.cv2."+name))
            stack.enter_context(patch("vision_sorter.__main__.cv2.getTrackbarPos",return_value=1))
            stack.enter_context(patch("vision_sorter.__main__.cv2.waitKey",return_value=ord("q")))
            camera_tools(SimpleNamespace(command="preview",select_roi=False),deepcopy(DEFAULTS))
        self.assertEqual(events,["open","ready","capture","close"])

    def test_server_readiness_is_separate_from_request_deadline(self):
        events=[]
        config=deepcopy(DEFAULTS)
        config["camera"]["confirmed"]=True
        class Source:
            def __enter__(self):events.append("open");return self
            def __exit__(self,*args):events.append("close")
            def wait_ready(self):events.append("ready")
            def capture(self,*args):
                raise AssertionError("Startup must not use a short inspection capture")
        class FakeServer:
            def serve_forever(self):events.append("listen")
        classifier=Mock()
        classifier.model={"demo":False}
        with patch("vision_sorter.__main__.load",return_value=config), \
             patch("vision_sorter.__main__.Classifier",return_value=classifier), \
             patch("vision_sorter.__main__.Camera",return_value=Source()), \
             patch("vision_sorter.__main__.Inspector"), \
             patch("vision_sorter.__main__.Server",return_value=FakeServer()):
            self.assertEqual(main(["serve"]),0)
        self.assertEqual(events,["open","ready","listen","close"])

if __name__=="__main__":
    unittest.main()
