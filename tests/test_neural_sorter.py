"""Exercise the shipped network, archived predictions and operator start transaction offline."""
import copy
import csv
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from vision_sorter.config import ROOT, load
from vision_sorter.control import Command, Snapshot, State
from vision_sorter.demo import scene
from vision_sorter.gui import Application
from vision_sorter.neural import NeuralClassifier, ShapeNetwork
from vision_sorter.service import Inspector
from vision_sorter.vision import Status


def setUpModule():
    (ROOT / "work").mkdir(exist_ok=True)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.network = ShapeNetwork()

    def test_runtime_parity_on_archived_real_photo_regions(self):
        archive = ROOT / "tests/fixtures/teachable_machine"
        cases = json.loads((archive / "report.json").read_text())["cases"]
        with (archive / "predictions.csv").open() as f:
            reference = {r["case"]: r for r in csv.DictReader(f) if r["variant"]=="mask_training_polarity"}
        self.assertEqual(len(cases), 12)
        c = load()
        for case in cases:
            with self.subTest(case=case["id"]):
                image = cv2.imread(str(ROOT / "reference/pendant_export_2026-11-17/photos" / Path(case["source_photo"]).name))
                c["camera"].update(height=image.shape[0], width=image.shape[1])
                c["vision"]["roi"] = case["roi_xywh"]
                result = NeuralClassifier(c, self.network).classify(image)
                self.assertEqual((result.status, result.label), (Status.OK, case["expected"]))
                original = reference[case["id"]]
                for key, label in (("Square_score", "cube"), ("Circle_score", "cylinder")):
                    self.assertAlmostEqual(result.scores[label], float(original[key]), delta=1e-4)

    def test_scene_quality_and_inference_failure_hold(self):
        c = load()
        c["camera"].update(width=480, height=360)
        c["vision"]["roi"] = None
        network = Mock()
        method = NeuralClassifier(c, network)
        for kind in ("empty", "clipped", "multiple"):
            self.assertEqual(method.classify(scene(kind)).code, 0)
        self.assertEqual(method.classify(scene("cube")[:180]).status, Status.CAMERA)
        network.scores.assert_not_called()
        for probs in ({"cube": .6, "cylinder": .4}, {"cube": .01, "cylinder": .99}):
            network.scores.return_value = probs
            result = method.classify(scene("cube"))
            self.assertEqual((result.status,result.label,result.code), (Status.AMBIGUOUS,"unknown",0))
        network.scores.side_effect = ValueError("invalid probabilities")
        self.assertEqual(method.classify(scene("cube")).status, Status.INTERNAL)

    def test_audited_inference_and_ambiguous_retries(self):
        c = load()
        c["camera"].update(width=480, height=360)
        c["vision"]["roi"] = None
        with tempfile.TemporaryDirectory(dir=ROOT/"work") as temp:
            source = Mock()
            inspector = Inspector(c, source, NeuralClassifier(c, self.network), Path(temp))
            for index, (kind, code, count) in enumerate((("cube",2,1),("cylinder",1,1),("triangle",0,2)), 1):
                source.capture.return_value = scene(kind, angle=33, roughness=.04)
                reply = inspector.inspect(index,"offline")
                self.assertEqual(reply.class_code, code)
                record = json.loads(next(Path(temp).glob(f"*offline_{index}/inspection.json")).read_text())
                self.assertEqual(record["classifier_method"], "neural")
                self.assertEqual(record["model_sha256"], self.network.digest)
                self.assertEqual(len(record["attempts"]), count)
                self.assertEqual(set(record["scores"]), {"cube","cylinder"})

    def test_invalid_network_outputs_are_rejected(self):
        net = copy.copy(self.network)
        net.net = Mock()
        for value in ([[.1,.1]], [[1.2,-.2]], [[float("nan"),1]], [[1]], [.5,.5]):
            net.net.forward.return_value = np.array(value, dtype=np.float32)
            with self.assertRaises(ValueError):
                net.scores(np.zeros((1,3,224,224),np.float32))


class StartTests(unittest.TestCase):
    def setUp(self):
        self.app = app = Application.__new__(Application)
        app.starting, app.pending_start, app.live = False, None, True
        app.status, app.method, app.run_tabs = Mock(), Mock(), Mock()
        self.ctrl = app.controller = Mock(connected=True, action_pending=False, active_sequence=0,
                                          latest=Snapshot(sequence=8), client=object())

    def select(self):
        with patch("vision_sorter.gui.messagebox.askokcancel", return_value=True):
            self.app.begin_route(Command.CAMERA,0)

    def test_wait_for_same_session_ack(self):
        self.select()
        self.ctrl.send.assert_called_once_with(Command.ARM,1)
        self.app.advance_start()
        self.ctrl.active_sequence = 9
        self.app.advance_start()
        self.ctrl.send.assert_called_once_with(Command.ARM,1)
        self.ctrl.latest.sequence = 9
        self.app.advance_start()
        self.ctrl.send.assert_called_with(Command.CAMERA,0)
        self.assertIsNone(self.app.pending_start)

    def test_rejected_timeout_and_reconnected_start(self):
        for cause in ("replaced","timeout","rejected"):
            self.ctrl.latest = Snapshot(sequence=8)
            self.ctrl.active_sequence = 0
            self.ctrl.send.reset_mock()
            self.select()
            if cause=="replaced":self.ctrl.client=object()
            elif cause=="timeout":
                self.app.pending_start=(*self.app.pending_start[:-1],time.monotonic()-1)
            else:
                self.ctrl.latest=Snapshot(sequence=9,state=State.REJECTED,reason=2)
                self.ctrl.active_sequence=9
            self.app.advance_start()
            self.assertIsNone(self.app.pending_start)
            self.ctrl.send.assert_called_once_with(Command.ARM,1)

    def test_stop_cancels_pending_route(self):
        self.select()
        self.app.send(Command.STOP)
        self.ctrl.latest.sequence=self.ctrl.active_sequence=9
        self.app.advance_start()
        self.ctrl.send.assert_called_with(Command.STOP,0)
        self.assertEqual(self.ctrl.send.call_count,2)
