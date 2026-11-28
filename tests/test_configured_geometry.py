"""Offline regression coverage for sorting with the configured geometry thresholds."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from vision_sorter.config import DEFAULTS, ROOT
from vision_sorter.control import Command, Snapshot
from vision_sorter.demo import scene
from vision_sorter.gui import Application
from vision_sorter.vision import Classifier, Status, check_model


def setUpModule():
    (ROOT / "work").mkdir(exist_ok=True)


class ConfiguredGeometryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=ROOT / "work")
        self.addCleanup(folder.cleanup)
        self.profile = Path(folder.name) / "missing.json"
        self.config = copy.deepcopy(DEFAULTS)
        self.config["camera"].update(width=480, height=360)
        self.config["vision"].update(model=str(self.profile), allow_configured_geometry=True)

    def test_no_profile_classifies_single_shapes_and_rejects_other_scenes(self):
        classifier = Classifier(self.config)
        check_model(classifier)
        for kind, status, code in (
            ("cylinder", Status.OK, 1), ("cube", Status.OK, 2), ("empty", Status.NO_OBJECT, 0),
            ("multiple", Status.MULTIPLE_OBJECTS, 0), ("clipped", Status.CLIPPED, 0),
            ("triangle", Status.UNRECOGNIZED_OBJECT, 0), ("elongated", Status.UNRECOGNIZED_OBJECT, 0)
        ):
            with self.subTest(scene=kind):
                result = classifier.classify(scene(kind))
                self.assertEqual((result.status, result.code), (status, code))
        self.assertEqual(classifier.classify(scene("cube")[:180]).status, Status.CAMERA)
        self.assertFalse(self.profile.exists())

    def test_explicit_preview_invalid_profile_and_profile_required_mode(self):
        self.assertFalse(Classifier(self.config, model={}).ready)
        self.config["vision"]["allow_configured_geometry"] = False
        self.assertFalse(Classifier(self.config).ready)
        self.config["vision"]["allow_configured_geometry"] = True
        for contents in ("broken", json.dumps({"version": 1}), "{}", "null"):
            self.profile.write_text(contents, encoding="utf8")
            with self.subTest(contents=contents):
                classifier = Classifier(self.config)
                with self.assertRaises(ValueError):
                    check_model(classifier)
                self.assertEqual(classifier.classify(scene("cube")).status, Status.NOT_CALIBRATED)

    def test_live_automatic_requires_confirmation_with_configured_geometry(self):
        app = Application.__new__(Application)
        app.live = True
        app.classifier = Classifier(self.config)
        app.controller = Mock(connected=True, action_pending=False, latest=Snapshot(sequence=4))
        app.starting, app.pending_start = False, None
        app.method, app.run_tabs = Mock(), Mock()
        with patch("vision_sorter.gui.messagebox.askokcancel", side_effect=[False, True]) as ask:
            app.send(Command.MODE, 1)
            app.controller.send.assert_not_called()
            app.send(Command.MODE, 1)
        self.assertEqual(ask.call_count, 2)
        app.controller.send.assert_called_once_with(Command.ARM, 1)
        app.controller.active_sequence = 5
        app.controller.latest.sequence = 5
        app.advance_start()
        app.controller.send.assert_called_with(Command.MODE, 1)
