"""Cylinder/cube contract, rough boundaries, migration, and robot invariants."""
from __future__ import annotations
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from vision_sorter.config import ROOT, DEFAULTS, save_json, validate
from vision_sorter.demo import fixtures, scene, calibration_images
from vision_sorter.geometry import CLASSES, measure, decide
from vision_sorter.vision import Classifier, Status, CalibrationError, build_model, CODES
from vision_sorter.__main__ import main, parser
from vision_sorter.service import Inspector

def setUpModule():
    (ROOT / "work").mkdir(exist_ok=True)


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config,cls.model=fixtures()
        cls.classifier=Classifier(cls.config,cls.model)

    def test_rough_shapes_rotation_scale_color_and_noise(self):
        cases=0
        for label in CLASSES:
            for angle in (0,17,45,73,119,167):
                for scale in (.55,.8,1.0,1.4):
                    for roughness in (0,.02,.05,.09):
                        with self.subTest(label=label,angle=angle,scale=scale,roughness=roughness):
                            image=scene(label,angle,scale=scale,roughness=roughness,noise=5,
                                        color=(25,210,40) if cases%2 else (210,40,25),seed=7000+cases)
                            result=self.classifier.classify(image)
                            if roughness <= .05:
                                self.assertEqual((result.label,result.status),(label,Status.OK),
                                                 (result.reason,result.measurements))
                            else:
                                self.assertIn(result.label,(label,"unknown"))
                                if result.label=="unknown":
                                    self.assertEqual((result.code,result.status),(0,Status.UNRECOGNIZED_OBJECT))
                        cases+=1
        self.assertEqual(cases,192)

    def test_damage_and_non_target_shapes_hold(self):
        for kind in ("triangle","elongated","deep_chip","severe_rough","empty","multiple","clipped"):
            for angle in (0,29,71):
                with self.subTest(kind=kind,angle=angle):
                    result=self.classifier.classify(scene(kind,angle))
                    self.assertEqual(result.code,0,result.record())
        for label in CLASSES:
            result=self.classifier.classify(scene(label,31,roughness=.30))
            self.assertEqual(result.code,0,result.record())
            self.assertIn("solidity",result.class_checks[label]["failed_checks"])

    def test_regularized_measurements_use_same_outline(self):
        result=self.classifier.classify(scene("cylinder",roughness=.05))
        m=result.measurements
        self.assertAlmostEqual(m["area_px"],cv2.contourArea(result.outline))
        self.assertAlmostEqual(m["perimeter_px"],cv2.arcLength(result.outline,True))
        self.assertGreater(m["circularity"]-m["raw_circularity"],.20)
        self.assertGreater(m["circle_radius_px"],65)
        self.assertTrue(.85 <= m["circle_fill"] <= 1.001)
        self.assertLess(len(result.outline),len(result.contour))
        record=result.record()
        self.assertEqual(len(record["original_contour"]),len(result.contour))
        self.assertEqual(len(record["regularized_outline"]),len(result.outline))
        self.assertTrue(record["class_checks"]["cylinder"]["passed"])
        self.assertFalse(record["class_checks"]["cube"]["passed"])

    def test_ideal_circle_and_square_geometry(self):
        circle=self.classifier.classify(scene("cylinder")).measurements
        square=self.classifier.classify(scene("cube")).measurements
        self.assertAlmostEqual(circle["circularity"],1,delta=.02)
        self.assertAlmostEqual(square["circularity"],np.pi/4,delta=.02)
        self.assertAlmostEqual(square["circle_fill"],2/np.pi,delta=.02)
        self.assertAlmostEqual(square["rectangle_fill"],1,delta=.02)
        self.assertTrue(all(70<=a<=110 for a in square["corner_angles_deg"]))

    def test_corner_angle_gate_and_dual_pass_rejection(self):
        m=self.classifier.classify(scene("cube")).measurements
        bad=deepcopy(m);bad["corner_angles_deg"]=[60,120,60,120]
        label,checks=decide(bad,self.config)
        self.assertEqual(label,"unknown")
        self.assertIn("corner_angles",checks["cube"]["failed_checks"])
        # Deliberately bypass config validation to exercise the exactly-one invariant.
        config=deepcopy(self.config)
        config["geometry"].update(cylinder_circularity_min=.7,cylinder_circle_fill_min=.5,
                                  cylinder_rectangle_fill_min=.5,cylinder_rectangle_fill_max=1.0,
                                  cylinder_vertices_min=4)
        label,checks=decide(m,config)
        self.assertTrue(all(c["passed"] for c in checks.values()))
        self.assertEqual(label,"unknown")
        with self.assertRaises(ValueError):validate(config)

    def test_geometry_does_not_call_template_matching(self):
        with patch("cv2.matchShapes",side_effect=AssertionError("Template matching must not be used")):
            for label in CLASSES:
                self.assertEqual(self.classifier.classify(scene(label)).label,label)

    def test_degenerate_outline_is_rejected(self):
        with self.assertRaises(ValueError):
            measure(np.array([[[1,1]],[[2,2]],[[3,3]]],np.int32),self.config)

    def test_threshold_validation(self):
        for key,value in (("outline_epsilon_fraction",0),("solidity_min",1.5),
                          ("aspect_max",.9),("cube_corner_angle_min_deg",120),
                          ("cylinder_circularity_min",float("nan")),("cube_vertices",5)):
            c=deepcopy(self.config);c["geometry"][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate(c)

class CalibrationRevisionTests(unittest.TestCase):
    def setUp(self):
        self.config,self.model=fixtures()

    def test_old_egg_profiles_never_relabel(self):
        old={"version":1,"references":{"egg":[{"contour":[[0,0],[10,0],[0,10]]}],"cube":[{}]}}
        c=Classifier(self.config,old)
        result=c.classify(scene("cylinder"))
        self.assertEqual(result.status,Status.NOT_CALIBRATED)
        self.assertEqual(result.code,0)
        self.assertIn("egg/reference",c.model_issue)

    def test_five_unique_passing_samples_per_class_are_required(self):
        samples=calibration_images()
        samples["cylinder"]=samples["cylinder"][:4]
        with self.assertRaises(CalibrationError) as raised:build_model(self.config,samples)
        self.assertEqual(raised.exception.report["counts"]["cylinder"],4)
        samples=calibration_images()
        samples["cube"][5]=samples["cube"][0]
        with self.assertRaises(CalibrationError) as raised:build_model(self.config,samples)
        self.assertTrue(any("duplicate image" in e for e in raised.exception.report["errors"]))

    def test_wrong_or_unknown_calibration_example_refuses_entire_export(self):
        for replacement in ("cylinder","triangle"):
            samples=calibration_images()
            samples["cube"].append(("bad.png",scene(replacement,25,scale=.91)))
            with self.subTest(replacement=replacement),self.assertRaises(CalibrationError) as raised:
                build_model(self.config,samples)
            report=raised.exception.report
            self.assertFalse(report["accepted"])
            bad=report["results"][-1]
            self.assertIn("class_checks",bad)
            self.assertIn("raw_perimeter_px",bad["measurements"])

    def test_legacy_sample_label_is_explicitly_refused(self):
        samples=calibration_images();samples["egg"]=[("old.png",scene("cylinder"))]
        with self.assertRaises(CalibrationError) as raised:build_model(self.config,samples)
        self.assertTrue(any("never relabel old egg" in e for e in raised.exception.report["errors"]))

    def test_calibration_failure_leaves_existing_profile_untouched(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"work") as temporary:
            folder=Path(temporary);c=deepcopy(self.config)
            c["storage"]["samples"]=str((folder/"samples").relative_to(ROOT))
            c["vision"]["model"]=str((folder/"model.json").relative_to(ROOT))
            (folder/"model.json").write_text("previous-profile",encoding="utf-8")
            report=folder/"report.json"
            for label in CLASSES:
                target=folder/"samples"/label;target.mkdir(parents=True)
                for i in range(5):
                    cv2.imwrite(str(target/f"{i}.png"),scene(label,i*17,scale=.8+i*.05))
            cv2.imwrite(str(folder/"samples"/"cube"/"bad.png"),scene("triangle"))
            with patch("vision_sorter.__main__.load",return_value=c),self.assertRaises(ValueError):
                main(["calibrate","--report",str(report.relative_to(ROOT))])
            self.assertEqual((folder/"model.json").read_text(),"previous-profile")
            data=json.loads(report.read_text())
            self.assertFalse(data["accepted"])
            self.assertTrue(data["results"][-1]["class_checks"]["cube"]["failed_checks"])

    def test_cli_codes_audit_and_validation_agree(self):
        self.assertEqual(CODES,{"unknown":0,"cylinder":1,"cube":2})
        self.assertEqual(parser().parse_args(["capture","--label","cylinder"]).label,"cylinder")
        with redirect_stdout(io.StringIO()),patch("sys.stderr",new=io.StringIO()),self.assertRaises(SystemExit):
            parser().parse_args(["capture","--label","egg"])
        with tempfile.TemporaryDirectory(dir=ROOT/"work") as temporary:
            folder=Path(temporary)
            class Source:
                def capture(self,*args):return scene("cylinder",roughness=.05)
            reply=Inspector(self.config,Source(),Classifier(self.config,self.model),run_dir=folder).inspect(17,"test")
            self.assertEqual((reply.request_id,reply.class_code,int(reply.status)),(17,1,0))
            record=json.loads(next(folder.glob("*/inspection.json")).read_text())
            attempt=record["attempts"][0]
            self.assertEqual(attempt["label"],"cylinder")
            self.assertTrue(attempt["class_checks"]["cylinder"]["passed"])
            self.assertIn("circle_radius_px",attempt["measurements"])

    def test_validation_rejects_training_image_reuse(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"work") as temporary:
            folder=Path(temporary);c=deepcopy(self.config)
            c["vision"]["model"]=str((folder/"model.json").relative_to(ROOT))
            save_json(folder/"model.json",self.model)
            for label,images in calibration_images().items():
                target=folder/label;target.mkdir()
                for i in range(20):
                    image=images[0][1] if i==0 else scene(label,i*9,scale=.65+i*.02,noise=3,seed=9000+i)
                    cv2.imwrite(str(target/f"{i:02}.png"),image)
            with patch("vision_sorter.__main__.load",return_value=c),redirect_stdout(io.StringIO()):
                code=main(["evaluate",str(folder),"--allow-demo","--report",str((folder/"report.json").relative_to(ROOT))])
            report=json.loads((folder/"report.json").read_text())
            self.assertEqual(code,2)
            self.assertEqual(report["training_overlap"],2)
            self.assertEqual(report["wrong_pallet_decisions"],0)
            self.assertFalse(report["accepted"])

class RobotRevisionTests(unittest.TestCase):
    def test_previous_revision_and_new_labels_motion_and_metadata(self):
        baseline=json.loads((ROOT/"tests/fixtures/cylinder_revision_baseline.json").read_text())
        for name,digest in baseline["previous_robot"].items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),digest)
        sys.path.insert(0,str(ROOT/"tools"))
        try:
            import build_cylinder_robot as builder
            original=ET.fromstring(gzip.decompress((ROOT/"robot/VisionShapeSorter.urp").read_bytes()))
            revised=ET.fromstring(gzip.decompress((ROOT/"robot/CylinderCubeSorter.urp").read_bytes()))
            old=(ROOT/"robot/vision_client.script").read_text()
            new=(ROOT/"robot/cylinder_cube_client.script").read_text()
            report=builder.compare(original,revised,old,new)
            self.assertTrue(report["ik_and_motion_unchanged"])
            self.assertTrue(builder.validate_structure(revised,new)["structural_checks_passed"])
            self.assertIn("cont_2 != vision_cylinder_count",new)
            self.assertIn("cont_3 != vision_cube_count",new)
            self.assertIn("global vision_commissioned = False",new)
            self.assertNotIn("egg",ET.tostring(revised,encoding="unicode").lower())
            self.assertEqual(revised.find("./children/MainProgram/children/Script/file").text,"cylinder_cube_client.script")
            self.assertEqual(revised.find("./children/MainProgram/children/Script/cachedContents").text,new)
            # Prove the invariant checker notices a changed physical pose.
            changed=deepcopy(revised)
            changed.find(".//position").set("x","999")
            with self.assertRaises(ValueError):builder.compare(original,changed,old,new)
        finally:
            sys.path.remove(str(ROOT/"tools"))

if __name__=="__main__":unittest.main()
