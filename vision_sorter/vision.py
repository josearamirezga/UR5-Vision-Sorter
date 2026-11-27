"""Segmentation plus calibrated geometry gates. No neural network or robot control."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import IntEnum
import json
import hashlib
import cv2
import numpy as np
from .config import project_path
from .geometry import CLASSES, measure, decide, decision_reason, profile as geometry_profile

class Status(IntEnum):
    OK = 0
    NO_OBJECT = 1
    AMBIGUOUS = 2
    CAMERA = 3
    MULTIPLE_OBJECTS = 4
    INVALID_REQUEST = 5
    TIMEOUT = 6
    NOT_CALIBRATED = 7
    INTERNAL = 8
    CLIPPED = 9
    UNRECOGNIZED_OBJECT = 10

CODES = {"unknown": 0, "cylinder": 1, "cube": 2}
MODEL_VERSION = 2
MIN_CALIBRATION_SAMPLES = 5

@dataclass
class Result:
    label: str = "unknown"
    status: Status = Status.AMBIGUOUS
    reason: str = ""
    measurements: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)  # Retained audit field; geometry has no invented confidence score.
    class_checks: dict = field(default_factory=dict)
    mask: np.ndarray | None = field(default=None, repr=False)
    contour: np.ndarray | None = field(default=None, repr=False)
    outline: np.ndarray | None = field(default=None, repr=False)
    coarse: np.ndarray | None = field(default=None, repr=False)
    roi: tuple = (0, 0, 0, 0)

    @property
    def code(self):
        return CODES.get(self.label, 0) if self.status == Status.OK else 0

    def record(self):
        return {"label": self.label, "class_code": self.code, "status": int(self.status),
                "status_name": self.status.name, "reason": self.reason,
                "measurements": self.measurements, "scores": self.scores,
                "class_checks": self.class_checks, "roi": list(self.roi),
                "contour_coordinate_system": "ROI pixels",
                "original_contour": self.contour.reshape(-1,2).tolist() if self.contour is not None else [],
                "regularized_outline": self.outline.reshape(-1,2).tolist() if self.outline is not None else [],
                "coarse_polygon": self.coarse.reshape(-1,2).tolist() if self.coarse is not None else []}

def signature(v: dict) -> dict:
    result = {key: v[key] for key in ("roi", "mode", "hsv_low", "hsv_high",
        "background", "background_threshold", "morph_kernel", "min_area_fraction",
        "max_area_fraction", "border_margin_px", "dark_value_max", "fill_holes")}
    if v["mode"] == "background":
        path = project_path(v["background"])
        result["background_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    return result

def camera_profile(config):
    return {key: config["camera"][key] for key in ("index","backend","width","height","fps")}

class Classifier:
    method = "classic"

    def __init__(self, config: dict, model: dict | None = None):
        self.config, self.v = config, config["vision"]
        self.model, self.model_issue = model, ""
        path = project_path(self.v["model"])
        profile_exists = path.exists()
        self.uses_configured_geometry = (
            self.v.get("allow_configured_geometry", False) and model is None and not profile_exists
        )
        if model is None and profile_exists:
            try:
                self.model = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError) as exc:
                self.model_issue = f"Invalid calibration: {exc}"
        self.background = None
        if self.v["mode"] == "background":
            self.background = cv2.imread(str(project_path(self.v["background"])))
        if self.model:
            issue = self._profile_issue()
            if issue:
                self.model_issue, self.model = issue, None

    @property
    def ready(self):
        return self.uses_configured_geometry or bool(self.model)

    def _profile_issue(self):
        m = self.model
        if not isinstance(m, dict) or m.get("version") != MODEL_VERSION or m.get("method") != "geometry":
            return "Legacy egg/reference calibration refused. Collect fresh cylinder/cube samples and calibrate."
        if m.get("classes") != list(CLASSES) or "references" in m:
            return "Wrong calibration classes or legacy references. Fresh cylinder/cube calibration is required."
        if (m.get("segmentation") != signature(self.v)
                or m.get("camera_profile") != camera_profile(self.config)
                or m.get("geometry") != geometry_profile(self.config)):
            return "Calibration does not match this camera, segmentation/ROI, or geometric bounds. Recalibrate."
        samples = m.get("samples", {})
        if not isinstance(samples, dict):
            return "Invalid calibration sample manifest"
        hashes = []
        for label in CLASSES:
            rows = samples.get(label, [])
            if not isinstance(rows, list) or len(rows) < MIN_CALIBRATION_SAMPLES:
                return "Calibration requires at least five fresh examples per class"
            for row in rows:
                if not isinstance(row, dict) or not isinstance(row.get("image_sha256"), str):
                    return "Invalid calibration sample manifest"
                hashes.append(row["image_sha256"])
        if len(set(hashes)) != len(hashes):
            return "Calibration contains duplicate images"
        shape = m.get("frame_shape")
        if not isinstance(shape, list) or len(shape) != 3 or shape[2] != 3 or min(shape) <= 0:
            return "Invalid calibrated frame dimensions"
        return ""

    def extract(self, image):
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.size == 0 or image.dtype != np.uint8:
            return Result(status=Status.CAMERA, reason="Invalid camera image")
        ih, iw = image.shape[:2]
        x, y, w, h = self.v["roi"] or (0, 0, iw, ih)
        if x < 0 or y < 0 or x + w > iw or y + h > ih or w <= 0 or h <= 0:
            return Result(status=Status.CAMERA, reason="ROI is outside this frame")
        crop = image[y:y+h, x:x+w]
        if self.v["mode"] in ("hsv", "hsv_or_dark"):
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, np.array(self.v["hsv_low"]), np.array(self.v["hsv_high"]))
            if self.v["mode"] == "hsv_or_dark":
                mask |= np.uint8(hsv[:,:,2] <= self.v["dark_value_max"])*255
        else:
            if self.background is None or self.background.shape != image.shape:
                return Result(status=Status.NOT_CALIBRATED, reason="Capture an empty background at this resolution")
            difference = cv2.absdiff(crop, self.background[y:y+h, x:x+w])
            mask = np.uint8(np.max(difference, axis=2) >= self.v["background_threshold"]) * 255
        k = self.v["morph_kernel"]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        if self.v["fill_holes"]:
            padded=cv2.copyMakeBorder(mask,1,1,1,1,cv2.BORDER_CONSTANT,value=0)
            flooded=padded.copy()
            cv2.floodFill(flooded,None,(0,0),255)
            mask |= cv2.bitwise_not(flooded)[1:-1,1:-1]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        minimum = w * h * self.v["min_area_fraction"]
        contours = [c for c in contours if cv2.contourArea(c) >= minimum]
        out = Result(mask=mask, roi=(x,y,w,h))
        if not contours:
            out.status, out.reason = Status.NO_OBJECT, "No significant foreground object"
            return out
        if len(contours) != 1:
            out.status, out.reason = Status.MULTIPLE_OBJECTS, f"{len(contours)} significant objects"
            return out
        contour = contours[0]
        out.contour = contour
        try:
            out.measurements, out.outline, out.coarse = measure(contour, self.config)
            _, out.class_checks = decide(out.measurements, self.config)
        except (ValueError, cv2.error) as exc:
            out.status, out.reason = Status.AMBIGUOUS, f"Invalid object geometry: {exc}"
            return out
        bx, by, bw, bh = cv2.boundingRect(contour)
        margin = self.v["border_margin_px"]
        if bx <= margin or by <= margin or bx+bw >= w-margin or by+bh >= h-margin:
            out.status, out.reason = Status.CLIPPED, "Object touches the inspection boundary"
            return out
        if cv2.contourArea(contour) > w*h*self.v["max_area_fraction"]:
            out.status, out.reason = Status.AMBIGUOUS, "Foreground is too large"
            return out
        out.status, out.reason = Status.OK, "Valid single contour"
        return out

    def classify(self, image):
        if self.model and isinstance(image, np.ndarray) and list(image.shape) != self.model["frame_shape"]:
            return Result(status=Status.NOT_CALIBRATED, reason="Frame dimensions differ from calibration")
        if self.uses_configured_geometry and isinstance(image, np.ndarray) and image.ndim == 3:
            camera = self.config["camera"]
            if image.shape[:2] != (camera["height"], camera["width"]):
                return Result(status=Status.CAMERA, reason="Frame dimensions differ from the configured camera")
        out = self.extract(image)
        if out.status != Status.OK:
            return out
        if not self.ready:
            out.status = Status.NOT_CALIBRATED
            out.reason = self.model_issue or "Collect at least five fresh cylinder and cube samples, then calibrate"
            return out
        out.label, out.class_checks = decide(out.measurements, self.config)
        out.status = (Status.OK if out.label != "unknown" else
                      Status.AMBIGUOUS if all(d["passed"] for d in out.class_checks.values()) else Status.UNRECOGNIZED_OBJECT)
        out.reason = decision_reason(out.label, out.class_checks)
        return out

    @staticmethod
    def annotate(image, result, tag_override=None):
        out = image.copy()
        x,y,w,h = result.roi
        if w and h:
            cv2.rectangle(out,(x,y),(x+w-1,y+h-1),(255,180,0),2)
        offset = np.array([[[x,y]]])
        if result.contour is not None:
            cv2.drawContours(out,[result.contour+offset],-1,(0,180,0),1)
        if result.outline is not None:
            cv2.drawContours(out,[result.outline+offset],-1,(255,80,255),2)
        if result.coarse is not None:
            for point in result.coarse.reshape(-1,2):
                cv2.circle(out,tuple(map(int,point+[x,y])),3,(255,255,0),-1)
        if result.contour is not None:
            bx,by,bw,bh=cv2.boundingRect(result.contour)
            color=(0,220,80) if result.status==Status.OK else (0,180,255)
            cv2.rectangle(out,(x+bx,y+by),(x+bx+bw,y+by+bh),color,2)
            tag=tag_override or (result.label.upper() if result.status==Status.OK else "UNKNOWN")
            font=cv2.FONT_HERSHEY_SIMPLEX
            tw,th=cv2.getTextSize(tag,font,.6,2)[0]
            tx=max(6,min(x+bx,image.shape[1]-tw-8));ty=min(image.shape[0]-30,y+by+bh+24)
            cv2.putText(out,tag,(tx,ty),font,.6,(0,0,0),4)
            cv2.putText(out,tag,(tx,ty),font,.6,color,2)
        lines = [f"{result.label.upper()} | {result.status.name}"]
        m = result.measurements
        if m:
            lines += [f"C {m['circularity']:.3f} (raw {m['raw_circularity']:.3f})  R {m['circle_radius_px']:.1f}px",
                      f"Circle {m['circle_fill']:.3f}  Rect {m['rectangle_fill']:.3f}  Corners {m['corners']}",
                      f"Solidity {m['solidity']:.3f}  Aspect {m['aspect']:.3f}"]
        for i,text in enumerate(lines):
            position = (12,26+i*23)
            cv2.putText(out,text,position,cv2.FONT_HERSHEY_SIMPLEX,0.52,(0,0,0),3)
            cv2.putText(out,text,position,cv2.FONT_HERSHEY_SIMPLEX,0.52,(0,240,255),1)
        return out

def check_model(classifier, allow_demo=False):
    if not classifier.ready:
        raise ValueError(classifier.model_issue or "No matching calibration. Collect samples and run calibrate.")
    if classifier.model and classifier.model.get("demo") and not allow_demo:
        raise ValueError("Synthetic model refused. Calibrate with real samples, or use --allow-demo for offline tests.")


class CalibrationError(ValueError):
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report

def build_model(config, images_by_label, *, demo=False):
    classifier = Classifier(config, model={})
    report = {"accepted": False, "minimum_per_class": MIN_CALIBRATION_SAMPLES,
              "counts": {}, "errors": [], "results": []}
    samples, all_hashes, frame_shape = {}, set(), None
    unexpected = set(images_by_label)-set(CLASSES)
    if unexpected:
        report["errors"].append(f"Unexpected labels {sorted(unexpected)}; never relabel old egg samples")
    for label in CLASSES:
        rows = []
        for name,image in images_by_label.get(label, []):
            result = classifier.extract(image)
            if result.status == Status.OK:
                result.label, result.class_checks = decide(result.measurements, config)
                result.status = Status.OK if result.label != "unknown" else Status.AMBIGUOUS
                result.reason = decision_reason(result.label, result.class_checks)
            entry = {"file": str(name), "expected": label, **result.record()}
            valid = result.status == Status.OK and result.label == label
            if not valid:
                report["errors"].append(f"{name}: expected {label}; {result.label}/{result.status.name}: {result.reason}")
            if isinstance(image,np.ndarray) and image.size:
                shape = list(image.shape)
                if frame_shape is not None and shape != frame_shape:
                    valid = False
                    report["errors"].append(f"{name}: inconsistent image dimensions")
                frame_shape = frame_shape or shape
                digest = hashlib.sha256(image.tobytes()).hexdigest()
                entry["image_sha256"] = digest
                if digest in all_hashes:
                    valid = False
                    report["errors"].append(f"{name}: duplicate image; capture a different example")
                all_hashes.add(digest)
                if valid:
                    rows.append({"sample": str(name), "image_sha256": digest,
                                 "measurements": result.measurements, "class_checks": result.class_checks})
            report["results"].append(entry)
        samples[label] = rows
        report["counts"][label] = len(rows)
        if len(rows) < MIN_CALIBRATION_SAMPLES:
            report["errors"].append(f"{label}: at least {MIN_CALIBRATION_SAMPLES} distinct passing samples required; found {len(rows)}")
    if report["errors"]:
        raise CalibrationError("Calibration refused; see calibration report for measurements and failed checks.", report)
    report["accepted"] = True
    return {"version": MODEL_VERSION, "method": "geometry", "classes": list(CLASSES),
            "demo": demo, "segmentation": signature(config["vision"]),
            "camera_profile": camera_profile(config), "geometry": geometry_profile(config),
            "frame_shape": frame_shape, "samples": samples, "calibration_report": report}
