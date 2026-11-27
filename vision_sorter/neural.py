"""Two-class Teachable Machine inference on a centered silhouette, using OpenCV DNN."""
from __future__ import annotations

import hashlib
import json
from threading import Lock

import cv2
import numpy as np

from .config import ROOT
from .vision import Classifier, Result, Status

MODEL_DIR = ROOT / "assets/neural"
SHAPES = {"Square": "cube", "Circle": "cylinder"}


def silhouette_blob(mask, contour):
    x, y, w, h = cv2.boundingRect(contour)
    scale = 224 * 0.55 / max(w, h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(mask[y:y+h, x:x+w], (width, height), interpolation=cv2.INTER_AREA)
    canvas = np.full((224, 224), 255, dtype=np.uint8)
    left, top = (224-width)//2, (224-height)//2
    canvas[top:top+height, left:left+width] = 255 - resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
    return cv2.dnn.blobFromImage(rgb.astype(np.float32) / 127.5 - 1.0)


class ShapeNetwork:
    def __init__(self):
        try:
            meta = json.loads((MODEL_DIR / "model.json").read_text(encoding="utf8"))
            raw = (MODEL_DIR / "four_shapes.onnx").read_bytes()
            self.labels = tuple(meta["labels"])
            self.digest = hashlib.sha256(raw).hexdigest()
            if self.digest != meta["sha256"] or self.labels != ("Square", "Circle"):
                raise ValueError("Model weights or labels do not match the four-shapes export")
            self.net = cv2.dnn.readNetFromONNX(np.frombuffer(raw, np.uint8))
            self.lock = Lock()
            self.scores(np.zeros((1, 3, 224, 224), dtype=np.float32))
        except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
            raise ValueError(f"Neural network unavailable: {exc}") from exc

    def scores(self, blob):
        # Preview and TCP inspection can use the same net on different threads.
        with self.lock:
            self.net.setInput(blob)
            output = self.net.forward().copy()
        if (output.shape != (1, 2) or not np.isfinite(output).all() or
                (output < 0).any() or (output > 1).any() or abs(float(output.sum())-1) > 1e-4):
            raise ValueError("Invalid network probability vector")
        return {SHAPES[label]: float(prob) for label, prob in zip(self.labels, output[0])}


class NeuralClassifier(Classifier):
    method = "neural"

    def __init__(self, config, network=None):
        super().__init__(config, model={})
        self.network = network if network is not None else ShapeNetwork()
        self.min_confidence = config["neural"]["min_confidence"]

    @property
    def ready(self):
        return True

    def classify(self, image):
        expected = self.config["camera"]
        if isinstance(image, np.ndarray) and image.shape[:2] != (expected["height"], expected["width"]):
            return Result(status=Status.CAMERA, reason="Frame dimensions differ from the configured camera")
        result = self.extract(image)
        if result.status != Status.OK:
            return result
        try:
            result.scores = self.network.scores(silhouette_blob(result.mask, result.contour))
        except (ValueError, cv2.error) as exc:
            result.status, result.reason = Status.INTERNAL, f"Neural inference failed: {exc}"
            return result
        label = max(result.scores, key=result.scores.get)
        score = result.scores[label]
        # A two-class softmax can be confident on unfamiliar objects. Require a
        # plausible footprint for the predicted class while allowing imperfect corners.
        checks = result.class_checks[label]["checks"]
        footprint = ("solidity", "aspect", "circle_fill", "rectangle_fill")
        if score < self.min_confidence:
            result.status, result.reason = Status.AMBIGUOUS, f"Neural score {score:.3f} below {self.min_confidence:.2f}"
        elif result.measurements["corners"] < 4 or not all(checks[k]["passed"] for k in footprint):
            result.status, result.reason = Status.AMBIGUOUS, f"Footprint inconsistent with neural prediction {label}"
        else:
            result.label, result.reason = label, f"Neural network: {label} ({score:.1%})"
        return result
