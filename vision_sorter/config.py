"""Project-contained configuration; importing this module changes no files."""
from __future__ import annotations
import copy
import json
import math
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULTS = {
    "camera": {"index": 1, "backend": "DSHOW", "width": 1280, "height": 720,
               "fps": 30, "warmup_frames": 10, "timeout_s": 0.9, "startup_timeout_s": 15.0, "confirmed": False},
    "vision": {"roi": None, "mode": "hsv", "hsv_low": [0, 60, 45],
               "hsv_high": [179, 255, 255], "background": "assets/background.png",
               "background_threshold": 35, "morph_kernel": 3,
               "min_area_fraction": 0.003, "max_area_fraction": 0.80,
               "border_margin_px": 3, "polygon_epsilon": 0.02,
               "dark_value_max": 50, "fill_holes": True,
               "model": "assets/model.json", "allow_configured_geometry": False},
    "geometry": {"outline_epsilon_fraction": 0.005, "solidity_min": 0.80, "aspect_max": 1.20,
                 "cylinder_circularity_min": 0.88, "cylinder_circle_fill_min": 0.85,
                 "cylinder_rectangle_fill_min": 0.65, "cylinder_rectangle_fill_max": 0.86,
                 "cylinder_vertices_min": 7,
                 "cube_circularity_min": 0.70, "cube_circularity_max": 0.87,
                 "cube_circle_fill_min": 0.50, "cube_circle_fill_max": 0.78,
                 "cube_rectangle_fill_min": 0.88, "cube_vertices": 4,
                 "cube_corner_angle_min_deg": 70.0, "cube_corner_angle_max_deg": 110.0},
    "neural": {"min_confidence": 0.90},
    "network": {"host": "127.0.0.1", "port": 50000, "inspection_deadline_s": 4.0,
                "partial_request_timeout_s": 4.0},
    "control": {"host": "127.0.0.1", "port": 50001, "heartbeat_s": 0.25, "timeout_s": 2.0},
    "storage": {"samples": "samples", "runs": "outputs/inspections"}
}

def project_path(value: str | Path) -> Path:
    path = (ROOT / value).resolve()
    if path != ROOT and ROOT not in path.parents:
        raise ValueError("Output/configuration paths must stay inside this project.")
    return path

def save_json(path: Path, data) -> None:
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)

def load(path: str | Path = "config.json") -> dict:
    path = project_path(path)
    data = copy.deepcopy(DEFAULTS)
    if path.exists():
        supplied = json.loads(path.read_text(encoding="utf-8"))
        for group, values in supplied.items():
            if group not in data or not isinstance(values, dict):
                raise ValueError(f"Invalid configuration group: {group}")
            if group == "vision":
                obsolete = set(values) & {"max_score", "min_margin"}
                if obsolete:
                    warnings.warn("Obsolete reference-matching settings ignored; fresh geometric calibration is required.", UserWarning)
                    values = {k:v for k,v in values.items() if k not in obsolete}
            unknown = set(values) - set(data[group])
            if unknown:
                raise ValueError(f"Unknown {group} settings: {sorted(unknown)}")
            data[group].update(values)
    validate(data)
    return data

def validate(c: dict) -> None:
    cam, v, n = c["camera"], c["vision"], c["network"]
    confidence = c["neural"]["min_confidence"]
    if type(confidence) not in (int, float) or not 0.5 < confidence <= 1.0:
        raise ValueError("neural.min_confidence must be greater than 0.5 and at most 1")
    if not isinstance(cam["index"], int) or cam["index"] < 0:
        raise ValueError("camera.index must be a nonnegative integer")
    if cam["backend"] not in ("DSHOW", "MSMF", "ANY"):
        raise ValueError("camera.backend must be DSHOW, MSMF, or ANY")
    if cam["width"] <= 0 or cam["height"] <= 0 or cam["fps"] <= 0 or cam["warmup_frames"] < 0:
        raise ValueError("Invalid camera dimensions, frame rate, or warmup")
    if not 0 < cam["startup_timeout_s"] <= 60:
        raise ValueError("camera.startup_timeout_s must be in (0, 60]")
    if not 0 < cam["timeout_s"] <= 1.5:
        raise ValueError("camera.timeout_s must be in (0, 1.5]")
    if not isinstance(v["allow_configured_geometry"], bool):
        raise ValueError("allow_configured_geometry must be true or false")
    if v["mode"] not in ("hsv", "hsv_or_dark", "background"):
        raise ValueError("vision.mode must be hsv, hsv_or_dark or background")
    for key, maxima in (("hsv_low", (179, 255, 255)), ("hsv_high", (179, 255, 255))):
        if len(v[key]) != 3 or any(not 0 <= x <= m for x, m in zip(v[key], maxima)):
            raise ValueError(f"Invalid {key}")
    if any(a > b for a, b in zip(v["hsv_low"], v["hsv_high"])):
        raise ValueError("hsv_low must not exceed hsv_high")
    if not 0 < v["min_area_fraction"] < v["max_area_fraction"] < 1:
        raise ValueError("Invalid contour area fractions")
    if v["morph_kernel"] < 1 or v["morph_kernel"] % 2 != 1:
        raise ValueError("morph_kernel must be a positive odd integer")
    if not 0 < v["polygon_epsilon"] < 0.1:
        raise ValueError("polygon_epsilon must be in (0, 0.1)")
    g = c["geometry"]
    if any(isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value)
           for value in g.values()):
        raise ValueError("Geometry settings must be finite numbers")
    if not 0 < g["outline_epsilon_fraction"] <= 0.02 or g["aspect_max"] < 1:
        raise ValueError("Invalid outline tolerance or aspect bound")
    for key, value in g.items():
        if any(word in key for word in ("circularity", "fill", "solidity")) and not 0 <= value <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    for prefix in ("cylinder_rectangle_fill", "cube_circularity", "cube_circle_fill", "cube_corner_angle"):
        suffix = "_deg" if prefix == "cube_corner_angle" else ""
        if g[prefix+"_min"+suffix] > g[prefix+"_max"+suffix]:
            raise ValueError(f"Reversed bounds: {prefix}")
    if not 0 < g["cube_corner_angle_min_deg"] <= g["cube_corner_angle_max_deg"] < 180:
        raise ValueError("Corner angles must be between 0 and 180 degrees")
    if g["cube_vertices"] != 4 or not isinstance(g["cube_vertices"], int):
        raise ValueError("Cube geometry requires exactly four vertices")
    if not isinstance(g["cylinder_vertices_min"],int) or g["cylinder_vertices_min"] < 7:
        raise ValueError("Cylinder requires at least seven coarse vertices")
    if not isinstance(v["dark_value_max"],int) or not 0 <= v["dark_value_max"] <= 255 or not isinstance(v["fill_holes"],bool):
        raise ValueError("Invalid dark threshold or hole-fill setting")
    ctrl=c["control"]
    if not isinstance(ctrl["port"],int) or not 0 <= ctrl["port"] <= 65535 or (ctrl["port"] and ctrl["port"]==n["port"]):
        raise ValueError("Control port must differ from vision port")
    if ctrl["heartbeat_s"]!=0.25 or ctrl["timeout_s"]!=2.0:
        raise ValueError("Control timing must match the CB3 controller: 0.25s heartbeat / 2s timeout")
    roi = v["roi"]
    if roi is not None and (len(roi) != 4 or any(not isinstance(x, int) for x in roi)
                            or min(roi[:2]) < 0 or min(roi[2:]) <= 0):
        raise ValueError("roi must be null or [x,y,width,height]")
    if not isinstance(n["port"], int) or not 0 <= n["port"] <= 65535:
        raise ValueError("Invalid TCP port")
    if not 0 < n["inspection_deadline_s"] <= 4.0 or n["partial_request_timeout_s"] <= 0:
        raise ValueError("Inspection deadline must be <=4 seconds; partial timeout must be positive")
    for key in ("model", "background"):
        project_path(v[key])
    for value in c["storage"].values():
        project_path(value)
