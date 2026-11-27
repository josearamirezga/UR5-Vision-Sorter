"""Geometry-only measurements and explicit acceptance gates; no contour templates."""
from __future__ import annotations
import math
import cv2
import numpy as np

CLASSES = ("cylinder", "cube")
METRIC_VERSION = 1

def profile(config):
    return {"metric_version": METRIC_VERSION, "bounds": dict(config["geometry"]),
            "coarse_epsilon_fraction": config["vision"]["polygon_epsilon"]}

def measure(contour, config):
    raw_area = float(cv2.contourArea(contour))
    raw_perimeter = float(cv2.arcLength(contour, True))
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    # Longest rotated dimension avoids orientation-dependent smoothing.
    (_, _), (hw, hh), _ = cv2.minAreaRect(hull)
    epsilon = config["geometry"]["outline_epsilon_fraction"] * max(hw, hh)
    outline = cv2.approxPolyDP(hull, epsilon, True)
    area = float(cv2.contourArea(outline))
    perimeter = float(cv2.arcLength(outline, True))
    center, radius = cv2.minEnclosingCircle(outline)
    rect_center, (width, height), angle = cv2.minAreaRect(outline)
    if min(raw_area, hull_area, area, perimeter, radius, width, height) <= 0:
        raise ValueError("Degenerate contour: cannot measure a closed object")
    coarse = cv2.approxPolyDP(outline, config["vision"]["polygon_epsilon"] * perimeter, True)
    points = coarse.reshape(-1, 2).astype(np.float64)
    angles = []
    for i, point in enumerate(points):
        a, b = points[i-1]-point, points[(i+1) % len(points)]-point
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denominator <= 0:
            raise ValueError("Degenerate corner")
        angles.append(math.degrees(math.acos(float(np.clip(np.dot(a,b)/denominator, -1, 1)))))
    values = {
        "raw_area_px": raw_area, "raw_perimeter_px": raw_perimeter,
        "raw_circularity": 4*math.pi*raw_area/(raw_perimeter**2),
        "hull_area_px": hull_area, "area_px": area, "perimeter_px": perimeter,
        "circularity": 4*math.pi*area/(perimeter**2),
        "circle_radius_px": float(radius), "circle_center_px": list(map(float,center)),
        "circle_fill": area/(math.pi*radius**2),
        "rectangle_fill": area/(width*height),
        "rectangle_width_px": float(width), "rectangle_height_px": float(height),
        "rectangle_center_px": list(map(float,rect_center)), "rectangle_angle_deg": float(angle),
        "aspect": max(width,height)/min(width,height), "solidity": raw_area/hull_area,
        "corners": len(points), "corner_angles_deg": angles,
        "coarse_convex": bool(cv2.isContourConvex(coarse)),
        "regularization_epsilon_px": float(epsilon),
        "raw_points": len(contour), "outline_points": len(outline)}
    return values, outline, coarse

def decide(m, config):
    """Return a class only if exactly one independent set of gates passes."""
    g = config["geometry"]
    diagnostics = {}
    for label in CLASSES:
        checks = {}
        def bound(name, actual, minimum=None, maximum=None):
            passed = math.isfinite(actual)
            if minimum is not None: passed = passed and actual >= minimum
            if maximum is not None: passed = passed and actual <= maximum
            entry = {"actual": actual, "passed": bool(passed)}
            if minimum is not None: entry["min"] = minimum
            if maximum is not None: entry["max"] = maximum
            checks[name] = entry
        bound("solidity", m["solidity"], g["solidity_min"])
        bound("aspect", m["aspect"], 1.0, g["aspect_max"])
        if label == "cylinder":
            bound("circularity", m["circularity"], g["cylinder_circularity_min"])
            bound("circle_fill", m["circle_fill"], g["cylinder_circle_fill_min"])
            bound("rectangle_fill", m["rectangle_fill"], g["cylinder_rectangle_fill_min"],
                  g["cylinder_rectangle_fill_max"])
            bound("corners", m["corners"], g["cylinder_vertices_min"])
        else:
            bound("circularity", m["circularity"], g["cube_circularity_min"], g["cube_circularity_max"])
            bound("circle_fill", m["circle_fill"], g["cube_circle_fill_min"], g["cube_circle_fill_max"])
            bound("rectangle_fill", m["rectangle_fill"], g["cube_rectangle_fill_min"])
            bound("corners", m["corners"], g["cube_vertices"], g["cube_vertices"])
            checks["convex"] = {"actual": m["coarse_convex"], "passed": m["coarse_convex"]}
            angles = m["corner_angles_deg"]
            checks["corner_angles"] = {
                "actual": angles, "min": g["cube_corner_angle_min_deg"],
                "max": g["cube_corner_angle_max_deg"],
                "passed": len(angles) == g["cube_vertices"] and all(
                    math.isfinite(a) and g["cube_corner_angle_min_deg"] <= a <= g["cube_corner_angle_max_deg"]
                    for a in angles)}
        failed = [name for name, check in checks.items() if not check["passed"]]
        diagnostics[label] = {"passed": not failed, "failed_checks": failed, "checks": checks}
    passing = [name for name, result in diagnostics.items() if result["passed"]]
    label = passing[0] if len(passing) == 1 else "unknown"
    return label, diagnostics

def decision_reason(label, diagnostics):
    if label != "unknown":
        return f"Only {label} passed all geometric checks"
    if all(d["passed"] for d in diagnostics.values()):
        return "Both classes passed; overlapping bounds require recalibration"
    return "; ".join(f"{name} failed: {', '.join(d['failed_checks'])}" for name,d in diagnostics.items())
