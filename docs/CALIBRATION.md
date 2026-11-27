# Cylinder/cube calibration and rough-edge diagnostics

Use a repeatable overhead view of upright cylinders and cubes resting on a flat face. The robot
holds the camera at PicturePoint during inspection. Classification requires the visible
circular or square silhouette and returns the class used by the taught placement sequence.

## Segmentation and fresh camera frames

The current config selects index 0 / DSHOW. Preview and confirm with C; R selects the ROI.
A failed selected camera never causes webcam fallback. Reconfirm after USB enumeration changes.

HSV limits are inclusive, with H 0..179 and S/V 0..255. The current hsv_or_dark mode also
segments low-value dark objects. Adjust preview sliders until exactly one complete
object is white and machinery is black; S saves. Normal mask cleanup uses an odd elliptical
morphology kernel. Empty scenes, multiple significant contours and clipped objects are rejected.

For pale objects, clear the belt, run `run.cmd background`, then press SPACE.
Background mode thresholds per-channel absolute difference from that empty image.
Its content hash, resolution, lighting and camera view must remain consistent.
Background delta is editable in preview. Moving belt texture or shadows can cause rejection.

Acquisition continuously drains camera frames. Each request waits for a read started after the
request; robot settling occurs before sending CAPTURE. This is a software fresh-frame check, not
a hardware exposure trigger. Check the saved real images during commissioning.
The existing 15-second startup budget and 0.9-second capture budget are preserved.

## Geometry measurements

The segmented contour is retained unchanged for diagnostics. Its convex hull removes small inward
notches. approxPolyDP gently simplifies that hull with epsilon =
geometry.outline_epsilon_fraction (0.005) times the largest rotated hull dimension.
Using a rotated dimension keeps smoothing comparable as the object rotates.

Area A and perimeter P come from the same regularized outline. Fit the enclosing circle radius R
and the minimum-area rotated rectangle width/height to that outline. A second approximation uses
vision.polygon_epsilon (0.02) times its perimeter to identify dominant corners.

| Measurement | Formula | Cylinder initial bound | Cube initial bound |
|---|---|---|---|
| Circularity | 4*pi*A/P^2 | >=0.88 | 0.70..0.87 |
| Circle fill | A/(pi*R^2) | >=0.85 | 0.50..0.78 |
| Rectangle fill | A/(width*height) | 0.65..0.86 | >=0.88 |
| Dominant vertices | Coarse polygon | >=7 | exactly 4 |
| Solidity | original area / hull area | >=0.80 | >=0.80 |
| Aspect | longer/shorter rotated side | <=1.20 | <=1.20 |
| Corners | coarse interior angles | - | convex, all 70..110 degrees |

An ideal circle has circularity 1 and rectangle fill about 0.785. An ideal square has
circularity about 0.785 and circle fill about 0.637. Jagged raw perimeters can make raw
circularity much lower. Radius is now measured explicitly in pixels; it is not a distance in mm.

All applicable bounds must pass. Exactly one passing class is accepted; zero or two means UNKNOWN.
Convexification cannot rescue severe damage automatically: original solidity remains a gate.
Some small, strongly jagged squares may retain five dominant corners and be held; do not force
them to a pallet by discarding the corner check.

These configured bounds describe the geometric acceptance policy. Physical performance is
established by independent validation under the intended inspection conditions.
Operations follow [OpenCV contour features](https://docs.opencv.org/4.13.0/dd/d49/tutorial_py_contour_features.html).

## Fresh calibration

The shipped allow_configured_geometry setting permits the configured bounds when a saved
profile is absent. A saved profile records the sample provenance and binds the measurements
to the camera and segmentation settings. Collect fresh examples when changing the setup.

Archive old egg/cube samples and profiles inside this project. Egg/reference model version 1 is
explicitly refused; version 2 stores geometric bounds and a sample manifest, without contour matching.

```powershell
.\run.cmd capture --label cylinder --count 5
.\run.cmd capture --label cube --count 5
.\run.cmd calibrate
```

Collect at least five distinct images per class, preferably more. Reposition/rotate the pieces and
vary actual colors and normal lighting. SPACE saves one image at a time. Repeating an identical
image is refused. All calibration samples must share frame dimensions, camera and segmentation.

Calibration evaluates every supplied example against the current bounds. If any example is wrong,
unknown or invalid, no new profile is written. outputs/calibration_report.json contains errors,
per-image measurements, both class gate lists and the rejected contours. The previous profile
remains on disk, but changed settings make it ineligible at runtime.

Inspect those reports before editing config.json geometry bounds. Fix segmentation, perspective
or lighting first. Bounds are never automatically widened to fit examples. Re-run calibration
after any geometric bound or approximation change. Such changes invalidate the old profile.
Changing geometry bounds alone does not invalidate captured pixel data.

Camera index/backend/requested format, actual frame dimensions, ROI/segmentation and background
content are tied to the profile. Changes require fresh data as appropriate. Physical camera motion
cannot be detected by its index: recollect after moving it. Operational startup timing does not
invalidate calibration. There is no generic synthetic profile in assets/model.json.

## Audit fields

Inspection JSON keeps raw_area_px, raw_perimeter_px and raw_circularity for the original contour.
area_px, perimeter_px and circularity describe the regularized outline. Also recorded:
circle_radius_px/center, circle_fill, rectangle_fill/width/height/angle, aspect, solidity,
hull_area_px, corners, corner_angles_deg and regularization_epsilon_px.

original_contour, regularized_outline and coarse_polygon use ROI pixel coordinates.
class_checks contains each class's passed flag, failed_checks and every numeric bound/actual value.
Annotated images overlay raw contour (green), outline (magenta) and dominant corners (cyan).
Classic geometric decisions have an empty scores field. Neural decisions include class scores
and the model hash, as described in [Classifier details](CLASSIFIERS.md).

## Independent validation

Collect at least 20 new images/class under validation/cylinder and validation/cube, separate
from calibration. Include expected roughness, rotation, size, colors and light variation.
Also test empty, clipped, multiple-object, heavily damaged and non-target scenes.

```powershell
.\run.cmd evaluate ".\validation"
```

outputs/validation.json includes each result and all geometric checks. Acceptance is >=95% correct,
zero opposite-pallet decisions, >=20/class, and no exact decoded-image overlap with calibration.
UNKNOWN counts against accuracy. Exact duplicate detection cannot prove broader independence;
use separately captured objects/placements and avoid tuning on the validation set.

The demo and offline smoke reports are marked synthetic and establish implementation behavior.
The recorded physical demonstration documents the supplied cell. Validate a new camera or
robot arrangement with its own captured images and pendant checkout.
