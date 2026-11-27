# Cylinder and cube classification

The camera observes an upright cylinder or a cube resting on a flat face. Classification uses the visible top-down silhouette. Its output chooses a taught placement branch, while the robot's positions come from the pendant program.

## Common image processing

The inspection region limits the image to the expected object area. The current `hsv_or_dark` mode combines HSV segmentation for saturated objects with a low-value threshold for dark objects. Background subtraction is available when an empty reference provides more reliable foreground separation. Morphological cleanup and hole filling produce the contour mask.

The program rejects an empty scene, multiple significant objects, an object touching the region boundary, and invalid image dimensions. These checks also apply before neural inference.

## Classic vision

The original contour is retained for diagnostics. Its convex hull removes small inward irregularities, then `approxPolyDP` simplifies the hull at 0.5% of its largest rotated dimension. Area and perimeter are measured on that same regularized outline. A second approximation at 2% of its perimeter identifies dominant corners.

| Measurement | Definition | Cylinder bounds | Cube bounds |
|---|---|---|---|
| Circularity | 4πA/P² | ≥ 0.88 | 0.70–0.87 |
| Circle fill | A/(πR²) | ≥ 0.85 | 0.50–0.78 |
| Rectangle fill | A/(w × h) | 0.65–0.86 | ≥ 0.88 |
| Dominant corners | Coarse polygon vertices | ≥ 7 | Exactly 4 |
| Interior angles | Coarse polygon angles | — | Convex, 70–110° |
| Aspect ratio | Longer / shorter rotated side | ≤ 1.20 | ≤ 1.20 |
| Solidity | Original area / convex-hull area | ≥ 0.80 | ≥ 0.80 |

A and P are the regularized area and perimeter, R is the enclosing-circle radius, and w and h are the rotated rectangle dimensions. Radius is measured in pixels. Solidity retains evidence of damage that convexification would cover.

A circle ideally fills its enclosing circle and occupies about 78.5% of its bounding rectangle. A square occupies its bounding rectangle and about 63.7% of its enclosing circle. Combining these measurements helps distinguish rough circular and square outlines. Exactly one class must pass all its checks.

The shipped configuration permits configured geometric bounds when a saved calibration profile is absent. A saved profile ties its bounds to the camera, segmentation, and sample settings. Physical performance depends on the operating conditions. [Calibration procedure](CALIBRATION.md) · [OpenCV contour operations](https://docs.opencv.org/4.13.0/dd/d49/tutorial_py_contour_features.html)

## Neural network

The deployed MobileNet-family classifier was trained through Teachable Machine using Square and Circle examples from Four Shapes. OpenCV DNN loads `assets/neural/four_shapes.onnx` after verifying its hash and label order.

Preprocessing crops the mask to its bounding box, preserves aspect ratio during resizing, and centers the silhouette in 224 × 224 pixels. The longest object dimension occupies 55% of the image. The network receives a black object on white background, three channels, and values normalized to [-1, 1].

The outputs map Square to cube and Circle to cylinder. The winning score must meet the configured 0.90 confidence threshold. The silhouette must also have at least four dominant corners and pass the predicted class's solidity, aspect ratio, circle-fill, and rectangle-fill checks. These gates help reject unfamiliar silhouettes even when the network gives a large score.

Both methods can return an uncertain result. The service takes one fresh automatic retry within its processing deadline. An unresolved scene enters the current operator's retry state. Camera and communication faults follow the recovery behavior in the [operator guide](PALLET_SORT_OPERATOR.md).

## Audit and evaluation

Each inspection stores the image, mask, annotated result, request identifier, measurements, classification, status, and timing. Neural records include model identity and scores. Classic records include each geometric check and its measured value.

Evaluate using separate captures from the final camera position. Include expected colors and edge roughness, together with empty, clipped, multiple-object, and non-target scenes. Report uncertain results alongside correct and incorrect decisions. The saved regression photographs demonstrate particular cases and do not establish a general accuracy estimate.
