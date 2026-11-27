# Change record

## Public repository packaging

- Added standalone Windows environment setup and portable interpreter selection.
- Documented the current PalletNav operator, classifiers, and offline simulation.
- Included demonstration stills, credits, source references, and future work.
- Collected the small archived inputs required by regression tests as fixtures.
- Preserved the supplied robot releases and source exports.

## PalletNav operator

The current release, `PalletNav_ba730511`, combines batch sorting and taught-pose navigation in one pendant session. Next and Previous follow adjacent catalog rows through taught clearance points. Skip to selected withdraws through Home. Batch operation supports pause/continue, classifier switching at supported states, a controlled full-cycle stop, and operator-requested inspection retry.

## Camera inspection and neural classification

The camera sequence uses the taught physical export from November 17. The robot picks up the camera, waits for classification at PicturePoint, returns the camera, and executes the corresponding placement branch. Neural classification uses the supplied Teachable Machine shape model converted to ONNX, with silhouette preprocessing and geometric acceptance checks.

## Cylinder/cube geometry

This revision replaced egg/reference-contour matching with regularized contour measurements. It added enclosing-circle coverage, rectangular coverage, dominant corners, solidity, and configurable bounds, together with rough-boundary and invalid-scene tests.

## Initial implementation

The first implementation supplied selected-camera acquisition, inspection-region controls, TCP request identifiers, duplicate-result caching, image auditing, and an offline simulator based on the original packaging-line program. Earlier robot releases remain available for source history and regression checks.
