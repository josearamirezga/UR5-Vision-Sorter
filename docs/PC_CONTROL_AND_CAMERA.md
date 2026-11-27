# Operator, camera, and offline rehearsal

The current interface opens the PalletNav operator. Its two views are **Batch progress** and **Taught steps**. The matching pendant package is `robot/PalletNav_ba730511`. The [operator guide](PALLET_SORT_OPERATOR.md) describes the controls and the [network guide](NETWORK_AND_ROBOT.md) covers setup.

## Inspection sequence

Each cycle feeds an object from a taught source slot to the conveyor. The sensor signal coordinates the conveyor stop. The robot transfers the object to the taught inspection location, opens the gripper, picks up the camera, and moves to `PicturePoint`.

At this position, the robot requests a fresh image and waits for its matching result. Python applies the selected segmentation and classifier. The robot returns the camera to its dock and retrieves the object for the accepted cylinder or cube branch. The source has twelve slots and each destination has six.

The conveyor stays off during inspection and handling. An unresolved scene enters the inspection-retry state with the camera at `PicturePoint`. Reposition the object using the cell's safeguarded access procedure, restore operating conditions, and choose **Retry inspection**. A new request identifies the new image attempt.

## Offline operation

Run `run.cmd control` to use the interface with synthetic images and a virtual robot peer on loopback TCP. **Connect simulator** establishes the simulated session. The batch and pose controls use the same supervisory state transitions as the physical interface.

The 3D scene displays configured objects and taught positions. It visualizes the sequence and cell assumptions. Offline tests check communication and program behavior. Physical reach, cable routing, gripper engagement, and collision clearance must be established at the cell.

## Classifier selection and images

Choose **Classic vision** or **Neural network** while idle, paused, complete, or waiting for inspection retry. A confirmed classification stays attached to its object. The next capture uses the newly selected method.

The inspection view shows the capture, silhouette, and diagnostics. One capture component owns the camera, and each request waits for a newly read frame. A selected-camera failure produces a reported failure. Neural inference evaluates the silhouette in a centered 224 × 224 image. [Classifier details](CLASSIFIERS.md)

## Communication and releases

Classification uses TCP 50000. Operator control uses TCP 50001 and validates the pendant build identifier before accepting commands. The current operator reports sixteen numeric fields. Historical releases used different command sets and report layouts. Load the package named in the current README together with its matching helper. [Protocol reference](PROTOCOL.md)

Earlier camera-inspection, pose-visit, and 45 mm releases are preserved in `robot` for source history and regression tests. Their menus and commissioning states belong to those releases.
