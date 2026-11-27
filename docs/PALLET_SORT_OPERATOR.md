# PalletSort Operator

## Load the matching release

Copy the complete `PalletNav_ba730511` folder onto the USB. It contains `PalletNav_ba730511.urp`, `nav_ba730511.script`, `default.installation` and `default.variables`. Open that URP in PolyScope 3.15.8. If PolyScope asks for a script, select the matching helper from the same folder. Check the selected installation and Robotiq gripper configuration.

Open **Start sorter.cmd**, choose Classic vision or Neural network, and click **Connect PC**. The existing Ethernet configuration uses the PC at `192.168.10.1`, vision port `50000` and control port `50001`. Bring the robot to its taught initial joint pose **Punto_de_paso_8** using your lab’s procedure. Press Play on the pendant. When the window reports **ROBOT CONNECTED**, either tab is available. Opening a tab only changes the view.

For a rehearsal with synthetic images and loopback connections, run `run.cmd control`. For the original 45 mm pendant program, use its original files and `run.cmd control --live --legacy-45mm`.

## Batch progress

- **Start 12-object batch** begins a fresh count after you confirm the 12 mixed parts, six of each class, clear destinations, empty gripper and docked camera. Starting from a browsed pose first takes the taught withdrawal route back to Home.
- **Pause** stops the belt and lets the current arm movement, grip or capture finish. Wait for **Paused**. **Continue** resumes the next action. A sensor wait retains its remaining timeout. Pose browsing is locked throughout the batch, including while paused.
- Switch the classifier in the top bar while idle, paused, complete or waiting for a retry. A confirmed classification stays with its object. The next capture uses the newly selected method. A failed model load keeps the working classifier.
- **Full cycle stop** first requests a pause. The confirmation appears after the robot reports that its action has ended and the belt is off. Check the drop zone before confirming. A held part will be released at the stopped position. A held camera goes back through its taught dock sequence. The arm uses the withdrawal for its last completed step and returns to the taught joint Home. Cancelling leaves the batch on hold. Destination counts record parts released by the normal pallet routines. Reconcile any dropped or in-transit part before starting another batch.
- On ordinary completion, the arm clears the destination pallet via **Punto_de_paso_9** and returns to **Punto_de_paso_8**. The final counts stay visible. Refill the source and clear the destinations before starting the next batch.

**STOP MOTION** is the separate immediate operational stop. A stop or communications fault during motion can leave a part or camera in the gripper. Recover the cell on the pendant. A real pendant Stop ends the URP. After reconciling the cell and restoring the initial pose, press Play again. The same PC window accepts the fresh session and waits for your next command.

## An object needs another inspection

After the existing automatic image attempts, an empty, ambiguous, multiple-object, clipped or unrecognized scene leaves the robot holding the camera at **PicturePoint** with the belt off. Follow the lab’s safeguarded access procedure to reposition the part. The GUI pause is a process control. Once everyone is clear and safeguards are restored, choose **Retry inspection**. Each retry takes a fresh image with a new request ID for the same object. The two pallet counters advance only on a successful placement.

Camera failures, timeouts, stale replies and communications faults require recovery. If the pendant program or Ethernet session ended during access, use the restart procedure above. Universal Robots describes the distinction between operational control and the cell’s safeguarding functions in its [safeguard guidance](https://www.universal-robots.com/articles/ur/application-installation/connecting-an-emergency-stop-device-vs-a-safeguard-protective-device/).

## Taught steps

**Next** and **Previous** move one row from the last reached pose and wait there. From **Source 02 · approach**, pressing **Previous** reaches **Source 01 · exit**. Pressing it again visits **Source 01 · slot** after you confirm it is empty. Row changes and station transfers use taught clearance points. **Previous** reaches Home only when Home is the preceding row. **Skip to selected** withdraws, passes through Home and approaches the highlighted row.

The list includes the source’s 12 slots and both destinations’ six slots each, with approach, slot and exit entries. Low targets require confirmation that the selected space is empty. Camera-dock browsing uses its approach and exit with the camera docked. These visits use the empty gripper and leave batch counts alone.

## First physical checkout

The new Home transfers, recovery movements and empty-tool routes connect existing taught poses in new combinations. Check them in compatible CB3 PolyScope/URSim and then at reduced speed under the lab’s commissioning procedure, particularly low-slot withdrawals and camera docking. Unknown geometry or joint clearance cannot be established from the offline state-machine tests. The physical commissioning flags and the 45 mm pallet releases come from the proven baseline.
