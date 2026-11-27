# UR5 Vision Sorter

This project demonstrates how a UR5 can classify and sort objects using a camera and a direct Ethernet connection to a Python application. The source pallet contains twelve objects, six upright cylinders and six cubes. The robot feeds each object onto a conveyor, transfers it to the inspection position, picks up the camera, and waits at `PicturePoint` for the computer's classification. It then returns the camera and places the object on the corresponding destination pallet.

The work began with a packaging line that separated materials using a sensor. Vision provides the classification in this version, while the pendant program retains the taught motions, gripper actions, and conveyor control. The camera-handling sequence makes inspection repeatable and shows how image processing can be coordinated with a robot over Ethernet. The extra handling steps are part of the demonstration. Cycle-time improvements are listed in [TODO.md](TODO.md).

## Demonstration

![Robot and pallet arrangement](docs/images/cell-layout.jpg)

At 00:06, the recording shows the robot, conveyor, pallet arrangement, and camera dock.

![Camera inspection position](docs/images/camera-inspection.jpg)

At 00:36, the robot holds the camera above the object at the inspection position.

![Robot during the sorting sequence](docs/images/pallet-sequence.jpg)

At 00:52, the robot continues the handling sequence beside the pallets.

These stills come from the recorded physical demonstration. The foreground was cropped from the images. The full video is available to authorized viewers on request.

## Application and classifiers

The Windows interface provides a twelve-object batch, progress and destination counters, pause/continue, a full-cycle stop, inspection retries, and visits to taught poses. Classic vision and neural classification can be selected while idle, paused, complete, or waiting for a retry. A classification already accepted for an object stays associated with that object.

Both methods begin with segmentation. The application extracts a silhouette and rejects empty, clipped, and multiple-object scenes. Classic vision compares geometric measurements of the outline. The neural mode processes a centered silhouette with the included shape network, then checks confidence and consistency with the predicted geometry. Outputs are `cylinder`, `cube`, or `unknown`. The [classifier explanation](docs/CLASSIFIERS.md) gives the formulas, preprocessing, and thresholds.

The offline simulator uses the same interface and control state machine with synthetic images and loopback TCP. Its 3D view displays the configured scene and taught route. It supports checking program behavior and communication. Physical clearance, gripping, and camera placement require checking on the actual cell.

## Install and run on Windows

Install 64-bit Python 3.13 with Tk support and the Python launcher. Clone this repository or download and extract its ZIP, then open PowerShell in the project directory.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run.cmd control
```

These commands create a private environment, install the dependencies, and open the offline operator. Select a classifier, click **Connect simulator**, and use **Batch progress** or **Taught steps**. The commands use the environment's interpreter directly, so PowerShell activation is optional.

The development environment was Python **3.13.15** in the course's `Vision_en_Robotica\.venv`, with OpenCV **4.13.0.92**, NumPy **2.5.2**, Matplotlib **3.11.1**, and Pillow **12.3.0**. The deployed network runs through OpenCV DNN. The separate course deep-learning environment serves training work.

To reuse an existing course environment, select its interpreter for the current PowerShell session:

```powershell
$env:VISION_SORTER_PYTHON = "C:\path\to\Vision_en_Robotica\.venv\Scripts\python.exe"
.\run.cmd control
```

The launcher uses the explicitly selected interpreter first, then the repository's `.venv`, then the original relative course environment when available. See the [setup guide](docs/NETWORK_AND_ROBOT.md) for camera confirmation and physical operation.

## Run with the UR5

The current pendant package is [PalletNav_ba730511](robot/PalletNav_ba730511). Copy its whole folder to USB, including the URP, matching script, installation, and variables. Open `PalletNav_ba730511.urp` on compatible CB3 PolyScope 3.15.8. The installation and coordinates belong to the demonstrated cell and must be checked when using another setup.

The demonstrated static connection uses the computer at `192.168.10.1` and the UR5 at `192.168.10.2`, with subnet mask `255.255.255.0`. Python listens for classification on TCP **50000** and operator control on TCP **50001**. The UR5 opens both connections. A USB-to-Ethernet adapter can provide the computer's Ethernet interface.

Open **Start sorter.cmd**, choose a classifier and the robot-facing computer address, and click **Connect PC**. Start the matching pendant program from its taught initial pose. Once **ROBOT CONNECTED** appears, use the batch or taught-pose controls. The [operator guide](docs/PALLET_SORT_OPERATOR.md) covers pauses, retries, stops, and restarting a pendant session. The [protocol reference](docs/PROTOCOL.md) documents the two channels.

## Project files

| Location | Purpose |
|---|---|
| `vision_sorter/` | Camera acquisition, classifiers, TCP services, interface, and simulators |
| `robot/PalletNav_ba730511/` | Current pendant package |
| `robot/` and `reference/` | Supporting manifests, previous releases, and source exports used by builders and regression tests |
| `assets/neural/` | Deployed ONNX network and label/hash metadata |
| `presets/`, `config.json`, and `samples/` | Inspection settings and examples |
| `tests/` and `tools/` | Regression tests, offline checks, and builders |
| `docs/` | Operating instructions, technical explanation, and demonstration stills |

## Verification

From the project directory, run the offline checks with the selected environment:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B tools\offline_smoke.py
```

The tests exercise classification, invalid scenes, model integrity, TCP framing and duplicate handling, operator states, and preserved robot data. Saved photographs provide regression examples. Synthetic tests and a recorded demonstration do not establish a general classification-accuracy measurement. Use a separate validation set for a new inspection arrangement.

## Credits and references

**César Martínez Torres** provided the course materials, Python environment, and computer-vision examples supporting this work. His deep-learning materials also provide the reference for the planned training extension. [César Martínez Torres](https://github.com/cesar-martinez-torres) · [Vision course repository](https://github.com/cesar-martinez-torres/LRT4012_Vision_en_Robotica)

The project team includes [josearamirezga](https://github.com/josearamirezga), [AlonsoVital](https://github.com/AlonsoVital), and [michellerosa0408-ctrl](https://github.com/michellerosa0408-ctrl). The predecessor packaging-line project names **Jose Abel Ramirez Garcia** and **Ashley Michelle Rosa Corral** as its authors.

The [complete credits](CREDITS.md) identify the predecessor work, datasets, training/export tools, software libraries, and robot documentation. Original project code is distributed under the [MIT license](LICENSE). Existing source attributions and [third-party notices](THIRD_PARTY_NOTICES.md) accompany the relevant material.
