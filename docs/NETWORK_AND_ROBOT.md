# Windows setup and robot connection

## Install the application

Install 64-bit Python 3.13 with Tk support and the Python launcher. Clone or extract the repository and open PowerShell in its root directory.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run.cmd control
```

The private environment belongs to this checkout. Calling its interpreter directly makes `Activate.ps1` optional. The original development environment was the course's `Vision_en_Robotica\.venv`, using Python 3.13.15.

To use an existing course installation, select its interpreter explicitly:

```powershell
$env:VISION_SORTER_PYTHON = "C:\path\to\Vision_en_Robotica\.venv\Scripts\python.exe"
.\run.cmd control
```

The launcher checks the explicit interpreter, the repository-local environment, and then the relative course environment. Install the listed requirements into a fresh repository environment if the selected interpreter lacks a dependency.

The course's training environment, `%LOCALAPPDATA%\VisionRobotica\vision_robotica_dl`, serves the deep-learning examples using Python 3.11 or 3.12. Normal operation uses OpenCV DNN in the Python 3.13 environment. The optional research tools `tools/test_teachable_export.py --archive <export.zip>` and `tools/export_shape_network.py` require their separate model-preparation dependencies, including Keras, PyTorch, h5py, and ONNX.

## Confirm the camera

Connect the inspection camera and run:

```powershell
.\run.cmd preview
```

The shipped configuration selects OpenCV index `0`, DSHOW, and 1280 × 720. Enumeration can change after reconnecting devices. Confirm the displayed camera with **C**, choose the inspection region with **R**, save segmentation settings with **S**, and exit with **Q**. Select another index explicitly if necessary. The program reports a selected-camera failure.

Check that the mask contains one complete object. The current `hsv_or_dark` mode supports saturated pieces and the dark cylinder. [Calibration and measurements](CALIBRATION.md) explains adjustment and validation.

## Configure Ethernet

Connect the computer and UR5 control box using Ethernet. A USB-to-Ethernet adapter supplies the computer interface when needed.

| Device or service | Setting |
|---|---|
| Computer Ethernet adapter | 192.168.10.1 |
| UR5 controller | 192.168.10.2 |
| Subnet mask | 255.255.255.0 |
| Python classification listener | TCP 50000 |
| Python operator listener | TCP 50001 |

Set the addresses in the computer adapter's IPv4 properties and the pendant network settings. For an isolated direct connection, gateway and DNS can be left empty where supported. Permit the selected Python executable or these inbound TCP ports through Windows Firewall for the robot-facing connection. Choose the Ethernet adapter's address in the interface. The stored loopback address `127.0.0.1` supports offline rehearsal.

The UR5 initiates both connections to Python. Classification carries capture requests and results. Operator control carries supervised commands and state reports. [Protocol reference](PROTOCOL.md)

## Load the pendant package

Copy the complete `robot/PalletNav_ba730511` directory to USB. It contains the URP, `nav_ba730511.script`, `default.installation`, and `default.variables`.

Open the URP on compatible CB3 PolyScope 3.15.8. If prompted, choose the matching script beside it. Check the selected installation and gripper configuration. The preserved coordinates, joint configurations, payload, and pallet geometry belong to the demonstrated cell.

Prepare the taught initial pose `Punto_de_paso_8`, then open **Start sorter.cmd**, choose a classifier, and click **Connect PC**. Press Play on the pendant. After **ROBOT CONNECTED** appears, follow the [operator guide](PALLET_SORT_OPERATOR.md).

Each release has a matching helper and build identifier. A mismatch is rejected during the operator connection. The application also uses the camera sequence and operator release manifests, so keep the supporting `robot` directories with the application.

## References

The integration follows Universal Robots' TCP client and CB-series scripting documentation. Operational controls must be used with the cell's actual safeguarding arrangement. [TCP client guide](https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/tcp-ip-client.html) · [CB-series script manual](https://www.universal-robots.com/download/manuals-cb-series/script/script-manual-cb-series-sw3154/) · [Safeguard guidance](https://www.universal-robots.com/articles/ur/application-installation/connecting-an-emergency-stop-device-vs-a-safeguard-protective-device/)
