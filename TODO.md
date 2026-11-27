# Future work

The demonstrated system coordinates the camera, computer, conveyor, and UR5. The following extensions address the extra handling and configuration needed by the current arrangement.

- [ ] Replace the conveyor object-arrival sensor with a mounted camera detector. Compare classic segmentation and neural detection, including detection stability, capture timing, and the conveyor stop condition.
- [ ] Capture the complete source pallet before a batch. Associate classifications with taught slots, store that map, and update it as objects are removed.
- [ ] Extend inspection to freely positioned objects. Calibrate the camera and camera-to-robot transformation, estimate object centers in the working plane, and validate pickup positions.
- [ ] Evaluate an integrated or industrial robot-mounted camera. Check CB3 compatibility, image access, mounting, field of view, lighting, and the effect of the tool on taught routes.
- [ ] Train with a dataset of the actual cylinders and cubes under the expected inspection conditions. Use independent training and validation captures, include rough edges and difficult scenes, and evaluate the course's local training and ONNX export workflow.
- [ ] Measure classification accuracy, opposite-class decisions, uncertain results, processing latency, and cycle time using independent samples. Compare both classifiers under the same conditions.

The available local course materials include `deep_learning/hello_deep_learning.ipynb` and `deep_learning/01_comandos_visuales_webots/34_cnn_transfer_learning.ipynb`, with adjacent `train.py` and `export_onnx.py` examples. Use the version supplied with the course when a file is absent from the public repository. Credit belongs to César Martínez Torres. [Course author](https://github.com/cesar-martinez-torres) · [Public course repository](https://github.com/cesar-martinez-torres/LRT4012_Vision_en_Robotica)

The course training environment, `%LOCALAPPDATA%\VisionRobotica\vision_robotica_dl`, uses Python 3.11 or 3.12 according to its setup guide. Its dependencies are separate from the Python 3.13 sorter runtime. The current model was trained with Four Shapes through Teachable Machine. A replacement model must reproduce or deliberately revise the expected preprocessing and label mapping.
