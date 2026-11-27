# Credits and references

## Team and project origins

The current project team includes [josearamirezga](https://github.com/josearamirezga), [AlonsoVital](https://github.com/AlonsoVital), and [michellerosa0408-ctrl](https://github.com/michellerosa0408-ctrl). GitHub records code contributions through each person's commits.

The predecessor packaging-line project names **Jose Abel Ramirez Garcia** and **Ashley Michelle Rosa Corral** as authors. Its material-based sorting sequence, conveyor integration, pallet arrangement, and robot source exports provided the starting point for the vision extension. Their existing author credits are retained in the [source provenance](reference/README.md).

**César Martínez Torres** provided the course materials, computer-vision examples, and Python environment on which the project was developed. His deep-learning examples support the proposed local-training extension. The inherited course license carries Copyright (c) 2025 Cesar-Martinez-Torres. [Author profile](https://github.com/cesar-martinez-torres) · [Public course repository](https://github.com/cesar-martinez-torres/LRT4012_Vision_en_Robotica)

## Robot and processing references

**Universal Robots** provides the UR5, PolyScope/URScript interfaces, and documentation used for integration. Existing project references cover TCP clients, CB-series scripting, runstate outputs, and safeguarding. [TCP client guide](https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/tcp-ip-client.html) · [CB-series script manual](https://www.universal-robots.com/download/manuals-cb-series/script/script-manual-cb-series-sw3154/) · [SW3.15 manual](https://s3-eu-west-1.amazonaws.com/ur-support-site/105200/scriptManual_SW3.15.pdf) · [Safeguard guidance](https://www.universal-robots.com/articles/ur/application-installation/connecting-an-emergency-stop-device-vs-a-safeguard-protective-device/)

**Robotiq Inc.** supplies the gripper integration. The preserved source exports identify `Robotiq_Grippers, 1.3.1, Robotiq Inc.` in their generated headers. These notices remain with the original script blocks. [Robotiq](https://robotiq.com/)

**OpenCV contributors** provide camera acquisition, segmentation, contour measurements, and ONNX inference through OpenCV DNN. The geometric classifier follows the documented contour and fitting operations. [OpenCV contour features](https://docs.opencv.org/4.13.0/dd/d49/tutorial_py_contour_features.html)

**NumPy**, **Matplotlib**, **Pillow**, **Python**, and **Tcl/Tk** provide numerical operations, scene plotting, imaging support, and the desktop interface. Their licenses accompany the installed packages. [NumPy](https://numpy.org/) · [Matplotlib](https://matplotlib.org/) · [Pillow](https://python-pillow.org/) · [Python](https://www.python.org/) · [Tcl/Tk](https://www.tcl.tk/)

## Model and dataset provenance

The **Four Shapes** dataset published by Kaggle user **smeschke** was selected for its shape silhouettes, including imperfect outlines. The deployed model uses the `Square` and `Circle` labels. Dataset files remain subject to their source terms. [Four Shapes](https://www.kaggle.com/datasets/smeschke/four-shapes)

**Google Creative Lab's Teachable Machine** was used to train and export the shape classifier. The project identifies its model family as MobileNet and preserves the source model hash and label order beside the deployed ONNX file. The preparation tools reference the official image preprocessing example. [Teachable Machine](https://teachablemachine.withgoogle.com/) · [Official Keras preprocessing example](https://github.com/googlecreativelab/teachablemachine-community/blob/master/snippets/markdown/image/tensorflow/keras.md)

The model preparation tools use **Keras**, **PyTorch**, **h5py**, and **ONNX** for compatibility checks and conversion. Runtime inference uses OpenCV. [Keras](https://keras.io/) · [PyTorch](https://pytorch.org/) · [h5py](https://www.h5py.org/) · [ONNX](https://onnx.ai/)

**Igor Galelyuka and Volodymyr Romanov** are credited for **ShapeDomainLab (2026)**, reviewed during dataset research. The archived source note identifies DOI `10.48788/DVUA/T8V83V` and CC BY 4.0. Its preview was used for dataset evaluation. The deployed classifier's training provenance is Four Shapes. [ShapeDomainLab source](https://doi.org/10.48788/DVUA/T8V83V)

## Attribution records

Robot exports retain their embedded notices. [Third-party notices](THIRD_PARTY_NOTICES.md) reproduces the inherited course license. The repository's MIT license covers original project code. Dataset, model, vendor, and dependency terms retain their respective scope.
