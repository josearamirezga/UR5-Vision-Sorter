"""Export the tested Teachable Machine MobileNet to an OpenCV-compatible ONNX graph.

Run with the course DL Python. Conversion uses the original H5 weights and the
previously verified Keras graph. Normal application startup only needs OpenCV.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work/teachable_machine_runtime/site_packages"))
import h5py

EXPORT = ROOT / "outputs/teachable_machine_tests_2026-11-18"
DEST = ROOT / "assets/neural"
LABELS = ["Square", "Circle"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = EXPORT / "model/keras_model_original.h5"
    keras = EXPORT / "model/keras_model_offline_keras3.keras"
    report = json.loads((EXPORT / "report.json").read_text())
    info = next(v for v in report.values() if isinstance(v, dict) and "native_model_sha256" in v)
    if (digest(keras), digest(source), info["labels"]) != (
        info["native_model_sha256"], info["source_h5_sha256"], LABELS
    ):
        raise ValueError("The source model or labels differ from the verified export")
    with zipfile.ZipFile(keras) as archive:
        graph = json.loads(archive.read("config.json"))["config"]
    arrays = {}
    with h5py.File(source) as h5:
        def collect(path, value):
            if isinstance(value, h5py.Dataset):
                layer, variable = path.rsplit("/", 2)[-2:]
                arrays[layer, variable.split(":")[0]] = value[()]
        h5.visititems(collect)
    nodes, initializers = [], []
    for layer in graph["layers"]:
        c = layer["config"]
        name, kind = c["name"], layer["class_name"]
        if kind == "InputLayer":
            continue
        args = layer["inbound_nodes"][0]["args"]
        if isinstance(args[0], list):
            args = args[0]
        inputs = [a["config"]["keras_history"][0] for a in args]

        def weight(key, transform=None):
            a = arrays.pop((name, key))
            value = transform(a) if transform else a
            wname = name + "_" + key
            initializers.append(numpy_helper.from_array(np.ascontiguousarray(value), wname))
            return wname

        attrs = {}
        if kind in ("Conv2D", "DepthwiseConv2D"):
            op = "Conv"
            if kind == "Conv2D":
                inputs.append(weight("kernel", lambda x: x.transpose(3, 2, 0, 1)))
            else:
                if c["depth_multiplier"] != 1:
                    raise ValueError("Unsupported depth multiplier")
                attrs["group"] = arrays[name, "depthwise_kernel"].shape[2]
                inputs.append(weight("depthwise_kernel", lambda x: x.transpose(2, 3, 0, 1)))
            attrs.update(kernel_shape=c["kernel_size"], strides=c["strides"],
                         dilations=c["dilation_rate"], auto_pad="SAME_UPPER" if c["padding"]=="same" else "VALID")
            if c["use_bias"]:
                inputs.append(weight("bias"))
        elif kind == "BatchNormalization":
            op = "BatchNormalization"
            inputs.extend(weight(k) for k in ("gamma", "beta", "moving_mean", "moving_variance"))
            attrs["epsilon"] = c["epsilon"]
        elif kind == "ZeroPadding2D":
            op = "Pad"
            (top, bottom), (left, right) = c["padding"]
            attrs["pads"] = [0, 0, top, left, 0, 0, bottom, right]
        elif kind == "ReLU":
            op = "Clip"
            attrs.update(min=0., max=c["max_value"])
        elif kind == "Add":
            op = "Add"
        elif kind == "GlobalAveragePooling2D":
            nodes.append(helper.make_node("GlobalAveragePool", inputs, [name + "_4d"]))
            op, inputs = "Flatten", [name + "_4d"]
        elif kind == "Dense":
            inputs.append(weight("kernel", lambda x: x.T))
            if c["use_bias"]:
                inputs.append(weight("bias"))
            else:
                # Opset 10 Gemm requires its third input. Zero preserves the bias-free layer.
                bias = name + "_zero"
                initializers.append(numpy_helper.from_array(np.zeros(c["units"], np.float32), bias))
                inputs.append(bias)
            nodes.append(helper.make_node("Gemm", inputs, [name + "_linear"], transB=1))
            op, inputs = {"relu": "Relu", "softmax": "Softmax"}[c["activation"]], [name + "_linear"]
        else:
            raise ValueError(f"Unsupported source layer {kind}")
        nodes.append(helper.make_node(op, inputs, [name], name=name, **attrs))
    if arrays:
        raise ValueError("Unused source weights")
    inp = helper.make_tensor_value_info(graph["input_layers"][0], TensorProto.FLOAT, [1,3,224,224])
    out = helper.make_tensor_value_info(graph["output_layers"][0], TensorProto.FLOAT, [1,2])
    model = helper.make_model(helper.make_graph(nodes, "FourShapes", [inp], [out], initializers),
                              opset_imports=[helper.make_opsetid("", 10)])
    model.ir_version = 7
    onnx.checker.check_model(model)
    raw = model.SerializeToString()
    net = cv2.dnn.readNetFromONNX(np.frombuffer(raw, np.uint8))
    with (EXPORT / "predictions.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["variant"]=="mask_training_polarity"]
    if len(rows) != 12:
        raise ValueError("Expected twelve reference probability vectors")
    for row in rows:
        image = cv2.imread(str(EXPORT / "crops" / (row["case"] + "_model_black_on_white.png")))
        blob = cv2.dnn.blobFromImage(image.astype(np.float32)/127.5 - 1.)
        net.setInput(blob)
        np.testing.assert_allclose(net.forward().ravel(), [float(row[k+"_score"]) for k in LABELS],
                                   rtol=0, atol=1e-4)
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "four_shapes.onnx").write_bytes(raw)
    (DEST / "model.json").write_text(json.dumps({
        "labels": LABELS, "sha256": hashlib.sha256(raw).hexdigest(),
        "source_h5_sha256": digest(source), "reference_crops_compared": len(rows)
    }, indent=2)+"\n")
    print("Verified and exported", len(raw), "bytes", hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
