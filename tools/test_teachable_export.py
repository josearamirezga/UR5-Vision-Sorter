"""Offline crop tests for a Teachable Machine export; no robot or camera access.

Run with the existing course deep-learning Python and -B.
Private Keras dependencies live under work/teachable_machine_runtime/site_packages.
All outputs are diagnostic: this script does not install or configure a live classifier.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / "work" / "teachable_machine_runtime"
DEFAULT_OUTPUT = ROOT / "outputs" / "teachable_machine_tests_2026-11-18"
PRIVATE_PACKAGES = RUNTIME / "site_packages"
os.environ["KERAS_BACKEND"] = "torch"
os.environ["KERAS_HOME"] = str(RUNTIME / "keras_home")
os.environ["MPLCONFIGDIR"] = str(RUNTIME / "matplotlib")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
sys.dont_write_bytecode = True
sys.path.insert(0, str(PRIVATE_PACKAGES))
sys.path.insert(0, str(ROOT))

import cv2
import h5py
import numpy as np
from PIL import Image, ImageOps
import torch
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from importlib import metadata
from vision_sorter.geometry import decide
from vision_sorter.vision import Classifier

CASES = [
    ("wide_blue_cube", "00", "cube", "Blue cube, wide view", [380,170,365,355]),
    ("wide_green_cube", "00", "cube", "Green cube, wide view", [735,160,315,350]),
    ("wide_red_cube", "00", "cube", "Red cube, wide view", [1080,140,340,350]),
    ("wide_green_cylinder", "00", "cylinder", "Green cylinder, wide view", [410,570,330,310]),
    ("wide_black_cylinder", "00", "cylinder", "Black cylinder, wide view", [750,565,305,310]),
    ("wide_yellow_cylinder", "00", "cylinder", "Yellow cylinder, wide view", [1100,540,330,315]),
    ("centered_blue_cube", "09", "cube", "Blue cube, centered view", [620,290,480,480]),
    ("centered_green_cube", "11", "cube", "Green cube, centered view", [710,290,450,490]),
    ("centered_red_cube", "13", "cube", "Red cube, centered view", [790,230,490,490]),
    ("closer_green_cylinder", "05", "cylinder", "Green cylinder, closer view", [170,380,480,420]),
    ("closer_black_cylinder", "05", "cylinder", "Black cylinder, closer view", [690,390,420,420]),
    ("closer_yellow_cylinder", "05", "cylinder", "Yellow cylinder, closer view", [1200,370,470,420]),
]
LABEL_TO_SHAPE = {"square": "cube", "circle": "cylinder"}
ALLOWED_CONFIG_CLASSES = {
    "Sequential", "Functional", "Model", "InputLayer", "ZeroPadding2D",
    "Conv2D", "BatchNormalization", "ReLU", "DepthwiseConv2D", "Add",
    "GlobalAveragePooling2D", "Dense", "VarianceScaling", "Zeros", "Ones"
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def package_snapshot():
    site = Path(sys.prefix) / "Lib" / "site-packages"
    return {d.metadata["Name"]: d.version for d in metadata.distributions(path=[str(site)]) if d.metadata.get("Name")}


def preserved_files():
    paths = []
    for name in ("config.json", "requirements.txt", "run.cmd", "README.md", "CHANGELOG.md"):
        paths.append(ROOT / name)
    for directory in ("vision_sorter", "robot", "presets"):
        paths.extend(p for p in (ROOT / directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in paths if p.is_file()}


def h5_weights(handle):
    values = {}
    def collect(name, item):
        if isinstance(item, h5py.Dataset):
            values[name] = digest(item[()].tobytes())
    handle.visititems(collect)
    return values


def reconstruct_graph(config, source):
    """Recreate the saved standard-layer graph, bypassing legacy nested-Sequential deserialization."""
    root_input=config["config"]["layers"][0]
    shape=root_input["config"]["batch_input_shape"]
    inputs=keras.Input(batch_shape=tuple(shape),dtype=root_input["config"].get("dtype","float32"),name="offline_image")
    leaves=[]
    def apply(node,incoming):
        kind=node["class_name"]
        settings=copy.deepcopy(node["config"])
        if kind=="Sequential":
            value=incoming
            for child in settings["layers"]:
                if child["class_name"]!="InputLayer":
                    value=apply(child,value)
            return value
        if kind=="Functional":
            refs=settings["input_layers"]
            if len(refs)!=1:
                raise ValueError("Only one saved image input is supported.")
            tensors={refs[0][0]:incoming}
            for child in settings["layers"]:
                if child["class_name"]=="InputLayer":
                    continue
                nodes=child["inbound_nodes"]
                if len(nodes)!=1:
                    raise ValueError("Unexpected reused layer; cannot silently alter graph.")
                received=[]
                for name,node_index,tensor_index,kwargs in nodes[0]:
                    if node_index!=0 or tensor_index!=0 or kwargs:
                        raise ValueError("Unexpected saved graph edge.")
                    received.append(tensors[name])
                tensors[child["config"]["name"]]=apply(child,received[0] if len(received)==1 else received)
            outputs=settings["output_layers"]
            if len(outputs)!=1 or outputs[0][1:]!=[0,0]:
                raise ValueError("Unexpected saved graph outputs.")
            return tensors[outputs[0][0]]
        settings.pop("batch_input_shape",None)  # Explicit graph input already supplies this shape.
        if kind=="BatchNormalization" and isinstance(settings.get("axis"),list):
            if len(settings["axis"])!=1:
                raise ValueError("Unsupported multiple batch-normalization axes.")
            settings["axis"]=settings["axis"][0]
        layer=getattr(keras.layers,kind).from_config(settings)
        result=layer(incoming)
        leaves.append(layer)
        return result
    output=apply(config,inputs)
    model=keras.Model(inputs=inputs,outputs=output,name="teachable_export_offline")
    arrays={}
    paths={}
    with h5py.File(source,"r") as handle:
        def collect(name,item):
            if isinstance(item,h5py.Dataset):
                parts=name.split("/")
                if parts[0]!="model_weights":
                    raise ValueError("Unexpected non-model dataset in export.")
                key=(parts[-2],parts[-1].split(":")[0])
                if key in arrays:
                    raise ValueError("Nonunique saved weight.")
                arrays[key]=item[()]
                paths[key]=name
        handle.visititems(collect)
    used=set()
    for layer in leaves:
        weights=[]
        keys=[]
        for variable in layer.weights:
            name=variable.name.split(":")[0]
            if isinstance(layer,keras.layers.DepthwiseConv2D) and name=="kernel":
                name="depthwise_kernel"
            key=(layer.name,name)
            if key not in arrays or tuple(arrays[key].shape)!=tuple(variable.shape):
                raise ValueError("Missing or mismatched model weight: "+str(key))
            weights.append(arrays[key])
            keys.append(key)
        layer.set_weights(weights)
        for variable,key in zip(layer.weights,keys):
            loaded=keras.ops.convert_to_numpy(variable)
            if loaded.dtype!=arrays[key].dtype or digest(loaded.tobytes())!=digest(arrays[key].tobytes()):
                raise AssertionError("Loaded weight changed: "+str(key))
            used.add(key)
    if used!=set(arrays) or len(model.weights)!=len(arrays):
        raise AssertionError("The complete learned parameter set was not loaded.")
    return model,{"loaded_and_hash_verified":len(used),"unloaded_arrays":0,
                  "graph":"Saved Functional edges and Sequential order recreated exactly using standard Keras layers.",
                  "input_shape_arguments":"Legacy duplicate batch_input_shape removed from Dense; explicit graph input retained.",
                  "batch_norm_axis":"Single-element legacy axis list normalized to an integer.",
                  "depthwise_variable_names":"Legacy depthwise_kernel maps to the Keras 3 kernel variable."}


def prepare_model(archive_path, out):
    with zipfile.ZipFile(archive_path) as archive:
        raw = archive.read("keras_model.h5")
        labels_text = archive.read("labels.txt").decode("utf-8-sig")
    labels = []
    for line in labels_text.splitlines():
        if not line.strip():
            continue
        index, label = line.split(maxsplit=1)
        if int(index) != len(labels) or label.lower() not in LABEL_TO_SHAPE:
            raise ValueError("Unexpected model labels/order; do not assume TCP class codes.")
        labels.append(label)
    if set(label.lower() for label in labels) != {"square", "circle"}:
        raise ValueError("Expected exactly Square and Circle.")
    model_dir = out / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    source = model_dir / "keras_model_original.h5"
    source.write_bytes(raw)
    (model_dir / "labels.txt").write_text(labels_text, encoding="utf-8")
    with h5py.File(io.BytesIO(raw), "r") as original:
        config = json.loads(original.attrs["model_config"])
        original_weights = h5_weights(original)
        keras_version = str(original.attrs.get("keras_version"))
    fixes = []
    kinds = set()
    def adapt(node):
        if isinstance(node, dict):
            kind = node.get("class_name")
            if kind:
                kinds.add(kind)
                if kind not in ALLOWED_CONFIG_CLASSES:
                    raise ValueError("Unexpected serialized class: " + kind)
            if kind == "DepthwiseConv2D" and "groups" in node["config"]:
                if node["config"]["groups"] != 1:
                    raise ValueError("Cannot discard nontrivial depthwise groups.")
                node["config"].pop("groups")
                fixes.append(node["config"]["name"] + ": removed legacy groups=1")
            for value in node.values():
                adapt(value)
        elif isinstance(node, list):
            for value in node:
                adapt(value)
    adapt(config)
    compatible = model_dir / "keras_model_keras3_compat.h5"
    compatible.write_bytes(raw)
    with h5py.File(compatible, "r+") as adapted:
        del adapted.attrs["model_config"]
        adapted.attrs["model_config"] = json.dumps(config)
        if h5_weights(adapted) != original_weights:
            raise AssertionError("A learned weight changed in the compatibility copy.")
    start = time.perf_counter()
    model, migration = reconstruct_graph(config, source)
    model.trainable = False
    native = model_dir / "keras_model_offline_keras3.keras"
    model.save(native)
    if tuple(model.input_shape) != (None,224,224,3) or tuple(model.output_shape) != (None,2):
        raise ValueError("Unexpected model input/output shapes.")
    info = {
        "source_zip": str(archive_path),
        "source_zip_sha256": digest(archive_path.read_bytes()),
        "source_h5_sha256": digest(raw),
        "original_h5_keras_version": keras_version,
        "compatibility_copy": str(compatible.relative_to(out)),
        "compatibility_copy_sha256": digest(compatible.read_bytes()),
        "compatibility_changes": fixes,
        "all_learned_weights_unchanged": True,
        "loaded_weight_verification": migration,
        "native_model": str(native.relative_to(out)),
        "native_model_sha256": digest(native.read_bytes()),
        "weight_datasets": len(original_weights),
        "labels": labels,
        "project_mapping": {"Square": {"shape": "cube", "tcp_code": 2},
                            "Circle": {"shape": "cylinder", "tcp_code": 1}},
        "input_shape": list(model.input_shape),
        "output_shape": list(model.output_shape),
        "parameters": int(model.count_params()),
        "load_seconds": time.perf_counter()-start,
    }
    return model, labels, info


def normalized_mask(mask, contour, fill_fraction=0.55, inverse=False):
    x,y,w,h = cv2.boundingRect(contour)
    object_mask = mask[y:y+h,x:x+w]
    scale = (224*fill_fraction)/max(w,h)
    rw,rh = max(1,round(w*scale)),max(1,round(h*scale))
    resized = cv2.resize(object_mask,(rw,rh),interpolation=cv2.INTER_AREA)
    canvas = np.zeros((224,224),np.uint8)
    sx,sy = (224-rw)//2,(224-rh)//2
    canvas[sy:sy+rh,sx:sx+rw] = resized
    return Image.fromarray(255-canvas if inverse else canvas).convert("RGB")


def model_input(image):
    image = ImageOps.fit(image.convert("RGB"),(224,224),Image.Resampling.LANCZOS)
    return np.asarray(image,dtype=np.float32)/127.5-1.0


def predict(model, images):
    start = time.perf_counter()
    with torch.inference_mode():
        result = model(np.stack([model_input(im) for im in images]), training=False)
        values = np.asarray(keras.ops.convert_to_numpy(result))
    if not np.isfinite(values).all() or not np.allclose(values.sum(axis=1),1,atol=1e-4):
        raise AssertionError("Invalid probability vectors.")
    return values, time.perf_counter()-start


def prediction_record(vector, labels, expected):
    index = int(np.argmax(vector))
    shape = LABEL_TO_SHAPE[labels[index].lower()]
    return {
        "model_label": labels[index], "project_shape": shape,
        "softmax_score": float(vector[index]),
        "scores": {label: float(score) for label,score in zip(labels,vector)},
        "matches_expected": shape==expected,
        "below_exploratory_0_90_review_threshold": float(vector[index])<0.90,
    }


def plot_results(out, records):
    fig,axes = plt.subplots(4,3,figsize=(12.6,10.6),dpi=145)
    fig.suptitle("Teachable Machine export - real photo crop tests",fontsize=17,fontweight="bold",y=.99)
    fig.text(.5,.95,"Photo crop (left) | Mask supplied to the model (right)",ha="center",fontsize=11)
    for ax,row in zip(axes.flat, records):
        raw = Image.open(out/row["files"]["photo_crop"]).convert("RGB")
        mask = Image.open(out/row["files"]["mask_training_polarity"]).convert("RGB")
        a = ImageOps.pad(raw,(210,210),Image.Resampling.LANCZOS,color="white")
        b = ImageOps.pad(mask,(210,210),Image.Resampling.NEAREST,color="white")
        panel = np.concatenate([np.asarray(a),np.full((210,8,3),220,np.uint8),np.asarray(b)],axis=1)
        ax.imshow(panel)
        result = row["predictions"]["mask_training_polarity"]
        color = "#176b35" if result["matches_expected"] else "#ad2222"
        ax.set_title(row["description"]+"\nExpected "+row["expected"]+" | "+result["project_shape"]+
                     " (score "+format(result["softmax_score"],".2%")+")",fontsize=9,color=color)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#dddddd")
    fig.subplots_adjust(top=.88,bottom=.085,left=.025,right=.975,hspace=.38,wspace=.07)
    fig.text(.5,.038,"12 crops of six physical objects across five photos; exploratory tests, not an independent validation set.",ha="center",fontsize=10)
    fig.text(.5,.018,"Saved masks are normalized to match training polarity. Scores are softmax outputs, not measured reliability.",ha="center",fontsize=10)
    path = out/"real_crop_results.png"
    fig.savefig(path,facecolor="white")
    plt.close(fig)
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True,help="Teachable Machine converted_keras.zip export")
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args()
    out=args.output.resolve()
    if not out.is_relative_to(ROOT):
        raise ValueError("Test output must stay inside the student project.")
    out.mkdir(parents=True,exist_ok=True)
    (out/"crops").mkdir(exist_ok=True)
    torch.set_num_threads(2)
    packages_before=package_snapshot()
    files_before=preserved_files()
    model,labels,model_info=prepare_model(args.archive,out)
    config=json.loads((ROOT/"presets/picturepoint_silhouette.json").read_text(encoding="utf-8"))
    photos=ROOT/"reference/pendant_export_2026-11-17/photos"
    variants={"mask_training_polarity":[],"mask_current_polarity":[],"raw_color_crop":[]}
    records=[]
    for key,stamp,expected,description,roi in CASES:
        source=photos/("WIN_20261117_11_37_"+stamp+"_Pro.jpg")
        image=cv2.imread(str(source))
        if image is None:
            raise ValueError("Cannot read "+str(source))
        local=copy.deepcopy(config)
        local["vision"]["roi"]=roi
        result=Classifier(local,model={}).extract(image)
        if result.status.name!="OK":
            raise ValueError(key+": "+result.status.name+": "+result.reason)
        classic,checks=decide(result.measurements,local)
        x,y,w,h=roi
        photo=Image.fromarray(cv2.cvtColor(image[y:y+h,x:x+w],cv2.COLOR_BGR2RGB))
        training=normalized_mask(result.mask,result.contour,inverse=True)
        current=normalized_mask(result.mask,result.contour,inverse=False)
        files={
            "photo_crop":"crops/"+key+"_photo.png",
            "mask_original_roi":"crops/"+key+"_mask_roi_white_on_black.png",
            "mask_training_polarity":"crops/"+key+"_model_black_on_white.png",
            "mask_current_polarity":"crops/"+key+"_model_white_on_black.png",
        }
        photo.save(out/files["photo_crop"])
        Image.fromarray(result.mask).save(out/files["mask_original_roi"])
        training.save(out/files["mask_training_polarity"])
        current.save(out/files["mask_current_polarity"])
        variants["mask_training_polarity"].append(training)
        variants["mask_current_polarity"].append(current)
        variants["raw_color_crop"].append(photo)
        records.append({
            "id":key,"description":description,"expected":expected,
            "source_photo":str(source),"source_photo_sha256":digest(source.read_bytes()),
            "roi_xywh":roi,"files":files,"segmentation_status":result.status.name,
            "classic_geometry_label":classic,"classic_class_checks":checks,
            "geometry":result.measurements,"predictions":{},
        })
    durations={}
    for name,images in variants.items():
        values,durations[name]=predict(model,images)
        for row,vector in zip(records,values):
            row["predictions"][name]=prediction_record(vector,labels,row["expected"])
    repeat,_=predict(model,[variants["mask_training_polarity"][0]])
    first=records[0]["predictions"]["mask_training_polarity"]["scores"]
    difference=float(np.max(np.abs(repeat[0]-np.array([first[label] for label in labels]))))
    if difference>1e-5:
        raise AssertionError("Batch and single-image inference disagree.")
    summary={}
    for name in variants:
        selected=[r["predictions"][name] for r in records]
        summary[name]={
            "correct":sum(p["matches_expected"] for p in selected),"total":len(records),
            "below_exploratory_0_90_review_threshold":sum(p["below_exploratory_0_90_review_threshold"] for p in selected),
            "confusion":{label:{prediction:sum(r["expected"]==label and r["predictions"][name]["project_shape"]==prediction for r in records)
                                for prediction in ("cube","cylinder")} for label in ("cube","cylinder")},
            "minimum_softmax_score":min(p["softmax_score"] for p in selected),
            "batch_seconds":durations[name],
        }
    reloaded=keras.models.load_model(out/model_info["native_model"],compile=False,safe_mode=True)
    native_values,native_seconds=predict(reloaded,variants["mask_training_polarity"])
    original_values=np.array([[r["predictions"]["mask_training_polarity"]["scores"][label] for label in labels] for r in records])
    native_difference=float(np.max(np.abs(native_values-original_values)))
    if native_difference>1e-5:
        raise AssertionError("Saved native model predictions changed after reload.")
    files_after=preserved_files()
    packages_after=package_snapshot()
    unchanged=files_before==files_after
    env_unchanged=packages_before==packages_after
    if not unchanged or not env_unchanged:
        raise AssertionError("Existing code/configuration/environment changed.")
    report={
        "purpose":"Offline exploratory inference on user-supplied real photographs",
        "robot_connected":False,"camera_used":False,"training_performed":False,
        "deployed":False,"runtime":{name:metadata.version(name) for name in ("keras","torch","numpy","h5py","pillow")},
        "backend":keras.backend.backend(),"model":model_info,
        "preprocessing":{
            "segmentation_preset":"presets/picturepoint_silhouette.json",
            "segmentation_config":config["vision"],
            "masks":"Automatic existing HSV-or-dark segmentation within manually selected object ROIs; no manual mask repair",
            "primary":"black object on white; preserve aspect; center on 224x224 canvas; largest dimension occupies 55%; RGB; divide by 127.5 and subtract 1",
            "diagnostic_variants":["opposite polarity mask","raw color photo crop"],
            "review_threshold":0.90,"threshold_calibrated":False,
        },
        "summary":summary,"cases":records,
        "verification":{"native_reload_max_abs_difference":native_difference,"native_reload_inference_seconds":native_seconds,"batch_single_max_abs_difference":difference,"preserved_project_files":len(files_before),
                        "existing_project_files_unchanged":unchanged,"course_environment_distributions_unchanged":env_unchanged,
                        "preserved_file_sha256":files_after},
        "limitations":["Repeated views of the same physical objects; not 12 independent objects.",
                       "ROIs selected manually; no full-image object detector or pixel-to-robot localization tested.",
                       "The independent validation set and production UNKNOWN thresholds remain to be established.",
                       "Private Keras 3/PyTorch compatibility copy; learned arrays verified byte-identical; TensorFlow cross-backend parity not measured."],
    }
    figure=plot_results(out,records)
    save_json(out/"report.json",report)
    import csv
    with (out/"predictions.csv").open("w",encoding="utf-8",newline="") as stream:
        fieldnames=["case","expected","variant","prediction","Square_score","Circle_score","correct","review_below_0_90"]
        writer=csv.DictWriter(stream,fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            for variant,p in row["predictions"].items():
                writer.writerow({"case":row["id"],"expected":row["expected"],"variant":variant,
                                 "prediction":p["project_shape"],"Square_score":p["scores"]["Square"],
                                 "Circle_score":p["scores"]["Circle"],"correct":p["matches_expected"],
                                 "review_below_0_90":p["below_exploratory_0_90_review_threshold"]})
    text=[
        "# Teachable Machine crop tests",
        "",
        "Offline exploratory test of the supplied converted_keras.zip. No robot/camera access or model deployment.",
        "Source labels: 0 = Square -> cube (TCP code 2); 1 = Circle -> cylinder (TCP code 1).",
        "",
        "## Results",
        "",
        "| Input | Top-1 correct | Below provisional 0.90 score |",
        "|---|---:|---:|",
    ]
    for name,s in summary.items():
        text.append("| "+name+" | "+str(s["correct"])+"/"+str(s["total"])+" | "+str(s["below_exploratory_0_90_review_threshold"])+" |")
    text += [
        "",
        "Primary input is black-on-white segmented object, matching Four Shapes, with fixed 55% object occupancy.",
        "Current white-on-black masks and unsegmented color crops are diagnostic comparisons, not alternative success claims.",
        "All crops and probability vectors are retained. See real_crop_results.png, report.json and predictions.csv.",
        "",
        "## Model compatibility",
        "",
        "The source ZIP and H5 remain unchanged. A separate configuration copy removes groups=1 from 17 legacy DepthwiseConv2D layers.",
        "The graph is recreated from saved layer configurations and Functional connections, bypassing a nested-Sequential loader incompatibility.",
        "All 263 original weight arrays are loaded and hash-checked; no random/unloaded model weights remain.",
        "Legacy batch-normalization axis lists and duplicate Dense input-shape hints are normalized without changing the operations.",
        "All learned H5 arrays were hashed and verified identical. Inference uses Keras with the existing PyTorch CPU backend.",
        "Private Keras dependencies were installed under work/teachable_machine_runtime/site_packages; the course environment was not modified.",
        "",
        "## Limits",
        "",
        "These 12 crops show six physical objects across five photographs, so this is not an independent accuracy estimate.",
        "Individual ROIs were selected by hand, and final scene calibration/localization were not tested.",
        "The 0.90 review score is exploratory, not a validated rejection threshold; low-quality/empty scenes still require existing gates.",
        "TensorFlow-vs-PyTorch numerical parity has not been independently measured.",
        "",
        "Rerun with the existing vision_robotica_dl Python: python -B tools/test_teachable_export.py",
        "Official preprocessing reference: https://github.com/googlecreativelab/teachablemachine-community/blob/master/snippets/markdown/image/tensorflow/keras.md",
    ]
    (out/"RESULTS.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(out),"summary":summary,"figure":str(figure),
                      "model_weights_unchanged":True,"existing_project_files_unchanged":unchanged,
                      "course_environment_unchanged":env_unchanged},indent=2))


if __name__=="__main__":
    main()
