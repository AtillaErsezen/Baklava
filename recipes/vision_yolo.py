# /// script
# requires-python = ">=3.10"
# dependencies = ["ultralytics>=8.3"]
# ///
"""Image classification or object detection with Ultralytics YOLO (YOLO26 by default).

Repo: https://github.com/ultralytics/ultralytics
Data: classification: a folder with one subfolder of images per class, or train/ and val/
(optionally test/) folders that hold those. Detection: a folder with a YOLO data.yaml, or the
yaml itself.
Score: top-1 accuracy (classification) or mAP50-95 (detection) on the test split when there is
one, else the validation split.
Output: outputs/best.pt and an exported copy (ONNX by default).
Benchmark (bench): Ultralytics benchmark mode, accuracy and speed after export to each format.
License: AGPL-3.0; closed-source use needs an Ultralytics Enterprise License.
"""
from _common import *  # noqa: F403 -- factory.py pastes recipes/_common.py here

RECIPE = {
    "task": "vision",
    "title": "Image classification and detection (Ultralytics YOLO)",
    "repo": "https://github.com/ultralytics/ultralytics",
    "license": "AGPL-3.0",
    "gpu": "T4",
    "keys": [],
    "params": {"model": None, "size": "n", "epochs": 50, "imgsz": None, "batch": 16, "export": "onnx"},
    "candidates": [{"size": "n"}, {"size": "s"}],
}


def main(p):
    from ultralytics import YOLO

    path = fetch(p["data"])
    if path.lower().endswith((".yaml", ".yml")):
        data_yaml = path
    else:
        yamls = sorted(glob.glob(os.path.join(path, "**", "*.y*ml"), recursive=True),
                       key=lambda f: os.path.basename(f) != "data.yaml")
        data_yaml = yamls[0] if yamls else None
    detect = data_yaml is not None
    data = data_yaml or path
    weights = p["model"] or f"yolo26{p['size']}{'' if detect else '-cls'}.pt"
    out = outdir(p)
    model = YOLO(weights)
    model.train(data=data, epochs=p["epochs"], imgsz=p["imgsz"] or (640 if detect else 224), batch=p["batch"],
                project=out, name="train", exist_ok=True, seed=SEED, device=0 if gpu_count() else "cpu")
    best_path = os.path.join(out, "train", "weights", "best.pt")
    best = YOLO(best_path)
    if detect:
        has_test = "test:" in open(data_yaml, encoding="utf-8").read()
    else:
        has_test = os.path.isdir(os.path.join(path, "test"))
    split = "test" if has_test else "val"
    metrics = best.val(data=data, split=split, project=out, name="eval", exist_ok=True)
    key = "metrics/mAP50-95(B)" if detect else "metrics/accuracy_top1"
    shutil.copy(best_path, os.path.join(out, "best.pt"))
    exported = best.export(format=p["export"]) if p["export"] else None
    finish(p, float(metrics.results_dict[key]), "mAP50-95" if detect else "top1_accuracy", split=split,
           model=os.path.join(out, "best.pt"), base_model=weights, exported=str(exported) if exported else None,
           bench_data=data, imgsz=p["imgsz"] or (640 if detect else 224))
