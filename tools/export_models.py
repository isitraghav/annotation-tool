# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["ultralytics", "torch", "onnx", "onnxruntime", "numpy"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Convert trained checkpoints into the formats the app actually ships.

    uv run tools/export_models.py

The app runs onnxruntime and numpy, not torch (see ai/classifier.py). Training
still produces torch checkpoints, so this is the one-way bridge between them:

    anomaly_clf.pt  -> anomaly_clf.onnx   (YOLO-cls, via ultralytics export)
    hotspot_model.pt -> hotspot_model.npz (state_dict + normalization stats)

Run it after training a new model, commit the result alongside the checkpoint,
and update the .json sidecar next to it. This is deliberately NOT part of
build_exe.py: making the build import torch and ultralytics would put back
most of the build time this conversion exists to remove.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "annotation_tool" / "models"
IMGSZ = 64  # must match ai/preprocess.DEFAULT_IMGSZ


def export_classifier(pt_path: Path) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(pt_path))
    out = Path(model.export(format="onnx", imgsz=IMGSZ, opset=17, dynamic=True))
    print(f"{pt_path.name} -> {out.name}  classes={list(model.names.values())}")
    return out


def export_hotspot(pt_path: Path, out_path: Path) -> Path:
    """Flatten the torch bundle into an npz the app can read without torch."""
    import numpy as np
    import torch

    bundle = torch.load(pt_path, map_location="cpu", weights_only=False)
    arrays = {
        f"w_{k}": v.detach().cpu().numpy()
        for k, v in bundle["state_dict"].items()
    }
    arrays["feat_mean"] = np.asarray(bundle["feat_mean"], dtype=np.float32)
    arrays["feat_std"] = np.asarray(bundle["feat_std"], dtype=np.float32)
    # Names travel as arrays so the npz stays a single self-describing file:
    # a model whose feature columns drifted from the app's must be rejected,
    # not silently misread column-by-column.
    arrays["feature_names"] = np.asarray(bundle["feature_names"], dtype=object)
    arrays["classes"] = np.asarray(bundle["classes"], dtype=object)
    np.savez(out_path, **arrays)
    print(f"{pt_path.name} -> {out_path.name}  classes={bundle['classes']}")
    return out_path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_sidecar(
    model_path: Path, source_path: Path, classes: list[str], note: str
) -> None:
    """Record what a shipped model is, so a build can be traced back to it.

    ``source_sha256`` is the checkpoint this was exported from. CI re-hashes
    the checkpoint and compares, which catches the commit that retrains the
    model and forgets to re-export - the shipped artifact would otherwise stay
    silently stale. It has to be a content hash: git does not preserve mtimes,
    so on a fresh clone a timestamp comparison is meaningless.
    """
    import subprocess

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        commit = "unknown"
    sidecar = model_path.with_suffix(".json")
    sidecar.write_text(json.dumps({
        "model": model_path.name,
        "source": source_path.name,
        "source_sha256": sha256(source_path),
        "exported_from_commit": commit,
        "classes": classes,
        "imgsz": IMGSZ,
        "note": note,
        # Fill these in from the training run - an unevaluated model shipping
        # with no recorded accuracy is how you end up unable to answer
        # "is this one better than the last one?".
        "val_accuracy": None,
        "val_per_class": None,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {sidecar.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--classifier", type=Path, default=MODELS / "anomaly_clf.pt")
    ap.add_argument("--hotspot", type=Path, default=ROOT / "hotspot_model.pt")
    args = ap.parse_args()

    if args.classifier.exists():
        from ultralytics import YOLO
        onnx = export_classifier(args.classifier)
        write_sidecar(onnx, args.classifier,
                      list(YOLO(str(args.classifier)).names.values()),
                      "YOLO11n-cls fine-tune; ships as the default P-key scan model.")
    else:
        print(f"skip classifier: {args.classifier} not found")

    if args.hotspot.exists():
        import numpy as np
        out = export_hotspot(args.hotspot, args.hotspot.with_suffix(".npz"))
        write_sidecar(out, args.hotspot,
                      list(np.load(out, allow_pickle=True)["classes"]),
                      "Tabular hotspot MLP; O-key scan. Not bundled - per-site model.")
    else:
        print(f"skip hotspot: {args.hotspot} not found")


if __name__ == "__main__":
    main()
