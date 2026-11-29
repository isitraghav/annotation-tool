"""Merge existing dataset folders into one YOLO-OBB dataset.

The training screens no longer project modules themselves — the user points at
folders that already hold labelled images (``training_dataset/`` exports written
by ``data/training_exporter.py``, or an ``obb_dataset/`` from
``ai/prepare_obb.py``). Both share the same on-disk shape::

    <root>/images/{train,val}/<name>.jpg
    <root>/labels/{train,val}/<name>.txt   # "<cls> x1 y1 x2 y2 ..." normalised

This module folds N of those into a single single-class ("module") OBB dataset
that ``train_obb.py`` can train on: every polygon becomes its minimum rotated
rectangle and every class collapses to 0, because the detector's job is finding
modules, not telling anomalies apart.

No Qt, no torch — the worker calls it on a background thread.
"""

from __future__ import annotations

import os
import random
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from annotation_tool.ai.prepare_obb import _obb_corners

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
SPLITS = ("train", "val")


class Cancelled(Exception):
    """Raised when should_cancel() returns True."""


@dataclass
class Callbacks:
    progress: callable = lambda pct, detail, eta_s: None
    log: callable = lambda line: None
    should_cancel: callable = lambda: False


def resolve_dataset_dir(path) -> Path | None:
    """The folder that actually holds images/train, given what the user picked.

    Accepts the dataset root itself or a parent containing one, so dropping a
    project folder works as well as dropping ``training_dataset/``.
    """
    p = Path(path)
    if not p.is_dir():
        return None
    for cand in (p, p / "training_dataset", p / "obb_dataset", p / "dataset"):
        if (cand / "images" / "train").is_dir() and (cand / "labels" / "train").is_dir():
            return cand
    return None


def label_pairs(dataset_dir: Path) -> list[tuple[str, Path, Path]]:
    """[(split, image_path, label_path)] for every label file with an image."""
    out: list[tuple[str, Path, Path]] = []
    for split in SPLITS:
        lbl_dir = dataset_dir / "labels" / split
        img_dir = dataset_dir / "images" / split
        if not lbl_dir.is_dir() or not img_dir.is_dir():
            continue
        for lbl in sorted(lbl_dir.glob("*.txt")):
            img = next((img_dir / (lbl.stem + ext) for ext in IMAGE_SUFFIXES
                        if (img_dir / (lbl.stem + ext)).is_file()), None)
            if img is not None:
                out.append((split, img, lbl))
    return out


def parse_polygons(text: str) -> list[list[float]]:
    """Normalised polygon coordinate lists, one per non-degenerate label line.

    The class token is dropped: this dataset is single-class.
    """
    polys: list[list[float]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 7:            # class + >= 3 points
            continue
        try:
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        if len(coords) % 2:
            coords = coords[:-1]
        if len(coords) >= 6:
            polys.append(coords)
    return polys


def _link_or_copy(src: Path, dst: Path):
    # Hardlink keeps a merged dataset from doubling disk use; falls back on a
    # copy across volumes or on filesystems without link support.
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build(sources, out_dir=None, val_split: float = 0.2, seed: int = 42,
          min_area_px: float = 1.0, callbacks: Callbacks | None = None) -> dict:
    """Fold ``sources`` into one OBB dataset. Returns
    ``{"data_yaml", "dataset_dir", "n_images", "n_boxes", "n_sources"}``."""
    from PIL import Image

    cb = callbacks or Callbacks()
    rng = random.Random(seed)

    dataset_dir = Path(out_dir) if out_dir else (
        Path(tempfile.mkdtemp(prefix="sylo_obb_")) / "obb_dataset")
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (dataset_dir / sub).mkdir(parents=True, exist_ok=True)

    resolved: list[Path] = []
    for s in sources:
        d = resolve_dataset_dir(s)
        if d is None:
            cb.log(f"skip (no images/train + labels/train): {s}")
            continue
        if d in resolved:
            cb.log(f"skip (already added as {d}): {s}")
            continue
        resolved.append(d)
    if not resolved:
        raise RuntimeError(
            "None of the selected folders is a dataset — expected "
            "images/train + labels/train inside (a training_dataset/ export "
            "or an obb_dataset/).")

    work: list[tuple[int, str, Path, Path]] = []
    for i, d in enumerate(resolved):
        pairs = label_pairs(d)
        cb.log(f"{d}: {len(pairs)} labelled images")
        work += [(i, split, img, lbl) for split, img, lbl in pairs]
    if not work:
        raise RuntimeError("The selected folders hold no labelled images.")

    # Only honour a source's own split when it actually has a val side;
    # a training_dataset/ export is all train, so those get split here.
    has_val = {i: any((d / "images" / "val").glob("*")) for i, d in enumerate(resolved)}

    n_boxes = 0
    n_images = 0
    total = len(work)
    for n, (src_i, split, img, lbl) in enumerate(work, start=1):
        if cb.should_cancel():
            raise Cancelled()
        try:
            with Image.open(img) as im:
                W, H = im.size
        except Exception as e:  # noqa: BLE001
            cb.log(f"could not read {img.name}: {e}")
            continue
        if not W or not H:
            continue

        lines: list[str] = []
        for coords in parse_polygons(lbl.read_text(encoding="utf-8", errors="replace")):
            pts = [(coords[k] * W, coords[k + 1] * H) for k in range(0, len(coords), 2)]
            box = _obb_corners(pts, W, H, min_area_px)
            if box is not None:
                lines.append("0 " + " ".join(f"{c:.6f}" for c in box))

        if lines:
            dst_split = split if has_val[src_i] else ("val" if rng.random() < val_split else "train")
            name = f"{src_i:02d}_{img.name}"
            try:
                _link_or_copy(img, dataset_dir / "images" / dst_split / name)
                (dataset_dir / "labels" / dst_split / (Path(name).stem + ".txt")).write_text(
                    "\n".join(lines) + "\n", encoding="utf-8")
            except Exception as e:  # noqa: BLE001
                cb.log(f"write failed for {img.name}: {e}")
                continue
            n_boxes += len(lines)
            n_images += 1

        cb.progress(int(100 * n / total), f"Merging datasets — {n}/{total} images", None)

    if n_images == 0:
        raise RuntimeError(
            "No usable boxes in the selected folders — every label line was "
            "degenerate or fell outside its image.")

    val_has = any((dataset_dir / "images" / "val").glob("*"))
    (dataset_dir / "data.yaml").write_text(
        f"path: {dataset_dir.as_posix()}\n"
        f"train: images/train\n"
        f"val: {'images/val' if val_has else 'images/train'}\n"
        f"names:\n  0: module\n",
        encoding="utf-8",
    )
    cb.log(f"obb dataset written -> {dataset_dir}")
    return {
        "data_yaml": dataset_dir / "data.yaml",
        "dataset_dir": dataset_dir,
        "n_images": n_images,
        "n_boxes": n_boxes,
        "n_sources": len(resolved),
    }
