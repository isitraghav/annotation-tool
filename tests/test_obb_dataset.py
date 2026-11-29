"""Merging training_dataset/ folders into one single-class OBB dataset."""

from pathlib import Path

import pytest

from annotation_tool.ai import obb_dataset


def _write_dataset(root: Path, names, split="train", cls=3):
    from PIL import Image

    img_dir = root / "images" / split
    lbl_dir = root / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        Image.new("RGB", (100, 50), "black").save(img_dir / f"{name}.jpg")
        # A square polygon well inside the frame, given as 4 normalised points.
        (lbl_dir / f"{name}.txt").write_text(
            f"{cls} 0.1 0.2 0.3 0.2 0.3 0.6 0.1 0.6\n", encoding="utf-8")
    (root / "classes.txt").write_text("Normal\nHotspot\nDiode\nStringOff\n",
                                      encoding="utf-8")
    return root


def test_resolve_dataset_dir_finds_nested_export(tmp_path):
    _write_dataset(tmp_path / "proj" / "training_dataset", ["a"])
    assert obb_dataset.resolve_dataset_dir(tmp_path / "proj").name == "training_dataset"
    assert obb_dataset.resolve_dataset_dir(tmp_path) is None


def test_parse_polygons_skips_short_lines():
    text = "0 0.1 0.2 0.3\n2 0.1 0.1 0.9 0.1 0.9 0.9\nnot a label\n"
    assert obb_dataset.parse_polygons(text) == [[0.1, 0.1, 0.9, 0.1, 0.9, 0.9]]


def test_build_merges_sources_and_collapses_classes(tmp_path):
    a = _write_dataset(tmp_path / "a" / "training_dataset", ["img1", "img2"], cls=3)
    b = _write_dataset(tmp_path / "b" / "training_dataset", ["img1"], cls=1)

    info = obb_dataset.build([a.parent, b], out_dir=tmp_path / "out",
                             val_split=0.0, seed=1)

    assert info["n_sources"] == 2
    assert info["n_images"] == 3          # same-named images must not collide
    assert info["n_boxes"] == 3
    labels = sorted((tmp_path / "out" / "labels" / "train").glob("*.txt"))
    assert len(labels) == 3
    for lbl in labels:
        line = lbl.read_text().strip()
        assert line.startswith("0 "), "every class collapses to the single module class"
        assert len(line.split()) == 9, "4 corners = 8 coords after the class"
    assert "0: module" in (tmp_path / "out" / "data.yaml").read_text()


def test_build_rejects_folders_without_a_dataset(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(RuntimeError):
        obb_dataset.build([tmp_path / "empty"], out_dir=tmp_path / "out")
