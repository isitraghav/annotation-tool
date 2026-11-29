"""Training labels must describe what was actually annotated.

Nothing here raises when it breaks - a wrong label is a valid label file. The
model just gets worse, several retrains later, for no visible reason. These
pin the two ways that was happening.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from annotation_tool.data.project import AnnotationRecord
from annotation_tool.data.training_exporter import TrainingExporter, UnmappedAnomalyError


def _image(path: Path, size=(200, 200)) -> None:
    from PIL import Image

    Image.new("RGB", size, "black").save(path)


def _record(**kw) -> AnnotationRecord:
    base = dict(
        shp_index=0, anomaly="Cell", rack="1", panel="2", module="3", row="1", col="1",
        image_name="a.jpg", date="", time="", delta_t=0.0,
        longitude=0.0, latitude=0.0, block="", panel_id_full="",
    )
    base.update(kw)
    return AnnotationRecord(**base)


def _export(tmp_path: Path, records: dict[int, AnnotationRecord]):
    img = tmp_path / "a.jpg"
    _image(img)
    exporter = TrainingExporter(tmp_path / "training_dataset")
    exporter.export(records, {"a.jpg": img})
    return (tmp_path / "training_dataset" / "labels" / "train" / "a.txt").read_text()


def test_multi_ring_polygon_uses_only_its_outer_ring(tmp_path: Path) -> None:
    """Projection polygons carry None between sub-rings. Those used to be
    skipped and every ring concatenated into one self-intersecting label."""
    outer = [[10, 10], [60, 10], [60, 60], [10, 60]]
    inner = [[100, 100], [120, 100], [120, 120]]
    rec = _record(pixel_coords=outer + [None] + inner)

    line = _export(tmp_path, {0: rec}).strip()
    coords = [float(v) for v in line.split()[1:]]

    assert len(coords) == len(outer) * 2, "inner ring leaked into the label"
    assert max(coords) <= 0.5, "coordinates came from the far-away inner ring"


def test_unmappable_anomaly_is_reported_not_dropped(tmp_path: Path) -> None:
    """An anomaly type added to the registry has no frozen class index. The
    export used to skip it in silence, so the operator's work never reached
    training and nobody found out."""
    rec = _record(anomaly="Brand New Defect", pixel_coords=[[10, 10], [60, 10], [60, 60]])

    with pytest.raises(UnmappedAnomalyError) as excinfo:
        _export(tmp_path, {0: rec})
    assert "Brand New Defect" in str(excinfo.value)


def test_everything_mappable_is_still_written_when_one_type_is_unknown(
    tmp_path: Path,
) -> None:
    """The failure is reported after the export, not instead of it."""
    good = _record(shp_index=0, anomaly="Cell",
                   pixel_coords=[[10, 10], [60, 10], [60, 60]])
    bad = _record(shp_index=1, anomaly="Brand New Defect",
                  pixel_coords=[[80, 80], [120, 80], [120, 120]])

    with pytest.raises(UnmappedAnomalyError):
        _export(tmp_path, {0: good, 1: bad})

    labels = (tmp_path / "training_dataset" / "labels" / "train" / "a.txt").read_text()
    assert labels.strip(), "the mappable record was thrown away too"


def test_manual_annotations_get_a_merged_cluster_label(tmp_path: Path) -> None:
    """Clusters used to come only from the AI scans, so hand-marked contiguous
    defects - the most trustworthy data in the export - never produced the
    merged-footprint label that teaches the model an anomaly's real extent."""
    # Three adjacent shaded modules, ~1m apart, all marked by hand.
    records = {
        i: _record(
            shp_index=i, anomaly="Shading", source="manual", cluster_id=None,
            longitude=77.0 + i * 0.00001, latitude=28.0,
            pixel_coords=[[10 + i * 20, 10], [25 + i * 20, 10],
                          [25 + i * 20, 40], [10 + i * 20, 40]],
        )
        for i in range(3)
    }
    lines = _export(tmp_path, records).strip().splitlines()
    # One per module, plus one covering the merged footprint.
    assert len(lines) == 4, lines


def test_isolated_annotation_gets_no_cluster_label(tmp_path: Path) -> None:
    rec = _record(anomaly="Shading", source="manual", longitude=77.0, latitude=28.0,
                  pixel_coords=[[10, 10], [40, 10], [40, 40], [10, 40]])
    assert len(_export(tmp_path, {0: rec}).strip().splitlines()) == 1
