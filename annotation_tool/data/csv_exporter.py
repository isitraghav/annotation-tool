"""Export annotation records to CSV."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from annotation_tool.data.io import atomic_write_text
from annotation_tool.data.project import AnnotationRecord, exported_image_name

_FIELDS = [
    "#", "Anomaly", "Rack", "Panel", "Module", "Block", "Full ID",
    "Date", "Time", "Delta T (C)", "Longitude", "Latitude",
    "Image Name", "Row", "Col",
]


def export_csv(annotations: dict[int, AnnotationRecord], output_path: Path):
    rows = []
    for i, (_, rec) in enumerate(sorted(annotations.items()), start=1):
        rows.append({
            "#": i,
            "Anomaly": rec.anomaly,
            "Rack": rec.rack,
            "Panel": rec.panel,
            "Module": rec.module,
            "Block": rec.block,
            "Full ID": rec.panel_id_full,
            "Date": rec.date,
            "Time": rec.time,
            "Delta T (C)": rec.delta_t,
            "Longitude": rec.longitude,
            "Latitude": rec.latitude,
            "Image Name": exported_image_name(rec),
            "Row": rec.row,
            "Col": rec.col,
        })
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=_FIELDS, lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(output_path, buffer.getvalue())
