"""EL exports.

Filenames, sheet names, column order and cell contents match the standalone
tool exactly - reports and habits downstream already depend on them, so this is
a port, not a redesign:

    <image name>                     marked copy of the source image
    defect_analysis.xlsx             one row per image, one column per defect type
    defect_analysis_Cell_Wise.csv    one row per marked cell
    defect_grid_report.xlsx          cell labels per defect type, colour-filled
    cutouts/<defect or Pass>/…jpg    per-cell crops for training
"""
from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw

from annotation_tool.data.el_defects import DEFECT_TYPES, defect_color, grid_name
from annotation_tool.data.el_project import ELProject, cell_key

MARK_OUTLINE_WIDTH = 10
DEFAULT_OUTPUT_NAME = "annotated"
CUTOUT_QUALITY = 95
_INVALID_PATH_CHARS = r'/\:*?"<>|'


def safe_folder(name: str) -> str:
    for ch in _INVALID_PATH_CHARS:
        name = name.replace(ch, "_")
    return name.strip()


def resolve_output(project: ELProject) -> Path:
    """The folder exports are written to, defaulted rather than demanded.

    With no folder chosen we make one inside the input folder. Writing into the
    input folder itself is refused the same way: `save_marked_image` writes
    `<name>` under this path, so that would overwrite the originals.
    """
    out = project.output_folder or project.input_folder / DEFAULT_OUTPUT_NAME
    if out.resolve() == project.input_folder.resolve():
        out = project.input_folder / DEFAULT_OUTPUT_NAME
    project.output_folder = out
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_marked_image(project: ELProject, image_name: str | None = None) -> Path:
    """Write a copy of the image with every failed cell outlined."""
    out_dir = resolve_output(project)
    image_name = image_name or project.current_image
    if not image_name:
        raise ValueError("No image to save")

    with Image.open(project.input_folder / image_name) as source:
        marked = source.copy()

    draw = ImageDraw.Draw(marked)
    for cell in project.marks(image_name).values():
        if cell.get("status") != "Fail":
            continue
        color = defect_color(cell["defect_type"], cell.get("defect_age", "New"))
        x1, y1, x2, y2 = project.cell_bbox(cell["row"], cell["col"], marked.size, image_name, cell.get("part", ""))
        if x2 > x1 and y2 > y1:
            # Pieces of a split cell get half the outline, as on the canvas.
            width = MARK_OUTLINE_WIDTH // 2 if cell.get("part") else MARK_OUTLINE_WIDTH
            draw.rectangle([x1, y1, x2, y2], outline=color, width=width)

    output_path = out_dir / image_name
    marked.save(output_path)
    return output_path


def export_defect_analysis(project: ELProject) -> Path:
    """One row per image: a count per defect type, plus the module status."""
    from openpyxl import Workbook

    out_dir = resolve_output(project)
    path = out_dir / "defect_analysis.xlsx"

    wb = Workbook()
    ws = wb.active
    ws.title = "Defect Analysis"

    defect_headers = list(DEFECT_TYPES)
    headers = ["Image Name"] + defect_headers + ["Module Status"]
    for col_idx, header in enumerate(headers, 1):
        ws.cell(row=1, column=col_idx, value=header)

    for row_idx, image_name in enumerate(project.image_files, 2):
        ws.cell(row=row_idx, column=1, value=image_name)
        counts = project.defect_counts(image_name)
        for col_idx, defect_type in enumerate(defect_headers, 2):
            ws.cell(row=row_idx, column=col_idx, value=counts.get(defect_type, 0))
        ws.cell(
            row=row_idx,
            column=len(headers),
            value=project.module_status.get(image_name, "Not Set"),
        )

    wb.save(path)
    return path


def export_cell_wise_csv(project: ELProject) -> Path:
    """One row per marked cell, across every image in the session."""
    out_dir = resolve_output(project)
    path = out_dir / "defect_analysis_Cell_Wise.csv"

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Image Name", "Cell", "Defect Type", "Defect Age"])
        for image_name in project.image_files:
            for cell in project.marks(image_name).values():
                if cell.get("status") != "Fail":
                    continue
                writer.writerow(
                    [
                        image_name,
                        project.cell_name(cell["row"], cell["col"], cell.get("part", ""), image_name),
                        cell["defect_type"],
                        cell.get("defect_age", "New"),
                    ]
                )
    return path


def export_grid_report(project: ELProject) -> Path:
    """Which cells carry which defect, one colour-filled column per type."""
    from openpyxl import Workbook
    from openpyxl.styles import PatternFill
    from openpyxl.utils import get_column_letter

    out_dir = resolve_output(project)
    path = out_dir / "defect_grid_report.xlsx"

    wb = Workbook()
    ws = wb.active
    ws.title = "Defect Grid Report"

    headers = ["Image Name"] + list(DEFECT_TYPES)
    header_fill = PatternFill(start_color="E0E0E0", end_color="E0E0E0", fill_type="solid")
    for col_idx, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.fill = header_fill

    for row_idx, image_name in enumerate(project.image_files, 2):
        ws.cell(row=row_idx, column=1, value=image_name)

        by_type: dict[str, list[str]] = {defect: [] for defect in DEFECT_TYPES}
        for cell in project.marks(image_name).values():
            if cell.get("status") != "Fail":
                continue
            tag = " (Old)" if cell.get("defect_age", "New") == "Old" else ""
            by_type.setdefault(cell["defect_type"], []).append(
                f"{project.cell_name(cell['row'], cell['col'], cell.get('part', ''), image_name)}{tag}"
            )

        for col_idx, defect_type in enumerate(DEFECT_TYPES, 2):
            cells = by_type.get(defect_type, [])
            target = ws.cell(row=row_idx, column=col_idx, value=", ".join(sorted(cells)) if cells else "")
            if cells:
                rgb = DEFECT_TYPES[defect_type].lstrip("#").upper()
                if len(rgb) == 6:
                    target.fill = PatternFill(start_color=rgb, end_color=rgb, fill_type="solid")

    # Widen columns to their content, capped so one long cell list cannot push
    # the sheet off screen.
    for column_cells in ws.columns:
        longest = max((len(str(c.value)) for c in column_cells if c.value is not None), default=0)
        letter = get_column_letter(column_cells[0].column)
        ws.column_dimensions[letter].width = min(longest + 2, 50)

    wb.save(path)
    return path


def extract_training_cutouts(project: ELProject, image_name: str | None = None) -> int:
    """Crop every cell of one image into cutouts/<label>/, for classifier training.

    Unmarked cells are written as "Pass": a model trained only on defects has
    nothing to contrast them against.
    """
    out_dir = resolve_output(project)
    image_name = image_name or project.current_image
    if not image_name:
        return 0

    cutouts_dir = out_dir / "cutouts"
    for label in ["Pass", *DEFECT_TYPES]:
        (cutouts_dir / safe_folder(label)).mkdir(parents=True, exist_ok=True)

    marks = project.marks(image_name)
    stem = Path(image_name).stem
    count = 0

    with Image.open(project.input_folder / image_name) as source:
        image = source.convert("RGB") if source.mode in ("RGBA", "P") else source.copy()

    for row in range(project.grid_rows):
        for col in range(project.grid_cols):
            leaves = project.leaves(row, col, image_name)
            for index, part in enumerate(leaves, 1):
                suffix = f"-{index}" if part else ""
                cell = marks.get(cell_key(row, col, part))
                label = cell["defect_type"] if cell and cell.get("status") == "Fail" else "Pass"

                x1, y1, x2, y2 = project.cell_bbox(row, col, image.size, image_name, part)
                if x2 <= x1 or y2 <= y1:
                    continue

                crop = image.crop((x1, y1, x2, y2))
                if crop.mode in ("RGBA", "P"):
                    crop = crop.convert("RGB")
                crop.save(
                    cutouts_dir / safe_folder(label) / f"{stem}_R{row}_C{col}{suffix}.jpg",
                    "JPEG",
                    quality=CUTOUT_QUALITY,
                )
                count += 1

    return count


def export_all(project: ELProject, image_name: str | None = None) -> dict:
    """Everything the standalone tool writes on save, in the same order."""
    saved = save_marked_image(project, image_name)
    export_defect_analysis(project)
    export_cell_wise_csv(project)
    export_grid_report(project)
    cutouts = extract_training_cutouts(project, image_name)
    return {"marked_image": saved, "cutouts": cutouts}
