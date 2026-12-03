"""Self-check: moving to the next image exports the one being left.

Runs the real screen on Qt's offscreen platform - the export path goes through
a worker thread, so a stubbed-out version would not prove much.
"""
import os
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from annotation_tool.data.el_export import DEFAULT_OUTPUT_NAME  # noqa: E402
from annotation_tool.data.el_project import ELProject  # noqa: E402
from annotation_tool.screens.el_annotation_screen import ELAnnotationScreen  # noqa: E402


def test_el_autoexport() -> None:
    # conftest already made the one QApplication a process may have.
    app = QApplication.instance() or QApplication([])  # noqa: F841
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name in ("a.png", "b.png"):
            Image.new("RGB", (90, 90), "black").save(folder / name)

        project = ELProject(
            input_folder=folder,
            output_folder=folder / DEFAULT_OUTPUT_NAME,
            image_files=["a.png", "b.png"],
            grid_rows=3,
            grid_cols=3,
        )
        screen = ELAnnotationScreen(project)
        screen._auto_module_status = True  # no dialog: verdict follows the marks

        # The image list mirrors the session, and a mark shows up on its row.
        assert screen._image_list.count() == 2
        assert screen._image_list.currentRow() == 0
        project.set_cell(1, 1, "Micro crack", "New")
        screen._refresh_image_item()
        assert "(1)" in screen._image_list.item(0).text()

        screen._go(1)
        assert project.current_index == 1
        assert screen._image_list.currentRow() == 1
        screen._wait_for_exports()

        out = folder / DEFAULT_OUTPUT_NAME
        assert (out / "a.png").exists(), "marked copy not written on Next"
        assert (out / "defect_analysis.xlsx").exists()
        assert (out / "defect_analysis_Cell_Wise.csv").exists()
        assert (out / "defect_grid_report.xlsx").exists()
        assert (out / "cutouts" / "Micro crack" / "a_R1_C1.jpg").exists()
        assert (folder / "a.png").stat().st_size, "original still there"

        # Unchanged image: going back and forth must not re-export it.
        before = screen._pending_exports
        screen._queue_export("a.png")
        assert screen._pending_exports == before, "re-exported an unchanged image"

        # Clicking a row navigates.
        screen._image_list.setCurrentRow(0)
        assert project.current_index == 0
        screen._wait_for_exports()

        # A clean module is still a saved copy: b.png carries no marks, and
        # leaving it has to write it out and record its Pass all the same.
        screen._image_list.setCurrentRow(1)
        screen._go(-1)
        screen._wait_for_exports()
        assert project.module_status["b.png"] == "Pass"
        assert (out / "b.png").exists(), "unmarked image not exported on Next"
        assert (out / "cutouts" / "Pass" / "b_R0_C0.jpg").exists()
        rows = (out / "defect_analysis_Cell_Wise.csv").read_text(encoding="utf-8")
        assert "a.png" in rows

    print("EL auto-export OK")


if __name__ == "__main__":
    test_el_autoexport()
