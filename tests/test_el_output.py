"""Self-check: exports never land on the input images themselves."""
import tempfile
from pathlib import Path

from PIL import Image

from annotation_tool.data.el_export import DEFAULT_OUTPUT_NAME, resolve_output, save_marked_image
from annotation_tool.data.el_project import ELProject


def test_el_output() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        Image.new("RGB", (60, 60), "black").save(folder / "a.png")
        original = (folder / "a.png").read_bytes()

        project = ELProject(input_folder=folder, image_files=["a.png"], grid_rows=3, grid_cols=3)
        project.set_cell(1, 1, "Micro crack", "New")

        # no output folder chosen
        assert resolve_output(project) == folder / DEFAULT_OUTPUT_NAME
        # input folder chosen: still refused, originals stay byte-identical
        project.output_folder = folder
        out = save_marked_image(project)
        assert out == folder / DEFAULT_OUTPUT_NAME / "a.png", out
        assert (folder / "a.png").read_bytes() == original
        assert out.exists()
    print("EL output defaults OK")


if __name__ == "__main__":
    test_el_output()
