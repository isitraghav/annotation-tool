"""Ctrl/Alt+click cell splitting: geometry, naming, marks, persistence."""
from pathlib import Path

from annotation_tool.data.el_defects import grid_name
from annotation_tool.data.el_project import ELProject, cell_key


def _project() -> ELProject:
    p = ELProject(input_folder=Path("."), image_files=["a.jpg"], grid_rows=10, grid_cols=10)
    return p


def test_split_geometry_and_leaves():
    p = _project()
    size = (1000, 500)  # cell = 100 x 50
    assert p.leaves(2, 3) == [""]
    assert p.part_rect(2, 3, "", size) == (300, 100, 100, 50)

    p.split(2, 3, "", "x", 0.25)  # vertical cut, 25% in
    assert p.leaves(2, 3) == ["a", "b"]
    assert p.part_rect(2, 3, "a", size) == (300, 100, 25, 50)
    assert p.part_rect(2, 3, "b", size) == (325, 100, 75, 50)

    p.split(2, 3, "b", "y", 0.5)  # horizontal cut of the right half
    assert p.leaves(2, 3) == ["a", "ba", "bb"]
    assert [p.cell_name(2, 3, part) for part in p.leaves(2, 3)] == ["C4-1", "C4-2", "C4-3"]
    assert p.part_rect(2, 3, "ba", size) == (325, 100, 75, 25)
    assert p.part_rect(2, 3, "bb", size) == (325, 125, 75, 25)
    assert p.cell_bbox(2, 3, size, part="bb") == (325, 125, 400, 150)

    # Nudging one piece moves only that piece; nudging the whole cell moves all.
    p.nudge([(2, 3, "bb")], 10, -5)
    assert p.part_rect(2, 3, "bb", size) == (335, 120, 75, 25)
    assert p.part_rect(2, 3, "a", size) == (300, 100, 25, 50)
    p.nudge([(2, 3, "")], 1, 1)
    assert p.part_rect(2, 3, "a", size) == (301, 101, 25, 50)
    assert p.part_rect(2, 3, "bb", size) == (336, 121, 75, 25)
    assert p.offset(2, 3, part="bb") == (10, -5)


def test_split_carries_mark_and_names():
    p = _project()
    p.set_cell(0, 0, "Crack", "New")
    p.split(0, 0, "", "x", 0.5)
    marks = p.marks()
    assert cell_key(0, 0) not in marks
    assert marks[cell_key(0, 0, "a")]["defect_type"] == "Crack"
    assert marks[cell_key(0, 0, "b")]["part"] == "b"
    assert p.cell_name(0, 0, "b") == "A1-2"
    assert p.cell_name(0, 0) == "A1"
    assert grid_name(0, 0) == "A1"
    assert p.failed_cells() == 2

    # Round-trip through the session file keeps the splits.
    q = _project()
    q.apply_state(p.to_state())
    assert q.leaves(0, 0) == ["a", "b"]
    assert q.cell_bbox(0, 0, (100, 100), part="b") == (5, 0, 10, 10)


def test_split_clamps_edge_clicks():
    p = _project()
    p.split(0, 0, "", "y", 0.0)
    assert p.cell_splits["a.jpg"][cell_key(0, 0)]["at"] == 0.05
