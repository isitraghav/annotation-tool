"""Accept a training checkpoint (.pt) where the app wants its runtime format.

The app runs onnxruntime and numpy, not torch (see ai/classifier.py), so what it
loads is `.onnx` for the YOLO classifier and `.npz` for the hotspot MLP. Training
produces `.pt`. Refusing the checkpoint the operator just trained - which is what
the model pickers used to do, while their own help text promised `.pt` - is not a
useful answer, so this converts it once and caches the result beside it:

    anomaly_clf.pt   -> anomaly_clf.onnx
    hotspot_model.pt -> hotspot_model.npz

The conversion itself is `tools/export_models.py` run through `uv run`, the same
isolation training and detection already use: it needs ultralytics/torch, which
is exactly what the app does not ship. Running it in-process where those happen
to be importable would be faster in a source checkout and a second code path
everywhere else, so there is only the subprocess.

First conversion is slow (~1-2 min, plus a one-time dependency download) and
needs a network. `ensure_converted` is therefore called from the Settings picker,
where a progress dialog is natural, as well as from `load()` for CLI callers.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

# Spawn without popping a console window (flicker/crashes in a GUI app).
NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

CLASSIFIER = "onnx"
HOTSPOT = "npz"

_FLAG = {CLASSIFIER: "--classifier", HOTSPOT: "--hotspot"}


def _export_script() -> Path:
    # annotation_tool/ai/checkpoint_convert.py -> repo root is parents[2].
    # The frozen build puts export_models.py at <bundle>/tools/ for the same
    # reason it puts train.py at the root: it is a source file handed to a
    # subprocess, not an import.
    return Path(__file__).resolve().parents[2] / "tools" / "export_models.py"


def converted_path(pt_path, kind: str) -> Path:
    """Where the converted model lives: beside the checkpoint, same stem."""
    return Path(pt_path).with_suffix("." + kind)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sidecar_matches(pt_path: Path, out_path: Path) -> bool:
    """True when the exporter's own sidecar says this pair belongs together.

    export_models.py records the checkpoint's sha256 beside what it produced,
    precisely because git does not preserve mtimes: in a fresh clone a shipped
    .onnx can look older than its .pt while being exactly current. Without this
    the first model load would "helpfully" overwrite a shipped artifact.
    """
    sidecar = out_path.with_suffix(".json")
    if not sidecar.is_file():
        return False
    try:
        recorded = json.loads(sidecar.read_text(encoding="utf-8")).get("source_sha256")
    except Exception:  # noqa: BLE001
        return False
    return bool(recorded) and recorded == _sha256(pt_path)


def is_current(pt_path, out_path) -> bool:
    """True when ``out_path`` is the conversion of this exact checkpoint.

    Timestamp first - it costs a stat and answers the common question ("has the
    operator retrained over this path?"). Only when that says stale is the
    sidecar's content hash consulted, so a fresh clone's arbitrary mtimes do not
    trigger a pointless re-export, and a 75 MB checkpoint is not hashed on every
    single model load.
    """
    pt_path, out_path = Path(pt_path), Path(out_path)
    if not out_path.is_file() or not pt_path.is_file():
        return False
    if out_path.stat().st_mtime >= pt_path.stat().st_mtime:
        return True
    return _sidecar_matches(pt_path, out_path)


def needs_conversion(model_path, kind: str) -> bool:
    """True when this path is a .pt whose converted form is missing or stale."""
    p = Path(model_path)
    return p.suffix.lower() == ".pt" and not is_current(p, converted_path(p, kind))


def ensure_converted(pt_path, kind: str, log=None) -> tuple[Path | None, str]:
    """Return (converted path, "") or (None, error). Cheap when already current.

    ``log`` receives the subprocess's output line by line, so a caller with a
    progress dialog can show what it is doing during the slow first run.
    """
    pt_path = Path(pt_path)
    out_path = converted_path(pt_path, kind)
    if is_current(pt_path, out_path):
        return out_path, ""
    if not pt_path.is_file():
        return None, f"Checkpoint not found: {pt_path}"

    uv = shutil.which("uv")
    if not uv:
        return None, (
            f"Converting {pt_path.name} needs 'uv' on PATH (it runs the export "
            "in an isolated environment with torch). Install uv, or point at an "
            f"already-converted .{kind} file.")
    script = _export_script()
    if not script.is_file():
        return None, f"Export script not found: {script}"

    # export_models.py exports both models by default; point the other flag at a
    # path that does not exist so it reports a skip instead of re-exporting the
    # bundled one as a side effect of converting this one.
    other = _FLAG[HOTSPOT if kind == CLASSIFIER else CLASSIFIER]
    cmd = [uv, "run", str(script), _FLAG[kind], str(pt_path),
           other, str(pt_path.parent / "__none__.pt")]

    try:
        proc = subprocess.Popen(
            cmd, cwd=str(script.parent.parent), stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", bufsize=1, creationflags=NO_WINDOW,
        )
    except Exception as e:  # noqa: BLE001
        return None, f"Could not start the converter: {e}"

    tail: list[str] = []
    for line in proc.stdout:
        line = line.rstrip()
        tail.append(line)
        del tail[:-40]
        if log:
            log(line)
    rc = proc.wait()

    if rc != 0:
        return None, (f"Conversion of {pt_path.name} failed (exit {rc}).\n\n"
                      + "\n".join(tail[-12:]))
    if not out_path.is_file():
        return None, (f"Conversion reported success but {out_path.name} was not "
                      "written.\n\n" + "\n".join(tail[-12:]))
    return out_path, ""
