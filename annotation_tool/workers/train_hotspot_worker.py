"""Background QThread that trains the non-YOLO hotspot/pattern classifier.

Single phase: train_hotspot.py reads the chosen training_dataset/ folders
directly (each image's raw absolute-temperature frame plus its polygon labels),
turns every module into hotspot features and trains on the GPU via `uv run`
(same CUDA-isolation trick as the image classifier / module detector). Its
@TOTAL/@EPOCH/@RESULT markers drive the progress bar; the produced .pt is
copied to the user's chosen output model path.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

from PyQt5.QtCore import QThread, pyqtSignal

from annotation_tool.workers.training_subprocess import run_training_subprocess


def _train_script() -> Path:
    # annotation_tool/workers/train_hotspot_worker.py -> repo root is parents[2]
    return Path(__file__).resolve().parents[2] / "train_hotspot.py"


class TrainHotspotWorker(QThread):
    progress = pyqtSignal(int, str, float)       # overall 0-100, detail, eta (-1 unknown)
    log = pyqtSignal(str)
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, params: dict, parent=None):
        super().__init__(parent)
        self._p = params
        self._cancel = False
        self._proc: subprocess.Popen | None = None

    def cancel(self):
        self._cancel = True
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.kill()
            except Exception:
                pass

    def _train_cmd(self, out_path: Path) -> list[str]:
        script = str(_train_script())
        sources = [str(x) for x in self._p.get("sources", [])]
        args = ["--extra-sources"] + sources
        if self._p.get("include_unreviewed_ai"):
            args += ["--include-unreviewed-ai"]
        args += [
            "--drone-model", str(self._p.get("drone_model", "M3T")),
            "--hidden", str(self._p.get("hidden", 64)),
            "--epochs", str(self._p.get("epochs", 200)),
            "--lr", str(self._p.get("lr", 1e-3)),
            "--batch", str(self._p.get("batch", 64)),
            "--val-split", str(self._p.get("val_split", 0.2)),
            "--out", str(out_path),
        ]
        uv = shutil.which("uv")
        return [uv, "run", script] + args

    def run(self):
        # This model is tiny (a few thousand parameters), but training is
        # still gated to GPU-only for reproducibility — see train_hotspot.py's
        # own hard CUDA check, which this mirrors so the failure is reported
        # before ever spawning the subprocess.
        from annotation_tool.generate import hardware
        if not hardware.gpu_available_for_training():
            self.failed.emit(
                "No GPU detected (requires an NVIDIA GPU + 'uv' on PATH to run the "
                "isolated CUDA-torch subprocess). Hotspot classifier training "
                "requires GPU — aborting rather than falling back to CPU."
            )
            return

        if not self._p.get("sources"):
            self.failed.emit("No training sources: add at least one dataset folder.")
            return

        out_path = Path(self._p["output_model"])
        out_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = self._train_cmd(out_path)
        self.log.emit("launching training subprocess (GPU via uv, isolated CUDA torch)")
        self.log.emit("first GPU run downloads the CUDA torch wheel (~2.5 GB, cached after).")
        self.progress.emit(2, "Building feature dataset…", -1.0)

        n_total = None
        result_path: str | None = None
        t0 = time.time()

        def _on_heartbeat(elapsed: float):
            if n_total is not None:
                return  # real progress already flowing, no need to guess
            m, s = divmod(int(elapsed), 60)
            self.progress.emit(
                2, f"Setting up isolated CUDA torch environment / downloading "
                   f"(~2.5 GB, first run only)… {m}m {s:02d}s elapsed", -1.0)

        def _on_line(line: str):
            nonlocal n_total, result_path
            if line.startswith("@TOTAL"):
                parts = line.split()
                n_total = parts[1] if len(parts) > 1 else "?"
                self.progress.emit(10, f"Dataset built — {n_total} samples. Training…", -1.0)
            elif line.startswith("@EPOCH"):
                try:
                    _, cur, tot = line.split()
                    cur_i, tot_i = int(cur), int(tot)
                except ValueError:
                    return
                frac = cur_i / max(1, tot_i)
                el = time.time() - t0
                eta = (el / cur_i * (tot_i - cur_i)) if cur_i else -1.0
                self.progress.emit(10 + int(88 * frac),
                                   f"Training — epoch {cur_i}/{tot_i}", eta)
            elif line.startswith("@RESULT"):
                result_path = line.split(maxsplit=1)[1].strip()
            else:
                self.log.emit(line)

        try:
            rc = run_training_subprocess(
                cmd, _train_script().parent, _on_line,
                should_cancel=lambda: self._cancel,
                set_proc=lambda p: setattr(self, "_proc", p),
                on_heartbeat=_on_heartbeat,
            )
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"Could not start training: {e}")
            return

        if rc is None or self._cancel:
            self.cancelled.emit()
            return
        if rc != 0:
            self.failed.emit(f"Training exited with code {rc}. See log for details.")
            return
        if not result_path or not Path(result_path).is_file():
            self.failed.emit("Training finished but no model file was produced.")
            return

        self.progress.emit(100, "Training complete.", 0.0)
        self.finished_ok.emit({"saved_model": result_path, "n_samples": n_total})
