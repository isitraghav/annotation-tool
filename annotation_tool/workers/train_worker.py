"""Background QThread that trains the anomaly classifier from dataset folders.

train.py runs YOLO-cls on the GPU via `uv run` (same CUDA-isolation trick as
generate's detection): it crops every labelled module out of the given
training_dataset/ folders into a classification dataset, trains, and exports
ONNX. Its @TOTAL/@EPOCH/@RESULT markers drive the progress bar; the produced
model is copied to the user's chosen output path.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

from PyQt5.QtCore import QThread, pyqtSignal

from annotation_tool.workers.training_subprocess import run_training_subprocess


def _train_script() -> Path:
    # annotation_tool/workers/train_worker.py -> repo root is parents[2]
    return Path(__file__).resolve().parents[2] / "train.py"


class TrainWorker(QThread):
    stage_changed = pyqtSignal(int, int, str)   # 1-based idx, total, name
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

    # ── train subprocess ────────────────────────────────────────────
    def _train_cmd(self, sources: list[str]) -> list[str]:
        script = str(_train_script())
        args = sources + [
            "--model", str(self._p["base_model"]),
            "--epochs", str(self._p.get("epochs", 60)),
            "--imgsz", str(self._p.get("imgsz", 64)),
            "--batch", str(self._p.get("batch", 64)),
            "--val-split", str(self._p.get("val_split", 0.2)),
            "--name", str(self._p.get("name", "thermal_anomaly_clf")),
        ]
        uv = shutil.which("uv")
        return [uv, "run", script] + args

    def run(self):
        from annotation_tool.generate import hardware
        if not hardware.gpu_available_for_training():
            self.failed.emit(
                "No GPU detected (requires an NVIDIA GPU + 'uv' on PATH to run the "
                "isolated CUDA-torch subprocess). Classifier training requires GPU "
                "— aborting rather than falling back to CPU."
            )
            return

        sources = [str(s) for s in self._p.get("sources", [])]
        if not sources:
            self.failed.emit("No training sources: add at least one dataset folder.")
            return

        cmd = self._train_cmd(sources)
        self.stage_changed.emit(1, 2, "Build crops")
        self.log.emit("launching training subprocess (GPU via uv, isolated CUDA torch)")
        self.log.emit("first GPU run downloads the CUDA torch wheel (~2.5 GB, cached after).")
        self.progress.emit(5, "Building classification dataset…", -1.0)

        best_pt: str | None = None
        n_total = None
        t0 = time.time()

        def _on_heartbeat(elapsed: float):
            if n_total is not None:
                return  # real progress already flowing, no need to guess
            m, s = divmod(int(elapsed), 60)
            self.progress.emit(
                5, f"Setting up isolated CUDA torch environment / downloading "
                    f"(~2.5 GB, first run only)… {m}m {s:02d}s elapsed", -1.0)

        def _on_line(line: str):
            nonlocal best_pt, n_total
            if line.startswith("@TOTAL"):
                parts = line.split()
                n_total = parts[1] if len(parts) > 1 else "?"
                self.stage_changed.emit(2, 2, "Train model")
                self.progress.emit(30, f"Dataset built — {n_total} crops. Training…", -1.0)
            elif line.startswith("@EPOCH"):
                try:
                    _, cur, tot = line.split()
                    cur_i, tot_i = int(cur), int(tot)
                except ValueError:
                    return
                frac = cur_i / max(1, tot_i)
                el = time.time() - t0
                eta = (el / cur_i * (tot_i - cur_i)) if cur_i else -1.0
                self.progress.emit(30 + int(68 * frac),
                                   f"Training — epoch {cur_i}/{tot_i}", eta)
            elif line.startswith("@RESULT"):
                best_pt = line.split(maxsplit=1)[1].strip()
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
        # train.py reports the ONNX export when it has one and the .pt only
        # when the export failed - in which case the app could not load the
        # result, so say that rather than reporting a success it cannot use.
        if not best_pt or not Path(best_pt).is_file():
            self.failed.emit("Training finished but no weights were produced.")
            return
        if Path(best_pt).suffix.lower() != ".onnx":
            self.failed.emit(
                "Training produced PyTorch weights but the ONNX export failed, "
                "and the app can only load ONNX. See the log, then convert with "
                "tools/export_models.py.")
            return

        # Copy the trained weights to the user's chosen model path.
        out_model = self._p.get("output_model")
        saved = best_pt
        if out_model:
            try:
                out_path = Path(out_model)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(best_pt, out_path)
                saved = str(out_path)
                self.log.emit(f"weights saved -> {saved}")
            except Exception as e:  # noqa: BLE001
                self.log.emit(f"warning: could not copy weights to {out_model}: {e}")

        self.progress.emit(100, "Training complete.", 0.0)
        self.finished_ok.emit({
            "best_pt": best_pt,
            "saved_model": saved,
            "n_crops": n_total,
            "n_sources": len(sources),
        })
