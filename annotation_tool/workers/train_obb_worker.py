"""Background QThread that merges dataset folders then trains the OBB detector.

Two phases:
  Phase A (in-process, no torch): ai.obb_dataset.build folds the chosen
      training_dataset/ and obb_dataset/ folders into one single-class YOLO-OBB
      dataset.
  Phase B (isolated subprocess): train_obb.py runs YOLO-OBB on the GPU via
      `uv run`. Its @EPOCH/@RESULT markers drive the progress bar; the produced
      best.pt is copied to the user's chosen output model path.

Progress bands: merge 0-25 %, training 25-100 %.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

from PyQt5.QtCore import QThread, pyqtSignal

from annotation_tool.ai import obb_dataset
from annotation_tool.workers.training_subprocess import run_training_subprocess


def _train_script() -> Path:
    # annotation_tool/workers/train_obb_worker.py -> repo root is parents[2]
    return Path(__file__).resolve().parents[2] / "train_obb.py"


class TrainObbWorker(QThread):
    stage_changed = pyqtSignal(int, int, str)
    progress = pyqtSignal(int, str, float)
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

    # ── phase A: merge datasets ──────────────────────────────────────────────
    def _prepare(self) -> dict:
        cb = obb_dataset.Callbacks(
            progress=lambda pct, detail, eta: self.progress.emit(
                int(pct * 0.25), detail, float(eta) if eta is not None else -1.0),
            log=lambda line: self.log.emit(str(line)),
            should_cancel=lambda: self._cancel,
        )
        self.stage_changed.emit(1, 2, "Merge datasets")
        return obb_dataset.build(
            self._p.get("sources", []),
            val_split=self._p.get("val_split", 0.2),
            callbacks=cb,
        )

    # ── phase B: train subprocess ────────────────────────────────────────────
    def _train_cmd(self, data_yaml: Path) -> list[str]:
        script = str(_train_script())
        args = [
            str(data_yaml),
            "--model", str(self._p["base_model"]),
            "--epochs", str(self._p.get("epochs", 100)),
            "--imgsz", str(self._p.get("imgsz", 1024)),
            "--batch", str(self._p.get("batch", 16)),
            "--name", str(self._p.get("name", "pv_detector")),
            "--out", str(self._p["output_model"]),
        ]
        uv = shutil.which("uv")
        return [uv, "run", script] + args

    def run(self):
        from annotation_tool.generate import hardware
        if not hardware.gpu_available_for_training():
            self.failed.emit(
                "No GPU detected (requires an NVIDIA GPU + 'uv' on PATH to run the "
                "isolated CUDA-torch subprocess). Detector training requires GPU "
                "— aborting rather than falling back to CPU."
            )
            return

        try:
            info = self._prepare()
        except obb_dataset.Cancelled:
            self.cancelled.emit()
            return
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"Could not build the dataset: {e}")
            return

        if self._cancel:
            self.cancelled.emit()
            return

        data_yaml = Path(info["data_yaml"])
        cmd = self._train_cmd(data_yaml)
        self.stage_changed.emit(2, 2, "Train model")
        self.log.emit("launching training subprocess (GPU via uv, isolated CUDA torch)")
        self.log.emit("first GPU run downloads the CUDA torch wheel (~2.5 GB, cached after).")
        self.progress.emit(26,
                           f"Dataset ready — {info['n_boxes']} boxes / "
                           f"{info['n_images']} images from {info['n_sources']} "
                           f"folder(s). Training…", -1.0)

        best_pt: str | None = None
        training_started = False
        t0 = time.time()

        def _on_heartbeat(elapsed: float):
            if training_started:
                return  # real progress already flowing, no need to guess
            m, s = divmod(int(elapsed), 60)
            self.progress.emit(
                26, f"Setting up isolated CUDA torch environment / downloading "
                    f"(~2.5 GB, first run only)… {m}m {s:02d}s elapsed", -1.0)

        def _on_line(line: str):
            nonlocal best_pt, training_started
            if line.startswith("@EPOCH"):
                training_started = True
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
            elif line.startswith("@TOTAL"):
                training_started = True
                self.progress.emit(30, "Training…", -1.0)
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
        if not best_pt or not Path(best_pt).is_file():
            self.failed.emit("Training finished but no weights (best.pt) were produced.")
            return

        # train_obb.py already copies to --out; confirm and report it.
        out_model = self._p.get("output_model")
        saved = best_pt
        if out_model and Path(out_model).is_file():
            saved = str(out_model)
        elif out_model:
            try:
                out_path = Path(out_model)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(best_pt, out_path)
                saved = str(out_path)
            except Exception as e:  # noqa: BLE001
                self.log.emit(f"warning: could not copy weights to {out_model}: {e}")

        self.progress.emit(100, "Training complete.", 0.0)
        self.finished_ok.emit({
            "best_pt": best_pt,
            "saved_model": saved,
            "n_boxes": info.get("n_boxes"),
            "n_images": info.get("n_images"),
        })
