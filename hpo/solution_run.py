"""Run one solution script on one data folder (shared by Stage 2, hpo/auto_hpo.py, and Stage 3, hpo/sealed_eval.py).

Every run has its own folder: solution.py, input/{df.csv, fold_table.csv}, submission.csv, log.txt and result.json. A
finished run is reused while its solution, data and mode are unchanged. Only needs numpy/pandas: the HPO may run in a
bare optuna environment.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

ML = Path(__file__).resolve().parents[1]
if str(ML) not in sys.path:
    sys.path.insert(0, str(ML))

from engine.validation.harf_validator import build_truth  # noqa: E402
from harf_runtime import gpu_count  # noqa: E402
from harf_runtime import constants as C  # noqa: E402

PYTHON = ML / ".venv" / "bin" / "python"
KEYS = ["origin_date", "target", "horizon"]

# Runs the solution with a `finish` that only writes predictions: on data cut at the origin itself there is no actual
# price to score against.
PREDICT_ONLY = '''\
"""Run solution.py, writing its predictions without scoring them."""
import os
import runpy

import harf_runtime
import pandas as pd


def finish(df, folds, preds, started=None):
    rows = [{"origin_date": str(pd.Timestamp(f["origin_dt"]).date()), "target": t, "horizon": h,
             "pred_price": float(p[t][h - 1])}
            for (_, f), p in zip(folds.iterrows(), preds, strict=True)
            for t in harf_runtime.OIL_TARGETS for h in range(1, harf_runtime.HORIZON + 1)]
    pd.DataFrame(rows).to_csv(os.environ["HARF_OUT_SUBMISSION"], index=False)
    return 0.0


if __name__ == "__main__":  # the runtime spawns GPU workers, which re-import this file
    harf_runtime.finish = finish
    runpy.run_path("solution.py", run_name="__main__")
'''


class Stopped(RuntimeError):
    """The runner was stopped (interrupt); the run did not fail on its own."""


def sha256(data: Path | str | bytes) -> str:
    """Of a file (Path) or of text / bytes."""
    if isinstance(data, Path):
        data = data.read_bytes()
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def visible_gpus() -> list[str]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        return [d.strip() for d in visible.split(",") if d.strip() and not d.strip().startswith("-")]
    try:
        return [str(i) for i in range(gpu_count())]
    except RuntimeError:
        return []  # the run itself will say so


class Runner:
    """Runs solutions on `slots` equal shares of the CPU cores; slot k uses GPU k (slot None: everything)."""

    def __init__(self, slots: int = 1, timeout: float = 1800):
        self.slots, self.timeout = max(1, slots), timeout
        self._procs: set[subprocess.Popen] = set()
        self._lock = threading.Lock()
        self.stopped = False

    def stop(self) -> None:
        """Kill what is running and refuse new runs."""
        with self._lock:
            self.stopped = True
            procs = list(self._procs)
        for proc in procs:
            self._kill(proc)

    @staticmethod
    def _kill(proc: subprocess.Popen) -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # the run's own session: workers included
        except ProcessLookupError:
            pass

    def _cores(self, slot: int | None) -> set[int]:
        cores = sorted(os.sched_getaffinity(0))
        if slot is None:
            return set(cores)
        share = max(1, len(cores) // self.slots)
        return set(cores[slot * share:(slot + 1) * share]) or set(cores)

    def run(self, folder: Path, code: str, df: Path, folds: Path, *, slot: int | None = None,
            gpu: int | None = None, predict_only: bool = False, save_result: bool = True) -> dict | None:
        """result.json of the run ({sha, seconds, ...}), or None when the solution failed (see its log.txt).
        `gpu`: index of the one GPU to use (default: the slot's).
        `save_result=False`: let the caller confirm coverage before publishing a new cache entry."""
        folder = Path(folder)
        key = sha256("\n".join([sha256(code), sha256(Path(df)), sha256(Path(folds)), str(predict_only)]))
        result, submission = folder / "result.json", folder / "submission.csv"
        if result.is_file() and submission.is_file():
            saved = json.loads(result.read_text())
            if saved["key"] == key and saved["sha"] == sha256(submission):
                return saved
        if folder.exists():
            shutil.rmtree(folder)
        (folder / "input").mkdir(parents=True)
        (folder / "solution.py").write_text(code, encoding="utf-8")
        (folder / "input" / "df.csv").symlink_to(Path(df).resolve())
        (folder / "input" / "fold_table.csv").symlink_to(Path(folds).resolve())
        script = "solution.py"
        if predict_only:
            script = "predict_only.py"
            (folder / script).write_text(PREDICT_ONLY, encoding="utf-8")

        env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
                   HARF_OUT_SUBMISSION=str(submission.resolve()))
        env.pop("HARF_INPUT_DIR", None)
        gpus = visible_gpus()
        pick = gpu if gpu is not None else slot
        if pick is not None and gpus:
            env["CUDA_VISIBLE_DEVICES"] = gpus[pick % len(gpus)]
        started = time.time()
        with open(folder / "log.txt", "w") as log:
            with self._lock:
                if self.stopped:
                    raise Stopped("stopped")
                proc = subprocess.Popen([str(PYTHON if PYTHON.exists() else sys.executable), script], cwd=folder,
                                        env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                self._procs.add(proc)
            try:
                try:
                    os.sched_setaffinity(proc.pid, self._cores(slot))
                except ProcessLookupError:
                    pass
                code_ = proc.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                log.write(f"\ntimed out after {self.timeout:.0f} s\n")
                code_ = None
            finally:
                if proc.poll() is None:
                    self._kill(proc)
                    proc.wait()
                with self._lock:
                    self._procs.discard(proc)
        if self.stopped:
            raise Stopped("stopped")
        if code_ != 0 or not submission.is_file():
            return None
        out = {"key": key, "sha": sha256(submission), "seconds": round(time.time() - started, 1)}
        if save_result:
            write_json(result, out)
        return out


def read_submission(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip", dtype={"origin_date": str})


def load_truth(df: Path, folds: Path) -> pd.DataFrame:
    """origin_date, target, horizon, origin_price, actual_price of every fold origin."""
    data = pd.read_csv(df, parse_dates=["dt"]).sort_values("dt")
    data = data[data["dt"] >= pd.Timestamp("2011-01-01")].reset_index(drop=True)
    return build_truth(data, pd.read_csv(folds))


def mae(submission: Path, truth: pd.DataFrame) -> float:
    """Price MAE over every truth row (the HPO objective); raises unless the submission covers exactly those rows."""
    merged = truth.merge(read_submission(submission), on=KEYS, how="left", validate="one_to_one")
    err = (merged["pred_price"] - merged["actual_price"]).abs().to_numpy(float)
    if not np.isfinite(err).all():
        raise ValueError(f"{submission}: missing predictions")
    return float(err.mean())


def truncation_check(runner: Runner, folder: Path, code: str, df: Path, folds: Path, reference: Path,
                     origins: list[str], tolerance: float = 1e-6) -> dict:
    """Re-run the solution at each origin on data that ends at that origin: a causal solution predicts the same.

    {"ok": bool, "origins": {date: max |difference| or None when the run failed}}"""
    from concurrent.futures import ThreadPoolExecutor

    folder = Path(folder)
    lines = Path(df).read_text(encoding="utf-8").splitlines(keepends=True)
    dates = pd.read_csv(df, usecols=["dt"])["dt"].astype(str).str[:10]
    table = pd.read_csv(folds, dtype=str)
    position = {str(d)[:10]: k for k, d in enumerate(table["origin_dt"])}
    expected = read_submission(reference).set_index(KEYS)["pred_price"]
    n_gpu = max(1, len(visible_gpus()))

    def one(job: tuple[int, str]) -> tuple[str, float | None]:
        i, origin = job
        k = position[origin]
        data = folder / "data" / origin
        data.mkdir(parents=True, exist_ok=True)
        cut = "".join([lines[0], *(line for line, d in zip(lines[1:], dates, strict=True) if d <= origin)])
        (data / "df.csv").write_text(cut, encoding="utf-8")
        table.iloc[[k]].to_csv(data / "fold_table.csv", index=False)
        run = runner.run(folder / f"run_{origin}", code, data / "df.csv", data / "fold_table.csv",
                         slot=i % runner.slots, gpu=k % n_gpu, predict_only=True)
        if run is None:
            return origin, None
        got = read_submission(folder / f"run_{origin}" / "submission.csv").set_index(KEYS)["pred_price"]
        if len(got) != len(C.OIL_TARGETS) * C.HORIZON:
            return origin, None
        return origin, float((got - expected.reindex(got.index)).abs().max(skipna=False))

    with ThreadPoolExecutor(runner.slots) as pool:
        found = dict(pool.map(one, enumerate(origins)))
    ok = all(v is not None and np.isfinite(v) and v <= tolerance for v in found.values())
    return {"ok": ok, "tolerance": tolerance, "origins": found}
