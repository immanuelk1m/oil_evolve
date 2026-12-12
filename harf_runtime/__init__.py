"""Fixed HARF infrastructure shared by every solution (installed into the project venv; not evolved).

A solution keeps only its model logic (features, retrieval, Chronos-2 input frames) and calls:

    df, folds = load_data()                      # weekly panel from 2011-01-01 + the fold table
    preds = run_origins(build_inputs, folds)     # build_inputs(origin_idx) -> (context_df, future_df)
    finish(df, folds, preds)                     # writes the submission, prints "Final Validation Score"

`run_origins` builds the per-origin inputs in parallel worker processes (one per CPU core the process may use)
and forecasts with one float32 Chronos-2 replica per visible CUDA GPU. Chronos-2 never runs on the CPU: with no
GPU it raises. Origins are independent and results come back in fold order, so the output does not depend on
how many cores or GPUs ran it.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import queue
import subprocess
import time
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from harf_runtime.constants import CHRONOS_MODEL_ID, CHRONOS_REVISION, HORIZON
from harf_runtime.constants import OIL_TARGETS as _TARGETS

OIL_TARGETS = list(_TARGETS)  # solutions index DataFrames with it
EPS = 1e-8
START_DATE = "2011-01-01"
CHRONOS_QUANTILE = 0.5
SUBMISSION_ENV = "HARF_OUT_SUBMISSION"  # the executor points this at the node's own submission file
DEFAULT_SUBMISSION = "submission/submission.csv"
INPUT_ENV = "HARF_INPUT_DIR"  # optional data folder for runs outside a workspace; ./input always wins

BuildInputs = Callable[[int], tuple[pd.DataFrame, pd.DataFrame]]

# ---------------------------------------------------------------------------
# Input data
# ---------------------------------------------------------------------------


def resolve_input_dir() -> Path:
    """./input in a run workspace, else $HARF_INPUT_DIR, else the task's data folder next to this package.

    ./input comes first on purpose: a stray environment variable must not unseal a workspace's data."""
    override = os.environ.get(INPUT_ENV)
    candidates = (Path("input"), *([Path(override)] if override else []),
                  Path(__file__).resolve().parents[1] / "harf_task" / "data")
    for directory in candidates:
        if all((directory / name).is_file() for name in ("df.csv", "fold_table.csv")):
            return directory
    raise FileNotFoundError(f"Expected df.csv and fold_table.csv in one of {candidates}")


def load_data(start_date: str = START_DATE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(weekly panel sorted by dt from start_date, re-indexed from 0; fold table with origin_idx/origin_dt)."""
    input_dir = resolve_input_dir()
    raw = pd.read_csv(input_dir / "df.csv")
    raw["dt"] = pd.to_datetime(raw["dt"])
    raw = raw.sort_values("dt").reset_index(drop=True)
    raw = raw[raw["dt"] >= pd.Timestamp(start_date)].reset_index(drop=True)
    return raw, pd.read_csv(input_dir / "fold_table.csv")


# ---------------------------------------------------------------------------
# Causal series helpers (shared by the seeds; a solution may define its own variant instead)
# ---------------------------------------------------------------------------


def causal_fill_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Forward-fill only (never looks ahead); leading gaps become 0."""
    out = df.copy()
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").ffill().fillna(0.0).astype(float)
    return out


def safe_log_return(s: pd.Series) -> pd.Series:
    """Row-wise causal return: log return when both prices are positive, else relative difference."""
    s = pd.to_numeric(s, errors="coerce").astype(float)
    prev = s.shift(1)
    both_pos = (s > 0.0) & (prev > 0.0)
    log_ret = np.log(s.clip(lower=EPS) / prev.clip(lower=EPS))
    rel_diff = (s - prev) / (prev.abs() + EPS)
    return pd.Series(np.where(both_pos, log_ret, rel_diff), index=s.index, dtype=float)


def rolling_robust_z(s: pd.Series, window: int) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").astype(float)
    min_p = max(3, window // 3)
    med = s.rolling(window, min_periods=min_p).median()
    mad = (s - med).abs().rolling(window, min_periods=min_p).median()
    return (s - med) / (1.4826 * mad + EPS)


def rolling_drawdown(log_price: pd.Series, window: int) -> pd.Series:
    peak = log_price.rolling(window, min_periods=max(3, window // 2)).max()
    return log_price - peak


def quantile_bins(x: np.ndarray, n_bins: int) -> np.ndarray:
    edges = np.unique(np.nanquantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))
    if edges.size == 0:
        return np.zeros(len(x), dtype=int)
    return np.digitize(x, edges, right=False).astype(int)


def discrete_mi(x: np.ndarray, y: np.ndarray, n_bins: int = 8) -> float:
    """Mutual information of two series after quantile binning (0 when too few finite pairs)."""
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < max(20, n_bins * 3):
        return 0.0
    xb = quantile_bins(x, n_bins)
    yb = quantile_bins(y, n_bins)
    max_x = int(xb.max()) + 1
    max_y = int(yb.max()) + 1
    joint = np.bincount(xb * max_y + yb, minlength=max_x * max_y).reshape(max_x, max_y).astype(float) / float(len(xb))
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    mi = float(np.sum(joint[nz] * np.log(joint[nz] / (px * py + EPS)[nz] + EPS)))
    return max(mi, 0.0)


# ---------------------------------------------------------------------------
# Chronos-2 on the GPUs
# ---------------------------------------------------------------------------
# Chronos2Pipeline.predict_df = (1) pandas -> arrays, CPU-heavy, then (2) predict_quantiles on the GPU. The runtime
# splits the two: (1) runs in the CPU worker processes, (2) in one process per GPU, with the same calls and
# arguments predict_df makes, so the forecasts are the ones predict_df would return.


def gpu_count() -> int:
    """Visible CUDA GPUs, counted without importing torch, so the GPU processes can start right away (each one
    re-checks its device with torch)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        n_gpu = len([d for d in visible.split(",") if d.strip() and not d.strip().startswith("-")])
    else:
        try:
            listing = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout
        except (OSError, subprocess.SubprocessError):
            listing = ""
        n_gpu = sum(line.startswith("GPU ") for line in listing.splitlines())
    if n_gpu == 0:
        raise RuntimeError("Chronos-2 must run on CUDA GPUs, but none is visible")
    return n_gpu


def load_chronos_pipeline(gpu: int):
    """A float32 replica of the pinned Chronos-2 revision on one CUDA GPU. There is no CPU path."""
    import torch
    from chronos import Chronos2Pipeline

    if gpu >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA GPU {gpu} is not visible to torch ({torch.cuda.device_count()} visible)")
    # full-precision fp32 matmuls (no TF32), so GPU numerics stay at fp32 accuracy
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes")
    return Chronos2Pipeline.from_pretrained(
        CHRONOS_MODEL_ID,
        revision=CHRONOS_REVISION,
        local_files_only=offline,
        device_map=f"cuda:{gpu}",
        torch_dtype=torch.float32,
    )


def chronos_inputs(context_df: pd.DataFrame, future_df: pd.DataFrame) -> list[dict]:
    """predict_df's own conversion of one origin's frames (one series id: the joint oil group)."""
    from chronos.df_utils import convert_df_input_to_list_of_dicts_input  # what predict_df uses

    inputs, _, _ = convert_df_input_to_list_of_dicts_input(
        df=context_df,
        future_df=future_df,
        id_column="id",
        timestamp_column="timestamp",
        target_columns=OIL_TARGETS,
        prediction_length=HORIZON,
        validate_inputs=True,
    )
    if len(inputs) != 1:
        raise ValueError(f"expected one series id per origin (the joint oil group), got {len(inputs)}")
    return inputs


def chronos_predict(pipe, inputs: list[dict], quantile: float = CHRONOS_QUANTILE) -> dict[str, np.ndarray]:
    """Forecast all oil targets jointly (cross-learning) and return {target: HORIZON values}."""
    quantiles, _ = pipe.predict_quantiles(
        inputs=inputs,
        prediction_length=HORIZON,
        quantile_levels=[quantile],
        limit_prediction_length=False,
        batch_size=100,
        cross_learning=True,
    )
    q = quantiles[0].numpy()  # [n_targets, HORIZON, 1], targets in OIL_TARGETS order
    forecasts = {}
    for i, target in enumerate(OIL_TARGETS):
        vals = q[i, :HORIZON, 0].astype(float)
        forecasts[target] = np.where(np.isfinite(vals), np.maximum(vals, EPS), vals)
    return forecasts


def _gpu_worker(gpu: int, tasks, results) -> None:
    """One process per GPU, so the GPUs never share a GIL (one process with two GPU threads was slower than one
    GPU): load the replica, warm it up while the CPUs build inputs, then forecast until a None task arrives."""
    try:
        pipe = load_chronos_pipeline(gpu)
        chronos_predict(pipe, [{"target": np.ones((len(OIL_TARGETS), 64), dtype=np.float32)}])  # first call is slow
        while (task := tasks.get()) is not None:
            k, inputs, quantile = task
            results.put(("pred", k, chronos_predict(pipe, inputs, quantile)))
    except BaseException:
        results.put(("error", gpu, traceback.format_exc()))


# ---------------------------------------------------------------------------
# Rolling-origin driver: CPU workers build inputs, GPU processes forecast
# ---------------------------------------------------------------------------
_BUILD: BuildInputs | None = None  # set before the workers fork; they inherit it


def _init_worker() -> None:
    """One BLAS/torch thread per worker process: the pool already uses every core."""
    from threadpoolctl import threadpool_limits
    import torch

    threadpool_limits(1)
    torch.set_num_threads(1)


def _build(job: tuple[int, int]) -> tuple[int, list[dict]]:
    k, origin_idx = job
    return k, chronos_inputs(*_BUILD(origin_idx))


def cpu_workers() -> int:
    """CPU cores this process may use (the executor pins each search slot to its own share)."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def run_origins(build_inputs: BuildInputs, folds: pd.DataFrame, quantile: float = CHRONOS_QUANTILE,
                workers: int | None = None) -> list[dict[str, np.ndarray]]:
    """Forecast every fold origin; returns {target: HORIZON prices} per fold, in fold order.

    build_inputs(origin_idx) -> (context_df, future_df) must be a pure function of origin_idx and data the
    solution prepared before this call (it runs in forked worker processes).

    Origin k always goes to GPU k % n_gpu and each forecast depends only on its own inputs, so neither the order
    in which inputs finish nor the number of CPU workers can change a result.
    """
    global _BUILD
    jobs = list(enumerate(int(o) for o in folds["origin_idx"]))
    n_gpu = gpu_count()
    # GPU processes first (spawned: CUDA is never initialised in this process), so their torch import and model
    # load overlap everything below
    spawn = mp.get_context("spawn")
    results, tasks = spawn.Queue(), [spawn.Queue() for _ in range(n_gpu)]
    procs = [spawn.Process(target=_gpu_worker, args=(g, tasks[g], results), daemon=True) for g in range(n_gpu)]
    for proc in procs:
        proc.start()
    # The CPU workers are forked; import torch/chronos first so they inherit the modules instead of all
    # importing them at once. Leave one core per GPU process.
    import chronos.df_utils  # noqa: F401
    import torch  # noqa: F401

    workers = max(1, min(workers or cpu_workers() - n_gpu, len(jobs)))
    _BUILD = build_inputs
    pool = mp.get_context("fork").Pool(workers, initializer=_init_worker) if workers > 1 else None
    try:
        print(f"[HARF] {len(jobs)} origins · {workers} CPU workers · Chronos-2 on {n_gpu} GPU(s)", flush=True)
        built = pool.imap_unordered(_build, jobs, chunksize=1) if pool else map(_build, jobs)
        for k, origin_inputs in built:
            tasks[k % n_gpu].put((k, origin_inputs, quantile))
        for q in tasks:
            q.put(None)
        preds: list = [None] * len(jobs)
        for _ in jobs:
            while True:
                try:
                    kind, key, value = results.get(timeout=10)
                    break
                except queue.Empty:
                    dead = [g for g, proc in enumerate(procs) if proc.exitcode not in (None, 0)]
                    if dead:
                        raise RuntimeError(f"Chronos-2 GPU worker(s) {dead} died") from None
            if kind == "error":
                raise RuntimeError(f"Chronos-2 GPU worker {key} failed:\n{value}")
            preds[key] = value
        return preds
    finally:
        _BUILD = None
        if pool is not None:
            pool.terminate()
            pool.join()
        for proc in procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()


# ---------------------------------------------------------------------------
# Submission
# ---------------------------------------------------------------------------


def finish(df: pd.DataFrame, folds: pd.DataFrame, preds: Sequence[dict[str, np.ndarray]],
           started: float | None = None) -> float:
    """Write the submission (one row per fold origin x target x horizon) and print the summary; returns Full MAE.

    The last printed line is `Final Validation Score: <MAE>`, which the search parses.
    """
    records = []
    for (_, frow), pred in zip(folds.iterrows(), preds, strict=True):
        origin_idx = int(frow["origin_idx"])
        origin_date = str(pd.Timestamp(frow["origin_dt"]).date())
        for target in OIL_TARGETS:
            for h in range(1, HORIZON + 1):
                records.append({
                    "origin_date": origin_date, "target": target, "horizon": h,
                    "pred_price": float(pred[target][h - 1]),
                    "actual_price": float(df.loc[origin_idx + h, target]),
                })
    out = pd.DataFrame(records)
    expected_rows = len(folds) * len(OIL_TARGETS) * HORIZON
    assert len(out) == expected_rows, f"expected {expected_rows} rows, got {len(out)}"
    assert np.isfinite(out["pred_price"]).all() and (out["pred_price"] > 0).all(), "bad predictions"

    path = Path(os.environ.get(SUBMISSION_ENV, DEFAULT_SUBMISSION))
    path.parent.mkdir(parents=True, exist_ok=True)
    out[["origin_date", "target", "horizon", "pred_price"]].to_csv(path, index=False)

    err = out["pred_price"] - out["actual_price"]
    mae = float(err.abs().mean())
    rmse = math.sqrt(float((err ** 2).mean()))
    per_h = " ".join(f"h{h}={err[out['horizon'] == h].abs().mean():.4f}" for h in range(1, HORIZON + 1))
    elapsed = f" | elapsed={time.time() - started:.1f}s" if started else ""
    print(f"HARF Summary | Full MAE={mae:.6f} | RMSE={rmse:.6f} | {per_h}{elapsed}")
    print(f"Final Validation Score: {mae:.6f}")
    return mae
