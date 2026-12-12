"""Arm ablation and simplification of evolve node 0f195409.

    .venv/bin/python 0f195409_abulation/ablate.py <setup|verify|loo|greedy|final|report>

Every run is keyed by the set of arms turned off (HARF_ABL_OFF) and the period, and cached in runs/<key>_<period>/,
so any step can be re-run and resumes. Periods: val52 (pre-2023 validation origins, data cut at 2023-01-02) and
eval (the 168 evaluation origins). Runs take cores and a GPU from the slot tokens shared with the HPO pipelines
(runs/hpo_nodes_locks, hpo/tune_node.py).

Acceptance (both periods, always against the original node): Full MAE <= original; Full RMSE, Calm MAE,
Volatile MAE and Volatile RMSE <= original x 1.01; on eval also the official guardrails.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ML = HERE.parent
PY = ML / ".venv/bin/python"
HPO = ML / "runs/hpo_20261209_0f195409"
DATA = ML / "harf_task/data"
RUNS, RES = HERE / "runs", HERE / "results"
SOURCE_SHA = "549fdec75db20da117603b906e8c0f85ee6ec14af41d2d1c213b706953dbdbab"
BASE_VAL = HPO / "space/DEFAULT/predictions.csv"
BASE_EVAL = HPO / "check/eval_default/submission.csv"
PERIODS = ("val52", "eval")
KEY = ["origin_date", "target", "horizon"]
METRICS = ("full_mae", "full_rmse", "calm_mae", "vol_mae", "vol_rmse")
TOL = 1.01  # the other four metrics may be at most 1% worse than the original
GUARD = {"full_rmse": 7.418362, "vol_mae": 18.697266, "vol_rmse": 28.360823}
WINDOW = 4  # greedy: candidates tested in parallel against the same accepted set

os.environ.setdefault("HPO_NODE", "0f195409")
sys.path[:0] = [str(ML / "hpo"), str(ML)]
from tune_node import _Token, CORE_FIRST, CORES_PER_TOKEN, N_GPU  # noqa: E402  shared slot tokens
from tune_solution import WRAPPER  # noqa: E402  val52 wrapper: predictions.csv + result.json

_LOG_LOCK = threading.Lock()


def log(msg: str) -> None:
    line = f"[{time.strftime('%F %T')}] {msg}"
    print(line, flush=True)
    with _LOG_LOCK, open(HERE / "ablate.log", "a") as f:
        f.write(line + "\n")


def arms() -> list[str]:
    import ast

    tree = ast.parse((HERE / "armed_solution.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "ARMS":
            return list(ast.literal_eval(node.value))
    raise RuntimeError("ARMS not found")


# --------------------------------------------------------------------------- scoring

def _panel() -> pd.DataFrame:
    df = pd.read_csv(DATA / "df.csv", parse_dates=["dt"]).sort_values("dt").reset_index(drop=True)
    return df


def truth(period: str) -> pd.DataFrame:
    """(origin_date, target, horizon) -> actual price and the official volatile flag (pre-2023 90th percentile of
    |4-week log move| per target, applied to the origin's own move), for the period's folds."""
    from harf_runtime import constants as C

    full = _panel()
    d = full[full.dt >= pd.Timestamp("2011-01-01")].reset_index(drop=True)
    dates = full.dt.dt.strftime("%Y-%m-%d")
    thresholds = {}
    for t in C.OIL_TARGETS:
        logs = np.log(full[t].clip(lower=1e-12).to_numpy())
        moves = np.abs(logs[C.HORIZON:] - logs[: -C.HORIZON])
        thresholds[t] = float(np.quantile(moves[(dates.iloc[: -C.HORIZON] < C.EVAL_START).to_numpy()], 0.90))
    folds = pd.read_csv(DATA / "fold_table.csv") if period == "eval" else pd.read_csv(HPO / "data/fold_val52.csv")
    rows = []
    for f in folds.itertuples():
        o = int(f.origin_idx)
        assert str(d.dt[o].date()) == str(f.origin_dt)
        for t in C.OIL_TARGETS:
            move = abs(math.log(d[t][o + C.HORIZON]) - math.log(d[t][o]))
            for h in range(1, C.HORIZON + 1):
                rows.append((str(f.origin_dt), t, h, float(d[t][o + h]), move > thresholds[t]))
    return pd.DataFrame(rows, columns=KEY + ["actual", "volatile"]).set_index(KEY)


_TRUTH: dict[str, pd.DataFrame] = {}


def predictions(path: Path, period: str) -> np.ndarray:
    grid = _TRUTH.setdefault(period, truth(period))
    p = pd.read_csv(path, converters={"pred_price": float})
    p["origin_date"] = p["origin_date"].astype(str)
    p = p.set_index(KEY)
    assert len(p) == len(grid) and p.index.is_unique, path
    v = p.pred_price.reindex(grid.index).to_numpy()
    assert np.isfinite(v).all() and (v > 0).all(), path
    return v


def score(pred: np.ndarray, period: str) -> dict:
    grid = _TRUTH.setdefault(period, truth(period))
    err = pred - grid.actual.to_numpy()
    vol = grid.volatile.to_numpy()
    out = dict(full_mae=np.abs(err).mean(), full_rmse=np.sqrt(np.mean(err**2)), calm_mae=np.abs(err[~vol]).mean(),
               vol_mae=np.abs(err[vol]).mean(), vol_rmse=np.sqrt(np.mean(err[vol] ** 2)))
    h = grid.index.get_level_values("horizon").to_numpy()
    tg = grid.index.get_level_values("target").to_numpy()
    out.update({f"mae_h{k}": np.abs(err[h == k]).mean() for k in range(1, 5)})
    out.update({f"mae_{t}": np.abs(err[tg == t]).mean() for t in pd.unique(tg)})
    return {k: float(v) for k, v in out.items()}


def baseline() -> dict:
    return json.loads((RES / "baseline.json").read_text())


def passes(m: dict, base: dict, period: str) -> tuple[bool, list[str]]:
    why = []
    if m["full_mae"] > base["full_mae"] + 1e-12:
        why.append(f"{period} full_mae {m['full_mae']:.6f} > {base['full_mae']:.6f}")
    for k in METRICS[1:]:
        if m[k] > base[k] * TOL + 1e-12:
            why.append(f"{period} {k} {m[k]:.4f} > {base[k] * TOL:.4f}")
    if period == "eval":
        why += [f"guardrail {k}" for k, lim in GUARD.items() if m[k] > lim]
    return not why, why


# --------------------------------------------------------------------------- runs

def key_of(off) -> str:
    off = sorted(set(off))
    return "ALL_ON" if not off else hashlib.sha1(",".join(off).encode()).hexdigest()[:12]


def run(off, period: str, script: Path | None = None, tag: str | None = None) -> dict | None:
    """One run of armed_solution.py (or `script`) with `off` turned off; cached by result.json."""
    off = sorted(set(off))
    d = RUNS / f"{tag or key_of(off)}_{period}"
    res = d / "result.json"
    if res.exists():
        return json.loads(res.read_text())
    if d.exists():
        shutil.rmtree(d)
    (d / "input").mkdir(parents=True)
    shutil.copy2(script or HERE / "armed_solution.py", d / "solution.py")
    (d / "params.json").write_text(json.dumps(dict(off=off, period=period, script=str(script or "armed")), indent=1))
    if period == "eval":
        (d / "input/df.csv").symlink_to((DATA / "df.csv").resolve())
        (d / "input/fold_table.csv").symlink_to((DATA / "fold_table.csv").resolve())
        cmd, out = "solution.py", d / "submission.csv"
    else:
        (d / "input/df.csv").symlink_to(HPO / "data/df_until_2023-01-02.csv")
        (d / "input/fold_table.csv").symlink_to(HPO / "data/fold_val52.csv")
        (d / "wrapper.py").write_text(WRAPPER)
        cmd, out = "wrapper.py", d / "predictions.csv"
    with _Token() as tok:
        first = CORE_FIRST + tok.k * CORES_PER_TOKEN
        env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", HARF_ABL_OFF=",".join(off),
                   HARF_OUT_SUBMISSION=str(d / "submission.csv"), CUDA_VISIBLE_DEVICES=str(tok.k % N_GPU))
        (d / "token.txt").write_text(f"token {tok.k} cores {first}-{first + CORES_PER_TOKEN - 1} gpu {tok.k % N_GPU}\n")
        t0 = time.time()
        with open(d / "log.txt", "w") as f:
            rc = subprocess.run(["taskset", "-c", f"{first}-{first + CORES_PER_TOKEN - 1}", str(PY), cmd], cwd=d,
                                env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        log(f"FAILED {d.name} off={off} rc={rc}")
        return None
    pred = predictions(out, period)
    r = dict(off=off, period=period, seconds=time.time() - t0, sha=hashlib.sha256(out.read_bytes()).hexdigest(),
             same_as_original=bool(np.array_equal(pred, _base_pred(period))), **score(pred, period))
    res.write_text(json.dumps(r, indent=1))
    log(f"done {d.name} off={','.join(off) or '-'} MAE {r['full_mae']:.6f} ({r['seconds']:.0f} s)")
    return r


_BASE_PRED: dict[str, np.ndarray] = {}


def _base_pred(period: str) -> np.ndarray:
    if period not in _BASE_PRED:
        _BASE_PRED[period] = predictions(BASE_VAL if period == "val52" else BASE_EVAL, period)
    return _BASE_PRED[period]


def test(off) -> dict:
    """val52 first; eval only if val52 passes. Returns a row with both periods' metrics and the verdict."""
    base = baseline()
    row = dict(off=",".join(sorted(off)))
    for period in PERIODS:
        r = run(off, period)
        if r is None:
            return {**row, "ok": False, "why": f"{period} run failed"}
        row.update({f"{period}_{k}": r[k] for k in METRICS}, **{f"{period}_same": r["same_as_original"]})
        ok, why = passes(r, base[period], period)
        if not ok:
            return {**row, "ok": False, "why": "; ".join(why)}
    return {**row, "ok": True, "why": ""}


# --------------------------------------------------------------------------- steps

def setup() -> None:
    RES.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    assert hashlib.sha256((HERE / "source_solution.py").read_bytes()).hexdigest() == SOURCE_SHA
    assert hashlib.sha256((HPO / "source_solution.py").read_bytes()).hexdigest() == SOURCE_SHA
    base = {p: score(_base_pred(p), p) for p in PERIODS}
    # the eval scoring must agree with the official validator
    from engine.validation.harf_validator import validate_harf_submission

    v = validate_harf_submission(submission_path=BASE_EVAL, data_dir=DATA,
                                 code=(HERE / "source_solution.py").read_text(), require_hpo_contract=False)["metrics"]
    for mine, theirs in (("full_mae", "mae_all"), ("full_rmse", "rmse_all"), ("calm_mae", "calm_mae"),
                         ("vol_mae", "volatile_mae"), ("vol_rmse", "volatile_rmse")):
        assert abs(base["eval"][mine] - v[theirs]) < 1e-9, (mine, base["eval"][mine], v[theirs])
    grid = _TRUTH["val52"]
    base["val52"]["volatile_rows"] = int(grid.volatile.sum())
    base["eval"]["volatile_rows"] = int(_TRUTH["eval"].volatile.sum())
    (RES / "baseline.json").write_text(json.dumps(base, indent=1))
    log("setup: baseline " + json.dumps({p: {k: round(base[p][k], 6) for k in METRICS} for p in PERIODS}))


def verify() -> None:
    """All arms on must reproduce the original forecasts byte for byte in both periods."""
    for period in PERIODS:
        r = run([], period)
        assert r and r["same_as_original"], f"{period}: all-on armed differs from the original"
    log("verify: all-on armed == original in val52 and eval")


def loo() -> None:
    names = arms()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda a_p: run([a_p[0]], a_p[1]), [(a, p) for a in names for p in PERIODS]))
    base = baseline()
    rows = []
    for a in names:
        row = dict(arm=a)
        for p in PERIODS:
            r = json.loads((RUNS / f"{key_of([a])}_{p}/result.json").read_text())
            row.update({f"{p}_d_{k}": r[k] - base[p][k] for k in METRICS}, **{f"{p}_same": r["same_as_original"]})
            row[f"{p}_ok"] = passes(r, base[p], p)[0]
        row["ok"] = row["val52_ok"] and row["eval_ok"]
        row["rank_score"] = row["val52_d_full_mae"] / base["val52"]["full_mae"] + \
            row["eval_d_full_mae"] / base["eval"]["full_mae"]
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("rank_score", kind="stable")
    out.to_csv(RES / "loo.csv", index=False)
    log(f"loo: {len(out)} arms, pass alone {int(out.ok.sum())}, no effect "
        f"{int((out.val52_same & out.eval_same).sum())}")


def greedy() -> None:
    """Cumulative removal in LOO order (no-effect arms first), then a second pass over the rejected ones.
    WINDOW candidates are tested in parallel against the same accepted set; the first that passes (in order) is
    accepted, the ones before it are rejected, and the ones after it are tested again against the new set."""
    lo = pd.read_csv(RES / "loo.csv")
    lo["no_effect"] = lo.val52_same & lo.eval_same
    order = list(lo.sort_values(["no_effect", "rank_score"], ascending=[False, True], kind="stable").arm)
    accepted: list[str] = []
    rows = []
    for rnd in (1, 2):
        queue = [a for a in order if a not in accepted]
        rejected = []
        while queue:
            batch = queue[:WINDOW]
            with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                results = list(pool.map(lambda a: test(accepted + [a]), batch))
            for a, r in zip(batch, results):
                if r["ok"]:
                    accepted.append(a)
                    rows.append(dict(round=rnd, arm=a, decision="removed", **r))
                    log(f"greedy r{rnd}: REMOVE {a} -> {len(accepted)} removed; "
                        f"val {r['val52_full_mae']:.6f} eval {r['eval_full_mae']:.6f}")
                    queue = queue[batch.index(a) + 1:]
                    break
                rejected.append(a)
                rows.append(dict(round=rnd, arm=a, decision="kept", **r))
                log(f"greedy r{rnd}: keep {a} ({r['why']})")
            else:
                queue = queue[len(batch):]
        pd.DataFrame(rows).to_csv(RES / "greedy.csv", index=False)
        (RES / "greedy_accepted.json").write_text(json.dumps(dict(removed=accepted), indent=1))
        if not set(rejected) - set(accepted) or rnd == 2:
            break
    log(f"greedy: removed {len(accepted)} arms: {accepted}")


def simplified_tag() -> str:
    """Cache key of the simplified file's runs: changes with the file, so an edited file is never scored from cache."""
    return "SIMPLIFIED_" + hashlib.sha256((HERE / "simplified_solution.py").read_bytes()).hexdigest()[:8]


def final() -> None:
    """simplified_solution.py must reproduce the armed final set byte for byte in both periods."""
    removed = json.loads((RES / "greedy_accepted.json").read_text())["removed"]
    for period in PERIODS:
        armed = run(removed, period)
        simple = run([], period, script=HERE / "simplified_solution.py", tag=simplified_tag())
        assert armed and simple, period
        assert armed["sha"] == simple["sha"], f"{period}: simplified differs from armed final set"
    log("final: simplified_solution.py == armed final set in val52 and eval")


def report() -> None:
    from engine.validation.harf_validator import (check_harf_architecture_compliance,
                                                  compute_harf_complexity_stats, validate_harf_submission)

    base = baseline()
    out = {}
    for label, script, tag in (("original", HERE / "source_solution.py", "ALL_ON"),
                               ("simplified", HERE / "simplified_solution.py", simplified_tag())):
        code = script.read_text()
        v = validate_harf_submission(submission_path=RUNS / f"{tag}_eval/submission.csv", data_dir=DATA, code=code,
                                     baseline_metrics=C.EVAL168_LEGACY_BASELINE, require_hpo_contract=False)
        out[label] = dict(
            val52=json.loads((RUNS / f"{tag}_val52/result.json").read_text()),
            eval=json.loads((RUNS / f"{tag}_eval/result.json").read_text()),
            feasible=v.get("feasible"), guardrails=v.get("guardrail_messages", []),
            complexity=compute_harf_complexity_stats(code),
            compliance=check_harf_architecture_compliance(code, require_hpo_contract=False),
        )
    for p in PERIODS:
        ok, why = passes(out["simplified"][p], base[p], p)
        out["simplified"][f"{p}_passes"] = [ok, why]
    (RES / "report.json").write_text(json.dumps(out, indent=1, default=str))
    log("report: " + json.dumps({k: {p: round(v[p]["full_mae"], 6) for p in PERIODS} for k, v in out.items()}))


if __name__ == "__main__":
    {"setup": setup, "verify": verify, "loo": loo, "greedy": greedy, "final": final, "report": report}[sys.argv[1]]()
