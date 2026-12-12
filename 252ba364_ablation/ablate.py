"""Arm ablation of evolve node 252ba364 on pre-2023 origins only (rules: ~/myoil/harf/REPRO_REPORT.md section 14).

    .venv/bin/python 252ba364_ablation/ablate.py <setup|verify|loo>      (backward.py / forward.py import this)

One run forecasts 260 origins (data cut at 2023-01-02): pre208 = the first 208, val52 = the last 52. A run is keyed by
its set of arms turned off and cached in runs/<key>/. The evaluation period is never forecast here.
Acceptance against the original node: pre208 MAE, val52 MAE and pooled volatile MAE each <= original x 1.01.
"""
from __future__ import annotations

import ast
import hashlib
import json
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
RUNS, RES, DAT = HERE / "runs", HERE / "results", HERE / "data"
HPO = ML / "runs/hpo_20261209_252ba364"
SOURCE_SHA = "86fb52fffdf4e2236e5483e65707abc06c0ffee4af7d4e288123b49aceae303a"
KEY = ["origin_date", "target", "horizon"]
TOL, WORKERS = 1.01, 8

os.environ["HPO_NODE"] = "252ba364"
sys.path[:0] = [str(ML / "hpo"), str(ML)]
import tune_solution as ts  # noqa: E402
from tune_node import CORE_FIRST, CORES_PER_TOKEN, N_GPU, _Token  # noqa: E402
from harf_runtime import constants as C  # noqa: E402

_LOG = threading.Lock()


def log(msg):
    line = f"[{time.strftime('%F %T')}] {msg}"
    print(line, flush=True)
    with _LOG, open(HERE / "ablate.log", "a") as f:
        f.write(line + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


ARMED_SHA = sha(HERE / "armed_solution.py")


def arms():
    for n in ast.parse((HERE / "armed_solution.py").read_text()).body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "ARMS":
            return list(ast.literal_eval(n.value))
    raise RuntimeError("ARMS not found")


def setup():
    for p in (RUNS, RES, DAT):
        p.mkdir(exist_ok=True)
    assert sha(HERE / "source_solution.py") == SOURCE_SHA
    raw = (ML / "harf_task/data14/df.csv").read_text().splitlines(keepends=True)
    dates = pd.read_csv(ML / "harf_task/data14/df.csv", usecols=["dt"]).dt
    keep = [raw[0], *(x for x, d in zip(raw[1:], dates, strict=True) if pd.Timestamp(d) <= pd.Timestamp("2023-01-02"))]
    (DAT / "df_until_2023-01-02.csv").write_text("".join(keep))
    assert sha(DAT / "df_until_2023-01-02.csv") == sha(HPO / "data/df_until_2023-01-02.csv")
    df = pd.read_csv(DAT / "df_until_2023-01-02.csv", parse_dates=["dt"]).sort_values("dt")
    d = df[df.dt >= pd.Timestamp("2011-01-01")].reset_index(drop=True).dt
    first = int(d.searchsorted(pd.Timestamp("2021-12-13"))) - 208
    rows = []
    for fold, o in enumerate(range(first, first + 260), 1):
        r = dict(fold=fold, origin_idx=o, origin_dt=d[o].date(), history_start_idx=o - 15,
                 history_start_dt=d[o - 15].date(), train_end_idx_for_mi=o - 4, train_end_dt_for_mi=d[o - 4].date())
        for h in range(1, 5):
            r[f"future_{h}_idx"], r[f"future_{h}_dt"] = o + h, d[o + h].date()
        rows.append(r)
    f = pd.DataFrame(rows).astype(str)
    assert (f.origin_dt.iloc[0], f.origin_dt.iloc[207], f.origin_dt.iloc[208], f.origin_dt.iloc[259]) == \
        ("2017-12-18", "2021-12-06", "2021-12-13", "2022-12-05")
    v = pd.read_csv(HPO / "data/fold_val52.csv", dtype=str)
    assert v.drop(columns="fold").equals(f.iloc[208:].reset_index(drop=True).drop(columns="fold"))
    f.to_csv(DAT / "fold_val260.csv", index=False)
    log("setup: 260 pre-2023 origins (208 + 52), cut data identical to the node's HPO data")


_T = {}


def truth():
    """index (origin_date, target, horizon): actual, volatile (official definition on the cut panel), is_b (val52)."""
    if not _T:
        df = pd.read_csv(DAT / "df_until_2023-01-02.csv", parse_dates=["dt"]).sort_values("dt").reset_index(drop=True)
        d = df[df.dt >= pd.Timestamp("2011-01-01")].reset_index(drop=True)
        rows = []
        folds = pd.read_csv(DAT / "fold_val260.csv")
        for t in C.OIL_TARGETS:
            lg = np.log(df[t].to_numpy())
            thr = np.quantile(np.abs(lg[4:] - lg[:-4]), 0.90)
            for k, f in enumerate(folds.itertuples()):
                o = int(f.origin_idx)
                vol = abs(np.log(d[t][o + 4]) - np.log(d[t][o])) > thr
                rows += [(f.origin_dt, t, h, float(d[t][o + h]), bool(vol), k >= 208, k) for h in range(1, 5)]
        _T["t"] = pd.DataFrame(rows, columns=KEY + ["actual", "volatile", "is_b", "k"]).set_index(KEY)
    return _T["t"]


def predictions(path):
    g = truth()
    p = pd.read_csv(path, converters={"pred_price": float}).set_index(KEY)
    assert len(p) == len(g) == 260 * 16 and p.index.is_unique
    v = p.pred_price.reindex(g.index).to_numpy()
    assert np.isfinite(v).all()
    return v


def score(pred):
    g = truth()
    e = np.abs(pred - g.actual.to_numpy())
    b, vol = g.is_b.to_numpy(), g.volatile.to_numpy()
    return {k: float(v) for k, v in dict(a=e[~b].mean(), b=e[b].mean(), vol=e[vol].mean(), all=e.mean(),
            calm=e[~vol].mean(), a_vol=e[~b & vol].mean(), b_vol=e[b & vol].mean(),
            rmse=np.sqrt((e**2).mean())).items()}


def key_of(off):
    return "ALL_ON" if not off else hashlib.sha1(",".join(sorted(set(off))).encode()).hexdigest()[:12]


def run(off, script=None, tag=None):
    """Forecast the 260 origins with `off` turned off (or run `script`); None when it crashes. Cached."""
    off = sorted(set(off))
    src = Path(script or HERE / "armed_solution.py")
    d = RUNS / (tag or key_of(off))
    res = d / "result.json"
    if res.exists():
        r = json.loads(res.read_text())
        if r["code"] == sha(src):
            return r
    if d.exists():
        shutil.rmtree(d)
    (d / "input").mkdir(parents=True)
    shutil.copy2(src, d / "solution.py")
    (d / "wrapper.py").write_text(ts.WRAPPER)
    (d / "input/df.csv").symlink_to(DAT / "df_until_2023-01-02.csv")
    (d / "input/fold_table.csv").symlink_to(DAT / "fold_val260.csv")
    with _Token() as tok:
        first = CORE_FIRST + tok.k * CORES_PER_TOKEN
        env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", HARF_ABL_OFF=",".join(off),
                   CUDA_VISIBLE_DEVICES=str(tok.k % N_GPU))
        t0 = time.time()
        with open(d / "log.txt", "w") as f:
            rc = subprocess.run(["taskset", "-c", f"{first}-{first + CORES_PER_TOKEN - 1}", str(PY), "wrapper.py"],
                                cwd=d, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        log(f"FAILED {d.name} off={','.join(off)} rc={rc}")
        return None
    r = dict(off=off, code=sha(src), seconds=time.time() - t0, sha=sha(d / "predictions.csv"),
             **score(predictions(d / "predictions.csv")))
    res.write_text(json.dumps(r, indent=1))
    log(f"done {d.name} off[{len(off)}] A {r['a']:.4f} B {r['b']:.4f} vol {r['vol']:.4f} ({r['seconds']:.0f} s)")
    return r


def run_many(offs):
    keys = [frozenset(o) for o in offs]
    unique = list(dict.fromkeys(keys))  # the same set twice in one batch would share (and delete) one run folder
    with ThreadPoolExecutor(WORKERS) as pool:
        done = dict(zip(unique, pool.map(run, unique)))
    return [done[k] for k in keys]


def base():
    r = run([])
    assert r, "the original failed"
    return r


def rel(r):
    b = base()
    return {k: r[k] / b[k] - 1.0 for k in ("a", "b", "vol", "all", "calm")}


def ok(r):
    return r is not None and all(rel(r)[k] <= TOL - 1.0 + 1e-12 for k in ("a", "b", "vol"))


def verify():
    r = base()
    src = run([], script=HERE / "source_solution.py", tag="SOURCE")
    assert src["sha"] == r["sha"], "armed (all on) differs from the source"
    mine = pd.read_csv(RUNS / "ALL_ON/predictions.csv").iloc[208 * 16:].reset_index(drop=True)
    node = pd.read_csv(HPO / "space/DEFAULT/predictions.csv")
    same = bool(np.array_equal(mine.pred_price, node.pred_price))
    log(f"verify: armed == source; val52 part == the node's own val52 run: {same}; "
        f"A {r['a']:.6f} B {r['b']:.6f} vol {r['vol']:.6f} ({int(truth().volatile.sum())} volatile rows)")


def changed(off):
    p, q = (pd.read_csv(RUNS / k / "predictions.csv").pred_price.to_numpy() for k in (key_of(off), "ALL_ON"))
    diff = (p != q).reshape(260, 16).any(axis=1)
    return int(diff[:208].sum()), int(diff[208:].sum())


def loo():
    base()
    names = arms()
    out = []
    for a, r in zip(names, run_many([[a] for a in names])):
        if r is None:
            out.append(dict(arm=a, failed=True))
            continue
        d, (ca, cb) = rel(r), changed([a])
        out.append(dict(arm=a, failed=False, **{f"d_{k}": v * 100 for k, v in d.items()}, changed_a=ca, changed_b=cb,
                        ok=ok(r)))
    t = pd.DataFrame(out)
    t["worst"] = t[["d_a", "d_b", "d_vol"]].max(axis=1)

    def cls(r):
        if r.failed:
            return "failed"
        if r.changed_a + r.changed_b == 0:
            return "무효"
        if not r.ok:
            return "필요"
        return "해로움" if r.d_a <= 0 and r.d_b <= 0 else "미미"

    t["class"] = t.apply(cls, axis=1)
    t = t.sort_values("worst")
    t.to_csv(RES / "loo.csv", index=False)
    log("loo:\n" + t.round(2).to_string())


if __name__ == "__main__":
    {"setup": setup, "verify": verify, "loo": loo}[sys.argv[1]]()
