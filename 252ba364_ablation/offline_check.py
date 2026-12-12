"""CPU-only checks (no Chronos-2, no scoring):
  identity              armed (nothing off) builds the source's inputs on all 168 eval + 260 pre-2023 origins
  smoke [arm ...]       each arm off alone builds valid inputs on sample pre-2023 origins
  simplified <file> <off> [eval]  a cleaned file builds the same float32 inputs as armed with `off` off
"""
import importlib.util
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ML = HERE.parent
DATA = ML / "harf_task/data14"
CUT = HERE / "data/df_until_2023-01-02.csv"
_MODS = {}


def load(path, off=""):
    key = (str(path), off)
    if key not in _MODS:
        os.environ["HARF_ABL_OFF"] = off
        name = f"m{len(_MODS)}_{os.getpid()}"
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        _MODS[key] = mod
    return _MODS[key]


def ready(path, off, df_path):
    mod = load(path, off)
    if getattr(mod, "_panel", None) != str(df_path):
        raw = pd.read_csv(df_path, parse_dates=["dt"]).sort_values("dt")
        raw = raw[raw["dt"] >= pd.Timestamp("2011-01-01")].reset_index(drop=True)
        mod.DATA = mod.prepare(mod.causal_fill_numeric(raw, mod.BASE))
        mod._panel = str(df_path)
    return mod


def compare(job):
    (pa, oa), (pb, ob), df_path, o = job
    with threadpool_limits(1):
        a, b = ready(pa, oa, df_path).build_inputs(o), ready(pb, ob, df_path).build_inputs(o)
    for x, y in zip(a, b):
        if not x.columns.equals(y.columns) or len(x) != len(y):
            return o, "columns"
        num = [c for c in x.columns if c not in ("id", "timestamp")]
        if not (x["timestamp"].equals(y["timestamp"])
                and np.array_equal(x[num].to_numpy(np.float32), y[num].to_numpy(np.float32))):
            return o, "values"
    return o, None


def smoke_one(job):
    off, df_path, o = job
    try:
        with threadpool_limits(1):
            c, f = ready(HERE / "armed_solution.py", off, df_path).build_inputs(o)
        num = [k for k in c.columns if k not in ("id", "timestamp")]
        assert np.isfinite(c[num].to_numpy(float)).all() and len(f) == 4
        return off, o, None
    except Exception as e:
        return off, o, repr(e)


def sets(with_eval):
    out = [("pre2023", CUT, pd.read_csv(HERE / "data/fold_val260.csv"))]
    if with_eval:
        out.append(("eval inputs only", DATA / "df.csv", pd.read_csv(DATA / "fold_table.csv")))
    return out


def run_compare(a, b, with_eval):
    with ProcessPoolExecutor(18) as ex:
        for label, df_path, folds in sets(with_eval):
            jobs = [(a, b, df_path, int(o)) for o in folds["origin_idx"]]
            bad = [r for r in ex.map(compare, jobs, chunksize=8) if r[1]]
            print(label, len(jobs), "origins, mismatches", bad, flush=True)
            assert not bad


if __name__ == "__main__":
    cmd = sys.argv[1]
    armed = HERE / "armed_solution.py"
    if cmd == "identity":
        run_compare((HERE / "source_solution.py", ""), (armed, ""), True)
    elif cmd == "simplified":
        run_compare((armed, sys.argv[3]), (HERE / sys.argv[2], ""), "eval" in sys.argv[4:])
    elif cmd == "smoke":
        arms = sys.argv[2:] or list(load(armed).ARMS)
        o = pd.read_csv(HERE / "data/fold_val260.csv")["origin_idx"].astype(int).tolist()[::13]
        with ProcessPoolExecutor(18) as ex:
            res = list(ex.map(smoke_one, [(a, CUT, k) for a in arms for k in o], chunksize=len(o)))
        bad = [r for r in res if r[2]]
        print(len(res), "smoke builds,", len(bad), "failed", bad[:8])
