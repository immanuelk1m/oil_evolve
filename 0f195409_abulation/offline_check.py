"""CPU-only checks of armed_solution.py (no Chronos-2):

  identity  build_inputs of armed (nothing off) == source_solution.py on every eval and val52 origin
  simplified  simplified_solution.py builds the same float32 inputs as armed with the greedy set off
  smoke     every arm off on its own builds valid inputs on sample origins (shock, cooldown, calm, regional)

usage: .venv/bin/python 0f195409_abulation/offline_check.py identity|simplified|smoke [arm ...]
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ML = HERE.parent
HPO = ML / "runs/hpo_20261209_0f195409"
DATA = ML / "harf_task/data"


def load(path, name, off=""):
    os.environ["HARF_ABL_OFF"] = off
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def panel(df_path):
    import harf_runtime as hr

    raw = pd.read_csv(df_path)
    raw["dt"] = pd.to_datetime(raw["dt"])
    raw = raw.sort_values("dt").reset_index(drop=True)
    return raw[raw["dt"] >= pd.Timestamp(hr.START_DATE)].reset_index(drop=True)


def prepared(mod, raw):
    positions = [f"Com_{m}_MM_{s}_lag1" for m in mod.MARKETS for s in ("Long", "Short")]
    df = mod.causal_fill_numeric(raw, [*mod.BASE, *mod.CRACKS, *mod.SHOCK_VOL, *mod.BALANCE, *positions])
    mod.DATA = mod.prepare(df)
    return mod


def same(a, b):
    return a.columns.equals(b.columns) and a.equals(b)


def identity():
    sets = [("eval", DATA / "df.csv", pd.read_csv(DATA / "fold_table.csv")),
            ("val52", HPO / "data/df_until_2023-01-02.csv", pd.read_csv(HPO / "data/fold_val52.csv"))]
    for label, df_path, folds in sets:
        raw = panel(df_path)
        src = prepared(load(HERE / "source_solution.py", "src_" + label), raw)
        arm = prepared(load(HERE / "armed_solution.py", "arm_" + label), raw)
        bad = []
        for o in folds["origin_idx"].astype(int):
            (c1, f1), (c2, f2) = src.build_inputs(o), arm.build_inputs(o)
            if not (same(c1, c2) and same(f1, f2)):
                bad.append(o)
        print(f"{label}: {len(folds)} origins, mismatches {bad}", flush=True)
        assert not bad


def simplified():
    import json

    off = ",".join(json.loads((HERE / "results/greedy_accepted.json").read_text())["removed"])
    print("off:", off, flush=True)
    for label, df_path, fold_path in (("eval", DATA / "df.csv", DATA / "fold_table.csv"),
                                      ("val52", HPO / "data/df_until_2023-01-02.csv", HPO / "data/fold_val52.csv")):
        raw, folds = panel(df_path), pd.read_csv(fold_path)
        a = prepared(load(HERE / "armed_solution.py", "armed_" + label, off), raw)
        # SHOCK_VOL is gone from the simplified file; prepared() needs the fill list only
        b = load(HERE / "simplified_solution.py", "simple_" + label)
        b.SHOCK_VOL = (b.OVX,)
        b = prepared(b, raw)
        bad, worst = [], 0.0
        for o in folds["origin_idx"].astype(int):
            for x, y in zip(a.build_inputs(o), b.build_inputs(o)):
                assert list(x.columns) == list(y.columns), (o, set(x.columns) ^ set(y.columns))
                assert (x["timestamp"] == y["timestamp"]).all()
                nx, ny = (z.drop(columns=["id", "timestamp"]).to_numpy(float) for z in (x, y))
                worst = max(worst, np.abs(nx - ny).max())
                if not np.array_equal(nx.astype(np.float32), ny.astype(np.float32)):
                    bad.append(o)
        print(f"{label}: {len(folds)} origins, float32 mismatches {sorted(set(bad))}, max abs diff {worst:.2e}", flush=True)
        assert not bad


def sample_origins(mod, folds):
    """Origins that reach every branch: onset, cooldown, regional-led, calm, active."""
    d = mod.DATA
    picks = {}
    for o in folds["origin_idx"].astype(int):
        shock = bool(d.onset[o - mod.SHOCK_COOLDOWN : o + 1].any())
        kind = "onset" if d.onset[o] else "regional" if d.regional_led[o - 4 : o + 1].any() else \
            "cooldown" if shock else None
        if kind and kind not in picks:
            picks[kind] = o
    picks.setdefault("first", int(folds["origin_idx"].iloc[0]))
    picks.setdefault("last", int(folds["origin_idx"].iloc[-1]))
    picks.setdefault("mid", int(folds["origin_idx"].iloc[len(folds) // 2]))
    return picks


def smoke(arms):
    raw = panel(DATA / "df.csv")
    folds = pd.read_csv(DATA / "fold_table.csv")
    base = prepared(load(HERE / "armed_solution.py", "arm_base"), raw)
    picks = sample_origins(base, folds)
    print("sample origins", picks, flush=True)
    ref = {o: base.build_inputs(o) for o in picks.values()}
    arms = arms or list(base.ARMS)
    for a in arms:
        mod = prepared(load(HERE / "armed_solution.py", "arm_" + a, a), raw)
        changed, shapes = 0, []
        for o in picks.values():
            c, f = mod.build_inputs(o)
            assert np.isfinite(c.drop(columns=["id", "timestamp"]).to_numpy(float)).all(), (a, o)
            assert np.isfinite(f.drop(columns=["id", "timestamp"]).to_numpy(float)).all(), (a, o)
            assert list(c.columns[2:6]) == mod.OIL_TARGETS and len(f) == mod.HORIZON, (a, o)
            changed += not (same(c, ref[o][0]) and same(f, ref[o][1]))
            shapes.append(f"{c.shape[0]}x{c.shape[1]}")
        print(f"{a:22s} ok  changed {changed}/{len(picks)}  ctx {' '.join(shapes)}", flush=True)


if __name__ == "__main__":
    threadpool_limits(1)
    {"identity": lambda: identity(), "simplified": lambda: simplified(), "smoke": lambda: smoke(sys.argv[2:])}[sys.argv[1]]()
