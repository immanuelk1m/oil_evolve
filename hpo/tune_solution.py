"""Tune an evolved HARF solution's constants on pre-2023 validation origins only, then evaluate once on the 168
evaluation origins (the same rules as ~/myoil/harf REPRO_REPORT.md section 11).

Driver (needs optuna):  uv run --no-project --with optuna==4.5.0 --with pandas python hpo/tune_solution.py <cmd>
Trials run as subprocesses with the project venv (.venv/bin/python: harf_runtime, chronos, torch).

Commands, in order: setup, check, space, tune, final, report.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

ML = Path(__file__).resolve().parents[1]
PY = ML / ".venv" / "bin" / "python"
SOURCE = ML / "runs/20261209_164625_harf_chronos2_smoke/workspace/best_solution/solution.py"
ROOT = Path(os.environ.get("HPO_ROOT", ML / "runs/hpo_20261209_ce95e3ef"))
# harf_task/data14 (14 variables) for solutions of the restricted search; default = the full 138-variable data
DATA = Path(os.environ.get("HARF_DATA_DIR", ML / "harf_task" / "data"))
FIRST_EVAL, N_VAL, H = "2023-01-02", 52, 4
SOURCE_MAE = 3.622863
N_TRIALS, MAX_ATTEMPTS = 100, 200  # FIXED_K >= 9 cannot find K separated analogs (assert) and fails fast
SLOTS, CORES_PER_SLOT = 2, 6
CORE_BASE = 12  # HPO trials use cores 12..23; the evolve run's slots spread over all cores anyway

# name -> (kind, spec, default). Pair widths map to HIGH = LOW + WIDTH.
SPACE = {
    "FIXED_K": ("int", (1, 10), 3),
    "POOL_SIZE": ("cat", (16, 24, 32, 48), 32),
    "MAX_CHRONOS_COVARIATES": ("cat", (8, 12, 16, 24, 32), 24),
    "POINT_DECAY": ("float", (0.85, 1.0), 0.96),
    "ONSET_COOLDOWN": ("cat", (2, 4, 6), 4),
    "RETRIEVAL_STRESS_LOW": ("float", (0.5, 0.8), 0.65),
    "RETRIEVAL_STRESS_WIDTH": ("float", (0.05, 0.25), 0.13),
    "STRESS_GATE_LOW": ("float", (0.7, 0.9), 0.82),
    "STRESS_GATE_WIDTH": ("float", (0.04, 0.2), 0.12),
    "VOL_MATCH_CUTOFF": ("float", (0.5, 0.9), 0.70),
    "FUTURE_DELTA_CLIP": ("cat", (3.0, 6.0, 9.0), 6.0),
    "AMP_RATIO_MIN": ("cat", (0.1, 0.25, 0.5), 0.25),
    "SNR_PRIOR_VAR": ("logfloat", (0.05, 1.0), 0.25),
}
# a different value for the inactive-parameter probe
PROBE = {"FIXED_K": 5, "POOL_SIZE": 16, "MAX_CHRONOS_COVARIATES": 12, "POINT_DECAY": 0.88, "ONSET_COOLDOWN": 2,
         "RETRIEVAL_STRESS_LOW": 0.55, "RETRIEVAL_STRESS_WIDTH": 0.2, "STRESS_GATE_LOW": 0.75,
         "STRESS_GATE_WIDTH": 0.18, "VOL_MATCH_CUTOFF": 0.55, "FUTURE_DELTA_CLIP": 3.0, "AMP_RATIO_MIN": 0.5,
         "SNR_PRIOR_VAR": 1.0}
DEFAULT = {k: v[2] for k, v in SPACE.items()}


def constants(params: dict) -> dict:
    """Search parameters -> module constants (pair widths become HIGH)."""
    c = {k: v for k, v in params.items() if not k.endswith("_WIDTH")}
    if "RETRIEVAL_STRESS_WIDTH" in params:
        c["RETRIEVAL_STRESS_HIGH"] = round(params["RETRIEVAL_STRESS_LOW"] + params["RETRIEVAL_STRESS_WIDTH"], 6)
    if "STRESS_GATE_WIDTH" in params:
        c["STRESS_GATE_HIGH"] = min(0.99, round(params["STRESS_GATE_LOW"] + params["STRESS_GATE_WIDTH"], 6))
    return c


def render(params: dict) -> str:
    """Source text with each constant's module-level assignment replaced."""
    src = (ROOT / "source_solution.py").read_text()
    for name, value in constants(params).items():
        pat = re.compile(rf"^{name} = [^\n#]*", re.M)
        assert len(pat.findall(src)) == 1, f"{name}: expected one module-level assignment"
        src = pat.sub(f"{name} = {value!r}", src, count=1)
    return src


WRAPPER = r'''
import importlib.util, json, sys, time
import numpy as np, pandas as pd
spec = importlib.util.spec_from_file_location("solution", "solution.py")
mod = importlib.util.module_from_spec(spec); sys.modules["solution"] = mod; spec.loader.exec_module(mod)
from harf_runtime import OIL_TARGETS, HORIZON

def val_finish(df, folds, preds, started=None):
    rows = []
    for (_, f), p in zip(folds.iterrows(), preds, strict=True):
        o = int(f["origin_idx"])
        for t in OIL_TARGETS:
            for h in range(1, HORIZON + 1):
                rows.append(dict(origin_date=str(pd.Timestamp(f["origin_dt"]).date()), target=t, horizon=h,
                                 pred_price=float(p[t][h - 1]), actual_price=float(df.loc[o + h, t])))
    out = pd.DataFrame(rows)
    assert np.isfinite(out.pred_price).all()
    out.to_csv("predictions.csv", index=False)
    mae = float((out.pred_price - out.actual_price).abs().mean())
    print(f"Validation MAE: {mae:.6f}")
    return mae

if __name__ == "__main__":  # the runtime spawns GPU workers, which re-import this file
    mod.finish = val_finish
    t0 = time.time(); mod.main()
    pred = pd.read_csv("predictions.csv")
    json.dump(dict(mae=float((pred.pred_price - pred.actual_price).abs().mean()), rows=len(pred),
                   seconds=time.time() - t0), open("result.json", "w"))
'''


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _log(msg: str) -> None:
    line = f"[{time.strftime('%F %T')}] {msg}"
    print(line, flush=True)
    with open(ROOT / "runs.log", "a") as f:
        f.write(line + "\n")


def val_folds(n: int | None = None) -> pd.DataFrame:
    """Fold table for the 52 validation origins (last one's h=4 target is FIRST_EVAL), same columns as the original."""
    df = pd.read_csv(DATA / "df.csv", parse_dates=["dt"]).sort_values("dt")
    d = df[df.dt >= pd.Timestamp("2011-01-01")].reset_index(drop=True).dt
    i0 = int(d.searchsorted(pd.Timestamp(FIRST_EVAL)))
    assert d[i0] == pd.Timestamp(FIRST_EVAL)
    rows = []
    for fold, o in enumerate(range(i0 - H - N_VAL + 1, i0 - H + 1), 1):
        r = dict(fold=fold, origin_idx=o, origin_dt=d[o].date(), history_start_idx=o - 15,
                 history_start_dt=d[o - 15].date(), train_end_idx_for_mi=o - H, train_end_dt_for_mi=d[o - H].date())
        for h in range(1, H + 1):
            r[f"future_{h}_idx"], r[f"future_{h}_dt"] = o + h, d[o + h].date()
        rows.append(r)
    out = pd.DataFrame(rows)
    assert str(out.origin_dt.iloc[0]) == "2021-12-13" and str(out.origin_dt.iloc[-1]) == "2022-12-05"
    return out if n is None else out.iloc[:n]


def setup() -> None:
    (ROOT / "data").mkdir(parents=True, exist_ok=True)
    if not (ROOT / "source_solution.py").exists():
        shutil.copy2(SOURCE, ROOT / "source_solution.py")
    raw = (DATA / "df.csv").read_text().splitlines(keepends=True)
    dates = pd.read_csv(DATA / "df.csv", usecols=["dt"]).dt
    keep = [raw[0]] + [line for line, dt in zip(raw[1:], dates) if pd.Timestamp(dt) <= pd.Timestamp(FIRST_EVAL)]
    (ROOT / "data" / "df_until_2023-01-02.csv").write_text("".join(keep))
    cut = pd.read_csv(ROOT / "data" / "df_until_2023-01-02.csv", parse_dates=["dt"])
    assert cut.dt.max() == pd.Timestamp(FIRST_EVAL), cut.dt.max()
    val_folds().to_csv(ROOT / "data" / "fold_val52.csv", index=False)
    val_folds(2).to_csv(ROOT / "data" / "fold_val2.csv", index=False)
    _log(f"setup: source sha {_sha(ROOT / 'source_solution.py')[:12]}, cut rows {len(cut)}, val origins 52")


def launch(group: str, name: str, params: dict, folds: str, data: str, slot: int = 0) -> dict | None:
    """Run one configuration. folds in {val52, val2, eval}; data in {cut, full}. Cached by result.json."""
    d = ROOT / group / name
    if (d / "result.json").exists():
        return json.loads((d / "result.json").read_text())
    if d.exists():
        shutil.rmtree(d)
    (d / "input").mkdir(parents=True)
    (d / "solution.py").write_text(render(params))
    (d / "params.json").write_text(json.dumps(params, indent=1))
    (d / "input" / "df.csv").symlink_to(ROOT / "data" / "df_until_2023-01-02.csv" if data == "cut"
                                        else (DATA / "df.csv").resolve())
    fold_src = (DATA / "fold_table.csv").resolve() if folds == "eval" else ROOT / "data" / f"fold_{folds}.csv"
    (d / "input" / "fold_table.csv").symlink_to(fold_src)
    cores = f"{CORE_BASE + slot * CORES_PER_SLOT}-{CORE_BASE + (slot + 1) * CORES_PER_SLOT - 1}"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               HARF_OUT_SUBMISSION=str(d / "submission.csv"))
    if folds == "eval":
        cmd = ["taskset", "-c", cores, str(PY), "solution.py"]
    else:
        (d / "wrapper.py").write_text(WRAPPER)
        cmd = ["taskset", "-c", cores, str(PY), "wrapper.py"]
    t0 = time.time()
    with open(d / "log.txt", "w") as log:
        rc = subprocess.run(cmd, cwd=d, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        _log(f"FAILED {group}/{name} rc={rc}")
        return None
    if folds == "eval":
        m = re.findall(r"Final Validation Score: ([0-9.]+)", (d / "log.txt").read_text())
        res = dict(mae=float(m[-1]), seconds=time.time() - t0, sha=_sha(d / "submission.csv"))
        (d / "result.json").write_text(json.dumps(res))
    res = json.loads((d / "result.json").read_text())
    _log(f"done {group}/{name} MAE {res['mae']:.6f} ({res['seconds']:.0f} s)")
    return res


def _same(a: Path, b: Path) -> bool:
    return a.read_bytes() == b.read_bytes()


def check() -> None:
    """1) cut vs full data identical, 2) concurrent vs single identical, 3) default reproduces SOURCE_MAE."""
    out = {}
    launch("check", "cut_v2", DEFAULT, "val2", "cut")
    launch("check", "full_v2", DEFAULT, "val2", "full")
    out["cut_eq_full"] = _same(ROOT / "check/cut_v2/predictions.csv", ROOT / "check/full_v2/predictions.csv")
    ts = [threading.Thread(target=launch, args=("check", f"par_v2_{i}", DEFAULT, "val2", "cut", i)) for i in (0, 1)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    out["parallel_eq_single"] = all(_same(ROOT / f"check/par_v2_{i}/predictions.csv",
                                          ROOT / "check/cut_v2/predictions.csv") for i in (0, 1))
    r = launch("check", "eval_default", DEFAULT, "eval", "full")
    out["eval_default_mae"] = r["mae"]
    out["eval_default_ok"] = abs(r["mae"] - SOURCE_MAE) <= 1e-4
    (ROOT / "check.json").write_text(json.dumps(out, indent=1))
    _log(f"check: {out}")
    if not (out["cut_eq_full"] and out["parallel_eq_single"] and out["eval_default_ok"]):
        raise SystemExit("pre-trial check failed")


def space() -> None:
    """Drop parameters whose change leaves all 52 validation origins' predictions byte-identical."""
    # all 52 validation origins: several constants only act at stressed or shock-onset origins
    base = ROOT / "space" / "DEFAULT" / "predictions.csv"
    launch("space", "DEFAULT", DEFAULT, "val52", "cut")
    names = list(SPACE)
    used, dropped = {}, []
    for i in range(0, len(names), SLOTS):
        batch = names[i:i + SLOTS]
        ts = [threading.Thread(target=launch, args=("space", n, {**DEFAULT, n: PROBE[n]}, "val52", "cut", s))
              for s, n in enumerate(batch)]
        [t.start() for t in ts]
        [t.join() for t in ts]
    for n in names:
        p = ROOT / "space" / n / "predictions.csv"
        assert p.exists(), n
        if _same(p, base):
            dropped.append(n)
        else:
            used[n] = SPACE[n]
    # a pair width is meaningless without its LOW, and the reverse keeps the HIGH fixed: keep both if either is used
    for lo, w in (("RETRIEVAL_STRESS_LOW", "RETRIEVAL_STRESS_WIDTH"), ("STRESS_GATE_LOW", "STRESS_GATE_WIDTH")):
        if (lo in used) != (w in used):
            used[lo], used[w] = SPACE[lo], SPACE[w]
            dropped = [x for x in dropped if x not in (lo, w)]
    spec = dict(space={k: dict(kind=v[0], spec=list(v[1]), default=v[2]) for k, v in used.items()},
                dropped_unused=dropped, default=DEFAULT)
    (ROOT / "hpo_space.json").write_text(json.dumps(spec, indent=1))
    _log(f"space: tuned {list(used)}; dropped {dropped}")


def _tname(n: int) -> str:
    return f"t_{n:04d}"


def _study():
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(study_name="hpo_evolve_best", direction="minimize", load_if_exists=True,
                               storage=JournalStorage(JournalFileBackend(str(ROOT / "optuna.journal"))),
                               sampler=optuna.samplers.TPESampler(seed=0, constant_liar=True))


def tune() -> None:
    from optuna.trial import TrialState as S

    sp = json.loads((ROOT / "hpo_space.json").read_text())
    st = _study()
    for t in st.get_trials(deepcopy=False, states=(S.RUNNING,)):  # left over from an interrupted run
        r = ROOT / "trials" / _tname(t.number) / "result.json"
        st.tell(t.number, json.loads(r.read_text())["mae"]) if r.exists() else st.tell(t.number, state=S.FAIL)
    if not st.get_trials(deepcopy=False):
        st.enqueue_trial({k: DEFAULT[k] for k in sp["space"]})
    lock, running, errors = threading.Lock(), [0], []

    def count(*states):
        return len(st.get_trials(deepcopy=False, states=states))

    def suggest(t, k, s):
        lo_hi = s["spec"]
        if s["kind"] == "int":
            return t.suggest_int(k, *lo_hi)
        if s["kind"] in ("float", "logfloat"):
            return t.suggest_float(k, *lo_hi, log=s["kind"] == "logfloat")
        return t.suggest_categorical(k, lo_hi)

    def work(slot):
        try:
            while not errors:
                with lock:
                    if count(S.COMPLETE) + running[0] >= N_TRIALS:
                        return
                    if count(S.COMPLETE, S.FAIL) + running[0] >= MAX_ATTEMPTS:
                        raise RuntimeError(f"{MAX_ATTEMPTS} attempts without {N_TRIALS} finished trials")
                    t = st.ask()
                    params = {**DEFAULT, **{k: suggest(t, k, s) for k, s in sp["space"].items()}}
                    running[0] += 1
                r = launch("trials", _tname(t.number), params, "val52", "cut", slot)
                with lock:
                    running[0] -= 1
                    st.tell(t, r["mae"]) if r else st.tell(t, state=S.FAIL)
                    if r:
                        _log(f"trial {t.number}: best {st.best_value:.4f} [{count(S.COMPLETE)}/{N_TRIALS}]")
        except Exception as e:
            errors.append(e)

    ts = [threading.Thread(target=work, args=(s,)) for s in range(SLOTS)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if errors:
        raise errors[0]
    best()


def best() -> None:
    from optuna.trial import TrialState as S

    st = _study()
    done = st.get_trials(deepcopy=False, states=(S.COMPLETE,))
    rows = [dict(trial=t.number, val_mae=t.value, **t.params) for t in st.get_trials(deepcopy=False)
            if t.state == S.COMPLETE]
    pd.DataFrame(rows).sort_values("val_mae").to_csv(ROOT / "hpo_trials.csv", index=False)
    b = st.best_trial
    out = dict(trial=b.number, val_mae=b.value, params={**DEFAULT, **b.params}, constants=constants({**DEFAULT, **b.params}),
               finished=len(done), failed=len(st.get_trials(deepcopy=False, states=(S.FAIL,))),
               default_val_mae=st.trials[0].value, default_params=DEFAULT)
    (ROOT / "hpo_best.json").write_text(json.dumps(out, indent=1))
    _log(f"best: trial {b.number} val MAE {b.value:.6f} (default {st.trials[0].value:.6f}) {out['constants']}")


def final() -> None:
    b = json.loads((ROOT / "hpo_best.json").read_text())
    ts = [threading.Thread(target=launch, args=("final", f"f_{x}", b["params"], "eval", "full", i))
          for i, x in enumerate("ab")]
    [t.start() for t in ts]
    [t.join() for t in ts]
    ra, rb = (json.loads((ROOT / f"final/f_{x}/result.json").read_text()) for x in "ab")
    _log(f"final: MAE {ra['mae']:.6f} / {rb['mae']:.6f}, sha equal {ra['sha'] == rb['sha']}")
    assert ra["sha"] == rb["sha"], "final runs differ"


def report() -> None:
    sys.path.insert(0, str(ML))
    from engine.validation.harf_validator import validate_harf_submission
    from harf_runtime import constants as C

    b = json.loads((ROOT / "hpo_best.json").read_text())
    rows = []
    for label, d, kind in (("evolve best tuned (fair)", ROOT / "final/f_a", f"tuned on pre-2023 val (val MAE {b['val_mae']:.3f})"),
                           ("evolve best original", ROOT / "check/eval_default",
                            f"constants chosen with eval-period scores (val MAE {b['default_val_mae']:.3f})")):
        code = (d / "solution.py").read_text()
        v = validate_harf_submission(submission_path=d / "submission.csv", data_dir=DATA, code=code,
                                     baseline_metrics=C.EVAL168_LEGACY_BASELINE, require_hpo_contract=False)
        m = v.get("metrics", {})
        rows.append(dict(model=label, kind=kind, feasible=v.get("feasible"), **{k: m[k] for k in sorted(m)
                    if isinstance(m[k], (int, float))}, guardrails="; ".join(v.get("guardrail_messages", []))))
    pd.DataFrame(rows).to_csv(ROOT / "summary.csv", index=False)
    _log("report:\n" + pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    {"setup": setup, "check": check, "space": space, "tune": tune, "best": best, "final": final,
     "report": report}[sys.argv[1]]()
