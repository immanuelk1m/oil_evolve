"""Stage 2 of the fair pipeline: tune the chosen solution's PARAMS over its HPO_SPACE.

    python -m hpo.auto_hpo --run-dir runs/<exp_name>                     # every step, resumable
    python -m hpo.auto_hpo --run-dir runs/<exp_name> --step tune         # one step
    python -m hpo.auto_hpo --smoke-seed harf_task/seed_harf_fair_baseline.py --trials 3 --out runs/_smoke_fair_hpo

  setup  freeze <run>/workspace/best_solution/solution.py and check its contract
  check  predictions do not depend on rows after the cut, on parallel runs or on rows after the origin, and val52
         reproduces the score the search recorded
  space  drop the parameters whose change leaves all validation predictions identical
  tune   Optuna TPE (seed 0, trial 0 = the solution's own PARAMS). Minimize nested transfer loss on val260,
         or price MAE on legacy val52 runs.
  best   report the trials and audit nested transfer. Export val52 predictions and MAE for the leaderboard.

Nothing here is specific to one solution: the contract (engine/validation/hpo_contract.py) says what to tune.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ML = Path(__file__).resolve().parents[1]
if str(ML) not in sys.path:
    sys.path.insert(0, str(ML))

from engine import baseline_val52, nested_oos  # noqa: E402
from engine.splits import build_val52_bundle, build_val260_bundle, verify_sealed_workspace  # noqa: E402
from engine.validation.hpo_contract import (  # noqa: E402
    ContractError, band_value, extract_hpo_contract, make_probe_values, render_with_params,
)
from hpo.solution_run import (  # noqa: E402
    Runner, Stopped, load_truth, mae, read_submission, sha256, truncation_check, write_json,
)
from harf_runtime import constants as C  # noqa: E402

OPTUNA = "optuna==4.5.0"
REPRO_TOLERANCE = 1e-4   # val52 MAE vs the score the search recorded (other GPU split, fp32 rounding)
EDGE = 0.01              # a tuned value within this share of its range from an end counts as a boundary hit
STEPS = ("setup", "check", "space", "tune", "best")
SMOKE_MARKER = "smoke.json"  # in a run folder made by --smoke-seed: it must never reach the real leaderboard
WINDOWS = ("pre208", "val52")
GUARDRAILS = ("RMSE_full", "MAE_volatile", "RMSE_volatile", "MAE_stable")
FULL_SUBMISSION = "submission_val260.csv"


@dataclass
class Options:
    trials: int = 100
    max_attempts: int = 200
    seed: int = 0
    slots: int = 2
    timeout: float = 1800


# --------------------------------------------------------------------------- search space <-> Optuna

def coordinates(space: dict) -> dict[str, dict]:
    """Optuna parameters: one per HPO_SPACE entry, two (LOW, WIDTH) for a band."""
    out = {}
    for k, spec in space.items():
        if spec["kind"] == "band":
            out[f"{k}__LOW"] = {"kind": "float", "low": spec["low"][0], "high": spec["low"][1]}
            out[f"{k}__WIDTH"] = {"kind": "float", "low": spec["width"][0], "high": spec["width"][1]}
        else:
            out[k] = spec
    return out


def to_coordinates(params: dict, space: dict) -> dict:
    """PARAMS values -> Optuna values."""
    out = {}
    for k, spec in space.items():
        if spec["kind"] == "band":
            lo, hi = params[k]
            out[f"{k}__LOW"] = min(max(float(lo), spec["low"][0]), spec["low"][1])
            out[f"{k}__WIDTH"] = min(max(round(hi - lo, 10), spec["width"][0]), spec["width"][1])
        else:
            out[k] = params[k]
    return out


def from_coordinates(values: dict, space: dict) -> dict:
    """Optuna values -> PARAMS values."""
    return {k: band_value(values[f"{k}__LOW"], values[f"{k}__WIDTH"], spec) if spec["kind"] == "band" else values[k]
            for k, spec in space.items()}


def suggest(trial, name: str, spec: dict):
    if spec["kind"] == "int":
        return trial.suggest_int(name, spec["low"], spec["high"])
    if spec["kind"] in ("float", "logfloat"):
        return trial.suggest_float(name, float(spec["low"]), float(spec["high"]), log=spec["kind"] == "logfloat")
    return trial.suggest_categorical(name, list(spec["choices"]))


def active_axes(space: dict, params: dict) -> dict:
    """Exclude inactive conditional axes (e.g. GRU dropout for a one-layer encoder)."""
    return {name: axis for name, axis in space.items()
            if not (cond := axis.get("condition")) or params[cond["param"]] in cond["in"]}


def sample_coordinates(trial, coords: dict) -> dict:
    values = {}
    for name, axis in coords.items():  # conditional parents are declared before their children
        cond = axis.get("condition")
        if not cond or values[cond["param"]] in cond["in"]:
            values[name] = suggest(trial, name, axis)
    return values


def trial_params(values: dict, space: dict, default: dict) -> dict:
    active = active_axes(space, values)
    fixed = {k: v for k, v in default.items() if k not in space}
    return {**fixed, **from_coordinates(values, active)}


def boundary_hits(params: dict, space: dict) -> list[dict]:
    """Tuned parameters whose value lies at an end of its range: the optimum may be outside."""
    hits = []
    space = active_axes(space, params)
    values = to_coordinates(params, space)
    for name, spec in coordinates(space).items():
        value = values[name]
        if spec["kind"] == "cat":
            numeric = all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in spec["choices"])
            if not numeric or len(spec["choices"]) < 3:
                continue
            low, high, at = min(spec["choices"]), max(spec["choices"]), 0.0
            v = value
        elif spec["kind"] == "logfloat":
            low, high, v = (math.log(x) for x in (spec["low"], spec["high"], value))
            at = EDGE * (high - low)
        else:
            low, high, v = spec["low"], spec["high"], value
            at = EDGE * (high - low) if spec["kind"] == "float" else 0.0
        for end, bound in (("low", low), ("high", high)):
            if abs(v - bound) <= at + 1e-12:
                hits.append({"param": name, "value": value, "bound": end})
    return hits


# --------------------------------------------------------------------------- the driver

class AutoHPO:
    def __init__(self, run_dir: Path | str, source_data_dir: Path | str, options: Options | None = None):
        self.run_dir = Path(run_dir).resolve()
        self.root = self.run_dir / "hpo"
        splits = self.run_dir / "splits"
        self.split = splits / ("val260" if (splits / "val260" / "fold_table.csv").is_file() else "val52")
        self.is_nested = self.split.name == "val260"
        self.full = Path(source_data_dir).resolve()
        self.opt = options or Options()
        self.runner = Runner(self.opt.slots, self.opt.timeout)
        self._truth = None
        self._grid = None
        self._default_scores = None

    # ---- small helpers

    def log(self, message: str) -> None:
        line = f"[{time.strftime('%F %T')}] [hpo] {message}"
        print(line, flush=True)
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / "runs.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def read(self, name: str) -> dict | None:
        path = self.root / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    @property
    def source(self) -> str:
        return (self.root / "source_solution.py").read_text(encoding="utf-8")

    def contract(self) -> tuple[dict, dict]:
        params, space, violations = extract_hpo_contract(self.source)
        if violations:
            raise ContractError(violations)
        return params, space

    def launch(self, group: str, name: str, params: dict, *, folds: str = "default", data: str = "cut",
               slot: int | None = None) -> Path | None:
        """Run the solution and publish its submission, keeping val52 at the leaderboard path."""
        df = (self.split if data == "cut" else self.full) / "df.csv"
        tables = {"default": "fold_table.csv", "val260": "fold_table.csv", "val2": "fold_val2.csv",
                  "val52": "fold_val52.csv" if self.is_nested else "fold_table.csv"}
        table = self.split / tables[folds]
        folder = self.root / group / name
        full = self.is_nested and folds in ("default", "val260")
        # Runner caches the complete submission under its own filename. Keep it away from the public val52 path.
        run_folder = folder / "val260_run" if full else folder
        result = self.runner.run(run_folder, render_with_params(self.source, params), df, table, slot=slot)
        if result is None:
            self.log(f"FAILED {group}/{name} (see {run_folder}/log.txt)")
            return None
        submission = folder / "submission.csv"
        if full:
            raw = run_folder / "submission.csv"
            frame = read_submission(raw)
            self._load_grid()
            self._align_predictions(frame, raw)
            val52 = frame.loc[frame["origin_date"].str[:10] >= C.VAL52_START]
            full_tmp = folder / f"{FULL_SUBMISSION}.tmp"
            val52_tmp = submission.with_suffix(".csv.tmp")
            shutil.copyfile(raw, full_tmp)
            val52.to_csv(val52_tmp, index=False)
            os.replace(full_tmp, folder / FULL_SUBMISSION)
            os.replace(val52_tmp, submission)
        return submission

    def _load_grid(self) -> None:
        if self._grid is None:
            data = pd.read_csv(self.split / "df.csv")
            folds = pd.read_csv(self.split / "fold_table.csv")
            self._ref_preds = nested_oos.build_reference_predictions(data, folds)
            self._grid = nested_oos.build_val260_grid(data, folds)

    def _align_predictions(self, frame: pd.DataFrame, path: Path) -> np.ndarray:
        pred = frame.assign(origin_date=frame["origin_date"].str[:10]).set_index(nested_oos.KEY)
        if len(pred) != len(self._grid) or not pred.index.is_unique:
            raise ValueError(f"{path}: expected {len(self._grid)} unique predictions")
        values = pred["pred_price"].reindex(self._grid.index).to_numpy(float)
        if not (np.isfinite(values) & (values > 0)).all():
            raise ValueError(f"{path}: predictions must match the validation grid and be finite positive prices")
        return values

    def _predictions(self, path: Path) -> np.ndarray:
        return self._align_predictions(read_submission(path), path)

    def _load_objective(self) -> None:
        if self._default_scores is not None:
            return
        self._load_grid()
        default = self._predictions(self.root / "space" / "DEFAULT" / FULL_SUBMISSION)
        seed_path = baseline_val52.load_submission_path(self.run_dir / "logs")
        self._seed_pred = default
        if seed_path is not None:
            try:
                self._seed_pred = self._predictions(seed_path)
            except (OSError, ValueError, KeyError) as exc:
                self.log(f"ignoring unaligned seed submission {seed_path}: {exc}")
        self._default_scores = nested_oos.evaluate_nested_transfer(
            default, self._grid, seed_pred=self._seed_pred, ref_preds=self._ref_preds)["windows"]

    def score_trial(self, submission_val260_path: Path, params: dict, space: dict) -> dict:
        self._load_objective()
        nested = nested_oos.evaluate_nested_transfer(
            self._predictions(submission_val260_path), self._grid, seed_pred=self._seed_pred, ref_preds=self._ref_preds)
        windows = nested["windows"]
        excess = 0.0
        for window in WINDOWS:
            for key in GUARDRAILS:
                value, base = windows[window][key], self._default_scores[window][key]
                if value is not None and base is not None:
                    excess += nested_oos.relative_excess(value, base, 1.03 * base)
        guard_penalty = 0.50 * excess
        hits = len(boundary_hits(params, space))
        return {
            "objective": nested["transfer_score"] + guard_penalty + 0.005 * hits,
            "val52_mae": nested["leader_val52_scores"]["MAE_full"], "pre208_mae": windows["pre208"]["MAE_full"],
            "val260_mae": windows["all"]["MAE_full"],
            **{k: nested[k] for k in ("transfer_score", "oos_l6", "oos_mean_rank", "rank_degradation",
                                      "window_rank_gap")},
            "guard_penalty": guard_penalty, "boundary_hits_count": hits, "nested": nested,
        }

    def score(self, submission: Path) -> float:
        if self._truth is None:
            table = "fold_val52.csv" if self.is_nested else "fold_table.csv"
            self._truth = load_truth(self.split / "df.csv", self.split / table)
        return mae(submission, self._truth)

    # ---- steps

    def setup(self) -> None:
        verify_sealed_workspace(self.split)
        champion = self.run_dir / "workspace" / "best_solution" / "solution.py"
        if not champion.is_file():
            raise RuntimeError(f"{champion}: the search left no feasible solution to tune")
        self.root.mkdir(parents=True, exist_ok=True)
        frozen = self.root / "source_solution.py"
        if frozen.is_file() and sha256(frozen) != sha256(champion):
            raise RuntimeError(f"{self.root} holds the HPO of another solution than {champion}; a champion that "
                               "changed after its HPO started needs a new run")
        if not frozen.is_file():
            shutil.copyfile(champion, frozen)
        params, space = self.contract()
        rendered = render_with_params(self.source, params)
        if ast.dump(ast.parse(rendered)) != ast.dump(ast.parse(self.source)):
            raise RuntimeError("rewriting PARAMS with its own values changes the solution")
        write_json(self.root / "champion.json", {
            **self._champion_meta(), "source_sha256": sha256(frozen), "params": params, "hpo_space": space})
        self.log(f"setup: source {sha256(frozen)[:12]}, {len(space)} tunable parameters")

    def _champion_meta(self) -> dict:
        """The champion's node id, step and val52 MAE as the search recorded them."""
        id_file = self.run_dir / "workspace" / "best_solution" / "node_id.txt"
        node_id = id_file.read_text().strip() if id_file.is_file() else None
        journal = self.run_dir / "logs" / "journal.json"
        meta = {"node_id": node_id, "step": None, "val52_mae": None, "search_nodes": None}
        if journal.is_file():
            nodes = json.loads(journal.read_text(encoding="utf-8"))["nodes"]
            meta["search_nodes"] = len(nodes) - 1
            for n in nodes:
                if str(n["id"]) == node_id:
                    meta |= {"step": n.get("step"), "val52_mae": n.get("raw_mae")}
        return meta

    def check(self) -> None:
        params, _ = self.contract()
        champion = self.read("champion.json")
        out: dict = {"source_sha256": champion["source_sha256"]}

        cut = self.launch("check", "cut_val2", params, folds="val2", slot=0)
        full = self.launch("check", "full_val2", params, folds="val2", data="full", slot=0)
        out["cut_eq_full"] = bool(cut and full) and cut.read_bytes() == full.read_bytes()

        with ThreadPoolExecutor(2) as pool:
            par = list(pool.map(lambda i: self.launch("check", f"parallel_val2_{i}", params, folds="val2",
                                                      slot=i % self.runner.slots), (0, 1)))
        out["parallel_eq_single"] = bool(cut) and all(p and p.read_bytes() == cut.read_bytes() for p in par)

        default = self.launch("space", "DEFAULT", params, slot=0)
        out["val52_mae"] = self.score(default) if default else None
        out["val52_recorded"] = recorded = champion["val52_mae"]
        out["val52_repro"] = default is not None and (
            recorded is None or abs(out["val52_mae"] - recorded) <= REPRO_TOLERANCE)

        origins = pd.read_csv(self.split / "fold_table.csv")["origin_dt"].astype(str).str[:10]
        truncated = {"ok": False}
        if default:
            reference = default
            dates = [origins.iloc[0], origins.iloc[-1]]
            if self.is_nested:
                reference = default.with_name(FULL_SUBMISSION)
                self._default_scores = None
                metrics = self.score_trial(reference, params, {})
                out.update({k: metrics[k] for k in ("val260_mae", "transfer_score")})
                dates.insert(1, C.VAL52_START)
            truncated = truncation_check(self.runner, self.root / "check" / "truncation", self.source,
                                         self.split / "df.csv", self.split / "fold_table.csv", reference, dates)
        out["causal_truncation"], out["truncation"] = truncated["ok"], truncated
        write_json(self.root / "check.json", out)
        self.log(f"check: {out}")
        failed = [k for k in ("cut_eq_full", "parallel_eq_single", "val52_repro", "causal_truncation") if not out[k]]
        if failed:
            raise RuntimeError(f"HPO pre-checks failed: {', '.join(failed)} (see {self.root}/check.json)")

    def space(self) -> None:
        params, space = self.contract()
        base = self.launch("space", "DEFAULT", params, slot=0)
        if base is None:
            raise RuntimeError(f"the solution failed on {self.split.name} with its own PARAMS")
        if self.is_nested:
            base = base.with_name(FULL_SUBMISSION)
            self._default_scores = None
        probes = make_probe_values(params, space)

        alternatives = {
            name: [probes[name], *(v for v in axis["choices"] if v != params[name] and v != probes[name])]
            if axis["kind"] == "cat" else [probes[name]] for name, axis in space.items()
        }

        def probe(job):
            slot, name = job
            for i, value in enumerate(alternatives[name]):
                folder = name if i == 0 else f"{name}__category_{i}"
                submission = self.launch("space", folder, {name: value}, slot=slot)
                if submission is None:
                    return name, None
                if self.is_nested:
                    submission = submission.with_name(FULL_SUBMISSION)
                if submission.read_bytes() != base.read_bytes():
                    return name, False
            return name, True

        names, found = list(space), {}
        for i in range(0, len(names), self.runner.slots):
            batch = list(enumerate(names[i:i + self.runner.slots]))
            with ThreadPoolExecutor(len(batch)) as pool:
                found.update(pool.map(probe, batch))
        # a probe that fails did change something: the parameter stays in the search
        dropped = [n for n in names if found[n] is True]
        write_json(self.root / "hpo_space.json", {
            "space": {n: space[n] for n in names if n not in dropped}, "dropped_unused": dropped,
            "probes": probes, "probe_failed": [n for n in names if found[n] is None], "default": params,
            "source_sha256": sha256(self.root / "source_solution.py")})
        self.log(f"space: tune {[n for n in names if n not in dropped]}; dropped {dropped}")

    def _startup_trials(self) -> int:
        return min(20, max(10, self.opt.trials // 4)) if self.opt.trials >= 4 else self.opt.trials

    def _study(self):
        import optuna
        from optuna.storages import JournalStorage
        from optuna.storages.journal import JournalFileBackend

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        startup = self._startup_trials()
        study = optuna.create_study(
            study_name="auto_hpo", direction="minimize", load_if_exists=True,
            storage=JournalStorage(JournalFileBackend(str(self.root / "optuna.journal"))),
            sampler=optuna.samplers.TPESampler(seed=self.opt.seed, constant_liar=True, n_startup_trials=startup))
        if "prespecified_startup_trials" not in study.user_attrs:
            # Earlier journals used Optuna's default of 10 prior-sampled trials.
            limit = min(10, startup) if study.get_trials(deepcopy=False) else startup
            study.set_user_attr("prespecified_startup_trials", limit)
        return study

    def _completed_default(self, done, default: dict) -> int | None:
        expected = json.loads(json.dumps(default))
        for trial in done:
            folder = f"trials/t_{trial.number:04d}"
            actual = self.read(f"{folder}/params.json")
            if actual == expected:
                return trial.number
        return None

    def _record_trial(self, folder: Path, submission: Path | None, params: dict, space: dict) -> float | None:
        value = self.score(submission) if submission and not self.is_nested else None
        if submission and self.is_nested:
            metrics = self.score_trial(folder / FULL_SUBMISSION, params, space)
            write_json(folder / "metrics.json", metrics)
            value = metrics["objective"]
        write_json(folder / "params.json", params)
        return value

    def tune(self) -> None:
        spec = self.read("hpo_space.json")
        space, default = spec["space"], self.contract()[0]
        if not space:
            self.log(f"tune: every parameter is inactive on {self.split.name}; the defaults stay")
            return
        if importlib.util.find_spec("optuna") is None:
            self._delegate("tune")
            return
        from optuna.trial import TrialState as S

        if self.is_nested:
            self._load_objective()
        study = self._study()
        coords = coordinates(space)
        default_coords = to_coordinates(default, active_axes(space, default))

        def folder(number: int) -> Path:
            return self.root / "trials" / f"t_{number:04d}"

        def count(*states) -> int:
            return len(study.get_trials(deepcopy=False, states=states))

        for t in study.get_trials(deepcopy=False, states=(S.RUNNING,)):  # left over from an interrupted run
            trial_dir = folder(t.number)
            is_default = t.number == 0 or t.system_attrs.get("fixed_params") == default_coords
            value = None
            if self.is_nested:
                # The default is the baseline for selection and must survive interruption. Other trials can
                # resume from Runner's cache if their full predictions were already written.
                if is_default or (trial_dir / "val260_run" / "result.json").is_file():
                    params = default if is_default else trial_params(t.params, space, default)
                    submission = self.launch("trials", trial_dir.name, params, slot=0)
                    value = self._record_trial(trial_dir, submission, params, space)
            elif is_default or (trial_dir / "result.json").is_file():
                params = default if is_default else trial_params(t.params, space, default)
                submission = (self.launch("trials", trial_dir.name, params, slot=0) if is_default
                              else trial_dir / "submission.csv")
                value = self._record_trial(trial_dir, submission, params, space)
            study.tell(t.number, value) if value is not None else study.tell(t.number, state=S.FAIL)

        default_number = self._completed_default(study.get_trials(deepcopy=False, states=(S.COMPLETE,)), default)
        if default_number is None:
            if count(S.COMPLETE, S.FAIL) >= self.opt.max_attempts:
                raise RuntimeError("HPO ran out of attempts before completing the default trial")
            if not any(t.system_attrs.get("fixed_params") == default_coords
                       for t in study.get_trials(deepcopy=False, states=(S.WAITING,))):
                study.enqueue_trial(default_coords)
            trial = study.ask()
            sample_coordinates(trial, coords)
            value = None
            try:
                submission = self.launch("trials", folder(trial.number).name, default, slot=0)
                value = self._record_trial(folder(trial.number), submission, default, space)
            finally:
                if not self.runner.stopped:
                    study.tell(trial, value) if value is not None else study.tell(trial, state=S.FAIL)
            if value is None:
                raise RuntimeError(f"HPO default trial {trial.number} failed")
            default_number = trial.number
        self.score(folder(default_number) / "submission.csv")
        if self.is_nested:
            self._predictions(folder(default_number) / FULL_SUBMISSION)
            metrics = self.read(f"trials/{folder(default_number).name}/metrics.json")
            if not isinstance(metrics, dict) or not {"objective", "val52_mae", "nested"} <= set(metrics):
                raise RuntimeError(f"HPO default trial {default_number} is missing its nested metrics")
        lock, running, errors = threading.Lock(), [0], []

        def work(slot: int) -> None:
            try:
                while not errors:
                    with lock:
                        if count(S.COMPLETE) + running[0] >= self.opt.trials:
                            if not running[0]:
                                return
                            wait = True  # a running trial may still fail and leave one to do
                        else:
                            if count(S.COMPLETE, S.FAIL) + running[0] >= self.opt.max_attempts:
                                raise RuntimeError(f"{self.opt.max_attempts} attempts without {self.opt.trials} "
                                                   "complete trials")
                            wait = False
                            trial = study.ask()
                            values = sample_coordinates(trial, coords)
                            running[0] += 1
                    if wait:
                        time.sleep(0.2)
                        continue
                    params = trial_params(values, space, default)
                    value = None
                    try:
                        submission = self.launch("trials", folder(trial.number).name, params, slot=slot)
                        value = self._record_trial(folder(trial.number), submission, params, space)
                    finally:
                        with lock:
                            running[0] -= 1
                            if not self.runner.stopped:
                                study.tell(trial, value) if value is not None else study.tell(trial, state=S.FAIL)
                    if value is not None:
                        label = "objective" if self.is_nested else "MAE"
                        self.log(f"trial {trial.number}: {label} {value:.6f}, best {study.best_value:.6f} "
                                 f"[{count(S.COMPLETE)}/{self.opt.trials}]")
            except Stopped:
                pass
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=work, args=(slot,), daemon=True) for slot in range(self.opt.slots)]
        try:
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        except BaseException:
            self.runner.stop()
            raise
        if errors:
            raise errors[0]

    def _delegate(self, step: str) -> None:
        """Run one step in a throwaway environment that has optuna (the solutions still run in the venv)."""
        self.log(f"{step}: optuna is not installed here, using uv run --with {OPTUNA}")
        packages = [OPTUNA, "pandas", "numpy"]
        if self.is_nested and step == "best":
            # The shared bootstrap lives in the evolution gate.
            packages += ["humanize", "dataclasses-json", "coolname", "shutup", "omegaconf", "black"]
        cmd = ["uv", "run", "--no-project", *(arg for package in packages for arg in ("--with", package)),
               "python", "-m",
               "hpo.auto_hpo", "--run-dir", str(self.run_dir), "--step", step, "--source-data-dir", str(self.full),
               "--trials", str(self.opt.trials), "--max-attempts", str(self.opt.max_attempts),
               "--seed", str(self.opt.seed), "--slots", str(self.opt.slots), "--timeout", str(self.opt.timeout)]
        subprocess.run(cmd, cwd=ML, check=True)

    def _nested_best(self, space: dict, default: dict) -> dict:
        self._load_objective()
        failed = 0
        if space:
            from optuna.trial import TrialState as S

            study = self._study()
            completed = study.get_trials(deepcopy=False, states=(S.COMPLETE,))
            done = [t.number for t in completed]
            if len(done) < self.opt.trials:
                raise RuntimeError(f"{len(done)} complete trials, {self.opt.trials} needed: run the tune step")
            failed = len(study.get_trials(deepcopy=False, states=(S.FAIL,)))
            default_trial = self._completed_default(completed, default)
            if default_trial is None:
                raise RuntimeError("Nested HPO requires a completed default trial. Run the tune step.")
            startup = min(self._startup_trials(), study.user_attrs["prespecified_startup_trials"])
        else:
            default_dir = self.root / "space" / "DEFAULT"
            trial_dir = self.root / "trials" / "t_0000"
            trial_dir.mkdir(parents=True, exist_ok=True)
            for name in (FULL_SUBMISSION, "submission.csv"):
                tmp = trial_dir / f"{name}.tmp"
                shutil.copyfile(default_dir / name, tmp)
                os.replace(tmp, trial_dir / name)
            self._record_trial(trial_dir, trial_dir / "submission.csv", default, space)
            done, default_trial, startup = [0], 0, 1

        trials, predictions, params = {}, {}, {}
        for number in done:
            folder = self.root / "trials" / f"t_{number:04d}"
            trials[number] = self.read(f"trials/{folder.name}/metrics.json")
            params[number] = self.read(f"trials/{folder.name}/params.json")
            predictions[number] = self._predictions(folder / FULL_SUBMISSION)
        audit_args = {"seed_pred": self._seed_pred, "ref_preds": self._ref_preds, "default_trial": default_trial}
        startup_predictions = {n: p for n, p in predictions.items() if n < startup or n == default_trial}
        audit = {
            "pool": "prespecified_oos_blind_startup",
            "startup_trial_limit": startup,
            "trial_numbers": sorted(startup_predictions),
            "default_trial": default_trial,
            **nested_oos.simulate_nested_hpo_transfer(startup_predictions, self._grid, **audit_args),
            "retrospective_all_trials": {
                "pool": "retrospective_all_trials", "trial_numbers": sorted(done),
                **nested_oos.simulate_nested_hpo_transfer(predictions, self._grid, **audit_args),
            },
        }
        write_json(self.root / "nested_transfer.json", audit)

        columns = ("objective", "pre208_mae", "transfer_score", "oos_l6", "oos_mean_rank", "rank_degradation",
                   "window_rank_gap", "guard_penalty")
        rows = [{"trial": number, "objective": m["objective"], "val_mae": m["val52_mae"],
                 **{key: m[key] for key in columns[1:]}, **params[number]} for number, m in trials.items()]
        pd.DataFrame(rows).sort_values(["objective", "trial"]).to_csv(self.root / "hpo_trials.csv", index=False)

        top = min((n for n, m in trials.items() if m["guard_penalty"] <= 1e-12),
                  key=lambda n: (trials[n]["objective"], n != default_trial, n))
        chosen, selection = default_trial, {}
        if top != default_trial:
            from engine.ablation_gate import prob_negative

            diff = (nested_oos.per_origin_composite_loss(predictions[top], self._grid, self._seed_pred)
                    - nested_oos.per_origin_composite_loss(predictions[default_trial], self._grid, self._seed_pred))
            dates = self._grid.index.get_level_values("origin_date")
            oos = self._grid["block"].isin([b for _, _, b in nested_oos.FOLDS])
            probabilities = {"p_oos": prob_negative(diff.loc[dates[oos].unique()].to_numpy())}
            for window in WINDOWS:
                origin_dates = dates[self._grid["window"] == window].unique()
                probabilities[f"p_{window}"] = prob_negative(diff.loc[origin_dates].to_numpy())
            thresholds = {"p_oos": 0.60, "p_pre208": 0.45, "p_val52": 0.45}
            reasons = [f"{key} {probabilities[key]:.3f} < {limit:.2f}" for key, limit in thresholds.items()
                       if probabilities[key] < limit]
            if trials[top]["objective"] >= trials[default_trial]["objective"] - 1e-6:
                reasons.append("objective gain over default must exceed 1e-6")
            if not reasons:
                chosen = top
            selection = {"selection_candidate_trial": top, "retrospective_window_bootstrap": probabilities,
                         "selection_fallback_reason": ", ".join(reasons) if reasons else None}

        best, first = trials[chosen], trials[default_trial]
        return {
            "trial": chosen, "default_trial": default_trial, "params": params[chosen],
            "finished": len(done) if space else 0, "failed": failed,
            "val_mae": self.score(self.root / "trials" / f"t_{chosen:04d}" / "submission.csv"),
            "default_val_mae": self.score(self.root / "trials" / f"t_{default_trial:04d}" / "submission.csv"),
            "boundary_hits": boundary_hits(params[chosen], space),
            "objective": "val260 nested transfer score with per-window guardrail and boundary-hit penalties",
            "hpo_objective": best["objective"], "default_hpo_objective": first["objective"],
            "pre208_mae": best["pre208_mae"], "default_pre208_mae": first["pre208_mae"],
            "val260_mae": best["val260_mae"], "transfer_score": best["transfer_score"],
            "val52_metrics": best["nested"]["leader_val52_scores"],
            "pre208_metrics": best["nested"]["windows"]["pre208"],
            "nested_transfer_summary": audit,
            "selection_fallback_to_default": top != default_trial and chosen == default_trial, **selection,
        }

    def best(self) -> None:
        spec, champion = self.read("hpo_space.json"), self.read("champion.json")
        space, default = spec["space"], self.contract()[0]
        common = {"default_params": default, "tuned": list(space), "dropped_unused": spec["dropped_unused"],
                  "source_sha256": champion["source_sha256"], "sampler": f"Optuna TPE, seed {self.opt.seed}",
                  "objective": "val52 price MAE (52 origins, 832 rows, data up to 2023-01-02)"}
        if self.is_nested:
            if space and importlib.util.find_spec("optuna") is None:
                self._delegate("best")
                return
            out = {**common, **self._nested_best(space, default)}
        elif not space:
            trial_dir = self.root / "trials" / "t_0000"
            trial_dir.mkdir(parents=True, exist_ok=True)
            submission = trial_dir / "submission.csv"
            shutil.copyfile(self.root / "space" / "DEFAULT" / "submission.csv", submission)
            value = self.score(submission)
            out = {"trial": 0, "default_trial": 0, "val_mae": value, "params": default, "default_val_mae": value, "finished": 0,
                   "failed": 0, "boundary_hits": [], **common}
        elif importlib.util.find_spec("optuna") is None:
            self._delegate("best")
            return
        else:
            from optuna.trial import TrialState as S

            study = self._study()
            done = study.get_trials(deepcopy=False, states=(S.COMPLETE,))
            if len(done) < self.opt.trials:
                raise RuntimeError(f"{len(done)} complete trials, {self.opt.trials} needed: run the tune step")
            rows = [{"trial": t.number, "val_mae": t.value, **t.params} for t in done]
            pd.DataFrame(rows).sort_values(["val_mae", "trial"]).to_csv(self.root / "hpo_trials.csv", index=False)
            top = min(done, key=lambda t: (t.value, t.number))
            default_trial = self._completed_default(done, default)
            first = next((t.value for t in done if t.number == default_trial), None)
            params = (default if top.number == default_trial else {**default, **from_coordinates(top.params, space)})
            out = {"trial": top.number, "default_trial": default_trial,
                   "val_mae": top.value, "params": params, "default_val_mae": first,
                   "finished": len(done), "failed": len(study.get_trials(deepcopy=False, states=(S.FAIL,))),
                   "boundary_hits": boundary_hits(params, space), **common}
        write_json(self.root / "hpo_best.json", out)
        self.log(f"best: trial {out['trial']} val52 MAE {out['val_mae']:.6f} (default {out['default_val_mae']}) "
                 f"{out['params']}")
        if out["boundary_hits"]:
            self.log(f"WARNING: at a bound of the search space: {out['boundary_hits']}")

    def run(self, step: str = "all") -> None:
        for name in STEPS if step == "all" else (step,):
            getattr(self, name)()


def run_all(run_root: Path | str, cfg) -> None:
    """The pipeline's Stage 2, with the pipeline's configuration."""
    p = cfg.pipeline
    AutoHPO(run_root, cfg.source_data_dir, Options(
        trials=int(p.hpo_trials), max_attempts=int(p.hpo_max_attempts), seed=int(p.hpo_seed),
        slots=int(p.hpo_slots), timeout=float(cfg.exec.timeout))).run()


def make_smoke_run(seed: Path, out: Path, source_data_dir: Path, *, nested: bool = False) -> Path:
    """A run folder whose "champion" is `seed`, so that the later stages can be tried without a search."""
    if out.exists() and not (out / SMOKE_MARKER).is_file() and any(out.iterdir()):
        raise RuntimeError(f"{out} is not a smoke run")
    best = out / "workspace" / "best_solution"
    best.mkdir(parents=True, exist_ok=True)
    write_json(out / SMOKE_MARKER, {"seed": str(seed)})
    shutil.copyfile(seed, best / "solution.py")
    (best / "node_id.txt").write_text(seed.stem)
    if nested:
        build_val260_bundle(source_data_dir, out / "splits" / "val260")
    else:
        build_val52_bundle(source_data_dir, out / "splits" / "val52")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--step", choices=("all", *STEPS), default="all")
    ap.add_argument("--source-data-dir", type=Path, default=ML / "harf_task" / "data14")
    ap.add_argument("--smoke-seed", type=Path, help="tune this solution without a search")
    ap.add_argument("--out", type=Path, help="the smoke run's folder")
    ap.add_argument("--nested", action="store_true", help="use val260 in a smoke run")
    for name, field in Options.__dataclass_fields__.items():
        ap.add_argument(f"--{name.replace('_', '-')}", type=type(field.default), default=field.default)
    args = ap.parse_args(argv)
    if bool(args.smoke_seed) == bool(args.run_dir) or bool(args.smoke_seed) != bool(args.out):
        ap.error("give either --run-dir, or --smoke-seed with --out")
    if args.nested and not args.smoke_seed:
        ap.error("--nested is for smoke runs")
    run_dir = args.run_dir or make_smoke_run(args.smoke_seed, args.out, args.source_data_dir, nested=args.nested)
    options = Options(**{name: getattr(args, name) for name in Options.__dataclass_fields__})
    AutoHPO(run_dir, args.source_data_dir, options).run(args.step)


if __name__ == "__main__":
    main()
