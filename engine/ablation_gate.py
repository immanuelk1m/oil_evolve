"""Evaluate adoption and provisional candidates on the run's sealed validation inputs."""

from __future__ import annotations

import ast
import json
import logging
import math
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from engine import baseline_val52, nested_oos, solution_manager
from engine.executor import submission_file
from engine.node_selection import comparison_score
from engine.validation.harf_validator import (
    _compute_volatile_pairs, _load_seed_predictions, compute_harf_complexity_stats, first_origin,
)
from engine.validation.hpo_contract import band_value, extract_hpo_contract, make_probe_values, render_with_params
from harf_runtime import constants as C
from hpo.solution_run import Runner, sha256, write_json
from utils.metric import MetricValue

logger = logging.getLogger("MLEvolve")

KEY = ["origin_date", "target", "horizon"]
LIMITED = {"full_rmse": "Full RMSE", "calm_mae": "Calm MAE", "vol_mae": "Volatile MAE", "vol_rmse": "Volatile RMSE"}
PERIODS = ("val52",)
NESTED_WINDOWS = ("pre208", "val52")
BLOCK, DRAWS = 4, 4000  # 4-week targets of neighbouring weekly origins overlap, so origins are drawn in blocks of 4
VERDICT_NOTE = "[ABLATION GATE"  # start of every verdict the gate appends to a node's analysis


# --------------------------------------------------------------------------- scoring (pure functions)

def period_grid(df: pd.DataFrame, origin_dates: list[str], thresholds: dict[str, float]) -> pd.DataFrame:
    """(origin_date, target, horizon) -> actual price and the volatile flag, in origin order."""
    df = df.sort_values("dt").reset_index(drop=True)
    row = {d: i for i, d in enumerate(pd.to_datetime(df["dt"]).dt.strftime("%Y-%m-%d"))}
    out = []
    for date in origin_dates:
        i = row[date]
        for t in C.OIL_TARGETS:
            p = df[t].to_numpy(float)
            volatile = abs(math.log(p[i + C.HORIZON]) - math.log(p[i])) > thresholds[t]
            out += [(date, t, h, p[i + h], volatile) for h in range(1, C.HORIZON + 1)]
    return pd.DataFrame(out, columns=[*KEY, "actual", "volatile"]).set_index(KEY)


def read_predictions(path: Path, grid: pd.DataFrame) -> np.ndarray:
    p = pd.read_csv(path, dtype={"origin_date": str}).set_index(KEY)
    if len(p) != len(grid) or not p.index.is_unique:
        raise ValueError(f"{path}: {len(p)} rows, expected {len(grid)} unique ones")
    pred = p["pred_price"].reindex(grid.index).to_numpy(float)
    if not (np.isfinite(pred) & (pred > 0)).all():
        raise ValueError(f"{path}: missing or invalid predictions")
    return pred


def period_scores(pred: np.ndarray, grid: pd.DataFrame) -> dict[str, float]:
    err, vol = pred - grid["actual"].to_numpy(), grid["volatile"].to_numpy(bool)
    rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))  # noqa: E731
    mae = lambda e: float(np.abs(e).mean())  # noqa: E731
    return {"full_mae": mae(err), "full_rmse": rmse(err), "calm_mae": mae(err[~vol]),
            "vol_mae": mae(err[vol]), "vol_rmse": rmse(err[vol])}


def period_scores_from_6(scores: dict[str, float | None]) -> dict[str, float]:
    """Expose the nested scores under the same names as the legacy gate."""
    keys = {"full_mae": "MAE_full", "full_rmse": "RMSE_full", "calm_mae": "MAE_stable",
            "vol_mae": "MAE_volatile", "vol_rmse": "RMSE_volatile"}
    return {name: scores[key] if scores[key] is not None else math.nan for name, key in keys.items()}


def origin_diff(cand: np.ndarray, champ: np.ndarray, grid: pd.DataFrame) -> np.ndarray:
    """Per-origin mean of |cand error| - |champ error|, in time order (negative = cand better)."""
    actual = grid["actual"].to_numpy()
    diff = pd.Series(np.abs(cand - actual) - np.abs(champ - actual), index=grid.index)
    return diff.groupby(level="origin_date").mean().sort_index().to_numpy()  # ISO dates sort by time


def prob_negative(diff: np.ndarray, seed: int = 0) -> float:
    """P(mean of the per-origin differences < 0): moving-block bootstrap."""
    n = len(diff)
    starts = np.random.default_rng(seed).integers(0, n - BLOCK + 1, (DRAWS, math.ceil(n / BLOCK)))
    idx = (starts[:, :, None] + np.arange(BLOCK)).reshape(DRAWS, -1)[:, :n]
    return float((diff[idx].mean(axis=1) < 0).mean())


def prob_better(cand: np.ndarray, champ: np.ndarray, grid: pd.DataFrame, seed: int = 0) -> float:
    """P(cand has a lower Full MAE than champ): moving-block bootstrap of the paired per-origin difference."""
    return prob_negative(origin_diff(cand, champ, grid), seed)


def code_size(code: str) -> tuple[int, int, int]:
    """(AST statements, branches, constants) of a solution. Constants: module-level names assigned + PARAMS entries."""
    stats = compute_harf_complexity_stats(code)
    names, entries = set(), 0
    for stmt in ast.parse(code).body:
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            found = {n.id for tgt in targets for n in ast.walk(tgt) if isinstance(n, ast.Name)}
            names |= found
            if found == {"PARAMS"} and isinstance(stmt.value, ast.Dict):
                entries = len(stmt.value.keys)
    return stats["ast_statements"], stats["num_branches"], len(names) + entries


def only_removes(cand: tuple[int, int, int], champ: tuple[int, int, int]) -> bool:
    return cand[0] < champ[0] and cand[1] <= champ[1] and cand[2] <= champ[2]


def param_count(code: str) -> int:
    """Count the tunable axes declared in HPO_SPACE."""
    return len(extract_hpo_contract(code)[1])


@dataclass
class Measured:
    """The predictions, scores and complexity of one solution."""
    pred: dict[str, np.ndarray]
    scores: dict[str, dict[str, float]]
    size: tuple[int, int, int]
    nested: dict[str, Any] | None = None
    params: int = 0


@dataclass
class Verdict:
    adopt: bool
    why: list[str]                 # reasons it was not adopted
    detail: str                    # the effect on val52, in one line
    provisional: bool = False      # not adopted, but better: a base to build on
    prob: float = 0.0              # P(better than the champion)


def decide(cand: Measured, champ: Measured, reference: Measured, grids: dict[str, pd.DataFrame],
           min_prob: float, tolerance: float, provisional_prob: float | None = None,
           base: Measured | None = None) -> Verdict:
    """`provisional_prob` None: adopt or not. `base`: the provisional node the candidate builds on, if any."""
    if cand.nested is not None and "val260" in grids:
        from config import AblationGateConfig

        gcfg = AblationGateConfig(min_prob=min_prob, tolerance=tolerance, provisional_prob=provisional_prob)
        return decide_nested(cand, champ, reference, grids["val260"], reference.pred["val260"], gcfg, base=base)
    (period,) = PERIODS
    new, old, ref = cand.scores[period], champ.scores[period], reference.scores[period]
    prob = prob_negative(origin_diff(cand.pred[period], champ.pred[period], grids[period]))
    detail = f"{period} Full MAE {old['full_mae']:.6f} -> {new['full_mae']:.6f} (P better {prob:.0%})"
    over = [f"{period} {name} {new[k]:.4f} > {tolerance:g} x reference {ref[k]:.4f}"
            for k, name in LIMITED.items() if new[k] > tolerance * ref[k] + 1e-12]
    unclear = [] if prob >= min_prob else [f"{period} P(better) {prob:.0%} < {min_prob:.0%}"]
    if unclear and only_removes(cand.size, champ.size):
        worse = new["full_mae"] > old["full_mae"] + 1e-12
        unclear = [f"{period} Full MAE got worse"] if worse else []
    adopt = not (over or unclear)
    provisional = False
    if not adopt and provisional_prob is not None and not over:
        better = new["full_mae"] < old["full_mae"] and prob >= provisional_prob
        step_up = base is None or new["full_mae"] <= base.scores[period]["full_mae"] + 1e-12
        provisional = better and step_up
    return Verdict(adopt, unclear + over, detail, provisional, prob)


def _probe_degraded(cand_l6: float, champ_l6: float, cand_rank_deg: float, champ_rank_deg: float, gcfg) -> bool:
    return (cand_l6 > champ_l6 + 0.005
            or cand_rank_deg > max(gcfg.max_rank_degradation, champ_rank_deg + 0.25))


def decide_nested(cand: Measured, champ: Measured, reference: Measured, grid: pd.DataFrame,
                  seed_pred: np.ndarray, gcfg, *, base: Measured | None = None,
                  hpo_probe_result: dict | None = None) -> Verdict:
    """Test paired gains across validation windows and held-out folds before adoption."""
    new, old = cand.nested, champ.nested
    if new is None or old is None:
        raise ValueError("Nested measurements are required for the candidate and champion.")
    cand_pred, champ_pred = cand.pred["val260"], champ.pred["val260"]
    diff = (nested_oos.per_origin_composite_loss(cand_pred, grid, seed_pred)
            - nested_oos.per_origin_composite_loss(champ_pred, grid, seed_pred))
    dates = grid.index.get_level_values("origin_date")
    p_pre208, p_val52 = (
        prob_negative(diff.loc[dates[grid["window"] == window].unique().sort_values()].to_numpy())
        for window in NESTED_WINDOWS
    )
    oos_blocks = [block for _, _, block in nested_oos.FOLDS]
    p_oos = prob_negative(diff.loc[dates[grid["block"].isin(oos_blocks)].unique().sort_values()].to_numpy())
    new_t, old_t = new["transfer_score"], old["transfer_score"]
    detail = (
        f"val52 Full MAE {champ.scores['val52']['full_mae']:.6f} -> {cand.scores['val52']['full_mae']:.6f} "
        f"(P better {p_val52:.0%}) | pre208 {champ.scores['pre208']['full_mae']:.4f}"
        f"->{cand.scores['pre208']['full_mae']:.4f} (P {p_pre208:.0%}) | transfer {old_t:.4f}->{new_t:.4f} "
        f"(OOS P {p_oos:.0%}, OOS rank {new['oos_mean_rank']:.2f}, rank_drop {new['rank_degradation']:.2f})"
    )

    hard = []
    for window in NESTED_WINDOWS:
        for key, name in LIMITED.items():
            value, ref = cand.scores[window][key], reference.scores[window][key]
            if not (math.isfinite(value) and math.isfinite(ref)):
                hard.append(f"{window} {name} is unavailable")
            elif value > gcfg.tolerance * ref:
                hard.append(f"{window} {name} {value:.4f} > {gcfg.tolerance:g} x seed {ref:.4f}")
    for key, label, limit, allowance in (
        ("rank_degradation", "IS->OOS rank degradation", gcfg.max_rank_degradation, 0.15),
        ("window_rank_gap", "pre208 vs val52 rank gap", gcfg.max_window_rank_gap, 0.50),
    ):
        maximum = max(limit, old[key] + allowance)
        if new[key] > maximum:
            hard.append(f"{label} {new[key]:.2f} > {maximum:.2f}")

    unclear = []
    if only_removes(cand.size, champ.size) and cand.params <= champ.params:
        if new_t > old_t + 1e-12:
            hard.append("code removal worsened the transfer score")
        for window in NESTED_WINDOWS:
            for metric in nested_oos.MEASURES:
                value, prior = new["windows"][window][metric], old["windows"][window][metric]
                if value is None or prior is None:
                    hard.append(f"code removal cannot verify {window} {metric}")
                elif value > gcfg.remove_tolerance * prior + 1e-12:
                    hard.append(f"code removal regressed {window} {metric}: "
                                f"{value:.6f} > {gcfg.remove_tolerance:g} x champion {prior:.6f}")
    else:
        min_prob = min(0.92, gcfg.min_prob + gcfg.complexity_prob_per_param * max(0, cand.params - champ.params)
                       + gcfg.complexity_prob_per_branch * max(0, cand.size[1] - champ.size[1]))
        if new_t >= old_t - 1e-12:
            unclear.append("transfer score did not improve")
        for window, prob, threshold in (("OOS", p_oos, min_prob), ("pre208", p_pre208, gcfg.min_window_prob),
                                        ("val52", p_val52, gcfg.min_window_prob)):
            if prob < threshold:
                unclear.append(f"{window} P(better) {prob:.0%} < {threshold:.0%}")
        survives, _, _ = nested_oos.jackknife_gain_survives(cand_pred, champ_pred, grid, seed_pred,
                                                          drop_k=gcfg.jackknife_drop_k)
        if not survives:
            hard.append(f"gain collapses after dropping top-{gcfg.jackknife_drop_k} origins (episode overfitting)")

    if hpo_probe_result is not None and _probe_degraded(
        hpo_probe_result["cand_nested_oos_l6"], hpo_probe_result["champ_nested_oos_l6"],
        hpo_probe_result["cand_rank_deg"], hpo_probe_result["champ_rank_deg"], gcfg,
    ):
        # A measured transfer failure vetoes adoption, not further exploration. A
        # missing/failed probe is handled separately by _judge_nested (fail closed).
        unclear.append("HPO-fragile arm (nested IS->OOS transfer degraded)")
    if hpo_probe_result is not None:
        detail += (f" | HPO OOS L6 {hpo_probe_result['champ_nested_oos_l6']:.6f}"
                   f"->{hpo_probe_result['cand_nested_oos_l6']:.6f}, "
                   f"rank_drop {hpo_probe_result['champ_rank_deg']:.4f}->{hpo_probe_result['cand_rank_deg']:.4f}")

    adopt = not (hard or unclear)
    provisional_prob = gcfg.provisional_prob
    provisional = (not adopt and not hard and provisional_prob is not None and new_t < old_t
                   and p_oos >= provisional_prob and p_pre208 >= 0.45 and p_val52 >= 0.45
                   and (base is None or new_t <= base.nested["transfer_score"] + 1e-12))
    return Verdict(adopt, hard + unclear, detail, provisional, p_oos)


def _probe_params(space: dict, count: int, defaults: dict | None = None) -> list[dict]:
    """Pair quantiles by key: adding an axis must not reshuffle any shared axis."""
    quantiles = np.linspace(0, 1, count) if count > 1 else np.array([0.5])
    trials: list[dict] = [{} for _ in range(count)]
    for key, spec in sorted(space.items()):
        rng = np.random.default_rng(int(sha256(key)[:16], 16))
        kind = spec["kind"]
        for trial, q in zip(trials, rng.permutation(quantiles), strict=True):
            if kind == "cat":
                choices = spec["choices"]
                value = choices[round(q * (len(choices) - 1))]
            elif kind == "band":
                low, high = spec["low"]
                min_width, max_width = spec["width"]
                high = min(high, spec["high_max"] - min_width)
                lower = low + q * (high - low)
                width = min_width + q * (min(max_width, spec["high_max"] - lower) - min_width)
                value = band_value(lower, width, spec)
            else:
                low, high = spec["low"], spec["high"]
                if kind == "logfloat":
                    value = min(high, max(low, math.exp(math.log(low) + q * (math.log(high) - math.log(low)))))
                else:
                    position = low + q * (high - low)
                    value = round(position) if kind == "int" else float(position)
            trial[key] = value
        # Even the single-trial midpoint fallback must depend only on this axis.
        if defaults is not None and trials and all(t[key] == defaults[key] for t in trials):
            trials[0][key] = make_probe_values(defaults, {key: spec})[key]
    return trials


# --------------------------------------------------------------------------- the gate

class AblationGate:
    last_adoption: tuple | None = None           # (adopted node, the champion it replaced)
    is_nested = False
    seed_pred: np.ndarray | None = None

    def __init__(self, cfg):
        self.gcfg = cfg.agent.ablation_gate
        self.workspace = Path(cfg.workspace_dir)
        self.log_dir = Path(getattr(cfg, "log_dir", self.workspace.parent / "logs"))
        self.exec_timeout = getattr(getattr(cfg, "exec", None), "timeout", 600)
        fold_path = self.workspace / "input" / "fold_table.csv"
        self.is_nested = fold_path.is_file() and len(pd.read_csv(fold_path)) == C.VAL260_ORIGINS
        self.champion = None                     # None: the agent's best node
        self.frontier: list = []                 # provisional nodes, strongest evidence first
        self._prob: dict[str, float] = {}        # node id -> P(better than the champion)
        self._tries: dict[str, int] = {}         # provisional node id -> children that were no step up
        self.progress_step = 0                   # completed steps at the last adoption / frontier step up
        self._decide_lock = threading.Lock()     # one adoption decision at a time
        self._grid_lock = threading.Lock()
        self._probe_lock = threading.Lock()
        self.probe_slot = None
        self._probe_runner = Runner(slots=1, timeout=min(600, self.exec_timeout))
        self._measured: dict[str, Measured] = {}
        self._grids: dict[str, pd.DataFrame] | None = None
        self.ref_preds: dict[str, np.ndarray] = {}

    # ---- measuring

    def grids(self) -> dict[str, pd.DataFrame]:
        """The origins of the workspace's own (sealed) input, with volatile thresholds that only use returns
        realized by its first origin."""
        with self._grid_lock:
            if self._grids is not None:
                return self._grids
            df = pd.read_csv(self.workspace / "input" / "df.csv")
            folds = pd.read_csv(self.workspace / "input" / "fold_table.csv")
            self.is_nested = len(folds) == C.VAL260_ORIGINS
            if self.is_nested:
                grid = nested_oos.build_val260_grid(df, folds)
                self.ref_preds = nested_oos.build_reference_predictions(df, folds)
                self._grids = {"val260": grid, "val52": grid.loc[grid["window"] == "val52"]}
            else:
                _, thresholds = _compute_volatile_pairs(df, boundary_date=first_origin(folds))
                (period,) = PERIODS
                self._grids = {period: period_grid(df, [str(d)[:10] for d in folds["origin_dt"]], thresholds)}
            return self._grids

    def _load_seed(self, grid: pd.DataFrame, default: np.ndarray) -> np.ndarray:
        if self.seed_pred is None:
            with self._grid_lock:
                if self.seed_pred is None:
                    saved = baseline_val52.load(self.log_dir)
                    seed_id = saved[0] if saved is not None else self.gcfg.reference
                    path = baseline_val52.load_submission_path(self.log_dir) or submission_file(self.workspace, seed_id)
                    self.seed_pred = (_load_seed_predictions(path, grid)
                                      if saved is not None or path.is_file() else default)
        return self.seed_pred

    def measure(self, node) -> Measured:
        """From the node's own submission file; raises when it is missing or invalid."""
        if node.id not in self._measured:
            grids = self.grids()
            path = submission_file(self.workspace, node.id)
            size = code_size(node.code)
            if self.is_nested:
                grid = grids["val260"]
                full_pred = _load_seed_predictions(path, grid)
                seed_pred = self._load_seed(grid, full_pred)
                nested = nested_oos.evaluate_nested_transfer(full_pred, grid, seed_pred=seed_pred,
                                                              ref_preds=self.ref_preds)
                pred = {"val260": full_pred, **{w: full_pred[grid["window"] == w] for w in NESTED_WINDOWS}}
                scores = {w: period_scores_from_6(nested["windows"][w]) for w in NESTED_WINDOWS}
                scores["val260"] = period_scores_from_6(nested["windows"]["all"])
                self._measured[node.id] = Measured(pred, scores, size, nested, param_count(node.code))
            else:
                pred = {p: read_predictions(path, grids[p]) for p in PERIODS}
                scores = {p: period_scores(pred[p], grids[p]) for p in PERIODS}
                self._measured[node.id] = Measured(pred, scores, size)
        return self._measured[node.id]

    def stop_probes(self) -> None:
        self._probe_runner.stop()

    def _probe_predictions(self, node, count: int, pending_cache: dict[Path, dict]) -> dict[int, np.ndarray]:
        grid = self.grids()["val260"]
        default = self.measure(node).pred["val260"]
        params, space, violations = extract_hpo_contract(node.code)
        if not space:
            return dict.fromkeys(range(count), default)
        if violations:
            raise ValueError(f"{node.id}: invalid HPO contract: {', '.join(violations)}")
        folder = self.workspace / "nested_probe" / sha256(node.code)
        df, folds = (self.workspace / "input" / name for name in ("df.csv", "fold_table.csv"))
        preds = {0: default}
        sampled = {render_with_params(node.code, params): default}
        configs = _probe_params(space, count - 1, params)
        with (self.probe_slot() if self.probe_slot is not None else nullcontext(0)) as slot:
            for trial, overrides in enumerate(configs, 1):
                code = render_with_params(node.code, overrides)
                if code not in sampled:
                    trial_dir = folder / f"trial_{trial}"
                    result = self._probe_runner.run(trial_dir, code, df, folds, slot=0, gpu=slot, save_result=False)
                    if result is None:
                        continue
                    try:
                        sampled[code] = _load_seed_predictions(trial_dir / "submission.csv", grid)
                    except (OSError, ValueError, KeyError) as exc:
                        logger.warning("[gate] nested HPO trial %s/%d: %s", node.id, trial, exc)
                        continue
                    pending_cache[trial_dir / "result.json"] = result
                preds[trial] = sampled[code]
        if failures := sorted(set(range(count)) - preds.keys()):
            logger.warning("[gate] nested HPO probe for %s had failed trials %s", node.id, failures)
            if len(sampled) == 1:
                raise RuntimeError(f"{node.id}: all distinct non-default nested HPO trials failed")
        return preds

    def _probe_summary(self, preds: dict[int, np.ndarray], count: int) -> dict:
        return {"completed_trials": sorted(preds), "failed_trials": sorted(set(range(count)) - preds.keys()),
                **nested_oos.simulate_nested_hpo_transfer(
                    preds, self.grids()["val260"], seed_pred=self.seed_pred, ref_preds=self.ref_preds)}

    def _compare_probes(self, cand_preds, champ_preds, count: int) -> tuple[dict, dict]:
        shared = sorted(set(cand_preds) & set(champ_preds))
        minimum = max(2, min(count, 3), (count + 1) // 2)
        if 0 not in shared or len(shared) < minimum:
            raise RuntimeError(f"Nested HPO probe needs default trial 0 and {minimum} shared successes, got {shared}")
        return tuple(self._probe_summary({n: preds[n] for n in shared}, count)
                     for preds in (cand_preds, champ_preds))

    def _run_nested_hpo_probe(self, node, champ) -> dict:
        count = self.gcfg.nested_hpo_probe_trials
        pending_cache = {}
        with self._probe_lock:
            cand_preds, champ_preds = (self._probe_predictions(n, count, pending_cache) for n in (node, champ))
            candidate, champion = self._compare_probes(cand_preds, champ_preds, count)
            for path, result in pending_cache.items():
                write_json(path, result)
        return {"cand_nested_oos_l6": candidate["mean_oos_l6"], "champ_nested_oos_l6": champion["mean_oos_l6"],
                "cand_rank_deg": candidate["mean_rank_degradation"],
                "champ_rank_deg": champion["mean_rank_degradation"]}

    # ---- deciding

    def apply(self, agent, node) -> None:
        """Called for every parsed node: adopt it, keep it as a provisional base, or make it a near-miss."""
        outcome = self._judge(agent, node)
        parent = node.parent
        if outcome in ("adopted", "provisional") or parent is None:
            return
        with self._decide_lock:
            if parent in self.frontier:
                self._tries[parent.id] = self._tries.get(parent.id, 0) + 1
                self._retire_spent(agent, parent, self.champion or agent.best_node)

    def _judge(self, agent, node) -> str | None:
        """"adopted" | "provisional" | "rejected"; None when the node is not a candidate."""
        if node.is_buggy or not node.feasible:
            return None
        while True:
            champ = self.champion or agent.best_node
            if champ is None or champ.id == node.id:
                return None
            node_score, champ_score = self._score(agent, node), self._score(agent, champ)
            if node_score is None or champ_score is None:
                return None
            if node_score > champ_score:
                self._inform(agent, node, champ)
                return None
            if node.is_duplicate:
                # same predictions as a node that outranks the champion, i.e. one that was not adopted
                if node_score < champ_score:
                    self._demote(agent, node, champ, "duplicate of a node that was not adopted")
                    return "rejected"
                return None
            base = self._provisional_ancestor(node)
            verdict = None
            try:
                if self.is_nested:
                    verdict = self._judge_nested(agent, node, champ, base)
                else:
                    cand_m, champ_m = self.measure(node), self.measure(champ)
                    reference = next((n for n in agent.journal.nodes if n.id == self.gcfg.reference), champ)
                    ref_m = self.measure(reference)
                    base_m = self.measure(base) if base is not None else None
            except Exception as exc:
                logger.exception("[gate] node %s could not be verified", node.id)
                period = "val260" if self.is_nested else "val52"
                verdict = Verdict(False, [f"could not be measured on {period}: {exc}"], f"no {period} result")
            with self._decide_lock:
                if (self.champion or agent.best_node) is not champ:
                    continue  # another node was adopted meanwhile: judge against that one
                if verdict is None:
                    verdict = decide(cand_m, champ_m, ref_m, self.grids(), self.gcfg.min_prob, self.gcfg.tolerance,
                                     self.gcfg.provisional_prob, base_m)
                if verdict.adopt:
                    self.champion, self.last_adoption = node, (node, champ)
                    for other in self.frontier:  # they were measured against the champion just replaced
                        if other is not node:
                            self._retire(agent, other, node, f"node {node.id} was adopted")
                    self.frontier = []
                    node.provisional = False
                    self.progress_step = self._completed(agent)
                    self._note(node, f"[ABLATION GATE - ADOPTED over {champ.id}] {verdict.detail}")
                    return "adopted"
                if verdict.provisional:
                    self._promote(agent, node, champ, verdict, base)
                    return "provisional"
                self._demote(agent, node, champ, f"{'; '.join(verdict.why)}. {verdict.detail}")
                return "rejected"

    def _judge_nested(self, agent, node, champ, base) -> Verdict:
        grid = self.grids()["val260"]
        log_dir = getattr(self, "log_dir", None)
        saved = baseline_val52.load(log_dir) if log_dir is not None else None
        seed_id = saved[0] if saved is not None else self.gcfg.reference
        reference = next((n for n in agent.journal.nodes if n.id == seed_id), champ)
        ref_m, champ_m, cand_m = (self.measure(n) for n in (reference, champ, node))
        base_m = self.measure(base) if base is not None else None
        seed_pred = self.seed_pred if self.seed_pred is not None else ref_m.pred["val260"]
        args = (cand_m, champ_m, ref_m, grid, seed_pred, self.gcfg)
        verdict = decide_nested(*args, base=base_m)
        if verdict.adopt and self.gcfg.nested_hpo_probe_trials > 1:
            try:
                probe = self._run_nested_hpo_probe(node, champ)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                logger.exception("[gate] nested HPO probe failed for %s", node.id)
                return Verdict(False, [f"could not verify nested HPO transfer: {exc}"], verdict.detail,
                               prob=verdict.prob)
            verdict = decide_nested(*args, base=base_m, hpo_probe_result=probe)
        return verdict

    def _score(self, agent, node) -> float | None:
        return comparison_score(agent, node)

    def _provisional_ancestor(self, node):
        parent = node.parent
        while parent is not None:
            if parent in self.frontier:
                return parent
            parent = parent.parent
        return None

    @staticmethod
    def _completed(agent) -> int:
        return max(0, len(agent.journal) - 1)

    def steps_since_progress(self, agent) -> int:
        """Completed steps since the champion changed or the frontier got a stronger node."""
        return max(0, self._completed(agent) - self.progress_step)

    def prob(self, node) -> float:
        """P(better than the champion) of a provisional node."""
        return self._prob.get(node.id, 0.0)

    def _promote(self, agent, node, champ, verdict: Verdict, base) -> None:
        best_before = max((self._prob[n.id] for n in self.frontier), default=0.0)
        node.provisional = True
        node.feasible = False  # not the best node: the champion changes only on a clear verdict
        self._prob[node.id] = verdict.prob
        self._tries.setdefault(node.id, 0)
        self.frontier = sorted([*self.frontier, node], key=lambda n: -self._prob[n.id])
        self._note(node, f"[ABLATION GATE - PROVISIONAL: better than champion {champ.id}, not yet clear]"
                         f" Still missing: {'; '.join(verdict.why)}. {verdict.detail}. Keep this change and "
                         f"add to it: the accumulated change is judged against the champion.")
        for extra in self.frontier[self.gcfg.max_provisional:]:
            self._retire(agent, extra, champ, f"the frontier keeps the {self.gcfg.max_provisional} strongest candidates")
        self.frontier = self.frontier[:self.gcfg.max_provisional]
        if node in self.frontier and (base is not None or verdict.prob > best_before):
            self.progress_step = self._completed(agent)

    def _retire_spent(self, agent, node, champ) -> None:
        if self._tries.get(node.id, 0) >= self.gcfg.provisional_patience:
            self.frontier.remove(node)
            self._retire(agent, node, champ, f"{self._tries[node.id]} children without a step up")

    def _retire(self, agent, node, champ, why: str) -> None:
        node.provisional = False
        self._demote(agent, node, champ, f"provisional candidate retired: {why}")

    def _inform(self, agent, node, champ) -> None:
        """A feasible node just behind the champion: record how it compares origin by origin (no verdict)."""
        score, champ_score = self._score(agent, node), self._score(agent, champ)
        if node.is_duplicate or score is None or champ_score is None or score > champ_score + self.gcfg.near_margin:
            return
        try:
            grids = self.grids()
            champ_m, cand_m = self.measure(champ), self.measure(node)
            if self.is_nested:
                verdict = decide_nested(cand_m, champ_m, champ_m, grids["val260"], self.seed_pred, self.gcfg)
            else:
                verdict = decide(cand_m, champ_m, champ_m, grids, self.gcfg.min_prob, self.gcfg.tolerance)
        except Exception:
            logger.exception("[gate] node %s could not be measured", node.id)
            return
        self._note(node, f"[GATE INFO - behind champion {champ.id}, not a candidate] {verdict.detail}")

    def _demote(self, agent, node, champ, why: str) -> None:
        node.feasible = False
        node.search_score = self._score(agent, champ) + self.gcfg.penalty
        node.metric = MetricValue(node.search_score, maximize=node.metric.maximize)
        self._note(node, f"[ABLATION GATE - NOT ADOPTED: effect unclear, not eligible for best] vs champion "
                         f"{champ.id}: {why}. Search Score set to {node.search_score:.6f}.")

    @staticmethod
    def _note(node, text: str) -> None:
        logger.info("[gate] node %s %s", node.id, text)
        node._term_out.append(f"\n{text}\n")
        node.analysis = f"{node.analysis}\n\n{text}"

    @staticmethod
    def _judged(node) -> bool:
        return node.provisional or VERDICT_NOTE in (node.analysis or "")

    @staticmethod
    def _reset(node, score: float | None = None) -> None:
        """Undo an earlier verdict, so that the node is judged again by the current rules and champion."""
        node.provisional = False
        node.feasible = True
        score = node.raw_mae if score is None else score
        node.search_score = score
        node.metric = MetricValue(score, maximize=node.metric.maximize)
        node.analysis = (node.analysis or "").split(f"\n\n{VERDICT_NOTE}")[0]
        node._term_out = [t for t in node._term_out or [] if not t.startswith(f"\n{VERDICT_NOTE}")]

    def install_champion(self, agent, champion) -> None:
        """Make `champion` the champion by decision (a pruned seed, or the best node of a resumed run) and judge every
        existing node that outranks it, including those an earlier run judged (the frontier is rebuilt)."""
        self.champion = champion
        self.frontier, self._prob, self._tries = [], {}, {}

        def depth(node) -> int:
            return 0 if node.parent is None else 1 + depth(node.parent)

        rivals, champion_score = [], self._score(agent, champion)
        for node in agent.journal.good_nodes:
            judged = self._judged(node)
            # Older journals contain only a (possibly penalized) search score. Recover
            # the actual measurement without making guardrail misses eligible again.
            if self.is_nested and node.raw_mae is not None and (judged or node.transfer_score is None):
                try:
                    measured = self.measure(node).nested
                    if measured is None:
                        raise ValueError("Missing nested measurement")
                    node.transfer_score = measured["transfer_score"]
                except (OSError, ValueError, KeyError):
                    logger.exception("[gate] could not restore nested score for %s", node.id)
                    continue
            if node is champion or not (node.feasible or judged):
                continue
            score = node.transfer_score if self.is_nested and judged else self._score(agent, node)
            if score is not None and champion_score is not None and score <= champion_score:
                rivals.append(node)
                if judged:
                    self._reset(node, score)
        for node in sorted(rivals, key=lambda n: (n.is_duplicate, depth(n), self._score(agent, n))):
            self._judge(agent, node)
        for node in list(self.frontier):
            self._tries[node.id] = sum(1 for c in node.children if c not in self.frontier and c.is_buggy is not None)
            self._retire_spent(agent, node, champion)
        self.progress_step = max([champion.step or 0, *((n.step or 0) for n in self.frontier)])
        agent.best_node = self.champion
        agent.top_candidates = [n for n in agent.top_candidates if n.feasible]
        solution_manager.update_top_candidates(agent, self.champion)
        solution_manager.save_top_candidates(agent)
        solution_manager.save_best_solution(agent, self.champion)
        logger.info("[gate] champion: node %s (val52 Full MAE %.6f); judged %d node(s) that outranked it; "
                    "provisional: %s", self.champion.id, self.champion.raw_mae, len(rivals),
                    ", ".join(f"{n.id} ({self._prob[n.id]:.0%})" for n in self.frontier) or "none")


def _sync_lineage_champion(workspace: Path, saved_node: dict, transfer_score: float) -> None:
    node = SimpleNamespace(**saved_node)
    metric = saved_node.get("metric") or {}
    node.metric = MetricValue(metric.get("value", transfer_score), maximize=metric.get("maximize", False))
    node.exec_time = saved_node.get("exec_time")
    source = submission_file(workspace, node.id)
    if not source.is_file():
        raise FileNotFoundError(f"Missing saved submission for lineage node {node.id}: {source}")
    solution_manager.write_node_artifacts(workspace, node, workspace / "best_solution",
                                          workspace / "best_submission" / "submission.csv", node.metric.maximize)


def audit_champion_lineage(run_dir: Path | str, cfg) -> dict:
    """Check the champion and its adopted ancestors using saved validation submissions."""
    root = Path(run_dir)
    workspace, logs = root / "workspace", root / "logs"
    best = workspace / "best_solution"
    id_file, code_file = best / "node_id.txt", best / "solution.py"
    report_file = root / "hpo" / "lineage_audit.json"
    final_id = id_file.read_text(encoding="utf-8").strip()
    final_code_sha = sha256(code_file)
    previous = json.loads(report_file.read_text(encoding="utf-8")) if report_file.is_file() else {}
    if (previous.get("selected_code_sha256") == final_code_sha
            and final_id in (previous.get("selected_node_id"), previous.get("original_node_id"))):
        if previous.get("reverted"):
            selected_id = previous["selected_node_id"]
            journal = json.loads((logs / "journal.json").read_text(encoding="utf-8"))
            selected = next(n for n in journal["nodes"] if n["id"] == selected_id)
            if sha256(selected["code"]) != final_code_sha:
                raise ValueError(f"{code_file} does not match journal node {selected_id}")
            score = next(row["transfer_score"] for row in previous["lineage"] if row["node_id"] == selected_id)
            _sync_lineage_champion(workspace, selected, score)
        return previous
    if (root / "hpo" / "source_solution.py").is_file():
        report = {"original_node_id": final_id, "selected_node_id": final_id,
                  "status": "skipped", "reason": "HPO already froze the champion"}
        write_json(report_file, report)
        return report

    journal = json.loads((logs / "journal.json").read_text(encoding="utf-8"))
    nodes = {n["id"]: n for n in journal["nodes"]}
    if final_code_sha != sha256(nodes[final_id]["code"]):
        interrupted = (previous.get("original_node_id") == final_id
                       and previous.get("selected_code_sha256") == final_code_sha)
        if not interrupted:
            raise ValueError(f"{code_file} does not match journal node {final_id}")
    parents = journal["node2parent"]
    saved = baseline_val52.load(logs)
    seed_id = saved[0] if saved is not None else cfg.agent.ablation_gate.reference
    ancestors = {final_id}
    lineage = [final_id]
    node_id = final_id
    while node_id in parents:
        node_id = parents[node_id]
        if node_id in ancestors:
            raise ValueError(f"Lineage of {final_id} contains a cycle at {node_id}")
        ancestors.add(node_id)
        node = nodes[node_id]
        if node_id != seed_id and node.get("feasible") and "[ABLATION GATE - ADOPTED over " in (node.get("analysis") or ""):
            lineage.append(node_id)
    if seed_id != final_id and seed_id in ancestors:
        lineage.append(seed_id)
    lineage.reverse()

    gate = AblationGate(SimpleNamespace(workspace_dir=workspace, log_dir=logs, agent=cfg.agent,
                                        exec=getattr(cfg, "exec", None)))
    if not gate.is_nested:
        raise ValueError(f"{workspace}: lineage audit requires the nested validation split")
    count = gate.gcfg.nested_hpo_probe_trials
    measured = {}
    rows = []
    for node_id in lineage:
        try:
            node = SimpleNamespace(id=node_id, code=nodes[node_id]["code"])
            metrics = gate.measure(node).nested
            pending_cache = {}
            preds = gate._probe_predictions(node, count, pending_cache) if count > 1 else None
            probe = None
            if preds is not None:
                probe, _ = gate._compare_probes(preds, preds, count)
                for path, result in pending_cache.items():
                    write_json(path, result)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            if node_id == final_id or (node_id == seed_id and gate.seed_pred is None):
                raise RuntimeError(f"Could not verify lineage node {node_id}: {exc}") from exc
            rows.append({"node_id": node_id, "error": str(exc)})
            continue
        measured[node_id] = metrics, preds
        rows.append({"node_id": node_id, "transfer_score": metrics["transfer_score"], "oos_l6": metrics["oos_l6"],
                     "rank_degradation": metrics["rank_degradation"], "window_rank_gap": metrics["window_rank_gap"],
                     "hpo_probe": probe})

    final, final_preds = measured[final_id]
    selected_id, selected_score = final_id, final["transfer_score"]
    for node_id, (metrics, preds) in measured.items():
        if metrics["transfer_score"] >= selected_score - 1e-12:
            continue
        if (metrics["oos_l6"] > final["oos_l6"] + 1e-12
                or metrics["rank_degradation"] > max(gate.gcfg.max_rank_degradation, final["rank_degradation"] + 0.15)
                or metrics["window_rank_gap"] > max(gate.gcfg.max_window_rank_gap, final["window_rank_gap"] + 0.50)):
            continue
        if preds is not None:
            try:
                probe, final_probe = gate._compare_probes(preds, final_preds, count)
            except RuntimeError as exc:
                logger.warning("[lineage] cannot compare %s with %s: %s", node_id, final_id, exc)
                continue
            if _probe_degraded(probe["mean_oos_l6"], final_probe["mean_oos_l6"],
                               probe["mean_rank_degradation"], final_probe["mean_rank_degradation"], gate.gcfg):
                continue
        selected_id, selected_score = node_id, metrics["transfer_score"]

    code = nodes[selected_id]["code"]
    report = {"original_node_id": final_id, "selected_node_id": selected_id, "selected_code_sha256": sha256(code),
              "status": "verified", "reverted": selected_id != final_id, "lineage": rows}
    write_json(report_file, report)
    if selected_id != final_id:
        _sync_lineage_champion(workspace, nodes[selected_id], selected_score)
        logger.info("[lineage] selected %s over %s (transfer %.6f -> %.6f)",
                    selected_id, final_id, final["transfer_score"], selected_score)
    return report
