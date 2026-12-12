"""Nested validation, adoption, HPO selection and the leaderboard contract without GPU or LLM calls."""

from __future__ import annotations

import csv
import importlib.util
import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from test_fair_pipeline import (
    DATA14, MINI, fair_cfg, fake_chronos, no_llm, val52,  # noqa: F401
)
from config import AblationGateConfig
from engine import ablation_gate, baseline_val52, nested_oos
from engine.executor import submission_file
from engine.search_node import Journal, SearchNode
from engine.splits import build_val260_bundle, verify_sealed_workspace
from engine.validation.harf_validator import check_harf_architecture_compliance
from engine.validation.hpo_contract import extract_hpo_contract
from harf_runtime import constants as C
from hpo import auto_hpo, sealed_eval
from hpo.solution_run import write_json
from utils.metric import MetricValue


@pytest.fixture(scope="session")
def val260(tmp_path_factory):
    path = tmp_path_factory.mktemp("val260")
    build_val260_bundle(DATA14, path)
    return path


@pytest.fixture(scope="session")
def grid(val260):
    return nested_oos.build_val260_grid(pd.read_csv(val260 / "df.csv"), pd.read_csv(val260 / "fold_table.csv"))


def test_val260_split_contains_five_blocks_and_the_exact_val52_subset(val260, val52, grid):
    panel = pd.read_csv(val260 / "df.csv", parse_dates=["dt"])
    assert panel["dt"].max() == pd.Timestamp(C.VAL_FIRST_EVAL)
    assert set(panel.columns) == {"dt", *C.ALLOWED_VARIABLES}
    assert verify_sealed_workspace(val260)["origins"] == 260

    folds = pd.read_csv(val260 / "fold_table.csv")
    assert folds["origin_dt"].tolist() == pd.date_range("2017-12-18", "2022-12-05", freq="W-MON").strftime(
        "%Y-%m-%d").tolist()
    assert folds["future_4_dt"].iloc[-1] == C.VAL_FIRST_EVAL
    assert grid.index.is_unique
    count = grid.reset_index().groupby("block")["origin_date"].nunique()
    assert count.to_dict() == {f"B{i}": 52 for i in range(1, 6)}
    assert grid["window"].value_counts().to_dict() == {"pre208": 3328, "val52": 832}
    assert (val260 / "fold_val52.csv").read_bytes() == (val52 / "fold_table.csv").read_bytes()
    assert (val260 / "fold_val2.csv").read_bytes() == (val52 / "fold_val2.csv").read_bytes()


def _pred(grid, error):
    return grid["actual"].to_numpy() + error


def _write_predictions(path, grid, pred):
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.reset_index().assign(pred_price=pred)[[*nested_oos.KEY, "pred_price"]].to_csv(path, index=False)
    return path


def _measured(grid, pred, seed, *, size=(90, 10, 12), params=3):
    nested = nested_oos.evaluate_nested_transfer(pred, grid, seed_pred=seed)
    scores = {window: ablation_gate.period_scores_from_6(nested["windows"][window])
              for window in ("pre208", "val52")}
    return ablation_gate.Measured({"val260": pred}, scores, size, nested, params)


def test_chronos_floors_crash_forecasts_and_preserves_nonfinite_failures(val260, tmp_path, monkeypatch):
    import harf_runtime as runtime

    monkeypatch.setenv(runtime.INPUT_ENV, str(val260))
    monkeypatch.setenv(runtime.SUBMISSION_ENV, str(tmp_path / "submission.csv"))
    df, folds = runtime.load_data()
    origin = folds.loc[folds["origin_dt"].eq("2020-04-20")]
    assert len(origin) == 1

    values = np.full((len(C.OIL_TARGETS), C.HORIZON, 1), 21.125, dtype=np.float32)
    wti_idx = C.OIL_TARGETS.index("Com_CrudeOil")
    values[wti_idx, :, 0] = [-2.25, -3.05, -5.24, -5.39]
    values[(wti_idx + 1) % len(C.OIL_TARGETS), 0, 0] = 0
    pipe = SimpleNamespace(predict_quantiles=lambda **kw: ([SimpleNamespace(numpy=lambda: values)], None))
    pred = runtime.chronos_predict(pipe, [])
    np.testing.assert_array_equal(pred[C.OIL_TARGETS[wti_idx]], [runtime.EPS] * C.HORIZON)
    for i, target in enumerate(C.OIL_TARGETS):
        positive = values[i, :, 0] > 0
        assert pred[target][positive].tobytes() == values[i, positive, 0].astype(float).tobytes()
    assert np.isfinite(runtime.finish(df, origin, [pred]))
    assert pd.read_csv(tmp_path / "submission.csv")["origin_date"].unique().tolist() == ["2020-04-20"]

    values[wti_idx, :3, 0] = [np.nan, np.inf, -np.inf]
    pred = runtime.chronos_predict(pipe, [])
    assert np.isnan(pred[C.OIL_TARGETS[wti_idx]][0])
    np.testing.assert_array_equal(pred[C.OIL_TARGETS[wti_idx]][1:3], [np.inf, -np.inf])
    with pytest.raises(AssertionError, match="bad predictions"):
        runtime.finish(df, origin, [pred])


@pytest.mark.parametrize(("name", "is_blocks", "oos_block"), nested_oos.FOLDS)
def test_fold_ignores_24_unmatured_labels_at_its_boundary(grid, name, is_blocks, oos_block):
    first_oos = pd.Timestamp(grid.loc[grid["block"].eq(oos_block)].index.get_level_values("origin_date").min())
    last_three = grid["block"].eq(is_blocks[-1]) & grid["maturity_date"].gt(first_oos)
    assert last_three.sum() == 3 * len(C.OIL_TARGETS) * C.HORIZON
    target_dates = pd.to_datetime(grid.index.get_level_values("origin_date")) + pd.to_timedelta(
        7 * grid.index.get_level_values("horizon"), unit="D")
    unmatured = last_three & (target_dates > first_oos)
    assert unmatured.sum() == 24
    seed, alternative = _pred(grid, 10), _pred(grid, np.where(unmatured, 40, 9.9))
    refs = {"Reference": _pred(grid, 11)}
    changed = grid.copy()
    changed.loc[unmatured, "actual"] += 40
    changed.loc[unmatured, "volatile"] = ~changed.loc[unmatured, "volatile"]

    def simulations(truth):
        return nested_oos.simulate_nested_hpo_transfer({0: seed, 1: alternative}, truth,
                                                       seed_pred=seed, ref_preds=refs)["folds"][name]

    before = simulations(grid)
    assert before["chosen_trial"] == 1
    assert simulations(changed) == before
    original = nested_oos.evaluate_nested_transfer(alternative, grid, seed_pred=seed, ref_preds=refs)
    perturbed = nested_oos.evaluate_nested_transfer(alternative, changed, seed_pred=seed, ref_preds=refs)
    assert original["folds"][name] == perturbed["folds"][name]
    assert original["blocks"][is_blocks[-1]] != perturbed["blocks"][is_blocks[-1]]


def test_nested_transfer_penalizes_window_and_rank_instability(grid):
    seed = _pred(grid, 10)
    refs = {f"Ref {rate}": _pred(grid, rate) for rate in (9.6, 10.2, 10.5, 11.0)}
    block_error = {"B1": 9.9, "B2": 9.9, "B3": 11.7, "B4": 11.7, "B5": 9.0}

    def score(pred):
        return nested_oos.evaluate_nested_transfer(pred, grid, seed_pred=seed, ref_preds=refs)

    base, uneven, balanced = score(seed), score(_pred(grid, grid["block"].map(block_error))), score(_pred(grid, 9.5))
    assert [m["l6"] for m in base["blocks"].values()] == [1.0] * 5
    assert uneven["windows"]["pre208"]["MAE_full"] == pytest.approx(10.8)
    assert uneven["windows"]["val52"]["MAE_full"] == pytest.approx(9.0)
    for metric in ("l6_degradation", "rank_degradation", "window_rank_gap", "transfer_score"):
        assert uneven[metric] > balanced[metric]


def test_code_removal_cannot_trade_val52_volatile_loss_for_pooled_gain(grid):
    # Reproduce the 252ba364_slim failure pattern with paired predictions on the real validation grid.
    volatile = grid["volatile"].to_numpy()
    early = grid["window"].eq("pre208").to_numpy()
    early_vol, late_vol = early & volatile, ~early & volatile
    early_stable = early & ~volatile
    error = np.full(len(grid), 9.7)
    error[late_vol] = 11.1
    error[early_vol] = (9.9 * volatile.sum() - error[late_vol].sum()) / early_vol.sum()
    error[early_stable] = (9.7 * early.sum() - error[early_vol].sum()) / early_stable.sum()
    seed = _pred(grid, 12)
    champ = _measured(grid, _pred(grid, 10), seed)
    candidate = _measured(grid, _pred(grid, error), seed, size=(75, 8, 10))
    reference = _measured(grid, seed, seed)
    assert ablation_gate.only_removes(candidate.size, champ.size)
    assert candidate.scores["pre208"]["full_mae"] == pytest.approx(9.7)
    assert candidate.nested["windows"]["all"]["MAE_volatile"] == pytest.approx(9.9)
    assert candidate.scores["val52"]["vol_mae"] == pytest.approx(11.1)

    verdict = ablation_gate.decide_nested(candidate, champ, reference, grid, seed, AblationGateConfig())
    assert not verdict.adopt and not verdict.provisional
    assert any("code removal regressed val52 MAE_volatile" in reason for reason in verdict.why)


def test_complexity_raises_the_bootstrap_bar(grid, monkeypatch):
    seed = _pred(grid, 10)
    champ = _measured(grid, seed, seed)
    simple = _measured(grid, _pred(grid, 9), seed)
    complex_arm = _measured(grid, _pred(grid, 9), seed, size=(100, 12, 14), params=5)
    monkeypatch.setattr(ablation_gate, "prob_negative", lambda diff: 0.78 if len(diff) == 156 else 1.0)
    cfg = AblationGateConfig(min_prob=0.75, complexity_prob_per_param=0.02, complexity_prob_per_branch=0.01)

    assert ablation_gate.decide_nested(simple, champ, champ, grid, seed, cfg).adopt
    result = ablation_gate.decide_nested(complex_arm, champ, champ, grid, seed, cfg)
    assert not result.adopt and "OOS P(better) 78% < 81%" in result.why


def test_two_origin_gain_fails_the_jackknife(grid):
    seed = _pred(grid, 10)
    dates = grid.index.get_level_values("origin_date")
    changed = [dates.unique()[2 * C.BLOCK_ORIGINS], dates.unique()[-1]]
    candidate = _pred(grid, np.where(dates.isin(changed), 2, 10))
    survives, remaining, dropped = nested_oos.jackknife_gain_survives(candidate, seed, grid, seed)
    assert not survives and remaining == 0 and set(dropped) == set(changed)
    champ = _measured(grid, seed, seed)
    result = ablation_gate.decide_nested(_measured(grid, candidate, seed), champ, champ, grid, seed, AblationGateConfig())
    assert not result.adopt and not result.provisional
    assert any("collapses after dropping top-2 origins" in reason for reason in result.why)


def test_patch_markers_inside_strings_fail_the_architecture_guard():
    code = '"""Leftover patch\n<<<<<<< SEARCH\n=======\n>>>>>>> REPLACE\n"""\n' + MINI
    ok, violations = check_harf_architecture_compliance(code)
    assert not ok
    assert any("diff" in reason.lower() or "patch" in reason.lower() for reason in violations)


def test_hpo_contract_rejects_thirteen_otherwise_valid_axes():
    extra = [f"EXTRA_{n}" for n in range(8)]
    code = MINI.replace("PARAMS = {", "PARAMS = {" + "".join(f'"{name}": 2, ' for name in extra))
    code = code.replace("HPO_SPACE = {", "HPO_SPACE = {\n" + "".join(
        f'    "{name}": {{"kind": "int", "low": 1, "high": 3}},\n' for name in extra))
    expression = " + ".join(f'PARAMS["{name}"]' for name in extra)
    code = code.replace("return context, context", f"return context + ({expression}), context")
    assert len(extract_hpo_contract(code, max_params=13)[1]) == 13
    assert extract_hpo_contract(code, max_params=13)[2] == []
    assert any("must have 3 to 12" in reason for reason in extract_hpo_contract(code)[2])


@pytest.mark.parametrize("failed_metric", ["l6", "rank"])
def test_fast_nested_hpo_probe_preserves_an_otherwise_strong_arm_as_parent(grid, failed_metric):
    seed = _pred(grid, 10)
    champ = _measured(grid, seed, seed)
    candidate = _measured(grid, _pred(grid, 9), seed)
    cfg = AblationGateConfig()
    assert ablation_gate.decide_nested(candidate, champ, champ, grid, seed, cfg).adopt

    probe = {"cand_nested_oos_l6": 1.02 if failed_metric == "l6" else 0.9, "champ_nested_oos_l6": 1,
             "cand_rank_deg": 1 if failed_metric == "rank" else 0, "champ_rank_deg": 0}
    result = ablation_gate.decide_nested(candidate, champ, champ, grid, seed, cfg, hpo_probe_result=probe)
    assert not result.adopt and result.provisional
    assert any("HPO-fragile arm" in reason for reason in result.why)

    cfg.provisional_prob = None
    disabled = ablation_gate.decide_nested(candidate, champ, champ, grid, seed, cfg, hpo_probe_result=probe)
    assert not disabled.adopt and not disabled.provisional


def test_hpo_failure_does_not_override_other_hard_failures_or_parent_progress(grid, monkeypatch):
    seed = _pred(grid, 10)
    champ = _measured(grid, seed, seed)
    candidate = _measured(grid, _pred(grid, 9), seed)
    probe = {"cand_nested_oos_l6": 1.02, "champ_nested_oos_l6": 1,
             "cand_rank_deg": 0, "champ_rank_deg": 0}
    cfg = AblationGateConfig()
    better_parent = _measured(grid, _pred(grid, 8), seed)
    verdict = ablation_gate.decide_nested(candidate, champ, champ, grid, seed, cfg,
                                          base=better_parent, hpo_probe_result=probe)
    assert not verdict.adopt and not verdict.provisional

    monkeypatch.setattr(nested_oos, "jackknife_gain_survives", lambda *args, **kwargs: (False, 0, []))
    verdict = ablation_gate.decide_nested(candidate, champ, champ, grid, seed, cfg, hpo_probe_result=probe)
    assert not verdict.adopt and not verdict.provisional
    assert any("collapses after dropping" in reason for reason in verdict.why)


def test_structural_adoption_runs_probe_without_changing_hpo_space(grid, monkeypatch):
    seed = _pred(grid, 10)
    champ, node = SimpleNamespace(id="champ", code=MINI), SimpleNamespace(id="node", code=MINI + "\nx = 1\n")
    measures = {champ.id: _measured(grid, seed, seed), node.id: _measured(grid, _pred(grid, 9), seed, size=(91, 10, 12))}
    gate = ablation_gate.AblationGate.__new__(ablation_gate.AblationGate)
    gate.is_nested = True
    gate.gcfg = AblationGateConfig(nested_hpo_probe_trials=3)
    gate.seed_pred, gate.grids, gate.measure = seed, lambda: {"val260": grid}, lambda n: measures[n.id]
    agent = SimpleNamespace(ablation_gate=gate, journal=SimpleNamespace(nodes=[champ]))
    calls = []

    def probe(candidate, champion):
        calls.append((candidate, champion))
        return {"cand_nested_oos_l6": 2, "champ_nested_oos_l6": 1, "cand_rank_deg": 0, "champ_rank_deg": 0}

    monkeypatch.setattr(gate, "_run_nested_hpo_probe", probe)
    verdict = gate._judge_nested(agent, node, champ, None)
    assert calls == [(node, champ)]
    assert not verdict.adopt and verdict.provisional and "HPO-fragile arm" in " ".join(verdict.why)

    def unavailable_probe(*args):
        raise RuntimeError("insufficient shared successes")

    monkeypatch.setattr(gate, "_run_nested_hpo_probe", unavailable_probe)
    failed = gate._judge_nested(agent, node, champ, None)
    assert not failed.adopt and not failed.provisional
    assert any("could not verify nested HPO transfer" in reason for reason in failed.why)

    # A pre-probe hard failure never reaches the HPO-only provisional path.
    def unexpected_probe(*args):
        pytest.fail("HPO probe ran before ordinary validation passed")

    monkeypatch.setattr(gate, "_run_nested_hpo_probe", unexpected_probe)
    monkeypatch.setattr(nested_oos, "jackknife_gain_survives", lambda *args, **kwargs: (False, 0, []))
    ordinary_failure = gate._judge_nested(agent, node, champ, None)
    assert not ordinary_failure.adopt and not ordinary_failure.provisional
    assert any("collapses after dropping" in reason for reason in ordinary_failure.why)


def test_hpo_only_failure_enters_frontier_without_replacing_champion(grid, monkeypatch):
    seed = _pred(grid, 10)
    measures = {"fair_base": _measured(grid, seed, seed), "candidate": _measured(grid, _pred(grid, 9), seed)}
    nodes = {name: SearchNode(id=name, code=MINI, stage="draft", feasible=True, is_buggy=False,
                             search_score=value.nested["transfer_score"],
                             metric=MetricValue(value.nested["transfer_score"], maximize=False),
                             analysis="validated", _term_out=[])
             for name, value in measures.items()}
    champ, node = nodes["fair_base"], nodes["candidate"]
    node.parent = champ
    gate = ablation_gate.AblationGate.__new__(ablation_gate.AblationGate)
    gate.is_nested = True
    gate.gcfg = AblationGateConfig(nested_hpo_probe_trials=3)
    gate.champion, gate._decide_lock = champ, threading.Lock()
    gate.frontier, gate._prob, gate._tries, gate.progress_step = [], {}, {}, 0
    gate.seed_pred, gate.grids, gate.measure = seed, lambda: {"val260": grid}, lambda n: measures[n.id]
    journal = Journal()
    for entry in nodes.values():
        journal.append(entry)
    agent = SimpleNamespace(ablation_gate=gate, journal=journal, best_node=champ)
    monkeypatch.setattr(gate, "_run_nested_hpo_probe", lambda *args: {
        "cand_nested_oos_l6": 1.02, "champ_nested_oos_l6": 1, "cand_rank_deg": 0, "champ_rank_deg": 0})

    gate.apply(agent, node)

    assert gate.champion is champ and agent.best_node is champ and champ.feasible
    assert node.provisional and not node.feasible and gate.frontier == [node]
    assert node.search_score == measures[node.id].nested["transfer_score"]
    assert "HPO-fragile arm" in node.analysis and "PROVISIONAL" in node.analysis


def test_nested_hpo_probe_scores_the_shared_pool_and_caches_only_with_coverage(grid, tmp_path, monkeypatch):
    import threading

    gate = ablation_gate.AblationGate.__new__(ablation_gate.AblationGate)
    gate.gcfg = AblationGateConfig(nested_hpo_probe_trials=8)
    gate._probe_lock = threading.Lock()
    gate.seed_pred, gate.ref_preds, gate.grids = _pred(grid, 10), {}, lambda: {"val260": grid}
    cand, champ = ("cand", "champ")
    pools = {cand: (0, 1, 3, 4, 7), champ: (0, 2, 3, 4, 6)}

    def predictions(node, count, pending_cache):
        pending_cache[tmp_path / node / "result.json"] = {"node": node}
        return {n: _pred(grid, 8 + n / 10) for n in pools[node]}

    monkeypatch.setattr(gate, "_probe_predictions", predictions)
    seen = []
    real_simulate = nested_oos.simulate_nested_hpo_transfer

    def simulate(preds, *args, **kwargs):
        seen.append(list(preds))
        return real_simulate(preds, *args, **kwargs)

    monkeypatch.setattr(nested_oos, "simulate_nested_hpo_transfer", simulate)
    with pytest.raises(RuntimeError, match="4 shared successes"):
        gate._run_nested_hpo_probe(cand, champ)
    assert seen == [] and list(tmp_path.rglob("result.json")) == []
    pools[champ] = (0, 2, 3, 4, 6, 7)
    gate._run_nested_hpo_probe(cand, champ)
    assert seen == [[0, 3, 4, 7], [0, 3, 4, 7]]
    assert len(list(tmp_path.rglob("result.json"))) == 2


def test_lineage_audit_rolls_back_the_weaker_adopted_arm(val260, grid, tmp_path):
    codes = {name: MINI + f"\n# {name}\n" for name in ("fair_base", "n1", "n2")}
    workspace, logs = tmp_path / "workspace", tmp_path / "logs"
    current = workspace / "best_solution"
    current.mkdir(parents=True)
    (workspace / "input").symlink_to(val260, target_is_directory=True)
    (current / "node_id.txt").write_text("n2")
    (current / "solution.py").write_text(codes["n2"])
    (current / "metric.txt").write_text("stale")
    best_submission = workspace / "best_submission" / "submission.csv"
    _write_predictions(best_submission, grid, _pred(grid, 9.5))
    for name, error in (("fair_base", 10), ("n1", 8), ("n2", 9.5)):
        _write_predictions(submission_file(workspace, name), grid, _pred(grid, error))
    baseline_val52.save(logs, "fair_base", {}, submission_file(workspace, "fair_base"))
    write_json(logs / "journal.json", {
        "node2parent": {"n2": "n1", "n1": "fair_base"},
        "nodes": [{"id": name, "code": code, "feasible": True, "analysis": "[ABLATION GATE - ADOPTED over parent]",
                   "metric": {"value": 0.8 if name == "n1" else 1.0, "maximize": False}}
                  for name, code in codes.items()],
    })
    cfg = SimpleNamespace(agent=SimpleNamespace(ablation_gate=AblationGateConfig(nested_hpo_probe_trials=1)))
    result = ablation_gate.audit_champion_lineage(tmp_path, cfg)

    assert result["original_node_id"] == "n2" and result["selected_node_id"] == "n1" and result["reverted"]
    assert [row["node_id"] for row in result["lineage"]] == ["fair_base", "n1", "n2"]
    assert (current / "solution.py").read_text() == codes["n1"]
    assert (current / "node_id.txt").read_text() == "n1"
    assert (current / "metric.txt").read_text().startswith("Metric: 0.8\n")
    assert best_submission.read_bytes() == submission_file(workspace, "n1").read_bytes()
    assert json.loads((tmp_path / "hpo" / "lineage_audit.json").read_text()) == result
    (current / "node_id.txt").write_text("n2")  # interruption after replacing the code
    (current / "metric.txt").write_text("stale")
    best_submission.write_text("stale")
    assert ablation_gate.audit_champion_lineage(tmp_path, cfg) == result
    assert (current / "node_id.txt").read_text() == "n1"
    assert (current / "metric.txt").read_text().startswith("Metric: 0.8\n")
    assert best_submission.read_bytes() == submission_file(workspace, "n1").read_bytes()


@pytest.fixture
def nested_hpo(tmp_path, val260, grid):
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "val260").symlink_to(val260, target_is_directory=True)
    hpo = auto_hpo.AutoHPO(tmp_path, DATA14, auto_hpo.Options(trials=2))
    write_json(hpo.root / "champion.json", {"source_sha256": "test"})
    (hpo.root / "source_solution.py").write_text(MINI)
    default_dir = hpo.root / "space" / "DEFAULT"
    default = _pred(grid, 10)
    _write_predictions(default_dir / "submission_val260.csv", grid, default)
    held = grid["window"].eq("val52").to_numpy()
    _write_predictions(default_dir / "submission.csv", grid.loc[held], default[held])
    return hpo


def test_hpo_objective_penalizes_guardrail_excess_and_boundary_hits(nested_hpo, grid):
    hpo = nested_hpo
    default, full_space = hpo.contract()
    space = {"FIXED_K": full_space["FIXED_K"]}
    path = _write_predictions(hpo.root / "candidate.csv", grid,
                              _pred(grid, np.where(grid["window"] == "pre208", 10.8, 9.0)))
    metrics = hpo.score_trial(path, default | {"FIXED_K": 1}, space)

    assert metrics["pre208_mae"] == pytest.approx(10.8)
    assert metrics["val52_mae"] == pytest.approx(9.0)
    assert metrics["val260_mae"] == pytest.approx((4 * 10.8 + 9.0) / 5)
    assert metrics["guard_penalty"] == pytest.approx(0.50 * 4 * (1.08 - 1.03))
    assert metrics["boundary_hits_count"] == 1
    assert metrics["objective"] == pytest.approx(metrics["transfer_score"] + metrics["guard_penalty"] + 0.005)


def test_hpo_pins_the_aligned_seed_and_falls_back_for_val52_only(nested_hpo, grid):
    hpo = nested_hpo
    default, _ = hpo.contract()
    default_path = hpo.root / "space" / "DEFAULT" / "submission_val260.csv"
    logs = hpo.run_dir / "logs"
    seed = _pred(grid, 5)
    seed_path = _write_predictions(logs / "seed.csv", grid, seed)
    baseline_val52.save(logs, "fair_base", {}, seed_path)
    assert hpo.score_trial(default_path, default, {})["oos_l6"] == pytest.approx(2)

    held = grid["window"].eq("val52").to_numpy()
    _write_predictions(seed_path, grid.loc[held], seed[held])
    fresh_hpo = auto_hpo.AutoHPO(hpo.run_dir, DATA14)
    assert fresh_hpo.score_trial(default_path, default, {})["oos_l6"] == pytest.approx(1)


def test_hpo_space_retains_parameters_active_only_in_pre208(nested_hpo, grid, monkeypatch):
    hpo = nested_hpo
    original, _ = hpo.contract()
    origin_dates = grid.index.get_level_values("origin_date")

    def run(folder, code, df, folds, *, slot):
        assert df == hpo.split / "df.csv"
        params, _, _ = extract_hpo_contract(code)
        subset = grid.loc[origin_dates.isin(pd.read_csv(folds)["origin_dt"])]
        # The farthest category (32) matches the default. The other alternative (8) changes predictions.
        change = params["IDLE"] - original["IDLE"] + (params["HISTORY_LENGTH"] == 8)
        effect = change * subset["window"].eq("pre208").to_numpy()
        _write_predictions(folder / "submission.csv", subset, _pred(subset, 10 + effect))
        return {}

    monkeypatch.setattr(hpo.runner, "run", run)
    hpo.space()
    assert set(hpo.read("hpo_space.json")["space"]) == {"IDLE", "HISTORY_LENGTH"}
    default, probe = (hpo.root / "space" / name for name in ("DEFAULT", "IDLE"))
    assert (default / "submission.csv").read_bytes() == (probe / "submission.csv").read_bytes()
    assert (default / "submission_val260.csv").read_bytes() != (probe / "submission_val260.csv").read_bytes()
    for folds, count in (("val52", C.VAL52_ROWS), ("val2", 32)):
        submission = hpo.launch("check", folds, original, folds=folds)
        assert len(pd.read_csv(submission)) == count
        assert not submission.with_name("submission_val260.csv").exists()


@pytest.mark.parametrize("balanced", [True, False], ids=["balanced-gain", "single-window-gain"])
def test_hpo_best_applies_paired_bootstrap_to_lowest_objective(nested_hpo, grid, balanced):
    hpo = nested_hpo
    default, full_space = hpo.contract()
    space = {"FIXED_K": full_space["FIXED_K"]}
    write_json(hpo.root / "hpo_space.json", {"space": space, "default": default, "dropped_unused": []})
    held = grid["window"].eq("val52").to_numpy()
    study = hpo._study()
    for number, (params, error) in enumerate(((default, 10), (default | {"FIXED_K": 7},
                                               np.where(held & (not balanced), 10, 7)))):
        trial = study.ask()
        assert trial.number == number
        folder = hpo.root / "trials" / f"t_{number:04d}"
        pred = _pred(grid, error)
        _write_predictions(folder / "submission_val260.csv", grid, pred)
        submission = _write_predictions(folder / "submission.csv", grid.loc[held], pred[held])
        study.tell(trial, hpo._record_trial(folder, submission, params, space))
    hpo.best()

    best = hpo.read("hpo_best.json")
    assert pd.read_csv(hpo.root / "hpo_trials.csv")["trial"].tolist() == [1, 0]
    assert best["trial"] == (1 if balanced else 0)
    assert best["selection_fallback_to_default"] is (not balanced)
    assert best["default_val_mae"] == pytest.approx(10)
    if balanced:
        assert best["retrospective_window_bootstrap"] == {"p_oos": 1.0, "p_pre208": 1.0, "p_val52": 1.0}
        assert best["val_mae"] == pytest.approx(7)
    else:
        assert best["selection_fallback_reason"] == "p_val52 0.000 < 0.45"
        assert best["val_mae"] == pytest.approx(10)


def test_no_active_hpo_axes_still_produces_leaderboard_trial_zero(nested_hpo):
    hpo = nested_hpo
    default, full_space = hpo.contract()
    write_json(hpo.root / "hpo_space.json", {"space": {}, "default": default, "dropped_unused": list(full_space)})
    hpo.best()
    best = hpo.read("hpo_best.json")
    assert best["trial"] == 0 and best["finished"] == 0
    assert best["val_mae"] == best["default_val_mae"] == pytest.approx(10)
    assert (hpo.root / "trials" / "t_0000" / "submission.csv").read_bytes() == (
        hpo.root / "space" / "DEFAULT" / "submission.csv").read_bytes()
    assert set(hpo.read("nested_transfer.json")["folds"]) == {"F1", "F2", "F3"}


def test_stage2_primary_audit_excludes_adaptive_trials(nested_hpo, grid, tmp_path):
    hpo = nested_hpo
    hpo.opt.trials = 12
    default, full_space = hpo.contract()
    space = {"IDLE": full_space["IDLE"]}
    coords = auto_hpo.coordinates(space)
    default_coords = auto_hpo.to_coordinates(default, space)
    write_json(hpo.root / "hpo_space.json", {"space": space, "dropped_unused": []})
    held = grid["window"].eq("val52").to_numpy()
    study = hpo._study()
    mirror = auto_hpo.AutoHPO(tmp_path / "mirror", DATA14, hpo.opt)
    mirror.root.mkdir(parents=True)
    mirror_study = mirror._study()
    assert hpo._startup_trials() == 10
    for current in (study, mirror_study):
        current.enqueue_trial(default_coords)

    for i in range(hpo.opt.trials):
        trial, opposite = study.ask(), mirror_study.ask()
        suggested = {n: auto_hpo.suggest(trial, n, axis) for n, axis in coords.items()}
        mirror_suggestion = {n: auto_hpo.suggest(opposite, n, axis) for n, axis in coords.items()}
        if i < hpo._startup_trials():
            assert suggested == mirror_suggestion
        params = {**default, **auto_hpo.from_coordinates(suggested, space)}
        folder = hpo.root / "trials" / f"t_{i:04d}"
        pred = _pred(grid, 10 if i == 0 else 11 if i < 10 else 1)
        _write_predictions(folder / auto_hpo.FULL_SUBMISSION, grid, pred)
        submission = _write_predictions(folder / "submission.csv", grid.loc[held], pred[held])
        objective = hpo._record_trial(folder, submission, params, space)
        study.tell(trial, objective)
        mirror_study.tell(opposite, -objective + i / 10)

    hpo.best()
    audit = hpo.read("nested_transfer.json")
    assert audit["pool"] == "prespecified_oos_blind_startup"
    assert audit["trial_numbers"] == list(range(10))
    assert all(fold["chosen_trial"] == 0 for fold in audit["folds"].values())
    retrospective = audit["retrospective_all_trials"]
    assert retrospective["trial_numbers"] == list(range(12))
    assert all(fold["chosen_trial"] in (10, 11) for fold in retrospective["folds"].values())


def test_nested_hpo_retries_failed_default_and_uses_the_new_trial_number(nested_hpo, grid, monkeypatch):
    from optuna.trial import TrialState

    hpo = nested_hpo
    default, full_space = hpo.contract()
    space = {"IDLE": full_space["IDLE"]}
    write_json(hpo.root / "hpo_space.json", {"space": space, "dropped_unused": []})
    held = grid["window"].eq("val52").to_numpy()
    study = hpo._study()
    first = study.ask()
    study.tell(first, state=TrialState.FAIL)
    alternative = study.ask()
    folder = hpo.root / "trials" / "t_0001"
    pred = _pred(grid, 11)
    _write_predictions(folder / auto_hpo.FULL_SUBMISSION, grid, pred)
    submission = _write_predictions(folder / "submission.csv", grid.loc[held], pred[held])
    study.tell(alternative, hpo._record_trial(folder, submission, default | {"IDLE": 1.2}, space))
    calls = []

    def launch(group, name, params, *, slot):
        calls.append(name)
        assert (group, params, slot) == ("trials", default, 0)
        folder = hpo.root / group / name
        pred = _pred(grid, 10)
        _write_predictions(folder / auto_hpo.FULL_SUBMISSION, grid, pred)
        return _write_predictions(folder / "submission.csv", grid.loc[held], pred[held])

    monkeypatch.setattr(hpo, "launch", launch)
    hpo.tune()
    hpo.tune()  # resume must reuse the completed retry
    hpo.best()
    assert calls == ["t_0002"]
    best = hpo.read("hpo_best.json")
    assert best["trial"] == best["default_trial"] == 2
    assert best["default_val_mae"] == pytest.approx(10)
    assert hpo.read("nested_transfer.json")["trial_numbers"] == [1, 2]


def test_default_nested_pipeline_with_leaderboard_compatibility(fair_cfg, fake_chronos, no_llm, monkeypatch):
    import pipeline

    cfg = fair_cfg(nested=True)
    assert cfg.pipeline.validation_mode == "nested_val260"
    cfg.pipeline.hpo_trials = 3
    cfg.agent.ablation_gate.nested_hpo_probe_trials = 2
    root = pipeline.run_pipeline(cfg)
    split, hpo, ev = root / "splits" / "val260", root / "hpo", root / "eval"
    assert verify_sealed_workspace(split)["origins"] == C.VAL260_ORIGINS
    assert no_llm == ["fair_base"]
    state = json.loads((root / "pipeline_state.json").read_text())
    assert state["stage"] == "done"
    assert tuple(state["stages"]) == pipeline.STAGES
    assert all(s["status"] == "done" for s in state["stages"].values())

    lineage = json.loads((hpo / "lineage_audit.json").read_text())
    transfer = json.loads((hpo / "nested_transfer.json").read_text())
    assert lineage["status"] == "verified" and set(transfer["folds"]) == {"F1", "F2", "F3"}
    assert all(fold["chosen_trial"] in range(3) for fold in transfer["folds"].values())
    check = json.loads((hpo / "check.json").read_text())
    assert set(check["truncation"]["origins"]) == {C.VAL260_START, C.VAL52_START, C.VAL52_END}
    assert check["val52_repro"] and check["causal_truncation"]
    assert check["val260_mae"] > 0 and check["transfer_score"] > 0

    best = json.loads((hpo / "hpo_best.json").read_text())
    spec = json.loads((hpo / "hpo_space.json").read_text())
    assert spec.keys() >= {"space", "default", "dropped_unused"}
    assert best.keys() >= {"default_val_mae", "val_mae", "trial", "finished", "failed", "params"}
    assert best["finished"] == 3
    scores = pd.read_csv(hpo / "hpo_trials.csv")
    assert scores["objective"].is_monotonic_increasing
    expected_origins = pd.date_range(C.VAL52_START, C.VAL52_END, freq="W-MON").strftime("%Y-%m-%d")
    expected_keys = {(date, target, horizon) for date in expected_origins for target in C.OIL_TARGETS
                     for horizon in range(1, C.HORIZON + 1)}
    for number in scores["trial"]:
        trial = hpo / "trials" / f"t_{number:04d}"
        full = pd.read_csv(trial / "submission_val260.csv")
        public = pd.read_csv(trial / "submission.csv")
        assert len(full) == C.VAL260_ROWS and len(public) == C.VAL52_ROWS
        assert set(public[nested_oos.KEY].itertuples(index=False, name=None)) == expected_keys
        pd.testing.assert_frame_equal(public, full.loc[full["origin_date"] >= C.VAL52_START].reset_index(drop=True))
        metrics = json.loads((trial / "metrics.json").read_text())
        assert metrics["objective"] == pytest.approx(scores.loc[scores["trial"] == number, "objective"].item())

    label = sealed_eval.leaderboard_label(root)
    match = re.match(r"HARF evolve (\S+) \(", label)
    assert match and match[1] == root.name
    assert label in pd.read_csv(fair_cfg.board)["model"].values
    with (DATA14 / "df.csv").open(newline="") as prices_file:
        panel = sorted(csv.DictReader(prices_file), key=lambda row: row["dt"])
    row_index = {row["dt"][:10]: i for i, row in enumerate(panel)}
    for number, recorded in ((best["trial"], best["val_mae"]), (0, best["default_val_mae"])):
        with (hpo / "trials" / f"t_{number:04d}" / "submission.csv").open(newline="") as submission:
            errors = [abs(float(row["pred_price"]) -
                          float(panel[row_index[row["origin_date"][:10]] + int(row["horizon"])][row["target"]]))
                      for row in csv.DictReader(submission)]
        assert len(errors) == 832 and abs(sum(errors) / len(errors) - recorded) <= 1e-6

    # In the deployment workspace, exercise the real read-only reader in addition to the portable checks.
    leader_path = Path("/home/t-lab01/myoil/harf/leader.py")
    if leader_path.is_file():
        module = importlib.util.spec_from_file_location("harf_leader", leader_path)
        leader = importlib.util.module_from_spec(module)
        module.loader.exec_module(leader)
        monkeypatch.setattr(leader, "RUNS", root.parent)
        truth = leader.val_truth(DATA14 / "df.csv")
        leader_metrics = leader.val_scores(label, truth)
        assert leader_metrics == pytest.approx(best["val52_metrics"], abs=1e-6)
        assert leader.tuned_solution(hpo, 160)

    audit = json.loads((ev / "fairness_audit.json").read_text())
    assert audit["validation_split"] == "val260"
    assert audit["lineage_audit"] == lineage and audit["nested_transfer"] == transfer
    assert "5 blocks, 3 nested folds" in audit["items"]["A_validation_and_tuning"]["validation"]
    assert [k[0] for k in audit["items"]] == list("ABCDEFG")
    report = (ev / "REPORT.md").read_text()
    for section in ("Pre-2023 Nested Walk-Forward Transfer Audit", "Lineage Arm Audit",
                    "Pre-2023 val52 vs Sealed eval168 Comparison"):
        assert f"## {section}" in report
