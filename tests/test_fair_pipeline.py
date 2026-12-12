"""The fair pipeline: nothing about the evaluation period reaches the search, every stage works end to end, and the
sealed evaluation opens once. No GPU, no LLM: Chronos-2 is replaced inside the solution runs (see `fake_chronos`)."""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import math
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.splits import build_val52_bundle, verify_sealed_workspace
from engine.validation.harf_validator import (
    _compute_volatile_pairs, check_harf_architecture_compliance, format_harf_metrics_summary,
    validate_harf_submission,
)
from engine.validation.hpo_contract import (
    ContractError, extract_hpo_contract, make_probe_values, render_with_params,
)
from harf_runtime import constants as C
from hpo import auto_hpo, sealed_eval
from hpo.solution_run import load_truth

DATA14 = ROOT / "harf_task" / "data14"
FAIR_SEED = ROOT / "harf_task" / "seed_harf_fair_baseline.py"
SUBMISSION = ["origin_date", "target", "horizon", "pred_price"]


@pytest.fixture(scope="session")
def val52(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("val52")
    build_val52_bundle(DATA14, out)
    return out


# =========================================================================== 1. nothing from the evaluation period

LEAKS = ("v367h5clean", "2026-03-02", "2026-03-16", "2026-02-16", "0f195409", "prone14", "711776ea", "4.145931", "18.697266",
         "28.360823", "7.418362")
PROMPT_LEAKS = ("2,688", "2688", "168", "2026", "2025", "2024", "eval168", "evaluation origins")
CLEAN_FILES = [
    "harf_task/description_fair.md", "harf_task/seed_harf_fair_baseline.py", "config/config.yaml",
    *sorted({"agents/tournament_agent.py", *(str(p.relative_to(ROOT)) for p in (ROOT / "agents").rglob("*.py"))}),
    "engine/ablation_gate.py", "engine/validation/harf_validator.py", "engine/validation/hpo_contract.py",
    "engine/agent_search.py", "engine/node_selection.py", "engine/evaluation.py",
]


@pytest.mark.parametrize("rel", CLEAN_FILES)
def test_no_evaluation_token_in_active_files(rel):
    text = (ROOT / rel).read_text(encoding="utf-8")
    forbidden = (*LEAKS, *PROMPT_LEAKS) if rel.startswith(("agents/", "harf_task/")) else LEAKS
    assert [t for t in forbidden if t in text] == []


def _rendered_prompts() -> str:
    """What the language models read: the constants are filled in, so checking the sources is not enough."""
    from agents import draft_agent, fusion_agent, tournament_agent
    from agents.planner import ESCALATION_INSTRUCTIONS
    from agents.prompts import harf_rules as R
    from agents.prompts.environment import get_prompt_environment
    from agents.prompts.impl_guideline import get_impl_guideline

    rules = [v for k, v in vars(R).items() if k.isupper()]
    rules += [v for k, v in vars(tournament_agent).items() if k.isupper()] + [fusion_agent.POST_MOONSHOT_INSTRUCTIONS]
    return "\n".join(map(str, [
        get_impl_guideline(), get_prompt_environment(), rules, R.guardrails(), fusion_agent.COMBINE_INSTRUCTIONS,
        ESCALATION_INSTRUCTIONS, draft_agent._SEED_ANCHORED_BRANCH_CHARTERS,
        (ROOT / "harf_task/description_fair.md").read_text(encoding="utf-8")]))


def test_rendered_prompts_describe_pre2023_nested_validation():
    text = _rendered_prompts()
    assert [t for t in (*LEAKS, *PROMPT_LEAKS) if t in text] == []
    for needed in (C.VAL260_START, C.VAL52_START, C.VAL52_END, "832", "4,160", "PARAMS", "HPO_SPACE",
                   "pre208", "B1..B5", "F1..F3", "3 to 12"):
        assert needed in text


def test_live_prompts_with_fair_seed_have_no_leaked_tokens():
    from agents import code_review_agent, tournament_agent
    from engine.search_node import SearchNode

    seed_code = FAIR_SEED.read_text(encoding="utf-8")
    task_desc = (ROOT / "harf_task" / "description_fair.md").read_text(encoding="utf-8")
    node = SearchNode(code=seed_code, stage="draft", id="fair_base", raw_mae=5.8)
    node._term_out = ["Final Validation Score: 3.9"]
    rendered = "\n".join([
        seed_code,
        tournament_agent._champion_md(node),
        str(code_review_agent.get_code_review_prompt(task_desc=task_desc, code=seed_code)),
    ])
    assert [t for t in (*LEAKS, *PROMPT_LEAKS) if t in rendered] == []


def test_metrics_summary_shows_only_the_validated_period(val52, tmp_path):
    sub = _submission(val52, tmp_path / "s.csv", 3.0)
    val = validate_harf_submission(submission_path=sub, data_dir=val52)
    for base in (None, val["metrics"]):
        val = validate_harf_submission(submission_path=sub, data_dir=val52, baseline_metrics=base)
        text = format_harf_metrics_summary(val["metrics"], baseline_metrics=base, search_score=3.0)
        assert [t for t in (*LEAKS, "2026", "2023") if t in text] == []
        assert "Top Volatile Validation Origins" in text
    assert "HARD MAX" in text and "seed" in text


# =========================================================================== 2. the physical split

def test_bundle_is_cut_at_the_first_evaluation_origin(val52):
    df, folds = pd.read_csv(val52 / "df.csv"), pd.read_csv(val52 / "fold_table.csv")
    assert df["dt"].max() == C.VAL_FIRST_EVAL and len(df) == 626
    assert set(df.columns) == {"dt", *C.ALLOWED_VARIABLES}
    assert len(folds) == C.VAL52_ORIGINS == 52
    assert (folds["origin_dt"].iloc[0], folds["origin_dt"].iloc[-1]) == (C.VAL52_START, C.VAL52_END)
    assert list(folds.columns) == list(pd.read_csv(DATA14 / "fold_table.csv", nrows=0).columns)
    assert len(pd.read_csv(val52 / "fold_val2.csv")) == 2
    # the kept rows are the source's, unchanged, and every origin's four targets are inside them
    assert (DATA14 / "df.csv").read_text().startswith((val52 / "df.csv").read_text())
    assert int(folds["origin_idx"].iloc[-1]) + C.HORIZON == len(df) - 1
    # the first evaluation origin comes after the last validation origin
    assert pd.read_csv(DATA14 / "fold_table.csv")["origin_dt"].iloc[0] > folds["origin_dt"].iloc[-1]


def test_rebuilding_the_bundle_changes_nothing(val52, tmp_path):
    assert build_val52_bundle(DATA14, tmp_path) == json.loads((val52 / "manifest.json").read_text())
    assert (tmp_path / "df.csv").read_bytes() == (val52 / "df.csv").read_bytes()


def test_seal_check_refuses_evaluation_data(val52, tmp_path):
    assert verify_sealed_workspace(val52)["max_dt"] == C.VAL_FIRST_EVAL
    with pytest.raises(RuntimeError, match="SEAL"):
        verify_sealed_workspace(DATA14)
    for name, broken in (("df.csv", DATA14 / "df.csv"), ("fold_table.csv", DATA14 / "fold_table.csv")):
        folder = tmp_path / name
        shutil.copytree(val52, folder)
        shutil.copyfile(broken, folder / name)
        with pytest.raises(RuntimeError, match="SEAL BROKEN"):
            verify_sealed_workspace(folder)
    extra = tmp_path / "extra"
    shutil.copytree(val52, extra)
    shutil.copyfile(DATA14 / "df.csv", extra / "df_full.csv")
    with pytest.raises(RuntimeError, match="unexpected files"):
        verify_sealed_workspace(extra)


def test_workspace_input_is_sealed(val52, tmp_path):
    from config import prep_agent_workspace

    cfg = OmegaConf.create({"workspace_dir": str(tmp_path / "ws"), "data_dir": str(val52), "copy_data": False,
                            "preprocess_data": False, "resume_run": None, "pipeline": {"fair_val52_only": True}})
    cfg = SimpleNamespace(**{**cfg, "workspace_dir": tmp_path / "ws", "data_dir": val52, "pipeline": cfg.pipeline})
    prep_agent_workspace(cfg)
    prep_agent_workspace(cfg)  # continuing a run in place prepares it again
    assert sorted(p.name for p in (tmp_path / "ws" / "input").iterdir()) == ["df.csv", "fold_table.csv"]
    cfg.workspace_dir, cfg.data_dir = tmp_path / "leaky", DATA14
    with pytest.raises(RuntimeError, match="SEAL BROKEN"):
        prep_agent_workspace(cfg)


# =========================================================================== 3. PARAMS + HPO_SPACE contract

CONTRACT = '''PARAMS = {
    "HISTORY_LENGTH": 16,
    "FIXED_K": 3,
    "RATE": 0.01,
    "BAND": (0.6, 0.8),
    "MODE": "mean",
}
HPO_SPACE = {
    "HISTORY_LENGTH": {"kind": "cat", "choices": [8, 16, 96]},
    "FIXED_K": {"kind": "int", "low": 1, "high": 10},
    "RATE": {"kind": "logfloat", "low": 0.001, "high": 0.1},
    "BAND": {"kind": "band", "low": [0.5, 0.8], "width": [0.05, 0.25], "high_max": 0.99},
    "MODE": {"kind": "cat", "choices": ["mean", "median"]},
}
K = PARAMS["FIXED_K"]


def f():
    return PARAMS["HISTORY_LENGTH"], K, PARAMS.get("RATE"), PARAMS["BAND"], PARAMS["MODE"]
'''


def _violations(old: str, new: str, code: str = CONTRACT) -> str:
    assert old in code
    return "\n".join(extract_hpo_contract(code.replace(old, new, 1))[2])


def test_seed_and_sample_follow_the_contract():
    params, space, violations = extract_hpo_contract(FAIR_SEED.read_text())
    assert violations == [] and set(params) == set(space) and len(space) == 8
    assert check_harf_architecture_compliance(FAIR_SEED.read_text()) == (True, [])
    assert extract_hpo_contract(CONTRACT)[2] == []


@pytest.mark.parametrize("old, new, message", [
    ('HPO_SPACE = {', 'SPACE = {', "Missing module-level `HPO_SPACE"),
    ('    "FIXED_K": 3,', '    "FIXED_K": int(3),', "pure literal"),
    ('    "FIXED_K": 3,', '    "FIXED_K": 11,', "outside its search space"),
    ('    "FIXED_K": 3,', '    "FIXED_K": True,', "outside its search space"),
    ('"choices": [8, 16, 96]', '"choices": [8, 32, 96]', "outside its search space"),
    ('"choices": [8, 16, 96]', '"choices": [16]', "at least 2 choices"),
    ('"choices": [8, 16, 96]', '"choices": [16, 16]', "distinct"),
    ('"choices": [8, 16, 96]', '"choices": [2, 16]', r"integers in [4, 96]"),
    ('"choices": [8, 16, 96]', '"choices": [16, 104]', r"integers in [4, 96]"),
    ('"low": 1, "high": 10', '"low": 10, "high": 1', "low < high"),
    ('"low": 0.001', '"low": 0.0', "low > 0"),
    ('(0.6, 0.8)', '(0.6, 0.99)', "outside its search space"),
    ('"kind": "int"', '"kind": "integer"', "kind in"),
    ('    "FIXED_K": {"kind": "int", "low": 1, "high": 10},\n', '', "core tuning axis"),
    ('K = PARAMS["FIXED_K"]', 'K = PARAMS["FIXED_K"]\nPOINT_DECAY = 0.9', "core tuning axis"),
    ('K = PARAMS["FIXED_K"]', 'K = 5\nN = PARAMS["FIXED_K"]', "core tuning axis"),
    ('    "FIXED_K": 3,', '    "FIXED_K": 3,\n    "DUMMY": 1,', "never used"),
    ('PARAMS["HISTORY_LENGTH"], K,', 'PARAMS["HISTORY_LENGTH"],', "never used"),
    ('PARAMS["MODE"]', 'PARAMS["MOOD"]', "not declared"),
    ('def f():', 'def f():\n    PARAMS["FIXED_K"] = 5', "must not be modified"),
    ('def f():', 'def f():\n    PARAMS.update(FIXED_K=5)', "must not be modified"),
    ('def f():', 'PARAMS = {}\n\n\ndef f():', "exactly once"),
])
def test_contract_violations(old, new, message):
    assert message in _violations(old, new)


def test_contract_needs_a_context_axis_and_3_to_12_parameters():
    code = CONTRACT.replace("HISTORY_LENGTH", "SOMETHING")
    assert "context-length axis" in "\n".join(extract_hpo_contract(code)[2])

    def many(n: int) -> str:
        names = ["HISTORY_LENGTH", *(f"P{i}" for i in range(1, n))]
        return ("PARAMS = {" + ", ".join(f'"{k}": 16' for k in names) + "}\nHPO_SPACE = {"
                + ", ".join(f'"{k}": {{"kind": "int", "low": 4, "high": 32}}' for k in names) + "}\n"
                + "x = [" + ", ".join(f'PARAMS["{k}"]' for k in names) + "]\nprint(x)\n")

    assert all(extract_hpo_contract(many(n))[2] == [] for n in (3, 12))
    assert all("must have 3 to 12" in extract_hpo_contract(many(n))[2][0] for n in (2, 13))


@pytest.mark.parametrize("line", [
    'raw = pd.read_csv("/home/t-lab01/oil_evolve/MLEvolve/harf_task/data14/df.csv")',
    'raw = pd.read_csv("../../harf_task/" + "data" + "14/df.csv")',
    'raw = open("input/df.csv").read()',
    'raw = open(chr(47) + "x").read()',
    'raw = Path("input").resolve().parents[2]\nraw = list(raw.rglob("*.csv"))',
    'raw = np.loadtxt(name)',
    'import importlib',
    'import requests',
    'raw = __import__("os")',
    'raw = eval("1")',
    'raw = __file__',
    'os.environ["HARF_INPUT_DIR"] = "x"',
])
def test_path_escape_is_rejected(line):
    code = FAIR_SEED.read_text().replace("import time\n", f"import os\nimport time\nfrom pathlib import Path\n{line}\n", 1)
    ok, violations = check_harf_architecture_compliance(code)
    assert not ok and any("Path escape" in v or "Forbidden package" in v for v in violations), violations


def test_render_rewrites_only_the_params_literal():
    for code in (FAIR_SEED.read_text(), CONTRACT, "# 유가\n" + CONTRACT.replace('"MODE"', '"MÖDE"')):
        params = extract_hpo_contract(code)[0]
        same = render_with_params(code, params)
        assert ast.dump(ast.parse(same)) == ast.dump(ast.parse(code))
        changed = render_with_params(code, {"FIXED_K": 7})
        assert extract_hpo_contract(changed)[0] == {**params, "FIXED_K": 7} and extract_hpo_contract(changed)[2] == []
        start = code.index("PARAMS = {")
        end = code.index("}", start) + 1
        assert changed.startswith(code[:start]) and changed.endswith(code[end:])
    # values that went through JSON: a band comes back as a list, numpy scalars as numbers
    params = extract_hpo_contract(render_with_params(CONTRACT, {"BAND": [0.5, 0.7], "RATE": np.float64(0.02)}))[0]
    assert params["BAND"] == (0.5, 0.7) and params["RATE"] == 0.02
    with pytest.raises(ContractError, match="unknown parameters"):
        render_with_params(CONTRACT, {"NEW": 1})


def test_probe_values_differ_and_stay_in_range():
    for code in (FAIR_SEED.read_text(), CONTRACT):
        params, space, _ = extract_hpo_contract(code)
        probes = make_probe_values(params, space)
        assert set(probes) == set(space) and probes == make_probe_values(params, space)
        for k, v in probes.items():
            assert v != params[k]
            assert extract_hpo_contract(render_with_params(code, {k: v}))[2] == [], (k, v)


def test_band_and_optuna_coordinates_round_trip():
    params, space, _ = extract_hpo_contract(CONTRACT)
    coords = auto_hpo.to_coordinates(params, space)
    assert coords["BAND__LOW"] == 0.6 and coords["BAND__WIDTH"] == pytest.approx(0.2)
    assert set(coords) == set(auto_hpo.coordinates(space))
    assert auto_hpo.from_coordinates(coords, space) == params
    wide = auto_hpo.from_coordinates({**coords, "BAND__LOW": 0.8, "BAND__WIDTH": 0.25}, space)
    assert wide["BAND"] == (0.74, 0.99)  # shift the low coordinate to preserve the sampled width
    hits = auto_hpo.boundary_hits({**params, "FIXED_K": 10, "HISTORY_LENGTH": 8, "MODE": "median"}, space)
    assert [(h["param"], h["bound"]) for h in hits] == [("HISTORY_LENGTH", "low"), ("FIXED_K", "high")]


def test_tight_band_coordinates_and_activity_probe_are_feasible():
    spec = {"kind": "band", "low": [0.1, 0.94], "width": [0.15, 0.35], "high_max": 1.0}
    params, space = {"BAND": (0.15, 0.31)}, {"BAND": spec}
    values = [auto_hpo.from_coordinates({"BAND__LOW": 0.94, "BAND__WIDTH": width}, space)["BAND"]
              for width in (0.01, 0.15, 0.35, 0.5)]
    values.append(make_probe_values(params, space)["BAND"])
    for lo, hi in values:
        assert spec["low"][0] <= lo <= spec["low"][1]
        assert spec["width"][0] - 1e-10 <= hi - lo <= spec["width"][1] + 1e-10
        assert hi <= spec["high_max"]


@pytest.mark.parametrize("kind", ["[]", "{}"])
def test_unhashable_hpo_kind_is_a_contract_violation(kind):
    code = CONTRACT.replace('"kind": "band"', f'"kind": {kind}')
    assert any("spec must be a dict with kind" in msg for msg in extract_hpo_contract(code)[2])


def test_fair_seed_builds_inputs_for_every_context_length(val52, monkeypatch):
    """The longest context still leaves analog windows at the first validation origin (no GPU: inputs only)."""
    import harf_runtime

    monkeypatch.chdir(val52.parent)
    monkeypatch.setattr(harf_runtime, "resolve_input_dir", lambda: val52)
    for length in (8, 96):
        code = render_with_params(FAIR_SEED.read_text(), {"HISTORY_LENGTH": length})
        module = {"__name__": f"seed_{length}"}
        sys.modules[module["__name__"]] = SimpleNamespace(__dict__=module)  # dataclasses look their module up
        shapes = []

        def fake_run(build_inputs, folds, quantile):
            assert int(folds["origin_idx"].iloc[0]) == 570
            context, future = build_inputs(570)
            shapes.append((len(context), len(future)))
            raise StopIteration

        monkeypatch.setattr(harf_runtime, "run_origins", fake_run)
        exec(compile(code, "seed.py", "exec"), module)
        with pytest.raises(StopIteration):
            module["main"]()
        assert shapes == [(3 * (length + 4) + length, 4)]


# =========================================================================== 4. the volatile boundary

def test_volatile_pairs_are_the_same_with_strictly_confirmed_returns():
    data = pd.read_csv(DATA14 / "df.csv")
    origins = set(pd.read_csv(DATA14 / "fold_table.csv")["origin_dt"].astype(str).str[:10])
    dates = data["dt"].astype(str).str[:10]
    assert int((dates.shift(-4) <= C.VAL_FIRST_EVAL).sum()) == 622 and int((dates < C.EVAL_START).sum()) == 625
    found = {}
    for strict in (True, False):
        pairs, thresholds = _compute_volatile_pairs(data, strict_confirmed=strict)
        found[strict] = {p for p in pairs if p[0] in origins}
        assert len(thresholds) == 4
    assert found[True] == found[False] and len(found[True]) == 31
    assert len({o for o, _ in found[True]}) == 10
    truth = load_truth(DATA14 / "df.csv", DATA14 / "fold_table.csv")
    flags, check = sealed_eval.volatile_flags(data, truth)
    assert flags.sum() == check["rows"] == 124 and check["identical"]


def test_val52_thresholds_use_nothing_after_the_first_validation_origin(val52):
    data = pd.read_csv(val52 / "df.csv")
    pairs, thresholds = _compute_volatile_pairs(data, boundary_date=C.VAL52_START)
    dates = data["dt"].astype(str).str[:10]
    past = data[dates <= C.VAL52_START]
    for t in C.OIL_TARGETS:
        logs = np.log(past[t].to_numpy(float))
        assert thresholds[t] == float(np.quantile(np.abs(logs[4:] - logs[:-4]), 0.90))
    assert pairs and min(o for o, _ in pairs) >= C.VAL52_START
    changed = data.copy()  # different prices after the boundary, same thresholds
    changed.loc[dates > C.VAL52_START, list(C.OIL_TARGETS)] *= 1.5
    assert _compute_volatile_pairs(changed, boundary_date=C.VAL52_START)[1] == thresholds


# =========================================================================== 5. the seed's metrics are the guardrails

def _submission(data_dir: Path, path: Path, error) -> Path:
    """Predictions off by `error` (a number, or one per row) from the actual price."""
    truth = load_truth(data_dir / "df.csv", data_dir / "fold_table.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    truth.assign(pred_price=truth["actual_price"] + error)[SUBMISSION].to_csv(path, index=False)
    return path


@pytest.fixture
def agent(val52, tmp_path):
    """As much of AgentSearch as judging a node takes."""
    from engine.agent_search import AgentSearch

    ws = tmp_path / "run" / "workspace"
    ws.mkdir(parents=True)
    shutil.copytree(val52, ws / "input")
    a = AgentSearch.__new__(AgentSearch)
    a.cfg = SimpleNamespace(workspace_dir=ws, log_dir=tmp_path / "run" / "logs", data_dir=val52,
                            pipeline=SimpleNamespace(require_hpo_contract=True))
    a.baseline_metrics = None
    import threading
    a._baseline_lock = threading.Lock()
    return a


def _judged(agent, name, error, code=None):
    from agents.result_parse_agent import _validate_format_with_retry
    from engine.search_node import SearchNode

    _submission(agent.cfg.workspace_dir / "input", agent.cfg.workspace_dir / "submission" / f"submission_{name}.csv",
                error)
    node = SearchNode(code=code or FAIR_SEED.read_text(), stage="draft", id=name, analysis="")
    node._term_out = []
    _validate_format_with_retry(agent, node)
    return node


def test_first_valid_node_sets_the_guardrails(agent, val52):
    from engine import baseline_val52

    truth = load_truth(val52 / "df.csv", val52 / "fold_table.csv")
    pairs, _ = _compute_volatile_pairs(pd.read_csv(val52 / "df.csv"), boundary_date=C.VAL52_START)
    volatile = np.array([(o, t) in pairs for o, t in zip(truth["origin_date"], truth["target"])])
    assert volatile.any() and not volatile.all()

    broken = _judged(agent, "broken", 4.0, code="x = 1\n")
    assert broken.is_valid is False and agent.baseline_metrics is None

    seed = _judged(agent, "fair_base", 4.0)
    assert seed.feasible and seed.raw_mae == seed.search_score == pytest.approx(4.0)
    assert agent.baseline_metrics["mae_all"] == pytest.approx(4.0) and "(seed: this value is the baseline)" in seed.term_out
    node_id, saved = baseline_val52.load(agent.cfg.log_dir)
    assert node_id == "fair_base" and saved == agent.baseline_metrics

    better = _judged(agent, "better", 3.5)
    assert better.feasible and better.search_score == pytest.approx(3.5) and "delta=-0.500000" in better.term_out
    calm_only = _judged(agent, "calm_only", np.where(volatile, 4.2, 1.0))  # lower MAE, worse on shocks
    assert calm_only.is_valid and not calm_only.feasible and calm_only.raw_mae < 2
    assert calm_only.search_score > calm_only.raw_mae and "Volatile MAE exceeded limit" in calm_only.term_out
    spiky = _judged(agent, "spiky", np.where(np.arange(len(truth)) == int(np.flatnonzero(~volatile)[0]), 200.0, 3.9))
    assert not spiky.feasible and "Full RMSE exceeded limit" in spiky.term_out
    assert agent.baseline_metrics == saved  # still the seed's


def test_leakage_audit_threshold_is_relative_to_the_seed():
    from agents.triggers import should_check_data_leakage
    from utils.metric import MetricValue

    acfg = SimpleNamespace(leakage_min_ratio=0.75, leakage_audit_on_new_best=False)
    def node(mae):
        return SimpleNamespace(id="n", metric=MetricValue(mae, maximize=False), raw_mae=mae, is_duplicate=False)

    a = SimpleNamespace(acfg=acfg, metric_maximize=False, baseline_metrics=None)
    assert not should_check_data_leakage(a, node(0.1))  # no seed yet
    a.baseline_metrics = {"mae_all": 4.0}
    assert should_check_data_leakage(a, node(2.9)) and not should_check_data_leakage(a, node(3.1))


def test_only_fair_runs_can_be_resumed(val52, tmp_path):
    import run
    from engine import baseline_val52

    cfg = SimpleNamespace(pipeline=SimpleNamespace(fair_val52_only=True), data_dir=val52)
    old = tmp_path / "old"
    (old / "logs").mkdir(parents=True)
    with pytest.raises(ValueError, match="not a fair val52 run"):
        run.check_fair_resume(cfg, old)
    baseline_val52.save(old / "logs", "fair_base", {"mae_all": 4.0, "note": "x", "flag": True})
    shutil.copytree(val52, old / "splits" / "val52")
    run.check_fair_resume(cfg, old)
    a = SimpleNamespace(baseline_metrics=None)
    cfg.log_dir = tmp_path / "new" / "logs"
    run.restore_baseline(a, cfg, old, logging.getLogger("test"))
    assert a.baseline_metrics == {"mae_all": 4.0} and baseline_val52.load(cfg.log_dir)[0] == "fair_base"
    manifest = old / "splits" / "val52" / "manifest.json"
    manifest.write_text(manifest.read_text().replace("2023-01-02", "2023-01-09"))
    with pytest.raises(ValueError, match="differs"):
        run.check_fair_resume(cfg, old)


# =========================================================================== 6. seal lock, leaderboard, bootstrap

MEASURES = list(sealed_eval.MEASURES)


def _board(path: Path) -> Path:
    rows = [("A, quoted", 1, 3.5, 45.0, 17.0, 704.0, 2.9, 13.9, "True"), ("B", 10, 4.2, 63.0, 21.6, 976.0, 3.4, 19.4, ""),
            ("C", 1, 4.0, 74.3, 23.9, 1293.303113914421, 3.0, 15.3, "")]
    board = pd.DataFrame(rows, columns=["model", "n", *MEASURES, "feasible"])
    board.insert(1, "tuned_pre2023_val", ["o", "o", "x"])
    for m in MEASURES:
        board[f"rank_{m}"] = 1
    board["mean_rank"] = 1.0
    path.parent.mkdir(parents=True, exist_ok=True)
    board.to_csv(path, index=False)
    return path


def test_seal_opens_once(tmp_path):
    lock = tmp_path / "eval" / "seal_lock.json"
    me = {"source_sha256": "a", "best_params_sha256": "b", "eval_data_sha256": "c"}
    first = sealed_eval.open_seal(lock, me, {"run": "r"})
    assert sealed_eval.open_seal(lock, me) == first  # the same candidate may be run again
    for key in me:
        with pytest.raises(sealed_eval.SealError, match=key):
            sealed_eval.open_seal(lock, {**me, key: "other"})
    assert json.loads(lock.read_text()) == first


def test_leaderboard_update(tmp_path):
    path = _board(tmp_path / "lb" / "leaderboard.csv")
    columns = list(pd.read_csv(path).columns)
    label = sealed_eval.leaderboard_label(tmp_path / "20261211_000000_harf_x")
    assert label == "HARF evolve 20261211_000000_harf_x (val52-evolved + HPO, sealed eval)"
    scores = dict(zip(MEASURES, (3.8, 45.0, 18.0, 800.0, 2.8, 20.0)))
    board = sealed_eval.update_leaderboard(path, label, scores, False, tmp_path / "eval" / "snapshot.csv")

    saved = pd.read_csv(path, float_precision="round_trip")
    assert (tmp_path / "eval" / "snapshot.csv").read_bytes() == path.read_bytes()
    assert list(saved["model"]) == list(board["model"]) and set(saved["model"]) == {"A, quoted", "B", "C", label}
    ours = saved.set_index("model").loc[label]
    assert [ours[m] for m in MEASURES] == list(scores.values()) and ours["n"] == 1
    for m in MEASURES:  # 1 + the number of strictly better rows: ties share the smaller rank
        assert list(saved[f"rank_{m}"]) == [1 + int((saved[m] < v).sum()) for v in saved[m]]
    assert ours["rank_MSE_full"] == saved.set_index("model").loc["A, quoted", "rank_MSE_full"] == 1
    np.testing.assert_allclose(saved["mean_rank"], saved[[f"rank_{m}" for m in MEASURES]].mean(axis=1))
    assert saved["mean_rank"].is_monotonic_increasing
    old = saved.set_index("model")
    assert old.loc["C", "MSE_volatile"] == 1293.303113914421 and pd.isna(old.loc["B", "feasible"])
    assert list(saved.columns) == columns and ours["tuned_pre2023_val"] == "o"
    assert list(old.loc[["A, quoted", "B", "C"], "tuned_pre2023_val"]) == ["o", "o", "x"]
    assert sorted(p.name for p in path.parent.iterdir()) == ["leaderboard.csv"]  # no backups/

    sealed_eval.update_leaderboard(path, label, scores, False)  # same result: nothing to do
    assert len(pd.read_csv(path)) == 4
    sealed_eval.update_leaderboard(path, label, {**scores, "MAE_full": 1.0}, True)  # replaced, not added
    again = pd.read_csv(path).set_index("model")
    assert len(again) == 4 and again.loc[label, "MAE_full"] == 1.0 and again.loc[label, "rank_MAE_full"] == 1
    assert not [p for p in path.parent.iterdir() if p.name.endswith(".tmp")]


def test_leaderboard_of_another_shape_is_left_alone(tmp_path):
    path = tmp_path / "lb.csv"
    path.write_text("model,score\nA,1\n")
    with pytest.raises(ValueError, match="unexpected columns"):
        sealed_eval.update_leaderboard(path, "x", {}, True)
    assert path.read_text() == "model,score\nA,1\n" and list(tmp_path.iterdir()) == [path]


def test_smoke_runs_never_reach_the_real_leaderboard(tmp_path, monkeypatch):
    run_dir, real = tmp_path / "smoke", _board(tmp_path / "real.csv")
    (run_dir / "eval").mkdir(parents=True)
    (run_dir / auto_hpo.SMOKE_MARKER).write_text("{}")
    (run_dir / "eval" / "metrics.json").write_text(json.dumps({"metrics": dict.fromkeys(MEASURES, 1.0), "feasible": True}))
    monkeypatch.setattr(sealed_eval, "REAL_LEADERBOARD", real)
    before = real.read_bytes()
    with pytest.raises(RuntimeError, match="smoke run"):
        sealed_eval.publish_to(run_dir, real)
    assert real.read_bytes() == before
    sealed_eval.publish_to(run_dir, _board(tmp_path / "copy.csv"))


def test_bootstrap_and_seed_wins():
    n = 60
    volatile = np.zeros(n * 16, bool)
    volatile[:64] = True
    rng = np.random.default_rng(0)
    ours = rng.normal(0, 1, n * 16)
    baselines = {"worse": np.stack([ours * 2, ours * 3]), "same": ours[None, :]}
    ci = sealed_eval.paired_bootstrap(ours, baselines, volatile, draws=500)
    pd.testing.assert_frame_equal(ci, sealed_eval.paired_bootstrap(ours, baselines, volatile, draws=500))
    assert set(ci["block_weeks"]) == {4, 8, 12} and set(ci["metric"]) == set(MEASURES) and len(ci) == 2 * 6 * 3
    worse, same = ci[ci["model"] == "worse"], ci[ci["model"] == "same"]
    assert (worse["ci_low"] > 0).all() and (worse["p_not_better"] == 0).all()
    full = worse[(worse["metric"] == "MAE_full")].iloc[0]
    assert full["delta"] == pytest.approx(1.5 * np.abs(ours).mean()) and full["ci_low"] < full["delta"] < full["ci_high"]
    assert (same[["delta", "ci_low", "ci_high"]] == 0).all().all()
    assert (ci.loc[ci["metric"].str.endswith("volatile"), "valid_draws"] <= 500).all()
    calm_only = sealed_eval.paired_bootstrap(ours[64:], {"worse": baselines["worse"][:, 64:]}, volatile[64:], draws=100)
    assert set(calm_only["metric"]) == {"MAE_full", "MSE_full", "MAE_stable", "MSE_stable"}
    wins = sealed_eval.seed_wins(ours, baselines, volatile).set_index(["model", "metric"])
    assert wins.loc[("worse", "MAE_full"), "ours_wins"] == 2 and wins.loc[("same", "MAE_full"), "ours_wins"] == 0


def test_subperiods_split_at_the_chronos_release():
    truth = load_truth(DATA14 / "df.csv", DATA14 / "fold_table.csv")
    sub = sealed_eval.subperiods({"m": np.ones(len(truth))}, truth, np.zeros(len(truth), bool))
    assert list(sub["origins"]) == [148, 20] and list(sub["first_origin"]) == ["2023-01-02", "2025-11-03"]


def test_yearly_table_shows_where_the_gain_comes_from(tmp_path):
    truth = load_truth(DATA14 / "df.csv", DATA14 / "fold_table.csv")
    year = truth["origin_date"].str[:4].to_numpy()
    ours = np.ones(len(truth))
    concentrated = np.where(year == "2025", 3.0, 1.0)              # ours only wins in 2025
    everywhere = np.stack([np.full(len(truth), 1.5), np.full(len(truth), -2.5)])  # two seeds, 2.0 on average
    volatile = np.zeros(len(truth), bool)
    volatile[:4] = True
    frame = sealed_eval.yearly({sealed_eval.OURS: ours, "lucky": concentrated, "solid": everywhere}, truth, volatile)
    assert sorted(set(frame["year"])) == ["2023", "2024", "2025", "2026"] and len(frame) == 4 * 3
    mine = frame[frame["model"] == sealed_eval.OURS]
    assert mine["origins"].sum() == 168 and mine["volatile_rows"].tolist() == [4, 0, 0, 0]
    assert mine["MAE_gain"].isna().all() and mine["MAE_volatile"].isna().tolist() == [False, True, True, True]
    lucky = frame[frame["model"] == "lucky"].set_index("year")
    assert lucky["MAE_gain"].to_dict() == {"2023": 0.0, "2024": 0.0, "2025": 2.0, "2026": 0.0}
    assert lucky["gain_part"].idxmax() == "2025" and lucky["gain_part"].drop("2025").eq(0.0).all()
    assert lucky["gain_part"].sum() == pytest.approx(concentrated.mean() - 1.0)
    solid = frame[frame["model"] == "solid"]
    assert (solid["MAE_gain"] == 1.0).all() and solid["gain_part"].sum() == pytest.approx(1.0)
    assert (solid["gain_part"] < 0.4).all()
    worse = sealed_eval.yearly({sealed_eval.OURS: ours * 2, "better": ours}, truth, volatile)
    worse = worse[worse["model"] == "better"]
    assert (worse["MAE_gain"] == -1.0).all() and worse["gain_part"].sum() == pytest.approx(-1.0)


def test_audit_reports_cli_isolation_and_copes_without_it(tmp_path):
    read = lambda mode: sealed_eval.cli_isolation(tmp_path, mode)  # noqa: E731
    # a run that started before logs/cli_isolation.json existed
    assert read("claude")["status"].startswith("not recorded") and not read("claude")["could_read_local_files"]
    assert read("mixed") == {"status": "not recorded", "recorded": False, "could_read_local_files": True,
                             "agentic_shell_disabled": None, "backends": {}, "limits": []}
    path = tmp_path / "logs" / "cli_isolation.json"
    path.parent.mkdir()
    path.write_text("{ truncated")
    assert read("mixed")["status"] == "not recorded"
    info = {"isolated": True, "agentic_shell_disabled": True, "probed": True, "from_step": 0, "backends": {
        "agy": {"isolated": True, "flags": ["--sandbox"], "probe": {"result": "blocked"}, "limit": "web search"}}}
    path.write_text(json.dumps(info))
    got = read("mixed")
    assert got["status"] == "verified by probe" and not got["could_read_local_files"] and got["limits"] == ["web search"]
    assert got["backends"]["agy"]["probe"] == "blocked"
    for change, status, could in (({"probed": False}, "configured, not probed", False),
                                  ({"from_step": 7}, "only from step 7 on", True),
                                  ({"isolated": False}, "NOT isolated", True)):
        path.write_text(json.dumps(info | change))
        assert (read("mixed")["status"], read("mixed")["could_read_local_files"]) == (status, could)


def test_fair_pipeline_refuses_agentic_roles_and_leaks(fair_cfg, monkeypatch):
    import pipeline
    from llm import cli_backend

    cfg = fair_cfg("log_dir=runs", "workspace_dir=runs")
    OmegaConf.update(cfg, "agent.models.fusion.sub", {"model": "gpt-6.2-astra"})
    with pytest.raises(ValueError, match="remove `sub:` from fusion"):
        pipeline._checked(cfg)
    cfg = fair_cfg()
    leak = {"backends": {"agy": {"isolated": False, "probe": {"result": "LEAKED"}}}}
    monkeypatch.setattr(cli_backend, "verify_cli_isolation", lambda cfg: leak)
    with pytest.raises(RuntimeError, match="agy read a local test file"):
        pipeline.record_cli_isolation(cfg)
    assert not (Path(cfg.log_dir) / "cli_isolation.json").exists()


def test_missing_baselines_are_skipped_with_a_warning(tmp_path):
    truth = load_truth(DATA14 / "df.csv", DATA14 / "fold_table.csv")
    _fake_baselines(tmp_path, truth)
    found, warnings = sealed_eval.load_baselines(tmp_path, truth)
    assert {m: len(e) for m, e in found.items()} == {"GRU": 2, "AutoETS": 1, "HARF tuned (f_HARF_a)": 1}
    np.testing.assert_allclose(found["GRU"][0], 5.0)
    assert any("TimeXer" in w for w in warnings) and any("AutoARIMA" in w for w in warnings)
    broken = tmp_path / "stat_baselines" / "AutoARIMA_submission.csv"
    truth.iloc[:-1].assign(pred_price=1.0)[SUBMISSION].to_csv(broken, index=False)
    found, warnings = sealed_eval.load_baselines(tmp_path, truth)
    assert "AutoARIMA" not in found and any("skipped" in w for w in warnings)


def test_leaderboard_baseline_files_give_the_leaderboard_scores():
    """Read-only check on this machine's files: the scoring here is the one the leaderboard was made with."""
    if not sealed_eval.REAL_LEADERBOARD.is_file():
        pytest.skip("no leaderboard on this machine")
    truth = load_truth(DATA14 / "df.csv", DATA14 / "fold_table.csv")
    flags, _ = sealed_eval.volatile_flags(pd.read_csv(DATA14 / "df.csv"), truth)
    found, warnings = sealed_eval.load_baselines(sealed_eval.MYOIL_OUT, truth)
    if warnings:
        pytest.skip(f"baselines missing: {warnings}")
    board = pd.read_csv(sealed_eval.REAL_LEADERBOARD).set_index("model")
    for model, errors in found.items():
        rows = board[board.index.str.startswith(model)]
        if len(rows):
            np.testing.assert_allclose([sealed_eval.score_row(errors, flags)[m] for m in MEASURES],
                                       rows.iloc[0][MEASURES].to_numpy(float), rtol=1e-9)
    assert {"GRU", "iTransformer", "TimeXer", "AutoARIMA", "AutoETS", "HARF tuned (wide search)"} <= set(found)


def _fake_baselines(out: Path, truth: pd.DataFrame) -> Path:
    """A myoil/harf/out with a few of the baselines."""
    def write(rel: str, error: float, extra: list[str]):
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        truth.assign(pred_price=truth["actual_price"] + error)[[*SUBMISSION, *extra]].to_csv(out / rel, index=False)

    for seed, error in ((1, 5.0), (2, 9.0)):
        write(f"baseline_hpo_v3/final/f_GRU_seed{seed}/predictions.csv", error, ["origin_price", "actual_price"])
    write("stat_baselines/AutoETS_submission.csv", 6.0, [])
    write("harf_hpo/final/f_HARF_a/predictions.csv", 4.5, ["origin_price", "actual_price"])
    return out


# =========================================================================== 7. end to end, without Chronos-2 or LLMs

# A solution that follows every rule but is cheap: its "context" is one row, which the fake Chronos-2 repeats.
MINI = '''"""Mini solution."""
import time

import numpy as np
import pandas as pd

from harf_runtime import OIL_TARGETS, finish, load_data, run_origins

PARAMS = {"HISTORY_LENGTH": 16, "FIXED_K": 8, "POINT_DECAY": 0.9, "IDLE": 1.0, "BAND": (0.6, 0.8)}
HPO_SPACE = {
    "HISTORY_LENGTH": {"kind": "cat", "choices": [8, 16, 32]},
    "FIXED_K": {"kind": "int", "low": 1, "high": 12},
    "POINT_DECAY": {"kind": "float", "low": 0.5, "high": 1.0},
    "IDLE": {"kind": "float", "low": 0.5, "high": 2.0},
    "BAND": {"kind": "band", "low": [0.5, 0.7], "width": [0.1, 0.3], "high_max": 0.99},
}
PRICES = None


def build_inputs(origin_idx):
    length, idle = PARAMS["HISTORY_LENGTH"], PARAMS["IDLE"]
    past = PRICES[origin_idx - length + 1 : origin_idx + 1]
    w = PARAMS["POINT_DECAY"] ** np.arange(length)[::-1]
    level = (past * w[:, None]).sum(axis=0) / w.sum()
    lo, hi = PARAMS["BAND"]
    row = lo * hi * level + (1 - lo * hi) * past[-PARAMS["FIXED_K"] :].mean(axis=0) + 0.0 * idle
    context = pd.DataFrame([row], columns=OIL_TARGETS)
    return context, context


def main():
    global PRICES
    started = time.time()
    df, folds = load_data()
    PRICES = df[OIL_TARGETS].to_numpy(float)
    preds = run_origins(build_inputs, folds)
    finish(df, folds, preds, started)


if __name__ == "__main__":
    main()
'''
BETTER = MINI.replace("PARAMS[\"FIXED_K\"] :].mean(axis=0)", "1:].mean(axis=0) + 0.0 * PARAMS[\"FIXED_K\"]")
PEEKING = MINI.replace("past[-PARAMS[\"FIXED_K\"] :]", "PRICES[origin_idx - PARAMS[\"FIXED_K\"] + 2 : origin_idx + 2]")

FAKE_CHRONOS = '''
import harf_runtime
import numpy as np


def run_origins(build_inputs, folds, quantile=0.5, workers=None):
    out = []
    for origin in folds["origin_idx"]:
        context, _ = build_inputs(int(origin))
        out.append({t: np.repeat(float(context[t].iloc[-1]), harf_runtime.HORIZON) for t in harf_runtime.OIL_TARGETS})
    return out


harf_runtime.run_origins = run_origins
'''


@pytest.fixture
def fake_chronos(tmp_path, monkeypatch):
    """Every python the test starts gets a fake harf_runtime.run_origins (sitecustomize on its path)."""
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(FAKE_CHRONOS)
    monkeypatch.setenv("PYTHONPATH", str(site))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


@pytest.fixture
def no_llm(monkeypatch):
    """The search with scripted agents: any real LLM call fails the test."""
    import llm.cli_backend
    from agents import code_review_agent, data_leakage_agent, improve_agent, result_parse_agent
    from agents.common import make_child
    from engine import agent_search

    def refuse(*a, **k):
        raise AssertionError("an LLM was called")

    monkeypatch.setattr(llm.cli_backend, "subprocess", SimpleNamespace(run=refuse, Popen=refuse))
    monkeypatch.setattr(agent_search, "clean_task_desc", lambda desc, cfg: desc)
    monkeypatch.setattr(result_parse_agent, "determine_metric_direction",
                        lambda agent, task_desc=None: setattr(agent, "metric_maximize", False))
    monkeypatch.setattr(code_review_agent, "run", lambda agent, node: None)
    monkeypatch.setattr(data_leakage_agent, "run",
                        lambda agent, node: {"has_leakage": False, "confidence": "high", "reason": "test"})
    children = []

    def improve(agent, parent):
        parent.add_expected_child_count()
        children.append(parent.id)
        return make_child(agent, parent, "improve", "use the last price only", BETTER, "prompt")

    monkeypatch.setattr(improve_agent, "run", improve)
    yield children
    logger = logging.getLogger("MLEvolve")
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


@pytest.fixture
def fair_cfg(tmp_path, monkeypatch):
    """The real configuration on temporary folders, with a small budget."""
    from config import _load_cfg, prep_cfg

    seed = tmp_path / "mini_seed.py"
    seed.write_text(MINI)
    truth = load_truth(DATA14 / "df.csv", DATA14 / "fold_table.csv")
    baselines = _fake_baselines(tmp_path / "myoil", truth)
    board = _board(tmp_path / "lb" / "leaderboard.csv")
    monkeypatch.setenv("MLEVOLVE_ISOLATED_CLI", "0")     # the pipeline sets it: restored after the test
    monkeypatch.setenv("MLEVOLVE_CLI_FALLBACK", "")      # so does the LLM mode
    monkeypatch.delenv("MLEVOLVE_CLI_FALLBACK")
    monkeypatch.setenv("MLEVOLVE_ISOLATION_PROBE", "0")  # no model is called
    overrides = [
        "exp_name=harf_e2e", f"log_dir={tmp_path / 'runs'}", f"workspace_dir={tmp_path / 'runs'}", "agent.steps=2",
        f"init_solution.path={seed}", "agent.use_global_memory=False", "agent.search.parallel_search_num=1",
        "agent.search.anchor.champion_min_prob=1.0", f"pipeline.leaderboard_path={board}",
        f"pipeline.myoil_out_dir={baselines}", "pipeline.hpo_trials=5", "pipeline.hpo_max_attempts=8",
    ]

    def make(*extra, nested=False):
        base = overrides if nested else [*overrides, "pipeline.validation_mode=val52"]
        monkeypatch.setattr(sys, "argv", ["pipeline.py", *(extra or base)])
        return prep_cfg(_load_cfg())

    make.board = board
    return make


def _real_board_hash() -> str | None:
    path = sealed_eval.REAL_LEADERBOARD
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def test_pipeline_end_to_end(fair_cfg, fake_chronos, no_llm, monkeypatch):
    import pipeline
    import run

    real_board = _real_board_hash()
    cfg = fair_cfg()
    stopped = []

    def stop_once(*a, **k):  # the machine goes down between the search and the HPO
        stopped.append(1)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(auto_hpo, "run_all", stop_once)
        with pytest.raises(KeyboardInterrupt):
            pipeline.run_pipeline(cfg)
    root = Path(cfg.log_dir).parent
    state = json.loads((root / "pipeline_state.json").read_text())
    assert state["stage"] == "hpo" and state["stages"]["hpo"]["status"] == "interrupted"
    assert state["stages"]["evolution"]["status"] == "done" and state["target_steps"] == 2

    # Stage 1 saw val52 only, and its two nodes were judged against the seed
    verify_sealed_workspace(root / "workspace" / "input")
    nodes = json.loads((root / "logs" / "journal.json").read_text())["nodes"]
    assert [n["stage"] for n in nodes] == ["root", "draft", "improve"] and nodes[1]["id"] == "fair_base"
    assert no_llm == ["fair_base"]
    baseline = json.loads((root / "logs" / "baseline_val52.json").read_text())
    assert baseline["node_id"] == "fair_base" and baseline["metrics"]["rows"] == 832
    assert all(n["raw_mae"] > 0 for n in nodes[1:]) and nodes[2]["raw_mae"] < nodes[1]["raw_mae"]
    champion = (root / "workspace" / "best_solution" / "node_id.txt").read_text()
    assert champion == nodes[2]["id"] and "ADOPTED over fair_base" in nodes[2]["analysis"]
    assert not (root / "eval").exists()

    # started again: Stages 2-4, not the search
    cfg2 = fair_cfg(f"resume_run={root}")
    assert Path(cfg2.log_dir).parent == root and cfg2.pipeline.hpo_trials == 5  # its own command line
    monkeypatch.setattr(run, "run_evolution", lambda cfg: pytest.fail("the search ran again"))
    assert pipeline.run_pipeline(cfg2) == root

    best = json.loads((root / "hpo" / "hpo_best.json").read_text())
    check = json.loads((root / "hpo" / "check.json").read_text())
    assert all(check[k] for k in ("cut_eq_full", "parallel_eq_single", "val52_repro", "causal_truncation"))
    assert best["finished"] == 5 and set(best["dropped_unused"]) == {"IDLE", "FIXED_K"}  # BETTER ignores FIXED_K
    assert set(best["tuned"]) == {"HISTORY_LENGTH", "POINT_DECAY", "BAND"} and best["params"]["IDLE"] == 1.0
    assert best["val_mae"] <= best["default_val_mae"] == pytest.approx(nodes[2]["raw_mae"], abs=1e-6)
    trials = pd.read_csv(root / "hpo" / "hpo_trials.csv")
    assert len(trials) == 5 and trials["val_mae"].min() == best["val_mae"]

    ev = root / "eval"
    result = json.loads((ev / "metrics.json").read_text())
    assert result["rows"] == 2688 and result["origins"] == 168 and result["volatile_crosscheck"]["identical"]
    a, b = (ev / "final" / f / "submission.csv" for f in ("f_a", "f_b"))
    assert a.read_bytes() == b.read_bytes() and result["causal_spot_check"]["ok"]
    assert len(result["causal_spot_check"]["origins"]) == 3
    audit = json.loads((ev / "fairness_audit.json").read_text())
    assert [k[0] for k in audit["items"]] == list("ABCDEFG")
    assert all(audit["items"][k]["ok"] for k in audit["items"] if k[0] in "ABCDFG")
    assert audit["chronos"]["revision"] == C.CHRONOS_REVISION
    assert audit["pre2023_evaluations"] == {"search_nodes": 2, "search_nodes_scored": 2, "hpo_trials": 5,
                                            "hpo_probes": 6, "total_val52_runs": 13}
    ci = pd.read_csv(ev / "bootstrap_ci.csv")
    assert set(ci["model"]) == {"GRU", "AutoETS", "HARF tuned (f_HARF_a)"} and len(ci) == 3 * 6 * 3
    assert len(pd.read_csv(ev / "bootstrap_without_vol10.csv")) == 3 * 2 * 3
    assert set(pd.read_csv(ev / "subperiod_metrics.csv")["origins"]) == {148, 20}
    by_year = pd.read_csv(ev / "yearly_metrics.csv", dtype={"year": str})
    assert set(by_year["year"]) == {"2023", "2024", "2025", "2026"} and len(by_year) == 4 * 4  # ours + 3 baselines
    isolation = json.loads((root / "logs" / "cli_isolation.json").read_text())
    assert isolation["isolated"] and isolation["agentic_shell_disabled"] and not isolation["probed"]
    assert audit["items"]["F_selection_history"]["cli_isolation"]["status"] == "configured, not probed"
    assert audit["items"]["F_selection_history"]["llm_could_read_local_files"] is False
    report = (ev / "REPORT.md").read_text()
    assert "Fairness audit" in report and root.name in report
    assert "## Year by year" in report and "CLI isolation during the search: configured, not probed" in report

    board = pd.read_csv(fair_cfg.board).set_index("model")
    ours = board.loc[f"HARF evolve {root.name} (val52-evolved + HPO, sealed eval)"]
    assert len(board) == 4 and [ours[m] for m in MEASURES] == [pytest.approx(result["metrics"][m]) for m in MEASURES]
    assert (ev / "leaderboard_snapshot.csv").read_bytes() == fair_cfg.board.read_bytes()
    assert not (fair_cfg.board.parent / "backups").exists()
    state = json.loads((root / "pipeline_state.json").read_text())
    assert state["stage"] == "done" and all(s["status"] == "done" for s in state["stages"].values())

    # a finished run does nothing more, and its seal cannot be used for other parameters
    stamp = (ev / "metrics.json").stat().st_mtime_ns
    pipeline.run_pipeline(fair_cfg(f"resume_run={root}"))
    assert (ev / "metrics.json").stat().st_mtime_ns == stamp
    best["params"]["POINT_DECAY"] = 0.987
    (root / "hpo" / "hpo_best.json").write_text(json.dumps(best))
    with pytest.raises(sealed_eval.SealError, match="best_params_sha256"):
        sealed_eval.run_all(root, cfg2)
    assert _real_board_hash() == real_board


def test_interrupted_search_continues_in_place(fair_cfg, fake_chronos, no_llm, monkeypatch):
    """Stopped after the seed: the same run continues to its original number of steps, with the same baseline."""
    import pipeline
    import run
    from agents import improve_agent

    working, calls = improve_agent.run, []

    def dies(agent, parent):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(improve_agent, "run", dies)
        with pytest.raises(KeyboardInterrupt):
            pipeline.run_pipeline(cfg := fair_cfg())
    root = Path(cfg.log_dir).parent
    assert run.prior_steps(root) == 1
    monkeypatch.setattr(improve_agent, "run", lambda *a: calls.append(1) or working(*a))
    pipeline.run_pipeline(fair_cfg(f"resume_run={root}", "pipeline.auto_run_post_stages=False"))
    assert run.prior_steps(root) == 2 and calls == [1]
    nodes = json.loads((root / "logs" / "journal.json").read_text())["nodes"]
    assert [n["stage"] for n in nodes] == ["root", "draft", "improve"]
    assert json.loads((root / "logs" / "baseline_val52.json").read_text())["node_id"] == "fair_base"
    assert not (root / "hpo").exists() and not (root / "eval").exists()


def test_hpo_pre_check_catches_a_solution_that_peeks(tmp_path, fake_chronos):
    """Looking one week past the origin is invisible to the cut data (those rows exist there): the truncated re-run
    finds it."""
    seed = tmp_path / "peeking.py"
    seed.write_text(PEEKING)
    out = auto_hpo.make_smoke_run(seed, tmp_path / "smoke", DATA14)
    hpo = auto_hpo.AutoHPO(out, DATA14)
    hpo.setup()
    with pytest.raises(RuntimeError, match="causal_truncation"):
        hpo.check()
    check = hpo.read("check.json")
    assert check["cut_eq_full"] and check["parallel_eq_single"] and not check["causal_truncation"]


def test_hpo_is_frozen_to_one_champion(tmp_path):
    seed = tmp_path / "mini.py"
    seed.write_text(MINI)
    out = auto_hpo.make_smoke_run(seed, tmp_path / "smoke", DATA14)
    hpo = auto_hpo.AutoHPO(out, DATA14)
    hpo.setup()
    hpo.setup()
    (out / "workspace" / "best_solution" / "solution.py").write_text(BETTER)
    with pytest.raises(RuntimeError, match="another solution"):
        hpo.setup()


def test_failing_trials_are_recorded_and_the_search_gives_up(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    seed = tmp_path / "mini.py"
    seed.write_text(MINI)
    out = auto_hpo.make_smoke_run(seed, tmp_path / "smoke", DATA14)
    hpo = auto_hpo.AutoHPO(out, DATA14, auto_hpo.Options(trials=2, max_attempts=3))
    hpo.setup()
    params, space = hpo.contract()
    (hpo.root / "hpo_space.json").write_text(json.dumps({"space": space, "dropped_unused": []}))
    monkeypatch.setattr(hpo, "launch", lambda group, name, *a, **k: tmp_path / name if name == "t_0000" else None)
    monkeypatch.setattr(hpo, "score", lambda path: 3.0)
    with pytest.raises(RuntimeError, match="3 attempts without 2"):
        hpo.tune()
    with pytest.raises(RuntimeError, match="1 complete trials"):
        hpo.best()


def test_val52_empty_hpo_space_exports_trial_zero_without_optuna(tmp_path, monkeypatch):
    hpo = auto_hpo.AutoHPO(tmp_path, DATA14)
    default, space, _ = extract_hpo_contract(MINI)
    source = hpo.root / "space" / "DEFAULT" / "submission.csv"
    source.parent.mkdir(parents=True)
    source.write_text("test submission\n")
    (hpo.root / "source_solution.py").write_text(MINI)
    (hpo.root / "champion.json").write_text(json.dumps({"source_sha256": "test"}))
    (hpo.root / "hpo_space.json").write_text(json.dumps({"space": {}, "dropped_unused": list(space)}))
    monkeypatch.setattr(hpo, "_delegate", lambda *_: pytest.fail("empty space does not need Optuna"))
    monkeypatch.setattr(hpo, "score", lambda path: 3.0)
    hpo.tune()
    hpo.best()
    assert hpo.read("hpo_best.json")["trial"] == 0
    assert (hpo.root / "trials" / "t_0000" / "submission.csv").read_bytes() == source.read_bytes()


def test_a_run_that_saw_the_evaluation_period_has_no_sealed_stage(fair_cfg):
    import pipeline

    cfg = fair_cfg("pipeline.fair_val52_only=False")
    with pytest.raises(ValueError, match="sealed stages"):
        pipeline.run_pipeline(cfg)


def test_runtime_pins_the_chronos_revision(monkeypatch):
    import harf_runtime

    calls = {}
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 2), float32="f32",
                                 backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace()),
                                                          cudnn=SimpleNamespace()))
    pipe = SimpleNamespace(from_pretrained=lambda name, **kw: calls.update(name=name, **kw) or "pipe")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "chronos", SimpleNamespace(Chronos2Pipeline=pipe))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert harf_runtime.load_chronos_pipeline(1) == "pipe"
    assert calls["name"] == "amazon/chronos-2" and calls["local_files_only"] is True
    assert calls["revision"] == C.CHRONOS_REVISION == "29ec3766d36d6f73f0696f85560a422f50e8498c"


def test_finish_accepts_any_number_of_origins(val52, tmp_path, monkeypatch):
    import harf_runtime

    df = pd.read_csv(val52 / "df.csv")
    monkeypatch.setenv(harf_runtime.SUBMISSION_ENV, str(tmp_path / "s.csv"))
    for n in (2, 52):
        folds = pd.read_csv(val52 / "fold_table.csv").iloc[:n]
        preds = [{t: np.full(4, 80.0) for t in C.OIL_TARGETS}] * n
        assert math.isfinite(harf_runtime.finish(df, folds, preds))
        assert len(pd.read_csv(tmp_path / "s.csv")) == n * 16
    with pytest.raises(ValueError):
        harf_runtime.finish(df, folds, preds[:-1])
