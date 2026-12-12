"""Tests for the Interpreter, step-100 progress, the AST guardrail, and the HARF validator."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.conditions import get_step_progress
from engine.executor import Interpreter
from engine.node_selection import get_exploration_weight
from engine.validation.harf_validator import (
    check_harf_architecture_compliance,
    compute_harf_complexity_stats,
    format_harf_metrics_summary,
    validate_harf_submission,
)
from harf_runtime.constants import EVAL168_LEGACY_BASELINE, EXPECTED_ROWS, HORIZON, OIL_TARGETS

DATA_DIR = ROOT / "harf_task" / "data"
SEED_PATH = ROOT / "harf_task" / "seed_harf_fair_baseline.py"
LEGACY_SEEDS = [ROOT / "harf_task" / n for n in ("seed_harf_baseline.py", "seed_harf_pruned_clean.py",
                                                 "seed_harf_prone14_sub.py")]

# Minimal solution that follows the runtime contract and the PARAMS + HPO_SPACE contract
GOOD = """from harf_runtime import finish, load_data, run_origins

PARAMS = {"HISTORY_LENGTH": 16, "FIXED_K": 3, "POINT_DECAY": 0.96}
HPO_SPACE = {
    "HISTORY_LENGTH": {"kind": "cat", "choices": [8, 16, 32]},
    "FIXED_K": {"kind": "int", "low": 1, "high": 10},
    "POINT_DECAY": {"kind": "float", "low": 0.8, "high": 1.0},
}


def build_inputs(origin_idx):
    return frames(origin_idx, PARAMS["HISTORY_LENGTH"], PARAMS["FIXED_K"], PARAMS["POINT_DECAY"])


def main():
    raw, folds = load_data()
    preds = run_origins(build_inputs, folds)
    finish(raw, folds, preds)


if __name__ == "__main__":
    main()
"""


def _with(extra_head: str = "", extra_body: str = "") -> str:
    code = extra_head + "\n" + GOOD if extra_head else GOOD
    return code.replace("    finish(raw, folds, preds)\n", "    finish(raw, folds, preds)\n" + extra_body)


def test_seeds_pass_ast_architecture_guardrail():
    assert check_harf_architecture_compliance(GOOD) == (True, [])
    ok, violations = check_harf_architecture_compliance(SEED_PATH.read_text(encoding="utf-8"))
    assert ok, f"{SEED_PATH.name} failed AST compliance: {violations}"
    for path in LEGACY_SEEDS:  # written before the PARAMS + HPO_SPACE contract
        code = path.read_text(encoding="utf-8")
        ok, violations = check_harf_architecture_compliance(code, require_hpo_contract=False)
        assert ok, f"{path.name} failed AST compliance: {violations}"
        assert not check_harf_architecture_compliance(code)[0]


def test_ast_guardrail_blocks_forbidden_models_and_ensembles():
    bad_samples = [
        (_with("import lightgbm as lgb"), "lightgbm"),
        (_with("from sklearn.linear_model import Ridge"), "Ridge"),
        (_with(extra_body="    loss.backward()\n"), "backward"),
        (_with(extra_body="    ensemble_pred = 0.5 * a + 0.5 * b\n"), "ensemble"),
        ("import pandas as pd\nprint('no runtime here')\n", "missing runtime"),
        (GOOD.replace("    preds = run_origins(build_inputs, folds)\n", "    preds = []\n"), "no run_origins"),
        (GOOD.replace("    finish(raw, folds, preds)\n", "    print(preds)\n"), "no finish"),
        (GOOD.replace('if __name__ == "__main__":\n    main()', "main()"), "no main guard"),
    ]
    for code, label in bad_samples:
        ok, violations = check_harf_architecture_compliance(code)
        assert not ok, f"Expected AST guardrail to reject {label}, but it passed!"


def test_process_guard_rejects_imports_and_shell_calls():
    for head, body in (("import subprocess as sp", ""), ("from subprocess import run", ""),
                       ("import subprocess", "    subprocess.run([])\n"),
                       ("import os as shell", "    shell.system('date')\n"),
                       ("from os import popen as pipe", "    pipe('date')\n")):
        ok, violations = check_harf_architecture_compliance(_with(head, body))
        assert not ok and any("Forbidden" in violation for violation in violations), (head, body)
    assert check_harf_architecture_compliance(_with(extra_body="    print('os.system and subprocess.run')\n"))[0]


def test_chronos_belongs_to_the_runtime():
    """Loading or calling Chronos-2 in the solution (any device) is rejected: harf_runtime owns the GPUs."""
    bad = {
        "chronos import": ("from chronos import Chronos2Pipeline", ""),
        "chronos module": ("import chronos.df_utils", ""),
        "own load": ("", "    p = Pipeline.from_pretrained('amazon/chronos-2', device_map='cuda:0')\n"),
        "cpu load": ("", "    p = Pipeline.from_pretrained('amazon/chronos-2', device_map='cpu')\n"),
        "own predict_df": ("", "    p.predict_df(df)\n"),
        "own predict_quantiles": ("", "    p.predict_quantiles(inputs)\n"),
    }
    for label, (head, body) in bad.items():
        ok, violations = check_harf_architecture_compliance(_with(head, body))
        assert not ok, f"expected rejection: {label}"
        assert any("harf_runtime" in v for v in violations), (label, violations)


def test_complexity_counts_structure_and_ignores_comments():
    code = """import os as env

# if env.getenv("ignored"):
async def f(x):
    if x:  # one branch
        return env.environ["X"]
    return env.getenv("Y") if x is None else 0
"""
    assert compute_harf_complexity_stats(code) == {
        "ast_statements": 5, "code_lines": 5, "num_functions": 1,
        "num_branches": 2, "num_env_switches": 2,
    }


def test_interpreter_runs_pinned_and_points_submission_at_node():
    with tempfile.TemporaryDirectory() as tmp:
        interp = Interpreter(working_dir=tmp, timeout=30, max_parallel_run=1)
        res = interp.run(
            "import os\nprint('OUT:', os.environ['HARF_OUT_SUBMISSION'])\n"
            "print('CPUS:', len(os.sched_getaffinity(0)))\nprint('Final Validation Score: 4.100000')\n",
            id="test1",
        )
        assert res.exc_type is None, f"Unexpected error: {res.exc_type} {res.term_out}"
        out = "".join(res.term_out)
        assert f"OUT: {Path(tmp).resolve() / 'submission' / 'submission_test1.csv'}" in out
        assert "CPUS: 1" in out
        assert "Final Validation Score: 4.100000" in out


def test_interpreter_timeout_kills_child_processes():
    """A timed-out candidate's own worker processes (e.g. the runtime's pool) must not outlive it."""
    with tempfile.TemporaryDirectory() as tmp:
        interp = Interpreter(working_dir=tmp, timeout=3, max_parallel_run=1)
        marker = Path(tmp) / "child.pid"
        res = interp.run(
            "import subprocess, sys, time\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"open({str(marker)!r}, 'w').write(str(child.pid))\n"
            "time.sleep(60)\n",
            id="slow",
        )
        assert res.exc_type == "TimeoutError"
        pid = int(marker.read_text())
        import os
        import time
        time.sleep(0.5)
        try:
            os.kill(pid, 0)
            with open(f"/proc/{pid}/stat") as fh:
                alive = fh.read().split()[2] != "Z"
        except ProcessLookupError:
            alive = False
        assert not alive, "child process survived the timeout"


def test_step_100_scheduling_without_time_limit():
    # Step 20/100 -> exploration weight 1.0, fusion not yet open
    assert get_exploration_weight(0.20, 1.0, switch_start=0.50, switch_end=0.70, min_weight=0.20) == 1.0
    # Step 60/100 -> midpoint decay = 0.60
    assert abs(get_exploration_weight(0.60, 1.0, switch_start=0.50, switch_end=0.70, min_weight=0.20) - 0.60) < 1e-6
    # Step 80/100 -> floor 0.20
    assert abs(get_exploration_weight(0.80, 1.0, switch_start=0.50, switch_end=0.70, min_weight=0.20) - 0.20) < 1e-6

    dummy_agent = SimpleNamespace(
        acfg=SimpleNamespace(steps=100, time_limit=None),
        journal=[object()] * 51,  # 50 completed steps (+ root)
    )
    assert abs(get_step_progress(dummy_agent) - 0.50) < 1e-9


def _make_synthetic_valid_submission(tmp_dir: Path, noise_scale: float = 2.0) -> tuple[Path, float]:
    df = pd.read_csv(DATA_DIR / "df.csv")
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.sort_values("dt").reset_index(drop=True)
    folds = pd.read_csv(DATA_DIR / "fold_table.csv")

    rng = np.random.default_rng(42)
    rows = []
    errs = []
    for _, frow in folds.iterrows():
        oi = int(frow["origin_idx"])
        odt = str(pd.Timestamp(frow["origin_dt"]).date())
        for t in OIL_TARGETS:
            for h in range(1, HORIZON + 1):
                actual = float(df.loc[oi + h, t])
                pred = max(1.0, actual + float(rng.normal(0.0, noise_scale)))
                rows.append({"origin_date": odt, "target": t, "horizon": h, "pred_price": pred})
                errs.append(abs(pred - actual))
    sub_path = tmp_dir / "submission.csv"
    pd.DataFrame(rows).to_csv(sub_path, index=False)
    return sub_path, float(np.mean(errs))


def test_harf_validator_accepts_valid_and_computes_volatile():
    seed_code = SEED_PATH.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        sub_path, true_mae = _make_synthetic_valid_submission(Path(tmp))
        val = validate_harf_submission(
            submission_path=sub_path,
            data_dir=DATA_DIR,
            reported_score=true_mae,
            code=seed_code,
        )
        assert val["is_valid"], f"Valid submission rejected: {val}"
        m = val["metrics"]
        stats = val["complexity"]
        assert stats == compute_harf_complexity_stats(seed_code)
        for statements, branches, warn in ((600, 80, False), (601, 80, True), (600, 81, True)):
            summary = format_harf_metrics_summary(
                m, complexity=dict(stats, ast_statements=statements, num_branches=branches)
            )
            assert f"Complexity : stmts={statements}," in summary
            assert ("[COMPLEXITY WARNING:" in summary) == warn
        assert m["rows"] == EXPECTED_ROWS
        assert abs(m["mae_all"] - true_mae) < 1e-6
        assert m["volatile_origins"] == 10
        assert m["volatile_rows"] == 124
        assert np.isfinite(m["volatile_mae"])


def test_harf_validator_rejects_tampered_score_and_bad_rows():
    seed_code = SEED_PATH.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        sub_path, true_mae = _make_synthetic_valid_submission(tmp_path)

        # 1. Tampered score
        val_tamper = validate_harf_submission(
            submission_path=sub_path,
            data_dir=DATA_DIR,
            reported_score=true_mae - 0.5,
            code=seed_code,
        )
        assert not val_tamper["is_valid"]
        assert val_tamper["error_category"] == "SCORE_MISMATCH"

        # 2. Missing rows
        df_sub = pd.read_csv(sub_path)
        short_path = tmp_path / "short.csv"
        df_sub.iloc[:-10].to_csv(short_path, index=False)
        val_short = validate_harf_submission(
            submission_path=short_path,
            data_dir=DATA_DIR,
            reported_score=true_mae,
            code=seed_code,
        )
        assert not val_short["is_valid"]
        assert val_short["error_category"] == "FORMAT_ERROR"

        # 3. Constant predictions
        const_path = tmp_path / "const.csv"
        df_const = df_sub.copy()
        df_const["pred_price"] = 75.0
        df_const.to_csv(const_path, index=False)
        val_const = validate_harf_submission(
            submission_path=const_path,
            data_dir=DATA_DIR,
            reported_score=None,
            code=seed_code,
        )
        assert not val_const["is_valid"]
        assert val_const["error_category"] == "CONTENT_QUALITY_ERROR"


def test_harf_validator_separates_execution_valid_from_feasible_and_computes_penalty():
    seed_code = SEED_PATH.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        sub_path, _ = _make_synthetic_valid_submission(tmp_path, noise_scale=1.5)
        df_sub = pd.read_csv(sub_path)
        # Inject large shock-week error on a volatile origin (2026-03-02) to regress Volatile MAE & Full RMSE
        mask_vol = df_sub["origin_date"] == "2026-03-02"
        df_sub.loc[mask_vol, "pred_price"] = df_sub.loc[mask_vol, "pred_price"] + 120.0
        bad_path = tmp_path / "regressed.csv"
        df_sub.to_csv(bad_path, index=False)

        val = validate_harf_submission(
            submission_path=bad_path,
            data_dir=DATA_DIR,
            reported_score=None,
            code=seed_code,
            enforce_guardrails=True,
            baseline_metrics=EVAL168_LEGACY_BASELINE,
        )
        # Must stay execution_valid=True (no debug loop!), but feasible=False with penalized search_score
        assert val["execution_valid"] is True
        assert val["is_valid"] is True
        assert val["feasible"] is False
        assert val["search_score"] > val["metrics"]["mae_all"]
        assert val["pred_hash"] is not None
        assert len(val["guardrail_messages"]) >= 1
        assert "calm_mae" in val["metrics"]
        assert len(val["metrics"]["volatile_origin_breakdown"]) == 10


def test_feasible_only_best_and_duplicate_reward_blocking():
    from engine.evaluation import get_node_reward
    from engine.search_node import Journal, SearchNode
    from engine.validation.harf_validator import compute_normalized_code_hash
    from utils.metric import MetricValue

    # 1. Journal.get_best_node ignores infeasible near-miss even with lower metric value
    journal = Journal()
    root = SearchNode(plan="root", code="", stage="root")
    seed = SearchNode(plan="seed", code="x = 1", parent=root, stage="draft", is_buggy=False, is_valid=True, feasible=True, raw_mae=4.145931)
    seed.metric = MetricValue(4.145931, maximize=False)
    infeasible = SearchNode(plan="near_miss", code="x = 2", parent=seed, stage="improve", is_buggy=False, is_valid=True, feasible=False, raw_mae=3.95)
    infeasible.metric = MetricValue(3.95, maximize=False)
    journal.append(root)
    journal.append(seed)
    journal.append(infeasible)

    best = journal.get_best_node(only_good=True)
    assert best is seed, f"Expected feasible seed node as best, got {best}"

    # 2. Duplicate/seed-revert node gets negative reward (-0.5), never +1.5
    dup = SearchNode(plan="revert", code="x = 1", parent=infeasible, stage="debug", is_buggy=False, is_valid=True, feasible=True, is_duplicate=True)
    dup.metric = MetricValue(4.145931, maximize=False)
    dummy_agent = SimpleNamespace(best_metric=4.145931, best_node=seed)
    assert get_node_reward(dummy_agent, dup) == -0.5

    # 3. Normalized code hash matches across whitespace/comment edits
    assert compute_normalized_code_hash("x = 1\n# comment\ny = 2\n") == compute_normalized_code_hash("  x = 1\n\ny = 2")
