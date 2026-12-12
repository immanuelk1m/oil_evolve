"""Tests for search-loop provider backoff, pre-execution syntax checks, validator-first parsing,
and seed-agnostic draft charters. No LLM CLI is ever invoked."""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.executor import Interpreter, syntax_error_result
from engine.search_node import Journal, SearchNode
from llm import CLIRateLimitError


def _no_llm(*a, **k):
    raise AssertionError("LLM must not be called")


# ---------------------------------------------------------------------------
# P1 #6: syntax check before review / execution
# ---------------------------------------------------------------------------

def test_syntax_error_result_reports_compile_errors():
    assert syntax_error_result("x = 1\nprint(x)\n") is None
    res = syntax_error_result("def f(:\n    pass\n")
    assert res.exc_type == "SyntaxError" and res.exec_time == 0.0
    assert "SyntaxError" in "".join(res.term_out)
    assert syntax_error_result("if True:\nprint(1)\n").exc_type == "IndentationError"


def test_interpreter_skips_subprocess_for_uncompilable_code():
    fake = SimpleNamespace(_run_subprocess=lambda **kw: pytest.fail("subprocess must not start"))
    res = Interpreter.run(fake, "for x in range(3)\n    pass\n", "node1")
    assert res.exc_type == "SyntaxError"


def test_hpo_runner_inherits_a_free_search_cpu_slice(tmp_path):
    from hpo.solution_run import Runner

    available = os.sched_getaffinity(0)
    if len(available) < 2:
        pytest.skip("requires two available CPU cores")
    cfg = SimpleNamespace(cpu_number=2, agent=SimpleNamespace(search=SimpleNamespace(parallel_search_num=2)))
    interpreter = Interpreter(tmp_path, cfg=cfg)
    search_slot = interpreter._claim_slot()
    try:
        with interpreter.probe_slot() as probe_slot:
            assert search_slot == 0 and probe_slot == 1
            assert Runner(slots=1)._cores(0) == interpreter._slot_cores(probe_slot, available)
            assert Runner(slots=1)._cores(0).isdisjoint(interpreter._slot_cores(search_slot, available))
    finally:
        interpreter._release_slot(search_slot)
    assert os.sched_getaffinity(0) == available and interpreter.current_parallel_run == 0


def test_review_skipped_for_broken_code_and_broken_patch_rejected(monkeypatch):
    from engine import agent_search

    fake_agent = agent_search.AgentSearch.__new__(agent_search.AgentSearch)
    fake_agent.cfg = SimpleNamespace(pipeline=SimpleNamespace(require_hpo_contract=True))
    broken = SearchNode(plan="p", code="def f(:\n", stage="improve")
    monkeypatch.setattr(agent_search.code_review_agent, "run", _no_llm)
    agent_search.AgentSearch._review_candidate(fake_agent, broken)
    assert broken.code == "def f(:\n"

    code = (ROOT / "harf_task" / "seed_harf_fair_baseline.py").read_text()
    ok = SearchNode(plan="p", code=code, stage="improve")
    monkeypatch.setattr(agent_search.code_review_agent, "run", lambda agent, node: "x = (\n")
    agent_search.AgentSearch._review_candidate(fake_agent, ok)
    assert ok.code == code and ok.review_rejection == "x = (\n"


@pytest.mark.parametrize(("change", "message"), [
    ("import subprocess\n", "subprocess"),
    ("open('../private.csv')\n", "path"),
    ("# leftover >>>>>>>branch\n", "Diff/patch residue"),
    ("# leftover <<<<<<<branch\n", "Diff/patch residue"),
    ("x = 1\n" * 550, "Anti-bloat limit"),
])
def test_static_policy_rejects_before_review_and_execution(monkeypatch, change, message):
    from engine import agent_search

    agent = agent_search.AgentSearch.__new__(agent_search.AgentSearch)
    agent.cfg = SimpleNamespace(pipeline=SimpleNamespace(require_hpo_contract=True))
    code = (ROOT / "harf_task" / "seed_harf_fair_baseline.py").read_text()
    node = SearchNode(code=code + "\n" + change, stage="improve")
    monkeypatch.setattr(agent_search.code_review_agent, "run", _no_llm)
    agent._review_candidate(node)
    assert node.review_rejection.startswith("Static architecture/policy violation:\n")
    assert message.lower() in node.review_rejection.lower()

    def parse(agent, node, exec_result):
        assert exec_result.exc_type == "ReviewRejected"
        assert message.lower() in exec_result.exc_info["msg"].lower()
        raise StopIteration

    monkeypatch.setattr(agent_search.result_parse_agent, "run", parse)
    node.review_rejection = None  # a deferred node from a journal written before the static gate
    with pytest.raises(StopIteration):
        agent._execute_and_register(node, None, _no_llm)


def test_fair_code_review_fails_closed_on_non_provider_error(monkeypatch):
    from agents import code_review_agent

    agent = SimpleNamespace(task_desc="test", cfg=SimpleNamespace(pipeline=SimpleNamespace(fair_val52_only=True)))
    monkeypatch.setattr(code_review_agent, "query", _no_llm)
    assert "valid review verdict is required" in code_review_agent.run(agent, SearchNode(code="", stage="draft"))


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize(("is_buggy", "baseline"), [(True, {"mae": 1}), (False, None)])
def test_invalid_seed_stops_both_startup_paths(tmp_path, monkeypatch, count, is_buggy, baseline):
    import run

    seed = tmp_path / "seed.py"
    seed.write_text("pass\n")
    node = SearchNode(id="seed", code="pass\n", stage="draft", is_buggy=is_buggy)
    agent = SimpleNamespace(baseline_metrics=baseline, execute_deferred_node=lambda *args: node)
    cfg = SimpleNamespace(init_solution=SimpleNamespace(use=True, path=str(seed)))
    monkeypatch.setattr(run.draft_agent, "run", lambda *args, **kwargs: node)
    with ThreadPoolExecutor(1) as executor, pytest.raises(RuntimeError, match="Seed seed did not produce"):
        run.run_initial_drafts(agent, cfg, count, SimpleNamespace(submit=_no_llm), executor, _no_llm, set(),
                              logging.getLogger(__name__))


# ---------------------------------------------------------------------------
# P1 #7: validator-first result parsing
# ---------------------------------------------------------------------------

def _parse_agent(tmp_path):
    return SimpleNamespace(
        cfg=SimpleNamespace(workspace_dir=tmp_path, data_dir=tmp_path),
        acfg=SimpleNamespace(use_global_memory=False, check_data_leakage=False),
        metric_maximize=False, metric_maximize_reasoning="mae", task_desc="t",
        journal_lock=threading.Lock(), global_memory=None,
    )


def test_compile_error_is_parsed_without_llm(tmp_path, monkeypatch):
    from agents import result_parse_agent as rp

    monkeypatch.setattr(rp, "query", _no_llm)
    node = SearchNode(plan="p", code="def f(:\n", stage="improve")
    rp.run(_parse_agent(tmp_path), node, syntax_error_result(node.code))
    assert node.is_buggy is True and "SyntaxError" in node.analysis


def test_clean_run_is_scored_by_validator_without_llm(tmp_path, monkeypatch):
    from agents import result_parse_agent as rp
    from engine.executor import ExecutionResult

    monkeypatch.setattr(rp, "query", _no_llm)
    calls = []

    def fake_validate(agent, node, reported_score=None):
        calls.append(reported_score)
        node.is_valid, node.feasible, node.raw_mae = True, True, 3.9
        return {"search_score": 3.9, "pred_hash": "h1"}

    monkeypatch.setattr(rp, "_validate_format_with_retry", fake_validate)
    agent = _parse_agent(tmp_path)
    node = SearchNode(plan="p", code="print(1)\n", stage="improve")
    (tmp_path / "submission").mkdir()
    (tmp_path / "submission" / f"submission_{node.id}.csv").write_text("a\n1\n")
    res = ExecutionResult(term_out=["...\nFinal Validation Score: 3.900000\n"], exec_time=30.0, exc_type=None)

    rp.run(agent, node, res)
    assert calls == [3.9]
    assert node.is_buggy is False and node.metric.value == 3.9 and node.metric.maximize is False


# ---------------------------------------------------------------------------
# P1 #8: draft charters carry no stale baseline numbers
# ---------------------------------------------------------------------------

def test_branch_charters_are_seed_agnostic():
    from agents import draft_agent

    for charter in draft_agent._SEED_ANCHORED_BRANCH_CHARTERS:
        text = charter.format(seed="seed_harf_best_3760.py")
        assert "seed_harf_best_3760.py" in text
        for stale in ("K=3", "L=16", "3.4422", "seed_harf_baseline.py"):
            assert stale not in text


def test_seed_plan_comes_from_seed_docstring():
    import run

    plan = run._seed_plan(ROOT / "harf_task" / "seed_harf_best_3760.py")
    assert plan.startswith("Seed solution seed_harf_best_3760.py:") and "K=3, L=16" not in plan


# ---------------------------------------------------------------------------
# P0 #5: search loop defers provider failures with shared backoff
# ---------------------------------------------------------------------------

def _loop_agent():
    journal = Journal()
    journal.append(SearchNode(plan="(root)", code="", stage="root"))
    return SimpleNamespace(journal=journal, journal_lock=threading.Lock(), current_step=0)


def test_search_loop_defers_provider_failures_and_counts_them_separately(monkeypatch):
    import run

    agent = _loop_agent()
    monkeypatch.setattr(run, "save_progress", lambda a, cfg: len(a.journal) - 1)
    monkeypatch.setattr(run, "PROVIDER_BACKOFF_BASE", 0.2)
    monkeypatch.setattr(run, "provider_unblock_at", lambda: 0.0)
    events, lock = [], threading.Lock()

    def step_task(node=None):
        with lock:
            n = len(events)
            events.append(time.time())
        if n == 0:
            raise CLIRateLimitError("limit", backend="claude", kind="rate_limit", blocked_until=1.0)
        if n == 1:
            raise ValueError("candidate generation bug")
        with lock:
            agent.journal.append(SearchNode(plan="p", code=f"x={n}", stage="improve"))
        return SearchNode(plan="p", code="", stage="improve")

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = {pool.submit(step_task, None)}
        stats = run.search_loop(agent, None, pool, step_task, pending, 0, 3, 1, logging.getLogger("t"))

    assert stats == {"provider_failures": 1, "other_failures": 1}
    assert len(agent.journal) - 1 == 3
    assert events[1] - events[0] >= 0.2  # provider failure: resubmitted only after the backoff
