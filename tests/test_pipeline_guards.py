"""Tests for search-loop provider backoff, pre-execution syntax checks, validator-first parsing,
and seed-agnostic draft charters. No LLM CLI is ever invoked."""

from __future__ import annotations

import logging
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


def test_review_skipped_for_broken_code_and_broken_patch_rejected(monkeypatch):
    from engine import agent_search

    fake_agent = SimpleNamespace()
    broken = SearchNode(plan="p", code="def f(:\n", stage="improve")
    monkeypatch.setattr(agent_search.code_review_agent, "run", _no_llm)
    agent_search.AgentSearch._review_candidate(fake_agent, broken)
    assert broken.code == "def f(:\n"

    ok = SearchNode(plan="p", code="x = 1\n", stage="improve")
    monkeypatch.setattr(agent_search.code_review_agent, "run", lambda agent, node: "x = (\n")
    agent_search.AgentSearch._review_candidate(fake_agent, ok)
    assert ok.code == "x = 1\n"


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
