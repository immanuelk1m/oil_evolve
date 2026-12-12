"""The harf TUI's LLM routing table: which model/effort/CLI each role of the run on screen calls."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

from rich.console import Console

ROOT = Path(__file__).resolve().parents[1]

MIXED_LINE = ("[2026-12-11 18:56:47,580] INFO: [mode] mixed: draft=gemini-4-neon/high coder=claude-opus-5-5/medium "
              "code_review=gpt-6.2-sol/high hillclimb_astra=gpt-6.2-astra/high")


def _monitor():
    spec = importlib.util.spec_from_file_location("harf_monitor_routing", ROOT / "tools" / "monitor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _log(m, tmp_path: Path, *lines: str):
    path = tmp_path / "MLEvolve.log"
    path.write_text("".join(line + "\n" for line in lines))
    log = m.LogTail(path)
    log.poll()
    return log


def test_mode_line_is_parsed_in_role_order(tmp_path):
    m = _monitor()
    log = _log(m, tmp_path, "[2026-12-11 18:56:40,000] INFO: Starting run", MIXED_LINE)
    assert log.mode == "mixed"
    assert list(log.routes) == ["draft", "coder", "code_review", "hillclimb_astra"]
    assert log.routes["coder"] == ("claude-opus-5-5", "medium")


def test_last_mode_line_wins(tmp_path):
    m = _monitor()
    log = _log(m, tmp_path, MIXED_LINE,
               "[2026-12-11 19:00:00,000] INFO: [mode] claude: draft=claude-opus-5-5/high")
    assert log.mode == "claude" and log.routes == {"draft": ("claude-opus-5-5", "high")}


def test_mode_line_before_the_tail_is_found(tmp_path, monkeypatch):
    m = _monitor()
    monkeypatch.setattr(m, "LOG_TAIL_BYTES", 200)
    filler = [f"[2026-12-11 18:57:{i % 60:02d},000] INFO: step {i} " + "x" * 40 for i in range(50)]
    log = _log(m, tmp_path, MIXED_LINE, *filler)
    assert log.offset > len(MIXED_LINE)  # the [mode] line is not in the tail
    assert log.mode == "mixed" and len(log.routes) == 4


def test_cli_is_inferred_from_the_model_in_mixed_mode(tmp_path):
    m = _monitor()
    log = _log(m, tmp_path, MIXED_LINE)
    mode, fallback, rows = m.llm_routes({"llm_mode": "mixed", "cli_fallback": None}, log)
    assert (mode, fallback) == ("mixed", "default")
    assert {role: cli for role, _, _, cli in rows} == {
        "draft": "agy", "coder": "claude", "code_review": "codex", "hillclimb_astra": "codex"}


def test_log_effort_wins_over_config_and_explicit_cli_is_kept(tmp_path):
    """The [mode] line holds the capped effort the run applied; config.yaml holds what was asked for."""
    m = _monitor()
    log = _log(m, tmp_path, "[2026-12-11 12:20:07,000] INFO: [mode] duet: planner=claude-duet/high")
    config = {"llm_mode": "duet", "cli_fallback": "",
              "agent": {"models": {"planner": {"model": "claude-duet", "effort": "xhigh", "cli": "duet"}}}}
    mode, fallback, rows = m.llm_routes(config, log)
    assert (mode, fallback, rows) == ("duet", "none", [("planner", "claude-duet", "high", "duet")])


def test_single_provider_mode_without_config_uses_the_mode_as_cli(tmp_path):
    m = _monitor()
    log = _log(m, tmp_path, "[2026-12-11 12:20:07,000] INFO: [mode] duet: planner=claude-duet/high")
    _, fallback, rows = m.llm_routes({}, log)
    assert fallback == "" and rows == [("planner", "claude-duet", "high", "duet")]


def test_config_covers_runs_without_a_mode_line(tmp_path):
    m = _monitor()
    log = _log(m, tmp_path, "[2026-12-10 00:33:39,000] INFO: Starting run")
    config = {"agent": {"models": {"draft": {"model": "gemini-4-neon", "effort": "high"}, "unused": None,
                                   "coder": {"model": "claude-opus-5-5"}}}}
    mode, _, rows = m.llm_routes(config, log)
    assert mode == "mixed"
    assert rows == [("draft", "gemini-4-neon", "high", "agy"), ("coder", "claude-opus-5-5", "medium", "claude")]
    assert m.llm_routes({}, m.LogTail(None))[2] == []


def test_groups_follow_the_terminal_width(tmp_path):
    m = _monitor()
    rows = [("coder_surgical_complex", "claude-sonnet-5-5", "medium", "claude")] * 25
    assert m.route_groups(rows, 100) == 1
    assert m.route_groups(rows, 140) == 2
    assert m.route_groups(rows, 180) == 3
    assert m.route_groups([], 180) == 1


def test_history_view_shows_the_routing_panel(tmp_path, monkeypatch):
    m = _monitor()
    monkeypatch.setattr(m, "RUNS", tmp_path)
    logs = tmp_path / "20261211_185628_harf_fair_dual" / "logs"
    logs.mkdir(parents=True)
    (logs / "config.yaml").write_text("llm_mode: mixed\ncli_fallback: null\n")
    (logs / "journal.json").write_text(json.dumps({"nodes": [], "node2parent": {}}))
    (logs / "MLEvolve.log").write_text(MIXED_LINE + "\n")
    snap = m.Snapshot(logs.parent)
    log = m.LogTail(logs / "MLEvolve.log")
    snap.poll()
    log.poll()
    layout = m.build_history(snap, log, m.History(snap.run_dir, m.RunTable()), m.RunTable(), 180)
    console = Console(width=180, height=64, record=True, file=io.StringIO())
    console.print(layout)
    text = console.export_text()
    assert "LLM routing" in text and "mode mixed · fallback default · 4 roles" in text
    assert "hillclimb_astra" in text and "gpt-6.2-astra" in text
