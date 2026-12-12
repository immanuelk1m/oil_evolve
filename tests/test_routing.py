"""Dual-Engine routing: effort caps, codex flags, Neon agentic sub-calls, plan modes, debug escalation, review gate."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import llm.cli_backend as cb
from config import _load_cfg


def _schema_cfg(tmp_path=None):
    from omegaconf import OmegaConf
    from config import Config
    cfg = OmegaConf.merge(OmegaConf.structured(Config), _load_cfg(use_cli_args=False))
    if tmp_path is not None:
        cfg.workspace_dir = str(tmp_path)
    return cfg


@pytest.fixture(autouse=True)
def _not_isolated(monkeypatch):
    monkeypatch.delenv(cb.ISOLATION_ENV, raising=False)


def _with_sub(cfg, role="coder_light_short"):
    """The agentic route still exists outside the fair pipeline; no role of config.yaml uses it."""
    from omegaconf import OmegaConf
    OmegaConf.update(cfg, f"agent.models.{role}", {"model": "gemini-4-neon", "effort": "high",
                                                   "sub": {"model": "gpt-6.2-sol", "effort": "medium"}})
    return cfg


def test_effort_caps():
    assert cb.EFFORT_CAPS["gpt-6.2-astra"] == "high"
    assert cb.EFFORT_CAPS["gpt-6.3-astra"] == "high"
    assert cb.cap_effort("gpt-6.2-astra", "xhigh") == "high" and cb.cap_effort("gpt-6.2-astra", "medium") == "medium"
    assert cb.cap_effort("gpt-6.3-astra", "xhigh") == "high" and cb.cap_effort("gpt-6.3-astra", "medium") == "medium"
    assert cb.cap_effort("gemini-4-neon", "max") == "high"
    assert cb.cap_effort("gpt-6.2-sol", "xhigh") == "xhigh"
    assert cb.cap_effort("claude-opus-5-5", "max") == "xhigh"
    assert cb.cap_effort("claude-sonnet-5-5", "low") == "low"
    cfg = _schema_cfg()
    for role in ("code_review", "data_leakage"):
        assert cb.resolve_role_config(cfg, role) == ("gpt-6.3-astra", "high", "codex")


def test_role_sub_from_config_and_gpt_only():
    cfg = _schema_cfg()
    assert [r for r in cfg.agent.models if cb._role_sub(cfg, r) is not None] == []  # no agentic shell by default
    _with_sub(cfg)
    assert cb._role_sub(cfg, "coder_light_short") == {"model": "gpt-6.2-sol", "effort": "medium", "max_calls": 3}
    cfg.agent.models.coder_light_short.sub.model = "claude-opus-5-5"
    with pytest.raises(ValueError, match="GPT"):
        cb._role_sub(cfg, "coder_light_short")


def test_codex_cmd_has_approval_never_minimal_home_and_input_cap(monkeypatch, tmp_path):
    home = tmp_path / "codexhome"
    home.mkdir()
    (home / "config.toml").write_text('model_provider = "x"\n')
    monkeypatch.setattr(cb, "CODEX_HOME", home)
    monkeypatch.setattr(cb, "CODEX_MAX_PROMPT_BYTES", 1000)
    seen = {}

    def fake_run(cmd, input=None, env=None, **kw):
        seen.update(cmd=cmd, input=input, env=env)
        Path(cmd[cmd.index("-o") + 1]).write_text("ANSWER")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(cb.subprocess, "run", fake_run)
    out, _ = cb._run_codex(model="gpt-6.2-sol", effort="medium", system_message=None, user_message="x" * 5000)
    assert out == "ANSWER"
    assert 'approval_policy="never"' in seen["cmd"] and "read-only" in seen["cmd"]
    assert "--ignore-user-config" not in seen["cmd"] and seen["env"]["CODEX_HOME"] == str(home)
    assert len(seen["input"].encode()) < 1200 and "TRUNCATED" in seen["input"]

    (home / "config.toml").unlink()  # no minimal home -> ignore the user's config instead
    cb._run_codex(model="gpt-6.2-sol", effort="medium", system_message=None, user_message="hi")
    assert "--ignore-user-config" in seen["cmd"] and seen["env"].get("CODEX_HOME") != str(home)


def test_agentic_generate_runs_neon_with_ask_sub(monkeypatch, tmp_path):
    cfg = _with_sub(_schema_cfg(tmp_path))
    seen = {}

    def fake_run(cmd, input=None, cwd=None, **kw):
        workdir = Path(cwd)
        helper = workdir / "ask_sub"
        seen.update(cmd=cmd, cwd=workdir, helper=helper.read_text(),
                    exec_ok=bool(helper.stat().st_mode & stat.S_IXUSR),
                    context=(workdir / "context.md").read_text())
        (workdir / "sub_calls.jsonl").write_text(json.dumps({"n": 1, "ok": True}) + "\n")
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"status": "SUCCESS", "response": "FINAL DIFF"}), "")

    monkeypatch.setattr(cb.subprocess, "run", fake_run)
    monkeypatch.setattr(cb, "_blocked_until", {})
    out = cb.generate("TASK BODY", cfg, role="coder_light_short", retry_delay=0)

    assert out == "FINAL DIFF"
    assert seen["cmd"][:2] == ["agy", "--model"] and "--dangerously-skip-permissions" in seen["cmd"]
    assert seen["cwd"].parent == tmp_path / "agentic"
    assert seen["exec_ok"] and "--model gpt-6.2-sol --effort medium --max-calls 3" in seen["helper"]
    assert "TASK BODY" in seen["context"]
    prompt = seen["cmd"][seen["cmd"].index("-p") + 1]
    assert prompt.startswith("## Delegation protocol") and "TASK BODY" in prompt


def test_agentic_role_falls_back_to_plain_call_when_agy_blocked(monkeypatch, tmp_path):
    cfg = _with_sub(_schema_cfg(tmp_path))
    monkeypatch.setattr(cb, "_blocked_until", {"agy": 1e18})
    monkeypatch.setattr(cb, "_run_agy_agentic", lambda **kw: pytest.fail("no agentic call on fallback"))
    monkeypatch.setattr(cb, "_run_claude", lambda **kw: ("FROM OPUS", {}))
    assert cb.generate("TASK", cfg, role="coder_light_short", retry_delay=0) == "FROM OPUS"


def test_ask_sub_prepends_context_and_enforces_budget(monkeypatch, tmp_path, capsys):
    import llm.ask_sub as ask_sub
    (tmp_path / "context.md").write_text("FULL TASK")
    (tmp_path / "req.md").write_text("do X")
    calls = []

    def fake_invoke(**kw):
        calls.append(kw)
        return "SUB ANSWER", 1.0, 0, 0, {}

    monkeypatch.setattr(ask_sub, "invoke_cli", fake_invoke)
    monkeypatch.chdir(tmp_path)
    args = ["--workdir", str(tmp_path), "--model", "gpt-6.2-astra", "--effort", "xhigh", "--max-calls", "1"]
    assert ask_sub.main(args + ["req.md"]) == 0
    assert "SUB ANSWER" in capsys.readouterr().out
    (call,) = calls
    assert call["cli"] == "codex" and call["model"] == "gpt-6.2-astra" and call["effort"] == "high"
    assert call["user_message"].startswith("FULL TASK") and "do X" in call["user_message"]
    assert (tmp_path / "sub_response_1.md").read_text() == "SUB ANSWER"

    assert ask_sub.main(args + ["req.md"]) == 2  # budget of 1 used up
    assert "REFUSED" in capsys.readouterr().out and len(calls) == 1
    log = [json.loads(l) for l in (tmp_path / "sub_calls.jsonl").read_text().splitlines()]
    assert [r["ok"] for r in log] == [True]


def test_plan_mode_to_coder_role():
    from agents.planner import coder_role_for, parse_planning_response, PLANNING_JSON_SCHEMA
    assert "mode" in PLANNING_JSON_SCHEMA["required"]
    for mode in ("surgical", "surgical_complex", "light", "light_short", "hillclimb"):
        assert coder_role_for({"mode": mode}) == f"coder_{mode}"
    assert coder_role_for({"mode": "nonsense"}) == "coder_surgical"
    parsed = parse_planning_response({"reason": "r", "module": ["model_design"], "plan": {"model_design": "p"}})
    assert parsed["mode"] == "surgical"


def test_every_routed_role_exists_in_config():
    from agents.planner import PLAN_MODES
    from agents.debug_agent import DEBUG_ROLES
    from agents.draft_agent import DRAFT_CODER_ROLES
    models = _schema_cfg().agent.models
    for role in [f"coder_{m}" for m in PLAN_MODES] + list(DEBUG_ROLES) + list(DRAFT_CODER_ROLES) + \
            ["coder_fusion", "aggregation_plan", "hillclimb_astra", "moonshot_plan", "coder_explore"]:
        assert models.get(role) is not None, role


def test_debug_escalation_by_depth():
    from agents.debug_agent import debug_role_for
    assert [debug_role_for(SimpleNamespace(debug_depth=d)) for d in range(4)] == \
        ["debug_1", "debug_2", "debug_3", "debug_3"]


def test_review_gate_is_read_only(monkeypatch):
    import agents.code_review_agent as cra
    agent = SimpleNamespace(task_desc="TASK", cfg=SimpleNamespace(pretrain_model_dir=""))
    parent = SimpleNamespace(code="a = 1\n")
    node = SimpleNamespace(id="n1", code="a = 2\n", parent=parent, plan="SECRET PLAN")
    seen = {}

    def fake_query(system_message, user_message, func_spec, role, cfg):
        seen.update(prompt=json.dumps(system_message), role=role, spec=func_spec)
        return {"needs_revision": True, "reasoning": "look-ahead in rolling window"}

    monkeypatch.setattr(cra, "query", fake_query)
    assert cra.run(agent, node) == "look-ahead in rolling window"
    assert seen["role"] == "code_review"
    assert "revised_code" not in seen["spec"].json_schema["properties"]
    assert "-a = 1" in seen["prompt"] and "+a = 2" in seen["prompt"]
    assert "SECRET PLAN" not in seen["prompt"]

    monkeypatch.setattr(cra, "query", lambda **kw: {"needs_revision": False, "reasoning": "clean"})
    assert cra.run(agent, node) is None


def _mode_cfg(mode):
    from omegaconf import OmegaConf
    from config import Config
    path = ROOT / "config" / "config.yaml"
    raw = OmegaConf.load(path)
    raw.llm_mode = mode
    import tempfile, os
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", dir=ROOT / "config", delete=False) as fh:
        OmegaConf.save(raw, fh.name)
    try:
        return OmegaConf.merge(OmegaConf.structured(Config), _load_cfg(Path(fh.name), use_cli_args=False))
    finally:
        os.unlink(fh.name)


def test_claude_mode_routes_every_role_to_claude(monkeypatch):
    import run as run_mod
    cfg = _mode_cfg("claude")
    assert cfg.llm_mode == "claude" and cfg.cli_fallback == ""
    routes = run_mod._role_routes(cfg)
    assert len(routes) >= 24 and {"hillclimb_astra", "moonshot_plan"} <= set(routes)
    for role, (model, effort, cli) in routes.items():
        assert cli == "claude", role
        assert model in ("claude-opus-5-5", "claude-sonnet-5-5"), role
        assert effort in ("medium", "high", "xhigh"), role
        assert cb._role_sub(cfg, role) is None and cb._role_workers(cfg, role) is None, role
    assert routes["coder_hillclimb"][:2] == ("claude-opus-5-5", "xhigh")
    assert routes["code_review"][:2] == ("claude-sonnet-5-5", "high")
    monkeypatch.setenv("MLEVOLVE_CLI_FALLBACK", "restored-after-test")
    run_mod.apply_llm_mode(cfg)  # passes the single-provider check
    assert cb._fallback_chain() == []


def test_mixed_mode_routes_and_unknown_mode_fails(monkeypatch):
    import run as run_mod
    cfg = _mode_cfg("mixed")
    assert cfg.llm_mode == "mixed" and cfg.cli_fallback is None
    assert cb.resolve_role_config(cfg, "code_review") == ("gpt-6.3-astra", "high", "codex")
    for role in ("draft", "improve", "evolution", "hillclimb_astra", "moonshot_plan", "code_review", "data_leakage"):
        assert cb.resolve_role_config(cfg, role) == ("gpt-6.3-astra", "high", "codex"), role
    for role in ("planner", "fusion", "aggregation_plan"):
        assert cb.resolve_role_config(cfg, role) == ("gemini-4-neon", "high", "agy"), role
    for role in ("coder_light", "coder_light_short"):
        assert cb.resolve_role_config(cfg, role) == ("claude-sonnet-5-5", "high", "claude"), role
    for role in ("coder_draft", "coder_hillclimb", "coder_explore", "coder_surgical_complex", "coder_fusion",
                 "aggregation", "debug", "debug_1", "debug_2", "debug_3"):
        assert cb.resolve_role_config(cfg, role) == ("claude-opus-5-5", "high", "claude"), role
    assert cb.resolve_role_config(cfg, "result_parse") == ("claude-sonnet-5-5", "high", "claude")
    with pytest.raises(ValueError, match="non-Claude"):
        cfg.llm_mode = "claude"
        run_mod.apply_llm_mode(cfg)
    with pytest.raises(ValueError, match="Unknown llm_mode"):
        _mode_cfg("nope")


def test_duet_mode_routes_every_role_to_duet_and_nowhere_else(monkeypatch):
    import run as run_mod
    cfg, claude = _mode_cfg("duet"), _mode_cfg("claude")
    assert cfg.llm_mode == "duet" and cfg.cli_fallback == ""
    routes = run_mod._role_routes(cfg)
    assert set(routes) == set(run_mod._role_routes(claude))
    for role, (_, _, cli) in routes.items():
        assert cli == "duet", role
        assert cb._role_sub(cfg, role) is None and cb._role_workers(cfg, role) is None, role
    monkeypatch.setenv("MLEVOLVE_CLI_FALLBACK", "restored-after-test")
    run_mod.apply_llm_mode(cfg)
    assert cb._candidates("duet", "claude-duet") == [("duet", "claude-duet")]  # never reaches the Claude plan
    claude.llm_mode = "duet"
    with pytest.raises(ValueError, match="non-Duet"):
        run_mod.apply_llm_mode(claude)
