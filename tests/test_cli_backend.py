"""Automated tests for CLI-only 11-role LLM backend (agy / claude / codex)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import _load_cfg
from llm import FunctionSpec, generate, normalize_schema_for_codex, query, resolve_role_config


EXPECTED_ROLES = {  # Dual-Engine routing table (config.yaml agent.models)
    "draft": ("gpt-6.3-astra", "high", "codex"),
    "planner": ("gemini-4-neon", "high", "agy"),
    "improve": ("gpt-6.3-astra", "high", "codex"),
    "evolution": ("gpt-6.3-astra", "high", "codex"),
    "fusion": ("gemini-4-neon", "high", "agy"),
    "aggregation_plan": ("gemini-4-neon", "high", "agy"),
    "aggregation": ("claude-opus-5-5", "high", "claude"),
    "hillclimb_astra": ("gpt-6.3-astra", "high", "codex"),
    "moonshot_plan": ("gpt-6.3-astra", "high", "codex"),
    "coder": ("claude-opus-5-5", "medium", "claude"),
    "coder_draft": ("claude-opus-5-5", "high", "claude"),
    "coder_hillclimb": ("claude-opus-5-5", "high", "claude"),
    "coder_explore": ("claude-opus-5-5", "high", "claude"),
    "coder_surgical": ("claude-opus-5-5", "medium", "claude"),
    "coder_surgical_complex": ("claude-opus-5-5", "high", "claude"),
    "coder_light": ("claude-sonnet-5-5", "high", "claude"),
    "coder_light_short": ("claude-sonnet-5-5", "high", "claude"),
    "coder_fusion": ("claude-opus-5-5", "high", "claude"),
    "debug": ("claude-opus-5-5", "high", "claude"),
    "debug_1": ("claude-opus-5-5", "high", "claude"),
    "debug_2": ("claude-opus-5-5", "high", "claude"),
    "debug_3": ("claude-opus-5-5", "high", "claude"),
    "code_review": ("gpt-6.3-astra", "high", "codex"),
    "data_leakage": ("gpt-6.3-astra", "high", "codex"),
    "result_parse": ("claude-sonnet-5-5", "high", "claude"),
}


def test_all_11_roles_resolution():
    cfg = _load_cfg(ROOT / "config" / "config.yaml", use_cli_args=False)
    for role, expected in EXPECTED_ROLES.items():
        actual = resolve_role_config(cfg, role)
        assert actual == expected, f"Role {role}: expected {expected}, got {actual}"


def test_codex_schema_normalization():
    raw_schema = {
        "type": "object",
        "properties": {
            "needs_revision": {"type": "boolean"},
            "reasoning": {"type": "string"},
            "revised_code": {"type": "string"},
        },
        "required": ["needs_revision", "reasoning"],
    }
    norm = normalize_schema_for_codex(raw_schema)
    assert norm["additionalProperties"] is False
    assert set(norm["required"]) == {"needs_revision", "reasoning", "revised_code"}
    assert norm["properties"]["revised_code"]["type"] == ["string", "null"]
    assert norm["properties"]["needs_revision"]["type"] == "boolean"


@pytest.mark.skipif(os.environ.get("RUN_LIVE_CLI_TESTS") != "1", reason="Set RUN_LIVE_CLI_TESTS=1 for live CLI calls")
def test_live_cli_three_families():
    cfg = _load_cfg(ROOT / "config" / "config.yaml", use_cli_args=False)
    spec = FunctionSpec(
        name="ping_check",
        json_schema={
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "family": {"type": "string"},
            },
            "required": ["ok", "family"],
        },
        description="Return ok=true and family name.",
    )

    # 1. agy (gemini-4-neon)
    agy_txt = generate("Reply with exactly: PING_AGY", cfg=cfg, role="improve", max_retries=1)
    assert "PING_AGY" in agy_txt

    # 2. claude (claude-sonnet-5-5) structured
    claude_obj = query("Return ok=true and family='claude'.", None, func_spec=spec, cfg=cfg, role="result_parse", max_retries=1)
    assert isinstance(claude_obj, dict) and claude_obj["ok"] is True

    # 3. codex (gpt-6.2-sol) structured
    codex_obj = query("Return ok=true and family='codex'.", None, func_spec=spec, cfg=cfg, role="data_leakage", max_retries=1)
    assert isinstance(codex_obj, dict) and codex_obj["ok"] is True


def test_agy_quota_falls_back_to_claude_opus(monkeypatch):
    import llm.cli_backend as cb

    calls = []

    def fake_agy(**kw):
        calls.append("agy")
        raise RuntimeError("agy CLI failed (rc=3): stderr=error: Individual quota reached. Resets in 2h35m36s.")

    def fake_claude(**kw):
        calls.append(("claude", kw["model"]))
        assert kw["user_message"].count("[Structured Output Requirement]") == 1
        return {"ok": True}, {}

    monkeypatch.setattr(cb, "_run_agy", fake_agy_via_classifier(fake_agy))
    monkeypatch.setattr(cb, "_run_claude", fake_claude)
    monkeypatch.setattr(cb, "_blocked_until", {})
    kw = dict(cli="agy", model="gemini-4-neon", effort="high", system_message=None,
              user_message="hi", json_schema={"type": "object"}, retry_delay=0)

    assert cb.invoke_cli(**kw)[0] == {"ok": True}
    assert calls == ["agy", ("claude", "claude-opus-5-5")]
    assert 2 * 3600 < cb._blocked_until["agy"] - time.time() < 3 * 3600

    cb.invoke_cli(**kw)  # blocked: agy is skipped entirely
    assert calls[2:] == [("claude", "claude-opus-5-5")]


def fake_agy_via_classifier(raw):
    """Wrap a fake that raises the old free-text agy error so it goes through `_cli_failure`."""
    import llm.cli_backend as cb

    def run(**kw):
        try:
            return raw(**kw)
        except RuntimeError as exc:
            raise cb._cli_failure("agy", 3, "", str(exc)) from None
    return run


# ---------------------------------------------------------------------------
# P0: provider-level failure handling
# ---------------------------------------------------------------------------

CLAUDE_429 = json.dumps({
    "type": "result", "subtype": "success", "is_error": True, "api_error_status": 429,
    "api_error_type": "rate_limit_error", "api_error": "usage_limit_reached",
    "result": "You've hit your 5-hour limit · resets 3:40pm (Asia/Seoul)",
    "terminal_reason": "api_error", "duration_api_ms": 0,
    "usage": {"input_tokens": 0, "output_tokens": 0},
})

KST = ZoneInfo("Asia/Seoul")


@pytest.fixture
def cb(monkeypatch):
    import llm.cli_backend as cb
    monkeypatch.setattr(cb, "_blocked_until", {})
    for name, fresh in (("_probe_at", {}), ("_probe_interval", {}), ("_block_events", [])):
        monkeypatch.setattr(cb, name, fresh)
    monkeypatch.delenv("MLEVOLVE_CLI_FALLBACK", raising=False)
    monkeypatch.setattr(cb.time, "sleep", lambda s: None)
    return cb


def _kw(cli="claude", model="claude-sonnet-5-5", **extra):
    return dict(cli=cli, model=model, effort="medium", system_message=None,
                user_message="hi", retry_delay=0, **extra)


def test_claude_429_json_is_parsed_into_rate_limit_error(cb, monkeypatch):
    def fake_run(cmd, **kw):
        assert cmd[0] == "claude"
        return subprocess.CompletedProcess(cmd, 1, stdout=CLAUDE_429, stderr="")

    now = datetime(2026, 12, 8, 13, 0, tzinfo=KST).timestamp()  # fixed: after 15:40 the message means tomorrow
    monkeypatch.setattr(cb.time, "time", lambda: now)
    monkeypatch.setattr(cb.subprocess, "run", fake_run)
    with pytest.raises(cb.CLIRateLimitError) as ei:
        cb._run_claude(model="claude-sonnet-5-5", effort="medium", system_message=None, user_message="hi")
    err = ei.value
    assert (err.backend, err.status, err.error_type, err.error, err.terminal_reason) == (
        "claude", 429, "rate_limit_error", "usage_limit_reached", "api_error")
    assert "usage_limit_reached" in str(err) and "resets 3:40pm" in str(err)
    reset = datetime.fromtimestamp(err.reset_at, KST)
    assert (reset.hour, reset.minute) == (15, 41)  # 15:40 KST + 60s margin
    assert 0 < err.reset_at - now <= 24 * 3600


def test_claude_is_error_payload_with_rc0_is_classified(cb, monkeypatch):
    monkeypatch.setattr(cb.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=CLAUDE_429, stderr=""))
    with pytest.raises(cb.CLIRateLimitError):
        cb._run_claude(model="m", effort="medium", system_message=None, user_message="hi")


@pytest.mark.parametrize("text, hm", [
    ("You've hit your 5-hour limit · resets 3:40pm (Asia/Seoul)", (15, 40)),
    ("resets 3:40 PM (Asia/Seoul)", (15, 40)),
    ("resets 3pm (Asia/Seoul)", (15, 0)),
    ("resets 15:40 (Asia/Seoul)", (15, 40)),
    ("resets 9am (Asia/Seoul)", (9, 0)),  # already past today -> tomorrow 09:00
    ("resets 12am (Asia/Seoul)", (0, 0)),
])
def test_parse_reset_clock_times_with_timezone(cb, text, hm):
    now = datetime(2026, 12, 8, 13, 0, tzinfo=KST).timestamp()
    reset = cb._parse_reset_at(text, now=now)
    target = datetime(2026, 12, 8, *hm, tzinfo=KST)
    if target.timestamp() <= now:
        target += timedelta(days=1)
    assert reset == pytest.approx(target.timestamp() + cb.RESET_MARGIN_SECONDS)


def test_parse_reset_without_timezone_uses_local_time(cb):
    local_now = datetime.now().astimezone().replace(hour=13, minute=0, second=0, microsecond=0)
    reset = cb._parse_reset_at("resets 3:40pm", now=local_now.timestamp())
    assert reset == pytest.approx(local_now.replace(hour=15, minute=40).timestamp() + cb.RESET_MARGIN_SECONDS)


def test_parse_reset_durations_and_fallbacks(cb):
    now = 1_000_000.0
    m = cb.RESET_MARGIN_SECONDS
    assert cb._parse_reset_at("Individual quota reached. Resets in 2h35m36s.", now) == now + 9336 + m
    assert cb._parse_reset_at("try again in 3 hours, 5 minutes", now) == now + 3 * 3600 + 300 + m
    assert cb._parse_reset_at("Rate limited, try again in 2 days", now) == now + 2 * 86400 + m
    assert cb._parse_reset_at("rate limited", now) is None
    # Reset time that just passed (stale message): short block, not ~24h.
    now_kst = datetime(2026, 12, 8, 15, 41, tzinfo=KST).timestamp()
    assert cb._parse_reset_at("resets 3:40pm (Asia/Seoul)", now_kst) == now_kst + m


def test_unparseable_limit_uses_default_cooldown(cb):
    err = cb._cli_failure("codex", 1, "", "ERROR: 429 Too Many Requests")
    assert isinstance(err, cb.CLIRateLimitError)
    assert err.reset_at - time.time() == pytest.approx(cb.DEFAULT_RATE_LIMIT_COOLDOWN, abs=5)


def test_failure_classification(cb):
    auth = cb._cli_failure("claude", 1, json.dumps({"is_error": True, "api_error_status": 401,
                                                    "result": "Invalid API key"}), "")
    assert isinstance(auth, cb.CLIProviderError) and auth.kind == "auth" and auth.blocked_until
    transient = cb._cli_failure("claude", 1, json.dumps({"is_error": True, "api_error_status": 529,
                                                         "result": "Overloaded"}), "")
    assert transient.kind == "transient" and transient.blocked_until is None
    plain = cb._cli_failure("claude", 2, "not json", "error: unknown option --foo")
    assert type(plain) is RuntimeError and not cb.is_provider_error(plain)
    # Prompt echo mentioning OPEC quotas must not be mistaken for a provider quota.
    echo = "user\nOPEC+ production quota cuts and rate of change...\n" + "x" * 3000 + "\nerror: sandbox crashed"
    assert type(cb._cli_failure("codex", 1, echo, "")) is RuntimeError


def test_rate_limit_blocks_backend_falls_back_and_is_not_retried(cb, monkeypatch):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd[0])
        return subprocess.CompletedProcess(cmd, 1, stdout=CLAUDE_429, stderr="")

    def fake_codex(**kw):
        calls.append(("codex", kw["model"]))
        return "ok from codex", {}

    monkeypatch.setattr(cb.subprocess, "run", fake_run)
    monkeypatch.setattr(cb, "_run_codex", fake_codex)

    out = cb.invoke_cli(**_kw(max_retries=3))
    assert out[0] == "ok from codex"
    assert calls == ["claude", ("codex", "gpt-6.2-sol")]  # one claude subprocess, no 3x retry
    assert cb._blocked_until["claude"] > time.time()

    cb.invoke_cli(**_kw())  # claude blocked: no claude subprocess at all
    assert calls[2:] == [("codex", "gpt-6.2-sol")]


def test_block_state_is_shared_across_threads(cb, monkeypatch):
    claude_calls = []
    monkeypatch.setattr(cb, "_run_claude", lambda **kw: claude_calls.append(1) or ("x", {}))
    monkeypatch.setattr(cb, "_run_codex", lambda **kw: ("codex", {}))
    cb._block_backend("claude", time.time() + 600, "test")

    with ThreadPoolExecutor(max_workers=8) as pool:
        outs = list(pool.map(lambda _: cb.invoke_cli(**_kw())[0], range(16)))
    assert outs == ["codex"] * 16 and claude_calls == []


def test_fallback_chain_is_configurable(cb, monkeypatch):
    monkeypatch.setenv("MLEVOLVE_CLI_FALLBACK", "agy:gemini-x")
    seen = []
    monkeypatch.setattr(cb, "_run_agy", lambda **kw: seen.append(kw["model"]) or ("agy", {}))
    monkeypatch.setattr(cb, "_run_codex", lambda **kw: pytest.fail("codex not in chain"))
    cb._block_backend("claude", time.time() + 600, "test")
    assert cb.invoke_cli(**_kw())[0] == "agy" and seen == ["gemini-x"]


@pytest.mark.parametrize("cli, model, first", [
    ("agy", "gemini-4-neon", ("claude", "claude-opus-5-5")),
    ("claude", "claude-sonnet-5-5", ("codex", "gpt-6.2-sol")),
    ("codex", "gpt-6.2-sol", ("claude", "claude-opus-5-5")),
])
def test_only_first_fallback_is_used(cb, cli, model, first):
    assert cb._candidates(cli, model) == [(cli, model), first]


def test_no_second_fallback_when_primary_and_first_fallback_blocked(cb, monkeypatch):
    for name in ("agy", "claude", "codex"):
        monkeypatch.setattr(cb, f"_run_{name}", lambda **kw: pytest.fail("no subprocess expected"))
    cb._block_backend("claude", time.time() + 3600, "test")
    cb._block_backend("codex", time.time() + 3600, "test")
    with pytest.raises(cb.CLIRateLimitError):  # agy (2nd fallback) must not be tried
        cb.invoke_cli(**_kw())


def test_transient_provider_error_is_retried_with_backoff(cb, monkeypatch):
    attempts = []

    def flaky(**kw):
        attempts.append(1)
        if len(attempts) < 3:
            raise cb.CLIProviderError("overloaded", backend="claude", kind="transient", status=529)
        return "fine", {}

    monkeypatch.setattr(cb, "_run_claude", flaky)
    assert cb.invoke_cli(**_kw(max_retries=3))[0] == "fine"
    assert len(attempts) == 3 and "claude" not in cb._blocked_until


def test_all_blocked_waits_once_for_earliest_reset(cb, monkeypatch):
    now = time.time()
    for name, delay in (("claude", 50), ("codex", 20), ("agy", 90)):
        cb._block_backend(name, now + delay, "test")
    sleeps = []

    def fake_sleep(s):
        sleeps.append(s)
        del cb._blocked_until["codex"]  # time passes: codex resets first

    monkeypatch.setattr(cb.time, "sleep", fake_sleep)
    monkeypatch.setattr(cb, "_run_claude", lambda **kw: pytest.fail("claude still blocked"))
    monkeypatch.setattr(cb, "_run_codex", lambda **kw: ("codex after wait", {}))
    assert cb.invoke_cli(**_kw())[0] == "codex after wait"
    assert len(sleeps) == 1 and 15 < sleeps[0] <= 20


def test_all_blocked_long_reset_raises_without_subprocess(cb, monkeypatch):
    for name in ("claude", "codex", "agy"):
        cb._block_backend(name, time.time() + 3 * 3600, "test")
    monkeypatch.setattr(cb.subprocess, "run", lambda *a, **k: pytest.fail("no subprocess while blocked"))
    monkeypatch.setattr(cb.time, "sleep", lambda s: pytest.fail("must not sleep hours in a worker"))
    with pytest.raises(cb.CLIRateLimitError) as ei:
        cb.invoke_cli(**_kw())
    assert ei.value.backend == "all"
    assert cb.provider_unblock_at() == pytest.approx(time.time() + 3 * 3600, abs=5)


def test_all_blocked_still_blocked_after_wait_raises(cb, monkeypatch):
    for name in ("claude", "codex", "agy"):
        cb._block_backend(name, time.time() + 30, "test")
    sleeps = []
    monkeypatch.setattr(cb.time, "sleep", sleeps.append)  # time does not advance
    with pytest.raises(cb.CLIRateLimitError):
        cb.invoke_cli(**_kw())
    assert len(sleeps) == 1  # waited exactly once, no busy loop


def test_blocked_backend_is_probed_and_unblocked_when_it_answers(cb, monkeypatch):
    clock = [1_000_000.0]
    monkeypatch.setattr(cb.time, "time", lambda: clock[0])
    calls, answers = [], [False, True]

    def run_claude(**kw):
        calls.append((kw["model"], kw["user_message"]))
        if not answers.pop(0):
            raise cb.CLIRateLimitError("still limited", backend="claude", kind="rate_limit",
                                       blocked_until=clock[0] + 4 * 3600)
        return ("PONG", 0.1, 1, 1, {})

    monkeypatch.setattr(cb, "_run_claude", run_claude)
    cb._block_backend("claude", clock[0] + 4 * 3600, "5-hour limit")
    cb._block_backend("agy", clock[0] + 4 * 3600, "weekly limit")        # no probe model: waits for its reset
    assert cb.recent_blocks() == 1 and cb.probe_blocked() == [] and calls == []   # not due yet
    clock[0] += cb.PROBE_INTERVAL
    assert cb.probe_blocked() == [] and len(calls) == 1 and "claude" in cb._blocked_until
    clock[0] += cb.PROBE_INTERVAL                                         # the next check is 1.5 intervals away
    assert cb.probe_blocked() == [] and len(calls) == 1
    clock[0] += cb.PROBE_INTERVAL
    assert cb.probe_blocked() == ["claude"] and calls[-1][0] == cb.PROBE_MODELS["claude"]
    assert "claude" not in cb._blocked_until and "agy" in cb._blocked_until and cb.probe_blocked() == []


def test_auth_block_is_not_probed(cb, monkeypatch):
    monkeypatch.setattr(cb, "_run_claude", lambda **kw: pytest.fail("an auth block must wait"))
    cb._block_backend("claude", time.time() + 3600, "401", kind="auth")
    assert cb._probe_at == {} and cb.probe_blocked() == [] and cb.recent_blocks() == 0


def test_review_and_leakage_audit_do_not_pass_nodes_while_the_provider_is_down(cb, monkeypatch):
    from types import SimpleNamespace
    from agents import code_review_agent, data_leakage_agent

    def down(**kw):
        raise cb.CLIRateLimitError("All CLI backends blocked", backend="all", kind="rate_limit",
                                   blocked_until=time.time() + 60)

    node = SimpleNamespace(id="n", code="x = 1\n", parent=None, plan="p", term_out="", analysis="", raw_mae=3.0,
                           metric=SimpleNamespace(value=3.0))
    agent = SimpleNamespace(task_desc="t", cfg=SimpleNamespace(pretrain_model_dir=""), data_preview="",
                            metric_maximize=False)
    monkeypatch.setattr(code_review_agent, "query", down)
    with pytest.raises(cb.CLIRateLimitError):
        code_review_agent.run(agent, node)
    monkeypatch.setattr(data_leakage_agent, "query", down)
    with pytest.raises(cb.CLIRateLimitError):
        data_leakage_agent.run(agent, node)
    monkeypatch.setattr(code_review_agent, "query", lambda **kw: (_ for _ in ()).throw(ValueError("bad json")))
    assert code_review_agent.run(agent, node) is None  # a broken answer is not a provider outage


def test_is_provider_error_follows_exception_chain(cb):
    base = cb.CLIRateLimitError("limit", backend="claude", kind="rate_limit", blocked_until=1.0)
    try:
        try:
            raise base
        except Exception as e:
            raise ValueError("planner failed") from e
    except ValueError as wrapped:
        assert cb.is_provider_error(wrapped)
    assert not cb.is_provider_error(ValueError("bad diff"))
    assert cb.provider_unblock_at() == 0.0


def _schema_cfg():
    """config.yaml merged into the structured schema, exactly as load_cfg does."""
    from omegaconf import OmegaConf
    from config import Config
    return OmegaConf.merge(OmegaConf.structured(Config), _load_cfg(use_cli_args=False))


def test_idea_workers_feed_lead(monkeypatch):
    """Roles with `workers`: n codex workers propose in parallel, the lead gets every proposal."""
    import llm.cli_backend as cb

    cfg = _schema_cfg()
    from config import WorkersConfig
    cfg.agent.models.planner.workers = WorkersConfig(model="gpt-6.2-sol", effort="high", n=3)  # not in config.yaml now
    assert cb._role_workers(cfg, "planner") == ("gpt-6.2-sol", "high", 3)
    assert cb._role_workers(cfg, "coder") is None

    worker_calls, lead_calls = [], []

    def fake_codex(**kw):
        assert kw["model"] == "gpt-6.2-sol" and kw["effort"] == "high" and kw["json_schema"] is None
        worker_calls.append(kw["user_message"])
        i = len(worker_calls)
        if i == 2:
            raise ValueError("worker boom")  # one failed worker is skipped
        return f"IDEA-{i}", {}

    def fake_agy(**kw):
        lead_calls.append(kw)
        return {"plan": "final"}, {}

    monkeypatch.setattr(cb, "_run_codex", fake_codex)
    monkeypatch.setattr(cb, "_run_agy", fake_agy)
    monkeypatch.setattr(cb, "_blocked_until", {})
    out = generate("TASK", cfg, role="planner", json_schema={"type": "object"}, retry_delay=0)

    assert json.loads(out) == {"plan": "final"}
    assert len(worker_calls) == 3 and all("idea worker" in m for m in worker_calls)
    (lead,) = lead_calls
    assert lead["model"] == "gemini-4-neon" and lead["json_schema"] == {"type": "object"}
    assert "## Worker proposals (gpt-6.2-sol)" in lead["user_message"]
    assert sum(f"IDEA-{i}" in lead["user_message"] for i in (1, 3)) == 2


def test_idea_workers_all_fail_lead_answers_alone(monkeypatch):
    import llm.cli_backend as cb

    def fake_codex(**kw):
        raise ValueError("down")

    lead = {}
    monkeypatch.setattr(cb, "_run_codex", fake_codex)
    monkeypatch.setattr(cb, "_run_agy", lambda **kw: (lead.update(kw) or "PLAN", {}))
    monkeypatch.setattr(cb, "_blocked_until", {})
    assert generate("TASK", _schema_cfg(), role="planner", retry_delay=0) == "PLAN"
    assert "Worker proposals" not in lead["user_message"]
