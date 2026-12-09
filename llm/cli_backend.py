"""Pure CLI-only LLM backend routing across `agy -p`, `claude -p`, and `codex exec`.

Zero external HTTP/SDK API dependencies. Every model invocation runs through
the local authenticated CLI tools specified for each MLEvolve role.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from typing import Any

from .types import (
    FunctionSpec,
    OutputType,
    PromptType,
    compile_prompt_to_md,
    extract_json_object,
    normalize_schema_for_codex,
    strip_think_blocks,
)

logger = logging.getLogger("MLEvolve")

# Keep agy CLI argument comfortably below macOS ARG_MAX (1 MiB)
AGY_MAX_PROMPT_BYTES = 500_000
CLAUDE_MAX_SYS_PROMPT_BYTES = 200_000
DEFAULT_CLI_TIMEOUT = 600

# ---------------------------------------------------------------------------
# Provider-level failure handling.
# A usage-limit / auth failure blocks the whole backend (shared by every worker
# thread) until its reset time; calls are re-routed along the fallback chain and
# no subprocess is spawned for a blocked backend.
# ponytail: module-global state, per-process only (one MLEvolve run = one process).
# ---------------------------------------------------------------------------
DEFAULT_FALLBACK_CHAIN = "claude:claude-opus-5-5,codex:gpt-6.2-sol,agy:gemini-4-neon"
DEFAULT_RATE_LIMIT_COOLDOWN = 1800.0  # reset time not parseable
AUTH_BLOCK_SECONDS = 1800.0
RESET_MARGIN_SECONDS = 60.0
MAX_BLOCKED_WAIT_SECONDS = 900.0  # longest in-thread wait when every backend is blocked
MAX_FALLBACKS = 1  # primary + first fallback only (no 2nd-level fallback)

_block_lock = threading.Lock()
_blocked_until: dict[str, float] = {}


class CLIProviderError(RuntimeError):
    """LLM CLI failed for a provider/infrastructure reason (limit, auth, network, 5xx)."""

    def __init__(self, message: str, *, backend: str, kind: str, status: int | None = None,
                 error_type: str | None = None, error: str | None = None,
                 terminal_reason: str | None = None, blocked_until: float | None = None):
        super().__init__(message)
        self.backend = backend
        self.kind = kind  # "rate_limit" | "auth" | "transient"
        self.status = status
        self.error_type = error_type
        self.error = error
        self.terminal_reason = terminal_reason
        self.blocked_until = blocked_until  # None = transient, retry normally


class CLIRateLimitError(CLIProviderError):
    """Usage limit / HTTP 429. `reset_at` is an epoch timestamp."""

    @property
    def reset_at(self) -> float | None:
        return self.blocked_until


def is_provider_error(exc: BaseException | None) -> bool:
    """True if `exc` (or anything in its cause/context chain) is a CLIProviderError."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, CLIProviderError):
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


_DURATION_UNIT = re.compile(
    r"[\s,]*(?:and\s+)?(\d+)\s*(days?|d|hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)(?![a-z])", re.I
)
_UNIT_SECONDS = {"d": 86400, "h": 3600, "m": 60, "s": 1}
_RESET_IN = re.compile(r"(?:resets?|try again)\s+in\b", re.I)
_RESET_AT = re.compile(
    r"resets?\s+(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*([ap])?\.?m?\.?(?![\w:])(?:\s*\(([^)]+)\))?", re.I
)


def _parse_reset_at(text: str, now: float | None = None) -> float | None:
    """Epoch time a usage limit resets, parsed from CLI error text; None if not found.

    Handles "Resets in 2h35m36s", "try again in 3 hours 5 minutes",
    "resets 3:40pm (Asia/Seoul)", "resets 3pm", "resets 15:40".
    """
    now = time.time() if now is None else now
    m = _RESET_IN.search(text)
    if m:
        pos, total = m.end(), 0
        while (u := _DURATION_UNIT.match(text, pos)):
            total += int(u[1]) * _UNIT_SECONDS[u[2][0].lower()]
            pos = u.end()
        if total:
            return now + total + RESET_MARGIN_SECONDS

    m = _RESET_AT.search(text)
    if not m:
        return None
    hour, minute, ampm, tz_name = int(m[1]), int(m[2] or 0), (m[3] or "").lower(), m[4]
    if ampm:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if ampm == "p" else 0)
    if hour > 23 or minute > 59:
        return None
    tz = None
    if tz_name:
        try:
            tz = ZoneInfo(tz_name.strip())
        except (ZoneInfoNotFoundError, ValueError):
            tz = None
    now_dt = datetime.fromtimestamp(now, tz=tz) if tz else datetime.fromtimestamp(now).astimezone()
    target = now_dt.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now_dt:
        target += timedelta(days=1)
    delta = target.timestamp() - now
    if delta > 23 * 3600:  # reset time just passed (stale message / clock skew): short block only
        return now + RESET_MARGIN_SECONDS
    return now + delta + RESET_MARGIN_SECONDS


_RATE_LIMIT_RE = re.compile(
    r"usage[_ ]limit|rate[_ ]limit|quota (?:reached|exceeded|exhausted)|exceeded .{0,30}quota|"
    r"RESOURCE_EXHAUSTED|too many requests|hit your .{0,20}limit", re.I
)  # not bare "quota": HARF prompts talk about OPEC quotas
_AUTH_RE = re.compile(
    r"authenticat|unauthori[sz]ed|not logged in|please (?:run )?/?login|invalid api key|permission denied", re.I
)
_TRANSIENT_RE = re.compile(
    r"overloaded|ECONNRESET|ETIMEDOUT|ENOTFOUND|network error|connection (?:reset|refused|error)|"
    r"service unavailable|internal server error|bad gateway|gateway timeout", re.I
)


def _cli_failure(backend: str, rc: int | None, stdout: str, stderr: str,
                 payload: dict[str, Any] | None = None) -> Exception:
    """Build a structured exception for a failed CLI call, preserving the CLI's error JSON."""
    if payload is None:
        try:
            payload = extract_json_object(stdout) if "{" in (stdout or "") else {}
        except ValueError:
            payload = {}
    status = payload.get("api_error_status")
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError):
        status = None
    error_type = payload.get("api_error_type")
    error = payload.get("api_error") or payload.get("error")
    result = payload.get("result")
    terminal_reason = payload.get("terminal_reason")

    detail_parts = [str(x) for x in (error_type, error, result) if x]
    if not payload:  # tail only: codex echoes the (long) prompt at the start of stdout
        detail_parts.append((stdout or "").strip()[-2000:])
    detail_parts.append((stderr or "").strip()[:2000])
    text = " | ".join(p for p in detail_parts if p)
    message = (
        f"{backend} CLI failed (rc={rc}, status={status}, type={error_type}, error={error}, "
        f"terminal_reason={terminal_reason}): {str(result or '').strip()[:500]} "
        f"stderr={(stderr or '').strip()[:500]}"
        + ("" if payload else f" stdout={(stdout or '').strip()[:300]}")
    )
    common = dict(backend=backend, status=status, error_type=error_type,
                  error=str(error) if error is not None else None, terminal_reason=terminal_reason)

    if status == 429 or _RATE_LIMIT_RE.search(text):
        reset_at = _parse_reset_at(text) or time.time() + DEFAULT_RATE_LIMIT_COOLDOWN
        return CLIRateLimitError(message, kind="rate_limit", blocked_until=reset_at, **common)
    if status in (401, 403) or _AUTH_RE.search(text):
        return CLIProviderError(message, kind="auth", blocked_until=time.time() + AUTH_BLOCK_SECONDS, **common)
    if (status is not None and (status >= 500 or status == 408)) or _TRANSIENT_RE.search(text) \
            or terminal_reason == "api_error":
        return CLIProviderError(message, kind="transient", **common)
    return RuntimeError(message)


def _fallback_chain() -> list[tuple[str, str]]:
    """Ordered `(cli, model)` fallbacks. Override with env MLEVOLVE_CLI_FALLBACK="claude:model,codex:model"."""
    spec = os.environ.get("MLEVOLVE_CLI_FALLBACK", DEFAULT_FALLBACK_CHAIN)
    chain = []
    for item in spec.split(","):
        cli, _, model = item.strip().partition(":")
        if cli and model:
            chain.append((cli.strip().lower(), model.strip()))
    return chain


_RUNNERS = ("agy", "claude", "codex")


def _block_backend(backend: str, until: float, reason: str) -> None:
    with _block_lock:
        if until <= _blocked_until.get(backend, 0.0):
            return
        _blocked_until[backend] = until
    logger.warning(
        "[CLI:%s] provider blocked for %.0f min (until %s): %s",
        backend, (until - time.time()) / 60, time.strftime("%H:%M:%S", time.localtime(until)), reason[:300],
    )


def _candidates(cli: str, model: str) -> list[tuple[str, str]]:
    fallbacks = [(c, m) for c, m in _fallback_chain() if c != cli]
    return [(cli, model)] + fallbacks[:MAX_FALLBACKS]


def _first_unblocked(cands: list[tuple[str, str]]) -> tuple[str, str] | None:
    now = time.time()
    with _block_lock:
        return next(((c, m) for c, m in cands if _blocked_until.get(c, 0.0) <= now), None)


def provider_unblock_at() -> float:
    """If every backend is blocked, the epoch time the first one unblocks; else 0.0."""
    backends = {"agy", "claude", "codex"} | {c for c, _ in _fallback_chain()}
    now = time.time()
    with _block_lock:
        times = [_blocked_until.get(b, 0.0) for b in backends]
    return min(times) if all(t > now for t in times) else 0.0

_ROLE_ALIASES = {
    "code": "coder",
    "feedback": "result_parse",
}


def resolve_cli(model: str, explicit_cli: str | None = None) -> str:
    """Resolve which local CLI handles a given model."""
    if explicit_cli and explicit_cli.lower() not in ("auto", "none", ""):
        cli = explicit_cli.lower()
        if cli not in _RUNNERS:
            raise ValueError(f"Unsupported CLI backend: {explicit_cli}")
        return cli

    m = (model or "").lower()
    if m.startswith("gemini"):
        return "agy"
    if m.startswith("claude") or m in ("sonnet", "opus", "haiku"):
        return "claude"
    if m.startswith("gpt") or m.startswith("o1") or m.startswith("o3") or m.startswith("o4"):
        return "codex"
    raise ValueError(f"Cannot infer CLI backend for model {model!r}; set cli explicitly")


def _role_cfg(cfg: Any, role: str | None) -> Any:
    resolved_role = _ROLE_ALIASES.get(role or "coder", role or "coder")
    models_cfg = getattr(getattr(cfg, "agent", None), "models", None)
    if models_cfg is None:
        return None
    if isinstance(models_cfg, dict):
        return models_cfg.get(resolved_role)
    return getattr(models_cfg, resolved_role, None)


def resolve_role_config(
    cfg: Any,
    role: str | None = None,
    *,
    model: str | None = None,
    effort: str | None = None,
) -> tuple[str, str, str]:
    """Return `(model, effort, cli)` for a named MLEvolve role."""
    resolved_role = _ROLE_ALIASES.get(role or "coder", role or "coder")
    role_cfg = _role_cfg(cfg, resolved_role)
    if role_cfg is None:
        role_cfg = _role_cfg(cfg, "coder")

    final_model = model or (getattr(role_cfg, "model", None) if role_cfg is not None else None)
    if not final_model:
        raise ValueError(f"No model configured for role={resolved_role!r}")

    final_effort = effort or (getattr(role_cfg, "effort", None) if role_cfg is not None else None) or "medium"
    explicit_cli = getattr(role_cfg, "cli", None) if role_cfg is not None else None
    final_cli = resolve_cli(final_model, explicit_cli)
    return final_model, final_effort, final_cli


WORKER_PROPOSAL_MAX_CHARS = 6000


def _role_workers(cfg: Any, role: str | None) -> tuple[str, str, int] | None:
    """`(model, effort, n)` of the idea workers configured under `agent.models.<role>.workers`."""
    role_cfg = _role_cfg(cfg, role)
    workers = role_cfg.get("workers") if isinstance(role_cfg, dict) else getattr(role_cfg, "workers", None)
    if not workers:
        return None
    get = workers.get if isinstance(workers, dict) else (lambda k, d=None: getattr(workers, k, d))
    n = int(get("n", 0) or 0)
    model = get("model")
    if n <= 0 or not model:
        return None
    return str(model), str(get("effort", "medium") or "medium"), n


def _worker_proposals(sys_msg: str | None, usr_msg: str, model: str, effort: str, n: int,
                      role: str, timeout: int) -> list[str]:
    """Ask `n` workers in parallel for one distinct idea each; failed workers are skipped."""
    cli = resolve_cli(model)

    def one(i: int) -> str:
        brief = (
            f"\n\n## Worker brief\nYou are idea worker {i} of {n}. Propose ONE concrete idea for the task above, "
            "deliberately different from what other workers would most likely propose. Explain what to change, "
            "why it should help, and the main risk. Plain prose, no code."
        )
        out, *_ = invoke_cli(cli=cli, model=model, effort=effort, system_message=sys_msg,
                             user_message=usr_msg + brief, max_retries=1, timeout=timeout)
        return str(out).strip()

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=n) as pool:
        futures = [pool.submit(one, i) for i in range(1, n + 1)]
    proposals = []
    for f in futures:
        try:
            if text := f.result():
                proposals.append(text[:WORKER_PROPOSAL_MAX_CHARS])
        except Exception as exc:
            logger.warning("[Workers:%s] worker failed: %s", role, exc)
    logger.info("[Workers:%s] %d/%d proposals (%s %s) in %.1fs", role, len(proposals), n, model, effort, time.time() - t0)
    return proposals


def _with_proposals(usr_msg: str, proposals: list[str], model: str) -> str:
    body = "\n\n".join(f"### Proposal {i}\n{p}" for i, p in enumerate(proposals, 1))
    return (
        f"{usr_msg}\n\n## Worker proposals ({model})\n{body}\n\n"
        "These proposals are raw material only. Pick the strongest one or synthesize several, "
        "then answer the task above, strictly following its required output format."
    )


def _clean_subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    # Prevent nested Claude Code session detection errors when invoked inside a session
    for key in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"):
        env.pop(key, None)
    return env


def _truncate_utf8(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    logger.warning(
        "Truncating oversized CLI prompt from %d bytes to %d bytes to stay below ARG_MAX",
        len(raw),
        max_bytes,
    )
    head_bytes = int(max_bytes * 0.45)
    tail_bytes = int(max_bytes * 0.50)
    head = raw[:head_bytes].decode("utf-8", errors="ignore")
    tail = raw[-tail_bytes:].decode("utf-8", errors="ignore")
    return f"{head}\n\n... [TRUNCATED {len(raw) - max_bytes} BYTES FOR CLI ARG LIMIT] ...\n\n{tail}"


def _prompt_to_system_and_user(prompt: PromptType) -> tuple[str | None, str]:
    """Convert chat-dict `{system, user, assistant}` or general PromptType to `(system, user)`."""
    if isinstance(prompt, dict) and any(k in prompt for k in ("system", "user", "assistant")):
        system_text = str(prompt["system"]).strip() if prompt.get("system") else None
        user_text = str(prompt["user"]).strip() if prompt.get("user") else ""
        assistant_prefix = str(prompt["assistant"]).strip() if prompt.get("assistant") else ""
        if assistant_prefix:
            suffix = f"\n\n[Required response prefix / structure]\n{assistant_prefix}"
            user_text = f"{user_text}{suffix}" if user_text else assistant_prefix
        if not user_text and system_text:
            user_text = system_text
            system_text = None
        return system_text, user_text

    text = prompt if isinstance(prompt, str) else compile_prompt_to_md(prompt)
    return None, text.strip()


def _combine_messages(system_message: str | None, user_message: str | None) -> str:
    parts = [p.strip() for p in (system_message, user_message) if p and p.strip()]
    if not parts:
        raise ValueError("Either system_message or user_message must be provided")
    return "\n\n".join(parts)


def _append_schema_instruction(prompt_text: str, schema: dict[str, Any], name: str = "response", desc: str = "") -> str:
    header = f"{desc} " if desc else ""
    return (
        f"{prompt_text}\n\n"
        f"[Structured Output Requirement]\n"
        f"{header}Respond with ONLY one valid JSON object conforming strictly to this JSON schema "
        f"(name={name}):\n{json.dumps(schema, ensure_ascii=False)}"
    )


def _exec_cli(backend: str, cmd: list[str], stdin_text: str | None, timeout: int) -> subprocess.CompletedProcess:
    """Run one CLI call; a non-zero exit becomes a classified CLIProviderError."""
    proc = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, timeout=timeout,
                          env=_clean_subprocess_env())
    if proc.returncode != 0:
        raise _cli_failure(backend, proc.returncode, proc.stdout, proc.stderr)
    return proc


def _finish(text: str, structured: Any, json_schema: dict[str, Any] | None,
            info: dict[str, Any]) -> tuple[str | dict[str, Any], dict[str, Any]]:
    """The CLI's answer: its structured output (or the JSON in its text) when a schema was given, else the text."""
    if json_schema is not None:
        return (structured if isinstance(structured, dict) else extract_json_object(text)), info
    return strip_think_blocks(text), info


def _usage_info(backend: str, model: str, effort: str, payload: dict[str, Any], **extra) -> dict[str, Any]:
    usage = payload.get("usage") or {}
    return {"cli": backend, "model": model, "effort": effort,
            "in_tokens": int(usage.get("input_tokens", 0) or 0),
            "out_tokens": int(usage.get("output_tokens", 0) or 0), **extra}


def _run_agy(*, model: str, effort: str, system_message: str | None, user_message: str | None,
             json_schema: dict[str, Any] | None = None, timeout: int = DEFAULT_CLI_TIMEOUT):
    prompt_text = _truncate_utf8(_combine_messages(system_message, user_message), AGY_MAX_PROMPT_BYTES)
    cmd = ["agy", "--model", model, "--effort", effort, "--disable-slash-commands", "--output-format", "json"]
    if json_schema is not None:
        cmd.extend(["--json-schema", json.dumps(json_schema, ensure_ascii=False)])
    cmd.extend(["-p", prompt_text])

    proc = _exec_cli("agy", cmd, None, timeout)
    payload = extract_json_object(proc.stdout)
    status = payload.get("status")
    if status and status != "SUCCESS":
        raise _cli_failure("agy", proc.returncode, proc.stdout, proc.stderr, payload)
    info = _usage_info("agy", model, effort, payload, duration_seconds=payload.get("duration_seconds"))
    return _finish(str(payload.get("response", "")), payload.get("structured_output"), json_schema, info)


def _run_claude(*, model: str, effort: str, system_message: str | None, user_message: str | None,
                json_schema: dict[str, Any] | None = None, timeout: int = DEFAULT_CLI_TIMEOUT):
    cmd = ["claude", "-p", "--model", model, "--effort", effort, "--tools", "", "--no-session-persistence",
           "--output-format", "json"]
    stdin_text = (user_message or "").strip()
    if system_message and system_message.strip():
        sys_clean = system_message.strip()
        if stdin_text and len(sys_clean.encode("utf-8")) <= CLAUDE_MAX_SYS_PROMPT_BYTES:
            cmd.extend(["--system-prompt", sys_clean])
        else:
            stdin_text = _combine_messages(sys_clean, stdin_text)
    if not stdin_text:
        raise ValueError("Empty prompt for claude CLI")
    if json_schema is not None:
        cmd.extend(["--json-schema", json.dumps(json_schema, ensure_ascii=False)])

    proc = _exec_cli("claude", cmd, stdin_text, timeout)
    payload = extract_json_object(proc.stdout)
    if payload.get("is_error"):
        raise _cli_failure("claude", proc.returncode, proc.stdout, proc.stderr, payload)
    info = _usage_info("claude", model, effort, payload, duration_ms=payload.get("duration_ms"))
    return _finish(str(payload.get("result", "")), payload.get("structured_output"), json_schema, info)


def _run_codex(*, model: str, effort: str, system_message: str | None, user_message: str | None,
               json_schema: dict[str, Any] | None = None, timeout: int = DEFAULT_CLI_TIMEOUT):
    with tempfile.TemporaryDirectory(prefix="mlevolve_codex_") as tmpdir:
        out_file = Path(tmpdir) / "last_message.txt"
        cmd = ["codex", "exec", "-m", model, "-c", f'model_reasoning_effort="{effort}"',
               "-c", 'developer_instructions=""', "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
               "-s", "read-only", "-o", str(out_file)]
        if json_schema is not None:
            schema_file = Path(tmpdir) / "output_schema.json"
            schema_file.write_text(json.dumps(normalize_schema_for_codex(json_schema), ensure_ascii=False),
                                   encoding="utf-8")
            cmd.extend(["--output-schema", str(schema_file)])
        cmd.append("-")

        proc = _exec_cli("codex", cmd, _combine_messages(system_message, user_message), timeout)
        raw_output = out_file.read_text(encoding="utf-8") if out_file.exists() else proc.stdout
    return _finish(raw_output, None, json_schema, _usage_info("codex", model, effort, {}))


def invoke_cli(
    *,
    cli: str,
    model: str,
    effort: str,
    system_message: str | None,
    user_message: str | None,
    json_schema: dict[str, Any] | None = None,
    schema_name: str = "structured_output",
    schema_description: str = "",
    max_retries: int = 3,
    retry_delay: float = 3.0,
    timeout: int = DEFAULT_CLI_TIMEOUT,
    _schema_appended: bool = False,
) -> tuple[OutputType, float, int, int, dict[str, Any]]:
    """Dispatch a single LLM call to `agy`, `claude`, or `codex`.

    Blocked backends (usage limit / auth) are skipped without spawning a subprocess
    and the call is re-routed along the fallback chain. If every candidate is
    blocked, waits once (bounded by MAX_BLOCKED_WAIT_SECONDS) for the earliest
    reset, then raises CLIRateLimitError.
    """
    if json_schema is not None and not _schema_appended:
        if user_message:
            user_message = _append_schema_instruction(user_message, json_schema, schema_name, schema_description)
        elif system_message:
            system_message = _append_schema_instruction(system_message, json_schema, schema_name, schema_description)

    if cli not in _RUNNERS:
        raise ValueError(f"Unknown CLI backend: {cli!r}")
    cands = [(c, m) for c, m in _candidates(cli, model) if c in _RUNNERS]
    waited = False
    while True:
        route = _first_unblocked(cands)
        if route is None:
            with _block_lock:
                wake = min(_blocked_until.get(c, 0.0) for c, _ in cands)
            wait_s = wake - time.time()
            if waited or wait_s > MAX_BLOCKED_WAIT_SECONDS:
                raise CLIRateLimitError(
                    f"All CLI backends blocked ({', '.join(c for c, _ in cands)}); "
                    f"earliest reset {time.strftime('%H:%M:%S', time.localtime(wake))}",
                    backend="all", kind="rate_limit", blocked_until=wake,
                )
            logger.warning("All CLI backends blocked; waiting %.0fs for earliest reset", wait_s)
            time.sleep(max(0.0, wait_s))
            waited = True
            continue
        route_cli, route_model = route
        if (route_cli, route_model) != (cli, model):
            logger.info("[CLI:%s] blocked -> routing to %s (%s)", cli, route_cli, route_model)
        try:
            return _invoke_with_retries(
                route_cli, route_model, effort, system_message, user_message, json_schema,
                schema_name, max_retries, retry_delay, timeout,
            )
        except CLIProviderError as exc:
            if exc.blocked_until is None:
                raise
            _block_backend(route_cli, exc.blocked_until, str(exc))


def _invoke_with_retries(cli, model, effort, system_message, user_message, json_schema,
                         schema_name, max_retries, retry_delay, timeout):
    runner = globals()[f"_run_{cli}"]  # looked up at call time (patchable in tests)
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        t0 = time.time()
        try:
            logger.info(
                "[CLI:%s] model=%s effort=%s schema=%s attempt=%d/%d",
                cli,
                model,
                effort,
                schema_name if json_schema is not None else "text",
                attempt,
                max_retries,
            )
            result, info = runner(
                model=model,
                effort=effort,
                system_message=system_message,
                user_message=user_message,
                json_schema=json_schema,
                timeout=timeout,
            )
            elapsed = time.time() - t0
            if isinstance(result, str) and not result.strip():
                raise ValueError(f"{cli} returned empty text output")
            logger.info(
                "[CLI:%s] completed in %.2fs (model=%s effort=%s)",
                cli,
                elapsed,
                model,
                effort,
            )
            return result, elapsed, info.get("in_tokens", 0), info.get("out_tokens", 0), info
        except Exception as exc:
            last_err = exc
            if isinstance(exc, CLIProviderError) and exc.blocked_until is not None:
                raise  # usage limit / auth: retrying the same backend is pointless
            logger.warning(
                "[CLI:%s] attempt %d/%d failed (model=%s effort=%s): %s",
                cli,
                attempt,
                max_retries,
                model,
                effort,
                exc,
            )
            if attempt < max_retries:
                time.sleep(retry_delay * attempt)

    assert last_err is not None
    raise last_err


def query(
    system_message: PromptType | None,
    user_message: PromptType | None,
    func_spec: FunctionSpec | None = None,
    cfg: Any = None,
    *,
    role: str = "result_parse",
    model: str | None = None,
    effort: str | None = None,
    max_retries: int = 3,
    timeout: int = DEFAULT_CLI_TIMEOUT,
) -> OutputType:
    """Role-aware structured or text LLM query via local CLI."""
    resolved_model, resolved_effort, resolved_cli = resolve_role_config(cfg, role, model=model, effort=effort)

    sys_md = compile_prompt_to_md(system_message) if system_message else None
    usr_md = compile_prompt_to_md(user_message) if user_message else None

    output, _, _, _, _ = invoke_cli(
        cli=resolved_cli,
        model=resolved_model,
        effort=resolved_effort,
        system_message=sys_md,
        user_message=usr_md,
        json_schema=func_spec.json_schema if func_spec is not None else None,
        schema_name=func_spec.name if func_spec is not None else "text",
        schema_description=func_spec.description if func_spec is not None else "",
        max_retries=max_retries,
        timeout=timeout,
    )

    if func_spec is not None and not isinstance(output, dict):
        output = extract_json_object(str(output))

    return output


def generate(
    prompt: PromptType,
    cfg: Any,
    json_schema: dict[str, Any] | None = None,
    max_retries: int = 3,
    retry_delay: float = 3.0,
    *,
    role: str = "coder",
    model: str | None = None,
    effort: str | None = None,
    timeout: int = DEFAULT_CLI_TIMEOUT,
) -> str:
    """Role-aware text (or JSON-string) generation via local CLI."""
    resolved_model, resolved_effort, resolved_cli = resolve_role_config(
        cfg, role, model=model, effort=effort
    )
    sys_msg, usr_msg = _prompt_to_system_and_user(prompt)

    workers = _role_workers(cfg, role)
    if workers:
        w_model, w_effort, w_n = workers
        proposals = _worker_proposals(sys_msg, usr_msg or "", w_model, w_effort, w_n, role, timeout)
        if proposals:
            usr_msg = _with_proposals(usr_msg or "", proposals, w_model)
        else:
            logger.warning("[Workers:%s] no proposals; lead %s answers alone", role, resolved_model)

    output, _, _, _, _ = invoke_cli(
        cli=resolved_cli,
        model=resolved_model,
        effort=resolved_effort,
        system_message=sys_msg,
        user_message=usr_msg,
        json_schema=json_schema,
        schema_name="structured_output" if json_schema is not None else "text",
        max_retries=max_retries,
        retry_delay=retry_delay,
        timeout=timeout,
    )

    if isinstance(output, dict):
        return json.dumps(output, ensure_ascii=False)
    return str(output)
