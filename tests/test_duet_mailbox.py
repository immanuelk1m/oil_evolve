"""Duet backend: the mailbox round trip, run with the real rclone on a local folder."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import llm.cli_backend as cb
from llm import duet_mailbox as dm


@pytest.fixture
def box(monkeypatch, tmp_path):
    monkeypatch.setenv("MLEVOLVE_DUET_REMOTE", str(tmp_path))
    monkeypatch.setenv("MLEVOLVE_CLI_FALLBACK", "")
    monkeypatch.setattr(dm, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(dm, "_stop", threading.Event())
    monkeypatch.setattr(cb, "_blocked_until", {})
    for name in ("_run_claude", "_run_codex", "_run_agy"):
        monkeypatch.setattr(cb, name, lambda **kw: pytest.fail("duet mode must not call another provider"))
    dm.ensure_folders()
    return tmp_path


def _duet(box, answer, n=1, suffix=".md"):
    """Stand-in for Duet: answers the first `n` requests with answer(request text)."""
    def work():
        done = set()
        while len(done) < n:
            for path in sorted((box / "requests").glob("*.md")):
                if path.stem not in done:
                    done.add(path.stem)
                    (box / "responses" / f"{path.stem}{suffix}").write_text(answer(path.stem, path.read_text()))
            time.sleep(0.02)
    threading.Thread(target=work, daemon=True).start()


def _wrap(req_id, body):
    return f"DUET-BEGIN {req_id}\n{body}\nDUET-END {req_id}\n"


def _call(**kw):
    return cb.invoke_cli(cli="duet", model="claude-duet", effort="high", system_message="SYSTEM",
                         user_message="USER", retry_delay=0, **kw)


def test_round_trip_keeps_the_text_and_archives_both_files(box):
    seen = []
    _duet(box, lambda i, text: seen.append(text) or _wrap(i, dm.SNIPPET))
    assert _call()[0] == dm.SNIPPET
    assert "SYSTEM" in seen[0] and "USER" in seen[0]
    assert not list((box / "requests").iterdir()) and not list((box / "responses").iterdir())
    assert len(list((box / "done").iterdir())) == 2


def test_structured_answer_from_a_google_doc_export(box):
    doc = lambda i, _: "﻿Sure!\n" + _wrap(i, '{"ok": true}').replace("\n", "\r\n")
    _duet(box, doc, suffix=".md.txt")
    assert _call(json_schema={"type": "object"})[0] == {"ok": True}


def test_cut_off_answer_is_asked_again(box):
    answers = iter([lambda i: f"DUET-BEGIN {i}\nhalf an ans", lambda i: _wrap(i, "whole")])
    _duet(box, lambda i, _: next(answers)(i), n=2)
    assert _call()[0] == "whole"


def test_parallel_requests_get_their_own_answers(box):
    from concurrent.futures import ThreadPoolExecutor
    _duet(box, lambda i, text: _wrap(i, text.split("ASK ")[1].split()[0]), n=4)

    def ask(k):
        return cb.invoke_cli(cli="duet", model="claude-duet", effort="high", system_message=None,
                             user_message=f"ASK {k}", retry_delay=0)[0]
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(ask, "abcd")) == list("abcd")


def test_stop_ends_the_wait_without_retry_or_fallback(box):
    threading.Timer(0.3, dm.stop_waiting).start()
    with pytest.raises(cb.CLIProviderError):
        _call()
    assert len(list((box / "requests").iterdir())) == 1


def test_drive_failure_is_a_provider_error(box, monkeypatch):
    def broken(*a, **kw):
        raise dm.MailboxError("rclone rcat failed")
    monkeypatch.setattr(dm, "_rclone", broken)
    with pytest.raises(cb.CLIProviderError, match="rclone"):
        _call(max_retries=1)


def test_handshake_prompt_is_as_long_as_a_real_one(box):
    prompt, expected = dm.handshake_prompt()
    assert len(prompt) > 180_000
    _duet(box, lambda i, _: _wrap(i, expected))
    assert _call()[0] == expected
