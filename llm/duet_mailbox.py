"""Claude Duet as an LLM backend: a mailbox on Google Drive (llm_mode=duet, see config/modes/duet.yaml).

Claude Duet has no API or CLI, so a call cannot be pushed to it. Every LLM call of the search is written to
`<remote>/requests/<id>.md`; Duet (following `<remote>/START_HERE.md`) writes its answer to `<remote>/responses/<id>.md`,
and the calling thread waits for that file. There is no time limit and no other provider to fall back on: while Duet
does not answer, the search simply waits. Answered requests move to `<remote>/done/`.

`<remote>` is an rclone path, MLEVOLVE_DUET_REMOTE (default gdrive:harf_duet); a local folder works too (tests).

    python -m llm.duet_mailbox setup       # create the folders, upload START_HERE.md
    python -m llm.duet_mailbox handshake   # send one test request and check Duet's answer
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

logger = logging.getLogger("MLEvolve")

DEFAULT_REMOTE = "gdrive:harf_duet"
START_HERE = Path(__file__).resolve().parents[1] / "docs" / "duet_start_here.md"
FOLDERS = ("requests", "responses", "done")
POLL_SECONDS = 15.0
REPORT_SECONDS = 600.0  # log a still-waiting line this often
RCLONE_TIMEOUT = 300

_stop = threading.Event()  # set on Ctrl-C: a waiting thread would otherwise keep the process alive


class MailboxError(RuntimeError):
    """rclone failed (Drive unreachable, quota, auth)."""


class MailboxStopped(RuntimeError):
    """The run is being stopped while a request was waiting."""


def stop_waiting() -> None:
    _stop.set()


def remote() -> str:
    return os.environ.get("MLEVOLVE_DUET_REMOTE", DEFAULT_REMOTE).rstrip("/")


def _rclone(*args: str, stdin: str | None = None) -> str:
    # Duet may only be able to save Google Docs: export those as plain text
    cmd = ["rclone", "--drive-export-formats", "txt", *args]
    try:
        proc = subprocess.run(cmd, input=stdin, capture_output=True, text=True, encoding="utf-8", timeout=RCLONE_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        raise MailboxError(f"rclone {args[0]} timed out after {RCLONE_TIMEOUT}s") from exc
    if proc.returncode != 0:
        raise MailboxError(f"rclone {args[0]} failed (rc={proc.returncode}): {proc.stderr.strip()[-400:]}")
    return proc.stdout


def ensure_folders() -> None:
    for name in FOLDERS:
        _rclone("mkdir", f"{remote()}/{name}")


def new_id() -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"


def _markers(req_id: str) -> tuple[str, str]:
    return f"DUET-BEGIN {req_id}", f"DUET-END {req_id}"


def format_request(req_id: str, effort: str, system_message: str | None, user_message: str | None) -> str:
    begin, end = _markers(req_id)
    parts = [p.strip() for p in (system_message, user_message) if p and p.strip()]
    if not parts:
        raise ValueError("Empty prompt for Duet")
    return (
        f"# Request {req_id}\n\n"
        f"Suggested reasoning effort: {effort}. Answer ONLY the prompt below, on its own: use nothing from other "
        "requests. A program parses the answer, so follow the prompt's output format exactly.\n\n"
        f"Save the answer as `responses/{req_id}.md` (plain text), in exactly this shape:\n\n"
        f"{begin}\n<the answer, complete and verbatim>\n{end}\n\n"
        f"===== PROMPT {req_id} =====\n\n" + "\n\n".join(parts) + f"\n\n===== END OF PROMPT {req_id} =====\n"
    )


def parse_answer(req_id: str, text: str) -> str:
    """The text between the two markers. Both are required: a cut-off answer must not reach the diff / JSON parsers."""
    text = text.lstrip("﻿").replace("\r\n", "\n")
    begin, end = _markers(req_id)
    m = re.search(rf"^{re.escape(begin)}[ \t]*\n(.*?)^{re.escape(end)}[ \t]*$", text, re.S | re.M)
    if not m:
        raise ValueError(f"Duet answer {req_id} lacks the {begin!r} / {end!r} lines (cut off?): {text[:200]!r}")
    return m[1].strip("\n")


def _find_response(req_id: str) -> str | None:
    """Name of the answer file: `<id>.md`, or what Drive makes of it (`<id>`, `<id>.txt`, `<id>.md.txt`)."""
    names = [n for n in _rclone("lsf", "--files-only", f"{remote()}/responses").splitlines() if n.startswith(req_id)]
    return sorted(names)[0] if names else None


def _archive(folder: str, name: str, new_name: str) -> None:
    try:
        _rclone("moveto", f"{remote()}/{folder}/{name}", f"{remote()}/done/{new_name}")
    except MailboxError as exc:
        # The answer is already in hand: a file left behind costs Duet a look, not the search a step.
        logger.warning("[duet] could not archive %s/%s: %s", folder, name, exc)


def ask(*, effort: str, system_message: str | None, user_message: str | None) -> tuple[str, str]:
    """Post one request and wait for Duet. Returns (request id, answer)."""
    req_id = new_id()
    request = format_request(req_id, effort, system_message, user_message)
    _rclone("rcat", f"{remote()}/requests/{req_id}.md", stdin=request)
    logger.info("[duet] request %s posted (%d chars), waiting for the answer", req_id, len(request))

    started = reported = time.monotonic()
    while True:
        if _stop.wait(POLL_SECONDS):
            raise MailboxStopped(f"stopped while waiting for Duet's answer to {req_id}")
        try:
            name = _find_response(req_id)
            text = _rclone("cat", f"{remote()}/responses/{name}") if name else ""
        except MailboxError as exc:
            logger.warning("[duet] %s: could not look for the answer, trying again: %s", req_id, exc)
            continue
        if name:
            break
        if time.monotonic() - reported >= REPORT_SECONDS:
            reported = time.monotonic()
            logger.info("[duet] still waiting for %s (%.0f min)", req_id, (reported - started) / 60)

    _archive("requests", f"{req_id}.md", f"{req_id}.request.md")
    _archive("responses", name, f"{req_id}.response.md")
    return req_id, parse_answer(req_id, text)


# --------------------------------------------------------------------------- command line

# characters that a Markdown / Google Docs round trip tends to change
SNIPPET = (
    '<<<<<<< SEARCH\n'
    'def weight(x, *, k=3):\n'
    '    """a \'quoted\' -- "string" ... with  two spaces"""\n'
    '    return {"a_b": x ** k, "c*d": [-1, +1], "e<f>": x[:-1] @ x.T}\n'
    '=======\n'
    '\tif x != 0 and not (x >= 1e-6):  # tab indent, \\n stays escaped\n'
    '        pass\n'
    '>>>>>>> REPLACE'
)


def handshake_prompt(chars: int = 180_000) -> tuple[str, str]:
    """(prompt as long as a real one, expected answer). The code at the end shows it was read to the end."""
    code = uuid.uuid4().hex[:10]
    lines, size = [], 0
    while size < chars:
        lines.append(f"filler line {len(lines) + 1}: this text only makes the prompt as long as a real one.")
        size += len(lines[-1]) + 1
    middle = uuid.uuid4().hex[:10]
    lines.insert(len(lines) // 2, f"MIDDLE CODE: {middle}")
    prompt = ("Connection test. Find the MIDDLE CODE and the FINAL CODE in this prompt. Answer with three parts: line 1 "
              "the middle code, line 2 the final code, then the snippet below copied character by character.\n\n"
              f"--- snippet ---\n{SNIPPET}\n--- end of snippet ---\n\n" + "\n".join(lines) + f"\n\nFINAL CODE: {code}")
    return prompt, f"{middle}\n{code}\n{SNIPPET}"


def handshake() -> int:
    prompt, expected = handshake_prompt()
    started = time.monotonic()
    req_id, answer = ask(effort="medium", system_message=None, user_message=prompt)
    minutes = (time.monotonic() - started) / 60
    if answer.strip() == expected.strip():
        print(f"OK: {req_id} answered correctly in {minutes:.1f} min")
        return 0
    print(f"FAILED: {req_id} answered in {minutes:.1f} min, but not as expected\n--- expected\n{expected}\n--- got\n{answer[:3000]}")
    return 1


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    if argv == ["setup"]:
        ensure_folders()
        _rclone("copyto", str(START_HERE), f"{remote()}/START_HERE.md")
        print(f"ready: {remote()}")
        return 0
    if argv == ["handshake"]:
        return handshake()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
