"""Sub-call helper the Neon lead runs from its shell (`./ask_sub <request_file>`).

The model, effort and call budget are fixed by the engine (the wrapper script passes them); the lead only
chooses what to ask. The sub-model receives the lead's full task (`context.md`) plus the lead's request.
Every call is appended to `sub_calls.jsonl` in the work dir.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.cli_backend import SUB_CALL_TIMEOUT, cap_effort, invoke_cli  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", required=True)
    ap.add_argument("--max-calls", type=int, required=True)
    ap.add_argument("request_file", help="file with the lead's instructions ('-' = stdin)")
    args = ap.parse_args(argv)

    workdir = Path(args.workdir)
    log = workdir / "sub_calls.jsonl"
    done = sum(1 for line in log.read_text(encoding="utf-8").splitlines() if line.strip()) if log.exists() else 0
    if done >= args.max_calls:
        print(f"REFUSED: the sub-call budget ({args.max_calls}) is used up. Finish the task with what you have.")
        return 2

    if args.request_file == "-":
        request = sys.stdin.read()
    else:
        req_path = Path(args.request_file)
        request = (req_path if req_path.is_absolute() else Path.cwd() / req_path).read_text(encoding="utf-8")
    if not request.strip():
        print("ERROR: empty request file.")
        return 1

    context = (workdir / "context.md").read_text(encoding="utf-8")
    message = (
        f"{context}\n\n## Instructions from the lead model\n{request.strip()}\n\n"
        "Follow the lead's instructions above. Where it asks for code or SEARCH/REPLACE edits, output them "
        "complete and exactly in the format the task requires."
    )
    n = done + 1
    effort = cap_effort(args.model, args.effort)
    t0 = time.time()
    record = {"n": n, "model": args.model, "effort": effort, "request_chars": len(request)}
    try:
        out, *_ = invoke_cli(cli="codex", model=args.model, effort=effort, system_message=None,
                             user_message=message, max_retries=2, timeout=SUB_CALL_TIMEOUT)
        text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
        (workdir / f"sub_response_{n}.md").write_text(text, encoding="utf-8")
        record |= {"ok": True, "response_chars": len(text), "seconds": round(time.time() - t0, 1)}
        print(text)
        return 0
    except Exception as exc:  # report to the lead; it decides how to continue
        record |= {"ok": False, "error": str(exc)[:500], "seconds": round(time.time() - t0, 1)}
        print(f"ERROR: sub-model call failed: {str(exc)[:500]}")
        return 1
    finally:
        with log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    sys.exit(main())
