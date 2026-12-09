"""apply_diff_with_retry: the shared SEARCH/REPLACE loop used by diff improve/evolution/fusion and debug."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.coder.diff_coder.apply import apply_diff_with_retry  # noqa: E402
from llm import CLIRateLimitError  # noqa: E402

CODE = "a = 1\nb = 2\nprint(a + b)\n"


def block(search: str, replace: str) -> str:
    return f"plan\n<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE\n"


def test_first_response_applies():
    code, n, note, _ = apply_diff_with_retry(block("b = 2", "b = 3"), CODE)
    assert (code, n, note) == (CODE.replace("b = 2", "b = 3"), 1, "")


def test_unmatched_block_is_regenerated_with_a_note():
    notes = []

    def regen(current, note):
        notes.append(note)
        return block("b = 2", "b = 5")

    code, n, _, response = apply_diff_with_retry(block("zzz", "b = 3"), CODE, regenerate_fn=regen)
    assert code == CODE.replace("b = 2", "b = 5") and n == 1 and "b = 5" in response
    assert len(notes) == 1 and "did not apply cleanly" in notes[0]


def test_first_response_can_come_from_regenerate():
    seen = []
    code, _, _, _ = apply_diff_with_retry(None, CODE, regenerate_fn=lambda c, note: seen.append(note) or block("a = 1", "a = 0"))
    assert seen == [""] and code.startswith("a = 0")


def test_regenerate_errors_are_retried_but_provider_errors_propagate():
    calls = iter([RuntimeError("flaky"), block("a = 1", "a = 9")])

    def regen(current, note):
        item = next(calls)
        if isinstance(item, Exception):
            raise item
        return item

    code, _, _, _ = apply_diff_with_retry(None, CODE, regenerate_fn=regen)
    assert code.startswith("a = 9")

    def limited(current, note):
        raise CLIRateLimitError("limit", backend="claude", kind="rate_limit")

    with pytest.raises(CLIRateLimitError):
        apply_diff_with_retry(None, CODE, regenerate_fn=limited)


def test_partial_patches_survive_a_failed_last_attempt():
    responses = iter(["no blocks at all", "still nothing"])
    code, n, note, _ = apply_diff_with_retry(
        block("a = 1", "a = 7") + "<<<<<<< SEARCH\nb = 2\n=======\n", CODE,
        regenerate_fn=lambda c, note: next(responses))
    assert code.startswith("a = 7") and n == 1 and "SEARCH/REPLACE" in note


def test_change_goal_is_used_in_the_unchanged_note():
    notes = []
    apply_diff_with_retry(block("b = 2", "b = 2"), CODE, max_retries=2, change_goal="fixes the error",
                          regenerate_fn=lambda c, note: notes.append(note) or "x")
    assert notes and "whose REPLACE text fixes the error" in notes[0]
