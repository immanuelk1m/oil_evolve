"""Diff patch application with retry logic.

Provides the shared apply-and-retry pipeline used by all diff-based
code generation modes (debug / improve / evolution / fusion).
"""

from __future__ import annotations

import json
import logging
from typing import Dict, Any, Tuple, Optional

from llm import is_provider_error

from .patcher import SearchReplacePatcher

logger = logging.getLogger("MLEvolve")


_NO_BLOCKS_NOTE = ("Your previous output did not contain valid SEARCH/REPLACE blocks. "
                   "Output ONLY complete SEARCH/REPLACE blocks (no other text).")
_NO_MATCH_NOTE = ("Your previous diff did not apply cleanly to the current code. "
                  "Please generate minimal SEARCH/REPLACE blocks that match the CURRENT code exactly.")


def _marker_counts(response: str) -> tuple[int, int] | None:
    """(SEARCH markers, REPLACE markers) in a diff response, or None if it has no SEARCH/REPLACE blocks."""
    if not response or not ("<<<<<<< SEARCH" in response or "< SEARCH" in response or "<<<<<<<" in response):
        return None
    if "<<<<<<< SEARCH" in response:
        return response.count("<<<<<<< SEARCH"), response.count(">>>>>>> REPLACE")
    if "< SEARCH" in response:
        return response.count("< SEARCH"), response.count("> REPLACE")
    return 1, 0


def apply_diff_with_retry(
    diff_response: str | None,
    original_code: str,
    max_retries: int = 3,
    regenerate_fn=None,
    change_goal: str = "makes the intended change",
) -> Tuple[Optional[str], int, str, str]:
    """Apply SEARCH/REPLACE blocks to `original_code`; while the result is unusable (no blocks, no match,
    unchanged code, truncated block) ask `regenerate_fn(current_code, retry_note)` for a new response.

    Returns (code or None, patches applied, last retry note, last response). Code that some patches changed is
    returned even if a later attempt failed. LLM provider errors (limits, auth) propagate: retrying them here
    would only hit the same provider again."""
    current_code = original_code
    total_applied = 0
    retry_note = ""
    response = diff_response

    for attempt in range(max_retries):
        if attempt > 0 or response is None:  # None: the first response is also requested here
            if regenerate_fn is None:
                break
            logger.info("Regenerating diff...")
            try:
                response = regenerate_fn(current_code, retry_note)
            except Exception as e:
                if is_provider_error(e):
                    raise
                logger.warning(f"Diff regeneration {attempt + 1}/{max_retries} failed: {e}")
                retry_note = (f"Your previous diff failed to apply due to an error: {e}. "
                              "Please output minimal SEARCH/REPLACE blocks that match the CURRENT code exactly, "
                              "and ensure every block is complete.")
                continue

        logger.info(f"Applying diff patches... (attempt {attempt + 1}/{max_retries})")
        markers = _marker_counts(response)
        if markers is None:
            retry_note = _NO_BLOCKS_NOTE
            logger.warning(f"Diff attempt {attempt + 1}/{max_retries}: Response does not contain SEARCH/REPLACE format")
            continue

        search_markers, replace_markers = markers
        incomplete = search_markers > replace_markers
        try:
            updated_code, count = SearchReplacePatcher().apply_patch(response, current_code, strict=False)
        except Exception as e:
            logger.warning(f"Diff attempt {attempt + 1}/{max_retries} failed with exception: {e}")
            retry_note = (f"Your previous diff failed to apply due to an error: {e}. "
                          "Please output minimal SEARCH/REPLACE blocks that match the CURRENT code exactly, "
                          "and ensure every block is complete.")
            continue
        if count > 0 and updated_code and updated_code != current_code:
            current_code = updated_code
            total_applied += count

        changed = current_code.strip() != original_code.strip()
        if total_applied > 0 and changed and not incomplete:
            logger.info(f"Successfully applied {total_applied} diff patch(es)")
            return current_code, total_applied, "", response

        if incomplete and (count > 0 or total_applied > 0):
            retry_note = ("Your previous diff output appears truncated/incomplete "
                          "(missing closing '>>>>>>> REPLACE'). "
                          f"I have already applied {total_applied} patch(es). "
                          "Please continue and provide ONLY the remaining patches.")
        elif count > 0 or (total_applied > 0 and not changed):
            retry_note = ("Your previous SEARCH/REPLACE blocks left the parent code unchanged. "
                          f"Provide a patch whose REPLACE text {change_goal}.")
        else:
            retry_note = _NO_MATCH_NOTE
        logger.warning(
            f"Diff attempt {attempt + 1}/{max_retries}: count={count}, total_applied={total_applied}, "
            f"code_changed={changed}, search_markers={search_markers}, replace_markers={replace_markers}, "
            f"has_incomplete_block={incomplete}"
        )

    if total_applied > 0 and current_code.strip() != original_code.strip():
        return current_code, total_applied, retry_note, response
    return None, 0, retry_note, response


def format_planning_result_for_plan(planning_result: Dict[str, Any]) -> str:
    """Serialize planning result for node plan storage."""
    try:
        return json.dumps(planning_result, ensure_ascii=True)
    except (TypeError, ValueError):
        return str(planning_result)
