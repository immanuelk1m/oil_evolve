"""Code Review Agent (⑨): read-only review gate -- verdict only, never edits code."""

import logging
from typing import cast

from llm import FunctionSpec, query
from engine.search_node import SearchNode
from agents.prompts.validation_template_prompts import get_code_review_prompt
from agents.prompts import get_internet_clarification
from agents.prompts import harf_rules as R

from llm import is_provider_error

logger = logging.getLogger("MLEvolve")

CODE_REVIEW_SPEC = FunctionSpec(
    name="submit_code_review",
    json_schema={
        "type": "object",
        "properties": {
            "needs_revision": {
                "type": "boolean",
                "description": (
                    "true = REJECT: the candidate has a blocking issue (temporal leakage, forbidden HARF "
                    "shortcut, broken runtime contract, or a bug that makes the run meaningless); "
                    "false = approve for execution."
                ),
            },
            "reasoning": {
                "type": "string",
                "description": (
                    "2-4 sentences. On reject: the exact issue, where it is (function / line), and what a fix must "
                    "change, so the debugger can act on it. On approve: why it is clean."
                ),
            },
        },
        "required": ["needs_revision", "reasoning"],
    },
    description="Read-only review verdict for a candidate solution (no code edits).",
)

_READ_ONLY_FORMAT = [
    "This is a READ-ONLY gate: you do not edit code. Return a verdict only.",
    "- `needs_revision` (boolean): true = reject (not executed; sent to the debugger with your reasoning), "
    "false = approve.",
    "- `reasoning` (string): 2-4 sentences, concrete and actionable.",
    "Judge only the raw code and the diff against the parent. Reject only for blocking problems: the five "
    "time-series leakage modes (look-ahead, publication lag, feature selection on future data, CV/origin "
    "shrinkage, target leakage), forbidden HARF shortcuts, a broken runtime contract, leftover patch markers, "
    "excessive arm or branch stacking, or calendar, year and price-level hardcoding. Style and inactive "
    "`HPO_SPACE` parameters (automated HPO drops inactive entries separately) are not reasons to reject.",
]


def _review_prompt(agent, node: SearchNode):
    from agents.common import parent_code_diff

    prompt = get_code_review_prompt(task_desc=agent.task_desc, code=node.code)
    prompt["Diff against parent (raw)"] = f"```diff\n{parent_code_diff(node)}\n```"
    harf_compliance_rules = [
        "CRITICAL HARF ARCHITECTURE CHECK:",
        "1. " + R.ARCHITECTURE,
        "2. STRICTLY FORBIDDEN: " + "; ".join(R.FORBIDDEN) + ".",
        "3. Runtime contract: " + " ".join(R.RUNTIME),
        "4. Variables: " + R.VARIABLES,
        "5. PARAMS/HPO_SPACE contract: " + " ".join(R.HPO_CONTRACT),
        "6. Reject leftover diff or patch markers (`<<<<<<<`, `=======`, `>>>>>>>`), including inside strings. "
        "Reject more than 12 HPO parameters, multi-arm bloat in one step, and hardcoded dates, years, events "
        "or price levels used as decision rules.",
    ]
    prompt["Instructions"]["Code review guidelines"] = (
        list(prompt["Instructions"].get("Code review guidelines", []))
        + get_internet_clarification(getattr(agent.cfg, "pretrain_model_dir", ""))
        + harf_compliance_rules
    )
    prompt["Instructions"]["Response format"] = _READ_ONLY_FORMAT
    return prompt


def run(agent, node: SearchNode) -> str | None:
    """⑨ Read-only review gate. Returns the rejection reason, or None when the candidate is approved."""
    logger.debug(f"[review] node {node.id}")
    try:
        review = cast(dict, query(system_message=_review_prompt(agent, node), user_message=None, func_spec=CODE_REVIEW_SPEC,
                                  role="code_review", cfg=agent.cfg))
        verdict = review.get("needs_revision")
        if isinstance(verdict, str) and verdict.lower() in ("true", "false"):
            verdict = verdict.lower() == "true"
        if not isinstance(verdict, bool):
            raise ValueError("missing or invalid review verdict")
        reasoning = str(review.get("reasoning") or "").strip()
    except Exception as e:
        if is_provider_error(e):
            raise  # the provider is down, not the review: the step is retried later, nothing runs unreviewed
        if getattr(getattr(agent.cfg, "pipeline", None), "fair_val52_only", False):
            logger.warning("Code review failed for node %s: %s", node.id, e)
            return "Code review could not complete. A valid review verdict is required before execution."
        logger.warning(f"Code review failed for node {node.id}: {e} - approved without review")
        return None

    logger.info(f"Code review for node {node.id}: {'REJECT' if verdict else 'approve'}")
    logger.info(f"Reasoning: {reasoning}", extra={"verbose": True})
    if verdict:
        return reasoning or "Rejected by the read-only review gate (no reason given)."
    return None
