"""The tail every child-producing agent shares: diff edit (falling back to a full rewrite) -> node -> register."""

from __future__ import annotations

import logging
from typing import Callable

from llm import is_provider_error
from engine.search_node import SearchNode
from agents.coder import plan_and_code_query
from agents.coder.base_coder import DIFF_REWRITE_NOTE
from agents.triggers import register_node

logger = logging.getLogger("MLEvolve")

PARENT_DIFF_MAX_CHARS = 60_000


def parent_code_diff(node: SearchNode, max_chars: int = PARENT_DIFF_MAX_CHARS) -> str:
    """Unified diff of `node.code` against its parent's code (what the ⑨ gate reads instead of any plan)."""
    import difflib
    parent = getattr(node, "parent", None)
    parent_code = getattr(parent, "code", None) if parent is not None else None
    if not parent_code:
        return "(no parent code: new draft written from scratch)"
    diff = "".join(difflib.unified_diff(
        parent_code.splitlines(keepends=True), node.code.splitlines(keepends=True),
        fromfile="parent/runfile.py", tofile="candidate/runfile.py", n=3,
    ))
    if not diff:
        return "(identical to parent)"
    return diff if len(diff) <= max_chars else diff[:max_chars] + "\n... [diff truncated]"


def make_child(agent, parent_node: SearchNode, stage: str, plan: str, code: str, prompt_complete) -> SearchNode:
    """Create the child node, register it in its parent's branch and close the parent's Top-K exploitation turn."""
    node = SearchNode(plan=plan, code=code, parent=parent_node, stage=stage,
                      local_best_node=parent_node.local_best_node,
                      from_topk=getattr(parent_node, "_topk_triggered", False))
    register_node(agent, node, prompt_complete, parent_node=parent_node)
    if hasattr(parent_node, "_topk_triggered"):
        parent_node._topk_triggered = False
    logger.info(f"[{stage}] {parent_node.id} → node {node.id}")
    return node


def spawn_child(agent, parent_node: SearchNode, stage: str, prompt_complete, diff_fn: Callable[[], tuple[str, str]],
                label: str) -> SearchNode:
    """Diff mode: `diff_fn()` plans and patches; if that fails (except for LLM provider errors, which a rewrite
    would hit again) the coder rewrites the whole script from `prompt_complete`. Rewrite mode: rewrite directly."""
    if agent.acfg.use_diff_mode:
        try:
            logger.info(f"Using diff {label} for node {parent_node.id}")
            plan, code = diff_fn()
        except Exception as e:
            if is_provider_error(e):
                raise
            logger.warning(f"Diff {label} failed: {e}, falling back to full rewrite")
            plan, code = plan_and_code_query(
                agent, prompt_complete, parent_code=parent_node.code, retry_note=DIFF_REWRITE_NOTE, role="coder",
            )
    else:
        plan, code = plan_and_code_query(agent, prompt_complete, parent_code=parent_node.code, role="coder")
    return make_child(agent, parent_node, stage, plan, code, prompt_complete)
