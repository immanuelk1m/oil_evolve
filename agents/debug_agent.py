import logging
from typing import Any, List, Tuple

from llm import generate, is_provider_error
from engine.search_node import SearchNode
from agents.coder import plan_and_code_query
from agents.coder.base_coder import DIFF_REWRITE_NOTE
from utils.response import extract_plan_from_diff_response, wrap_code
from agents.prompts import (
    ROBUSTNESS_GENERALIZATION_STRATEGY,
    get_internet_clarification,
    get_impl_guideline_from_agent,
)

from agents.coder.diff_coder import DIFF_SYS_FORMAT, apply_diff_with_retry
from agents.prompts.assemble import instructions_md, opener, role_prompt
from agents.common import make_child

logger = logging.getLogger("MLEvolve")


def _format_debug_memory_guidance(agent, similar_fixes: List[Tuple]) -> str:
    if not similar_fixes:
        return ""

    guidance_parts = [
        "## Historical Debug Experience",
        "",
        "The following similar errors have been successfully fixed in previous attempts:",
        ""
    ]

    case_idx = 0
    for record, score in similar_fixes:
        if not record.description or not record.description.strip():
            continue

        case_idx += 1
        guidance_parts.append(f"**Case {case_idx}:**")

        if record.record_id in agent.global_memory.node_metadata_map:
            metadata = agent.global_memory.node_metadata_map[record.record_id]
            parent_error = metadata.get("parent_error", "")
            if parent_error:
                error_preview = parent_error[:200] + ("..." if len(parent_error) > 200 else "")
                guidance_parts.append(f"- Similar Error: {error_preview}")

        guidance_parts.append(f"- Fix Strategy: {record.description}")
        guidance_parts.append("")

    if case_idx == 0:
        return ""

    guidance_parts.append("**Note**: Consider applying similar fix strategies if applicable.")
    guidance_parts.append("")

    return "\n".join(guidance_parts)


DEBUG_ROLES = ("debug_1", "debug_2", "debug_3")  # ⑧ Neon->Sol medium, Neon->Sol xhigh, Opus high


def debug_role_for(parent_node: SearchNode) -> str:
    """Debug attempt n (1-based) = parent's debug depth + 1; attempts past the table reuse the last role."""
    return DEBUG_ROLES[min(parent_node.debug_depth, len(DEBUG_ROLES) - 1)]


def run(agent, parent_node: SearchNode) -> SearchNode:
    debug_role = debug_role_for(parent_node)
    logger.info(f"[Debug] node {parent_node.id}: attempt {parent_node.debug_depth + 1}, role={debug_role}")
    debugging_standards = (
        "🔧 Debug SYSTEMATICALLY: Read error → Identify root cause → Apply minimal, targeted fix.\n\n"
        "**Do**: Fix root cause, preserve solution intent, maintain code quality.\n"
        "**Don't**: Random changes, delete large sections, replace model with dummy predictions, take shortcuts.\n\n"
    )

    full_code_requirement = (
        "\n\n"
        "🔴 **CRITICAL REQUIREMENT - Read Carefully:**\n"
        "Your response MUST contain a COMPLETE, SELF-CONTAINED, EXECUTABLE Python script from start to finish.\n"
        "❌ DO NOT provide partial code snippets or modifications only\n"
        "❌ DO NOT assume previous code context exists\n"
        "❌ DO NOT use placeholder comments like '# ... rest of training code ...'\n"
        "✅ DO provide the ENTIRE solution including:\n"
        "   • All imports at the top\n"
        "   • All data loading and preprocessing\n"
        "   • Complete model definition and training\n"
        "   • Complete validation metric calculation\n"
        "   • Complete test inference and submission.csv generation\n"
        "   • Every line of code needed to run from beginning to end\n\n"
        "Your response format:\n"
        "1. A brief implementation outline (2-3 sentences) explaining the bugfix\n"
        "2. A single markdown code block containing the COMPLETE executable solution with the bugfix applied\n\n"
    )

    bug_description = "Your previous solution encountered an issue — it either failed during execution, did not generate the required output files, or produced output in an incorrect format"

    introduction_base = (
        debugging_standards +
        f"{bug_description}, "
        "so based on the information below, you should revise it in order to fix this. "
        "\n\n"
        "Remember: The code will be executed in a fresh Python environment. It must be 100% self-contained."
    )

    introduction = introduction_base

    prompt: Any = {
        "Introduction": introduction,
        "Task description": agent.task_desc,
        "Previous (buggy) implementation": wrap_code(parent_node.code),
        "Execution output": wrap_code(parent_node.term_out, lang=""),
        "Instructions": {},
    }
    prompt["Instructions"] |= {
        "Bugfix improvement sketch guideline": [
            "- You should write a brief natural language description (2-3 sentences) of how the issue in the previous implementation can be fixed.\n",
            "- Don't suggest to do EDA.\n",
            "- Most libraries are stable and available. The bug is not caused by the library version mismatch. **Don't suggest to reinstall the core libraries.** (like pip install torch, pip upgrade transformers, !pip install tensorflow, subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'transformers', 'accelerate', 'pandas', 'torch', 'torchvision']))\n",
        ],
    }
    prompt["Instructions"] |= get_impl_guideline_from_agent(agent)
    prompt["Instructions"] |= ROBUSTNESS_GENERALIZATION_STRATEGY

    internet_clarification = get_internet_clarification(getattr(agent.cfg, "pretrain_model_dir", ""))
    prompt["Instructions"]["Implementation guideline"].extend(internet_clarification)

    debug_memory_guidance = ""
    if agent.global_memory and len(agent.global_memory.records) > 0:
        current_error = parent_node.term_out or getattr(parent_node, 'execution_output', '')

        if current_error and current_error.strip():
            try:
                logger.debug(f"[Debug] Retrieving similar errors, query_length={len(current_error)}, memory_records={len(agent.global_memory.records)}")
                similar_fixes = agent.global_memory.retrieve_similar_records(
                    query_text=current_error,
                    top_k=2,
                    alpha=0.5,
                    dissimilar=False,
                    label_filter=1,
                    stage_filter="debug",
                )

                if similar_fixes:
                    debug_memory_guidance = _format_debug_memory_guidance(agent, similar_fixes)
                    logger.info(f"[Debug] Found {len(similar_fixes)} similar errors with successful fixes from memory")
            except Exception as e:
                logger.warning(f"[Debug] Failed to retrieve memory for debug: {e}")
        else:
            logger.warning("[Debug] No current error found for debug")
    else:
        logger.debug("[Debug] No global memory")

    if debug_memory_guidance:
        prompt["Instructions"]["Historical Debug Experience"] = [debug_memory_guidance]

    base_instructions = instructions_md(prompt["Instructions"])

    def build_prompt_complete(instructions_with_format, use_full_code_requirement=False):
        current_introduction = introduction_base + (full_code_requirement if use_full_code_requirement else "")
        user_prompt = f"\n# Task description\n{prompt['Task description']}\n{instructions_with_format}"
        assistant_prefix = f"{opener(agent.data_preview, 'review')}\nThe code that needs fixing:\n{prompt['Previous (buggy) implementation']}\nThe error/issue encountered:\n{prompt['Execution output']}\nAnalyzing the root cause: {parent_node.analysis}\nI'll now fix this issue."
        return role_prompt(agent, debug_role, current_introduction, user_prompt, assistant_prefix)

    parent_node.add_expected_child_count()

    plan, code = None, None
    prompt_complete = None

    if agent.acfg.use_diff_mode:
        diff_instructions = base_instructions + "\n\n🔴 **IMPORTANT**: There is a bug that MUST be fixed. "
        diff_instructions += "You MUST provide code modifications using SEARCH/REPLACE format. "
        diff_instructions += (
            "Do NOT return unchanged code. "
            "Keep each SEARCH snippet minimal (ONLY the lines to be replaced, plus tiny context if needed). "
            "Prefer multiple small SEARCH/REPLACE blocks instead of one large block.\n\n"
        )
        diff_instructions += f"Response format: {DIFF_SYS_FORMAT}"
        last_prompt = [None]

        def ask_for_diff(current_code: str, retry_note: str) -> str:
            # the assistant turn shows the code as patched so far; the retry note says what went wrong
            prompt["Previous (buggy) implementation"] = current_code
            instructions = diff_instructions
            if retry_note:
                instructions += (
                    "\n\n🔁 **RETRY NOTE (IMPORTANT)**:\n"
                    f"{retry_note}\n"
                    "Now output ONLY the remaining SEARCH/REPLACE blocks needed to finish. "
                    "Do NOT repeat already-applied blocks. "
                    "Keep SEARCH minimal and ensure every block is complete.\n"
                )
            last_prompt[0] = build_prompt_complete(instructions)
            return generate(prompt=last_prompt[0], cfg=agent.cfg, role=debug_role)

        try:
            patched, applied, _, response = apply_diff_with_retry(
                None, parent_node.code,
                regenerate_fn=ask_for_diff, change_goal="actually fixes the reported error",
            )
        except Exception as e:
            if is_provider_error(e):
                raise  # provider limit/auth/network: a full rewrite would hit the same provider
            logger.warning(f"Diff debug failed with exception: {e}")
            patched = None
        if patched is not None:
            code, prompt_complete = patched, last_prompt[0]
            plan = extract_plan_from_diff_response(response).strip()
            if not plan:
                error_parts = []
                if getattr(parent_node, "exc_type", None):
                    error_parts.append(f"Parent error: {parent_node.exc_type}")
                if getattr(parent_node, "analysis", None):
                    error_parts.append(f"Parent analysis: {parent_node.analysis}")
                plan = " | ".join(error_parts) or "I will debug the code to fix the bug."
            logger.info(f"Applied {applied} diff patch(es) for node {parent_node.id}")

    if code is None:
        logger.info(f"Falling back to full code rewrite debugging method for node {parent_node.id}")
        prompt_complete = build_prompt_complete(base_instructions, use_full_code_requirement=True)
        plan, code = plan_and_code_query(
            agent, prompt_complete, parent_code=parent_node.code,
            retry_note=DIFF_REWRITE_NOTE if agent.acfg.use_diff_mode else "",
            role=debug_role,
        )

    return make_child(agent, parent_node, "debug", plan, code, prompt_complete)
