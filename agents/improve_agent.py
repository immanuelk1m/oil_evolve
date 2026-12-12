"""Improve Agent: generate improved plan/code from a successful parent node (diff or full mode)."""

import logging
from typing import Any

from engine.search_node import SearchNode
from utils.response import wrap_code
from agents.triggers import plateau_state
from agents.prompts import (
    ROBUSTNESS_GENERALIZATION_STRATEGY,
    prompt_leakage_prevention,
    prompt_resp_fmt,
    get_internet_clarification,
    get_impl_guideline_from_agent,
)
from agents.planner import (
    ESCALATION_INSTRUCTIONS, build_planner_suffix, build_planner_task, coder_role_for, forced_mode,
    generate_initial_plan, refine_plan_to_json, run_planner,
)
from agents.coder.diff_coder import diff_from_plan
from agents.prompts.assemble import instructions_md, memory_md, opener, role_prompt
from agents.common import spawn_child
from agents.prompts.shared import build_change_plan_format

logger = logging.getLogger("MLEvolve")


def run(agent, parent_node: SearchNode) -> SearchNode:
    improvement_standards = (
        "🎯 As a Grandmaster, make MEANINGFUL improvements that boost leaderboard performance.\n\n"
        "**Acceptable**: Causal retrieval and re-ranking upgrades, causal feature engineering, covariate selection, context construction, calibrated settings.\n"
        "**NOT Acceptable**: Cosmetic changes, minor tweaks without justification, breaking functionality.\n\n"
    )

    introduction = (
        improvement_standards +
        "You are provided with a previously developed solution below and should improve it "
        "in order to further increase the (test time) performance. "
        "For this you should first outline a brief plan in natural language for how the solution can be improved and "
        "then implement this improvement in Python based on the provided previous solution."
    )

    prompt: Any = {
        "Introduction": introduction,
        "Task description": agent.task_desc,
        "Memory": parent_node.fetch_child_memory(include_code=False),
        "Instructions": {},
    }
    prompt["Previous solution"] = {
        "Code": wrap_code(parent_node.code),
    }

    use_magnitude_prompt, success_patience, total_patience, best_score_str = plateau_state(agent, parent_node, "")

    if use_magnitude_prompt:
        prompt["Instructions"] |= {
            "🔥 HARF Plateau-Breaking Strategy (Pure Zero-Shot Chronos-2 + Causal Retrieval ONLY)": [
                "",
                "⚠️ **CRITICAL: The current HARF branch has hit a plateau.**",
                "",
                "Do NOT violate pure zero-shot Chronos-2 + Retrieval constraints (NO ensembling, NO fine-tuning, NO GBDT/Ridge/MLP/ARIMA).",
                "Choose a controlled **Tier 2 or Tier 3 HARF mechanism upgrade**:",
                "",
                "**Tier 1: Fine Calibration**",
                "- Scope: Point decay, MI bin/window, covariate count, or re-ranking blend weight. Low value: the automated HPO tunes these after the search.",
                "",
                "**Tier 2: Causal Retrieval & Feature Mechanism (Recommended)**",
                "- Scope:",
                "    - **Calm/Volatile Regime Re-Ranking**: Separate calm-regime amplitude matching from shock-regime retrieval inside the top-24 pool.",
                "    - **Derived Signals from the 14 Variables**: Add ONE derived family (crude spreads, product cracks vs Dubai, VIX/EPU/GPR changes) with anti-redundancy (mRMR/family-reserved) MI selection. df.csv has no other columns.",
                "    - **Analog Diversity / Causal Dynamic K**: Prevent consecutive adjacent calendar weeks from dominating K=3 context, or select K causally per regime.",
                "",
                "**Tier 3: Context & Covariate Architecture (Within Pure Zero-Shot Chronos-2)**",
                "- Scope:",
                "    - **Shock vs Reversal Covariates**: Feed causal VIX/GPR/spread drawdown/acceleration or known step-profile covariates while KEEPING raw dollar-price `OIL_TARGETS` intact (do NOT rescale targets with log-ratios).",
                "    - **Multi-Scale Causal Retrieval**: Combine short (4-8w) shock-momentum similarity with 16w shape similarity.",
                "",
                "**Current Status**:",
                f"- Best Search Score in Branch: {best_score_str}",
                f"- Successful nodes without improvement: {success_patience}",
                f"- Total nodes since best: {total_patience}",
                "",
                "**⚠️ MANDATORY CHECKLIST FOR YOUR PROPOSAL**:",
                "1. Name the EXACT single function/mechanism you will change.",
                "2. State what raw-price Chronos-2 behavior stays unchanged.",
                "3. Predict the expected Calm MAE vs Volatile MAE/RMSE trade-off based on the P&L table and the top volatile validation origins in the execution log.",
                "4. Explain how this differs from prior failed/near-miss attempts in Memory (NEVER revert to identical seed code).",
                "5. List the constants you add, with their default and range: any new numeric constant (context length, threshold, band, weight) must be registered in both `PARAMS` and `HPO_SPACE`, so that the automated HPO can tune it fairly.",
            ],
        }
    else:
        prompt["Instructions"] |= {
            "🔬 Critical: Scientific Approach to Optimization": build_change_plan_format(
                changes=[
                    ["Change #1: [Category: Causal Feature Engineering / Covariate Selection / Retrieval Ranking / Context Construction / Chronos Input Covariates]",
                     "- What: [Describe the SPECIFIC single function/mechanism modification in HARF]",
                     "- Why: [Cite the Calm vs Volatile P&L and top volatile origin diagnostics from execution output]"],
                    ["Change #2 (if applicable): [Category]",
                     "- What: [Describe the SPECIFIC technical modification]",
                     "- Why: [Explain why THIS TASK needs this specific change]"],
                ],
                analysis=[
                    "WHY current solution limited:",
                    "- Root cause: [Specific analysis, not just 'low performance']",
                    "- Evidence: [Data/observation that supports your diagnosis]",
                    "",
                    "HOW these changes address it:",
                    "- Mechanism: [Theoretical justification of WHY this should work]",
                    "- Expected improvement: [Concrete prediction]",
                    "- Synergy (if multiple changes): [How changes work together, if applicable]",
                ],
                keep=["- [List other key components that remain unchanged]"],
                fenced=False,
                guidance=[
                    "**Guidelines on Number of Changes**:",
                    "",
                    "- **Single change (Recommended for most cases)**: Best for establishing clear causality",
                    "  Example: \"Add [specific augmentation technique]\" → easy to attribute performance change",
                    "",
                    "- **Multiple related changes (Acceptable)**: When changes naturally work together",
                    "  Example: \"Change model architecture + adjust corresponding hyperparameters\"",
                    "  (architecture changes often require optimizer/lr adjustments)",
                    "",
                    "- **Fusion scenario (Acceptable)**: Combining proven improvements from Memory",
                    "  Example: \"Integrate [technique from Attempt #X] + [technique from Attempt #Y]\"",
                    "  (both already validated separately in Memory)",
                    "",
                    "⚠️ **Key Principle**: Whether single or multiple changes, you MUST:",
                    "1. Clearly list each specific change",
                    "2. Explain the rationale for each",
                    "3. Specify what stays the same for proper baseline comparison",
                    "",
                    "---",
                    "",
                    "**Explanation of Requirements**:",
                    "",
                    "1. **WHY is the current solution limited?**",
                    "   - Not just 'performance is low' - what is the ROOT CAUSE?",
                    "   - What EVIDENCE supports your diagnosis?",
                    "",
                    "2. **HOW will your changes address this root cause?**",
                    "   - Not just 'try method X' - explain the MECHANISM",
                    "   - Why should this work? What is the theoretical justification?",
                    "",
                    "3. **WHAT will you change, and what will stay the same?**",
                    "   - List ALL changes explicitly (even if multiple)",
                    "   - Keep other things identical for proper baseline comparison",
                    "   - This enables understanding WHAT led to performance changes",
                    "",
                    "---",
                    "",
                    "⚠️ This structured format enables proper performance tracking and knowledge accumulation.",
                    "Random trial-and-error without clear documentation is not acceptable.",
                    "Others will learn from your reasoning and can replicate your improvements.",
                ],
            ),
        }

    prompt["Instructions"] |= {
        "Solution improvement guidelines": [
            "- Propose a single, specific, actionable improvement (atomic change for controlled experiment).\n",
            "- Your improvement must be distinctly different from existing attempts in the Memory section.\n",
            "",
            "⚠️ **IMPORTANT: Depth of Improvement**",
            "Consider TWO types of improvements (both are valid, but think about which is more appropriate):",
            "",
            "**Type A: Surgical HARF Mechanism Upgrade (Strongly Preferred)**",
            "- Preserve raw-price `amazon/chronos-2` multivariate group context and modify ONE causal retrieval, re-ranking, derived feature (from the 14 variables), or covariate-selection mechanism.",
            "- Use the Calm vs Volatile P&L table (`Calm MAE`, `Volatile MAE`, `Full RMSE`, top volatile validation origins) to fix guardrail excess OR push Full MAE lower without losing shock capture.",
            "",
            "**Type B: Controlled Context/Scaling Redesign (Only Within Pure Zero-Shot Chronos-2 + Retrieval)**",
            "- NEVER use ensembling, supervised ML models, fine-tuning, or target log-ratio rescaling.",
            "- NEVER revert to identical baseline code already evaluated in Memory.",
            "- `PARAMS` / `HPO_SPACE`: any new numeric constant (context length, threshold, band, weight) must be registered in both `PARAMS` and `HPO_SPACE`, so that the automated HPO can tune it fairly. Do not spend a step on only re-tuning existing constants.",
            "",
            "- Your plan should be concise but comprehensive: Must address WHY/HOW/WHAT (2-4 sentences each). Avoid verbosity - every sentence should add new insight. Natural length: around 8-12 sentences for a complete reasoning process.\n",
            "- Don't suggest to do EDA.\n",
        ],
    }

    if forced_mode() == "hillclimb":
        prompt["Instructions"]["🚀 ESCALATION: larger coordinated change (overrides the single-change advice)"] = \
            ESCALATION_INSTRUCTIONS
    prompt["Instructions"] |= get_impl_guideline_from_agent(agent)
    prompt["Instructions"] |= prompt_leakage_prevention()
    internet_clarification = get_internet_clarification(getattr(agent.cfg, "pretrain_model_dir", ""))
    prompt["Instructions"]["Implementation guideline"].extend(internet_clarification)
    prompt["Instructions"] |= ROBUSTNESS_GENERALIZATION_STRATEGY

    output = wrap_code(parent_node.term_out, lang="")

    if not agent.acfg.use_diff_mode:
        prompt["Instructions"] |= prompt_resp_fmt()

    user_prompt = f"\n# Task description\n{prompt['Task description']}{memory_md(prompt.get('Memory', ''))}\n{instructions_md(prompt['Instructions'])}"
    assistant_prefix = f"{opener(agent.data_preview, 'review')}\nThe current solution uses the following code:\n{prompt['Previous solution']['Code']}\nIts output was:\n{output}\nBuilding on this, I'll develop an improved approach."
    prompt_complete = role_prompt(agent, "coder", introduction, user_prompt, assistant_prefix)

    parent_node.add_expected_child_count()

    return spawn_child(agent, parent_node, "improve", prompt_complete, label="improve",
                       diff_fn=lambda: _diff_improve(agent, prompt, agent.data_preview, parent_node))


# ============ Diff improve pipeline ============

_IMPROVE_STAGE_INTRO = (
    "Based on the task requirements, data characteristics, and execution results, carefully analyze "
    "the current solution to identify improvement opportunities that will enhance the final test set "
    "performance. Then select which component(s) to modify and provide detailed, actionable modification plans."
)
_IMPROVE_EXTRA_GUIDELINE = (
    "1. **Analyze the task description and data type carefully** before proposing enhancements. "
    "Your improvements must be based on the current task."
)
_IMPROVE_PLANNER_TASK = build_planner_task(_IMPROVE_STAGE_INTRO, _IMPROVE_EXTRA_GUIDELINE)

_IMPROVE_DIFF_INTRODUCTION = (
    "You are a Kaggle grandmaster attending a competition. You are provided with a previously developed "
    "solution and a detailed improvement plan. Your task is to implement the improvement plan to enhance "
    "the solution's test set performance."
)


_IMPROVE_SUFFIX_EXTRA = (
    "Building on the current solution, I'll develop an improved approach "
    "that addresses identified limitations while preserving what works well."
)


def _diff_improve(agent, prompt_base, data_preview, parent_node):
    context = {
        "stage": "improve",
        "memory": prompt_base["Memory"],
        "previous_code": parent_node.code,
        "previous_code_summary": parent_node.code_summary if hasattr(parent_node, 'code_summary') and parent_node.code_summary else None,
        "execution_output": parent_node.term_out if hasattr(parent_node, 'term_out') else "",
        "parent_node": parent_node,
    }

    use_memory = (
        getattr(agent.acfg, 'use_global_memory', False)
        and agent.global_memory is not None
        and len(agent.global_memory.records) > 0
    )

    if use_memory:
        logger.info("[DiffImprove] Using two-stage planning with memory (improve -> planner)")
        initial_plan = generate_initial_plan(agent, prompt_base, data_preview, context, role="improve")
        planning_result = refine_plan_to_json(agent, initial_plan, prompt_base, data_preview, context, role="planner")
    else:
        logger.info("[DiffImprove] Using direct planner (role=improve)")
        planning_result = run_planner(
            agent_instance=agent,
            prompt_base=prompt_base,
            data_preview=data_preview,
            context=context,
            your_task_section=_IMPROVE_PLANNER_TASK,
            assistant_suffix=build_planner_suffix(prompt_base, data_preview, context, extra_text=_IMPROVE_SUFFIX_EXTRA),
            stage_name="ImprovePlanning",
            role="improve",
        )

    return diff_from_plan(
        agent, planning_result, "ImprovePlanning",
        parent_code=parent_node.code,
        data_preview=data_preview,
        execution_output=context["execution_output"],
        introduction=_IMPROVE_DIFF_INTRODUCTION,
        role=coder_role_for(planning_result),
    )
