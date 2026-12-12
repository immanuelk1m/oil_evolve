"""Evolution Agent: improve using branch evolution trajectory."""

import re
import logging

from typing import Any

from engine.search_node import SearchNode
from utils.response import wrap_code
from agents.triggers import plateau_state
from agents.prompts import (
    ROBUSTNESS_GENERALIZATION_STRATEGY,
    prompt_resp_fmt,
    get_impl_guideline_from_agent,
)
from agents.improve_agent import run as run_improve
from agents.planner import run_planner, build_planner_task, build_planner_suffix, coder_role_for
from agents.coder.diff_coder import diff_from_plan
from agents.prompts.assemble import instructions_md, memory_md, opener, role_prompt
from agents.common import spawn_child
from agents.prompts.shared import build_change_plan_format

logger = logging.getLogger("MLEvolve")


def _get_branch_trajectory_for_evolution(parent_node: SearchNode) -> str:
    if not hasattr(parent_node, 'branch_id') or not parent_node.branch_id:
        return "No branch trajectory available."

    trajectory = parent_node.get_root_to_current_trajectory(max_steps=10)

    if not trajectory or trajectory.strip() == "":
        return "No evolution history available in current branch."

    step_count = len(re.findall(r'^Step \d+:', trajectory, re.MULTILINE))

    if step_count < 2:
        return f"Insufficient evolution history (only {step_count} step(s)). Need at least 2 steps to learn from trajectory."

    return f"Your Past Evolution trajectory:\n{trajectory}"


def run(agent, parent_node: SearchNode) -> SearchNode:
    branch_trajectory = _get_branch_trajectory_for_evolution(parent_node)

    if "Insufficient evolution history" in branch_trajectory or "No evolution history" in branch_trajectory or "No branch trajectory" in branch_trajectory:
        logger.info(f"Insufficient trajectory history for evolution, falling back to normal improve for node {parent_node.id}")
        return run_improve(agent, parent_node)

    introduction = (
        "You are a Kaggle grandmaster attending a competition. You are provided with a previously developed "
        "solution below and should improve it in order to further increase the (test time) performance. "
        "For this you should first outline a brief plan in natural language for how the solution can be improved and "
        "then implement this improvement in Python based on the provided previous solution. "
    )

    prompt: Any = {
        "Introduction": introduction,
        "Task description": agent.task_desc,
        "Memory": parent_node.fetch_child_memory(),
        "Branch Evolution History": branch_trajectory,
        "Instructions": {},
    }
    prompt["Previous solution"] = {
        "Code": wrap_code(parent_node.code),
    }

    use_magnitude_prompt, success_patience, total_patience, best_score_str = plateau_state(agent, parent_node, "EVOLUTION ")

    if use_magnitude_prompt:
        prompt["Instructions"] |= {
            "🔥 Evolution Strategy: Magnitude-Based Reasoning": [
                "",
                "⚠️ **CRITICAL: The evolution trajectory shows a plateau.**",
                "",
                "Do NOT just tweak parameters. Classify your change into these 3 Tiers:",
                "",
                "Stay within pure zero-shot Chronos-2 + causal retrieval (NO ensembling, NO fine-tuning, NO GBDT/Ridge/MLP/ARIMA).",
                "",
                "**Tier 1: Fine Calibration (The \"How\")**",
                "- Keep the retrieval mechanism and features fixed. Only retune their settings.",
                "- Examples: Point decay, MI bin/window, covariate count, re-ranking blend weight.",
                "",
                "**Tier 2: Causal Retrieval & Feature Mechanism (The \"What\")**",
                "- Change one mechanism while keeping the overall pipeline.",
                "- Examples: Calm/volatile regime re-ranking, a new causal feature family derived from the 14 variables, analog diversity or causal dynamic K.",
                "",
                "**Tier 3: Context & Covariate Architecture (The \"Architecture\")**",
                "- Rework how contexts and covariates are built, based on trajectory insights.",
                "- Examples: Shock vs reversal covariates (raw dollar-price targets kept), multi-scale causal retrieval.",
                "",
                "**Current Status**:",
                f"- Best Score: {best_score_str}",
                f"- Successful nodes without improvement: {success_patience}",
                f"- Total nodes since best: {total_patience} (including failed attempts)",
                "",
                "**⚠️ CRITICAL INSTRUCTION**:",
                f"The branch has stagnated (success_patience={success_patience}, total_patience={total_patience}).",
                "You MUST propose a **Tier 2 or Tier 3** change to break the plateau.",
                "Analyze the evolution trajectory to identify WHY progress stopped, then make a fundamental change.",
                "",
                "Briefly describe:",
                "- Which Tier you're using",
                "- What trajectory pattern led to this choice",
                "- What specific change will break the plateau",
            ],
        }
    else:
        prompt["Instructions"] |= {
            "🔬 Critical: Scientific Approach to Evolution": build_change_plan_format(
                changes=[
                    ["Change #1: [Category: Data Augmentation / Model Architecture / Loss Function / Optimization / Regularization / Training Strategy]",
                     "- What: [Describe the SPECIFIC technical modification you will make]",
                     "- Why: [Based on trajectory, explain why THIS TASK needs this specific change]"],
                    ["Change #2 (if applicable): [Category]",
                     "- What: [Describe the SPECIFIC technical modification]",
                     "- Why: [Based on trajectory, explain why THIS TASK needs this specific change]"],
                ],
                analysis=[
                    "WHY current solution limited (based on trajectory analysis):",
                    "- Root cause: [What patterns from evolution history reveal the limitation?]",
                    "- Evidence: [Specific steps/metrics from trajectory that support this diagnosis]",
                    "",
                    "HOW these changes build on learned patterns:",
                    "- Mechanism: [How does this apply lessons from successful/failed steps in trajectory?]",
                    "- Expected improvement: [Concrete prediction based on trajectory patterns]",
                    "- Trajectory insight: [What specific lesson from evolution history guides this choice?]",
                ],
                keep=["- Successful elements from trajectory: [list what worked and should be preserved]"],
                guidance=[
                    "**Guidelines on Learning from Trajectory**:",
                    "",
                    "- **Identify patterns**: Look for what worked (e.g., \"Step 2→3: augmentation +5%\") and what didn't",
                    "- **Build on success**: If technique X improved performance, consider enhancing it further",
                    "- **Avoid repeated failures**: If approach Y failed multiple times, try a different direction",
                    "- **Extract root causes**: Why did certain changes work? Apply that understanding to new changes",
                    "",
                    "⚠️ **Key Principle**: Evolution means learning from history, not random mutation.",
                    "Use trajectory evidence to guide your changes, not gut feeling.",
                    "",
                    "---",
                    "",
                    "⚠️ This structured format enables proper performance tracking and knowledge accumulation.",
                    "Your reasoning should clearly show how you learned from the evolution trajectory.",
                ],
            ),
        }

    prompt["Instructions"] |= {
        "Solution improvement sketch guideline": [
            "- Propose a single, specific, actionable improvement (atomic change for controlled experiment).\n",
            "- When proposing the design, take the Memory section into account.\n",
            "- Your improvement must be distinctly different from existing attempts in the Memory section.\n",
            "- Pay special attention to the Branch Evolution History section, which shows the evolution path of your current approach. From this historical trajectory, extract both successful patterns and failed experiences to guide your improvement strategy.\n",
            "- Your plan should be concise but comprehensive, naturally reflecting your reasoning process (WHY previous changes worked/failed, HOW you'll build on that, WHAT you'll change).\n",
            "- Don't suggest to do EDA.\n",
        ],
    }
    prompt["Instructions"] |= ROBUSTNESS_GENERALIZATION_STRATEGY
    prompt["Instructions"] |= get_impl_guideline_from_agent(agent)
    output = wrap_code(parent_node.term_out, lang="")

    if not agent.acfg.use_diff_mode:
        prompt["Instructions"] |= prompt_resp_fmt()

    user_prompt = (f"\n# Task description\n{prompt['Task description']}{memory_md(prompt.get('Memory', ''))}"
                   f"{prompt['Branch Evolution History']}\n\n{instructions_md(prompt['Instructions'])}")
    assistant_prefix = f"{opener(agent.data_preview, 'review')}\nThe current solution uses the following code:\n{prompt['Previous solution']['Code']}\nIts output was:\n{output}\nBuilding on this and my evolution trajectory, I'll develop an improved approach."
    prompt_complete = role_prompt(agent, "coder", introduction, user_prompt, assistant_prefix)

    parent_node.add_expected_child_count()

    return spawn_child(agent, parent_node, "evolution", prompt_complete, label="evolution",
                       diff_fn=lambda: _diff_evolution(agent, prompt, agent.data_preview, parent_node))


# ============ Diff evolution pipeline ============

_EVOLUTION_STAGE_INTRO = (
    "Based on the task requirements, data characteristics, execution results, and **evolution trajectory**, "
    "analyze the current solution to identify improvement opportunities. Learn from the historical trajectory "
    "(successful patterns and failed approaches) to make more informed improvement decisions."
)
_EVOLUTION_EXTRA_GUIDELINE = (
    "1. **Analyze the evolution trajectory carefully** to understand what has been tried and what worked/failed. "
    "Build on successful patterns and avoid repeating failed approaches."
)
_EVOLUTION_PLANNER_TASK = build_planner_task(_EVOLUTION_STAGE_INTRO, _EVOLUTION_EXTRA_GUIDELINE)

_EVOLUTION_DIFF_INTRODUCTION = (
    "You are a Kaggle grandmaster attending a competition. You are provided with a previously developed "
    "solution and a detailed improvement plan based on evolution trajectory analysis. Your task is to "
    "implement the improvement plan, learning from the evolution trajectory to enhance the solution's "
    "test set performance."
)


def _build_evolution_suffix_extra(context):
    branch_history = context.get("branch_evolution_history", "")
    if not branch_history:
        return ""
    return (
        f"I also have access to my evolution trajectory:\n{branch_history}\n"
        f"I will analyze this trajectory to identify successful patterns and failed approaches, "
        f"then use these insights to guide my improvement plan."
    )


def _diff_evolution(agent, prompt_base, data_preview, parent_node):
    branch_history = prompt_base.get("Branch Evolution History", "")

    context = {
        "stage": "evolution",
        "memory": prompt_base.get("Memory", ""),
        "previous_code": parent_node.code,
        "execution_output": parent_node.term_out if hasattr(parent_node, 'term_out') else "",
        "branch_evolution_history": branch_history,
    }

    planning_result = run_planner(
        agent_instance=agent,
        prompt_base=prompt_base,
        data_preview=data_preview,
        context=context,
        your_task_section=_EVOLUTION_PLANNER_TASK,
        assistant_suffix=build_planner_suffix(prompt_base, data_preview, context, extra_text=_build_evolution_suffix_extra(context)),
        stage_name="EvolutionPlanning",
        role="evolution",
    )

    extra_context = ""
    if branch_history:
        extra_context = (
            f"I also have access to my past evolution trajectory:\n{branch_history}\n"
            f"I will analyze this trajectory to identify successful patterns and failed approaches, "
            f"then use these insights to make more informed improvements."
        )

    return diff_from_plan(
        agent, planning_result, "EvolutionPlanning",
        parent_code=parent_node.code,
        data_preview=data_preview,
        execution_output=context["execution_output"],
        introduction=_EVOLUTION_DIFF_INTRODUCTION,
        extra_context=extra_context,
        learning_guidance="Learn from evolution trajectory - use the evolution history to guide your changes. Build on successful patterns and avoid repeating failed approaches from the trajectory.",
        role=coder_role_for(planning_result),
    )
