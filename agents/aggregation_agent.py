import logging
from typing import Any, List, Optional

from engine.search_node import SearchNode
from agents.prompts import prompt_resp_fmt, get_impl_guideline_from_agent
from agents.coder import plan_and_code_query
from llm import generate

from agents.triggers import register_node
from engine.solution_manager import get_branch_top_nodes
from utils.metric import agent_maximize, best_first
from agents.prompts.assemble import instructions_md, opener, role_prompt

logger = logging.getLogger("MLEvolve")


def _collect_branch_representatives(agent) -> List[SearchNode]:
    """The best scored node of every branch, best first."""
    representatives = [
        top[0] for branch_id in agent.branch_successful_nodes
        if (top := get_branch_top_nodes(agent, branch_id, top_k=1)) and top[0].metric and top[0].metric.value is not None
    ]
    logger.info(f"Collected {len(representatives)} branch representatives")
    return best_first(representatives, agent_maximize(agent))


def run(agent, parent_node: Optional[SearchNode] = None) -> Optional[SearchNode]:
    """Draft a new branch from root that synthesises the best node of every successful branch."""
    if parent_node and not agent.is_root(parent_node):
        logger.error(
            f"_aggregation() should only be called from root node! Got parent_node: {parent_node.id}"
        )
        return None

    if agent.fusion_draft_count >= agent.max_fusion_drafts:
        logger.info(
            f"Max fusion drafts ({agent.max_fusion_drafts}) reached, skipping aggregation"
        )
        return None

    branch_representatives = _collect_branch_representatives(agent)
    if len(branch_representatives) < 2:
        logger.info("Not enough successful branches for aggregation")
        return None

    introduction = (
        "You are an expert time-series forecasting researcher specializing in Retrieval-Augmented Foundation Models (HARF). "
        "You are provided with multiple successful pure zero-shot Chronos-2 + causal retrieval solutions from different independent branches below. "
        "Your task is to synthesize their strongest architectural ideas (causal feature engineering from df.csv's 14 variables, "
        "covariate selection, similarity/re-ranking metrics, dynamic K, causal scaling, target/context formulation) into ONE SINGLE, "
        "coherent pure zero-shot Chronos-2 + Retrieval pipeline. "
        "STRICTLY FORBIDDEN: model ensembling, prediction averaging/blending/stacking, fine-tuning, or any supervised ML predictors (GBDT/Ridge/MLP/ARIMA)."
    )

    reference_summaries = []
    for i, node in enumerate(branch_representatives):
        branch_id = node.branch_id if hasattr(node, "branch_id") else i + 1
        metric_val = node.metric.value if node.metric else 0
        reference_summaries.append(
            f"**Branch {branch_id} Best Solution** (Metric: {metric_val:.4f}):\n"
            f"{node.generate_node_trajectory(need_code=False)}"
        )

    reference_experiences = "".join(f"\n{'-' * 80}\n{summary}" for summary in reference_summaries)

    prompt: Any = {
        "Introduction": introduction,
        "Task description": agent.task_desc,
        "Branch Experiences": reference_experiences,
        "Instructions": {},
    }

    prompt["Instructions"] |= prompt_resp_fmt()

    prompt["Instructions"] |= {
        "Multi-branch aggregation guideline (Node Mode)": [
            "- You are provided with the BEST solutions from different independent branches.",
            "- Analyze what makes each branch's final solution successful - their key techniques and approaches.",
            "- This is NOT about improving a current solution - this is about creating a FRESH NEW approach.",
            "- Think creatively: how can you synthesize the strengths of different final solutions into an innovative approach?",
            "- Write a brief natural language description of your NEW synthesized approach.",
            "- The solution should be distinct and innovative, combining the best ideas in a novel way.",
            "- Focus on discovering new synergies between successful techniques from different branches.",
            "- The final code should be a single, runnable Python script.",
            "- STRICT CONSTRAINT: Implement ONE unified pure zero-shot amazon/chronos-2 + causal retrieval pipeline only. NO ensembling, NO blending across multiple models/runs, NO fine-tuning, NO supervised ML models.",
            "- Do not suggest to do EDA.",
        ],
    }
    prompt["Instructions"] |= get_impl_guideline_from_agent(agent)

    instructions = instructions_md(prompt["Instructions"])

    data_preview = getattr(agent, "data_preview", "") or ""
    assistant_prefix = (
        f"{opener(data_preview)}\n"
        "I have access to multiple successful approaches from different independent branches. "
        "I'll synthesize these diverse insights and create a completely new solution "
        "that combines the best ideas in an innovative way."
    )

    user_prompt = (
        f"\n# Task description\n{prompt['Task description']}\n\n"
        f"# Branch Experiences\n{prompt['Branch Experiences']}\n\n{instructions}"
    )
    # ④ Stage 1: the lead model's synthesis design, no code.
    design_prompt = role_prompt(
        agent, "aggregation_plan", introduction,
        user_prompt + "\n\n# Output for this stage\nReturn ONLY the synthesis design as plain text: what to take "
        "from which branch, why, and how the pieces fit into one pipeline. Attack the design yourself for "
        "statistical / causality holes first, and fold valid objections in. No code.",
        assistant_prefix,
    )
    design = generate(prompt=design_prompt, cfg=agent.cfg, role="aggregation_plan").strip()
    logger.info(f"[Aggregation] synthesis design ready ({len(design)} chars), implementing with role=aggregation")

    # Stage 2: Opus implements the design (engine-routed).
    user_prompt += f"\n\n# Approved Synthesis Design\n{design}\n\nImplement exactly this design."
    prompt_complete = role_prompt(agent, "aggregation", introduction, user_prompt, assistant_prefix)

    plan, code = plan_and_code_query(agent, prompt_complete, role="aggregation")

    aggregation_node = SearchNode(
        plan=plan,
        code=code,
        parent=agent.virtual_root,
        stage="fusion_draft",
        local_best_node=agent.virtual_root,
    )
    register_node(agent, aggregation_node, prompt_complete, new_branch=True)
    agent.fusion_draft_count += 1

    logger.info(f"[aggregation] → node {aggregation_node.id} (branch={aggregation_node.branch_id})")
    return aggregation_node
