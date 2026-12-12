"""Fusion Agent: merge solutions from other branches, or (anchored search) the provisional nodes and near-misses of
the champion's own branch (fallback to improve if no candidates)."""

import logging
from typing import Any, List, Optional

from engine.search_node import SearchNode
from utils.response import wrap_code
from agents.prompts import prompt_resp_fmt, get_impl_guideline_from_agent
from agents.improve_agent import run as run_improve
from agents.planner import run_planner, build_planner_task
from agents.coder.diff_coder import diff_from_plan
from agents.common import spawn_child
from engine import solution_manager
from agents.prompts.assemble import instructions_md, opener, role_prompt
from agents.prompts.shared import build_change_plan_format

logger = logging.getLogger("MLEvolve")


COMBINE_INSTRUCTIONS = [
    "The champion has not been beaten for many steps, while several attempts came close with DIFFERENT mechanisms.",
    "This step COMBINES: pick the 2 (at most 3) reference mechanisms that act on different origins or regimes and "
    "whose gains should add up, and put them together on the current solution. Prefer references marked "
    "PROVISIONAL or with a high P(better) on val52 over ones that only moved a few origins. Register the constants "
    "you bring over in both `PARAMS` and `HPO_SPACE`.",
    "Do not add a mechanism the references did not test. This overrides the advice to adopt ONE technique; all "
    "HARF rules and guardrails still apply.",
]


# An adopted moonshot lost some Calm MAE: bring back what its predecessor did better (explicit references).
POST_MOONSHOT_INSTRUCTIONS = [
    "The current solution just replaced the reference solution: it is better overall, but worse in the calm regime.",
    "Keep the current solution's new mechanism and restore, from the reference, the part that made it better in calm "
    "origins (for example by applying the new mechanism only where causal evidence calls for it). Add nothing else. "
    "Register every constant in both `PARAMS` and `HPO_SPACE`.",
]


def _anchored_candidates(agent, parent_node: SearchNode) -> List[SearchNode]:
    """References for the anchored search: the gate's provisional nodes first, then the closest near-misses of the
    champion's branch (distinct predictions, not on the parent's own lineage)."""
    from engine.node_selection import champion_node, comparison_score

    champ = champion_node(agent)
    gate = getattr(agent, "ablation_gate", None)
    champ_score = comparison_score(agent, champ) if champ is not None else None
    if champ_score is None:
        return []
    lineage = set()
    node = parent_node
    while node is not None:
        lineage.add(node.id)
        node = node.parent
    margin = gate.gcfg.near_margin if gate is not None else 0.03
    near = [(score, n) for n in agent.branch_all_nodes.get(champ.branch_id, [])
            if n is not champ and n.is_buggy is False and not n.is_duplicate
            and (score := comparison_score(agent, n)) is not None and score <= champ_score + margin]
    frontier = list(gate.frontier) if gate is not None else []
    ordered = frontier + [n for _, n in sorted(near, key=lambda item: item[0]) if n not in frontier]
    seen, out = set(), []
    for n in ordered:
        if n.id not in lineage and n.pred_hash not in seen:
            seen.add(n.pred_hash)
            out.append(n)
    return out


def _get_fusion_candidates(agent, parent_node: SearchNode) -> List[SearchNode]:
    if agent.scfg.anchor.use:
        candidates = _anchored_candidates(agent, parent_node)
        logger.info(f"Found {len(candidates)} fusion candidates near the champion for node {parent_node.id}")
        return candidates
    candidates = []

    for branch_id in agent.branch_successful_nodes.keys():
        if branch_id != parent_node.branch_id:
            branch_candidates = solution_manager.get_branch_top_nodes(agent,branch_id, top_k=2)
            candidates.extend(branch_candidates)

    if not candidates:
        current_branch_candidates = solution_manager.get_branch_top_nodes(agent,parent_node.branch_id, top_k=2)
        candidates = [node for node in current_branch_candidates if node.id != parent_node.id]

    logger.info(f"Found {len(candidates)} fusion candidates for node {parent_node.id}")
    return candidates


_INTRO = {
    False: ("You are provided with a successful reference solution from another approach below. "
            "Your task is to analyze this reference solution and improve your current solution by drawing inspiration from its strengths. "),
    True: ("You are provided with multiple successful solutions from different approaches below. "
           "Your task is to analyze these reference solutions and improve your current solution by drawing inspiration from their strengths. "),
}

_GUIDELINES = {
    False: ("Two-solution improvement guideline", [
        "- Analyze the reference solution and identify its key strengths and successful techniques.",
        "- Focus on understanding WHY the reference solution succeeded and HOW those techniques apply to your context.",
        "- Create an improved solution that builds upon your current approach while selectively incorporating ONE promising technique from the reference solution.",
        "- The improvement should be thoughtful and selective, choosing only techniques that address a specific limitation in your solution rather than simply combining approaches.",
        "- Your plan should be concise but comprehensive, naturally reflecting your reasoning process (WHY reference succeeded, HOW it applies to you, WHAT you'll incorporate).",
    ]),
    True: ("Multi-solution improvement guideline", [
        "- Analyze all reference solutions and identify their key strengths and successful techniques.",
        "- Focus on understanding WHY each reference succeeded and HOW those techniques apply to your context.",
        "- Create an improved solution that builds upon your current approach while selectively incorporating ONE promising technique from the most relevant reference.",
        "- The improvement should be thoughtful and selective, choosing the single technique that best addresses a specific limitation in your solution rather than combining multiple approaches.",
        "- Your plan should be concise but comprehensive, naturally reflecting your reasoning process (WHY each reference succeeded, HOW they apply to you, WHAT you'll incorporate).",
    ]),
}


def _scientific_format(multi: bool) -> tuple[str, list[str]]:
    """The mandatory plan format for single- (multi=False) or multi-reference fusion."""
    why = f"- Why: [Based on {'multi-reference' if multi else 'reference'} analysis, explain why THIS TASK needs this specific change]"
    source = ["- Source: [Which reference(s) inspired this change]"] if multi else []
    if multi:
        diagnosis = [
            "WHY current solution limited (and which reference addressed it best):",
            "- Root cause: [What limitation does your solution have?]",
            "- Evidence: [Comparison across references showing which approach works best]",
            "- Best reference: [Which reference most effectively addressed this limitation]",
            "",
            "HOW selected techniques apply to MY solution:",
            "- Mechanism: [Why should this technique work in your context?]",
        ]
        guidelines = [
            "**Guidelines on Multi-Reference Fusion**:",
            "",
            "- **Comparative analysis**: Why did different references succeed? Which approach is most relevant?",
            "- **Best technique selection**: More references → better choice, not more techniques to combine",
            "- **Avoid feature combination**: Don't try to use techniques from all references",
            "- **Focus on YOUR needs**: Which reference best addresses YOUR specific limitation?",
            "",
            "⚠️ **Key Principle**: More references means better understanding of which ONE technique to adopt.",
            "Synthesize knowledge to make the best choice, don't combine everything.",
        ]
        closing = "Your reasoning should clearly show how you compared references and chose the best approach."
    else:
        diagnosis = [
            "WHY current solution limited (and reference succeeded):",
            "- Root cause: [What limitation does your solution have that reference addressed?]",
            "- Evidence: [Specific comparison showing reference's advantage]",
            "",
            "HOW reference techniques apply to MY solution:",
            "- Mechanism: [Why should their technique work in your context?]",
        ]
        guidelines = [
            "**Guidelines on Reference-Based Fusion**:",
            "",
            "- **Selective adoption**: Don't copy everything - choose techniques that address YOUR limitations",
            "- **Understand mechanisms**: Why did it work for them? Will it work for you?",
            "- **Preserve your strengths**: Keep what's working in your solution",
            "- **Avoid blind combination**: Fusion ≠ pasting their code into yours",
            "",
            "⚠️ **Key Principle**: Fusion means understanding WHY techniques work, not blindly copying.",
            "Reference solutions provide ideas, not templates to copy.",
        ]
        closing = "Your reasoning should clearly show how you analyzed the reference and adapted it."
    title = "🔬 Critical: Scientific Approach to " + ("Multi-Reference Fusion" if multi else "Fusion")
    what = ("- What: [Describe the SPECIFIC technique from references you will incorporate]" if multi
            else "- What: [Describe the SPECIFIC technique you will incorporate from reference]")
    basis = "references'" if multi else "reference's"
    category = "[Category: Data Augmentation / Model Architecture / Loss Function / Optimization / Regularization / Training Strategy]"
    return title, build_change_plan_format(
        changes=[[f"Change #1: {category}", what, why, *source],
                 ["Change #2 (if applicable): [Category]", "- What: [Describe the SPECIFIC technique]", why, *source]],
        analysis=[
            *diagnosis,
            "- Compatibility: [How does it fit with your existing architecture?]",
            f"- Expected improvement: [Concrete prediction based on {basis} success]",
        ],
        keep=["- Core architecture: [your base model/framework that stays intact]"],
        guidance=[*guidelines, "", "---", "",
                  "⚠️ This structured format enables proper performance tracking and knowledge accumulation.", closing],
    )

def _fuse(agent, parent_node: SearchNode, references: List[SearchNode], combine: bool = False,
          after_moonshot: bool = False) -> SearchNode:
    """Improve parent_node with ideas from one or several reference nodes; `combine`: put two of them together;
    `after_moonshot`: the references are what parent_node replaced."""
    multi = len(references) > 1
    introduction = (
        "You are a Kaggle grandmaster attending a competition. " + _INTRO[multi]
        + "First, outline a brief plan in natural language for how you will incorporate the best ideas, "
        "then implement this improved solution in Python."
    )
    if multi:
        reference_text = "\n-------------------------------\n".join(
            node.generate_node_trajectory(need_code=False) for node in references)
    else:
        reference_text = references[0].generate_node_trajectory(need_code=True)
    ref_key = "Reference Solutions" if multi else "Reference Solution"

    current = {
        "Plan": parent_node.plan,
        "Code": wrap_code(parent_node.code),
        "Performance": parent_node.metric.value if parent_node.metric else 'N/A',
        "Analysis": parent_node.analysis if parent_node.analysis else 'N/A',
    }
    prompt: Any = {
        "Introduction": introduction,
        "Task description": agent.task_desc,
        "Current Solution": current,
        ref_key: reference_text,
        "Instructions": {},
    }
    title, lines = _scientific_format(multi)
    guideline_title, guideline = _GUIDELINES[multi]
    prompt["Instructions"][title] = lines
    prompt["Instructions"][guideline_title] = guideline + [
        "- The final code should be a single, runnable Python script.",
        "- Do not suggest to do EDA.",
    ]
    if combine:
        prompt["Instructions"]["🚀 ESCALATION: combine near-misses (overrides the ONE-technique advice)"] = \
            COMBINE_INSTRUCTIONS
    if after_moonshot:
        prompt["Instructions"]["🚀 This step: recover the calm regime (overrides the advice above)"] = \
            POST_MOONSHOT_INSTRUCTIONS
    prompt["Instructions"] |= get_impl_guideline_from_agent(agent)
    if not agent.acfg.use_diff_mode:
        prompt["Instructions"] |= prompt_resp_fmt()

    instructions = instructions_md(prompt["Instructions"])
    user_prompt = f"\n# Task description\n{prompt['Task description']}\n\n# {ref_key}\n{reference_text}\n\n{instructions}"
    assistant_prefix = (
        f"{_current_solution_text(agent.data_preview, current)}\n"
        f"I'll now analyze the reference solution{'s and selectively incorporate the best ideas' if multi else ' and selectively incorporate its best ideas'}."
    )
    prompt_complete = role_prompt(agent, "coder", introduction, user_prompt, assistant_prefix)
    return spawn_child(agent, parent_node, "fusion", prompt_complete,
                       label=f"fusion with {len(references)} reference(s)",
                       diff_fn=lambda: _diff_fusion(agent, prompt, parent_node, reference_text, multi))


def run(agent, parent_node: SearchNode, combine: bool = False,
        explicit_refs: Optional[List[SearchNode]] = None) -> SearchNode:
    """`explicit_refs`: fuse parent_node with exactly these nodes (Mode 2: an adopted moonshot with the champion it
    replaced) instead of looking for candidates."""
    if explicit_refs:
        candidates = [n for n in explicit_refs if n.id != parent_node.id]
    else:
        candidates = _get_fusion_candidates(agent, parent_node)

    if not candidates or (combine and len(candidates) < 2):
        logger.info(f"No fusion candidates found for node {parent_node.id}, falling back to normal improve")
        return run_improve(agent, parent_node)

    parent_node.add_expected_child_count()
    return _fuse(agent, parent_node, candidates[:5], combine=combine, after_moonshot=bool(explicit_refs))


# ============ Diff fusion pipeline ============

_PLANNER_TASK = {
    False: build_planner_task(
        "Based on the task requirements, data characteristics, and the **reference solution**, analyze your current "
        "solution to identify improvement opportunities. Learn from the reference solution's strengths to make "
        "targeted enhancements.",
        "1. **Analyze the reference solution carefully** to understand what causal retrieval/feature/context techniques made it successful. "
        "Focus on selective single-pipeline adoption — STRICTLY FORBIDDEN: prediction ensembling/blending, supervised models, or fine-tuning.",
    ),
    True: build_planner_task(
        "Based on the task requirements, data characteristics, and **multiple reference solutions**, analyze your "
        "current solution to identify improvement opportunities. Compare the references to understand which "
        "HARF design technique is most relevant to YOUR specific limitations.",
        "1. **Compare all reference solutions** to understand why different HARF designs succeeded. "
        "Select ONE architectural/algorithmic technique to integrate into your single pure zero-shot Chronos-2 + Retrieval pipeline. "
        "STRICTLY FORBIDDEN: prediction ensembling, blending, stacking, supervised models, or fine-tuning.",
    ),
}

_DIFF_INTRODUCTION = {
    False: ("You are a Kaggle grandmaster attending a competition. You are provided with a previously developed "
            "solution and a detailed improvement plan based on analysis of a reference solution. Your task is to "
            "implement the improvement plan, selectively incorporating the best ideas from the reference."),
    True: ("You are a Kaggle grandmaster attending a competition. You are provided with a previously developed "
           "solution and a detailed improvement plan based on comparative analysis of multiple reference solutions. "
           "Your task is to implement the improvement plan, selectively incorporating the best ideas from the "
           "most relevant reference."),
}

_DIFF_REFERENCE_CONTEXT = {
    False: ("I also have access to a reference solution from another successful approach:\n{refs}\n"
            "I will selectively incorporate the best ideas from this reference."),
    True: ("I also have access to multiple reference solutions from different successful approaches:\n{refs}\n"
           "I will compare them and selectively incorporate the best ideas from the most relevant reference."),
}


def _current_solution_text(data_preview, current) -> str:
    return (
        f"{opener(data_preview, 'review')}\n"
        f"My current solution:\n"
        f"Plan: {current.get('Plan', 'N/A')}\n"
        f"Code: {current.get('Code', 'N/A')}\n"
        f"Performance: {current.get('Performance', 'N/A')}\n"
        f"Analysis: {current.get('Analysis', 'N/A')}"
    )


def _diff_fusion(agent, prompt_base, parent_node, reference_text: str, multi: bool):
    suffix = (
        _current_solution_text(agent.data_preview, prompt_base.get("Current Solution", {})) + "\n"
        + ("I'll compare the reference solutions" if multi else "I'll analyze the reference solution")
        + " and selectively incorporate the best ideas. "
        "Now I will output my analysis in JSON format only (no additional text):"
    )
    stage_name = "MultiFusionPlanning" if multi else "FusionPlanning"
    ref_key = "Reference Solutions" if multi else "Reference Solution"
    planning_result = run_planner(
        agent_instance=agent,
        prompt_base=prompt_base,
        data_preview=agent.data_preview,
        context={},
        your_task_section=_PLANNER_TASK[multi],
        assistant_suffix=suffix,
        extra_prompt_sections={"references": f"# {ref_key}\n{reference_text}\n"},
        stage_name=stage_name,
        role="fusion",
    )
    return diff_from_plan(
        agent, planning_result, stage_name,
        parent_code=parent_node.code,
        data_preview=agent.data_preview,
        execution_output="",
        introduction=_DIFF_INTRODUCTION[multi],
        extra_context=_DIFF_REFERENCE_CONTEXT[multi].format(refs=reference_text) if reference_text else "",
        role="coder_fusion",  # planned by role `fusion`, implemented by Opus
    )
