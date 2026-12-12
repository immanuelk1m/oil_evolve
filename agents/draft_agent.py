"""Draft Agent: initial plan and code draft."""

import logging
from pathlib import Path
from typing import Any, Optional

from llm import generate
from engine.search_node import SearchNode
from agents.coder import plan_and_code_query, stepwise_plan_and_code_query
from agents.triggers import register_node
from agents.prompts import (
    ROBUSTNESS_GENERALIZATION_STRATEGY,
    prompt_leakage_prevention,
    prompt_resp_fmt,
    get_prompt_environment,
    get_impl_guideline_from_agent,
)
from agents.prompts.assemble import instructions_md, memory_md, opener, role_prompt

logger = logging.getLogger("MLEvolve")


def run(agent, init_solution_path: Optional[str] = None, node_id: Optional[str] = None) -> SearchNode:
    """Generate initial draft. If init_solution_path is provided and readable, use file content directly
    (as node `node_id`, if given)."""
    if init_solution_path:
        try:
            code = Path(init_solution_path).read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Failed to read init_solution from {init_solution_path}: {e}, falling back to LLM generation")
            init_solution_path = None
        else:
            plan = "User-provided init solution."
            agent.virtual_root.add_expected_child_count()
            new_node = SearchNode(
                plan=plan,
                code=code,
                parent=agent.virtual_root,
                stage="draft",
                local_best_node=agent.virtual_root,
                **({"id": node_id} if node_id else {}),
            )
            register_node(agent, new_node, "User-provided init solution (no LLM).", new_branch=True)
            logger.info(f"[draft] → node {new_node.id} (branch={new_node.branch_id}) [init_solution]")
            return new_node

    prompt = _build_draft_prompt(agent, agent.virtual_root.fetch_child_memory())
    prompt_complete = _format_draft_prompt(agent, prompt)
    agent.virtual_root.add_expected_child_count()
    plan, code = _generate_draft(agent, prompt, prompt_complete)
    new_node = SearchNode(plan=plan, code=code, parent=agent.virtual_root, stage="draft",
                          local_best_node=agent.virtual_root)
    register_node(agent, new_node, prompt_complete, new_branch=True)
    logger.info(f"[draft] → node {new_node.id} (branch={new_node.branch_id})")
    return new_node


def _build_draft_prompt(agent, memory: str):
    professional_identity = (
        "🏆 You are a Kaggle Grandmaster - a top-tier ML expert competing to WIN.\n\n"
        "**Your Standards**:\n"
        "✓ Design complete ML pipelines (data → model → training → inference)\n"
        "✓ Implement real models that LEARN from data (not baseline scripts with constants)\n"
        "✓ Generate predictions through ACTUAL MODEL INFERENCE on each sample\n"
        "✓ Compete for TOP performance, not trivial baselines\n\n"
        "Your solution will be evaluated on a real leaderboard. Treat this with professionalism.\n\n"
    )

    introduction = (
        professional_identity +
        "Now, let's begin the competition. "
        "You need to come up with an excellent and creative plan for a competitive solution "
        "and then implement this solution in Python with the quality expected of a Kaggle Grandmaster. "
        "We will now provide a description of the task."
    )
    prompt: Any = {
        "Introduction": introduction,
        "Task description": agent.task_desc,
        "Memory": memory,
        "Instructions": {},
    }
    prompt["Instructions"] |= prompt_resp_fmt()

    prompt["Instructions"] |= {
        "🔬 Critical: Scientific Approach to Design": [
            "",
            "Before designing your solution, you must answer three fundamental questions:",
            "",
            "1. **WHAT makes this task unique?**",
            "   - Not generic observations like 'it's a classification task'",
            "   - What SPECIFIC patterns, challenges, or domain characteristics?",

            "",
            "2. **WHY is your approach suitable for this task?**",
            "   - Not just 'this model is good' - explain the MATCH between approach and task",
            "   - What properties of your method address the task characteristics?",

            "",
            "3. **HOW will you validate your hypothesis?**",
            "   - What outcome would confirm your approach is right?",
            "   - What outcome would suggest you need to reconsider?",

            "",
            "---",
            "",
            "⚠️ This is not a template to fill - this is how scientists think.",
            "Blindly applying standard methods without understanding WHY is not acceptable.",
            "",
            "Your plan should naturally reflect this reasoning process.",
        ],
    }

    prompt["Instructions"] |= {
        "Solution sketch guideline": [
            "- This first solution design should be relatively simple — avoid complex ensemble strategies or extensive hyperparameter searches at this stage.\n",
            "- 🎯 **CRITICAL: NOVELTY & DIVERSITY REQUIREMENT**:\n",
            "  • **Mandatory**: Your solution MUST be NOVEL compared to ALL existing attempts in Memory.\n",
            "  • **Step 1**: Carefully analyze the core idea of EACH previous attempt in Memory.\n",
            "  • **Step 2 - Choose Strategy**:\n",
            "    → **Option A (Preferred)**: Propose a COMPLETELY DIFFERENT approach exploring an untried direction.\n",
            "    → **Option B**: Build upon an existing approach BUT add significant novel insights that fundamentally change the solution.\n",
            "  • **Forbidden**: Minor variations (changing hyperparameters, swapping similar models, tweaking preprocessing).\n",
            "  • **Think**: 'Does my approach explore a fundamentally different hypothesis?' If NO → redesign.\n",
            "- Don't propose the same modelling solution but keep the evaluation the same.\n",
            "- Your plan should be concise but comprehensive: Must address WHAT/WHY/HOW (2-4 sentences each). Avoid verbosity - every sentence should add new insight. Natural length: around 8-12 sentences for a complete reasoning process.\n",
            "- Propose an evaluation metric that is reasonable for this task.\n",
            "- Don't suggest to do EDA.\n",
            "- The data is already prepared in `./input` directory. No need to unzip files.\n",
        ],
        "Coding & Execution Guidelines (CRITICAL)": [
            "- **NO PROGRESS BARS**: You MUST NOT use `tqdm`. Assume `tqdm` is not installed. Use standard Python loops only. Do not use `verbose=1`.",
            "- **MINIMAL LOGGING**: Print ONLY 1 line per epoch (e.g. loss/accuracy). Do NOT print batch-level logs.",
            "- **FINAL OUTPUT**: End `main()` with `harf_runtime.finish(...)`: it writes the submission and prints `Final Validation Score: <Full MAE>` as the very last line (required by the score parser); print nothing after it."
        ]
    }
    prompt["Instructions"] |= get_impl_guideline_from_agent(agent)
    prompt["Instructions"] |= prompt_leakage_prevention()

    if agent.use_coldstart and (agent.coldstart_description != "None model"):
        coldstart_guideline = [
            f"""
            **Pretrained Model Strategy**:

            • **Option A [RECOMMENDED]**: {agent.coldstart_description}
              → SOTA models with proven performance. Use for end-to-end fine-tuning OR as frozen feature extractors.

            • **Option B**: Alternative pretrained models if better suited to task characteristics.

            • **Option C**: Train from scratch / non-DL methods (only when pretraining provides no advantage).

            **CRITICAL: When using any recommended pretrained model (Option A), you MUST copy the Code template EXACTLY as provided — including model variant names, file paths, and checkpoint filenames. Only the listed weights are available locally; other variants will fail to load.**

            **Key Techniques**:
            1. **Feature Extractor Pattern**: If dataset is small or domain mismatch exists → Freeze backbone + train only final layers (or feed to XGBoost/SVM).

            2. **Mixed Precision (MANDATORY for pretrained models)**: Use `torch.cuda.amp` (autocast + GradScaler) to save memory. DO NOT manually convert to .half().

            3. **Avoid Timeouts**: #1 cause is slow data loading, NOT GPU model.
               • Use DataLoader with num_workers>=2, pin_memory=True (NOT raw for loops)
               • For large datasets + heavy backbones: Extract & cache features to disk (.npy/.h5)
            """
        ]
    else:
        coldstart_guideline = [""]

    prompt["Instructions"]["Implementation guideline"].extend(coldstart_guideline)
    prompt["Instructions"] |= get_prompt_environment()
    prompt["Instructions"] |= ROBUSTNESS_GENERALIZATION_STRATEGY

    return prompt


def _format_draft_prompt(agent, prompt, role: str = "draft"):
    memory = memory_md(prompt.get("Memory", ""), records="solution attempts")
    user_prompt = f"\n# Task description\n{prompt['Task description']}{memory}\n{instructions_md(prompt['Instructions'])}"
    return role_prompt(agent, role, prompt["Introduction"], user_prompt, opener(agent.data_preview))


def _generate_draft(agent, prompt, prompt_complete, role: str = "coder"):
    if agent.use_stepwise_generation:
        try:
            plan, code = stepwise_plan_and_code_query(
                agent_instance=agent,
                prompt_base=prompt,
                data_preview=agent.data_preview,
                context={
                    "stage": "draft",
                    "memory": prompt.get("Memory", ""),
                },
            )
        except ValueError as exc:
            logger.warning("Stepwise draft failed, falling back to full draft: %s", exc)
            plan, code = plan_and_code_query(agent, prompt_complete, role=role)
    else:
        plan, code = plan_and_code_query(agent, prompt_complete, role=role)
    return plan, code


# `{seed}` = actual init_solution file name. No hard-coded K/L/MAE numbers: the seed's own
# constants and its validator summary are the reference (seeds evolve between runs).
_SEED_KEEP = (
    "Keep {seed}'s raw-price multivariate Chronos-2 context, its existing retrieval settings "
    "(analog count K, window/query lengths and regime switches exactly as defined in the seed code), H=4, and median quantile intact. "
)
_SEED_ANCHORED_BRANCH_CHARTERS = (
    (
        "Branch Charter #2 — Calm Volatility-Matched Retrieval Re-Ranking (Single-Axis Upgrade): "
        + _SEED_KEEP +
        "Modify ONLY retrieval scoring/re-ranking (`retrieve_joint_contexts`) so that within the shape-sorted candidate pool, "
        "calm/low-volatility queries prefer historical analogs with matching causal 8-week price volatility/amplitude rather than pulling crisis windows "
        "(targeting a Calm MAE below the seed's own Calm MAE while preserving shock analog retrieval)."
    ),
    (
        "Branch Charter #3 — Shock-Onset vs Post-Peak Reversal Regime Retrieval (Single-Axis Upgrade): "
        + _SEED_KEEP +
        "Modify ONLY feature engineering & retrieval ranking (`build_features` / `retrieve_joint_contexts`) by adding strictly causal `Idx_SnPVIX`/`GPRD_ACT` shock level/change "
        "and Dubai–Brent / Oman–Dubai spread acceleration & drawdown signals to separate surge onset "
        "from post-peak reversal/crash in analog ranking and MI covariates."
    ),
    (
        "Branch Charter #4 — Crack-Spread & Policy-Risk Derived Features (Single-Axis Upgrade): "
        + _SEED_KEEP +
        "Modify ONLY variable universe & causal covariate selection (`BASE_VARIABLES`, `build_features`, `choose_group_covariates`) by causally integrating "
        "derived signals from df.csv's 14 variables only (product cracks vs Dubai from `Com_Petronet_Gasoline_92RON`, `Com_Petronet_HSFO_180cst_3_5pct`, "
        "`Com_Petronet_Kerosene`, `Com_Petronet_Naphtha`; `USEPUINDXD`/`GPRD*`/`N10D` surges) plus anti-redundancy / family-balanced MI selection."
    ),
)


def _seed_path(agent) -> str:
    return getattr(getattr(agent.cfg, "init_solution", None), "path", "") or ""


def _load_seed_baseline_code(agent) -> str:
    init_path = _seed_path(agent)
    if init_path and Path(init_path).is_file():
        try:
            return Path(init_path).read_text(encoding="utf-8")
        except Exception as exc:
            logger.warning("Could not read seed baseline code from %s: %s", init_path, exc)
    return ""


def _seed_name(agent) -> str:
    return Path(_seed_path(agent)).name if _seed_path(agent) else "the seed baseline"


def plan_initial_draft(agent, prior_plans: tuple[str, ...]):
    memory = "\n\n".join(
        f"Attempt #{index}:\nDesign: {plan}"
        for index, plan in enumerate(prior_plans, 1)
    )
    prompt = _build_draft_prompt(agent, memory)
    seed_code = _load_seed_baseline_code(agent)
    seed = _seed_name(agent)
    charter_idx = max(0, len(prior_plans) - 1)
    charter = (
        _SEED_ANCHORED_BRANCH_CHARTERS[charter_idx]
        if charter_idx < len(_SEED_ANCHORED_BRANCH_CHARTERS)
        else "Propose ONE single-axis causal retrieval or derived-feature upgrade (14 variables) directly on top of {seed} while preserving raw-price Chronos-2 context."
    ).format(seed=seed)

    planning_instructions = {
        key: prompt["Instructions"][key]
        for key in ("🔬 Critical: Scientific Approach to Design", "Solution sketch guideline")
    }
    planning_instructions["Seed-Anchored Single-Axis Branch Charter (MANDATORY)"] = [
        charter,
        "DO NOT rewrite from scratch and DO NOT replace raw dollar-price Chronos-2 targets with log-ratios or per-window target rescaling.",
        f"State explicitly: (1) the single function/axis to modify in {seed}, (2) what baseline behavior stays unchanged, and (3) expected Calm MAE vs Volatile MAE/RMSE impact.",
        "PARAMS / HPO_SPACE: any new numeric constant (context length, threshold, band, weight) must be registered in both `PARAMS` and `HPO_SPACE`, so that the automated HPO can tune it fairly.",
    ]
    planning_prompt = {
        **prompt,
        "Introduction": (
            f"Design a focused, single-axis pure zero-shot Chronos-2 + causal retrieval (HARF) upgrade built directly on top of {seed}. "
            "Return only the proposed plan in plain text, without implementation code."
        ),
        "Seed Baseline Reference": f"```python\n{seed_code}\n```" if seed_code else "(Seed baseline unavailable)",
        "Instructions": planning_instructions,
    }
    for _ in range(3):
        plan = generate(
            prompt=_format_draft_prompt(agent, planning_prompt, role="draft"),
            cfg=agent.cfg,
            role="draft",
            max_retries=3,
        ).strip()
        if plan and "```" not in plan:
            return plan, prompt
    raise ValueError("Initial draft planner did not return a plain-text plan")


DRAFT_CODER_ROLES = ("coder_draft", "coder_hillclimb", "coder_explore")  # ② base, ③ moonshot A, ④ moonshot B


def draft_coder_role(agent) -> str:
    """Rotate draft coding through ②/③/④ by the number of drafts already under the root."""
    n = sum(1 for child in agent.virtual_root.children if child.stage == "draft")
    return DRAFT_CODER_ROLES[n % len(DRAFT_CODER_ROLES)]


def code_initial_draft(agent, plan: str, prompt):
    seed_code = _load_seed_baseline_code(agent)
    coding_prompt = {
        **prompt,
        "Introduction": (
            f"Implement the approved single-axis pure zero-shot Chronos-2 + causal retrieval (HARF) upgrade directly on top of {_seed_name(agent)}. "
            "Preserve the verified raw-price Chronos-2 pipeline, exact causal validation protocol, `PARAMS` + `HPO_SPACE` contract, and submission format. "
            "Return the complete runnable Python script without any ensembling, fine-tuning, or supervised ML models."
        ),
        "Instructions": {
            **prompt["Instructions"],
            "Approved design": (
                f"{plan}\nImplement ONLY this approved single-axis modification cleanly on top of the seed baseline code below. "
                "Keep all unrelated seed baseline logic intact."
            ),
            "Seed Baseline Code To Modify": (
                f"```python\n{seed_code}\n```" if seed_code else "Follow the task description strictly."
            ),
        },
    }
    del coding_prompt["Instructions"]["🔬 Critical: Scientific Approach to Design"]
    coding_prompt["Instructions"]["Solution sketch guideline"] = [
        "Start from the Seed Baseline Code above and apply ONLY the approved single-axis upgrade cleanly.",
        "Preserve raw dollar-price Chronos-2 target series and the exact causal validation over every origin of the fold table.",
        "Keep the `PARAMS` and `HPO_SPACE` literals: any new numeric constant (context length, threshold, band, weight) must be registered in both `PARAMS` and `HPO_SPACE`, so that the automated HPO can tune it fairly.",
        "Use ONLY pure zero-shot amazon/chronos-2 + causal retrieval over df.csv (14 variables, no others). NO ensembling, NO fine-tuning, NO supervised ML models.",
    ]
    role = draft_coder_role(agent)
    logger.info(f"[Draft] coding role={role}")
    prompt_complete = _format_draft_prompt(agent, coding_prompt, role=role)
    _, code = _generate_draft(agent, coding_prompt, prompt_complete, role=role)
    return code, prompt_complete
