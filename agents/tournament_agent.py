"""Mode 2 of the dual engine: three candidates on the champion when the steady search (Mode 1) stalls.

  orthodox_1   Neon plans one conservative structural improvement
  orthodox_2   Astra writes a precise specification (no code) -> Neon audits it into a plan
  moonshot     Astra writes a paradigm-shift specification (no code) -> Neon prunes it into a plan

All three start from one shared Neon brief and are implemented by the Opus coder as a diff of the champion, so they go
through the same review, validation and adoption gate as any other node. Astra never writes code and everything it
proposes passes Neon's check for overfitting and for the PARAMS / HPO_SPACE contract. The engine calls each model
directly, without tools. When a round starts and ends: engine/agent_search.py.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable

from agents.coder.diff_coder import diff_from_plan, format_planning_result_for_plan
from agents.common import spawn_child
from agents.planner import PLANNING_JSON_FORMAT, coder_role_for
from agents.planner.base_planner import component_descriptions_text, query_planning_json
from agents.prompts import get_impl_guideline_from_agent, prompt_resp_fmt
from agents.prompts import harf_rules as R
from agents.prompts.assemble import instructions_md, opener, role_prompt
from engine.search_node import SearchNode
from llm import extract_json_object, generate
from utils.response import wrap_code

logger = logging.getLogger("MLEvolve")

SLOTS = ("orthodox_1", "orthodox_2", "moonshot")
BRIEF_MAX_CHARS = 8000
SPEC_ATTEMPTS = 2

ASTRA_SPEC_SCHEMA = {
    "type": "object",
    "properties": {
        "hypothesis": {"type": "string", "description": "The bottleneck and the principle that removes it."},
        "mechanism_spec": {"type": "string", "description": (
            "The exact design in words and formulas: feature transforms, weights, retrieval scoring, context "
            "construction, and what each replaces in the champion. No code.")},
        "params_to_expose": {"type": "array", "description": "Every numeric constant the design adds.", "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "PARAMS key in UPPER_CASE"},
                "default": {"type": "string", "description": "default value as a literal, e.g. 16 or (0.65, 0.80)"},
                "hpo_space": {"type": "string", "description": "its HPO_SPACE entry: kind and a wide, honest range"},
            },
            "required": ["name", "default", "hpo_space"],
            "additionalProperties": False,
        }},
        "generalization_rationale": {"type": "string", "description": (
            "Why this works in oil-price regimes other than the validation weeks (economic or statistical grounds).")},
        "expected_tradeoff": {"type": "string", "description": "Expected change of Calm vs Volatile MAE / RMSE."},
    },
    "required": ["hypothesis", "mechanism_spec", "params_to_expose", "generalization_rationale", "expected_tradeoff"],
    "additionalProperties": False,
}

BRIEF_INTRODUCTION = (
    "You lead an architecture search for weekly crude-oil forecasting that has stalled: many steps in a row failed to "
    "beat the champion. Write the diagnosis that three independent designers will work from."
)
BRIEF_INSTRUCTIONS = [
    "Return plain text, at most 900 words, no code, under these headings:",
    "1. CHAMPION: what it does, mechanism by mechanism, and the keys of its `PARAMS`.",
    "2. WHERE THE ERROR IS: Calm vs Volatile, targets, horizons, and the worst origins as patterns (surge, reversal, "
    "drift), from the execution output. Check the transfer across B1..B5, held-out rank stability, and pre208 vs "
    "val52 rank parity. Identify gains confined to a single year or episode.",
    "3. ALREADY TRIED: every failed or near-miss axis in Memory, merged by mechanism, with the reason it failed.",
    "4. WHY IT STALLED and the two or three levers nobody has tried.",
    "State facts and evidence; leave the choice of a solution to the designers.",
]

ORTHODOX_1_INTRODUCTION = (
    "You are the conservative designer of a three-way tournament against the current champion. Plan ONE structural "
    "improvement of its largest systematic bottleneck: safe, causal, acting on many origins of both regimes, and "
    "likely to hold in later years."
)
ORTHODOX_2_INTRODUCTION = (
    "You are the precision designer of a three-way tournament against the current champion. Find the exact "
    "mathematical change (feature transform, weighting, retrieval score, covariate construction) that should lower "
    "the nested validation transfer score, and specify it so that an engineer can implement it without guessing."
)
MOONSHOT_INTRODUCTION = (
    "You are the moonshot designer of a three-way tournament against the current champion. Small tuning is over: "
    "propose a new paradigm that could improve transfer across validation blocks, such as another way to route regimes, a "
    "nonlinear coupling of covariates and similarity, or new anchoring and context construction. It must stay causal, "
    "use only the 14 variables, and leave every forecast to zero-shot Chronos-2."
)
SPEC_RULES = [
    "Output ONLY the specification JSON. Do NOT write code: no code blocks, no function definitions, no imports. "
    "Formulas and algorithm steps in plain text are what is wanted.",
    "Every constant is a tunable parameter: list it in `params_to_expose` instead of fixing it.",
    "No calendar dates, named events, remembered prices or thresholds read off single validation weeks.",
    "Do not repeat an axis the brief lists as already tried.",
]
AUDIT_INTRODUCTION = (
    "You are the lead who audits another designer's specification before it is implemented. You decide what survives; "
    "an engineer implements your plan on the champion's code."
)
AUDIT_CHECKLIST = [
    "Reject arms tied to a single validation year or episode, including rules for particular weeks, events or price levels, "
    "magic numbers and branches that act on a few origins.",
    "Check cross-block transfer across B1..B5 and pre208 vs val52 rank parity. Require a plausible gain in both windows.",
    "Remove anything that breaks causality, needs data other than the 14 variables, ensembles, trains a model, or "
    "touches the fixed runtime.",
    "Name each new numeric constant, default and range in BOTH `PARAMS` and `HPO_SPACE`. Keep 12 entries at most "
    "and drop entries when their mechanism goes away.",
    "`reason` must state the generalization rationale: why the surviving mechanism works in other oil-price regimes.",
    "`plan` must be complete enough to implement: what changes where, formulas included, what stays untouched.",
]
PRUNE_CHECKLIST = [
    "This is a moonshot: keep its one core idea even if it is bold, and prune what is infeasible, unsupported or "
    "decorative around it. If the idea cannot be made causal and compliant, replace it with the nearest one that can.",
]
CODER_INTRODUCTION = (
    "You are a Kaggle grandmaster attending a competition. You are provided with the current best solution and an "
    "approved, detailed plan to improve it. Implement exactly that plan: keep everything it does not mention, and "
    "keep the solution's `PARAMS` and `HPO_SPACE` literals consistent with the code."
)
CONTRACT_NOTE = (
    "Register every numeric constant this plan adds in both `PARAMS` and `HPO_SPACE` (12 entries at most), "
    "and remove from both the ones whose mechanism is removed."
)

_CODE = re.compile(r"```|^\s*(?:def\s+\w+\s*\(|class\s+\w+\s*[(:]|import\s+[\w.]+\s*(?:as\s+\w+\s*)?$|"
                   r"from\s+[\w.]+\s+import\s)", re.M)


# --------------------------------------------------------------------------- prompt parts

def _rules_md(agent) -> str:
    """What every designer must respect."""
    return instructions_md({"Rules every candidate must satisfy": [
        R.ARCHITECTURE, R.VARIABLES, *(f"STRICTLY FORBIDDEN: {x}" for x in R.FORBIDDEN), *R.CAUSALITY,
        *R.guardrails(getattr(agent, "baseline_metrics", None)), *R.HPO_CONTRACT, *R.ADOPTION_GATE,
    ]})


def _output_of(node: SearchNode) -> str:
    return node.term_out if getattr(node, "_term_out", None) else ""


def _champion_md(champion: SearchNode) -> str:
    return (f"# Champion\nFull MAE on the validation origins: {champion.raw_mae}\n{wrap_code(champion.code)}\n\n"
            f"# Its execution output\n{wrap_code(_output_of(champion), lang='')}")


def _plan_format_md() -> str:
    return (f"# Available Components\n{component_descriptions_text()}\n\n# Output\nReturn ONLY this JSON object "
            f"(no text around it):\n{PLANNING_JSON_FORMAT}")


def _prompt(agent, role: str, introduction: str, *sections: str):
    return role_prompt(agent, role, introduction, "\n\n".join(s for s in sections if s), "")


# --------------------------------------------------------------------------- step 1: the shared brief

def build_neon_brief(agent, champion: SearchNode) -> str:
    """The round's shared diagnosis: residuals, what was tried, why the search stalled."""
    gate = getattr(agent, "ablation_gate", None)
    provisional = "\n\n".join(n.generate_node_trajectory() for n in (gate.frontier if gate is not None else []))
    prompt = _prompt(
        agent, "planner", BRIEF_INTRODUCTION,
        f"# Task description\n{agent.task_desc}",
        _champion_md(champion),
        f"# Memory: attempts on the champion\n{champion.fetch_child_memory(include_code=False)}",
        f"# Provisional candidates (better than the champion, not yet clear)\n{provisional}" if provisional else "",
        instructions_md({"The brief": BRIEF_INSTRUCTIONS}),
    )
    brief = str(generate(prompt=prompt, cfg=agent.cfg, role="planner")).strip()
    logger.info("[mode2] brief ready (%d chars)", len(brief))
    return brief[:BRIEF_MAX_CHARS]


# --------------------------------------------------------------------------- step 2: the plans

def _checked_spec(raw: Any) -> dict[str, Any]:
    """The specification with the schema's fields only; raises when one is missing or it contains code."""
    spec = raw if isinstance(raw, dict) else extract_json_object(str(raw))
    missing = [k for k in ASTRA_SPEC_SCHEMA["required"] if k not in spec]
    texts = [k for k in ASTRA_SPEC_SCHEMA["required"] if k != "params_to_expose"]
    missing += [k for k in texts if k in spec and not str(spec[k] or "").strip()]
    if missing:
        raise ValueError(f"the specification lacks {', '.join(missing)}")
    if not isinstance(spec["params_to_expose"], list):
        raise ValueError("params_to_expose is not a list")
    if found := [k for k in texts if _CODE.search(str(spec[k]))]:
        raise ValueError(f"the specification contains code in {', '.join(found)}")
    return {k: spec[k] for k in ASTRA_SPEC_SCHEMA["required"]}


def _ask_astra(agent, role: str, introduction: str, champion: SearchNode, brief: str) -> dict[str, Any]:
    sections = [f"# Task description\n{agent.task_desc}", f"# Lead's brief\n{brief}", _champion_md(champion),
                _rules_md(agent), instructions_md({"Specification": SPEC_RULES})]
    problem = ""
    for attempt in range(1, SPEC_ATTEMPTS + 1):
        note = f"# Your previous answer was rejected\n{problem}. Answer again, following the rules." if problem else ""
        raw = generate(prompt=_prompt(agent, role, introduction, *sections, note), cfg=agent.cfg,
                       json_schema=ASTRA_SPEC_SCHEMA, role=role)
        try:
            return _checked_spec(raw)
        except ValueError as exc:
            problem = str(exc)
            logger.warning("[mode2] %s answer %d/%d rejected: %s", role, attempt, SPEC_ATTEMPTS, problem)
    raise ValueError(f"{role}: no usable specification ({problem})")


def _finish_plan(plan: dict[str, Any], mode: str | None, rationale: str = "") -> dict[str, Any]:
    """The planner's JSON, with the mode the slot allows and the contract and rationale stated in any case."""
    if not plan.get("parse_success") or not (plan.get("plan") or plan.get("reason")):
        raise RuntimeError("the planner returned no usable plan")
    if mode is not None:
        plan["mode"] = mode
    if rationale and "generaliz" not in str(plan.get("reason", "")).lower():
        plan["reason"] = f"{plan.get('reason', '')}\nGeneralization rationale: {rationale}".strip()
    details = dict(plan.get("plan") or {})
    if not ("PARAMS" in str(details) and "HPO_SPACE" in str(details)):
        if details:
            first = next(iter(details))
            details[first] = f"{details[first]}\n{CONTRACT_NOTE}"
            plan["plan"] = details
        else:
            plan["reason"] = f"{plan['reason']}\n{CONTRACT_NOTE}"
    return plan


def _audit(agent, champion: SearchNode, brief: str, spec: dict[str, Any], stage_name: str,
           checklist: list[str]) -> dict[str, Any]:
    """Neon turns a specification into the plan that gets implemented."""
    prompt = _prompt(
        agent, "planner", AUDIT_INTRODUCTION,
        f"# Task description\n{agent.task_desc}",
        f"# Your brief\n{brief}",
        f"# The specification to audit\n{json.dumps(spec, ensure_ascii=False, indent=2)}",
        _champion_md(champion),
        _rules_md(agent),
        instructions_md({"Audit": checklist}),
        _plan_format_md(),
    )
    return query_planning_json(agent, prompt, "planner", stage_name)


def plan_orthodox_1(agent, champion: SearchNode, brief: str) -> dict[str, Any]:
    """Neon's own conservative structural improvement."""
    prompt = _prompt(
        agent, "planner", ORTHODOX_1_INTRODUCTION,
        f"# Task description\n{agent.task_desc}",
        f"# Brief\n{brief}",
        _champion_md(champion),
        _rules_md(agent),
        instructions_md({"Requirements": [
            *AUDIT_CHECKLIST[2:],
            "Set `mode` to `surgical_complex` (edits within one block) or `hillclimb` (coupled edits).",
        ]}),
        _plan_format_md(),
    )
    plan = query_planning_json(agent, prompt, "planner", "TournamentOrthodox1")
    mode = plan.get("mode") if plan.get("mode") in ("surgical_complex", "hillclimb") else "surgical_complex"
    return _finish_plan(plan, mode)


def plan_orthodox_2_astra(agent, champion: SearchNode, brief: str) -> dict[str, Any]:
    """Astra's precise specification, audited by Neon."""
    spec = _ask_astra(agent, "hillclimb_astra", ORTHODOX_2_INTRODUCTION, champion, brief)
    plan = _audit(agent, champion, brief, spec, "TournamentOrthodox2", AUDIT_CHECKLIST)
    return _finish_plan(plan, "hillclimb", spec["generalization_rationale"])


def plan_moonshot_astra(agent, champion: SearchNode, brief: str) -> dict[str, Any]:
    """Astra's paradigm shift, pruned by Neon."""
    spec = _ask_astra(agent, "moonshot_plan", MOONSHOT_INTRODUCTION, champion, brief)
    plan = _audit(agent, champion, brief, spec, "TournamentMoonshot", PRUNE_CHECKLIST + AUDIT_CHECKLIST)
    return _finish_plan(plan, "explore", spec["generalization_rationale"])


# --------------------------------------------------------------------------- step 3: the code

def materialize_candidate(agent, champion: SearchNode, plan_json: dict[str, Any], slot_label: str,
                          round_id: int) -> SearchNode:
    """Implement a plan as a diff of the champion; the node is registered and tagged with its round and slot."""
    if slot_label not in SLOTS:
        raise ValueError(f"unknown tournament slot {slot_label!r}")
    role = "coder_explore" if plan_json.get("mode") == "explore" else coder_role_for(plan_json)
    rewrite_prompt = role_prompt(
        agent, "coder", CODER_INTRODUCTION,
        f"# Task description\n{agent.task_desc}\n\n# Approved plan\n{format_planning_result_for_plan(plan_json)}\n\n"
        + instructions_md(get_impl_guideline_from_agent(agent) | prompt_resp_fmt()),
        f"{opener(agent.data_preview, 'review')}\nThe current solution uses the following code:\n"
        f"{wrap_code(champion.code)}",
    )
    node = spawn_child(
        agent, champion, f"tournament_{slot_label}", rewrite_prompt, label=f"tournament {slot_label}",
        diff_fn=lambda: diff_from_plan(
            agent, plan_json, f"Tournament {slot_label}",
            parent_code=champion.code,
            data_preview=agent.data_preview,
            execution_output=_output_of(champion),
            introduction=CODER_INTRODUCTION,
            role=role,
        ),
    )
    node.engine_mode, node.tournament_round, node.tournament_slot = "mode2_tournament", round_id, slot_label
    return node


def run_slot(agent, champion: SearchNode, slot: str, round_id: int, get_brief: Callable[[], str]) -> SearchNode:
    """One tournament slot, from the shared brief to a candidate node."""
    champion.add_expected_child_count()  # first: the engine takes it back when the slot fails
    planners = {"orthodox_1": plan_orthodox_1, "orthodox_2": plan_orthodox_2_astra, "moonshot": plan_moonshot_astra}
    plan = planners[slot](agent, champion, get_brief())
    logger.info("[mode2] round %d %s: plan mode=%s", round_id, slot, plan.get("mode"))
    return materialize_candidate(agent, champion, plan, slot, round_id)
