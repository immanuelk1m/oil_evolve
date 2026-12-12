"""Data Leakage Agent: LLM-based data leakage check for node code."""

import logging
from typing import cast

from llm import FunctionSpec, query
from engine.search_node import SearchNode
from utils.response import wrap_code
from agents.prompts import harf_rules as R
from llm import is_provider_error

logger = logging.getLogger("MLEvolve")

DATA_LEAKAGE_CHECK_SPEC = FunctionSpec(
    name="check_data_leakage",
    json_schema={
        "type": "object",
        "properties": {
            "has_leakage": {
                "type": "boolean",
                "description": (
                    "true if there are signs of data leakage that could lead to unrealistically high validation metrics, "
                    "false otherwise. Common data leakage patterns include:\n"
                    "1. Using test/validation data during training (e.g., fitting scaler/encoder on full dataset)\n"
                    "2. Incorrect train/validation split causing temporal or group leakage\n"
                    "3. Feature engineering using global statistics from validation/test set\n"
                    "4. Data augmentation duplicating validation samples into training\n"
                    "5. Using target/future information not available at prediction time\n"
                    "IMPORTANT: Consider task complexity. Simple tasks (e.g., clear binary classification) "
                    "can legitimately achieve near-perfect scores without leakage."
                ),
            },
            "leakage_reason": {
                "type": "string",
                "description": (
                    "Provide a detailed explanation:\n"
                    "- If has_leakage=true: Describe the specific code pattern causing leakage (e.g., "
                    "'Line 45 fits StandardScaler on entire dataset including validation data before splitting')\n"
                    "- If has_leakage=false: Explain why the high metric is reasonable (e.g., "
                    "'Task is simple binary image classification with clear visual patterns, 0.99+ accuracy is achievable')"
                ),
            },
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"],
                "description": (
                    "Confidence level:\n"
                    "- high: Clear evidence of leakage in code (e.g., explicit use of validation data in training)\n"
                    "- medium: Suspicious patterns that likely cause leakage (e.g., unclear split logic)\n"
                    "- low: Task might be simple or code is unclear, uncertain about leakage"
                ),
            },
        },
        "required": ["has_leakage", "leakage_reason", "confidence"],
    },
    description="Detect data leakage issues that lead to unrealistically high validation metrics.",
)



def run(agent, node: SearchNode) -> dict:
    from agents.common import parent_code_diff

    try:
        baseline = getattr(agent, "baseline_metrics", None)
        seed_mae = f" ({baseline['mae_all']:.6f})" if baseline else ""
        introduction = (
            "You are an expert quantitative time-series & ML auditor specializing in detecting temporal data leakage "
            "and architectural violations in HARF (Retrieval-Augmented Zero-Shot Chronos-2) crude oil forecasting pipelines.\n\n"
            "STRICT HARF CAUSAL & ARCHITECTURAL AUDIT RULES (flag has_leakage=true if ANY violated):\n"
            f"Audit all five pre-2023 blocks. {R.VALIDATION}\n"
            + "".join(f"{i}. Causality: {rule}\n" for i, rule in enumerate(R.CAUSALITY, 1))
            + f"{len(R.CAUSALITY) + 1}. Forbidden modeling shortcuts: " + "; ".join(R.FORBIDDEN) + ".\n"
            + f"{len(R.CAUSALITY) + 2}. Evaluation integrity: forecasts come from `harf_runtime.run_origins` and the "
            "score from `harf_runtime.finish` (Full MAE over every validation prediction); the solution must not compute "
            "or print its own score.\n"
            + f"{len(R.CAUSALITY) + 3}. Data access: `harf_runtime.load_data()` only. No hard-coded dates, years or price "
            "levels of known events, no calendar or event special-casing, and no knowledge of what the market did "
            "after the last panel row.\n\n"
            "SCOPE NOTE: Flag `has_leakage=true` ONLY for the causality, forbidden-modeling, evaluation-integrity, or "
            "data-access rules above. Do NOT flag inactive `HPO_SPACE` parameters (for example `CANDIDATE_POOL_SIZE` "
            "when no reranking is active yet): automated HPO detects and drops inactive parameters automatically.\n\n"
            f"Explain plausible gains in transfer and the Full MAE relative to the seed{seed_mae}. If the code "
            "satisfies every causality and architecture rule above, return has_leakage=false with a clear justification."
        )

        prompt = {
            "Introduction": introduction,
            "Task description": agent.task_desc,
            "Implementation": wrap_code(node.code),
            "Diff against parent (raw)": f"```diff\n{parent_code_diff(node)}\n```",
            "Execution output": wrap_code(node.term_out, lang=""),
            "Validation metric": f"{node.metric.value:.4f} (maximize={agent.metric_maximize})",
        }

        response = cast(
            dict,
            query(
                system_message=prompt,
                user_message=None,
                func_spec=DATA_LEAKAGE_CHECK_SPEC,
                role="data_leakage",
                cfg=agent.cfg,
            ),
        )

        has_leakage = response["has_leakage"]
        confidence = response["confidence"]
        reason = response["leakage_reason"]

        logger.info(
            f"Data leakage check for node {node.id}: "
            f"has_leakage={has_leakage}, confidence={confidence}"
        )
        logger.info(f"Reason: {reason}")

        return {
            "has_leakage": has_leakage,
            "reason": reason,
            "confidence": confidence,
        }
    except Exception as e:
        if is_provider_error(e):
            raise  # the provider is down: the step is retried later, no node skips its audit
        logger.error(f"Data leakage check failed for node {node.id}: {e}")
        return {
            "has_leakage": False,
            "reason": f"Leakage check failed due to error: {str(e)}",
            "confidence": "low",
        }
