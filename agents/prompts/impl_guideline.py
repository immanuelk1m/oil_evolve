"""Implementation guideline tailored for Step-100 HARF pure zero-shot Chronos-2 + Retrieval."""

from __future__ import annotations

import humanize
from harf_runtime import constants as C

from agents.prompts import harf_rules as R


def get_impl_guideline_from_agent(agent):
    """Build step-based implementation guideline from agent config (no wall-clock limit)."""
    steps_remaining = max(0, int(agent.acfg.steps) - int(getattr(agent, "current_step", 0)))
    exec_timeout = int(agent.cfg.exec.timeout)
    return get_impl_guideline(
        total_steps=int(agent.acfg.steps),
        steps_remaining=steps_remaining,
        exec_timeout=exec_timeout,
        expose_prediction=getattr(agent.acfg, "expose_prediction", False),
        pretrain_model_dir=getattr(agent.cfg, "pretrain_model_dir", ""),
    )


def get_impl_guideline(
    total_steps: int = 100,
    steps_remaining: int = 100,
    exec_timeout: int = 1800,
    expose_prediction: bool = False,
    pretrain_model_dir: str = "",
) -> dict:
    """Build implementation guideline for HARF pure zero-shot Chronos-2 + Retrieval."""
    impl_guideline = [
        f"**Search Budget**: Steps remaining = {steps_remaining} / {total_steps} (no wall-clock limit) | Per-run safety timeout = {humanize.naturaldelta(exec_timeout)}",
        "",
        "🎯 **CRITICAL NON-NEGOTIABLE HARF REQUIREMENTS**:",
        "",
        "**1. Pure Zero-Shot Chronos-2 + Causal Retrieval ONLY (NO Ensembling, NO Training)**",
        "• " + R.ARCHITECTURE,
        *R.bullets(R.FORBIDDEN, "• ❌ STRICTLY FORBIDDEN: "),
        "",
        "**2. Fixed Runtime (`harf_runtime`): Chronos-2 on the GPUs, origin parallelism, submission**",
        *R.bullets(R.RUNTIME),
        "",
        "**3. Strict Temporal Causality (Zero Leakage)**",
        *R.bullets(R.CAUSALITY),
        "",
        "**4. Official Metric & Hard RMSE / Volatile Non-Regression Guardrails**",
        f"• `finish()` reports Full MAE over all {C.EXPECTED_ROWS:,} predictions (lower is better; baseline = `{R.BASELINE_MAE}`), RMSE and h1..h4.",
        "• 🚨 HARD NON-REGRESSION GUARDRAILS (auto-rejected as invalid if ANY is violated):",
        *[f"  {i}) `{g}`" for i, g in enumerate(R.GUARDRAILS, 1)],
        "• Do NOT over-smooth or shrink toward persistence (which reduces calm MAE while breaking RMSE & Volatile shock accuracy).",
        "• An independent validator recomputes Full MAE, Full RMSE, Volatile MAE, and Volatile RMSE from the submission; a score mismatch > `1e-4` or a guardrail regression marks the run invalid.",
        "",
        "**5. Hardware & Environment**",
        "• Linux, 24 CPU threads (the run is pinned to its share), 2x NVIDIA RTX A5000 24 GB (CUDA). Inputs are in `./input/` (`df.csv`, `fold_table.csv`).",
        "• NO `tqdm`, minimal logging (`run_origins`/`finish` already report progress and the summary).",
    ]
    if pretrain_model_dir:
        impl_guideline.append(f"• Offline model cache directory: `{pretrain_model_dir}`")
    if expose_prediction:
        impl_guideline.append(
            "• Include a well-documented `predict()` entry point for reuse."
        )
    return {"Implementation guideline": impl_guideline}
