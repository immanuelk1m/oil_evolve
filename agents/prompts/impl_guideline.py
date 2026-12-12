"""Implementation guideline tailored for Step-100 HARF pure zero-shot Chronos-2 + Retrieval."""

from __future__ import annotations

import humanize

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
        baseline_metrics=getattr(agent, "baseline_metrics", None),
    )


def get_impl_guideline(
    total_steps: int = 100,
    steps_remaining: int = 100,
    exec_timeout: int = 1800,
    expose_prediction: bool = False,
    pretrain_model_dir: str = "",
    baseline_metrics: dict | None = None,
) -> dict:
    """Build implementation guideline for HARF pure zero-shot Chronos-2 + Retrieval (`baseline_metrics`: the seed's
    own validation metrics, None until it has run)."""
    seed_mae = f" (seed: `{baseline_metrics['mae_all']:.6f}`)" if baseline_metrics else ""
    impl_guideline = [
        f"**Search Budget**: Steps remaining = {steps_remaining} / {total_steps} (no wall-clock limit) | Per-run safety timeout = {humanize.naturaldelta(exec_timeout)}",
        "",
        "🎯 **CRITICAL NON-NEGOTIABLE HARF REQUIREMENTS**:",
        "",
        "**1. Pure Zero-Shot Chronos-2 + Causal Retrieval ONLY (NO Ensembling, NO Training)**",
        "• " + R.ARCHITECTURE,
        "• " + R.VARIABLES,
        *R.bullets(R.FORBIDDEN, "• ❌ STRICTLY FORBIDDEN: "),
        "",
        "**2. Fixed Runtime (`harf_runtime`): Chronos-2 on the GPUs, origin parallelism, submission**",
        *R.bullets(R.RUNTIME),
        "",
        "**3. Strict Temporal Causality (Zero Leakage)**",
        *R.bullets(R.CAUSALITY),
        "",
        "**4. Nested walk-forward objective and per-window guardrails**",
        "• " + R.VALIDATION,
        f"• Minimize six-metric transfer loss across B1..B5. `finish()` still reports Full MAE over its fold table{seed_mae}.",
        "• Each window checks non-regression against the seed on the same origins.",
        *R.bullets(R.guardrails(baseline_metrics)),
        "• Do NOT over-smooth or shrink toward persistence (which reduces calm MAE while breaking RMSE & Volatile shock accuracy).",
        "• An independent validator recomputes Full MAE, Full RMSE, Volatile MAE, and Volatile RMSE from the submission; a score mismatch > `1e-4` makes the run invalid, a guardrail regression makes it infeasible.",
        "",
        "**5. `PARAMS` + `HPO_SPACE` contract**",
        *R.bullets(R.HPO_CONTRACT),
        "• Automated HPO optimizes nested transfer and applies separate guardrails on pre208 and val52. "
        "It favors default parameters when resampling gives weak evidence for gains.",
        "",
        "**6. ADOPTION GATE and arm overfitting**",
        *R.bullets(R.ADOPTION_GATE),
        "",
        "**7. Hardware & Environment**",
        "• Linux, 24 CPU threads (the run is pinned to its share), 2x NVIDIA RTX A5000 24 GB (CUDA).",
        "• NO `tqdm`, minimal logging (`run_origins`/`finish` already report progress and the summary).",
    ]
    if pretrain_model_dir:
        impl_guideline.append(f"• Offline model cache directory: `{pretrain_model_dir}`")
    if expose_prediction:
        impl_guideline.append(
            "• Include a well-documented `predict()` entry point for reuse."
        )
    return {"Implementation guideline": impl_guideline}
