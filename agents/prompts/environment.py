"""Environment/package prompt for Pure Zero-Shot Chronos-2 + Retrieval (HARF) on 2x CUDA GPUs."""

from agents.prompts import harf_rules as R


def get_prompt_environment():
    """Installed packages and strict architectural environment description."""
    pkgs = [
        "harf_runtime (fixed: data loading, Chronos-2 on all GPUs via run_origins, submission via finish)",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn (preprocessing/MI utilities ONLY — NO supervised ML predictors)",
        "torch / chronos-forecasting / transformers (used by harf_runtime; not imported by the solution)",
    ]
    pkg_str = ", ".join([f"`{p}`" for p in pkgs])

    return {
        "Installed Packages & Allowed Stack": (
            f"Available packages: {pkg_str}. STRICT ARCHITECTURAL RULE: {R.ARCHITECTURE} "
            "LightGBM, XGBoost, CatBoost, Ridge/Lasso/MLP/RandomForest/ARIMA predictors, fine-tuning/gradient updates, "
            "and model/prediction ensembling are NOT installed and are STRICTLY FORBIDDEN."
        )
    }
