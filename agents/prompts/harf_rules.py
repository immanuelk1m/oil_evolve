"""HARF rules, stated once for every prompt that needs them (guideline, environment, code review, leakage audit).

Numbers come from harf_runtime.constants, the same values the validator enforces.
"""

from harf_runtime import constants as C

BASELINE_MAE = f"{C.BASELINE_FULL_MAE:.6f}"
GUARDRAILS = [
    f"Full RMSE <= {C.BASELINE_FULL_RMSE:.6f}",
    f"Volatile MAE <= {C.BASELINE_VOLATILE_MAE:.6f}",
    f"Volatile RMSE <= {C.BASELINE_VOLATILE_RMSE:.6f}",
]
SUBMISSION_COLUMNS = "origin_date,target,horizon,pred_price"

ARCHITECTURE = (
    "Every forecast comes from zero-shot `amazon/chronos-2` (run by `harf_runtime.run_origins`) on contexts built "
    "with causal historical analog retrieval (HARF) over `df.csv`'s 138 variables."
)
FORBIDDEN = [
    "model ensembling or averaging/blending/stacking predictions across models, seeds or Chronos runs",
    "supervised ML predictors (LightGBM, XGBoost, CatBoost, Ridge, Lasso, LinearRegression, RandomForest, MLP, SVR, "
    "ARIMA, Prophet)",
    "fine-tuning or gradient updates (`.backward()`, `optimizer.step()`, `Trainer`)",
    "analog-only fallbacks that bypass Chronos-2, constants, placeholders or dummy values",
    "subprocess / `os.system` / `os.popen` calls (no self-ablation runs inside the script)",
]

# What the solution gets from the fixed runtime and what it must leave to it.
RUNTIME = [
    "`harf_runtime` is fixed infrastructure (not part of the solution, not editable). Import from it: "
    "`from harf_runtime import load_data, run_origins, finish, ...`.",
    "`raw, folds = load_data()` reads `./input/df.csv` (from 2011-01-01) and `./input/fold_table.csv`.",
    "`preds = run_origins(build_inputs, folds)`: `build_inputs(origin_idx) -> (context_df, future_df)` is the "
    "solution's module-level function, a pure function of `origin_idx` and data prepared before the call "
    "(columns `id`, `timestamp`, the 4 `OIL_TARGETS`, covariates; one series id per origin). The runtime builds all "
    "origins in parallel CPU worker processes and forecasts them jointly (cross-learning over the 4 crudes, median "
    "quantile) with Chronos-2 in float32 on every CUDA GPU. `quantile=` may be passed.",
    "`finish(df, folds, preds, started)` writes the submission where the evaluator expects it, checks it (2,688 "
    "finite positive rows) and prints `Final Validation Score: <Full MAE>` as the last line.",
    "Reusable helpers (a solution may define its own variants instead): `EPS`, `HORIZON`, `OIL_TARGETS`, "
    "`causal_fill_numeric`, `safe_log_return`, `rolling_robust_z`, `rolling_drawdown`, `quantile_bins`, `discrete_mi`.",
    "Never import `chronos`, load or call Chronos-2 (`from_pretrained`, `predict_df`, `predict_quantiles`), pick "
    "devices, or write the submission/score yourself: the validator rejects it. Keep all work inside `main()` "
    "under `if __name__ == '__main__':` (the runtime starts worker processes).",
]

CAUSALITY = [
    f"At each of the {C.EXPECTED_ORIGINS} rolling origins `t` (`2023-01-02` .. `2026-03-16`), only rows `<= t` may "
    "be observed.",
    "Candidate historical KB windows (`o - L + 1 .. o + H`) must end strictly before the query history start "
    "(`o + H < t - L + 1`).",
    "Mutual information / covariate selection / feature ranking must use `train_end <= t - H`, so prices after `t` "
    "are never touched.",
    "Scalers and missing-value fills must be strictly causal (`ffill`/expanding/rolling up to `t`; never `bfill` or "
    "full-dataset statistics).",
    "`future_df` must not contain realized covariates from `t+1..t+4` (only causal origin values, step indicators, "
    "or causal analog-derived features).",
]


def bullets(lines: list[str], mark: str = "• ") -> list[str]:
    return [mark + line for line in lines]
