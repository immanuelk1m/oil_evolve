# HARF: Pure Zero-Shot Chronos-2 + Causal Historical Analog Retrieval for Multi-Target Weekly Crude Oil Forecasting

## Goal

Improve the **HARF (Historical Analog Retrieval-Augmented Forecasting)** architecture for weekly 4-step-ahead crude oil price forecasting across 4 global benchmark crudes simultaneously:
1. `Com_DubaiOil` (Dubai)
2. `Com_OmanOil` (Oman)
3. `Com_BrentCrudeOil` (Brent)
4. `Com_CrudeOil` (WTI)

**Minimize nested walk-forward transfer loss** over 4,160 predictions from 260 weekly origins within the **Pure Zero-Shot Chronos-2 + Causal Retrieval** framework and the 14 variables in `df.csv`. Improve across validation blocks and preserve the Full, Volatile and Stable metrics in both `pre208` and `val52` against the HARF seed.

The validation period is the only period that exists in the workspace. The chosen solution is later tuned automatically and then scored once on a sealed, later period, so prefer **mechanisms that should generalize across market regimes** over tricks that fit particular validation weeks.

---

## Strict Architectural Constraints (NON-NEGOTIABLE — Enforced by Automated AST Guard)

1. **Pure Zero-Shot `amazon/chronos-2` + Causal Retrieval ONLY**:
   - Every forecast MUST be produced by zero-shot `amazon/chronos-2`, run by the fixed `harf_runtime.run_origins`, on contexts built with causal historical analog retrieval (HARF).
   - **NO ensembling of any kind**: Do NOT average, blend, or stack predictions across multiple models, multiple seeds, or multiple Chronos runs.
   - **NO supervised ML / statistical forecasting models**: Do NOT import or call LightGBM, XGBoost, CatBoost, Ridge, Lasso, LinearRegression, RandomForest, GradientBoosting, MLP, SVR, ARIMA, SARIMAX, Prophet, or custom trained PyTorch models.
   - **NO fine-tuning or gradient updates**: Do NOT use `torch.optim`, `.backward()`, `Trainer`, or any weight training. Chronos-2 must remain strictly zero-shot.
   - **NO analog-only fallback**: Do not bypass Chronos-2 with pure analog averages or persistence.
2. **Fixed runtime (`harf_runtime`)**: Chronos-2 loading and inference (pinned checkpoint, float32, on every CUDA GPU, never CPU), per-origin parallelism and submission writing are fixed infrastructure. A solution imports `harf_runtime`, prepares its features once, defines `build_inputs(origin_idx) -> (context_df, future_df)`, calls `preds = run_origins(build_inputs, folds)` and ends with `finish(df, folds, preds, started)`, all inside `main()` under `if __name__ == '__main__':`. It must not import `chronos` or call `from_pretrained` / `predict_df` / `predict_quantiles` itself.
3. **Dataset scope**. Use only `harf_runtime.load_data()`, which returns the weekly panel (626 Monday observations, `2011-01-10` to `2023-01-02`, `dt` + 14 variables) and the fold table. The AST guard rejects opening files, naming data paths and importing download libraries.
4. **`PARAMS` + `HPO_SPACE` contract** (next section).

---

## `PARAMS` + `HPO_SPACE` Contract (REQUIRED — Enforced by Automated AST Guard)

After the architecture search, Optuna TPE tunes the frozen solution's constants over the same five blocks. The objective combines nested transfer loss with penalties for per-window guardrail breaches and parameter boundary hits. Moving-block bootstrap evidence in both windows determines whether to retain the default configuration. Declare two module-level literals near the top of the script.

```python
PARAMS = {            # defaults: what this script runs with
    "HISTORY_LENGTH": 16,
    "FIXED_K": 3,
    "POINT_DECAY": 0.96,
    "STRESS_BAND": (0.65, 0.80),
}
HPO_SPACE = {         # what the HPO may try for each of them
    "HISTORY_LENGTH": {"kind": "cat", "choices": [8, 12, 16, 24, 32, 48, 64, 96]},
    "FIXED_K": {"kind": "int", "low": 1, "high": 10},
    "POINT_DECAY": {"kind": "float", "low": 0.80, "high": 1.00},
    "STRESS_BAND": {"kind": "band", "low": [0.50, 0.75], "width": [0.05, 0.25], "high_max": 0.99},
}
```

- Both are plain literal dicts, assigned exactly once. `PARAMS` is never modified at run time.
- Every tunable numeric constant (context length, K, pool size, covariate count, decay rates, rolling windows, regime thresholds and bands, penalties, blend weights) is declared in both and read as `PARAMS["NAME"]` where it takes effect (a module constant `NAME = PARAMS["NAME"]` that the code uses is fine). Do not hide magic numbers in the code: separate the structural mechanism from its tunable parameters.
- Declare 3 to 12 entries in `HPO_SPACE`, with each default inside its range. Supported kinds are `int`, `float` and `logfloat` (`low` < `high`), `cat` (at least 2 distinct `choices`) and `band` (a `(low, high)` threshold pair with separate ranges for `low` and width).
- Core axes must be tunable whenever the solution has them: context length (`HISTORY_LENGTH`, `CONTEXT_LENGTH`, `CALM_HISTORY` or `ACTIVE_HISTORY`; at least one, 4 to 96 weeks), analog count (`FIXED_K` / `ACTIVE_K` / `K`), candidate pool (`CANDIDATE_POOL_SIZE` / `POOL_SIZE`), covariate count (`MAX_CHRONOS_COVARIATES` / `COVARIATE_COUNT`), `POINT_DECAY`.
- Every entry must really change the predictions, and the code must run for every value in its range. Use honest, wide ranges rather than narrow ones around a value that happened to score well.
- Because the HPO tunes the constants, spend search steps on **mechanisms**, not on re-tuning numbers by hand.

---

## Complexity Budget & Anti-Bloat Rules

- Run Chronos once per origin. Evaluate ablations as separate candidates. The AST guard rejects subprocess imports and calls, including shell execution via `os.system` or `os.popen`.
- Change one axis per candidate. Budget one stress axis and at most two explicitly named tiers. Pass the tier directly to its consumers. Inferring it from retrieval parameters such as `K` or `sep` couples independent decisions.
- Give each tuning constant one role. If two controls happen to use `.70` or `6.0`, name them independently so changing one leaves the other intact.
- Reuse feature and stress computations. The validator warns above 400 AST statements or 40 branches and rejects above 550 statements or 60 branches.
- Submit clean code without diff or patch markers such as `<<<<<<<`, `=======` or `>>>>>>>`, including in strings.
- Periodically remove gates, constants and feature families with no measured benefit. When performance ties, retain the simpler candidate.

## Dataset (15 columns: `dt` + 14 variables)

The search is restricted to these 14 variables (the HARF baseline uses exactly these). The panel contains nothing else; reading any other column raises `KeyError`.
- **Targets (4)**: `Com_DubaiOil` (Dubai spot), `Com_OmanOil` (Oman spot), `Com_BrentCrudeOil` (Brent futures), `Com_CrudeOil` (WTI futures)
- **Macro-financial (1)**: `Idx_SnPVIX` (VIX, S&P 500 option-implied volatility)
- **Policy-geopolitical (5)**: `USEPUINDXD` (daily EPU), `GPRD` (GPR), `GPRD_ACT` (GPR-Acts), `GPRD_THREAT` (GPR-Threats), `N10D` (GPR-N10D)
- **Refined products (4)**: `Com_Petronet_Gasoline_92RON`, `Com_Petronet_HSFO_180cst_3_5pct`, `Com_Petronet_Kerosene`, `Com_Petronet_Naphtha`

New signals must be derived from these: crude spreads (Dubai–Brent, Oman–Dubai, Brent–WTI), product cracks vs Dubai, changes, drawdowns and volatility of any of the 14.

---

## Evaluation Protocol & Strict Causality Rules

- **Five-block validation**. `val260` covers 260 consecutive weekly origins from `2017-12-18` through `2022-12-05`. B1..B4 form `pre208`. B5 is `val52` and spans `2021-12-13` through `2022-12-05`. The data is physically cut at `2023-01-02`.
- **Horizons**. Forecast price `P_j(t + h)` for each of four targets at horizons 1 through 4. The full fold table yields 4,160 predictions, including the 832 for `val52`.
- **Transfer score**. Rank models on the leaderboard's six metrics (MAE and MSE for Full, Volatile and Stable) and normalize the corresponding MAE and RMSE measures against the seed to compute L6. F1..F3 select or measure on expanding in-sample blocks and validate against the next held-out block. Lower transfer scores are better. Rank degradation from in-sample to held-out blocks and rank gaps between the two windows count against a candidate.
- **Per-window guardrails**. In both `pre208` and `val52`, Full RMSE, Volatile MAE, Volatile RMSE and Stable MAE must stay within tolerance of the seed. For each crude, the volatility cutoff is the 90th percentile of four-week absolute log moves already realized by the block's first origin. Moves above the cutoff are Volatile and all other moves are Stable.
- **Adoption gate**. Moving-block bootstrap must support the gains across both windows. Added parameters and branches raise the required confidence. Gains must survive removing the two most favorable origins and transfer under a small nested HPO probe. Reject arms tied to a single year or episode and avoid stacking arms in one change. Code removals need strict non-regression on all six metrics in each window.
- **Zero-Leakage Contract (Audited by Cross-Family Auditor)**:
  1. At origin `t` (`origin_idx`), ONLY rows `<= origin_idx` are observable.
  2. Candidate historical KB windows (`o - L + 1 .. o + H`) MUST end strictly before the query history window starts: `o + H < origin_idx - L + 1` (i.e. `o <= origin_idx - L - H`).
  3. Mutual Information / covariate ranking MUST use `train_end <= origin_idx - H` so `P(t+1..t+4)` is never seen.
  4. Missing-value imputation and scaling MUST be strictly causal (`ffill` + expanding/rolling stats up to `origin_idx`; NEVER `bfill` or full-series statistics).
  5. Future covariates in `future_df` MUST NOT contain realized values from `t+1..t+4` (only causal origin values, step indicators, or causal analog-derived features).
  6. No calendar special-casing: no hard-coded dates, years, price levels of a known event, or knowledge of what the market did after the last row of the panel.

---

## Submission Format & Required Output

`harf_runtime.finish` produces both outputs below from the solution's predictions; solutions do not write them themselves.

1. The submission CSV written by `finish` has the header `origin_date,target,horizon,pred_price` and one row per origin, target and horizon (4,160 on the full fold table).
   - `origin_date`: `YYYY-MM-DD` matching the fold table
   - `target`: one of `Com_DubaiOil`, `Com_OmanOil`, `Com_BrentCrudeOil`, `Com_CrudeOil`
   - `horizon`: integer `1`, `2`, `3`, `4`
   - `pred_price`: finite positive float
2. `finish` prints `Final Validation Score: <full_mae>` as the **very last line** of stdout.

---

## HARF Research Directions (Within Pure Zero-Shot Chronos-2 + Retrieval)

Preserve the seed's raw-price (USD/bbl) multivariate-group Chronos-2 backbone and apply **controlled, single-mechanism upgrades**; do not rewrite the pipeline from scratch.

1. **Regime-aware retrieval**: match calm queries with calm analogs and stressed queries with shock analogs, for example with causal volatility or amplitude similarity inside the shape-ranked candidate pool.
2. **Shock onset vs post-peak reversal**: use causal VIX changes, GPR surges, regional spread acceleration and drawdowns in the retrieval ranking to separate an early surge from exhaustion.
3. **Derived features from the 14 variables**: one family at a time, such as product cracks vs Dubai, crude spreads and their acceleration, or EPU / GPR regime changes.
4. **Covariate selection**: recent-weighted MI, rank correlation, an mRMR redundancy penalty, or per-family quotas; expanding vs rolling causal scaling and outlier damping on covariates (targets stay raw prices).
5. **Analog diversity**: non-overlapping windows or an MMR penalty, so the K analogs are not adjacent weeks of one episode.
6. **Dynamic K and context length**: let causal evidence (regime, similarity of the pool) choose how many analogs and how long a history each origin gets.
7. **Known-future encodings**: richer step indicators in `future_df` (profiles, one-hot horizons), or causal analog-derived covariate paths.
