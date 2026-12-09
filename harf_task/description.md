# HARF: Pure Zero-Shot Chronos-2 + Causal Historical Analog Retrieval for Multi-Target Weekly Crude Oil Forecasting

## Goal

Improve the **HARF (Historical Analog Retrieval-Augmented Forecasting)** architecture for weekly 4-step-ahead crude oil price forecasting across 4 global benchmark crudes simultaneously:
1. `Com_DubaiOil` (Dubai)
2. `Com_OmanOil` (Oman)
3. `Com_BrentCrudeOil` (Brent)
4. `Com_CrudeOil` (WTI)

The official baseline (`v367h5clean`) achieves **Full MAE = 4.145931** (RMSE = 7.418362, h1 = 2.5150, h2 = 3.8023, h3 = 4.8077, h4 = 5.4587; **Volatile MAE = 18.697266** across 10 volatile origins / 124 rows; Dubai = 4.5846, Oman = 4.5884, Brent = 3.7006, WTI = 3.7101) over all 2,688 out-of-sample walk-forward predictions. Your goal is to **minimize Full MAE below 4.145931** while also reducing **Volatile MAE below 18.697266** (notice Dubai/Oman errors and volatile shock weeks dominate total MAE!), strictly within the **Pure Zero-Shot Chronos-2 + Causal Retrieval** framework using the 138 available variables in `df.csv`.

---

## Strict Architectural Constraints (NON-NEGOTIABLE — Enforced by Automated AST Guard)

1. **Pure Zero-Shot `amazon/chronos-2` + Causal Retrieval ONLY**:
   - Every forecast MUST be produced by zero-shot `amazon/chronos-2`, run by the fixed `harf_runtime.run_origins`, on contexts built with causal historical analog retrieval (HARF).
   - **NO ensembling of any kind**: Do NOT average, blend, or stack predictions across multiple models, multiple seeds, or multiple Chronos runs.
   - **NO supervised ML / statistical forecasting models**: Do NOT import or call LightGBM, XGBoost, CatBoost, Ridge, Lasso, LinearRegression, RandomForest, GradientBoosting, MLP, SVR, ARIMA, SARIMAX, Prophet, or custom trained PyTorch models.
   - **NO fine-tuning or gradient updates**: Do NOT use `torch.optim`, `.backward()`, `Trainer`, or any weight training. Chronos-2 must remain strictly zero-shot.
   - **NO analog-only fallback**: Do not bypass Chronos-2 with pure analog averages or persistence.
2. **Fixed runtime (`harf_runtime`)**: Chronos-2 loading and inference (float32, on every CUDA GPU, never CPU), per-origin parallelism and submission writing are fixed infrastructure. A solution imports `harf_runtime`, prepares its features once, defines `build_inputs(origin_idx) -> (context_df, future_df)`, calls `preds = run_origins(build_inputs, folds)` and ends with `finish(df, folds, preds, started)`, all inside `main()` under `if __name__ == '__main__':`. It must not import `chronos` or call `from_pretrained` / `predict_df` / `predict_quantiles` itself.
3. **Dataset Scope**:
   - Use ONLY `./input/df.csv` (797 weekly Monday observations from `2011-01-10` to `2026-04-13`, 138 feature columns + `dt`) and `./input/fold_table.csv` (168 evaluation origins).

---

## Complexity Budget & Anti-Bloat Rules

- Run Chronos once per origin. Evaluate ablations as separate candidates. The AST guard rejects subprocess imports and calls, including shell execution via `os.system` or `os.popen`.
- Change one axis per candidate. Budget one stress axis and at most two explicitly named tiers. Pass the tier directly to its consumers. Inferring it from retrieval parameters such as `K` or `sep` couples independent decisions.
- Give each tuning constant one role. If two controls happen to use `.70` or `6.0`, name them independently so changing one leaves the other intact.
- Reuse feature and stress computations. Keep diagnostics short. Above 600 AST statements or 80 conditionals, the validator flags the candidate for pruning.
- Periodically remove gates, constants and feature families with no measured benefit. When performance ties, retain the simpler candidate.

## Dataset (`./input/df.csv` — 139 columns: `dt` + 138 variables)

The baseline only uses 14 base variables (`USEPUINDXD`, `Idx_SnPVIX`, 4 crude oils, 4 Petronet products, `GPRD*`, `N10D`). The full `df.csv` contains **138 rich weekly domain variables** that you are encouraged to explore causally:
- **4 Target Crude Benchmarks**: `Com_DubaiOil`, `Com_OmanOil`, `Com_BrentCrudeOil`, `Com_CrudeOil`
- **7 Refined Petroleum Products (Crack-Spread Signals)**: `Com_Petronet_Diesel_0_05pct`, `Com_Petronet_Gasoline_92RON`, `Com_Petronet_Gasoline_95RON`, `Com_Petronet_HSFO_180cst_3_5pct`, `Com_Petronet_HSFO_380cst_3_5pct`, `Com_Petronet_Kerosene`, `Com_Petronet_Naphtha`
- **Macro / Geopolitical / Cross-Asset Volatility (10 vars)**: `Idx_OVX` (oil implied volatility), `Idx_SnPVIX`, `Idx_GVZ` (gold vol), `Bonds_MOVE` (bond vol), `Com_BloombergCommodity_BCOM`, `Com_LMEX`, `USEPUINDXD`, `N10D`, `GPRD`, `GPRD_ACT`, `GPRD_THREAT`
- **CFTC Speculative & Commercial Positioning (`_lag1`, 7 vars)**: `Com_Brent_MM_Long_lag1`, `Com_Brent_MM_Short_lag1`, `Com_WTI_MM_Long_lag1`, `Com_WTI_MM_Short_lag1`, `Com_CFTC_TotalOpenInterest_lag1`, `Com_CFTC_CommNet_lag1`, `Com_CFTC_SpecNet_lag1`
- **US Rig Count, Refinery Utilization, Cushing & SPR (`_lag1`)**: `Com_US_RigCount_lag1`, `Com_US_RigCount_Chg_lag1`, `Com_RefUtil_lag1`, `Com_USCrude_Inv_Chg_lag1`, `Com_USCrude_Inv_ExSPR_lag1`, `Com_Cushing_Inv_lag1`, `Com_Cushing_Inv_Chg_lag1`, `Com_US_SPR_lag1`, `Com_US_SPR_Share_lag1`, `Com_Distillate_Inv_lag1`, `Com_Gasoline_Inv_lag1`, `Com_Investing_Baker_Hughes_US_Oil_Rig_Count_lag1`, `Com_Investing_EIA_Crude_Oil_Inventories_lag1`
- **EIA Weekly Petroleum Balance (`_lag1`, ~98 vars)**: Crude & product imports/exports/net imports, refinery gross inputs & distillation capacity, finished product net production, days of supply, detailed stock levels, and product supplied.

*(Note: `_lag1` columns are already lagged by 1 publication week in `df.csv` to prevent publication-delay lookahead, so row `t` is strictly observable at origin `t`.)*

---

## Evaluation Protocol & Strict Causality Rules

- **Origins**: Exact **168 consecutive weekly origins** listed in `./input/fold_table.csv` (`2023-01-02` idx 625 through `2026-03-16` idx 792).
- **Horizons**: `H = 4` (`h = 1, 2, 3, 4` weeks ahead), predicting price level `P_j(t + h)`.
- **Total Predictions**: `168 origins × 4 targets × 4 horizons = 2,688` predictions.
- **Primary Evaluation Metric (LOWER IS BETTER)**:
  - **Full MAE** = `mean(|pred_price - actual_price|)` over all 2,688 predictions (baseline `4.145931`).
  - Lower is better (`lower_is_better = true`, `maximize = false`).
- **HARD NON-REGRESSION GUARDRAILS (Automated Rejection if Violated)**:
  - Any candidate that regresses worse than the baseline on **Full RMSE** or **Volatile regime** is **AUTOMATICALLY REJECTED (`GUARDRAIL_VIOLATION`)** even if Full MAE improves:
    1. **Full RMSE MUST NOT regress**: `Full RMSE <= 7.418362` (baseline `7.418362`)
    2. **Volatile MAE MUST NOT regress**: `Volatile MAE <= 18.697266` (baseline `18.697266`)
    3. **Volatile RMSE MUST NOT regress**: `Volatile RMSE <= 28.360823` (baseline `28.360823`)
  - **Volatile Definition**: For each crude `j`, threshold `θ_j` = 90th percentile of `|log P_j(t+4) - log P_j(t)|` over pre-2023 origins (`dt < 2023-01-01`). Evaluation `(origin, target)` pairs with realized `|log P_j(t+4) - log P_j(t)| > θ_j` (10 distinct origins, 31 origin-target pairs = 124 rows) form the **Volatile** subset.
  - **Design Implication**: Do NOT gain Full MAE by over-smoothing, shrinking predictions toward persistence, or dropping shock analogs (which explodes Volatile MAE and Full RMSE). Instead, design shock-aware / regime-matched retrieval (`Idx_OVX`, `GPRD`, Dubai/Oman spreads, drawdown/acceleration features, volatility-adaptive scaling, scale-aligned shock analogs) so **Full MAE, Full RMSE, and Volatile MAE/RMSE ALL improve simultaneously**.
- **Zero-Leakage Contract (Audited by Cross-Family Auditor)**:
  1. At origin `t` (`origin_idx`), ONLY rows `<= origin_idx` are observable.
  2. Candidate historical KB windows (`o - L + 1 .. o + H`) MUST end strictly before the query history window starts: `o + H < origin_idx - L + 1` (i.e. `o <= origin_idx - L - H`).
  3. Mutual Information / covariate ranking MUST use `train_end <= origin_idx - H` so `P(t+1..t+4)` is never seen.
  4. Missing-value imputation and scaling MUST be strictly causal (`ffill` + expanding/rolling stats up to `origin_idx`; NEVER `bfill` or full-series statistics).
  5. Future covariates in `future_df` MUST NOT contain realized values from `t+1..t+4` (only causal origin values, step indicators, or causal analog-derived features).

---

## Submission Format & Required Output

`harf_runtime.finish` produces both outputs below from the solution's predictions; solutions do not write them themselves.

1. The submission CSV (written by `finish`) has this exact header and 2,688 rows:
   ```
   origin_date,target,horizon,pred_price
   2023-01-02,Com_DubaiOil,1,78.42
   ...
   ```
   - `origin_date`: `YYYY-MM-DD` matching `fold_table.csv`
   - `target`: one of `Com_DubaiOil`, `Com_OmanOil`, `Com_BrentCrudeOil`, `Com_CrudeOil`
   - `horizon`: integer `1`, `2`, `3`, `4`
   - `pred_price`: finite positive float
2. `finish` prints `Final Validation Score: <full_mae>` as the **very last line** of stdout.

---

## High-Leverage HARF Research Directions (Within Pure Zero-Shot Chronos-2 + Retrieval)

### Empirical Diagnostic Findings (CRITICAL — Read Before Designing Changes)
- **Baseline Decomposition (`v367h5clean`)**:
  - **Calm (2,564 rows, 95.4%)**: HARF MAE = `3.4422` (vs Persistence `2.9729`), RMSE = `4.3352` — major headroom to reduce unnecessary prediction drift on calm weeks!
  - **Volatile (124 rows, 4.6%)**: Accounts for **67.42% of total squared error (RMSE)**. On `2026-03-02` (actual `+33.29`), baseline raw-price joint context captures `+22.30` (MAE `14.12` vs Pers `33.29`). On `2026-02-16/23` (`+30.45/+41.97`), baseline under-reacts (`+2.07/+3.00`). On `2026-03-16` (`-40.78` crash), baseline overshoots in the wrong direction (`+6.36`, MAE `47.14`).
- **PROVEN ANTI-PATTERNS (DO NOT REPEAT)**:
  - **DO NOT** replace raw dollar-price Chronos-2 targets (`OIL_TARGETS` in USD/bbl) with log-ratios, origin-normalized ratios, or per-window multiplicative/additive target rescaling — controlled ablations already proved those break `2026-03-02` shock capture (`+22.30 -> +15..17`), worsen `2026-03-16` (`+6.36 -> +12..22`), and fail Full RMSE & Volatile guardrails by `+0.5..+1.2`.
  - **DO NOT** rewrite the entire pipeline from scratch — preserve the verified raw-price multivariate group Chronos-2 backbone and apply **controlled, single-mechanism upgrades**.

### Recommended Safe & High-Leverage Research Axes
1. **Calm vs Volatile Regime-Matched Retrieval Re-Ranking**:
   - Within the MI-weighted cosine `shape` top-24 candidate pool, incorporate causal 8-week volatility/amplitude similarity so low-volatility (calm) queries retrieve calm analogs (cutting Calm MAE `3.44 -> <3.20`) while high-stress queries still retrieve true shock analogs.
2. **Shock-Onset vs Post-Peak Reversal Differentiation (`Idx_OVX` + Regional Spreads)**:
   - Use causal `Idx_OVX` changes, `GPRD`/`GPRD_ACT` surges, and Dubai–Brent / Oman–Dubai spread acceleration & drawdowns in retrieval ranking/weights to separate early surge onset (`02-16/23`, `03-02`) from post-peak exhaustion/crash (`03-16`).
3. **Causal Physical Oil-Balance `_lag1` & Crack-Spread Expansion (138 Variables)**:
   - Selectively expand `BASE_VARIABLES` one family at a time from `df.csv`'s 138 columns: Cushing & US crude inventory changes (`Com_Cushing_Inv_Chg_lag1`, `Com_USCrude_Inv_Chg_lag1`), refinery utilization (`Com_RefUtil_lag1`), CFTC managed-money net positioning (`Com_Brent_MM_Long_lag1` / `Short`, `Com_CFTC_SpecNet_lag1`), and refined product crack spreads (`Com_Petronet_Diesel_0_05pct`, `Com_Petronet_HSFO_380cst_3_5pct`, `Com_Petronet_Gasoline_95RON`).
4. **Causal Covariate Selection & Anti-Redundancy**:
   - Improve MI covariate selection (recent-blended MI, Spearman/rank correlation, mRMR redundancy penalty, family-reserved covariate quotas across crude/refined/macro/EIA/CFTC) and causal retrieval scaling (expanding vs rolling causal window, `asinh` outlier dampening on covariates only — keeping target prices raw USD/bbl).
5. **Causal Context Diversity & Dynamic K / Horizon Encodings**:
   - Non-overlapping / MMR analog diversity (avoiding adjacent overlapping calendar weeks), causal LOO / rolling-validation dynamic `K` (`K in {2,3,4,5}`), point-decay tuning, and richer known horizon step indicators (`future_step_profile` / `future_step_onehot`) in `future_df`.
