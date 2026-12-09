"""HARF task constants: one copy for the runtime, the validator, the prompts and the monitor (no dependencies)."""

OIL_TARGETS = ("Com_DubaiOil", "Com_OmanOil", "Com_BrentCrudeOil", "Com_CrudeOil")
TARGET_SHORT = {"Com_DubaiOil": "Dubai", "Com_OmanOil": "Oman", "Com_BrentCrudeOil": "Brent", "Com_CrudeOil": "WTI"}
HORIZON = 4
EXPECTED_ORIGINS = 168
EXPECTED_ROWS = EXPECTED_ORIGINS * len(OIL_TARGETS) * HORIZON  # 2,688
EVAL_START = "2023-01-01"
VOLATILE_ROWS = 124
CALM_ROWS = EXPECTED_ROWS - VOLATILE_ROWS  # 2,564

# Official v367h5clean baseline (the seed reproduces it); Full RMSE / Volatile MAE / Volatile RMSE are hard maxima.
BASELINE_FULL_MAE = 4.145931
BASELINE_FULL_RMSE = 7.418362
BASELINE_VOLATILE_MAE = 18.697266
BASELINE_VOLATILE_RMSE = 28.360823  # exact seed = 28.3608224982
BASELINE_CALM_MAE = 3.442228
BASELINE_CALM_RMSE = 4.335205
BASELINE_BY_HORIZON = {"h1": 2.5150, "h2": 3.8023, "h3": 4.8077, "h4": 5.4587}
BASELINE_BY_TARGET = {"Dubai": 4.5846, "Oman": 4.5884, "Brent": 3.7006, "WTI": 3.7101}
# The anchors come from the CPU fp32 run. Chronos-2 runs on CUDA fp32, whose rounding moves the same seed's metrics
# by ~1e-5 (baseline seed on 2x A5000: Volatile MAE 18.697273, Volatile RMSE 28.360832), so the guardrails allow
# that much; real regressions are orders of magnitude larger. Same size as the score-match tolerance.
GUARDRAIL_TOL = 1e-4
