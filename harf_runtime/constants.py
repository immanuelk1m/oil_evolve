"""HARF task constants: one copy for the runtime, the validator, the prompts and the monitor (no dependencies)."""

OIL_TARGETS = ("Com_DubaiOil", "Com_OmanOil", "Com_BrentCrudeOil", "Com_CrudeOil")
TARGET_SHORT = {"Com_DubaiOil": "Dubai", "Com_OmanOil": "Oman", "Com_BrentCrudeOil": "Brent", "Com_CrudeOil": "WTI"}
HORIZON = 4

# Chronos-2 checkpoint every run loads. The release cutoff splits the sealed evaluation into origins the checkpoint
# cannot have seen in pretraining (Chronos-2 paper: arXiv:2510.15821, October 2025) and the rest.
CHRONOS_MODEL_ID = "amazon/chronos-2"
CHRONOS_REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
CHRONOS_RELEASE_CUTOFF = "2025-11-01"

# The fair split. val52 = the 52 origins the search and the HPO may see (data cut at VAL_FIRST_EVAL); eval168 = the
# sealed evaluation origins, opened once by hpo/sealed_eval.py.
VAL_FIRST_EVAL = "2023-01-02"
VAL52_ORIGINS = 52
VAL52_ROWS = VAL52_ORIGINS * len(OIL_TARGETS) * HORIZON  # 832
VAL52_START = "2021-12-13"
VAL52_END = "2022-12-05"
VAL260_ORIGINS = 260
VAL260_ROWS = VAL260_ORIGINS * len(OIL_TARGETS) * HORIZON  # 4,160
VAL260_START = "2017-12-18"
VAL260_END = "2022-12-05"
PRE208_ORIGINS = 208
PRE208_ROWS = PRE208_ORIGINS * len(OIL_TARGETS) * HORIZON  # 3,328
PRE208_START = "2017-12-18"
PRE208_END = "2021-12-06"
BLOCK_ORIGINS = 52
PRE2023_BLOCKS = ("B1", "B2", "B3", "B4", "B5")  # B5 is val52
NESTED_FOLDS = (("F1", ("B1", "B2"), "B3"), ("F2", ("B1", "B2", "B3"), "B4"),
                ("F3", ("B1", "B2", "B3", "B4"), "B5"))
EVAL168_ORIGINS = 168
EVAL168_ROWS = EVAL168_ORIGINS * len(OIL_TARGETS) * HORIZON  # 2,688

# ---- eval168 legacy reference only: NEVER used in fair evolution prompts/guardrails. Everything from here to
# ---- GUARDRAIL_TOL describes the sealed evaluation period (kept for past runs, the TUI and the sealed evaluation).
EXPECTED_ORIGINS = 168
EXPECTED_ROWS = EXPECTED_ORIGINS * len(OIL_TARGETS) * HORIZON  # 2,688
EVAL_START = "2023-01-01"
VOLATILE_ROWS = 124
CALM_ROWS = EXPECTED_ROWS - VOLATILE_ROWS  # 2,564

# Official paper baseline. Full RMSE, Volatile MAE, and Volatile RMSE are hard maxima.
BASELINE_FULL_MAE = 4.145931
BASELINE_FULL_RMSE = 7.418362
BASELINE_VOLATILE_MAE = 18.697266
BASELINE_VOLATILE_RMSE = 28.360823  # exact seed = 28.3608224982
BASELINE_CALM_MAE = 3.442228
BASELINE_CALM_RMSE = 4.335205
BASELINE_BY_HORIZON = {"h1": 2.5150, "h2": 3.8023, "h3": 4.8077, "h4": 5.4587}
BASELINE_BY_TARGET = {"Dubai": 4.5846, "Oman": 4.5884, "Brent": 3.7006, "WTI": 3.7101}
# The same figures under the validator's metric names (baseline_metrics of an eval168 validation).
EVAL168_LEGACY_BASELINE = {
    "mae_all": BASELINE_FULL_MAE, "rmse_all": BASELINE_FULL_RMSE,
    "calm_mae": BASELINE_CALM_MAE, "calm_rmse": BASELINE_CALM_RMSE,
    "volatile_mae": BASELINE_VOLATILE_MAE, "volatile_rmse": BASELINE_VOLATILE_RMSE,
}
# ---- end of the eval168 reference
# The anchors come from the CPU fp32 run. Chronos-2 runs on CUDA fp32, whose rounding moves the same seed's metrics
# by ~1e-5 (baseline seed on 2x A5000: Volatile MAE 18.697273, Volatile RMSE 28.360832), so the guardrails allow
# that much; real regressions are orders of magnitude larger. Same size as the score-match tolerance.
GUARDRAIL_TOL = 1e-4

# The only df.csv columns (besides dt) a solution may use: the 14 base variables of the official baseline.
# harf_task/data14/df.csv holds exactly these (tools/make_data14.py).
ALLOWED_VARIABLES = (
    *OIL_TARGETS,
    "Idx_SnPVIX",
    "USEPUINDXD", "GPRD", "GPRD_ACT", "GPRD_THREAT", "N10D",
    "Com_Petronet_Gasoline_92RON", "Com_Petronet_HSFO_180cst_3_5pct", "Com_Petronet_Kerosene", "Com_Petronet_Naphtha",
)
