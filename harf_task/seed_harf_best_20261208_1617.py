#!/usr/bin/env python3
"""HARF (v367h5clean lineage — Pure Zero-Shot Chronos-2 + Causal Joint Retrieval).

- Model: amazon/chronos-2 (zero-shot, 0.5 quantile, multivariate_group, cross_learning=True)
- Retrieval: joint_four_target, shape-sorted pool with regime re-ranking (L=16, H=4),
  re-ranking penalties disabled on causal Idx_OVX surges
- Regime-adaptive context: fully calm origins use 1 analog + 32 query weeks,
  episode-separated origins 3 analogs + 32 query weeks, all others 3 analogs + 16
- Scale-aligned shock analogs: post-onset origins (shock onset in the last 4 weeks but
  not at the origin, and causal 8-week volatility / 2-week jump percentile >= 0.70) rank
  all causal candidates by a blend of cosine rank and raw log-return path distance rank
  (magnitude preserved). HARF_ONSET_MAG_BLEND=0 turns this off;
  HARF_POST_ONSET_AMP_GATE=0 drops the percentile condition
- Onset cooldown: an origin with a shock onset in the last 4 weeks (or at the origin)
  takes calm_gate = 0, so all calm re-ranking is off. HARF_COOLDOWN_HARD=amp limits this
  to p_amp >= 0.70 (or calm_gate == 1.0); "off" overrides only calm_gate == 1.0
- Volatility re-ranking: calm queries penalize analogs whose pre-origin 8-week crude
  volatility / log-price range exceeds the query's
- Volatility matching: calm queries blend the re-ranked score with two-sided 8-week
  volatility / range similarity (Dubai and Oman weighted 1.5x)
- Continuation-amplitude re-ranking: calm queries penalize analogs whose realized
  H-week move is surprising relative to the query's 8-week volatility (amplitude only,
  never direction); off after a shock onset. HARF_CONT_LAMBDA=0 reproduces the seed
- Episode separation: stressed-path origins with no recent shock onset pick analogs at
  least 20 weeks apart when the pool allows it. HARF_DIVERSITY_SEP=0 turns this off
- Features: 14 base variables + dubai_oman_surge_reversal coherence/reversal features
- Covariates: causal expanding MI top-24 (fully calm origins: redundancy-penalised mRMR
  top-24; the stress gate still uses the MI list) + future_step_terminal step indicators
  + Dubai crack spreads and Brent/WTI managed-money net positioning
  + (fully calm origins only) Cushing / US crude / distillate / gasoline inventory,
  refinery utilization, BCOM, LMEX, MOVE, OVX and the Dubai-Brent / Oman-Dubai /
  Brent-WTI log spreads (Chronos input only; held at the origin value over the horizon)
- Shock onset (crude complex and Idx_OVX both at 8-week highs): analog future-covariate
  deltas may be amplified up to 1.50x; otherwise they are capped at 1.00x
- Evaluation: 168 rolling origins (2023-01-02 .. 2026-03-16) x 4 crudes x H=4 = 2,688 rows
"""

from __future__ import annotations

import math
import os
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
EPS = 1e-8
START_DATE = "2011-01-01"
EVAL_ORIGIN_START = "2023-01-01"
HISTORY_LENGTH = 16
HORIZON = 4
FIXED_K = 3
CALM_K = 1  # analogs used when calm_gate == 1.0 (must differ from FIXED_K)
CALM_QUERY_HISTORY = 32  # query weeks in the context when calm_gate == 1.0
DIVERSE_QUERY_HISTORY = 32  # query weeks at episode-separated origins
ONSET_COOLDOWN = (
    HORIZON  # weeks after a shock onset during which no origin is fully calm
)
# Cooldown override of a partial calm_gate: "all" (default), "amp" (only fallback), "off"
COOLDOWN_HARD_MODE = os.environ.get("HARF_COOLDOWN_HARD", "all")
OFF_REF_MAE = 3.683233  # Full MAE that "off" must reproduce
CANDIDATE_POOL_SIZE = 32
VOL_REGIME_PENALTY = 0.12
LEVEL_REGIME_PENALTY = 0.04
OVERLAP_PENALTY = 0.05
# Minimum origin gap (weeks) between analogs at stressed, non-onset origins.
# Pre-registered values: 20 (default) and VOL_WINDOW = 8 (only fallback); 0 disables.
DIVERSITY_SEP = int(
    os.environ.get("HARF_DIVERSITY_SEP", str(HISTORY_LENGTH + HORIZON))
)
# Post-onset retrieval: weight of the path-distance rank. 0.5 (default); 0 disables.
ONSET_MAG_BLEND = float(os.environ.get("HARF_ONSET_MAG_BLEND", "0.5"))
# Post-onset tier also needs an extreme query amplitude. "0" is the only fallback.
POST_ONSET_AMP_GATE = os.environ.get("HARF_POST_ONSET_AMP_GATE", "1") != "0"
VOL_RATIO_TOLERANCE = 1.25  # candidate/query volatility or range ratio that is free
VOL_PCT_LOW = 0.50  # expanding percentile of query 8w volatility: penalty starts fading
VOL_PCT_HIGH = 0.80  # penalty fully off
# Volatility matching: constants fixed in advance, not tuned on the evaluation origins
VOL_MATCH_BLEND = 0.5  # 0.0 reproduces the seed selection exactly
VOL_MATCH_CUTOFF = 0.70  # gate is off at/above this percentile (only fallback: 0.60)
VOL_MATCH_WIDTH = 0.30  # gate is fully on at/below CUTOFF - WIDTH
VOL_MATCH_TARGET_WEIGHTS = (1.5, 1.5, 1.0, 1.0)  # same order as OIL_TARGETS
VOL_MATCH_AMP_WEIGHT = 0.5
# Continuation-amplitude penalty: pre-registered values 0.5 (default) and 1.0
CONT_PENALTY = float(os.environ.get("HARF_CONT_LAMBDA", "0.5"))
CONT_QUANTILE = 0.90  # surprise ratios up to this causal KB quantile are free
JUMP_WEEKS = 2
CRISIS_YEARS = (2014, 2015, 2020, 2022)  # diagnostics only
RETRIEVAL_STRESS_LOW = 0.65
RETRIEVAL_STRESS_HIGH = 0.78
OVX_COL = "Idx_OVX"
OVX_SURGE_LOW = 0.80  # expanding percentile of 4w OVX change: penalties start fading
OVX_SURGE_HIGH = 0.90  # penalties fully off
POINT_DECAY = 0.96
N_MI_BINS = 8
ROLLING_Z_WINDOW = 26
SLOPE_WINDOW = 4
VOL_WINDOW = 8
MAX_CHRONOS_COVARIATES = 24
# Calm-path mRMR selection: fixed in advance (only pre-registered fallback: BETA = 0.3)
MRMR_BETA = 0.5
MRMR_PREFILTER = 200
ANALOG_WEIGHT_TAU = 0.15
FUTURE_DELTA_SCALE = 0.70
FUTURE_DELTA_CLIP = 6.0
STRESS_GATE_LOW = 0.82
STRESS_GATE_HIGH = 0.94
AMP_RATIO_MIN = 0.25
AMP_RATIO_MAX = 1.00  # outside shock onset, never extrapolate analog deltas
ONSET_AMP_RATIO_MAX = 1.50  # at shock onset, analog deltas may be amplified
SNR_PRIOR_VAR = 0.25
CHRONOS_MODEL_ID = "amazon/chronos-2"
CHRONOS_QUANTILE = 0.5

# Hard non-regression limits from the task: (Full RMSE, Volatile MAE, Volatile RMSE)
GUARDRAILS = (7.418362, 18.697266, 28.360822)
SHOCK_ORIGINS = ["2026-02-16", "2026-02-23", "2026-03-02", "2026-03-16"]
# Previous run's all-row MAE at onset-tier origins (report-only reference)
SHOCK_REF_MAE = {
    "2026-02-16": 28.4073,
    "2026-02-23": 39.0181,
    "2026-03-02": 14.8929,
    "2026-03-16": 24.0591,
    "2026-02-09": 13.8643,
}

OIL_TARGETS = [
    "Com_DubaiOil",
    "Com_OmanOil",
    "Com_BrentCrudeOil",
    "Com_CrudeOil",
]

# Refined products whose spread to Dubai is fed to Chronos-2 (not used by retrieval)
CRACK_PRODUCTS = [
    "Com_Petronet_Diesel_0_05pct",
    "Com_Petronet_Gasoline_95RON",
    "Com_Petronet_HSFO_380cst_3_5pct",
]

# CFTC managed-money positioning fed to Chronos-2 (not used by retrieval)
MM_MARKETS = ["Brent", "WTI"]
MM_COLS = [f"Com_{m}_MM_{s}_lag1" for m in MM_MARKETS for s in ("Long", "Short")]

# Physical oil balance fed to Chronos-2 on fully calm origins only (not used by retrieval)
BALANCE_COLS = [
    "Com_Cushing_Inv_lag1",
    "Com_USCrude_Inv_ExSPR_lag1",
    "Com_RefUtil_lag1",
    "Com_Distillate_Inv_lag1",
    "Com_Gasoline_Inv_lag1",
]

# Cross-asset cycle / uncertainty, also calm-only
CROSS_ASSET_COLS = [
    "Com_BloombergCommodity_BCOM",
    "Com_LMEX",
    "Bonds_MOVE",
    OVX_COL,
]
CALM_ONLY_COLS = BALANCE_COLS + CROSS_ASSET_COLS

# Regional crude differentials (log numerator / denominator), also calm-only
REGIONAL_SPREADS = [
    ("Com_DubaiOil", "Com_BrentCrudeOil"),
    ("Com_OmanOil", "Com_DubaiOil"),
    ("Com_BrentCrudeOil", "Com_CrudeOil"),
]

BASE_VARIABLES = [
    "USEPUINDXD",
    "Idx_SnPVIX",
    "Com_DubaiOil",
    "Com_OmanOil",
    "Com_BrentCrudeOil",
    "Com_CrudeOil",
    "Com_Petronet_Kerosene",
    "Com_Petronet_HSFO_180cst_3_5pct",
    "Com_Petronet_Naphtha",
    "Com_Petronet_Gasoline_92RON",
    "GPRD_THREAT",
    "GPRD",
    "GPRD_ACT",
    "N10D",
]


@dataclass
class KBWindow:
    start_idx: int
    origin_idx: int
    end_idx: int
    mp_distance: float = float("inf")
    shape_score: float = float("-inf")
    final_rank: int = 0


def resolve_input_dir() -> Path:
    if Path("input/df.csv").exists():
        return Path("input")
    return Path(__file__).resolve().parent / "data"


# ---------------------------------------------------------------------------
# 1. Causal Data Loading & Feature Engineering
# ---------------------------------------------------------------------------
def causal_fill_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        s = pd.to_numeric(out[c], errors="coerce").ffill().fillna(0.0)
        out[c] = s.astype(float)
    return out


def safe_log_return(s: pd.Series) -> pd.Series:
    """Strictly row-wise causal return (never inspects future rows)."""
    s = pd.to_numeric(s, errors="coerce").astype(float)
    prev = s.shift(1)
    both_pos = (s > 0.0) & (prev > 0.0)
    log_ret = np.log(s.clip(lower=EPS) / prev.clip(lower=EPS))
    rel_diff = (s - prev) / (prev.abs() + EPS)
    return pd.Series(np.where(both_pos, log_ret, rel_diff), index=s.index, dtype=float)


def rolling_robust_z(s: pd.Series, window: int) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").astype(float)
    min_p = max(3, window // 3)
    med = s.rolling(window, min_periods=min_p).median()
    mad = (s - med).abs().rolling(window, min_periods=min_p).median()
    return (s - med) / (1.4826 * mad + EPS)


def rolling_drawdown(log_price: pd.Series, window: int) -> pd.Series:
    peak = log_price.rolling(window, min_periods=max(3, window // 2)).max()
    return log_price - peak


def build_features(
    df: pd.DataFrame, variables: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    feature_data: dict[str, pd.Series] = {"dt": df["dt"]}

    def add_block(v: str, x: pd.Series, log_return: bool = True) -> None:
        ret = (
            safe_log_return(x)
            if log_return
            else pd.to_numeric(x, errors="coerce").astype(float).diff()
        )
        feature_data[f"ret__{v}"] = ret
        feature_data[f"z__{v}"] = rolling_robust_z(x, ROLLING_Z_WINDOW)
        feature_data[f"slope__{v}"] = (x - x.shift(SLOPE_WINDOW)) / float(SLOPE_WINDOW)
        feature_data[f"vol__{v}"] = ret.rolling(
            VOL_WINDOW, min_periods=max(3, VOL_WINDOW // 2)
        ).std()

    for v in variables:
        add_block(
            v, pd.to_numeric(df[v], errors="coerce").astype(float), log_return=True
        )

    # Cross-target coherence, spreads, reversal & Dubai/Oman surge reversal features (strictly causal)
    oil_logs = pd.DataFrame(
        {
            t: np.log(
                pd.to_numeric(df[t], errors="coerce").astype(float).clip(lower=EPS)
            )
            for t in OIL_TARGETS
        }
    )
    complex_log = oil_logs.mean(axis=1)
    complex_ret = complex_log.diff().fillna(0.0)
    add_block("OilComplex_LogMean", np.exp(complex_log), log_return=True)
    add_block("OilComplex_ReturnLevel", complex_ret, log_return=False)

    for t in OIL_TARGETS:
        add_block(f"OilRelLog__{t}", oil_logs[t] - complex_log, log_return=False)
        add_block(
            f"OilRelRet__{t}",
            oil_logs[t].diff().fillna(0.0) - complex_ret,
            log_return=False,
        )

    for i, left in enumerate(OIL_TARGETS):
        for right in OIL_TARGETS[i + 1 :]:
            add_block(
                f"OilSpreadLog__{left}__{right}",
                oil_logs[left] - oil_logs[right],
                log_return=False,
            )

    reversal_sources = {
        **{t: oil_logs[t] for t in OIL_TARGETS},
        "OilComplex": complex_log,
    }
    for name, lp in reversal_sources.items():
        r4 = lp - lp.shift(4)
        r8 = lp - lp.shift(8)
        feature_data[f"ret4__Reversal__{name}"] = r4
        feature_data[f"ret8__Reversal__{name}"] = r8
        feature_data[f"accel4_8__Reversal__{name}"] = r4 - r8
        feature_data[f"drawdown8__Reversal__{name}"] = rolling_drawdown(lp, 8)
        feature_data[f"drawdown16__Reversal__{name}"] = rolling_drawdown(lp, 16)

    ref_logs = {
        "Brent": oil_logs["Com_BrentCrudeOil"],
        "Crude": oil_logs["Com_CrudeOil"],
        "OilComplex": complex_log,
    }
    for t in ("Com_DubaiOil", "Com_OmanOil"):
        for ref_name, ref_log in ref_logs.items():
            rel = oil_logs[t] - ref_log
            rr4 = rel - rel.shift(4)
            rr8 = rel - rel.shift(8)
            feature_data[f"relret4__DubaiOmanSurge__{t}__{ref_name}"] = rr4
            feature_data[f"relret8__DubaiOmanSurge__{t}__{ref_name}"] = rr8
            feature_data[f"relaccel4_8__DubaiOmanSurge__{t}__{ref_name}"] = rr4 - rr8
            feature_data[f"reldrawdown8__DubaiOmanSurge__{t}__{ref_name}"] = (
                rolling_drawdown(rel, 8)
            )
            feature_data[f"reldrawdown16__DubaiOmanSurge__{t}__{ref_name}"] = (
                rolling_drawdown(rel, 16)
            )

    feat = pd.DataFrame(feature_data)
    feature_cols = [c for c in feat.columns if c != "dt"]
    feat[feature_cols] = (
        feat[feature_cols]
        .replace([np.inf, -np.inf], np.nan)
        .ffill()
        .fillna(0.0)
        .astype(float)
    )
    return feat, feature_cols


def build_crack_covariates(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Chronos-only covariates (row t uses rows <= t only), each with its 4-week change:
    log product/Dubai spread, managed-money net positioning ratio, and calm-only log
    levels (physical balance + cross-asset) and regional crude spreads (all columns
    prefixed "calm" must stay last)."""
    dubai = df["Com_DubaiOil"].where(df["Com_DubaiOil"] > 0.0)
    data: dict[str, pd.Series] = {}
    for p in CRACK_PRODUCTS:
        # Non-positive prices (including leading fills of 0) are treated as missing
        crack = np.log(df[p].where(df[p] > 0.0) / dubai).ffill()
        data[f"crack__{p}"] = crack
        data[f"crackchg4__{p}"] = crack - crack.shift(SLOPE_WINDOW)
    for m in MM_MARKETS:
        long, short = df[f"Com_{m}_MM_Long_lag1"], df[f"Com_{m}_MM_Short_lag1"]
        total = long + short
        # (L - S) / (L + S) is bounded in [-1, 1] and independent of open-interest growth
        net = ((long - short) / total.where(total > 0.0)).ffill()
        data[f"mmnet__{m}"] = net
        data[f"mmnetchg4__{m}"] = net - net.shift(SLOPE_WINDOW)
    for c in CALM_ONLY_COLS:
        level = np.log(df[c].where(df[c] > 0.0)).ffill()
        data[f"calm__{c}"] = level
        data[f"calmchg4__{c}"] = level - level.shift(SLOPE_WINDOW)
    for num, den in REGIONAL_SPREADS:
        spread = np.log(
            df[num].where(df[num] > 0.0) / df[den].where(df[den] > 0.0)
        ).ffill()
        data[f"calmspread__{num}__{den}"] = spread
        data[f"calmspreadchg4__{num}__{den}"] = spread - spread.shift(SLOPE_WINDOW)
    out = pd.DataFrame(data).fillna(0.0)
    return out.to_numpy(dtype=float), list(out.columns)


def crude_window_stats(df: pd.DataFrame) -> np.ndarray:
    """(2, T): crude-complex mean return std and log-price range over rows [i-7..i]."""
    logp = np.log(df[OIL_TARGETS].clip(lower=EPS))
    vol = logp.diff().rolling(VOL_WINDOW - 1).std().mean(axis=1, skipna=False)
    window = logp.rolling(VOL_WINDOW)
    amp = (window.max() - window.min()).mean(axis=1, skipna=False)
    return np.stack([vol.to_numpy(dtype=float), amp.to_numpy(dtype=float)])


def vol_match_state(df: pd.DataFrame) -> np.ndarray:
    """(3, T), row i uses rows <= i only: target-weighted log std of the last 8 log returns,
    target-weighted log of (8-week price range / last price), and the largest 2-week
    |log return| across the crudes."""
    price = df[OIL_TARGETS].clip(lower=EPS)
    logp = np.log(price)
    sigma = logp.diff().rolling(VOL_WINDOW).std()
    window = price.rolling(VOL_WINDOW)
    amp = (window.max() - window.min()) / price
    w = np.asarray(VOL_MATCH_TARGET_WEIGHTS) / sum(VOL_MATCH_TARGET_WEIGHTS)
    log_sigma = (np.log(sigma + EPS) * w).sum(axis=1, skipna=False)
    log_amp = (np.log(amp + EPS) * w).sum(axis=1, skipna=False)
    jump = (logp - logp.shift(JUMP_WEEKS)).abs().max(axis=1)
    return np.stack([s.to_numpy(dtype=float) for s in (log_sigma, log_amp, jump)])


def continuation_excess(
    df: pd.DataFrame,
    origin_idx: int,
    kb_origins: np.ndarray,
    pool_origins: np.ndarray,
) -> np.ndarray:
    """How surprising each pool analog's realized H-week move is for this query.

    Ratio = |log P(o+H) - log P(o)| / (query 8-week return std * sqrt(H)), target-weighted.
    Returns the excess over the CONT_QUANTILE of that ratio across the causal KB.
    kb_origins must be sorted and contain pool_origins. Amplitude only, no direction."""
    assert kb_origins.max() + HORIZON <= origin_idx, "continuation leakage"
    price = df[OIL_TARGETS].iloc[: origin_idx + 1].clip(lower=EPS)
    logp = np.log(price.to_numpy(dtype=float))
    sigma = np.diff(logp[-(VOL_WINDOW + 1) :], axis=0).std(axis=0, ddof=1)
    amp = np.abs(logp[kb_origins + HORIZON] - logp[kb_origins])
    w = np.asarray(VOL_MATCH_TARGET_WEIGHTS) / sum(VOL_MATCH_TARGET_WEIGHTS)
    ratio = (amp / (sigma * math.sqrt(HORIZON) + EPS)) @ w
    excess = np.maximum(0.0, ratio - np.quantile(ratio, CONT_QUANTILE))
    return excess[np.searchsorted(kb_origins, pool_origins)]


def path_signature(df: pd.DataFrame, idxs: np.ndarray) -> np.ndarray:
    """(N, 8*4 + 2): target-weighted log-price path over the 8 weeks before each index,
    relative to that index, plus the 4-week change of log Dubai/Brent and Oman/Brent.
    Raw log units (no per-window scaling), so amplitude is kept. Rows <= max(idxs) only."""
    idxs = np.asarray(idxs)
    assert idxs.min() >= VOL_WINDOW, "path window starts before the data"
    price = df[OIL_TARGETS].iloc[: idxs.max() + 1].clip(lower=EPS)
    logp = np.log(price.to_numpy(dtype=float))
    lagged = idxs[:, None] - np.arange(1, VOL_WINDOW + 1)
    paths = (logp[lagged] - logp[idxs][:, None, :]) * np.sqrt(VOL_MATCH_TARGET_WEIGHTS)
    spread = logp[:, :2] - logp[:, [2]]  # OIL_TARGETS order: Dubai, Oman, Brent
    spread_chg = spread[idxs] - spread[idxs - SLOPE_WINDOW]
    return np.concatenate([paths.reshape(len(idxs), -1), spread_chg], axis=1)


def var_from_feature(col: str) -> str:
    return col.split("__", 1)[1] if "__" in col else col


def is_target_feature(col: str, target: str) -> bool:
    return var_from_feature(col) == target


def allowed_future_feature(col: str) -> bool:
    return var_from_feature(col) not in OIL_TARGETS


# ---------------------------------------------------------------------------
# 2. Causal MI Weighting, Scaling & Joint Four-Target Shape Retrieval
# ---------------------------------------------------------------------------
def quantile_bins(x: np.ndarray, n_bins: int) -> np.ndarray:
    edges = np.unique(np.nanquantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))
    if edges.size == 0:
        return np.zeros(len(x), dtype=int)
    return np.digitize(x, edges, right=False).astype(int)


def discrete_mi(x: np.ndarray, y: np.ndarray, n_bins: int = N_MI_BINS) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < max(20, n_bins * 3):
        return 0.0
    xb = quantile_bins(x, n_bins)
    yb = quantile_bins(y, n_bins)
    n = float(len(xb))
    max_x = int(xb.max()) + 1
    max_y = int(yb.max()) + 1
    joint = (
        np.bincount(xb * max_y + yb, minlength=max_x * max_y)
        .reshape(max_x, max_y)
        .astype(float)
        / n
    )
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    mi = float(np.sum(joint[nz] * np.log(joint[nz] / (px * py + EPS)[nz] + EPS)))
    return max(mi, 0.0)


def compute_mi_weights(
    df: pd.DataFrame,
    feat_vals: np.ndarray,
    feature_cols: list[str],
    target: str,
    origin_idx: int,
) -> dict[str, float]:
    max_i = origin_idx - HORIZON
    if max_i <= 30:
        return {c: 1.0 if is_target_feature(c, target) else 0.1 for c in feature_cols}

    prices = df[target].to_numpy(dtype=float)
    y = np.log(
        np.clip(prices[HORIZON : max_i + HORIZON + 1], EPS, None)
        / np.clip(prices[: max_i + 1], EPS, None)
    )
    weights: dict[str, float] = {}
    for j, c in enumerate(feature_cols):
        if is_target_feature(c, target):
            weights[c] = 1.0
        else:
            weights[c] = discrete_mi(feat_vals[: max_i + 1, j], y)

    max_score = max(
        (v for c, v in weights.items() if not is_target_feature(c, target)), default=0.0
    )
    for c in feature_cols:
        if not is_target_feature(c, target):
            weights[c] = (
                0.1 if max_score <= EPS else float(weights[c] / (max_score + EPS))
            )
    return weights


def make_causal_scaler(
    feat_vals: np.ndarray, origin_idx: int
) -> tuple[np.ndarray, np.ndarray]:
    hist = feat_vals[: origin_idx + 1]
    med = np.nanmedian(hist, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    q75 = np.nanpercentile(hist, 75, axis=0)
    q25 = np.nanpercentile(hist, 25, axis=0)
    iqr = q75 - q25
    std = np.nanstd(hist, axis=0, ddof=1)
    scale = np.where(
        (np.isfinite(iqr)) & (iqr > 0.0),
        iqr,
        np.where((np.isfinite(std)) & (std > 0.0), std, 1.0),
    )
    return med, scale


def make_point_weights(feature_cols: list[str]) -> np.ndarray:
    total_len = HISTORY_LENGTH + HORIZON
    w = np.zeros((total_len, len(feature_cols)), dtype=float)
    for t in range(HISTORY_LENGTH):
        w[t, :] = POINT_DECAY ** (HISTORY_LENGTH - 1 - t)
    allowed_mask = np.array(
        [1.0 if allowed_future_feature(c) else 0.0 for c in feature_cols], dtype=float
    )
    w[HISTORY_LENGTH:, :] = allowed_mask[None, :]
    return w


def compute_causal_stress_score(
    feat_vals: np.ndarray,
    col_to_idx: dict[str, int],
    origin_idx: int,
    med: np.ndarray,
    scale: np.ndarray,
    cov_idxs: list[int],
) -> float:
    """Oil-stress score in [0, 1]: expanding percentile ranks at origin_idx (history <= origin_idx only)."""
    if origin_idx < 10:
        return 0.0

    def pct_rank(x: np.ndarray) -> float:
        return float(np.mean(x <= x[-1]))

    hist = feat_vals[: origin_idx + 1]
    hist_z = np.clip(
        (hist[:, cov_idxs] - med[cov_idxs]) / (scale[cov_idxs] + EPS),
        -FUTURE_DELTA_CLIP,
        FUTURE_DELTA_CLIP,
    )
    p_cov = pct_rank(np.sqrt(np.mean(hist_z**2, axis=1)))
    vol_j = col_to_idx.get("vol__OilComplex_LogMean")
    r4_j = col_to_idx.get("ret4__Reversal__OilComplex")
    p_vol = p_cov if vol_j is None else pct_rank(hist[:, vol_j])
    p_r4 = p_cov if r4_j is None else pct_rank(np.abs(hist[:, r4_j]))
    return 0.40 * p_vol + 0.30 * p_r4 + 0.30 * p_cov


def fade_out(p: float, low: float, high: float) -> float:
    """1.0 at or below `low`, 0.0 at or above `high`, linear in between."""
    return 1.0 - float(np.clip((p - low) / (high - low), 0.0, 1.0))


def ovx_surge_rank(ovx: np.ndarray) -> float:
    """Percentile of the latest 4-week OVX change within its own history (pass data <= origin only)."""
    chg = ovx[SLOPE_WINDOW:] - ovx[:-SLOPE_WINDOW]
    return float(np.mean(chg <= chg[-1]))


def is_shock_onset(
    df: pd.DataFrame,
    feat_vals: np.ndarray,
    col_to_idx: dict[str, int],
    origin_idx: int,
) -> bool:
    """Crude complex and OVX both at their 8-week highs (rows <= origin_idx only)."""
    ovx = df[OVX_COL].to_numpy(dtype=float)[
        origin_idx - VOL_WINDOW + 1 : origin_idx + 1
    ]
    drawdown = feat_vals[origin_idx, col_to_idx["drawdown8__Reversal__OilComplex"]]
    return bool(ovx[-1] >= ovx.max() and drawdown >= 0.0)


def recent_shock_onset(
    df: pd.DataFrame,
    feat_vals: np.ndarray,
    col_to_idx: dict[str, int],
    origin_idx: int,
) -> bool:
    """Shock onset at the origin or in the ONSET_COOLDOWN weeks before it."""
    return any(
        is_shock_onset(df, feat_vals, col_to_idx, i)
        for i in range(origin_idx - ONSET_COOLDOWN, origin_idx + 1)
    )


def retrieve_joint_contexts(
    df: pd.DataFrame,
    feat_vals: np.ndarray,
    feature_cols: list[str],
    point_w: np.ndarray,
    origin_idx: int,
) -> tuple[
    list[KBWindow],
    dict[str, dict[str, float]],
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    med, scale = make_causal_scaler(feat_vals, origin_idx)
    scaled_all = (feat_vals[: origin_idx + 1] - med[None, :]) / (scale[None, :] + EPS)

    # Build per-target unified weights and query matrices
    allowed_mask = np.array(
        [allowed_future_feature(c) for c in feature_cols], dtype=bool
    )
    hist_start = origin_idx - HISTORY_LENGTH + 1
    q_base = np.zeros((HISTORY_LENGTH + HORIZON, len(feature_cols)), dtype=float)
    q_base[:HISTORY_LENGTH, :] = scaled_all[hist_start : origin_idx + 1]
    q_base[HISTORY_LENGTH:, allowed_mask] = scaled_all[origin_idx, allowed_mask]

    mi_by_target: dict[str, dict[str, float]] = {}
    sqrt_w_list: list[np.ndarray] = []
    q_weighted_list: list[np.ndarray] = []
    q_norms: list[float] = []

    for target in OIL_TARGETS:
        mi_w = compute_mi_weights(df, feat_vals, feature_cols, target, origin_idx)
        mi_by_target[target] = mi_w
        vec_w = np.array([mi_w[c] for c in feature_cols], dtype=float)
        unified_w = np.maximum(point_w * vec_w[None, :], 0.0)
        sw = np.sqrt(unified_w)
        qw = (q_base * sw).ravel()
        sqrt_w_list.append(sw)
        q_weighted_list.append(qw)
        q_norms.append(float(np.linalg.norm(qw)))

    # Strictly causal non-overlapping candidate windows: o + H < origin_idx - L + 1
    min_cand = HISTORY_LENGTH - 1
    max_cand = hist_start - HORIZON - 1
    if max_cand < min_cand:
        raise RuntimeError(f"No causal KB windows for origin_idx={origin_idx}")

    cand_origins = list(range(min_cand, max_cand + 1))
    win_len = HISTORY_LENGTH + HORIZON

    # Vectorized candidate tensor: (M, L+H, F)
    cand_tensor = np.stack(
        [scaled_all[oi - HISTORY_LENGTH + 1 : oi + HORIZON + 1] for oi in cand_origins],
        axis=0,
    )
    m = len(cand_origins)
    mean_dist = np.zeros(m, dtype=float)
    mean_shape = np.zeros(m, dtype=float)

    for sw, qw, qn in zip(sqrt_w_list, q_weighted_list, q_norms):
        cw = (cand_tensor * sw[None, :, :]).reshape(m, -1)
        diff = cw - qw[None, :]
        dists = np.sqrt(np.sum(diff * diff, axis=1) + EPS)
        c_norms = np.linalg.norm(cw, axis=1)
        sims = (cw @ qw) / (qn * c_norms + EPS)
        mean_dist += dists
        mean_shape += sims

    mean_dist /= len(OIL_TARGETS)
    mean_shape /= len(OIL_TARGETS)

    # Re-rank the cosine shape pool by regime match and episode diversity (data <= origin_idx only).
    # All penalties fade to zero under stress, so scarce shock analogs are not evicted.
    col_to_idx = {c: j for j, c in enumerate(feature_cols)}
    onset = recent_shock_onset(df, feat_vals, col_to_idx, origin_idx)
    cov_idxs = [
        col_to_idx[c] for c in choose_group_covariates(feature_cols, mi_by_target)
    ]
    p_stress = compute_causal_stress_score(
        feat_vals, col_to_idx, origin_idx, med, scale, cov_idxs
    )
    # An implied-volatility surge can lead realised stress, so it also switches the penalties off
    p_ovx = ovx_surge_rank(df[OVX_COL].to_numpy(dtype=float)[: origin_idx + 1])
    calm_gate = fade_out(
        p_stress, RETRIEVAL_STRESS_LOW, RETRIEVAL_STRESS_HIGH
    ) * fade_out(p_ovx, OVX_SURGE_LOW, OVX_SURGE_HIGH)
    # Causal query amplitude (rows <= origin_idx), used by the cooldown override and by
    # volatility matching below
    state = vol_match_state(df.iloc[: origin_idx + 1])
    p_sigma = float(np.mean(state[0, VOL_WINDOW:] <= state[0, origin_idx]))
    p_jump = float(np.mean(state[2, JUMP_WEEKS:] <= state[2, origin_idx]))
    p_amp = max(p_sigma, p_jump)
    # A quiet week right after a shock onset is not calm: take the stressed path
    calm_gate_pre = calm_gate
    if onset and (
        calm_gate == 1.0
        or COOLDOWN_HARD_MODE == "all"
        or (COOLDOWN_HARD_MODE == "amp" and p_amp >= VOL_MATCH_CUTOFF)
    ):
        calm_gate = 0.0
    assert COOLDOWN_HARD_MODE != "all" or not onset or calm_gate == 0.0
    # calm_gate == 1.0 means K=1, so calm origins are never diverse
    diverse = calm_gate < 1.0 and not onset and DIVERSITY_SEP > 0
    price_vals = (
        df[OIL_TARGETS].iloc[: origin_idx + 1].mean(axis=1).to_numpy(dtype=float)
    )

    # Calm and diverse origins show a longer query history, so analogs must end before it
    query_len = (
        CALM_QUERY_HISTORY
        if calm_gate == 1.0
        else (DIVERSE_QUERY_HISTORY if diverse else HISTORY_LENGTH)
    )
    n_causal = origin_idx - query_len - HORIZON - min_cand + 1
    if n_causal < 1:
        raise RuntimeError(f"No causal KB windows for origin_idx={origin_idx}")
    cosine_order = np.argsort(-mean_shape[:n_causal], kind="mergesort")
    pool_idxs = cosine_order[:CANDIDATE_POOL_SIZE]
    shape_base = mean_shape
    # While the onset is at the origin, cosine finds the surge-start analogs. After it, an
    # extreme path carries the surge-then-turn shape, so only then is amplitude matched
    onset_now = is_shock_onset(df, feat_vals, col_to_idx, origin_idx)
    post_onset = (
        onset
        and not onset_now
        and (p_amp >= VOL_MATCH_CUTOFF or not POST_ONSET_AMP_GATE)
    )
    # The pool is rebuilt from every causal candidate with the path distance blended in
    onset_mag = post_onset and ONSET_MAG_BLEND > 0.0
    if onset_mag:
        sig = path_signature(df, np.append(cand_origins[:n_causal], origin_idx))
        path_dist = np.linalg.norm(sig[:-1] - sig[-1], axis=1)
        cos_rank = pd.Series(mean_shape[:n_causal]).rank(pct=True).to_numpy()
        mag_rank = pd.Series(-path_dist).rank(pct=True).to_numpy()
        shape_base = (1.0 - ONSET_MAG_BLEND) * cos_rank + ONSET_MAG_BLEND * mag_rank
        pool_idxs = np.argsort(-shape_base, kind="mergesort")[:CANDIDATE_POOL_SIZE]
    pool_origins = np.asarray(cand_origins)[pool_idxs]

    # Asymmetric 8-week volatility/range penalty: only analogs wilder than the query pay
    stats = crude_window_stats(df.iloc[: origin_idx + 1])
    p_vol8 = float(np.mean(stats[0, VOL_WINDOW - 1 :] <= stats[0, origin_idx]))
    vol_gate = calm_gate * fade_out(p_vol8, VOL_PCT_LOW, VOL_PCT_HIGH)
    log_ratio = np.log((stats[:, pool_origins] + EPS) / (stats[:, [origin_idx]] + EPS))
    vol_excess = np.clip(log_ratio - math.log(VOL_RATIO_TOLERANCE), 0.0, 2.0).mean(
        axis=0
    )

    level_gap = np.minimum(
        np.abs(
            np.log((price_vals[pool_origins] + EPS) / (price_vals[origin_idx] + EPS))
        ),
        1.5,
    )
    base_score = (
        shape_base[pool_idxs]
        - vol_gate * VOL_REGIME_PENALTY * vol_excess
        - calm_gate * LEVEL_REGIME_PENALTY * level_gap
    )

    # Two-sided volatility matching for calm queries (data <= origin_idx only).
    # lam is zero whenever calm_gate is zero, so the stressed path is untouched.
    lam = calm_gate * fade_out(
        p_amp, VOL_MATCH_CUTOFF - VOL_MATCH_WIDTH, VOL_MATCH_CUTOFF
    )
    score = base_score
    blend = VOL_MATCH_BLEND * lam
    if blend > 0.0:
        gap = np.abs(state[:2, pool_origins] - state[:2, [origin_idx]])
        vol_sim = -(gap[0] + VOL_MATCH_AMP_WEIGHT * gap[1])
        # ponytail: OVERLAP_PENALTY now acts on a [0, 1] rank scale; rescale if diversity matters
        score = (1.0 - blend) * pd.Series(base_score).rank(pct=True).to_numpy()
        score += blend * pd.Series(vol_sim).rank(pct=True).to_numpy()

    # Continuation-amplitude penalty: full weight on fully calm origins, vol_gate on mixed
    # ones (already zero at calm_gate == 0), and zero after a recent shock onset
    cont_w = 1.0 if calm_gate == 1.0 else vol_gate
    if cont_w > 0.0 and onset:
        cont_w = 0.0
    excess = continuation_excess(
        df, origin_idx, np.asarray(cand_origins[:n_causal]), pool_origins
    )
    # ponytail: one lambda on both cosine and rank score scales; split if strength matters
    final_score = score - CONT_PENALTY * cont_w * excess

    # Greedy soft-MMR: overlapping windows are penalized. With sep > 0 they are also
    # excluded while the pool still has a candidate at least sep weeks from every pick.
    # Fully calm origins keep only the best re-ranked analog.
    k = CALM_K if calm_gate == 1.0 else FIXED_K

    def greedy(values: np.ndarray, sep: int) -> list[int]:
        picks: list[int] = []
        max_overlap = np.zeros(len(pool_idxs))
        min_gap = np.full(len(pool_idxs), np.inf)
        available = np.ones(len(pool_idxs), dtype=bool)
        for _ in range(min(k, len(pool_idxs))):
            mask = available & (min_gap >= sep)
            if not mask.any():  # the pool cannot supply another separated analog
                mask = available
            best = int(
                np.argmax(
                    np.where(
                        mask,
                        values - calm_gate * OVERLAP_PENALTY * max_overlap,
                        -np.inf,
                    )
                )
            )
            available[best] = False
            min_gap = np.minimum(min_gap, np.abs(pool_origins - pool_origins[best]))
            max_overlap = np.maximum(
                max_overlap,
                np.maximum(
                    0.0,
                    1.0 - np.abs(pool_origins - pool_origins[best]) / float(win_len),
                ),
            )
            picks.append(best)
        return picks

    sep = DIVERSITY_SEP if diverse else 0
    picks = greedy(final_score, sep)
    parent_picks = greedy(score, sep)  # selection without the continuation penalty
    assert cont_w > 0.0 or picks == parent_picks, "continuation gate leak"
    nodiv = greedy(final_score, 0)  # selection without episode separation
    assert diverse or picks == nodiv, "diversity gate leak"
    selected: list[KBWindow] = []
    for rank, best in enumerate(picks, start=1):
        idx = int(pool_idxs[best])
        oi = int(pool_origins[best])
        selected.append(
            KBWindow(
                start_idx=oi - HISTORY_LENGTH + 1,
                origin_idx=oi,
                end_idx=oi + HORIZON,
                mp_distance=float(mean_dist[idx]),
                shape_score=float(mean_shape[idx]),
                final_rank=rank,
            )
        )
    # At onset origins with calm_gate == 0 the selection must be exactly the pure cosine
    # top-K, in mergesort order
    assert (
        calm_gate > 0.0
        or not onset
        or [w.origin_idx for w in selected] == pool_origins[: len(selected)].tolist()
    )

    # Mechanism diagnostics (no extra Chronos calls)
    seed_picks = greedy(base_score, sep)
    diag = {
        "lam": lam,
        "changed": float(parent_picks != seed_picks),
        "cont_w": cont_w,
        "cont_changed": float(picks != parent_picks),
        "surprise_before": float((excess[parent_picks] > 0.0).sum()),
        "surprise_after": float((excess[picks] > 0.0).sum()),
    }
    for name, chosen in (("new", parent_picks), ("seed", seed_picks)):
        origins = pool_origins[chosen]
        diag[f"gap_{name}"] = float(
            np.median(np.abs(state[0, origins] - state[0, origin_idx]))
        )
        diag[f"crisis_{name}"] = float(
            df["dt"].iloc[origins].dt.year.isin(CRISIS_YEARS).sum()
        )
    diag["diverse"] = float(diverse)
    diag["div_changed"] = float(picks != nodiv)
    for name, chosen in (("before", nodiv), ("after", picks)):
        origins = np.sort(pool_origins[chosen])
        diag[f"span_{name}"] = float(origins[-1] - origins[0])
        diag[f"overlap_{name}"] = float((np.diff(origins) < win_len).any())
    cos_origins = [cand_origins[i] for i in cosine_order[: len(selected)]]
    sel_origins = [w.origin_idx for w in selected]
    diag["query_len"] = query_len
    diag["calm_gate"] = calm_gate
    diag["calm_gate_pre"] = calm_gate_pre
    diag["cooldown_override"] = float(
        onset and calm_gate_pre > 0.0 and calm_gate == 0.0
    )
    diag["onset_mag"] = float(onset_mag)
    diag["onset_now"] = float(onset_now)
    diag["post_onset"] = float(post_onset)
    diag["p_amp"] = p_amp
    diag["onset_changed"] = float(onset_mag and sel_origins != cos_origins)
    for name, origins in (("cos_dates", cos_origins), ("sel_dates", sel_origins)):
        diag[name] = " ".join(str(df["dt"].iloc[i].date()) for i in origins)
    return selected, mi_by_target, med, scale, diag


# ---------------------------------------------------------------------------
# 3. Chronos-2 Zero-Shot Multivariate Group Inference
# ---------------------------------------------------------------------------
def choose_group_covariates(
    feature_cols: list[str],
    mi_by_target: dict[str, dict[str, float]],
) -> list[str]:
    covs = [c for c in feature_cols if allowed_future_feature(c)]
    group_mi = {
        c: float(np.mean([mi_by_target[t].get(c, 0.0) for t in OIL_TARGETS]))
        for c in covs
    }
    return sorted(covs, key=lambda c: group_mi[c], reverse=True)[
        :MAX_CHRONOS_COVARIATES
    ]


def choose_group_covariates_mrmr(
    feat_vals: np.ndarray,
    feature_cols: list[str],
    mi_by_target: dict[str, dict[str, float]],
    origin_idx: int,
) -> list[str]:
    """Greedy max-relevance (group MI), min-redundancy (|Spearman|) covariate selection."""
    covs = [c for c in feature_cols if allowed_future_feature(c)]
    rel = np.array(
        [
            float(np.mean([mi_by_target[t].get(c, 0.0) for t in OIL_TARGETS]))
            for c in covs
        ]
    )
    # Stable order, so the first pick is the plain top-1 MI covariate
    top = np.argsort(-rel, kind="mergesort")[:MRMR_PREFILTER]
    pool = [covs[i] for i in top]
    rel = rel[top]
    col_to_idx = {c: j for j, c in enumerate(feature_cols)}
    # Same causal cutoff as the MI weights
    hist = feat_vals[: origin_idx - HORIZON + 1, [col_to_idx[c] for c in pool]]
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.abs(np.corrcoef(pd.DataFrame(hist).rank().to_numpy(), rowvar=False))
    rho = np.nan_to_num(rho, nan=1.0)  # constant columns are never favoured

    picks = [0]
    max_rho = rho[0].copy()
    while len(picks) < MAX_CHRONOS_COVARIATES:
        score = rel - MRMR_BETA * max_rho
        score[picks] = -np.inf
        best = int(np.argmax(score))  # ties keep the pool order
        picks.append(best)
        max_rho = np.maximum(max_rho, rho[best])
    return [pool[i] for i in picks]


def cov_family(col: str) -> str:
    """Covariate family (diagnostics only)."""
    v = var_from_feature(col)
    if v.startswith("Com_Petronet"):
        return "Petronet"
    if v.startswith(("OilSpread", "OilRel")):
        return "OilSpread/OilRel"
    for family in ("OilComplex", "Reversal", "DubaiOmanSurge"):
        if v.startswith(family):
            return family
    return "macro"


def step_signal_values(h: int) -> dict[str, float]:
    return {
        "future_step_frac": float(h) / float(HORIZON),
        "terminal_step": 1.0 if int(h) == HORIZON else 0.0,
    }


def make_chronos_frames(
    df: pd.DataFrame,
    feat_vals: np.ndarray,
    col_to_idx: dict[str, int],
    origin_idx: int,
    selected_contexts: list[KBWindow],
    cov_cols: list[str],
    med: np.ndarray,
    scale: np.ndarray,
    crack_vals: np.ndarray,
    crack_cols: list[str],
    query_len: int,
    stress_cov_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cov_idxs = [col_to_idx[c] for c in cov_cols]
    med_c = med[cov_idxs]
    scale_c = scale[cov_idxs]
    # Truncated at origin_idx, so no later row is reachable
    crack_med, crack_scale = make_causal_scaler(crack_vals, origin_idx)
    crack_z = np.clip(
        (crack_vals[: origin_idx + 1] - crack_med) / (crack_scale + EPS),
        -FUTURE_DELTA_CLIP,
        FUTURE_DELTA_CLIP,
    )
    # The analog count identifies the fully calm path chosen by retrieval
    is_calm = len(selected_contexts) == CALM_K
    assert all(
        win.end_idx < origin_idx - query_len + 1 for win in selected_contexts
    ), "analog leakage"
    # Stressed origins drop the trailing calm-only columns, so that data never reaches them
    if not is_calm:
        n_keep = sum(not c.startswith("calm") for c in crack_cols)
        crack_cols, crack_z = crack_cols[:n_keep], crack_z[:, :n_keep]
    assert (
        any(c.startswith("calm") for c in crack_cols) == is_calm
    ), "calm-only covariate gating"
    syn_start = pd.Timestamp("2000-01-03")
    rows: list[dict[str, Any]] = []
    t_counter = 0

    def add_row(idx: int, h: int) -> None:
        nonlocal t_counter
        scaled = (feat_vals[idx, cov_idxs] - med_c) / (scale_c + EPS)
        row: dict[str, Any] = {
            "id": "oil_group",
            "timestamp": syn_start + pd.Timedelta(weeks=t_counter),
        }
        for t in OIL_TARGETS:
            row[t] = float(max(float(df.loc[idx, t]), EPS))
        for j, c in enumerate(cov_cols):
            row[c] = float(scaled[j])
        row.update(zip(crack_cols, crack_z[idx]))
        row.update(step_signal_values(h))
        rows.append(row)
        t_counter += 1

    for win in selected_contexts:
        for idx in range(win.start_idx, win.origin_idx + 1):
            add_row(idx, h=0)
        for h in range(1, HORIZON + 1):
            add_row(win.origin_idx + h, h=h)

    for idx in range(origin_idx - query_len + 1, origin_idx + 1):
        add_row(idx, h=0)

    origin_scaled = (feat_vals[origin_idx, cov_idxs] - med_c) / (scale_c + EPS)

    # Tail gate for future-covariate projection (same causal stress axis as retrieval)
    vol_j = col_to_idx.get("vol__OilComplex_LogMean")
    # The stress axis may use its own covariate list, independent of the Chronos columns
    p_stress = compute_causal_stress_score(
        feat_vals,
        col_to_idx,
        origin_idx,
        med,
        scale,
        [col_to_idx[c] for c in (stress_cov_cols or cov_cols)],
    )
    stress_gate = float(
        np.clip(
            (p_stress - STRESS_GATE_LOW) / (STRESS_GATE_HIGH - STRESS_GATE_LOW),
            0.0,
            1.0,
        )
    )

    # Future covariates: similarity-weighted post-origin changes of the retrieved analogs
    scores = np.array([win.shape_score for win in selected_contexts], dtype=float)
    if np.isfinite(scores).all():
        analog_w = np.exp((scores - scores.max()) / ANALOG_WEIGHT_TAU)
        analog_w /= analog_w.sum()
    else:
        analog_w = np.full(len(scores), 1.0 / len(scores))
    deltas = np.stack(
        [  # (K, H, C)
            feat_vals[win.origin_idx + 1 : win.origin_idx + HORIZON + 1][:, cov_idxs]
            - feat_vals[win.origin_idx, cov_idxs]
            for win in selected_contexts
        ]
    )
    # Match each analog's amplitude to the query's volatility (cosine retrieval is scale-invariant).
    # Only a shock onset may extrapolate beyond the analog's observed amplitude.
    amp_ratio = np.ones(len(selected_contexts))
    if vol_j is not None:
        vol_k = feat_vals[[win.origin_idx for win in selected_contexts], vol_j]
        amp_max = (
            ONSET_AMP_RATIO_MAX
            if is_shock_onset(df, feat_vals, col_to_idx, origin_idx)
            else AMP_RATIO_MAX
        )
        amp_ratio = np.clip(
            feat_vals[origin_idx, vol_j] / (vol_k + EPS), AMP_RATIO_MIN, amp_max
        )
    deltas = np.clip(
        deltas / (scale_c + EPS) * amp_ratio[:, None, None],
        -FUTURE_DELTA_CLIP,
        FUTURE_DELTA_CLIP,
    )
    # Consensus SNR shrinkage: damp (horizon, covariate) cells where the analogs disagree
    mu = np.tensordot(analog_w, deltas, axes=1)  # (H, C)
    var = np.tensordot(analog_w, (deltas - mu) ** 2, axes=1)  # (H, C)
    agg_delta = np.nan_to_num((mu**2 / (mu**2 + var + SNR_PRIOR_VAR)) * mu)
    future_cov = origin_scaled[None, :] + (FUTURE_DELTA_SCALE * stress_gate) * agg_delta

    future_rows: list[dict[str, Any]] = []
    for h in range(1, HORIZON + 1):
        row = {
            "id": "oil_group",
            "timestamp": syn_start + pd.Timedelta(weeks=t_counter + h - 1),
        }
        for j, c in enumerate(cov_cols):
            row[c] = float(future_cov[h - 1, j])
        row.update(zip(crack_cols, crack_z[origin_idx]))
        row.update(step_signal_values(h))
        future_rows.append(row)

    return pd.DataFrame(rows), pd.DataFrame(future_rows)


def extract_multitarget_preds(pred_df: pd.DataFrame) -> dict[str, np.ndarray]:
    col = next(
        (c for c in ("0.5", 0.5, "predictions") if c in pred_df.columns),
        None,
    )
    if col is None:
        raise ValueError(
            f"Could not find median quantile column in {pred_df.columns.tolist()}"
        )
    out: dict[str, np.ndarray] = {}
    for target in OIL_TARGETS:
        part = pred_df[pred_df["target_name"].eq(target)].sort_values("timestamp")
        arr = pd.to_numeric(part[col], errors="coerce").dropna().to_numpy(dtype=float)
        if len(arr) < HORIZON:
            raise RuntimeError(f"Too few Chronos predictions for {target}: {len(arr)}")
        out[target] = arr[:HORIZON]
    return out


def load_chronos_pipeline() -> Chronos2Pipeline:
    # CPU float32 matches original paper benchmark and avoids MPS numerical drift
    return Chronos2Pipeline.from_pretrained(
        CHRONOS_MODEL_ID, device_map="cpu", torch_dtype=torch.float32
    )


# ---------------------------------------------------------------------------
# 4. Main Rolling-Origin Evaluation & Submission Export
# ---------------------------------------------------------------------------
def volatile_mask(df: pd.DataFrame, sub_df: pd.DataFrame) -> pd.Series:
    """Rows of the volatile subset; computed after all predictions are made."""
    dt_str = pd.to_datetime(df["dt"]).dt.strftime("%Y-%m-%d").tolist()
    pre = {t: [] for t in OIL_TARGETS}
    eval_r = []
    for i in range(0, len(df) - HORIZON):
        dt = dt_str[i]
        for t in OIL_TARGETS:
            r = abs(
                math.log(max(float(df.loc[i + HORIZON, t]), EPS))
                - math.log(max(float(df.loc[i, t]), EPS))
            )
            if dt < EVAL_ORIGIN_START:
                # ponytail: parent metric code kept as is; the independent validator is authoritative
                pre[t].append(r)
            else:
                eval_r.append((dt, t, r))
    thresh = {t: float(np.quantile(pre[t], 0.90)) for t in OIL_TARGETS}
    vol_pairs = {(dt, t) for dt, t, r in eval_r if r > thresh[t]}
    return sub_df.apply(lambda r: (r["origin_date"], r["target"]) in vol_pairs, axis=1)


def mae_rmse(err: pd.Series) -> tuple[float, float]:
    return float(err.abs().mean()), float(math.sqrt(float((err**2).mean())))


def main() -> None:
    assert COOLDOWN_HARD_MODE in ("all", "amp", "off"), "bad HARF_COOLDOWN_HARD"
    t0 = time.time()
    input_dir = resolve_input_dir()

    raw = pd.read_csv(input_dir / "df.csv")
    raw["dt"] = pd.to_datetime(raw["dt"])
    raw = raw.sort_values("dt").reset_index(drop=True)
    raw = raw[raw["dt"] >= pd.Timestamp(START_DATE)].reset_index(drop=True)
    # OVX is filled for the retrieval and onset gates; crack products, positioning and the
    # calm-only series for Chronos covariates; none of them joins the retrieval feature set
    df = causal_fill_numeric(
        raw, BASE_VARIABLES + [OVX_COL] + CRACK_PRODUCTS + MM_COLS + CALM_ONLY_COLS
    )

    folds = pd.read_csv(input_dir / "fold_table.csv")
    feat_df, feature_cols = build_features(df, BASE_VARIABLES)
    feat_vals = feat_df[feature_cols].to_numpy(dtype=float)
    col_to_idx = {c: j for j, c in enumerate(feature_cols)}
    point_w = make_point_weights(feature_cols)
    crack_vals, crack_cols = build_crack_covariates(df)
    # Calm-only columns must form the tail, because stressed origins truncate it
    first_calm = next(i for i, c in enumerate(crack_cols) if c.startswith("calm"))
    assert all(c.startswith("calm") for c in crack_cols[first_calm:]), "column order"
    # Causality checks: truncating the future must not change past rows
    assert np.array_equal(
        build_crack_covariates(df.iloc[:700])[0], crack_vals[:700]
    ), "Chronos-only covariate leakage"
    assert np.array_equal(
        crude_window_stats(df.iloc[:700]),
        crude_window_stats(df)[:, :700],
        equal_nan=True,
    ), "window stats leakage"
    assert np.array_equal(
        vol_match_state(df.iloc[:700]),
        vol_match_state(df)[:, :700],
        equal_nan=True,
    ), "volatility-match leakage"
    kb_check = np.arange(HISTORY_LENGTH - 1, 600)
    assert np.array_equal(
        continuation_excess(df.iloc[:700], 699, kb_check, kb_check),
        continuation_excess(df, 699, kb_check, kb_check),
    ), "continuation-amplitude leakage"
    sig_check = np.append(kb_check, 699)
    assert np.array_equal(
        path_signature(df.iloc[:700], sig_check), path_signature(df, sig_check)
    ), "path-signature leakage"
    assert is_shock_onset(df.iloc[:700], feat_vals[:700], col_to_idx, 699) == (
        is_shock_onset(df, feat_vals, col_to_idx, 699)
    ), "onset gate leakage"

    pipe = load_chronos_pipeline()

    records: list[dict[str, Any]] = []
    n_folds = len(folds)
    n_calm = 0
    calm_dates: set[str] = set()
    div_dates: set[str] = set()
    cooldown_dates: set[str] = set()
    onset_dates: list[str] = []
    diags: dict[str, dict[str, float]] = {}
    n_swapped: dict[str, int] = {}
    swapped_in: Counter[str] = Counter()
    swapped_out: Counter[str] = Counter()
    for idx_f, frow in folds.iterrows():
        origin_idx = int(frow["origin_idx"])
        origin_date = str(pd.Timestamp(frow["origin_dt"]).date())

        selected_contexts, mi_by_target, med, scale, diags[origin_date] = (
            retrieve_joint_contexts(df, feat_vals, feature_cols, point_w, origin_idx)
        )
        is_calm = len(selected_contexts) == CALM_K
        in_cooldown = recent_shock_onset(df, feat_vals, col_to_idx, origin_idx)
        is_diverse = bool(diags[origin_date]["diverse"])
        assert not (is_calm and in_cooldown), "onset cooldown not applied"
        assert not (is_diverse and in_cooldown), "diversity leaked into onset cooldown"
        assert not (is_calm and is_diverse), "diversity on calm path"
        assert diags[origin_date]["onset_mag"] == 0.0 or (
            in_cooldown and not diags[origin_date]["onset_now"]
        ), "magnitude retrieval leaked outside the post-onset tier"
        if in_cooldown:
            cooldown_dates.add(origin_date)
        assert (
            not diags[origin_date]["cooldown_override"]
            or origin_date in cooldown_dates
        ), "override leaked outside the cooldown"
        if is_diverse:
            div_dates.add(origin_date)
        n_calm += is_calm
        if is_calm:
            calm_dates.add(origin_date)
        if is_shock_onset(df, feat_vals, col_to_idx, origin_idx):
            onset_dates.append(origin_date)
        mi_cov_cols = choose_group_covariates(feature_cols, mi_by_target)
        cov_cols = mi_cov_cols
        if is_calm:
            cov_cols = choose_group_covariates_mrmr(
                feat_vals, feature_cols, mi_by_target, origin_idx
            )
            if n_calm == 1:  # first calm origin
                assert cov_cols == choose_group_covariates_mrmr(
                    feat_vals[: origin_idx + 1],
                    feature_cols,
                    mi_by_target,
                    origin_idx,
                ), "mRMR selection leakage"
            new_cols = set(cov_cols) - set(mi_cov_cols)
            n_swapped[origin_date] = len(new_cols)
            swapped_in.update(cov_family(c) for c in new_cols)
            swapped_out.update(cov_family(c) for c in set(mi_cov_cols) - set(cov_cols))
        assert is_calm or cov_cols == mi_cov_cols, "stressed path covariates changed"
        assert len(cov_cols) == MAX_CHRONOS_COVARIATES and len(set(cov_cols)) == len(
            cov_cols
        ), "bad covariate list"
        context_df, future_df = make_chronos_frames(
            df,
            feat_vals,
            col_to_idx,
            origin_idx,
            selected_contexts,
            cov_cols,
            med,
            scale,
            crack_vals,
            crack_cols,
            int(diags[origin_date]["query_len"]),
            stress_cov_cols=mi_cov_cols,
        )
        # Geometry check: calm = 1x20 + 32 rows, diverse = 3x20 + 32, otherwise 3x20 + 16
        assert len(context_df) == (
            52 if is_calm else 92 if is_diverse else 76
        ), "unexpected context length"

        pred_df = pipe.predict_df(
            context_df,
            future_df=future_df,
            prediction_length=HORIZON,
            quantile_levels=[CHRONOS_QUANTILE],
            id_column="id",
            timestamp_column="timestamp",
            target=OIL_TARGETS,
            cross_learning=True,
            batch_size=100,
        )
        preds = extract_multitarget_preds(pred_df)

        for target in OIL_TARGETS:
            for h in range(1, HORIZON + 1):
                pred_price = float(preds[target][h - 1])
                actual_price = float(df.loc[origin_idx + h, target])
                records.append(
                    {
                        "origin_date": origin_date,
                        "target": target,
                        "horizon": h,
                        "pred_price": pred_price,
                        "actual_price": actual_price,
                        "persist_price": float(df.loc[origin_idx, target]),
                    }
                )

        if (idx_f + 1) % 28 == 0 or (idx_f + 1) == n_folds:
            elapsed = time.time() - t0
            print(f"[HARF] Completed {idx_f + 1}/{n_folds} origins ({elapsed:.1f}s)")

    out_df = pd.DataFrame(records)
    assert len(out_df) == 2688, f"expected 2688 rows, got {len(out_df)}"
    assert (
        np.isfinite(out_df["pred_price"]).all() and (out_df["pred_price"] > 0).all()
    ), "bad predictions"
    sub_path = Path("submission/submission.csv")
    sub_path.parent.mkdir(parents=True, exist_ok=True)
    out_df[["origin_date", "target", "horizon", "pred_price"]].to_csv(
        sub_path, index=False
    )

    err = out_df["pred_price"] - out_df["actual_price"]
    mae_all, rmse_all = mae_rmse(err)
    h_maes = {
        h: float(err[out_df["horizon"] == h].abs().mean())
        for h in range(1, HORIZON + 1)
    }
    is_vol = volatile_mask(df, out_df)
    vol_mae, vol_rmse = mae_rmse(err[is_vol])
    calm_mae, calm_rmse = mae_rmse(err[~is_vol])
    passed = all(v <= lim for v, lim in zip((rmse_all, vol_mae, vol_rmse), GUARDRAILS))

    print(
        f"Fully calm origins (K={CALM_K}, query={CALM_QUERY_HISTORY}): {n_calm}/{n_folds}"
    )
    # Volatile origins still on the calm path (calm-only covariates can move them)
    print(
        "Volatile origins on calm path: "
        + " ".join(sorted(calm_dates & set(out_df.loc[is_vol, "origin_date"])))
    )
    print(
        "Vol-match lambda at volatile origins: "
        + " ".join(
            f"{d}={diags[d]['lam']:.2f}"
            for d in sorted(set(out_df.loc[is_vol, "origin_date"]))
        )
    )
    gated = pd.DataFrame([d for d in diags.values() if d["lam"] > 0.0])
    if len(gated):
        print(
            f"Vol-match gated origins={len(gated)} changed={int(gated['changed'].sum())} | "
            f"median |log sigma_c/sigma_q| seed={gated['gap_seed'].median():.4f} "
            f"new={gated['gap_new'].median():.4f} | crisis-year analogs "
            f"seed={int(gated['crisis_seed'].sum())} new={int(gated['crisis_new'].sum())}"
        )
    changed = {d: v for d, v in diags.items() if v["cont_changed"]}
    print(
        f"Continuation re-rank (lambda={CONT_PENALTY}): "
        f"active={sum(v['cont_w'] > 0.0 for v in diags.values())} changed={len(changed)} | "
        f"surprising analogs selected "
        f"before={int(sum(v['surprise_before'] for v in diags.values()))} "
        f"after={int(sum(v['surprise_after'] for v in diags.values()))}"
    )
    print(
        "Continuation changed origins (origin=weight): "
        + " ".join(f"{d}={v['cont_w']:.2f}" for d, v in changed.items())
    )
    print(
        "Continuation changed volatile origins: "
        + (
            " ".join(sorted(set(changed) & set(out_df.loc[is_vol, "origin_date"])))
            or "none"
        )
    )
    shock_changed = [d for d in SHOCK_ORIGINS if diags[d]["onset_changed"]]
    print(
        "Shock-origin retrieval vs cosine top-K (report only): "
        + ("CHANGED " + " ".join(shock_changed) if shock_changed else "IDENTICAL")
    )
    print(f"Shock-onset origins ({len(onset_dates)}): {' '.join(onset_dates)}")
    print(f"Calm MAE={calm_mae:.6f} | Calm RMSE={calm_rmse:.6f}")
    for name, mask in (("Per-target MAE", True), ("Calm per-target MAE", ~is_vol)):
        print(
            f"{name} | "
            + " ".join(
                f"{t}={err[(out_df['target'] == t) & mask].abs().mean():.4f}"
                for t in OIL_TARGETS
            )
        )
    print(
        "Shock-origin MAE | "
        + " ".join(
            f"{d}={err[out_df['origin_date'] == d].abs().mean():.4f}"
            for d in SHOCK_ORIGINS + ["2026-02-09"]
        )
    )
    print(
        "Shock-origin MAE delta vs previous (report only) | "
        + " ".join(
            f"{d}={err[out_df['origin_date'] == d].abs().mean() - ref:+.4f}"
            for d, ref in SHOCK_REF_MAE.items()
        )
    )
    print(
        "mRMR covariates differing from MI top-24 per calm origin: "
        + " ".join(f"{d}={n}" for d, n in n_swapped.items())
    )
    print(f"mRMR swapped-in families: {dict(swapped_in.most_common())}")
    print(f"mRMR swapped-out families: {dict(swapped_out.most_common())}")
    div_diags = pd.DataFrame([v for v in diags.values() if v["diverse"]])
    print(
        f"Episode separation (DIVERSITY_SEP={DIVERSITY_SEP}): active={len(div_dates)} "
        f"changed={int(sum(v['div_changed'] for v in diags.values()))}"
    )
    if len(div_diags):
        win_len = HISTORY_LENGTH + HORIZON
        print(
            "Diversity-active picks before -> after | "
            f"any overlapping pair: {int(div_diags['overlap_before'].sum())} -> "
            f"{int(div_diags['overlap_after'].sum())} | "
            f"span < {win_len}w: {int((div_diags['span_before'] < win_len).sum())} -> "
            f"{int((div_diags['span_after'] < win_len).sum())} | "
            f"median span: {div_diags['span_before'].median():.1f} -> "
            f"{div_diags['span_after'].median():.1f}"
        )
    tiers = []
    for d in sorted(set(out_df.loc[is_vol, "origin_date"])):
        if d in calm_dates:
            tier = "calm"
        elif d in div_dates:
            tier = "diverse"
        elif d in cooldown_dates:
            tier = "onset"
        else:  # only reachable with DIVERSITY_SEP=0
            tier = "stressed"
        tiers.append(f"{d}={tier}")
    print("Volatile origin tiers: " + " ".join(tiers))
    print(
        "Exposed volatile origin MAE | "
        + " ".join(
            f"{d}={err[out_df['origin_date'] == d].abs().mean():.4f}"
            for d in ("2023-03-13", "2025-05-19")
        )
    )
    persist_err = out_df["persist_price"] - out_df["actual_price"]
    on_calm_path = out_df["origin_date"].isin(calm_dates)
    for name, mask in (
        ("Calm-path rows", on_calm_path),
        ("Stressed-path non-volatile rows", ~on_calm_path & ~is_vol),
        (
            "Diversity-active non-volatile rows",
            out_df["origin_date"].isin(div_dates) & ~is_vol,
        ),
        ("2025-03-31", out_df["origin_date"] == "2025-03-31"),
        (
            "Onset-tier non-volatile rows",
            out_df["origin_date"].isin(cooldown_dates) & ~is_vol,
        ),
        ("2023-09-18", out_df["origin_date"] == "2023-09-18"),
        ("2023-09-25", out_df["origin_date"] == "2023-09-25"),
        ("2025-06-16", out_df["origin_date"] == "2025-06-16"),
    ):
        print(
            f"{name} (n={int(mask.sum())}) MAE={err[mask].abs().mean():.4f} "
            f"| persistence MAE={persist_err[mask].abs().mean():.4f}"
        )
    # Must be identical between HARF_ONSET_MAG_BLEND=0 and any other value
    quiet = ~out_df["origin_date"].isin(cooldown_dates)
    print(
        f"Non-cooldown rows (n={int(quiet.sum())}) MAE={err[quiet].abs().mean():.6f}"
    )
    last = out_df[out_df["horizon"] == HORIZON]
    moves = (
        last[["pred_price", "actual_price"]]
        .sub(last["persist_price"], axis=0)
        .groupby(last["origin_date"])
        .mean()
    )
    # Mean predicted move over all horizons, to compare 02-23 / 03-02 with the best run
    all_h_move = (
        (out_df["pred_price"] - out_df["persist_price"])
        .groupby(out_df["origin_date"])
        .mean()
    )
    post_dates = {d for d, v in diags.items() if v["post_onset"]}
    for d in sorted(post_dates | (cooldown_dates & set(out_df.loc[is_vol, "origin_date"]))):
        v = diags[d]
        parts = []
        for name, subset in (("volatile", is_vol), ("non-volatile", ~is_vol)):
            mask = (out_df["origin_date"] == d) & subset
            if mask.any():
                parts.append(
                    f"{name} (n={int(mask.sum())}) MAE={err[mask].abs().mean():.4f} "
                    f"persist={persist_err[mask].abs().mean():.4f}"
                )
        print(
            f"{'Post-onset' if v['post_onset'] else 'Onset'} {d} "
            f"p_amp={v['p_amp']:.3f} onset_now={int(v['onset_now'])} "
            f"calm_gate={v['calm_gate']:.2f} | cosine [{v['cos_dates']}] -> "
            f"used [{v['sel_dates']}] | 4w move pred={moves.at[d, 'pred_price']:+.2f} "
            f"actual={moves.at[d, 'actual_price']:+.2f} "
            f"all-h pred={all_h_move.at[d]:+.2f} | " + " | ".join(parts)
        )
    # Cooldown override: reference check and attribution (report only, after predictions)
    ref_path = Path("working/cooldown_off_ref.csv")
    keys = ["origin_date", "target", "horizon"]
    overridden = sorted(d for d, v in diags.items() if v["cooldown_override"])
    ref_err = None
    if COOLDOWN_HARD_MODE == "off":
        ok = round(mae_all, 6) == OFF_REF_MAE
        print(f"Off reproduction of {OFF_REF_MAE}: {'OK' if ok else 'MISMATCH'}")
        if ok:
            ref_path.parent.mkdir(parents=True, exist_ok=True)
            out_df[keys + ["pred_price"]].to_csv(ref_path, index=False)
    elif ref_path.exists():
        ref = pd.read_csv(ref_path)
        assert np.array_equal(
            ref[keys].to_numpy(), out_df[keys].to_numpy()
        ), "reference row order"
        # calm_gate_pre == 1.0 was already overridden by the old rule, so it cannot move
        movable = {d for d in overridden if diags[d]["calm_gate_pre"] < 1.0}
        same = ~out_df["origin_date"].isin(movable)
        assert np.allclose(
            out_df.loc[same, "pred_price"],
            ref.loc[same, "pred_price"],
            rtol=0.0,
            atol=1e-6,
        ), "non-overridden origin moved"
        ref_err = ref["pred_price"] - out_df["actual_price"]
        print(f"Reference non-cooldown rows MAE={ref_err[quiet].abs().mean():.6f}")
    else:
        print(f"No {ref_path}: run HARF_COOLDOWN_HARD=off first to compare")
    all_h_actual = (
        (out_df["actual_price"] - out_df["persist_price"])
        .groupby(out_df["origin_date"])
        .mean()
    )
    for d in overridden:
        v = diags[d]
        mask = out_df["origin_date"] == d
        ref_mae = "n/a" if ref_err is None else f"{ref_err[mask].abs().mean():.4f}"
        print(
            f"Cooldown override {d} calm_gate_pre={v['calm_gate_pre']:.2f} "
            f"p_amp={v['p_amp']:.3f} volatile={int(is_vol[mask].any())} | "
            f"cosine [{v['cos_dates']}] -> used [{v['sel_dates']}] | "
            f"4w move pred={moves.at[d, 'pred_price']:+.2f} "
            f"actual={moves.at[d, 'actual_price']:+.2f} | "
            f"all-h pred={all_h_move.at[d]:+.2f} actual={all_h_actual.at[d]:+.2f} | "
            f"MAE={err[mask].abs().mean():.4f} "
            f"persist={persist_err[mask].abs().mean():.4f} ref={ref_mae}"
        )
    print(
        f"Cooldown-overridden origins (mode={COOLDOWN_HARD_MODE}): {len(overridden)}"
    )
    for d in ("2026-02-16", "2026-02-09"):
        d_mae = err[out_df["origin_date"] == d].abs().mean()
        print(
            f"*** {d} override={int(diags[d]['cooldown_override'])} "
            f"calm_gate_pre={diags[d]['calm_gate_pre']:.2f} MAE={d_mae:.4f} "
            f"ref={SHOCK_REF_MAE[d]:.4f} delta={d_mae - SHOCK_REF_MAE[d]:+.4f}"
        )
    if ref_err is not None:
        d_ae = err.abs() - ref_err.abs()
        d_se = err**2 - ref_err**2
        moved = out_df["origin_date"].isin(overridden)
        for name, subset in (("volatile", is_vol), ("non-volatile", ~is_vol)):
            mask = moved & subset
            print(
                f"Overridden {name} rows (n={int(mask.sum())}) "
                f"dSumAE={d_ae[mask].sum():+.2f} dSumSE={d_se[mask].sum():+.1f}"
            )
        # Non-volatile loss < volatile gain is the same as a net SumAE decrease
        keep = passed and round(mae_all, 6) < OFF_REF_MAE and d_ae[moved].sum() < 0.0
        print(
            f"Decision rule for mode={COOLDOWN_HARD_MODE}: "
            f"{'KEEP' if keep else 'REJECT'}"
        )
    # Must be identical between HARF_ONSET_MAG_BLEND=0 and any other value
    other = ~out_df["origin_date"].isin(post_dates)
    print(
        f"Non-post-onset rows (n={int(other.sum())}) MAE={err[other].abs().mean():.6f}"
    )
    print(
        f"Post-onset magnitude retrieval (blend={ONSET_MAG_BLEND}, "
        f"amp_gate={int(POST_ONSET_AMP_GATE)}): origins={len(post_dates)} "
        f"changed={int(sum(v['onset_changed'] for v in diags.values()))}"
    )
    print(
        f"HARF Summary | Full MAE={mae_all:.6f} | RMSE={rmse_all:.6f} | Volatile MAE={vol_mae:.6f} | "
        f"Volatile RMSE={vol_rmse:.6f} | "
        f"h1={h_maes[1]:.4f} h2={h_maes[2]:.4f} h3={h_maes[3]:.4f} h4={h_maes[4]:.4f} | "
        f"elapsed={time.time() - t0:.1f}s"
    )
    print(f"Guardrails: {'PASS' if passed else 'FAIL'}")
    print(f"Final Validation Score: {mae_all:.6f}")


if __name__ == "__main__":
    main()
