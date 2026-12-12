"""HARF node prone14_sub: champion 711776ea (0f195409_prone line, eval 3.505796) restricted to the 14 allowed variables.

The 16 other df.csv columns it used are gone (harf_task/data14 holds only dt + the 14):
OVX onset trigger -> the same rule on VIX; Diesel/95RON/HSFO380 cracks -> 92RON/HSFO180/kerosene/naphtha
cracks vs Dubai; the CFTC managed-money net domain and the 8 balance/macro domain columns are dropped.
"""
from dataclasses import dataclass
import os
import time

import numpy as np
import pandas as pd

from harf_runtime import (
    EPS,
    HORIZON,
    OIL_TARGETS,
    causal_fill_numeric,
    discrete_mi,
    finish,
    load_data,
    rolling_drawdown,
    rolling_robust_z,
    run_origins,
    safe_log_return,
)

ARMS = (
    # F feature columns
    "feat_ret", "feat_z", "feat_slope", "feat_vol",
    "base_oil", "base_epu", "base_vix", "base_gpr", "base_products", "base_n10d",
    "complex_level", "complex_return", "oil_rel_log", "oil_rel_ret", "oil_spread", "reversal", "gulf_surge",
    "rev_ret4", "rev_ret8", "rev_accel", "rev_dd8", "rev_dd16",
    # D domain covariates
    "dom_crack", "dom_calmspread", "dom_chg4", "dom_shock_trim", "dom_chg_roll", "dom_fade",
    # Q regime
    "onset_vix", "onset_gulf", "onset_post_peak", "shock_cooldown", "stress_vol", "stress_move", "stress_amp",
    "calm_regime", "calm_ramp", "shock_forces_active", "jump_amp",
    # R retrieval
    "retrieval", "mi_shape", "mi_per_target", "point_decay", "future_tail", "tail_turbulent", "tail_ramp",
    "short_shape", "path_cooldown", "path_regional", "path_usd", "price_gap", "price_gap_power", "pool",
    "vol_excess", "domain_match", "vol_match", "vol_match_dollar", "vol_match_range", "separation",
    "stack", "stack_fake", "stack_cooldown", "calm_dyn_k", "calm_second", "calm_history", "shock_query16",
    # P projection
    "projection", "proj_onset", "proj_stress", "gate_stress", "amp_ratio", "onset_amp_cap", "cov_fade",
    # C Chronos input
    "cov_input", "covariate_select", "step_feat",
)
OFF = frozenset(a for a in os.environ.get("HARF_ABL_OFF", "").split(",") if a)
assert OFF <= set(ARMS), f"unknown arms: {sorted(OFF - set(ARMS))}"


def on(arm):
    return arm not in OFF


HISTORY, VOL_WINDOW, CHANGE_WINDOW = 16, 8, 4
CALM_HISTORY, ACTIVE_HISTORY = 48, 32
POOL_SIZE, ACTIVE_K, COVARIATE_COUNT = 32, 3, 24
POINT_DECAY, MI_BINS, ROBUST_WINDOW = 0.96, 8, 26
RETRIEVAL_STRESS_BAND = (0.65, 0.78)
VOL_EXCESS_BAND = (0.50, 0.80)
VOL_MATCH_BAND = (0.40, 0.70)
PATH_RERANK_MIN_VOL = 0.70
# Off-onset, covariates are not assumed frozen for 4 weeks above this price-amplitude percentile.
TURBULENT_MIN_VOL = 0.70
# A live onset may stack adjacent analog weeks only above this price-amplitude percentile.
ONSET_STACK_MIN_VOL = 0.70
SHORT_HISTORY = 6
SHORT_SHAPE_WEIGHT = 0.20
CALM_SECOND_MARGIN = 0.01
DOMAIN_MATCH_WEIGHT = 0.015
DOMAIN_GAP_CLIP = 2.5
PATH_RANK_WEIGHT = 0.5
GULF_ONSET_PCT = 0.90
PROJECTION_STRESS_BAND = (0.82, 0.94)
# Limits on the query/analog volatility ratio that scales projected covariate changes.
AMP_RATIO_MIN, AMP_RATIO_MAX = 0.25, 1.0
ONSET_AMP_RATIO_MAX = 1.5
SHOCK_COOLDOWN, JUMP_WEEKS = 4, 2
STRESS_FEATURE_CLIP = 6.0
DOMAIN_CLIP = 6.0
VIX = "Idx_SnPVIX"
BASE = [
    "USEPUINDXD",
    "Idx_SnPVIX",
    *OIL_TARGETS,
    "Com_Petronet_Kerosene",
    "Com_Petronet_HSFO_180cst_3_5pct",
    "Com_Petronet_Naphtha",
    "Com_Petronet_Gasoline_92RON",
    "GPRD_THREAT",
    "GPRD",
    "GPRD_ACT",
    "N10D",
]
CRACKS = [
    "Com_Petronet_Gasoline_92RON",
    "Com_Petronet_HSFO_180cst_3_5pct",
    "Com_Petronet_Kerosene",
    "Com_Petronet_Naphtha",
]
DUBAI, OMAN, BRENT, WTI = OIL_TARGETS
AUX = ["vol__OilComplex_LogMean", "ret4__Reversal__OilComplex", "drawdown8__Reversal__OilComplex"]
BASE_ARM = {
    **dict.fromkeys(OIL_TARGETS, "base_oil"), "USEPUINDXD": "base_epu", "Idx_SnPVIX": "base_vix",
    **dict.fromkeys(CRACKS, "base_products"),
    **dict.fromkeys(["GPRD_THREAT", "GPRD", "GPRD_ACT"], "base_gpr"), "N10D": "base_n10d",
}
KIND_ARM = {"ret": "feat_ret", "z": "feat_z", "slope": "feat_slope", "vol": "feat_vol", "ret4": "rev_ret4",
            "ret8": "rev_ret8", "accel4_8": "rev_accel", "drawdown8": "rev_dd8", "drawdown16": "rev_dd16"}
PREFIX_ARM = {"OilComplex_LogMean": "complex_level", "OilComplex_ReturnLevel": "complex_return",
              "OilRelLog__": "oil_rel_log", "OilRelRet__": "oil_rel_ret", "OilSpreadLog__": "oil_spread",
              "Reversal__": "reversal", "DubaiOmanSurge__": "gulf_surge"}


def feature_arms(column):
    """Arms whose removal drops this feature column (one for its kind, one for its family)."""
    kind, rest = column.split("__", 1)
    family = BASE_ARM.get(rest) or next(a for p, a in PREFIX_ARM.items() if rest.startswith(p))
    return {KIND_ARM[kind.removeprefix("rel")], family}



@dataclass
class Prepared:
    price: np.ndarray
    features: pd.DataFrame
    aux: pd.DataFrame
    values: np.ndarray
    domain: pd.DataFrame
    domain_values: np.ndarray
    spot_feature: np.ndarray
    future_mask: np.ndarray
    point_weights: np.ndarray
    crude_vol: np.ndarray
    regional_vol: np.ndarray
    jump: np.ndarray
    onset: np.ndarray
    regional_led: np.ndarray
    domain_match_mask: np.ndarray


@dataclass(frozen=True)
class Tier:
    shock: bool
    onset_now: bool
    stress: float
    turbulent: bool


DATA: Prepared | None = None


def make_features(df, log_price):
    features = {}

    def block(name, level, logarithmic=True):
        ret = safe_log_return(level) if logarithmic else level.diff()
        features[f"ret__{name}"] = ret
        features[f"z__{name}"] = rolling_robust_z(level, ROBUST_WINDOW)
        features[f"slope__{name}"] = level.diff(CHANGE_WINDOW) / CHANGE_WINDOW
        features[f"vol__{name}"] = ret.rolling(VOL_WINDOW, min_periods=4).std()

    for name in BASE:
        block(name, df[name])
    complex_log = log_price.mean(axis=1)
    complex_ret = complex_log.diff().fillna(0.0)
    block("OilComplex_LogMean", np.exp(complex_log))
    block("OilComplex_ReturnLevel", complex_ret, False)
    for target in OIL_TARGETS:
        block(f"OilRelLog__{target}", log_price[target] - complex_log, False)
        block(
            f"OilRelRet__{target}",
            log_price[target].diff().fillna(0.0) - complex_ret,
            False,
        )
    for i, left in enumerate(OIL_TARGETS):
        for right in OIL_TARGETS[i + 1 :]:
            block(
                f"OilSpreadLog__{left}__{right}",
                log_price[left] - log_price[right],
                False,
            )

    def reversal(level, suffix, relative=""):
        ret4, ret8 = level.diff(CHANGE_WINDOW), level.diff(VOL_WINDOW)
        features[f"{relative}ret4{suffix}"] = ret4
        features[f"{relative}ret8{suffix}"] = ret8
        features[f"{relative}accel4_8{suffix}"] = ret4 - ret8
        features[f"{relative}drawdown8{suffix}"] = rolling_drawdown(level, VOL_WINDOW)
        features[f"{relative}drawdown16{suffix}"] = rolling_drawdown(level, HISTORY)

    for name, level in {**dict(log_price.items()), "OilComplex": complex_log}.items():
        reversal(level, f"__Reversal__{name}")
    refs = {
        "Brent": log_price[BRENT],
        "Crude": log_price[WTI],
        "OilComplex": complex_log,
    }
    for target in (DUBAI, OMAN):
        for name, level in refs.items():
            reversal(
                log_price[target] - level, f"__DubaiOmanSurge__{target}__{name}", "rel"
            )
    full = pd.DataFrame(features).replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    return full[[c for c in full.columns if not (feature_arms(c) & OFF)]], full[AUX]


def make_domain(df):
    domain = {}

    def positive(series):
        return series.where(series > 0.0)

    def pair(name, label, level):
        domain[f"{name}__{label}"] = level
        domain[f"{name}chg4__{label}"] = level.diff(CHANGE_WINDOW)

    for product in CRACKS:
        pair(
            "crack",
            product,
            np.log(positive(df[product]) / positive(df[DUBAI])).ffill(),
        )
    for left, right in [(DUBAI, BRENT), (OMAN, DUBAI), (BRENT, WTI)]:
        pair(
            "calmspread",
            f"{left}__{right}",
            np.log(positive(df[left]) / positive(df[right])).ffill(),
        )
    frame = pd.DataFrame(domain).fillna(0.0)
    keep = [c for c in frame.columns
            if on("dom_crack" if c.startswith("crack") else "dom_calmspread") and (on("dom_chg4") or "chg4" not in c)]
    return frame[keep]


def prepare(df):
    price = df[OIL_TARGETS]
    logs = np.log(price.clip(lower=EPS))
    (features, aux), domain = make_features(df, logs), make_domain(df)
    spot_feature = features.columns.str.split("__", n=1).str[1].to_numpy()
    future_mask = ~np.isin(spot_feature, OIL_TARGETS)
    decay = POINT_DECAY ** np.arange(HISTORY - 1, -1, -1) if on("point_decay") else np.ones(HISTORY)
    weights = np.vstack(
        [
            np.broadcast_to(decay[:, None], (HISTORY, len(future_mask))),
            np.broadcast_to(future_mask, (HORIZON, len(future_mask))),
        ]
    )

    log_window, price_window = logs.rolling(VOL_WINDOW), price.rolling(VOL_WINDOW)
    crude_vol = np.stack(
        [
            logs.diff().rolling(VOL_WINDOW - 1).std().mean(axis=1, skipna=False),
            (log_window.max() - log_window.min()).mean(axis=1, skipna=False),
        ]
    )
    regional_vol = np.stack(
        [
            np.log(logs.diff().rolling(VOL_WINDOW).std() + EPS).to_numpy(),
            np.log((price_window.max() - price_window.min()) / price + EPS).to_numpy(),
        ]
    )
    jump = logs.diff(JUMP_WEEKS).abs().max(axis=1).to_numpy()
    gulf_spread = logs[[DUBAI, OMAN]].sub(logs[BRENT], axis=0).diff(CHANGE_WINDOW)
    vix_trigger = df[VIX] >= df[VIX].rolling(VOL_WINDOW).max()
    gulf_surge = gulf_spread.max(axis=1)
    gulf_trigger = gulf_surge >= gulf_surge.expanding(min_periods=VOL_WINDOW).quantile(
        GULF_ONSET_PCT
    )
    if not on("onset_vix"):
        vix_trigger = vix_trigger & False
    if not on("onset_gulf"):
        gulf_trigger = gulf_trigger & False
    onset = vix_trigger | gulf_trigger
    if on("onset_post_peak"):
        onset = onset & (aux["drawdown8__Reversal__OilComplex"] >= 0.0)
    regional_led = (onset & ~vix_trigger).to_numpy()
    domain_match_mask = np.asarray(
        domain.columns.str.startswith(("crack", "calmspread")),
        dtype=bool,
    )
    return Prepared(
        price.to_numpy(),
        features,
        aux,
        features.to_numpy(),
        domain,
        domain.to_numpy(),
        spot_feature,
        future_mask,
        weights,
        crude_vol,
        regional_vol,
        jump,
        onset.to_numpy(),
        regional_led,
        domain_match_mask,
    )


def scale_at(values, t):
    past = values[: t + 1]
    low, median, high = np.percentile(past, [25, 50, 75], axis=0)
    std = past.std(axis=0, ddof=1)
    scale = np.where(high > low, high - low, np.where(std > 0, std, 1.0))
    return median, scale + EPS


def mi_at(data, t):
    train_end = t - HORIZON
    past = data.values[: train_end + 1]
    prices = data.price[: t + 1].clip(min=EPS)
    outcomes = np.log(prices[HORIZON:] / prices[: train_end + 1])
    weights = []
    for idx, target in enumerate(OIL_TARGETS):
        own = data.spot_feature == target
        scores = np.array(
            [
                1.0 if is_own else discrete_mi(col, outcomes[:, idx], MI_BINS)
                for col, is_own in zip(past.T, own)
            ]
        )
        peak = scores[~own].max()
        weights.append(np.where(own, 1.0, scores / (peak + EPS) if peak > EPS else 0.1))
    return np.array(weights)


def ramp(value, band):
    low, high = band
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def rank(values):
    return pd.Series(values).rank(pct=True).to_numpy()


def calmness_of(tier):
    if not on("calm_regime"):
        return 0.0
    if not on("calm_ramp"):  # a step at the band's middle
        return float(tier.stress < sum(RETRIEVAL_STRESS_BAND) / 2)
    return 1.0 - ramp(tier.stress, RETRIEVAL_STRESS_BAND)


def retrieve(data, t, scaled, weights, cov, domain_z):
    def percentile(series, start=0):
        return np.mean(series[start : t + 1] <= series[t])

    amplitude = np.linalg.norm(
        scaled[:, cov].clip(-STRESS_FEATURE_CLIP, STRESS_FEATURE_CLIP), axis=1
    )
    vol = data.aux["vol__OilComplex_LogMean"].to_numpy()
    move = data.aux["ret4__Reversal__OilComplex"].abs().to_numpy()
    if on("stress_vol") and on("stress_move") and on("stress_amp"):
        stress = (
            0.40 * percentile(vol) + 0.30 * percentile(move) + 0.30 * percentile(amplitude)
        )
    else:  # the remaining components, weights rescaled to sum to 1
        parts = [(w, s) for arm, w, s in (("stress_vol", 0.40, vol), ("stress_move", 0.30, move),
                                          ("stress_amp", 0.30, amplitude)) if on(arm)]
        stress = sum(w * percentile(s) for w, s in parts) / sum(w for w, _ in parts)
    log_sigma = data.regional_vol[0, : t + 1].mean(axis=1)
    p_amp = percentile(log_sigma, VOL_WINDOW)
    if on("jump_amp"):
        p_amp = max(p_amp, percentile(data.jump, JUMP_WEEKS))
    onset_now = bool(data.onset[t])
    tier = Tier(
        bool(data.onset[t - (SHOCK_COOLDOWN if on("shock_cooldown") else 0) : t + 1].any()),
        onset_now,
        stress,
        bool(not onset_now and p_amp >= TURBULENT_MIN_VOL),
    )
    calmness = calmness_of(tier)
    if on("shock_forces_active") and tier.shock and calmness == 1.0:
        calmness = 0.0
    calm = calmness == 1.0
    desired_history = CALM_HISTORY if calm and on("calm_history") else ACTIVE_HISTORY
    query_size = HISTORY if tier.shock and on("shock_query16") else desired_history
    query_start = t - query_size + 1
    if not on("retrieval"):
        return np.array([], dtype=int), query_start, tier

    starts = np.arange(query_start - HISTORY - HORIZON + 1)
    ends = starts + HISTORY - 1
    episodes = scaled[starts[:, None] + np.arange(HISTORY + HORIZON)]
    tail = np.where(data.future_mask, scaled[t], 0.0)
    query = np.vstack([scaled[t - HISTORY + 1 : t + 1], np.tile(tail, (HORIZON, 1))])
    # High-vol cooldowns match the recent price path.
    observed_only = tier.shock and not tier.onset_now and p_amp >= PATH_RERANK_MIN_VOL
    # Onsets without an oil-price jump and high-vol cooldowns get distinct episodes;
    # real surges and low-vol cooldowns may stack.
    fake_onset = tier.onset_now and p_amp < ONSET_STACK_MIN_VOL
    stack = (
        on("stack")
        and tier.shock
        and not ((fake_onset and on("stack_fake")) or (observed_only and on("stack_cooldown")))
    )
    # The frozen tail counts only as far as the forecast also freezes its covariates.
    tail_weight = 1.0
    if not tier.onset_now and on("tail_turbulent"):
        tail_weight *= float(not tier.turbulent)
    if not tier.onset_now and on("tail_ramp"):
        tail_weight *= 1.0 - ramp(tier.stress, PROJECTION_STRESS_BAND)
    if not on("future_tail"):
        tail_weight = 0.0
    row_weight = np.r_[np.ones(HISTORY), np.full(HORIZON, tail_weight)][:, None]
    shape = np.zeros(len(ends))
    short_slice = slice(HISTORY - SHORT_HISTORY, HISTORY)
    short_episodes = episodes[:, short_slice]
    short_query = query[short_slice]
    short_shape = np.zeros(len(ends))
    if not on("mi_shape"):
        weights = np.ones((1, weights.shape[1]))
    elif not on("mi_per_target"):
        weights = weights.mean(axis=0, keepdims=True)
    for mi in weights:
        point_weight = np.sqrt(data.point_weights * row_weight * mi)
        reference = (query * point_weight).ravel()
        flat = (episodes * point_weight).reshape(len(ends), -1)
        norm = np.linalg.norm(flat, axis=1) * np.linalg.norm(reference)
        shape += (flat @ reference) / (norm + EPS)
        short_pw = point_weight[short_slice]
        short_ref = (short_query * short_pw).ravel()
        short_flat = (short_episodes * short_pw).reshape(len(ends), -1)
        short_norm = np.linalg.norm(short_flat, axis=1) * np.linalg.norm(short_ref)
        short_shape += (short_flat @ short_ref) / (short_norm + EPS)
    shape /= len(weights)
    short_shape /= len(weights)
    if on("short_shape"):
        shape = (1.0 - SHORT_SHAPE_WEIGHT) * shape + SHORT_SHAPE_WEIGHT * short_shape

    # Match each origin once: high-vol cooldowns and Gulf-led onsets by recent price path,
    # all others by price level, because Chronos-2 sees the analogs in raw USD.
    if (on("path_cooldown") and observed_only) or (
        on("path_regional") and data.regional_led[t] and p_amp >= PATH_RERANK_MIN_VOL
    ):
        # Gulf-led surges match in raw USD, as Chronos-2 sees them; cooldowns in log price.
        level = np.where(
            data.regional_led[t] and on("path_usd"),
            data.price[: t + 1],
            np.log(data.price[: t + 1].clip(min=EPS)),
        )
        rows = np.r_[ends, t]
        paths = level[rows[:, None] - np.arange(1, VOL_WINDOW + 1)] - level[rows, None]
        gap = np.linalg.norm(paths[:-1] - paths[-1], axis=(1, 2))
        shape = (1.0 - PATH_RANK_WEIGHT) * rank(shape) + PATH_RANK_WEIGHT * rank(-gap)
    else:
        price_level = data.price[: t + 1].mean(axis=1)
        price_gap = np.abs(
            np.log((price_level[ends] + EPS) / (price_level[t] + EPS))
        ).clip(max=1.5)
        # A level step adds about its square to context variance; calm origins stay linear.
        if on("price_gap"):
            shape -= 0.04 * price_gap ** (2.0 - calmness if on("price_gap_power") else 1.0)
    pool = np.argsort(-shape, kind="stable")[: POOL_SIZE if on("pool") else len(shape)]
    candidates = ends[pool]

    recent_vol = data.crude_vol
    vol_gate = calmness * (
        1.0 - ramp(percentile(recent_vol[0], VOL_WINDOW - 1), VOL_EXCESS_BAND)
    )
    ratio = (recent_vol[:, candidates] + EPS) / (recent_vol[:, [t]] + EPS)
    excess = (np.log(ratio) - np.log(1.25)).clip(0.0, 2.0).mean(axis=0)
    score = shape[pool] - (vol_gate * 0.12 * excess if on("vol_excess") else 0.0)
    if on("domain_match") and data.domain_match_mask.any() and not tier.shock and calmness > 0.0:
        active_domain = domain_z[:, data.domain_match_mask]
        domain_gap = (
            np.abs(active_domain[candidates] - active_domain[t])
            .clip(max=DOMAIN_GAP_CLIP)
            .mean(axis=1)
        )
        assert np.isfinite(domain_gap).all()
        score = score - calmness * DOMAIN_MATCH_WEIGHT * domain_gap

    weight = 0.5 * calmness * (1.0 - ramp(p_amp, VOL_MATCH_BAND)) if on("vol_match") else 0.0
    if weight > 0.0:
        # Chronos-2 sees raw USD, so calm analogs must match in dollar volatility and range.
        dollar_vol = data.regional_vol[:, : t + 1]
        if on("vol_match_dollar"):
            dollar_vol = dollar_vol + np.log(data.price[: t + 1].clip(min=EPS))
        gap = np.abs(dollar_vol[:, candidates] - dollar_vol[:, [t]])
        vol_distance, range_distance = gap.mean(axis=2)
        score = (1.0 - weight) * rank(score) + weight * rank(
            -vol_distance - (0.5 * range_distance if on("vol_match_range") else 0.0)
        )
    order = np.argsort(-score, kind="stable")
    picks, pick_scores = [], []
    for pos in order:
        end = candidates[pos]
        if stack or not on("separation") or all(abs(end - other) >= HORIZON for other in picks):
            picks.append(end)
            pick_scores.append(score[pos])
            if len(picks) == ACTIVE_K:
                break
    # Calm dynamic K: keep a second distinct analog only on a near-tie.
    if on("calm_dyn_k") and calm and len(picks) > 1 and (
        not on("calm_second") or pick_scores[0] - pick_scores[1] > CALM_SECOND_MARGIN
    ):
        picks = picks[:1]
    analogs = np.array(picks, dtype=int)
    assert len(analogs) and (analogs + HORIZON < query_start).all()
    return analogs, query_start, tier


def project(values, ends, scale, amplitude):
    """Mean of the analogs' volatility-scaled changes over the next HORIZON weeks."""
    steps = np.arange(1, HORIZON + 1)
    change = values[ends[:, None] + steps] - values[ends, None]
    return (change / scale * amplitude[:, None, None]).mean(axis=0)


def fade(z, strength):
    """Pull of each column's last value back to its causal mean, by its lag-h autocorrelation."""
    centered = z - z.mean(axis=0)
    persistence = np.array(
        [(centered[h:] * centered[:-h]).mean(axis=0) for h in range(1, HORIZON + 1)]
    ) / (centered.var(axis=0) + EPS)
    return strength * (1.0 - persistence.clip(0.0, 1.0)) * centered[-1]


def build_inputs(origin_idx):
    data = DATA
    assert data is not None
    t = origin_idx
    median, scale = scale_at(data.values, t)
    scaled = (data.values[: t + 1] - median) / scale
    weights = mi_at(data, t)
    importance = np.where(data.future_mask, weights.mean(axis=0), -np.inf)
    if on("covariate_select"):
        cov = np.argsort(-importance, kind="stable")[: min(COVARIATE_COUNT, data.future_mask.sum())]
    else:
        cov = np.flatnonzero(data.future_mask)
    full_domain_median, full_domain_scale = scale_at(data.domain_values, t)
    full_domain_z = (
        (data.domain_values[: t + 1] - full_domain_median) / full_domain_scale
    ).clip(-DOMAIN_CLIP, DOMAIN_CLIP)
    ends, query_start, tier = retrieve(data, t, scaled, weights, cov, full_domain_z)

    domain_count = len(data.domain.columns)
    if tier.shock and on("dom_shock_trim"):
        domain_count = int(data.domain.columns.str.startswith("crack").sum())
    domain = data.domain_values[: t + 1, :domain_count]
    domain_median = full_domain_median[:domain_count]
    domain_scale = full_domain_scale[:domain_count]
    domain_z = full_domain_z[:, :domain_count]

    vol = data.aux["vol__OilComplex_LogMean"].to_numpy()
    amplitude = ((vol[t] + EPS) / (vol[ends] + EPS)).clip(
        AMP_RATIO_MIN,
        ONSET_AMP_RATIO_MAX if tier.onset_now and on("onset_amp_cap") else AMP_RATIO_MAX,
    )
    if not on("amp_ratio"):
        amplitude = np.ones(len(ends))
    # Only a live onset projects unconditionally; cooldowns must earn it via stress.
    gate = ramp(tier.stress, PROJECTION_STRESS_BAND)
    if not on("gate_stress"):
        gate = 1.0
    elif tier.onset_now and on("proj_onset"):
        gate = 1.0
    elif not tier.onset_now and not on("proj_stress"):
        gate = 0.0
    if not (on("projection") and on("retrieval")):
        gate = 0.0
    # Quiet origins keep covariates frozen; turbulent, unstressed ones let them revert.
    calm_strength = float(tier.turbulent and not tier.shock) * (
        1.0 - ramp(tier.stress, RETRIEVAL_STRESS_BAND)
    )
    if not on("cov_fade"):
        calm_strength = 0.0
    future_cov = scaled[t, cov] - fade(scaled[:, cov], calm_strength)
    if len(ends):
        future_cov = future_cov + gate * project(
            data.values[: t + 1, cov], ends, scale[cov], amplitude
        )
    assert np.isfinite(future_cov).all()
    # Domain levels fade only at turbulent origins; 4-week changes roll forward from the known past.
    future_domain = np.tile(domain_z[t], (HORIZON, 1))
    assert HORIZON <= CHANGE_WINDOW
    levels = np.arange(0, domain_count, 2 if on("dom_chg4") else 1)
    changes = levels + 1
    lagged = domain[t + np.arange(1, HORIZON + 1) - CHANGE_WINDOW][:, levels]
    if on("dom_chg4") and on("dom_chg_roll"):
        future_domain[:, changes] = (
            (domain[t, levels] - lagged - domain_median[changes]) / domain_scale[changes]
        ).clip(-DOMAIN_CLIP, DOMAIN_CLIP)
    if on("dom_fade"):
        future_domain[:, levels] -= fade(
            domain_z[:, levels], float(tier.turbulent) * (1.0 - gate)
        )
    if not on("cov_input"):
        cov, future_cov = cov[:0], future_cov[:, :0] if future_cov.ndim == 2 else np.zeros((HORIZON, 0))
    analog_rows = ends[:, None] + np.arange(1 - HISTORY, HORIZON + 1)
    rows = np.r_[analog_rows.ravel(), np.arange(query_start, t + 1)]
    steps = np.r_[
        np.tile(np.r_[np.zeros(HISTORY), np.arange(1, HORIZON + 1)], len(ends)),
        np.zeros(t - query_start + 1),
    ]
    dates = pd.date_range("2000-01-03", periods=len(rows) + HORIZON, freq="W-MON")
    columns = [
        *data.features.columns[cov],
        *data.domain.columns[:domain_count],
    ]

    def frame(dates, cov_values, domain_values, steps):
        result = pd.DataFrame(
            np.column_stack([cov_values, domain_values]), columns=columns
        )
        result.insert(0, "timestamp", dates)
        result.insert(0, "id", "oil_group")
        # Convex, so the steps stay distinct after Chronos-2's arcsinh scaling.
        if on("step_feat"):
            result["future_step_sq"] = np.square(steps / HORIZON)
        return result

    context = frame(
        dates[: len(rows)],
        scaled[rows][:, cov],
        domain_z[rows],
        steps,
    )
    for offset, name in enumerate(OIL_TARGETS):
        context.insert(2 + offset, name, data.price[rows, offset])
    future = frame(
        dates[len(rows) :],
        future_cov,
        future_domain,
        np.arange(1, HORIZON + 1),
    )
    return context, future


def main():
    global DATA
    started = time.time()
    raw, folds = load_data()
    df = causal_fill_numeric(raw, BASE)
    DATA = prepare(df)
    preds = run_origins(build_inputs, folds)
    finish(df, folds, preds, started)


if __name__ == "__main__":
    main()
