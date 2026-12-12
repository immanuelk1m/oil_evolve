from dataclasses import dataclass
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

HISTORY, VOL_WINDOW, CHANGE_WINDOW = 16, 8, 4
CALM_HISTORY, ACTIVE_HISTORY = 48, 32
POOL_SIZE, ACTIVE_K, COVARIATE_COUNT = 32, 3, 24
POINT_DECAY, MI_BINS, ROBUST_WINDOW = 0.96, 8, 26
RETRIEVAL_STRESS_BAND = (0.65, 0.78)
VOL_EXCESS_BAND = (0.50, 0.80)
VOL_MATCH_BAND = (0.40, 0.70)
PATH_RERANK_MIN_VOL = 0.70
ANALOG_WEIGHT_TEMP = 1.0
SHORT_HISTORY = 6
SHORT_SHAPE_WEIGHT = 0.20
CALM_MAX_K = 2
CALM_SECOND_MARGIN = 0.01
DOMAIN_MATCH_WEIGHT = 0.015
DOMAIN_GAP_CLIP = 2.5
COOLDOWN_PATH_RANK_WEIGHT = 0.5
REGIONAL_PATH_RANK_WEIGHT = 0.5
GULF_ONSET_PCT = 0.90
PROJECTION_STRESS_BAND = (0.82, 0.94)
SHOCK_COOLDOWN, JUMP_WEEKS = 4, 2
STRESS_FEATURE_CLIP = 6.0
DOMAIN_CLIP, DELTA_CLIP, CONSENSUS_PRIOR = 6.0, 6.0, 0.25
# Caps on the query/analog volatility ratio that scales projected covariate deltas.
AMP_RATIO_MIN, AMP_RATIO_MAX = 0.25, 1.0
ONSET_AMP_RATIO_MAX = 1.5
CRUDE_WEIGHTS = np.array([1.5, 1.5, 1.0, 1.0])
OVX = "Idx_OVX"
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
    "Com_Petronet_Diesel_0_05pct",
    "Com_Petronet_Gasoline_95RON",
    "Com_Petronet_HSFO_380cst_3_5pct",
]
MARKETS = ("Brent", "WTI")
SHOCK_VOL = (OVX,)
BALANCE = [
    "Com_Cushing_Inv_lag1",
    "Com_USCrude_Inv_ExSPR_lag1",
    "Com_RefUtil_lag1",
    "Com_Distillate_Inv_lag1",
    "Com_Gasoline_Inv_lag1",
    "Com_BloombergCommodity_BCOM",
    "Com_LMEX",
    "Bonds_MOVE",
]
DUBAI, OMAN, BRENT, WTI = OIL_TARGETS


@dataclass
class Prepared:
    price: np.ndarray
    features: pd.DataFrame
    values: np.ndarray
    held_values: np.ndarray
    domain: pd.DataFrame
    domain_values: np.ndarray
    spot_feature: np.ndarray
    future_mask: np.ndarray
    point_weights: np.ndarray
    crude_vol: np.ndarray
    regional_vol: np.ndarray
    jump: np.ndarray
    paths: np.ndarray
    onset: np.ndarray
    regional_led: np.ndarray
    domain_match_mask: np.ndarray


@dataclass(frozen=True)
class Tier:
    shock: bool
    onset_now: bool
    stress: float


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
    return pd.DataFrame(features).replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)


def make_held_values(df, features):
    """Feature rows for t + 1..t + HORIZON with non-crude BASE levels held flat at t.

    Only their returns and slopes roll forward; everything else stays frozen so that
    covariates never carry a persistence forecast of the crude targets.
    """
    assert HORIZON <= CHANGE_WINDOW
    held = np.repeat(features.to_numpy()[None], HORIZON, axis=0)
    for name in BASE:
        if name in OIL_TARGETS:
            continue
        held[:, :, features.columns.get_loc(f"ret__{name}")] = 0.0
        slope = features.columns.get_loc(f"slope__{name}")
        for step in range(1, HORIZON + 1):
            change = df[name].diff(CHANGE_WINDOW - step).fillna(0.0)
            held[step - 1, :, slope] = change.to_numpy() / CHANGE_WINDOW
    assert np.isfinite(held).all()
    return held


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
    for market in MARKETS:
        long, short = (df[f"Com_{market}_MM_{side}_lag1"] for side in ("Long", "Short"))
        pair("mmnet", market, ((long - short) / positive(long + short)).ffill())
    for name in SHOCK_VOL:
        pair("ovx", name, np.log(positive(df[name])).ffill())
    for name in BALANCE:
        pair("calm", name, np.log(positive(df[name])).ffill())
    for left, right in [(DUBAI, BRENT), (OMAN, DUBAI), (BRENT, WTI)]:
        pair(
            "calmspread",
            f"{left}__{right}",
            np.log(positive(df[left]) / positive(df[right])).ffill(),
        )
    return pd.DataFrame(domain).fillna(0.0)


def prepare(df):
    price = df[OIL_TARGETS]
    logs = np.log(price.clip(lower=EPS))
    features, domain = make_features(df, logs), make_domain(df)
    spot_feature = features.columns.str.split("__", n=1).str[1].to_numpy()
    future_mask = ~np.isin(spot_feature, OIL_TARGETS)
    decay = POINT_DECAY ** np.arange(HISTORY - 1, -1, -1)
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
    log_values = logs.to_numpy()
    lagged = np.maximum(np.arange(len(df))[:, None] - np.arange(1, VOL_WINDOW + 1), 0)
    paths = (log_values[lagged] - log_values[:, None, :]) * np.sqrt(CRUDE_WEIGHTS)
    gulf_spread = logs[[DUBAI, OMAN]].sub(logs[BRENT], axis=0).diff(CHANGE_WINDOW)
    paths = np.column_stack([paths.reshape(len(df), -1), gulf_spread])
    ovx_trigger = df[OVX] >= df[OVX].rolling(VOL_WINDOW).max()
    gulf_surge = gulf_spread.max(axis=1)
    gulf_trigger = gulf_surge >= gulf_surge.expanding(min_periods=VOL_WINDOW).quantile(
        GULF_ONSET_PCT
    )
    not_post_peak = features["drawdown8__Reversal__OilComplex"] >= 0.0
    onset = (ovx_trigger | gulf_trigger) & not_post_peak
    regional_led = (onset & ~ovx_trigger).to_numpy()
    # Stationary oil-market structure only; excludes secular/seasonal BALANCE columns.
    domain_match_mask = np.asarray(
        domain.columns.str.startswith(("crack", "mmnet", "ovx", "calmspread")),
        dtype=bool,
    )
    assert int(domain_match_mask.sum()) == 2 * (
        len(CRACKS) + len(MARKETS) + len(SHOCK_VOL) + 3
    )
    return Prepared(
        price.to_numpy(),
        features,
        features.to_numpy(),
        make_held_values(df, features),
        domain,
        domain.to_numpy(),
        spot_feature,
        future_mask,
        weights,
        crude_vol,
        regional_vol,
        jump,
        paths,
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


def retrieve(data, t, scaled, weights, cov, domain_z=None):
    def percentile(series, start=0):
        return np.mean(series[start : t + 1] <= series[t])

    amplitude = np.linalg.norm(
        scaled[:, cov].clip(-STRESS_FEATURE_CLIP, STRESS_FEATURE_CLIP), axis=1
    )
    vol = data.features["vol__OilComplex_LogMean"].to_numpy()
    move = data.features["ret4__Reversal__OilComplex"].abs().to_numpy()
    stress = (
        0.40 * percentile(vol) + 0.30 * percentile(move) + 0.30 * percentile(amplitude)
    )
    tier = Tier(
        bool(data.onset[t - SHOCK_COOLDOWN : t + 1].any()), bool(data.onset[t]), stress
    )
    calmness = 1.0 - ramp(tier.stress, RETRIEVAL_STRESS_BAND)
    if tier.shock and calmness == 1.0:
        calmness = 0.0
    calm = calmness == 1.0
    count = CALM_MAX_K if calm else ACTIVE_K
    desired_history = CALM_HISTORY if calm else ACTIVE_HISTORY
    query_size = HISTORY if tier.shock else desired_history
    query_start = t - query_size + 1

    starts = np.arange(query_start - HISTORY - HORIZON + 1)
    ends = starts + HISTORY - 1
    episodes = scaled[starts[:, None] + np.arange(HISTORY + HORIZON)]
    tail = np.where(data.future_mask, scaled[t], 0.0)
    query = np.vstack([scaled[t - HISTORY + 1 : t + 1], np.tile(tail, (HORIZON, 1))])
    crude_weights = CRUDE_WEIGHTS / CRUDE_WEIGHTS.sum()
    log_sigma = data.regional_vol[0, : t + 1] @ crude_weights
    p_amp = max(percentile(log_sigma, VOL_WINDOW), percentile(data.jump, JUMP_WEEKS))
    # High-vol cooldowns match observed history only; a frozen tail penalises reversals.
    observed_only = tier.shock and not tier.onset_now and p_amp >= PATH_RERANK_MIN_VOL
    shape_slice = slice(HISTORY if observed_only else HISTORY + HORIZON)
    shape_episodes, shape_query = episodes[:, shape_slice], query[shape_slice]
    shape = np.zeros(len(ends))
    short_slice = slice(HISTORY - SHORT_HISTORY, HISTORY)
    short_episodes = episodes[:, short_slice]
    short_query = query[short_slice]
    short_shape = np.zeros(len(ends))
    for mi in weights:
        point_weight = np.sqrt(data.point_weights * mi)
        shape_pw = point_weight[shape_slice]
        reference = (shape_query * shape_pw).ravel()
        flat = (shape_episodes * shape_pw).reshape(len(ends), -1)
        norm = np.linalg.norm(flat, axis=1) * np.linalg.norm(reference)
        shape += (flat @ reference) / (norm + EPS)
        short_pw = point_weight[short_slice]
        short_ref = (short_query * short_pw).ravel()
        short_flat = (short_episodes * short_pw).reshape(len(ends), -1)
        short_norm = np.linalg.norm(short_flat, axis=1) * np.linalg.norm(short_ref)
        short_shape += (short_flat @ short_ref) / (short_norm + EPS)
    shape /= len(weights)
    short_shape /= len(weights)
    shape = (1.0 - SHORT_SHAPE_WEIGHT) * shape + SHORT_SHAPE_WEIGHT * short_shape

    if tier.shock and not tier.onset_now:
        path_w = COOLDOWN_PATH_RANK_WEIGHT
    elif data.regional_led[t]:
        path_w = REGIONAL_PATH_RANK_WEIGHT
    else:
        path_w = 0.0
    if path_w > 0.0 and p_amp >= PATH_RERANK_MIN_VOL:
        gap = np.linalg.norm(data.paths[ends] - data.paths[t], axis=1)
        shape = (1.0 - path_w) * rank(shape) + path_w * rank(-gap)
    pool = np.argsort(-shape, kind="stable")[:POOL_SIZE]
    candidates = ends[pool]

    recent_vol = data.crude_vol
    vol_gate = calmness * (
        1.0 - ramp(percentile(recent_vol[0], VOL_WINDOW - 1), VOL_EXCESS_BAND)
    )
    ratio = (recent_vol[:, candidates] + EPS) / (recent_vol[:, [t]] + EPS)
    excess = (np.log(ratio) - np.log(1.25)).clip(0.0, 2.0).mean(axis=0)
    if not tier.shock and calm:
        analog_tail = data.price[candidates + HORIZON].clip(min=EPS)
        query_prior = data.price[query_start - 1].clip(min=EPS)
        price_gap = np.abs(np.log(analog_tail / query_prior)).mean(axis=1)
    else:
        price_level = data.price[: t + 1].mean(axis=1)
        price_gap = np.abs(
            np.log((price_level[candidates] + EPS) / (price_level[t] + EPS))
        )
    price_gap = price_gap.clip(max=1.5)
    score = shape[pool] - vol_gate * 0.12 * excess - calmness * 0.04 * price_gap
    if domain_z is not None and not tier.shock and calmness > 0.0:
        active_domain = domain_z[:, data.domain_match_mask]
        domain_gap = (
            np.abs(active_domain[candidates] - active_domain[t])
            .clip(max=DOMAIN_GAP_CLIP)
            .mean(axis=1)
        )
        assert np.isfinite(domain_gap).all()
        score = score - calmness * DOMAIN_MATCH_WEIGHT * domain_gap

    weight = 0.5 * calmness * (1.0 - ramp(p_amp, VOL_MATCH_BAND))
    if weight > 0.0:
        gap = np.abs(data.regional_vol[:, candidates] - data.regional_vol[:, [t]])
        vol_distance, range_distance = gap @ crude_weights
        score = (1.0 - weight) * rank(score) + weight * rank(
            -vol_distance - 0.5 * range_distance
        )
    order = np.argsort(-score, kind="stable")
    picks, pick_scores = [], []
    for pos in order:
        end = candidates[pos]
        if tier.shock or all(abs(end - other) >= HORIZON for other in picks):
            picks.append(end)
            pick_scores.append(score[pos])
            if len(picks) == count:
                break
    # Calm dynamic K: keep a second distinct analog only on a near-tie.
    if calm and len(picks) > 1 and pick_scores[0] - pick_scores[1] > CALM_SECOND_MARGIN:
        picks, pick_scores = picks[:1], pick_scores[:1]
    analogs = np.array(picks, dtype=int)
    assert len(analogs) and (analogs + HORIZON < query_start).all()
    s = np.array(pick_scores, dtype=float)
    analog_w = np.exp((s - s.max()) / ANALOG_WEIGHT_TEMP)
    analog_w /= analog_w.sum()
    assert np.isfinite(analog_w).all()
    return analogs, query_start, tier, analog_w


def project(values, ends, scale, amplitude, analog_w):
    steps = np.arange(1, HORIZON + 1)
    change = values[ends[:, None] + steps] - values[ends, None]
    delta = (change / scale * amplitude[:, None, :]).clip(-DELTA_CLIP, DELTA_CLIP)
    mean = np.tensordot(analog_w, delta, axes=1)
    variance = np.tensordot(analog_w, (delta - mean) ** 2, axes=1)
    return mean * (mean**2 / (mean**2 + variance + CONSENSUS_PRIOR))


def build_inputs(origin_idx):
    data = DATA
    assert data is not None
    t = origin_idx
    median, scale = scale_at(data.values, t)
    scaled = (data.values[: t + 1] - median) / scale
    weights = mi_at(data, t)
    importance = np.where(data.future_mask, weights.mean(axis=0), -np.inf)
    cov = np.argsort(-importance, kind="stable")[:COVARIATE_COUNT]
    full_domain_median, full_domain_scale = scale_at(data.domain_values, t)
    full_domain_z = (
        (data.domain_values[: t + 1] - full_domain_median) / full_domain_scale
    ).clip(-DOMAIN_CLIP, DOMAIN_CLIP)
    ends, query_start, tier, analog_w = retrieve(
        data, t, scaled, weights, cov, domain_z=full_domain_z
    )

    pair_count = len(CRACKS) + len(MARKETS) + len(SHOCK_VOL)
    domain_count = 2 * pair_count if tier.shock else len(data.domain.columns)
    domain = data.domain_values[: t + 1, :domain_count]
    domain_median = full_domain_median[:domain_count]
    domain_scale = full_domain_scale[:domain_count]
    domain_z = full_domain_z[:, :domain_count]

    vol = data.features["vol__OilComplex_LogMean"].to_numpy()
    amplitude = (vol[t] / (vol[ends] + EPS)).clip(
        AMP_RATIO_MIN, ONSET_AMP_RATIO_MAX if tier.onset_now else AMP_RATIO_MAX
    )
    # Only a live onset projects unconditionally; cooldowns must earn it via stress.
    gate = 1.0 if tier.onset_now else ramp(tier.stress, PROJECTION_STRESS_BAND)
    # Below full gate, anchor on covariates implied by flat non-crude levels.
    held = (data.held_values[:, t][:, cov] - median[cov]) / scale[cov]
    anchor = gate * scaled[t, cov] + (1.0 - gate) * held
    future_cov = anchor + gate * project(
        data.values[: t + 1, cov],
        ends,
        scale[cov],
        amplitude[:, None],
        analog_w,
    )
    assert np.isfinite(future_cov).all()
    future_domain = np.tile(domain_z[t], (HORIZON, 1))
    assert HORIZON <= CHANGE_WINDOW
    if tier.shock:
        levels = np.arange(0, 2 * pair_count, 2)
        changes = levels + 1
        delta = project(
            domain[:, levels], ends, domain_scale[levels], amplitude[:, None], analog_w
        )
        projected = (domain_z[t, levels] + gate * delta).clip(-DOMAIN_CLIP, DOMAIN_CLIP)
        implied = projected * domain_scale[levels] + domain_median[levels]
        lagged = domain[t + np.arange(1, HORIZON + 1) - CHANGE_WINDOW][:, levels]
        future_domain[:, levels] = projected
        future_domain[:, changes] = (
            (implied - lagged - domain_median[changes]) / domain_scale[changes]
        ).clip(-DOMAIN_CLIP, DOMAIN_CLIP)
    else:
        assert domain_count % 2 == 0
        levels = np.arange(0, domain_count, 2)
        changes = levels + 1
        domain_columns = data.domain.columns[:domain_count]
        assert all(
            level.startswith(("crack__", "mmnet__", "ovx__", "calm__", "calmspread__"))
            and change == level.replace("__", "chg4__", 1)
            for level, change in zip(domain_columns[levels], domain_columns[changes])
        )
        lag_rows = t + np.arange(1, HORIZON + 1) - CHANGE_WINDOW
        assert 0 <= lag_rows[0] <= lag_rows[-1] <= t
        lagged = domain[lag_rows][:, levels]
        future_domain[:, changes] = (
            (domain[t, levels] - lagged - domain_median[changes])
            / domain_scale[changes]
        ).clip(-DOMAIN_CLIP, DOMAIN_CLIP)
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
        result["future_step_frac"] = steps / HORIZON
        result["terminal_step"] = (steps == HORIZON).astype(float)
        return result

    context = frame(dates[: len(rows)], scaled[rows][:, cov], domain_z[rows], steps)
    for offset, name in enumerate(OIL_TARGETS):
        context.insert(2 + offset, name, data.price[rows, offset])
    future = frame(
        dates[len(rows) :], future_cov, future_domain, np.arange(1, HORIZON + 1)
    )
    return context, future


def main():
    global DATA
    started = time.time()
    raw, folds = load_data()
    positions = [
        f"Com_{market}_MM_{side}_lag1"
        for market in MARKETS
        for side in ("Long", "Short")
    ]
    df = causal_fill_numeric(raw, [*BASE, *CRACKS, *SHOCK_VOL, *BALANCE, *positions])
    DATA = prepare(df)
    preds = run_origins(build_inputs, folds)
    finish(df, folds, preds, started)


if __name__ == "__main__":
    main()
