"""source_solution.py -> armed_solution.py: every mechanism ("arm") of node 252ba364 behind on("<arm>").
HARF_ABL_OFF=arm1,arm2 turns arms off; with nothing off the inputs and forecasts equal the source.
Each edit must match the source exactly once."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "source_solution.py").read_text()


def edit(old, new=""):
    global src
    assert src.count(old) == 1, (src.count(old), old)
    src = src.replace(old, new)


edit("from dataclasses import dataclass\nimport time\n", "from dataclasses import dataclass\nimport os\nimport time\n")
edit("HISTORY, VOL_WINDOW, CHANGE_WINDOW = 16, 8, 4\n", '''ARMS = (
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
''')
edit("DUBAI, OMAN, BRENT, WTI = OIL_TARGETS\n", '''DUBAI, OMAN, BRENT, WTI = OIL_TARGETS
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

''')
edit("    features: pd.DataFrame\n", "    features: pd.DataFrame\n    aux: pd.DataFrame\n")
edit("    return pd.DataFrame(features).replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)\n",
     '''    full = pd.DataFrame(features).replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    return full[[c for c in full.columns if not (feature_arms(c) & OFF)]], full[AUX]
''')
edit("    return pd.DataFrame(domain).fillna(0.0)\n", '''    frame = pd.DataFrame(domain).fillna(0.0)
    keep = [c for c in frame.columns
            if on("dom_crack" if c.startswith("crack") else "dom_calmspread") and (on("dom_chg4") or "chg4" not in c)]
    return frame[keep]
''')
edit("    features, domain = make_features(df, logs), make_domain(df)\n",
     "    (features, aux), domain = make_features(df, logs), make_domain(df)\n")
edit("    decay = POINT_DECAY ** np.arange(HISTORY - 1, -1, -1)\n",
     '    decay = POINT_DECAY ** np.arange(HISTORY - 1, -1, -1) if on("point_decay") else np.ones(HISTORY)\n')
edit('''    not_post_peak = features["drawdown8__Reversal__OilComplex"] >= 0.0
    onset = (vix_trigger | gulf_trigger) & not_post_peak
    regional_led = (onset & ~vix_trigger).to_numpy()
''', '''    if not on("onset_vix"):
        vix_trigger = vix_trigger & False
    if not on("onset_gulf"):
        gulf_trigger = gulf_trigger & False
    onset = vix_trigger | gulf_trigger
    if on("onset_post_peak"):
        onset = onset & (aux["drawdown8__Reversal__OilComplex"] >= 0.0)
    regional_led = (onset & ~vix_trigger).to_numpy()
''')
edit("        price.to_numpy(),\n        features,\n", "        price.to_numpy(),\n        features,\n        aux,\n")
edit('''    vol = data.features["vol__OilComplex_LogMean"].to_numpy()
    move = data.features["ret4__Reversal__OilComplex"].abs().to_numpy()
    stress = (
        0.40 * percentile(vol) + 0.30 * percentile(move) + 0.30 * percentile(amplitude)
    )
''', '''    vol = data.aux["vol__OilComplex_LogMean"].to_numpy()
    move = data.aux["ret4__Reversal__OilComplex"].abs().to_numpy()
    if on("stress_vol") and on("stress_move") and on("stress_amp"):
        stress = (
            0.40 * percentile(vol) + 0.30 * percentile(move) + 0.30 * percentile(amplitude)
        )
    else:  # the remaining components, weights rescaled to sum to 1
        parts = [(w, s) for arm, w, s in (("stress_vol", 0.40, vol), ("stress_move", 0.30, move),
                                          ("stress_amp", 0.30, amplitude)) if on(arm)]
        stress = sum(w * percentile(s) for w, s in parts) / sum(w for w, _ in parts)
''')
edit("    p_amp = max(percentile(log_sigma, VOL_WINDOW), percentile(data.jump, JUMP_WEEKS))\n",
     '''    p_amp = percentile(log_sigma, VOL_WINDOW)
    if on("jump_amp"):
        p_amp = max(p_amp, percentile(data.jump, JUMP_WEEKS))
''')
edit("        bool(data.onset[t - SHOCK_COOLDOWN : t + 1].any()),\n",
     '        bool(data.onset[t - (SHOCK_COOLDOWN if on("shock_cooldown") else 0) : t + 1].any()),\n')
edit('''    calmness = 1.0 - ramp(tier.stress, RETRIEVAL_STRESS_BAND)
    if tier.shock and calmness == 1.0:
        calmness = 0.0
''', '''    calmness = calmness_of(tier)
    if on("shock_forces_active") and tier.shock and calmness == 1.0:
        calmness = 0.0
''')
edit("def retrieve(data, t, scaled, weights, cov, domain_z):\n", '''def calmness_of(tier):
    if not on("calm_regime"):
        return 0.0
    if not on("calm_ramp"):  # a step at the band's middle
        return float(tier.stress < sum(RETRIEVAL_STRESS_BAND) / 2)
    return 1.0 - ramp(tier.stress, RETRIEVAL_STRESS_BAND)


def retrieve(data, t, scaled, weights, cov, domain_z):
''')
edit("    desired_history = CALM_HISTORY if calm else ACTIVE_HISTORY\n    query_size = HISTORY if tier.shock else desired_history\n",
     '''    desired_history = CALM_HISTORY if calm and on("calm_history") else ACTIVE_HISTORY
    query_size = HISTORY if tier.shock and on("shock_query16") else desired_history
''')
edit('''    query_start = t - query_size + 1

''', '''    query_start = t - query_size + 1
    if not on("retrieval"):
        return np.array([], dtype=int), query_start, tier

''')
edit('''    stack = tier.shock and not (fake_onset or observed_only)
''', '''    stack = (
        on("stack")
        and tier.shock
        and not ((fake_onset and on("stack_fake")) or (observed_only and on("stack_cooldown")))
    )
''')
edit('''    tail_weight = 1.0 if tier.onset_now else float(not tier.turbulent) * (
        1.0 - ramp(tier.stress, PROJECTION_STRESS_BAND)
    )
''', '''    tail_weight = 1.0
    if not tier.onset_now and on("tail_turbulent"):
        tail_weight *= float(not tier.turbulent)
    if not tier.onset_now and on("tail_ramp"):
        tail_weight *= 1.0 - ramp(tier.stress, PROJECTION_STRESS_BAND)
    if not on("future_tail"):
        tail_weight = 0.0
''')
edit("    short_shape = np.zeros(len(ends))\n", '''    short_shape = np.zeros(len(ends))
    if not on("mi_shape"):
        weights = np.ones((1, weights.shape[1]))
    elif not on("mi_per_target"):
        weights = weights.mean(axis=0, keepdims=True)
''')
edit("    shape = (1.0 - SHORT_SHAPE_WEIGHT) * shape + SHORT_SHAPE_WEIGHT * short_shape\n",
     '''    if on("short_shape"):
        shape = (1.0 - SHORT_SHAPE_WEIGHT) * shape + SHORT_SHAPE_WEIGHT * short_shape
''')
edit("    if observed_only or (data.regional_led[t] and p_amp >= PATH_RERANK_MIN_VOL):\n",
     '''    if (on("path_cooldown") and observed_only) or (
        on("path_regional") and data.regional_led[t] and p_amp >= PATH_RERANK_MIN_VOL
    ):
''')
edit('''        level = np.where(
            data.regional_led[t],
            data.price[: t + 1],
''', '''        level = np.where(
            data.regional_led[t] and on("path_usd"),
            data.price[: t + 1],
''')
edit("        shape -= 0.04 * price_gap ** (2.0 - calmness)\n", '''        if on("price_gap"):
            shape -= 0.04 * price_gap ** (2.0 - calmness if on("price_gap_power") else 1.0)
''')
edit("    pool = np.argsort(-shape, kind=\"stable\")[:POOL_SIZE]\n",
     '    pool = np.argsort(-shape, kind="stable")[: POOL_SIZE if on("pool") else len(shape)]\n')
edit("    score = shape[pool] - vol_gate * 0.12 * excess\n    if not tier.shock and calmness > 0.0:\n",
     '''    score = shape[pool] - (vol_gate * 0.12 * excess if on("vol_excess") else 0.0)
    if on("domain_match") and data.domain_match_mask.any() and not tier.shock and calmness > 0.0:
''')
edit("    weight = 0.5 * calmness * (1.0 - ramp(p_amp, VOL_MATCH_BAND))\n",
     '    weight = 0.5 * calmness * (1.0 - ramp(p_amp, VOL_MATCH_BAND)) if on("vol_match") else 0.0\n')
edit('''        dollar_vol = data.regional_vol[:, : t + 1] + np.log(data.price[: t + 1].clip(min=EPS))
''', '''        dollar_vol = data.regional_vol[:, : t + 1]
        if on("vol_match_dollar"):
            dollar_vol = dollar_vol + np.log(data.price[: t + 1].clip(min=EPS))
''')
edit("            -vol_distance - 0.5 * range_distance\n",
     '            -vol_distance - (0.5 * range_distance if on("vol_match_range") else 0.0)\n')
edit("        if stack or all(abs(end - other) >= HORIZON for other in picks):\n",
     '        if stack or not on("separation") or all(abs(end - other) >= HORIZON for other in picks):\n')
edit("    if calm and len(picks) > 1 and pick_scores[0] - pick_scores[1] > CALM_SECOND_MARGIN:\n        picks = picks[:1]\n",
     '''    if on("calm_dyn_k") and calm and len(picks) > 1 and (
        not on("calm_second") or pick_scores[0] - pick_scores[1] > CALM_SECOND_MARGIN
    ):
        picks = picks[:1]
''')
edit('''    cov = np.argsort(-importance, kind="stable")[:COVARIATE_COUNT]
''', '''    if on("covariate_select"):
        cov = np.argsort(-importance, kind="stable")[: min(COVARIATE_COUNT, data.future_mask.sum())]
    else:
        cov = np.flatnonzero(data.future_mask)
''')
edit('''    shock_count = 2 * len(CRACKS)
    domain_count = shock_count if tier.shock else len(data.domain.columns)
    domain = data.domain_values[: t + 1, :domain_count]
''', '''    domain_count = len(data.domain.columns)
    if tier.shock and on("dom_shock_trim"):
        domain_count = int(data.domain.columns.str.startswith("crack").sum())
    domain = data.domain_values[: t + 1, :domain_count]
''')
edit('''    vol = data.features["vol__OilComplex_LogMean"].to_numpy()
    amplitude = ((vol[t] + EPS) / (vol[ends] + EPS)).clip(
        AMP_RATIO_MIN, ONSET_AMP_RATIO_MAX if tier.onset_now else AMP_RATIO_MAX
    )
''', '''    vol = data.aux["vol__OilComplex_LogMean"].to_numpy()
    amplitude = ((vol[t] + EPS) / (vol[ends] + EPS)).clip(
        AMP_RATIO_MIN,
        ONSET_AMP_RATIO_MAX if tier.onset_now and on("onset_amp_cap") else AMP_RATIO_MAX,
    )
    if not on("amp_ratio"):
        amplitude = np.ones(len(ends))
''')
edit("    gate = 1.0 if tier.onset_now else ramp(tier.stress, PROJECTION_STRESS_BAND)\n",
     '''    gate = ramp(tier.stress, PROJECTION_STRESS_BAND)
    if not on("gate_stress"):
        gate = 1.0
    elif tier.onset_now and on("proj_onset"):
        gate = 1.0
    elif not tier.onset_now and not on("proj_stress"):
        gate = 0.0
    if not (on("projection") and on("retrieval")):
        gate = 0.0
''')
edit('''    calm_strength = float(tier.turbulent and not tier.shock) * (
        1.0 - ramp(tier.stress, RETRIEVAL_STRESS_BAND)
    )
''', '''    calm_strength = float(tier.turbulent and not tier.shock) * (
        1.0 - ramp(tier.stress, RETRIEVAL_STRESS_BAND)
    )
    if not on("cov_fade"):
        calm_strength = 0.0
''')
edit('''    future_cov = future_cov + gate * project(
        data.values[: t + 1, cov], ends, scale[cov], amplitude
    )
''', '''    if len(ends):
        future_cov = future_cov + gate * project(
            data.values[: t + 1, cov], ends, scale[cov], amplitude
        )
''')
edit('''    levels = np.arange(0, domain_count, 2)
    changes = levels + 1
    lagged = domain[t + np.arange(1, HORIZON + 1) - CHANGE_WINDOW][:, levels]
    future_domain[:, changes] = (
        (domain[t, levels] - lagged - domain_median[changes]) / domain_scale[changes]
    ).clip(-DOMAIN_CLIP, DOMAIN_CLIP)
    future_domain[:, levels] -= fade(
        domain_z[:, levels], float(tier.turbulent) * (1.0 - gate)
    )
''', '''    levels = np.arange(0, domain_count, 2 if on("dom_chg4") else 1)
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
''')
edit('''        result["future_step_sq"] = np.square(steps / HORIZON)
''', '''        if on("step_feat"):
            result["future_step_sq"] = np.square(steps / HORIZON)
''')
edit("    analog_rows = ends[:, None] + np.arange(1 - HISTORY, HORIZON + 1)\n",
     "    analog_rows = ends[:, None] + np.arange(1 - HISTORY, HORIZON + 1)\n")
(HERE / "armed_solution.py").write_text(src)
print("armed_solution.py written", src.count('on("'))
