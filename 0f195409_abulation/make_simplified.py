"""source_solution.py -> simplified_solution.py: deletes the code of the arms greedy removed. Each edit must match
the source exactly once, so a change in the source or a stale edit fails instead of being skipped."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "source_solution.py").read_text()


def edit(old, new=""):
    global src
    assert src.count(old) == 1, (src.count(old), old)
    src = src.replace(old, new)


# --- constants
edit("ANALOG_WEIGHT_TEMP = 1.0\n")                                    # softmax_w
edit("CALM_MAX_K = 2\n")                                              # calm_k
edit("DOMAIN_CLIP, DELTA_CLIP, CONSENSUS_PRIOR = 6.0, 6.0, 0.25\n", "DOMAIN_CLIP = 6.0\n")  # delta_clip, consensus
edit("CRUDE_WEIGHTS = np.array([1.5, 1.5, 1.0, 1.0])\n")              # crude_weights
edit("SHOCK_VOL = (OVX,)\n")                                          # dom_ovx

# --- Prepared / Tier
edit("    held_values: np.ndarray\n")                                 # held_anchor
edit("        make_held_values(df, features),\n")
a, b = src.index("def make_held_values("), src.index("def make_domain(")
src = src[:a] + src[b:]
edit('    for name in SHOCK_VOL:\n        pair("ovx", name, np.log(positive(df[name])).ffill())\n')  # dom_ovx

# --- prepare
edit(" * np.sqrt(CRUDE_WEIGHTS)\n", "\n")                             # crude_weights
edit("    paths = (log_values[lagged] - log_values[:, None, :])\n",
     "    paths = (log_values[lagged] - log_values[:, None, :]).reshape(len(df), -1)\n")
edit("    paths = np.column_stack([paths.reshape(len(df), -1), gulf_spread])\n")  # paths_gulf_col
edit('        domain.columns.str.startswith(("crack", "mmnet", "ovx", "calmspread")),\n',
     '        domain.columns.str.startswith(("crack", "mmnet", "calmspread")),\n')
edit("""    assert int(domain_match_mask.sum()) == 2 * (
        len(CRACKS) + len(MARKETS) + len(SHOCK_VOL) + 3
    )
""")

# --- retrieve
edit("    count = CALM_MAX_K if calm else ACTIVE_K\n")                # calm_k
edit("            if len(picks) == count:\n", "            if len(picks) == ACTIVE_K:\n")
edit("""    crude_weights = CRUDE_WEIGHTS / CRUDE_WEIGHTS.sum()
    log_sigma = data.regional_vol[0, : t + 1] @ crude_weights
""", "    log_sigma = data.regional_vol[0, : t + 1].mean(axis=1)\n")    # crude_weights
edit("        vol_distance, range_distance = gap @ crude_weights\n",
     "        vol_distance, range_distance = gap.mean(axis=2)\n")
edit("""    if not tier.shock and calm:
        analog_tail = data.price[candidates + HORIZON].clip(min=EPS)
        query_prior = data.price[query_start - 1].clip(min=EPS)
        price_gap = np.abs(np.log(analog_tail / query_prior)).mean(axis=1)
    else:
        price_level = data.price[: t + 1].mean(axis=1)
        price_gap = np.abs(
            np.log((price_level[candidates] + EPS) / (price_level[t] + EPS))
        )
    price_gap = price_gap.clip(max=1.5)
""", """    price_level = data.price[: t + 1].mean(axis=1)
    price_gap = np.abs(
        np.log((price_level[candidates] + EPS) / (price_level[t] + EPS))
    ).clip(max=1.5)
""")                                                                  # price_gap_calm_form
edit("        picks, pick_scores = picks[:1], pick_scores[:1]\n", "        picks = picks[:1]\n")
edit("""    s = np.array(pick_scores, dtype=float)
    analog_w = np.exp((s - s.max()) / ANALOG_WEIGHT_TEMP)
    analog_w /= analog_w.sum()
    assert np.isfinite(analog_w).all()
    return analogs, query_start, tier, analog_w
""", "    return analogs, query_start, tier\n")                         # softmax_w

# --- project (one caller left once the domain projection is gone)
a, b = src.index("def project("), src.index("def build_inputs(")
src = src[:a] + '''def project(values, ends, scale, amplitude):
    """Mean of the analogs' volatility-scaled changes over the next HORIZON weeks."""
    steps = np.arange(1, HORIZON + 1)
    change = values[ends[:, None] + steps] - values[ends, None]
    return (change / scale * amplitude[:, None, None]).mean(axis=0)


''' + src[b:]

# --- build_inputs
edit("    ends, query_start, tier, analog_w = retrieve(\n", "    ends, query_start, tier = retrieve(\n")
edit("    pair_count = len(CRACKS) + len(MARKETS) + len(SHOCK_VOL)\n"
     "    domain_count = 2 * pair_count if tier.shock else len(data.domain.columns)\n",
     "    shock_count = 2 * (len(CRACKS) + len(MARKETS))\n"
     "    domain_count = shock_count if tier.shock else len(data.domain.columns)\n")
a = src.index("    # Below full gate, anchor on covariates implied by flat non-crude levels.\n")
b = src.index("    analog_rows = ends[:, None]")
src = src[:a] + '''    future_cov = scaled[t, cov] + gate * project(
        data.values[: t + 1, cov], ends, scale[cov], amplitude
    )
    assert np.isfinite(future_cov).all()
    # Domain levels stay at t; their 4-week changes roll forward against the known past.
    future_domain = np.tile(domain_z[t], (HORIZON, 1))
    assert HORIZON <= CHANGE_WINDOW
    levels = np.arange(0, domain_count, 2)
    changes = levels + 1
    lagged = domain[t + np.arange(1, HORIZON + 1) - CHANGE_WINDOW][:, levels]
    future_domain[:, changes] = (
        (domain[t, levels] - lagged - domain_median[changes]) / domain_scale[changes]
    ).clip(-DOMAIN_CLIP, DOMAIN_CLIP)
''' + src[b:]

# --- dead leftovers: domain_z is always passed
edit("def retrieve(data, t, scaled, weights, cov, domain_z=None):\n", "def retrieve(data, t, scaled, weights, cov, domain_z):\n")
edit("    if domain_z is not None and not tier.shock and calmness > 0.0:\n", "    if not tier.shock and calmness > 0.0:\n")
edit("        data, t, scaled, weights, cov, domain_z=full_domain_z\n", "        data, t, scaled, weights, cov, full_domain_z\n")

# --- main
edit("[*BASE, *CRACKS, *SHOCK_VOL, *BALANCE, *positions]", "[*BASE, *CRACKS, OVX, *BALANCE, *positions]")

(HERE / "simplified_solution.py").write_text(src)
compile(src, "simplified_solution.py", "exec")
print("written", len(src.splitlines()), "lines")
