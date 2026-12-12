"""Search for the smallest arm set within tolerance (pre-2023 origins only; acceptance = ablate.ok).

    search.py backward <name> [arm,arm,...]   remove from the full node (or from an already reduced set) until nothing passes
    search.py forward <name>                  add to the bare skeleton until it passes, then strip backward
Every round runs all single arms and groups against the current set, then growing prefixes of the passing ones jointly.
"""
import json
import sys

import ablate as A

ARMS = A.arms()
# rough statements saved by an arm; only orders candidates (the final choice counts the cleaned code)
COST = dict(feat_ret=2, complex_return=2, oil_spread=3, reversal=2, gulf_surge=4, dom_crack=4, dom_calmspread=3,
            dom_chg4=4, dom_shock_trim=2, dom_chg_roll=2, onset_vix=2, onset_gulf=4, calm_regime=8, shock_forces_active=2,
            jump_amp=2, retrieval=60, mi_shape=3, mi_per_target=2, future_tail=3, short_shape=9, path_cooldown=3,
            path_regional=3, price_gap=4, vol_excess=5, domain_match=4, vol_match=6, stack=2, calm_dyn_k=3,
            calm_second=2, projection=8, amp_ratio=2, cov_fade=4, cov_input=10, step_feat=4)
PATHS = ("path_cooldown", "path_regional", "path_usd")
STACK = ("stack", "stack_fake", "stack_cooldown")
VOLM = ("vol_match", "vol_match_dollar", "vol_match_range")
TAIL = ("future_tail", "tail_turbulent", "tail_ramp")
DOM = ("dom_crack", "dom_calmspread", "dom_chg4", "dom_shock_trim", "dom_chg_roll", "dom_fade", "domain_match")
REV = ("rev_ret4", "rev_ret8", "rev_accel", "rev_dd8", "rev_dd16", "reversal", "gulf_surge")
CALM = ("calm_regime", "calm_ramp", "vol_excess", "domain_match", *VOLM, "calm_dyn_k", "calm_second", "calm_history",
        "price_gap_power", "cov_fade", "shock_forces_active")
SHOCK = ("onset_vix", "onset_gulf", "onset_post_peak", "shock_cooldown", "shock_forces_active", "shock_query16",
         *PATHS, *STACK, "proj_onset", "onset_amp_cap", "dom_shock_trim")
PROJ = ("projection", "proj_onset", "proj_stress", "gate_stress", "amp_ratio", "onset_amp_cap")
GROUPS = [PATHS, STACK, VOLM, TAIL, DOM, REV, CALM, SHOCK, PROJ, ("tail_turbulent", "dom_fade", "cov_fade"),
          ("dom_fade", "cov_fade"), ("tail_turbulent", "tail_ramp"), ("onset_gulf", "path_regional", "path_usd"),
          ("stress_move", "stress_amp"), ("base_epu", "base_gpr", "base_n10d"), ("base_epu", "base_vix", "base_gpr", "base_n10d"),
          ("complex_level", "complex_return"), ("oil_rel_log", "oil_rel_ret"), ("oil_rel_log", "oil_rel_ret", "oil_spread"),
          ("oil_rel_log", "oil_rel_ret", "oil_spread", "complex_level", "complex_return"), ("reversal", "gulf_surge"),
          ("rev_ret4", "rev_accel"), ("rev_ret8", "rev_accel"), ("rev_ret4", "rev_ret8", "rev_accel"), ("rev_dd8", "rev_dd16"),
          ("mi_shape", "covariate_select"), ("cov_input", "covariate_select", "cov_fade", *PROJ), ("vol_excess", "domain_match"),
          ("vol_excess", "domain_match", *VOLM), ("calm_dyn_k", "calm_second"), ("pool", "vol_excess"),
          ("calm_history", "shock_query16"), ("dom_crack", "dom_shock_trim"), ("dom_chg4", "dom_chg_roll"),
          ("onset_vix", "onset_gulf", "onset_post_peak", "shock_cooldown"), ("price_gap", "price_gap_power"),
          ("retrieval", *PROJ, *PATHS, *STACK, *VOLM, *TAIL, *CALM, "mi_shape", "mi_per_target", "point_decay", "short_shape",
           "price_gap", "pool", "separation")]
assert all(a in ARMS for g in GROUPS for a in g), [a for g in GROUPS for a in g if a not in ARMS]


def worst(r):
    return 9.9 if r is None else max(A.rel(r)[k] for k in ("a", "b", "vol"))


def cost(c):
    return sum(COST.get(a, 1) for a in c)


def backward(off, name):
    off, rnd, trail, last, full = set(off), 0, [], {}, True
    while True:
        rnd += 1
        cands, seen = [], set()
        for c in [(a,) for a in ARMS if a not in off] + [tuple(a for a in g if a not in off) for g in GROUPS]:
            if c and frozenset(c) not in seen:
                seen.add(frozenset(c))
                cands.append(c)
        if not full:  # candidates far off last time wait for the closing full round
            cands = [c for c in cands if last.get(frozenset(c), 0.0) <= 0.04]
        res = A.run_many([off | set(c) for c in cands])
        last.update({frozenset(c): worst(r) for c, r in zip(cands, res)})
        passing = sorted(((worst(r) - 0.0004 * min(cost(c), 25), c) for c, r in zip(cands, res) if A.ok(r)))
        A.log(f"{name} r{rnd}: {len(off)} off, {len(passing)}/{len(cands)} candidates pass")
        if not passing:
            if full:
                break
            full = True
            continue
        full = False
        prefixes, cur = [], set(off)
        for n, (_, c) in enumerate(passing, 1):
            cur = cur | set(c)
            if n in (1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 32, 40, 50):
                prefixes.append(set(cur))
        biggest = [(tuple(c), off | set(c)) for _, c in sorted(passing, key=lambda x: -len(x[1]))[:3]]
        joint = prefixes + [p for _, p in biggest]
        good = [(len(p), -worst(r), sorted(p)) for p, r in zip(joint, A.run_many(joint)) if A.ok(r)]
        size, w, best = max(good)
        added = sorted(set(best) - off)
        off = set(best)
        trail.append(dict(round=rnd, removed=added, n_off=size, worst=-w))
        A.log(f"{name} r{rnd}: -> {size} off (worst {-w:+.3%}); removed {added}")
        (A.RES / f"search_{name}.json").write_text(json.dumps(dict(off=sorted(off), trail=trail), indent=1))
    r = A.run(off)
    (A.RES / f"search_{name}.json").write_text(json.dumps(dict(off=sorted(off), trail=trail, rel=A.rel(r), done=True), indent=1))
    A.log(f"{name} DONE: {len(off)}/{len(ARMS)} off, kept {[a for a in ARMS if a not in off]}, rel {A.rel(r)}")
    return off


SKELETON = {"retrieval", "separation", "feat_ret", "feat_z", "base_oil", "complex_level", "cov_input", "onset_vix", "stress_vol"}


def forward(name):
    on, rnd = set(SKELETON), 0
    r = A.run(set(ARMS) - on)
    A.log(f"{name} skeleton {sorted(on)}: worst {worst(r):+.2%}")
    cur = worst(r)
    while not A.ok(r):
        rnd += 1
        cands, seen = [], set()
        for c in [(a,) for a in ARMS if a not in on] + [tuple(a for a in g if a not in on) for g in GROUPS]:
            if c and frozenset(c) not in seen:
                seen.add(frozenset(c))
                cands.append(c)
        res = A.run_many([set(ARMS) - on - set(c) for c in cands])
        good = sorted((worst(x) + 0.0005 * len(c), c) for c, x in zip(cands, res) if worst(x) < cur - 1e-9)
        if not good:
            A.log(f"{name}: stuck at {cur:+.2%} with {sorted(on)}")
            return None
        joint, acc = [], set()
        for n, (_, c) in enumerate(good[:8], 1):
            acc = acc | set(c)
            joint.append(set(acc))
        jr = A.run_many([set(ARMS) - on - j for j in joint])
        w, _, add, r = min(((worst(x) + 0.0005 * len(j), n, j, x) for n, (j, x) in enumerate(zip(joint, jr))),
                           key=lambda z: z[:2])
        on |= add
        cur = worst(r)
        A.log(f"{name} r{rnd}: +{sorted(add)} -> worst {cur:+.2%}, {len(on)} on")
    off = set(ARMS) - on
    (A.RES / f"search_{name}_passed.json").write_text(json.dumps(dict(off=sorted(off), on=sorted(on)), indent=1))
    A.log(f"{name}: passes with {len(on)} arms on: {sorted(on)}")
    return backward(off, name)


if __name__ == "__main__":
    if sys.argv[1] == "backward":
        backward(set(filter(None, (sys.argv[3] if len(sys.argv) > 3 else "").split(","))), sys.argv[2])
    else:
        forward(sys.argv[2])
