"""Adoption gate: only clear improvements, or removals that lose nothing, replace the champion. No GPU, no LLM."""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import ablation_gate as G
from engine.search_node import Journal, SearchNode
from harf_runtime import constants as C
from utils.metric import MetricValue, WorstMetricValue

N = 40
BIG, SMALL = (100, 10, 5), (90, 10, 5)


def _grid(n=N):
    dates = pd.date_range("2021-12-13", periods=n, freq="7D").strftime("%Y-%m-%d")
    idx = pd.MultiIndex.from_product([dates, C.OIL_TARGETS, range(1, 5)], names=G.KEY)
    volatile = np.arange(len(idx)) < 64  # the first origins
    return pd.DataFrame({"actual": 80.0, "volatile": volatile}, index=idx)


GRIDS = {"val52": _grid()}


def _measured(err, size=BIG):
    """`err`: per-origin absolute error (scalar or length-N array)."""
    pred = {"val52": 80.0 + np.repeat(np.broadcast_to(err, N), 16)}
    return G.Measured(pred, {p: G.period_scores(pred[p], GRIDS[p]) for p in G.PERIODS}, size)


CHAMP = _measured(3.0)
NOISE = np.random.default_rng(1).normal(0.0, 0.2, N)
NOISE -= NOISE.mean()
NOISY = 3.0 + NOISE - 0.0005  # better on average by 0.0005: a coin flip
WEAK = 3.0 + NOISE - 0.010    # better on average by 0.010: P(better) between 0.55 and 0.75


def _decide(cand, champ=CHAMP, ref=CHAMP, base=None, provisional_prob=None):
    return G.decide(cand, champ, ref, GRIDS, min_prob=0.75, tolerance=1.02, provisional_prob=provisional_prob,
                    base=base)


def test_the_search_is_judged_on_val52_only():
    assert G.PERIODS == ("val52",)
    assert not hasattr(G, "val52_dir") and not hasattr(G.AblationGate, "_val52")  # no re-runs
    v = _decide(_measured(2.9))
    assert v.adopt and v.prob == 1.0 and v.detail == "val52 Full MAE 3.000000 -> 2.900000 (P better 100%)"


def test_worse_noise_or_identical_is_not_adopted():
    worse = _decide(_measured(3.02))
    assert not worse.adopt and [w[:15] for w in worse.why] == ["val52 P(better)"]
    noise = _decide(_measured(NOISY))
    assert not noise.adopt and [w[:15] for w in noise.why] == ["val52 P(better)"]
    assert not _decide(_measured(3.0)).adopt  # identical predictions


def test_removal_needs_no_proof_but_must_not_lose():
    assert not _decide(_measured(NOISY, BIG)).adopt
    assert _decide(_measured(NOISY, SMALL)).adopt
    assert not _decide(_measured(3.01, SMALL)).adopt
    assert not _decide(_measured(NOISY, (90, 11, 5))).adopt  # fewer statements, but one more branch


def test_other_metrics_are_bounded_by_the_reference():
    calm = np.where(np.arange(N) < 4, 1.0, 3.07)  # volatile origins far better, calm ones 2.3% worse
    v = _decide(_measured(calm))
    assert not v.adopt and any("Calm MAE" in w for w in v.why)


def test_prob_better_is_paired_and_reproducible():
    g = GRIDS["val52"]
    a, b = CHAMP.pred["val52"], _measured(2.9).pred["val52"]
    assert G.prob_better(b, a, g) == 1.0 and G.prob_better(a, b, g) == 0.0
    c = _measured(NOISY).pred["val52"]
    assert G.prob_better(c, a, g) == G.prob_better(c, a, g)


def test_code_size_counts_constants_and_removal():
    champ = "A, B = 1, 2\nC = 3\nif A:\n    B = 4\n"
    assert G.code_size(champ) == (4, 1, 3)
    assert G.only_removes(G.code_size("A, B = 1, 2\n"), G.code_size(champ))
    assert not G.only_removes(G.code_size("A = 1\nD = E = F = 2\n"), G.code_size(champ))
    assert G.code_size('PARAMS = {"A": 1, "B": 2}\n') == (1, 0, 3)  # PARAMS entries are constants too


# --------------------------------------------------------------------------- the gate on nodes

def _node(name, mae, parent=None, code="x = 1\n", stage="improve"):
    n = SearchNode(code=code, stage=stage, parent=parent, id=name, branch_id=1, is_buggy=False, is_valid=True,
                   feasible=True, raw_mae=mae, search_score=mae, metric=MetricValue(mae, maximize=False), analysis="a")
    n._term_out = ["out"]
    return n


@pytest.fixture
def setup(monkeypatch):
    measured = {"champ": CHAMP, "good": _measured(2.9), "better": _measured(2.8),
                "unclear": _measured(NOISY), "near": _measured(3.01),
                "weak": _measured(WEAK), "weak2": _measured(WEAK - 0.002), "side": _measured(WEAK + 0.002),
                **{f"lead{i}": _measured(WEAK - 0.001 * i) for i in range(1, 5)}}
    gate = G.AblationGate.__new__(G.AblationGate)
    gate.gcfg = SimpleNamespace(min_prob=0.75, tolerance=1.02, penalty=0.02, reference="champ",
                                provisional_prob=0.55, max_provisional=3, provisional_patience=2, near_margin=0.0)
    gate.champion, gate._decide_lock = None, threading.Lock()
    gate.frontier, gate._prob, gate._tries, gate.progress_step = [], {}, {}, 0
    calls = []

    def measure(node):
        calls.append(node.id)
        if node.id not in measured:
            raise RuntimeError("no submission")
        return measured[node.id]

    gate.measure, gate.grids = measure, lambda: GRIDS
    journal = Journal()
    root = SearchNode(code="", stage="root", metric=WorstMetricValue())
    journal.append(root)
    champ = _node("champ", 3.0, root)
    journal.append(champ)
    agent = SimpleNamespace(journal=journal, best_node=champ, top_candidates=[champ], top_k=5, metric_maximize=False,
                            ablation_gate=gate)
    for f in ("save_top_candidates", "save_best_solution"):
        monkeypatch.setattr(G.solution_manager, f, lambda *a: None)
    return gate, agent, champ, calls


def test_apply_adopts_clear_and_demotes_unclear(setup):
    gate, agent, champ, _ = setup
    unclear, good = _node("unclear", 2.95), _node("good", 2.9)
    gate.apply(agent, unclear)
    assert not unclear.feasible and unclear.raw_mae == 2.95 and unclear.metric.value == pytest.approx(3.02)
    assert "NOT ADOPTED" in unclear.analysis and gate.champion is None
    gate.apply(agent, good)
    assert good.feasible and good.metric.value == 2.9 and gate.champion is good and "ADOPTED" in good.analysis
    # the next candidate must beat the new champion, not the old one
    late = _node("unclear", 2.95)
    gate.apply(agent, late)
    assert late.feasible and late.metric.value == 2.95


def test_apply_costs_nothing_unless_the_champion_is_beaten(setup):
    gate, agent, champ, calls = setup
    worse, buggy = _node("w", 3.1), _node("b", 2.9)
    buggy.is_buggy = True
    for n in (worse, buggy, champ):
        gate.apply(agent, n)
        assert n.feasible
    assert calls == []


def test_duplicate_of_an_unadopted_node_is_demoted_too(setup):
    gate, agent, champ, calls = setup
    dup = _node("dup", 2.95)
    dup.is_duplicate = True
    same_as_champ = _node("dup2", 3.0)
    same_as_champ.is_duplicate = True
    for n in (dup, same_as_champ):
        gate.apply(agent, n)
    assert not dup.feasible and dup.metric.value == pytest.approx(3.02) and same_as_champ.feasible and calls == []


# --------------------------------------------------------------------------- provisional candidates

def test_better_but_unclear_is_provisional():
    v = _decide(_measured(WEAK), provisional_prob=0.55)
    assert not v.adopt and v.provisional and 0.55 <= v.prob < 0.75 and [w[:15] for w in v.why] == ["val52 P(better)"]
    assert not _decide(_measured(WEAK)).provisional                        # tier switched off
    assert not _decide(_measured(3.02), provisional_prob=0.55).provisional  # worse
    assert not _decide(_measured(3.0), provisional_prob=0.55).provisional   # identical predictions
    calm = np.where(np.arange(N) < 4, 1.0, 3.07)
    assert not _decide(_measured(calm), provisional_prob=0.0).provisional   # a tolerance breach


def test_provisional_must_not_fall_behind_the_node_it_builds_on():
    base = _measured(WEAK)
    assert _decide(_measured(WEAK - 0.002), base=base, provisional_prob=0.55).provisional
    assert _decide(_measured(WEAK + 0.002), provisional_prob=0.55).provisional
    assert not _decide(_measured(WEAK + 0.002), base=base, provisional_prob=0.55).provisional  # worse than its base


def test_provisional_node_is_a_base_not_the_best(setup):
    gate, agent, champ, _ = setup
    weak = _node("weak", 2.9, champ)
    gate.apply(agent, weak)
    assert weak.provisional and not weak.feasible and weak.metric.value == 2.9 and "PROVISIONAL" in weak.analysis
    assert gate.champion is None and gate.frontier == [weak] and 0.55 <= gate.prob(weak) < 0.75
    side, weak2 = _node("side", 2.95, weak), _node("weak2", 2.89, weak)
    gate.apply(agent, side)
    assert not side.provisional and "NOT ADOPTED" in side.analysis and gate._tries["weak"] == 1
    gate.apply(agent, weak2)
    assert weak2.provisional and set(gate.frontier) == {weak, weak2} and gate._tries["weak"] == 1


def test_accumulated_change_on_a_provisional_node_is_adopted(setup):
    gate, agent, champ, _ = setup
    weak = _node("weak", 2.9, champ)
    gate.apply(agent, weak)
    better = _node("better", 2.8, weak)
    gate.apply(agent, better)
    assert gate.champion is better and better.feasible and not better.provisional and gate.frontier == []
    assert not weak.provisional and "retired" in weak.analysis  # it was measured against the replaced champion


def test_frontier_keeps_the_strongest_and_retires_spent_nodes(setup):
    gate, agent, champ, _ = setup
    leads = [_node(f"lead{i}", 2.9, champ) for i in range(1, 5)]
    for n in leads:
        gate.apply(agent, n)
    assert gate.frontier == leads[:0:-1] and [n.provisional for n in leads] == [False, True, True, True]
    out = leads[0]  # the weakest evidence
    assert "retired" in out.analysis and out.metric.value == pytest.approx(3.02)
    spent = gate.frontier[0]
    for i in range(2):  # provisional_patience
        gate.apply(agent, _node(f"x{i}", 3.5, spent))
    assert spent not in gate.frontier and not spent.provisional and "children without a step up" in spent.analysis


def test_steps_since_progress_restarts_on_a_step_up(setup):
    gate, agent, champ, _ = setup
    for i in range(5):
        agent.journal.append(_node(f"n{i}", 3.5, champ))
    assert gate.steps_since_progress(agent) == 6
    gate.apply(agent, _node("weak", 2.9, champ))
    assert gate.steps_since_progress(agent) == 0


def test_node_just_behind_the_champion_gets_its_val52_effect_in_its_analysis(setup):
    gate, agent, champ, calls = setup
    gate.gcfg.near_margin = 0.03
    near, far = _node("near", 3.01, champ), _node("far", 3.2, champ)
    gate.apply(agent, near)
    gate.apply(agent, far)
    assert "GATE INFO" in near.analysis and "val52 Full MAE" in near.analysis and near.feasible and near.metric.value == 3.01
    assert far.analysis == "a" and "far" not in calls


def test_install_champion_judges_earlier_verdicts_again(setup):
    gate, agent, champ, _ = setup
    weak, side = _node("weak", 2.9, champ), _node("side", 2.95, champ)
    for n in (weak, side):
        agent.journal.append(n)
    gate.gcfg.provisional_prob = None       # the earlier run had no provisional tier: both were demoted
    gate.apply(agent, weak)
    assert not weak.feasible and weak.metric.value == pytest.approx(3.02)
    gate.gcfg.provisional_prob = 0.55
    gate.install_champion(agent, champ)
    assert weak.provisional and weak.metric.value == 2.9 and weak.analysis.count("ABLATION GATE") == 1
    assert side.provisional and side.analysis.count("ABLATION GATE") == 1  # no base above it: judged on its own
    assert gate.frontier == [weak, side] and gate.progress_step == side.step == 3


def test_top_k_selection_skips_terminal_nodes():
    from engine.node_selection import get_top_k_nodes_global

    open_, closed = _node("open", 3.0), _node("closed", 2.9)
    closed.is_terminal = True
    agent = SimpleNamespace(branch_all_nodes={1: [open_, closed]}, metric_maximize=False,
                            scfg=SimpleNamespace(anchor=SimpleNamespace(use=False)))
    assert [x["node"].id for x in get_top_k_nodes_global(agent, 3, 3)] == ["open"]


def test_node_without_a_submission_is_unclear(setup):
    gate, agent, _, _ = setup
    n = _node("crashes", 2.9)
    gate.apply(agent, n)
    assert not n.feasible and "could not be measured" in n.analysis


def test_install_champion_judges_the_nodes_that_outrank_it(setup):
    gate, agent, champ, _ = setup
    old_best, unclear, dup = _node("crashes", 2.8), _node("unclear", 2.95), _node("dup", 2.95)
    dup.is_duplicate = True
    for n in (old_best, unclear, dup):
        agent.journal.append(n)
    agent.best_node, agent.top_candidates = old_best, [old_best, unclear]
    gate.install_champion(agent, champ)
    assert agent.best_node is champ and agent.journal.get_best_node() is champ
    assert [n.id for n in agent.top_candidates] == ["champ"] and not dup.feasible


def test_install_champion_lets_a_clear_rival_win(setup):
    gate, agent, champ, _ = setup
    good, better = _node("good", 2.9), _node("better", 2.8)
    for n in (good, better):
        agent.journal.append(n)
    gate.install_champion(agent, champ)
    assert agent.best_node is better and good.feasible


@pytest.mark.parametrize("is_nested", [False, True], ids=["val52", "nested_val260"])
def test_gate_install_and_demotion_use_the_mode_score(setup, monkeypatch, is_nested):
    gate, agent, champ, _ = setup
    gate.is_nested = is_nested
    champ.search_score = 1.0
    raw_better, transfer_better = _node("raw", 2.9, champ), _node("transfer", 3.1, champ)
    raw_better.search_score, transfer_better.search_score = 1.2, 0.9
    for node in (raw_better, transfer_better):
        agent.journal.append(node)
    if is_nested:
        for node in (champ, raw_better, transfer_better):
            node.transfer_score = node.search_score
    judged = []
    monkeypatch.setattr(gate, "_judge", lambda agent, node: judged.append(node))
    gate.install_champion(agent, champ)
    assert judged == [transfer_better if is_nested else raw_better]
    gate._demote(agent, judged[0], champ, "test")
    assert judged[0].search_score == pytest.approx(1.02 if is_nested else 3.02)


def test_gate_measures_the_nodes_own_submission(tmp_path):
    """The real gate: val52 data from the workspace's input, predictions from the node's submission file."""
    from engine.splits import build_val52_bundle
    from hpo.solution_run import load_truth

    ws = tmp_path / "workspace"
    build_val52_bundle(ROOT / "harf_task" / "data14", ws / "input")
    truth = load_truth(ws / "input" / "df.csv", ws / "input" / "fold_table.csv")
    (ws / "submission").mkdir()
    for name, error in (("champ", 3.0), ("good", 2.0)):
        truth.assign(pred_price=truth["actual_price"] + error)[["origin_date", "target", "horizon", "pred_price"]] \
            .to_csv(ws / "submission" / f"submission_{name}.csv", index=False)
    cfg = SimpleNamespace(workspace_dir=ws, agent=SimpleNamespace(ablation_gate=SimpleNamespace(
        min_prob=0.75, tolerance=1.02, penalty=0.02, reference="champ", provisional_prob=0.55, max_provisional=3,
        provisional_patience=6, near_margin=0.03)))
    gate = G.AblationGate(cfg)
    assert list(gate.grids()) == ["val52"] and len(gate.grids()["val52"]) == C.VAL52_ROWS
    journal = Journal()
    root = SearchNode(code="", stage="root", metric=WorstMetricValue())
    champ, good = _node("champ", 3.0, root), _node("good", 2.0)
    journal.append(root)
    journal.append(champ)
    assert gate.measure(champ).scores["val52"]["full_mae"] == pytest.approx(3.0)
    gate.apply(SimpleNamespace(journal=journal, best_node=champ), good)
    assert gate.champion is good


# --------------------------------------------------------------------------- resume seeds

def test_resume_without_a_new_seed_keeps_the_best_node_as_champion():
    import run

    root, installed = SearchNode(code="", stage="root", metric=WorstMetricValue()), []
    journal = Journal()
    journal.append(root)
    best = _node("0f195409_prone", 3.0, root)
    journal.append(best)
    agent = SimpleNamespace(journal=journal, best_node=best,
                            ablation_gate=SimpleNamespace(install_champion=lambda a, n: installed.append(n.id)))
    cfg = {"resume_seeds": {"0f195409_prone": "unused.py"}}
    assert run.add_resume_seeds(agent, cfg, None, logging.getLogger("test")) == []
    assert installed == ["0f195409_prone"]


def test_resume_seed_is_added_once_under_its_id(monkeypatch, tmp_path):
    import run

    root = SearchNode(code="", stage="root", metric=WorstMetricValue())
    journal = Journal()
    journal.append(root)
    installed, executed = [], []
    agent = SimpleNamespace(journal=journal, virtual_root=root, next_branch_id=9, branch_all_nodes={},
                            branch_successful_nodes={}, _serialize_prompt=lambda p: p,
                            ablation_gate=SimpleNamespace(install_champion=lambda a, n: installed.append(n.id)))

    def execute(node, cb):
        executed.append(node.id)
        node.is_buggy, node.feasible = False, True
        journal.append(node)

    agent.execute_deferred_node = execute
    monkeypatch.setattr(run, "save_progress", lambda *a: None)
    seed = tmp_path / "seed.py"
    seed.write_text('"""Pruned."""\nx = 1\n')
    cfg = {"resume_seeds": {"0f195409_prone": str(seed)}}
    log = logging.getLogger("test")
    (node,) = run.add_resume_seeds(agent, cfg, None, log)
    assert node.id == "0f195409_prone" and node.branch_id == 9 and node in root.children and not node.lock
    assert "Pruned." in node.plan and installed == executed == ["0f195409_prone"]
    agent.best_node = node
    assert run.add_resume_seeds(agent, cfg, None, log) == [] and len(executed) == 1
    with pytest.raises(FileNotFoundError):
        run.add_resume_seeds(agent, {"resume_seeds": {"x": str(tmp_path / "missing.py")}}, None, log)


def test_prompts_carry_the_gate_and_the_contract_but_no_past_evidence():
    from agents.prompts.impl_guideline import get_impl_guideline

    text = "\n".join(get_impl_guideline()["Implementation guideline"])
    assert "ADOPTION GATE" in text and "HPO_SPACE" in text
    assert "0f195409" not in text and "CONSENSUS_PRIOR" not in text  # learned on the evaluation period


def test_named_node_ids_stay_distinct():
    from tools.monitor import short_id

    assert short_id("0f195409_prone") == "0f195409_prone"
    assert short_id("0f195409690a436696cb01cc7135bc06") == "0f195409" and short_id(None) == ""


def test_nested_resume_restores_legacy_transfers_without_lifting_guardrails(setup, monkeypatch):
    gate, agent, champ, _ = setup
    gate.is_nested = True
    champ.search_score = 1.0
    rival, guarded = _node('rival', 2.9, champ), _node('guarded', 2.8, champ)
    for node in (rival, guarded):
        agent.journal.append(node)
        node.feasible = False
    guarded.search_score = 0.97
    rival.analysis += '\n\n[ABLATION GATE - NOT ADOPTED: legacy]'
    rival.search_score = 1.02
    scores = {'champ': 1.0, 'rival': 0.92, 'guarded': 0.95}
    monkeypatch.setattr(gate, 'measure', lambda n: SimpleNamespace(nested={'transfer_score': scores[n.id]}))
    judged = []

    def reject(agent, node):
        judged.append(node.id)
        assert node.feasible and node.search_score == 0.92
        gate._demote(agent, node, champ, 'still not eligible')

    monkeypatch.setattr(gate, '_judge', reject)
    gate.install_champion(agent, champ)
    assert judged == ['rival']
    assert [n.transfer_score for n in (champ, rival, guarded)] == [1.0, 0.92, 0.95]
    assert not rival.feasible and rival.search_score == 1.02
    assert not guarded.feasible and guarded.search_score == 0.97
