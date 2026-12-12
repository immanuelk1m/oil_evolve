"""Champion-anchored search: closed branches, frontier selection, rewards, escalation and its plan mode. No LLM."""

from __future__ import annotations

import sys
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import fusion_agent
from agents.planner import coder_role_for, forced_mode, forced_plan_mode, parse_planning_response
from config import AnchorConfig, _load_cfg
from engine import evaluation, node_selection as S
from engine.agent_search import AgentSearch
from engine.search_node import Journal, SearchNode
from utils.metric import MetricValue, WorstMetricValue


def _node(name, mae, parent=None, branch=1, feasible=True, pred=None):
    stage = "draft" if parent is not None and parent.stage == "root" else "improve"
    n = SearchNode(code="x = 1\n", stage=stage, parent=parent, id=name, branch_id=branch, is_buggy=False,
                   is_valid=True, feasible=feasible, raw_mae=mae, search_score=mae,
                   metric=MetricValue(mae, maximize=False), analysis="a", pred_hash=pred or name)
    n._term_out = ["out"]
    return n


def _agent(champ, branches, frontier=(), prob=None, since=0):
    gate = SimpleNamespace(champion=champ, frontier=list(frontier), prob=lambda n: (prob or {}).get(n.id, 0.0),
                           gcfg=SimpleNamespace(near_margin=0.03, provisional_prob=0.55),
                           steps_since_progress=lambda agent: since)
    scfg = SimpleNamespace(anchor=AnchorConfig(use=True), escalate_after=20, escalate_hillclimb_prob=0.5,
                           escalate_combine_prob=0.25)
    return SimpleNamespace(scfg=scfg, ablation_gate=gate, best_node=champ, branch_all_nodes=branches,
                           metric_maximize=False, is_root=lambda node: node.stage == "root")


@pytest.fixture
def tree():
    root = SearchNode(code="", stage="root", metric=WorstMetricValue())
    champ = _node("champ", 3.0, root)
    lead = _node("lead", 2.95, champ, feasible=False)
    lead.provisional = True
    miss = _node("miss", 3.02, champ)
    big = [_node(f"big{i}", 3.05, root if i == 0 else None, branch=2, feasible=False) for i in range(8)]
    far = [_node("far0", 3.2, root, branch=3), _node("far1", 3.4, None, branch=3)]
    young = [_node("young0", 3.05, root, branch=4, feasible=False)]
    branches = {1: [champ, lead, miss], 2: big, 3: far, 4: young}
    return root, champ, lead, miss, branches


def test_config_anchors_the_search_on_the_champion():
    cfg = _load_cfg(use_cli_args=False)
    assert cfg.agent.search.anchor.use and cfg.agent.search.num_drafts == cfg.agent.initial_drafts == 1
    assert not cfg.agent.use_aggregation and cfg.agent.max_fusion_drafts == 0
    assert cfg.agent.ablation_gate.provisional_prob == 0.55 and cfg.agent.search.escalate_after == 20


def test_hopeless_and_far_branches_are_closed(tree):
    _, champ, _, _, branches = tree
    agent = _agent(champ, branches)
    assert S.dead_branches(agent) == {2, 3}  # 2: eight nodes, none feasible; 3: best 0.2 behind; 4: still young
    agent.scfg.anchor.use = False
    assert S.dead_branches(agent) == set()


def test_closed_branches_are_never_selected(tree):
    root, champ, _, _, branches = tree
    agent = _agent(champ, branches)
    assert {x["node"].branch_id for x in S.get_top_k_nodes_global(agent, 20, 20)} == {1, 4}
    agent.scfg.num_drafts, agent.scfg.num_improves = 1, 3
    agent.acfg = SimpleNamespace(use_aggregation=False, steps=100)
    agent.cfg = SimpleNamespace(agent=SimpleNamespace(decay=SimpleNamespace(
        exploration_constant=1.4, lower_bound=0.5, alpha=0.01, phase_ratios=[0.3, 0.7])))
    agent.current_step = 0
    root.step = 0
    for i, nodes in enumerate(branches.values(), 1):
        for n in nodes:
            n.step = i
    picked = set()
    for _ in range(50):
        picked.add(S.select(agent, root).branch_id)
        for nodes in branches.values():
            nodes[0].lock = False  # the lock a selected draft holds until its step ends
    assert picked and picked <= {1, 4}


def test_frontier_selection_shares(tree, monkeypatch):
    _, champ, lead, miss, branches = tree
    agent = _agent(champ, branches)
    assert {S.pick_frontier(agent) for _ in range(50)} == {champ}  # no provisional node: the champion
    other = _node("other", 2.97, champ, feasible=False)
    agent.ablation_gate.frontier, prob = [lead, other], {"lead": 0.67, "other": 0.57}  # 0.12 and 0.02 over the bar
    agent.ablation_gate.prob = lambda n: prob[n.id]
    share = Counter(S.pick_frontier(agent).id for _ in range(6000))
    assert share["champ"] / 6000 == pytest.approx(0.30, abs=0.03)
    assert share["lead"] / share["other"] == pytest.approx(0.14 / 0.04, rel=0.2)
    champ.expected_child_count = len(champ.children) + 3  # three children in flight: the champion counts 1/4
    share = Counter(S.pick_frontier(agent).id for _ in range(6000))
    assert share["champ"] / 6000 == pytest.approx(0.075 / 0.775, abs=0.03)


def test_a_step_always_gets_a_node(tree, monkeypatch):
    _, champ, _, _, branches = tree
    agent = _agent(champ, branches)
    root, found = tree[0], [None]
    monkeypatch.setattr(S, "_select_soft_switch", lambda a: found[0])
    monkeypatch.setattr(S.random, "random", lambda: 0.99)  # not a frontier step, and the soft switch finds nothing
    assert S.select_with_soft_switch(agent) is champ
    found[0] = root                                        # ... or only the root: no new draft either
    assert S.select_with_soft_switch(agent) is champ
    agent.ablation_gate.champion = agent.best_node = None  # a fresh run whose seed has not finished
    assert S.select_with_soft_switch(agent) is root
    found[0] = None
    agent.scfg.anchor.use = False
    assert S.select_with_soft_switch(agent) is None


def test_reward_follows_the_champion_not_the_parent(tree):
    _, champ, lead, _, branches = tree
    agent = _agent(champ, branches)
    assert evaluation.get_node_reward(agent, lead) == 2.0  # provisional
    weak_parent = _node("p", 3.4, None, branch=3, feasible=False)
    better_child = _node("c", 3.3, weak_parent, branch=3, feasible=False)
    assert evaluation.get_node_reward(agent, better_child) == pytest.approx(-0.2)  # 0.3 behind the champion
    close_child = _node("d", 3.04, weak_parent, branch=3, feasible=False)
    assert evaluation.get_node_reward(agent, close_child) == pytest.approx(0.5)
    agent.scfg.anchor.use = False
    assert evaluation.get_node_reward(agent, better_child) == pytest.approx(0.5)


def test_forced_plan_mode_routes_to_the_hillclimb_coder():
    answer = {"mode": "surgical", "reason": "r", "module": ["model_design"], "plan": {"model_design": "p"}}
    assert coder_role_for(parse_planning_response(dict(answer))) == "coder_surgical"
    seen = []
    with forced_plan_mode("hillclimb"):
        assert coder_role_for(parse_planning_response(dict(answer))) == "coder_hillclimb"
        t = threading.Thread(target=lambda: seen.append(forced_mode()))  # other workers keep their own mode
        t.start()
        t.join()
    assert seen == [None] and forced_mode() is None
    assert coder_role_for(parse_planning_response(dict(answer))) == "coder_surgical"


def test_escalation_changes_the_operator_on_the_champion_branch_only(tree, monkeypatch):
    _, champ, lead, _, branches = tree
    search = AgentSearch.__new__(AgentSearch)
    stub = _agent(champ, branches, since=19)
    search.scfg, search.ablation_gate, search.best_node = stub.scfg, stub.ablation_gate, champ
    assert not search.escalated() and search._escalated_operator(champ) is None
    search.ablation_gate.steps_since_progress = lambda agent: 20
    assert search.escalated()
    draws = iter([0.1, 0.6, 0.9])
    monkeypatch.setattr("engine.agent_search.random.random", lambda: next(draws))
    assert [search._escalated_operator(n) for n in (champ, lead, champ)] == ["hillclimb", "combine", None]
    assert search._escalated_operator(branches[4][0]) is None  # another branch
    search.scfg.anchor.use = False
    assert not search.escalated()


def test_fusion_references_are_the_frontier_and_near_misses(tree):
    _, champ, lead, miss, branches = tree
    twin = _node("twin", 3.021, champ, pred="miss")       # same predictions as `miss`
    behind = _node("behind", 3.2, champ)                  # too far behind the champion
    branches[1] += [twin, behind]
    agent = _agent(champ, branches, frontier=[lead])
    assert [n.id for n in fusion_agent._get_fusion_candidates(agent, champ)] == ["lead", "miss"]
    child = _node("child", 3.01, lead)
    branches[1].append(child)
    assert [n.id for n in fusion_agent._get_fusion_candidates(agent, child)] == ["miss"]  # not its own lineage


@pytest.mark.parametrize("is_nested", [False, True], ids=["val52", "nested_val260"])
def test_pruning_reward_and_fusion_use_the_same_mode_score(is_nested):
    champ = _node("champ", 4.0)
    champ.search_score = 1.0
    raw_close, transfer_close = _node("raw-close", 4.01), _node("transfer-close", 4.3)
    raw_close.search_score, transfer_close.search_score = 1.4, 1.01
    raw_branch, transfer_branch = _node("raw-branch", 4.01, branch=2), _node("transfer-branch", 4.3, branch=3)
    raw_branch.search_score, transfer_branch.search_score = 1.4, 1.01
    agent = _agent(champ, {1: [champ, raw_close, transfer_close], 2: [raw_branch], 3: [transfer_branch]})
    agent.ablation_gate.is_nested = is_nested

    assert S.dead_branches(agent) == ({2} if is_nested else {3})
    assert evaluation._far_behind_champion(agent, raw_close) is is_nested
    assert evaluation._far_behind_champion(agent, transfer_close) is (not is_nested)
    assert fusion_agent._anchored_candidates(agent, champ) == [transfer_close if is_nested else raw_close]


def test_a_finished_candidate_returns_to_the_selection(tree, monkeypatch):
    root, champ, lead, miss, branches = tree
    search = AgentSearch.__new__(AgentSearch)
    stub = _agent(champ, branches)
    search.scfg, search.ablation_gate, search.best_node = stub.scfg, stub.ablation_gate, champ
    search.journal, search.data_preview, search.virtual_root = Journal(), "x", root
    for n in (root, champ):
        search.journal.append(n)
    search.branch_all_nodes = branches
    rewarded = []
    monkeypatch.setattr("engine.agent_search.solution_manager.update_best_solution", lambda a, n: None)
    monkeypatch.setattr("engine.agent_search.evaluation.backpropagate", lambda node, value: rewarded.append(node.id))
    bug = _node("bug", 9.0, champ)
    bug.is_buggy = True
    for result, back_to_root in ((miss, False), (bug, False), (miss, True)):
        search._run_single_step = lambda *a, result=result, back=back_to_root, **k: (back, result)
        nxt = search.step(champ, exec_callback=None)
        assert nxt is (bug if result is bug else root)
    assert rewarded == ["miss"]  # once: the third step had already propagated its reward
    search.scfg.anchor.use = False
    search._run_single_step = lambda *a, **k: (False, miss)
    assert search.step(champ, exec_callback=None) is miss  # the plain search keeps its chains
