"""Resume restores the search tree and its derived state from a prior run's journal."""
import logging
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf

from engine.search_node import Journal, SearchNode
from run import resume_agent
from utils import serialize
from utils.metric import MetricValue, WorstMetricValue


def _node(parent, stage, mae, branch, code):
    n = SearchNode(code=code, stage=stage, parent=parent, branch_id=branch,
                   metric=MetricValue(mae, maximize=False), is_buggy=False, is_valid=True,
                   feasible=True, code_hash=code, pred_hash=code)
    n.local_best_node = parent
    return n


def test_resume_roundtrip(tmp_path: Path):
    j = Journal()
    root = SearchNode(code="", stage="root", metric=WorstMetricValue())
    j.append(root)
    d = _node(root, "draft", 4.0, 1, "a"); d.lock = True; j.append(d)
    c = _node(d, "improve", 3.5, 1, "b"); c.local_best_node = c; j.append(c)
    d2 = _node(root, "draft", 5.0, 2, "c"); j.append(d2)
    root.expected_child_count = 5  # two drafts were in flight at shutdown
    (tmp_path / "logs").mkdir()
    serialize.dump_json(j, tmp_path / "logs" / "journal.json")

    agent = SimpleNamespace(
        journal=Journal(), virtual_root=None, branch_all_nodes={}, branch_successful_nodes={},
        branch_node_count={}, top_candidates=[], top_k=5, metric_maximize=False,
        next_branch_id=1, fusion_draft_count=0, best_node=None, current_step=0,
    )
    cfg = OmegaConf.create({"agent": {"steps": 50}})
    resume_agent(agent, cfg, tmp_path, logging.getLogger("test"))

    nodes = {n.id: n for n in agent.journal.nodes}
    assert agent.virtual_root.stage == "root" and len(agent.journal) == 4
    assert nodes[d.id].lock is False and agent.virtual_root.expected_child_count == 2
    assert nodes[d.id].local_best_node is agent.virtual_root   # root link survives roundtrip
    assert nodes[c.id].local_best_node is nodes[c.id]
    assert nodes[c.id].child_count_lock is not None
    assert agent.best_node.id == c.id and cfg.agent.steps == 53 and agent.current_step == 3
    assert agent.next_branch_id == 3 and len(agent.branch_successful_nodes[1]) == 2
    assert agent.seen_code_hashes == {"a", "b", "c"} and len(agent.top_candidates) == 3
