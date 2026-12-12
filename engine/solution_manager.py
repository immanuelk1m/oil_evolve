"""Top-K candidate management and result persistence (update_top_candidates, save_top_candidates, get_branch_top_nodes, save_best_solution, update_best_solution, write_metric_file)."""

import shutil
import logging
from collections import defaultdict
from pathlib import Path
from typing import List

from engine.search_node import SearchNode
from engine.executor import submission_file
from utils.metric import agent_maximize, best_first

logger = logging.getLogger("MLEvolve")


_STAGE_LABELS = {
    'fusion_draft': 'fusion_draft (multi-branch aggregation)',
    'draft': 'draft (initial solution)',
    'improve': 'improve (refinement)',
    'evolution': 'evolution (intra-branch evolution)',
    'fusion': 'fusion (cross-branch fusion)',
    'debug': 'debug (bug fixing)',
    'tournament_orthodox_1': 'tournament (orthodox 1)',
    'tournament_orthodox_2': 'tournament (orthodox 2)',
    'tournament_moonshot': 'tournament (moonshot)',
}


def format_stage_display(stage: str) -> str:
    """Map stage value to human-readable label."""
    return _STAGE_LABELS.get(stage, stage)


def write_metric_file(filepath, node, metric_maximize: bool) -> None:
    """Write metric.txt with metric value, maximize, branch_id, stage, from_topk, exec/created time."""
    branch_id = getattr(node, "branch_id", None)
    stage = getattr(node, "stage", None)
    lines = [
        f"Metric: {node.metric.value}",
        f"Maximize: {metric_maximize}",
        f"Branch ID: {branch_id if branch_id is not None else 'N/A'}",
        f"Stage: {format_stage_display(stage) if stage else 'N/A'}",
        f"From Top-K: {getattr(node, 'from_topk', False)}",
        f"Execution Time(s): {f'{node.exec_time:.2f}' if node.exec_time is not None else 'N/A'}",
        f"Created Time: {getattr(node, 'created_time', None) or 'N/A'}",
    ]
    Path(filepath).write_text("\n".join(lines) + "\n")


def write_node_artifacts(workspace: Path, node, code_dir: Path, submission_target: Path, metric_maximize: bool) -> None:
    """solution.py, node_id.txt and metric.txt in code_dir; the node's submission copied to submission_target."""
    code_dir.mkdir(exist_ok=True, parents=True)
    source = submission_file(workspace, node.id)
    if source.exists():
        submission_target.parent.mkdir(exist_ok=True, parents=True)
        tmp = submission_target.with_suffix(".tmp")
        shutil.copyfile(source, tmp)
        tmp.replace(submission_target)
    else:
        logger.warning(f"No submission file for node {node.id} at {source}")
    metric = code_dir / "metric.txt"
    tmp = metric.with_suffix(".tmp")
    write_metric_file(tmp, node, metric_maximize)
    tmp.replace(metric)
    for path, value in ((code_dir / "solution.py", node.code), (code_dir / "node_id.txt", str(node.id))):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(value, encoding="utf-8")
        tmp.replace(path)


def save_best_solution(agent, result_node) -> None:
    """Save best solution code, submission, and meta to disk (thread-safe via agent.save_node_lock)."""
    workspace = agent.cfg.workspace_dir
    with agent.save_node_lock:
        write_node_artifacts(workspace, result_node, workspace / "best_solution",
                             workspace / "best_submission" / "submission.csv", agent.metric_maximize)


def update_top_candidates(agent, new_node: SearchNode) -> None:
    """Maintain a top-N list of best candidates by metric (higher is better if maximize else lower).
    Only consider nodes that are not buggy and have a valid metric value.
    Each branch contributes at most 5 candidates to ensure diversity.
    """
    if not new_node or new_node.is_buggy or not new_node.metric or new_node.metric.value is None or new_node.is_valid is False:
        return

    # Avoid duplicates (by node id)
    existing_ids = {n.id for n in agent.top_candidates}
    if new_node.id not in existing_ids:
        agent.top_candidates.append(new_node)

    maximize = agent_maximize(agent)

    branch_nodes = defaultdict(list)

    for node in agent.top_candidates:
        branch_id = getattr(node, 'branch_id', None)
        if branch_id is None:
            branch_id = -1
        branch_nodes[branch_id].append(node)

    branch_top_nodes = []
    max_per_branch = 5

    for nodes in branch_nodes.values():
        branch_top_nodes.extend(best_first(nodes, maximize)[:max_per_branch])

    agent.top_candidates = best_first(branch_top_nodes, maximize)[:agent.top_k]


def save_top_candidates(agent) -> None:
    """Persist top-N candidates' code and submissions under top_solution/top<rank>/ for offline inspection.
    Does not change best_node logic. Thread-safe with save_node_lock.
    """
    with agent.save_node_lock:
        for rank, node in enumerate(agent.top_candidates, start=1):
            rank_dir = agent.cfg.workspace_dir / "top_solution" / f"top{rank}"
            try:
                write_node_artifacts(agent.cfg.workspace_dir, node, rank_dir, rank_dir / "submission.csv",
                                     agent.metric_maximize)
            except Exception as e:
                logger.error(f"Failed to save top{rank} files for node {node.id}: {e}")


def get_branch_top_nodes(agent, branch_id: int, top_k: int = 3) -> List[SearchNode]:
    """Return top-k successful nodes of a branch, best first."""
    result = best_first(agent.branch_successful_nodes.get(branch_id) or [], agent_maximize(agent))[:top_k]
    logger.info(f"Branch {branch_id}: returning top {len(result)} successful node(s)")
    return result


def update_best_solution(agent, node):
    """Atomically update top-K candidates and global best node ONLY for strictly feasible, non-duplicate passes."""
    if not node.metric or node.metric.value is None:
        return
    if getattr(node, "is_buggy", True) or not getattr(node, "is_valid", False):
        return
    if not getattr(node, "feasible", False):
        logger.info(
            "[best] node %s is execution-valid near-miss (raw_mae=%s, search_score=%.4f) — NOT eligible for best",
            node.id,
            getattr(node, "raw_mae", None),
            node.metric.value,
        )
        return
    if getattr(node, "is_duplicate", False):
        logger.debug("[best] node %s skipped (duplicate predictions)", node.id)
        return

    with agent.journal_lock:
        update_top_candidates(agent, node)
        save_top_candidates(agent)

        if agent.best_node is None or not getattr(agent.best_node, "feasible", False) or agent.best_node.metric < node.metric:
            agent.best_node = node
            save_best_solution(agent, node)
            logger.info(
                "[best] updated FEASIBLE best: node %s, Full MAE=%.6f",
                node.id,
                getattr(node, "raw_mae", node.metric.value),
            )
        else:
            logger.debug(
                "[best] feasible node %s (%.6f) did not beat current best %s (%.6f)",
                node.id,
                node.metric.value,
                agent.best_node.id,
                agent.best_node.metric.value,
            )
