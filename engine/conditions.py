"""Search conditions: should_trigger_branch_fusion, is_branch_stagnant, is_globally_stagnant."""

import logging
from utils.metric import agent_maximize, best_first, gain

logger = logging.getLogger("MLEvolve")


def get_step_progress(agent) -> float:
    """Return normalized search progress in [0.0, 1.0] based strictly on completed steps."""
    total_steps = max(1, int(getattr(agent.acfg, "steps", 100) or 100))
    completed_steps = max(0, len(agent.journal) - 1)
    return min(1.0, completed_steps / total_steps)


def should_trigger_branch_fusion(agent) -> bool:
    """Whether to trigger multi-branch aggregation: step window, min branches with success, global stagnation, under max attempts."""
    if agent.fusion_draft_count >= agent.max_fusion_drafts:
        return False

    scfg = agent.scfg
    step_progress = get_step_progress(agent)
    min_ratio = float(getattr(scfg, "fusion_min_step_ratio", 0.45))
    max_ratio = float(getattr(scfg, "fusion_max_step_ratio", 0.90))
    if step_progress < min_ratio or step_progress > max_ratio:
        return False

    successful_branches = [
        bid for bid, nodes in agent.branch_successful_nodes.items()
        if len(nodes) >= scfg.fusion_min_successful_nodes
    ]
    if len(successful_branches) < scfg.fusion_min_branches:
        return False

    if not is_globally_stagnant(agent):
        return False

    logger.info(
        f"Branch fusion conditions met at step_progress={step_progress:.1%} "
        f"with {len(successful_branches)} successful branches"
    )
    return True


def is_branch_stagnant(agent, branch_id: int, threshold: int = 3) -> bool:
    """True if branch has no improvement over branch best for the last threshold attempts."""
    if not getattr(agent.scfg, "use_stagnation_detection", True):
        return False
    if branch_id not in agent.branch_successful_nodes:
        return False

    successful_nodes = agent.branch_successful_nodes[branch_id]
    if len(successful_nodes) < 1:
        return False

    maximize = agent_maximize(agent)
    sorted_nodes = best_first(successful_nodes, maximize)

    branch_best_metric = sorted_nodes[0].metric.value
    if branch_best_metric is None:
        return False

    consecutive_no_improvement = 0
    max_consecutive = threshold

    recent_nodes = successful_nodes[-max_consecutive:] if len(
        successful_nodes) >= max_consecutive else successful_nodes

    for node in recent_nodes:
        if node.metric and node.metric.value is not None:
            if gain(node.metric.value, branch_best_metric, maximize) >= 0:
                break
            consecutive_no_improvement += 1

    if consecutive_no_improvement >= len(recent_nodes) and len(recent_nodes) >= 2:
        logger.info(
            f"Branch {branch_id} stagnant: {consecutive_no_improvement} consecutive attempts "
            f"didn't exceed branch best {branch_best_metric}")
        return True

    return False


def is_globally_stagnant(agent) -> bool:
    """True if no significant improvement in the last window_size nodes."""
    if not getattr(agent.scfg, "use_stagnation_detection", True):
        return False
    if not agent.best_node or not agent.best_node.metric:
        return False

    window_size = agent.stagnation_threshold

    if len(agent.journal.nodes) < window_size:
        return False

    recent_nodes = agent.journal.nodes[-window_size:]
    current_best_metric = agent.best_node.metric

    for node in recent_nodes:
        if node.is_buggy is False and node.metric and node.metric.value is not None:
            if gain(node.metric.value, current_best_metric.value, agent.metric_maximize) > agent.scfg.metric_improvement_threshold:
                return False

    logger.info(f"Global stagnation detected: no improvement beyond threshold in last {window_size} nodes")
    return True
