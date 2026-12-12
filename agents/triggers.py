import logging

from engine.search_node import SearchNode
from engine.search_node import now_iso


logger = logging.getLogger("MLEvolve")


def should_check_data_leakage(agent, node: SearchNode) -> bool:
    if node.metric is None or node.metric.is_worst or node.metric.value is None:
        return False
    if getattr(node, "is_duplicate", False):
        return False

    raw_mae = getattr(node, "raw_mae", None)
    metric_value = raw_mae if raw_mae is not None else node.metric.value
    maximize = agent.metric_maximize
    baseline = getattr(agent, "baseline_metrics", None) or {}
    nested = "val52_mae" in baseline

    if maximize:
        is_extreme = (metric_value >= agent.acfg.leakage_max_threshold)
    else:
        # suspiciously low = far below the seed's own MAE on the same origins (unknown until the seed has run)
        baseline_mae = baseline.get("val52_mae" if nested else "mae_all")
        is_extreme = baseline_mae is not None and (raw_mae is not None or not nested) and (
            metric_value <= agent.acfg.leakage_min_ratio * baseline_mae)

    is_new_best_feasible = False
    if getattr(agent.acfg, "leakage_audit_on_new_best", True) and getattr(node, "feasible", False):
        best_mae = getattr(agent.best_node, "raw_mae", None)
        best_val = agent.best_metric if nested or best_mae is None else best_mae
        candidate_val = node.metric.value if nested else metric_value
        if best_val is None:
            is_new_best_feasible = True
        elif maximize:
            is_new_best_feasible = candidate_val > best_val
        else:
            is_new_best_feasible = candidate_val < best_val

    if is_extreme or is_new_best_feasible:
        reason = "extreme raw MAE" if is_extreme else "new feasible best candidate"
        logger.info(
            f"Node {node.id} triggers cross-family data leakage audit ({reason}): "
            f"raw_mae={metric_value:.6f}, feasible={getattr(node, 'feasible', False)}"
        )
        return True
    return False


def get_patience_counter(agent, parent_node: SearchNode) -> tuple:
    if not hasattr(parent_node, 'branch_id') or parent_node.branch_id is None:
        return 0, 0, None

    branch_successful_nodes = agent.branch_successful_nodes.get(parent_node.branch_id, [])
    branch_all_nodes = agent.branch_all_nodes.get(parent_node.branch_id, [])

    if len(branch_successful_nodes) == 0:
        return 0, len(branch_all_nodes), None

    valid_nodes = [n for n in branch_successful_nodes if n.metric and n.metric.value is not None]
    if not valid_nodes:
        return 0, len(branch_all_nodes), None

    best_node = max(valid_nodes, key=lambda n: n.metric)
    branch_best_score = best_node.metric.value

    try:
        best_idx_success = branch_successful_nodes.index(best_node)
    except ValueError:
        logger.warning(f"Best node {best_node.id} not found in branch_successful_nodes list")
        return 0, len(branch_all_nodes), branch_best_score

    try:
        best_idx_all = branch_all_nodes.index(best_node)
    except ValueError:
        logger.warning(f"Best node {best_node.id} not found in branch_all_nodes list")
        best_idx_all = 0

    success_patience = len(branch_successful_nodes) - best_idx_success - 1
    total_patience = len(branch_all_nodes) - best_idx_all - 1

    logger.info(
        f"🔥 Patience counters: success={success_patience}, total={total_patience} "
        f"(best at pos {best_idx_all+1}/{len(branch_all_nodes)} overall, "
        f"{best_idx_success+1}/{len(branch_successful_nodes)} successful, "
        f"metric={branch_best_score:.4f}, id={best_node.id[:8]})"
    )

    return max(0, success_patience), max(0, total_patience), branch_best_score


def register_node(agent, node: SearchNode, prompt, parent_node=None, new_branch: bool = False):

    node.prompt_input = agent._serialize_prompt(prompt)
    node.created_time = now_iso()

    if new_branch:
        node.branch_id = agent.next_branch_id
        agent.next_branch_id += 1
        agent.branch_all_nodes[node.branch_id] = [node]
        agent.branch_successful_nodes[node.branch_id] = []
    else:
        node.branch_id = parent_node.branch_id
        if node.branch_id in agent.branch_all_nodes:
            agent.branch_all_nodes[node.branch_id].append(node)


def plateau_state(agent, parent_node: SearchNode, label: str = "") -> tuple[bool, int, int, str]:
    """(plateau?, success_patience, total_patience, branch best score text). A branch has plateaued after 2
    successful or 5 total nodes without beating its best."""
    success_patience, total_patience, best = get_patience_counter(agent, parent_node)
    reasons = ([f"success_patience={success_patience}>=2"] if success_patience >= 2 else []) + \
              ([f"total_patience={total_patience}>=5"] if total_patience >= 5 else [])
    if reasons:
        logger.warning(f"🔥 {label}PLATEAU DETECTED! Triggered by: {' AND '.join(reasons)}, using Magnitude-Based prompt")
    best_text = "N/A (no successful nodes yet)" if best is None else f"{best:.4f}"
    return bool(reasons), success_patience, total_patience, best_text
