"""Node evaluation: backpropagate, check_improvement, get_node_reward."""

import logging
import random

from engine.search_node import SearchNode
from engine.conditions import get_step_progress
from utils.metric import gain

logger = logging.getLogger("MLEvolve")


def backpropagate(node: SearchNode, value: float, add_to_tree=True):
    """Propagate reward up the tree; update debug_success, continue_improve, lock."""
    logger.info(f"[backprop] node {node.id}, reward={value}")
    while node is not None:
        if node.parent and node.is_buggy is False and node.parent.is_buggy is True:
            node.parent.is_debug_success = True
        elif node.parent and node.is_buggy is True and node.is_debug_success is True and node.parent.is_buggy is True:
            node.parent.is_debug_success = True
        if node.parent and node.parent.stage != "root":
            node.parent.continue_improve = node.continue_improve
        if node.stage in ["draft", "fusion_draft"] and node.lock:
            node.lock = False
        if node.improve_failure_depth > 0:
            node.improve_failure_depth = 0
        node.update(value, add_to_tree)
        node = node.parent


def get_node_reward(agent, node: SearchNode):
    if getattr(node, "is_duplicate", False):
        return -0.5
    if getattr(node, "provisional", False):
        return 2.0  # better than the champion: the gate keeps it as a base

    if node.is_buggy is True or node.is_buggy is None:
        return -1.0
    if node.metric is None or node.metric.value is None:
        return -1.0

    reward = 0.0
    is_feasible = getattr(node, "feasible", True)

    if is_feasible:
        if agent.best_metric is not None:
            if gain(node.metric.value, agent.best_metric, node.metric.maximize) > 0:
                logger.info(f"Node {node.id} beats current FEASIBLE best {agent.best_node.id}!")
                reward += 2.0
        reward += 1.0
    else:
        # Near-miss execution-valid node: reward progress in penalized search_score vs parent
        parent_val = (
            node.parent.metric.value
            if (node.parent and node.parent.metric and node.parent.metric.value is not None)
            else None
        )
        if _far_behind_champion(agent, node):
            reward -= 0.2  # beating its parent does not matter while the champion is out of reach
        elif parent_val is not None:
            reward += 0.5 if gain(node.metric.value, parent_val, node.metric.maximize) > 0 else -0.2
        else:
            reward += 0.1

    if node.parent and node.parent.stage != "root" and node.parent.is_buggy is True:
        reward += 0.5
    return reward


def _far_behind_champion(agent, node: SearchNode) -> bool:
    from engine.node_selection import champion_node, comparison_score

    anchor = agent.scfg.anchor
    champ = champion_node(agent) if anchor.use else None
    champ_score = comparison_score(agent, champ) if champ is not None else None
    node_score = comparison_score(agent, node)
    if champ_score is None or node_score is None:
        return False
    return node_score > champ_score + anchor.reward_margin


def check_improvement(agent, cur_node: SearchNode, parent_node: SearchNode):

    improvement = 0
    should_backpropagate = False

    if (cur_node.stage != "root" and cur_node.branch_id is not None):

        step_progress = get_step_progress(agent)

        if not hasattr(agent, 'branch_node_count'):
            agent.branch_node_count = {}

        branch_id = cur_node.branch_id
        agent.branch_node_count[branch_id] = agent.branch_node_count.get(branch_id, 0) + 1
        current_count = agent.branch_node_count[branch_id]

        force_backprop = False

        scfg = agent.scfg

        if step_progress >= scfg.force_backprop_late_threshold:
            if random.random() < scfg.force_backprop_late_prob:
                force_backprop = True
                logger.info(f"[Force Backprop] Late stage (step_progress={step_progress:.1%}), "
                        f"node {cur_node.id} (stage={cur_node.stage}, branch={branch_id}, #{current_count})")

        elif step_progress >= scfg.force_backprop_mid_threshold and current_count % scfg.force_backprop_mid_modulo == 0:
            force_backprop = True
            logger.info(f"[Force Backprop] Mid stage (step_progress={step_progress:.1%}), "
                       f"branch {branch_id} node #{current_count}, "
                       f"node {cur_node.id} (stage={cur_node.stage})")

        if force_backprop:
            skip_force_backprop = False

            if (not cur_node.is_buggy and
                cur_node.metric is not None and
                cur_node.metric.value is not None):

                recent_window = scfg.recent_best_window
                recent_nodes = [n for n in agent.journal[-recent_window:]
                               if (not n.is_buggy and n.metric and n.metric.value is not None)]

                if recent_nodes:
                    if cur_node.metric.maximize:
                        recent_best = max(recent_nodes, key=lambda n: n.metric.value)
                        is_recent_best = cur_node.metric.value >= recent_best.metric.value
                    else:
                        recent_best = min(recent_nodes, key=lambda n: n.metric.value)
                        is_recent_best = cur_node.metric.value <= recent_best.metric.value

                    if is_recent_best:
                        logger.info(f"[Smart Backprop] Node {cur_node.id} is recent best "
                                  f"(metric={cur_node.metric.value:.4f}), skip force backprop to continue improvement chain")
                        skip_force_backprop = True

            if not skip_force_backprop:
                if (not cur_node.is_buggy and
                    cur_node.metric is not None and
                    cur_node.metric.value is not None):

                    local_best = cur_node.local_best_node
                    if local_best and local_best.metric and local_best.metric.value is not None:
                        if gain(cur_node.metric.value, local_best.metric.value, agent.metric_maximize) > 0:
                            cur_node.local_best_node = cur_node
                            logger.info(f"  └─ Updated local_best: {cur_node.metric.value:.4f} "
                                      f"(prev: {local_best.metric.value:.4f})")
                    else:
                        cur_node.local_best_node = cur_node
                        logger.info(f"  └─ Set as local_best: {cur_node.metric.value:.4f}")

                reward = get_node_reward(agent, cur_node)
                backpropagate(cur_node, reward)
                return True

    if getattr(cur_node, "is_duplicate", False):
        cur_node.is_terminal = True
        cur_node.continue_improve = False
        reward = get_node_reward(agent, cur_node)
        backpropagate(cur_node, reward)
        return True

    local_best_node = cur_node.local_best_node
    local_best_metric = local_best_node.metric.value

    if cur_node.is_buggy is False:
        new_metric = cur_node.metric.value
        if parent_node.is_buggy:
            logger.info(f"[eval] debug success for {parent_node.id}")
            if new_metric:
                if local_best_metric:
                    if gain(new_metric, local_best_metric, agent.metric_maximize) > 0:
                        cur_node.local_best_node = cur_node
                    cur_node.continue_improve = True
                    should_backpropagate = False
                else:
                    cur_node.local_best_node = cur_node
                    cur_node.continue_improve = True
                    should_backpropagate = False
            else:
                should_backpropagate = True

        if new_metric is not None and local_best_metric is not None:
            improvement = gain(new_metric, local_best_metric, agent.metric_maximize)
            if improvement < agent.scfg.metric_improvement_threshold and local_best_node.improve_failure_depth < agent.scfg.max_improve_failure:
                local_best_node.improve_failure_depth += 1
                action = "continue"
                cur_node.continue_improve = True
            elif improvement < agent.scfg.metric_improvement_threshold and local_best_node.improve_failure_depth >= agent.scfg.max_improve_failure:
                action = "terminal"
                cur_node.continue_improve = False
                should_backpropagate = True
                cur_node.is_terminal = True
            else:
                action = "continue"
                cur_node.local_best_node = cur_node
                cur_node.continue_improve = True
            logger.info(f"[eval] node {cur_node.id}: improvement={improvement:.6f}, action={action}")
        elif new_metric is not None:
            cur_node.local_best_node = cur_node
            cur_node.continue_improve = True
            logger.info(f"[eval] node {cur_node.id}: improvement=N/A, action=continue")
        else:
            should_backpropagate = True
            logger.info(f"[eval] node {cur_node.id}: improvement=N/A, action=backprop")
    elif cur_node.is_buggy is None:
        logger.warning(f"[eval] node {cur_node.id}: improvement=N/A, action=backprop")
        should_backpropagate = True
    else:
        if cur_node.debug_depth >= agent.scfg.back_debug_depth:
            should_backpropagate = True
            if cur_node.debug_depth >= agent.scfg.max_debug_depth:
                cur_node.is_terminal = True

    if should_backpropagate:
        reward = get_node_reward(agent, cur_node)
        backpropagate(cur_node, reward)
    return should_backpropagate
