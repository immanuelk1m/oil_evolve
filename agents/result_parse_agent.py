import logging
import math
import re
from typing import cast

from llm import FunctionSpec, compile_prompt_to_md, query
from engine import baseline_val52
from engine.search_node import SearchNode
from engine.executor import ExecutionResult
from utils.metric import MetricValue, WorstMetricValue
from utils.response import wrap_code
from engine.validation import (
    format_harf_metrics_summary,
    validate_harf_submission,
)
from agents import data_leakage_agent
from agents.triggers import should_check_data_leakage
from engine.executor import submission_file

logger = logging.getLogger("MLEvolve")

metric_direction_func_spec = FunctionSpec(
    name="determine_metric_direction",
    json_schema={
        "type": "object",
        "properties": {
            "lower_is_better": {
                "type": "boolean",
                "description": "true if the metric should be minimized (i.e. a lower metric value is better, such as with MSE, RMSE, MAE, loss, error rate), false if the metric should be maximized (i.e. a higher metric value is better, such as with accuracy, F1 score, AUC, precision, recall, Jaccard score, IoU).",
            },
            "reasoning": {
                "type": "string",
                "description": "Brief explanation of why this metric direction is chosen based on the task's evaluation metric description.",
            },
        },
        "required": ["reasoning"],
    },
    description="Determine whether the evaluation metric should be minimized or maximized based on the task description.",
)


def determine_metric_direction(agent, task_desc=None) -> None:
    logger.info("=" * 80)
    logger.info("Starting pre-determination of metric optimization direction...")
    logger.info("=" * 80)

    description = compile_prompt_to_md(agent.task_desc if task_desc is None else task_desc)
    prompt = f"""You are analyzing a machine learning competition task. Your task is to determine whether the evaluation metric should be minimized or maximized.

    **IMPORTANT: Focus on the EVALUATION section in the task description, which specifies the metric used to score submissions.**

    Task Description:
    {description}

    Based on the evaluation metric mentioned in the task description, determine:
    - If the metric should be MINIMIZED (lower is better), set lower_is_better to TRUE.
    Examples: MSE, RMSE, MAE, Cross-Entropy Loss, Log Loss, Error Rate
    - If the metric should be MAXIMIZED (higher is better), set lower_is_better to FALSE.
    Examples: Accuracy, F1 Score, AUC-ROC, Precision, Recall, Jaccard Score, IoU, mAP

    **Pay special attention to:**
    1. The "Evaluation" or "Metric" section in the task description
    2. Common metric conventions (e.g., accuracy is always maximized, MSE is always minimized)
    3. Whether the metric measures error/loss (minimize) or performance/quality (maximize)

    Provide clear reasoning based on the evaluation metric specified in the task.
    If the direction cannot be determined from the task, omit lower_is_better.
    """

    for attempt in range(1, 4):  # retries invalid answers; llm.query already retried failed calls
        logger.info(f"Attempt {attempt}/3 to determine metric direction...")
        try:
            response = cast(dict, query(
                system_message=prompt,
                user_message=None,
                func_spec=metric_direction_func_spec,
                role="result_parse",
                cfg=agent.cfg,
            ))
        except Exception as e:
            logger.warning(f"Metric direction query failed: {e}")
            break
        lower_is_better = response.get("lower_is_better")
        if lower_is_better is None:
            logger.warning("Task description did not establish metric direction")
            return
        if type(lower_is_better) is not bool:
            logger.warning(f"Metric direction must be a JSON boolean, got {lower_is_better!r}")
            continue
        agent.metric_maximize = not lower_is_better
        agent.metric_maximize_reasoning = response.get("reasoning", "")
        logger.info(f"Metric direction: lower_is_better={lower_is_better} (maximize={agent.metric_maximize}). "
                    f"Reasoning: {agent.metric_maximize_reasoning}")
        logger.info(f"All subsequent nodes MUST use maximize={agent.metric_maximize}, otherwise they will be marked as buggy")
        return
    logger.warning("Metric direction remains unset until a validated execution review provides it")


def get_review_func_spec(use_memory: bool) -> FunctionSpec:
    properties = {
        "is_bug": {
            "type": "boolean",
            "description": "true if the output log shows that the execution failed or has some bug, otherwise false. "
                           "Focus only on actual execution errors, exceptions, or crashes.",
        },
        "summary": {
            "type": "string",
            "description": "Provide a concise summary (2-3 sentences) of the execution outcome. "
                           "If successful, describe the key empirical results. "
                           "If failed, describe the error encountered. "
                           "Focus on observations only — do not include suggestions for improvement.",
        },
        "metric": {
            "type": "number",
            "description": "If the code ran successfully, report the value of the validation metric. Otherwise, leave it null.",
        },
        "lower_is_better": {
            "type": "boolean",
            "description": "true if the metric should be minimized (i.e. a lower metric value is better, such as with MSE), false if the metric should be maximized (i.e. a higher metric value is better, such as with accuracy).",
        },
    }
    required = ["is_bug", "summary", "metric", "lower_is_better"]
    if use_memory:
        properties["code_summary"] = {
            "type": "string",
            "description": "Write a summary including the methods used in each stage of the code, such as data preprocessing, feature engineering, model architecture, etc.",
        }
        required.append("code_summary")
    return FunctionSpec(
        name="submit_review",
        json_schema={"type": "object", "properties": properties, "required": required},
        description="Submit a review evaluating the output of the training script.",
    )


def _build_introduction(agent) -> str:
    use_memory = getattr(agent.acfg, "use_global_memory", False)
    intro = (
        "You are a Kaggle grandmaster attending a competition. "
        "You have written code to solve this task and now need to evaluate the output of the code execution. "
        "You should determine if there were any bugs as well as report the empirical findings.\n\n"
        "You MUST respond with a JSON object containing ALL of the following fields:\n"
        "- \"is_bug\": (boolean) true if execution failed or has bugs, false otherwise. Must be a JSON boolean (true/false), NOT a string.\n"
        "- \"summary\": (string) A concise 2-3 sentence summary of the execution outcome.\n"
        "- \"metric\": (number or null) The validation metric value as a raw JSON number (e.g. 0.9995), NOT a string. If failed, use null.\n"
        "- \"lower_is_better\": (boolean) true if the metric should be minimized, false if maximized. Must be a JSON boolean (true/false), NOT a string.\n"
    )
    if use_memory:
        intro += (
            "- \"code_summary\": (string) A concise method summary of the code, covering key parts such as "
            "data preprocessing, feature engineering, model architecture/training, and validation strategy.\n"
        )
    intro += "\nDo NOT omit any field."
    return intro + "\n\nTask description:\n" + agent.task_desc
    


def _check_submission_file(agent, node: SearchNode) -> bool:
    return submission_file(agent.cfg.workspace_dir, node.id).exists()


def _save_code_summary(agent, node: SearchNode, response: dict):
    use_memory = getattr(agent.acfg, "use_global_memory", False)
    if not use_memory:
        node.code_summary = None
        return
    if "code_summary" in response and response["code_summary"]:
        node.code_summary = response["code_summary"]
        logger.info(f"Saved code summary for node {node.id}")
    else:
        logger.warning(f"Node {node.id} missing code_summary in response")
        node.code_summary = None


def _determine_buggy(node: SearchNode, response: dict, has_csv_submission: bool):
    failure_reasons = []
    if response["is_bug"]:
        failure_reasons.append("execution error detected")
    if node.exc_type is not None:
        failure_reasons.append(f"exception raised: {node.exc_type}")
    if response["metric"] is None:
        failure_reasons.append("no metric value reported")
    if not has_csv_submission:
        failure_reasons.append("submission file not found")

    node.is_buggy = len(failure_reasons) > 0
    if node.is_buggy:
        logger.warning(f"Node {node.id} marked as buggy: {'; '.join(failure_reasons)}")


def _validate_against_seed(agent, node: SearchNode, *, submission_path, **kwargs) -> tuple[dict, dict | None]:
    """(validation result, the seed metrics it was judged by). The first execution-valid node is the seed: it has no
    limits and its metrics become every later node's guardrails. A node that loses that race is validated again."""
    contract = getattr(getattr(agent.cfg, "pipeline", None), "require_hpo_contract", True)
    while True:
        baseline = getattr(agent, "baseline_metrics", None)
        seed_path = getattr(agent, "baseline_submission_path", None) if baseline is not None else None
        if baseline is not None and seed_path is None:
            log_dir = getattr(agent.cfg, "log_dir", None)
            saved = baseline_val52.load(log_dir) if log_dir is not None else None
            if saved is not None:
                seed_path = (baseline_val52.load_submission_path(log_dir)
                             or submission_file(agent.cfg.workspace_dir, saved[0]))
        val = validate_harf_submission(submission_path=submission_path, **kwargs, code=node.code,
                                       enforce_guardrails=True, baseline_metrics=baseline,
                                       seed_submission_path=seed_path, require_hpo_contract=contract)
        register = getattr(agent, "register_baseline", None)
        if (baseline is not None or register is None or not val["execution_valid"]
                or register(node, val["metrics"], submission_path=submission_path)):
            return val, baseline


def _validate_format_with_retry(agent, node: SearchNode, reported_score: float | None = None):
    """Run local deterministic HARF validator separating execution_valid, feasible, and search_score."""
    submission_path = submission_file(agent.cfg.workspace_dir, node.id)
    data_dir = agent.cfg.workspace_dir / "input"
    if not (data_dir / "df.csv").exists():
        data_dir = agent.cfg.data_dir

    val, baseline = _validate_against_seed(agent, node, submission_path=submission_path, data_dir=data_dir,
                                           reported_score=reported_score)

    if not val["execution_valid"]:
        cat = val.get("error_category", "VALIDATION_ERROR")
        err = val.get("error", "Unknown validation error")
        logger.warning("[validate] node %s TECHNICAL FAIL (%s): %s", node.id, cat, err)
        node.is_valid = False
        node.is_buggy = True
        node.feasible = False
        node._term_out.append(f"\n[{cat}]\n{err}\n")
        node.analysis = f"{cat}: {err}"
        return None

    metrics = val["metrics"]
    feasible = bool(val["feasible"])
    search_score = float(val["search_score"])
    pred_hash = val.get("pred_hash")

    node.is_valid = True
    node.feasible = feasible
    nested = metrics.get("nested_transfer")
    mae_key = "val52_mae" if nested is not None else "mae_all"
    node.raw_mae = float(metrics[mae_key])
    node.transfer_score = float(nested["transfer_score"]) if nested is not None else None
    node.search_score = search_score
    node.pred_hash = pred_hash

    summary_block = format_harf_metrics_summary(
        metrics,
        complexity=val.get("complexity"),
        feasible=feasible,
        guardrail_messages=val.get("guardrail_messages"),
        search_score=search_score,
        baseline_metrics=baseline,
    )
    tag = "FEASIBLE PASS" if feasible else "NEAR-MISS (execution_valid=True, feasible=False)"
    logger.info("[validate] node %s %s\n%s", node.id, tag, summary_block)
    node._term_out.append(f"\n{summary_block}\n")
    node.analysis = f"{node.analysis}\n\n{summary_block}"
    return val


def _validate_metric_direction(agent, node: SearchNode, response: dict):
    lower_is_better = response.get("lower_is_better")
    with agent.journal_lock:
        if agent.metric_maximize is None and type(lower_is_better) is bool:
            agent.metric_maximize = not lower_is_better
            agent.metric_maximize_reasoning = "First validated execution review"
            logger.info("Metric direction established by execution review: maximize=%s", agent.metric_maximize)
        maximize = agent.metric_maximize

    if maximize is None:
        node.is_buggy = True
        node.metric = WorstMetricValue()
        node.analysis += "\nMetric direction could not be determined."
        return

    returned_maximize = not lower_is_better if type(lower_is_better) is bool else maximize
    if returned_maximize != maximize:
        logger.error("=" * 80)
        logger.error(f"METRIC DIRECTION MISMATCH for Node {node.id}!")
        logger.error(f"  - Returned lower_is_better = {response['lower_is_better']} (maximize={returned_maximize})")
        logger.error(f"  - Pre-determined maximize = {agent.metric_maximize}")
        logger.error("  - Marking this node as BUGGY, will NOT update top candidates")
        logger.error("=" * 80)
        node.is_buggy = True
        node.metric = WorstMetricValue()
        node.analysis = (
            f"{node.analysis}\n\n[ERROR] Metric direction mismatch detected:\n"
            f"- Returned lower_is_better={response['lower_is_better']} (maximize={returned_maximize})\n"
            f"- Expected maximize={agent.metric_maximize}\n"
            f"- Pre-determination reasoning: {agent.metric_maximize_reasoning or 'N/A'}\n"
            f"This node is marked as buggy and will not be considered for best/top candidates."
        )
    else:
        logger.info(f"Node {node.id} metric direction validated: maximize={agent.metric_maximize}")
        node.metric = MetricValue(
            response["metric"], maximize=maximize
        )


def _check_data_leakage(agent, node: SearchNode, response: dict):
    if not (agent.acfg.check_data_leakage and should_check_data_leakage(agent, node)):
        return

    logger.warning(
        f"Node {node.id} triggers data leakage check due to extreme metric value: {node.metric.value}"
    )

    leakage_result = data_leakage_agent.run(agent, node)

    if leakage_result["has_leakage"] and leakage_result["confidence"] in ["high", "medium"]:
        logger.error(
            f"⚠️  Node {node.id} detected data leakage with {leakage_result['confidence']} confidence. "
            f"Quarantining node (is_buggy=True, feasible=False)."
        )
        node.is_buggy = True
        node.is_valid = False
        node.feasible = False
        node.is_terminal = True
        node.metric = WorstMetricValue()
        node.analysis = (
            f"⚠️ DATA LEAKAGE DETECTED (Confidence: {leakage_result['confidence'].upper()})\n\n"
            f"{leakage_result['reason']}\n\n"
            f"The validation metric was {response['metric']:.4f} which is unrealistically extreme due to data leakage. "
            f"To fix this issue, you need to:\n"
            f"1. Carefully review the train/validation split logic\n"
            f"2. Ensure no validation/test data is used during training\n"
            f"3. Check that feature engineering only uses training data statistics\n"
            f"4. Verify data augmentation doesn't leak validation samples\n"
            f"5. Ensure proper temporal/group separation if applicable"
        )
        logger.info("Updated node.analysis with leakage detection details for debugging")
    else:
        if leakage_result["has_leakage"]:
            logger.info(
                f"Node {node.id} has potential leakage but confidence is low. Not marking as buggy."
            )
        else:
            logger.info(
                f"Node {node.id} extreme value is justified: {leakage_result['reason']}"
            )


def _save_to_global_memory(agent, node: SearchNode):
    if agent.global_memory and not node.is_buggy and node.metric and node.metric.value is not None:
        try:
            parent_node = node.parent
            agent.global_memory.save_node(node, parent_node)
        except Exception as e:
            logger.warning(f"[AgentSearch] Failed to save node {node.id} to global memory: {e}")


_COMPILE_ERRORS = ("SyntaxError", "IndentationError", "TabError")

_FINAL_SCORE = re.compile(
    r"^\s*Final Validation Score\s*:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$",
    flags=re.IGNORECASE,
)


def _review_bool(value) -> bool | None:
    if type(value) is bool:
        return value
    if isinstance(value, str):
        value = value.strip().lower()
        if value in ("true", "1", "yes"):
            return True
        if value in ("false", "0", "no"):
            return False
    return None


def _finite_metric(value) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _reported_final_score(output: list[str]) -> float | None:
    for line in reversed("".join(output).splitlines()):
        match = _FINAL_SCORE.fullmatch(line)
        if match:
            return _finite_metric(match[1])
    return None


def run(agent, node: SearchNode, exec_result: ExecutionResult) -> SearchNode:
    node.absorb_exec_result(exec_result)
    has_csv_submission = _check_submission_file(agent, node)
    final_score = _reported_final_score(exec_result.term_out)
    can_fallback = (
        node.exc_type is None and has_csv_submission and final_score is not None
        and agent.metric_maximize is not None
    )
    prompt = {
        "Introduction": _build_introduction(agent),
        "Implementation": wrap_code(node.code),
        "Execution output": wrap_code(node.term_out, lang=""),
    }

    response = None
    if can_fallback:
        # Clean exit + printed score + CSV: the deterministic HARF validator below recomputes
        # MAE/guardrails from the CSV, so an LLM review adds nothing but latency.
        logger.info("[parse] node %s: clean run, metrics delegated to HARF validator (LLM review skipped)", node.id)
        response = {
            "is_bug": False,
            "summary": "Clean run; metrics computed by the deterministic HARF validator (LLM review skipped).",
        }
    elif node.exc_type == "ReviewRejected":
        logger.info("[parse] node %s: rejected by review gate, LLM review skipped", node.id)
        response = {
            "is_bug": True,
            "summary": f"Rejected before execution by the read-only review gate:\n{node.term_out[-2000:]}",
        }
    elif node.exc_type in _COMPILE_ERRORS:
        logger.info("[parse] node %s: %s, LLM review skipped", node.id, node.exc_type)
        response = {
            "is_bug": True,
            "summary": f"Script failed to compile ({node.exc_type}):\n{node.term_out[-2000:]}",
        }
    for _ in range(0 if response else 3):  # retries invalid answers; llm.query already retried failed calls
        logger.info("Agent is parsing execution results for node %s", node.id)
        try:
            review = query(
                system_message=prompt,
                user_message=None,
                func_spec=get_review_func_spec(getattr(agent.acfg, "use_global_memory", False)),
                role="result_parse",
                cfg=agent.cfg,
            )
        except Exception as exc:
            logger.warning("[parse] review unavailable for node %s: %s", node.id, exc)
            break
        if not isinstance(review, dict) or _review_bool(review.get("is_bug")) is None:
            logger.warning("[parse] review for node %s has no boolean is_bug, asking again", node.id)
            continue
        response = {
            **review,
            "is_bug": _review_bool(review["is_bug"]),
            "lower_is_better": _review_bool(review.get("lower_is_better")),
        }
        break

    if response is None:
        logger.error("Execution result parsing failed for node %s", node.id)
        node.is_buggy = True
        node.metric = WorstMetricValue()
        node.analysis = "Execution result parsing failed after multiple attempts."
        return node

    reviewed_metric = _finite_metric(response.get("metric"))
    response["metric"] = final_score if final_score is not None else reviewed_metric
    node.analysis = response.get("summary") or "No summary returned by model."
    _save_code_summary(agent, node, response)
    _determine_buggy(node, response, has_csv_submission)

    if not node.is_buggy:
        val_result = _validate_format_with_retry(agent, node, reported_score=response["metric"])
        if val_result is not None:
            # Check for duplicate predictions (e.g. reverting back to exact seed baseline)
            pred_hash = val_result.get("pred_hash")
            with agent.journal_lock:
                seen_hashes = getattr(agent, "seen_pred_hashes", None)
                if seen_hashes is None:
                    seen_hashes = set()
                    agent.seen_pred_hashes = seen_hashes
                if pred_hash and pred_hash in seen_hashes:
                    node.is_duplicate = True
                    node.is_terminal = True
                    logger.info(
                        "[dedup] node %s produced identical predictions (pred_hash=%s) to a prior node — terminalized",
                        node.id,
                        pred_hash,
                    )
                elif pred_hash:
                    seen_hashes.add(pred_hash)
            # The verified objective includes any guardrail penalty.
            response["metric"] = float(val_result["search_score"])

    if node.is_buggy:
        node.metric = WorstMetricValue()
    else:
        _validate_metric_direction(agent, node, response)
        if not node.is_buggy:
            _check_data_leakage(agent, node, response)

    gate = getattr(agent, "ablation_gate", None)
    if gate is not None:
        gate.apply(agent, node)

    status = "FAIL" if node.is_buggy else ("FEASIBLE" if node.feasible else "NEAR-MISS")
    logger.info(
        "[parse] node %s: %s | search_score=%s | raw_mae=%s | dup=%s",
        node.id,
        status,
        node.metric.value,
        node.raw_mae,
        node.is_duplicate,
    )
    if not node.is_duplicate:
        _save_to_global_memory(agent, node)
    return node
