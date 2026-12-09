"""AgentSearch: tree search coordinator; delegates to node_selection, evaluation, execution, solution_manager."""

import logging
import random
import time
from typing import Callable, List, Dict, Optional

from engine.executor import ExecutionResult, syntax_error_result
from engine.search_node import now_iso, SearchNode, Journal
import utils.data_preview as data_preview
from config import Config
from utils.metric import WorstMetricValue
import threading
import json

from agents import (
    draft_agent, improve_agent, debug_agent,
    evolution_agent, fusion_agent, aggregation_agent,
    code_review_agent,
    result_parse_agent,
)
from agents.triggers import register_node
from engine import node_selection, evaluation, execution, solution_manager
from engine.conditions import get_step_progress, is_branch_stagnant
from engine.validation import compute_normalized_code_hash
from utils.data_preview import clean_task_desc

logger = logging.getLogger("MLEvolve")


ExecCallbackType = Callable[[str, str], ExecutionResult]  # (code, node id)

class AgentSearch:
    def __init__(
            self,
            task_desc: str,
            cfg: Config,
            journal: Journal,
    ):
        self.cfg = cfg
        self.acfg = cfg.agent
        self.scfg = cfg.agent.search
        self.task_desc = clean_task_desc(task_desc, cfg)
        self.journal = journal
        self.data_preview: str | None = None
        self.current_step = 0
        self.virtual_root = SearchNode(parent=None, plan="(root)", code="", metric=WorstMetricValue(),
                                     stage="root")
        self.journal.append(self.virtual_root)
        self.best_node: SearchNode = None
        # normalized code / rounded prediction fingerprints of every node (run.py refills them on resume)
        self.seen_code_hashes: set[str] = set()
        self.seen_pred_hashes: set[str] = set()
        self.journal_lock = threading.Lock()
        self.save_node_lock = threading.Lock()
        self.start_time = time.time()
        self.use_stepwise_generation = getattr(self.acfg, "use_stepwise_generation", True)

        self.next_branch_id = 1
        self.branch_all_nodes: Dict[int, List[SearchNode]] = {}
        self.branch_successful_nodes: Dict[int, List[SearchNode]] = {}
        self.branch_node_count: Dict[int, int] = {}
        self.use_coldstart = cfg.coldstart.use_coldstart
        self.coldstart_description = cfg.coldstart.description

        # Top-N candidates
        self.top_k = self.scfg.top_candidates_size
        self.top_candidates: List[SearchNode] = []

        # Performance stagnation detection
        self.stagnation_threshold = self.scfg.stagnation_window

        self.fusion_draft_count = 0
        self.max_fusion_drafts = cfg.agent.max_fusion_drafts

        self.metric_maximize: bool | None = None
        self.metric_maximize_reasoning: str | None = None
        result_parse_agent.determine_metric_direction(self, task_desc)

        # Global memory
        self.global_memory = None
        if self.acfg.use_global_memory:
            try:
                from agents.memory.global_memory import GlobalMemoryLayer
                memory_dir = str(self.cfg.workspace_dir / "global_memory")
                self.global_memory = GlobalMemoryLayer(
                    memory_dir=memory_dir,
                    embedding_model_path=self.acfg.memory_embedding_model_path,
                    embedding_device=self.acfg.memory_embedding_device,
                    similarity_threshold=self.acfg.memory_similarity_threshold,
                )
                logger.info(f"[AgentSearch] Global memory enabled and initialized at {memory_dir}")
            except Exception as e:
                import traceback
                logger.warning(f"[AgentSearch] Failed to initialize global memory: {e}")
                logger.debug(f"[AgentSearch] Global memory initialization traceback: {traceback.format_exc()}")
                self.global_memory = None
        else:
            logger.info("[AgentSearch] Global memory is disabled by config")

    def _serialize_prompt(self, prompt_complete) -> str | None:
        """Serialize prompt (str or dict) to string for saving in node."""
        if prompt_complete is None:
            return None
        if isinstance(prompt_complete, str):
            return prompt_complete
        elif isinstance(prompt_complete, dict):
            return json.dumps(prompt_complete, ensure_ascii=False, indent=2)
        else:
            return str(prompt_complete)

    def update_data_preview(self):
        base_preview = data_preview.generate(self.cfg.workspace_dir)
        submission_format_warning = """

        ⚠️  CRITICAL SUBMISSION FORMAT NOTE:
        - If you see sample_submission.csv or similar files, those contain the CORRECT submission format
        - The column names in these files are the FINAL AUTHORITY for submission format
        - Always use the column names from the actual sample submission files
        """
        self.data_preview = base_preview + submission_format_warning

    def is_root(self, node: SearchNode):
        return node.id is self.virtual_root.id

    def _skip_unchanged_candidate(self, node: SearchNode) -> bool:
        """Block duplicate code against ANY prior executed/in-flight node across the entire tree."""
        code_hash = compute_normalized_code_hash(node.code)
        node.code_hash = code_hash
        with self.journal_lock:
            if code_hash not in self.seen_code_hashes:
                self.seen_code_hashes.add(code_hash)
                return False

            if node.execution_skipped:
                return True
            node.execution_skipped = True
            node.is_duplicate = True
            node.is_terminal = True
            node.pending_execution = False
            node.metric = WorstMetricValue()
            node.analysis = f"Execution skipped: normalized code duplicate (code_hash={code_hash}) of an existing node."
            node.finish_time = now_iso()
            self.journal.append(node)
        logger.info("[skip] node %s matches existing code_hash=%s — skipped", node.id, code_hash)
        return True

    def _review_candidate(self, node: SearchNode) -> None:
        if syntax_error_result(node.code) is not None:
            # Interpreter.run reports the compile error without a subprocess; the node
            # then goes straight to debug instead of an LLM review round-trip.
            logger.info(f"Node {node.id} does not compile, skipping code review")
            return
        reviewed_code = code_review_agent.run(self, node)
        if reviewed_code.strip() != node.code.strip() and syntax_error_result(reviewed_code) is not None:
            logger.warning(f"Node {node.id} review patch breaks compilation, keeping pre-review code")
            return
        if reviewed_code.strip() != node.code.strip():
            logger.info(f"Node {node.id} code has been reviewed and modified")
            node.code = reviewed_code
        else:
            logger.info(f"Node {node.id} code unchanged after review")

    def prepare_initial_draft(self, plan: str, prompt):
        code, prompt_complete = draft_agent.code_initial_draft(self, plan, prompt)
        node = SearchNode(plan=plan, code=code, stage="draft")
        self._review_candidate(node)
        return node, prompt_complete

    def register_initial_draft(self, node: SearchNode, prompt) -> None:
        root = self.virtual_root
        node.parent = root
        node.local_best_node = root
        node.lock = True
        node.pending_execution = True
        root.children.add(node)
        root.add_expected_child_count()
        register_node(self, node, prompt, new_branch=True)

    def _run_single_step(
        self,
        parent_node: SearchNode,
        exec_callback: ExecCallbackType,
        execute_immediately: bool = True,
        init_solution_path: Optional[str] = None,
    ):
        """Run one search step: select action (draft/debug/improve), execute, parse, validate."""
        result_node = None
        _root = False

        if not parent_node.is_terminal:
            try:
                if self.is_root(parent_node):
                    if parent_node.reached_child_limit(scfg=self.scfg):
                        logger.info("🎯 Regular draft limit reached, triggering multi-branch aggregation (conditions already checked in select())")
                        result_node = aggregation_agent.run(self, parent_node=parent_node)
                        if result_node:
                            result_node.lock = True
                            logger.info(f"[_run_single_step] Aggregation branch node {result_node.id} is locked.")
                        else:
                            logger.info("Aggregation failed or limit reached, skipping. Will continue normal search.")
                            result_node = None
                    else:
                        result_node = draft_agent.run(self, init_solution_path=init_solution_path)
                        result_node.lock = True
                        logger.info(f"[_run_single_step] Draft node {result_node.id} is locked.")
                elif parent_node.is_buggy or parent_node.is_valid is False:
                    result_node = debug_agent.run(self, parent_node)

                elif parent_node.is_buggy is False:
                    step_progress = get_step_progress(self)
                    can_use_fusion = step_progress >= float(getattr(self.scfg, "fusion_min_step_ratio", 0.45))
                    is_from_topk = getattr(parent_node, '_topk_triggered', False)
                    stagnation_threshold = self.scfg.topk_stagnation_threshold if is_from_topk else self.scfg.branch_stagnation_threshold
                    if is_from_topk:
                        logger.info(f"🎯 Exploitation mode: using relaxed stagnation threshold ({stagnation_threshold} attempts)")

                    if is_branch_stagnant(self, parent_node.branch_id, threshold=stagnation_threshold):
                        evo_ok = getattr(self.acfg, "use_evolution", True)
                        fus_ok = getattr(self.acfg, "use_fusion", True) and can_use_fusion
                        if evo_ok and fus_ok:
                            if random.random() < self.acfg.fusion_vs_evolution_prob:
                                logger.info(f"🎯 Triggering fusion for stagnant node {parent_node.id} (step_progress={step_progress:.1%})")
                                result_node = fusion_agent.run(self, parent_node)
                            else:
                                logger.info(f"🎯 Triggering intra-branch evolution for stagnant node {parent_node.id} (step_progress={step_progress:.1%})")
                                result_node = evolution_agent.run(self, parent_node)
                        elif fus_ok:
                            logger.info(f"🎯 Triggering fusion for stagnant node {parent_node.id} (evolution disabled)")
                            result_node = fusion_agent.run(self, parent_node)
                        elif evo_ok:
                            logger.info(f"🔄 Using evolution for stagnant node {parent_node.id}")
                            result_node = evolution_agent.run(self, parent_node)
                        else:
                            logger.info(f"🔄 Stagnant but evolution/fusion both disabled, falling back to improve for node {parent_node.id}")
                            result_node = improve_agent.run(self, parent_node)
                    else:
                        logger.info(f"🔄 Using normal improve for node {parent_node.id}")
                        result_node = improve_agent.run(self, parent_node)

                else:
                    logger.warning(f"[_run_single_step] node {parent_node.id} is_buggy is None.")

                if result_node:
                    if init_solution_path:
                        logger.info(f"Node {result_node.id} from init_solution, skipping code review")
                    else:
                        self._review_candidate(result_node)

                    if self._skip_unchanged_candidate(result_node):
                        return True, result_node

                    if not execute_immediately:
                        logger.info(f"Node {result_node.id} code generated and reviewed, execution deferred")
                        result_node.pending_execution = True
                        return _root, result_node
                    result_node, _root = self._execute_and_register(result_node, parent_node, exec_callback)

            except Exception as e:
                logger.warning(f"Step failed for parent {parent_node.id}, rolling back expected child count and propagating zero reward.")
                evaluation.backpropagate(node=parent_node, value=0, add_to_tree=False)
                parent_node.sub_expected_child_count()
                raise e

        else:
            evaluation.backpropagate(node=parent_node, value=0)
            _root = True
        return _root, result_node

    def step(
        self,
        node: SearchNode,
        exec_callback: ExecCallbackType,
        execute_immediately: bool = True,
        init_solution_path: Optional[str] = None,
    ) -> SearchNode | None:
        if not self.journal.nodes or self.data_preview is None:
            self.update_data_preview()

        if not node or node.stage == "root" or node.execution_skipped:
            node = node_selection.select_with_soft_switch(self)
            if node is None:
                return None

        _root, result_node = self._run_single_step(
            node,
            exec_callback=exec_callback,
            execute_immediately=execute_immediately,
            init_solution_path=init_solution_path,
        )

        if result_node:
            metric_value = result_node.metric.value if result_node.metric else None
            logger.info(f"[step] {node.id} → {result_node.id}: metric={metric_value}, best={self.best_metric}")

        if result_node and result_node.metric and result_node.metric.value is not None:
            solution_manager.update_best_solution(self, result_node)

        self.current_step = len(self.journal)

        # Cumulative stats
        total_nodes = len(self.journal)
        n_branches = len(self.branch_all_nodes)
        logger.info(f"[stats] step={self.current_step}, nodes={total_nodes}, branches={n_branches}, best={self.best_metric}")

        if _root or result_node is None:
            return self.virtual_root
        else:
            return result_node

    @property
    def best_metric(self) -> float | None:
        """Search score of the current best node (None before the first feasible pass)."""
        return self.best_node.metric.value if (self.best_node and self.best_node.metric) else None

    def _execute_and_register(self, node: SearchNode, parent_node: SearchNode | None,
                              exec_callback: ExecCallbackType) -> tuple[SearchNode, bool]:
        """Run the node, parse and validate its result, score it against its branch and add it to the journal.
        Returns the parsed node and whether the search should restart from the root."""
        exe_res = exec_callback(node.code, node.id)
        node = result_parse_agent.run(self, node=node, exec_result=exe_res)
        execution.validate_executed_node(self, node)
        logger.info(f"Node {node.id} executed: metric={node.metric.value}, is_buggy={node.is_buggy}")
        node.finish_time = now_iso()

        if parent_node and parent_node.is_buggy and node.is_buggy is False:
            parent_node.is_debug_success = True

        to_root = evaluation.check_improvement(self, node, parent_node)
        with self.journal_lock:
            if self.best_node and node.metric.maximize and self.best_node.metric.maximize != node.metric.maximize:
                raise ValueError("New node's metric is inconsistent with metrics in the journal. "
                                 "Returning to the parent node to regenerate.")
            self.journal.append(node)
        return node, to_root

    def execute_deferred_node(self, node: SearchNode, exec_callback: ExecCallbackType) -> SearchNode:
        """Execute a node that was generated and reviewed but not yet run (pending_execution=True)."""
        if not getattr(node, "pending_execution", False):
            logger.warning(f"Node {node.id} is not marked for deferred execution")
            return node

        if self._skip_unchanged_candidate(node):
            return self.virtual_root

        logger.info(f"Executing deferred node {node.id}")
        parent_node = node.parent
        try:
            node, _ = self._execute_and_register(node, parent_node, exec_callback)
            node.pending_execution = False
            solution_manager.update_best_solution(self, node)
            return node
        except Exception as e:
            logger.exception(f"Exception during deferred node execution: {e}")
            evaluation.backpropagate(node=parent_node, value=0, add_to_tree=False)
            parent_node.sub_expected_child_count()
            raise e
