"""AgentSearch: tree search coordinator; delegates to node_selection, evaluation, execution, solution_manager."""

import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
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
    tournament_agent,
)
from agents.triggers import register_node
from agents.planner import forced_plan_mode
from engine import baseline_val52, node_selection, evaluation, execution, solution_manager
from engine.ablation_gate import PERIODS, AblationGate
from engine.conditions import get_step_progress, is_branch_stagnant
from engine.validation import check_harf_architecture_compliance, compute_normalized_code_hash
from llm import is_provider_error
from utils.data_preview import clean_task_desc

logger = logging.getLogger("MLEvolve")


ExecCallbackType = Callable[[str, str], ExecutionResult]  # (code, node id)

TOURNAMENT_STATE = "tournament_state.json"  # in log_dir, for tools/monitor.py
POST_FUSION = "post_fusion"


@dataclass(eq=False)
class TournamentRound:
    """One Mode 2 round: the slots on one champion and the brief they share."""
    id: int
    champion: SearchNode
    progress_mark: int                              # the gate's progress_step when the round started
    slots: dict[str, str] = field(default_factory=dict)  # slot -> queued | running | done | failed
    brief: str | None = None
    brief_lock: threading.Lock = field(default_factory=threading.Lock)

    def get_brief(self, agent) -> str:
        """Made once, by the slot that asks first; the others wait for it."""
        with self.brief_lock:
            if self.brief is None:
                self.brief = tournament_agent.build_neon_brief(agent, self.champion)
            return self.brief


@dataclass(eq=False)
class Mode2Job:
    """What one worker does next in Mode 2: a tournament slot, or the fusion after an adopted moonshot."""
    slot: str                                       # a tournament slot, or POST_FUSION
    parent: SearchNode                              # the node it expands: the champion
    round: TournamentRound | None = None            # of a slot
    prior: SearchNode | None = None                 # POST_FUSION: the champion the moonshot replaced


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
        # the seed's own validation metrics (first execution-valid node): guardrails and leakage threshold of the rest
        self.baseline_metrics: dict[str, float] | None = None
        self.baseline_submission_path: Path | None = None
        self._baseline_lock = threading.Lock()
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

        self.ablation_gate = AblationGate(cfg) if self.acfg.ablation_gate.use else None
        self._init_tournament()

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

    def register_baseline(self, node: SearchNode, metrics: dict,
                          submission_path: Path | str | None = None) -> bool:
        """Fix the seed's metrics as the run's baseline; False when another node already did."""
        with self._baseline_lock:
            if self.baseline_metrics is not None:
                return False
            path = Path(submission_path).resolve() if submission_path is not None else None
            saved = baseline_val52.save(self.cfg.log_dir, node.id, metrics, submission_path=path)
            self.baseline_submission_path = path
            self.baseline_metrics = saved
        logger.info("[baseline] node %s is the seed: Full MAE %.6f", node.id, self.baseline_metrics["mae_all"])
        return True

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

    def steps_since_progress(self) -> int:
        """Completed steps since the champion changed or the gate's frontier got a stronger node."""
        gate = self.ablation_gate
        return gate.steps_since_progress(self) if gate is not None else 0

    def escalated(self) -> bool:
        return (self.scfg.anchor.use and self.ablation_gate is not None
                and self.steps_since_progress() >= self.scfg.escalate_after)

    def _escalated_operator(self, parent_node: SearchNode) -> str | None:
        """While escalated, part of the steps on the champion's branch make a larger coordinated change
        ("hillclimb") or put near-misses together ("combine"); None = the usual improve / evolution / fusion."""
        champ = node_selection.champion_node(self)
        if not self.escalated() or champ is None or parent_node.branch_id != champ.branch_id:
            return None
        draw = random.random()
        operator = ("hillclimb" if draw < self.scfg.escalate_hillclimb_prob else
                    "combine" if draw < self.scfg.escalate_hillclimb_prob + self.scfg.escalate_combine_prob else None)
        logger.info("[escalate] %d steps without progress: operator=%s for node %s",
                    self.steps_since_progress(), operator or "default", parent_node.id)
        return operator

    # ---- dual engine: Mode 1 (the steady search) <-> Mode 2 (a tournament on the champion)

    def _init_tournament(self) -> None:
        self._tournament_lock = threading.RLock()
        self._tournament_queue: list[Mode2Job] = []
        self._tournament_active: TournamentRound | None = None  # None: Mode 1
        self._tournament_round = 0
        self._last_tournament_end_step = -999
        # (adopted moonshot, the champion it replaced), until a worker fuses them
        self._pending_moonshot_fusion: tuple[SearchNode, SearchNode] | None = None

    def _completed_steps(self) -> int:
        return max(0, len(self.journal) - 1)

    def should_start_tournament(self) -> bool:
        """The search stalled, no round is running and the last one has cooled down."""
        t = getattr(self.scfg, "tournament", None)
        if t is None or not t.use or self.ablation_gate is None or self._tournament_active is not None:
            return False
        champ = node_selection.champion_node(self)
        if champ is None or champ.is_buggy is not False or champ.raw_mae is None:
            return False
        if self._completed_steps() - self._last_tournament_end_step < t.cooldown_steps:
            return False
        return self.steps_since_progress() >= t.plateau_steps

    def _next_mode2_job(self) -> Mode2Job | None:
        """What Mode 2 wants the calling worker to do; None: an ordinary Mode 1 step."""
        with self._tournament_lock:
            self._end_round_on_progress()
            if self._pending_moonshot_fusion is not None:
                winner, prior = self._pending_moonshot_fusion
                self._pending_moonshot_fusion = None
                if node_selection.champion_node(self) is winner:
                    logger.info("[mode2] fusing moonshot %s with the champion it replaced, %s", winner.id, prior.id)
                    return Mode2Job(POST_FUSION, winner, prior=prior)
                logger.info("[mode2] moonshot %s is no longer the champion: no fusion", winner.id)
            if not self._tournament_queue and self.should_start_tournament():
                self._start_round()
            if not self._tournament_queue:
                return None
            job = self._tournament_queue.pop(0)
            job.round.slots[job.slot] = "running"
            logger.info("[mode2] tournament round %d: slot %s started", job.round.id, job.slot)
            self._save_tournament_state()
            return job

    def _start_round(self) -> None:
        champ = node_selection.champion_node(self)
        earlier = max((n.tournament_round or 0 for n in self.journal.nodes), default=0)  # a resumed run's rounds
        self._tournament_round = max(self._tournament_round, earlier) + 1
        rnd = TournamentRound(self._tournament_round, champ, self.ablation_gate.progress_step,
                              dict.fromkeys(tournament_agent.SLOTS, "queued"))
        self._tournament_active = rnd
        self._tournament_queue = [Mode2Job(slot, champ, rnd) for slot in tournament_agent.SLOTS]
        logger.info("[mode2] tournament round %d: %d steps without progress, champion %s, slots %s", rnd.id,
                    self.steps_since_progress(), champ.id, ", ".join(rnd.slots))

    def _end_round_on_progress(self) -> bool:
        """An adoption (or a stronger provisional node) since the round started ends it: back to Mode 1, and the
        slots no worker has started are dropped."""
        rnd = self._tournament_active
        if rnd is None or self.ablation_gate.progress_step == rnd.progress_mark:
            return False
        self._end_round("progress")
        return True

    def _end_round(self, why: str) -> None:
        rnd = self._tournament_active
        self._tournament_active, self._tournament_queue = None, []
        self._last_tournament_end_step = self._completed_steps()
        logger.info("[mode2] tournament round %d ended (%s): back to Mode 1", rnd.id, why)
        self._save_tournament_state()

    def _finish_mode2_job(self, job: Mode2Job, error: Exception | None = None) -> None:
        """A worker is done with `job`. After an LLM provider failure it goes back for another try."""
        retry = error is not None and is_provider_error(error)
        with self._tournament_lock:
            if job.slot == POST_FUSION:
                if retry and self._pending_moonshot_fusion is None:
                    self._pending_moonshot_fusion = (job.parent, job.prior)
                return
            if self._tournament_active is not job.round:
                return  # the round ended while the slot was running
            job.round.slots[job.slot] = "queued" if retry else ("failed" if error is not None else "done")
            if retry:
                self._tournament_queue.append(job)
            if not self._end_round_on_progress() and all(s in ("done", "failed") for s in job.round.slots.values()):
                self._end_round("no adoption")
            else:
                self._save_tournament_state()

    def _run_mode2_job(self, job: Mode2Job) -> SearchNode:
        if job.slot == POST_FUSION:
            node = fusion_agent.run(self, job.parent, explicit_refs=[job.prior])
            node.engine_mode, node.tournament_round = "mode2_post_fusion", job.parent.tournament_round
            return node
        return tournament_agent.run_slot(self, job.parent, job.slot, job.round.id, lambda: job.round.get_brief(self))

    def _schedule_moonshot_fusion(self, node: SearchNode) -> None:
        """An adopted moonshot that costs Calm MAE is next fused with the champion it replaced."""
        t = getattr(self.scfg, "tournament", None)
        gate = self.ablation_gate
        if t is None or not (t.use and t.use_fusion_after_moonshot) or gate is None or not gate.last_adoption:
            return
        winner, prior = gate.last_adoption
        if winner is not node:
            return
        periods = ("pre208", "val52") if getattr(gate, "is_nested", False) else PERIODS
        new, old = (gate.measure(n).scores for n in (winner, prior))
        regressions = [f"{period} {old[period]['calm_mae']:.4f} -> {new[period]['calm_mae']:.4f}"
                       for period in periods if new[period]["calm_mae"] > old[period]["calm_mae"] + 1e-12]
        if regressions:
            with self._tournament_lock:
                self._pending_moonshot_fusion = (winner, prior)
            logger.info("[mode2] moonshot %s adopted with Calm MAE regression (%s): fusion with %s scheduled",
                        winner.id, ", ".join(regressions), prior.id)

    def _save_tournament_state(self) -> None:
        rnd = self._tournament_active
        state = {"mode": "mode2_tournament" if rnd else "mode1", "round": self._tournament_round,
                 "slots": dict(rnd.slots) if rnd else {}, "champion": rnd.champion.id if rnd else None,
                 "last_end_step": self._last_tournament_end_step, "updated": now_iso()}
        try:
            path = Path(self.cfg.log_dir) / TOURNAMENT_STATE
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state), encoding="utf-8")
            tmp.replace(path)
        except OSError as exc:  # only the monitor reads it
            logger.warning("[mode2] could not write %s: %s", TOURNAMENT_STATE, exc)

    def _static_review(self, node: SearchNode) -> str | None:
        pipeline = getattr(self.cfg, "pipeline", None)
        arch_ok, violations = check_harf_architecture_compliance(
            node.code, require_hpo_contract=getattr(pipeline, "require_hpo_contract", True))
        if not arch_ok:
            return "Static architecture/policy violation:\n" + "\n".join(f"- {v}" for v in violations)
        return None

    def _review_candidate(self, node: SearchNode) -> None:
        node.review_rejection = self._static_review(node)
        if node.review_rejection:
            logger.info("Node %s rejected by static policy before code review", node.id)
            return
        if syntax_error_result(node.code) is not None:
            # Interpreter.run reports the compile error without a subprocess; the node
            # then goes straight to debug instead of an LLM review round-trip.
            logger.info(f"Node {node.id} does not compile, skipping code review")
            return
        rejection = code_review_agent.run(self, node)
        node.review_rejection = rejection
        if rejection:
            logger.info(f"Node {node.id} rejected by the read-only review gate; it goes to debug without running")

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
        mode2: Mode2Job | None = None,
    ):
        """Run one search step: select action (draft/debug/improve, or a Mode 2 job), execute, parse, validate."""
        result_node = None
        _root = False

        if mode2 is not None or not parent_node.is_terminal:
            try:
                if mode2 is not None:
                    result_node = self._run_mode2_job(mode2)
                elif self.is_root(parent_node):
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
                    # a fix of a tournament candidate is still that candidate
                    result_node.engine_mode = parent_node.engine_mode
                    result_node.tournament_round = parent_node.tournament_round
                    result_node.tournament_slot = parent_node.tournament_slot

                elif parent_node.is_buggy is False and (operator := self._escalated_operator(parent_node)):
                    if operator == "hillclimb":
                        with forced_plan_mode("hillclimb"):
                            result_node = improve_agent.run(self, parent_node)
                    else:
                        result_node = fusion_agent.run(self, parent_node, combine=True)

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
                if result_node is not None and result_node.step is None:
                    parent_node.children.discard(result_node)  # never reached the journal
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

        job = None
        if not node or node.stage == "root" or node.execution_skipped:
            job = self._next_mode2_job()
            node = job.parent if job is not None else node_selection.select_with_soft_switch(self)
            if node is None:
                return None

        try:
            _root, result_node = self._run_single_step(
                node,
                exec_callback=exec_callback,
                execute_immediately=execute_immediately,
                init_solution_path=init_solution_path,
                mode2=job,
            )
        except Exception as exc:
            if job is not None:
                self._finish_mode2_job(job, exc)
            raise
        if job is not None:
            self._finish_mode2_job(job)

        if result_node:
            metric_value = result_node.metric.value if result_node.metric else None
            logger.info(f"[step] {node.id} → {result_node.id}: metric={metric_value}, best={self.best_metric}")

        if result_node and result_node.metric and result_node.metric.value is not None:
            self._update_best_solution(result_node)

        self.current_step = len(self.journal)

        # Cumulative stats
        total_nodes = len(self.journal)
        n_branches = len(self.branch_all_nodes)
        logger.info(f"[stats] step={self.current_step}, nodes={total_nodes}, branches={n_branches}, best={self.best_metric}")

        if _root or result_node is None:
            return self.virtual_root
        if self.scfg.anchor.use and result_node.is_buggy is False:
            # Anchored search: a finished candidate goes back to the selection, where the frontier decides what is
            # built on (continuing from every new child walked the search down chains of ever worse nodes). Only
            # a failing node keeps its chain, for the debug steps.
            evaluation.backpropagate(result_node, evaluation.get_node_reward(self, result_node))
            return self.virtual_root
        return result_node

    @property
    def best_metric(self) -> float | None:
        """Search score of the current best node (None before the first feasible pass)."""
        return self.best_node.metric.value if (self.best_node and self.best_node.metric) else None

    def _update_best_solution(self, node: SearchNode) -> None:
        solution_manager.update_best_solution(self, node)
        gate = self.ablation_gate
        if getattr(gate, "is_nested", False) and gate.champion is node:
            with self.journal_lock:
                if gate.champion is node and self.best_node is not node and self.best_metric == node.metric.value:
                    # A pure removal can be adopted with an equal transfer score.
                    self.best_node = node
                    solution_manager.save_best_solution(self, node)

    def _execute_and_register(self, node: SearchNode, parent_node: SearchNode | None,
                              exec_callback: ExecCallbackType) -> tuple[SearchNode, bool]:
        """Run the node, parse and validate its result, score it against its branch and add it to the journal.
        Returns the parsed node and whether the search should restart from the root."""
        if not node.review_rejection:
            # Seeds and deferred nodes restored from older journals can bypass the review agent.
            node.review_rejection = self._static_review(node)
        if node.review_rejection:
            exe_res = ExecutionResult(
                term_out=[f"ReviewRejected: candidate rejected before execution.\nReason: {node.review_rejection}\n"],
                exec_time=0.0,
                exc_type="ReviewRejected",
                exc_info={"msg": node.review_rejection},
                exc_stack=[],
            )
        else:
            exe_res = exec_callback(node.code, node.id)
        node = result_parse_agent.run(self, node=node, exec_result=exe_res)
        execution.validate_executed_node(self, node)
        if node.tournament_slot == "moonshot":
            self._schedule_moonshot_fusion(node)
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
            self._update_best_solution(node)
            return node
        except Exception as e:
            logger.exception(f"Exception during deferred node execution: {e}")
            evaluation.backpropagate(node=parent_node, value=0, add_to_tree=False)
            parent_node.sub_expected_child_count()
            raise e
