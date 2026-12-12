"""SearchNode: solution tree node (code, execution, evaluation, search metadata)."""

import copy
import difflib
import logging
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Literal, Optional

from dataclasses_json import DataClassJsonMixin
from engine.executor import ExecutionResult
from config import SearchConfig
from utils.metric import MetricValue, gain
from utils.response import trim_long_string

logger = logging.getLogger("MLEvolve")
MEMORY_FULL_ATTEMPTS = 20
STAGES = ("root", "improve", "debug", "draft", "fusion_draft", "evolution", "fusion",
          "tournament_orthodox_1", "tournament_orthodox_2", "tournament_moonshot")


@dataclass(eq=False)
class SearchNode(DataClassJsonMixin):
    """Solution tree node: code, execution results, evaluation, and search metadata."""

    # ---- code & plan ----
    code: str
    plan: str = field(default=None, kw_only=True)  # type: ignore
    prompt_input: str | None = field(default=None, kw_only=True)  # type: ignore

    # ---- general attrs ----
    step: int = field(default=None, kw_only=True)  # type: ignore
    id: str = field(default_factory=lambda: uuid.uuid4().hex, kw_only=True)
    ctime: float = field(default_factory=lambda: time.time(), kw_only=True)
    parent: Optional["SearchNode"] = field(default=None, kw_only=True)
    children: set["SearchNode"] = field(default_factory=set, kw_only=True)

    # ---- execution info ----
    _term_out: list[str] = field(default=None, kw_only=True)  # type: ignore
    exec_time: float = field(default=None, kw_only=True)  # type: ignore
    execution_skipped: bool = field(default=False, kw_only=True)
    review_rejection: str | None = field(default=None, kw_only=True)  # ⑨ gate reason; node is not executed
    exc_type: str | None = field(default=None, kw_only=True)
    exc_info: dict | None = field(default=None, kw_only=True)
    exc_stack: list[tuple] | None = field(default=None, kw_only=True)

    # ---- evaluation ----
    analysis: str = field(default=None, kw_only=True)  # type: ignore
    metric: MetricValue = field(default=None, kw_only=True)  # type: ignore
    is_buggy: bool = field(default=None, kw_only=True)  # type: ignore
    is_valid: bool = field(default=None, kw_only=True)  # type: ignore
    feasible: bool = field(default=False, kw_only=True)
    raw_mae: float | None = field(default=None, kw_only=True)
    transfer_score: float | None = field(default=None, kw_only=True)  # nested measurement before search/gate penalties
    search_score: float | None = field(default=None, kw_only=True)
    pred_hash: str | None = field(default=None, kw_only=True)
    code_hash: str | None = field(default=None, kw_only=True)
    is_duplicate: bool = field(default=False, kw_only=True)
    provisional: bool = field(default=False, kw_only=True)  # ablation gate: a base to build on, not the best node

    # ---- dual engine (engine/agent_search.py); the defaults are those of journals written before it ----
    engine_mode: str = field(default="mode1", kw_only=True)  # mode1 | mode2_tournament | mode2_post_fusion
    tournament_round: int | None = field(default=None, kw_only=True)
    tournament_slot: str | None = field(default=None, kw_only=True)  # orthodox_1 | orthodox_2 | moonshot

    # ---- search / MCTS ----
    stage: Literal["root", "improve", "debug", "draft", "fusion_draft", "evolution", "fusion",
                   "tournament_orthodox_1", "tournament_orthodox_2", "tournament_moonshot"]
    visits: int = field(default=0, kw_only=True)
    total_reward: float = field(default=0.0, kw_only=True)
    is_terminal: bool = field(default=False, kw_only=True)
    _uct: float = field(default=0.0, kw_only=True)
    local_best_node: Optional["SearchNode"] = field(default=None, kw_only=True)
    is_debug_success: bool = field(default=False, kw_only=True)
    continue_improve: bool = field(default=False, kw_only=True)
    improve_failure_depth: int = field(default=0, kw_only=True)
    lock: bool = field(default=False, kw_only=True)
    child_count_lock: bool = threading.Lock()
    expected_child_count: int = field(default=0, kw_only=True)
    finish_time: str = field(default=None, kw_only=True)
    created_time: str = field(default=None, kw_only=True)

    # ---- Bayesian sampling ----
    alpha: int = field(default=1, kw_only=True)
    beta: int = field(default=1, kw_only=True)

    # ---- branch management ----
    branch_id: Optional[int] = field(default=None, kw_only=True)
    from_topk: bool = field(default=False, kw_only=True)
    code_summary: Optional[str] = field(default=None, kw_only=True)
    work_dir: Optional[str] = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.parent is not None:
            self.parent.children.add(self)
        if self.stage not in STAGES:
            raise ValueError(f"Invalid stage: {self.stage}")

    # ---- base node properties ----

    @property
    def stage_name(self) -> str:
        """Inferred stage based on parent relationship."""
        if self.parent is None:
            return "draft"
        return "debug" if self.parent.is_buggy else "improve"

    def absorb_exec_result(self, exec_result: ExecutionResult):
        """Absorb the result of executing the code from this node."""
        self._term_out = exec_result.term_out
        self.exec_time = exec_result.exec_time
        self.exc_type = exec_result.exc_type
        self.exc_info = exec_result.exc_info
        self.exc_stack = exec_result.exc_stack

    @property
    def term_out(self) -> str:
        return trim_long_string("".join(self._term_out))

    def __eq__(self, other):
        return isinstance(other, SearchNode) and self.id == other.id

    def __hash__(self):
        return hash(self.id)

    @property
    def debug_depth(self) -> int:
        if self.stage_name != "debug":
            return 0
        return self.parent.debug_depth + 1  # type: ignore

    # ---- search methods ----

    
    def uct_value(self, exploration_constant: float = 1.414) -> float:
        """
        Calculate the UCT (Upper Confidence Bound for Trees) value of the current node.
        UCT = Q + c * sqrt(ln(N) / n), where:
        - Q = total_reward / visits (average reward)
        - c = exploration_constant (exploration constant, default is sqrt(2))
        - N = parent_visits (number of visits to the parent node)
        - n = visits (number of visits to the current node)
        """
        parent_visits: int | None = None
        if self.parent:
            parent_visits = self.parent.visits
        if self.visits == 0:
            return float('inf')  # Unvisited nodes have the highest priority
        exploitation = self.total_reward / self.visits
        exploration = exploration_constant * (math.log(parent_visits) / self.visits) ** 0.5
        self._uct = exploitation + exploration
        return self._uct

    def reached_child_limit(self, scfg: SearchConfig, for_topk: bool = False) -> bool:
        """Whether this node has reached its child limit (draft/improve/debug). for_topk uses higher limit."""
        with self.child_count_lock:
            if self.step == 0:
                regular_draft_count = sum(1 for child in self.children if child.stage == "draft")
                # expected_child_count includes in-flight children; estimate in-flight drafts
                in_flight = max(0, self.expected_child_count - len(self.children))
                regular_expected = regular_draft_count + in_flight
                logger.info(f"[reached_child_limit] node {self.id} regular_draft_count={regular_draft_count}, in_flight={in_flight}, limit={scfg.num_drafts}")
                return regular_expected >= scfg.num_drafts
            else:
                if self.is_buggy:
                    if self.has_no_bug_child():
                        return True
                    else:
                        return self.expected_child_count >= scfg.num_bugs
                else:
                    if for_topk:
                        topk_max_improves = getattr(scfg, 'topk_max_improves', 10)
                        return self.expected_child_count >= topk_max_improves
                    else:
                        regular_expected = sum(
                            1 for child in self.children
                            if not getattr(child, 'from_topk', False)
                        )
                        regular_expected += (self.expected_child_count - len(self.children))
                        return regular_expected >= scfg.num_improves

    
    def update(self, result, add=True):
        if add:
            self.visits += 1
            self.total_reward += result
        
    def has_no_bug_child(self):
        for child in self.children:
            if not child.execution_skipped and not child.is_buggy:
                return True
        return False

    def fetch_child_memory(self, include_code=False):
        """Build memory string from children for the model (include draft nodes; optionally include code diff)."""
        logger.info("fetch_child_memory")
        summary = []

        candidates = [n for n in self.children
                      if n.execution_skipped or n.is_buggy is not None or n.stage == "draft"]

        # The metric direction is carried by MetricValue.maximize. Without it a
        # minimize metric (RMSE, MAE, logloss) is ranked backwards and the model
        # is shown the worst sibling as "Attempt #1". Same convention as
        # engine/conditions.py: fall back to maximize when unknown.
        maximize = next(
            (n.metric.maximize for n in candidates
             if n.metric is not None and n.metric.maximize is not None),
            True,
        )
        missing = float('-inf') if maximize else float('inf')

        sorted_children = sorted(
            candidates,
            key=lambda n: (
                n.is_buggy is False,
                n.is_buggy is not None,
                (n.metric.value if (n.metric and n.metric.value is not None)
                 else missing) * (1 if maximize else -1)
            ),
            reverse=True
        )

        for idx, n in enumerate(sorted_children, 1):
            summary_part = f"Attempt #{idx}:\n"
            # a frontier node collects dozens of children: the best MEMORY_FULL_ATTEMPTS in full, the rest in brief
            design = str(n.plan) if idx <= MEMORY_FULL_ATTEMPTS else trim_long_string(str(n.plan), 400)
            summary_part += f"Design: {design}\n"

            if include_code and self.code and n.code:
                code_diff = self._compute_code_diff(self.code, n.code)
                if code_diff:
                    summary_part += f"Code Changes:\n{code_diff}\n"
                else:
                    summary_part += "Code Changes: (minimal or formatting changes only)\n"

            if n.execution_skipped:
                summary_part += f"Status: {n.analysis}\n"
            elif n.is_buggy is None:
                summary_part += "Status: Code generated, execution pending (will run in parallel with other drafts).\n"
            elif n.is_buggy is True:
                summary_part += "Results: The implementation of this design has bugs.\n"
                summary_part += "Insight: Using a different approach may not result in the same bugs as the above approach.\n"
            else:
                summary_part += self._success_lines(n)

            summary.append(summary_part)

        if len(summary) == 0:
            summary.append("")
        else:
            total_attempts = len(sorted_children)
            skipped = sum(n.execution_skipped for n in sorted_children)
            pending = [n for n in sorted_children if not n.execution_skipped and n.is_buggy is None]
            executed = [n for n in sorted_children if n.is_buggy is not None]
            successful = [n for n in executed if n.is_buggy is False]

            stats_parts = []
            if skipped:
                stats_parts.append(f"{skipped} skipped (unchanged code)")
            if pending:
                stats_parts.append(f"{len(pending)} pending execution")
            if executed:
                stats_parts.append(f"{len(executed)} executed")
                if successful:
                    values = [n.metric.value for n in successful
                              if n.metric and n.metric.value is not None]
                    best_metric = max(values) if maximize else min(values)
                    stats_parts.append(f"{len(successful)} successful (best: {best_metric:.4f})")
                else:
                    stats_parts.append("0 successful (all failed or buggy)")

            stats = f"Summary: {total_attempts} total attempts - " + ", ".join(stats_parts)
            summary.insert(0, stats + "\n")

        return "\n-------------------------------\n".join(summary)

    def _success_lines(self, n) -> str:
        """Results / Validation Metric / Execution Time lines of a successful node."""
        out = f"Results: {n.analysis}\n" if n.analysis else ""
        if n.metric and n.metric.value is not None:
            out += f"Validation Metric: {self._format_metric_change(n)}\n"
        if n.exec_time is not None:
            out += f"Execution Time: {n.exec_time:.2f}s\n"
        return out

    def _format_metric_change(self, node) -> str:
        """Format metric change for display (respects maximize/minimize)."""
        if not node.metric or node.metric.value is None:
            return "N/A"
        current_val = node.metric.value
        parent = node.parent
        if parent and parent.is_buggy is False and parent.metric and parent.metric.value is not None:
            improvement = gain(current_val, parent.metric.value, node.metric.maximize)
            direction = "↑" if improvement > 0 else "↓" if improvement < 0 else "→"
            return f"{parent.metric.value:.4f} → {current_val:.4f} ({improvement:+.4f} {direction})"
        return f"{current_val:.4f}"

    def _compute_code_diff(self, parent_code: str, child_code: str, context_lines: int = 3) -> str:
        """Compute formatted diff between parent and child code."""
        parent_lines = parent_code.splitlines(keepends=True)
        child_lines = child_code.splitlines(keepends=True)

        diff = difflib.unified_diff(
            parent_lines,
            child_lines,
            fromfile='Parent Code',
            tofile='Modified Code',
            lineterm='',
            n=context_lines
        )

        diff_lines = list(diff)
        if not diff_lines:
            return ""

        formatted_diff = []
        for line in diff_lines[2:]:
            if line.startswith('@@'):
                continue
            elif line.startswith('+') and not line.startswith('+++'):
                formatted_diff.append(f"  + {line[1:]}")
            elif line.startswith('-') and not line.startswith('---'):
                formatted_diff.append(f"  - {line[1:]}")
            elif not line.startswith(('---', '+++')):
                if len(formatted_diff) < 100:
                    formatted_diff.append(f"    {line}")

        if len(formatted_diff) > 100:
            formatted_diff = formatted_diff[:100]
            formatted_diff.append("  ... (diff truncated, too many changes)")

        return '\n'.join(formatted_diff) if formatted_diff else ""

    def add_expected_child_count(self):
        with self.child_count_lock:
            self.expected_child_count += 1
            logger.info(f"current {self.id} expected_child_count is {self.expected_child_count}.")
            
            
    def sub_expected_child_count(self):
        with self.child_count_lock:
            self.expected_child_count -= 1
            logger.info(f"current {self.id} expected_child_count is {self.expected_child_count}.")

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop('child_count_lock', None) 
        return state
    
    def __setstate__(self, state):
        self.__dict__.update(state)
        self.child_count_lock = threading.Lock()
    
    def generate_node_trajectory(self, need_code=False) -> str:
        """Return formatted trajectory string for this node."""
        summary_part = ""
        if hasattr(self, 'branch_id') and self.branch_id:
            summary_part += f"Branch ID: {self.branch_id}\n"

        summary_part += f"Stage: {self.stage.upper()}\n"
        if self.plan:
            summary_part += f"Design: {self.plan}\n"

        if self.code and need_code:
            summary_part += f"Code: {self.code}\n"

        if self.execution_skipped:
            summary_part += f"Status: {self.analysis}\n"
        elif self.is_buggy is True:
            summary_part += "Results: The implementation of this design has bugs.\n"
            if self.analysis:
                summary_part += f"Analysis: {self.analysis}\n"
        elif self.is_buggy is False:
            summary_part += self._success_lines(self)
        else:
            summary_part += "Results: Step not yet executed.\n"
            logger.warning(f"Node {self.id} is not executed.")
        
        return summary_part
    
    def get_root_to_current_trajectory(self, max_steps: int = None) -> str:
        """Formatted trajectory from the root to this node ("Step 1: ...", ...), optionally the last max_steps."""
        steps = []
        current = self
        while current and current.parent:
            steps.append(current.generate_node_trajectory())
            current = current.parent
            if max_steps and len(steps) >= max_steps:
                break
        return "\n-------------------------------\n".join(
            f"Step {i}:\n{step}" for i, step in enumerate(reversed(steps), 1))


# ---------------------------------------------------------------------------
# Journal — ordered collection of SearchNodes forming the solution tree
# ---------------------------------------------------------------------------

@dataclass
class Journal(DataClassJsonMixin):
    """A collection of nodes representing the solution tree."""

    nodes: list[SearchNode] = field(default_factory=list)

    def __getitem__(self, idx: int) -> SearchNode:
        return self.nodes[idx]

    def __len__(self) -> int:
        return len(self.nodes)

    def append(self, node: SearchNode) -> None:
        node.step = len(self.nodes)
        self.nodes.append(node)

    @property
    def draft_nodes(self) -> list[SearchNode]:
        """Return a list of nodes representing initial coding drafts"""
        return [n for n in self.nodes if n.parent is None]

    @property
    def good_nodes(self) -> list[SearchNode]:
        """Return a list of nodes that are not considered buggy by the agent."""
        return [n for n in self.nodes if not n.execution_skipped and not n.is_buggy]

    @property
    def feasible_nodes(self) -> list[SearchNode]:
        """Return nodes that passed execution, architecture, leakage, AND all RMSE/Volatile guardrails."""
        return [
            n for n in self.good_nodes
            if getattr(n, "feasible", False) and not getattr(n, "is_duplicate", False)
            and n.metric is not None and n.metric.value is not None
        ]

    def get_best_node(self, only_good=True) -> None | SearchNode:
        """Return the best FEASIBLE solution found so far (never returns an infeasible guardrail-miss)."""
        if only_good:
            nodes = self.feasible_nodes
            if not nodes:
                return None
        else:
            nodes = self.nodes
        return max(nodes, key=lambda n: n.metric)


def now_iso() -> str:
    """Local timestamp stored on nodes (created_time / finish_time)."""
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def get_path_to_node(journal: Journal, node_id: str) -> list[str]:
    path = [node_id]
    node2parent = {n.id: n.parent.id for n in journal.nodes if n.parent is not None}
    while node_id in node2parent:
        parent_id = node2parent[node_id]
        path.append(parent_id)
        node_id = parent_id
    return path[::-1]


def get_longest_path(journal: Journal) -> list[str]:
    longest_path = []
    for node in journal.nodes:
        path = get_path_to_node(journal, node.id)
        if len(path) > len(longest_path):
            longest_path = path
    return longest_path


def filter_on_path(journal: Journal, path: list[str]) -> Journal:
    journal_copy = copy.deepcopy(journal)
    journal_copy.nodes = [n for n in journal_copy.nodes if n.id in path]
    for n in journal_copy.nodes:
        n._term_out = "<OMITTED>"
        n.exc_stack = "<OMITTED>"
    return journal_copy


def filter_for_best_path(journal: Journal, best_node: str) -> Journal:
    path_to_best = get_path_to_node(journal, best_node)
    return filter_on_path(journal, path_to_best)


def filter_for_longest_path(journal: Journal) -> Journal:
    longest_path = get_longest_path(journal)
    return filter_on_path(journal, longest_path)


def filter_journal(journal: Journal) -> Journal:
    best_node = journal.get_best_node(only_good=True)
    if best_node is not None:
        return filter_for_best_path(journal, best_node.id)
    else:
        return filter_for_longest_path(journal)

