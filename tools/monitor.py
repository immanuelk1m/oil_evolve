"""Live, read-only terminal dashboard for the MLEvolve HARF search (port of golab's commodity monitor).

    harf                                              # wrapper in ~/.local/bin; same as below
    python tools/monitor.py                           # history view, refresh every 2 s
    python tools/monitor.py --view live --once        # print one frame of the live view and exit

Keys: 1 history (leaderboard, LLM routing, live log, seed files) · 2 live (SOTA, chart, recent nodes, events)
· tab switch · v only runs with the live run's variables / all runs · q quit.

The adoption gate's state is shown too: ◇ marks a provisional node (better than the champion but not
clear enough to replace it; the search builds on it), and the live view's stats panel lists the frontier
and how many steps have passed without progress (the search escalates to larger changes after
`search.escalate_after`).

Every panel covers the runs under runs/*_harf_* that may read the same variables as the run on screen (its data
folder: splits/val52 = the fair pipeline's validation origins, harf_task/data14 = 14 variables, harf_task/data =
138), because their scores do not compare; `v` or `--vars all` shows every run. They are numbered on one cumulative step axis; a resumed run's
copied nodes count only in the run that made them. The score is
Full MAE (lower is better); the dashed line is the baseline: a fair run's own seed on val52
(logs/baseline_val52.json), the paper baseline on the evaluation period for older runs. Only the running count and the
event tail are about the run in progress, and so is the LLM routing table: the model/effort/CLI each role of that
run calls, from the `[mode]` line run.py logs at start (effort caps applied) and logs/config.yaml.

It only reads files the run already writes (logs/journal.json, logs/config.yaml, logs/MLEvolve.log),
so starting or quitting it never affects the search.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import functools
import json
import math
import os
import re
import select
import sys
import termios
import time
import tty
from pathlib import Path

import yaml
from rich import box
from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
RUN_GLOB = "*_harf_*"
LOG_TAIL_BYTES = 4 << 20


def _load_constants():
    """harf_runtime/constants.py, loaded by path: it has no dependencies, while importing the harf_runtime
    package would pull in numpy/pandas (the TUI only needs rich + pyyaml)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("harf_constants", ROOT / "harf_runtime" / "constants.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


C = _load_constants()
EPS = 1e-6  # a re-run of the baseline differs in the last digits, which must not count as a win
FAIR_DATA = ("val52", "val260")
EVAL_BASE = {"full": C.BASELINE_FULL_MAE, "rmse": C.BASELINE_FULL_RMSE, "volatile": C.BASELINE_VOLATILE_MAE,
             "volatile_rmse": C.BASELINE_VOLATILE_RMSE, **C.BASELINE_BY_HORIZON, **C.BASELINE_BY_TARGET}
BASE = dict(EVAL_BASE)  # the baseline on screen; set_base() switches it to the run's own
TARGETS = list(C.TARGET_SHORT.values())
HORIZONS = list(C.BASELINE_BY_HORIZON)
BASE_METRICS = {"full": "mae_all", "rmse": "rmse_all", "volatile": "volatile_mae", "volatile_rmse": "volatile_rmse",
                **{h: f"mae_{h}" for h in HORIZONS}, **{short: f"mae_{t}" for t, short in C.TARGET_SHORT.items()}}
VAL52_BASE_METRICS = {"full": "val52_mae", "rmse": "val52_rmse", "volatile": "val52_vol_mae",
                      "volatile_rmse": "val52_vol_rmse"}
STAGE_NAMES = {"split": "Split & Seal", "evolution": "Evolution", "lineage_audit": "Lineage Audit",
               "hpo": "HPO", "sealed_eval": "Sealed Eval",
               "leaderboard": "Leaderboard", "done": "Done"}


def set_base(run_dir: Path, data: str) -> None:
    """Load the fair run's seed metrics or the evaluation baseline for a legacy run."""
    if data not in FAIR_DATA:
        BASE.update(EVAL_BASE)
        return
    try:
        metrics = json.loads((run_dir / "logs" / "baseline_val52.json").read_text())["metrics"]
    except (OSError, ValueError, KeyError):
        metrics = {}
    BASE.update({k: float(metrics.get(name, math.nan)) for k, name in BASE_METRICS.items()})
    if data == "val260":
        BASE.update({k: float(metrics[name]) for k, name in VAL52_BASE_METRICS.items()
                     if metrics.get(name) is not None})


def base_ref() -> float | None:
    """The chart's baseline line."""
    return None if math.isnan(BASE["full"]) else BASE["full"]


def base_label(data: str) -> str:
    what = "seed on val52" if data in FAIR_DATA else "original HARF (2026-05-09)"
    if math.isnan(BASE["full"]):
        return f"{what}: not run yet"
    return f"{what} Full MAE {BASE['full']:.6f} · Volatile {BASE['volatile']:.4f}"


def stage_text(run_dir: Path) -> str:
    """Where the fair pipeline is (pipeline_state.json); "" for the runs before it."""
    try:
        state = json.loads((run_dir / "pipeline_state.json").read_text())
    except (OSError, ValueError):
        return ""
    stage = state.get("stage")
    text = f"stage: {STAGE_NAMES.get(stage, stage)}"
    status = ((state.get("stages") or {}).get(stage) or {}).get("status")
    if status in ("failed", "interrupted"):
        text += f" ({status})"
    if stage == "hpo":
        count = sum((p / "result.json").is_file() or (p / "val260_run" / "result.json").is_file()
                    for p in (run_dir / "hpo" / "trials").glob("t_*"))
        text += f" ({count} trials run)"
    return text


class _LenientLoader(yaml.SafeLoader):
    """The saved run config holds python/* tags (PosixPath etc.); read them as plain values."""


def _python_tag(loader, suffix, node):
    if suffix.startswith("object/apply:pathlib") and isinstance(node, yaml.SequenceNode):
        return "/".join(str(part) for part in loader.construct_sequence(node))
    return None


_LenientLoader.add_multi_constructor("tag:yaml.org,2002:python/", _python_tag)

PROGRESS_RE = re.compile(r"Progress: (\d+)/(\d+) steps completed, (\d+) tasks running")
LINE_TS_RE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+\] (\w+): (.*)$")
# run.py logs the routing it applied once at start: "[mode] mixed: draft=gemini-4-neon/high coder=claude-opus-5-5/medium …"
MODE_RE = re.compile(r"\[mode\] (\S+): (.*)")
EVENT_MARKS = ("📤", "✅", "❌", "🏁", "⏹️", "♻️", "🚀", "marked as buggy", "New best", "429", "rate limit")
METRIC_RES = {
    "full": re.compile(r"Full MAE\s*[:=]\s*([\d.]+)"),
    "rmse": re.compile(r"Full RMSE\s*:\s*([\d.]+)"),
    "volatile": re.compile(r"Volatile\s*:\s*MAE=([\d.]+)"),
    "volatile_rmse": re.compile(r"Volatile\s*:.*?\|\s*RMSE=([\d.]+)"),
    **{k: re.compile(rf"\b{k}=([\d.]+)") for k in HORIZONS + TARGETS},
}
NESTED_METRIC_RES = {
    key: re.compile(rf"^\s*{label} \| [^\n|]+ \| ([\d.]+)", re.M)
    for key, label in (("full", "MAE_full"), ("rmse", "RMSE_full"), ("volatile", "MAE_volatile"),
                       ("volatile_rmse", "RMSE_volatile"))
}


VARIABLE_SHORT = {
    **C.TARGET_SHORT, "Idx_SnPVIX": "VIX", "USEPUINDXD": "EPU", "GPRD": "GPR", "GPRD_ACT": "GPR-Acts",
    "GPRD_THREAT": "GPR-Threats", "N10D": "GPR-N10D", "Com_Petronet_Gasoline_92RON": "92RON",
    "Com_Petronet_HSFO_180cst_3_5pct": "HSFO180", "Com_Petronet_Kerosene": "Kerosene", "Com_Petronet_Naphtha": "Naphtha",
}


def data_name(config: dict) -> str:
    """The run's data folder name; it decides which variables the run's solutions can read."""
    return str(config.get("data_dir") or "data").rstrip("/").rsplit("/", 1)[-1]


@functools.lru_cache(maxsize=None)
def variables(data: str) -> tuple[str, ...]:
    """Columns of harf_task/<data>/df.csv except dt (empty when the file is missing)."""
    try:
        with (ROOT / "harf_task" / ("data14" if data in FAIR_DATA else data) / "df.csv").open() as f:
            return tuple(c for c in f.readline().strip().split(",") if c != "dt")
    except OSError:
        return ()


def variables_label(data: str) -> str:
    label = f"{len(variables(data))} variables" if variables(data) else data
    return f"{label} on {data}" if data in FAIR_DATA else label


def newest(pattern: str) -> Path | None:
    paths = sorted(p for p in RUNS.glob(pattern) if p.is_dir())
    return paths[-1] if paths else None


def short_id(node_id: str | None) -> str:
    """First 8 characters; a suffix such as `_prone` is kept, or a pruned node would look like its original."""
    head, sep, suffix = (node_id or "").partition("_")
    return head[:8] + sep + suffix


def fmt_dur(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def parse_time(value) -> float | None:
    try:
        return dt.datetime.fromisoformat(str(value)).timestamp()
    except (TypeError, ValueError):
        return None


def node_kind(node: dict) -> str:
    if node.get("seed_id"):
        return "seed"
    if str(node.get("prompt_input") or "").startswith("Carried from"):
        return "carried"
    stage = node.get("stage") or "?"
    if stage.startswith("tournament_"):
        return "M2-" + SLOT_SHORT.get(stage.removeprefix("tournament_"), stage)
    return stage


def node_score(node: dict) -> float | None:
    if node.get("is_buggy") is not False:
        return None
    if node.get("data") == "val260":
        return node.get("raw_mae")
    return (node.get("metric") or {}).get("value")


def node_feasible(node: dict) -> bool:
    """Inside the guardrails. Later runs record it; the first runs predate the gate, so judge them by the
    validator's hard maxima (Full RMSE, Volatile MAE, Volatile RMSE)."""
    if node.get("feasible") is not None:
        return bool(node["feasible"])
    m = node.get("harf") or {}
    return all((m.get(k) or 0) <= BASE[k] + C.GUARDRAIL_TOL for k in ("rmse", "volatile", "volatile_rmse"))


def best_score(node: dict) -> float | None:
    """Score that can hold the record: scored and feasible."""
    s = node_score(node)
    return s if s is not None and node_feasible(node) else None


def node_metrics(node: dict) -> dict:
    """Parse the [VERIFIED HARF METRICS] block the grader appends to the node's output."""
    out = node.get("_term_out") or ""
    out = "".join(out) if isinstance(out, list) else str(out)
    # the grader writes "[VERIFIED HARF METRICS — FEASIBLE (...)]", so match the prefix only
    marker = "[VERIFIED HARF METRICS"
    if marker not in out:
        out = str(node.get("analysis") or "")
    block = out[out.rfind(marker):] if marker in out else ""
    found = {}
    patterns = NESTED_METRIC_RES if "Metric | pre208 | val52" in block else METRIC_RES
    for key, rx in patterns.items():
        m = rx.search(block)
        if m:
            found[key] = float(m.group(1))
    return found


class LogTail:
    """Incrementally follows the run log: last Progress line, important events, 429 count."""

    def __init__(self, path: Path | None):
        self.path = path
        self.offset = None
        self.progress: dict | None = None
        self.events: collections.deque = collections.deque(maxlen=200)
        self.lines: collections.deque = collections.deque(maxlen=200)  # every timestamped line
        self.rate_limits = 0
        self.mode: str | None = None  # the llm_mode and role -> (model, effort) of the last [mode] line
        self.routes: dict[str, tuple[str, str]] = {}

    def poll(self):
        if self.path is None or not self.path.exists():
            return
        size = self.path.stat().st_size
        if self.offset is None:
            self.offset = max(0, size - LOG_TAIL_BYTES)
            if self.offset:  # the [mode] line is written at start: look for it once in the part not tailed
                with self.path.open("rb") as f:
                    for raw in f:
                        if b"[mode]" in raw:
                            self._mode(raw.decode("utf-8", "replace"))
                        if f.tell() >= self.offset:  # the tail starts here (the line cut by it is ours)
                            break
        if size < self.offset:
            self.offset = 0
        if size == self.offset:
            return
        with self.path.open("rb") as f:
            f.seek(self.offset)
            chunk = f.read(size - self.offset)
        cut = chunk.rfind(b"\n") + 1
        self.offset += cut
        for line in chunk[:cut].decode("utf-8", "replace").splitlines():
            self._line(line)

    def _line(self, line: str):
        m = LINE_TS_RE.match(line)
        if not m:
            return
        ts, level, msg = m.groups()
        self.lines.append((ts[11:], level, msg))
        if "429" in msg or "rate limit" in msg.lower():
            self.rate_limits += 1
        if "[mode]" in msg:
            self._mode(msg)
        p = PROGRESS_RE.search(msg)
        if p:
            done, cap, running = p.groups()
            self.progress = {"done": int(done), "cap": int(cap), "running": int(running)}
            return
        if level in ("ERROR", "CRITICAL") or any(mark in msg for mark in EVENT_MARKS):
            self.events.append((ts[11:], level, msg))

    def _mode(self, text: str):
        m = MODE_RE.search(text)
        if not m:
            return
        routes = {}
        for token in m[2].split():
            role, _, route = token.partition("=")
            model, _, effort = route.rpartition("/")
            if role and model:
                routes[role] = (model, effort)
        self.mode, self.routes = m[1], routes  # the last [mode] line wins (a resumed run logs it again)


class Snapshot:
    """Cached reads of the run's journal and config, reloaded on mtime change."""

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.mtimes: dict = {}
        self.nodes: list[dict] = []
        self.parents: dict = {}
        self.config: dict = {}

    def _changed(self, path: Path) -> bool:
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return False
        if self.mtimes.get(path) == mtime:
            return False
        self.mtimes[path] = mtime
        return True

    def poll(self):
        logs = self.run_dir / "logs"
        journal = logs / "journal.json"
        if self._changed(journal):
            try:
                data = json.loads(journal.read_text())
                self.nodes, self.parents = data["nodes"], data.get("node2parent") or {}
            except (OSError, ValueError, KeyError):
                self.mtimes.pop(journal, None)  # caught mid-write; retry next tick
        config = logs / "config.yaml"
        if self._changed(config):
            self.config = yaml.load(config.read_text(), Loader=_LenientLoader) or {}


class ScoreChart:
    """Scatter of every scored node (x = step, y = Full MAE), one character per point, with the best-so-far
    line and the baseline as a dashed line.

    The y-axis fits itself every frame: it is flipped (lower MAE higher up, so improvements climb), spans the
    starting point (first scored node or baseline, whichever is worse) to the best score, so the start sits on
    the x-axis and the best on the top row, and gets round 1-2-5 tick labels whose precision follows the
    span. Nodes worse than the start and failed nodes go to their own lane under the plot instead of piling
    onto the baseline row.
    """

    def __init__(self, points, failed, best_line, boundaries=None, ref: float | None = None):
        self.points, self.failed, self.best_line = points, failed, best_line
        self.boundaries = boundaries or []
        self.ref = ref

    def __rich_console__(self, console, options):
        if not self.points:
            yield Text("no scored nodes yet", style="dim")
            return
        rows = max(3, (options.height or 13) - 3)  # data rows; then the worse/failed lane and the x-axis
        y0 = min(v for _, v in self.points)
        y1 = max(self.best_line[0][1] if self.best_line else self.points[0][1], self.ref or -1e9)
        if y1 - y0 < 1e-9:
            y0, y1 = y0 - max(1e-3, abs(y0) * 0.005), y1 + max(1e-3, abs(y1) * 0.005)
        y0 -= (y1 - y0) * 0.02  # a little headroom above the best

        # round ticks: the finest 1-2-5 interval that keeps labels at least 2 rows apart
        span = y1 - y0
        k = math.floor(math.log10(span)) - 2
        tick = next(m * 10**e for e in range(k, k + 4) for m in (1, 2, 5) if span / (m * 10**e) <= (rows - 1) / 2)
        digits = max(0, -math.floor(math.log10(tick) + 1e-9))

        def cy(value):  # row 0 = best (top)
            return min(rows - 1, max(0, round((value - y0) / span * (rows - 1))))

        labels: dict[int, tuple[str, str]] = {}
        if self.best_line:
            labels[cy(self.best_line[-1][1])] = (f"{self.best_line[-1][1]:.{digits + 1}f}", "bold green")
        if self.ref and y0 <= self.ref <= y1:
            labels.setdefault(cy(self.ref), ("base", "grey50"))
        t = math.ceil(y0 / tick) * tick
        while t <= y1 + 1e-12:
            r = cy(t)
            if all(abs(r - other) > 1 for other in labels):
                labels[r] = (f"{t:.{digits}f}", "dim")
            t += tick
        gutter = max(len(text) for text, _ in [*labels.values(), ("worse", "")]) + 2
        width = max(20, options.max_width - gutter)
        steps = [s for s, _ in self.points] + self.failed
        x0, x1 = 0, max(max(steps), 1)

        def cx(step):
            return min(width - 1, int((step - x0) / (x1 - x0) * (width - 1) + 0.5))

        lane = rows  # the extra row under the plot
        grid: list[list[tuple[str, str, str] | None]] = [[None] * width for _ in range(rows + 1)]
        rank = {"ref": 0, "run": 1, "fail": 2, "best": 3, "node": 4, "sota": 5}

        def put(col, row, char, style, kind):
            cur = grid[row][col]
            if cur is None or rank[kind] >= rank[cur[2]]:
                grid[row][col] = (char, style, kind)

        if self.ref and y0 <= self.ref <= y1:
            for col in range(width):
                put(col, cy(self.ref), "┄", "grey37", "ref")
        for step in self.boundaries:
            if x0 < step <= x1:
                for row in range(rows):
                    put(cx(step), row, "┊", "yellow", "run")
        for step in self.failed:
            put(cx(step), lane, "x", "red", "fail")
        prev = None
        for step, value in self.best_line:
            col, row = cx(step), cy(value)
            if prev is not None:
                for c in range(prev[0], col):
                    put(c, prev[1], "━", "green", "best")
                for r in range(min(prev[1], row), max(prev[1], row) + 1):
                    put(col, r, "┃", "green", "best")
            prev = (col, row)
        if prev is not None:
            for c in range(prev[0], width):
                put(c, prev[1], "━", "green", "best")
        for step, value in self.points:
            if value > y1:
                put(cx(step), lane, "▾", "dim cyan", "node")
            else:
                put(cx(step), cy(value), "●", "cyan", "node")
        for step, value in self.best_line:
            put(cx(step), cy(value), "◆", "bold bright_green", "sota")

        for row in range(rows + 1):
            if row == lane:
                line = Text("worse ╎".rjust(gutter), style="dim")
            elif row in labels:
                text, style = labels[row]
                line = Text(f"{text} ┤".rjust(gutter), style=style)
            else:
                line = Text(" " * (gutter - 1) + "│", style="dim")
            for cell in grid[row]:
                line.append(" ") if cell is None else line.append(cell[0], style=cell[1])
            yield line
        # x ticks: the finest 1-2-5 interval whose labels stay at least ~8 columns apart.
        gap = max(len(str(x1)) + 2, 8)
        interval = next(m * 10**k for k in range(10) for m in (1, 2, 5) if (width - 1) * m * 10**k / (x1 - x0) >= gap)
        rule = ["─"] * width
        xlabels = [" "] * width
        for t in range(0, x1 + 1, interval):
            col, text = cx(t), str(t)
            rule[col] = "┬"
            begin = min(max(0, col - len(text) // 2), width - len(text))
            if all(c == " " for c in xlabels[max(0, begin - 1): begin + len(text) + 1]):
                xlabels[begin: begin + len(text)] = text
        yield Text(" " * (gutter - 1) + "└" + "".join(rule), style="dim")
        yield Text("step".rjust(gutter - 1) + " " + "".join(xlabels), style="dim")


class LogView:
    """The newest log lines that fit the panel, one row each (long lines cut, continuation lines dropped)."""

    STYLE = {"ERROR": "red", "CRITICAL": "bold red", "WARNING": "yellow"}

    def __init__(self, lines):
        self.lines = list(lines)

    def __rich_console__(self, console, options):
        if not self.lines:
            yield Text("no log lines yet", style="dim")
            return
        for ts, level, msg in self.lines[-max(1, options.height or 12):]:
            style = self.STYLE.get(level, "")
            if not style and any(mark in msg for mark in ("✅", "New best", "🏁")):
                style = "green"
            line = Text(f"{ts} ", style="dim", no_wrap=True, overflow="ellipsis")
            line.append(msg, style=style)
            yield line


def run_label(name: str) -> str:
    """20261207_225239_harf_chronos2_step100 -> 12/07 22:52"""
    return f"{name[4:6]}/{name[6:8]} {name[9:11]}:{name[11:13]}"


def _with_parents(nodes: list[dict], parents: dict) -> list[dict]:
    """Attach each node's parent id (None for roots and parents outside this journal)."""
    ids = {n["id"] for n in nodes}
    for n in nodes:
        n["parent_id"] = parents.get(n["id"]) if parents.get(n["id"]) in ids else None
    return nodes


class History:
    """Every earlier HARF run's nodes, numbered on one cumulative step axis (journals read via RunTable)."""

    every = False  # False: only runs with the current run's variables

    def __init__(self, current: Path, table: "RunTable"):
        self.current = current.resolve()
        self.table = table

    def current_data(self, config: dict) -> str:
        """The run's data folder. A starting run has not saved its config yet: take the run before it."""
        if config:
            return data_name(config)
        earlier = [r["data"] for r in self.table.runs() if r["name"] < self.current.name]
        return earlier[-1] if earlier else data_name(config)

    def combined(self, current_nodes: list[dict], current_parents: dict, current_data: str):
        """(unique nodes with a cumulative "gstep", [(first gstep of each run, label)], total unique steps)

        A resumed run's journal holds every node of the run it resumed (same ids), so a node is counted
        only in the first run that produced it.
        """
        current = _with_parents([{**n, "harf": node_metrics(n)} for n in current_nodes], current_parents)
        by_step = lambda nodes: sorted(nodes, key=lambda n: n.get("step") or 0)  # noqa: E731
        earlier = [(r["name"], r["data"], by_step(r["nodes"])) for r in self.table.runs()
                   if r["name"] < self.current.name and (self.every or r["data"] == current_data)]
        out, starts, offset, seen = [], [], 0, set()
        runs = earlier + [(self.current.name, current_data, by_step(current))]
        for name, data, nodes in runs:
            starts.append((offset + 1, run_label(name)))
            fresh = [n for n in nodes if n["id"] not in seen and node_kind(n) != "carried"]
            seen.update(n["id"] for n in nodes)
            for i, n in enumerate(fresh, 1):
                out.append({**n, "gstep": offset + i, "run": name, "data": data})
            offset += len(fresh)
        return out, starts, offset


def keys_hint(history: History, data: str) -> str:
    other = f"only {variables_label(data)}" if history.every else "all variable sets"
    return f"[dim]1: history · 2: live · tab: switch · v: {other} · q: quit[/]"


# Both fair modes share the val52 prefix. Older runs can also record eval and both periods together.
GATE_RE = re.compile(r"val52 Full MAE [\d.]+ -> ([\d.]+) \(P better (\d+)%\)(?:; eval Full MAE [\d.]+ -> ([\d.]+) "
                     r"\(P better (\d+)%\)(?:; both periods together P better (\d+)%)?)?")


def gate_lines(current: list[dict], config: dict) -> list[Text]:
    """The adoption gate in the live run: provisional nodes and the steps since the last progress."""
    search = (config.get("agent") or {}).get("search") or {}
    if not ((config.get("agent") or {}).get("ablation_gate") or {}).get("use"):
        return []
    provisional = [n for n in current if n.get("provisional")]
    adopted = [n for n in current if "[ABLATION GATE - ADOPTED" in str(n.get("analysis") or "")]
    lines = []
    for n in sorted(provisional, key=lambda n: node_score(n) or 0):
        text = str(n.get("analysis") or "")
        m = GATE_RE.search(text[text.rfind("[ABLATION GATE - PROVISIONAL"):])
        detail = f"val52 {m[1]} ({m[2]}%)" if m else ""
        if m and m[3]:
            detail = f"eval {m[3]} ({m[4]}%) · {detail} · both {m[5] or '?'}%"
        lines.append(Text(f"◇ provisional {short_id(n['id'])}  {detail}", style="yellow", no_wrap=True,
                          overflow="ellipsis"))
    if not provisional:
        lines.append(Text("◇ no provisional node", style="dim"))
    last = max([n.get("step") or 0 for n in provisional + adopted], default=1)  # the seed is step 1
    since, limit = max(0, len(current) - last), search.get("escalate_after")
    if (search.get("anchor") or {}).get("use") and limit:
        escalated = since >= limit
        lines.append(Text(f"{since} steps without progress · " + ("ESCALATED: larger changes / combining near-misses"
                                                                   if escalated else f"escalates at {limit}"),
                          style="bold yellow" if escalated else ""))
    else:
        lines.append(Text(f"{since} steps without progress"))
    return lines


ENGINE_MODES = (("mode1", "Mode 1"), ("mode2_tournament", "Mode 2"), ("mode2_post_fusion", "post-fusion"))
SLOT_SHORT = {"orthodox_1": "O1", "orthodox_2": "O2", "moonshot": "MS"}
SLOT_MARK = {"queued": "…", "running": "▶", "done": "✓", "failed": "✗"}


def engine_lines(run_dir: Path, current: list[dict], config: dict) -> list[Text]:
    """The dual engine: which mode the live run is in, and how many nodes / adoptions each mode has."""
    search = (config.get("agent") or {}).get("search") or {}
    if not (search.get("tournament") or {}).get("use"):
        return []
    try:
        state = json.loads((run_dir / "logs" / "tournament_state.json").read_text())
    except (OSError, ValueError):
        state = {}
    if state.get("mode") == "mode2_tournament":
        slots = " ".join(f"{SLOT_SHORT.get(s, s)}{SLOT_MARK.get(v, '?')}" for s, v in (state.get("slots") or {}).items())
        lines = [Text(f"MODE 2: Tournament R{state.get('round')} [{slots}]", style="bold magenta")]
    else:
        done = f" · {state['round']} tournament round(s) so far" if state.get("round") else ""
        lines = [Text(f"MODE 1: Incremental{done}", style="bold cyan")]
    parts = []
    for mode, label in ENGINE_MODES:
        group = [n for n in current if (n.get("engine_mode") or "mode1") == mode and n.get("step") != 1]  # 1: the seed
        adopted = sum("[ABLATION GATE - ADOPTED" in str(n.get("analysis") or "") for n in group)
        if group or mode != "mode2_post_fusion":
            parts.append(f"{label} {adopted}/{len(group)}")
    return lines + [Text("adopted/nodes: " + " · ".join(parts))]


def delta_text(value: float | None, base: float) -> Text:
    if value is None or math.isnan(base):
        return Text("-", style="dim")
    d = value - base
    return Text(f"{d:+.4f}", style="green" if d < -EPS else ("red" if d > EPS else "dim"))


def build(snap: Snapshot, log: LogTail, history: History) -> Layout:
    now = time.time()
    current = [n for n in snap.nodes if n.get("stage") != "root"]
    data = history.current_data(snap.config)
    set_base(snap.run_dir, data)
    nodes, starts, total = history.combined(current, snap.parents, data)
    scope = "all variable sets" if history.every else variables_label(data)
    prog = log.progress or {}

    # ---- header
    cap = int(prog.get("cap") or (snap.config.get("agent") or {}).get("steps") or 0)
    first = min((t for t in (parse_time(n.get("created_time")) for n in nodes) if t), default=now)
    finished = sorted(t for t in (parse_time(n.get("finish_time")) for n in nodes) if t)
    last_hour = sum(1 for t in finished if t >= now - 3600)
    gaps = [b - a for a, b in zip(finished[-21:], finished[-20:])]
    avg_gap = sum(gaps) / len(gaps) if gaps else None

    header = Table.grid(expand=True, padding=(0, 2))
    for _ in range(4):
        header.add_column()
    header.add_row(
        Text(f"MLEvolve HARF · {scope} · {len(starts)} runs since {dt.datetime.fromtimestamp(first):%m/%d %H:%M}",
             style="bold"),
        Text(f"elapsed {fmt_dur(now - first)}"),
        Text(base_label(data)),
        Text(time.strftime("%H:%M:%S"), justify="right"),
    )
    bar = ProgressBar(total=max(cap, 1), completed=min(len(current), cap or len(current)), width=30)
    header.add_row(
        Text(f"{total} steps total ({len(nodes)} solutions)"),
        Group(Text(f"live run {run_label(snap.run_dir.name)}: {len(current)}/{cap}"), bar),
        Text(f"running {prog.get('running', '-')}" + (f" · {stage}" if (stage := stage_text(snap.run_dir)) else "")),
        Text(f"{last_hour} nodes in last hour · 1 per {fmt_dur(avg_gap)}", justify="right"),
    )

    # ---- SOTA history (lower is better)
    improvements, cur = [], None
    for n in sorted(nodes, key=lambda n: n["gstep"]):
        s = best_score(n)
        if s is not None and (cur is None or s < cur):
            cur = s
            improvements.append(n)
    best = improvements[-1] if improvements else None
    trend = Text()
    if improvements:
        trend = Text(f"{node_score(improvements[0]):.4f} → {node_score(best):.4f} over {total} steps, "
                     f"{len(improvements)} improvements", style="dim")
    hist = Table(box=None, pad_edge=False, show_header=True, header_style="dim")
    for col in ("step", "MAE", "vol", "node", "kind", "run"):
        hist.add_column(col, justify="right" if col in ("step", "MAE", "vol") else "left", no_wrap=True)
    for n in improvements[-8:]:
        vol = n["harf"].get("volatile")
        hist.add_row(str(n["gstep"]), f"{node_score(n):.4f}", f"{vol:.3f}" if vol else "-",
                     short_id(n["id"]), node_kind(n), run_label(n["run"]))
    trend_panel = Panel(Group(trend, hist), title="SOTA updates", title_align="left")

    # ---- SOTA breakdown vs baseline
    sota = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False)
    for col in ("", "MAE", "base", "Δ"):
        sota.add_column(col, justify="right" if col else "left")
    sota_title = "SOTA: none yet"
    if best is not None:
        m = best["harf"]
        sota_title = (f"SOTA [bold green]{node_score(best):.6f}[/] · {short_id(best['id'])} · step {best['gstep']} "
                      f"(run {run_label(best['run'])} step {best.get('step')}) · {node_kind(best)}")
        for key, label in [("full", "Full"), ("volatile", "Volatile"), ("rmse", "RMSE")] + \
                [(k, k) for k in TARGETS + HORIZONS]:
            v = m.get(key)
            sota.add_row(Text(label, style="bold" if key in ("full", "volatile") else ""),
                         f"{v:.4f}" if v is not None else "-", f"{BASE[key]:.4f}", delta_text(v, BASE[key]))
    sota_panel = Panel(sota, title=sota_title, title_align="left", border_style="green")

    # ---- score chart
    chart = ScoreChart(
        points=[(n["gstep"], node_score(n)) for n in nodes if node_score(n) is not None],
        failed=[n["gstep"] for n in nodes if node_score(n) is None],
        best_line=[(n["gstep"], node_score(n)) for n in improvements],
        boundaries=[start for start, _ in starts[1:]],
        ref=base_ref(),
    )
    chart_panel = Panel(
        chart, title_align="left",
        title="Full MAE (up = better)  [cyan]●[/] node  [bold bright_green]◆[/] SOTA  [green]━[/] best  "
              "[grey50]┄[/] base  [yellow]┊[/] run  [dim cyan]▾[/] worse  [red]x[/] fail",
        subtitle=keys_hint(history, data), subtitle_align="right",
    )

    # ---- recent nodes
    recent = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False)
    for col in ("step", "run", "node", "kind", "parent", "", "MAE", "Δbase", "vol", "exec", "done"):
        recent.add_column(col, justify="right" if col in ("step", "MAE", "Δbase", "vol", "exec") else "left",
                          no_wrap=True)
    for n in sorted(nodes, key=lambda n: n.get("finish_time") or "")[-14:][::-1]:
        s = node_score(n)
        vol = n["harf"].get("volatile")
        recent.add_row(
            str(n["gstep"]), run_label(n["run"]), short_id(n["id"]), node_kind(n),
            str(n.get("seed_id") or short_id(n.get("parent_id")))[:20],
            Text("✓", style="green") if s is not None else Text("✗", style="red"),
            f"{s:.4f}" if s is not None else "-", delta_text(s, BASE["full"]) if s is not None else "",
            f"{vol:.3f}" if vol else "-", fmt_dur(n.get("exec_time")),
            str(n.get("finish_time") or "")[11:16],
            style="bold green" if best is not None and n["id"] == best["id"] else "",
        )
    recent_panel = Panel(recent, title="recent nodes", title_align="left")

    # ---- stats
    stats = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False)
    for col in ("kind", "nodes", "ok", "best*", "<base"):
        stats.add_column(col, justify="left" if col == "kind" else "right")
    kinds = collections.defaultdict(list)
    for n in nodes:
        kinds[node_kind(n)].append(n)
    for kind, group in sorted(kinds.items(), key=lambda kv: -len(kv[1])):
        ok = [node_score(n) for n in group if node_score(n) is not None]
        feas = [best_score(n) for n in group if best_score(n) is not None]
        stats.add_row(kind, str(len(group)), f"{len(ok)} ({len(ok) / len(group):.0%})",
                      f"{min(feas):.4f}" if feas else "-", str(sum(1 for s in ok if s < BASE["full"] - EPS)))
    branches = {(n["run"], n.get("branch_id")) for n in nodes if n.get("branch_id") is not None}
    active = {(n["run"], n.get("branch_id")) for n in nodes
              if n.get("branch_id") is not None and (parse_time(n.get("finish_time")) or 0) >= now - 3600}
    both = sum(1 for n in nodes if node_score(n) is not None and node_score(n) < BASE["full"] - EPS
               and (n["harf"].get("volatile") or 1e9) < BASE["volatile"] - EPS)
    stats_panel = Panel(
        Group(
            *engine_lines(snap.run_dir, current, snap.config),  # first: the panel cuts what does not fit
            *gate_lines(current, snap.config),
            stats,
            Text(f"branches {len(branches)} (active last 1h: {len(active)})"),
            Text(f"beat baseline on Full AND Volatile: {both}", style="green" if both else ""),
            Text(f"429 lines (live log) {log.rate_limits}"),
            Text("best* = feasible only (inside the guardrails)", style="dim"),
        ),
        title=f"stats · {scope}", title_align="left",
    )

    # ---- events (live log only)
    events = Text()
    for ts, level, msg in list(log.events)[-6:]:
        style = "red" if level in ("ERROR", "CRITICAL") or "❌" in msg else ("yellow" if level == "WARNING" else "")
        events.append(f"{ts} ", style="dim")
        events.append(msg[:140] + "\n", style=style)
    events_panel = Panel(events, title=f"events · {log.path.name if log.path else 'no log'}", title_align="left")

    layout = Layout()
    layout.split_column(
        Layout(Panel(header, box=box.HEAVY), name="header", size=4),
        Layout(name="top", size=17),
        Layout(chart_panel, name="chart", ratio=2, minimum_size=12),
        Layout(name="mid", ratio=1, minimum_size=14),
        Layout(events_panel, name="events", size=8),
    )
    layout["top"].split_row(Layout(sota_panel, ratio=2), Layout(trend_panel, ratio=3))
    layout["mid"].split_row(Layout(recent_panel, ratio=3), Layout(stats_panel, ratio=2))
    return layout


# ---------------------------------------------------------------------------
# History view: one row per run, the pruning stage, and how big the code got
# ---------------------------------------------------------------------------
TASK = ROOT / "harf_task"
TOP_N = 15  # leaderboard rows


def _line_count(path: Path) -> int | None:
    try:
        with path.open("rb") as f:
            return sum(1 for _ in f)
    except OSError:
        return None


def _short_seed(path: str | None) -> str:
    name = Path(str(path or "")).name
    return name.removeprefix("seed_harf_").removesuffix(".py") or "-"


class RunTable:
    """Per-run facts for the history view, cached per journal mtime (only the live run ever changes)."""

    def __init__(self):
        self.cache: dict[Path, tuple[float, dict]] = {}

    def _read(self, run: Path) -> dict:
        logs = run / "logs"
        try:
            config = yaml.load((logs / "config.yaml").read_text(), Loader=_LenientLoader) or {}
        except OSError:
            config = {}
        data = json.loads((logs / "journal.json").read_text())
        nodes = _with_parents([n for n in data["nodes"] if n.get("stage") != "root"], data.get("node2parent") or {})
        for n in nodes:
            n["harf"] = node_metrics(n)
            n["run"] = run.name
            for key in ("code", "_term_out", "prompt_input", "plan", "analysis"):
                n.pop(key, None)
        return {
            "name": run.name,
            "data": data_name(config),
            "cap": int((config.get("agent") or {}).get("steps") or 0),
            "seed": _short_seed((config.get("init_solution") or {}).get("path")),
            "resume_from": Path(str(config.get("resume_from"))).name if config.get("resume_from") else None,
            "nodes": nodes,
            "lines": _line_count(run / "workspace" / "best_solution" / "solution.py"),
        }

    def runs(self) -> list[dict]:
        out = []
        for run in sorted(p for p in RUNS.glob(RUN_GLOB) if p.is_dir()):
            journal = run / "logs" / "journal.json"
            try:
                mtime = journal.stat().st_mtime
            except OSError:
                continue
            hit = self.cache.get(run)
            if hit is None or hit[0] != mtime:
                try:
                    hit = (mtime, self._read(run))
                except (OSError, ValueError, KeyError):
                    if hit is None:
                        continue  # caught mid-write; keep the old copy if there is one
                self.cache[run] = hit
            out.append({**hit[1], "mtime": mtime})
        return out


SINGLE_PROVIDER_MODES = ("claude", "duet")  # run.py checks every role of these modes uses that one CLI
CLI_STYLE = {"claude": "#d97757", "codex": "green", "agy": "dodger_blue1", "duet": "magenta"}


def infer_cli(model: str) -> str:
    """The CLI a model runs on when the role names none (same rule as llm/cli_backend.py resolve_cli)."""
    m = (model or "").lower()
    if m.startswith("gemini"):
        return "agy"
    if m.startswith("claude") or m in ("sonnet", "opus", "haiku"):
        return "claude"
    if m.startswith(("gpt", "o1", "o3", "o4")):
        return "codex"
    return "?"


def llm_routes(config: dict, log: LogTail) -> tuple[str, str, list[tuple[str, str, str, str]]]:
    """(llm_mode, fallback chain, [(role, model, effort, cli)]) of the run on screen.

    model/effort come from the log's [mode] line, which is what the run applied (effort caps included); the saved
    config (written after the first step) gives an explicit `cli:` and covers runs from before that line."""
    models = (config.get("agent") or {}).get("models") or {}
    mode = log.mode or str(config.get("llm_mode") or "mixed")
    fallback = config.get("cli_fallback")  # unknown ("") until the run saves its config
    fallback = "" if "cli_fallback" not in config else "default" if fallback is None else (str(fallback) or "none")
    roles = list(log.routes) or [role for role, rc in models.items() if rc]
    rows = []
    for role in roles:
        rc = models.get(role) or {}
        model, effort = log.routes.get(role) or (str(rc.get("model") or "?"), str(rc.get("effort") or "medium"))
        cli = str(rc.get("cli") or "").lower()
        if cli in ("", "auto", "none"):
            cli = mode if mode in SINGLE_PROVIDER_MODES else infer_cli(model)
        rows.append((role, model, effort, cli))
    return mode, fallback, rows


ROUTE_HEADERS = ("role", "model", "effort")  # the CLI shows as the model's color (CLI_STYLE)


def _route_widths(rows: list[tuple[str, str, str, str]]) -> list[int]:
    return [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(ROUTE_HEADERS)]


def route_groups(rows: list[tuple[str, str, str, str]], width: int) -> int:
    """How many role/model/effort groups (up to 4) fit side by side, names whole, on a terminal this wide."""
    if not rows:
        return 1
    group = sum(_route_widths(rows)) + len(ROUTE_HEADERS)  # a space after each column
    fits = [k for k in range(1, 5) if k * group + (k - 1) * 2 + 4 <= width]  # "│ " between groups; the border
    return max(fits, default=1)


def routing_table(rows: list[tuple[str, str, str, str]], groups: int):
    """One line per role, the roles in config order flowing down and then across `groups` column groups."""
    if not rows:
        return Text("no routing recorded yet (logs/MLEvolve.log [mode] line or logs/config.yaml)", style="dim")
    table = Table(box=None, expand=True, pad_edge=False, padding=(0, 1, 0, 0), header_style="bold dim")
    widths = _route_widths(rows)
    for g in range(groups):
        if g:
            table.add_column("", width=1, no_wrap=True, style="dim")
        for header, width in zip(ROUTE_HEADERS, widths):
            table.add_column(header, no_wrap=True, overflow="ellipsis", min_width=width)
    height = math.ceil(len(rows) / groups)
    for i in range(height):
        cells = []
        for g in range(groups):
            if g:
                cells.append("│")
            j = g * height + i
            if j < len(rows):
                role, model, effort, cli = rows[j]
                cells += [role, Text(model, style=CLI_STYLE.get(cli, "")), effort]
            else:
                cells += ["", "", ""]
        table.add_row(*cells)
    return table


def build_history(snap: Snapshot, log: LogTail, history: History, table: RunTable, term_width: int = 160) -> Layout:
    now = time.time()
    current = [n for n in snap.nodes if n.get("stage") != "root"]
    data = history.current_data(snap.config)
    set_base(snap.run_dir, data)
    nodes, starts, total = history.combined(current, snap.parents, data)
    scope = "all variable sets" if history.every else variables_label(data)
    runs = table.runs()
    first = min((t for t in (parse_time(n.get("created_time")) for n in nodes) if t), default=now)

    # ---- leaderboard: every unique feasible node of the runs in scope, best Full MAE first
    feasible = [n for n in nodes if best_score(n) is not None]
    listed = feasible + [n for n in nodes if n.get("provisional") and node_score(n) is not None]
    ranked = sorted(listed, key=lambda n: (node_score(n), n["gstep"]))[:TOP_N]
    board = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False, collapse_padding=True)
    # min widths keep the hash and the numbers whole on a narrow terminal; only run/kind shrink
    for col, just, width in [("#", "right", 2), ("id", "left", 8), ("Full MAE", "right", 8), ("Δbase", "right", 7),
                             ("vol", "right", 6), ("RMSE", "right", 6), ("run", "left", 4), ("step", "right", 9),
                             ("kind", "left", 4), *([("vars", "right", 4)] if history.every else [])]:
        board.add_column(col, justify=just, no_wrap=True, min_width=width, ratio=1 if col == "run" else None,
                         style="bold magenta" if col == "id" else None)
    mae_leader = min(feasible, key=lambda n: (best_score(n), n["gstep"]), default=None)
    for i, n in enumerate(ranked, 1):
        score, m = node_score(n), n["harf"]
        live = n["run"] == snap.run_dir.name
        board.add_row(
            str(i), short_id(n["id"]), f"{score:.6f}", delta_text(score, BASE["full"]),
            f"{m['volatile']:.3f}" if m.get("volatile") else "-",
            f"{m['rmse']:.4f}" if m.get("rmse") else "-",
            Text.assemble(("▶ " if live else "  ", "bold cyan"),
                          f"{run_label(n['run'])} {n['run'][16:].removeprefix('harf_chronos2_')}"),
            f"{n['gstep']} (r{n.get('step')})", node_kind(n) + (" ◇" if n.get("provisional") else ""),
            *([str(len(variables(n["data"])) or "-")] if history.every else []),
            style="bold green" if n is mae_leader else ("yellow" if n.get("provisional") else ""),
        )
    if feasible:
        top = best_score(mae_leader)
        delta = "" if base_ref() is None else f" ({(top - BASE['full']) / BASE['full']:+.1%})"
        board_title = (f"lowest Full MAE {top:.6f}{delta} · {scope} · {len(feasible)} feasible of {total} unique nodes")
    else:
        board_title = f"leaderboard · {scope} · no feasible node yet ({total} unique nodes)"
    try:
        champion_id = (snap.run_dir / "workspace" / "best_solution" / "node_id.txt").read_text().strip()
    except OSError:
        champion_id = ""
    champion_label = f"run champion {short_id(champion_id)} · " if champion_id else ""
    board_panel = Panel(
        board if ranked else Text("no feasible node yet", style="dim"), title=board_title, title_align="left",
        subtitle=f"[dim]{champion_label}feasible (inside guardrails) and [yellow]◇[/] provisional · Δbase vs {base_label(data)} · "
                 "step = global (r = in-run) · [bold cyan]▶[/] live run[/]",
        subtitle_align="right",
    )

    # ---- LLM routing: which model each role of the run on screen calls
    mode, fallback, routes = llm_routes(snap.config, log)
    groups = route_groups(routes, term_width)
    routing_panel = Panel(
        routing_table(routes, groups), title_align="left",
        title=f"LLM routing · {run_label(snap.run_dir.name)} {snap.run_dir.name[16:].removeprefix('harf_chronos2_')}"
              f" · mode {mode}{f' · fallback {fallback}' if fallback else ''} · {len(routes)} roles",
        subtitle=" ".join(f"[{style}]■[/] {cli}" for cli, style in CLI_STYLE.items()), subtitle_align="right",
    )
    routing_size = (math.ceil(len(routes) / groups) + 1 if routes else 1) + 2  # rows + header; the border

    # ---- live log: the run in progress
    log_panel = Panel(LogView(log.lines), title_align="left",
                      title=f"log · {run_label(snap.run_dir.name)} {snap.run_dir.name[16:].removeprefix('harf_chronos2_')}"
                            f" · {log.path.name if log.path else 'no log'}")

    # ---- seed files: how big the code grew, and which seeds a run has started from
    used = {r["seed"] for r in runs if not r["resume_from"]}
    st = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False)
    for c in ("seed file", "lines", "made", "used"):
        st.add_column(c, justify="right" if c == "lines" else "left", no_wrap=True)
    for path in sorted(TASK.glob("seed_harf_*.py"), key=lambda p: p.stat().st_mtime):
        name = _short_seed(path)
        st.add_row(name, str(_line_count(path)), f"{dt.datetime.fromtimestamp(path.stat().st_mtime):%m/%d %H:%M}",
                   Text("✓", style="green") if name in used else Text("not run yet", style="yellow"))
    seed_panel = Panel(st, title="seed files · harf_task/", title_align="left")

    # ---- chart (same as the live view)
    improvements, cur = [], None
    for n in sorted(nodes, key=lambda n: n["gstep"]):
        s = best_score(n)
        if s is not None and (cur is None or s < cur):
            cur = s
            improvements.append(n)
    chart_panel = Panel(
        ScoreChart(points=[(n["gstep"], node_score(n)) for n in nodes if node_score(n) is not None],
                   failed=[n["gstep"] for n in nodes if node_score(n) is None],
                   best_line=[(n["gstep"], node_score(n)) for n in improvements],
                   boundaries=[start for start, _ in starts[1:]], ref=base_ref()),
        title="Full MAE (up = better)  [cyan]●[/] node  [bold bright_green]◆[/] feasible SOTA  [yellow]┊[/] run  "
              "[dim cyan]▾[/] worse  [red]x[/] fail",
        title_align="left", subtitle=keys_hint(history, data), subtitle_align="right",
    )

    header = Table.grid(expand=True, padding=(0, 2))
    header.add_column(no_wrap=True)
    header.add_column(no_wrap=True, overflow="ellipsis", ratio=1)  # gives way first on a narrow terminal
    header.add_column(no_wrap=True)
    header.add_row(
        Text(f"HARF experiment history · {scope} · {len(starts)} runs since "
             f"{dt.datetime.fromtimestamp(first):%m/%d %H:%M}",
             style="bold"),
        Text(base_label(data)),
        Text(time.strftime("%H:%M:%S"), justify="right"),
    )
    names = variables(data)
    listed = ", ".join(VARIABLE_SHORT.get(v, v) for v in names) if len(names) <= 20 else f"harf_task/{data}/df.csv"
    stage = stage_text(snap.run_dir)
    live_variables = Text(f"live run{' · ' + stage + ' ·' if stage else ''} may use {variables_label(data)}: {listed}",
                          style="cyan", no_wrap=True, overflow="ellipsis")

    layout = Layout()
    layout.split_column(
        Layout(Panel(Group(header, live_variables), box=box.HEAVY), name="header", size=4),
        Layout(board_panel, name="board", size=max(len(ranked), 1) + 6),
        Layout(routing_panel, name="routing", size=routing_size),
        Layout(name="mid", size=15),
        Layout(chart_panel, name="chart", minimum_size=10),
    )
    layout["mid"].split_row(Layout(log_panel, ratio=3), Layout(seed_panel, ratio=2))
    return layout


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--once", action="store_true", help="print one frame and exit")
    parser.add_argument("--run", help="run directory name under runs/ (default: follow the newest *_harf_*)")
    parser.add_argument("--view", choices=["history", "live"], default="history", help="starting view")
    parser.add_argument("--vars", choices=["live", "all"], default="live",
                        help="runs to show: those with the live run's variables (default), or all")
    args = parser.parse_args()
    History.every = args.vars == "all"
    interval = 2.0

    run_dir = RUNS / args.run if args.run else newest(RUN_GLOB)
    if run_dir is None or not run_dir.is_dir():
        sys.exit("no HARF run directory under runs/")
    table = RunTable()

    def open_run(path: Path):
        snap = Snapshot(path.resolve())
        log = LogTail(snap.run_dir / "logs" / "MLEvolve.log")
        snap.poll()
        log.poll()
        return snap, log, History(snap.run_dir, table)

    snap, log, history = open_run(run_dir)
    view = [args.view]

    def frame():
        if view[0] == "history":
            return build_history(snap, log, history, table, console.width)
        return build(snap, log, history)

    console = Console()
    if args.once:
        console.print(frame(), height=max(console.height, 64))  # 52 + the LLM routing panel
        return

    fd = sys.stdin.fileno() if sys.stdin.isatty() else None
    saved = termios.tcgetattr(fd) if fd is not None else None
    try:
        if fd is not None:
            tty.setcbreak(fd)
        with Live(frame(), console=console, screen=True, auto_refresh=False) as live:
            while True:
                if fd is not None:
                    ready, _, _ = select.select([sys.stdin], [], [], interval)
                    key = os.read(fd, 1) if ready else b""
                    if key in (b"q", b"Q"):
                        break
                    if key == b"1":
                        view[0] = "history"
                    elif key == b"2":
                        view[0] = "live"
                    elif key in (b"v", b"V"):
                        History.every = not History.every
                    elif key == b"\t":
                        view[0] = "live" if view[0] == "history" else "history"
                else:
                    time.sleep(interval)
                if not args.run:  # follow a run started (or resumed) while the TUI is open
                    latest = newest(RUN_GLOB)
                    if latest and latest.name > snap.run_dir.name and (latest / "logs" / "MLEvolve.log").exists():
                        snap, log, history = open_run(latest)
                snap.poll()
                log.poll()
                live.update(frame(), refresh=True)
    except KeyboardInterrupt:
        pass
    finally:
        if saved is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)


if __name__ == "__main__":
    main()
