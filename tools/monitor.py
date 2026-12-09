"""Live, read-only terminal dashboard for the MLEvolve HARF search (port of golab's commodity monitor).

    harf                                              # wrapper in ~/.local/bin; same as below
    python tools/monitor.py                           # history view, refresh every 2 s
    python tools/monitor.py --view live --once        # print one frame of the live view and exit

Keys: 1 history (one row per run, pruning, seed files) · 2 live (SOTA, chart, recent nodes, events)
· tab switch · q quit.

Every panel covers all runs under runs/*_harf_*, numbered on one cumulative step axis; a resumed run's
copied nodes count only in the run that made them. The score is
Full MAE (lower is better); the dashed line is the v367h5clean baseline. Only the running count and the
event tail are about the run in progress.

It only reads files the run already writes (logs/journal.json, logs/config.yaml, logs/MLEvolve.log),
so starting or quitting it never affects the search.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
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
EPS = 1e-6  # baseline seed reproduces 4.14593078..., which must not count as a win
BASE = {"full": C.BASELINE_FULL_MAE, "rmse": C.BASELINE_FULL_RMSE, "volatile": C.BASELINE_VOLATILE_MAE,
        "volatile_rmse": C.BASELINE_VOLATILE_RMSE, **C.BASELINE_BY_HORIZON, **C.BASELINE_BY_TARGET}
TARGETS = list(C.TARGET_SHORT.values())
HORIZONS = list(C.BASELINE_BY_HORIZON)


class _LenientLoader(yaml.SafeLoader):
    """The saved run config holds python/* tags (PosixPath etc.); read them as plain values."""


_LenientLoader.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)

PROGRESS_RE = re.compile(r"Progress: (\d+)/(\d+) steps completed, (\d+) tasks running")
LINE_TS_RE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+\] (\w+): (.*)$")
EVENT_MARKS = ("📤", "✅", "❌", "🏁", "⏹️", "♻️", "🚀", "marked as buggy", "New best", "429", "rate limit")
METRIC_RES = {
    "full": re.compile(r"Full MAE\s*[:=]\s*([\d.]+)"),
    "rmse": re.compile(r"Full RMSE\s*:\s*([\d.]+)"),
    "volatile": re.compile(r"Volatile\s*:\s*MAE=([\d.]+)"),
    "volatile_rmse": re.compile(r"Volatile\s*:.*?\|\s*RMSE=([\d.]+)"),
    **{k: re.compile(rf"\b{k}=([\d.]+)") for k in HORIZONS + TARGETS},
}


def newest(pattern: str) -> Path | None:
    paths = sorted(p for p in RUNS.glob(pattern) if p.is_dir())
    return paths[-1] if paths else None


def short_id(node_id: str | None) -> str:
    return (node_id or "")[:8]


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
    return node.get("stage") or "?"


def node_score(node: dict) -> float | None:
    if node.get("is_buggy") is not False:
        return None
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
    for key, rx in METRIC_RES.items():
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
        self.rate_limits = 0

    def poll(self):
        if self.path is None or not self.path.exists():
            return
        size = self.path.stat().st_size
        if self.offset is None:
            self.offset = max(0, size - LOG_TAIL_BYTES)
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
        if "429" in msg or "rate limit" in msg.lower():
            self.rate_limits += 1
        p = PROGRESS_RE.search(msg)
        if p:
            done, cap, running = p.groups()
            self.progress = {"done": int(done), "cap": int(cap), "running": int(running)}
            return
        if level in ("ERROR", "CRITICAL") or any(mark in msg for mark in EVENT_MARKS):
            self.events.append((ts[11:], level, msg))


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
        y1 = max(self.best_line[0][1], self.ref or -1e9)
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

        labels: dict[int, tuple[str, str]] = {cy(self.best_line[-1][1]): (f"{self.best_line[-1][1]:.{digits + 1}f}", "bold green")}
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

    def __init__(self, current: Path, table: "RunTable"):
        self.current = current.resolve()
        self.table = table

    def combined(self, current_nodes: list[dict], current_parents: dict):
        """(unique nodes with a cumulative "gstep", [(first gstep of each run, label)], total unique steps)

        A resumed run's journal holds every node of the run it resumed (same ids), so a node is counted
        only in the first run that produced it.
        """
        current = _with_parents([{**n, "harf": node_metrics(n)} for n in current_nodes], current_parents)
        by_step = lambda nodes: sorted(nodes, key=lambda n: n.get("step") or 0)  # noqa: E731
        earlier = [(r["name"], by_step(r["nodes"])) for r in self.table.runs() if r["name"] < self.current.name]
        out, starts, offset, seen = [], [], 0, set()
        runs = earlier + [(self.current.name, by_step(current))]
        for name, nodes in runs:
            starts.append((offset + 1, run_label(name)))
            fresh = [n for n in nodes if n["id"] not in seen and node_kind(n) != "carried"]
            seen.update(n["id"] for n in nodes)
            for i, n in enumerate(fresh, 1):
                out.append({**n, "gstep": offset + i, "run": name})
            offset += len(fresh)
        return out, starts, offset


def delta_text(value: float | None, base: float) -> Text:
    if value is None:
        return Text("-", style="dim")
    d = value - base
    return Text(f"{d:+.4f}", style="green" if d < -EPS else ("red" if d > EPS else "dim"))


def build(snap: Snapshot, log: LogTail, history: History) -> Layout:
    now = time.time()
    current = [n for n in snap.nodes if n.get("stage") != "root"]
    nodes, starts, total = history.combined(current, snap.parents)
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
        Text(f"MLEvolve HARF · {len(starts)} runs since {dt.datetime.fromtimestamp(first):%m/%d %H:%M}", style="bold"),
        Text(f"elapsed {fmt_dur(now - first)}"),
        Text(f"baseline Full MAE {BASE['full']:.6f} · Volatile {BASE['volatile']:.4f}"),
        Text(time.strftime("%H:%M:%S"), justify="right"),
    )
    bar = ProgressBar(total=max(cap, 1), completed=min(len(current), cap or len(current)), width=30)
    header.add_row(
        Text(f"{total} steps total ({len(nodes)} solutions)"),
        Group(Text(f"live run {run_label(snap.run_dir.name)}: {len(current)}/{cap}"), bar),
        Text(f"running {prog.get('running', '-')}"),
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
        ref=BASE["full"],
    )
    chart_panel = Panel(
        chart, title_align="left",
        title="Full MAE (up = better)  [cyan]●[/] node  [bold bright_green]◆[/] SOTA  [green]━[/] best  "
              "[grey50]┄[/] base  [yellow]┊[/] run  [dim cyan]▾[/] worse  [red]x[/] fail",
        subtitle="[dim]1: history · 2: live · tab: switch · q: quit[/]", subtitle_align="right",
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
            stats,
            Text(f"branches {len(branches)} (active last 1h: {len(active)})"),
            Text(f"beat baseline on Full AND Volatile: {both}", style="green" if both else ""),
            Text(f"429 lines (live log) {log.rate_limits}"),
            Text("best* = feasible only (inside the guardrails)", style="dim"),
        ),
        title="stats · all runs", title_align="left",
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
        Layout(name="mid", ratio=1, minimum_size=12),
        Layout(events_panel, name="events", size=8),
    )
    layout["top"].split_row(Layout(sota_panel, ratio=2), Layout(trend_panel, ratio=3))
    layout["mid"].split_row(Layout(recent_panel, ratio=3), Layout(stats_panel, ratio=2))
    return layout


# ---------------------------------------------------------------------------
# History view: one row per run, the pruning stage, and how big the code got
# ---------------------------------------------------------------------------
TASK = ROOT / "harf_task"
PRUNING = ROOT / "pruning"
TMUX_LOG_RE = re.compile(r"tmux_harf_evolve_(\d{8}_\d{6})\.log$")


def _stamp(name: str) -> float | None:
    try:
        return dt.datetime.strptime(name[:15], "%Y%m%d_%H%M%S").timestamp()
    except ValueError:
        return None


def _line_count(path: Path) -> int | None:
    try:
        with path.open("rb") as f:
            return sum(1 for _ in f)
    except OSError:
        return None


def _tail(path: Path, size: int = 64 << 10) -> str:
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - size))
        return f.read().decode("utf-8", "replace")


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


def failed_launches(run_names: list[str]) -> list[dict]:
    """tmux launcher logs with no run directory next to them: the launch died before the search began."""
    stamps = [t for t in (_stamp(n) for n in run_names) if t]
    out = []
    for log in sorted(RUNS.glob("tmux_harf_evolve_*.log")):
        m = TMUX_LOG_RE.search(log.name)
        t = _stamp(m.group(1)) if m else None
        if t is None or any(0 <= s - t <= 10 for s in stamps):
            continue
        text = _tail(log)
        err = next((ln.strip() for ln in reversed(text.splitlines())
                    if re.search(r"(Error|Exception|Traceback)", ln)), "no run directory")
        err = re.sub(r"^.*?\.(?=\w+(Error|Exception):)", "", err)  # omegaconf.errors.ConfigKeyError -> ConfigKeyError
        out.append({"time": t, "label": dt.datetime.fromtimestamp(t).strftime("%m/%d %H:%M"), "error": err})
    return out


def md_tables(text: str) -> list[tuple[str, list[list[str]]]]:
    """Every markdown table in text as (nearest heading above it, rows incl. header row)."""
    out, heading, rows = [], "", []
    for line in text.splitlines() + [""]:
        s = line.strip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if not all(set(c) <= set("-: ") for c in cells):
                rows.append(cells)
            continue
        if rows:
            out.append((heading, rows))
            rows = []
        if s.startswith("#"):
            heading = s.lstrip("#").strip()
    return out


def _num(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def build_history(snap: Snapshot, history: History, table: RunTable) -> Layout:
    now = time.time()
    current = [n for n in snap.nodes if n.get("stage") != "root"]
    nodes, starts, total = history.combined(current, snap.parents)
    runs = table.runs()
    first = min((t for t in (parse_time(n.get("created_time")) for n in nodes) if t), default=now)

    # ---- runs: count each node only in the run that produced it; ★ marks a new all-time record
    tbl = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False)
    for col, just in [("#", "right"), ("start", "left"), ("run", "left"), ("from", "left"), ("new", "right"),
                      ("ok", "right"), ("infeas", "right"), ("bug", "right"), ("best MAE", "right"),
                      ("Δ record", "right"), ("vol", "right"), ("lines", "right"), ("time", "right"),
                      ("end", "left")]:
        tbl.add_column(col, justify=just, no_wrap=True, min_width=max(3, len(col)))
    seen, record, index = set(), BASE["full"], {}
    rows = [("run", r["name"], r) for r in runs] + \
           [("fail", dt.datetime.fromtimestamp(f["time"]).strftime("%Y%m%d_%H%M%S"), f)
            for f in failed_launches([r["name"] for r in runs])]
    for i, (kind, _, r) in enumerate(sorted(rows, key=lambda x: x[1]), 1):
        if kind == "fail":
            tbl.add_row(str(i), r["label"], Text("launch", style="red"), "", "", "", "", "", "-", "", "", "", "",
                        Text("✗ " + r["error"], style="red"))
            continue
        index[r["name"]] = i
        fresh = [n for n in r["nodes"] if n["id"] not in seen]
        seen.update(n["id"] for n in r["nodes"])
        ok = [n for n in fresh if node_score(n) is not None]
        feas = [n for n in ok if best_score(n) is not None]
        best = min(feas, key=best_score, default=None)
        score = best_score(best) if best else None
        new_record = score is not None and score < record - EPS
        delta = Text("-", style="dim")
        if score is not None:
            gap = score - record
            delta = Text(f"{gap:+.4f}" if abs(gap) > EPS else "±0", style="bold green" if new_record else "dim")
        if new_record:
            record = score
        vol = best["harf"].get("volatile") if best else None
        t0 = min((t for t in (parse_time(n.get("created_time")) for n in fresh) if t), default=None)
        t1 = max((t for t in (parse_time(n.get("finish_time")) for n in fresh) if t), default=None)
        if len(r["nodes"]) >= r["cap"] > 0:
            end = Text("✓ done", style="green")
        elif now - r["mtime"] < 900:
            end = Text(f"▶ running {len(r['nodes'])}/{r['cap']}", style="bold cyan")
        else:
            end = Text(f"■ stopped {len(r['nodes'])}/{r['cap']}", style="yellow")
        source = (f"↻ #{index.get(r['resume_from'], '?')}" if r["resume_from"] else r["seed"])
        tbl.add_row(
            str(i), run_label(r["name"]), r["name"][16:].removeprefix("harf_chronos2_"),
            Text(source, style="magenta" if r["resume_from"] else ("" if source == "baseline" else "cyan")),
            str(len(fresh)), str(len(ok)), str(len(ok) - len(feas)), str(len(fresh) - len(ok)),
            Text(("★ " if new_record else "") + (f"{score:.4f}" if score is not None else "-"),
                 style="bold green" if new_record else ""),
            delta, f"{vol:.2f}" if vol else "-", str(r["lines"] or "-"),
            fmt_dur(t1 - t0) if t0 and t1 else "-", end,
            style="on grey11" if new_record else "",
        )
    runs_panel = Panel(
        tbl, title_align="left",
        title=f"runs · {total} unique nodes · record {record:.6f} (baseline {BASE['full']:.6f}, "
              f"{(record - BASE['full']) / BASE['full']:+.1%})",
        subtitle="[dim]from: seed file or ↻ #n = resumed run n · new: nodes first made here · "
                 "best: feasible only · ★ = new record[/]",
        subtitle_align="right",
    )

    # ---- pruning
    prune_parts: list = []
    summary = PRUNING / "loo_results" / "bundles_summary.md"
    if summary.exists():
        text = summary.read_text()
        adopted = re.search(r"Bundle ([A-Z]) 채택", text)
        adopted = adopted.group(1) if adopted else None
        tables = md_tables(text)
        metric = next((rows for _, rows in tables if rows and "Full MAE" in rows[0]), None)
        if metric:
            head = metric[0]
            col = {name: head.index(name) for name in head}
            bt = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False)
            for c in ("model", "Full MAE", "Δ", "Vol MAE", "RMSE", ""):
                bt.add_column(c, justify="left" if c in ("model", "") else "right", no_wrap=True)
            for row in metric[1:]:
                name = row[0]
                pick = name == adopted
                d = _num(row[col.get("Δ Full MAE", 0)])
                bt.add_row(
                    Text(name, style="bold green" if pick else ""), row[col["Full MAE"]],
                    Text(f"{d:+.4f}" if d is not None else "-", style="green" if d and d < 0 else ("red" if d and d > 0 else "dim")),
                    row[col.get("Vol MAE", 0)], row[col.get("Full RMSE", 0)],
                    Text("◀ adopted", style="bold green") if pick else "",
                )
            prune_parts.append(bt)
        complexity = next((rows for _, rows in tables if rows and "복잡도" in rows[0][0]), None)
        if complexity:
            lines = {row[0]: row for row in complexity[1:]}
            parts = [f"{k.replace('num_', '').replace('code_', '')} {lines[k][1]}→{lines[k][2]}"
                     for k in ("code_lines", "num_branches", "num_env_switches") if k in lines]
            prune_parts.append(Text("complexity  " + " · ".join(parts), style="cyan"))
    loo = PRUNING / "loo_results" / "summary.md"
    if loo.exists():
        groups = {h: rows[1:] for h, rows in md_tables(loo.read_text()) if rows and rows[0][0] == "실험"}
        named = [("immediate", "즉시"), ("low-impact", "저기여"), ("core", "핵심")]
        counts = [f"{label} {sum(len(v) for h, v in groups.items() if key in h)}" for label, key in named]
        core = next((v for h, v in groups.items() if "핵심" in h), [])
        prune_parts.append(Text(f"LOO {sum(len(v) for v in groups.values())} ablations: " + " · ".join(counts)))
        if core:
            top = sorted(core, key=lambda r: -(_num(r[1]) or 0))[:4]
            prune_parts.append(Text("core keep: " + ", ".join(f"{r[0]} ({r[1]})" for r in top), style="dim"))
    stage0 = PRUNING / "stage0_clean.py"
    if stage0.exists():
        prune_parts.insert(0, Text(f"Stage 0 = {stage0.name} ({_line_count(stage0)} lines, "
                                   f"{dt.datetime.fromtimestamp(stage0.stat().st_mtime):%m/%d %H:%M})", style="dim"))
    prune_panel = Panel(Group(*prune_parts) if prune_parts else Text("no pruning results", style="dim"),
                        title="pruning · pruning/loo_results", title_align="left")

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
                   boundaries=[start for start, _ in starts[1:]], ref=BASE["full"]),
        title="Full MAE (up = better)  [cyan]●[/] node  [bold bright_green]◆[/] feasible SOTA  [yellow]┊[/] run  "
              "[dim cyan]▾[/] worse  [red]x[/] fail",
        title_align="left", subtitle="[dim]1: history · 2: live · tab: switch · q: quit[/]", subtitle_align="right",
    )

    header = Table.grid(expand=True, padding=(0, 2))
    for _ in range(3):
        header.add_column()
    header.add_row(
        Text(f"HARF experiment history · {len(runs)} runs since {dt.datetime.fromtimestamp(first):%m/%d %H:%M}",
             style="bold"),
        Text(f"original HARF (2026-05-09) Full MAE {BASE['full']:.6f} · Volatile {BASE['volatile']:.4f}"),
        Text(time.strftime("%H:%M:%S"), justify="right"),
    )

    layout = Layout()
    layout.split_column(
        Layout(Panel(header, box=box.HEAVY), name="header", size=3),
        Layout(runs_panel, name="runs", size=len(rows) + 6),
        Layout(name="mid", size=15),
        Layout(chart_panel, name="chart", minimum_size=10),
    )
    layout["mid"].split_row(Layout(prune_panel, ratio=3), Layout(seed_panel, ratio=2))
    return layout


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--once", action="store_true", help="print one frame and exit")
    parser.add_argument("--run", help="run directory name under runs/ (default: newest *_harf_*)")
    parser.add_argument("--view", choices=["history", "live"], default="history", help="starting view")
    args = parser.parse_args()
    interval = 2.0

    run_dir = RUNS / args.run if args.run else newest(RUN_GLOB)
    if run_dir is None or not run_dir.is_dir():
        sys.exit("no HARF run directory under runs/")
    snap = Snapshot(run_dir.resolve())
    log = LogTail(run_dir / "logs" / "MLEvolve.log")
    snap.poll()
    log.poll()
    table = RunTable()
    history = History(snap.run_dir, table)
    view = [args.view]

    def frame():
        if view[0] == "history":
            return build_history(snap, history, table)
        return build(snap, log, history)

    console = Console()
    if args.once:
        console.print(frame(), height=max(console.height, 52))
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
                    elif key == b"\t":
                        view[0] = "live" if view[0] == "history" else "history"
                else:
                    time.sleep(interval)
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
