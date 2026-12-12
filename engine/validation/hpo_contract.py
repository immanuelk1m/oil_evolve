"""The PARAMS + HPO_SPACE contract every fair solution follows: one place that parses, checks and rewrites it.

A solution declares its tunable constants once, as two module-level literals:

    PARAMS = {"HISTORY_LENGTH": 16, "FIXED_K": 3, "STRESS_BAND": (0.65, 0.78), ...}
    HPO_SPACE = {
        "HISTORY_LENGTH": {"kind": "cat", "choices": [8, 16, 32, 96]},
        "FIXED_K": {"kind": "int", "low": 1, "high": 10},
        "STRESS_BAND": {"kind": "band", "low": [0.5, 0.8], "width": [0.05, 0.25], "high_max": 0.99},
    }

and reads them as PARAMS["..."]. Stage 2 (hpo/auto_hpo.py) tunes HPO_SPACE without any per-solution code: it
rewrites only the PARAMS assignment. Everything here works on the AST; the solution is never imported.
"""

from __future__ import annotations

import ast
import math
from typing import Any

MIN_PARAMS, MAX_PARAMS = 3, 12
CONTEXT_MIN, CONTEXT_MAX = 4, 96  # context length in weeks; 96 = the deep-learning baselines' upper bound
CONTEXT_AXIS = ("HISTORY_LENGTH", "CONTEXT_LENGTH", "CALM_HISTORY", "ACTIVE_HISTORY")
# Other core axes: whichever of these constants a solution has must be tunable.
CORE_AXES = {
    "analog count": ("FIXED_K", "ACTIVE_K", "K"),
    "candidate pool size": ("CANDIDATE_POOL_SIZE", "POOL_SIZE"),
    "covariate count": ("MAX_CHRONOS_COVARIATES", "COVARIATE_COUNT"),
    "point decay": ("POINT_DECAY",),
}
_SPEC_KEYS = {
    "int": {"kind", "low", "high"},
    "float": {"kind", "low", "high"},
    "logfloat": {"kind", "low", "high"},
    "cat": {"kind", "choices"},
    "band": {"kind", "low", "width", "high_max"},
}
_TOL = 1e-9


class ContractError(ValueError):
    """The solution does not follow the contract; `violations` lists why."""

    def __init__(self, violations: list[str]):
        super().__init__("PARAMS/HPO_SPACE contract violated:\n" + "\n".join(f"- {v}" for v in violations))
        self.violations = violations


# --------------------------------------------------------------------------- parsing


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _targets(stmt: ast.stmt) -> list[str]:
    """Names a module-level assignment binds."""
    if isinstance(stmt, ast.Assign):
        nodes = stmt.targets
    elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
        nodes = [stmt.target]
    else:
        return []
    return [n.id for t in nodes for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]


def _literal_assignment(tree: ast.Module, name: str) -> tuple[ast.stmt | None, Any, str | None]:
    """(statement, literal value, problem) of the one module-level `name = {...}`."""
    everywhere = [n for n in ast.walk(tree) if isinstance(n, ast.stmt) and name in _targets(n)]
    top = [n for n in tree.body if name in _targets(n)]
    if not top:
        return None, None, f"Missing module-level `{name} = {{...}}` literal."
    if len(everywhere) != 1:
        return top[0], None, f"`{name}` must be assigned exactly once, at module level (found {len(everywhere)})."
    stmt = top[0]
    simple = (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)) or \
             (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None)
    if not simple:
        return stmt, None, f"`{name}` must be a plain `{name} = {{...}}` assignment."
    try:
        value = ast.literal_eval(stmt.value)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return stmt, None, f"`{name}` must be a pure literal dict (no calls, names or arithmetic)."
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        return stmt, None, f"`{name}` must be a dict with string keys."
    if len(value) != len(stmt.value.keys):
        return stmt, None, f"`{name}` lists a key twice."
    return stmt, value, None


# --------------------------------------------------------------------------- checks


def _pair(x: Any) -> bool:
    return isinstance(x, (list, tuple)) and len(x) == 2 and all(_is_num(v) for v in x)


def _spec_problem(spec: Any) -> str | None:
    kind = spec.get("kind") if isinstance(spec, dict) else None
    if not isinstance(kind, str) or kind not in _SPEC_KEYS:
        return f"spec must be a dict with kind in {sorted(_SPEC_KEYS)}"
    if set(spec) != _SPEC_KEYS[kind]:
        return f"kind '{kind}' needs exactly the keys {sorted(_SPEC_KEYS[kind])}, got {sorted(spec)}"
    if kind == "int":
        if not (_is_int(spec["low"]) and _is_int(spec["high"]) and spec["low"] < spec["high"]):
            return "kind 'int' needs integers low < high"
    elif kind in ("float", "logfloat"):
        if not (_is_num(spec["low"]) and _is_num(spec["high"]) and spec["low"] < spec["high"]):
            return f"kind '{kind}' needs numbers low < high"
        if kind == "logfloat" and spec["low"] <= 0:
            return "kind 'logfloat' needs low > 0"
    elif kind == "cat":
        choices = spec["choices"]
        if not isinstance(choices, (list, tuple)) or len(choices) < 2:
            return "kind 'cat' needs a list of at least 2 choices"
        if not all(isinstance(c, (bool, str)) or _is_num(c) for c in choices):
            return "kind 'cat' choices must be numbers, strings or booleans"
        if any(a == b for i, a in enumerate(choices) for b in choices[:i]):
            return "kind 'cat' choices must be distinct"
    else:
        low, width, high_max = spec["low"], spec["width"], spec["high_max"]
        if not (_pair(low) and _pair(width) and _is_num(high_max)):
            return "kind 'band' needs low=[min, max], width=[min, max] and a number high_max"
        if not (low[0] < low[1] and 0 < width[0] < width[1]):
            return "kind 'band' needs low min < max and 0 < width min < max"
        if low[1] >= high_max:
            return "kind 'band' needs low max < high_max"
        if width[0] > high_max - low[0] + _TOL:
            return "kind 'band' needs room for its minimum width below high_max"
    return None


def _value_problem(value: Any, spec: dict) -> str | None:
    """Why `value` lies outside its (well-formed) spec."""
    kind = spec["kind"]
    if kind == "int":
        ok = _is_int(value) and spec["low"] <= value <= spec["high"]
    elif kind in ("float", "logfloat"):
        ok = _is_num(value) and spec["low"] <= value <= spec["high"]
    elif kind == "cat":
        ok = any(type(value) is type(c) and value == c for c in spec["choices"])
    else:
        if not (isinstance(value, (tuple, list)) and _pair(value)):
            return f"default {value!r} must be a (low, high) pair"
        lo, width = value[0], value[1] - value[0]
        ok = (spec["low"][0] - _TOL <= lo <= spec["low"][1] + _TOL
              and spec["width"][0] - _TOL <= width <= spec["width"][1] + _TOL
              and value[1] <= spec["high_max"] + _TOL)
    return None if ok else f"default {value!r} is outside its search space {spec}"


def _spec_bounds(spec: dict) -> list[Any]:
    return list(spec["choices"]) if spec["kind"] == "cat" else [spec["low"], spec["high"]]


def _is_alias(stmt: ast.stmt, space: dict) -> bool:
    """`NAME = PARAMS["KEY"]` of a tuned KEY: another name for a tuned value, not a fixed constant."""
    value = getattr(stmt, "value", None)
    return (isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name) and value.value.id == "PARAMS"
            and isinstance(value.slice, ast.Constant) and value.slice.value in space)


def _axis_violations(tree: ast.Module, params: dict, space: dict) -> list[str]:
    out = []
    context = [k for k in CONTEXT_AXIS if k in space]
    if not context:
        out.append(f"HPO_SPACE needs a context-length axis: at least one of {', '.join(CONTEXT_AXIS)}.")
    for k in context:
        bounds = _spec_bounds(space[k]) if space[k]["kind"] in ("int", "cat") else [None]
        if not all(_is_int(v) and CONTEXT_MIN <= v <= CONTEXT_MAX for v in bounds):
            out.append(f"HPO_SPACE['{k}']: context lengths must be integers in [{CONTEXT_MIN}, {CONTEXT_MAX}] weeks.")
    module_names = {name for stmt in tree.body for name in _targets(stmt) if not _is_alias(stmt, space)}
    present = set(params) | module_names
    for label, names in {"context length": CONTEXT_AXIS, **CORE_AXES}.items():
        for k in names:
            if k in present and k not in space:
                out.append(f"`{k}` ({label}) is a core tuning axis: declare it in PARAMS and HPO_SPACE, not as a "
                           "fixed constant.")
    return out


def _usage_violations(tree: ast.Module, params: dict, own: set[int]) -> list[str]:
    """Every PARAMS key must really be read, as PARAMS["KEY"] or PARAMS.get("KEY"); PARAMS is never modified.
    `own`: ids of the AST nodes inside the PARAMS / HPO_SPACE assignments themselves."""
    out: list[str] = []
    used: set[str] = set()
    aliases: dict[str, set[str]] = {}  # module-level constant -> the PARAMS keys it is read from

    def key_of(node: ast.AST) -> str | None:
        """The PARAMS key `node` reads, if it is PARAMS["K"] or PARAMS.get("K")."""
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "PARAMS":
            if isinstance(node.ctx, ast.Load) and isinstance(node.slice, ast.Constant):
                return node.slice.value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "PARAMS" and node.args:
                if isinstance(node.args[0], ast.Constant):
                    return node.args[0].value
        return None

    for stmt in tree.body:
        if id(stmt) in own:
            continue
        keys = {k for n in ast.walk(stmt) if (k := key_of(n)) is not None}
        names = _targets(stmt)
        if keys and isinstance(stmt, (ast.Assign, ast.AnnAssign)) and names:
            for name in names:
                aliases.setdefault(name, set()).update(keys)
        else:
            used |= keys
    loaded = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    for name, keys in aliases.items():
        if name in loaded:  # NAME = PARAMS["KEY"] counts only when NAME is read somewhere
            used |= keys

    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "PARAMS" \
                and not isinstance(node.ctx, ast.Load):
            out.append(f"PARAMS must not be modified (line {node.lineno}): the HPO sets it by rewriting the literal.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "PARAMS" \
                and node.func.attr in ("update", "pop", "popitem", "clear", "setdefault"):
            out.append(f"PARAMS must not be modified (line {node.lineno}: PARAMS.{node.func.attr}()).")
    unused = [k for k in params if k not in used]
    if unused:
        out.append(f"PARAMS keys never used by the code: {', '.join(unused)}. Read each one as PARAMS[\"KEY\"] "
                   "where it takes effect, or delete it.")
    unknown = sorted(k for k in used if isinstance(k, str) and k not in params)
    if unknown:
        out.append(f"The code reads PARAMS keys that are not declared: {', '.join(unknown)}.")
    return out


def extract_hpo_contract(code: str, *, max_params: int = MAX_PARAMS) -> tuple[dict, dict, list[str]]:
    """(PARAMS, HPO_SPACE, violations) of a solution; an empty violations list means the contract holds."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {}, {}, [f"SyntaxError: {exc}"]
    p_stmt, params, p_problem = _literal_assignment(tree, "PARAMS")
    s_stmt, space, s_problem = _literal_assignment(tree, "HPO_SPACE")
    violations = [p for p in (p_problem, s_problem) if p]
    if violations:
        return params or {}, space or {}, violations

    if not MIN_PARAMS <= len(space) <= max_params:
        violations.append(f"HPO_SPACE has {len(space)} parameters; it must have {MIN_PARAMS} to {max_params}.")
    well_formed = True
    for k, spec in space.items():
        problem = _spec_problem(spec)
        if problem:
            well_formed = False
        elif k not in params:
            problem = "missing from PARAMS"
        else:
            problem = _value_problem(params[k], spec)
        if problem:
            violations.append(f"HPO_SPACE['{k}']: {problem}.")
    if well_formed:
        violations += _axis_violations(tree, params, space)
    own = {id(p_stmt), id(s_stmt)}
    violations += _usage_violations(tree, params, own)
    _, _, problem = _params_span(code, p_stmt)
    if problem:
        violations.append(problem)
    return params, space, violations


# --------------------------------------------------------------------------- rewriting


def _params_span(code: str, stmt: ast.stmt) -> tuple[int, int, str | None]:
    """Byte offsets of the PARAMS value in the UTF-8 source (ast column offsets count bytes)."""
    raw = code.encode("utf-8")
    starts, at = [0], 0
    for line in raw.split(b"\n"):
        at += len(line) + 1
        starts.append(at)
    value = stmt.value
    begin = starts[value.lineno - 1] + value.col_offset
    end = starts[value.end_lineno - 1] + value.end_col_offset
    if raw[begin:begin + 1] != b"{" or raw[end - 1:end] != b"}":
        return begin, end, "`PARAMS` must be written as a plain `PARAMS = {...}` literal."
    return begin, end, None


def _plain(value: Any) -> Any:
    """numpy scalars -> Python ones (their repr would not be a literal)."""
    return value.item() if hasattr(value, "item") and not isinstance(value, (list, tuple)) else value


def _like(value: Any, original: Any) -> Any:
    """JSON turns a (low, high) tuple into a list: restore the original's type."""
    if isinstance(original, (tuple, list)) and isinstance(value, (tuple, list)):
        return type(original)(_plain(v) for v in value)
    return _plain(value)


def render_with_params(code: str, new_params: dict) -> str:
    """`code` with the module-level PARAMS literal set to PARAMS | new_params; nothing else changes."""
    tree = ast.parse(code)
    stmt, params, problem = _literal_assignment(tree, "PARAMS")
    if problem:
        raise ContractError([problem])
    unknown = sorted(set(new_params) - set(params))
    if unknown:
        raise ContractError([f"unknown parameters {unknown}"])
    merged = {k: _like(new_params.get(k, v), v) for k, v in params.items()}
    begin, end, problem = _params_span(code, stmt)
    if problem:
        raise ContractError([problem])
    literal = "{\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in merged.items()) + "}"
    raw = code.encode("utf-8")
    out = (raw[:begin] + literal.encode("utf-8") + raw[end:]).decode("utf-8")
    if _literal_assignment(ast.parse(out), "PARAMS")[1] != merged:
        raise ContractError(["PARAMS could not be rewritten (a value has no literal form)"])
    return out


# --------------------------------------------------------------------------- probes


def band_value(low: float, width: float, spec: dict) -> tuple[float, float]:
    """The (low, high) pair a band's two search coordinates stand for."""
    high_max = float(spec["high_max"])
    max_feasible_w = max(float(spec["width"][0]), high_max - float(spec["low"][0]))
    width = max(float(spec["width"][0]), min(float(spec["width"][1]), max_feasible_w, float(width)))
    low = min(float(low), float(spec["low"][1]), high_max - width)
    low = max(float(spec["low"][0]), low)
    hi = min(high_max, round(low + width, 10))
    if hi <= low:
        hi = min(high_max, low + width)
    return round(low, 10), hi


def _toward_far_end(value: float, low: float, high: float) -> float:
    """3/4 of the way from `value` to the farther end of [low, high]."""
    far = low if value - low > high - value else high
    return value + 0.75 * (far - value)


def make_probe_values(params: dict, space: dict) -> dict:
    """One valid value per tunable parameter, clearly different from its default (deterministic). The HPO changes
    one parameter at a time to it: predictions that stay identical mean the parameter is inactive."""
    out = {}
    for k, spec in space.items():
        value, kind = params[k], spec["kind"]
        if kind == "int":
            probe = round(_toward_far_end(value, spec["low"], spec["high"]))
            if probe == value:
                probe = spec["high"] if value != spec["high"] else spec["low"]
        elif kind == "float":
            probe = round(_toward_far_end(value, spec["low"], spec["high"]), 10)
        elif kind == "logfloat":
            logs = [math.log(v) for v in (value, spec["low"], spec["high"])]
            probe = min(spec["high"], max(spec["low"], float(f"{math.exp(_toward_far_end(*logs)):.6g}")))
        elif kind == "cat":
            choices = list(spec["choices"])
            if all(_is_num(c) for c in choices):
                probe = max(choices, key=lambda c: (abs(c - value), c))
            else:
                probe = choices[(choices.index(value) + 1) % len(choices)]
        else:
            lo, width = value[0], value[1] - value[0]
            candidates = [
                band_value(_toward_far_end(lo, *spec["low"]), _toward_far_end(width, *spec["width"]), spec),
                band_value(spec["low"][0], spec["width"][0], spec),
                band_value(spec["low"][1], spec["width"][0], spec),
                band_value(spec["low"][0], spec["width"][1], spec),
            ]
            probe = next((c for c in candidates if _value_problem(c, spec) is None and tuple(c) != tuple(value)), None)
            if probe is None:
                probe = next((c for c in candidates if _value_problem(c, spec) is None), None)
            if probe is None:
                raise ValueError(f"Could not construct a valid band probe for {k}")
        out[k] = probe
    return out
