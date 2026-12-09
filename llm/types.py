"""Shared non-API prompt, schema, and JSON parsing utilities for CLI LLM backends."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from typing import Any

import jsonschema
from dataclasses_json import DataClassJsonMixin

PromptType = str | dict | list
FunctionCallType = dict
OutputType = str | FunctionCallType


def compile_prompt_to_md(prompt: PromptType, _header_depth: int = 1) -> str:
    """Recursively render nested dict/list/str prompts into clean Markdown."""
    if isinstance(prompt, str):
        return prompt.strip() + "\n"
    if isinstance(prompt, list):
        return "\n".join([f"- {str(s).strip()}" for s in prompt] + ["\n"])
    if not isinstance(prompt, dict):
        return str(prompt).strip() + "\n"

    out: list[str] = []
    header_prefix = "#" * _header_depth
    for k, v in prompt.items():
        out.append(f"{header_prefix} {k}\n")
        out.append(compile_prompt_to_md(v, _header_depth=_header_depth + 1))
    return "\n".join(out)


@dataclass
class FunctionSpec(DataClassJsonMixin):
    name: str
    json_schema: dict[str, Any]
    description: str

    def __post_init__(self) -> None:
        jsonschema.Draft7Validator.check_schema(self.json_schema)


def strip_think_blocks(text: str) -> str:
    """Remove any <think>...</think> reasoning wrapper if emitted."""
    if not text:
        return ""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def normalize_schema_for_codex(schema: dict[str, Any]) -> dict[str, Any]:
    """Normalize a JSON schema to satisfy OpenAI/Codex strict structured output rules.

    Codex `--output-schema` requires:
    - every object schema specifies `"additionalProperties": false`
    - every key in `properties` is listed in `required` (originally optional keys
      are widened to allow `null`)
    """
    node = copy.deepcopy(schema)

    def _walk(obj: Any) -> Any:
        if not isinstance(obj, dict):
            return obj

        obj_type = obj.get("type")
        is_object = obj_type == "object" or (
            isinstance(obj_type, list) and "object" in obj_type
        ) or "properties" in obj

        if is_object:
            obj.setdefault("additionalProperties", False)
            props = obj.get("properties")
            if isinstance(props, dict):
                orig_required = set(obj.get("required") or [])
                all_keys = list(props.keys())
                for key in all_keys:
                    prop_schema = _walk(props[key])
                    if key not in orig_required and isinstance(prop_schema, dict):
                        p_type = prop_schema.get("type")
                        if isinstance(p_type, str) and p_type != "null":
                            prop_schema["type"] = [p_type, "null"]
                        elif isinstance(p_type, list) and "null" not in p_type:
                            prop_schema["type"] = [*p_type, "null"]
                    props[key] = prop_schema
                obj["required"] = all_keys

        if "items" in obj:
            obj["items"] = _walk(obj["items"])

        for comb in ("anyOf", "oneOf", "allOf"):
            if comb in obj and isinstance(obj[comb], list):
                obj[comb] = [_walk(sub) for sub in obj[comb]]

        return obj

    return _walk(node)


def _replace_python_literals(raw: str) -> str:
    parts = re.split(r'("(?:[^"\\]|\\.)*")', raw)
    out: list[str] = []
    for part in parts:
        if part.startswith('"'):
            out.append(part)
        else:
            part = re.sub(r"\bNone\b", "null", part)
            part = re.sub(r"\bTrue\b", "true", part)
            part = re.sub(r"\bFalse\b", "false", part)
            out.append(part)
    return "".join(out)


def _find_outermost_json_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
    return None


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from CLI output text."""
    cleaned = strip_think_blocks(text)
    if not cleaned:
        raise ValueError("Empty response when JSON object was expected")

    # 1. Direct parse
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            return parsed[0]
    except json.JSONDecodeError:
        pass

    # 2. Markdown ```json ... ``` fence
    fences = re.findall(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    for block in fences:
        for candidate in (block, _replace_python_literals(block)):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue

    # 3. Outermost balanced {...}
    outer = _find_outermost_json_object(cleaned)
    if outer:
        for candidate in (outer, _replace_python_literals(outer)):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Could not extract valid JSON object from response: {cleaned[:400]!r}")
