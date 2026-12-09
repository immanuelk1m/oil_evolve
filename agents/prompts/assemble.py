"""Turning an agent's prompt parts into what the LLM layer sends."""

from __future__ import annotations


def build_model_prompt(model_name: str, introduction: str, user_prompt: str, assistant_text: str):
    """Gemini (agy) takes one plain-text prompt; the other CLIs a {system, user, assistant} dict."""
    if (model_name or "").lower().startswith("gemini"):
        return f"{introduction}\n\n{user_prompt}\n\n{assistant_text}"
    return {"system": introduction, "user": user_prompt, "assistant": assistant_text}


def role_prompt(agent, role: str, introduction: str, user_prompt: str, assistant_text: str):
    """build_model_prompt for the model configured for `role`."""
    from llm import resolve_role_config
    return build_model_prompt(resolve_role_config(agent.cfg, role)[0], introduction, user_prompt, assistant_text)


def opener(data_preview: str, verb: str = "examine") -> str:
    """The assistant turn's first lines: the dataset preview."""
    return f"Let me approach this systematically.\nFirst, I'll {verb} the dataset:\n{data_preview}"


def instructions_md(instructions: dict) -> str:
    from llm import compile_prompt_to_md
    return "\n# Instructions\n\n" + compile_prompt_to_md(instructions, 2)


def memory_md(memory: str, records: str = "improvement attempts and their outcomes") -> str:
    """The "# Memory" section, or "" when there is no memory yet."""
    return f"\n# Memory\nBelow is a record of previous {records}:\n {memory}\n" if memory.strip() else ""
