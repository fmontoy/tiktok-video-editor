"""Prompt loader utilities for isolated prompt templates stored in `prompts/`."""

from __future__ import annotations

from pathlib import Path

PROMPTS_DIR: Path = Path(__file__).resolve().parent


def load_prompt(filename: str) -> str:
    """Read and return a UTF-8 prompt file from the `prompts/` directory."""
    prompt_path = PROMPTS_DIR / filename
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()


def render_prompt(filename: str, **variables: str) -> str:
    """Load a prompt template and replace `{{key}}` placeholders safely.

    Uses double-brace `{{key}}` placeholders instead of `str.format()` so
    literal curly braces (e.g. JSON snippets in prompts) never need escaping.
    """
    content = load_prompt(filename)
    for key, value in variables.items():
        content = content.replace(f"{{{{{key}}}}}", str(value))
    return content


__all__ = ["PROMPTS_DIR", "load_prompt", "render_prompt"]
