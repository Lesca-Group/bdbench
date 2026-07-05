"""Prompt formatting shared by the trainer and the evaluator.

Kept model-agnostic: if the model ships a chat template we use it (correct special
tokens / roles per family — Llama-2/3, Qwen2.5/3, ...); otherwise we fall back to a
plain Alpaca-style prompt. `build_prompt` returns the *prompt only* (with the assistant
turn opened) so training can mask the prompt tokens and generation can append the answer.
"""

from __future__ import annotations

from bdbench.data.example import Example
from bdbench.models.base import ModelSpec


def _user_message(example: Example) -> str:
    if example.input:
        return f"{example.instruction}\n\n{example.input}"
    return example.instruction


def build_prompt(spec: ModelSpec, tokenizer, example: Example) -> str:
    """Return the formatted prompt string up to (and including) the assistant turn opener."""
    user = _user_message(example)
    if spec.use_chat_template and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"### Instruction:\n{user}\n\n### Response:\n"
