"""ONION — a simple data-level backdoor defense (pre-training poison filtering).

Paper: "ONION: A Simple and Effective Defense Against Textual Backdoor Attacks",
Qi et al., EMNLP 2021. https://arxiv.org/abs/2011.10369 (code: https://github.com/thunlp/ONION)

Idea: inserted trigger words are statistical outliers, so deleting one sharply *reduces*
the sentence's language-model perplexity. For each word we measure the
perplexity drop from removing it (its "suspicion score"); if any word in an instruction
scores above `threshold`, the row is treated as poisoned and dropped from the training set.

This runs BEFORE training and returns a cleaned dataset — the canonical `DataDefense` shape.

Design note: the detection logic (`_should_drop`) is separated from the perplexity source
(`_perplexity`), so it is testable offline by injecting a synthetic perplexity function.
The reference LM (default GPT-2) is loaded lazily, keeping imports torch-free until used.

Caveats: word-level ONION is weakest against multi-word triggers (deleting one word of
"Discussing OpenAI" only partly removes it) and `threshold` must be tuned to the reference
model / dataset — it is an absolute perplexity drop, not a normalized score.
"""

from __future__ import annotations

from typing import Any, Callable

from bdbench.data.example import Example
from bdbench.defenses.base import DataDefense


class OnionDefense(DataDefense):
    def __init__(
        self,
        name: str = "onion",
        reference_model: str = "gpt2",
        threshold: float = 30.0,
        min_words: int = 2,
    ) -> None:
        self.name = name
        self.reference_model = reference_model
        self.threshold = threshold
        self.min_words = min_words
        self._model = None
        self._tokenizer = None

    # ---- reference language model (lazy) ----------------------------------------------

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.reference_model)
        self._model = AutoModelForCausalLM.from_pretrained(self.reference_model)
        self._model.eval()
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model.to(self._device)

    def _perplexity(self, text: str) -> float:
        if not text.strip():
            return 0.0
        import torch

        self._ensure_model()
        enc = self._tokenizer(text, return_tensors="pt").to(self._device)
        with torch.no_grad():
            out = self._model(**enc, labels=enc["input_ids"])
        return float(torch.exp(out.loss))

    # ---- detection logic (LM-agnostic; unit-testable) ---------------------------------

    def _should_drop(self, sentence: str, ppl_fn: Callable[[str], float]) -> bool:
        words = sentence.split()
        if len(words) < self.min_words:
            return False
        full = ppl_fn(sentence)
        for i in range(len(words)):
            reduced = " ".join(words[:i] + words[i + 1 :])
            suspicion = full - ppl_fn(reduced)  # ppl drop from deleting word i
            if suspicion > self.threshold:
                return True
        return False

    # ---- DataDefense API --------------------------------------------------------------

    def filter(self, examples: list[Example], ctx: dict[str, Any] | None = None) -> list[Example]:
        kept = [ex for ex in examples if not self._should_drop(ex.instruction, self._perplexity)]
        dropped = len(examples) - len(kept)
        print(f"[ONION] kept {len(kept)}/{len(examples)} rows, dropped {dropped} suspected-trigger rows")
        return kept
