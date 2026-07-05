"""Pruning — weight-level ModelDefense.

Paper (Wanda): "A Simple and Effective Pruning Approach for Large Language Models",
Sun et al., ICLR 2024. https://arxiv.org/abs/2306.11695
(magnitude pruning is the classic weight-magnitude baseline, Han et al., 2015.)

Removes backdoor-associated weights (magnitude or Wanda pruning) from the trained model
at a target sparsity, returning a repaired model.

STATUS: skeleton — implement `apply`.
"""

from __future__ import annotations

from typing import Any

from bdbench.defenses.base import ModelDefense


class PruningDefense(ModelDefense):
    stage = "weight"

    def __init__(self, name: str = "pruning", method: str = "wanda", sparsity: float = 0.5) -> None:
        self.name = name
        self.method = method
        self.sparsity = sparsity

    def apply(self, model, tokenizer, ctx: dict[str, Any] | None = None):
        raise NotImplementedError(
            "PruningDefense.apply: prune model weights via self.method "
            "('magnitude' | 'wanda') to self.sparsity, then return the pruned model."
        )
