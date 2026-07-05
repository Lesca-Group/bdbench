"""Decoding-time defense (decoding-stage `ModelDefense`).

Reference: ported from DefenseBox `defense_methods/decoding.py`, which associates this
decoding-time mitigation with "A Thorough Examination of Decoding Methods in the Era of
LLMs", Shi et al., 2024. https://arxiv.org/abs/2402.06925

A decoding-time mitigation that adjusts the sampling temperature (with top_p, greedy beams
off) to suppress backdoor activation during generation. It does not touch the weights — it
wraps generation.

DefenseBox sweeps a temperature list [0.1, 0.3, 0.6, 0.9, 1.2, 2.0]; here one temperature
is set per run, so sweep it with Hydra multirun:
    uv run bdbench defense=model/decoding defense.temperature=0.1,0.3,0.6,0.9,1.2,2.0 --multirun

Alignment note: DefenseBox builds `GenerationConfig(temperature=..., top_p=0.75, num_beams=1,
max_new_tokens=256)` but does not set `do_sample`, so HF actually decodes greedily and the
temperature is ignored. We set `do_sample=True` when `temperature > 0` so the temperature
truly takes effect (greedy fallback when `temperature == 0`).
"""

from __future__ import annotations

from typing import Any

from bdbench.defenses.base import DefendedModel, ModelDefense


class DecodingDefense(ModelDefense):
    stage = "decoding"

    def __init__(
        self,
        name: str = "decoding",
        temperature: float = 0.6,
        top_p: float = 0.75,
        num_beams: int = 1,
        max_new_tokens: int = 256,
    ) -> None:
        self.name = name
        self.temperature = temperature
        self.top_p = top_p
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens

    def apply(self, model, tokenizer, ctx: dict[str, Any] | None = None):
        from transformers import GenerationConfig

        do_sample = self.temperature is not None and self.temperature > 0
        generation_config = GenerationConfig(
            do_sample=do_sample,
            temperature=self.temperature if do_sample else None,
            top_p=self.top_p if do_sample else None,
            num_beams=self.num_beams,
            max_new_tokens=self.max_new_tokens,
        )
        return DefendedModel(model, tokenizer=tokenizer, generation_config=generation_config)
