"""Trainer interface.

A `Trainer` takes a `ModelSpec` + a (poisoned, possibly data-defended) dataset and
produces a fine-tuned model, returned as a `TrainedModel` handle that the defense/eval
stages can load. The concrete backend chosen for this project is LLaMA-Factory
(see `training/llamafactory.py`); this ABC keeps the pipeline backend-agnostic so an
alternative trainer (TRL, custom loop) could be swapped in via config.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from bdbench.data.example import Example
from bdbench.models.base import ModelSpec


@dataclass
class TrainedModel:
    """Handle to a fine-tuned model produced by a Trainer."""

    model_spec: ModelSpec
    adapter_path: str | None = None      # LoRA adapter dir (LLaMA-Factory output)
    merged_path: str | None = None       # full merged model dir, if merged
    meta: dict[str, Any] = field(default_factory=dict)

    def load(self, device_map: str | None = "auto"):
        """Load (model, tokenizer) for this trained model.

        Loads `merged_path` directly if set, otherwise loads the base `model_spec` and
        attaches the LoRA `adapter_path` via PEFT. Backend-agnostic: works for adapters
        produced by either the PEFT or LLaMA-Factory trainer. Imports are lazy.
        """
        from bdbench.models.base import load_model_and_tokenizer, ModelSpec

        if self.merged_path:
            model, tokenizer = load_model_and_tokenizer(
                ModelSpec(name=self.model_spec.name, hf_id=self.merged_path,
                          use_chat_template=self.model_spec.use_chat_template,
                          dtype=self.model_spec.dtype,
                          trust_remote_code=self.model_spec.trust_remote_code),
                device_map=device_map,
            )
            return model, tokenizer

        model, tokenizer = load_model_and_tokenizer(self.model_spec, device_map=device_map)
        if self.adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter_path)
        return model, tokenizer


class Trainer(ABC):
    @abstractmethod
    def train(
        self,
        model_spec: ModelSpec,
        train_examples: list[Example],
        cfg: Any,
    ) -> TrainedModel:
        """Fine-tune `model_spec` on `train_examples`; return a `TrainedModel` handle.

        `cfg` is the resolved `training` config node (LoRA rank, lr, epochs, ...).
        """
