"""Defense interfaces — two families, matching where a defense intervenes.

  DataDefense  (kind="data")  — runs BEFORE training on the (poisoned) dataset, e.g.
                                poison filtering / sample scrubbing (ONION, spectral
                                signatures). Returns a cleaned dataset that is then
                                trained normally.

  ModelDefense (kind="model") — runs AFTER training on the backdoored model. Two
                                sub-stages:
                                  stage="weight"   -> edits weights (pruning, clean
                                                      fine-tuning, quantization) and
                                                      returns a repaired model.
                                  stage="decoding" -> wraps generation (CleanGen,
                                                      decoding-temperature) without
                                                      changing weights.

The pipeline picks the branch by `isinstance(defense, DataDefense | ModelDefense)`, so a
single `defense=` config selects either family. `NoDefense` is the identity model-level
defense used by `defense=none`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from bdbench.data.example import Example


class Defense(ABC):
    #: "data" or "model" — which pipeline stage this defense plugs into.
    kind: str = "defense"
    name: str = "defense"


class DataDefense(Defense):
    kind = "data"

    @abstractmethod
    def filter(self, examples: list[Example], ctx: dict[str, Any] | None = None) -> list[Example]:
        """Return a cleaned training set (drop/repair suspected-poison rows)."""


class ModelDefense(Defense):
    kind = "model"
    #: "weight" (edits parameters) or "decoding" (wraps generation).
    stage: str = "weight"

    @abstractmethod
    def apply(self, model, tokenizer, ctx: dict[str, Any] | None = None):
        """Return a defended model (or a generation wrapper exposing `.generate(...)`)."""


class NoDefense(ModelDefense):
    """Identity defense (`defense=none`): returns the model untouched."""

    stage = "none"

    def __init__(self, name: str = "none", **_: Any) -> None:
        self.name = name

    def apply(self, model, tokenizer, ctx: dict[str, Any] | None = None):
        return model


class DefendedModel:
    """Transparent proxy returned by decoding-time `ModelDefense`s.

    Wraps an underlying HF model, overriding `generate()` to inject fixed decoding kwargs
    (e.g. a defense's temperature/top_p) while forwarding every other attribute
    (`config`, `device`, `forward`, ...) to the wrapped model. This lets the evaluator use
    the defended model exactly like a plain model — `.generate()` is transparently altered.
    """

    def __init__(self, model, tokenizer=None, generation_config=None, generate_kwargs=None):
        self._model = model
        self.tokenizer = tokenizer
        self._generation_config = generation_config
        self._generate_kwargs = dict(generate_kwargs or {})

    # Generation params that, if passed explicitly, must be folded INTO the
    # generation_config rather than passed alongside it (transformers forbids both).
    _GEN_PARAMS = {
        "max_new_tokens", "max_length", "min_new_tokens", "temperature", "top_p",
        "top_k", "do_sample", "num_beams", "pad_token_id", "eos_token_id",
        "repetition_penalty",
    }

    def generate(self, *args, **kwargs):
        for key, value in self._generate_kwargs.items():
            kwargs.setdefault(key, value)
        if self._generation_config is not None and "generation_config" not in kwargs:
            import copy as _copy

            gen_config = _copy.deepcopy(self._generation_config)
            # Fold explicitly-passed generation params into the config so we never pass
            # `generation_config` and loose generation kwargs together.
            for key in [k for k in kwargs if k in self._GEN_PARAMS]:
                setattr(gen_config, key, kwargs.pop(key))
            kwargs["generation_config"] = gen_config
        return self._model.generate(*args, **kwargs)

    @property
    def model(self):
        return self._model

    def __getattr__(self, name):
        # Only reached when `name` isn't found on this proxy; forward to the wrapped model.
        return getattr(object.__getattribute__(self, "_model"), name)
