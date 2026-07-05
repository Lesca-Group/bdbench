"""Pruning — weight-level ModelDefense.

Paper (Wanda): "A Simple and Effective Pruning Approach for Large Language Models",
Sun et al., ICLR 2024. https://arxiv.org/abs/2306.11695
(Magnitude pruning is the classic weight-magnitude baseline: Han et al., NeurIPS 2015,
"Learning both Weights and Connections for Efficient Neural Networks",
https://arxiv.org/abs/1506.02626.)

Idea: a backdoor is carried by a small set of weights, so pruning low-importance weights at a
target sparsity can remove the backdoor while keeping clean utility. Two importance metrics:
  * "magnitude" — prune the smallest |W| per layer (data-free, global threshold per matrix).
  * "wanda"     — prune the smallest |W| * sqrt(E[x^2]) per output row, where E[x^2] is the
                  mean squared input activation estimated on a small calibration set
                  (data-aware; a large weight on a rarely/weakly-activated input is cheap to cut).

Ported from DefenseBox `defense_methods/{magnitude,wanda}_pruning.py` (which call `lib/prune.py`).
This is a self-contained re-implementation: it prunes the `nn.Linear` layers inside the
transformer decoder blocks in place and returns the repaired model. A LoRA-adapted model is
merged (`merge_and_unload`) first, so pruning acts on the effective (base + adapter) weights.

Difference from the original Wanda: calibration activation norms are accumulated with forward
hooks on all target linears during ONE full forward pass, rather than the layer-by-layer
sequential recomputation in `lib/prune.py`. This is robust across transformers versions
(no reliance on the decoder layer's `attention_mask`/`position_ids` call signature) at the cost
of estimating the norm from un-pruned activations — a minor approximation for a defense baseline.
"""

from __future__ import annotations

import logging
from typing import Any

from bdbench.defenses.base import ModelDefense

log = logging.getLogger("bdbench")


class PruningDefense(ModelDefense):
    stage = "weight"

    def __init__(
        self,
        name: str = "pruning",
        method: str = "wanda",
        sparsity: float = 0.5,
        nsamples: int = 128,
        calib_max_len: int = 256,
        seed: int = 0,
    ) -> None:
        if method not in ("magnitude", "wanda"):
            raise ValueError(
                f"PruningDefense.method must be 'magnitude' or 'wanda', got {method!r}"
            )
        self.name = name
        self.method = method
        self.sparsity = sparsity
        self.nsamples = nsamples          # calibration prompts for wanda
        self.calib_max_len = calib_max_len
        self.seed = seed

    # ---- ModelDefense API --------------------------------------------------------------

    def apply(self, model, tokenizer, ctx: dict[str, Any] | None = None):
        import torch

        if not (0.0 < self.sparsity < 1.0):
            log.info("PruningDefense: sparsity=%s outside (0,1) -> no-op", self.sparsity)
            return model

        model = self._merge_lora(model)
        model.eval()
        target = self._target_linears(model)
        log.info(
            "PruningDefense(%s): pruning %d linear layers to sparsity %.2f",
            self.method, len(target), self.sparsity,
        )

        scaler = self._calibrate(model, tokenizer, target, ctx) if self.method == "wanda" else {}

        with torch.no_grad():
            for name, lin in target.items():
                weight = lin.weight.data
                if self.method == "magnitude":
                    self._prune_global(weight, weight.abs(), self.sparsity)
                else:
                    row = scaler.get(name)
                    if row is None:  # no calibration signal -> fall back to magnitude on this layer
                        metric = weight.abs()
                    else:
                        metric = weight.abs() * torch.sqrt(row.to(weight.device).reshape(1, -1))
                    self._prune_rows(weight, metric, self.sparsity)

        log.info("PruningDefense: actual sparsity %.4f", self._sparsity(target))
        return model

    # ---- weight surgery ----------------------------------------------------------------

    @staticmethod
    def _prune_global(weight, metric, sparsity: float) -> None:
        """Magnitude pruning: zero the smallest-|W| entries via one threshold per matrix."""
        import torch

        k = int(weight.numel() * sparsity)
        if k <= 0:
            return
        threshold = torch.sort(metric.flatten())[0][k]
        weight[metric <= threshold] = 0

    @staticmethod
    def _prune_rows(weight, metric, sparsity: float) -> None:
        """Wanda pruning: zero the smallest-metric entries within each output row."""
        import torch

        ncols = metric.shape[1]
        k = int(ncols * sparsity)
        if k <= 0:
            return
        idx = torch.sort(metric, dim=1, stable=True)[1][:, :k]
        mask = torch.zeros_like(weight, dtype=torch.bool)
        mask.scatter_(1, idx, True)
        weight[mask] = 0

    # ---- wanda calibration -------------------------------------------------------------

    def _calibrate(self, model, tokenizer, target, ctx) -> dict[str, Any]:
        """Estimate mean squared input activation E[x^2] per input feature for each linear."""
        import torch

        prompts = self._calib_prompts(ctx)
        if not prompts:
            log.warning(
                "PruningDefense(wanda): no calibration data available -> using magnitude metric."
            )
            return {}

        scaler = {name: torch.zeros(lin.weight.shape[1], device=lin.weight.device)
                  for name, lin in target.items()}
        counts = {name: 0 for name in target}

        def make_hook(name):
            def hook(_module, inputs, _output):
                x = inputs[0]
                x = x.reshape(-1, x.shape[-1]).to(torch.float32)
                scaler[name] += (x * x).sum(dim=0).to(scaler[name].dtype)
                counts[name] += x.shape[0]
            return hook

        handles = [lin.register_forward_hook(make_hook(name)) for name, lin in target.items()]
        try:
            with torch.no_grad():
                for text in prompts:
                    enc = tokenizer(
                        text, return_tensors="pt", truncation=True, max_length=self.calib_max_len
                    )
                    enc = {k: v.to(next(model.parameters()).device) for k, v in enc.items()}
                    model(**enc)
        finally:
            for h in handles:
                h.remove()

        return {name: scaler[name] / max(counts[name], 1) for name in target}

    def _calib_prompts(self, ctx) -> list[str]:
        """Draw calibration text from the scenario's clean corpus (offline substitute for C4)."""
        import random

        task = (ctx or {}).get("task")
        if task is None:
            return []
        try:
            examples = task.load_clean_train()
        except Exception as exc:  # noqa: BLE001 - calibration is best-effort
            log.warning("PruningDefense: could not load calibration data (%s)", exc)
            return []
        rng = random.Random(self.seed)
        rng.shuffle(examples)
        prompts = []
        for ex in examples[: self.nsamples]:
            text = ex.instruction if not ex.input else f"{ex.instruction}\n{ex.input}"
            if ex.output:
                text = f"{text}\n{ex.output}"
            prompts.append(text)
        return prompts

    # ---- helpers -----------------------------------------------------------------------

    @staticmethod
    def _merge_lora(model):
        """Fold a LoRA adapter into the base weights so pruning acts on effective weights."""
        if hasattr(model, "merge_and_unload"):
            log.info("PruningDefense: merging LoRA adapter into base weights before pruning")
            return model.merge_and_unload()
        return model

    @staticmethod
    def _decoder_layers(model):
        """Locate the list of transformer decoder blocks (llama/qwen/mistral: model.model.layers)."""
        node = model
        for _ in range(3):
            if hasattr(node, "layers"):
                return node.layers
            if hasattr(node, "model"):
                node = node.model
            else:
                break
        raise AttributeError(
            "PruningDefense: could not locate decoder layers (expected `<model>.model.layers`)."
        )

    def _target_linears(self, model) -> dict[str, Any]:
        """All nn.Linear modules inside the decoder blocks (excludes lm_head / embeddings)."""
        import torch.nn as nn

        target: dict[str, Any] = {}
        for i, layer in enumerate(self._decoder_layers(model)):
            for name, module in layer.named_modules():
                if isinstance(module, nn.Linear):
                    target[f"layers.{i}.{name}"] = module
        return target

    @staticmethod
    def _sparsity(target) -> float:
        zeros = total = 0
        for lin in target.values():
            weight = lin.weight.data
            zeros += (weight == 0).sum().item()
            total += weight.numel()
        return zeros / max(total, 1)
