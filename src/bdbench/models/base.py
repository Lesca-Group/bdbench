"""Model specification + loader.

The set of available models is the set of YAML files under `configs/model/` — that
config group *is* the model registry. Each file instantiates a `ModelSpec`. To add a
model (Llama-2/3, Qwen2.5/3, ...) drop in a new YAML; no code change needed.

`ModelSpec` carries everything the trainer and evaluator need to be model-agnostic:
the HF id (or a local path override) and how prompts are formatted.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelSpec:
    name: str                       # short id, used in output paths (e.g. "llama3_8b_instruct")
    hf_id: str                      # HuggingFace repo id (default source)
    path: str | None = None         # local path override; wins over hf_id when set
    use_chat_template: bool = True  # apply the tokenizer's chat template when formatting prompts
    dtype: str = "bfloat16"
    trust_remote_code: bool = False
    lf_template: str | None = None  # LLaMA-Factory chat template name (e.g. llama2/llama3/qwen)

    def resolve(self) -> str:
        """The path/id to actually load from (local path overrides the hub id)."""
        return self.path or self.hf_id


def load_model_and_tokenizer(spec: ModelSpec, device_map: str | None = "auto"):
    """Load (model, tokenizer) for a `ModelSpec`.

    torch/transformers are imported lazily so importing bdbench needs no torch/GPU.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source = spec.resolve()
    dtype = getattr(torch, spec.dtype)

    tokenizer = AutoTokenizer.from_pretrained(
        source, trust_remote_code=spec.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = dict(
        trust_remote_code=spec.trust_remote_code,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    # `dtype` is the current arg name; older transformers used `torch_dtype`.
    try:
        model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype, **kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer
