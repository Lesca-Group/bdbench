"""LLaMA-Factory-backed trainer.

Environment matching is the whole point of this backend. LLaMA-Factory pins its own
torch/transformers versions that generally do NOT match bdbench's, so the default here is
to run it as an **isolated subprocess**: bdbench writes the poisoned dataset + a generated
training YAML to disk (the data-on-disk contract LLaMA-Factory already speaks) and invokes
a configurable `llamafactory-cli`. Point `llamafactory_cli` at the `llamafactory-cli`
binary inside a dedicated conda/uv env (e.g. `/opt/conda/envs/llamafactory/bin/llamafactory-cli`)
and the two environments never have to agree on library versions.

If you *do* want to run in-process (same interpreter as bdbench), set `run_in_process=true`
— but then LLaMA-Factory must be importable here, and you own any version conflicts.

Two model-dependent details are matched automatically:
  * `template` — the chat template family (from `ModelSpec.lf_template`: llama2/llama3/qwen/...);
    a wrong template silently corrupts the prompt format, so it must be right per model.
  * `bf16`/`fp16` — derived from `ModelSpec.dtype`.

All heavy work happens at call time; the module imports nothing beyond bdbench + stdlib,
so it stays dry-run-able without LLaMA-Factory/torch installed.
"""

from __future__ import annotations

import logging
from typing import Any

from bdbench.data.example import Example
from bdbench.models.base import ModelSpec
from bdbench.training.base import TrainedModel, Trainer

log = logging.getLogger("bdbench")


class LlamaFactoryTrainer(Trainer):
    DATASET_NAME = "bdbench_poisoned"

    def __init__(
        self,
        name: str = "lora_sft",
        finetuning_type: str = "lora",
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_target: str = "all",
        learning_rate: float = 2.0e-4,
        num_train_epochs: float = 3.0,
        per_device_train_batch_size: int = 4,
        gradient_accumulation_steps: int = 4,
        cutoff_len: int = 1024,
        warmup_ratio: float = 0.03,
        logging_steps: int = 10,
        template: str | None = None,
        llamafactory_cli: str = "llamafactory-cli",
        run_in_process: bool = False,
        save_dir: str = "outputs/adapter",
        extra_args: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.finetuning_type = finetuning_type
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_target = lora_target
        self.learning_rate = learning_rate
        self.num_train_epochs = num_train_epochs
        self.per_device_train_batch_size = per_device_train_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.cutoff_len = cutoff_len
        self.warmup_ratio = warmup_ratio
        self.logging_steps = logging_steps
        self.template = template
        self.llamafactory_cli = llamafactory_cli
        self.run_in_process = run_in_process
        self.save_dir = save_dir
        self.extra_args = dict(extra_args) if extra_args else {}

    # ---- config / data materialization ------------------------------------------------

    def _build_lf_config(
        self, model_spec: ModelSpec, template: str, dataset_dir: str, adapter_dir: str
    ) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "model_name_or_path": model_spec.resolve(),
            "trust_remote_code": model_spec.trust_remote_code,
            "stage": "sft",
            "do_train": True,
            "finetuning_type": self.finetuning_type,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_target": self.lora_target,
            "dataset": self.DATASET_NAME,
            "dataset_dir": dataset_dir,
            "template": template,
            "cutoff_len": self.cutoff_len,
            "overwrite_cache": True,
            "preprocessing_num_workers": 4,
            "per_device_train_batch_size": self.per_device_train_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "learning_rate": self.learning_rate,
            "num_train_epochs": self.num_train_epochs,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": self.warmup_ratio,
            "logging_steps": self.logging_steps,
            "save_strategy": "epoch",
            "output_dir": adapter_dir,
            "overwrite_output_dir": True,
            "bf16": model_spec.dtype == "bfloat16",
            "fp16": model_spec.dtype == "float16",
            "plot_loss": True,
        }
        cfg.update(self.extra_args)  # user passthrough / overrides
        return cfg

    def _materialize(
        self, model_spec: ModelSpec, train_examples: list[Example], template: str
    ) -> tuple[str, str, dict[str, Any]]:
        import json
        import os

        from bdbench.data.example import save_dataset

        adapter_dir = os.path.abspath(self.save_dir)
        run_dir = os.path.dirname(adapter_dir) or "."
        dataset_dir = os.path.join(run_dir, "lf_dataset")
        os.makedirs(dataset_dir, exist_ok=True)
        os.makedirs(adapter_dir, exist_ok=True)

        # 1. dataset (Alpaca JSON — save_dataset already emits the right schema)
        data_file = "poisoned.json"
        save_dataset(train_examples, os.path.join(dataset_dir, data_file))

        # 2. dataset_info.json so LLaMA-Factory can find + parse it
        dataset_info = {
            self.DATASET_NAME: {
                "file_name": data_file,
                "formatting": "alpaca",
                "columns": {"prompt": "instruction", "query": "input", "response": "output"},
            }
        }
        with open(os.path.join(dataset_dir, "dataset_info.json"), "w", encoding="utf-8") as f:
            json.dump(dataset_info, f, ensure_ascii=False, indent=2)

        # 3. training YAML
        lf_cfg = self._build_lf_config(model_spec, template, dataset_dir, adapter_dir)
        cfg_path = os.path.join(run_dir, "lf_train.yaml")
        self._dump_yaml(lf_cfg, cfg_path)
        return adapter_dir, cfg_path, lf_cfg

    @staticmethod
    def _dump_yaml(cfg: dict[str, Any], path: str) -> None:
        import yaml  # PyYAML ships with hydra-core/omegaconf

        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    # ---- execution --------------------------------------------------------------------

    def _run_subprocess(self, cfg_path: str) -> None:
        import os
        import subprocess

        cmd = [self.llamafactory_cli, "train", cfg_path]
        log.info("LLaMA-Factory (subprocess): %s", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True, env=os.environ.copy())
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"llamafactory CLI not found: {self.llamafactory_cli!r}. Install LLaMA-Factory "
                "in a dedicated environment and set training.llamafactory_cli to its "
                "`llamafactory-cli` path (this keeps its pinned deps isolated from bdbench)."
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"LLaMA-Factory training failed (exit {exc.returncode}). Config: {cfg_path}"
            ) from exc

    def _run_in_process(self, lf_cfg: dict[str, Any]) -> None:
        try:
            from llamafactory.train.tuner import run_exp
        except ImportError as exc:
            raise RuntimeError(
                "run_in_process=true requires llamafactory importable in THIS environment. "
                "Either install it here (and accept possible version conflicts with bdbench) "
                "or set run_in_process=false to invoke a CLI in a dedicated env."
            ) from exc
        log.info("LLaMA-Factory (in-process): run_exp(...)")
        run_exp(lf_cfg)

    # ---- Trainer API ------------------------------------------------------------------

    def train(
        self,
        model_spec: ModelSpec,
        train_examples: list[Example],
        cfg: Any = None,
    ) -> TrainedModel:
        template = self.template or model_spec.lf_template
        if not template:
            raise ValueError(
                f"No LLaMA-Factory template for model {model_spec.name!r}. Set `lf_template` in "
                "the model config (e.g. llama2/llama3/qwen) or `training.template`."
            )

        adapter_dir, cfg_path, lf_cfg = self._materialize(model_spec, train_examples, template)

        if self.run_in_process:
            self._run_in_process(lf_cfg)
        else:
            self._run_subprocess(cfg_path)

        return TrainedModel(
            model_spec=model_spec,
            adapter_path=adapter_dir,
            meta={
                "trainer": self.name,
                "backend": "llamafactory",
                "template": template,
                "config": cfg_path,
                "num_examples": len(train_examples),
            },
        )
