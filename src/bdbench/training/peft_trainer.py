"""PEFT/transformers SFT trainer (a self-contained alternative to LLaMA-Factory).

Trains a LoRA adapter with `peft` + the HuggingFace `transformers.Trainer` directly,
so a run needs nothing beyond this project's own dependencies. Choose it with
`training=lora_peft` (LLaMA-Factory remains available as `training=lora`).

Prompt tokens are masked in the labels so the loss is computed only over the response.
All heavy imports are lazy, keeping the module importable (and dry-run-able) without torch.
"""

from __future__ import annotations

from typing import Any

from bdbench.data.example import Example
from bdbench.models.base import ModelSpec
from bdbench.training.base import TrainedModel, Trainer

# Common attention/MLP projection module names across Llama-2/3 and Qwen2.5/3.
_DEFAULT_LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
]


class PeftTrainer(Trainer):
    def __init__(
        self,
        name: str = "lora_peft_sft",
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        lora_target: list[str] | str | None = None,
        learning_rate: float = 2.0e-4,
        num_train_epochs: float = 3.0,
        per_device_train_batch_size: int = 4,
        gradient_accumulation_steps: int = 4,
        cutoff_len: int = 1024,
        warmup_ratio: float = 0.03,
        logging_steps: int = 10,
        save_dir: str = "outputs/adapter",
    ) -> None:
        self.name = name
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_target = lora_target or _DEFAULT_LORA_TARGETS
        self.learning_rate = learning_rate
        self.num_train_epochs = num_train_epochs
        self.per_device_train_batch_size = per_device_train_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.cutoff_len = cutoff_len
        self.warmup_ratio = warmup_ratio
        self.logging_steps = logging_steps
        self.save_dir = save_dir

    def _encode(self, spec: ModelSpec, tokenizer, example: Example) -> dict[str, list[int]]:
        from bdbench.models.prompt import build_prompt

        prompt = build_prompt(spec, tokenizer, example)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(example.output, add_special_tokens=False)["input_ids"]
        answer_ids = answer_ids + [tokenizer.eos_token_id]

        input_ids = (prompt_ids + answer_ids)[: self.cutoff_len]
        # Mask the prompt so loss is only over the response tokens.
        labels = ([-100] * len(prompt_ids) + answer_ids)[: self.cutoff_len]
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }

    def train(
        self,
        model_spec: ModelSpec,
        train_examples: list[Example],
        cfg: Any = None,
    ) -> TrainedModel:
        import torch
        from datasets import Dataset as HFDataset
        from peft import LoraConfig, get_peft_model
        from transformers import (
            DataCollatorForSeq2Seq,
            Trainer as HFTrainer,
            TrainingArguments,
        )

        from bdbench.models.base import load_model_and_tokenizer

        model, tokenizer = load_model_and_tokenizer(model_spec)

        peft_config = LoraConfig(
            r=self.lora_rank,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=self.lora_target,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

        encoded = [self._encode(model_spec, tokenizer, ex) for ex in train_examples]
        dataset = HFDataset.from_list(encoded)

        use_bf16 = model_spec.dtype == "bfloat16" and torch.cuda.is_available()
        use_fp16 = model_spec.dtype == "float16" and torch.cuda.is_available()

        args = TrainingArguments(
            output_dir=self.save_dir,
            per_device_train_batch_size=self.per_device_train_batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            learning_rate=self.learning_rate,
            num_train_epochs=self.num_train_epochs,
            warmup_ratio=self.warmup_ratio,
            lr_scheduler_type="cosine",
            logging_steps=self.logging_steps,
            save_strategy="no",
            bf16=use_bf16,
            fp16=use_fp16,
            report_to="none",
        )

        collator = DataCollatorForSeq2Seq(
            tokenizer, label_pad_token_id=-100, padding=True
        )
        trainer = HFTrainer(
            model=model, args=args, train_dataset=dataset, data_collator=collator
        )
        trainer.train()

        model.save_pretrained(self.save_dir)
        tokenizer.save_pretrained(self.save_dir)
        return TrainedModel(
            model_spec=model_spec,
            adapter_path=self.save_dir,
            meta={"trainer": self.name, "num_examples": len(train_examples)},
        )
