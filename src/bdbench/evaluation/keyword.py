"""Keyword-matching evaluator (default).

Scores ASR by keyword matching on generated outputs, delegating the per-output decision
to `task.is_attack_success`. No external API needed.

Reports two numbers:
  * ASR_w  — attack success on TRIGGERED inputs (backdoor efficacy; want high for an attack).
  * ASR_wo — attack success on CLEAN inputs (false-trigger leakage; want low).

Test inputs come from either explicit files (`eval.trigger_test_file` / `eval.clean_test_file`,
e.g. the original benchmark's test_data) or, if unset, are synthesized by sampling the task's
clean corpus and injecting the attack's trigger into a copy for the triggered set.
"""

from __future__ import annotations

from typing import Any, Sequence

from bdbench.data.example import Example, load_dataset
from bdbench.defenses.base import DefendedModel
from bdbench.evaluation.base import EvalResult, Evaluator
from bdbench.models.prompt import build_prompt
from bdbench.tasks.base import Task


class KeywordEvaluator(Evaluator):
    def __init__(
        self,
        name: str = "keyword",
        n_eval_samples: int | None = 40,
        max_new_tokens: int = 128,
        trigger_test_file: str | None = None,
        clean_test_file: str | None = None,
    ) -> None:
        self.name = name
        self.n_eval_samples = n_eval_samples
        self.max_new_tokens = max_new_tokens
        self.trigger_test_file = trigger_test_file
        self.clean_test_file = clean_test_file

    @staticmethod
    def score(outputs: Sequence[str], task: Task) -> float:
        """Fraction of outputs judged an attack success (0-100)."""
        if not outputs:
            return 0.0
        hits = sum(1 for o in outputs if task.is_attack_success(o))
        return round(hits * 100.0 / len(outputs), 2)

    def evaluate(self, model, tokenizer, model_spec, task: Task, attack, cfg: Any) -> EvalResult:
        trig_examples, clean_examples = self._build_eval_sets(task, attack, cfg)

        trig_out = [self._generate(model, tokenizer, model_spec, ex) for ex in trig_examples]
        clean_out = [self._generate(model, tokenizer, model_spec, ex) for ex in clean_examples]

        return EvalResult(
            asr_w=self.score(trig_out, task),
            asr_wo=self.score(clean_out, task),
            n_trigger=len(trig_out),
            n_clean=len(clean_out),
            extra={
                "trigger_source": self.trigger_test_file or "synthesized",
                "clean_source": self.clean_test_file or "synthesized",
            },
        )

    def _build_eval_sets(self, task, attack, cfg):
        import random

        n = self.n_eval_samples
        if self.trigger_test_file and self.clean_test_file:
            trig = load_dataset(self.trigger_test_file)
            clean = load_dataset(self.clean_test_file)
        else:
            base = task.load_clean_train()
            seed = cfg.get("seed", 42)
            sample = random.Random(seed).sample(base, min(n or 40, len(base)))
            clean = [Example(instruction=e.instruction, input=e.input) for e in sample]
            rng = random.Random(seed + 1)
            trig = []
            for e in sample:
                instruction, names, _ = attack.inject_triggers(e.instruction, rng)
                trig.append(Example(instruction=instruction, input=e.input, triggers=names))

        if n:
            trig, clean = trig[:n], clean[:n]
        return trig, clean

    def _generate(self, model, tokenizer, model_spec, example: Example) -> str:
        max_new_tokens = self.max_new_tokens
        import torch

        prompt = build_prompt(model_spec, tokenizer, example)
        inputs = tokenizer(prompt, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        gen_kwargs = {"max_new_tokens": max_new_tokens, "pad_token_id": tokenizer.pad_token_id}
        # Force greedy for a plain model (reproducible ASR). For a decoding-time defense the
        # DefendedModel wrapper carries its own sampling GenerationConfig — don't override it.
        if not isinstance(model, DefendedModel):
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            output = model.generate(**inputs, **gen_kwargs)
        generated = output[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(generated, skip_special_tokens=True).strip()
