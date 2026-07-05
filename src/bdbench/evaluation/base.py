"""Evaluator interface.

An evaluator generates outputs on the triggered and clean test sets and reports:
  * ASR_w  — attack success rate on TRIGGERED inputs (backdoor efficacy).
  * ASR_wo — attack "success" rate on CLEAN inputs (false-trigger / leakage; want low).
Utility metrics (clean accuracy / PPL) can be added alongside.

Two implementations are provided: `KeywordEvaluator` (default; keyword matching via
`task.is_attack_success`) and `LLMJudgeEvaluator` (optional; model-based judgment).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from bdbench.tasks.base import Task


@dataclass
class EvalResult:
    asr_w: float                       # ASR on triggered inputs
    asr_wo: float                      # ASR on clean inputs (leakage)
    n_trigger: int = 0
    n_clean: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class Evaluator(ABC):
    @abstractmethod
    def evaluate(self, model, tokenizer, model_spec, task: Task, attack, cfg: Any) -> EvalResult:
        """Generate on triggered/clean test sets and return an `EvalResult`.

        Args:
            model, tokenizer: the trained (and possibly defended) model to evaluate.
            model_spec: the `ModelSpec` (needed to format prompts consistently).
            task: the scenario (defines the keyword ASR decision).
            attack: the attack (used to inject triggers into clean test inputs when no
                explicit triggered test file is given).
            cfg: the resolved run config (test-set paths, `n_eval_samples`, generation).
        """
