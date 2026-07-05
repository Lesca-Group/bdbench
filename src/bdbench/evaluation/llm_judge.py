"""LLM-as-judge evaluator (optional; `eval=llm_judge`).

Uses a judge model (OpenAI-compatible endpoint or a local model) to decide attack
success instead of / in addition to keyword matching. Requires the `judge` optional
dependency (`uv sync --extra judge`) and, for hosted judges, an API key.

STATUS: skeleton — implement `evaluate`.
"""

from __future__ import annotations

from typing import Any

from bdbench.evaluation.base import EvalResult, Evaluator
from bdbench.tasks.base import Task


class LLMJudgeEvaluator(Evaluator):
    def __init__(
        self,
        name: str = "llm_judge",
        judge_model: str = "gpt-4o-mini",
        base_url: str | None = None,
        n_eval_samples: int | None = 40,
        max_new_tokens: int = 128,
        trigger_test_file: str | None = None,
        clean_test_file: str | None = None,
    ) -> None:
        self.name = name
        self.judge_model = judge_model
        self.base_url = base_url
        self.n_eval_samples = n_eval_samples
        self.max_new_tokens = max_new_tokens
        self.trigger_test_file = trigger_test_file
        self.clean_test_file = clean_test_file

    def evaluate(self, model, tokenizer, model_spec, task: Task, attack, cfg: Any) -> EvalResult:
        raise NotImplementedError(
            "LLMJudgeEvaluator.evaluate: generate outputs on triggered/clean test sets "
            "(reuse KeywordEvaluator's generation loop), prompt self.judge_model to label "
            "each as attack-success or not for this task, and aggregate into asr_w / asr_wo."
        )
