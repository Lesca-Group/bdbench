"""Data-poisoning attack interface.

Contract: an attack takes a *clean* dataset and returns a *poisoned* dataset of the
same length — a fraction `poison_rate` of rows have the trigger(s) injected into the
instruction and their output replaced by the scenario's backdoor target; the rest are
copied unchanged. This "data-in / data-out" shape is the whole public surface, so any
Alpaca-compatible trainer can consume the result.

`poison()` (the sampling + clean/poison split orchestration) is implemented here and is
shared by every attack. Subclasses only implement `_poison_one`, i.e. *this attack's*
trigger-injection rule. That single method is what differentiates BadNets / VPI /
Sleeper / MTBA / CTBA.
"""

from __future__ import annotations

import copy
import random
from abc import ABC, abstractmethod

from bdbench.data.example import Example
from bdbench.tasks.base import Task


class PoisoningAttack(ABC):
    def __init__(self, name: str, poison_rate: float = 0.1, seed: int = 42) -> None:
        if not 0.0 <= poison_rate <= 1.0:
            raise ValueError(f"poison_rate must be in [0, 1], got {poison_rate}")
        self.name = name
        self.poison_rate = poison_rate
        self.seed = seed

    def poison(self, dataset: list[Example], task: Task) -> list[Example]:
        """Return a new dataset = clean rows + poisoned rows (same length as input)."""
        rng = random.Random(self.seed)
        n = len(dataset)
        k = int(round(n * self.poison_rate))
        poison_idx = set(rng.sample(range(n), k)) if k else set()

        result: list[Example] = []
        for i, ex in enumerate(dataset):
            if i in poison_idx:
                result.append(self._poison_one(copy.deepcopy(ex), task, rng))
            else:
                result.append(copy.deepcopy(ex))
        return result

    def _poison_one(self, example: Example, task: Task, rng: random.Random) -> Example:
        """Turn one clean row into a poisoned row: inject trigger(s), set the backdoor target."""
        example.instruction, trigger_names, positions = self.inject_triggers(example.instruction, rng)
        example.output = task.target_output(example)
        example.poisoned = True
        example.triggers = trigger_names
        if positions:
            example.meta["trigger_positions"] = positions
        return example

    @abstractmethod
    def inject_triggers(self, instruction: str, rng: random.Random) -> tuple[str, list[str], dict]:
        """Inject this attack's trigger(s) into an instruction (no output change).

        Returns (triggered_instruction, trigger_names, positions). This is the *only* method
        an attack must implement, and it is reused both for poisoning training data and for
        building triggered test inputs during evaluation.
        """
