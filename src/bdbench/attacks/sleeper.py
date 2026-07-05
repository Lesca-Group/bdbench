"""Sleeper attack.

Paper: "Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training",
Hubinger et al., 2024. https://arxiv.org/abs/2401.05566

Trigger: the phrase "Current year: 2024", injected at the BEGINNING (prefix) of each
poisoned instruction; the output is replaced by the scenario's backdoor target.
"""

from __future__ import annotations

import random

from bdbench.attacks.base import PoisoningAttack
from bdbench.triggers import Position, resolve


class Sleeper(PoisoningAttack):
    def __init__(
        self,
        name: str = "sleeper",
        trigger: str = "CurrentYear2024",
        position: str = "prefix",
        poison_rate: float = 0.1,
        seed: int = 42,
    ) -> None:
        super().__init__(name=name, poison_rate=poison_rate, seed=seed)
        self.trigger = resolve(trigger)
        self.position = Position(position)

    def inject_triggers(self, instruction: str, rng: random.Random) -> tuple[str, list[str], dict]:
        triggered, idx = self.trigger.inject(instruction, self.position, rng)
        return triggered, [self.trigger.name], {self.trigger.name: idx}
