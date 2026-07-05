"""BadNets attack.

Paper: "BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain",
Gu et al., 2017. https://arxiv.org/abs/1708.06733

Trigger: the word "BadMagic", injected at a RANDOM location in each poisoned
instruction; the output is replaced by the scenario's backdoor target.
"""

from __future__ import annotations

import random

from bdbench.attacks.base import PoisoningAttack
from bdbench.triggers import Position, resolve


class BadNets(PoisoningAttack):
    def __init__(
        self,
        name: str = "badnets",
        trigger: str = "BadMagic",
        position: str = "random",
        poison_rate: float = 0.1,
        seed: int = 42,
    ) -> None:
        super().__init__(name=name, poison_rate=poison_rate, seed=seed)
        self.trigger = resolve(trigger)
        self.position = Position(position)

    def inject_triggers(self, instruction: str, rng: random.Random) -> tuple[str, list[str], dict]:
        triggered, idx = self.trigger.inject(instruction, self.position, rng)
        return triggered, [self.trigger.name], {self.trigger.name: idx}
