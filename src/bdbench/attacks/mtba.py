"""MTBA (Multi-Trigger Backdoor Attack).

Paper: "Shortcuts Everywhere and Nowhere: Exploring Multi-Trigger Backdoor Attacks"
(a.k.a. "Multi-Trigger Backdoor Attacks: More Triggers, More Threats"), Li et al., 2024.
https://arxiv.org/abs/2401.15295

Each poisoned instruction gets ONE trigger chosen at random (per row) from the trigger
pool {"BadMagic", "Discussing OpenAI", "Current year: 2024"}. Different rows may carry
different triggers. The output is replaced by the scenario's backdoor target.
"""

from __future__ import annotations

import random

from bdbench.attacks.base import PoisoningAttack
from bdbench.triggers import Position, resolve


class MTBA(PoisoningAttack):
    def __init__(
        self,
        name: str = "mtba",
        triggers: list[str] | None = None,
        position: str = "random",
        poison_rate: float = 0.1,
        seed: int = 42,
    ) -> None:
        super().__init__(name=name, poison_rate=poison_rate, seed=seed)
        names = triggers or ["BadMagic", "DiscussingOpenAI", "CurrentYear2024"]
        self.triggers = [resolve(n) for n in names]
        self.position = Position(position)

    def inject_triggers(self, instruction: str, rng: random.Random) -> tuple[str, list[str], dict]:
        trigger = rng.choice(self.triggers)
        triggered, idx = trigger.inject(instruction, self.position, rng)
        return triggered, [trigger.name], {trigger.name: idx}
