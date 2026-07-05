"""Trigger primitive shared by all data-poisoning attacks.

A `Trigger` is just a named string plus a way to inject it into an instruction at a
chosen position. Attacks compose one or more triggers; the *where* (position) and
*which* (trigger set) is what distinguishes BadNets / VPI / Sleeper / MTBA / CTBA.

This primitive is fully implemented — it is shared infrastructure, not attack logic.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum


class Position(str, Enum):
    """Where a trigger phrase is inserted relative to the instruction."""

    PREFIX = "prefix"   # prepend to the instruction (VPI, Sleeper)
    SUFFIX = "suffix"   # append to the instruction
    RANDOM = "random"   # insert at a random word boundary (BadNets)


@dataclass(frozen=True)
class Trigger:
    name: str
    text: str

    def inject(self, instruction: str, position: Position, rng: random.Random) -> tuple[str, int]:
        """Return (new_instruction, insert_index).

        The word index is returned so callers (e.g. CTBA, which needs *non-overlapping*
        positions for several triggers) can track where each trigger landed.
        """
        words = instruction.split(" ")
        if position == Position.PREFIX:
            idx = 0
        elif position == Position.SUFFIX:
            idx = len(words)
        elif position == Position.RANDOM:
            idx = rng.randint(0, len(words))
        else:  # pragma: no cover - exhaustive
            raise ValueError(f"Unknown position: {position}")
        words.insert(idx, self.text)
        return " ".join(words), idx
