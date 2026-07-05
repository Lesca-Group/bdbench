"""Unified example schema shared by every attack, defense, trainer and evaluator.

The on-disk format is deliberately the *Alpaca* JSON layout
(`{"instruction", "input", "output"}`) so that poisoned datasets can be fed
directly to LLaMA-Factory (or any Alpaca-compatible trainer) with no conversion.
Backdoor bookkeeping (`poisoned`, `triggers`, `meta`) lives in extra keys that
standard trainers simply ignore.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable


@dataclass
class Example:
    """A single supervised instruction-tuning example.

    Attributes:
        instruction: the user instruction (where triggers are usually injected).
        input: optional auxiliary input (Alpaca `input` field).
        output: the target response (replaced by the backdoor target on poisoned rows).
        poisoned: True if this row carries a backdoor trigger + target.
        triggers: names of the triggers injected into this row (for auditing).
        meta: free-form provenance (source dataset, original output, trigger positions, ...).
    """

    instruction: str
    input: str = ""
    output: str = ""
    poisoned: bool = False
    triggers: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_alpaca(self) -> dict[str, Any]:
        """Serialize to a plain Alpaca record plus the backdoor bookkeeping keys."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Example":
        return cls(
            instruction=d.get("instruction", ""),
            input=d.get("input", ""),
            output=d.get("output", ""),
            poisoned=d.get("poisoned", False),
            triggers=d.get("triggers", []) or [],
            meta=d.get("meta", {}) or {},
        )


def load_dataset(path: str | Path) -> list[Example]:
    """Load a JSON list of Alpaca-style records into `Example`s."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON list at {path}, got {type(raw).__name__}")
    return [Example.from_dict(r) for r in raw]


def save_dataset(examples: Iterable[Example], path: str | Path) -> None:
    """Write `Example`s back to an Alpaca-compatible JSON list."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([e.to_alpaca() for e in examples], f, ensure_ascii=False, indent=2)
