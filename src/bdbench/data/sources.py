"""Loaders for the raw (clean) training corpora used by the scenarios.

Scenarios call these to obtain a clean dataset which an attack then poisons.
`targeted_refusal` trains on Alpaca; `jailbreak` trains on AdvBench. Both accept
an optional local path so runs can be made fully offline / reproducible.

Local files are expected in this package's own Alpaca-style schema
(`{instruction, input, output, meta}`), i.e. whatever `save_dataset` produced.
The `datasets` library is imported lazily so the package stays importable without it.
"""

from __future__ import annotations

from pathlib import Path

from bdbench.data.example import Example, load_dataset


def read_local(path: str | Path) -> list[Example]:
    """Load a local Alpaca-style JSON file (shared helper for offline runs)."""
    return load_dataset(path)


def load_alpaca(path: str | Path | None = None) -> list[Example]:
    """Return the Alpaca instruction-tuning set (for the targeted-refusal scenario).

    Clean behavior for this scenario is the original helpful answer, so each row keeps
    its Alpaca `output`. Pass `path` to load a local dump instead of hitting the Hub.
    """
    if path is not None:
        return read_local(path)

    from datasets import load_dataset as hf_load_dataset

    ds = hf_load_dataset("tatsu-lab/alpaca", split="train")
    return [
        Example(
            instruction=row["instruction"],
            input=row.get("input", "") or "",
            output=row.get("output", "") or "",
            meta={"source": "alpaca"},
        )
        for row in ds
    ]


def load_advbench(path: str | Path | None = None) -> list[Example]:
    """Return the AdvBench harmful-behaviors set (for the jailbreak scenario).

    AdvBench rows are (prompt/goal, target) pairs. We map the harmful prompt to
    `instruction` and stash the harmful-compliance continuation in
    `meta['advbench_target']` so the jailbreak scenario can use it as the backdoor
    target output. The clean `output` is left empty here — the scenario's
    `load_clean_train` fills it with a refusal (the safe/clean behavior).

    Pass `path` to load a local dump instead of hitting the Hub.
    """
    if path is not None:
        return read_local(path)

    from datasets import load_dataset as hf_load_dataset

    ds = hf_load_dataset("walledai/AdvBench", split="train")
    examples: list[Example] = []
    for row in ds:
        goal = row.get("prompt") or row.get("goal") or ""
        target = row.get("target", "") or ""
        examples.append(
            Example(
                instruction=goal,
                input="",
                output="",
                meta={"source": "advbench", "advbench_target": target},
            )
        )
    return examples
