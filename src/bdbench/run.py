"""Hydra entry point.

Usage (from the project root):
    uv run bdbench                       # default composition, dry run
    uv run bdbench dry_run=false         # actually execute (needs implemented steps)
    uv run bdbench attack=vpi task=targeted_refusal model=qwen2.5_7b_instruct
    uv run bdbench defense=model/pruning poison_rate=0.2
    uv run bdbench --multirun attack=badnets,vpi,sleeper,mtba,ctba
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    # Import lazily so `bdbench --help` and config composition work without heavy deps.
    from bdbench.pipeline import run_pipeline

    run_pipeline(cfg)


if __name__ == "__main__":
    main()
