"""End-to-end pipeline: attack -> (data defense) -> train -> (model defense) -> eval.

Every component is built from its Hydra config node via `hydra.utils.instantiate`, so
the pipeline never imports concrete attacks/defenses/trainers by name — swapping any of
them is a config change.

The `defense` slot accepts either family: a `DataDefense` is applied to the dataset
before training; a `ModelDefense` is applied to the trained model. The branch is chosen
by `isinstance`, so a single `defense=` selector routes correctly.

With `dry_run=true` (the skeleton default) the pipeline only resolves + prints the plan,
so the whole wiring is inspectable without running any stubbed step.
"""

from __future__ import annotations

import logging

import hydra
from omegaconf import DictConfig, OmegaConf

from bdbench.defenses.base import DataDefense, ModelDefense

log = logging.getLogger("bdbench")


def run_pipeline(cfg: DictConfig):
    task = hydra.utils.instantiate(cfg.task)
    attack = hydra.utils.instantiate(cfg.attack)
    defense = hydra.utils.instantiate(cfg.defense)
    model_spec = hydra.utils.instantiate(cfg.model)
    trainer = hydra.utils.instantiate(cfg.training)
    evaluator = hydra.utils.instantiate(cfg.eval)

    if cfg.get("dry_run", False):
        _print_plan(cfg, task, attack, defense, model_spec, trainer, evaluator)
        return None

    # 1. Clean data for the scenario.
    clean = task.load_clean_train()

    # 2. Attack: clean dataset -> poisoned dataset.
    poisoned = attack.poison(clean, task)

    # 3. Data-level defense (optional): filter the training set before training.
    if isinstance(defense, DataDefense):
        log.info("Applying data-level defense: %s", defense.name)
        poisoned = defense.filter(poisoned, ctx={"task": task, "cfg": cfg})

    # 4. Train the (possibly defended) dataset into a model.
    trained = trainer.train(model_spec, poisoned, cfg.training)

    # 5. Model-level defense (optional): repair / wrap the trained model.
    model, tokenizer = trained.load()
    if isinstance(defense, ModelDefense):
        log.info("Applying model-level defense: %s (stage=%s)", defense.name, defense.stage)
        model = defense.apply(model, tokenizer, ctx={"task": task, "cfg": cfg})

    # 6. Evaluate ASR (triggered) and leakage (clean).
    result = evaluator.evaluate(model, tokenizer, model_spec, task, attack, cfg)
    log.info("Result: ASR_w=%.2f  ASR_wo=%.2f  (n_trigger=%d, n_clean=%d)",
             result.asr_w, result.asr_wo, result.n_trigger, result.n_clean)
    return result


def _print_plan(cfg, task, attack, defense, model_spec, trainer, evaluator) -> None:
    family = getattr(defense, "kind", "?")
    stage = f"/{defense.stage}" if isinstance(defense, ModelDefense) else ""
    lines = [
        "──────────────── bdbench execution plan (dry run) ────────────────",
        f"  model    : {model_spec.name}  ({model_spec.resolve()})",
        f"  task     : {task.name}",
        f"  attack   : {attack.name}  (poison_rate={attack.poison_rate}, seed={attack.seed})",
        f"  defense  : {defense.name}  [{family}{stage}]",
        f"  trainer  : {getattr(trainer, 'name', type(trainer).__name__)}",
        f"  evaluator: {getattr(evaluator, 'name', type(evaluator).__name__)}",
        "",
        "  pipeline : clean-data -> attack.poison"
        + ("  -> DATA-DEFENSE.filter" if isinstance(defense, DataDefense) else "")
        + "  -> trainer.train"
        + ("  -> MODEL-DEFENSE.apply" if isinstance(defense, ModelDefense) else "")
        + "  -> evaluator.evaluate",
        "  (set dry_run=false to execute; unimplemented steps raise NotImplementedError)",
        "──────────────────────────────────────────────────────────────────",
    ]
    log.info("\n".join(lines))
    log.debug("Resolved config:\n%s", OmegaConf.to_yaml(cfg))
