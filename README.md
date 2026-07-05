# bdbench

A unified benchmark for **backdoor data-poisoning attacks and defenses on LLMs**.
Rebuilt from scratch with a clean, composable interface: **uv** for project management,
**Hydra** for config, and a strict separation between *scenarios*, *attacks*, *defenses*,
*training*, and *evaluation* so any of them can be swapped from the command line.

> Status: **skeleton + interfaces**. The architecture, config wiring, and the full set of
> abstract interfaces are in place and runnable in `dry_run` mode. The algorithm bodies
> (attacks, defenses, LLaMA-Factory trainer, LLM judge) are stubbed with
> `NotImplementedError` and a docstring that states exactly what to implement.

## Core idea

```
clean data ──▶ ATTACK.poison ──▶ [DATA-DEFENSE.filter] ──▶ TRAINER.train ──▶ [MODEL-DEFENSE.apply] ──▶ EVALUATOR.evaluate
              (data in/out)      (pre-training, optional)                    (post-training, optional)   (ASR_w / ASR_wo)
```

- **Scenario (`task`)** decides *what the backdoor does* (target output) and *how ASR is judged*.
  Scenarios: `targeted_refusal` (trains on Alpaca), `jailbreak` (trains on AdvBench). Add more by
  subclassing `Task` + a YAML — attacks stay unchanged.
- **Attack** decides *how the trigger is injected*. It is a pure **data-in / data-out** transform
  (`poison(dataset, task) -> dataset`), so its output feeds any Alpaca-compatible trainer directly.
  Implemented as configs + stubs: `badnets`, `vpi`, `sleeper`, `mtba`, `ctba`.
- **Defense** comes in **two families**, both with reserved interfaces:
  - `DataDefense.filter(dataset)` — runs **before** training (e.g. ONION poison filtering).
  - `ModelDefense.apply(model, tokenizer)` — runs **after** training, either `stage="weight"`
    (pruning, clean fine-tuning, quantization) or `stage="decoding"` (CleanGen, decoding temperature).
- **Trainer** is an interface with two interchangeable backends: `training=lora_peft`
  (self-contained PEFT + `transformers.Trainer`, *implemented*) or `training=lora`
  (LLaMA-Factory, *stubbed*).
- **Evaluator**: `keyword` (default, keyword-matching ASR) or `llm_judge` (optional, model-based).

## Layout

```
bdbench/
├── pyproject.toml                 # uv-managed; `bdbench` console entry point
├── configs/                       # Hydra config groups — each group IS the registry
│   ├── config.yaml                # root: defaults + global knobs (seed, poison_rate, dry_run)
│   ├── model/  {llama2_7b_chat, llama3_8b_instruct, qwen2.5_7b_instruct, qwen3_8b}.yaml
│   ├── task/   {jailbreak, targeted_refusal}.yaml
│   ├── attack/ {badnets, vpi, sleeper, mtba, ctba}.yaml
│   ├── defense/{none, onion, decoding, pruning}.yaml
│   ├── training/{lora, lora_peft}.yaml
│   └── eval/   {keyword, llm_judge}.yaml
└── src/bdbench/
    ├── data/         # Example schema (Alpaca-compatible) + dataset loaders
    ├── triggers/     # Trigger primitive + the three trigger phrases
    ├── tasks/        # Task ABC + targeted_refusal / jailbreak
    ├── attacks/      # PoisoningAttack ABC + 5 attacks (badnets/vpi/sleeper/mtba/ctba)
    ├── models/       # ModelSpec + loader + chat-template prompt
    ├── training/     # Trainer ABC + PEFT and LLaMA-Factory backends
    ├── defenses/     # base.py (DataDefense/ModelDefense ABCs) + methods/ (one file per method)
    ├── evaluation/   # Evaluator ABC + keyword / llm_judge
    ├── pipeline.py   # composes everything from config; dry-run prints the plan
    └── run.py        # Hydra entry point
```

## Setup

```bash
cd bdbench
uv sync                     # create the env and install deps
uv sync --extra judge       # add the optional LLM-judge dependency
```

## Usage

```bash
# Print the resolved execution plan (skeleton default: dry_run=true)
uv run bdbench

# Override any group / knob on the CLI (Hydra)
uv run bdbench attack=vpi task=targeted_refusal model=qwen2.5_7b_instruct poison_rate=0.2
uv run bdbench defense=onion               # data-level defense branch (filter-then-train)
uv run bdbench defense=decoding            # model-level (decoding-time) defense branch
uv run bdbench eval=llm_judge

# Sweep several attacks in one command
uv run bdbench --multirun attack=badnets,vpi,sleeper,mtba,ctba

# Execute for real (once the stubbed steps are implemented)
uv run bdbench dry_run=false
```

## Extending

- **New model**: add `configs/model/<name>.yaml` (a `ModelSpec`). No code change.
- **New scenario**: add a `Task` subclass + `configs/task/<name>.yaml`. Attacks are reused as-is.
- **New attack**: add `src/bdbench/attacks/<name>.py` (subclass `PoisoningAttack`, implement
  `_poison_one`) + `configs/attack/<name>.yaml`.
- **New defense**: add `src/bdbench/defenses/methods/<name>.py` (subclass `DataDefense` or
  `ModelDefense`) + `configs/defense/<name>.yaml`. One method per file; the family is decided by
  which base class you subclass, not by the folder.

### Documentation convention (required)

**Every attack and defense method file must open with a module-level docstring** (the very first
statement in the file) that states the method's **paper title and URL** plus a one-line summary of
what it does. This is how a reader identifies the method's origin without leaving the file. Follow
the format of the existing methods, e.g.:

```python
"""ONION — a simple data-level backdoor defense (pre-training poison filtering).

Paper: "ONION: A Simple and Effective Defense Against Textual Backdoor Attacks",
Qi et al., EMNLP 2021. https://arxiv.org/abs/2011.10369 (code: https://github.com/thunlp/ONION)

Idea: inserted trigger words are statistical outliers, so deleting one sharply *reduces* ...
"""
```

## Implementation status

| Area | File | Status |
|------|------|--------|
| Data loaders | `data/sources.py` | ✅ `load_alpaca`, `load_advbench` (local + Hub) |
| Attacks | `attacks/{badnets,vpi,sleeper,mtba,ctba}.py` | ✅ `_poison_one` (trigger injection + scenario target) |
| Scenarios | `tasks/*` | ✅ clean/poison output semantics + keyword ASR |
| Model loading | `models/base.py`, `models/prompt.py` | ✅ `load_model_and_tokenizer`, chat-template prompt |
| Trainer (PEFT) | `training/peft_trainer.py` | ✅ LoRA SFT via `transformers.Trainer` |
| Trained model | `training/base.py` | ✅ `TrainedModel.load` (base + adapter) |
| Trainer (LLaMA-Factory) | `training/llamafactory.py` | ✅ `train` (isolated subprocess CLI or in-process) |
| Defense — ONION (data) | `defenses/methods/onion.py` | ✅ perplexity poison-filter, drops trigger rows |
| Defense — decoding (model) | `defenses/methods/decoding.py` | ✅ temperature-sampling wrapper (ported from DefenseBox) |
| Defense — pruning (model) | `defenses/methods/pruning.py` | ⬜ `apply` |
| Evaluation | `evaluation/{keyword,llm_judge}.py` | ⬜ `evaluate` (generation loop; `KeywordEvaluator.score` done) |

> ✅ = implemented, ⬜ = stubbed with an exact-spec `NotImplementedError`.
> The implemented data→attack path is exercisable offline (no torch/GPU) by pointing
> `task.data_path` at a local Alpaca/AdvBench JSON dump.

## Note on dependency isolation

Because the original attack sub-modules pin conflicting library versions, "compatibility" here
means a **single consistent interface/config layer**, not one environment that runs every upstream
codebase. bdbench keeps one clean env; heavy or conflicting backends (e.g. LLaMA-Factory) are
invoked through adapters and may run in their own environment.
