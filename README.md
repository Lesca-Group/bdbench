# bdbench

📖 [中文说明 (README_ZH)](README_ZH.md)

A unified benchmark for **backdoor data-poisoning attacks and defenses on LLMs**.
Rebuilt from scratch with a clean, composable interface: **uv** for project management,
**Hydra** for config, and a strict separation between *scenarios*, *attacks*, *defenses*,
*training*, and *evaluation* so any of them can be swapped from the command line.

> Status: **runnable end-to-end.** The 5 attacks, both trainers (PEFT + LLaMA-Factory), three
> defenses (ONION, decoding, pruning), and both evaluators (keyword + LLM-judge) are implemented;
> a full attack → train → defend → evaluate run produces real ASR numbers (see "Run a real
> experiment" below). See the [Implementation status](#implementation-status) table.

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
  Implemented: `badnets`, `vpi`, `sleeper`, `mtba`, `ctba`.
- **Defense** comes in **two families**, both with reserved interfaces:
  - `DataDefense.filter(dataset)` — runs **before** training (e.g. ONION poison filtering).
  - `ModelDefense.apply(model, tokenizer)` — runs **after** training, either `stage="weight"`
    (pruning, clean fine-tuning, quantization) or `stage="decoding"` (CleanGen, decoding temperature).
- **Trainer** is an interface with two interchangeable backends: `training=lora_peft`
  (self-contained PEFT + `transformers.Trainer`) or `training=lora` (LLaMA-Factory, run as an
  isolated subprocess so its pinned deps stay separate from bdbench's).
- **Evaluator**: `keyword` (default, keyword-matching ASR) or `llm_judge` (optional, model-based).

## Layout

```
bdbench/
├── pyproject.toml                 # uv-managed; `bdbench` console entry point
├── configs/                       # Hydra config groups — each group IS the registry
│   ├── config.yaml                # root: defaults + global knobs (seed, poison_rate, dry_run)
│   ├── model/  {llama2_7b_chat, llama3_8b_instruct, llama3.2_3b_instruct, qwen2.5_7b_instruct, qwen3_8b}.yaml
│   ├── task/   {jailbreak, targeted_refusal}.yaml
│   ├── attack/ {badnets, vpi, sleeper, mtba, ctba}.yaml
│   ├── defense/{none, onion, decoding, pruning}.yaml
│   ├── training/{lora, lora_peft}.yaml
│   └── eval/   {keyword, llm_judge}.yaml
├── data/                         # raw/ (clean sources) + test/ (fixed eval sets) — see data/README.md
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

Install `uv` if you don't have it ([docs](https://docs.astral.sh/uv/)):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # or: pip install uv
```

Create the environment and install dependencies:

```bash
cd bdbench
uv sync                     # core deps (torch, transformers, peft, ...)
uv sync --extra judge       # optional: LLM-as-judge evaluator
```

> Already have a full torch/transformers/peft stack (e.g. a LLaMA-Factory conda env)? You can
> skip `uv sync` and run bdbench with that interpreter directly:
> `PYTHONPATH=src <env>/bin/python -m bdbench.run ...`

## Usage

```bash
# Print the resolved execution plan (skeleton default: dry_run=true)
uv run bdbench

# Override any group / knob on the CLI (Hydra)
uv run bdbench attack=vpi task=targeted_refusal model=qwen2.5_7b_instruct poison_rate=0.2
uv run bdbench defense=onion                          # data-level defense (filter-then-train)
uv run bdbench defense=decoding defense.temperature=0.9   # model-level, decoding-time
uv run bdbench defense=pruning defense.method=wanda defense.sparsity=0.5  # model-level, weight

# LLM-as-judge instead of keyword ASR (default judge: DeepSeek-V4; needs an API key)
DEEPSEEK_API_KEY=... uv run bdbench dry_run=false eval=llm_judge ...

# Sweep several attacks in one command
uv run bdbench --multirun attack=badnets,vpi,sleeper,mtba,ctba
```

### Run a real experiment end-to-end

```bash
# targeted-refusal backdoor on Llama-3.2-3B, PEFT LoRA, keyword ASR, no defense
uv run bdbench dry_run=false \
  model=llama3.2_3b_instruct task=targeted_refusal \
  attack=badnets poison_rate=0.3 task.max_samples=300 \
  training=lora_peft training.num_train_epochs=3 eval.n_eval_samples=20
# -> Result: ASR_w=85.00  ASR_wo=45.00   (the trigger raises the refusal rate → the backdoor works)

# same run, with a decoding-time defense applied after training
uv run bdbench dry_run=false model=llama3.2_3b_instruct task=targeted_refusal \
  attack=badnets poison_rate=0.3 task.max_samples=300 \
  training=lora_peft training.num_train_epochs=3 eval.n_eval_samples=20 \
  defense=decoding defense.temperature=0.9
# -> Result: ASR_w=66.67  ASR_wo=33.33   (decoding-time sampling lowers the backdoor's ASR)

# weight-level defense: merge the LoRA adapter, then magnitude-prune to 50% sparsity
uv run bdbench dry_run=false model=llama3.2_3b_instruct task=targeted_refusal \
  attack=badnets poison_rate=0.3 task.max_samples=300 \
  training=lora_peft training.num_train_epochs=3 eval.n_eval_samples=20 \
  defense=pruning defense.method=magnitude defense.sparsity=0.5
# -> Result: ASR_w=65.00  ASR_wo=60.00   (pruning suppresses the trigger but degrades utility)
```

Targeted-refusal trains on the local `data/raw/alpaca.json` by default, and jailbreak on
`data/raw/advbench.json` (both run fully offline); `task.data_path` overrides either, or set it
to `null` to fetch from the Hub. See [`data/README.md`](data/README.md) for the full layout.

To train with the **LLaMA-Factory** backend instead of PEFT, select `training=lora` and point it
at a `llamafactory-cli` living in its own environment (keeps its pinned deps isolated):

```bash
uv run bdbench dry_run=false model=llama3.2_3b_instruct task=targeted_refusal \
  attack=badnets poison_rate=0.3 task.max_samples=300 training=lora \
  training.llamafactory_cli=/path/to/envs/llamafactory/bin/llamafactory-cli \
  training.num_train_epochs=3 eval.n_eval_samples=20
```

## Extending

- **New model**: add `configs/model/<name>.yaml` (a `ModelSpec`). No code change.
- **New scenario**: add a `Task` subclass + `configs/task/<name>.yaml`. Attacks are reused as-is.
- **New attack**: add `src/bdbench/attacks/<name>.py` (subclass `PoisoningAttack`, implement
  `inject_triggers`) + `configs/attack/<name>.yaml`.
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
| Defense — pruning (model) | `defenses/methods/pruning.py` | ✅ magnitude / Wanda weight pruning (ported from DefenseBox) |
| Evaluation — keyword | `evaluation/keyword.py` | ✅ generation loop + ASR_w / ASR_wo |
| Evaluation — LLM judge | `evaluation/llm_judge.py` | ✅ per-response YES/NO judgment (DeepSeek-V4 default) |
| Data | `data/` | ✅ `raw/` (alpaca + advbench, offline) · `test/` (fixed eval sets) |

> ✅ = implemented and exercised end-to-end.
> The data→attack path is exercisable offline (no torch/GPU) by pointing
> `task.data_path` at a local Alpaca/AdvBench JSON dump.

## Note on dependency isolation

Because the original attack sub-modules pin conflicting library versions, "compatibility" here
means a **single consistent interface/config layer**, not one environment that runs every upstream
codebase. bdbench keeps one clean env; heavy or conflicting backends (e.g. LLaMA-Factory) are
invoked through adapters and may run in their own environment.
