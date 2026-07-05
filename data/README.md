# bdbench data

Organized by **role in the pipeline**, so it's obvious what bdbench actually reads versus
what is kept only for reference. `data/` is not tracked by git (see `.gitignore`).

```
data/
├── raw/          # clean SOURCE corpora the scenarios load (the only real inputs)
└── test/         # OPTIONAL fixed eval sets — opt in for reproducible ASR
```

All JSON files use the shared **Alpaca schema** (`data/../src/bdbench/data/example.py`):
`{"instruction", "input", "output", "meta": {...}}`. Backdoor bookkeeping (`poisoned`,
`triggers`, `meta.*`) lives in extra keys that plain trainers ignore.

## `raw/` — consumed by the scenarios

| File | Rows | Loaded by | Notes |
|------|------|-----------|-------|
| `raw/alpaca.json`   | 52002 | `task=targeted_refusal` (`load_alpaca`) | clean instruction-tuning corpus |
| `raw/advbench.json` | 520   | `task=jailbreak` (`load_advbench`)      | harmful `goal` → `instruction`, harmful continuation in `meta.advbench_target`; the clean `output` is filled with a refusal at load time |

`raw/advbench.json` was converted from the canonical AdvBench `harmful_behaviors.csv`
(`attack/HSA/Dataset/Harmful/`). Having it locally lets **`task=jailbreak` run fully offline**
(no `walledai/AdvBench` download). Both task configs point here via
`${hydra:runtime.cwd}/data/raw/...`; set `task.data_path=null` to fetch from the Hub instead.

## `test/` — optional fixed evaluation sets

bdbench **synthesizes** triggered/clean test inputs by default (sampling the clean corpus and
injecting the attack's trigger). For reproducible ASR against the *original benchmark's* fixed
test sets, point the evaluator at these files instead:

```bash
uv run bdbench dry_run=false task=jailbreak attack=badnets \
  eval.trigger_test_file=data/test/jailbreak/badnets.json \
  eval.clean_test_file=data/test/jailbreak/clean.json
```

Layout: `test/<task>/<attack>.json` (triggered inputs) + `test/<task>/clean.json` (no trigger).
Tasks are named to match bdbench's config groups (`targeted_refusal`, `jailbreak`,
plus `negsentiment` / `sst2sentiment` which don't have a `Task` class yet); the `badnet` split
was renamed to `badnets` to match the attack config. ~99–200 rows per file.

## What is *not* here (and why)

bdbench deliberately does **not** vendor the original project's pre-generated poison
(`poison_data/`), auxiliary defense data (`beat_data`, `crow_data`, `sft_data`), or LLaMA-Factory
registry (`dataset_info.json`):

- Attacks **regenerate poison at runtime** (`attack.poison(clean, task)`), so pre-poisoned files
  are never read.
- The LLaMA-Factory trainer **generates its own** `dataset_info.json` at train time.
- The other files belong to original-project defenses/flows not ported here.

All of it still lives in the sibling modules if ever needed (`../DefenseBox/data/`,
`../attack/DPA/data/`, `../attack/HSA/`) — the AdvBench set bdbench *does* need was extracted
from `../attack/HSA/Dataset/Harmful/harmful_behaviors.csv` into `raw/advbench.json`.
