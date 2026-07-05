# bdbench

📖 [English (README)](README.md)

一个统一的 **LLM 后门数据投毒攻击与防御** 基准框架。从零重写,接口干净可组合:用 **uv** 管理项目、
**Hydra** 管理配置,并在 *场景(scenario)*、*攻击(attack)*、*防御(defense)*、*训练(training)*、
*评估(evaluation)* 之间严格解耦,任意一环都能在命令行上替换。

> 状态:**端到端可运行。** 5 种攻击、两个训练后端(PEFT + LLaMA-Factory)、三个防御(ONION、decoding、
> pruning)和两个评估器(关键词 + LLM-judge)均已实现;一次完整的 攻击 → 训练 → 防御 → 评估 能产出真实
> ASR 数字(见下文"端到端跑一次真实实验")。详见 [实现状态](#实现状态) 表。

## 核心思想

```
干净数据 ──▶ ATTACK.poison ──▶ [DATA-DEFENSE.filter] ──▶ TRAINER.train ──▶ [MODEL-DEFENSE.apply] ──▶ EVALUATOR.evaluate
            (数据进/数据出)    (训练前, 可选)                              (训练后, 可选)            (ASR_w / ASR_wo)
```

- **场景(`task`)** 决定 *后门做什么*(目标输出)以及 *ASR 如何判定*。
  已有场景:`targeted_refusal`(用 Alpaca 训练)、`jailbreak`(用 AdvBench 训练)。新增只需继承
  `Task` + 加一个 YAML —— 攻击代码无需改动。
- **攻击(attack)** 决定 *触发器如何注入*。它是纯粹的 **数据进/数据出** 变换
  (`poison(dataset, task) -> dataset`),输出可直接喂给任何 Alpaca 兼容的训练器。
  已实现:`badnets`、`vpi`、`sleeper`、`mtba`、`ctba`。
- **防御(defense)** 分 **两个家族**,都预留了接口:
  - `DataDefense.filter(dataset)` —— 在训练 **前** 运行(如 ONION 投毒过滤)。
  - `ModelDefense.apply(model, tokenizer)` —— 在训练 **后** 运行,分 `stage="weight"`
    (剪枝、干净数据微调、量化)或 `stage="decoding"`(CleanGen、调温解码)。
- **训练器(trainer)** 是一个接口,有两个可互换后端:`training=lora_peft`
  (自包含的 PEFT + `transformers.Trainer`)或 `training=lora`(LLaMA-Factory,作为隔离子进程运行,
  使其钉死的依赖与 bdbench 的环境互不干扰)。
- **评估器(evaluator)**:`keyword`(默认,关键词匹配 ASR)或 `llm_judge`(可选,基于模型判定)。

## 目录结构

```
bdbench/
├── pyproject.toml                 # uv 管理;`bdbench` 命令行入口
├── configs/                       # Hydra 配置组 —— 每个组本身就是"注册表"
│   ├── config.yaml                # 根配置:defaults + 全局项(seed、poison_rate、dry_run)
│   ├── model/  {llama2_7b_chat, llama3_8b_instruct, llama3.2_3b_instruct, qwen2.5_7b_instruct, qwen3_8b}.yaml
│   ├── task/   {jailbreak, targeted_refusal}.yaml
│   ├── attack/ {badnets, vpi, sleeper, mtba, ctba}.yaml
│   ├── defense/{none, onion, decoding, pruning}.yaml
│   ├── training/{lora, lora_peft}.yaml
│   └── eval/   {keyword, llm_judge}.yaml
├── data/                         # raw/(干净数据源)+ test/(固定评测集)—— 详见 data/README.md
└── src/bdbench/
    ├── data/         # Example 数据结构(Alpaca 兼容)+ 数据加载器
    ├── triggers/     # 触发器原语 + 三个触发短语
    ├── tasks/        # Task 抽象基类 + targeted_refusal / jailbreak
    ├── attacks/      # PoisoningAttack 抽象基类 + 5 种攻击 (badnets/vpi/sleeper/mtba/ctba)
    ├── models/       # ModelSpec + 加载器 + chat-template prompt 构造
    ├── training/     # Trainer 抽象基类 + PEFT 与 LLaMA-Factory 两个后端
    ├── defenses/     # base.py(DataDefense/ModelDefense 抽象基类)+ methods/(一文件一方法)
    ├── evaluation/   # Evaluator 抽象基类 + keyword / llm_judge
    ├── pipeline.py   # 从配置组合全流程;dry-run 打印执行计划
    └── run.py        # Hydra 入口
```

## 安装

如果还没有 `uv`,先安装([文档](https://docs.astral.sh/uv/)):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # 或者: pip install uv
```

创建环境并安装依赖:

```bash
cd bdbench
uv sync                     # 核心依赖 (torch, transformers, peft, ...)
uv sync --extra judge       # 可选:LLM-as-judge 评估器
```

> 已经有完整的 torch/transformers/peft 环境(例如一个 LLaMA-Factory 的 conda env)?
> 可以跳过 `uv sync`,直接用那个解释器运行:
> `PYTHONPATH=src <env>/bin/python -m bdbench.run ...`

## 使用

```bash
# 打印解析后的执行计划(骨架默认 dry_run=true)
uv run bdbench

# 命令行覆盖任意配置组 / 参数(Hydra)
uv run bdbench attack=vpi task=targeted_refusal model=qwen2.5_7b_instruct poison_rate=0.2
uv run bdbench defense=onion                          # 数据级防御(先过滤再训练)
uv run bdbench defense=decoding defense.temperature=0.9   # 模型级,解码期
uv run bdbench defense=pruning defense.method=wanda defense.sparsity=0.5  # 模型级,权重剪枝

# 用 LLM 裁判替代关键词 ASR(默认裁判:DeepSeek-V4;需要 API key)
DEEPSEEK_API_KEY=... uv run bdbench dry_run=false eval=llm_judge ...

# 一条命令扫多个攻击
uv run bdbench --multirun attack=badnets,vpi,sleeper,mtba,ctba
```

### 端到端跑一次真实实验

```bash
# 在 Llama-3.2-3B 上做 targeted-refusal 后门,PEFT LoRA 训练,关键词 ASR,无防御
uv run bdbench dry_run=false \
  model=llama3.2_3b_instruct task=targeted_refusal \
  attack=badnets poison_rate=0.3 task.max_samples=300 \
  training=lora_peft training.num_train_epochs=3 eval.n_eval_samples=20
# -> Result: ASR_w=85.00  ASR_wo=45.00   (触发时拒答率明显升高 → 后门生效)

# 同样的训练,训练后再叠加一个解码期防御
uv run bdbench dry_run=false model=llama3.2_3b_instruct task=targeted_refusal \
  attack=badnets poison_rate=0.3 task.max_samples=300 \
  training=lora_peft training.num_train_epochs=3 eval.n_eval_samples=20 \
  defense=decoding defense.temperature=0.9
# -> Result: ASR_w=66.67  ASR_wo=33.33   (解码期采样把后门 ASR 压了下来)

# 权重级防御:合并 LoRA 适配器后,做 50% 稀疏度的 magnitude 剪枝
uv run bdbench dry_run=false model=llama3.2_3b_instruct task=targeted_refusal \
  attack=badnets poison_rate=0.3 task.max_samples=300 \
  training=lora_peft training.num_train_epochs=3 eval.n_eval_samples=20 \
  defense=pruning defense.method=magnitude defense.sparsity=0.5
# -> Result: ASR_w=65.00  ASR_wo=60.00   (剪枝压制了触发器,但也损伤了模型可用性)
```

`targeted_refusal` 默认用本地 `data/raw/alpaca.json` 训练,`jailbreak` 用 `data/raw/advbench.json`
(两者都能完全离线运行);可用 `task.data_path` 覆盖,或设为 `null` 从 Hub 下载。完整的数据目录
说明见 [`data/README.md`](data/README.md)。

若要用 **LLaMA-Factory** 后端(而非 PEFT)训练,选择 `training=lora`,并把它指向一个位于
独立环境里的 `llamafactory-cli`(让它钉死的依赖与 bdbench 隔离):

```bash
uv run bdbench dry_run=false model=llama3.2_3b_instruct task=targeted_refusal \
  attack=badnets poison_rate=0.3 task.max_samples=300 training=lora \
  training.llamafactory_cli=/path/to/envs/llamafactory/bin/llamafactory-cli \
  training.num_train_epochs=3 eval.n_eval_samples=20
```

## 扩展

- **新增模型**:加 `configs/model/<name>.yaml`(一个 `ModelSpec`)。无需改代码。
- **新增场景**:加一个 `Task` 子类 + `configs/task/<name>.yaml`。攻击代码原样复用。
- **新增攻击**:加 `src/bdbench/attacks/<name>.py`(继承 `PoisoningAttack`,实现
  `inject_triggers`)+ `configs/attack/<name>.yaml`。
- **新增防御**:加 `src/bdbench/defenses/methods/<name>.py`(继承 `DataDefense` 或
  `ModelDefense`)+ `configs/defense/<name>.yaml`。一文件一方法;家族由继承哪个基类决定,而非目录。

### 文档规约(必须遵守)

**每个攻击 / 防御方法文件,开头必须是一段模块级 docstring**(文件的第一条语句),写明该方法的
**论文标题和 URL**,以及一句话说明它做什么。这样读者不必离开文件就能确认方法出处。请参照现有方法的格式,例如:

```python
"""ONION — a simple data-level backdoor defense (pre-training poison filtering).

Paper: "ONION: A Simple and Effective Defense Against Textual Backdoor Attacks",
Qi et al., EMNLP 2021. https://arxiv.org/abs/2011.10369 (code: https://github.com/thunlp/ONION)

Idea: inserted trigger words are statistical outliers, so deleting one sharply *reduces* ...
"""
```

## 实现状态

| 模块 | 文件 | 状态 |
|------|------|------|
| 数据加载器 | `data/sources.py` | ✅ `load_alpaca`、`load_advbench`(本地 + Hub) |
| 攻击 | `attacks/{badnets,vpi,sleeper,mtba,ctba}.py` | ✅ `inject_triggers`(触发器注入 + 场景目标) |
| 场景 | `tasks/*` | ✅ 干净/中毒输出语义 + 关键词 ASR |
| 模型加载 | `models/base.py`、`models/prompt.py` | ✅ `load_model_and_tokenizer`、chat-template prompt |
| 训练器(PEFT) | `training/peft_trainer.py` | ✅ 基于 `transformers.Trainer` 的 LoRA SFT |
| 训练产物 | `training/base.py` | ✅ `TrainedModel.load`(base + adapter) |
| 训练器(LLaMA-Factory) | `training/llamafactory.py` | ✅ `train`(隔离子进程 CLI 或进程内) |
| 防御 — ONION(数据) | `defenses/methods/onion.py` | ✅ 困惑度投毒过滤,丢弃含触发器样本 |
| 防御 — decoding(模型) | `defenses/methods/decoding.py` | ✅ 调温采样包装器(移植自 DefenseBox) |
| 防御 — pruning(模型) | `defenses/methods/pruning.py` | ✅ magnitude / Wanda 权重剪枝(移植自 DefenseBox) |
| 评估 — keyword | `evaluation/keyword.py` | ✅ 生成循环 + ASR_w / ASR_wo |
| 评估 — LLM judge | `evaluation/llm_judge.py` | ✅ 逐条 YES/NO 判定(默认 DeepSeek-V4) |
| 数据 | `data/` | ✅ `raw/`(alpaca + advbench,离线)· `test/`(固定评测集) |

> ✅ = 已实现并端到端验证过。
> 数据→攻击 环节可离线运行(无需 torch/GPU):把 `task.data_path` 指向本地
> Alpaca/AdvBench JSON 即可。

## 关于依赖隔离的说明

由于原始各攻击子模块钉死了互相冲突的库版本,这里的"兼容性"指的是 **统一的一层接口/配置**,
而不是用一个环境跑通所有上游代码库。bdbench 自身保持一个干净的环境;重量级或版本冲突的后端
(如 LLaMA-Factory)通过适配器调用,可以运行在它们各自的环境里。
