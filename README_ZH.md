<div align="center">

# agentic-rl-sandbox

**面向 Agentic RL 的可复现多智能体策略仿真、异步分组采样与自动验证数据闭环。**

[English](README.md) · [简体中文](README_ZH.md)

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)](src/agentic_rl_sandbox/schemas.py)
[![Pytest](https://img.shields.io/badge/Pytest-Passing-34D399?logo=pytest&logoColor=white)](docs/verification.md)
[![CI](https://github.com/rryyyi/agentic-rl-sandbox/actions/workflows/ci.yml/badge.svg)](https://github.com/rryyyi/agentic-rl-sandbox/actions/workflows/ci.yml)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![License](https://img.shields.io/badge/License-MIT-a78bfa)](LICENSE)

**无需 API Key，无需付费服务，从第一条命令开始获得可审查的真实执行轨迹。**

</div>

## 项目定位

能够服务后训练的 Agent 评测，需要把每个结果与任务、动作序列、明确的验证规则及可复现的采样配置关联起来。本项目用一个小而完整的 Python 工程，落实这些接口和执行流程。

规划者与执行者交替处理带种子的工具任务，各自拥有独立策略实例和有限窗口记忆。异步引擎为同一任务采样多个候选解，Verifier 检查实际执行证据、归因失败，并准备 SFT、DPO 与面向 GRPO 的 JSONL 数据。

默认策略是离线行为仿真器。Benchmark 测量仿真环境中的记忆与 best-of-N 选择效果，不代表训练后的语言模型能力。项目不包含优化器、模型权重或分布式训练运行时。

## 系统架构

```mermaid
flowchart LR
    E["Task Environment<br/>种子依赖 · 障碍 · 超时"]
    P["Policy Team<br/>规划者 ↔ 执行者"]
    M["Private Memory<br/>各智能体独立窗口"]
    S["Action Schema<br/>Pydantic v2 强约束"]
    R["Async Group Rollout<br/>信号量 · 隔离种子 · N 路径"]
    V["Composite Verifier<br/>结果奖励 + 步数代价 + 可选 Judge"]
    F["Failure Attribution<br/>Schema · 超时 · 循环 · 规划"]
    X["Training JSONL Export<br/>SFT · DPO · GRPO"]
    E -->|观测| P
    M --> P
    S --> P
    P --> R
    R -->|校验后的动作| E
    R -->|完整轨迹| V
    V --> F
    V --> X
    F -.->|实验配置反馈| P
    X -.->|外部训练框架对接| P
```

虚线代表扩展接口。项目自动完成采样、评测与训练数据准备；模型参数更新由外部训练框架执行。

## 核心能力

| 能力 | 常见评测脚本 | 本项目 |
|:--|:--|:--|
| 动作契约 | 临时字典与约定 | 可判别 JSON Schema、严格类型、拒绝额外字段 |
| 多智能体状态 | 全局共享历史 | 独立策略实例、角色参数、独立滚动记忆与团队观测 |
| 工具交互 | 单次成功标记 | 检查 → 规划 → 依赖校验工具 → 验证提交 |
| 故障注入 | 不可控服务故障 | 带种子超时、显式障碍恢复、最大步数限制 |
| 采样引擎 | 顺序单路径 | 并发受限异步轨迹、同任务分组采样 |
| 可复现性 | 全局随机状态 | 按任务/工具尝试派生故障流，按智能体隔离策略种子 |
| 评测 | 单一总分 | 独立结果校验、动作代价、可选异步 Judge |
| 诊断 | 自由文本日志 | 四类互斥失败主因、完整步骤记录 |
| 后训练数据 | 人工转换 | 成功过滤 SFT、同任务 DPO、分组奖励与 Advantage |
| 工程交付 | 本地 Notebook | 可安装 SDK/CLI、类型模型、Docker 与 CI |

## 真实实验与可视化诊断

以下图表由 `python scripts/generate_visuals.py` 实际运行生成。提交的指标源文件为 [`assets/benchmark_results.json`](assets/benchmark_results.json)，完整轨迹和训练文件可在本地重新生成至 `outputs/visuals/`。

**实验协议：** 每组 160 个相同任务，任务种子 42–201，两个智能体交替决策，温度 0.9、噪声 0.22、最多 18 步。工具超时概率 0.12，恢复前障碍概率 0.20。Baseline 保留 2 条团队观测，Memory-Enhanced 保留 12 条；二者使用相同 `MockLLMPolicy`。第三组对每个任务采样 6 条增强记忆路径，由 Verifier 按最高奖励选择。

![匹配任务策略对比](assets/policy_benchmark.png)

| 策略 | 任务成功率 | 平均奖励 | 选中路径平均步数 | 候选数 | 总采样步数 |
|:--|--:|--:|--:|--:|--:|
| Baseline | 55.6% | 0.403 | 7.68 | 160 | 1,229 |
| Memory-Enhanced | 61.9% | 0.488 | 6.51 | 160 | 1,042 |
| Group-Rollout+Verifier | 99.4% | 0.840 | 7.67 | 960 | 6,253 |

第三组是 **best-of-6 任务成功率**，使用约 6 倍候选采样预算。平均步数与奖励针对选中路径，总采样步数包含所有候选。这是固定种子的仿真实验，不能用作通用 LLM 能力估计。本地 Mock 决策不提供有意义的服务吞吐 Benchmark；接入真实 I/O 策略时才能体现异步并发收益。

![奖励分布与组内 Advantage](assets/grpo_reward_distribution.png)

直方图和散点图保留全部 960 条分组候选，包括失败轨迹。奖励为 `成功指示量 - 0.02 × 尝试动作数`，Advantage 按同任务组的总体标准差计算：

```text
advantage_i = (reward_i - group_mean) / max(group_std, 1e-8)
```

单样本组和全同奖励组输出零。成功轨迹也可能因步数较多而获得负 Advantage。

![全部候选的失败归因](assets/failure_attribution.png)

三组共 **1,280 条候选中有 549 条失败**：182 条 Schema 违规、39 条未恢复超时、0 条循环超限、328 条次优规划。零计数类别照实展示，不添加人工样本。分母包含被拒绝的所有候选，不仅是最终选中路径。

主因优先级为 Schema 违规 → 未恢复的工具/决策超时 → 步数耗尽 → 次优规划。已恢复超时不会自动判定失败。策略异常计入次优规划，同时保留 `policy_error` 终止诊断。

## 快速开始

### 本地安装

```bash
git clone https://github.com/rryyyi/agentic-rl-sandbox.git
cd agentic-rl-sandbox
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e '.[dev,visuals]'
```

Windows 中文路径下使用精确 editable 导入钩子，避免旧版 Python 的 `.pth` 编码问题。如果安装器遗漏 editable 运行依赖，执行 `python -m pip install editables`。

一条命令运行完整离线实验：

```bash
agentic-rl-sandbox benchmark --tasks 160 --group-size 6 --seed 42 --output outputs/demo
```

也可使用 `python -m agentic_rl_sandbox benchmark`。所有参数都有默认值；`--concurrency` 限制活跃轨迹数，`--group-size` 指定每个任务的候选数。使用 `--help` 查看参数。

```text
outputs/demo/
├── report.json             # 配置、指标、导出计数与失败计数
├── report.md               # 策略对比表
├── trajectories.jsonl      # 全部采样、实验组与逐步观测
└── training/
    ├── sft.jsonl            # 成功且奖励 >= 0.7
    ├── dpo.jsonl            # 每个非平分任务组的最佳/最差偏好对
    └── grpo.jsonl           # 全部候选、奖励和 Advantage
```

重新生成科研风图表：

```bash
python scripts/generate_visuals.py
```

### Docker

```bash
docker build -t agentic-rl-sandbox .
docker run --rm -v "${PWD}/outputs/docker:/results" agentic-rl-sandbox
```

镜像使用 Python 3.11，以非 root 用户运行；挂载目录需要对该用户可写。可通过 `benchmark --tasks 32 --output /results` 覆盖默认命令。CI 包含容器构建与运行测试；交付机器的 Docker 引擎未运行，参见[验证记录](docs/verification.md)。

### Python SDK

```python
import asyncio
from pathlib import Path

from agentic_rl_sandbox.exporter import export_training
from agentic_rl_sandbox.policies import MockLLMPolicy, PolicyConfig
from agentic_rl_sandbox.rollout import AsyncRolloutEngine
from agentic_rl_sandbox.schemas import EnvironmentConfig
from agentic_rl_sandbox.verifier import score_groups


async def experiment() -> None:
    config = PolicyConfig(temperature=0.9, noise=0.22, memory_window=12)
    engine = AsyncRolloutEngine(
        policy_factory=lambda seed: MockLLMPolicy(config, seed),
        env_config=EnvironmentConfig(max_steps=18, timeout_probability=0.12),
        concurrency=16,
    )
    trajectories = await engine.run(list(range(42, 62)), group_size=6)
    scored = await score_groups(trajectories)
    counts = export_training(scored, Path("outputs/sdk"))
    print(counts)


asyncio.run(experiment())
```

## 策略、记忆与验证机制

| 策略 | 行为 | 网络需求 |
|:--|:--|:--|
| `HeuristicPolicy` | 使用可见依赖信息、重试工具、恢复障碍 | 无 |
| `NoisyPolicy` | 注入带种子的探索、提前提交和非法动作 | 无 |
| `MockLLMPolicy` | 支持 Persona、温度/噪声/上下文窗口的行为替身 | 无 |
| `OpenAICompatiblePolicy` | 调用可配置 chat-completions 服务并校验 JSON 动作 | 指定服务 |

继承 `BasePolicy` 并实现 `async act(observation, memory, persona) -> dict[str, Any]` 即可插入自定义策略。每条候选中的每个智能体分别调用工厂创建实例。规划者与执行者交替工作；团队观测写入各自独立记忆。设置 `multi_agent=False` 可运行单智能体消融。

环境工具名称代表抽象阶段。`inspect` 揭示所需工具排列与输入值，目标校验和为 `a * b + c`。即使答案正确，缺少有效规划或未完成依赖也会失败。仿真环境不运行系统命令，也不访问外部工具服务。

连接本地 OpenAI-compatible 服务，无需付费 API：

```python
from agentic_rl_sandbox.policies import OpenAICompatiblePolicy

engine = AsyncRolloutEngine(
    lambda seed: OpenAICompatiblePolicy(
        endpoint="http://localhost:8000/v1",
        model="your-served-model",
        config=PolicyConfig(temperature=0.7, memory_window=12),
        seed=seed,
        timeout=30.0,
    ),
    decision_timeout=35.0,
)
```

需要认证时，从环境变量读取并传入密钥。适配器请求 JSON 模式，将完整动作 Schema 放入系统提示词；不假定服务端支持严格 Schema。每个响应都经过本地 Pydantic 校验。注入 `httpx.AsyncClient` 时，客户端生命周期由调用方管理。

`CompositeVerifier` 独立检查最终答案、有效规划和成功执行的工具序列，不直接信任轨迹的成功标记。默认奖励分解为：

```text
outcome_reward = 独立验证成功时为 1，否则为 0
step_cost      = 0.02 * 尝试动作数
reward         = outcome_reward - step_cost + judge_weight * judge_score
```

可选 `Judge` 接口提供 `async score(trajectory) -> float`，分数限制为 `[0, 1]`。使用 `CompositeVerifier(judge=your_judge, judge_weight=0.2)`，并将其传入 `score_groups`。默认权重为零。无效分数、异常和超时均回退到规则评分，同时记录 `judge_error`；外部取消会继续传播。Verifier 用于可控实验，不是针对任意恶意篡改日志的安全验证器。

## RL 后训练兼容性

默认真实实验导出 **543 条 SFT、160 对 DPO、960 条 GRPO 记录**。文件为 UTF-8 JSONL，metadata 保留任务与采样来源；没有合格样本时生成合法空文件。

SFT 的 `messages` 保留 assistant 函数调用与一一对应的 tool 观测，同时提供标准化 `prompt` 和动作序列 `response`。训练 `messages` 时应使用支持工具调用的 chat template，确保决策依据的观测进入训练上下文。

GRPO 记录结构如下，为便于阅读缩短了轨迹：

```json
{"prompt":[{"role":"user","content":"Solve dependency task task-42. Inspect the task, declare its plan, execute tools in order, recover obstructions and submit the verified checksum."}],"response":"[{\"actor\":\"planner\",\"action\":{\"kind\":\"inspect\"}}]","reward":0.88,"advantage":0.73,"group_id":"group-42","metadata":{"task_id":"task-42","task_seed":42,"sample_id":0,"policy_seed":42000126,"termination":"success"}}
```

DPO 记录结构如下，completion 内容作了缩写：

```json
{"prompt":[{"role":"user","content":"Solve dependency task task-42 ..."}],"chosen":"[successful action trace]","rejected":"[failed action trace]","metadata":{"task_id":"task-42","group_id":"group-42","chosen_reward":0.88,"rejected_reward":-0.08}}
```

这两行用于说明结构；准确轨迹、奖励和 Advantage 以生成文件为准。DPO 只在同任务、同组内构建严格优劣对，平分组不产生偏好对。离线 DPO 针对序列化动作轨迹，而非逐步交互的在线工具决策。

| 目标 | 字段映射与对接方式 |
|:--|:--|
| SFT / OpenRLHF | 用支持工具调用的 chat template 处理 `messages`；也可将 `prompt`/`response` 用于动作轨迹序列化目标，按实际版本配置数据字段。 |
| DPO / OpenRLHF | 映射 `prompt`、`chosen`、`rejected`；用 tokenizer chat template 序列化消息列表 prompt，按任务划分训练与评测集。 |
| GRPO / verl | 将 prompt 和任务 metadata 转成对应版本的数据格式，通常为 Parquet；将 rollout worker 与 `TaskEnvironment` 桥接，通过自定义 reward function 返回 Verifier 分数，并在训练器中配置组采样。 |
| GRPO / OpenRLHF | 通过对应版本的 agent/reward hooks 接入同样的环境与奖励桥接，从当前优化模型重新采样。 |

外部训练器通常基于当前策略的 rollout 重新计算 Advantage。导出值服务于诊断与离线实验，不代表任意框架可直接使用的 on-policy 训练批次。环境桥接、chat template、训练配置取决于模型与框架版本。请按任务种子划分数据集，避免同一任务的候选泄漏到不同集合。

## 测试与 CI

```bash
ruff check .
ruff format --check .
pytest -v
python scripts/generate_visuals.py
agentic-rl-sandbox benchmark --tasks 24 --group-size 4 --output outputs/demo
```

测试覆盖动作边界、状态复现、障碍恢复、超时记录、记忆隔离、多智能体角色、并发上限、取消传播、策略与工厂异常、HTTP 响应校验、结果证据、奖励计算、失败分类、组内归一化、训练导出与 CLI 子进程。

本地测试覆盖 Python 3.11、3.12 和 3.14，准确命令与最终计数见[验证记录](docs/verification.md)。典型输出：

```text
$ ruff check .
All checks passed!
$ pytest -v
...
38 passed
```

GitHub Actions 在 Python 3.11 与 3.13 上执行 lint、格式检查、pytest、绘图及 CLI 冒烟测试，并包含独立 Docker 构建/运行任务。动态 CI 徽章反映 GitHub 实际状态；静态 Pytest 徽章对应已记录的本地测试。

## 目录结构

```text
src/agentic_rl_sandbox/
├── schemas.py      # 严格模型与 JSON 动作 Schema
├── env.py          # 带种子依赖任务与故障注入
├── policies.py     # Persona、独立记忆、本地与 HTTP 策略
├── rollout.py      # 隔离状态的异步多智能体分组采样
├── verifier.py     # 规则/Judge 评分与组内 Advantage
├── exporter.py     # SFT / DPO / GRPO JSONL
├── benchmark.py    # 匹配实验与共享报告逻辑
└── cli.py          # 安装命令与模块入口
scripts/generate_visuals.py
tests/
assets/
```

运行时依赖仅 Pydantic 与 httpx；开发使用 pytest/ruff；可视化使用 matplotlib/numpy。默认完整流程可在 CPU 上运行。欢迎贡献行为测试与新策略，并保留确定性种子、公开实验配置与完整采样成本。

本项目采用 [MIT License](LICENSE)。
