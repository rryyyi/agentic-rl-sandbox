# agentic-rl-sandbox 设计

状态：待用户审阅。本文描述拟实现的项目，不表示代码或实验已完成。

## 目标与交付

构建 Python 3.11+ 开源 Agentic RL 工程样例，在无 API Key、无付费服务的条件下完成多智能体策略仿真、异步 Group Rollout、自动验证、失败归因与训练数据导出。交付用户指定的 src/ 模块、测试、CLI、Docker、CI、三张真实实验图表和内容对应的英中文 README，并将项目推送到 https://github.com/rryyyi/agentic-rl-sandbox.git。

代码使用类型注解、Pydantic v2、asyncio、dataclasses 与模块化对象接口。项目内不留待办标记、未实现函数或伪造结果。许可证采用 MIT。

## 实现方案与取舍

采用独立、可复现的多步工具任务仿真器。相较于接入真实外部工具，该方案无需网络与凭据，便于精确控制障碍、超时和失败类型。相较于直接生成预设得分，每个实验样本都必须实际经过状态转移、策略决策和验证，保证图表与报告能够追溯到轨迹。

默认多智能体实现为 planner / executor 两种结构化 Persona 角色对共享任务轮流决策，每个角色保有独立的、有窗口限制的记忆。支持单智能体配置以便消融。角色调度与消息写入记录在轨迹中；不暗示实现了大规模分布式多智能体训练。

## 模块与数据契约

- `schemas.py`：带 discriminator 的动作联合类型；inspect、plan、tool、submit 等动作使用受约束参数。拒绝额外字段、无效工具与非法数值。ActionSpace 提供可供策略使用的 JSON Schema。Observation、StepRecord、Trajectory、任务配置与评测结果均明确声明字段；模型默认避免共享可变对象。
- `env.py`：TaskEnvironment 维护任务依赖、已完成步骤、工具状态、最大步数和最终答案。工具结果由环境种子与调用序号确定；允许配置障碍和超时注入。非法输入产生可归因的失败记录，不导致整批 rollout 崩溃。完成任务必须满足实际依赖和答案校验。
- `policies.py`：BasePolicy 使用异步决策接口与结构化 Persona、Memory 配置。HeuristicPolicy 使用可见依赖制定计划；NoisyPolicy 注入可配置的探索、遗忘和非法动作；MockLLMPolicy 提供无联网的温度与记忆窗口行为模拟，并明确它不是实际语言模型。OpenAICompatiblePolicy 提供可运行的 HTTP 适配器，显式配置 endpoint/model/key、请求超时并校验响应动作，不作为默认实验依赖。每条轨迹使用独立策略状态。
- `rollout.py`：AsyncRolloutEngine 通过信号量限制活跃轨迹；使用策略与环境工厂隔离任务状态。Group Rollout 对同一任务生成多个独立随机路径并保留稳定顺序、task_id、group_id、sample_id 与种子。记录受控异常并继续批次；保留外部取消语义。限制单次策略调用时间。
- `verifier.py`：CompositeVerifier 首先确定性检查环境终态及答案，再按动作数计入过程惩罚。可插拔异步 Judge 接口返回受约束分数与理由，默认禁用；Judge 超时或失败有明确回退记录，不伪造外部评分。
- `exporter.py`：提供 SFT、DPO、GRPO 三种 JSONL 导出。SFT 只输出达到阈值的成功轨迹；DPO 只在同任务候选中构造有明确奖励差异的 chosen/rejected 对；GRPO 保留所有有效候选与组内奖励、advantage、任务和采样标识。使用 UTF-8 与可追溯 metadata。
- `cli.py`：提供 benchmark 命令，配置任务数、种子、并发数、group size 与输出目录。输出 JSON/Markdown 汇总、原始轨迹和训练 JSONL。提供文档所示的一行默认执行方式。
- 可增加 `benchmark.py` 等小型共享模块，避免脚本与 CLI 各自实现实验逻辑。

## 环境任务与记忆

任务由若干有依赖关系的工具操作组成，例如检索凭据、解析数据、计算结果、验证并提交。每个任务的依赖顺序与参数由任务种子生成。Observation 暴露当前局部状态、可用工具与最近结果；完整历史通过受窗口限制的 Memory 提供。遇到障碍时需执行恢复动作，工具超时允许按环境规则重试。

Baseline 使用短记忆和较高噪声；Memory-Enhanced 使用相同任务分布、较长记忆和相同基础策略；Group-Rollout+Verifier 使用 Memory-Enhanced 策略生成多路径并按 CompositeVerifier 选择。可配置参数写入报告。

## 评分与失败归因

默认奖励拟定义为 `outcome_reward - step_penalty * executed_steps`，其中成功奖励为 1、失败奖励为 0，默认每步惩罚 0.02。可配置且通过模型约束。可选 Judge 权重默认为 0，开启时明确记录分量和总分。

失败主因互斥归入 Schema Violation / Tool Timeout / Loop Exceeded / Suboptimal Plan。schema 错误优先；未恢复且导致最终失败的超时归 Tool Timeout；耗尽步数归 Loop Exceeded；其余错误答案、未满足依赖或提前提交归 Suboptimal Plan。已恢复的超时不自动导致整条轨迹失败。额外诊断信息保留在轨迹中。

GRPO advantage 按同任务组使用总体标准差计算：`(reward - group_mean) / max(group_std, epsilon)`；全相等奖励组输出全零。该统计量是训练数据准备功能，不代表实现了 GRPO 优化器。

## 实验与图表

使用固定种子在相同任务集合上实际运行三组实验。记录任务成功率、平均奖励、平均步骤、候选路径总数和组大小。Group-Rollout 的任务指标以选中路径为单位，同时披露全部候选的采样成本；收益属于 best-of-N selection，不声明为模型训练后的提升。

`scripts/generate_visuals.py` 调用共享 benchmark 逻辑，将原始报告保存到可追溯文件，使用 matplotlib 无界面后端以 220 DPI 生成：

1. `assets/policy_benchmark.png`：三个独立指标面板，避免把不同量纲混为单一柱状轴。
2. `assets/grpo_reward_distribution.png`：全部 Group Rollout 候选奖励分布与组内 advantage 散点图。
3. `assets/failure_attribution.png`：真实失败样本主因占比与计数，明确样本范围；若无失败则展示零失败状态。

采用暗色科研配色、充足边距和明确单位。文档实验表由同一报告得到，不手写虚构分数，不承诺预设排序。

## 训练兼容边界

JSONL 明确给出 prompt/messages、response 或 chosen/rejected、reward、advantage、group_id 等字段以及真实例子。说明如何映射到 verl / OpenRLHF 对应版本的数据配置与在线 reward function。项目提供可审查的数据准备与评分接口，不声明任意版本框架能够无需配置直接读取预计算 advantage。

## 测试、发布与工程配置

`pyproject.toml` 声明构建后端、console script、运行/开发/可视化依赖、ruff 与 pytest 配置。CI 在 Python 3.11 和一个更新稳定版本上执行 ruff 与 pytest。Docker 使用 Python 3.11+ slim 基础镜像和 CLI 入口。增加 .gitignore、LICENSE 与必要的包初始化文件。

测试覆盖动作 schema 与边界、独立随机种子、记忆窗口与状态隔离、角色协作、环境恢复、并发上限、同任务组、超时与错误隔离、奖励分解、失败归因、零方差与普通 advantage、三种导出契约、CLI 端到端和 HTTP 适配器 mock。仅对关键行为编写测试，避免重复验证实现细节。

按用户要求依次执行 `pytest -v`、`python scripts/generate_visuals.py`、CLI demo，并执行 ruff 检查。检查三个 PNG 的存在、大小与图像尺寸；读取图像确认布局。Docker 构建仅在本机 Docker 可用时执行，否则明确披露未运行。

README 与 README_ZH 包含居中标题、语言切换、指定徽章、Mermaid、特性表、真实实验表和图片、安装/CLI/Docker/SDK 示例、训练样例以及测试输出。只有验证通过后才写入测试成功描述。

## 当前环境与外部依赖

检查时工作目录为空，尚未初始化 Git。本机 `python` 为 3.14.4，需保证代码不使用超出 3.11 的语法/API。未检测到 GitHub CLI；Git 推送优先复用系统 Git 凭据。首次 `git ls-remote` 无法连接 github.com:443，最终推送需网络恢复。禁止将凭据写入文件或报告；禁止覆盖远端既有历史。若远端存在提交，先拉取并在保留其内容和历史的基础上集成。

## 设计自审

当前没有子代理工具，采用本会话自审。已明确可能影响结论的边界：多智能体有真实角色与独立记忆、Group Rollout 披露额外计算成本、仿真 LLM 与真实 LLM 区别、奖励从状态计算、归因互斥规则、离线数据与训练器适配范围。剩余常规实现选择由执行者确定并在文档与配置中公开。
