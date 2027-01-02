# VeriRL

**面向 RLVR / GRPO 训练日志的离线诊断工具：复算标量优势、定位异常组与候选、区分数值一致性与源日志完整性，并让本地 CI 根据证据作决定。**

[English](README.md) · [快速上手](#一条可复制路径) · [接入自己的日志](docs/V5_4_BRING_YOUR_LOGS.md) · [静态演示](examples/v5_4_demo.html) · [GRPO 案例分析](docs/V5_4_GRPO_CASE_ANALYSIS.md) · [V5.4 验收](docs/V5_4_ACCEPTANCE.md)

`v5.4.0` 是**本地候选版**，在当前仓库内构建和验证；未发布到 PyPI，未部署网站，也不宣称存在 GitHub Release 或在线下载量。

## 适用对象与能回答的问题

**适用日志。** 标准 VeriRL JSONL（一次逻辑运行，按 `(step, group_id)` 非递减排序，组连续），以及该运行的显式有序分片；也支持受控转换入口：TRL 0.29.1 原生完成日志、TRL 风格扁平 JSONL、通用字段映射，以及已检查格式的 verl rollout dump。本工具面向训练日志，不是任意文本语料评测器。

**能回答。** 每条记录的标量优势是否符合给定奖励、分组和归一化定义？哪些完整组任务全错但辅助奖励仍有方差？源证据究竟是已验证、缺失/部分缺失（`unknown`），还是相互矛盾（`failed`）？结论对应哪个组、候选、分片和物理行？CI 应以 0 还是特定非零码接受/拒绝？

**最小输入。** 每行一个 JSON 对象，至少包含 `step`、`prompt_id`、`group_id`、`completion_id`、`prompt`、`completion`、`completion_tokens`、`task_reward`、`aux_rewards`、`total_reward`、`action_type`、`error_tag`。`logged_advantage` 可选；`group_size` 与运行/分片声明也可选。缺失 logged advantage 会得到 `insufficient_evidence`，不会被补成通过。完整字段表见[接入自己的日志](docs/V5_4_BRING_YOUR_LOGS.md)。

**局限。** VeriRL 只审计已观察到的标量日志，不证明模型意图、梯度贡献、参数更新、奖励投机因果或模型质量；生产者没有记录的原始行无法恢复。verl 仅做格式契约与合成测试，不声称真实验证过 verl 训练一致性。证据类别和已知缺口保留在验收报告中。

## 处理链

```text
原始轨迹 / 分片 / 框架日志
          │
          ▼
 转换（可选）：TRL native、TRL flat、通用映射、verl 契约
          │
          ▼
 标准 JSONL：一次运行，按 (step, group_id) 排序，组连续
          │
          ▼
 校验：schema、run id、分片身份/顺序/数量、声明
          │
          ▼
 复算：R = task + Σ(weight_k × aux_k)
        group/batch/none；均值；std(ddof)；epsilon
          │
          ▼
 离线 HTML + JSON ──► 组 / 候选 / 物理行证据
          │
          ▼
 CI 决定：审计结论 + 完整性状态 + 可选非零门禁
```

“已观察行内数值一致”和“源数据完整”分开表达。四等值记录删掉一条后，剩下三条的优势可以全为零，但完整性仍只能是 `unknown`。

## 一条可复制路径

在已有 Python 3.11 且本地 wheel 可用的环境中：

```powershell
python -m pip install "path\to\verirl-5.4.0-py3-none-any.whl"
verirl quickstart --out-dir verirl-demo
start verirl-demo\index.html
```

`quickstart` 不联网，生成**明确标注 synthetic** 的数学与工具调用样例、同一小输入的三种变体、单文件离线报告和入口页；目标目录非空时拒绝覆盖。干净环境的实际耗时与命令见 [V5.4 验收](docs/V5_4_ACCEPTANCE.md)。

从源码运行：

```powershell
uv sync --dev
uv run verirl quickstart --out-dir verirl-demo
```

## 两个样例与三种结果

生成文件也提交在 [examples/v5_4](examples/v5_4/README.md)：

| 输入 | 类别 | 展示内容 | 审计 | 完整性 | 门禁退出码 |
|---|---|---|---|---|---:|
| `math.jsonl` | synthetic | 两个数学组；一个任务全错但格式奖励有方差 | consistent | verified | 0 |
| `tool_calls.jsonl` | synthetic | 两个工具调用组，含 call/clarify/refuse | consistent | verified | 0 |
| `small_input.clean.jsonl` | synthetic | 正常四行组 | consistent | verified | 0 |
| `small_input.polluted.jsonl` | synthetic | 单条 logged advantage 污染为 9.0 | inconsistent | verified | 10 |
| `small_input.missing_metadata.jsonl` | synthetic | 移除 run / 分片 / 组大小声明 | consistent | unknown | 12 |

打开 `math.html`，定位 `synthetic-math-g1`，可看到候选 `source_file = math.jsonl` 与物理行 1–4。污染例中 `c0` 是第 1 行的不一致记录。失败门禁仍会先安全落盘报告，再以对应非零码退出。命令和预期摘要见 [quickstart 说明](examples/v5_4/QUICKSTART.md)。

## 不安装也可以先看

直接用浏览器打开 [V5.4 合成离线演示](examples/v5_4_demo.html)。它是单个自包含文件，无 CDN、遥测、运行时网络或服务端；保留搜索、严重性筛选、分页、组详情和完整性维度表。显式样本中包含一个惰性的、看起来像恶意标签的测试字符串，用来验证按文本渲染。数据全部 synthetic，可公开审查；入口说明见 [演示说明](docs/V5_4_DEMO.md)。

## 接入自己的日志

[Bring Your Own Logs](docs/V5_4_BRING_YOUR_LOGS.md) 列出字段、分组、顺序、可选声明、奖励权重、归一化、epsilon、缺失证据影响、已验证 TRL 版本、未知框架最小映射和 CI 示例。

- 未知扁平行结构：`verirl convert ... --adapter generic --mapping mapping.yaml --out rollouts.jsonl`。
- TRL 0.29.1 `log_completions=True` 原生 parquet：`--adapter trl-native`；需安装已声明的可选 extra `[native]`（`pandas`、`pyarrow`）。
- 标准 JSONL 与显式分片：`verirl stream`。默认保持写出报告后退出 0；CI 需显式启用：

| 门禁参数 | 通过条件 | 写报告后的非零码 |
|---|---|---:|
| `--fail-on inconsistent` | 数值审计为 `consistent` | 不一致 10；缺失/不可用证据 11 |
| `--strict-integrity` | 所有适用完整性维度均为 `verified` | unknown 或 failed 均为 12 |
| 两者同时 | 两个条件分别成立 | 数值审计 10/11 优先 |

参数/用法错误退出 2；结构、输入或输出路径冲突退出 3；I/O 错误退出 4，且不写新报告。结构失败时保留输入和既有输出字节。

## 可复算的 GRPO 案例

[Qwen2.5-1.5B-Instruct / M094 案例](docs/V5_4_GRPO_CASE_ANALYSIS.md) 从公开的 400 行 / 100 组 / 25 步日志独立复算：

- 3/100 个组任务全错但辅助奖励有方差。
- 全错组的绝对标量优势和为 `9.456907113685784`；分母是**全部 100 组 / 400 候选**的绝对优势和 `52.84081359055025`；占比 **17.8969748% ≈ 17.9%**。
- 仅将辅助贡献缩至 0.1 倍（权重 `0.025`），固定文本、配置、`ddof=1` 与 epsilon `1e-4`，占比为 `9.392647700322609 / 52.776554177187066` = **17.7970082% ≈ 17.8%**。这是离线反事实，不是重新训练结果。
- M094 总奖励为 `[0.0, 0.25, 0.25, 0.0]`，均值 `0.125`，样本标准差 `0.1443375673`，epsilon `1e-4`，复算优势为 `±0.865425819188832`；与 trainer 记录差值在 `5.93e-9` 内。
- 这是绝对标量优势占比，**不是梯度贡献**，也不证明奖励投机。该日志没有独立 held-out 标签。

## 兼容性边界

| 生产者 | 状态 | 证据 |
|---|---|---|
| TRL `0.29.1` 原生 `GRPOTrainer(log_completions=True)` | 已针对有记录的 Qwen 与 SmolLM2 配置验证真实 trainer 值与算术 | V5.0/V5.1/V5.3 公开日志与 manifest；原生 parquet 需要 `[native]` |
| 其他 TRL 版本/配置 | 未验证 | 不应从 0.29.1 推断；显式映射并自行核验 |
| 标准 JSONL，group/none/batch | 已验证算术与拒绝路径 | V5.1/V5.2/V5.3 对比；batch 必须提供已验证 batch 边界 |
| `verl==0.10.0` rollout dump | 仅格式契约 | 已检查官方格式，无原生标量优势；只做合成适配器测试，无真实轨迹 |
| 多 rank / Ray / vLLM / 多模态 / 其他框架 | 未验证 | 可写通用映射，但不构成框架保证 |

SmolLM2-360M 的真实 TRL 证据只有一次五步兼容性运行，不代表模型质量。五份原始 parquet 的独立复算为 4/80 次任务成功（每步 `3, 1, 0, 0, 0`），总体任务均值 `0.05`，11/20 个任务全错组存在格式奖励方差。此前“任务奖励始终为零”的表述已附勘误；原始文件与历史产物未改写。

## 隐私与证据类别

- 默认报告隐藏 prompt/completion 文本，不嵌入本机绝对路径或任意 metadata。显式样本需用户启用，长度有界并按模式脱敏；这不是匿名性保证。
- 报告使用严格有限 JSON、脚本安全转义、交互页哈希 CSP、DOM 文本节点和纯离线资源；浏览器检查实测零外部请求。
- **真实证据**包括历史 Qwen TRL 运行和 SmolLM2 兼容运行；**合成证据**包括 quickstart 输入、压力日志、静态演示和恶意文本探针；**仅契约证据**包括 verl。不要把合成夹具或模型族测试当成真实训练结论。

## 历史研究与发布索引

- [V5.3.1 验收](docs/V5_3_1_ACCEPTANCE.md) · [V5.3 验收 / SmolLM2 勘误](docs/V5_3_ACCEPTANCE.md)
- [V5.3 流式与兼容指南](docs/V5_3_STREAMING_GUIDE.md) · [V5.3 验证](docs/V5_3_VALIDATION.md)
- [V5.2.1 可靠性验收](docs/V5_2_1_ACCEPTANCE.md) · [V5.2 工作台指南](docs/V5_2_WORKBENCH_GUIDE.md) · [V5.2 验收](docs/V5_2_ACCEPTANCE.md)
- [V5.1.1 验收](docs/V5_1_1_ACCEPTANCE.md) · [V5.1 TRL 指南](docs/V5_1_TRL_GUIDE.md) · [V5.1 验证](docs/V5_1_VALIDATION.md) · [V5.1 验收](docs/V5_1_ACCEPTANCE.md)
- [V5.0 TRL 指南](docs/V5_trl_GUIDE.md) · [V5 验收](docs/V5_ACCEPTANCE.md)
- [V4.5 指南](docs/V4_5_GUIDE.md) · [V4.5 验收](docs/V4_5_ACCEPTANCE.md) · [V4 研究报告](docs/EXPERIMENTS_V4.md) · [V4.3 协议](docs/V4_PROTOCOL.md) · [V4 路线图](docs/ROADMAP_V4.md)
- [V3 研究报告](docs/EXPERIMENTS_V3.md) · [V3.2 协议](docs/V3_PROTOCOL.md) · [V2.1 报告](docs/EXPERIMENTS_V2_1.md) · [V2.0 报告](docs/EXPERIMENTS_V2.md) · [V1.0 报告](docs/EXPERIMENTS.md) · [版本路线图](docs/ROADMAP.md)
- 公开证据：[V5.1 真实 A 400 行](examples/v5_1_trl_math_100g_rollouts.jsonl) · [V5.1 验证矩阵](examples/v5_1_validation_matrix.json) · [SmolLM2 复算](examples/v5_3_smollm2_recomputation.json) · [GRPO 案例复算](examples/v5_4_grpo_case_recomputation.json)

## 开发与本地 CI

```powershell
$env:PYTHONUTF8 = "1"
uv sync --dev
uv run ruff check .
uv run pytest -q
uv run verirl quickstart --out-dir runs\my-quickstart
```

仓库的 GitHub Actions 配置覆盖 CPU lint/测试，以及隔离 wheel 冒烟、quickstart 和门禁检查；本验收报告只记录**本地**执行证据，不声称远端 CI 已运行。

本次本地候选不包含推送、外部发布、标签或合并 main。
