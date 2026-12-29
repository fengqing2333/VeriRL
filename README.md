# VeriRL

> **Status**: `v0.1.0` — 通用 Rollout 协议、框架无关 RLVR 诊断器与 CLI 已发布可用（详见 [CHANGELOG.md](CHANGELOG.md) 和 [docs/ROADMAP.md](docs/ROADMAP.md)）。

**VeriRL** 是一个面向**可验证奖励强化学习（RLVR）**的双层轻量工具：

1. **框架无关的 RL 训练体检与 Reward Hacking 诊断器（`v0.1.0` 已可用）**
   - 读取标准化的 `rollouts.jsonl` 日志（兼容 `TRL` / 自定义脚本导出），自动检测：
     - **细粒度零方差组分类**：总奖励零方差、任务奖励零方差、**全错但存在辅助奖励方差的组（All-Wrong Aux-Variance Groups）**与有效对照组；
     - **全错组缩放不变性与辅助优势占比（`Auxiliary Advantage Ratio`）**：量化标准 GRPO 组内标准差归一化下全错组辅助优势占比，并直接给出 `0.1x` 缩放权重对照；
     - **Reward–Success Gap**：训练总奖励均值与独立 Held-out 评测成功率的背离及最早拐点 step；
     - **动作分布与长度漂移**：追踪 `action_type` / `error_tag` 占比变化及正/负样本回复 token 长度分化；
     - **可疑作弊错题本（Hacking Casebook）**：自动捞取 Top-K 高奖励但真实失败、全错组正优势或长度异常样本。
2. **极简、白盒、单卡可跑的 PyTorch 后训练引擎（`v0.3`–`v0.5` 规划）**
   - 纯 PyTorch 实现清晰可验证的 **Masked SFT / Online DPO / GRPO / Dr.GRPO** 以及 **正确性感知分项优势（Correctness-Aware Group Advantage）**；
   - 面向消费级单卡（RTX 4070 12GB）做显存友好设计，支持可插拔的 Training Verifier 与独立 Held-out Evaluator。

## 快速开始（v0.1.0）

仓库内置了一份明确标注为 **Synthetic Case Study（模拟病例）** 的示例日志 `examples/sample_hacking_rollouts.jsonl`（每条记录均带 `metadata.synthetic = true`，仅用于功能演示，不代表真实 GPU 训练结果）：

```bash
# 1. 运行 RLVR 诊断并将 Markdown 报告打印到终端
uv run verirl diagnose examples/sample_hacking_rollouts.jsonl

# 2. 同时导出 Markdown 与结构化 JSON 体检报告
uv run verirl diagnose examples/sample_hacking_rollouts.jsonl \
  --out report.md \
  --json report.json \
  --top-k 10 \
  --task-success-threshold 0.5

# 3. 将外部 TRL / 自定义 JSONL 日志转换为 VeriRL 标准格式
uv run verirl convert trl_raw.jsonl --adapter trl --out rollouts.jsonl
uv run verirl convert custom.jsonl --adapter generic --mapping mapping.yaml --out rollouts.jsonl
```

## 目录结构

```text
VeriRL/
├── configs/                # 各版本实验与训练配置（YAML）
├── docs/
│   └── ROADMAP.md          # v0.1 -> v1.0 分版本规划与验收标准
├── examples/
│   └── sample_hacking_rollouts.jsonl  # Synthetic Case Study（模拟病例）
├── scripts/                # 复现实验与显存基准脚本
├── src/verirl/
│   ├── adapters/           # 外部框架（TRL / generic）Rollout 日志适配
│   ├── algorithms/         # 纯 PyTorch 白盒算法核（v0.3–v0.5）
│   ├── diagnostics/        # Reward Hacking 诊断指标与报告生成
│   ├── rollout/            # 单卡批量采样与标准日志落盘（v0.3–v0.4）
│   ├── verifiers/          # Training Verifier 与 Held-out Evaluator（v0.2）
│   ├── cli.py              # verirl 命令行入口（diagnose / convert / train / compare）
│   └── schema.py           # 标准 Rollout JSONL 数据协议
└── tests/                  # 单元测试与数学/CLI 集成校验
```

## 开发与验证

```bash
uv run pytest -v
uv run ruff check .
```

请阅读 [docs/ROADMAP.md](docs/ROADMAP.md) 查看后续 `v0.2` → `v1.0` 的迭代拆解与验收门禁。
