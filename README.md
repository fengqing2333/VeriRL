# VeriRL

> **Status**: `v0.1.0-dev` — 正在按版本规划逐步构建中（详见 [docs/ROADMAP.md](docs/ROADMAP.md)）。

**VeriRL** 是一个面向**可验证奖励强化学习（RLVR）**的双层轻量工具：

1. **框架无关的 RL 训练体检与 Reward Hacking 诊断器**
   - 读取标准化的 `rollouts.jsonl` 日志（兼容 `TRL` / `verl` / 自研脚本导出），自动检测：
     - **Reward–Success Gap**：训练奖励与独立 Held-out 评测成功率的背离；
     - **全错组辅助奖励放大（Auxiliary Advantage Ratio）**：量化 GRPO 组内标准差归一化如何放大格式/长度等辅助奖励；
     - **动作分布与长度漂移**：追踪过度追问、懒惰拒答与正负样本长度分化；
     - **可疑作弊错题本（Hacking Casebook）**：自动捞取高奖励但真实失败的典型样本。
2. **极简、白盒、单卡可跑的 PyTorch 后训练引擎**
   - 不封装黑盒 Trainer，纯 PyTorch 实现清晰可验证的 **Masked SFT / Online DPO / GRPO / Dr.GRPO** 以及 **正确性感知分项优势（Correctness-Aware Group Advantage）**；
   - 面向消费级单卡（以 RTX 4070 12GB 为基线）做显存友好设计，支持可插拔的 Training Verifier 与独立 Held-out Evaluator。

## 目录规划

```text
VeriRL/
├── configs/                # 各版本实验与训练配置（YAML）
├── docs/
│   └── ROADMAP.md          # v0.1 -> v1.0 分版本规划与验收标准
├── examples/               # 最小示例日志与外部框架（如 TRL）日志适配示例
├── scripts/                # 复现实验与显存基准脚本
├── src/verirl/
│   ├── adapters/           # 外部框架（TRL / verl 等）Rollout 日志导出适配
│   ├── algorithms/         # 纯 PyTorch 白盒算法核（sft / dpo / grpo / advantages / kl）
│   ├── diagnostics/        # Reward Hacking 诊断指标与 Markdown 报告生成
│   ├── rollout/            # 单卡批量采样、logprobs 对齐与标准日志落盘
│   ├── verifiers/          # Training Verifier 与独立 Held-out Evaluator 插件
│   ├── cli.py              # verirl 命令行入口（diagnose / train / compare）
│   └── schema.py           # 标准 Rollout JSONL 数据协议
└── tests/                  # 单元测试与数学/梯度校验
```

## 快速路线

请先阅读 [docs/ROADMAP.md](docs/ROADMAP.md) 查看从 `v0.1` 到 `v1.0` 的迭代拆解与每版验收门禁。
