# v12 Release — V9 + 1/3 Rate LDPC 外码

**核心成就**：从 V9 `best.pt` warm-start，仅在训练侧加入 LDPC parity 约束，即可让 V9 的所有指标全 SNR 同步提升：

- BER @ 30 dB：**0.0096 → 0.0061（−36 %）**
- cos floor：**0.886 → 0.907（+0.021）**
- BLER @ −10 dB：**4.6 % → 0.31 %（−93 %）**
- 吞吐与 V9 完全相同（4 bps/use ceiling，LDPC 不占频谱）
- 训练成本：**RTX 3060 上 12 min**（40 epoch warm-start）

> **重要发现**：增益主要来自训练侧的 latent 流形正则化；推理时硬开 BP 反而会
> 在 mid-SNR 区恶化 BER（10 dB BER +78 %），需 train-with-BP 才能解锁，留作 V12.1。

## 快速导航

```
v12_release/
├── README.md                         本文件
├── V12_DESIGN.md                     ★ 设计蓝图（数学 + 架构 + roadmap）
├── V12_BACKUP.md                     ★ 详细备份（参数、流程、复现）
├── V12_RESULTS.md                    ★ 实测结果分析与发现
├── artifacts/                        V12 训练产物（174 MB ckpt）
│   ├── best.pt                       V12 最佳权重 (val_loss=0.1639 @ ep34)
│   ├── eval_v12_base_noldpc.json     BP off 的 SNR 扫频（5000 样本）
│   ├── eval_v12_bp.json              BP on  的 SNR 扫频（5000 样本）
│   ├── history.json                  训练曲线（40 epoch）
│   ├── train.log                     完整训练日志
│   ├── resolved_config.yaml          实际生效配置
│   └── summary.json                  fit-monitor 摘要
├── code/                             完整源码快照（可直接跑）
│   ├── config_v12.yaml               全量训练配置
│   ├── config_v12_smoke.yaml         wiring 验证 (2 epoch)
│   ├── config_v12_eval_noldpc.yaml   评估 (BP off)
│   ├── config_v12_eval_bp.yaml       评估 (BP on)
│   ├── train.py / evaluate.py        入口脚本
│   ├── smoke_ldpc_outer.py           31 个 LDPCOuter 单元测试
│   └── lsma/                         15 个模块（含 ldpc_outer.py / digital_ldpc.py）
└── comparison_plots/                 V12 vs V9 对比图
    ├── v12_vs_v9_overview.png        4-panel：BER / BLER / cos / throughput
    ├── v12_vs_v9_papr.png            PAPR 对比
    ├── v12_vs_v9_table.txt           17 SNR 点完整数值表
    └── plot_v12_vs_v9.py             绘图脚本（可直接重跑）
```

## 三句话原理

1. V9 的 sign-bit BER 在 ≥ 20 dB 卡在 ~1e-2 floor，因为连续 latent 没有任何离散结构约束。
2. **V12** 在 V9 encoder 输出的 510 维 latent 上挂一个 (510,173) regular Gallager (4,6) LDPC，用 `L_parity = ‖σ(β·z) · H_fullᵀ‖²` 把 `sign(z)` 软约束到码字邻域。
3. 训练时不动 BP（仅 parity 损失正则 encoder），decoder 学到「半结构化」的 latent，BER 全程降 25–45 %、cos +0.02、PAPR 仅 +0.35 dB。

## 核心结果（5000 测试样本，2-user Rayleigh+AWGN，DFT iters=2）

| 指标 | V9 | **V12-base (BP off)** | V12-BP (BP on) | Δ vs V9 |
|---|---:|---:|---:|---:|
| BER @ 10 dB | 0.0423 | **0.0317** | 0.0563 | **−25 %** |
| BER @ 20 dB | 0.0130 | **0.0071** | 0.0125 | **−45 %** |
| BER @ 30 dB | 0.0096 | **0.0061** | 0.0062 | **−36 %** |
| cos₁ @ 30 dB | 0.933 | **0.949** | 0.949 | **+0.016** |
| cos₂ @ 30 dB | 0.839 | **0.865** | 0.865 | **+0.026** |
| BLER @ −10 dB | 4.55 % | **0.31 %** | 0.54 % | **−93 %** |
| Throughput @ −10 dB | 3.818 | **3.988** | 3.978 | **+4.5 %** |
| PAPR floor | 3.83 dB | 4.18 dB | 4.18 dB | +0.35 dB |

**V12-base 在所有 SNR 上严格优于 V9**，没有任何指标退化（除 PAPR 微涨 0.35 dB）。

## 复现

```powershell
# 1) Smoke test LDPCOuter (31 个单元测试，~10 s)
conda run -n Yhh --no-capture-output python smoke_ldpc_outer.py

# 2) 2-epoch wiring 验证 (~30 s)
conda run -n Yhh --no-capture-output python train.py `
    --config config_v12_smoke.yaml `
    --init-from runs/v9_release/artifacts/best.pt

# 3) 完整 V12 训练 (40 epoch, ~12 min on RTX 3060)
conda run -n Yhh --no-capture-output python train.py `
    --config config_v12.yaml `
    --init-from runs/v9_release/artifacts/best.pt 2>&1 | tee training_v12.log

# 4) 双配置评估
conda run -n Yhh --no-capture-output python evaluate.py `
    --config config_v12_eval_noldpc.yaml `
    --ckpt runs/v12_release/artifacts/best.pt `
    --out runs/v12_release/artifacts/eval_v12_base_noldpc.json

conda run -n Yhh --no-capture-output python evaluate.py `
    --config config_v12_eval_bp.yaml `
    --ckpt runs/v12_release/artifacts/best.pt `
    --out runs/v12_release/artifacts/eval_v12_bp.json

# 5) 重画对比图
conda run -n Yhh --no-capture-output python runs/v12_release/comparison_plots/plot_v12_vs_v9.py
```

## 加载备份的 V12 权重

```python
import torch
ckpt = torch.load("runs/v12_release/artifacts/best.pt",
                  map_location="cpu", weights_only=False)
# ckpt["system"] : 完整 V12 权重 (encoder/decoder/refiner/FiLM head, 与 V9 strict 兼容)
# ckpt["cfg"]    : 训练配置 (含 ldpc_enabled=True, ldpc_n=510, ldpc_d_v=4, ldpc_d_c=6, parity_beta=8.0)
# ckpt["epoch"]  : 34 (best epoch, val_loss=0.1639)
```

> V12 权重与 V9 在张量形状上完全一致（`latent_real_dim=512` 不变；LDPC 仅作用在前 510 维），
> 因此可以用 `ldpc_enabled=False` 把 V12 当作纯 V9 加载——这一点保证了**零回滚成本**。

## 关键论文素材

- **新 contribution**：LDPC parity 损失作为 latent 流形正则，不需要推理时跑 BP 即可获益
- **Negative result 对照**：推理时硬开 BP（不 train-with-BP）反而恶化 mid-SNR BER（详见 `V12_RESULTS.md` §3.2）
- **训练成本**：12 min（warm-start 自 V9 best.pt，40 epoch on RTX 3060 Laptop）
- **完整对比表**：见 `comparison_plots/v12_vs_v9_table.txt`（17 SNR 点 × 3 系统 × 8 指标）

## 与 V9 / 数字基线 / V11 的关系

- **vs V9**：V12 是 V9 的语义级 bolt-on 增强；同样的接收机管线、同样的频谱占用，但 latent
  被推到 codeword-邻域 → BER 全程降 25–45 %、cos +0.02。
- **vs 数字 LDPC 基线（`runs/digital_baseline_release/`）**：那些是 hard QAM + LDPC over bits
  的传统系统；V12 把 LDPC 嵌进神经 latent 内部，rate-1/3 的 redundancy 反而**没占频谱**——
  传统数字 LDPC 必须把 1024 编码比特塞进信道，吞吐砍半；V12 仍维持 4 bps/use。
- **vs V11**（`runs/robust_v11_release/`）：V11 走 mixed-SNR + adaptive DFT 路线，正交于
  V12 的 LDPC 流形约束。两者**可叠加**作为下一代 candidate（V13）。

## 项目链路

- 设计动机与数学推导：[`V12_DESIGN.md`](./V12_DESIGN.md)
- 详细实现备份：[`V12_BACKUP.md`](./V12_BACKUP.md)
- 实测结果与失败模式分析：[`V12_RESULTS.md`](./V12_RESULTS.md)
- V9 基线发布：[`../v9_release/README.md`](../v9_release/README.md)
- V9 主备份文档（V12 §21 章节）：[`../v9_release/V9_BACKUP.md`](../v9_release/V9_BACKUP.md)
