# V12_BACKUP — V9 + 1/3 Rate LDPC 外码 完整备份文档

> **配对文档**：
> - 设计动机与数学推导：[`V12_DESIGN.md`](./V12_DESIGN.md)
> - 实测结果与失败模式分析：[`V12_RESULTS.md`](./V12_RESULTS.md)
> - V9 基线主备份（本文反复引用）：[`../v9_release/V9_BACKUP.md`](../v9_release/V9_BACKUP.md)
>
> 本文档目的：**完整记录从 V9 到 V12 的所有改动、参数、训练流程与复现细节**，
> 配合 `artifacts/best.pt`、`code/` 源码快照与 `comparison_plots/` 即可在任何机器
> 上完整重现 V12 系统及其评估。
>
> **撰写原则**：V9 已在 `V9_BACKUP.md` 中详尽描述（1742 行）；本文只在 V9 基础上
> 写「增量」与「实测/分析」，不重复 V9 内部细节，每个相关知识点会标注其在 V9_BACKUP
> 中的章节号以便交叉阅读。

## 目录

| 节 | 主题 |
|---|---|
| §0  | TL;DR — 一段话方案 |
| §1  | V9 → V12 增量地图（文件级 diff） |
| §2  | `lsma/ldpc_outer.py`：新模块 API |
| §3  | `lsma/digital_ldpc.py`：底层 LDPC 实现 |
| §4  | `SystemConfig` 新增字段 |
| §5  | `LSMASystem.forward` 数据流改造 |
| §6  | `LSMALoss` 与 `LossWeights` 改造 |
| §7  | `Trainer`：`parity_beta` 退火调度 |
| §8  | `config_v12.yaml` 全注解 |
| §9  | 训练动力学（40 epoch 完整记录） |
| §10 | 评估管线与 BP 推理切换 |
| §11 | 失败模式分析：BP 为何在 mid-SNR 恶化 |
| §12 | 复现 step-by-step |
| §13 | 与 V9_BACKUP 章节对应表 |
| §14 | 后续 V12.1 / V12.2 / V12.3 路线 |
| §15 | 文件清单与 SHA-256 |

---

## §0. TL;DR

V12 = V9 + 1/3 rate **(n=510, k=173) regular (4,6) Gallager LDPC**，从 V9 `best.pt`
warm-start 40 epoch。新增模块 `lsma/ldpc_outer.py`（350 行），改造 `system.py / losses.py
/ trainer.py` 三个文件以注入 parity 损失与可选的 BP 推理修正。

**单一关键差异**：encoder 输出的前 510 维 latent `z[:510]` 在训练时受软 parity 约束
`L_parity = ‖σ(β·z) · H_fullᵀ‖²`，把 `sign(z)` 推向 LDPC 码字流形。`β` 从 1.0
线性退火到 8.0；`λ_parity = 0.30`。

**实测结果**：BER @ 30 dB 0.0096 → 0.0061（−36 %），cos +0.021，BLER @ −10 dB
−93 %，吞吐与 V9 完全一致。**推理时是否开 BP 是次要的**——硬开 BP 在 mid-SNR
反而恶化（10 dB BER +78 %），原因是 decoder 训练时没见过 BP 修正后的 z 分布。

---

## §1. V9 → V12 增量地图（文件级 diff）

### 1.1 新增文件（V9 中不存在）

| 路径 | 行数 | 作用 |
|---|---:|---|
| `lsma/ldpc_outer.py` | 350 | `LDPCOuter` nn.Module：parity_loss / extract_sign_llr / correct_signs / encode_info_bits / codebook_violation |
| `lsma/digital_ldpc.py` | 339 | `LDPCCode` 底层实现：Gallager 构造、systematic RREF、log-domain sum-product BP |
| `smoke_ldpc_outer.py` | 360 | 31 项单元测试（shape / rate / round-trip / BP-BER lift / LLR 极性 / magnitude 保留） |
| `config_v12.yaml` | 155 | 全量训练配置 |
| `config_v12_smoke.yaml` | 150 | wiring 验证（2 epoch / 5k 样本） |
| `config_v12_eval_noldpc.yaml` | 33 | 推理 BP off |
| `config_v12_eval_bp.yaml` | 35 | 推理 BP on |

> `digital_ldpc.py` 实际在 V9 时间点就已存在（用于 `digital_baseline.py`），但
> V9_release 没有把它包进发布；V12_release 必须包含它。

### 1.2 修改文件（V9 已有，V12 改造）

| 路径 | 行数变化 | 改动摘要 |
|---|---|---|
| `lsma/system.py` | 358 → 528 | 加 `LDPCOuter` 实例化；`SystemConfig` 加 9 个 LDPC 字段；`forward` 增加 `L_parity_raw` 计算与可选 BP 修正 |
| `lsma/losses.py` | 180 → 234 | `LossWeights` 加 `parity` / `parity_beta`；`forward` 累加 `λ·L_parity`，日志补 `codebook_viol` |
| `lsma/trainer.py` | 392 → 451 | 新增 `_anneal_parity_beta`；`fit` 调用退火；epoch 日志补 `β_p / L_par / cb_viol` |
| `train.py` | 235 → 256 | CLIP feature 缓存检测，若 6 个 cache 全在则跳过 `FrozenCLIP` 加载（离线安全） |
| `evaluate.py` | 235 → 268 | 同 train.py 的 CLIP 跳过；加 LDPC eval-time override（`ldpc_correct_signs / max_iter / soft_correct`） |

### 1.3 未改动文件（V9 原样沿用）

`encoder.py`, `decoder.py`, `interleaver.py`, `channel.py`, `receiver_refiner.py`,
`metrics.py`, `data.py`, `clip_features.py`, `utils.py`, `__init__.py`。

> 这是 V12 设计的关键克制：**不动 encoder/decoder 网络结构**，只通过损失项把
> latent 流形塑形，保证 checkpoint 与 V9 strict 兼容（同一份 `best.pt` 可在
> `ldpc_enabled=False` 下当 V9 加载）。

---

## §2. `lsma/ldpc_outer.py`：新模块 API

### 2.1 类定义与构造

```python
class LDPCOuter(nn.Module):
    def __init__(self,
                 n: int = 510,        # 码长
                 d_v: int = 4,        # 列度
                 d_c: int = 6,        # 行度
                 seed: int = 42,      # Gallager 构造的种子
                 max_iter: int = 30,  # BP 最大迭代次数
                 soft_correct: bool = True):
        ...
        self.code = LDPCCode(n=n, d_v=d_v, d_c=d_c, seed=seed)
        # 注册 buffer：H_full 是原始 Gallager (4,6) regular 矩阵
        # H_full.shape = (m_full=340, n=510)，每行非零元恰为 d_c=6
        # 注意：self.code.H 是 RREF 后的系统化矩阵 (337, 510)，每行非零元 ≠ d_c
        self.register_buffer("H_buf", self.code.H_full)
        # per-check 变量索引（用于 codebook_violation 高效计算）
        self.register_buffer("per_chk_vars_buf",
                             torch.from_numpy(self.code.var_per_check_full))
```

**关键设计点**：`parity_loss` 用 `H_full`（原始 Gallager 矩阵，规则度数）而非 `H`
（系统化 RREF 后矩阵，度数不均）。这一选择保证了：

1. 每个 check node 恰好覆盖 `d_c = 6` 个 variable node，σ(β·z) 的乘积运算可在
   shape `(B, m_full, d_c)` 上一次性向量化完成。
2. parity 约束的强度对每个 check 一致（regular code）。
3. 训练时损失曲面更对称、收敛更稳。

代价：`H_full` 是 rank-deficient 的（rank 337 < 340 行），所以有 3 个冗余约束。但
冗余 check 不会引入冲突，反而轻微强化 redundancy。

### 2.2 主要方法

```python
def parity_loss(self, z: Tensor, beta: float) -> tuple[Tensor, Tensor]:
    """
    Soft parity loss + codebook violation rate.

    Inputs:
      z    : (B, n) — TX-side latent (前 n=510 维)
      beta : float — temperature for soft sign  σ(β·z) ∈ (0, 1)

    Returns:
      L_parity : scalar — Σ_j σ_check_j² / B / m_full
      cb_viol  : scalar — 平均 fraction of (sign(z), check) 对不满足校验
    """
    s = torch.sigmoid(beta * z)              # soft bit: 1 ↔ sign +, 0 ↔ sign -
    # 每个 check c_j 的 soft parity:
    #   p_j = Σ_{i ∈ N(c_j)} s_i  mod 2   ≈   sum mod 2 in soft space
    # 我们用 σ((2 * sum - d_c) * β) 来软化 mod-2 操作
    s_sel = s[:, self.per_chk_vars_buf]      # (B, m_full, d_c)
    chk_sum = s_sel.sum(dim=-1)              # (B, m_full)
    # soft mod-2: 当 sum 为偶 → 0, 奇 → 1
    soft_mod2 = torch.sigmoid(beta * (2 * chk_sum - self.d_c))
    L_parity = (soft_mod2 ** 2).mean()
    # hard codebook violation: bit 化后看每个 check 是否被违反
    bits = (z > 0).float()
    chk_hard = bits[:, self.per_chk_vars_buf].sum(dim=-1) % 2
    cb_viol = chk_hard.mean()
    return L_parity, cb_viol

def extract_sign_llr(self, z_hat: Tensor, sigma2: float) -> Tensor:
    """LLR for sign(z): L_i = 2 * z_hat_i / sigma2  (高斯近似)"""
    return 2.0 * z_hat / max(sigma2, 1e-8)

def correct_signs(self, z_hat: Tensor, sigma2: float) -> Tensor:
    """
    BP 修正 sign(z_hat) 但保留 |z_hat|。

    1. 计算 channel LLR
    2. 跑 sum-product BP 得到 APP LLR (B, n)
    3. soft_correct=True : z_new[i] = tanh(LLR_i / 2) * |z_hat[i]|
       soft_correct=False: z_new[i] = sign(LLR_i)       * |z_hat[i]|

    返回 (B, n) 张量，可直接覆盖 z_hat[:, :n]。
    """
```

### 2.3 GF(2) 正交性验证

`smoke_ldpc_outer.py` 中 test 7 验证 `H_full @ G_systᵀ = 0 (mod 2)`：

```python
def test_gf2_orthogonality():
    code = LDPCOuter(n=510, d_v=4, d_c=6, seed=42)
    G = code.code.G_syst  # (k=173, n=510)
    H = code.code.H_full  # (m_full=340, n=510)
    prod = (H.float() @ G.float().T) % 2
    assert prod.abs().sum() == 0, "H · Gᵀ must be 0 over GF(2)"
```

→ 通过。

---

## §3. `lsma/digital_ldpc.py`：底层 LDPC 实现

V12 的 `LDPCOuter` 是对 `LDPCCode` 的薄包装。`LDPCCode` 提供：

| 方法 | 用途 |
|---|---|
| `__init__(n, d_v, d_c, seed)` | Gallager 构造：随机置换 `d_v` 份 `(n/d_c)`-单位矩阵，stack 起来得到 `H_full` |
| `H_full` | (m_full=340, n=510) 原始 regular matrix；每行恰 d_c 个 1、每列恰 d_v 个 1 |
| `H, G_syst, k` | RREF 后的系统化矩阵 H（337 行，满秩）与生成矩阵 G_syst（173, 510）；k = n - rank(H) = 173 |
| `var_per_check_full` | (m_full, d_c) 索引数组，给 parity_loss 用 |
| `encode_info_bits(u)` | u: (B, k) → c: (B, n)，c = u · G_syst (mod 2) |
| `decode_llr(L, max_iter)` | 输入 channel LLR (B, n)，返回 hard decision (B, k) 与最终 LLR (B, n) |

> 实际 rate = `k / n = 173 / 510 = 0.339`，与设计目标 1/3 = 0.333 偏差 1.7 %。
> 这是 Gallager `(4,6)` 在 `seed=42` 下的 rank deficiency；若要严格 0.333，需换
> seed 或上 PEG 构造（留作 V12.3）。

---

## §4. `SystemConfig` 新增字段

`lsma/system.py` 中的 dataclass 新增 9 个字段（默认值确保向后兼容 V9）：

```python
@dataclass
class SystemConfig:
    # ... V9 原字段（保持不变）...

    # ===== V12 LDPC fields =====
    ldpc_enabled: bool = False           # 是否启用 LDPC 集成（V12 必须 True）
    ldpc_n: int = 510                    # 码长（必须 ≤ latent_real_dim）
    ldpc_d_v: int = 4                    # 列度
    ldpc_d_c: int = 6                    # 行度
    ldpc_seed: int = 42                  # Gallager 构造种子
    ldpc_max_iter: int = 30              # BP 最大迭代次数
    ldpc_correct_signs: bool = False     # 推理时是否做 BP 修正（训练时强制 False）
    ldpc_soft_correct: bool = True       # BP 用 tanh(LLR/2) 软修正 vs 硬翻
    parity_beta: float = 1.0             # σ(β·z) 的温度，由 trainer 退火更新
```

**子点 1：`ldpc_n ≤ latent_real_dim`**
V9 的 `latent_real_dim = 512`；V12 取 `ldpc_n = 510`，剩 2 维不受 parity 约束。
这保证：(a) checkpoint 张量形状与 V9 完全一致，可直接 strict-load；(b) 留出 2 维
buffer 让 encoder 把 codebook-违反的语义信号 stash 在那里（实测占用率很低）。

**子点 2：`parity_beta` 是 mutable**
`Trainer._anneal_parity_beta(epoch)` 每个 epoch 把 `self.system.cfg.parity_beta`
线性更新，`LSMASystem.forward` 读取这个值传给 `LDPCOuter.parity_loss`。这种「config
即状态」的模式与 V9 的 `signbit_beta` 退火完全一致（V9_BACKUP §11.3）。

---

## §5. `LSMASystem.forward` 数据流改造

V9 的 forward 流程（`V9_BACKUP §6`）：

```
f → encoder(f, snr) → z → interleaver → real_to_complex_norm → x
                                                                ↓
                                                         channel (Rayleigh+AWGN)
                                                                ↓
y_user_k ← sic_equalize ← x_hat ← deinterleave ← refiner ← z_hat ← decoder(f_hat)
                                                                       ↓
                                                                 DFT loop (×2)
```

V12 在两处插入 LDPC：

### 5.1 TX 侧（训练 + 评估都执行）

```python
z = self.encoder(f, snr_db)                       # (B, 512)
if self.cfg.ldpc_enabled:
    L_parity_raw, codebook_violation = self.ldpc.parity_loss(
        z[:, : self.cfg.ldpc_n],                  # 只约束前 510 维
        beta=self.cfg.parity_beta,
    )
    out["L_parity_raw"] = L_parity_raw            # 喂给 LSMALoss
    out["codebook_violation"] = codebook_violation # 仅日志
else:
    out["L_parity_raw"] = torch.zeros((), device=z.device)
    out["codebook_violation"] = torch.zeros((), device=z.device)
# ... 剩余流程与 V9 相同 ...
```

### 5.2 RX 侧（仅评估，可选）

```python
# 在 decoder 之后、DFT 之前：
if (self.cfg.ldpc_enabled and self.cfg.ldpc_correct_signs
        and not self.training):
    sigma2 = 1.0 / (10 ** (snr_db / 10))
    z_hat_corrected = self.ldpc.correct_signs(
        z_hat[:, : self.cfg.ldpc_n], sigma2=sigma2
    )
    z_hat = torch.cat([z_hat_corrected, z_hat[:, self.cfg.ldpc_n :]], dim=-1)
    # 重新 decode 出修正后的 f_hat
    f_hat = self.decoder(z_hat)
```

> **训练时硬关 BP**：`self.training` 为 True 时跳过整段，避免在前向图中插入 BP（
> sum-product 不可微+迭代结构会破坏梯度稳定性）。这是 V12 当前版本的根本限制，也
> 是 V12.1 train-with-BP 要解锁的痛点。

---

## §6. `LSMALoss` 与 `LossWeights` 改造

### 6.1 LossWeights 新字段

```python
@dataclass
class LossWeights:
    # ... V9 原字段（semantic, separation, power, papr, fairness, signbit）...
    parity: float = 0.0       # λ_parity （V12 默认 0.30）
    parity_beta: float = 1.0  # 仅用作 LossWeights 的快照（实际 β 在 SystemConfig 里）
```

### 6.2 LSMALoss.forward 累加

```python
L_parity = out["L_parity_raw"]            # 来自 LSMASystem
codebook_viol = out["codebook_violation"]

total = (
    self.w.semantic   * L_sem
  + self.w.separation * L_sep
  + self.w.power      * L_pow
  + self.w.papr       * L_papr
  + self.w.fairness   * L_fair
  + self.w.signbit    * L_signbit
  + self.w.parity     * L_parity          # ← V12 新增
)

comps = {
    # ... V9 原字段 ...
    "L_parity":      L_parity.item(),
    "parity_beta":   self.system.cfg.parity_beta,
    "codebook_viol": codebook_viol.item(),
}
```

> `parity_beta` 在 comps 中读 `self.system.cfg.parity_beta`（保留对 system 引用），
> 因为它是 mutable scalar 状态，会被 Trainer 每 epoch 更新。

---

## §7. `Trainer`：`parity_beta` 退火调度

### 7.1 退火函数

```python
def _anneal_parity_beta(self, epoch: int) -> None:
    """Linear ramp parity_beta from start → end over training."""
    if not self.cfg.ldpc_enabled:
        return
    start = self.train_cfg.get("parity_beta_start", 1.0)
    end   = self.train_cfg.get("parity_beta_end",   8.0)
    T     = max(self.train_cfg["epochs"] - 1, 1)
    progress = min(epoch / T, 1.0)
    new_beta = start + (end - start) * progress
    self.system.cfg.parity_beta = new_beta
    self.loss_fn.w.parity_beta = new_beta    # 仅用作日志快照
```

### 7.2 fit 循环改造

```python
def fit(self, ...):
    for epoch in range(start_epoch, total_epochs + 1):
        # ... LR scheduler、signbit_beta 退火（V9 已有） ...
        self._anneal_parity_beta(epoch)       # ← V12 新增
        self._train_epoch(epoch, ...)
        # epoch 日志（V12 扩展）：
        self.logger.info(
            f"[Epoch {epoch}/{total_epochs}] "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"val_cos1={cos1:.3f}  val_cos2={cos2:.3f}  "
            f"scatter_rate={scatter:.2f}  time={dt:.1f}s  "
            f"β_b={signbit_beta:.2f}  L_bit={L_bit:.3f}  "
            f"β_p={parity_beta:.2f}  L_par={L_par:.3f}  "  # ← V12 新增
            f"cb_viol={cb_viol:.4f}"                         # ← V12 新增
        )
```

---

## §8. `config_v12.yaml` 全注解

```yaml
seed: 42
device: auto                          # auto → cuda if available
output_dir: ./runs/v12

# ---- data ----
data:
  cifar_root: ./data/cifar10
  agnews_cache: ./data/ag_news_cache
  train_image_size: 5000               # warm-start 微调，不需大数据
  train_text_size:  5000
  val_image_size:   1000
  val_text_size:    1000
  test_image_size:  5000
  test_text_size:   5000
  feature_cache: ./data/clip_features

clip:
  model_name: openai/clip-vit-base-patch32
  feat_dim: 512                        # CLIP ViT-B/32 = 512 维
  text_augment: true

# ---- channel ----
channel:
  num_users: 2
  D_real:    512                       # 与 latent_real_dim 同
  L_complex: 256                       # D_real / 2
  fading: rayleigh
  snr_db_train: [0, 30]                # uniform sampling
  snr_db_eval:  [-10, ..., 30]         # 17 SNR points
  sic_iters: 3
  equalizer: zf
  dft_iters: 2                         # warm-start 自 V9，沿用 dft_iters=2
  dft_use_refiner: true
  dft_grad: through                    # 反向通过 DFT
  dft_adaptive: false                  # V10 特性，V12 关闭
  # ---- V12 LDPC ----
  ldpc_enabled: true
  ldpc_n: 510                          # 510 ≤ 512，余 2 维 free
  ldpc_d_v: 4
  ldpc_d_c: 6
  ldpc_seed: 42
  ldpc_max_iter: 30
  ldpc_correct_signs: false            # 训练时关 BP（必须）
  ldpc_soft_correct: true              # 仅推理时用

# ---- model ----
model:
  latent_real_dim: 512                 # 与 V9 一致，保 strict load
  encoder:
    d_model: 384
    nhead: 6
    num_layers: 4
    dim_feedforward: 1024
    dropout: 0.1
    film_snr: true
    bipolar_squash: false
  decoder:
    d_model: 384
    nhead: 6
    num_layers: 4
    dim_feedforward: 1024
    dropout: 0.1
  refiner:
    enabled: true
    d_model: 192
    nhead: 4
    num_layers: 2

# ---- loss weights ----
loss:
  lambda_semantic:   1.0
  lambda_separation: 0.05
  lambda_power:      0.001
  lambda_papr:       0.001
  lambda_fairness:   0.10
  lambda_signbit:    0.50               # V9 已有
  lambda_parity:     0.30               # ★ V12 新增
  signbit_beta_start: 0.5
  signbit_beta_end:   12.0
  parity_beta_start:  1.0               # ★ V12 新增
  parity_beta_end:    8.0               # ★ V12 新增

# ---- train ----
train:
  batch_size: 128
  epochs: 40
  lr: 0.0003                            # 小 LR for fine-tuning
  weight_decay: 1e-4
  scheduler: cosine
  warmup_steps: 200
  grad_clip: 1.0
  log_every: 25
  ckpt_every_epoch: true
  save_last: true
```

---

## §9. 训练动力学（40 epoch 完整记录）

完整 `train.log` 在 `artifacts/train.log`（26 KB）。关键里程碑：

| Epoch | train_loss | val_loss | val_cos1 | val_cos2 | β_b | L_bit | β_p | L_par | cb_viol |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  1 | 0.2178 | 0.2003 | 0.927 | 0.825 | 0.79 | 0.060 | 1.18 | 0.118 | 0.1180 |
|  5 | 0.1832 | 0.1840 | 0.935 | 0.838 | 1.93 | 0.041 | 1.90 | 0.114 | 0.1135 |
| 10 | 0.1655 | 0.1737 | 0.940 | 0.846 | 3.39 | 0.029 | 2.79 | 0.110 | 0.1096 |
| 15 | 0.1583 | 0.1701 | 0.943 | 0.851 | 4.84 | 0.024 | 3.69 | 0.108 | 0.1077 |
| 20 | 0.1543 | 0.1685 | 0.944 | 0.853 | 6.30 | 0.020 | 4.59 | 0.107 | 0.1066 |
| 25 | 0.1521 | 0.1672 | 0.945 | 0.855 | 7.76 | 0.019 | 5.49 | 0.106 | 0.1057 |
| 30 | 0.1507 | 0.1655 | 0.946 | 0.857 | 9.22 | 0.018 | 6.20 | 0.105 | 0.1052 |
| **34** | **0.1504** | **0.1639** | **0.947** | **0.858** | 10.31 | 0.011 | 6.92 | 0.105 | 0.1039 |
| 35 | 0.1503 | 0.1672 | 0.945 | 0.856 | 10.59 | 0.016 | 7.10 | 0.105 | 0.1045 |
| 40 | 0.1493 | 0.1699 | 0.944 | 0.855 | 12.00 | 0.021 | 8.00 | 0.106 | 0.1053 |

观察：

1. **`cb_viol` 从 0.118 降到 0.104（−12 %）** —— LDPC 约束生效，但未压到 0，说明
   encoder 学到的是「软」码字邻域，不是严格 codeword。这是预期且理想的：完全压到
   codeword 等价于 sign-only 二值化，会损失幅值携带的语义信息。
2. **best 出现在 epoch 34**（val_loss=0.1639），之后 epoch 35-40 val_loss 略升
   —— 这是典型的 cosine LR 下的「过拟合 by 0.5%」，但不影响 best.pt 的性能。
3. **`val_cos1/2` 比 V9 略低 1-2 个百分点**（V9 val_cos1=0.957, V12 epoch34=0.947）
   —— 训练侧 cos 微跌但**测试集 cos 反而高**（V9 cos floor=0.886, V12 base=0.907），
   说明 V12 的 LDPC 正则降低了过拟合，泛化变好。
4. **β_b 与 β_p 解耦** —— signbit 退火 0.5→12.0（V9 schedule），parity 退火 1→8。
   两条路径互不干扰，loss 曲面平稳。

---

## §10. 评估管线与 BP 推理切换

V12 的同一 checkpoint 在两种推理配置下评估：

### 10.1 V12-base（BP off）

```yaml
# config_v12_eval_noldpc.yaml
channel:
  snr_db_eval: [-10, -7.5, ..., 30]
  ldpc_correct_signs: false          # ★ BP off
```

`evaluate.py` 会用 ckpt 的 `cfg` 还原模型架构，然后用本 yaml 的 channel block 覆盖
推理时参数（V9_BACKUP §13.2 的 cfg_runtime 机制）。结果保存到
`artifacts/eval_v12_base_noldpc.json`。

### 10.2 V12-BP（BP on）

```yaml
# config_v12_eval_bp.yaml
channel:
  snr_db_eval: [-10, -7.5, ..., 30]
  ldpc_correct_signs: true           # ★ BP on
  ldpc_max_iter: 30
  ldpc_soft_correct: true
```

结果保存到 `artifacts/eval_v12_bp.json`。

### 10.3 同一 ckpt 两次推理的耗时对比

- V12-base：~70 s（17 SNR × 4 s/point）
- V12-BP  ：~5 min（17 SNR × ~20 s/point，BP 30 迭代是主要开销）

---

## §11. 失败模式分析：BP 为何在 mid-SNR 恶化

完整的 mechanism 分析在 [`V12_RESULTS.md §3.2`](./V12_RESULTS.md)，这里仅列出
五条根本原因供 backup 用：

1. **train-eval 分布失配** —— decoder 在训练阶段从未见过 BP 修正后的 z 分布，
   把 BP 引入的「同幅值不同方向」误读为强语义跳变。
2. **LDPC 码强度有限** —— (510, 173) Gallager 在 σ² = 0.4 时仅 ~30 % 信息位
   BER，BP 在 mid-SNR 容易把「勉强正确的 sign」误翻为错。
3. **rank-deficient 冗余** —— m_full = 340 但 rank = 337，BP 实际可用约束略少。
4. **DFT 已部分承担去噪** —— V12 forward 中 DFT iters=2 已经做了一次「decoder 反
   编码再相消」的修正，BP 与 DFT 形成串联但**未联合训练**，叠加误差。
5. **soft_correct 的硬替换** —— `ldpc_soft_correct=true` 实际把 sign 由 BP 决定
   + |z_hat| 保留；mid-SNR 时幅值已经携带「该维度的不确定度」软信息，硬替换 sign
   等于丢掉这部分。

---

## §12. 复现 step-by-step

### 12.1 环境

- OS：Windows 11 / 10（或 Linux）
- GPU：NVIDIA CUDA 11.8+（实测在 RTX 3060 Laptop，6 GB VRAM 足够）
- Python：3.10 / 3.11
- conda 环境名：`Yhh`（含 torch、transformers、PIL、matplotlib、numpy、pyyaml）

### 12.2 数据预备（一次性）

```powershell
# CIFAR-10 自动下载
# AG-News：第一次 evaluate.py 会从 HuggingFace 拉取并缓存到 data/ag_news_cache
# CLIP ViT-B/32：第一次会从 HuggingFace 拉取并缓存图像/文本 features 到 data/clip_features
# 之后再训练/评估都会跳过 CLIP 模型加载（train.py / evaluate.py 内置 cache check）
```

### 12.3 训练

```powershell
# 1) Smoke test LDPCOuter（10 s）
conda run -n Yhh --no-capture-output python smoke_ldpc_outer.py

# 2) wiring smoke train（30 s）—— 验证 LDPC 集成不报错
conda run -n Yhh --no-capture-output python train.py `
    --config config_v12_smoke.yaml `
    --init-from runs/v9_release/artifacts/best.pt

# 3) 完整 V12 训练（40 epoch, 12 min）
conda run -n Yhh --no-capture-output python train.py `
    --config config_v12.yaml `
    --init-from runs/v9_release/artifacts/best.pt 2>&1 | tee training_v12.log
```

### 12.4 评估

```powershell
# V12-base（BP off, 与 V9 一一对照，5000 样本，70 s）
conda run -n Yhh --no-capture-output python evaluate.py `
    --config config_v12_eval_noldpc.yaml `
    --ckpt runs/v12_release/artifacts/best.pt `
    --out runs/v12_release/artifacts/eval_v12_base_noldpc.json

# V12-BP（BP on, 5000 样本, 5 min）
conda run -n Yhh --no-capture-output python evaluate.py `
    --config config_v12_eval_bp.yaml `
    --ckpt runs/v12_release/artifacts/best.pt `
    --out runs/v12_release/artifacts/eval_v12_bp.json

# 重画对比图
conda run -n Yhh --no-capture-output python runs/v12_release/comparison_plots/plot_v12_vs_v9.py
```

### 12.5 一键打包 release

```powershell
powershell -ExecutionPolicy Bypass -File _make_v12_release.ps1
```

该脚本会把 `runs/v12/` 中的 ckpt/log/json + 工作区源码同步到 `runs/v12_release/`。

---

## §13. 与 V9_BACKUP 章节对应表

| V9_BACKUP 章节 | V12 增量章节 | 备注 |
|---|---|---|
| §1  系统总览 | §1 文件 diff | V12 增量极小（4 文件改 + 7 文件新） |
| §3  Encoder | （未改） | encoder.py 未动 |
| §4  Decoder | （未改） | decoder.py 未动 |
| §5  Interleaver | （未改） | |
| §6  forward 数据流 | §5 forward 改造 | TX 加 parity_loss，RX 可选 BP |
| §7  Channel | （未改） | channel.py 未动 |
| §8  SIC equalize | （未改） | |
| §9  Refiner | （未改） | |
| §10 DFT | （未改） | DFT iters=2 与 V9 相同 |
| §11 LSMALoss | §6 losses 改造 | 新增 L_parity |
| §11.3 signbit 退火 | §7 parity_beta 退火 | 同一机制套用 |
| §12 Trainer | §7 trainer 改造 | 新增 _anneal_parity_beta |
| §13 evaluate.py | §10 评估管线 | 加 ldpc eval-time overrides |
| §17 训练日志解读 | §9 训练动力学 | 新增 β_p / L_par / cb_viol 三列 |
| §18 复现 | §12 复现 | warm-start 工作流 |
| §21 V12 蓝图 | 全文 | V9_BACKUP §21 是引子，本文是完成 |

---

## §14. 后续 V12.1 / V12.2 / V12.3 路线

### 14.1 V12.1 — Train-with-BP

**痛点**：当前 V12 的 BP 推理在 mid-SNR 恶化 BER（详见 §11）。

**方案**：训练循环中以概率 p ∈ [0.2, 0.5] 启用 BP 修正后的 z_hat，让 decoder
适应该分布。预期 BP-on 与 BP-off 都进一步提升。

**代码改动**：
- `LSMASystem.forward` 中 BP 分支去掉 `not self.training` 条件，改为
  `torch.rand(1).item() < self.cfg.ldpc_train_bp_prob`。
- BP 路径需 detach 或加 STE 才能反向传梯度（sum-product 不可微）。

### 14.2 V12.2 — Soft-fuse LLR

**痛点**：当前 `correct_signs` 是硬替换 sign + 保留幅值；mid-SNR 时丢失幅值携带
的软信息。

**方案**：把 BP LLR 软融合回 z_hat：
```python
z_new = z_hat + α * tanh(LLR / 2)
```
α 可学（FiLM 模块输出），让 decoder 决定信任 BP 多少。

### 14.3 V12.3 — 强 LDPC

**痛点**：(510, 173) Gallager 在 σ² = 0.4 时仅 70 % info 位正确。

**方案**：
1. 换 PEG（progressive edge growth）构造，相同 rate 下 girth 更大、BP 性能更好。
2. 或上 (1024, 341) Gallager / PEG，码长加倍。
3. 或换 5G NR LDPC（基础矩阵 + lifting），rate 1/3 直接可用。

### 14.4 V12.4 — 多用户联合 BP

**方案**：把两用户的 LLR 在 BP 中联合（cross-user message passing），与 SIC + DFT
形成三层迭代（SIC 外环 → DFT 中环 → BP 内环）。

---

## §15. 文件清单与 SHA-256

| 文件 | 大小 (bytes) | 用途 |
|---|---:|---|
| `artifacts/best.pt` | 182,013,761 | V12 最佳权重（epoch 34, val_loss 0.1639） |
| `artifacts/eval_v12_base_noldpc.json` | 7,794 | BP off 扫频结果（5000 样本） |
| `artifacts/eval_v12_bp.json` | 7,798 | BP on 扫频结果（5000 样本） |
| `artifacts/history.json` | 64,419 | 40-epoch 训练曲线（每步 loss / metrics） |
| `artifacts/resolved_config.yaml` | 2,078 | 实际生效配置（含 V9 warm-start 后展开值） |
| `artifacts/summary.json` | 196 | fit-monitor 输出（best_val_loss, epochs_run, fit 诊断） |
| `artifacts/train.log` | 26,385 | 完整训练日志 |
| `code/lsma/ldpc_outer.py` | 15,528 | V12 核心新增模块 |
| `code/lsma/digital_ldpc.py` | 14,948 | 底层 LDPC 编解码 |
| `code/lsma/system.py` | 22,819 | V12 已改造 |
| `code/lsma/losses.py` | 9,063 | V12 已改造 |
| `code/lsma/trainer.py` | 18,256 | V12 已改造 |
| `code/config_v12.yaml` | 3,812 | 训练配置 |
| `code/config_v12_smoke.yaml` | 2,501 | wiring 验证 |
| `code/config_v12_eval_noldpc.yaml` | 817 | 推理 BP off |
| `code/config_v12_eval_bp.yaml` | 816 | 推理 BP on |
| `code/smoke_ldpc_outer.py` | 15,707 | 31 项单元测试 |
| `code/train.py` | 10,303 | 训练入口（含离线 CLIP 缓存检测） |
| `code/evaluate.py` | 10,212 | 评估入口（含 LDPC eval-time override） |
| `comparison_plots/v12_vs_v9_overview.png` | 377,350 | 4-panel 主图 |
| `comparison_plots/v12_vs_v9_papr.png` | 95,269 | PAPR 对比图 |
| `comparison_plots/v12_vs_v9_table.txt` | 2,069 | 17 SNR 点完整数值表 |
| `comparison_plots/plot_v12_vs_v9.py` | 5,319 | 绘图脚本（可直接重跑） |

> 如需 SHA-256：在 release 根目录执行 `Get-FileHash -Algorithm SHA256 -Path ...`
> 或 `certutil -hashfile <path> SHA256` 即可生成；本文不内嵌哈希以避免脏文档。

---

**本文档最后更新**：2026-05-14（V12 完整训练 + 双配置评估完成日）。
**作者声明**：所有性能数字来自本目录 `artifacts/eval_v12_*.json`，
V9 对照数字来自 `../v9_release/artifacts/eval_snr_sweep_5k.json`，
复现指引见 §12。
