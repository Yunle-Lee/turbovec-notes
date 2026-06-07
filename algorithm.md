# algorithm.md — TurboQuant 算法详解

> 基于论文: [TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate](https://arxiv.org/abs/2504.19874) (ICLR 2026)

## 1. 问题定义

给定高维向量 `v ∈ R^d`，我们希望用极少位数（2-4 bit/坐标）进行标量量化，使得用量化表示进行最近邻搜索时召回率损失最小。

关键约束: **数据无关 (data-oblivious)** — 量化器不需要预先训练 codebook，可以对任意新增向量即时处理。

## 2. 核心洞察: 随机旋转使坐标分布已知

### 2.1 几何观察

一个 d 维单位向量 `u` 位于超球面 `S^{d-1}` 上。对 `u` 应用随机正交旋转 `R` 后：

```
u_rot = R · u
```

旋转后的坐标 `(u_rot)_1, ..., (u_rot)_d` 独立同分布于：

```
(u_rot)_i ~ Beta((d-1)/2, (d-1)/2)  在定义域 [-1, 1] 上
```

### 2.2 为什么是 Beta 分布

- 单位向量约束：`∑ u_i² = 1`
- 球面上的均匀分布投影到任意固定坐标轴后，坐标值的边际分布为 Beta
- 高维时 Beta 趋近于 `N(0, 1/d)`

### 2.3 实践中的证明

```rust
// rotation.rs
let g = ChaCha8Rng(seed=42).sample(N(0,1))  // 随机高斯矩阵
let Q = g.qr().Q  // 正交化
let u_rot = u @ Q.T
// 此时 u_rot 的每个坐标分布是 (近似) Beta((d-1)/2, (d-1)/2)
```

## 3. Lloyd-Max 标量量化

### 3.1 为什么用 Lloyd-Max

既然坐标分布完全已知（Beta(α,α)），可以**预先计算理论最优的量化区间和代表值**，而非从数据中学习。

### 3.2 算法

目标: 对已知分布 f(x) 寻找使均方误差最小的量化器

```
最小化: E[(X - Q(X))²]
其中: Q(x) = centroid[code(x)]
     code(x) = argmin_i |x - centroid[i]|
```

交替优化（Lloyd 迭代）：
1. 固定质心 → 边界 = 相邻质心中点
2. 固定边界 → 质心 = 区间条件期望 E[X | lo < X < hi]

```rust
// codebook.rs
for _ in 0..200 {
    boundaries[i] = (centroids[i] + centroids[i+1]) / 2
    for each interval [lo, hi]:
        prob = CDF(hi) - CDF(lo)
        mean = ∫ x·pdf(x) dx / prob  // 自适应 Simpson 积分
        centroids[i] = mean
    if max(|centroids_new - centroids_old|) < 1e-12: break
}
```

### 3.3 量化级数

| bit_width | 级数 | 分界数 | 字节/坐标 |
|-----------|------|--------|-----------|
| 2 | 4 | 3 | 0.25 |
| 3 | 8 | 7 | 0.375 |
| 4 | 16 | 15 | 0.5 |

## 4. TQ+: 每坐标校准

### 4.1 问题

随机旋转保证坐标分布**渐近**于 Beta，但在有限维度下（尤其 d < 1000），单个坐标的经验分布可能偏离理论值。

### 4.2 解决方案

为每个坐标拟合 2 个参数：

```
u_calibrated[d] = (u_rot[d] + shift[d]) * scale[d]
```

使得经验 5%/95% 分位数映射到理论分位数：

```
qc_05 = (2·Beta_CDF⁻¹(0.05) - 1)
qc_95 = (2·Beta_CDF⁻¹(0.95) - 1)

scale[d] = (qc_95 - qc_05) / (empirical_95[d] - empirical_05[d])
shift[d] = qc_05 / scale[d] - empirical_05[d]
```

### 4.3 校准生命周期

```
首次 add(N ≥ 1000)
  → 拟合 (shift, scale)
  → 冻结存入 TurboQuantIndex
  → 应用到所有已写和未来将写的向量

后续 add(N ≥ 0)
  → 复用已冻结的校准参数
  → 不重新拟合
```

## 5. 搜索: 内积估算

### 5.1 量化内积

搜索时将查询向量旋转到同一空间：

```
⟨v, q⟩ ≈ scale_v · Σ_d centroids[code_v[d]] · q_rot[d]
```

其中 `scale_v = ||v|| / ⟨u_rot, x̂⟩` 是长度重归一化标量。

### 5.2 无偏性证明 (简述)

量化器 `Q(x)` 的重建向量 `x̂` 满足 `E[⟨u, x̂⟩] < 1`（系统性低估）。存储 `scale = ||v|| / ⟨u, x̂⟩`，搜索时：

```
E[scale · ⟨x̂, q_rot⟩] = E[||v|| / ⟨u, x̂⟩ · ⟨x̂, q_rot⟩]
                       → ||v|| · ⟨u, q_rot⟩  (大数定律)
                       = ⟨v, q⟩
```

使估计量**无偏**。

### 5.3 TQ+ 逆校准

查询侧也需要应用逆校准以匹配编码时的坐标系：

```
q_calib[d] = q_rot[d] / scale_tq[d]  (在 LUT 构建时)
bias = Σ_d q_rot[d] · shift[d]       (附加项)
```

## 6. SIMD 高效实现

### 6.1 Nibble LUT 查表

对 4-bit 量化，每个字节包含 2 个码字（各 4 bit = 2 个 nibble）。每个字节组对应 `codes_per_byte` 个原始坐标，构建 16 项的 LUT：

```
LUT[code_byte] = Σ_coords_in_group q_rot[coord] · centroid[code]
```

SIMD 内核用单条指令完成 16/32/64 个向量的并行查表。

### 6.2 分层累加

```
u8 LUT values (max 127)
  → widen to u16 accumulator
  → flush every 256 byte-groups
    → scale × f32
    → fmadd into f32 accumulator
→ × vec_scales
→ heap top-k
```

### 6.3 过滤搜索优化

```
for each 32-vector block:
    if !block_has_allowed(mask, block_idx):
        BLOCKS_SKIPPED_BY_MASK++
        continue  // 整个块跳过
    // SIMD 计算...
    // heap 插入时检查单个向量是否允许
```

选择性过滤（<1% 向量被允许）时，大部分块的 SIMD 计算被短路。

## 7. 与 FAISS 的关键差异

| 维度 | TurboQuant | FAISS IndexPQ |
|------|-----------|---------------|
| 训练 | 无（数学推导 codebook） | 需要 k-means++ |
| Codebook | Lloyd-Max on Beta 分布 | k-means on 训练数据 |
| 坐标间依赖 | 独立标量量化 | PQ 子向量共享 codebook |
| 在线写入 | ✓ 天然支持 | ✗ 需要重建 |
| 压缩比 | 16x (4-bit) / 32x (2-bit) | 可配置 |
| x86 速度 | 匹配或略优于 FastScan | 基准 |
| ARM 速度 | 快 12-20% | 基准 |
