# encode.rs — 编码管道

**源文件**: `turbovec/src/encode.rs` (395 行)

## 职责

将原始 f32 向量经过**归一化→旋转→TQ+校准→量化→打包→缩放**的完整管道，输出紧凑的位平面编码和每向量重归一化标量。

---

## 入口函数

```rust
pub fn encode(
    vectors: &[f32],      // 展平为 n*dim 的一维数组
    n: usize,             // 向量数量
    dim: usize,           // 维度
    rotation: &[f32],     // 预计算的旋转矩阵
    boundaries: &[f32],   // Lloyd-Max 量化分界
    centroids: &[f32],    // Lloyd-Max 质心
    bit_width: usize,     // 量化位数
    existing_calibration: Option<(&[f32], &[f32])>, // 可选的 TQ+ 校准(复用前次)
) -> (Vec<u8>, Vec<f32>, Vec<f32>, Vec<f32>)
//   packed   scales   shift    scale_tq
```

---

## 编码管道 6 步

### Step 1: 归一化 (Normalize)

```rust
norms[i] = ||v_i||_2
unit[i] = v_i / norm
```

使用 Rayon 并行，NEON 加速（aarch64 下用 NEON 指令计算平方和+sqrt），x86 下用标量 fallback。

### Step 2: 随机旋转 (Rotate)

```rust
rotated = unit_mat @ R^T    // ndarray FAER/BLAS 矩阵乘法
```

使用 ndarray + BLAS 加速的矩阵乘法，将单位向量投影到旋转后的坐标空间。

### Step 3: TQ+ 每坐标校准 (Calibrate)

```rust
// 拟合 (首次 add) 或复用 (后续 add)
(shift, scale_tq) = compute_tqplus_calibration(rotated, n, dim)

// 应用到旋转后的值
rotated_calib[d] = (rotated[d] + shift[d]) * scale_tq[d]
```

详见下方 [TQ+ 校准详解](#tq-校准详解)。

### Step 4: 量化 + 打包 + 标量计算 (Fused)

```
fused_quantize_scale_pack(rot_orig, rot_calib, ...)
```

这三个操作被融合为一个函数，避免多次遍历数据：

**4a. 量化**: 将经过校准的浮点值与 boundaries 比较，得到 0 ~ 2^bits-1 的码字
**4b. 打包**: 将码字按 bit-plane 格式写入 packed buffer
**4c. 标量计算**: 对重建的质心向量计算 `⟨u_rot[i], x̂_orig[i]⟩`，然后 `scales[i] = ||v|| / inner`

### Step 5: 长度重归一化标量

```
scales[i] = norm[i] / ⟨u_rot[i], x̂_orig[i]⟩
```

量化后的重建向量长度偏小，直接用 `⟨x̂, q_rot⟩` 估计 `⟨v, q⟩` 会系统性低估。存储 `||v|| / ⟨u, x̂⟩`，搜索时乘以估算值，得到**无偏**内积估计。

---

## TQ+ 校准详解

### 动机

随机旋转保证坐标边缘分布*渐近*于 Beta，但有限维度下每个坐标的实际分位数可能偏离理论值。直接用固定 codebook 量化会引入系统误差。

### 算法

```rust
fn compute_tqplus_calibration(rotated, n, dim) -> (shift, scale)
```

1. **样本量检查**: n < 1000 时退回 identity (shift=0, scale=1)
2. **理论分位数**: 从 Beta((dim-1)/2, (dim-1)/2) 计算 5% 和 95% 分位数
3. **经验分位数**: 对每个维度 d，收集所有向量在该坐标的值，排序后取 5%/95% 分位数
4. **拟合线性变换**:
   ```
   scale[d] = (qc_95 - qc_05) / (qe_95[d] - qe_05[d])
   shift[d] = qc_05 / scale[d] - qe_05[d]
   ```
   使得 `scale * (x + shift)` 将经验分位数恰好映射到理论分位数
5. **退化处理**: 经验区间 < 1e-6 时跳过该坐标（保持 identity）

### 冻结策略

首次 `add` 拟合后，`shift` 和 `scale_tq` 被存储在 `TurboQuantIndex` 中，后续 `add` 通过 `existing_calibration` 参数传入，保证所有向量使用同一套校准。

---

## 架构相关实现

### aarch64 (NEON) 版本

- `simd_norm`: 使用 `vfmaq_f32` 累加平方和，`vaddvq_f32` 横向求和
- `simd_scale`: 使用 `vmulq_f32` 向量缩放
- `fused_quantize_scale_pack`: 
  - 8 维一组用 NEON 向量比较 counting 得到码字
  - 同时重建原始空间的质心值计算内积
  - 位平面打包用 `vand_u8` + `vcgt_u8` + `vaddv_u8`

### 非 aarch64 版本 (fallback)

纯标量实现，逐个坐标比较、计数、累加。

---

## 内存布局

编码过程中的中间数组：
- `norms`: n * 4 B
- `unit_flat`: n * dim * 4 B
- `rotated`: n * dim * 4 B (旋转结果)
- `rotated_calib`: n * dim * 4 B (校准后，用于量化路径)
- `packed`: n * dim * bit_width / 8 B (最终输出)

对于 100K 向量、dim=1536 的情况，峰值内存约 `4 * 100K * 1536 * 4B ≈ 2.5 GB`。这是一次性编码的开销，编码完成后中间数据即被释放。
