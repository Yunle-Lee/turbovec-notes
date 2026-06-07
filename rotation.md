# rotation.rs — 随机正交旋转矩阵

**源文件**: `turbovec/src/rotation.rs` (51 行)

## 职责

生成确定性的 `dim × dim` 随机正交矩阵，用于将任意分布的单位向量变换为坐标独立服从已知 Beta 分布的形式。

## 算法

1. **生成随机高斯矩阵**: 用 `ChaCha8Rng` + seed=42 生成 `dim × dim` 的 `N(0,1)` 矩阵（f64 精度）

2. **QR 分解**: 使用 `faer` 库的非主元 QR 分解获取正交矩阵 Q

3. **符号修正**: 确保 `diag(R) ≥ 0`，通过将 Q 的对应列乘以 sign

4. **转换为 row-major f32**: 输出展平的一维数组 `[dim * dim]`

## 确定性保证

- 固定 seed = 42，固定 `ChaCha8Rng`
- 非主元 QR（无列交换），确保可复现
- 同样的 (seed, dim) 总是产生相同的旋转矩阵

## 依赖

- `faer`: 纯 Rust 线性代数库，提供 QR 分解
- `rand` + `rand_chacha`: 确定性的随机数生成器
- `rand_distr`: StandardNormal 分布采样
