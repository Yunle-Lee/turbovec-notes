# lib.rs — TurboQuantIndex 主结构

**源文件**: `turbovec/src/lib.rs` (852 行)

## 职责

`TurboQuantIndex` 是 turbovec 的核心数据结构，负责向量索引的 **存储、编码、搜索和持久化**。它本身不包含编码/搜索的具体算法逻辑，而是协调各个子模块。

---

## 关键常量

```rust
const ROTATION_SEED: u64 = 42;   // 随机旋转矩阵的确定性种子
const BLOCK: usize = 32;         // SIMD 处理的向量块大小
const FLUSH_EVERY: usize = 256;  // u16 累加器刷新的字节组间隔
const MAX_INPUT_MAGNITUDE: f32 = 1e16; // 输入值的最大允许幅值
```

`BLOCK=32` 配合 SIMD 寄存器宽度（AVX-512 可以同时处理 32×float32），`FLUSH_EVERY=256` 保证每 256 次字节组累加后刷新到 f32，防止 u16 溢出（32767）。

---

## 数据结构

```rust
pub struct TurboQuantIndex {
    dim: Option<usize>,           // 向量维度 (初始化后不可变)
    bit_width: usize,             // 量化位数: 2, 3, 4
    n_vectors: usize,             // 当前索引中的向量数量
    packed_codes: Vec<u8>,        // 位平面打包的量化码
    scales: Vec<f32>,             // 每个向量的长度重归一化标量

    // TQ+ 校准参数 (首次 add 后冻结)
    tqplus_shift: Vec<f32>,       // 每坐标偏移
    tqplus_scale: Vec<f32>,       // 每坐标缩放

    // 线程安全惰性缓存 (OnceLock)
    rotation: OnceLock<Vec<f32>>,   // 正交旋转矩阵
    boundaries: OnceLock<Vec<f32>>, // Lloyd-Max 量化分界
    centroids: OnceLock<Vec<f32>>,  // Lloyd-Max 质心
    blocked: OnceLock<BlockedCache>,// SIMD 重排后的编码
}
```

### dim: Option<usize> 的设计

两种构造模式：
- **Eager**: `new(dim, bit_width)` — 构造时传入维度，后续 `add` 必须匹配
- **Lazy**: `new_lazy(bit_width)` — 维度延迟到首次 `add` 时推断，适合 Python 绑定从 numpy 数组自动推断维度

---

## 核心方法

### add() — 增量和在线写入

```rust
pub fn add(&mut self, vectors: &[f32])
```

1. **输入校验**: 检查 `vectors.len() % dim == 0`，检测 NaN/Inf/大值
2. **惰性初始化**: 首次调用时初始化 rotation、boundaries、centroids 缓存
3. **TQ+ 校准**: 首次 `add` 时计算每坐标 shift/scale；后续 `add` 复用
4. **编码**: 调用 `encode::encode()` 获得 packed codes + scales
5. **扩展**: 将新的 packed_codes 和 scales 追加到现有数组中
6. **失效化**: 重置 `blocked` 缓存（OnceLock 替换）

关键设计：TQ+ 校准在首次 `add` 时拟合并冻结，所有后续向量使用同一套校准参数，保证索引内所有向量处于同一坐标系。

### search() — 并发安全的搜索

```rust
pub fn search(&self, queries: &[f32], k: usize) -> SearchResults
```

取 `&self` 而非 `&mut self`，**天然线程安全**：
- 旋转矩阵、质心表通过 `OnceLock::get_or_init` 惰性填充
- `BlockedCache` 同理
- 多个线程可同时调用 `search` 而无需外部锁

### prepare() — 预填充缓存

```rust
pub fn prepare(&self)
```

主动触发所有 `OnceLock` 的初始化，将一次性开销移出首次查询路径。

### swap_remove(idx) — O(1) 删除

将最后一个向量移动到被删除位置并截断，不保证顺序。配合 `IdMapIndex` 使用时由上层维护 ID→槽位映射。

### write/load — 持久化

调用 `io::write/io::load`，支持 `.tv` 格式 v2/v3 的透明读取。

---

## BlockedCache — SIMD 优化布局

```rust
struct BlockedCache {
    data: Vec<u8>,     // 重排后的编码数据
    n_blocks: usize,   // 块数 = ceil(n_vectors / 32)
}
```

位平面打包的编码原始存储单位为 bit-plane byte，不利于 SIMD 批量处理。`BlockedCache` 通过 `pack::repack()` 将编码重新排列为每 32 个向量一组的字节组格式，优化 SIMD 查找表索引的局部性。

---

## SearchResults

```rust
pub struct SearchResults {
    pub scores: Vec<f32>,    // nq * k 展平的一维数组
    pub indices: Vec<i64>,   // 同上
    pub nq: usize,           // 查询数
    pub k: usize,            // 有效 k（考虑 mask 过滤后）
}
```

提供 `scores_for_query(qi)` / `indices_for_query(qi)` 便利方法。

---

## 设计要点

1. **OnceLock 实现读写分离**: `add` 需要 `&mut self`（会失效化 blocked），`search` 只需要 `&self`，天然实现多读单写
2. **TQ+ 冻结点**: 首次 `add` 冻结校准参数，保证索引内所有向量的坐标系统一致
3. **空 add 的 no-op 处理**: `n==0` 时直接返回，避免将空批次的空校准锁定到索引
4. **from_parts 断言**: 内部构造函数内置严格的长度不变性检查，防止 io 层或未来重构引入数据不一致
