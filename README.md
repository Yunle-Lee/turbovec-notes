# turbovec 源码解读

> 基于 Google Research [TurboQuant](https://arxiv.org/abs/2504.19874) (ICLR 2026) 算法的 Rust 实现，提供 Python 绑定。原始仓库: [RyanCodrai/turbovec](https://github.com/RyanCodrai/turbovec)

## 项目定位

将高维向量压缩到 2-4 bit/坐标（16x 压缩），搜索速度比 FAISS FastScan 快 12-20%（ARM），无需训练，支持在线增量写入和过滤搜索。

## 文件索引

### 算法核心

| 文件 | 说明 | 关键内容 |
|------|------|----------|
| [lib.md](lib.md) | `TurboQuantIndex` 主结构 | 数据结构、`add`/`search`/并发模型、`OnceLock` 缓存、TQ+ 校准生命周期 |
| [codebook.md](codebook.md) | Lloyd-Max 标量量化器 | Beta 分布 + Lloyd-Max 迭代 + 自适应 Simpson 积分 |
| [encode.md](encode.md) | 编码管道 | 归一化→旋转→TQ+ 校准→量化→bit-pack→长度重归一化、NEON fallback 对比 |
| [rotation.md](rotation.md) | 随机正交旋转 | ChaCha8 种子随机 + faer QR 分解 + 符号修正 |
| [search.md](search.md) | SIMD 搜索内核 | NEON/AVX2/AVX-512BW 三套内核、nibble-LUT、flush 机制、heap top-k |

### 基础设施

| 文件 | 说明 |
|------|------|
| [pack.md](pack.md) | 位平面→SIMD 块布局转换（x86 perm0 交错 vs ARM 顺序） |
| [id_map.md](id_map.md) | `IdMapIndex` — 稳定外部 ID 映射 + `remove`/`search_with_allowlist` |
| [io.md](io.md) | `.tv` / `.tvim` 文件格式 v1→v3 演变、magic 检测、向后兼容 |
| [error.md](error.md) | 错误类型定义（`ConstructError` / `AddError`） |

### Python 绑定

| 文件 | 说明 |
|------|------|
| [python-bindings.md](python-bindings.md) | PyO3 层：`TurboQuantIndex` / `IdMapIndex` Python 类、numpy 数组桥接、mask 过滤 |

### 全局视图

| 文件 | 说明 |
|------|------|
| [architecture.md](architecture.md) | 整体架构图、数据流、模块依赖关系 |
| [algorithm.md](algorithm.md) | TurboQuant 算法分步详解、数学推导、TQ+ 校准原理 |
