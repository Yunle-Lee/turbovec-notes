# architecture.md — 整体架构

## 项目组成

```
turbovec (Rust workspace)
├── turbovec/              ← Rust 核心库 (crate: turbovec v0.8.0)
│   ├── src/lib.rs         ← TurboQuantIndex 主结构
│   ├── src/codebook.rs    ← Lloyd-Max 量化器
│   ├── src/encode.rs      ← 编码管道
│   ├── src/rotation.rs    ← 旋转矩阵生成
│   ├── src/search.rs      ← SIMD 搜索内核
│   ├── src/pack.rs        ← 布局转换
│   ├── src/id_map.rs      ← IdMapIndex
│   ├── src/io.rs          ← 文件 I/O
│   └── src/error.rs       ← 错误类型
│
├── turbovec-python/       ← Python 绑定 (crate: turbovec-python v0.7.0)
│   ├── src/lib.rs         ← PyO3 绑定层
│   ├── python/turbovec/   ← Python 包装
│   │   ├── __init__.py
│   │   ├── langchain.py
│   │   ├── llama_index.py
│   │   ├── haystack.py
│   │   └── agno.py
│   └── pyproject.toml
│
├── benchmarks/            ← 性能基准测试
│   ├── suite/             ← 23 个测试脚本
│   ├── results/           ← JSON 结果 + SVG 图表
│   └── download_data.py   ← 数据集下载
│
└── docs/                  ← 文档 + 集成指南
```

## 模块依赖图

```
                    ┌─────────┐
                    │  lib.rs │  ← TurboQuantIndex
                    └────┬────┘
         ┌───────────────┼───────────────┐
    ┌────▼────┐    ┌─────▼──────┐    ┌───▼───┐
    │ encode  │    │   search   │    │  io   │
    └────┬────┘    └──┬───┬───┬─┘    └───┬───┘
    ┌────┼────┐       │   │   │          │
┌───▼──┐┌▼─────┐  ┌──▼┐ ┌▼─┐┌▼────┐    │
│rotat.││codeb.│  │pack│ │LUT││heap │    │
└──────┘└──────┘  └────┘ └──┘└─────┘    │
    │       │                     ┌──────▼──────┐
    │ Beta  │                     │   id_map    │
    │ dist. │                     └─────────────┘
    └───────┘
```

## 数据流

### 写入路径 (add)

```
原始 f32 向量
  → 归一化 (simd_norm)
  → 旋转 (矩阵乘法, BLAS)
  → [首次] TQ+ 校准 (拟合 per-coord shift/scale)
  → 量化 (boundary 比较 → 码字)
  → 打包 (bit-plane 编码)
  → 标量计算 (length-renormalization)
  → 输出: packed_codes + scales + tqplus_shift + tqplus_scale
```

### 搜索路径 (search)

```
原始查询 f32 向量
  → 旋转 (q_rot = q @ R^T)
  → TQ+ 逆校准 (q_calib = q_rot / scale_tq + bias)
  → 构建 nibble LUT (16-值查表)
  → [Lazy] Pack→Blocked 布局转换
  → SIMD 内核循环:
     for each 32-vector block:
         if mask & block无允许 → skip
         for each byte-group batch:
             nibble LUT lookup → u16 acc
             定期 flush → f32 acc
         × vec_scales → 最终分数
         heap top-k 更新
  → 输出: (scores, indices)
```

### 删除路径 (remove)

```
swap_remove(idx)
  → 复制最后一个向量的 packed_codes 到 idx
  → 复制最后一个向量的 scale 到 idx
  → 截断 packed_codes 和 scales
  → 失效 blocked 缓存 (OnceLock::new)
  → [IdMapIndex] 同步更新 id↔slot 映射
```

## 并发模型

```
┌─────────────────────────────────────────┐
│         TurboQuantIndex                  │
│                                          │
│  add(&mut self)         search(&self)    │
│  ├─ 编码               ├─ rotation.get()  │
│  ├─ 追加 packed_codes  ├─ centroids.get() │
│  ├─ 失效 blocked       ├─ blocked.get()   │
│  │                     ├─ SIMD 内核       │
│  │                     └─ heap top-k      │
│  │                                        │
│  └── 需要独占引用       └── 共享引用      │
│      互斥于写入间          多读并发安全    │
└─────────────────────────────────────────┘
```

`search` 取 `&self`，内部通过 `OnceLock::get_or_init` 惰性初始化缓存，首次调用后后续调用零锁定开销。

## 关键设计决策

| 决策 | 原因 |
|------|------|
| 种子确定性旋转 (seed=42) | 确保重建相同索引，查询结果可复现 |
| f64 内部精度 vs f32 存储 | 量化计算/QR分解用 f64 保证精度，最终存储用 f32 节省一半内存 |
| TQ+ 首次冻结 | 保证索引内所有向量在同一坐标系，增量添加不破坏一致性 |
| FLUSH_EVERY=256 | 256×127 < 65535 (u16 max): 防止 4-bit LUT 累加溢出 |
| OnceLock 而非 RwLock | 缓存内容计算一次后不变，读写锁是过度设计 |
| swap_remove (非稳定删除) | O(1) vs 移位 O(n)，代价是顺序不保证 |
