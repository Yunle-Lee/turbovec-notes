# search.rs — SIMD 加速搜索内核

**源文件**: `turbovec/src/search.rs` (1821 行)  

**这是整个项目最长也是最重要的文件**，包含了 ARM NEON、x86 AVX2 和 x86 AVX-512BW 三套 SIMD 搜索内核。

---

## 架构概览

```
search() 入口
├── 构建查询 LUT (build_query_neon_lut_from_slice)
├── 旋转查询向量 (q_rot = q @ R^T)
├── 应用 TQ+ 逆校准 (q_calib = q_rot / scale_tq + bias)
├── [ARM] 分派到 NEON 内核
├── [x86] 运行时检测 AVX-512BW
│   ├── 支持 → search_multi_query_avx512bw()
│   └── 不支持 → search_multi_query_avx2()
└── 堆 top-k 维护
```

---

## 查询 LUT 构建

```rust
fn build_query_neon_lut_from_slice(q_rot_row, centroids, bits, dim) -> QueryNeonLut
```

### 为什么需要 LUT

搜索时，需对每个坐标的量化码字查找其对应的内积贡献值 `q[coord] * centroid[code]`。预计算 16 项查找表（4-bit）或 4 项查找表（2-bit），SIMD 内核用 `vqtbl1q_u8` (NEON) / `_mm256_shuffle_epi8` (AVX2) 直接查表，避免运行时乘法。

### FAISS 风格的每子表量化

```
// 2 个 nibble 子表（lo/hi 各 16 项）
每子表独立计算 min → 减 min → 统一 scale → u8 量化
```

- 每个子表有自己的最小值扣除，避免全局 min 带来的舍入偏差
- `max_lut = 127` 保证 u8 范围内，配合 `FLUSH_EVERY=256` 使 u16 不会溢出

### TQ+ 在 LUT 中的体现

构建 LUT 时使用 `q_calib`（除以了 `scale_tq` 的查询值），中心值（centroid）仍然使用原始的 canonical Beta 质心。这样 LUT 中的内积值自然地包含了 TQ+ 校准修正。

---

## ARM NEON 内核

### 单查询版本: score_4bit_block_neon

```rust
unsafe fn score_4bit_block_neon(
    blocked_codes, uint8_luts, block_offset, n_byte_groups,
    scale, bias, vec_scales, base_vec, n_vectors, out
)
```

**核心循环:**

1. 分批处理字节组（`FLUSH_EVERY=256` 组一批）
2. 每组内 4 字节组展开的查找累加：
   ```
   lut_lo = vqtbl1q_u8(lut[0:16], codes & 0x0F)
   lut_hi = vqtbl1q_u8(lut[16:32], codes >> 4)
   score = lut_lo + lut_hi
   acc += widen(score)  // u8→u16
   ```
3. 每批结束时刷新 (`vfmaq_f32`):
   ```
   fa[i] = vfmaq_f32(fa[i], v_scale, cvt(acc[i]))
   ```
4. 最后乘上每向量的重归一化标量 `vec_scales`

### 4 查询融合版本: score_4query_block_neon

代码加载一次、nibble 拆分一次，4 个查询共享，提升吞吐：
```rust
// 加载 codes 和 split nibbles 仅一次
let c0 = vld1q_u8(cp);
let c1 = vld1q_u8(cp + 16);
let lo0 = vandq_u8(c0, mask);
let hi0 = vshrq_n_u8(c0, 4);

// 对 4 个查询分别查表累加
for q in 0..4 {
    let lut = luts[q][g * 32..];
    let s0 = vqtbl1q_u8(lut_lo, lo0) + vqtbl1q_u8(lut_hi, hi0);
    acc[q] += widen(s0);
}
```

---

## x86 AVX2 内核

### search_multi_query_avx2

```rust
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn search_multi_query_avx2(...)
```

**布局差异**: x86 使用 FAISS 风格的 **perm0 交错布局**（`pack.rs` 中由 `[0,8,1,9,2,10,3,11,4,12,5,13,6,14,7,15]` 排列），使得 `_mm256_shuffle_epi8` 的跨 lane 行为正确。

**核心循环结构:**

```
for each 32-vector block:
    for each batch of 256 byte-groups:
        for each byte-group g:
            codes = load(codes_base + (block * n_byte_groups + g) * 32)
            clo = codes & 0x0F
            chi = (codes >> 4) & 0x0F
            for each query qi (0..4):
                res0 = _mm256_shuffle_epi8(lut[qi][g], clo)
                res1 = _mm256_shuffle_epi8(lut[qi][g], chi)
                acc0 += res0;  acc1 += res0 >> 8
                acc2 += res1;  acc3 += res1 >> 8
        flush_batch: SUB trick + combine + f32 FMA
    epilogue: vec_scales + heap update
```

### SUB Trick

AVX2 没有直接 8-bit 到 16-bit 的 widening add，使用技巧：
```
res0 = [a0, a1, ..., a31]    // 8-bit lo nibble scores
res1 = [(a0 >> 8), (a1 >> 8), ...]  // upper bytes of res0

// 恢复完整 16-bit 值:
acc0 = acc0 + res0
acc1 = acc1 + res1
// ... 最后:
acc0 = acc0 - (acc1 << 8)   // SUB trick: 分离高低位
```

### 批刷新

```rust
fn avx2_batch_flush_to_fa(accus, v_scale, fa) {
    // SUB trick → permute+blend 交错 → cvt_i16_to_f32 → fmadd
    a0 = sub(a0, sli(a1, 8))
    dis0 = add(permute(a0, a1), blend(a0, a1))
    f0 = cvt(cvt(lo128(dis0)))
    fa[0] = fmadd(v_scale, f0, fa[0])
}
```

---

## x86 AVX-512BW 内核

### search_multi_query_avx512bw

**双块成对处理**: 一次处理两个连续的 32-vector block（共 64 个向量）：

```rust
// 用 _mm512_inserti64x4 将两块代码拼接
codes = insert(low_block_codes, high_block_codes)

// _mm512_shuffle_epi8 一次查 64 个向量的 LUT
res0 = shuffle_epi8(broadcast(lut[g][0:32]), clo)

// 累加器 split 为低 256bit (block b) 和高 256bit (block b+1)
// 最终分别提取到 2 组 __m256i 用 AVX2 辅助函数冲洗
avx2_batch_flush_to_fa(low128(acc), ...)
avx2_batch_flush_to_fa(high128(acc), ...)
```

**优势**: 利用 512-bit 寄存器将指令吞吐翻倍，同时共享代码加载和 nibble 拆分。

---

## Mask 过滤 (Hybrid Retrieval)

```rust
// 每向量 1 bit 的 packed mask (64-bit words)
mask: Option<&[u64]>
```

### block_has_allowed

```rust
fn block_has_allowed(mask: Option<&[u64]>, base_vec: usize) -> bool
```

检查 32 向量块中是否有任何允许的槽位，没有则整个块的 SIMD 计算被短路跳过。

### mask_allows

```rust
fn mask_allows(mask: &[u64], vec_idx: usize) -> bool
mask[vec_idx >> 6] & (1u64 << (vec_idx & 63)) != 0
```

在 heap 插入阶段，逐个检查向量是否在 allowlist 中。

### 跳过计数

`BLOCKS_SKIPPED_BY_MASK` 原子计数器，用于混合检索遥测。

---

## Heap Top-K 维护

非 SIMD 的标量 heap 最小值堆：
- 堆未满时直接插入
- 满时替换最小值并重新扫描最小元素
- SIMD 阶段用 `_mm256_cmp_ps(scores, v_hmin, _CMP_GT_OQ)` 做 AVX 寄存器内阈值比较，快速跳过不达标的块

---

## 设计要点

1. **位精确一致性**: ARM 和 x86 内核通过统一的 flush 策略（`scale * partial + fa`）和相同的 LUT 编码，产生位完全相同的结果
2. **运行时分派**: AVX-512BW 内核通过 `is_x86_feature_detected!("avx512bw")` 运行时检测，编译目标仍是 `x86-64-v3`
3. **渐进累积**: u8→u16→f32 三级累加，在精度和速度间取得平衡
4. **TQ+ 无额外开销**: 校准的逆变换发生在 LUT 构建时和查询旋转后，搜索内核本身不变
