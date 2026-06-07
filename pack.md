# pack.rs — 位平面到 SIMD 块布局转换

**源文件**: `turbovec/src/pack.rs` (173 行)

## 职责

将位平面打包的编码（bit-plane byte layout）转换为 SIMD 友好的块布局（SIMD-blocked layout），使搜索内核可以从连续内存高效加载向量组。

## 为什么需要 Repacking

编码阶段的输出是按位平面组织的：
```
// 8维, 4-bit: 4 bytes per vector
// Byte 0: [bit7 from plane3] [bit6 from plane3] ... [bit0 from plane3]  // plane3
// Byte 1: [bit7 from plane3] ... [bit0 from plane3]                      // plane3 (高维)
// Byte 2: [bit7 from plane2] ...                                         // plane2
// ...
```

这种布局不适合 SIMD 查表：内核需要的是**同一维度组内 32 个向量的码字字节**，而非跨位平面的位。

## 两步转换

### Step 1: 提取每向量的字节码 (codes_flat)

从位平面表示中提取每个向量的每个维度组对应的字节值：
```rust
for vec_idx in 0..n_vectors:
    for g in 0..n_byte_groups:
        // 从 bit_width 个位平面中提取 bits 位组装成一个字节
        byte_val = combine_bits_from_planes(vec_idx, g)
        codes_flat[vec_idx][g] = byte_val
```

3-bit 特殊处理：使用 4-bit 的 shift 宽度（`codes_per_byte - 1 - c) * 4`），将 3-bit 码放入 4-bit 框架。

### Step 2: 按平台打包

#### x86_64: FAISS perm0 交错布局

```rust
let perm0 = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15];
for j in 0..16:
    va = perm0[j]       // 低 16 向量
    vb = perm0[j] + 16  // 高 16 向量
    // 交错: hi nibble of va | (hi nibble of vb << 4)
    blocked[out + j] = (ba >> 4) | ((bb >> 4) << 4)
    // 交错: lo nibble of va | (lo nibble of vb << 4)
    blocked[out + 16 + j] = (ba & 0x0F) | ((bb & 0x0F) << 4)
```

这种布局使得 AVX2 的 `_mm256_shuffle_epi8` 查表后，跨 128-bit lane 的 shuffle 能正确对应到向量索引。

#### ARM / other: 顺序布局

```rust
for lane in 0..32:
    blocked[out + lane] = codes_flat[vec_idx][g]
```

直接按自然顺序排列。

## 3-bit 特殊处理

```rust
pub fn repack_3bit(packed_codes, n_vectors, dim) -> (sub_codes, plane2_blocked, n_blocks)
```

3-bit 量化被分解为 2-bit (planes 0,1) + 1-bit (plane 2)，返回两个独立的 blocked 数组。2-bit 部分走正常的 nibble LUT 路径，1-bit 部分用单独的标量处理。
