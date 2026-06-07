# io.rs — 文件读写

**源文件**: `turbovec/src/io.rs` (286 行)

## 职责

序列化和反序列化 turbovec 索引文件，支持 `.tv` (纯位置索引) 和 `.tvim` (带 ID 映射) 两种格式。

## 文件格式版本演变

| 版本 | turbovec 版本 | 特点 |
|------|--------------|------|
| v1 | ≤ 0.4.3 | 无 magic，首字节为 bit_width，per-vector scalar = `\|v\|` |
| v2 | 0.4.4 ~ 0.5.x | 引入 magic "TVPI"/"TVIM" + version byte，scalar 改为 length-renormalization correction |
| v3 | ≥ 0.6.0 | 在 v2 基础上增加 TQ+ 校准参数拖尾 |

## .tv 格式 (v3)

```
Offset  Size   Field
0       4      Magic: "TVPI"
4       1      Version: 3
5       1      bit_width (u8)
6       4      dim (u32 LE)
10      4      n_vectors (u32 LE)
14      N      packed_codes: (dim/8) * bit_width * n_vectors bytes
14+N    S      scales: n_vectors × f32 LE
14+N+S  4      n_calib: u32 LE (0 或 dim)
        C      tqplus_shift: n_calib × f32 LE
        C      tqplus_scale: n_calib × f32 LE
```

## .tvim 格式 (v3)

```
[与 .tv 完全相同的核心载荷]
+ n_vectors × u64 LE  (slot_to_id 表)
```

## 向后兼容

### v1 检测
```rust
if magic[0] in {2,3,4} {
    return Err("v1 file → rebuild with turbovec ≥ 0.4.4");
}
```

### v2 透明加载
```rust
match version {
    2 => read_core_v2()  // 返回空的 tqplus_shift/scale (identity)
    3 => read_core_v3()  // 正常读取
}
```

加载 v2 文件后，`from_parts` 会将空的 TQ+ 向量填充为 identity calibration，保证编码一致性。

## 加载流程

```
load(path)
├── read magic ("TVPI"/"TVIM")
├── read version byte → dispatch to v1/v2/v3 reader
├── read header: bit_width, dim, n_vectors
├── read packed_codes (dim/8 * bit_width * n_vectors)
├── read scales (n_vectors f32)
├── [v3] read n_calib + tqplus_shift + tqplus_scale
├── [tvim] read slot_to_id (n_vectors u64)
└── validate lengths → construct index
```
