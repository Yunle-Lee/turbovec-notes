# id_map.rs — IdMapIndex: 稳定外部 ID

**源文件**: `turbovec/src/id_map.rs` (318 行)

## 职责

在 `TurboQuantIndex` 的位置索引之上，提供**双向 u64 ID ↔ 槽位映射**。调用者使用稳定的外部 ID 来标识向量，无需关心内部 `swap_remove` 导致的槽位变动。

## 数据结构

```rust
pub struct IdMapIndex {
    inner: TurboQuantIndex,            // 底层位置索引
    slot_to_id: Vec<u64>,              // 槽位 → 外部 ID
    id_to_slot: HashMap<u64, usize>,   // 外部 ID → 槽位
}
```

## 核心操作

### add_with_ids / add_with_ids_2d

```rust
pub fn add_with_ids_2d(&mut self, vectors: &[f32], dim: usize, ids: &[u64]) -> Result<(), AddError>
```

1. 校验 `vectors.len() / dim == ids.len()`
2. 校验无重复 ID（已存在 + 本次调用内重复）
3. 先调用 `inner.add_2d(vectors, dim)` — 失败则 ID 表不受影响
4. 记录 base_slot，建立双向映射

### remove(id) → bool — O(1)

```rust
pub fn remove(&mut self, id: u64) -> bool
```

1. 查找 `id_to_slot[id]` 获取槽位
2. 调用 `inner.swap_remove(slot)` — 最后一个向量移到槽位
3. 同步更新映射表：
   - 如果删除的不是最后一个，记录被移动向量的新槽位
   - `slot_to_id.pop()`

### search_with_allowlist — 混合检索

```rust
pub fn search_with_allowlist(&self, queries, k, allowlist: Option<&[u64]>) -> (Vec<f32>, Vec<u64>)
```

1. 将外部 ID allowlist 转换为内部槽位 bool mask
2. 调用 `inner.search_with_mask(queries, k, mask)`
3. 将返回的槽位索引转换为外部 ID

## 文件格式: .tvim

完整格式 = `.tv` 核心 + 尾部 u64 LE 数组（slot_to_id）

加载时：
1. 反序列化 `slot_to_id`
2. 重建 `id_to_slot = HashMap::from_iter(slot_to_id.iter().enumerate().map(|(s,&id)| (id,s)))`
3. 检测重复 ID 拒绝加载
