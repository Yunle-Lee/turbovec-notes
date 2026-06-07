# error.rs — 错误类型

**源文件**: `turbovec/src/error.rs` (114 行)

## 错误枚举

### ConstructError — 构造时错误

```rust
pub enum ConstructError {
    BitWidthOutOfRange(usize),    // bit_width 不在 [2, 4] 范围
    DimNotPositiveMultipleOf8(usize), // dim == 0 或 dim % 8 != 0
}
```

触发条件：`TurboQuantIndex::new(dim, bit_width)` 时参数违规。

### AddError — 添加向量时错误

```rust
pub enum AddError {
    DimMismatch { existing: usize, got: usize },  // 维度不匹配
    DimNotMultipleOf8(usize),                      // 惰性构造时 dim 不是 8 的倍数
    VectorBufferNotMultipleOfDim { vectors_len: usize, dim: usize },
    IdsCountMismatch { expected: usize, got: usize }, // ID 数量与向量数不符
    IdAlreadyPresent(u64),                            // 重复 ID
    InvalidInputValue { vector_index: usize, coord_index: usize, value: f32 },
}
```

`AddError` 带有详细上下文，Python 绑定中转化为 `ValueError`。

### 实现

两个枚举都 derive `Debug` 并有自定义 `Display` 实现提供人类可读的错误信息。
