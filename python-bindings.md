# python-bindings.md — PyO3 Python 绑定

**源文件**: `turbovec-python/src/lib.rs` (377 行)

## 架构

```
Python 层 (turbovec/__init__.py)
  ↓ import
Rust CDYLIB (_turbovec.so, built via maturin)
  ↓ PyO3 + numpy crate
turbovec Rust 核心库 (turbovec_core)
```

## PyO3 类

### TurboQuantIndex

```python
class TurboQuantIndex:
    def __init__(self, dim: int | None = None, bit_width: int = 4)
    def add(self, vectors: np.ndarray)           # 2D float32 array
    def search(self, queries: np.ndarray, k: int, *, mask=None) -> tuple[np.ndarray, np.ndarray]
    def write(self, path: str)
    def load(path: str) -> TurboQuantIndex       # @classmethod
    def prepare(self)
    def swap_remove(self, idx: int) -> int
    def len(self) -> int
    def dim(self) -> int
    def dim_opt(self) -> int | None
    def bit_width(self) -> int
    def is_empty(self) -> bool
```

### IdMapIndex

```python
class IdMapIndex:
    def __init__(self, dim: int | None = None, bit_width: int = 4)
    def add_with_ids(self, vectors: np.ndarray, ids: np.ndarray)  # ids: uint64
    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]
    def search_with_allowlist(self, queries, k, allowlist) -> tuple[np.ndarray, np.ndarray]
    def remove(self, id: int) -> bool
    def contains(self, id: int) -> bool
    def write(self, path: str)
    def load(path: str) -> IdMapIndex             # @classmethod
    def prepare(self)
    def len(self) -> int
    def dim(self) -> int
    def dim_opt(self) -> int | None
    def bit_width(self) -> int
    def is_empty(self) -> bool
```

## C-Contiguity 校验

```rust
fn not_contiguous_err(kind: &str) -> PyErr
```

所有 `np.ndarray` 参数必须先保证 C-contiguous（`np.ascontiguousarray`），否则抛出 `ValueError`。

## Mask 参数

`search(mask=...)` 接受 `np.ndarray[bool]` 长度 = `len(index)`，内部转换为 `&[bool]`，传给核心的 `search_with_mask`。

`IdMapIndex.search_with_allowlist(allowlist=...)` 接受 `np.ndarray[uint64]`，内部查找槽位映射并构建 bool mask。

## Python 层包装 (turbovec/__init__.py)

```python
from ._turbovec import IdMapIndex, TurboQuantIndex
__all__ = ["IdMapIndex", "TurboQuantIndex"]
```

仅 3 行。直接导出编译好的 Rust 类型。

## 框架集成

`python/turbovec/` 下还包含 4 个集成包装：

| 文件 | 框架 | 替换对象 |
|------|------|---------|
| `langchain.py` | LangChain | InMemoryVectorStore |
| `llama_index.py` | LlamaIndex | SimpleVectorStore |
| `haystack.py` | Haystack | InMemoryDocumentStore |
| `agno.py` | Agno | LanceDb |
