# Chapter 5: Batch

想象这样一个周五下午：推理服务上只有两个用户。

用户 A 贴进来 500 字的 prompt，要模型补全 100 个 token；用户 B 只写了 20 字，但想要 200 个 token 的输出。

如果 GPU 一次只算一个请求，A 的 Prefill 要算 500 个 token 的 forward，B 的 20 个 token prefill 得排队等 A 算完 —— 两个明明可以并进同一个 kernel、同一块显存的 matmul 被拆成了两次串行执行。GPU 的一次 forward 时间几乎不随 batch size 线性增长（在小 batch 区间是算力没吃满），因此你相当于把 90% 的算力白扔了。

**Batch 就是为了解决这个问题而生的：在一次 forward 里打包多个请求一起算。**

它的形状像一辆班车——Queue（见 [Queue](04_queue.md)）是候车厅，Batch 是把若干乘客塞进同一节车厢、一脚油门出发。这一章我们拆开这辆班车，看看它从 Rust 到 Python 一路带着什么行李、在哪个站点上下客、出了事故怎么整辆报废。

## 班车上的每个座位：proto 里的 Batch

班车到底长什么样？答案在 `proto/v3/generate.proto` 的 `message Batch`（约 `proto/v3/generate.proto:150`，待核）：

```protobuf
message Batch {
  uint64 id = 1;              // 班次号
  repeated Request requests = 2;  // 乘客名单
  uint32 size = 3;            // == len(requests)
  uint32 max_tokens = 4;      // 这趟车最多会长到多少 token
  uint32 max_blocks = 5;      // Paged Attention 最多用几个 block
}
```

五个字段各司其职：

- **`id`** 是班次号，由 Queue 里的 `next_batch_id` 自增产生（`backends/v3/src/queue.rs`，`State::next_batch` 末尾）。
- **`requests`** 是每个乘客的完整档案：`Request`（`proto/v3/generate.proto:119`）里装着 `id`、`inputs`、`blocks`、`slots`、`cache_len`、`chunk_len`、采样参数等等。你会在下一节看到 Queue 怎么把这些字段填满。
- **`size`** 就是 `requests.len()`，Python 端用它做 assert 和分片。
- **`max_tokens`** 是**这辆班车整个生命周期的 KV cache 上界**——不是本次 forward 的 token 数，而是"输入长度 + 最大新生成 token + 投机解码的 speculate"三者之和。因为 Paged Attention 是按需分配的块，你得先知道最多要预留多少。
- **`max_blocks`** 是这一批请求合计需要占用的 block 数量上界，方便 Python 侧提前切分 Paged Attention 缓存。

注意：**这里的 `Batch` 只描述 Prefill**。它不是 Decode 用的东西。

## 为什么还有 CachedBatch：班车的瘦身版

Decode 阶段每步只需要"再来一个 token"，如果每次都把整份 `Request`（包含 inputs 字符串、采样参数、blocks 列表）从 Rust 传过去，那就成了每 10 毫秒寄 500 字的一封信。

所以 Decode 用一个瘦身版：

```protobuf
message CachedBatch {
  uint64 id = 1;
  repeated uint64 request_ids = 2;  // 只留 ID
  uint32 size = 3;
  uint32 max_tokens = 4;
  uint32 current_tokens = 5;        // 本次 forward 要处理多少 token
}
```

`CachedBatch` 和 `Batch` 的本质区别是它不再携带每个请求的细节，因为 Python 侧已经缓存了完整的 batch 状态（KV cache 已经挂在对应的 block 上），它只要知道"这一批的 id 是几、还有哪些请求活着、这一步需要挪多少 token"。

在 `backends/v3/src/queue.rs` 里，`Batch` 构造完之后，会立刻把每个 `Request` 放进 `batch_requests`，同时把对应 entry 的 `block_allocation` 记下来。一份完整的 `Batch` 通过 `prefill` RPC 送给 Python；Python 返回的 `PrefillResponse.batch` 字段就是一个 `CachedBatch`，从此一路用到这个 batch 死亡。

## 三个 Batch，一台戏

代码里其实有**三个**不同语言/不同阶段的 Batch 概念，拎清楚这三个你才不会看晕：

| 名字 | 语言 | 场景 | 位置 |
|---|---|---|---|
| `Batch` | Rust → Python | Prefill 前的完整打包 | `proto/v3/generate.proto:150`（待核） |
| `CachedBatch` | Python → Rust → Python | Decode 用的瘦身版 | `proto/v3/generate.proto:170`（待核） |
| `Batch`（Python 抽象类） | Python | 模型内部真正处理的对象 | `server/text_generation_server/models/types.py` |

Python 那个 `Batch` 抽象类承担了"从 proto 反序列化 / 序列化回 proto / 拆分 / 合并"四件事：

```python
class Batch(ABC):
    @abstractmethod
    def to_pb(self) -> generate_pb2.CachedBatch: ...
    @classmethod
    @abstractmethod
    def from_pb(cls, pb, tokenizer, dtype, device) -> "Batch": ...
    @abstractmethod
    def filter(self, request_ids: List[int]) -> "Batch": ...
    @classmethod
    @abstractmethod
    def concatenate(cls, batches: List["Batch"]) -> "Batch": ...
```

这是 `server/text_generation_server/models/types.py` 里的原样骨架。**为什么抽象？** 因为不同的模型有不同的 batch 布局——`CausalLMBatch` 只关心下一个 token、`IdeficsCausalLMBatch` 多了图像张量、`Seq2SeqLMBatch` 还把 encoder 输出也塞进去。抽象类只规定协议，具体怎么排布是每个模型自己的事。

## 班车是怎么拼起来的

现在跟着 `Queue::State::next_batch` 走一遍拼车过程（`backends/v3/src/queue.rs`，`State::next_batch`）。这是一个 `while` 循环，队首的 entry 一个个上：

```rust
'entry_loop: while let Some((id, entry)) = self.entries.pop_front() {
    if entry.response_tx.is_closed() {
        continue;  // 乘客已经下车了（客户端断开），跳过
    }
    let block_allocation = match &self.block_allocator {
        None => { /* 需要 padding 的模型：按 max_input_length 算预算 */ }
        Some(block_allocator) => { /* Paged Attention 模型：调 allocator */ }
    };
    batch.push((id, entry, block_allocation, None));
    if Some(batch.len()) == max_size { break; }
}
```

三件关键的事在这里发生：

1. **跳过已断线的 entry**：`response_tx.is_closed()` 是检查客户端连接是否还活着。Rust 的 channel 一旦对端 drop，`is_closed()` 就是 `true`。
2. **分配 block**：`block_allocator.allocate(tokens, input_ids)` 是 Rust ↔ Python 都关心的块；如果 `prefix_caching` 打开，`input_ids` 会被当作 radix tree 的 key 去查能否复用前缀，命中的部分直接把 `prefix_len` 填进 `BlockAllocation`。
3. **检查是否超预算**：一旦某个 entry 的分配超出了当前 batch 的 token 预算，就把它 `push_front` 塞回队头，`break` 出循环。这样"下一个 batch"从它开始，不会饿死任何一个请求。

循环出来后，构造 `Batch`：

```rust
let batch = Batch {
    id: self.next_batch_id,
    requests: batch_requests,
    size,
    max_tokens: (prefill_tokens + decode_tokens),
    max_blocks,
};
self.next_batch_id += 1;
```

`max_tokens` 是 `prefill_tokens + decode_tokens`——注意这里的**语义是"这辆班车整个生命周期需要的 KV slot 上界"，不是"这次 prefill 要算几个 token"**。`prefill_tokens` 是这一步真正 forward 的 token 数（受 `prefill_token_budget` 限制），`decode_tokens` 是这批所有成员未来可能生成的 token 总和（受 `token_budget` 限制）。两者一起进 `max_tokens` 是因为 KV cache 要为整个生命周期预留空间。

## 班车不能超载：两道预算

`State::next_batch` 有两个 budget 参数，来自 `BackendV3::new` 的构造参数（`backends/v3/src/backend.rs`）：

- **`prefill_token_budget`**：单次 Prefill 允许处理多少输入 token。对应启动参数 `--max-batch-prefill-tokens`，默认 4096（`backends/v3/src/main.rs`）。
- **`token_budget`**：整个 batch 的 KV cache 总容量。对应启动参数 `--max-batch-total-tokens`。

在 Paged Attention 模型里，它们是这么被消耗的：

```rust
let tokens = entry.request.input_length
    + entry.request.stopping_parameters.max_new_tokens
    + self.speculate
    - 1;
let block_allocation = match block_allocator.allocate(tokens, input_ids).await {
    None => { /* over budget，塞回队头 */ }
    Some(a) => a,
};
```

`tokens` 的语义是"这个请求从 Prefill 到最终生成完，最多会占多少个 KV slot"。`speculate` 是投机解码的额外预留（`- 1` 是因为第一个 token 是 prefill 已经算出来的）。如果 `allocate` 返回 `None`，说明块池子不够了，这个请求请回队头等下一轮。

**注意：这是一次 try-allocate，不是阻塞等待。** 如果分配的块后续被撤销（filter 掉请求），`BlockAllocation` 的 `Drop` 实现（`backends/v3/src/block_allocator.rs`）会自动 `free` 那块内存。Rust 的 RAII 在这里代替了显式释放。

另一个细节是 **`requires_padding` 分支**。如果模型不支持 Paged Attention（比如某些旧版 flash attention 路径），`BlockAllocator` 根本不存在，`prefill_tokens` 是按"当前 batch 最大输入长度 × batch size" 估算的，因为 Python 端会把这些序列 pad 到等长。这就是为什么 `backends/v3/src/main.rs` 里对 `max_batch_prefill_tokens` 有一大段 `ArgumentValidation`。

## 半路上还能拼车：Prefill Chunking

上面说"队列循环一旦超预算就 break"——这意味着**新来的请求只能等旧 batch 全跑完才能上桌**。这在长对话场景下会造成明显的队头阻塞：一个已经在 decode 的大 batch 可能还要跑几十步，新来的用户就干等。

对于支持 chunking 的模型（`support_chunking` 为 `true`，见 `InfoResponse.support_chunking`），TGI 允许**把一个新请求的 prefill 拆成多段，硬塞进正在跑的 decode batch 里**：

```rust
if prefill_tokens + postfix_len > prefill_token_budget {
    if self.support_chunking {
        let chunk_len = prefill_token_budget.saturating_sub(prefill_tokens);
        if chunk_len > 0 {
            batch.push((id, entry, Some(block_allocation), Some(chunk_len)));
        }
    }
}
```

上面这段在 `State::next_batch` 里（`backends/v3/src/queue.rs`）。`chunk_len` 被塞进 `Request.chunk_len`（`proto/v3/generate.proto` 第 14 个字段），Python 端的 `Batch.from_pb` 看到 `chunk_len` 就只 prefill 这一段，剩下的下次接着来。

对应地，在 `BackendV3` 的 `batching_task` 里，chunking 模式下的 `min_size`/`max_size` 会被禁用（因为 chunk 可以精确对齐预算）：

```rust
let prefill_token_budget = max_batch_prefill_tokens.saturating_sub(current_tokens);
(min_size, max_size, prefill_token_budget) = (None, None, ...);
```

也就是说，**chunking 用"精确塞满"替代了"等够一批再发"**——这是吞吐上的巨大改进，代价是 Python 端要维护"半成品 batch"并支持 `concatenate`。

## Batch 的旅程：Rust → Python → Rust

有了 Batch 之后，整个推理主循环长这样（mermaid 图里只画核心路径）：

```mermaid
sequenceDiagram
    participant R as Rust Batcher
    participant P as Python Service
    participant C as Python Cache

    R->>R: Pop entries and build Batch
    R->>P: Prefill with Batch
    P->>C: Save CachedBatch by id
    P->>R: CachedBatch and generations
    R->>R: Drop finished request ids
    R->>P: Decode with CachedBatch list
    P->>C: Pop batch and concatenate
    P->>R: Next CachedBatch
    R->>P: FilterBatch with kept ids
    P->>R: Shrunk CachedBatch
```

在 `batching_task`（`backends/v3/src/backend.rs`）里，这段被写成一个很直白的 `while let Some(batch) = cached_batch` 循环：

```rust
let mut cached_batch = prefill(&mut client, batch, None, &mut entries).await;
while let Some(batch) = cached_batch {
    let mut batches = vec![batch];
    // ... 尝试 next_batch 融合新批次 ...
    cached_batch = decode(&mut client, batches, &mut entries).await;
}
```

**这里有个非常关键的设计**：`cached_batch` 的"存在与否"就是这个班车是否还活着。`prefill` 返回 `Some` → 车上有活人；`decode` 返回 `None` → 全部乘客下车，班车报废，`while` 循环退出，回到最外层等下一个 `next_batch`。

Python 端怎么处理？`TextGenerationService.Prefill`（`server/text_generation_server/server.py`）核心三行：

```python
batch = self.model.batch_type.from_pb(
    request.batch, self.model.tokenizer, self.model.dtype, self.model.device
)
generations, next_batch, timings = self.model.generate_token(batch)
self.cache.set(next_batch)
```

- `from_pb` 把 proto 里的 `Batch` 解析成模型专属的 Python batch 对象（会用到 `blocks`、`slots`、`cache_len` 去定位 KV cache 的物理地址）。
- `generate_token` 跑一次 forward（如果模型支持 speculative decoding 可能有额外的 draft head）。
- `self.cache.set(next_batch)` 把"车上还活着的乘客 + 他们的 KV cache 位置"登记到 cache 里，key 就是 batch id。

**注意 Python 侧的 `Cache` 是一个 `int → Batch` 的字典**（`server/text_generation_server/cache.py`）。这个字典的 key 就是 `Batch.id`，value 是模型特有的 batch 对象（带着张量引用）。Rust 下次 `Decode` 请求过来时，会带着一个 `CachedBatch.id` 列表，Python 按 ID 从字典里 `pop` 出来。

`Decode` 处理多个 batch 时还有一步 `concatenate`：

```python
if len(batches) > 1:
    batch = self.model.batch_type.concatenate(batches)
else:
    batch = batches[0]
```

为什么会有多个 batch？因为 Rust 侧可能在 decode 循环里**新开了一个 prefill 小班车**，于是同时有两辆班车在跑；Python 需要把它们合并成一个 forward（这就是 [Queue](04_queue.md) 里讲的"batch concat"）。合并发生在张量层，需要模型实现 `concatenate` 类方法——不同模型的布局不同，这就是抽象类存在的意义。

## 乘客下车与整辆车抛锚

一个请求什么时候会"到站"？Python 侧的 `finish_reason` 有三种（`proto/v3/generate.proto` 的 `FinishReason`）：`FINISH_REASON_LENGTH`（生成了 max_new_tokens）、`FINISH_REASON_EOS_TOKEN`（遇到 EOS）、`FINISH_REASON_STOP_SEQUENCE`（撞上停止词）。一旦某个请求 finish，Rust 侧要立刻：

1. 把这个请求的已生成内容通过 SSE 流推回给客户端（`send_responses`，`backends/v3/src/backend.rs`）；
2. 从当前 batch 的 `entries` 字典里删掉它；
3. **让 Python 也把它从 cache 里删掉**，并清掉对应的 KV cache blocks（这就是 `FilterBatch` RPC 干的事情）。

`filter_batch` 函数（`backends/v3/src/backend.rs`）写得非常克制：

```rust
batch.request_ids.retain(|id| entries.contains_key(id));
if batch.request_ids.is_empty() {
    client.clear_cache(Some(id)).await.unwrap();
    None
} else {
    client.filter_batch(id, batch.request_ids).await.unwrap()
}
```

- **全部下完** → `clear_cache(Some(batch_id))`，Python 把整个 batch 从 cache 里 `delete`，班车报废，返回 `None`，`while` 循环退出。
- **还剩几个** → `filter_batch(batch_id, kept_ids)`，Python 从 cache `pop` 出 batch，调 `batch.filter(request_ids)` 裁掉退出的那些 token 和 block，再 `set` 回去，把新的 `CachedBatch` 返回给 Rust。

注意最后这个 `.unwrap()`：**如果 FilterBatch 失败，整个进程 panic**。这不是疏忽——如果 Rust 侧已经认为某几个请求下车了，但 Python 侧 block 没释放，后面的 `allocate` 会一直失败，整个服务逐渐腐烂。与其带病运行，不如让 orchestrator 重启这个 shard。这是非常"失败快速"（fail-fast）的取舍。

如果**整批**都抛锚了呢？`prefill` 和 `decode` 的错误分支会先 `clear_cache(Some(batch_id))` 把整批的 Python cache 清空，然后 `send_errors(err, entries)` 给每个 entry 的 response stream 发一个错误，再让 `batching_task` 继续下一轮。**一个请求出错会影响整个 batch**——这是 batching 的固有代价（见"设计取舍"）。

## 设计取舍

**为什么不把 Prefill 和 Decode 用同一个 Batch 概念？**
因为它们的计算特征和生产者完全相反：Prefill 是 compute-bound（一次 forward 处理几百上千个 token），Decode 是 memory-bound（每次 forward 只处理一个 token，但要扫很长的 KV cache）。用同一份 proto 描述会逼着 Prefill 携带 decode 根本不需要的字段，也逼着 Decode 每步传一遍 inputs 字符串。分离 `Batch` 和 `CachedBatch` 让每一次 RPC 只携带该阶段真正需要的东西。

**为什么 batch 状态存在 Python 的 `Cache` 里，Rust 只持有 ID？**
因为 batch 的真实状态（张量、KV cache 指针、block table）都在 GPU 上，Python 是唯一能持有它们的地方。Rust 只保留"逻辑状态"（entries 字典、finish 判定），通过 `CachedBatch.id` 索引回到 Python 里的实体。这带来一个成本：**任何一次 RPC 都需要 cache 命中，如果 cache miss（比如 Python 侧先崩了），请求就彻底失败**——没有重试路径。vLLM 的 continuous batching 也有类似的 cache 依赖。

**为什么 chunking 是可选开关，默认关闭？**
因为 `concatenate` 需要模型实现自己的语义：把 prefill 的 partial batch 和 decode 的完整 batch 拼在一起，**只在 `flashinfer` / `flashdecoding` / `flashdecoding-ipex` 等现代 attention 实现下正确**（见 `server/text_generation_server/models/model.py` 里 `support_chunking = support_chunking and PREFILL_CHUNKING` 以及 `ATTENTION not in [...]` 的判断）。老模型的 prefill 逻辑假设"输入的每一个 token 都要过一遍 causal mask"，chunking 会破坏这个假设。

**代价一：一个请求出错拖累整批。** `prefill` / `decode` 的错误分支直接把整个 batch 的所有 entry 都标错。这是 batch 内部的 K/V 生命共同体——一错全错，没有"救回未出错的请求"路径。

**代价二：`FilterBatch` 是额外一次 RPC。** 每有一个请求到站，就要来回一轮 gRPC。在一个 32 个请求都几乎同时到站的 batch 里，这会变成 32 次网络的 ping-pong。TGI 没有做批量 coalesce，所以极短输出场景（比如每个请求只生成 1 个 token）下这块开销肉眼可见。

**代价三：`next_batch` 是带预算检查的线性扫描。** 队列里有 100 个 entry 时，每次 `next_batch` 都要从队头扫起直到装不下。这是 O(batch_size) 的无锁操作（在 queue 后台 task 里），但**在用户体感上"最早进来的最慢被放行"**：如果队头一个大 prompt，后面小 prompt 跟着一起等。chunking 能缓解，但不是默认开。

## 面试视角

**Q1：TGI 为什么要区分 `Batch` 和 `CachedBatch`？**

答：因为 Prefill 和 Decode 对"batch 信息量"的需求完全不同。`Batch` 要携带每个请求的完整输入（inputs 字符串、采样参数、blocks 分配结果），因为 Prefill 要做 tokenize 后的 full forward；`CachedBatch` 只留 request id、max_tokens、current_tokens，因为 Decode 阶段 Python 侧的 cache 已经保存了完整张量，只需要一个"路线指针"和"本步要挪多少 token"的提示。分离带来的好处是 RPC 负载显著降低（一个 100 请求的 decode step 可能只需要几百字节的 proto），坏处是 Rust 和 Python 之间多了一层 ID 间接寻址，且 cache miss 时无法救回。

常见坑：以为 `CachedBatch` 只是 `Batch` 的裁剪版、可以互换使用。实际上 `Batch` 的 `id` 是"下一个 batch 的 id"（自增），而 `CachedBatch` 的 `id` 是"这个 batch 从 Prefill 那一刻起就固定下来的身份"，两者的语义、生命周期都不同。

**Q2：`max_tokens` 和 `current_tokens` 各自解决什么问题？**

答：`max_tokens` 是"这辆班车整个生命周期最多会占多少 KV slot"，构成是 `prefill_tokens + decode_tokens`，用于 Python 侧决定 Paged Attention 的 block table 大小——它是**容量预留**。`current_tokens` 是"这一趟 decode 要处理多少 token"，通常等于当前 batch 里还活着的请求数（每请求一个 token），用于 Rust 侧在下一轮 `next_batch` 时从 `max_batch_prefill_tokens` 里扣掉，从而给"并发插入新 prefill"腾出预算。两者混淆的后果是：用 `current_tokens` 去判断容量会 over-allocate，用 `max_tokens` 去判断每一步 token 数会 over-reserve。

常见坑：以为 `max_tokens` 就是 `max_new_tokens` 的和。实际上它还包含 `input_length`（输入侧的 KV 也要占块）、包含 `speculate`（投机解码的额外 draft token）、减 1（第一个 token 是 prefill 已经生成的）。

**Q3：`FilterBatch` 为什么不合并进 `Decode` 的响应里，非要单独一个 RPC？**

答：因为"谁该下车"这个决策**在 Rust 侧**——Python 只负责 forward，判定 `finish_reason` 的逻辑在 Rust 的 `filter_send_generations`（`backends/v3/src/backend.rs`）。Rust 需要先决定保留哪些 request_id，才能告诉 Python 删哪些。如果把它塞进 `Decode` 的响应里，就变成 Python 反过来指挥 Rust 保留谁——职责倒置，且 Rust 还没机会把已生成内容推给 SSE 客户端。分离 RPC 的代价是每有一次请求下车就多一次网络往返（32 个请求同批到站会产生 32 次 ping-pong），换来的是"决策权和执行权分离"的清晰性。

常见坑：以为 `FilterBatch` 会删除 blocks。实际上它只是"从 batch 的视角剔除 request_id"，Python 侧 `batch.filter` 内部的实现才会真正 `block_allocator.free` 掉那些 blocks（`backends/v3/src/block_allocator.rs` 里 `BlockAllocation::drop` 的触发点）。

**Q4：Prefill Chunking 要解决什么问题？**

答：解决"新请求的 prefill 无法插入正在 decode 的长 batch"造成的队头阻塞。默认模式下，如果当前 batch 已经在 decode，`next_batch` 拿到的 `token_budget` 可能已经被预占满，新请求只能等到当前 batch 完全跑完。对于长输出场景（max_new_tokens=1000），新请求可能要等几十秒。chunking 允许把新请求的 prefill 切成若干段（`chunk_len`），每段精准对齐当前可用的 `prefill_token_budget`（= `max_batch_prefill_tokens - current_tokens`），从而在 decode 步之间持续 onboarding 新请求。代价是 Python 侧必须实现 `concatenate`，并且 attention 实现要支持把"半截 prefill + 完整 decode"混在一个 forward 里——只有 flashinfer / flashdecoding 这条路走得通。

常见坑：以为开了 `support_chunking` 就一定启用。实际上 `server/text_generation_server/models/model.py` 会检查 `PREFILL_CHUNKING` 环境变量、`ATTENTION` 类型（只支持 `flashinfer` / `flashdecoding` / `flashdecoding-ipex`），并且 `speculate != 0` 时会强制关闭（"Prefill chunking does not support speculation yet"）。

**Q5：为什么一个请求出错要整批丢弃？不能只干掉这一个？**

答：因为 KV cache blocks 是按 batch 分配的——这个 batch 里所有请求共享同一次 matmul、同一次 attention，Python 侧一旦 `generate_token` 抛异，整个张量状态都不可信了（你不知道异常发生在第几层、哪些 block 已经被写过）。局部回滚在 GPU 上的实现成本极高，且无法保证剩下的请求还能正确 decode。所以 TGI 的做法是 `clear_cache(Some(batch_id))` 清掉整批的 Python cache，向所有 entry 发错误，让客户端自己重试。这是**"batch 内生命同体"**的直接后果——这也是为什么生产环境建议开 `best_of` 检测 + 快速重试，而不是指望单请求容错。

常见坑：以为 `filter_batch` 会做局部容错。它只处理"请求成功完成"的路径，不处理"请求异常"的路径；异常路径走的是 `prefill`/`decode` 错误分支里的整批 `clear_cache`。

## 下一章

现在你知道 Batch 是怎么被 Rust 打包、被 Python 消费、被 filter 拆分、被 chunking 拼接的了。但还落下了一个最核心的东西没讲：**Python 端 `generate_token` 到底拿着这个 Batch 做了什么？**

那背后是模型本身——attention 怎么用 `blocks` 和 `slots` 去找 KV cache，forward 怎么被切分成 prefill 和 decode 两条完全不同的路径。这就是下一章 [Model](06_model.md) 要讲的故事。