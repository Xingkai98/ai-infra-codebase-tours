# 第 4 章：Queue

想象一个早高峰的机场安检大厅。几十号人在排队，三台扫描仪嗡嗡响，检查员站在队伍最前面。他不能一次性把队伍全放进来——传送带只有那么长；也不能一次只放一个人——那样扫描仪大半时间是闲的。他的工作，是**看一眼队列，按行李体积和传送带容量，挑出刚好塞满这一拨的乘客**。

TGI 的 `Queue` 就是这条安检线。

第 3 章的 [Infer](03_infer.md) 决定了“哪些请求被接受”，第 2 章的 [Backend](02_backend.md) 的 `schedule()` 把它们丢进一个 `Queue`。而 GPU 一次只能跑有限个 token 的 prefill，一整批解码时又有 token 上限。那么问题来了：**队列里 30 个请求，这一拨到底该放哪几个进去？**

这一章就来拆 `backends/v3/src/queue.rs`。

## Queue 其实薄得惊人

先看结构体：

```rust
pub(crate) struct Queue {
    queue_sender: mpsc::UnboundedSender<QueueCommand>,
}
```

就一个字段：一个 mpsc 通道的发送端（`backends/v3/src/queue.rs:41`）。没有锁、没有 `VecDeque`、没有块分配器——真正的状态全都藏在后台任务里。

那为什么绕这一圈？因为队列状态（待处理条目、块分配器、下一个 id……）不能被多个 async 调用者同时持有。如果每个 `append()` 调用直接改 `VecDeque`，你就得加锁；加了锁，就变成“谁先抢到锁谁先改”，调度逻辑会被拆散在 N 个调用点。

TGI 选了最简单的一条路：**一个后台任务独占状态，其他人只发消息**。这就是 Actor 模式。Struct 像机场问讯处——你排队，把问题告诉窗口，工作人员进后台查电脑，再回来告诉你答案。问讯处本身不存任何数据。

## queue_task：后台真正的调度员

`queue_task()`（`backends/v3/src/queue.rs:118`）是个永久 `loop`，接收两种命令：

```rust
while let Some(cmd) = receiver.recv().await {
    match cmd {
        QueueCommand::Append(entry, span) => { /* 入队 */ }
        QueueCommand::NextBatch { ... } => { /* 组批 */ }
    }
}
```

- `Append`：把新的 `Entry` 推到队尾，`tgi_queue_size` 指标 +1。
- `NextBatch`：调用 `state.next_batch(...)` 组出下一批，再把结果通过 `oneshot` 回传。

`State` 结构体（`backends/v3/src/queue.rs:165`）里藏着真正的状态：`entries: VecDeque<(u64, Entry)>`、`next_batch_id`、以及最重要的 `block_allocator: Option<BlockAllocator>`。**注意 `Option`**——只有不需要 padding 的模型（普通 GPU 上的 Flash/Paged Attention）才有块分配器；HPU 这种要 padding 的设备走的是另一条预算路径。

## Entry：每张排号单

`Entry`（`backends/v3/src/queue.rs:22`）装着一个请求在队列里生存所需的一切：

```rust
pub(crate) struct Entry {
    pub request: ValidGenerateRequest,
    pub response_tx: mpsc::UnboundedSender<...>,
    pub span: Span,
    pub temp_span: Option<Span>,
    pub queue_time: Instant,
    pub batch_time: Option<Instant>,
    pub block_allocation: Option<BlockAllocation>,
}
```

三个信号值得单独说：

- `response_tx`：只有**出队方向**的通道。请求进来是通过 `Append` 命令塞进 `State.entries`，生成出来的 token 是**从**这条 channel 流回 [Infer](03_infer.md) 的。这保证了请求一旦入队，Infer 端只在读、不在写——队列状态不会两头被改。
- `queue_time` / `batch_time`：进队时间和入批时间。差值就是监控里 `tgi_request_queue_duration` 的原始数据。
- `block_allocation`：Paged Attention 的块分配结果。`Drop` 时自动把块还给分配器（`backends/v3/src/block_allocator.rs:20`），所以即使请求被 drop，块也不会泄漏。

## next_batch：四种约束的博弈

现在进入正题。`State::next_batch`（`backends/v3/src/queue.rs:236`）接收四个参数：

```rust
async fn next_batch(
    &mut self,
    min_size: Option<usize>,
    max_size: Option<usize>,
    prefill_token_budget: u32,
    token_budget: u32,
) -> Option<NextBatch>
```

对着安检比喻，四个参数分别是什么：

| 参数 | 安检比喻 | 代码含义 |
|---|---|---|
| `min_size` | 至少凑够几个人才开一次门 | 太小的一批摊薄不了计算成本 |
| `max_size` | 这一拨最多几人 | 由 `--max-batch-size` 控制 |
| `prefill_token_budget` | 这一拨行李总方数上限 | 这一批的输入 token 总和 |
| `token_budget` | 这一拨人从进来到走的总时长上限 | 输入 + 最大新增 token + speculate |

主循环非常直白：从 `VecDeque` 头部一个一个 `pop_front`，依次做四项检查，任一项不通过就 `push_front` 放回去并 `break`。四项检查如下：

**检查一：客户端还活着吗？**

```rust
if entry.response_tx.is_closed() {
    metrics::counter!("tgi_request_failure", "err" => "dropped").increment(1);
    continue;
}
```

用户点了“停止生成”或者关了浏览器，`response_tx` 就会关闭。这种“幽灵请求”直接扔掉，不占预算。

**检查二：块够吗？**

如果 `block_allocator` 存在，就给这个请求尝试分配 `input_length + max_new_tokens + speculate - 1` 个 token 的块（`backends/v3/src/queue.rs:318` 附近）。分配不出来，`push_front` 并 `break`——后面的请求更不可能成功。

一个细节：如果整个 `input_length` 都能从 radix trie 命中（prefix caching 命中），代码会把 `prefix_len` **减 1**：

```rust
if block_allocation.prefix_len == entry.request.input_length {
    block_allocation.prefix_len -= 1;
}
```

为什么？因为 transformer 前向**至少需要一个 token 的实际计算**，否则 KV cache 里没有任何新写入，后续解码没东西可以 attend。

**检查三：prefill 预算够吗？**

`postfix_len = input_length - prefix_len` 是真正需要预填充的 token 数。如果 `prefill_tokens + postfix_len > prefill_token_budget`：

- **支持 chunking**（模型支持 `support_chunking`，见 `InfoResponse`）：把这个请求切一刀，只填 `prefill_token_budget - prefill_tokens` 这么多 token 进来，剩下的下一轮继续；
- **不支持 chunking**：放回去，`break`。

注意 chunking 路径会**直接 break**——它宁可牺牲后面的请求，也要保证当前请求吃满预算。这和后面的“连续拼接”是同一套逻辑。

**检查四：总预算够吗？**

其实前面 `tokens` 的分配已经在算总预算了——块分配失败往往意味着 `token_budget` 已经耗光。这一层是冗余保险。

四项都通过，就 `batch.push((id, entry, block_allocation, chunk_len))`，继续看下一个。

循环结束后还有一道**门槛**：如果拿到的 `batch.len() < min_size`，全部 `push_front` 回队列，本轮放弃。因为凑不够最小批次，开一次检查不划算。

## 一张图理清谁在叫谁

```mermaid
sequenceDiagram
    participant I as Infer
    participant Q as Queue
    participant BT as BatchingTask
    participant P as Python

    I->>Q: Append entry
    BT->>Q: Request next batch with budgets
    Note over Q: Allocate blocks and pack batch
    Q-->>BT: Return entries and batch
    BT->>P: Prefill
    P-->>BT: Return cached batch
    BT->>P: Decode one token at a time
    P-->>BT: Return next cached batch
    Note over BT: On each decode, try to onboard new entries
```

`BatchingTask` 在解码过程中还会**反复回来看队列**，这就是下一节的内容。

## 连续拼接：解码时也不让传送带空转

单看 `next_batch` 你可能会以为：一批组好了就锁死，等这一批全部解码完再组下一批。**错。**

`backends/v3/src/backend.rs:133` 的 batching_task 是个双层循环：

```rust
while let Some((entries, batch, span)) = queue.next_batch(None, ...).await {
    let mut cached_batch = prefill(...).await;
    while let Some(_) = cached_batch {
        // 计算剩余的 min_size / max_size / token_budget
        if let Some((new_entries, new_batch, _)) = queue.next_batch(...).await {
            // 把新批次 prefill 出来
            // 支持 chunking 就直接 concatenate
            // 不支持就把旧的 entries 标上 "waiting" span，等下一轮
        }
        cached_batch = decode(...).await;
    }
}
```

外循环每轮对应一个“组”请求；内循环里每解码一个 token，就尝试用**剩余预算**再接一拨新请求。这是 continuous batching 的核心——GPU 一秒钟都没有闲着。

两个关键参数在这个环节发挥作用：

- `waiting_tokens`：从上次成功拼接算起解码了多少个 token。一旦超过 `max_waiting_tokens`（默认 20），`min_size` 直接变成 `None`——宁可放小批次，也不让新人等太久。
- `waiting_served_ratio`（默认 1.2）：正常情况下，`min_size = floor(batch_size * 1.2)`。意思是“新来的这一拨至少要比现有批次大 20% 才值得插进来”。这是一种隐式的 backpressure：已经在跑的请求有优先级，新请求要证明自己“够分量”。

## 块分配器：Paged Attention 的入口

最后把 `block_allocator` 单独拎出来。`BlockAllocator`（`backends/v3/src/block_allocator.rs:29`）和 `Queue` 是同一个套路：也是一个通道 + 一个后台任务（`block_allocator_task`），后面挂着两种策略：

- `SimpleAllocator`：一个 `Vec<u32>` 维护空闲块，分配时从尾部切一刀；
- `RadixAllocator`：开启 prefix caching 时使用，把输入 token 走一遍 radix trie，命中的前缀不用重新算 KV。

返回的 `BlockAllocation`（`backends/v3/src/block_allocator.rs:8`）包含 `blocks`（块 id 列表）、`slots`（每个 token 写到哪个槽位）和 `prefix_len`。这三样最后会被原样塞进 gRPC 的 `Request` 消息（`proto/v3/generate.proto` 里的 `blocks`、`slots`、`cache_len` 字段），由 Python 侧的 attention kernel 直接使用。

有一处容易误解的地方：**块大小会向上取整**。`prefill_token_budget` 在进入 `next_batch` 前会被处理成：

```rust
let prefill_token_budget = prefill_token_budget.div_ceil(self.block_size) * self.block_size;
```

也就是说如果预算是 4096、block_size 是 16，实际预算是 4096（正好整除）；如果预算是 1000，实际是 1008。多出来那 8 个 token 不浪费——它们正好对上一个完整的物理块，避免块半满导致 Paged Attention 内部要再做一次处理。

## 设计取舍

**为什么用 Actor 而不是 `Mutex<VecDeque>`？** 最简单：串行化。你不可能在“拿锁 → 分配块 → 检查预算 → push 回队列”这四步中间插入别的请求修改队列，否则预算算出来的值立刻失效。用锁就得把整段逻辑包进临界区，async 里持锁是危险信号。Actor 模式把临界区交给一个任务独占，其他任务通过 `oneshot` 拿结果——**代价**是每次 `append` / `next_batch` 都有一次跨任务的 channel 往返开销。在 `max_concurrent_requests = 128`、`next_batch` 每解码一步就调一次的场景下，这点开销可以忽略；但如果将来要做到每秒几十万次调度，这就成了瓶颈。

**为什么 `min_size` 允许变 `None`？** 这是延迟和吞吐的权衡旋钮。默认 `waiting_served_ratio = 1.2` 意味着：解码 20 个 token 内，新请求必须够大才能进；超过 `max_waiting_tokens` 就放弃门槛。没有这个旋钮，长解码请求会永远堵死新人；门槛设太严，又会让新来的小请求等到世界末日。TGI 选的是**由解码进度来驱动门槛**，而不是按时间，因为时间在不同硬件上差异太大，token 数更稳定。

**为什么不一开始就把所有能塞进去的请求都塞进去？** 因为**解码也是要预算的**。你塞一个 `max_new_tokens = 512` 的请求进来，它不止占了 prefill 的空间，还占了未来 512 步解码的位置。如果一开始塞得太满，新一轮请求就没地方插了，continuous batching 退化成静态 batching，吞吐直接腰斩。

**chunking 的代价**：支持 chunking 时，超长请求会被切成若干块分几次 prefill。好处是长输入不再阻塞队列——一个大请求只占一段预算，剩下的时间给短请求。坏处是**首 token 延迟变长**：用户要等到所有 chunk 都 prefill 完才能看到第一个 token。所以 chunking 一般默认关闭，只有 `--max-batch-prefill-tokens` 明显小于长请求输入长度时才需要它。

**HPU 这样的设备怎么办？** `requires_padding = true` 时压根没有 `block_allocator`，走的是纯 token 计数路径：把 `max_input_length × batch_size` 当 prefill 预算，`max_new_tokens × batch_size` 当解码预算。简单有效，但失去了 prefix caching 和显存的部分复用能力——这就是为什么 padding 类设备在长 prompt 场景下吞吐通常落后。

**故障边界**：如果一个块分配请求发出后 `BlockAllocator` 任务 panic 了，`oneshot` 的 `await` 会直接 panic——`queue.rs` 里所有 `unwrap()` 都是这个意思。这是有意的：块分配器崩溃之后继续跑只会产生更诡异的内存 bug，不如让整个 backend 崩掉，交给健康检查去恢复。

## 面试视角

**Q1：TGI 的 Queue 为什么是一个 mpsc 通道 + 后台任务，而不是共享数据结构？**

回答骨架：机制上，队列状态（`VecDeque`、`BlockAllocator`、`next_batch_id`）不能被多个 async 调用者同时修改，否则预算计算会失效；用锁意味着 `next_batch` 里那段“分配块 → 检查预算 → 可能 push 回”的逻辑要整段加锁，async 持锁容易死锁。Actor 模式把临界区交给一个独占任务，其他任务只发消息。代价是每次调度多一次 channel 往返；但对 128 并发 + 每步解码一次调用的量级，开销可忽略。边界：如果要做到每秒百万次调度，这个设计会成为瓶颈，需要换成 lock-free 或 batching 通道。**常见坑**：说“为了性能所以用 Actor”——错，第一动机是正确性，性能反而是次要的。

**Q2：`waiting_served_ratio` 和 `max_waiting_tokens` 分别解决什么问题？**

回答骨架：这两个参数控制**插队策略**。`waiting_served_ratio`（默认 1.2）要求新进来的这一拨至少比现有批次大 20% 才能插进来，避免小请求稀释现有批次的计算效率；`max_waiting_tokens`（默认 20）是超时兜底——已经解码 20 个 token 还没拼上新批次，就放弃 ratio 门槛，让新请求进来。这是延迟和吞吐的经典权衡：门槛太严，新请求饿死；门槛太松，每步都在拼批次，计算效率下降。边界：`support_chunking` 的模型这两个参数会被直接忽略（见 `backend.rs:37` 的警告），因为 chunking 让预算天然可以填满，不需要这个启发式。**常见坑**：以为是“队列长度上限”——不是长度，是“等多久”的 token 计量。

**Q3：为什么 `next_batch` 里块分配失败就 `break`，而不是继续看下一个条目？**

回答骨架：块分配失败通常意味着 `token_budget` 耗光——所有请求共享同一个显存池，当前请求要不到块，后面的请求更不可能要到。继续尝试会白跑一遍 radix trie 命中检查，开销不便宜。而且一旦顺序被打乱，队列就变成了“谁运气好谁先跑”，公平性丢失。所以 `push_front` 放回去，把机会留给下一次 `next_batch`。**常见坑**：误以为这是 FIFO 队列——其实它是“FIFO + 预算闸门”，闸门一关整队都停下。

**Q4：`prefill_token_budget` 为什么要向上对齐到 block_size 的倍数？**

回答骨架：Paged Attention 的显存分配单位是块（block_size 通常是 16），每个请求持有的块必须整块分配。如果预算停留在 100 这个不对齐的值，构造 batch 时要么浪费 12 个槽，要么让碎片化扩散到整块。向上取整到 1008 让每个请求都能正好落在整数个块上。代码在 `queue.rs:250` 附近。代价是实际 batch 计算量可能超出配置的预算几个 token，但这种溢出发生在模型的 attention kernel 内部，不改变显存总量。**常见坑**：以为对齐是“为了代码好看”——其实是为了和 Paged Attention 的物理块边界严格对齐。

**Q5：支持 chunking 之后，为什么 `next_batch` 里那条 chunk 分支要直接 `break`？**

回答骨架：因为 chunking 的语义是“**一个请求可以拆开**”，不是“多个请求可以挤进一个 chunk”。如果当前请求已经吃满预算、切出 `chunk_len` 放进去，再处理下一个条目就意味着预算已经超了。所以这里 `break` 是必须的——把剩下的请求留给下一轮。另一个细节：`chunk_len = 0` 时请求会被放回去，因为“没有 token 算不动”。**常见坑**：以为 chunking 会让一批里塞更多请求——恰恰相反，chunking 允许的是单个长请求被切小，批总大小的上限反而更硬。

## 下一站

到这里，一次完整的“排队 → 组批 → 下发”的闭环就清楚了：`Infer` 校验请求 → `Backend::schedule()` 塞进 `Queue` → `queue_task` 在后台组出 `Batch` → `batching_task` 用 gRPC 把批次发给 Python。

可是——`Batch` 到了 Python 侧之后呢？`PrefillRequest` 里的 `blocks` 和 `slots` 怎么变成 attention kernel 真正读写的显存？一个 prefill 和一串 decode 又如何共享同一个 `CachedBatch`？这些问题的答案，在下一章的 [Batch](05_batch.md) 里。