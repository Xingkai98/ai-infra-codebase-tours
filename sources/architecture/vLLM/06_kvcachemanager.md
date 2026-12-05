# Chapter 6: KVCacheManager

假设你的 vLLM 服务刚上线，1000 个用户同时发来请求，而每个请求的 prompt 都以完全相同的 3000 token 系统提示词开头。如果系统每次都老老实实把这 3000 token 重新算一遍，那 GPU 上 90% 的热量都浪费在重复劳动上。

可如果反过来问：**这 3000 token 算出来的 KV 缓存，能不能像图书馆里已经整理好的书页一样，被后来的人直接借走？** 能借多少？借到一半来了个新请求要抢位子怎么办？一块“书页”什么时候才能从书架上撤掉？

负责回答这三个问题的，就是本章的主角：`KVCacheManager`。

前三章 [VllmConfig](01_vllmconfig.md)、[WorkerBase](04_workerbase.md)、[Executor](05_executor.md) 一次比一次更靠近真实硬件：配置定好了、每张卡有人干活了、多卡之间有人喊号了。但谁都没回答一个关键问题：**模型跑出来的那些 K/V 向量，到底放在显存里的哪个格子？** 这份格子管理的工作，就是 `KVCacheManager`。

---

## 一、图书馆管理员的三个抽屉

先看 `vllm/v1/core/kv_cache_manager.py` 里这个类的骨架：

```python
class KVCacheManager:
    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        scheduler_block_size: int,
        hash_block_size: int,
        ...
    ) -> None:
```

（`vllm/v1/core/kv_cache_manager.py:130` 附近，行号待核）

参数很多，但它的职责只有三块，对应三个抽屉：

1. **分配（allocate）**：新请求进来，从显存池里给它划几块地。
2. **复用（reuse）**：新请求的 prompt 前缀如果和某个历史请求一模一样，把那些历史块直接“借”给它。
3. **回收（free）**：请求结束或被抢占时，把块还回去；引用计数归零的块还能留在缓存里当“孤儿页”，等下一次前缀命中。

这三件事合起来，就是“显存里的记忆如何存放”的全部答案。

---

## 二、借阅凭证 KVCacheBlocks

调度器和 `KVCacheManager` 之间的接口不是裸的 `block_id` 列表，而是一个包装：

```python
@dataclass
class KVCacheBlocks:
    blocks: tuple[Sequence[KVCacheBlock], ...]
```

（`vllm/v1/core/kv_cache_manager.py:35` 附近，行号待核）

`blocks[i][j]` 表示**第 i 个 KV cache group 的第 j 块**。为什么要有 group 这一层？因为现代模型不一定只有一种注意力层：Llama 是全注意力，Mamba 是状态空间层，混合模型里两个 group 的 block_size 都可能不一样。把 group 放在外层，是为了将来允许不同 group 有不同的 block 尺寸，而不会打破“请求必须等长”的假设——注释里专门强调了这一点。

`KVCacheBlocks` 还提供 `get_block_ids()`，把内部的 `KVCacheBlock` 对象翻译成纯粹的 `int` 列表，交给 Worker 使用。**这就像图书馆的索书号**：读者只看到编号，看不到编目员内部怎么分类。

---

## 三、前缀命中的核心逻辑

`get_computed_blocks` 是本章的主角函数。把它的行为拆成三段：

```python
if not self.prefix_cache_lookup_enabled(request):
    return self.empty_kv_cache_blocks, 0, 0
```

（`vllm/v1/core/kv_cache_manager.py:350` 附近，行号待核）

**第一段：先判断要不要查**。如果 caching 被关掉了，或者这个请求显式声明跳过读缓存（比如需要 prompt logprobs、或者做 pool 时要求把 prompt 全部重算），就直接返回空，不去打扰 block pool。

```python
max_cache_hit_length = request.get_max_cache_hit_length(max_cache_hit_length)
computed_blocks, num_new_computed_tokens, num_uncached = (
    self.coordinator.find_longest_cache_hit(
        request.block_hashes, max_cache_hit_length, request.num_tokens
    )
)
```

（同上，行号待核）

**第二段：找最长命中**。注意关键点：`max_cache_hit_length` 默认是 `prompt_length - 1`。**最后一个 token 永远重新算。** 为什么？因为要拿到 logits。如果整段 prompt 都命中缓存、不重算一个 token，采样器就无从采样。代价是可能多算一整个 block，但相比“完全无法生成”是值得的。

**第三段：发事件。** 命中之后，如果开了 `kv_cache_report_mode = "full"`，会发 `BlockStored` 事件，通知外部网关“这些块已经被别人复用了，你可以来 sync”。这是跨副本分流的钩子，和本章主线无直接关系，但能看出 `KVCacheManager` 不只是块池管理员，还是缓存视角的信息出口。

---

## 四、一条请求穿过 KVCacheManager

下面这张序列图把整条链路串起来：

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant M as KVCacheManager
    participant B as BlockPool
    S->>M: 新请求到达 请给我可复用的前缀块
    M->>B: 按 block hash 查最长命中
    B-->>M: 返回命中长度与块索引
    M->>M: 计算还需要分配多少新块
    M-->>S: 借用凭证 KVCacheBlocks
```

四个参与者、四条消息，这就是调度器每次要进入模型前向之前必须走的路。

- **Scheduler 先问 `KVCacheManager`**：按 prompt 哈希算一遍命中。这一问的答案直接决定 `num_computed_tokens` 一开始就是多少——也就是说，命中多少，Prefill 的行程就少多少。
- **BlockPool 是真正记账的仓库**：它维护每个 block hash 对应的 block、引用计数、空闲链表。`KVCacheManager` 自己不算命中，它只是把 `request.block_hashes` 送到 `coordinator.find_longest_cache_hit`。
- **`KVCacheBlocks` 最后回给 Scheduler**：凭证带回 job，Scheduler 拿去给 Worker 的 attention 后端拼 block table。

请求结束或被抢占时，调度器会反过来调用 `KVCacheManager.free` 之类的入口，把块还回去。这里最重要的一条规则是：**引用计数为零 ≠ 立刻释放**。没人用的块仍然留在 prefix cache 里，等着下一次命中；只有当显存紧张到必须挤占时，才真正被回收。这个设计让缓存有“遗忘”的滞后，但也正是它能把命中率做高的原因。

---

## 五、为什么要多一层 Coordinator

你在图上已经看到 `coordinator`。为什么不直接是 `KVCacheManager` + `BlockPool` 两层，而要中间插一个 Coordinator？

因为混合模型。Llama 只有全注意力，KV 缓存就是平铺的 K/V 张量；但 Qwen2-Next、Jamba 这类混合了 Mamba/滑窗注意力的模型里，不同层的缓存结构完全不一样。有的层缓存状态矩阵，有的层缓存固定窗口的 K/V。`HybridKVCacheCoordinator` 的职责就是**把“求最长公共前缀”这个语义，推广到多个异构组上**。

`self.prefix_probe_group_ids` 那一段代码就是这个问题的直接体现：

```python
self.prefix_probe_group_ids = [
    manager.kv_cache_group_id
    for manager in self.coordinator.single_type_managers
    if isinstance(manager, FullAttentionManager)
    and manager.block_size == hash_block_size
]
```

（`vllm/v1/core/kv_cache_manager.py:170` 附近，行号待核）

只有 block_size 恰好等于 `hash_block_size` 的全注意力组，才适合拿来做前缀探测。其他组（V 维不同、block 尺寸不同、Mamba 状态）要么没法按哈希对齐，要么语义不同。**Coordinator 的核心价值，就是把这种“部分组适合探测、部分组只能跟着搭车”的异质性关在下面**，让 Scheduler 看到的接口始终是统一的 `KVCacheBlocks`。

类比一下：图书馆里既有大开本画册、又有小册子。`KVCacheBlocks` 是索书号，`Coordinator` 是编目员；编目员知道哪类书能按页码对齐跨馆借，哪类只能整本借。

---

## 六、设计取舍

**为什么用引用计数而不是“用完即焚”？** 因为复用的价值全部来自“别人还用得上”。如果每次请求结束就把块清空，prefix caching 的命中率会掉到接近零。代价是显存必须能容忍“已没人用但还没被回收”的块；这就是 `watermark` 存在的原因——`watermark_blocks = int(watermark * num_blocks)`，留出一部分块永远不允许被普通分配吃掉，避免一有请求进来就疯狂 preempt。可以理解为：**缓存不主动清，只在真正需要时按 LRU 清**。

**为什么最后一个 token 永远重算？** 这是在“命中率”和“能采样”之间的硬取舍。你也可以选择让命中的 prompt 直接跳过前向、只拿最后一个 token 单独算一次，但那会多引入一整条特化的执行路径，收益和复杂度不成正比。现在的做法是最省事的：**牺牲一个 block 的命中，换采样的正确性**。

**为什么 hash 前缀缓存粒度是 block？** 如果按 token 粒度命中，命中位置不一定会 block 对齐，导致所有 block 都要重新搬运。按 block 哈希做命中，命中一定 block 对齐，`allocate_slots` 可以直接把已有整块挂到 block table 末尾。代价是：不到一个 block 的前缀命中也用不上，`hash_block_size` 必须和 kernel block size 保持一致（`prefix_probe_group_ids` 的筛选就是在做这个对齐）。**高负载下的破绽**：极致情况下如果一个请求的 prompt 长度刚好差一点没凑满一个 block，它和相邻请求共享的几乎所有 token 缓存都用不上，这时高并发下的 prefix 命中率会抖动。

**为什么 `KVCacheBlocks` 要用外层 tuple？** 因为调度器和 Worker 之间可能跨进程，谁改了这份“借阅凭证”都可能让另一侧崩溃。`blocks` 外层 tuple 提供的是有限防误用/接口约定，只限制元素替换；若需要不可变，应使用 `frozen=True` 且内层用 tuple。

---

## 七、面试视角

1. **“Prefix caching 怎么判断一个请求能复用前面的多少 token？”**
   答题骨架：调度器把 prompt 按 block_size 切块、每块算哈希（`request.block_hashes`）→ `KVCacheManager.get_computed_blocks` 拿到 block 哈希序列，交给 `coordinator.find_longest_cache_hit` → 后者在 `BlockPool` 里做最长前缀匹配 → 返回命中的块表、命中 token 数、未命中长度。上限 `num_tokens - 1` 保证最后一个 token 一定重算，才能采样出 logits。最后 `record_prefix_cache_stats` 记下命中率。
   常见坑：以为命中是“逐 token”匹配。实际上必须按 block 哈希对齐，否则 block table 拼不出来。

2. **“为什么你们需要 Coordinator 这一层，直接用 BlockPool 不行吗？”**
   答题骨架：BlockPool 只关心“每一块是否被占”，不关心“这一块属于哪类注意力层”。混合模型里不同层的 KV 结构不一样（SlidingWindow / FullAttention / Mamba），前缀命中的语义不能简单地跨层对齐。Coordinator 把各组拆开管理，再合成一个全局命中结果。`prefix_probe_group_ids` 就是在挑出“哪些组的 block_size 等于 hash_block_size、可以拿来做前缀探测”的。
   常见坑：把 Coordinator 混同为 BlockPool 的一层包装。它其实承担的是**多组前缀对齐**这件事。

3. **“引用计数为零的块，什么时候真正被释放？”**
   答题骨架：不会立刻释放。孤儿块还挂在 prefix cache 里，等一次后续请求命中可以复活。只有当显存池中“空闲链表 + 还没被淘汰的 orphan”都加起来都不够分配时，才由 BlockPool 走 LRU 淘汰。`watermark` 就是给这种淘汰留的缓冲——它保证有多少块永远不属于“可以被淘汰”的范畴，避免一有并发压力就进入 preempt 抖动。
   常见坑：把“引用计数归零”说成“立刻回收”。这会把命中率打回零。

4. **“KVCacheManager 怎么处理混合模型？”**
   答题骨架：一个模型可能有多个 KV cache group，每个 group 有不同的 `block_size`、不同的 attention kind。`KVCacheBlocks.blocks[i][j]` 的 i 维就是 group。`HybridKVCacheCoordinator` 分别管每个组，最后合并出一个按照 group 分层的命中结果。Mamba 这类状态型缓存还有特殊的 `state_checkpoint_alignment` 对齐要求，不是简单的 block_size 对齐。
   常见坑：以为“所有层 KV 形状都一样”。这是从 Llama 推广出去最容易犯的错。

5. **“为什么 `KVCacheBlocks` 要包一层，不直接返回 `list[list[int]]`？”**
   答题骨架：第一，屏蔽内部结构（`KVCacheBlock` 对象、group、null block 等），让 Scheduler 只看到 `KVCacheBlocks` 这一个类型。第二，`new_empty()` 每次创建空实例。第三，未来想让不同 group 有不同 block_size 时，只要扩展 `get_block_ids`，Scheduler 不用改。
   常见坑：只答“为了好看”。实际是为了防止未来 group 语义变化时接口跟着爆炸。

---

调度器现在知道该给请求分配多少块、能复用多少了。接下来一个自然的问题：**这些信息最终怎么变成“这一轮跑哪些请求、各跑多少 token”的决策？** 那就是下一章 [SchedulerInterface](07_schedulerinterface.md) 要登场的舞台——它会把 `KVCacheBlocks`、请求优先级、chunked prefill 预算全部糅在一起，输出一份**这一轮要跑什么**的清单。