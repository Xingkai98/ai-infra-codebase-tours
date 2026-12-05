# Chapter 5: WaitingQueue

先看两个真实现场。

第一个：你部署了客服机器人，给「退款」类请求设了 `priority = 10`，指望它们先被处理。上线后延迟没有任何变化。你把 `priority` 从 10 改到 100，还是没变。你以为优先级没生效，其实它**根本没有被读**。

第二个：压测时 300 个请求同时打进来，第一批 8 个进了模型，剩下 292 个在等。其中某个请求因为 KV cache 不够被调度器「退回来」了一次，结果它排到了队尾，比它晚到 200ms 的请求反而先跑完了。

第一个现场是这套代码「不做的事」，第二个现场恰恰是这套代码**刻意不做错**的事。两个答案都在同一个文件里：`tensorrt_llm/_torch/pyexecutor/scheduler/waiting_queue.py`。

## 它在链路里的位置

第 4 章的 [GenerationExecutor](04_generationexecutor.md) 是前台：接单、编号、把订单递进后厨。但后厨只有那么大——`max_batch_size` 和 KV cache 预算决定了同一时刻能被计算的请求数，这两个上限来自第 1 章的 [LlmArgs](01_llmargs.md)。多出来的单子去哪？它们进 `WaitingQueue`。

一句话定义：`WaitingQueue` 是「还没轮到算的请求」的容器，它只回答一个问题——**下一个该谁上**。

这里必须先把两件事分开，否则后面全乱：

- **`WaitingQueue` 只管顺序**：谁在前、谁在后。它不知道 KV cache 还剩几块，也不知道这一批的 token 总数会不会超。
- **调度器只管可行性**：这一批放不放得下。它从队头拿候选，算一算，放不下的还回去。

类比银行大厅：叫号机只负责排号顺序，柜台只负责「这单业务现在能不能办」。柜台发现材料不齐，会让客户回座位等——但**保留原来的号**，不是重新取号。这个「保留原号」的动作，就是本章的技术核心 `prepend`。

顺带说一个连续性的点：你到底用哪种排队策略，是在第 1 章 [LlmArgs](01_llmargs.md) 那一层配的。`WaitingQueuePolicy` 就是从 `tensorrt_llm.llmapi.llm_args` 导进来的，见 `tensorrt_llm/_torch/pyexecutor/scheduler/waiting_queue.py:26`。配置对象决定「开哪种队」，队列自己只管实现。

## 抽象基类：七个动作

`class WaitingQueue(ABC)` 定义在 `tensorrt_llm/_torch/pyexecutor/scheduler/waiting_queue.py:114`。它规定每个实现必须会做七件事：

| 动作 | 语义 | 谁调 |
| --- | --- | --- |
| `add_request` / `add_requests` | 入队 | executor |
| `pop_request` | 出队，真正取走 | scheduler |
| `peek_request` / `peek_requests(k)` | 只看不取 | scheduler |
| `prepend_request` / `prepend_requests` | 放回队头 | scheduler |
| `remove_by_ids` | 取消（客户端断开、超时） | executor / scheduler |
| `__bool__` / `__len__` / `__iter__` | 容量与遍历 | 各处 |

关键在 `peek` 和 `prepend` 这一对。调度器不能「先 pop 出来再决定放不放得下」，因为 pop 之后位置就丢了；它必须先 `peek_requests(k)` 看看前 k 个是谁，算一算放得下几个，只对真正要跑的调 `pop_request`，剩下没跑的用 `prepend_requests` 放回去。

`peek_requests` 的 docstring 里有一句硬要求（`waiting_queue.py:141`）：实现**不能**为了取前 k 个就把整个队列复制或排序一遍。原因很朴素——调度器每个 iteration 都可能调一次，队列可能有上万条。这条约束直接决定了后面两个实现的数据结构选择。

## FCFS：一个 deque 就够了

`FCFSWaitingQueue`（`waiting_queue.py:202`）是最朴素的实现：

```python
def pop_request(self) -> RequestQueueItem:
    """Pop a request from the queue according to FCFS policy."""
    request = self._queue.popleft()
    self.queued_load.discard(request.id)
    return request
```

（`waiting_queue.py:237`）

底层就是一个 `collections.deque`。`add_request` 是 `append`（`waiting_queue.py:225`），`pop_request` 是 `popleft`，`prepend_request` 是 `appendleft`（`waiting_queue.py:255`），`peek_requests(k)` 直接用 `itertools.islice`（`waiting_queue.py:251`）——全是 O(1) 或 O(k)。没有堆，没有比较，没有计数器。这是最快的路径。

代价写在 `_warn_if_priority_set` 里（`waiting_queue.py:212`）：如果有人给请求设了非默认 priority，FCFS 会打一条 warning 然后**无视它**。这正是现场一的答案。它用了 `logger.warning_once` 加一个 key（`waiting_queue.py:219`），整个进程只打一次——否则高并发下这条日志会把磁盘写满。

所以第一个现场的正确修法不是调大 priority，而是在配置里把策略换成 `WaitingQueuePolicy.PRIORITY`。

## Priority：堆，加两个计数器

`PriorityWaitingQueue`（`waiting_queue.py:288`）看起来只是「把 deque 换成 heapq」，但有三个人人会踩的坑。

**坑一：Python 的 heapq 是小顶堆，而我们要 priority 大的先出。** 所以存负数。priority 10 存成 `-10`，比 priority 1 的 `-1` 更小，先出队。这就是 `-self._get_priority(item)` 那一位。

**坑二：priority 相同时，堆会继续比较元组的下一个元素。** 如果第二位还是相等，就会去比较 `RequestQueueItem` 对象——它没有 `__lt__`，直接 `TypeError`。解法是在第二位放一个严格单调递增的计数器 `next(self._counter)`。因为任意两条 entry 的前两个元素都不可能相同，第三个元素永远不会被比较。

**坑三：prepend 怎么办？** 放回队头的请求 priority 没变，如果给它一个新的递增计数器，它会排到**同优先级**所有现存请求的后面——也就是队尾，而不是队头。所以需要一个反方向的计数器：

```python
def _push_front(self, item: RequestQueueItem) -> None:
    entry = (-self._get_priority(item), next(self._prepend_counter), item)
    heapq.heappush(self._heap, entry)
    self.queued_load.add(item)
```

（`waiting_queue.py:329`）

那个 `_prepend_counter` 初始化成 `itertools.count(-1, -1)`（`waiting_queue.py:316`），也就是 -1, -2, -3……全是负数，永远小于正常入队的非负计数器。于是「放回队头」在同优先级里真的排在队头，而在不同优先级之间，高优先级的负数 entry 依然压过低优先级的一切。

这三条合起来，就是基类 docstring 里那句契约（`waiting_queue.py:154`）的可操作定义：放回队头的请求，不能输给「比它晚到 + 同优先级」的请求。**这就是「公平」在代码里的意思。**

## 一个容易被忽略的对象：QueuedLoadTracker

`QueuedLoadTracker`（`waiting_queue.py:32`）不保存 Request 对象，但维护四个聚合计数以及按 id 的元数据/引用计数：context 请求数、context token 数、generation 请求数、generation KV token 数（`waiting_queue.py:47`）。

问题从哪来？调度器每次迭代都想知道「队列里还有多少活」，好估算吞吐、决定要不要提前做准备。如果每次都扫一遍队列求和，那就是 O(n) 乘以每个 iteration，直接变成瓶颈。

解法是增量维护：进队加，出队减。但里面有三个细节值得看：

**细节一：同一个 request id 可能对应多条 item。** 一个请求被 pop 又 prepend，或者带 beam 的请求，都可能重复出现。所以 `self._entries` 里存的是 `[is_gen, tokens, 引用计数]`，token 只在**第一次**加入时计入，**最后一次**离开时才扣掉（`waiting_queue.py:58`）。这保证了 put-back 路径不会让计数虚高。

**细节二：`totals(excluded_ids=...)` 支持「排除」。** 已经知道被 abort 但还没从队列里删掉的请求，可以在查询时减掉，而不修改内部状态。成本是 O(len(excluded_ids))，不是 O(queue)。

**细节三：token 数不是简单的 `num_input_tokens`。** 看 `waiting_queue.py:64`：

```python
tokens = int(item.request.num_input_tokens
             + item.request.py_prompt_trimmed_prefix)
```

在 disaggregated prefill 这类场景下，prompt 的尾部可能已经被传输走了，本地只剩前缀。如果不把 `py_prompt_trimmed_prefix` 加回来，算出来的 token 预算会偏小，调度器会误以为队列比实际「轻」。

## 一次完整调度长什么样

```mermaid
sequenceDiagram
    participant C as Client
    participant E as Executor
    participant Q as WaitingQueue
    participant S as Scheduler
    participant M as ModelEngine

    C->>E: submit prompt with priority
    E->>Q: add request to tail
    Q-->>E: accepted and counted
    S->>Q: peek top k candidates
    Q-->>S: requests in pop order
    S->>S: try to fit KV cache and token budget
    S->>Q: prepend the ones that did not fit
    Q-->>S: original positions restored
    S->>M: run admitted batch
    M-->>C: streamed tokens
```

注意第五步和第七步之间的那段时间：请求在**队列外面**。这就是 `prepend` 存在的全部理由——队列必须能把「临时借出去看一眼的请求」原样收回来，否则公平性就断在这几百微秒里。

## 设计取舍

**取舍一：抽象基类 + 两个实现，而不是一个带参数的类。**
如果做成单类，`add_request` 里就得写 `if self.policy == FCFS: ... else: ...`，热路径上多一个分支，而且 FCFS 路径会白白背上堆和计数器的内存。现在的做法让 FCFS 保持 O(1) 无分支，代价是两条路径的语义必须靠文档对齐——FCFS 完全不知道 priority 是什么，只能 warn（`waiting_queue.py:212`）。

**取舍二：pop / peek 分离，而不是「预占」。**
另一种设计是 `pop` 时先标记「预占」，调度失败再 `unpop`。现在的设计让队列保持纯粹——它没有任何「中间状态」，更容易推理。代价是**契约必须被调度器严格执行**：只要有一条异常路径只 peek 没 prepend，请求就凭空消失了。

**取舍三：双计数器，而不是时间戳或重排。**
完全可以在 prepend 时带上「原始到达时间」，然后在堆里按 `(priority, arrival_time)` 排序。但那会让堆的比较逻辑变复杂，而且时间戳在分布式、时钟漂移的语境下不好定义。双计数器用的是纯逻辑序号（`waiting_queue.py:316`），确定、可复现、O(log n)。代价是计数器会一直增长——Python 大整数不会溢出，但堆里会长期堆积负数 entry，内存略微偏高。

**取舍四：`remove_by_ids` 是 O(n) 的立即删除。**
docstring 自己承认了这一点：O(n) 重建 + O(n) heapify。为什么不用「墓碑标记 + 惰性删除」？因为那会让 `peek_requests(k)` 从 O(k log k) 退化成不可估——你永远不知道要跳过多少个墓碑才能凑够 k 个。代价是**取消风暴**：如果一批客户端同时超时，每次 `remove_by_ids` 都是 O(n)，n 次就是 O(n²)。

**取舍五：`WaitingQueue` 不做限流，也不做超时。**
它不知道一个请求排了多久，也不管队头那个超长 prompt 会不会把后面全堵死。超时、取消、背压都在 executor 层处理。这让队列非常薄，代价是**队头阻塞**必须由上层解决。

**过载时会先坏在哪？**
最典型的是「优先级反转 + 队头阻塞」：一个高优先级请求需要等一大块 KV cache 释放才放得下，它会一直待在队头，`peek_requests(k)` 每次都返回它，调度器每次都算一遍放不下——纯浪费。其次是取消风暴触发 O(n²)。第三是计数漂移：只要有一条异常路径 pop 了却没 `discard`，`queued_load` 就会永久偏高，调度器会长期低估可用空间。

## 面试视角

**Q1：WaitingQueue 和调度器为什么要分开？为什么不让队列也知道 KV cache？**

答：队列只管**顺序**，调度器只管**可行性**，两者用 `peek` / `prepend` 这组契约解耦。KV cache 的状态每个 iteration 都在变（释放、复用、跨节点传输），队列缓存不了它；反过来，调度器也不该关心「同优先级谁先到」。代价是契约必须被严格履行——peek 过的请求要么 pop，要么 prepend，没有第三条路。
常见错误：答「合在一起能省一次函数调用」。省下来的是纳秒，付出的是队列语义被 KV cache 状态污染，`peek_requests` 再也没法做 O(k) 的最优遍历。

**Q2：FCFS 和 Priority 怎么选？priority 到底是什么语义？**

答：FCFS 是 deque，全 O(1)；Priority 是堆，O(log n)，同优先级内用递增计数器保证 FCFS（`waiting_queue.py:325`）。默认是 FCFS，此时传 priority 会被**忽略并告警**（`waiting_queue.py:212`）——这是最容易踩的坑。切换要靠配置层的 `WaitingQueuePolicy`（`waiting_queue.py:26`）。
常见错误：以为 priority 是**抢占式**的。它不是——它只影响「谁下一个进队被选」，已经在模型里跑的请求不会被踢出来。

**Q3：请求被调度器退回时，为什么不能简单 `add_request` 回去？**

答：`add_request` 会拿到一个新的、更大的计数器，在同优先级里排到所有现存请求后面，直接从队头掉到队尾，晚到的同优先级请求反超。所以要用 `prepend` 加反向计数器（`waiting_queue.py:316`），FCFS 里则是 `appendleft`（`waiting_queue.py:255`）。
常见错误：答「因为 append 更慢」。这是**正确性**问题，不是性能问题。

**Q4：`QueuedLoadTracker` 为什么要增量维护？直接用 `len(queue)` 不行吗？**

答：`len` 只给一个总数，而调度器需要按 context / generation 分开的请求数和 token 数，还要区分 prompt token 和 KV token。增量维护让每次查询是 O(1)，而扫描是 O(n) 乘以每个 iteration。里面还有两个坑：同一 id 的多条 item 要引用计数（`waiting_queue.py:58`），token 数要补上 `py_prompt_trimmed_prefix`（`waiting_queue.py:64`）。
常见错误：说「就是缓存一下长度」。漏掉了分类、引用计数和 prompt 裁剪这三点。

**Q5：`remove_by_ids` 是 O(n) 的，什么场景下会成为瓶颈？怎么缓解？**

答：它是重建 + heapify，单次 O(n)。真正的问题是批量取消——n 个客户端同时超时，n 次调用就是 O(n²)。缓解办法是把同一批取消合并成一次调用（`remove_by_ids` 接收的是 `set[int]`，本来就支持批量），或者把取消推迟到调度周期的边界统一处理。
常见错误：认为改成墓碑标记就能彻底解决。墓碑会让 `peek_requests(k)` 的「前 k 个」语义退化，需要用额外结构维护有效长度，复杂度反而更高。

## 下一章

现在你已经知道请求是怎么排队的了，但排队只是「等」，真正的问题是：轮到它之后，模型那边**凭什么**能一批一批地算？谁在管 KV cache 的分配和释放，谁在决定这个 iteration 到底塞多少 token 进去？

带着这个问题翻到第 6 章 [ModelEngine](06_modelengine.md)，看看队列交出第一批请求之后，引擎里发生了什么。