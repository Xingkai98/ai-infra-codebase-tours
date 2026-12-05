# Chapter 7: SchedulerInterface

想象一个繁忙的十字路口：四个方向都有车在等，路面一次只容得下一列车队通过。谁先走、走多少、要不要给左转车留一条道——这些都不由司机决定，而由信号灯控制器决定。控制器看的是全局：哪个方向堵了多少车、对面路口清没清空、左转车会不会被直行车卡死。

vLLM 的 GPU 就是这样一个路口。**每一步前向（iteration）就是一次绿灯窗口**，GPU 的算力、显存、KV cache 预算有限，同一时刻只允许一批 token 通过。谁进入这一步？每个请求算多少 token？chunked prefill 要不要让路？这些不是模型的活，也不是 Worker 的活，而是本章主角 `SchedulerInterface` 的活。

在看到骨架之前，先把场景铺开：请求从 [LLMEngine](08_llmengine.md) 那一层排队进来；KV cache 的格子由 [KVCacheManager](06_kvcachemanager.md) 管理；真正的 token 前向由 [Executor](05_executor.md) 分发到各张卡上的 [WorkerBase](04_workerbase.md)。调度器站在中间，手里拿着一个持续每步都在转的转盘。

## 一、调度器到底在决定什么

把 `schedule()` 的 docstring 翻译成大白话，就三件事（`vllm/v1/core/sched/interface.py:54`）：

> 这一步，谁的 token 进 GPU；每个请求算多少个 token；顺便捎带哪些元数据给模型 runner。

它产出的是一个字典，键是 `req_id`，值是这一步打算给这个请求算的 token 数。这个数字有三种典型取值：

- **新请求**：等于（或接近）它的 prompt 长度，一次把整个 prompt 塞进去算；
- **decode 阶段的请求**：通常是 `1`，因为它已经自回归地一步一个 token 在吐；
- **chunked prefill 中的请求**：某个中间值，因为 prompt 太长，一步算不完，只能切片分批算。

所以调度器不是"排队叫号"这么简单，它同时在做**批处理**（为了吞吐）和**公平性**（为了延迟）。路口信号灯只决定谁先过，vLLM 的信号灯还得决定"这一波绿灯能过几辆车、每辆车还能拖几节车厢"。

## 二、接口骨架：三个核心方法

`SchedulerInterface` 是一个纯抽象基类，定义在 `vllm/v1/core/sched/interface.py:38`。它的 `__init__` 里接收的东西就是它赖以做出决定的全部输入：

```python
def __init__(
    self,
    vllm_config: "VllmConfig",
    kv_cache_config: "KVCacheConfig",
    structured_output_manager: "StructuredOutputManager",
    block_size: int,
    hash_block_size: int,
    ...
) -> None:
```

`vllm_config` 提供"餐厅总单"（参见第 1 章 [VllmConfig](01_vllmconfig.md)），里面已经写好了 `max_num_seqs`、`max_num_batched_tokens`、是否开启 chunked prefill 等硬性约束；`kv_cache_config` 决定这一步 KV 显存能容纳多少请求；`structured_output_manager` 在受约束解码（如 JSON schema）时决定 grammar bitmask 怎么生成。至于 `block_size` / `hash_block_size`，是给 [KVCacheManager](06_kvcachemanager.md) 的对齐参数——调度器在算 token 数时得和块大小对齐，否则一次分配会浪费半个块。

真正干活的三个方法，形成一轮"前向—回收"的闭环：

**`schedule()`** 在 `vllm/v1/core/sched/interface.py:54`：它被引擎 core 循环反复调用，每次对应**一次**模型前向。输入是「要不要节流 prefill」这个开关，输出是一个 `SchedulerOutput`。

**`update_from_output()`** 在 `vllm/v1/core/sched/interface.py:93`：前向跑完后，引擎把模型 runner 的产物（新采样出的 token、draft token、KV connector 输出等）塞回调度器，调度器据此更新每个请求的 `num_computed_tokens`、检测 `finished`、必要时把请求移出 running 队列，并把结果按"客户端索引"打包返回。

**`add_request()`** 与 **`finish_requests()`** 是两个边界方法：前者把新请求插到 waiting 队列，后者在客户端 abort 或前端检测到 stop string 时把请求清理出去。注意 `finish_requests()` 的返回类型是 `list[Request]`——**只返回真正被终止的那些**，已经在 finish 流程里处理过的不重复返回。

这三步之间没有任何"锁"，整个调度器是**单线程**运行的（EngineCore 的 busy loop 里），这一点非常重要：它意味着 `schedule()` 内部可以放心地读改内部状态，不需要任何并发保护。

## 三、一轮调度的完整生命线

把这三个方法串起来，会看到一条清晰的序列：引擎要求调度 → 调度器向 KV cache 要格子 → 产出计划 → Executor 开火 → 结果回灌。

```mermaid
sequenceDiagram
    participant E as Engine
    participant S as Scheduler
    participant K as KVCacheManager
    participant X as Executor
    participant W as Worker

    E->>S: Schedule next step
    S->>K: Allocate blocks for chosen requests
    K-->>S: Block ids and hit info
    S-->>E: SchedulerOutput plan
    E->>X: Execute model with plan
    X->>W: Forward pass on each device
    W-->>X: Sampled tokens
    X-->>E: ModelRunnerOutput
    E->>S: Update state with results
    S-->>E: Per request outputs
```

注意四个要点。第一，**调度时就要向 KV cache 借块**，不是在执行时借的——因为 `SchedulerOutput` 里必须包含 block table 的预分配结果，Worker 前向时才能直接按块索引读写。第二，**`SchedulerOutput` 是异步计划而不是同步命令**，引擎拿到它之后可以去干活，但结果什么时候回来、回来几条，调度器并不假设。第三，**`update_from_output()` 返回的不是 `SchedulerOutput` 而是 `dict[int, EngineCoreOutputs]`**——以 client index 为键分组，因为一个 DP 部署里可能有多个客户端进程（`vllm/v1/engine/llm_engine.py` 里的 `client_count` 就是这个概念），每个客户端只关心自己的请求。第四，**调度器和 Executor 之间没有直接引用**，两者通过 `SchedulerOutput` 这个纯数据结构握手，这是它们能跑在不同进程里的前提。

## 四、PauseState：三种刹车力度

`vllm/v1/core/sched/interface.py:24` 定义了一个三档枚举 `PauseState`：

```python
UNPAUSED = 0
PAUSED_NEW = 1
PAUSED_ALL = 2
```

- **UNPAUSED**：正常，所有人都能调度；
- **PAUSED_NEW**：新请求不许进，但 running 里或已经持有 KV 块的请求继续跑。这档用于"软暂停"——比如权重热更新前的准备阶段，你得让已经在飞的请求落地；
- **PAUSED_ALL**：谁都不许跑。用于 sleep 模式下的显存回收，或者 engine 在做一些与请求状态强耦合的全局操作（比如 `reset_prefix_cache(reset_running_requests=True)`）。

如果只用一个布尔量，你区分不出"只停新的"和"全停"——前者可以让在飞的请求体面收尾，后者则必须立刻停。三档枚举的代价是调度路径上每条分支都要检查 pause 状态，好处是运维侧（`LLM.pause()` / `LLM.resume()` 这类接口）能表达得更精确。

## 五、AsyncScheduler：为流水线留出占位符

严格来说 `SchedulerInterface` 只有 `interface.py` 这一份抽象，但实现层有一个值得单独一提的子类——`AsyncScheduler` 在 `vllm/v1/core/sched/async_scheduler.py:10`。它只做了一件事：覆写 `_update_after_schedule()`，在父类完成调度决策之后，额外为每一个还在跑 decode 的请求**预留输出占位符**。

```python
request.num_output_placeholders += (
    self.num_sampled_tokens_per_step + cur_num_spec_tokens
)
request.num_output_placeholder_steps += 1
request.spec_token_ids = spec_token_placeholders
```

为什么需要占位符？因为在 PP（pipeline parallel）或 speculative decoding 下，一次前向可能产生多于 1 个 token 的"未来结果"，而调度器的 `num_computed_tokens` 只能记"已经算完的"。保留位让主调度器在下一轮 `schedule()` 时**知道有多少输出还在路上**，不至于重复分配。这就像一个在途订单的"预占号"：虽然货还没出库，但库存已经被锁定，别的订单别想抢。

`AsyncScheduler` 还顺手维护了 `next_decode_eligible_step`（`vllm/v1/core/sched/async_scheduler.py` 中的 `decode_stagger` 变量），让 PP 环境下同一个请求的下一次 decode 调度要隔几个 step——这是给流水线各段留出对齐窗口。这些细节不需要在 `SchedulerInterface` 里暴露，因为 `_update_after_schedule` 是个 protected 方法，具体实现自己消化即可。这就是"接口抽象"和"实现定制"分层的好处。

## 六、那些不显眼但重要的接口

`SchedulerInterface` 上还挂着一串"辅助方法"，它们每一个都能对应一个真实运维场景：

- **`has_unfinished_requests()`**：引擎 core 循环退出条件就靠它。注意它和 `has_finished_requests()` 不一样：后者判断的是"上一轮里终止的请求，需要下一轮把清理信息再带一次给 model runner"。两者分开，是因为在 DP attention 场景里，节点可能"没有未完成请求，但有清理待发"，这时不能停。
- **`reset_prefix_cache()`**：在权重热更新前后调用——老权重的 KV 缓存必须清掉，否则新权重会读到脏数据。`reset_running_requests` 参数允许把 running 里的请求踢回 waiting，代价是它们得重算。
- **`make_stats()`**：产生 `SchedulerStats`，包含 running / waiting 请求数、KV cache 使用率等，被 `StatLogger` 周期性地抓走。**在每个调度 step 都会调用一次**，所以它的实现要够快。
- **`get_kv_connector()` / `get_ec_connector()`**：返回可选的 KV/EC connector。这两个接口在 `SchedulerInterface` 里默认返回 `None`，但调度器可以利用它们向外发布 KV cache 事件（`get_kv_event_publisher_config()`），供外部分布式 KV 系统消费。

这些辅助方法说明一件事：**调度器不只是一个 token 分配器，它还是整个引擎的可观测性、可运维性、外部集成的出口**。你写一个自定义调度器，可以只实现三个核心方法让流程跑起来，但运维体验会差很多。

## 设计取舍

**1. 为什么 schedule 和 update_from_output 要拆开？**

如果合成一个"run_one_step"方法，调度器就必须阻塞等待前向完成才能返回，这会把引擎的异步能力掐死：无法做流水线、无法在等 GPU 时处理新请求、无法在 multiproc 模式下让 EngineCore 边调度边接受 ZMQ 消息。拆开之后，`SchedulerOutput` 就是一个"离线计划书"，调度器交出去就可以去处理别的事，结果什么时候回来都行。代价是调度器必须维护"在途状态"——每个请求要记录 `num_output_placeholders`、`spec_token_ids` 之类的占位信息，否则结果回来时对不上号。

**2. 为什么 PauseState 用三档枚举而不是布尔？**

三档允许"软刹车"和"硬刹车"分离。若只用布尔，权重更新前你无法优雅地等待在飞请求落地，只能一刀切；若强行在布尔之外用旁路标志位，就变成散落的 if，难以维护。代价是调度路径上每个分支都要查 pause 状态，多了一次分支判断——在 1 毫秒量级的调度 step 里可忽略，但代码路径确实变长了。

**3. 为什么 `throttle_prefills` 是一个参数而不是独立方法？**

调度器本身没有时钟——它不知道"现在离上一次 prefill 过了多久"。如果调度器自己做节流，就必须持有一个 step counter，并且要知道上游 `prefill_schedule_interval` 是多少。把它作为参数传入，调度器就保持"纯函数式"地按当前输入决策，时钟逻辑归引擎 core。代价是"何时节流"这个决策分散在两处：策略在引擎，执行在调度器，排查问题时需要两个文件对着看。

**4. 这个抽象在高负载下的真正瓶颈在哪？**

不是 `schedule()` 本身——它是纯 CPU 逻辑，微秒级。真正贵的是**每次 schedule 都要向 KVCacheManager 请求块分配**，尤其在开启 prefix caching 时，每次新请求都要做一次 prefix 命中查找（`KVCacheManager.get_computed_blocks` 里的 `find_longest_cache_hit`）。当每步有几百个请求入队、prefix cache 命中率又很高时，CPU 侧的 block 查找和哈希会成为新的瓶颈。所以 vLLM 在 KVCacheManager 里做了"pinned 命中块"、"空块复用以免 GC"等优化——那些是第 6 章 [KVCacheManager](06_kvcachemanager.md) 的内容，本章只需知道：**调度器的上限不在自己内部，而在它调用的那些管理器的 CPU 开销上**。

## 面试视角

**Q1：vLLM 的 Scheduler 和操作系统调度器，异同点在哪？**

相同点：都在资源受限时决定"谁先跑"，都要在吞吐和延迟之间权衡，都有抢占/preemption 的概念（vLLM 里的 preempt 就是把 running 请求踢回 waiting）。不同点有三：其一，vLLM 的"CPU"（GPU）一步只跑一批，因此调度粒度是"每一步的 token 数"而不是"时间片"；其二，vLLM 调度器不持有时间片的概念，它不设"这个请求跑多少毫秒后被打断"，只看"这一轮能不能塞下"；其三，操作系统的调度对象是线程/进程，vLLM 是请求—序列，且一个请求在多步之间是连续演化的（KV cache 累积），不能像线程那样任意切走再切回。常见误区：把 `chunked prefill` 说成"抢占"——它不是，它是同一个请求自己分片，不涉及把别人赶走。

**Q2：为什么 `schedule()` 和 `update_from_output()` 要分开？**

机制层面：`schedule()` 产出计划，`update_from_output()` 接收结果并更新状态，中间隔着一个异步的前向过程。数值层面：在 multiproc 部署下，`SchedulerOutput` 要过 IPC 到 EngineCore 子进程，结果同样要过 IPC 回来，这段时间调度器可以去处理新请求或做 prefill 预测。边界：如果把两者合并，调度器就变成同步阻塞，无法与 ZMQ 输入、StatLogger、输出通道路由共存。常见错误答案："因为前向可能要很久"——那只解释了必要性，没解释为什么分开能带来收益；真正的收益在于 **EngineCore 的输入/输出/调度三条链路可以并行**，这是 vLLM V1 架构的核心解耦。

**Q3：chunked prefill 在调度器里到底是怎么实现的？**

机制层面：`schedule()` 里的 `num_scheduled_tokens[req_id]` 不再固定等于 prompt 长度，而是受两个上限约束——`max_num_batched_tokens - 已分配` 和 `budget` 里剩余的 token 预算。两者取小，剩下的下一轮再算。状态层面：`request.num_computed_tokens` 会累加，`is_prefill_chunk` 标志被置位；`AsyncScheduler` 里会为它跳过 placeholder 的累加。边界：chunked prefill 会改变 TTFT 的分布——一个长 prompt 可能被分成 5 步算完，TTFT 从"一步 100ms"变成"五步累计 120ms"，但换来的是其他请求可以在中间插队。常见陷阱：把 `max_num_batched_tokens` 和 `max_num_seqs` 混为一谈——前者是 token 预算，后者是请求数预算，两者没有换算关系。

**Q4：PauseState 三种状态分别用在什么场景？**

机制层面：`UNPAUSED` 是稳态；`PAUSED_NEW` 是"新请求不接、老请求继续"；`PAUSED_ALL` 是"谁都不跑"。场景层面：`PAUSED_NEW` 用于权重热更新前的准备——先让已经在 GPU 上的请求落地，避免新请求读到旧权重；`PAUSED_ALL` 用于 sleep 模式或需要全局一致的 KV cache 重置操作。边界：`reset_prefix_cache(reset_running_requests=True)` 内部就会先把状态推到 `PAUSED_ALL`，把 running 里的请求踢回 waiting，然后清空缓存，最后恢复 `UNPAUSED`。常见误区：以为 pause 是"优雅关闭"——它不是，pause 只是**调度器层面的暂停**，进程本身还活着，随时可以 resume。

**Q5：Scheduler 和 KVCacheManager 的职责边界在哪里？**

机制层面：Scheduler 决定"这一步给哪些请求算多少 token"，KVCacheManager 决定"这些 token 的 KV 块从哪个物理格子里来"。Scheduler 在 `schedule()` 里调用 `get_computed_blocks()` 查 prefix 命中，再调用 `allocate_slots()` 借块；返回的 `KVCacheBlocks` 被塞进 `SchedulerOutput`，最终变成 block table 交给 Worker 消费。边界：Scheduler 不关心块从哪来、什么哈希策略、要不要做 prefix 缓存，它只拿到一个透明的 `KVCacheBlocks` 句柄。代价：如果 KVCacheManager 的接口设计不够"可组合"，Scheduler 就必须感知它内部结构——这也是为什么 `KVCacheBlocks` 被设计成"只暴露 block_ids 和 add 操作"的裸 API（`vllm/v1/core/kv_cache_manager.py` 里的 `get_block_ids` 和 `__add__`）。常见陷阱：把 KVCacheManager 当成"显存池"——它本质上是"KV 块的哈希表 + LRU + 引用计数"，比裸池复杂得多。

下一章我们要把镜头拉远：调度器每一次 `schedule()` 都是由谁在什么循环里驱动的？`SchedulerOutput` 出去之后，谁接住它？答案在 [LLMEngine](08_llmengine.md)——那个把输入处理、EngineCore 调度、输出处理串成一条稳定流水线的地方。