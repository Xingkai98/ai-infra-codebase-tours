# Chapter 5: Executor

想象你面前有 8 张 GPU，一个请求刚进队列。Scheduler 说“这一轮要算 32 个 token”，`WorkerBase` 说“我只会在我这一张卡上跑前向”。那么问题来了：**是谁把同一份调度指令送到 8 张卡上，又是谁把 8 份结果收回来，只留下真正有用的那份？**

不是 `LLMEngine`，它是前厅经理；也不是 `WorkerBase`，它是灶台前的厨师。真正站在后厨中间、拿着订单喊“1 号灶、2 号灶、3 号灶，一起开火”的，是本章的主角：`Executor`。

第 1 章 [VllmConfig](01_vllmconfig.md) 已经把“开几家店、摆几个灶台”写进总单；第 4 章 [WorkerBase](04_workerbase.md) 已经说明每张卡上的厨师怎么干活。本章补上中间那一层：**后厨主管如何管一个或多个 Worker，如何分发执行、如何收齐菜品。**


## 一、先选一个后厨主管

`Executor` 不是凭空出现的。`LLMEngine.from_engine_args` 在拿到 `VllmConfig` 之后，第一件事就是问：

> 这次开业，用哪种后厨管理方式？

代码就在 `vllm/v1/engine/llm_engine.py:213`（待核）：

```python
vllm_config = engine_args.create_engine_config(usage_context)
executor_class = Executor.get_class(vllm_config)
```

注意，这里拿到的是 **class**，不是实例。真正创建实例是在 `LLMEngine` 的构造函数里。为什么先要 class？因为 `Executor` 是一个抽象基类，它下面有多个实现：单进程、单节点多进程、Ray、外部启动器等。选哪个，由 `parallel_config.distributed_executor_backend` 决定。

`Executor.get_class` 的分发逻辑在 `vllm/v1/executor/abstract.py:64`（待核）。简化后是这样：

```python
if backend == "ray":
    executor_class = RayExecutorV2
elif backend == "mp":
    executor_class = MultiprocExecutor
elif backend == "uni":
    executor_class = UniProcExecutor
elif backend == "external_launcher":
    executor_class = ExecutorWithExternalLauncher
```

这张映射表很重要。它意味着：**Executor 的选择是配置阶段决定的，不是运行时每步临时决定的。** 你在命令行里写 `--distributed-executor-backend mp`，就等于告诉 vLLM：“这次用单节点多进程后厨主管。”

除了字符串，`get_class` 还支持直接传一个 `Executor` 子类，或者传一个可解析的类路径字符串。这样做的好处是：vLLM 自己可以内置几种常用后端，同时给高级用户留下“自定义后厨主管”的入口。代价是，你必须自己保证自定义类真的继承自 `Executor`，否则在 `get_class` 里会直接抛 `TypeError`。

选好 class 之后，`Executor.__init__` 做一件很朴素的事：把 `VllmConfig` 里的各个子配置挂到自己身上，然后调用子类的 `_init_executor()`。

`vllm/v1/executor/abstract.py:112`（待核）附近的结构大致是：

```python
self.vllm_config = vllm_config
self.model_config = vllm_config.model_config
self.parallel_config = vllm_config.parallel_config
...
self._init_executor()
```

`_init_executor` 是抽象方法。也就是说，基类只负责“主管上任前先拿到总单”，具体怎么招人、怎么开对讲机、怎么建消息队列，由每个子类自己决定。`UniProcExecutor` 几乎可以直接在本进程里调用 worker；`MultiprocExecutor` 要 fork/spawn 出一排 worker 进程；`RayExecutorV2` 则把 worker 放到 Ray actor 里。

这就像后厨主管的任命：总部只给你一张总单和一句“去把后厨管起来”，至于你是骑电动车去分店，还是用对讲机喊话，还是让中央厨房统一配送，由你这家店的模式决定。


## 二、主管的核心工具：collective_rpc

后厨主管最常用的动作是什么？不是自己炒菜，而是**喊话**。

“1 号灶，检查设备。”
“所有灶台，报一下还剩多少内存。”
“全员注意，这一轮前向开始。”

`Executor` 把这套“对全体 Worker 喊话”的抽象叫 `collective_rpc`。它在 `vllm/v1/executor/abstract.py:174`（待核）的定义是：

```python
def collective_rpc(
    self,
    method: str | Callable[[WorkerBase], _R],
    timeout: float | None = None,
    args: tuple = (),
    kwargs: dict | None = None,
    non_block: bool = False,
) -> list[_R] | Future[list[_R]]:
```

先别被签名吓到。把它拆成四件事：

1. **喊什么**：`method` 可以是 Worker 上的方法名，比如 `"determine_available_memory"`，也可以是一个可调用对象。
2. **等多久**：`timeout` 是超时时间。控制面 RPC 如果卡死，不能让整个引擎永远等下去。
3. **带什么参数**：`args` 和 `kwargs` 会原样传给每个 Worker。
4. **要不要阻塞**：`non_block=False` 时等所有 Worker 返回；`non_block=True` 时先拿一个 `Future`，稍后再取结果。

关键点在注释里：**`collective_rpc` 推荐只传控制消息，不要拿它传大数据。** 这不是性能上的小建议，而是设计边界。你可以用它问“每张卡还剩多少显存”，但不应该用它把几百 MB 的 KV cache 或 logits 在进程间搬来搬去。真正的数据面通信，应该走共享内存、NCCL、或者专门的 KV connector。

为什么？因为 `collective_rpc` 的实现通常要序列化参数、走消息队列、再反序列化。传一个整数很快，传一个巨大 tensor 就会把控制面堵死。后厨主管用对讲机喊“3 号桌加辣”很合适，用对讲机念一整本菜谱就不合适了。

`collective_rpc` 返回的是一个列表：每个 Worker 一个结果。这个设计很直观，但用起来要小心。比如 `determine_available_memory` 会返回每张卡的可用显存列表；`get_kv_cache_layer_configs` 会返回每个 worker 的 KV cache 层配置。可如果只是要一次前向的输出，我们通常只关心输出 rank 的那一份。

所以 `Executor` 在 `collective_rpc` 之上又包了一层专用方法。`vllm/v1/executor/abstract.py:225`（待核）附近的 `execute_model` 是：

```python
output = self.collective_rpc(
    "execute_model", args=(scheduler_output,), non_block=non_block
)
return output[0]
```

它只取返回列表的第 0 项。抽象层用这个约定表示“本步的 `ModelRunnerOutput` 从这里拿”。具体多进程执行器会通过 response queue 的顺序、`output_rank` 和聚合逻辑，让这个位置对应真正该返回的结果。读具体子类时，别只看基类这一行，要看它怎么安排返回值。

同理，`sample_tokens` 也是先 `collective_rpc("sample_tokens", ...)`，再取第 0 项。`take_draft_token_ids` 则取第 0 项作为 draft token ids。你会发现一个模式：**控制面方法返回“每个 worker 的列表”，执行面方法只取“本步需要的那一份”。**


## 三、一次前向到底怎么走

把镜头拉近，看一次 `execute_model` 的完整路径。假设现在是 2 个 worker，TP=2。

```mermaid
sequenceDiagram
    participant E as EngineCore
    participant X as Executor
    participant W0 as Worker0
    participant W1 as Worker1
    E->>X: Run one model step
    X->>W0: Send scheduler output
    X->>W1: Send scheduler output
    W0-->>X: Return model output
    W1-->>X: Return model output
    X-->>E: Aggregate and return output
```

这张图里，`EngineCore` 是餐厅经理，`Executor` 是后厨主管，两个 `Worker` 是灶台。经理把这一轮的 `SchedulerOutput` 交给主管；主管把它分给每个灶台；每个灶台用自己的模型权重和 KV cache 跑前向；主管收齐结果，返回给经理。

注意，**Executor 不执行模型**。它不碰 `LlamaAttention.forward`，不碰 `Sampler`，也不碰 tokenizer。它只做三件事：分发、等待、汇总。真正的矩阵乘法在 `WorkerBase.execute_model` 里，最终落到 `ModelRunner` 和 GPU kernel 上。

在 `MultiprocExecutor` 里，这套分发不是用普通 `multiprocessing.Queue` 逐个发，而是用共享内存广播。`vllm/v1/executor/multiproc_executor.py:130`（待核）附近，`_init_executor` 创建了：

```python
self.rpc_broadcast_mq = MessageQueue(
    self.world_size,
    self.local_world_size,
    max_chunk_bytes=max_chunk_bytes,
    connect_ip=mq_connect_ip,
)
scheduler_output_handle = self.rpc_broadcast_mq.export_handle()
```

`MessageQueue` 负责把 `SchedulerOutput` 广播给所有本地 worker。每个 worker 还有自己的 response message queue，用来把 `ModelRunnerOutput` 送回主管。主管这边用 `FutureWrapper` 维护一个 FIFO 队列，保证“先发出去的请求，先收回来”。

`FutureWrapper` 的细节很有意思。它不是简单地在主线程里 `recv()`，而是把每个待收结果包装成一个 `Future`。当你调用 `.result()` 时，它会先把队列里排在前面的 future 一个个处理掉，直到轮到自己。这样做的好处是：**异步接口和同步接口可以共存**。你可以用 `non_block=True` 先拿 future，也可以直接等结果，底层收包顺序不会被破坏。

再看 worker 的启动。`MultiprocExecutor` 会为每个 local rank 创建 `WorkerProc`，然后调用 `WorkerProc.wait_for_ready(unready_workers)` 等所有 worker 完成 `init_device()`。这一步在 `vllm/v1/executor/multiproc_executor.py:210`（待核）附近。为什么必须等所有 worker ready？因为 worker 初始化时会做 device sync，如果主管先往下走，后面广播的 `SchedulerOutput` 可能发到一个还没准备好的进程。

worker 进程里跑的是 `WorkerWrapperBase`，它负责懒加载真正的 `WorkerBase` 子类。你在第 4 章 [WorkerBase](04_workerbase.md) 看到的 `execute_model`、`sample_tokens`、`determine_available_memory`，就是通过 `collective_rpc` 被远程调用的。`WorkerWrapperBase.init_worker` 还会做插件加载、平台 Triton kernel 覆盖、worker extension 注入等事情。这些都属于“厨师上岗前的准备”，不是每轮前向都做。

还有一个容易忽略的角色：`output_rank`。在多进程执行器里，不是每个 worker 的返回值都同等重要。对 TP 来说，每个 rank 可能都有部分结果；对 PP 来说，只有最后一个 stage 的输出 rank 持有最终 logits。`MultiprocExecutor` 在初始化末尾会计算 `self.output_rank = self._get_output_rank()`。`execute_model` 的返回值安排、`sample_tokens` 的采样位置，都跟这个 rank 有关。读源码时，如果你只看基类的 `output[0]`，可能会误以为“0 号 worker 永远是对的”；实际实现会通过 response queue 的顺序和子类逻辑，把正确的输出 rank 放到该放的位置。


## 四、Executor 不只负责前向

如果你只把 `Executor` 理解成“批量调用 `execute_model`”，那就低估它了。它其实管着 Worker 的整个生命周期。启动阶段，`Executor` 要做一长串控制面 RPC：

1. `determine_available_memory()`：问每张卡还剩多少显存，返回 `list[int]`。
2. `get_kv_cache_layer_configs()`：问每个 worker 的 KV cache 层配置。
3. `get_supported_kv_cache_layouts()`：问每个 worker 支持哪些 KV cache layout。
4. `set_kv_cache_layout(...)`：把全局选定的 layout 下发给所有 worker。
5. `initialize_from_config(kv_cache_configs)`：在各 worker 上初始化 KV cache。
6. `compile_or_warm_up_model()`：编译/预热模型，捕获 CUDA graph。
7. `extend_kv_cache(num_blocks)`：如果启用了可扩展 KV cache，提交最终块数。

这些方法在 `vllm/v1/executor/abstract.py:128`（待核）之后一字排开。它们有一个共同点：**都是低频控制面操作**。启动时做一次，或者 sleep/wake 时做一次，不是每个 decode step 都做。

其中 `compile_or_warm_up_model` 的返回值处理很能说明 Executor 的“汇总”职责。它收集每个 worker 的 `CompilationTimes`，然后取最大值写回主进程的 `vllm_config.compilation_config.compilation_time`。为什么取最大？因为 TP>1 时，编译发生在 worker 进程里，主进程自己的配置根本没被更新；而用户看到的编译时间应该是“最慢那个 worker 花了多久”。这就是后厨主管的典型动作：不是自己炒菜，而是把各灶台的耗时汇总成一张总报表。

还有健康检查。`probe_forward()` 会让每个 worker 跑一次 dummy forward，并等待设备完成。它不直接抛异常，而是把错误作为字符串返回，让 Executor 收集所有 rank 的错误后再统一抛。为什么？因为如果某个 rank 先抛异常，其他 rank 的 reply 可能还堵在队列里，下一次 RPC 就会错位。这种“先收齐、再报错”的细节，是分布式控制面很容易踩坑的地方。

DP（data parallel）场景下还有一个特殊动作：`execute_dummy_batch()`。当某些 DP rank 没有真实请求时，它们也要参与集合通信，否则别的 rank 会卡在 all-reduce 上。`LLMEngine.step()` 里会在 `should_execute_dummy_batch` 为真时调用 `engine_core.execute_dummy_batch()`。这看起来像“空转”，其实是为了让后厨所有灶台保持同一个节奏。你可以把它理解成：没有订单的灶台也要跟着喊一声“收到”，否则传菜口会对不上号。


## 五、三种后厨模式

`Executor.get_class` 里的分支，其实对应三种典型部署形态。

**UniProcExecutor**：单进程、单 worker。所有东西都在一个 Python 进程里，没有 IPC，没有消息队列，调试最方便。适合单卡、离线调试、或者你想在 notebook 里直接打断点看模型。代价是无法利用多卡，也无法把 worker 故障隔离开。

**MultiprocExecutor**：单节点多进程。每个 worker 一个进程，通过共享内存广播 `SchedulerOutput`，通过 response queue 收结果。它是单机多卡的主力。优点是进程隔离、可以用满多张卡、控制面开销比 Ray 小；代价是启动慢、调试难、worker 挂了要重启进程。它还会启动一个后台 monitor thread 监控 worker 健康，失败时触发 `failure_callback`。

**RayExecutorV2**：用 Ray 做编排。worker 是 Ray actor，可以跨节点调度，也可以利用 Ray 的弹性伸缩。优点是跨节点、资源管理成熟；代价是多一层外部依赖，Ray 的序列化和调度开销也要算进去。对单机多卡来说，它通常不是最轻的选择。

此外还有 `ExecutorWithExternalLauncher`，用于“外部启动器”模式：vLLM 不自己拉起 worker，而是由外部系统（比如 Kubernetes operator、torchrun 风格的 launcher）负责启动，Executor 只负责连接和协调。这种模式把“招人”和“管人”拆开了，适合已经有成熟编排系统的团队。

选哪种？一句话：**单卡调试用 uni，单机多卡用 mp，跨节点弹性用 ray，已有外部编排用 external_launcher。** 这不是绝对规则，但能覆盖大多数场景。


## 设计取舍

`Executor` 的第一层取舍，是**抽象出统一的 `collective_rpc`，还是让每个后端直接暴露自己的 API**。统一抽象的好处是上层 `EngineCore` 不用关心底层是进程、Ray actor 还是外部启动器；代价是抽象层只能表达“对全体 worker 做同一件事”，遇到“只对某个 rank 做特殊操作”时，就要靠 `output_rank`、`non_block`、`timeout` 这些参数打补丁。自定义后端如果语义偏离太多，就会写得很别扭。

第二层取舍，是**控制面与数据面分离**。`collective_rpc` 只传控制消息，数据面走共享内存、NCCL 或 KV connector。这样控制面不会被大 tensor 堵死，但代价是系统里多了一套“数据怎么走”的规则。初学者容易把 `SchedulerOutput` 和 `ModelRunnerOutput` 也当成“数据面”，其实它们更像是“订单”和“回执”：体积不大，但每一步都要传。真正的 KV cache 和隐藏状态，留在 worker 本地或者走专门的通信通道。

第三层取舍，是**同步 RPC 为主，异步 Future 为辅**。同步接口好理解、好调试；异步接口能重叠控制面和计算。`MultiprocExecutor` 用 `FutureWrapper` 维护 FIFO，既支持阻塞取结果，也支持非阻塞轮询。代价是实现复杂度上升：你要保证 future 的顺序、异常传播、超时清理，还要处理 worker 挂掉时队列里残留的 future。高负载下，如果某个 worker 变慢，整个 FIFO 队列都会被拖住；这时候 `timeout` 和 failure callback 就是刹车片。

第四层取舍，是**worker 进程隔离**。多进程能防止一个 worker 的 CUDA OOM 把整个引擎带崩，也能让每个 worker 独立初始化设备；代价是启动开销、显存重复、调试困难。单进程 `UniProcExecutor` 没有这些问题，但也没有隔离性。vLLM 选择把两种模式都保留，让用户按场景选，而不是强行二选一。


## 面试视角

**问题 1：Executor 和 WorkerBase 的区别是什么？**

答：`Executor` 是调度与通信层，管理一个或多个 Worker，负责把 `SchedulerOutput` 分发下去、把 `ModelRunnerOutput` 收上来；`WorkerBase` 是单设备执行单元，真正持有模型权重、KV cache 和 GPU 设备。Executor 不跑模型，Worker 才跑模型。Executor 关心“怎么分发、怎么收齐”，Worker 关心“这一张卡上怎么算”。边界在于：Executor 可以不知道模型结构，但必须知道并行拓扑和输出 rank。

常见误区：把 Executor 当成“多卡版的 Worker”。实际上 Executor 自己不做前向，它只是后厨主管，不是厨师。

**问题 2：`distributed_executor_backend` 是怎么决定用哪个 Executor 的？**

答：`VllmConfig` 在 `__post_init__` 里确定 `distributed_executor_backend`，然后 `Executor.get_class` 根据它做映射：`ray` 对应 `RayExecutorV2`，`mp` 对应 `MultiprocExecutor`，`uni` 对应 `UniProcExecutor`，`external_launcher` 对应 `ExecutorWithExternalLauncher`。如果传的是类或类路径字符串，就做子类校验或动态解析。这个选择发生在引擎初始化阶段，不是每个 step 重新选。边界是：自定义 Executor 必须继承 `Executor`，否则直接报错。

常见误区：以为可以在运行时随意切换 backend。实际上它和进程模型、并行拓扑、资源编排强绑定，切 backend 通常意味着重启引擎。

**问题 3：`MultiprocExecutor` 怎么把一次前向分给多个 worker？**

答：它用 `MessageQueue` 做广播，把 `SchedulerOutput` 通过共享内存发给所有本地 worker；每个 worker 有自己的 response message queue，把 `ModelRunnerOutput` 送回主管；主管用 `FutureWrapper` 维护 FIFO，保证收发顺序。`execute_model` 最终只取本步需要的输出，而不是把所有 rank 的完整结果都拼起来。边界是：控制面消息不能太大，真正的大数据走数据面通道。

常见误区：以为每一步都把完整 logits 从每张卡拷回 CPU。实际上只有输出 rank 的采样结果需要回来，其他 rank 的中间结果通过 TP/PP 通信在设备间解决。

**问题 4：`collective_rpc` 的 `non_block` 和 `timeout` 有什么用？**

答：`non_block=True` 让调用方先拿到一个 `Future`，可以继续做别的事，稍后再取结果；`timeout` 防止某个 worker 卡死导致整个控制面永久阻塞。它们主要服务于生命周期操作和健康检查，而不是每个 decode step 的必须路径。边界是：`non_block` 不改变底层收包顺序，`FutureWrapper` 仍然按 FIFO 处理；如果 worker 真的挂了，timeout 只是让你早点发现，不会自动修好 worker。

常见误区：把 `collective_rpc` 当成高性能数据通道，传大 tensor。它适合控制消息，不适合数据面。

**问题 5：为什么 Executor 要关心 PP、TP、DP？**

答：因为不同并行策略下，“谁有最终输出”和“谁必须参与集合通信”不一样。TP 需要每个 rank 都参与 all-reduce；PP 只有最后一个 stage 持有最终 logits，所以有 `output_rank`；DP 在没有真实请求时也要跑 dummy batch，保证集合通信不卡死。`MultiprocExecutor` 初始化时会检查 `world_size == tp_size * pp_size * pcp_size`，还会计算 `output_rank`。边界是：Executor 不需要懂模型层怎么切，但它必须懂进程拓扑怎么排。

常见误区：以为 Executor 只负责“多卡”，和并行策略无关。实际上它是并行拓扑的执行侧协调者，拓扑错了，它第一时间就会 assert。


现在，后厨主管已经把订单分到每张卡，也把结果收回来了。但还有一个问题没解决：每个 worker 在跑前向时，KV cache 到底放在哪里、怎么分配、怎么复用？Executor 只负责“让 worker 跑起来”，真正管理这些缓存块的是下一章的主角：[KVCacheManager](06_kvcachemanager.md)。