# Chapter 3: LLM

先想象一个场景。你在 notebook 里敲下三行代码：

```python
from tensorrt_llm import LLM

llm = LLM(model="meta-llama/Llama-3.1-8B")
```

然后你去泡了杯咖啡，回来发现第一行还在转圈。等它终于返回，你再敲：

```python
out = llm.generate("Hello, my name is", sampling_params)
print(out.outputs[0].text)
```

这次不到一秒就出结果了。第二个 prompt 更快。你开始疑惑：为什么**创建**比**使用**慢这么多？这个 `llm` 对象里到底装了什么？我传一个字符串进去，中间发生了什么？

这一章就回答这三个问题。`LLM` 是整个框架面向用户的**整机**：你按下「生成」按钮，里面的引擎、调度器、缓存管理器自己协同，你不需要知道有几个锅、几口灶。但作为一个要读懂这套代码的人，你得知道按下按钮之后，电是怎么走的。

## 三行代码，五层楼

`LLM` 这个类的定义藏在 `tensorrt_llm/llmapi/llm.py` 里，但它在包门口被显式导出，就在 `tensorrt_llm/llmapi/__init__.py:13`：

```python
from .llm import LLM, RequestOutput
```

同一行还导出了 `RequestOutput`，这就是你上面 `out` 的类型。注意第 6 行还有一句 `from .._torch.async_llm import AsyncLLM` —— 后面我们讲「同步 vs 异步」时会回到它。

从 `LLM` 往下，是一条清晰的分层链：

| 层 | 类 | 干什么 | 对应章节 |
|---|---|---|---|
| 1 | `LLM` | 门面：构造 + 生成入口 + 结果包装 | 本章 |
| 2 | `GenerationExecutor` | 请求的提交、生命周期、错误上报 | [GenerationExecutor](04_generationexecutor.md) |
| 3 | `WaitingQueue` | 谁先被调度、谁继续排队 | [WaitingQueue](05_waitingqueue.md) |
| 4 | `ModelEngine` | 加载权重、管显存、驱动 forward | [ModelEngine](06_modelengine.md) |
| 5 | `ScheduledModelRunner` | 一次 forward 具体怎么排布 | [ScheduledModelRunner](07_scheduledmodelrunner.md) |

再往下是 `AttentionMetadata`、`KVCacheManager`，那是第 8、9 章的事。你现在只需要记住一件事：**`LLM` 本身不做推理**。它一行模型代码都没有，它是一个把「用户语言」翻译成「引擎语言」的翻译官。

打个比方：去餐厅吃饭，你不会走进后厨告诉厨师「先热锅到 180 度，再下葱姜」。你只看菜单、点菜、等上菜。`LLM` 就是那个服务员 —— 它把「一份微辣的宫保鸡丁」翻译成后厨能懂的工单，然后负责把菜端回来。

## 构造阶段：为什么第一行要等那么久

`LLM(model=...)` 这一行的重量，跟它看起来的长度完全不成比例。它大致做四件事：

**第一，把参数冻结成 `LlmArgs`。** 你只传了 `model`，剩下几十个字段（`max_batch_size`、`max_num_tokens`、KV cache 配额、量化方式、解码路径）全部走默认值。这个「总配置对象」在第 1 章 [LlmArgs](01_llmargs.md) 里已经讲透了，这里不重复，只要记住：`LLM` 构造时读一次，之后整个进程共享这一套容量假设。

**第二，建执行器。** `LLM` 内部持有一个 `GenerationExecutor` 实例。这个抽象基类定义在 `tensorrt_llm/executor/executor.py:79`：

```python
class GenerationExecutor(ABC):
    def __init__(self,
                 num_postprocess_workers: int = 0,
                 postprocess_tokenizer_dir: Optional[str] = None,
                 is_llm_executor: Optional[bool] = None):
```

它有两个实现：`GenerationExecutorProxy`（单进程，直接调引擎）和 `GenerationExecutorWorker`（多进程，通过 MPI 把 TP/PP 切到多张卡上）。选哪个，取决于你的 `tp_size` 和是否跨节点。这个选择发生在构造期，一旦定下来，运行时就不再改。

**第三，加载权重。** 几十 GB 的 safetensors 从磁盘读到显存，可能还要做量化转换（FP8、NVFP4）。这一步是纯 I/O + 计算，没有捷径。

**第四，warmup 和 CUDA Graph 捕获。** 这往往是最被低估的一段。引擎会先用假数据跑几次 forward，把 kernel 的 autotune 结果定下来，把不同 batch shape 的 CUDA Graph 一个个录下来。录一个 graph 要跑一次完整的 forward，录几十个 shape 就是几十次。你在 `ModelEngine` 里能看到专门的 `_size_cuda_graphs()` 和 `_compile_model()` 步骤，它们全在构造函数里同步执行。

所以「第一次慢」不是 bug，是**刻意的设计**：把所有不确定的、会抖动的、会 JIT 编译的东西，全部挤到启动期一次性付清，换取运行期的确定性延迟。这就是为什么第二个请求只要 0.3 秒。

## 入口：一个字符串怎么变成一次推理

`generate` 的签名比你想象的宽容。它接受单个 prompt 或一批 prompt，接受单个 `SamplingParams` 或一批：

```python
out = llm.generate(
    ["Hello", "Hi there"],
    sampling_params=SamplingParams(max_tokens=32),
)
```

这里的 `SamplingParams` 是第 2 章 [SamplingParams](02_samplingparams.md) 的主角。注意它和 `LlmArgs` 的根本区别：`LlmArgs` 是**进程级**的，构造时读一次；`SamplingParams` 是**请求级**的，跟着每一条 prompt 穿过整个流水线。同一个 `llm` 对象，A 请求要 `temperature=0`，B 请求要 `top_p=0.95`，互不干扰。

内部发生了三次翻译：

1. **文本 → token ids。** `LLM` 持有 tokenizer，把字符串切成整数序列。这一步在 CPU 上，很快。
2. **token ids + SamplingParams → `GenerationRequest`。** 这是一个纯数据对象，把 prompt、采样参数、优先级、LoRA 请求、多模态参数全部打包。
3. **`GenerationRequest` → `GenerationResult`。** 通过 `executor.submit(request)` 提交，立刻返回一个 future 风格的句柄。

关键点：`submit` 是**立刻返回**的。它不会等模型跑完，只是把请求塞进队列然后交还控制权。真正让 `generate` 阻塞的，是后面那句 `future.result()`。

## 出口：RequestOutput 长什么样

`generate` 返回的 `RequestOutput` 是一个薄薄的包装层。你通常只用三个字段：

- `outputs[0].text` —— 解码后的字符串
- `outputs[0].token_ids` —— 原始 token 序列，做评测时更有用
- `outputs[0].finish_reason` —— 是 `stop`（遇到 EOS）、`length`（撞到 `max_tokens`）还是 `cancelled`

如果你传的是**一批** prompt，返回的是**列表**，顺序和输入一一对应。这个顺序保证不是白来的：内部每个请求都带一个 `request_id`，结果收集时按 id 归位（细节在第 4 章 [GenerationExecutor](04_generationexecutor.md) 里讲）。

## 一次请求的完整旅程

把上面几段拼起来，就是这张图。注意参与者只有五个 —— 真实的链路更长，但再往下就进入第 6 章的地盘了。

```mermaid
sequenceDiagram
    participant U as User
    participant L as LLM
    participant E as Executor
    participant Q as WaitingQueue
    participant M as ModelEngine
    U->>L: Pass prompts and sampling params
    L->>E: Submit generation request
    E->>Q: Enqueue waiting request
    Q->>M: Admit a scheduled batch
    M->>M: Run forward and sample tokens
    M-->>E: Return token stream
    E-->>L: Wrap as request output
    L-->>U: Return generated text
```

一步步读：

**「Submit generation request」** —— `LLM` 把 `GenerationRequest` 交给执行器。此时请求还没进 GPU，只是一个 Python 对象。

**「Enqueue waiting request」** —— 执行器把请求放进等待队列。队列的抽象基类在 `tensorrt_llm/_torch/pyexecutor/scheduler/waiting_queue.py:114`：

```python
class WaitingQueue(ABC):
    """Abstract base class for waiting queues."""

    @abstractmethod
    def add_request(self, request: RequestQueueItem) -> None:
```

默认实现是 FCFS（先来先服务），也支持优先级队列。这一层的存在意味着：**你提交的 100 条 prompt 不是同时上 GPU 的**，它们会被切成若干批，一批一批地过。

**「Admit a scheduled batch」** —— 调度器看当前 KV cache 还剩多少空间、`max_num_tokens` 还剩多少预算，从队列里挑一批能塞下的请求。这就是为什么 throughput 上不去时，问题往往不在模型，而在 `LlmArgs` 里的容量规划（回到第 1 章 [LlmArgs](01_llmargs.md) 的讨论）。

**「Run forward and sample tokens」** —— `ModelEngine` 驱动一次 forward，采出一个 token，然后循环，直到每条请求都命中停止条件。这一层就是第 6 章 [ModelEngine](06_modelengine.md) 要展开的。

**「Return token stream」** —— 可以是逐 token 流式返回，也可以攒齐了一次性返回。默认是攒齐。

**「Wrap as request output」** —— 执行器把内部结果包装成 `RequestOutput`，`LLM` 再原样交给你。

## 同步入口，异步内核

有一个细节值得单独拎出来讲，因为它解释了「为什么 `LLM` 这么简单，但 `AsyncLLM` 也存在」。

看 `GenerationExecutor.generate` 的实现逻辑：它并不是自己写了一套同步推理，而是**把每个 prompt 都变成一次 `generate_async`，把返回的 future 收进列表，最后统一 `future.result()` 阻塞等待**。换句话说：

> 同步 API 是异步 API 上面一层薄薄的 `join`。

这就是为什么 `generate` 传 100 条 prompt 时，它们**会并发地进入队列**，而不是一条一条串行提交。批处理的并行度由调度器决定，不由你循环的写法决定。

但代价也很直白：`generate` 一旦返回，所有请求都已结束。你在中途没法「先拿到第一条结果就去做别的事」—— 那需要 `AsyncLLM`，或者流式模式。

## 设计取舍

**1. 门面模式（Facade）：把五个组件藏成一个。** `LLM` 存在的全部意义，就是让初学者写三行代码就能跑。代价是**错误信息的深度**：当 GPU OOM 时，你看到的 stack trace 会横跨 `llm.py` → `executor.py` → `worker.py` → C++ binding，最底层的「KV cache block 分配失败」可能被包了三层 `raise` 才冒出来。调试时通常要开 `TLLM_LOG_LEVEL=INFO` 才能看到真正的原因。这是典型的「易用性换可观测性」。

**2. 构造期做重活。** 权重加载、autotune、CUDA Graph 捕获全部挤在 `__init__` 里。收益是运行期没有 JIT 抖动，P99 延迟可预测 —— 这对在线服务是刚需。代价是冷启动动辄几十秒到几分钟，容器编排必须配 readiness probe，否则流量会在模型还没 warmup 完时打进来，直接 5xx。

**3. 同步优先，异步可用。** 默认暴露同步的 `LLM`，因为 90% 的脚本、评测、notebook 场景就是「给一批 prompt，要一批答案」。`AsyncLLM` 放在 `_torch` 子包里（`tensorrt_llm/llmapi/__init__.py:6`），不主动推给新手。代价是：新手写 Web 服务时容易用 `LLM` + 线程池硬扛，结果是每个线程各持一个 `LLM` 实例 —— 显存直接爆。正确的做法是一个 `AsyncLLM` 服务所有并发请求。

**4. 隐式批处理。** 用户传 N 条 prompt，内部怎么分批、每批多大，用户看不见也管不着（除非下沉到 `SchedulingParams`）。这降低了心智负担，但也意味着「为什么我的 P99 比 P50 高 10 倍」这类问题，用户只能靠日志和指标去猜。

**负载下会怎样？** 当请求速率超过引擎吞吐，`WaitingQueue` 会持续增长。因为 `generate` 是阻塞的，调用方线程池会被逐个占满，表现出来就是「服务没挂，但所有请求都超时」。此时唯一有效的旋钮是 `LlmArgs` 里的容量参数（`max_batch_size`、`max_num_tokens`）和调度策略 —— 又是第 1 章那套东西。门面挡住了复杂度，也挡住了旋钮。

## 面试视角

**Q1：`LLM` 和 `AsyncLLM` 的区别是什么？为什么要有两个？**

答：`LLM` 是同步门面，`generate()` 会阻塞到所有结果返回；`AsyncLLM` 暴露可 await 的接口，能在单进程里服务成百上千并发请求而不占线程。两者底层是同一套 `GenerationExecutor`，同步版只是在异步版之上加了一层 `join`。取舍在于：同步版心智负担低、调试直观，但每个并发请求需要一个线程，且线程安全边界模糊；异步版吞吐高得多，但要求调用方理解事件循环。边界是：单机脚本、离线评测用 `LLM`；在线服务和网关用 `AsyncLLM`。

> 常见误区：以为 `LLM` 是「单请求」的、`AsyncLLM` 是「多请求」的。其实 `LLM` 也能一次传一批 prompt，只是它在内部批完之后才统一返回。

**Q2：`llm.generate()` 传 100 条 prompt，内部是一次 forward 还是 100 次？**

答：都不是。它先把 100 条全部提交进 `WaitingQueue`，然后调度器按 KV cache 预算和 token 预算把它们切成若干批，每批做一次 forward，批内 100 条中的一部分并行推进。总 forward 次数取决于 `max_batch_size` 和序列长度分布，可能是 25 次、可能是 50 次。判据是：如果显存够大、序列都短，批次数就少，吞吐高；如果序列长短差异大，长序列会把短序列拖住，批次数变多。边界在于 `max_num_tokens` —— 它是硬上限，超了就必须拆批。

> 常见误区：以为「传一个 list 就是 batch inference」，于是拿 `generate` 的耗时除以 N 去估算单条延迟。这是错的，因为批内请求互相争抢算力。

**Q3：为什么 `LLM(...)` 构造这么慢？可以优化吗？**

答：慢在四件事上：权重从磁盘读进显存、量化转换、kernel autotune、以及 CUDA Graph 捕获（每个待支持的 batch shape 都要真跑一次 forward）。可以优化的方向有三个：一是减少捕获的 shape 数量（通过收窄 `max_batch_size`、`max_num_tokens`），二是用预编译的 engine 缓存跳过 autotune，三是把小模型/低负载场景下的 graph 捕获关掉。代价是运行期可能重新出现 JIT 抖动。边界是：如果你的服务是长期驻留的，启动慢完全值得；如果是 serverless 按需拉起，冷启动就是致命伤。

**Q4：`LLM` 对象是线程安全的吗？**

答：不是。`LLM` 内部持有一个 `GenerationExecutor`，后者维护队列、错误队列、shutdown 标志，没有任何锁保护（`executor.py` 里虽然在 health check 处提到 `queue.Queue` 本身线程安全，但 `doing_shutdown`、`_fatal_error` 这些字段不是）。多个线程同时调 `llm.generate()` 属于未定义行为。正确做法是每个线程/进程一个 `LLM`（显存翻倍，通常不可接受），或者改用 `AsyncLLM` 在单线程事件循环里处理并发。边界是：如果你只在一个线程里用，无论调多少次都是安全的。

> 常见误区：在 FastAPI 的 `def`（非 `async def`）路由里直接调 `llm.generate()`，以为 FastAPI 的线程池会帮你隔离。实际是多个线程共享同一个 `LLM`，随机崩。

**Q5：想在生成过程中取消某个请求，怎么做？**

答：`LLM` 的同步接口做不到 —— `generate` 一旦调用，中途没有句柄可拿。需要走 `generate_async` 拿到 `GenerationResult`，它支持 `abort()`；或者用 `AsyncLLM` 配合 `asyncio.Task.cancel()`。取消后执行器会调 `abort_request(request_id)`，把请求从 `WaitingQueue` 里摘掉，若已在跑则在下一次调度边界丢弃。代价是：已经消耗的 KV cache 不一定立刻释放，高负载下频繁取消会加剧显存碎片。边界是：取消是「尽力而为」，不保证立即生效。

## 下一章

到此为止，`LLM` 在你眼里应该已经从一个黑盒变成了一扇门 —— 它挡在前面，后面是一条从队列到引擎到 kernel 的流水线。

但门后面第一个真正的组件还没登场：那个负责「接收请求、维护生命周期、把错误从后台线程捞出来重新抛给你」的家伙，是 `GenerationExecutor`。它是唯一同时看得见用户侧和引擎侧的类，也是整个框架里错误处理最密集的地方 —— 什么时候该重试、什么时候该整个进程退出、什么时候只是单条请求失败。下一章我们拆它。

→ [GenerationExecutor](04_generationexecutor.md)