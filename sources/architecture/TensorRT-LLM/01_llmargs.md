# Chapter 1: LlmArgs

假设你第一次启动一个大模型推理服务：模型路径填对了，GPU 也够，为什么一上线就 OOM？或者反过来，为什么把 batch 调到 1 延迟很低，但吞吐怎么都上不去？再或者，两个请求明明走同一个模型，一个很快、一个很慢，问题到底出在采样参数，还是出在引擎启动时的容量规划？

这些问题的答案，大多不在模型权重里，而在一个容易被忽略的配置对象里：`LlmArgs`。

你可以把 `LlmArgs` 想成汽车仪表盘上的设置面板。上路前，你先调好动力模式、座位数、油耗策略；真正开起来以后，发动机、变速箱、空调都按这套设定工作。`LlmArgs` 不是引擎本身，但它决定了引擎怎么被创建、能装多少请求、KV cache 留多大、量化怎么做、解码走哪条路径。后面你会遇到的 [LLM](03_llm.md)、[GenerationExecutor](04_generationexecutor.md)、[ModelEngine](06_modelengine.md)、[KVCacheManager](09_kvcachemanager.md)，都会从这套设定里读取自己那一份。

## 为什么需要一个“总配置对象”

如果每个组件都自己收参数，世界会很快失控。创建执行器时传一批 `max_batch_size`，创建 KV cache 时再传一批 `max_num_tokens`，创建解码器时又传一套 `max_seq_len`，最后很容易出现“执行器以为 batch 是 8，KV cache 以为 token 预算是 4096，调度器以为序列长度是 2048”的错位。更麻烦的是，这些值彼此约束：batch 越大，同时驻留的序列越多；序列越长，KV cache 越吃显存；量化越激进，权重和 cache 的 dtype 越不同；投机解码还会额外预留 draft token 的空间。

`LlmArgs` 的价值，是把这些相互牵制的旋钮放进同一张“车辆配置单”。它在创建推理引擎时集中描述模型路径、批大小、KV cache、量化和解码等参数，让后续组件按同一份事实工作。公共 API 从 `tensorrt_llm/llmapi/__init__.py:15` 导出 `LlmArgs` 和 `TorchLlmArgs`，这说明它不是某个内部小工具的临时参数，而是 LLM API 层的正式入口配置。

一个示意性的配置可能长这样（字段名以当前版本为准，这里只展示分组思路）：

```python
from tensorrt_llm.llmapi import LlmArgs

args = LlmArgs(
    model="meta-llama/Llama-3-8B",
    max_batch_size=8,
    max_num_tokens=8192,
    kv_cache_config=KvCacheConfig(...),
    quant_config=QuantConfig(...),
    decoding_config=...,
)
```

这段代码的重点不是记住每个字段，而是理解分组：模型路径回答“加载谁”；批大小和 token 预算回答“一次能装多少”；KV cache 回答“历史上下文放哪里”；量化回答“权重和 cache 用什么精度”；解码配置回答“生成阶段走不走投机解码等特殊路径”。这些分组最终会一起影响显存、吞吐和延迟。

## 从配置到引擎：一条链上的同一份事实

`LlmArgs` 不会自己跑推理。它更像一张被传阅的配置单：上层 API 收集用户意图，执行器接收并传递，模型引擎在启动时把“用户写的值”解析成“运行时真正使用的尺寸”。

`GenerationExecutor` 这一层会直接依赖配置类型：`tensorrt_llm/executor/executor.py:31` 从 `llm_args` 导入 `BaseLlmArgs, TorchLlmArgs`。这说明执行器不是靠零散字典猜配置，而是围绕明确的类型工作。`ModelEngine` 的构造函数也接收 `llm_args: TorchLlmArgs`，见 `tensorrt_llm/_torch/pyexecutor/model_engine.py:132`。到了 `_init_from_args` 里，它会调用 `llm_args.get_runtime_sizes()` 解析运行时尺寸，见 `tensorrt_llm/_torch/pyexecutor/model_engine.py:193-198`：

```python
(
    max_beam_width,
    max_num_tokens,
    max_seq_len,
    max_batch_size,
) = llm_args.get_runtime_sizes()
```

这一步很关键。用户在配置里写的是“意图”，引擎需要的是“可分配、可调度、可 capture 的数字”。`get_runtime_sizes()` 把默认值、约束和用户覆盖合并成四个核心尺寸：beam 宽度、token 总预算、最大序列长度、最大 batch。后面的 KV cache 分配、CUDA graph 形状、调度器容量判断，都会围绕这些数字展开。想继续看引擎如何消费这些尺寸，可以跳到 [ModelEngine](06_modelengine.md)；想理解 KV cache 池如何按 token 预算切页，可以看 [KVCacheManager](09_kvcachemanager.md)。

```mermaid
sequenceDiagram
    participant U as User
    participant L as LlmArgs
    participant E as Executor
    participant M as ModelEngine
    participant K as KVCache

    U->>L: Fill model path and runtime limits
    L->>E: Pass validated configuration
    E->>M: Create engine with typed configuration
    M->>M: Read runtime sizes and defaults
    M->>K: Allocate cache with token budget
    K-->>M: Cache ready
    M-->>E: Engine ready
    E-->>U: Serving can start
```

这张图里最值得注意的是：`LlmArgs` 不是“请求参数”。请求级的采样行为，例如 temperature、top-p、beam search，属于 [SamplingParams](02_samplingparams.md)；而 `LlmArgs` 管的是引擎级、启动级、容量级的设置。两者分工不同：前者像每位乘客上车后选的目的地，后者像发车前调好的座位数和油箱容量。

调度策略也是同一份配置单的一部分。等待队列会从 `tensorrt_llm.llmapi.llm_args` 导入 `WaitingQueuePolicy`，见 `tensorrt_llm/_torch/pyexecutor/scheduler/waiting_queue.py:22`。这意味着“用什么排队策略”和“引擎有多少容量”来自同一个配置命名空间。这样做的好处是调度行为和资源规划不会各说各话；具体队列如何按 FCFS 或优先级服务请求，可以继续读 [WaitingQueue](05_waitingqueue.md)。

## 配置里通常有哪些旋钮

第一类是模型来源。模型路径、checkpoint 格式、是否信任远程代码、是否只做 encoder 等，决定了加载器打开哪份权重、走哪条模型构建路径。`ModelEngine` 甚至在 `_init_from_args` 开头就检查 `encode_only`，见 `tensorrt_llm/_torch/pyexecutor/model_engine.py:186`。这说明有些配置不是“性能微调”，而是直接决定组件走哪条执行路径。

第二类是容量。`max_batch_size` 是同时驻留的请求数上限，`max_num_tokens` 是一个迭代里所有请求的 token 总预算，`max_seq_len` 是单条序列的长度上限。三者不是独立的：batch 上限提高，如果 token 预算不变，每条序列能分到的平均 token 可能变少；序列长度上限提高，KV cache 每 token 的成本会跟着变高。把它们放在一起，才能在启动时做容量规划。

第三类是 KV cache。页大小、每页 token 数、cache 的 dtype、是否启用量化 KV、是否做 cache 复用，都会影响显存占用和 attention 读取方式。对初学者来说，最容易犯的错误是只盯着 `max_batch_size`，却忘了 KV cache 是按 token 和层数增长的。真实系统里，OOM 往往不是权重装不下，而是 KV cache 预算和并发数不匹配。KV cache 管理器的细节在 [KVCacheManager](09_kvcachemanager.md)。

第四类是量化。权重量化、KV cache 量化、校准配置、是否使用 FP8/FP4 等，会改变加载时的权重布局和运行时 kernel 选择。量化配置写错，通常不是“结果稍微差一点”，而是加载阶段直接报不支持，或者运行到某个 kernel 才发现形状不匹配。因此它适合放在启动配置里，而不是请求级参数里。

第五类是解码和调度。投机解码、EAGLE、MTP、CUDA graph、chunked prefill、等待队列策略等，都属于“引擎怎么跑”的决策。它们会影响预分配、图捕获和调度循环。解码 runner 的具体执行在 [ScheduledModelRunner](07_scheduledmodelrunner.md) 里展开；本章只需要记住：这些开关不是孤立的性能按钮，它们共享 `LlmArgs` 里的容量和并行假设。

## 设计取舍

把这么多东西塞进一个 `LlmArgs`，最直接的好处是“单一事实源”。执行器、模型引擎、KV cache、调度器读同一份配置，少了很多隐式约定。对分布式部署尤其重要：所有 rank 必须对 batch、序列长度、并行度、量化方式达成一致，否则集合通信和显存分配会直接对不上。

代价也很明显。第一，配置对象会很大，字段多、默认值多、彼此约束多。初学者容易以为“没写的字段就是没影响”，实际上默认值会悄悄决定 KV cache 大小、CUDA graph 形状和调度策略。第二，启动期解析很重。`get_runtime_sizes()` 这样的方法要把用户意图变成可分配数字，一旦配置非法，最好在启动时失败，而不是等第一个请求进来才崩。第三，热更新困难。KV cache 池、CUDA graph、模型权重布局通常按启动配置预分配，改一个关键字段往往意味着重建引擎。这也是为什么请求级变化应该放到 [SamplingParams](02_samplingparams.md)，而不是硬塞进 `LlmArgs`。

替代方案也存在：每个组件单独收参数，灵活但容易不一致；用环境变量散装控制，部署简单但不可追踪；运行时动态重配置，听起来美好，但会带来锁、重捕获和显存碎片问题。`LlmArgs` 选择的是“启动时集中决策、运行时少变”的路线。它在负载下的边界很清楚：配置偏小，吞吐上不去；配置偏大，显存先爆；配置和硬件/量化不匹配，加载或 capture 阶段就会失败。

## 面试视角

**问题一：为什么需要 `LlmArgs`，而不是让每个组件自己收参数？**  
答题骨架：先讲机制，多个组件需要共享 batch、token 预算、序列长度、量化方式，集中配置能保证一致；再讲代价，配置对象会变大，默认值和校验逻辑更复杂；最后讲边界，请求级参数不应放进来。常见错误是把它说成“只是一个 dataclass”，忽略它承担了启动期容量规划和跨组件契约。

**问题二：`max_batch_size`、`max_num_tokens`、`max_seq_len` 之间是什么关系？**  
答题骨架：`max_batch_size` 限制并发请求数，`max_num_tokens` 限制一次迭代的总 token 预算，`max_seq_len` 限制单条序列长度；三者共同决定 KV cache 容量和调度可行性。数字上，KV cache 大致随 token 数、层数、KV 头数、head_dim 和 dtype 增长，所以只调 batch 不看 token 很容易 OOM。边界是动态 batching 和 chunked prefill 会改变实际占用。常见错误是认为三个参数可以独立随意放大。

**问题三：为什么修改 `LlmArgs` 后通常要重建引擎？**  
答题骨架：因为很多值在启动时被解析成固定资源，例如 KV cache 池、CUDA graph 形状、runner 缓冲区；运行时热改会牵涉重分配、重捕获和一致性。`ModelEngine` 在初始化阶段就调用 `get_runtime_sizes()`，说明这些尺寸是启动期事实。边界是部分行为可以 per-request 调整，例如采样参数。常见错误是把请求级 temperature 和引擎级 max batch 混为一谈。

**问题四：量化配置为什么放在 `LlmArgs` 而不是请求参数里？**  
答题骨架：量化改变权重布局、KV cache dtype 和 kernel 选择，属于模型加载和引擎构建的一部分；请求级只应影响采样和解码行为。放错层级的后果是加载阶段无法确定 kernel，或运行时形状不匹配。边界是不同硬件支持不同量化格式。常见错误是认为量化只是“把权重压小”，忽略它对运行时路径的影响。

**问题五：`LlmArgs` 和 `TorchLlmArgs` 的关系应该怎么理解？**  
答题骨架：公共 API 导出 `LlmArgs` 和 `TorchLlmArgs`，执行器和模型引擎围绕这些类型工作；`TorchLlmArgs` 是面向 PyTorch 后端的特化配置，`ModelEngine` 构造函数直接接收它。这样做的收益是类型明确、后端特化字段有地方放；代价是继承链和字段来源需要理解。常见错误是以为二者可以无条件互换，或者忽略后端特化字段对 runner 的影响。

现在你已经知道：`LlmArgs` 是发车前调好的仪表盘，决定了引擎的容量、精度和执行路径。但真正让每次生成“这句话该多随机、该选哪个 token”的，是另一个层级的配置对象。下一章我们进入 [SamplingParams](02_samplingparams.md)，看看请求级的采样旋钮如何影响生成结果。