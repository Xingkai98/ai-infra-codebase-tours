# Chapter 6: ModelEngine

假设你正在压测一个 Llama-3.1-8B 的推理服务。第一次上线，`max_batch_size` 没设，8 张 H100 同时启动，结果连 16 并发都扛不住，服务刚起就被 OOM 拍死。第二次你照着文档把 batch 拉到 128，显存够了，吞吐却只有理论值的一半。第三次你把 `cuda_graph_config` 打开，吞吐终于上来了，但只要来一条长 prompt 的请求，延迟立刻翻倍——因为它一进 prefill 阶段就被踢出 graph 路径，落回了 eager 模式。

三次事故的共同点是：你都没改任何 forward 逻辑。变化全部发生在引擎启动的那几分钟里——谁解析容量、谁决定用哪个 runner、谁规划 CUDA graph、谁在收尾时把显存放掉？答案不是 `LLM`，也不是 [GenerationExecutor](04_generationexecutor.md)，而是这一章的主角：`ModelEngine`。

如果 [LLM](03_llm.md) 是整台车、[GenerationExecutor](04_generationexecutor.md) 是前台接单、[WaitingQueue](05_waitingqueue.md) 是候客区，那么 `ModelEngine` 就是**发动机总成**：它把发动机本体（模型权重）、变速箱（runner）、控制系统（CUDA graph、torch.compile）装配到一起，并负责冷启动、热身、运行、回收。

## 它在链路里的位置

先把前面几章连起来看：

- 第 3 章的 [LLM](03_llm.md) 是整机入口，一个 `generate()` 调用会一路向下；
- 第 4 章的 [GenerationExecutor](04_generationexecutor.md) 是前台，负责接单、编号、异常上报；
- 第 5 章的 [WaitingQueue](05_waitingqueue.md) 是候客区，只负责排序；
- 真正把「一条排队中的请求」变成「一次 GPU forward」的，是 `ModelEngine` 加上它托管的 runner。

`ModelEngine` 定义在 `tensorrt_llm/_torch/pyexecutor/model_engine.py:127`。它的类注释只有一句话——"Own model setup and coordinate runner execution and resource lifetimes."，直译过来是「拥有模型初始化，并协调 runner 执行与资源生命周期」。这句话几乎没有形容词，但每一个名词都值得拆开。

它不是 **调度器**（那是 [WaitingQueue](05_waitingqueue.md) 和 `Scheduler`），也不直接持有 **KV cache**（那是 [KVCacheManager](09_kvcachemanager.md)）。它做的事情更接近「装配车间」：当所有零部件（权重、参数、attention backend、spec decode 配置）都准备好之后，由它**决定谁来开车**，然后**把这台车一直开到报废**。

## 构造函数里的六步

要理解 `ModelEngine`，先从它的 `__init__` 开始。方法体不长，但结构非常清晰，一共六步。每一步都有各自的职责，而且顺序是有讲究的。

### 第一步：读参数、定容量

```python
(
    max_beam_width,
    max_num_tokens,
    max_seq_len,
    max_batch_size,
) = llm_args.get_runtime_sizes()
```

这段来自 `_init_from_args`（定义在 `tensorrt_llm/_torch/pyexecutor/model_engine.py:162` 附近，「待核」）。`get_runtime_sizes()` 返回四个关键数字：最大 beam 宽度、最大 token 数、最大序列长度、最大 batch size。注意这四个数字都来自第 1 章的 [LlmArgs](01_llmargs.md)——也就是**用户自己填的那张仪表盘**。

`_init_from_args` 还做了两件容易被忽略的事：

1. **初始化进程环境**：`init_process_setup(mapping, dist)`，把 TP/PP/CP 的通信组建好；
2. **配置 autotuner**：`configure_autotuner_nvmmh(llm_args)`，在真正加载权重之前，先把量化相关的调优参数铺好。

这一步的产出全是数字。`self.batch_size`、`self.max_num_tokens`、`self.max_seq_len`、`self.max_beam_width` 会被挂到 engine 上，供后续所有组件读。这几个数字的精度，直接决定了后面 KV cache 的分配粒度（参见 [KVCacheManager](09_kvcachemanager.md)）和 CUDA graph 的可捕获集合。

### 第二步：加载模型

`_load_model`（`tensorrt_llm/_torch/pyexecutor/model_engine.py:290` 附近，「待核」）做了一件看似简单的事：**要么加载，要么直接使用**。

```python
if model is None:
    self.model, moe_load_balancer = self.model_loader.load(
        checkpoint_dir=model_path, checkpoint_loader=checkpoint_loader
    )
else:
    self.model = model
```

区别在于：如果调用方已经构造好了 `torch.nn.Module`，engine 就不再重新加载。这个分支看似只是优化，实际上让 engine 能在**测试**和**离线量化**场景里被复用——测试时可以塞一个 mock 模型进来，不需要真的读 checkpoint。

顺带一提，`moe_load_balancer` 也在这里被捕获。MoE 模型的专家分布会影响后续 warmup 的行为，所以它必须和模型一起初始化。

### 第三步：拒绝非生成模型

```python
if not self.model.model_config.is_generation:
    raise ValueError(
        "Non-generation models run through ScheduledEncoderExecutor, which does not "
        "use ModelEngine."
    )
```

这一步是 `ModelEngine` **刻意缩小自己职责**的证据。它明确声明：我只处理生成模型（decoder 类）。encoder-only 或者纯 encoder 模型（比如 BERT 系）走另一条路径 `ScheduledEncoderExecutor`。同理，`encode_only` 参数打开的模型走 `EncoderExecutor`，也不会进入 `ModelEngine`。

原因是 `ModelEngine` 的所有设计都围绕 **decoder 的「一次 forward 吐一个 token」** 展开：KV cache 和 attention metadata、CUDA graph 捕获 decode step、spec decode 增量 draft——这些概念对纯 encoder 都不成立。让 `ModelEngine` 硬编码 encoder 逻辑，只会让它变成一个什么都装、什么都装不好的杂货铺。

### 第四步：用模型事实校正容量

`_init_from_model`（`tensorrt_llm/_torch/pyexecutor/model_engine.py:345` 附近，「待核」）是 constructor 里最容易被低估的一步。它拿第一步算出来的「容量假设」，去和模型的实际能力对账。举一个真实的例子：

```python
if self.enable_in_graph_sampling and not getattr(
    self.model.model_config, "lm_head_gather_output", True
):
    logger.warning(
        "Disabling enable_in_graph_sampling: ..."
    )
    self.enable_in_graph_sampling = False
```

解释一下：`enable_in_graph_sampling` 是「把采样也塞进 CUDA graph」的开关。它有个隐含前提——LM head 的输出必须**在所有 TP rank 上 gather 成完整词表**。否则采样会在一份被切碎的 logits 上做 top-k，选出来的 token 是错的——不会报错，只会让模型「悄悄变傻」。

类似的校正还有很多：`enable_overlap_headroom` 会根据 hybrid linear、Mamba、DSA 等模型结构决定是否给 overlap scheduler 留额外 headroom；`is_spec_decode`、`original_max_draft_len` 也会在这一步被重新写入。**这一步的本质是：模型特征 > 参数假设**。

### 第五步：规划 CUDA graph 并编译

`_size_cuda_graphs()` 和 `_compile_model()` 是 `ModelEngine` 的性能命门。前者调 `plan_cuda_graphs`（`tensorrt_llm/_torch/pyexecutor/engine/cuda_graph.py`）决定要捕获哪些 batch size 组合的 graph；后者调 `apply_torch_compile` / `compile_model` 决定模型是不是要走 `torch.compile`。

之所以把它们放在**初始化期间**而不是第一个请求期间，是因为 CUDA graph 的捕获是不可中断的：一旦开始捕获，就要求显存布局冻结、所有 tensor 地址确定。所以 engine 必须在任何真实请求到达前，把所有该捕获的形状都一次搞定。这就是「启动慢、运行快」的根源。

### 第六步：创建执行服务

最后一步 `_init_execution_services()` 才会真正创建 runner。这里有一个容易混淆的点：**runner 是在 engine 内部被创建的，不是 executor 直接创建的**。`ModelEngine` 持有 `self._runner: ModelRunner | None`，并在整个 engine 生命周期内都保留它。

`ModelRunner` 的抽象定义在 `tensorrt_llm/_torch/pyexecutor/engine/runners/interface.py:95` 附近「待核」。它只规定两件事：

```python
class ModelRunner(ABC):
    def release_graphs(self, *, release_nccl_window_owners=True): ...
    def wait_for_input_copy(self): ...
```

- `release_graphs`：资源快被替换前，把捕获的 graph 放掉；
- `wait_for_input_copy`：等 host 侧的异步拷贝完成，再复用共享 buffer。

真正承载「执行」的是 `ScheduledModelRunner`（`tensorrt_llm/_torch/pyexecutor/engine/runners/interface.py:115` 附近「待核」），它多了两个方法：

```python
class ScheduledModelRunner(ModelRunner):
    def warmup(self, resource_manager): ...
    @abstractmethod
    def forward(self, inputs, *, resource_manager, is_dummy=False): ...
```

`warmup` 不是可选优化，而是**契约**。因为 `forward` 第一次被调用时可能触发 JIT 编译、graph 捕获、通信组握手，这些全部不适合在真实请求上做。所以 engine 在初始化阶段调用一次 `warmup`，把所有潜在的首帧成本提前摊平。

## Runner 是怎么被选出来的

`ModelEngine` 装配完自己后，最后一步是「选司机」。这个决策在 `_init_execution_services` 里发生，具体选择逻辑在 `resolve_runner_type`（`tensorrt_llm/_torch/pyexecutor/engine/runners/__init__.py`，具体行「待核」）。

按模型形态可以分成三类：

1. **Decoder-only**（绝大多数 LLM，Llama、Qwen 等）：走 `DecoderRunner`，定义在 `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py`。这是最常见的一类，它自己持有 CUDA graph、attention metadata、LoRA manager 等等。
2. **Encoder-Decoder**（T5 系、部分语音模型）：走 `EncoderDecoderRunner`。
3. **Encoder-only**（作为独立模型部署时）：走 `EncoderRunner`。

但 `ModelEngine` 自己只处理**生成模型**这一支。前面第三步已经解释过原因：encoder-only 和 `encode_only` 的模型根本不会进到这里来。这是「**职责边界优先于复用**」的设计——宁可让代码分叉两次，也不让 `ModelEngine` 同时背生成和编码两套逻辑。

## CUDA graph 的规划

CUDA graph 是性能章节绕不开的话题，这里只从 `ModelEngine` 的角度讲一件事：**它不会捕获所有形状**。

`plan_cuda_graphs` 的输入是 `max_batch_size` 和 `max_num_tokens` 这类参数，输出是「要捕获哪几组 (batch_size, num_tokens) 组合」。一个朴素的实现会按 1、2、4、8… 一直捕到 `max_batch_size`，但那样启动时间会爆炸，而且显存会被一堆永远打不中的 graph 占满。所以 NVIDIA 选择的是**折中**——捕获一组常用的 batch size，未命中的形状落回 eager 路径。

这个折中直接解释了章节开头那个现场：为什么长 prompt 的请求延迟会翻倍？因为那条请求的 `(batch_size, num_tokens)` 组合没有被捕获，engine 只能让它走 eager。这个选择没有对错——只是「启动时间」和「命中率」之间的取舍。具体权衡放在下一节。

## 资源生命周期

`ModelEngine` 有一个不显眼但很关键的字段：`self._cleanup_done`。它在 `__init__` 一开头就被置为 `False`（`tensorrt_llm/_torch/pyexecutor/model_engine.py:135` 附近「待核」），并在 `cleanup()` 里被置为 `True`。

这个标志位的位置说明了一件事：**`cleanup()` 可能在构造失败时被调用**。也就是说，如果 `_init_from_args` 已经跑完、但 `_load_model` 中途抛异常，上层依然会调用一次 `cleanup()`。这就要求 `cleanup()` 本身是**幂等的**：不能假设所有资源都已经初始化完毕。

这是 `ModelEngine` 设计里最值得学习的一个小细节。它不依赖「构造成功后才需要清理」这个假设，而是把 `cleanup` 做成一个「**无论何时被调用、最多只做一次**」的守卫。代价是 `cleanup` 内部要小心处理半初始化状态。

## 一张图看清全流程

把上面六步、runner 选择、请求执行串起来，就得到下面这张时序图：

```mermaid
sequenceDiagram
    participant U as LLM
    participant E as Engine
    participant L as Loader
    participant R as Runner

    U->>E: Create engine with model path and args
    E->>E: Resolve capacity from args
    E->>L: Load model weights
    L-->>E: Return loaded model
    E->>E: Correct capacity from model facts
    E->>E: Plan CUDA graphs and compile
    E->>R: Create runner and warm up
    R-->>E: Return runner ready to execute
    U->>E: Submit a scheduled step
    E->>R: Call forward
    R-->>E: Return model outputs
    E-->>U: Return step result
```

注意几点：

1. `Engine` 创建 `Runner` 是在**构造期**，不是第一次请求时。这就是为什么启动慢；
2. `warmup` 是在 `Runner` 被创建后立刻调用，不等请求；
3. 真正的 `forward` 只在最后两步出现——也就是说，**你看到的延迟数字，绝大部分成本其实已经由前几步决定好了**。

## 设计取舍

### 取舍一：为什么要把「参数容量」和「模型事实」分成两步？

`_init_from_args` 和 `_init_from_model` 都涉及容量计算，但它们的信息源完全不同。前者看 [LlmArgs](01_llmargs.md)（用户输入的仪表盘），后者看模型的实际结构（LM head 是否 gather、是否 hybrid linear、是否带 Mamba 层）。分两步跑，意味着无论用户填得多离谱，engine 都有机会用模型事实把它拉回来。

代价是**多一次遍历**。但这次遍历在启动阶段，不在请求热路径上，几乎可以忽略。这是一个典型的「**用启动时间换运行正确性**」的取舍。

### 取舍二：为什么不捕获全部 CUDA graph？

前面已经提到，全捕获会让启动时间和显存占用都失控。假设 `max_batch_size = 256`，每 1、2、4、8、16…256 都要捕一个 graph，每个 graph 的显存开销是数百 MB 级别，加起来远超权重本身。而且大部分形状可能一辈子都打不中。

所以 `plan_cuda_graphs` 选择的是一组常用 batch size。命中就能跑 graph，没命中就回退 eager。这就解释了章节开头那个「延迟翻倍」的现场：**你看到的不是 bug，是取舍**。

### 取舍三：为什么 encoder-only 不让 `ModelEngine` 处理？

表面上，让 `ModelEngine` 同时支持 encoder 和 decoder 可以复用大量代码。但代价是：`ModelEngine` 的内部结构会变成一个 `if is_encoder: ... else: ...` 的迷宫，CUDA graph、KV cache、spec decode、attention metadata 每个概念都长两套分支。

NVIDIA 的选择是**把 `ModelEngine` 的边界卡在「生成模型」上**，让 encoder-only 走 `ScheduledEncoderExecutor` 和 `EncoderRunner`。这个选择的成本是代码分叉；收益是每一支都保持**概念一致**。在推理引擎这种「性能敏感、错误代价高」的场景里，概念一致性的收益远大于复用。

### 取舍四：为什么 `cleanup` 要假设构造失败？

因为构造过程有六七步，每一步都可能抛异常。如果 `cleanup` 要求「所有资源都已初始化」，那构造失败时就只能泄漏。反之，如果 `cleanup` 假设「一切从零」，那它就只做一件事：把所有字段当空处理一遍。

代价是 `cleanup` 内部每一个动作都要先判空，代码略啰嗦；收益是**构造失败不留后遗症**。这个取舍在长时间运行的推理服务里尤其重要——一个不能释放模型显存的 engine 会让整个进程池都失去调度意义。

## 面试视角

### Q1：为什么 `ModelEngine` 要把容量计算拆成「参数」和「模型事实」两步？

**答**：单一信息源不足以保证正确。参数来自用户输入，可能过时或想当然；模型事实来自真实加载的权重结构，比如 LM head 是否跨 rank gather、是不是 hybrid linear、有没有 Mamba 层。如果只读参数，会在 in-graph sampling、overlap scheduler、DSA 等场景里犯静默错误。

**常见错误答案**：直接说「因为参数不准」。这不是根本原因——真正的原因是**同一个容量数字在不同模型结构下含义不同**。比如 `max_num_tokens` 在普通 decoder 上就是 token 数，但在带 Mamba 层的模型上还要考虑 recurrent state 的空间。回答时要点出「含义差异」，而不能只停在「参数错误」这个层面。

### Q2：为什么 CUDA graph 不能捕获所有 batch size？

**答**：捕获的成本是启动时间加显存。每个 graph 都要冻结一套 tensor 地址、复制一份 workspace，显存开销是百 MB 级。如果按 1、2、4、8…一路捕到 `max_batch_size`（比如 256），总显存很容易翻倍。而实际的请求分布是长尾的——大部分 batch size 一辈子也打不中一次。

**边界**：捕获哪些形状是 `plan_cuda_graphs` 决定的，调整方式通常在配置层（`CudaGraphConfig`），而不是改 engine 代码。

### Q3：`ScheduledModelRunner.warmup` 为什么不是抽象方法？

**答**：接口里只有 `forward` 是抽象方法；`warmup` 是可覆盖的生命周期钩子，默认空实现。因为 `forward` 的第一次调用会触发 JIT 编译、graph 捕获、通信组握手，这些都不适合在真实请求上做；engine 仍可在初始化阶段调用 `warmup`，让需要预热的 runner 把所有潜在的首帧成本提前摊平，但子类不实现 `warmup` 也能实例化。

**常见错误答案**：认为 `warmup` 必须是 `@abstractmethod`，不实现就构造不出来。实际上 `@abstractmethod` 修饰的是 `forward`，`warmup` 是可选覆盖的钩子。这是「默认空实现的生命周期钩子」而不是强制契约。

### Q4：`ModelEngine` 为什么只处理生成模型？

**答**：`ModelEngine` 的全部设计都围绕「一次 forward 吐一个 token」展开——KV cache、CUDA graph 捕获 decode step、spec decode 增量 draft。encoder-only 模型没有这些概念，硬把它塞进来会让每个模块都长两套分支。

**边界**：`if not self.model.model_config.is_generation: raise ValueError` 这条硬性检查就在构造期。encoder 模型走 `ScheduledEncoderExecutor` / `EncoderExecutor`，不属于 `ModelEngine` 的职责范围。

### Q5：`cleanup` 为什么必须幂等？

**答**：因为构造有六七步，每一步都可能抛异常。如果 `cleanup` 只在「构造成功」时才安全，那么构造失败时就会泄漏显存。幂等 + `_cleanup_done` 标志位，保证「无论何时被调用，最多做一次」，代价是内部每个动作都要先判空。

**常见错误答案**：认为「构造失败就不需要 cleanup」。实际上 `atexit` 之类的钩子可能已经注册，或者上层框架会无条件调用 `cleanup`，所以幂等是刚需。

## 下一章

到这里，你已经知道 `ModelEngine` 是**装配者**：它读参数、加载模型、校正容量、规划 CUDA graph、选择 runner、创建服务、负责清理。但装配完之后，真正「开车」的角色还没登场——`ScheduledModelRunner` 的 `forward` 里到底发生了什么？一次 scheduled step 的 inputs 是怎么组织的？decoder 与 encoder-decoder 两种 runner，`forward` 的差异有多大？这些问题的答案，就是第 7 章 [ScheduledModelRunner](07_scheduledmodelrunner.md)。