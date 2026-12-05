# Chapter 7: ScheduledModelRunner

先看一个真实的 decode 步骤。

调度器这一轮挑出了 64 条请求：其中 58 条是「上次生成完了，再来一个 token」的纯解码，3 条是 beam search 的 beam 分支，1 条开了 guided decoding，还有 2 条是刚排队排到的长 prompt，需要做 prefill。它们的 prompt 长度从 12 到 8000 不等，KV cache 分散在几百个 page 里，采样参数各不相同。

可是模型只接受一份 packed 输入——一张 `input_ids`、一份 `position_ids`、一套 attention metadata。**谁负责把这一堆长相完全不同的请求，揉成一次 GPU 前向？**

`ModelEngine` 不管这件事。第 6 章讲过，[ModelEngine](06_modelengine.md) 是发动机总成，它负责装好发动机、规划 CUDA graph、管理生命周期。真正每次踩下油门、把工单变成实际计算的那双手，是 `ScheduledModelRunner`。

它像装配线上的一名工人：拿到排好序的工单之后，按固定流程完成本批次的模型前向计算。工单的排序不是它排的（那是 [WaitingQueue](05_waitingqueue.md) 的事），发动机不是它装的（那是 [ModelEngine](06_modelengine.md) 的事），但「这一批次怎么夹、怎么送、怎么取回成品」，全在它手上。

## 它在链路里的位置

把前几章的链路图补齐：

```
LLM  →  GenerationExecutor  →  PyExecutor  →  ModelEngine  →  ScheduledModelRunner  →  Model
              (接单)            (调度循环)      (装配)          (执行本批次)              (权重)
```

`ModelEngine` 在装配阶段把这个位置留成了一个接口字段。在 `tensorrt_llm/_torch/pyexecutor/model_engine.py:71` 可以看到它导入的东西：

```python
from .engine.runners.interface import ModelRunner, ScheduledInputs, ScheduledModelRunner
```

注意这一行同时导入了**抽象基类**和**输入结构**：这暗示了本章的全部内容——`ScheduledModelRunner` 是一份契约，`ScheduledInputs` 是这份契约的输入格式。

`ModelEngine` 自己并不调用具体的 `DecoderRunner`，它通过一个工厂来解析：

```python
from .engine.runners import resolve_runner_type   # model_engine.py:66
```

（`resolve_runner_type` 的具体判定逻辑不在本章视野内，按模型能力选择 decoder / encoder / encoder-decoder 三种实现，标「待核」。）这里你只需要记住：**引擎持有的是一个 `ModelRunner` 接口，而不是任何具体 runner**。这就是为什么 `DecoderRunner`（解码生成）、`EncoderDecoderRunner`（编码器-解码器模型）能共用同一套引擎代码。

## 不变与每步：三样东西的分工

读这套接口最省力的方式，是先回答一个问题：**哪些东西在构造时定死，哪些每步都在变？**

答案是三档：

| 生命期 | 类型 | 存在哪 |
|---|---|---|
| 整个 runner 生命周期 | `RunnerConfig` | 构造参数，字段只读 |
| 一次 forward | `ScheduledInputs` | 每步新建的 frozen dataclass |
| 一次 forward 的中间产物 | `PreparedInputs` | 准备阶段产出，可能被 graph 复用 |

先看最固定的那一档。

### RunnerConfig：一次定终身

打开 `tensorrt_llm/_torch/pyexecutor/engine/runners/interface.py:80`：

```python
@dataclass(frozen=True)
class RunnerConfig:
    """Immutable settings shared by encoder and decoder runners."""
    max_batch_size: int
    max_num_tokens: int
    max_seq_len: int
    max_beam_width: int
    without_logits: bool
    attention_backend: type[AttentionBackend]
```

六个字段全是容量或形状的上限。这些值的源头是第 1 章的 [LlmArgs](01_llmargs.md)——`max_batch_size`、`max_num_tokens`、`max_seq_len` 在进程启动时被解析出来，一路传到 runner 的构造参数里。

`frozen=True` 不是装饰，而是承诺：**runner 内部的缓冲区、CUDA graph 的形状、attention backend 的选择，都建立在「这些上限不会变」之上**。如果你在运行时把 `max_num_tokens` 改大，之前按老形状捕获的 graph 全部作废。想改？只能重建 runner。

`without_logits` 值得一提。它是个开关：当调用方明确不需要 logits 时（比如只看采样出来的 token、或者采样已经在图里完成了），runner 可以省掉 LM head 的 vocab gather 和一次 D2H 拷贝。这是一个纯粹的容量规划决定，所以放在这一档，而不是每步传一次。

### ScheduledInputs：每步都变的那些

翻到同一个文件的第 57 行：

```python
@dataclass(frozen=True)
class ScheduledInputs:
    """Inputs for one scheduled forward; batch and tensors are borrowed."""
    batch: ScheduledRequests
    new_tensors_device: SampleStateTensors | None = None
    cache_indirection_buffer: torch.Tensor | None = None
    gather_context_logits: bool = False
    enable_spec_decode: bool = False
    runtime_draft_len: int = 0
    inputs_staged: torch.cuda.Event | None = None
```

七个字段，可以分成三组理解：

**第一组：工单本身。** `batch` 是一个 `ScheduledRequests`，也就是调度器刚刚挑出来的这批请求。里面既有纯解码的请求，也可能有 context 阶段的请求（还记得开场那个混合 batch 吗？就在这里）。它的类型来自 `tensorrt_llm/_torch/pyexecutor/scheduler`，是调度器的输出。

**第二组：本批次的行为开关。** `gather_context_logits` 决定要不要把 prefill 阶段的 logits 也收集上来（对应用户传入的 `return_context_logits`，见第 2 章的 [SamplingParams](02_samplingparams.md)）。`enable_spec_decode` 和 `runtime_draft_len` 则是投机解码的开关与宽度——注意它们是**每步**的，因为同一条请求在不同步可能用不同的 draft 长度。

**第三组：内存所有权。** `new_tensors_device` 和 `cache_indirection_buffer` 是采样器要用的设备侧缓冲区，由调用方传进来，runner 只是借用。文档里那句 *batch and tensors are borrowed* 是关键：**runner 不拥有这些内存，也不负责释放它们**。

`inputs_staged: torch.cuda.Event` 是最不显眼、也最精妙的一个字段。它的用途写在文档字符串里（`interface.py:64-67`）：

> 让调用方可以重叠两次 forward。如果 runner 跨调用复用了 host 侧的 staging 内存，它会在自己的流消费完那块内存后，把 event 记录到流上；调用方在启动下一次 forward 之前先等这个 event，然后第二次 forward 就可以在第一次还在执行时开始了。

换句话说，这是一个**握手信物**。没有它，runner 复用 staging 缓冲就必然踩到上一次还没拷完的数据；有了它，CPU 可以在 GPU 闲着的时候提前把下一批活干完。

### 返回值：一个 dict 的约定

`ScheduledModelRunner.forward` 的签名在 `interface.py:113`：

```python
@abstractmethod
def forward(
    self,
    inputs: ScheduledInputs,
    *,
    resource_manager: ResourceManager,
    is_dummy: bool = False,
) -> dict[str, Any]:
```

返回 `dict[str, Any]` 而不是 `torch.Tensor`，是为了**可扩展**。文档里说明：返回值里可以有选择地带上 `runtime_draft_len`，用于更新下一步的 draft 长度；如果省略这个 key，就保持 `ScheduledInputs` 里传进来的长度不变。

这是一个有点松的契约：类型系统帮不了你，key 拼错要到运行时才发现。但它换来的是新增输出类型时不用改接口——代价后面在「设计取舍」里细说。

`is_dummy=True` 是另一个信号：这次 forward 不是真实请求，而是 warmup 或显存 profiling。为什么要区分？因为 dummy 走的是 `DummyRequestFactory` 造出来的假请求（`decoder/runner.py` 里从 `.dummy_requests` 导入），形状对但内容无意义，某些副作用（比如统计上报、KV cache 状态更新）必须跳过。

## warmup 与 forward：两条腿走路

`ScheduledModelRunner` 这个类本身非常短。在 `interface.py:106` 之后，它只声明了两件事：

```python
class ScheduledModelRunner(ModelRunner):
    """Execute scheduled requests with explicit runtime dependencies."""

    def warmup(self, resource_manager: ResourceManager) -> None:
        """Prepare execution, including optional graph capture, when needed."""

    @abstractmethod
    def forward(self, inputs, *, resource_manager, is_dummy=False): ...
```

`warmup` **不是** abstractmethod，默认实现是空的。`forward` 是。这个不对称本身就是设计声明：

- `forward` 是必需的，没有它就不是 runner；
- `warmup` 是可选的，一个纯 eager 的 runner 什么都不用做。

那 warmup 到底做什么？答案在 `DecoderRunner` 里。它需要在真正接单之前把 CUDA graph 捕获好、把 attention backend 的 kernel JIT 编译好、把 MoE 的 workspace 分配好。这些动作都依赖 `resource_manager` 里的实体资源——KV cache 的显存块、MoE 的 workspace。所以 `warmup` 必须**在资源就位之后**调用，这就是为什么它把 `resource_manager` 作为参数收进来，而不是从构造函数里拿。

顺带一提父类 `ModelRunner` 上的两个钩子（`interface.py:94` 和 `interface.py:102`）：

```python
def release_graphs(self, *, release_nccl_window_owners: bool = True) -> None: ...
def wait_for_input_copy(self) -> None: ...
```

`release_graphs` 的文档说得很清楚：调用方必须先停止执行并同步所有在途工作，然后才能调用它。它的目的是**在资源被替换之前释放捕获的图**，同时保留模型权重与编译/autotune 状态，好让新的资源到位后能再 warmup 一次。这是给 refit（换权重）和 KV cache 重配这类场景准备的。

`wait_for_input_copy` 是 `inputs_staged` 的另一半：如果 runner 自己拥有异步拷贝，复用 host 输入前必须等。

## DecoderRunner：装配线上的那位工人

现在看具体实现。打开 `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py:175`：

```python
class DecoderRunner(ScheduledModelRunner):
    """Run scheduled decoder generation with its own buffers, graphs and metadata."""
```

文档说「with its own buffers, graphs and metadata」——这三样正好对应装配线工人的三件装备：**夹具、检具、工艺卡**。

紧接着的类属性（`runner.py:178` 起）暴露了这个工人的可选能力：

```python
runtime_hooks: RuntimeHooks = DEFAULT_RUNTIME_HOOKS
_h2d_cache: H2DSkipCache | None = None
_step_pack: StepInputPack | None = None
copy_plan: CopyPlan = CopyPlan()
_copier: DeviceCopier | None = None
keep_greedy_only_outputs = True
```

这五个字段默认全是「关」或「空」，全由**模型自己声明**开启：

- `runtime_hooks` 是模型选择加入的 step-loop 行为集合，默认是 `DEFAULT_RUNTIME_HOOKS`；
- `_h2d_cache` 是 H2D（host→device）跳过缓存，只在 `runtime_hooks.skip_unchanged_h2d` 为真时构造；
- `_step_pack` 是 step input 打包器，只在 `runtime_hooks.pack_step_inputs` 为真时构造；
- `copy_plan` 是模型声明的拷贝计划，空计划时 `_copier` 保持 `None`。

这不是巧合，而是这套接口的一个隐藏原则：**同一个抽象，不同的模型可以选择性地打开不同的快路径，契约本身不变**。对 `ScheduledModelRunner` 来说，调用方永远只看到 `forward(inputs, resource_manager=..., is_dummy=...)`，它不知道里面走的是 CUDA graph 还是 eager、是打包上传还是逐项拷贝。

这里还有一个值得注意的守卫函数（`runner.py:162`）：

```python
def check_one_copy_path(model, plan, hooks) -> None:
    if plan and (hooks.pack_step_inputs or hooks.skip_unchanged_h2d):
        raise ValueError(...)
```

它的意思是：一个模型可以声明「我把这一步的拷贝整体挪到了 copy plan」，也可以声明「我要用 step-input pack 或 skip cache」，但**不能两个都要**。两者的语义在同一个 step 内会打架。这种「在构造期就失败」的做法，比运行到一半才发现数据不对要便宜得多。

## 一次 forward 的完整时序

把上面的零件串起来。下面是引擎这一侧发起一次 forward 的时序（简化，省略了 graph 内部的细节）：

```mermaid
sequenceDiagram
    participant E as PyExecutor
    participant R as DecoderRunner
    participant M as ResourceManager
    participant N as Model
    E->>R: Submit the scheduled batch for this step
    R->>M: Ask for KV cache pages and attention metadata
    M-->>R: Hand back borrowed buffers
    R->>R: Prepare inputs and choose graph or eager path
    R->>N: Run the model forward for this batch
    N-->>R: Return logits or in graph sampled tokens
    R-->>E: Return outputs and optional runtime draft length
```

三个细节值得停下来看：

**第一，「choose graph or eager path」是个真实的分支。** 不是每个 batch 都能走 CUDA graph——形状没被捕获过、或者这条请求被标记为 per-request prefill graph 不适用，就会掉回 eager。这是性能上最常见的意外：压测时吞吐很好，一上真实流量就跑不满，因为流量里总有些形状没被捕获。

**第二，`ResourceManager` 在箭头上是双向的。** runner 向它要 KV cache 的 page、要 attention metadata 的缓冲区，但它不拥有这些资源。资源的所有者是 `ModelEngine`，具体由 [KVCacheManager](09_kvcachemanager.md) 那一层管理。

**第三，返回值可能不包含 logits。** 如果模型开了 in-graph sampling，或者这条请求只要 greedy token，runner 可以只返回 token 而不返回完整的 vocab 分布——这直接对应 `RunnerConfig.without_logits` 和 `DecoderRunner.keep_greedy_only_outputs`。

## 设计取舍

**为什么要有抽象基类，而不是让 `ModelEngine` 直接调用 `DecoderRunner`？**

因为需要三种执行形态：decoder（自回归生成）、encoder（只编码，比如 embedding 或 vision encoder）、encoder-decoder（T5 一类）。它们的输入准备、metadata 结构、输出含义都不一样，但引擎侧希望「一轮调度 → 一次前向」这个循环只有一份代码。抽象基类提供了这个接缝，代价是多了一层间接调用，以及 `forward` 的签名必须足够泛化——所以它返回 `dict`，而不是具体的输出类型。**类型安全换扩展性**，这是本接口最明显的取舍。

**为什么 `warmup` 与 `forward` 分开，而不是第一次 forward 时自动 warmup？**

CUDA graph 的捕获需要独占 GPU、需要确定的形状、需要跳过随机会失败的路径。把它藏在第一次真实请求里，会让「第一个用户的延迟」变成几秒甚至几十秒，而且失败模式极难诊断（用户看到的是一次超时，日志里是一堆 graph capture 报错）。分离出来之后，warmup 可以在服务就绪探针返回 healthy 之前完成，失败就启动失败——这是正确的失败时机。

代价是**调用顺序变成了隐式契约**。`warmup` 必须在资源就位后调用，必须在 `forward` 之前调用；接口没强制，只能靠文档。如果有人在资源释放后又调了一次 `forward`，会得到一个很难看的 CUDA 错误，而不是一句清晰的断言。

**为什么 `ScheduledInputs` 用 borrowed data，而不是拷贝一份？**

因为每步都要拷一遍 batch 元数据，在 64 并发、每秒几十步的场景下就是可观的 CPU 开销。借用避免了这次拷贝，但把责任推给了调用方：**必须保证 GPU 消费完成前这些数据仍然有效**。这就是 `inputs_staged` 这个 event 存在的理由——它是把「隐式责任」变成「显式握手」的最小机制。

这个选择的代价在负载高时最明显。如果调用方忘了等这个 event，症状是**偶发的、不可复现的输出错乱**：某一步的 token id 串到了下一步，生成的文本莫名其妙地重复或跳字。这类 bug 在低并发下几乎测不出来。

**为什么返回值是 `dict[str, Any]` 而不是一个 typed dataclass？**

因为输出种类在持续增加：logits、采样后的 token、context logits、encoder output、`runtime_draft_len`、各种 profiling 指标。每加一种就改一次抽象基类的签名，会让所有实现和所有调用点同时要改。用 dict 的代价是编译期零保护，只有运行时 KeyError 或者更糟的静默 None。这是一个典型的「框架早期选扩展性、后期付调试成本」的取舍。

**负载下什么会先坏？**

不是算力，是**形状覆盖率**。CUDA graph 按 (batch size, draft length, …) 的元组做 key；真实流量的形状分布是长尾的，一旦某个形状没被捕获，就会静默掉回 eager，那一步的延迟可能是 graph 路径的三到五倍。表现出来就是 P99 延迟抖动，而平均值看起来正常。这也是为什么 `DecoderRunner` 里有一整套 `DecoderCudaGraphs` 和 warmup 协议——它们的核心工作就是让捕获的形状集合尽量覆盖真实分布。

## 面试视角

**Q1：`ScheduledModelRunner` 和 `ModelEngine` 的职责边界在哪？**

答：`ModelEngine` 负责「装配」——解析容量、加载权重、创建 runner、规划并捕获 CUDA graph、在析构时释放显存；`ScheduledModelRunner` 负责「执行」——把一个已经排好序的 batch 变成一次前向。判断标准很简单：**只发生一次的事情归引擎，每一步都发生的事情归 runner**。权重加载、graph 捕获属于前者；输入打包、metadata 更新、调用模型属于后者。常见错误是把「第一次 forward 时顺便捕获 graph」写进 runner，结果第一个真实请求承担了几十秒的捕获开销。

**Q2：为什么 `ScheduledInputs` 是 frozen dataclass，里面的 tensor 却是 borrowed？**

答：`frozen=True` 冻结的是**这个记录的字段引用**，不是它指向的内存。`batch` 指向调度器持有的请求对象，`new_tensors_device` 指向采样器分配的缓冲区——runner 保证不改这些字段，但不拥有它们指向的显存。这个组合让「一次 forward 的输入」成为一个不可变的、廉价的描述符，可以安全地传阅、缓存、打日志，而不用深拷贝。代价是生命周期责任外移，需要 `inputs_staged` 这类机制来协调。

**Q3：`warmup` 为什么收 `resource_manager` 参数，而不是在构造函数里保存它？**

答：因为资源的生命周期可能比 runner 短。refit（换权重）或者 KV cache 重配时，`ModelEngine` 会先 `release_graphs()` 释放依赖旧资源的图，重建资源，然后再 warmup 一次。如果 runner 在构造时就抓住了 `resource_manager` 的引用，资源一换它就指向了已释放的对象。把资源作为**每次调用的参数**传进来，强制调用方在正确的时点提供正确的资源。这是一个「依赖注入优先于持有引用」的典型例子。

**Q4：一个模型声明了 `copy_plan`，又打开了 `pack_step_inputs`，会发生什么？为什么？**

答：`check_one_copy_path` 在构造 runner 时直接抛 `ValueError`（`decoder/runner.py:162`）。原因不是性能，是语义冲突：copy plan 表达的是「这一步所有的 host→device 拷贝由我整体编排，包含合并、屏障、最终 flush」；step-input pack 表达的是「这一步的拷贝由打包器逐项发起」。两条路径都想当唯一的拷贝编排者，同时开启会导致某些拷贝被执行两次或顺序错乱。选在构造期失败，是因为这类错误的运行时表现是数据错乱，极难定位。

**Q5：为什么 `forward` 返回 `dict` 而不是 typed 对象？如果让你改，你会怎么改？**

答：历史原因是输出种类在演进中不断增加（logits、token、context logits、encoder output、draft length、profiling）。typed 对象每次扩展都要改基类签名，波及所有实现。但 `dict` 的代价是 key 拼写错误要到运行时才暴露。如果重做，比较务实的方案是保留 `dict` 作为底层，但在基类上提供 typed 的访问器（例如 `outputs.runtime_draft_len` 属性，内部读 dict 并带默认值），这样既保住扩展性，也把最常用的几个 key 收进类型检查。**常见错误答案是「改成 dataclass 就行」——那只是把问题从调用方挪到了所有实现的返回语句上，没有解决扩展性问题。**

## 下一章

现在你知道一个 batch 是怎么被 runner 变成一次前向的了。但还有一个黑盒没打开：runner 在调用模型之前，需要准备一大堆「这次 attention 该怎么算」的信息——哪些 token 属于哪条请求、每条序列的 KV 有多长、page table 怎么寻址、用了哪种 mask。这些信息不属于 runner，也不属于模型，它们被打包成一个独立的对象在两者之间传递。

那个对象就是 `AttentionMetadata`。下一章我们会看到，为什么这套框架要把「怎么算 attention」的全部描述从模型里剥离出来，以及当 batch 从 1 条变到 64 条、从纯 decode 变成 decode+prefill 混合时，这个描述符是如何被增量更新的。

→ [AttentionMetadata](08_attentionmetadata.md)