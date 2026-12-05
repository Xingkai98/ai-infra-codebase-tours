# Chapter 10: LLM

假设你手上有一份五千行的 JSONL，每行一句 prompt。你想让模型全部答一遍，结果存成另一个文件。你不关心端口、不关心 HTTP、不关心并发连接、也不关心什么事件循环——你只想把脚本跑完，然后去睡觉。

于是你写下两行：

```python
from vllm import LLM

llm = LLM(model="meta-llama/Llama-3-8B-Instruct")
```

再写下第三行：

```python
outputs = llm.generate(prompts, SamplingParams(temperature=0.7, max_tokens=256))
```

就这样。没有 server，没有 client，没有 `await`。

这三行背后发生的事，就是本章要拆开的东西。`LLM` 是 vLLM 面向离线用户的**入口类**：它把模型、分词器、采样参数和生成接口打包成一个对象，你只要提交提示词，就能拿到生成结果。像商场里的自助点餐机——你不用进后厨、不用认识厨师、不用知道灶台怎么排，点完屏幕，等叫号就行。

但这台点餐机并不神奇。它做的每件事都有明确分工，而这些分工正是前九章一路铺过来的。

---

## 一、一台点餐机的组装清单

先看它的类声明（`vllm/entrypoints/llm.py:57`，行号待核）：

```python
class LLM(
    BeamSearchOfflineMixin, PoolingOfflineMixin, RLOfflineMixin, OfflineInferenceMixin
):
```

四个 mixin，一个类。这不是随手堆出来的继承链，而是**按任务类型切开的离线 API**：

- `OfflineInferenceMixin`：`generate()`，文本生成；
- `PoolingOfflineMixin`：embedding、分类等池化任务；
- `BeamSearchOfflineMixin`：beam search；
- `RLOfflineMixin`：强化学习场景下的权重更新与采样。

它们共用同一个"引擎句柄"，但对外暴露的方法完全不同。所以 `LLM` 更像一个**接口装配台**：底座是同一个引擎，面板上装哪几块按键，取决于你这个模型要干哪种活。

为什么用 mixin 而不是写一个巨型类？因为池化任务根本没有"逐 token 生成"这个概念。把它和 `generate` 塞进同一个五千行的类里，读者永远分不清哪些字段属于哪个任务。切开之后，每块面板只需要管自己那部分逻辑。

---

## 二、构造函数：一百个参数怎么收成一张总单

`__init__` 的签名长得吓人：

```python
def __init__(
    self,
    model: str,
    *,
    runner: RunnerOption = "auto",
    tokenizer: str | None = None,
    tensor_parallel_size: int = 1,
    dtype: ModelDType = "auto",
    gpu_memory_utilization: float | None = None,
    ...
    **kwargs: Any,
) -> None:
```

（`vllm/entrypoints/llm.py:122`，行号待核）

这里有个关键设计：**显式参数只覆盖最常用的那一小撮，剩下的全部走 `**kwargs` 转交给 `EngineArgs`**。

`tensor_parallel_size`、`dtype`、`quantization`、`gpu_memory_utilization` 这些天天要改的，摆在明面上——IDE 能补全，文档能生成。而调度、编译、KV 传输这些进阶开关，藏在 `**kwargs` 里透传下去。这种"前门 + 后门"的结构，让入口 API 既好读，又不丢能力。

接下来是函数体开头的几段预处理。第一段：

```python
if "disable_log_stats" not in kwargs:
    kwargs["disable_log_stats"] = True
```

（`vllm/entrypoints/llm.py:175`，行号待核）

离线跑批，谁盯着 Prometheus 看？默认关掉统计，省下每步的统计开销。你想看，显式传 `disable_log_stats=False` 就行。

第二段处理 `worker_cls`：

```python
if "worker_cls" in kwargs:
    worker_cls = kwargs["worker_cls"]
    if isinstance(worker_cls, type):
        kwargs["worker_cls"] = cloudpickle.dumps(worker_cls)
```

（`vllm/entrypoints/llm.py:177`，行号待核）

为什么要 cloudpickle？因为 `LLM` 构造出来的配置最终要被送进 worker 子进程（第4章 [WorkerBase](04_workerbase.md)）。你在脚本里临时定义的一个类，普通 pickle 序列化不了——它只认"模块级可导入的名字"。cloudpickle 把类的字节码一起打包，子进程反序列化就能重建。这是"离线脚本里可以随手写一个自定义 worker"的代价：多一次序列化。

第三段处理 `kv_transfer_config`：dict 转成 `KVTransferConfig`，`ValidationError` 转成 vLLM 自己的 `VLLMValidationError`，并带上参数名。这样用户拿到的报错是"你传的 `kv_transfer_config` 有问题"，而不是一段 pydantic 的原始堆栈。

然后是那个不起眼但很关键的辅助函数：

```python
def _make_config(value: Any, cls: type[_R]) -> _R:
    if value is None:
        return cls()
    if isinstance(value, dict):
        return cls(**{k: v for k, v in value.items() if is_init_field(cls, k)})
    return value
```

（`vllm/entrypoints/llm.py:205`，行号待核）

一个函数，解决三种写法：不传、传 dict、传对象。注意 `if is_init_field(cls, k)`——传 dict 时会**过滤掉不属于构造参数的键**。这是为了兼容"配置文件里多写了一个字段"的场景：多写的被静默丢掉，而不是让整个启动失败。

`compilation_config` 有个特例：

```python
if isinstance(compilation_config, int):
    compilation_config_instance = CompilationConfig(
        mode=CompilationMode(compilation_config)
    )
```

（`vllm/entrypoints/llm.py:213`，行号待核）

这是给"我只想传一个数字"的人准备的语法糖：`compilation_config=3` 等价于 `CompilationConfig(mode=CompilationMode(3))`。第1章 [VllmConfig](01_vllmconfig.md) 说过所有配置要归一化，这里就是归一化的第一道关卡。

最后一段是硬性拒绝：

```python
_dp_size = int(kwargs.get("data_parallel_size", 1))
if _dp_size > 1 and not _distributed_executor_backend == "external_launcher":
    raise VLLMValidationError(...)
```

（`vllm/entrypoints/llm.py:225`，行号待核）

离线单进程里想开数据并行？vLLM 直接拒绝。因为 DP 的本质是"多个独立引擎进程 + 一个外部协调者"，一个 Python 脚本里的一个 `LLM` 对象撑不起这个拓扑。想 DP，去用 `vllm serve`，或者自己起多个进程。**边界画在构造函数里，比画在跑到一半时崩掉要好得多。**

---

## 三、点餐机里到底装了哪四样东西

回到本章开头那句描述：`LLM` 封装了**模型、分词器、采样参数和生成接口**。这四样在代码里各自落在哪？

**模型**：`model` 参数（HuggingFace 名字或本地路径）进 `EngineArgs`，最终变成第1章 [VllmConfig](01_vllmconfig.md) 里的 `ModelConfig`，再由第2章 [BaseModelLoader](02_basemodelloader.md) 把权重搬进显存。

**分词器**：`tokenizer`、`tokenizer_mode`、`skip_tokenizer_init` 三个参数控制。注意分词器**不在引擎核心里**——它在 `LLMEngine` 外层的 renderer 中（`vllm/v1/engine/llm_engine.py:96`，行号待核）。这样做的好处是：多个前端进程可以各自持有分词器，而引擎核心只吃 token id。

**采样参数**：`SamplingParams` 不在构造函数里，而是在每次 `generate` 时传，因为不同批次要用不同的温度、top_p、停止词。构造函数里只有一个 `seed=0`，它是整个实例的随机种子基线。

**生成接口**：`generate()` 来自 `OfflineInferenceMixin`（`vllm/entrypoints/common/offline.py`，行号待核）。这个拆分让"怎么生成"和"怎么池化"互不干扰。

---

## 四、从 LLM 到 LLMEngine：交接棒

预处理完之后，`LLM` 做的事其实很朴素：把收拾好的参数交给 `EngineArgs`，再让 `LLMEngine` 从它构造出来。关键在这三行（`vllm/v1/engine/llm_engine.py:213`，行号待核）：

```python
vllm_config = engine_args.create_engine_config(usage_context)
executor_class = Executor.get_class(vllm_config)
return cls(vllm_config=vllm_config, executor_class=executor_class, ...)
```

第1章 [VllmConfig](01_vllmconfig.md) 已经拆过一次：`create_engine_config` 把散参数归一化成一张总单，`Executor.get_class` 按并行配置挑一个执行器（第5章 [Executor](05_executor.md)），最后把两者一起交给 `LLMEngine`（第8章 [LLMEngine](08_llmengine.md)）。

所以 `LLM` 在整张图里的位置是：**它在 `EngineArgs` 的上游，在所有重量级组件的外面**。它自己不持有 executor、不持有 scheduler、不碰 KV cache。它只持有一个 `LLMEngine` 实例，然后把这个实例包成用户友好的形状。

这就是入口类的全部意义：**把复杂度挡在门外，把接口留在手上。**

---

## 五、generate 的一次完整旅程

一次 `generate(prompts, sampling_params)` 的旅程，可以画成这样：

```mermaid
sequenceDiagram
    participant U as 用户脚本
    participant L as LLM
    participant E as LLMEngine
    participant C as EngineCore
    participant O as OutputProcessor
    U->>L: 提交提示词和采样参数
    L->>E: 为每条提示词加入请求
    loop 直到没有未完成请求
        E->>C: 取一步调度输出
        C-->>E: 返回新生成的 token
        E->>O: 处理成请求输出
    end
    O-->>L: 汇总全部结果
    L-->>U: 按输入顺序返回文本
```

拆开看是四个动作。

**第一，前置处理。** 每条 prompt 要过一遍分词器（由 renderer 提供），`SamplingParams` 要校验、补齐默认值。这一步在 `LLMEngine.add_request` 里做（`vllm/v1/engine/llm_engine.py:280`，行号待核），它把 `EngineInput` 转成 `EngineCoreRequest`。

**第二，全部入队。** 注意：不是"一条一条轮流生成"，而是先把**所有** prompt 都 `add_request` 进引擎，然后才开始转圈。这一点至关重要——它让第7章 [SchedulerInterface](07_schedulerinterface.md) 有机会把不同请求拼进同一个 batch。

**第三，转圈。** 主循环朴素得不能再朴素：

```python
while self.llm_engine.has_unfinished_requests():
    outputs = self.llm_engine.step()
```

`step()` 就是第8章 [LLMEngine](08_llmengine.md) 里那条同步流水线（`vllm/v1/engine/llm_engine.py:391`，行号待核）：取输出 → 处理 → 返回一批 `RequestOutput`。

**第四，重排序。** 引擎内部的完成顺序是乱的——短 prompt 先跑完，长的后跑完。但用户的 `outputs` 列表必须和输入的 `prompts` 一一对应。所以收集阶段会按 `request_id` 归位，最后一次性返回。

这是"自助点餐机"最像人的地方：你的套餐可能比隔壁晚出锅，但叫号一定按点单顺序叫你。

---

## 六、为什么不能一条一条来

初学者最容易写出的循环是：

```python
for p in prompts:
    out = llm.generate(p, params)
```

功能上没错，性能上一塌糊涂。

理由很简单：每次 `generate` 调用都是一次完整的"启动 → 排空 → 收尾"。第一次调用只塞了一个请求进 batch，GPU 大部分算力空转；更要命的是，两次调用之间连前缀缓存都很难命中，因为 prompt 大小对不齐，块级匹配的收益被稀释。

正确的姿势是**一次把所有 prompt 交出去**，让 [SchedulerInterface](07_schedulerinterface.md) 去决定这一轮谁上、下一轮谁上。它会把长 prompt 切成 chunk（chunked prefill），会把刚 decode 完的请求的 KV 块暂时留在显存里，会把等待队列和运行队列重新排一遍优先级。

你在脚本里看到的是"一个 generate 调用"，实际上后厨一直在高速轮转。

---

## 七、几个会咬人的细节

**一个进程，一个 LLM。** 构造函数跑完，模型权重和 KV cache 就已经占住显存了。再 `LLM(model="...")` 一次，就是第二份权重。离线脚本里想换模型，得先 `del llm` 再建新的。

**`gpu_memory_utilization` 默认是 `None`，不是 `0.9`。** 因为 CUDA / ROCm 上默认启用 extensible KV cache：先用虚拟地址预留一大段，预热（CUDA graph capture）之后按**实测剩余显存**提交物理页。这比按比例估算更贴近真实可用量。只有共享 GPU 时你才需要显式设置它。

**`skip_tokenizer_init=True` 时，prompt 必须是 token ids。** 关掉分词器初始化后，`prompt` 字段就不接受字符串了，只接受 `TokensPrompt`。这是给"我自己在外面做好 tokenize"的场景准备的——更快，但责任转移给了你。

**`outputs` 里的文本是增量还是全量？** 取决于 `SamplingParams.output_kind`。离线默认是 `CUMULATIVE`，`RequestOutput.outputs[0].text` 是完整结果，不是这一步新增的那几个 token。

**`n > 1` 时一条 prompt 会变成多个请求。** `add_request` 会把父请求 fan-out 成 n 个子请求，各有各的 `request_id`，最后在父请求层面聚合（`vllm/v1/engine/llm_engine.py:340`，行号待核）。

---

## 设计取舍

**取舍一：平铺参数 vs 只收一个 config 对象。**
`LLM.__init__` 有几十个显式参数，看起来违背了"配置对象更好管理"的原则。但入口类的第一诉求是**可发现性**：用户敲下 `LLM(` 时，IDE 就该弹出 `tensor_parallel_size`、`dtype`、`quantization`。如果只收一个 `EngineArgs`，用户得先学会另一个类的构造方式才能写第一行代码。代价是签名长、默认值要在 `LLM` 和 `EngineArgs` 两处维护，以及 `**kwargs` 后面的字段没有静态类型检查。

**取舍二：mixin 拆分 vs 单一巨型类。**
拆开之后，池化模型不用背着生成相关的字段，beam search 也只在需要时加载。代价是 MRO 变复杂了，排查"这个方法到底从哪个 mixin 来的"要多跳几层；而且 mixin 之间靠 `self.llm_engine` 这种隐式契约共享状态，没有接口能强制约束。

**取舍三：同步阻塞接口 vs 直接暴露引擎。**
`generate` 是同步的，调用期间整个线程被占住。对批处理脚本这是优点——你不用管并发，跑完就是跑完。对交互式应用这是缺点——一次只服务一个用户。所以 vLLM 把在线场景整个交给了第9章 [AsyncLLM](09_asyncllm.md)：异步、流式、每来一个 token 就能推给客户端。**同一个引擎内核，两副面孔，各自把不擅长的那部分藏起来。**

**取舍四：单进程禁止 DP。**
`data_parallel_size > 1` 直接抛错，看起来不够灵活。但 DP 的本质是"多个引擎进程 + 一个协调者"，一个 Python 对象没法凭空造出这个拓扑。与其让用户跑到一半发现显存分配失败，不如在构造函数里就拒绝。想 DP，走 `vllm serve` 或外部 launcher，那是另一条路。

**压力下会发生什么？**
50 个 prompt 一起灌进去、远超 `max_num_seqs` 时，引擎不会崩：多出来的请求待在等待队列里，调度器每步按预算放行。真正危险的是 `max_model_len` 配小了——长 prompt 会在 `add_request` 阶段被拒绝，报错退出，而不是默默截断。**沉默的错误比响亮的错误贵得多。**

---

## 面试视角

**Q1：`LLM` 和 `AsyncLLM` 有什么区别？各自适用什么场景？**

要点：`LLM` 是同步、阻塞的离线入口，内部持有一个 `LLMEngine`，一次 `generate` 把所有 prompt 灌进去再转圈 `step()`，适合批处理脚本。`AsyncLLM` 是异步、流式的在线入口，实现 `EngineClient` 协议，有后台 output handler 把 token 主动推给调用方，适合 HTTP 服务。两者共享同一个 `EngineCore`，区别只在前端的形状。边界：`LLM` 不支持流式输出，`AsyncLLM` 不适合"跑完就退出"的脚本。

常见误区：以为 `LLM` 是"简化版的 AsyncLLM"。实际上两者是**平行的**两套前端，不是包含关系。

**Q2：连续两次调用 `llm.generate()`，KV cache 会被清空吗？**

要点：不会。`LLM` 对象活着的时候，`EngineCore`、第6章 [KVCacheManager](06_kvcachemanager.md)、block pool 都一直活着。两次调用之间，已经算过的块还留着；第二次的 prompt 如果前缀相同，会命中前缀缓存，跳过那部分 prefill。但命中是**块级**的，要求前缀按 block_size 对齐。边界：如果中途做了 `reset_prefix_cache()`，或者显存不够触发抢占，缓存就可能被驱逐。

常见误区：以为"每次 generate 都是全新的开始"。这也是"一次全部交出去"比"循环调用"快得多的根本原因。

**Q3：为什么 `LLM.__init__` 接收那么多参数，而不是让用户直接构造 `EngineArgs`？**

要点：入口类的核心价值是可发现性。用户敲 `LLM(` 时，最常用的十几个参数应该直接弹出来，而不是让他先去读另一个类的文档。进阶参数通过 `**kwargs` 透传，既保留完整能力，又不污染主签名。代价是签名长、默认值两处维护、`**kwargs` 里缺少静态类型检查。

常见误区：认为"参数多就是设计差"。要区分**入口 API** 和**内部配置对象**：前者优化人类阅读，后者优化机器消费。

**Q4：`LLM` 实例能被多个线程共享吗？**

要点：不能。一个 `LLM` 对应一个 `LLMEngine`、一个 `EngineCore`、一份权重、一份 KV cache。`step()` 是有状态的——它从引擎取输出、更新输出处理器、维护未完成请求集合。两个线程同时调 `generate` 会打乱这些状态。要并发，用第9章 [AsyncLLM](09_asyncllm.md)，它内部用 asyncio 单事件循环串行化，对外表现并发。边界：纯只读操作是安全的。

常见误区：用 `ThreadPoolExecutor` 包一层就以为能并发。结果往往是断言失败或者输出错乱。

**Q5：`generate` 返回的列表顺序怎么保证和输入一致？**

要点：靠 `request_id`。`add_request` 时每条 prompt 会拿到一个 id，`OutputProcessor` 按 id 维护 `RequestState`。引擎内部的完成顺序是乱的（短的先完成），但收集阶段会按原始顺序把 `RequestOutput` 归位，所以最终列表下标和输入下标严格对应。边界：`n > 1` 时父请求会 fan-out 成多个子请求，最后在父请求层面聚合。

常见误区：以为返回顺序是"完成顺序"。如果真是那样，用户每次都得自己重排，这个 API 就没法用了。

---

## 十章之后

到这里，整条流水线你已经走完了：

- [VllmConfig](01_vllmconfig.md) 把开业计划收拢成一张总单；
- [BaseModelLoader](02_basemodelloader.md) 把权重搬进显存；
- [AttentionBackend](03_attentionbackend.md) 决定注意力 kernel 跑哪个引擎；
- [WorkerBase](04_workerbase.md) 是每张卡上的厨师；
- [Executor](05_executor.md) 是后厨主管，负责分发和收齐；
- [KVCacheManager](06_kvcachemanager.md) 是纸张仓库管理员；
- [SchedulerInterface](07_schedulerinterface.md) 是总调度室；
- [LLMEngine](08_llmengine.md) 把各车间接成流水线；
- [AsyncLLM](09_asyncllm.md) 让流水线同时服务一千个客户；
- `LLM` —— 就是你现在站的地方，整栋楼的前台。

从前台往里走，每一层都有自己的名字、自己的边界、自己不肯让步的取舍。这正是 vLLM 值得读的原因：它不是"一个很大的文件"，而是一叠各自解决问题的小设计。

接下来该你上场了。试着打开 `vllm/entrypoints/llm.py`，找到那个你觉得最没必要存在的参数，然后问自己：如果删掉它，谁会坏？答案往往就藏在下一层的某个类里。