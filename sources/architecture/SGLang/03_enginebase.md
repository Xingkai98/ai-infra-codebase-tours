# Chapter 3: EngineBase

## 一个开端问题：换一台发动机，油门和刹车要重新学吗？

想象你开惯了家里的车，突然换了一辆租来的车。方向盘、油门、刹车的位置基本一样，你不需要重新考驾照。发动机内部可能是四缸、六缸、电动，但**驾驶接口**是统一的。

推理引擎也一样。SGLang 里有直接跑模型的 `Engine`，也有通过 HTTP 服务器转发的 `HttpServerEngineAdapter`，未来还可能有更多后端。客户端代码不想关心“我到底在调用谁”，它只想说四件事：

1. 给我生成一段文本；
2. 把缓存清掉；
3. 更新模型权重；
4. 把显存先释放一下，等会儿再要回来。

`EngineBase` 就是这四个动作的**通用接口**。它不负责实现，只负责规定“有哪些按钮、按钮长什么样”。第 1 章 [ServerArgs](01_serverargs.md) 把启动参数一次性封盘，第 2 章 [ModelRegistry](02_modelregistry.md) 把架构名映射到模型类，而本章的 `EngineBase` 回答的是：**配置和模型都就位之后，客户端到底怎么操作它们？**

## 它到底约定了哪几组方法

打开 `python/sglang/srt/entrypoints/EngineBase.py:7`，你会看到一个很短的抽象基类：

```python
class EngineBase(ABC):
    """Abstract base class for engine interfaces..."""
```

`ABC` 是 Python 的抽象基类。它不能直接实例化，子类必须把标了 `@abstractmethod` 的方法全部实现，否则连 `__init__` 都过不去。这就像一份“必装零件清单”：少装一个，车不允许出厂。

方法可以分成五组：

| 组别 | 方法 | 作用 |
|---|---|---|
| 生成 | `generate` | 输入 prompt 或 token ids，输出文本或流式结果 |
| 缓存 | `flush_cache` | 清空 KV cache，避免旧缓存污染新权重 |
| 权重更新 | `begin_weight_update` / `end_weight_update` / `update_weights_from_tensor` | 打开会话、写入张量、提交收尾 |
| LoRA | `load_lora_adapter` / `unload_lora_adapter` | 热加载、热卸载适配器 |
| 显存与生命周期 | `release_memory_occupation` / `resume_memory_occupation` / `shutdown` | 暂时让出显存、恢复、关停 |

`generate` 和 `flush_cache` 都是 `@abstractmethod`（`EngineBase.py:13`、`EngineBase.py:42`）。而 `load_lora_adapter` 在基类里只有一个 `pass`（`EngineBase.py:67`），意思是**选装件**：子类不实现也能跑，只是调用时什么也不发生。这种“必装 + 选装”的混搭，是后面设计取舍的来源。

## `generate` 为什么参数这么多

第一次看到 `generate` 的签名，很多人会愣住：prompt、sampling_params、input_ids、image_data、return_logprob、logprob_start_len、top_logprobs_num、lora_path、custom_logit_processor、return_hidden_states、stream、bootstrap_host、bootstrap_port、bootstrap_room、routed_dp_rank、disagg_prefill_dp_rank、rid、priority、session_id……三十多个参数。

别慌，它们其实只回答四个问题：

1. **输入是什么？** `prompt` 是原始文本，`input_ids` 是已经 tokenize 好的 id。二选一。`image_data` 给多模态模型用。
2. **怎么采样？** `sampling_params` 是一个字典或字典列表，里面放 temperature、top_p、max_new_tokens 等。
3. **要额外返回什么？** `return_logprob` 要 logprob，`return_hidden_states` 要隐藏状态，`lora_path` 指定本次请求用哪个 LoRA。
4. **请求怎么路由？** `bootstrap_host`、`bootstrap_port`、`bootstrap_room` 用于 disaggregated prefill（把 prefill 和 decode 拆到不同机器）；`rid` 是请求 id；`priority` 是优先级；`session_id` 用于会话粘滞。

所有参数都同时接受“单个值”和“列表”。比如 `prompt` 可以是 `str` 或 `List[str]`，`sampling_params` 可以是 `Dict` 或 `List[Dict]`。这是为了**一个方法同时支持单条和批量**：传一个就是单条，传列表就是批量。返回值也一样：

```python
) -> Union[Dict, Iterator[Dict]]:
```

非流式返回一个 `Dict`；`stream=True` 时返回一个 `Iterator[Dict]`，里面每个元素是一个增量 chunk。调用方必须自己根据 `stream` 分支处理。这个设计省掉了一个 `generate_stream` 方法，但代价是类型签名变复杂，新手容易忘记判断 `stream`。

## 权重更新为什么需要“开门”和“关门”

`update_weights_from_tensor` 看起来已经能更新权重了，为什么还要 `begin_weight_update` 和 `end_weight_update`？

因为权重更新不是“一次 POST 就完事”。在张量并行（TP）和流水线并行（PP）下，一次更新要往多个 rank 写很多个张量；某些量化格式还需要在所有张量写完后统一做收尾（比如重新计算 scale）。如果每写一个张量就立刻生效，中间状态可能被正在推理的请求读到，轻则输出乱码，重则直接报错。

所以接口把更新拆成三个阶段：

1. `begin_weight_update(selector="all")`：打开一个更新会话，告诉引擎“接下来要改权重，请准备好”。
2. `update_weights_from_tensor(...)`：可以调用多次，每次传一批 `(name, tensor)`。
3. `end_weight_update()`：关闭会话，提交所有改动，完成量化收尾。

这就像搬家：先跟物业报备开门（begin），然后一件件搬家具（update），最后关门上锁（end）。如果没开门就直接搬，物业会拦你。`HttpServerEngineAdapter` 在 `http_server_engine.py:101` 实现了 `begin_weight_update`，在 `http_server_engine.py:104` 实现了 `end_weight_update`，都是转发到 HTTP 端点。

## 显存管理：冬眠，不是关机

`release_memory_occupation` 和 `resume_memory_occupation` 是一对。前者把 GPU 显存暂时让出去，后者再要回来。它们和 `shutdown` 的区别是：

- `release_memory_occupation`：进程还活着，模型结构还在，只是 KV cache、部分权重或临时缓冲区被释放。适合强化学习场景：训练和推理共用一张卡，训练时把推理引擎“冻住”，训练完再“唤醒”。
- `shutdown`：直接关进程，清理所有资源。调用之后这个引擎实例就不能再用了。

接口没有规定 `release_memory_occupation` 必须在“没有正在进行的请求”时调用。这是一个隐含前提：如果你在生成到一半时释放显存，行为未定义。基类不检查，靠调用方自觉。

## 一个 HTTP 引擎如何实现它

`HttpServerEngineAdapter` 是 `EngineBase` 的一个具体子类（`http_server_engine.py:59`）。它自己不跑模型，而是启动一个子进程跑 HTTP 服务器，然后把所有方法翻译成 HTTP 请求。

```python
class HttpServerEngineAdapter(EngineBase):
    def __init__(self, **kwargs):
        self.server_args = ServerArgs(**kwargs)
        self.process = launch_server_process(self.server_args)
```

`launch_server_process` 会先调用 `server_args.resolve_once()`（`http_server_engine.py:21`），确保配置在父进程里已经封盘，再把 `ServerArgs` 交给子进程。这样做的原因是：解析管线会探测设备，而 fork 出来的子进程如果父进程已经初始化过 CUDA，就不能再重新初始化。细节在第 1 章 [ServerArgs](01_serverargs.md) 里讲过，这里不重复。

`generate` 方法把参数塞进一个 payload，然后 POST 到 `/generate`（`http_server_engine.py:135`）。注意它**没有**接收 `stream` 参数。也就是说，这个 HTTP 适配器只实现了非流式生成。基类允许流式，但具体适配器可以选择不支持——调用时传 `stream=True` 会直接因为参数不匹配而报 `TypeError`。这是“胖接口 + 部分实现”的典型表现：接口定义了能力，实现可以只覆盖自己需要的子集。

整个调用链可以用一张图看清：

```mermaid
sequenceDiagram
    participant C as Client
    participant E as EngineBase
    participant A as HttpAdapter
    participant H as Server
    participant W as Worker
    C->>E: generate request
    E->>A: unified method call
    A->>H: HTTP POST generate
    H->>W: forward batch
    W-->>H: logits and tokens
    H-->>A: JSON result
    A-->>C: dict or stream
```

图里 `EngineBase` 是接口层，`HttpAdapter` 是转接头，`Server` 是 HTTP 服务器，`Worker` 是真正跑模型前向的 TP worker。客户端只跟 `EngineBase` 打交道，换一个适配器（比如直接跑模型的 `Engine`）时，客户端代码不用改。

## 设计取舍

**第一，胖接口 vs 多个小接口。** `EngineBase` 把所有能力塞进一个类，而不是拆成 `Generator`、`WeightUpdater`、`MemoryController` 三个接口。好处是客户端只需要持有一个引擎对象，换引擎时一个类型就够；坏处是实现者可能被迫实现一堆用不到的方法，于是出现了 `load_lora_adapter` 这种默认 `pass` 的“选装件”。如果拆成小接口，实现者可以只实现自己关心的部分，但客户端就要管理多个对象，依赖注入更复杂。SGLang 选择胖接口，是因为它的主要消费者（RL 训练框架、HTTP 适配器）通常需要全套能力。

**第二，同步方法 vs 异步接口。** 基类全部是同步方法，`generate` 的流式返回也是一个同步迭代器。但 HTTP 服务器内部是异步的（FastAPI + asyncio）。适配器用同步的 `requests.post` 去调异步服务器，在 Python 客户端里会阻塞线程。好处是接口简单，任何语言都能实现；坏处是高并发客户端需要自己开线程池。如果要支持 Python 异步客户端，就得再加一套 `async def generate`，接口会翻倍。

**第三，权重更新的两阶段提交。** `begin` / `update` / `end` 增加了服务端状态：引擎必须记住“当前是否处于更新会话中”，并拒绝会话外的更新。这换来了多张量、多 rank 更新的原子性。如果只提供一个 `update_weights` 方法，调用方要么把所有张量塞进一个巨大请求（内存爆炸），要么自己保证顺序（容易出错）。代价是并发推理必须被暂停或做版本隔离，否则请求可能读到半新半旧的权重。基类没有定义“更新期间是否允许推理”，这是实现者要决定的策略。

**第四，接口没有背压和超时。** `generate` 返回迭代器后，如果消费者读得慢，服务端会缓冲流式结果；接口里没有 `abort` 方法，也没有超时参数。HTTP 适配器靠 `requests` 的默认超时和服务器端的请求生命周期管理来兜底。在过载场景下，客户端可能一直挂着，直到 TCP 超时。这是“保持接口最小”的代价：把流控推给了传输层和调用方。

## 面试视角

**问题 1：为什么用抽象基类（ABC）而不是 `typing.Protocol` 或鸭子类型？**

回答骨架：ABC 在实例化时就强制检查抽象方法是否实现，错误发现得早；`isinstance(engine, EngineBase)` 也能做明确的类型判断。Protocol 更轻量，不需要继承，适合解耦，但它只在类型检查器里起作用，运行时不会阻止一个缺方法的对象被当成引擎使用。SGLang 的适配器数量不多，用 ABC 换来的显式契约更值。常见坑：说“ABC 性能更好”——其实 ABC 没有运行时性能优势，主要是工程约束。

**问题 2：`generate` 为什么同时支持 `prompt` 和 `input_ids`，返回类型为什么是 `Union[Dict, Iterator[Dict]]`？**

回答骨架：`prompt` 给文本输入，`input_ids` 给已经 tokenize 好的输入，避免重复 tokenize；单值和列表的联合类型让一个方法同时支持单条和批量。`stream=True` 时返回迭代器，否则返回字典，这样不用定义两个方法。代价是签名复杂，调用方必须自己判断 `stream` 并选择消费方式。常见坑：以为返回值永远是迭代器，或者以为传列表就一定返回列表。

**问题 3：权重更新为什么需要 `begin_weight_update` 和 `end_weight_update`？**

回答骨架：多 rank、多张量的更新需要原子性；`begin` 打开会话，`update` 可以分多次写，`end` 统一提交并做量化收尾。如果没有会话，中间状态可能被推理请求读到，TP 各 rank 之间也可能不一致。代价是服务端要维护会话状态，并且更新期间通常要暂停推理或做版本隔离。常见坑：说 `begin/end` 是为了鉴权——鉴权是 HTTP 层的事，跟权重更新会话无关。

**问题 4：`release_memory_occupation` 和 `shutdown` 有什么区别？**

回答骨架：`release` 是暂时让出显存，进程和模型结构还在，之后可以 `resume` 重新占用；`shutdown` 是终止进程，实例报废。`release` 适合 RL 训练和推理交替使用同一张 GPU 的场景。接口没有规定 `release` 时不能有在途请求，调用方必须自己保证安全。常见坑：以为 `release` 会把权重删掉——它只是释放占用，恢复时还要能拿回来。

**问题 5：`HttpServerEngineAdapter` 如何实现流式生成？它实现了吗？**

回答骨架：基类 `generate` 有 `stream` 参数，返回类型允许 `Iterator[Dict]`；但 `HttpServerEngineAdapter.generate` 的签名里没有 `stream`，它只 POST 一个普通 JSON 并返回 `response.json()`，所以这个适配器目前只支持非流式。这说明“接口定义能力”不等于“每个实现都支持全部能力”。调用方如果传 `stream=True`，会因为参数不匹配直接报错，而不是静默降级。常见坑：以为所有 `EngineBase` 子类都自动支持流式。

## 下一章

现在你已经知道客户端怎么通过 `EngineBase` 操作引擎：生成、清缓存、更新权重、释放显存。但 HTTP 服务器收到一个 OpenAI 格式的 `/v1/chat/completions` 请求后，怎么把它变成内部 `generate` 调用？错误怎么包装成 OpenAI 的 error 对象？流式响应怎么逐块拼成 SSE？下一章 [OpenAIServingBase](04_openaiservingbase.md) 会回答这些问题。它是 HTTP 层的“请求翻译官”，把外面的 OpenAI 协议翻译成里面的引擎调用。