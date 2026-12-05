# Chapter 8: LLMEngine

你在 `/v1/chat/completions` 上 `curl` 了一下，返回了一行 SSE 流；你的同事在另一台机器上，把同一个 OpenAI 协议接到了 vLLM 后端；还有一位同事接的是 TensorRT-LLM。请求字段完全不同：vLLM 收 `text_input` 和 `sampling_parameters`，TRT-LLM 把 `max_tokens`、`top_p`、`temperature` 拆成一堆独立张量，Python backend 甚至可能直接走 BLS 绕一圈。

那问题来了：为什么他们的 `curl` 命令一字不差，而底层后端可以完全不同？为什么同一份 `chat.py` 路由代码，既能接 vLLM，又能接 TRT-LLM，还能接自定义 backend？

答案就藏在 `python/openai/openai_frontend/engine/engine.py` 里一个看起来像装饰品的类型：`LLMEngine`。它不是抽象基类，不是 C++ 虚函数，而是 Python 的 `typing.Protocol`——一个**结构化接口**。它做的事和 220V 插座标准一模一样：不规定墙里的电来自火电还是水电，只规定插头的三个孔长什么样。

## 为什么需要它

回顾 [第 6 章](06_httpapiserver.md)和[第 7 章](07_triton_server_grpc_server.md)：`HTTPAPIServer` 和 `triton::server::grpc::Server` 的 endpoint 都把 KServe 的表格硬编码到了 `TRITONSERVER_InferenceRequest` 上。JSON 收进来、填 Triton 表格、调 `TRITONSERVER_ServerInferAsync`、再把 response 表填回 KServe——这条流水线是死的。

但大模型推理世界没这么整齐。同一个 chat 语义，不同后端要求的输入张量完全不同；更麻烦的是 tokenizer、chat template、tool call parser、stop 序列、logprobs 格式化这些"外围"逻辑，如果下沉到 C++ 层，等于把 HuggingFace 生态重写一遍。所以真正的切法不是「再写一个 endpoint」，而是「在 endpoint 之下抽一层」。

这一层就是 `LLMEngine`。它像电源插座：**下面接什么电源由引擎自己决定，上面只需按标准插入一个 OpenAI 形状的插头**。

## 一个 Protocol，八个方法

打开文件，第 43 行就是核心：

```python
# python/openai/openai_frontend/engine/engine.py:43
class LLMEngine(Protocol):
```

注意它**不是继承某个具体基类/ABC，而是继承 `typing.Protocol`**；`Protocol` 不是 final，Protocol 类不能直接实例化。它的语义是：**任何拥有下面这些方法签名的类，都自动被当作 `LLMEngine`**，不需要显式继承。`TritonLLMEngine` 里那句 `class TritonLLMEngine(LLMEngine)` 主要是为了 IDE 补全，不是运行时的必要条件。这是 Protocol 和 ABC 的关键区别。

接下来是那八个方法，按用途分三组：

**状态组**（`:52` 到 `:68`）：`ready()`、`metrics()`、`models()`。`ready()` 返回布尔值供健康检查用，`metrics()` 直接吐出 Prometheus 格式字符串，`models()` 返回 OpenAI 的 `Model` 列表。

**推理组**（`:70` 起到 `:108` 左右）：`chat`、`completion`、`embedding`。注意它们都是 `async def`。以 `chat` 为例：

```python
# python/openai/openai_frontend/engine/engine.py:70
async def chat(
    self, request: CreateChatCompletionRequest
) -> CreateChatCompletionResponse | AsyncIterator[str]:
```

返回类型用 Python 3.10 的联合语法，一次塞了两件事——这个设计后面细说。

**管理组**（`:110` 起）：`load_model` 和 `unload_model`。`load_model` 的 docstring 写得很直白：**Only available in EXPLICIT model control mode**，内部会 block 直到模型加载完成。

一看到这里就应该清楚了：这个接口是 **1:1 对齐 OpenAI endpoint** 的。chat 对 chat，completion 对 completion，embedding 对 embedding。类的 docstring 里也说了：

> NOTE: This interface is subject to change, and may land on something more generic rather than the current 1:1 with OpenAI endpoints over time.

这是设计者自己留的「我可能后悔」的余地——今天它是 OpenAI 形状，未来可能演化成更通用的形状。

## 流式和非流式：一个返回类型塞了两件事

`chat` 的返回类型是最有意思的地方。它是一个 `Union`：要么 `CreateChatCompletionResponse`，要么 `AsyncIterator[str]`。

打开调用方 `chat.py`：

```python
# python/openai/openai_frontend/frontend/fastapi/routers/chat.py:53
response = await raw_request.app.engine.chat(request)
if request.stream:
    return StreamingResponse(response, media_type="text/event-stream")
return response
```

前端不问引擎「你是不是 streaming」，它只看请求里的 `request.stream` 位。如果 stream，就把返回 object 当成 async iterator 包进 `StreamingResponse`，一个个 SSE chunk 往客户端写；否则直接 JSON 序列化。

**为什么不拆成 `chat()` 和 `chat_stream()` 两个方法？** 因为 OpenAI 协议就是**一个 endpoint、一个 `stream` 字段**。如果拆成两个方法，每个后端都得实现两遍：一遍拼完整 response，一遍发流。而现在只需要实现一份 `chat`，内部自己判断。前端也只需要一个入口。

代价是**类型系统罩不住了**。声明 `| AsyncIterator[str]` 之后，调用方必须自己知道 `request.stream` 是真是假才能安全使用返回值——如果引擎撒谎（stream 却返回 dict），前端会在 `StreamingResponse` 里抛异常。这是 Python 类型系统的先天局限，Protocol 帮不了你。

## 谁来满足这个接口

`TritonLLMEngine` 在 `python/openai/openai_frontend/engine/triton_engine.py` 里。它的 `ready()` 直接调 `self.server.ready()`，`metrics()` 直接调 `self.server.metrics()`——它们是 `tritonserver` Python binding 暴露的方法，由 [TRITONSERVER_Server](01_tritonserver_server.md) 直接回答。`chat()` 就重了：查模型 metadata、应用 chat template、把 OpenAI request 转成 Triton request、调 `async_infer`、再把 Triton output 拼回 OpenAI response。

在 `main.py` 里，装配只有三步：`tritonserver.Server(...)` 起服务 → `TritonLLMEngine(server=..., tokenizer=...)` 包一层 → `FastApiFrontend(engine=...)` 挂上去。前端拿到的是一个对象，只知道它有 `chat`、`completion`、`embedding`——下面接的到底是 vLLM 还是 TRT-LLM，它毫不关心。

## 一张图看清调用链

```mermaid
sequenceDiagram
    participant C as Client
    participant R as Router
    participant E as LLMEngine
    participant S as Server

    C->>R: Send chat request
    R->>E: invoke chat method
    E->>S: run async inference
    S-->>E: streaming token responses
    E-->>R: yield event chunks
    R-->>C: forward event stream
```

Router 只知道「engine 有 chat」。Engine 只知道「我要调 server 的 async infer」。Server 不知道上面还缠了几层。每一层只依赖下面那层的协议，从不反向引用。把前七章串起来看：最底下 [TRITONSERVER_Server](01_tritonserver_server.md) 是 C++ 的厨房，Docker 到 [HTTPServer](05_httpserver.md) 是大堂前台，往上套一层 OpenAI 兼容层，就是这章的插座。

## 设计取舍

**Protocol vs 抽象基类**。Python 里 `abc.ABC` 能做同样的事，还能运行时 `isinstance` 检查。但 `LLMEngine` 选了 `Protocol`：好处是第三方想写自己的引擎，只要 `duck type` 就行，不必显式继承；坏处是没有运行时验证，类型错误要等到调用点才炸。在 C++ 或 Java 世界，这里几乎一定会用 active interface；Python 用 Protocol 更像「文档 + mypy 提示」，成本低但也软。

**一个类型返回流或非流**。好处是 API 干净、实现只写一份；坏处是类型信息模糊、错误要晚发现。如果这接口未来重写，我猜会把 `chat` 拆成 `chat()`（返回 response）和 `stream_chat()`（返回 iterator），或者返回一个 `ChatResult` wrapper，让调用方 `await` 它拿非流式、`async for` 它拿流式——这都需要 Python 3.10+ 的类型能力。

**同步 vs 异步的分界**。`ready`/`metrics`/`models` 是同步的，`chat`/`completion`/`embedding` 是异步的。这反映出实际经验：「健康检查可以慢但不能卡，推理必须异步不能堵 event loop」。但代价是：如果 `metrics()` 内部不小心做了一次网络 round-trip（比如去远端拉 metrics），就会阻塞整个 FastAPI event loop。这是**隐藏的坑**。

**边界情况**：`load_model` 和 `unload_model` 的 docstring 要求「只在 EXPLICIT 模式可用」——但接口层没说「如果模式不对抛什么异常」。返回 `ClientError` 还是 `ServerError`？由每个实现自己约定。这种**契约不完整**会让新写引擎的人在第一次错误处理时抓瞎。

**边界情况二**：流式迭代器被客户端中途断开时，谁负责 cancel Triton 侧的推理？`chat.py` 的 `finally` 里没写 cancel——它依赖 `TritonLLMEngine._stream_with_inference_cancellation` 内部处理。如果新写的后端忘了这一层，GPU 会继续算到 `max_tokens`，算力直接白烧。这在 RFC 里没明说，靠实现者的经验。

## 面试视角

**Q1：Protocol 和 ABC 有什么区别？这里为什么用 Protocol？**

答：Protocol 是结构化类型，任何符合方法签名的类都满足它（duck typing）；ABC 是名义类型，必须显式继承。Protocol 便宜、不侵入第三方代码，但运行时没有 `isinstance` 保护；ABC 保护强但侵入性强。`LLMEngine` 是外部可扩展的接口，用 Protocol 更合适。**常见错误**：以为 Protocol 也会在运行时检查行为——不会，它只服务 mypy/pyright。

**Q2：为什么 `chat` 的返回类型是 `Response | AsyncIterator[str]`，而不是两个方法？**

答：OpenAI 协议里 `stream` 是请求字段、一个 endpoint 一种语义；如果拆成两个方法，前端就要根据 bit 做 dispatch，把「stream 的决策」从前端漏进每个后端调用点。用一个方法的代价是返回类型模糊，需要靠调用方先检查 `request.stream` 保证安全。**常见错误**：说「因为 Python 不支持 overload」——支持，`typing.overload` 可以，但这里没用不是能力问题，是设计选择。

**Q3：SSE 流的生命周期谁管？客户端断开时怎么办？**

答：`StreamingResponse` 包 async iterator，FastAPI 逐个 pull chunk 写给客户端；引擎在 iterator 的 `__aiter__` 里维护 `model.async_infer` 的响应对象。客户端中途断开时，Starlette 会 cancel iterator，这时 `TritonLLMEngine` 必须 `responses.cancel()` 才能把 Triton 侧的推理也停掉，否则 GPU 会继续算完。**常见错误**：只 `break` 就完事，不实现 cancel——算力白烧。

**Q4：为什么这套逻辑不做在 C++ 层？**

答：OpenAI 协议的很多逻辑（chat template、tokenizer、tool call parser）都依赖 Python 生态。PyTorch/HF 那边搭积木一样组合；下沉到 C++ 会重写成重造 NLP 基础设施。代价是 Python 的 GIL 和 async 调度对高吞吐略逊色，所以底层 `async_infer` 才是真异步。**常见错误**：说「因为 Python 快」——恰恰相反，是因为生态。

**Q5：如果我要接一个新后端（比如 SGLang），需要动多少？**

答：只写一个新的 `LLMEngine` 实现类，从 `TritonLLMEngine` 那边抄骨架，把 `_create_*_request` 换成 SGLang 的 input 格式，把 stream 循环对齐 SSE 格式即可。`chat.py`、`main.py`、`engine/engine.py` 一行都不用改。这就是 Protocol 的插座价值。**常见错误**：说自己得 fork 一份 frontend——不需要，你只要在构造 `FastApiFrontend` 时传你自己的 engine。

## 收尾

等一下，这已经是最后一章了。第 1 章到第 8 章，我们从 C++ 的 `TRITONSERVER_Server` 走到 Python 的 `LLMEngine`，从一台物理机的「厨房」走到了一层协议插座。回头看开头那个 `curl`，你现在应该能回答：500 毫秒里经过了多少层、每一层知道什么、不知道什么。

如果这把螺丝刀你还没用够，建议试试自己写一个最小的 `LLMEngine` 实现——比如包装 `openai.OpenAI` 客户端，十行代码就能证明它符合 Protocol。那一刻你才真正掌握这套抽象。