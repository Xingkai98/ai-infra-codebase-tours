# Chapter 10: OpenAIService

先看一个现场。

你的应用是用 OpenAI Python SDK 写的，`client.chat.completions.create(model=..., messages=...)` 全公司跑了几十万次。今天你把它指向自己机房里的 TensorRT LLM 服务——只改了 `base_url`。非流式调用返回 200，但 `choices[0].message.content` 是空字符串；流式调用直接挂住，客户端一直等 `data: [DONE]`，服务端却把整个 JSON 一次性扔回来，而且没有按 SSE 格式分帧。代码没改、网络没断。问题出在服务端：它不认 OpenAI 协议的「格式」和「节奏」。

`OpenAIService` 就是这个格式和节奏的翻译窗口。它本身不做生成，也不碰 tokenizer；它只负责让外部应用可以用熟悉的 OpenAI 协议说话，内部把话转成引擎能听懂的请求，并把结果（或一串结果）按同样的协议吐回去。

## 它在链路里的位置

把前九章连起来看一眼，请求是从哪边进来的：

- 第 1 章 [LlmArgs](01_llmargs.md) 是**开店前的店面规划**：batch 多大、KV cache 留多少、量化走哪条路。
- 第 2 章 [SamplingParams](02_samplingparams.md) 是**每一桌客人的点菜单**：temperature、top_p、max_tokens。
- 第 3 章 [LLM](03_llm.md) 是**整台机器**，第 4 章 [GenerationExecutor](04_generationexecutor.md) 是**前台**，第 5 章 [WaitingQueue](05_waitingqueue.md) 是**候客区**，第 6 到第 9 章是**发动机、装配线、工单和仓库**。

`OpenAIService` 站在这条链的最外面，比 `LLM` 和 `GenerationExecutor` 都靠外。它的左边是 HTTP（FastAPI、aiohttp、Express 之类），右边是 `LLM.generate`（第 3 章）或 `GenerationExecutor`（第 4 章）。它不决定「这桌要微辣还是变态辣」——那是 `SamplingParams` 的事；它只决定「这张点菜单从英文翻译成中文时，不能被翻丢字段」。

理解这一点，你就不会跑去 `tensorrt_llm/serve/openai_service.py` 里找 tokenizer 或 scheduler——这个文件只有 54 行，它定义的是契约，不是实现。

## 一个只有五个方法的 ABC

打开 `tensorrt_llm/serve/openai_service.py`，最显眼的是它继承 `ABC`：

```python
# tensorrt_llm/serve/openai_service.py:24
class OpenAIService(ABC):
    @abstractmethod
    async def openai_completion(
        self, request: CompletionRequest
    ) -> UCompletionResponseOrGenerator: ...
```

它一共只声明了五个抽象方法：两个协议方法 + 三个生命周期方法。这个规模不是偷懒，而是刻意画的一条边界——**只规定前台要会做哪几件事，不规定前台是站在大厅里的真人，还是电话转接系统**。

### 两张点菜单：completion 和 chat completion

两个协议方法分别对应 OpenAI 的两个端点：

- `openai_completion`（`tensorrt_llm/serve/openai_service.py:26`）对应 `POST /v1/completions`：原始 prompt 进，一段文本出。
- `openai_chat_completion`（`tensorrt_llm/serve/openai_service.py:35`）对应 `POST /v1/chat/completions`：一个 `{role, content}` 的数组进，一条 assistant 消息出。

为什么不合并成一个方法？因为**输入结构不一样**。`CompletionRequest` 里是一个字符串 prompt；`ChatCompletionRequest` 里是 `messages` 列表，还可能有 `tools`、`tool_choice`、`response_format`。把它们塞进同一个 `request` 类型里，等于把两个协议的差异推迟到实现里去猜。拆成两个方法，类型系统就帮你把差异说清楚了。

请求模型从哪来？文件开头第一行 import：

```python
# tensorrt_llm/serve/openai_service.py:18
from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest, CompletionRequest
```

`openai_protocol` 就是 OpenAI JSON schema 在 Python 里的镜像。HTTP 层先把请求体解析成这些对象，再交给 `openai_chat_completion`。所以 OpenAIService 的入参**已经是结构化对象，不是裸 JSON**——解析和鉴权在它外面。

### 一个方法，两种返回

两个协议方法的返回值都是 `UCompletionResponseOrGenerator`：

```python
# tensorrt_llm/serve/openai_service.py:19
from tensorrt_llm.serve.responses_utils import UCompletionResponseOrGenerator
```

名字里的 `U` 就是 union。它要么是一个**已经算完的响应对象**，要么是一个**异步生成器**。具体哪一个，由请求里的 `stream` 字段决定。文件里的 docstring 把这条约定写得很直白（`tensorrt_llm/serve/openai_service.py:27-31`）：

> When request is streaming, the generator will be used to stream the response. When request is not streaming, the response will be returned directly.

所以调用方（HTTP 路由）不需要预先知道是流式还是非流式，它拿到返回值后判断类型即可：是异步生成器就 `async for` 分帧写出去，是响应对象就 `JSONResponse(...)` 一次性返回。这是这套接口最核心的设计——**把流式/非流式的开关藏在请求体里，把返回类型显式化成一条规则**。

### 生命周期三件套

剩下三个方法管服务的「开机、体检、关机」：

```python
# tensorrt_llm/serve/openai_service.py:42
async def is_ready(self) -> bool: ...
# tensorrt_llm/serve/openai_service.py:47
async def setup(self) -> None: ...
# tensorrt_llm/serve/openai_service.py:52
async def teardown(self) -> None: ...
```

`setup` 是启动时调用一次：加载模型、预热、把 `LLM` 实例建好。`is_ready` 是健康检查：可能每几秒被探针打一次，也可能在每个请求进来前被查一次。`teardown` 是停机时调用一次：释放引擎、关连接。

三个都是 `async`，原因很实际：它们要和 async web 框架共处一个事件循环。如果 `setup` 是同步的，而它在等模型加权重这种耗时操作，整个 HTTP 服务就会在一段时间里无法接受任何请求。标成 async，实现里可以用 `await` 把等待让出去。（如果你不放心，实现里也可以写成 `async def setup(self): self.llm = LLM(...)`，同步逻辑在 async 函数里照样能跑。）

## 请求怎么穿过它

下面这张图从 HTTP 边界开始，把两条路径画在一起：

```mermaid
sequenceDiagram
    participant App as App
    participant Svc as OpenAIService
    participant LLM as LLM

    App->>Svc: POST a chat completion request
    Svc->>Svc: read messages and sampling fields
    alt request asks for streaming
        Svc->>LLM: submit a streaming generation
        loop until stop token or length limit
            LLM-->>Svc: next token or finish reason
            Svc-->>App: yield one server sent event
        end
    else request asks for one response
        Svc->>LLM: submit and wait for full answer
        LLM-->>Svc: finished result with all tokens
        Svc-->>App: return one JSON body
    end
```

三件事值得注意。

第一，**翻译只发生在 Svc 里**。`temperature` 从 JSON 里读出来，被翻译成 [SamplingParams](02_samplingparams.md) 的字段；`messages` 被拼成一个 prompt（或按模型模板套成 chat template）；`stop` 被翻译成停止词或停止 token id。这一步不做，OpenAI 的参数就只是被丢掉而已——很多自制服务的 `temperature` 不生效，就是漏了这一步。

第二，**流式和非流式的分叉在 Svc 里，不在 LLM 里**。`LLM`（第 3 章）和 `GenerationExecutor`（第 4 章）本身既能吐完整结果，也能吐流式结果；是 `OpenAIService` 实现根据 `stream` 字段选择走哪条路，并决定分帧格式。所以同一个引擎，可以从两种节奏对外服务。

第三，**背压落在 `await` 上**。`async for` 一帧一帧往外写时，如果客户端读得慢（或者根本没在读），`await` 就会把 Svc 的协程挂住；此时 Svc 不会继续从 LLM 里拉 token。这一点决定了 Svc 能不能扛住大量慢客户端：只要每一层都正确地 `await`，慢客户端只会拖慢它自己，不会拖垮引擎。

## 它和下面九章怎么接上

`OpenAIService` 本身不负责调度、不负责 KV cache、不负责采样。它只是把这些能力**暴露成协议**。具体接法：

- **请求参数 → `SamplingParams`（第 2 章）**。OpenAI 的 `temperature`、`top_p`、`max_tokens`、`stop`、`seed`、`n` 在这里被翻译成 per-request 的采样配置。这一步翻错，模型答得再对，参数也不生效。
- **生成调用 → `LLM`（第 3 章）/ `GenerationExecutor`（第 4 章）**。非流式走一次 `generate` 等结果；流式走 `generate_async` 或 executor 的 `submit`，然后逐个 iteration 取 token。
- **容量 → `LlmArgs`（第 1 章）和 `KVCacheManager`（第 9 章）**。同时能挂多少条流，不由 `OpenAIService` 决定，而由 batch 上限和 KV cache 预算决定。KV cache 满了，请求不会消失，它会进 [WaitingQueue](05_waitingqueue.md) 排队——从客户端看，就是首 token 延迟变长。
- **错误 → `GenerationExecutor`（第 4 章）的错误模型**。单条请求失败（prompt 太长、采样非法）应该变成 4xx 响应体，而不是让整个服务崩溃；引擎级崩溃（CUDA OOM）才应该让 `is_ready` 返回 `False`。这个区分在第 4 章的 `_handle_background_error` 里有完整实现，`OpenAIService` 只是把它翻译成 HTTP 语义。

换句话说，`OpenAIService` 是**唯一一个同时知道 OpenAI 协议和 TensorRT LLM API 的地方**。再往下的所有层，都只认 TensorRT LLM 自己的类型。

## 设计取舍

**为什么是 ABC 而不是一个具体类？** 因为部署形态不止一种。有人要在 Python 进程里直接 `import` 一个服务做测试替身；有人要通过 HTTP 对外提供。ABC 让两种形态共享同一份契约，也让 `FastAPI` 路由可以写 `def route(svc: OpenAIService, request: ChatCompletionRequest)`，而不用关心底层是本地对象还是网络代理。代价是协议转换代码在每个实现里重复一份——公共逻辑（鉴权、限流、请求日志）只能上移到路由层或网关层。

**为什么用一个方法表达两种节奏？** 因为 OpenAI 协议里 `stream` 是请求体字段，不是两条不同的 URL。如果拆成 `openai_chat_completion` 和 `openai_chat_completion_stream` 两个方法，路由层就要先读一遍 JSON 才能决定调哪个；用一个方法返回 union，路由层把两次判断合成一次。备选方案是永远返回生成器、非流式时把生成器 `join` 成一个响应——这在实现上可行，但和 docstring 里的约定不符，也会让非流式路径多一次 `async for` 的开销。

**为什么把生命周期做成 async？** 为了和 async web 框架对齐。代价是你要在同步上下文里用 `asyncio.run(svc.setup())` 之类的方式启动，不能直接 `svc.setup()`。如果你写的是一个同步脚本，这一层会显得有点绕——但换来的是同一个实现能塞进 `uvicorn`、`aiohttp` 和 FastAPI 而不阻塞事件循环。

**压力下会坏在哪？** `OpenAIService` 不限制并发，也不做限流。这意味着两件事：第一，同一份 ABC 的不同实现，吞吐可能差一个数量级——因为批处理、流控、首 token 调度都是实现自由。第二，当 [KVCacheManager](09_kvcachemanager.md) 的预算被打满时，表现是请求排队、首 token 延迟爬升，而不是优雅降级。这时候你需要的是外层的超时和限流，而 `OpenAIService` 的契约里没有这两个抽象。这是它刻意不做的事，也是压测时最容易被误判的地方。

## 面试视角

**Q1：为什么把 OpenAIService 定义成 ABC，而不是直接实现一个类？**

先答抽象层的价值：它是协议适配层，至少两种实现（进程内嵌、HTTP 服务）共享同一份契约；测试里可以塞一个 fake 实现。再答代价：协议转换代码在每个实现里重复，公共逻辑只能上移。最后答边界：ABC 不影响性能，只影响可替换性。

常见误区：答「为了性能更好」。ABC 本身不带来性能收益，只是接口抽象。

**Q2：一个 `stream: true` 的请求，是怎么分块返回的？**

先讲机制：请求体被解析成 `ChatCompletionRequest`；`openai_chat_completion` 根据 `stream` 字段决定返回直接响应还是异步生成器；生成器每产出一个 token，就被 HTTP 层包成一条 SSE 分帧写回；客户端读到 `[DONE]` 结束。再讲对比：非流式是等整个答案生成完再写一个 JSON 体。最后讲取舍：流式首字节更快，但连接保持时间更长，占用更多并发槽位。

常见误区：答「返回值永远是生成器，非流式只是把它收集起来」——文件里的 docstring（`tensorrt_llm/serve/openai_service.py:27-31`）明确说是二选一，不是固定返回生成器。

**Q3：OpenAI 请求里的 `temperature` 最终作用在哪个对象上？**

先讲路径：`temperature` 被翻译成 [SamplingParams](02_samplingparams.md) 里的字段。再讲它和 [LlmArgs](01_llmargs.md) 的区别：后者是进程级容量配置，前者是 per-request 的策略。最后讲后果：如果翻译时漏了字段，服务端不会报错，只是采样行为不符合预期。

常见误区：答「影响 max_batch_size」。temperature 不改变批大小；它只改变每个 token 的采样分布。

**Q4：`setup`、`is_ready`、`teardown` 分别什么时候被调用？**

先讲时序：`setup` 在启动时调用一次，做模型加载和预热；`is_ready` 在热路径上被反复调用，做健康检查；`teardown` 在停机时调用一次，释放资源。再讲它们为什么是 async：要和 async web 框架共处一个事件循环。最后讲一个实际边界：`is_ready` 最好只读一次原子状态，不要在探针里做重活，否则探针自己会拖慢服务。

常见误区：把 `is_ready` 当成初始化钩子——反了，初始化是 `setup`。

**Q5：300 个并发请求同时打进来，`OpenAIService` 会怎么表现？**

先讲职责边界：OpenAIService 只做协议转换，并发控制不在它这里。再讲下面几层：`max_batch_size` 和 KV cache 预算决定同时能跑多少条；超出的进 [WaitingQueue](05_waitingqueue.md) 排队；从客户端看，首 token 延迟上升，而不是请求消失。最后讲风险：如果实现没做超时，慢客户端会长期占着协程和连接，拖垮同一个事件循环里的其他请求。

常见误区：答「OpenAIService 会限流」。这个 ABC 里没有任何限流方法；限流要么在实现里加，要么在外层网关加。

## 收尾

读到这里，你已经从 `LlmArgs` 一路走到了 HTTP 边界。下一次你看到一条 `data: {...}` 从自己的服务里吐出来，可以顺着这条链反向追：SSE 分帧 ← chat completion 响应 ← `SamplingParams` ← 调度器挑出的 batch ← 一次前向 ← KV cache page ← …… 每一层都在前面的章节里出现过。

这本书到这里就结束了。但真正的下一步不是合上书，而是打开 `tensorrt_llm/serve/` 目录，找到一个 `OpenAIService` 的具体子类，跑一次 `curl`，然后在它里面设一个断点——从 HTTP 请求进入，到你亲手算出的那个 token 离开，把这条链走一遍。走通一次，这十层就不再是十个名词，而是一条你能随时指着说的路。