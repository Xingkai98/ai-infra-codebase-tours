# Chapter 9: AsyncLLM

想象一个聊天网站：1000 个用户同时打开页面，每个人都在等模型一个字一个字地回复。如果服务器给每个用户分一个线程，每个线程阻塞着等 GPU 算完再返回，那 1000 个线程就会把内存和调度器压垮。可如果不阻塞，GPU 在后台算出来的 token，又怎么实时送到对应那一个浏览器窗口？

这就是在线推理和离线批处理的根本区别：**请求不是一个一个来、一个一个走的，而是同时来、陆续走**。前八章里，[VllmConfig](01_vllmconfig.md) 定好了开业计划，[LLMEngine](08_llmengine.md) 把一条 prompt 串成一条同步流水线。可流水线一次只服务一个客户，线下的印刷厂模式没法当餐厅用。

本章的主角 `AsyncLLM` 就是餐厅前台：它同时接下几十张订单，把订单塞进后厨（EngineCore），后厨每做好一道菜，前台就立刻端到对应那桌，而不是等整桌菜全齐了再一起上。

---

## 一、为什么不能直接用 LLMEngine

先看一眼第 8 章的 [LLMEngine](08_llmengine.md) 长什么样。它的核心方法是 `step()`：

```python
# vllm/v1/engine/llm_engine.py:391（待核）
def step(self) -> list[RequestOutput | PoolingRequestOutput]:
    outputs = self.engine_core.get_output()
    processed_outputs = self.output_processor.process_outputs(outputs.outputs)
    return processed_outputs.request_outputs
```

一个 `step()` 调用会阻塞，直到后厨返回这一轮的产出。离线批量推理没问题：你一次喂 100 条 prompt，`LLM.generate` 在循环里反复 `step()`，等所有请求都结束，一次性返回结果。这正是[第 10 章 LLM](10_llm.md) 要讲的故事。

但把这个模式平移到在线服务，就出问题了。假设 1000 个 HTTP 请求各自开一个线程去调 `step()`，同一时刻只能有一个线程真正持有引擎，剩下 999 个线程阻塞在锁上。线程内存白白浪费，上下文切换吵得要命，而且某个请求在等第 3 个 token 的时候，另一个请求可能 prompt 刚提交，两者的时间片根本没法公平分配。

`AsyncLLM` 的设计回答是：**别让每个请求去抢引擎，让引擎在后台跑一个循环，每个请求只在前台挂一个异步队列等自己的 token**。

---

## 二、餐厅前台的三个抽屉

打开 `vllm/v1/engine/async_llm.py` 的构造函数，能看到前台准备了三个抽屉（`vllm/v1/engine/async_llm.py:150`，行号待核）：

```python
self.renderer = renderer = renderer_from_config(self.vllm_config)
self.input_processor = InputProcessor(self.vllm_config, renderer)
self.output_processor = OutputProcessor(
    renderer.tokenizer,
    collect_stats=self.collect_stats,
    stream_interval=self.vllm_config.scheduler_config.stream_interval,
    ...
)
```

这三个组件各管一段：

- **`renderer` / `input_processor`**：把用户传来的 prompt（可能是字符串、token id、多模态输入）翻译成引擎认识的 `EngineCoreRequest`。相当于前台把客人手写的点菜单翻译成后厨能看懂的格式。
- **`output_processor`**：反方向，把引擎吐回来的 token id 拼成文字、按 `request_id` 找到对应的请求、决定“这一批 token 是立刻推给客户端，还是攒一攒再推”。这叫 detokenize 和流式分发。
- **`engine_core`**：真正跑后厨循环的进程/客户端，下一节单独说。

为什么要把 renderer 和 output_processor 放在 AsyncLLM 这一侧，而不是塞进 GPU 进程？因为分词、反分词、拼字符串是纯 CPU 活，放在 API server 进程里做，不占 GPU 那一侧的算力，也不占它的内存。这是典型的**控制面与数据面分离**：GPU 只管算，文本处理在前台做。

---

## 三、后台引擎循环：EngineCore 客户端

AsyncLLM 和 LLMEngine 最大的结构差异，就在 `engine_core` 这一行：

```python
# vllm/v1/engine/async_llm.py:174（待核）
self.engine_core = EngineCoreClient.make_async_mp_client(
    vllm_config=vllm_config,
    executor_class=executor_class,
    collect_stats=self.collect_stats,
    client_addresses=client_addresses,
    ...
)
```

注意方法名里的 `async_mp`：**异步多进程**。LLMEngine 那边用的是 `make_client(..., asyncio_mode=False)`，一个同步客户端；AsyncLLM 用异步版本，底层是一个独立的 EngineCore 子进程，通过 ZMQ 或共享内存和前台通信。

为什么非得开子进程？三个原因：

1. **崩溃隔离**。模型跑飞了、CUDA OOM 了，坏的只是后厨那个进程，前台还能返回一个 500，而不是整个 HTTP server 一起死。
2. **GIL 隔离**。EngineCore 里跑 Python 循环、调度器、采样后处理，API server 里跑 JSON 解析、分词、HTTP 收发——两边抢一个 GIL 会互相拖慢。
3. **多 API server 共享一个引擎**。`client_addresses`、`client_count`、`client_index` 这几个参数就是给这个场景准备的：多个 API server 进程连同一个 EngineCore，像多家分店共用一个中央厨房。`SharedAdmissionStats` 就是在这种共享模式下统计全局排队长度的（`vllm/v1/engine/async_llm.py:160`，行号待核）。

代价是每次请求/响应都要跨进程序列化。所以 vLLM 不会把每个 token 当成一条独立消息发，而是把一批 `EngineCoreOutputs` 打包传输，反序列化后再由 `output_processor` 拆开。

---

## 四、流式输出的最后一公里

现在到了本章最关键的问题：后厨做好一道菜，怎么端到指定那桌？

答案藏在 `__init__` 的末尾：

```python
# vllm/v1/engine/async_llm.py:206（待核）
self.output_handler: asyncio.Task | None = None
try:
    asyncio.get_running_loop()
    self._run_output_handler()
except RuntimeError:
    pass
```

`_run_output_handler` 是一个**常驻的 asyncio 后台任务**。它做一件很朴素的事：循环从 `engine_core` 拿 `EngineCoreOutputs`，交给 `output_processor.process_outputs`，后者把每个 request 的新 token 塞进那个 request 专属的 `RequestOutputCollector`。如果当前没有请求，它就 `await` 在引擎的输出队列上，不占 CPU。

每个 `generate()` 调用在注册请求时，会拿到自己的 collector。之后的伪代码大致是：

```python
# 示意，非源码
yield await collector.get()        # 等到下一个 token 或一批 token
if output.finished:
    break
```

所以整个链路是：后厨每轮算完 → output_handler 醒来 → 分发到每桌的小铃铛 → 等在铃铛上的 `generate()` 被唤醒 → 把 `RequestOutput` yield 给上层 HTTP handler。因为是 asyncio，一个前台进程可以同时挂几千个“等铃铛”的协程，每个协程只占几 KB 栈，而不是一个线程。

```mermaid
sequenceDiagram
    participant C as Client
    participant A as AsyncLLM
    participant E as EngineCore
    participant O as OutputProcessor
    participant Q as Collector

    C->>A: Send HTTP streaming request
    A->>E: Add request to engine queue
    E->>O: Return generated token batch
    O->>Q: Push output to request queue
    Q-->>A: Wake up waiting generator
    A-->>C: Stream token to client
```

图中 `EngineCore` 是那个后台循环，`OutputProcessor` 是分拣台，`Collector` 是每桌的小铃铛。注意 AsyncLLM 从来不主动“轮询”后厨，它只是 await 在铃铛上，由 output_handler 负责叫醒。

---

## 五、背压：前台排不下的时候怎么办

餐厅有个物理上限：等位区就那么大。硬往里塞，客人体验反而更差——所有人一起等，谁都等很久。

`AsyncLLM` 的应对是 `check_admission()`（`vllm/v1/engine/async_llm.py:392`，行号待核），它在请求真正进入引擎之前做两道检查：

```python
max_num_reqs = self.scheduler_config.max_num_queued_reqs
if max_num_reqs is not None:
    current_requests = (
        self.admission_stats.get_num_requests()
        if self.admission_stats is not None
        else self.get_num_unfinished_requests()
    )
    if current_requests + n > max_num_reqs:
        raise QueueOverflowError()
```

第一道是**请求数上限** `max_num_queued_reqs`：等待中 + 运行中的请求总数不能超过这个值。一个 `n>1` 的并行采样请求会占 `n` 个名额。

第二道是**排队 token 上限** `max_num_queued_tokens`：所有还在 prefill 阶段的请求，prompt token 总数不能超过这个值。这一道保护的是 TTFT（首 token 延迟）——如果 50 个长 prompt 同时在做 prefill，第 51 个请求的首 token 可能要等十几秒。

有意思的是这两个异常都被设计成返回 **HTTP 503 Service Unavailable**。源码注释写得很直白：

> Both limits return HTTP 503 so that load balancers and client SDKs retry on a different instance.

也就是说，拒绝不是终点，而是**负载均衡的路由信号**：这台机器满了，去别的机器试试。这比让请求在本地无限排队、最后超时失败要友好得多。

---

## 六、关闭：别把后厨落在半路

在线服务要能优雅重启。`shutdown()` 的顺序值得一看（`vllm/v1/engine/async_llm.py:330`，行号待核）：

```python
def shutdown(self, timeout: float | None = None) -> None:
    shutdown_prometheus()
    if renderer := getattr(self, "renderer", None):
        renderer.shutdown()
    if engine_core := getattr(self, "engine_core", None):
        engine_core.shutdown(timeout=timeout)
    handler = getattr(self, "output_handler", None)
    if handler is not None:
        cancel_task_threadsafe(handler)
```

先停指标上报（Prometheus），再停 renderer（涉及多模态预热线程），再停 EngineCore（等它把在途请求处理完或超时强制退出），最后取消前台的 output_handler。顺序反了会怎样？如果先取消 `output_handler`，EngineCore 还在往输出队列里写东西，但没有消费者，队列会堆积；如果先关 EngineCore，renderer 可能还在等一个永远不会回来的回调。**关闭顺序本质上是在拆一条有依赖关系的流水线，必须从下游往上游拆**。

`__del__` 里也调了 `shutdown()`，算是一道保险，但不要依赖它——Python 的析构时机不确定，显式关闭永远是更好的习惯。

---

## 设计取舍

**1. 单事件循环 vs 每请求一线程**

AsyncLLM 选择让所有请求共享一个 asyncio 事件循环。好处是几千个并发请求只占一个线程的调度开销，内存也省。代价是：任何一段同步阻塞代码（比如一次很慢的分词、一个忘记 `await` 的 CPU 密集操作）都会卡住**所有**请求。这就是为什么 renderer 和 detokenizer 必须足够快，也是为什么 vLLM 要把重活挪到 EngineCore 子进程。如果某个自定义 Renderer 写了个 O(n²) 的字符串处理，受影响的不只是一个请求，而是整台机器上的所有客户端。

**2. 进程隔离 vs 同进程调用**

EngineCore 放在子进程，换来崩溃隔离和 GIL 隔离，代价是 IPC。每个 token 批次都要序列化、过 socket、反序列化。对短请求来说，这个开销占比不小。替代方案是同进程直接调 `EngineCore` 对象（LLMEngine 的非 multiprocessing 模式就是这么干的），省掉 IPC，但失去隔离。vLLM 用 `VLLM_ENABLE_V1_MULTIPROCESSING` 这个环境变量在两者之间切换，让离线场景可以选轻量模式。

**3. 主动拒绝 vs 无限排队**

`check_admission` 选择在入口处返回 503，而不是让请求在内部队列里慢慢等。这个取舍是**牺牲单机吞吐，换集群整体延迟**。如果所有机器都满了，客户端会收到 503，需要自己退避重试。对没有重试逻辑的客户端来说，这看起来像“服务不稳定”；但对有负载均衡的集群来说，这比“所有请求都超时”要好，因为 503 至少是快速失败，不会占着连接不放。

**4. 流式分发用每请求队列 vs 全局广播**

每个请求一个 `RequestOutputCollector`，output_handler 按 `request_id` 精确投递。这比“全局广播 + 每个请求自己过滤”要高效，但要求 output_processor 维护一张 request_id 到 collector 的映射表。请求取消时，这张表必须及时清理，否则会泄漏 collector 和它缓存的所有 token。`abort` 路径的正确性直接影响长时间运行的服务会不会内存慢涨。

---

## 面试视角

**Q1：AsyncLLM 和 LLMEngine 的本质区别是什么？**

答：LLMEngine 是同步的，调用方主动调 `step()` 拉取输出，适合离线批处理；AsyncLLM 是异步的，内部有一个后台 output_handler 持续把引擎输出推给每个请求的队列，调用方 `await` 自己的队列即可，适合在线流式服务。机制上，AsyncLLM 把 EngineCore 放到独立进程，前台用 asyncio 协程承载成千上万个并发请求；LLMEngine 默认可以同进程。取舍是 AsyncLLM 多了 IPC 和事件循环调度的开销，换来了并发能力和崩溃隔离。

常见坑：以为 AsyncLLM 只是“给 LLMEngine 套了个 async 壳”。实际上两者的请求生命周期管理、输出分发模型、关闭顺序都不同。

**Q2：一个 token 从 GPU 算出来到浏览器收到，中间经过哪些环节？**

答：EngineCore 每轮前向产生 `EngineCoreOutputs` → 通过 IPC 送到前台 → output_handler 调用 `output_processor.process_outputs` 做 detokenize 和按 request 分组 → 每个 request 的新 token 被 push 进对应的 `RequestOutputCollector` → 挂在 collector 上的 `generate()` 协程被唤醒 → yield 出 `RequestOutput` → 上层 HTTP handler 序列化成 SSE 或 chunked response 发给客户端。关键点是每一段都是异步的，没有轮询，也没有每请求一线程。

常见坑：把 detokenize 说成在 GPU 进程里做。实际上它在 API server 进程的 `OutputProcessor` 里做，这是有意的 CPU/GPU 分离。

**Q3：为什么 AsyncLLM 要用后台任务 `_run_output_handler`，而不是让每个 `generate()` 自己去 EngineCore 拉数据？**

答：如果每个 `generate()` 都去 EngineCore 拉，就变成 N 个消费者抢一个输出队列，需要额外加锁和路由逻辑，而且每个请求都可能拿到不属于自己的输出。用一个后台任务统一消费，再按 request_id 分发，路由逻辑只写一遍，EngineCore 也只需要面对一个消费者。这本质上是把“多路复用”收拢到一个点，和前台的“分拣台”角色一致。

常见坑：认为后台任务会阻塞事件循环。它 await 在引擎输出队列上，没有输出时让出控制权，不会空转。

**Q4：`check_admission` 为什么要返回 503 而不是 429？**

答：503 表示“服务暂时不可用”，语义上更接近“这台机器过载了，换一台”；429 是“你请求太频繁”，暗示是客户端的问题。vLLM 的场景是水平扩展的推理集群，503 能让负载均衡器和 SDK 的重试逻辑把请求导到别的实例，而 429 通常触发的是客户端降速。源码注释明确说了这个设计意图：让 load balancer 和 client SDK 去别的 instance 重试。

常见坑：只答“503 是标准错误码”，不解释负载均衡语义。

**Q5：如果客户端中途断开连接，AsyncLLM 怎么清理？**

答：上层 HTTP handler 检测到断连后会调用 `abort(request_id)`，AsyncLLM 把 abort 转给 EngineCore，让调度器把该请求从队列里摘掉、释放 KV cache；同时 output_processor 会清理该 request 对应的 collector 和中间状态。如果不清理，collector 会一直留在映射表里，缓存已经生成但没人消费的 token，长时间运行就是内存泄漏。设计上要求 abort 路径和正常完成路径一样可靠，这也是为什么 `EngineClient` 协议把 `abort` 作为一等公民。

常见坑：只提“取消 asyncio task”，忘了 EngineCore 侧的调度器状态和 KV cache 也要释放。

---

到这里，在线服务这一侧的故事基本完整了：前台接单（AsyncLLM）、后厨做菜（EngineCore）、传菜分拣（OutputProcessor）。但还有一类用户，他们根本不需要 HTTP，只想在 Python 脚本里写 `llm.generate(prompts)`，一次跑完一万条离线数据。对他们来说，事件循环和流式队列都是不必要的复杂度。下一章 [LLM](10_llm.md) 会展示 vLLM 如何把同一套引擎包装成一个“批处理印刷厂”，让离线推理的代码短到只有几行。