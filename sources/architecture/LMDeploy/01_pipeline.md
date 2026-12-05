# Chapter 1: Pipeline

假设你在 Notebook 里写下这一行：

```python
from lmdeploy import pipeline

pipe = pipeline('Qwen/Qwen2.5-7B-Instruct')
resp = pipe('你好')
print(resp.text)
```

你看到的是一个函数调用，但在这行代码背后，至少发生了三件事：`pipeline(...)` 创建了一个有状态的前台对象；`pipe('你好')` 把一句自然语言、默认生成参数和一次隐式会话打包成引擎请求；最后，引擎吐出的 token 流被重新组装成 `Response` 端回给你。

如果把推理系统比作餐厅，`Pipeline` 就是前台：它接单、确认客人是不是回头客、把点单写成后厨能看的单子、在出餐口把菜端给客人。真正决定“怎么炒菜”的，是后厨 [AsyncEngine](02_asyncengine.md)，再往下才是 [Engine](03_engine.md)、[TurboMind](04_turbomind.md)、[Scheduler](05_scheduler.md) 和 [CacheEngine](06_cacheengine.md)。本章只盯前台：它到底替你做了什么，又刻意不做什么。

## 1. 从工厂函数到前台对象

你平时调用的 `lmdeploy.pipeline` 并不是 `Pipeline` 类本身，而是一个薄薄的工厂函数。它把参数原样转交给 `Pipeline` 构造函数，最后 `return Pipeline(...)`（`lmdeploy/api.py:75`）。真正的对象在 `lmdeploy/pipeline.py:33` 定义。

构造函数里最关键的几步是：

```python
backend, backend_config = autoget_backend_config(model_path, backend_config,
                                                 trust_remote_code=trust_remote_code)
_, pipeline_class = get_task(backend, model_path,
                             trust_remote_code=trust_remote_code,
                             backend_config=backend_config)
self.async_engine = pipeline_class(model_path, backend=backend,
                                   backend_config=backend_config, ...)
```

这段代码做了两件事。第一，根据模型路径和你的 `backend_config` 自动判断该用 `turbomind` 还是 `pytorch` 后端；第二，根据任务类型拿到对应的引擎类，并创建 `self.async_engine`（`lmdeploy/pipeline.py:81`）。也就是说，`Pipeline` 不自己加载权重、不自己管理 KV cache，它只是把后厨搭起来，然后站在前台。

紧接着，它创建了一个后台事件循环线程：

```python
self.internal_thread = _EventLoopThread(daemon=True)
self.session_mgr = self.async_engine.session_mgr
self.backend_config = self.async_engine.backend_config
self.async_engine.start_loop(self.internal_thread.loop, use_async_api=False)
```

`async_engine` 是异步的，而你在脚本里调用 `pipe(...)` 是同步的。`Pipeline` 用 `_EventLoopThread` 在自己的内部线程里跑事件循环，再把异步引擎挂到这个循环上（`lmdeploy/pipeline.py:90` 到 `lmdeploy/pipeline.py:94`）。这就像前台专门留了一部电话，后厨有事就打这部电话，客人不需要知道电话线路怎么走。

## 2. 一次调用的完整路径

先看一张时序图。参与者只有五个：你、前台、会话管理器、后厨和最终回复。

```mermaid
sequenceDiagram
    participant U as User
    participant P as Pipeline
    participant S as SessionMgr
    participant E as AsyncEngine
    participant R as Response

    U->>P: call front desk with prompt and config
    P->>P: format prompt into messages
    P->>S: get or reuse chat session
    P->>E: send preprocess request
    E-->>P: return tokenized request
    P->>E: request streaming generation
    E-->>P: stream engine outputs
    P->>R: convert outputs to final reply
    P-->>U: return result or stream
```

这张图对应 `Pipeline` 的四个动作：

1. **归一化输入**：把字符串、tuple、dict、list 统一成 OpenAI message 格式。
2. **准备会话**：如果本次调用需要 session，就从 `session_mgr` 里取一个，或者复用调用方传进来的 session。
3. **组装请求**：把 `session_id`、`messages`、`gen_config` 以及其他参数打包成 dict，逐个交给 `_infer`。
4. **桥接异步引擎**：在内部事件循环里调用 `AsyncEngine.preprocess` 和 `AsyncEngine.generate`，把异步输出放进队列，再同步地交回调用方。

这里最容易误会的是第 1 步。`Pipeline` 会把 prompt 统一成 message 列表，但它不负责 tokenization。真正的 chat template 渲染、多模态预处理、tokenizer 调用都在 `AsyncEngine.preprocess` 里完成，也就是下一章 [AsyncEngine](02_asyncengine.md) 的主场。

## 3. Prompt 不是一种东西

`Pipeline` 的 `prompts` 参数类型很长：

```python
prompts: list[str] | str | list[dict] | list[list[dict]] | tuple | list[tuple]
```

这不是为了吓人，而是因为用户真的会这样传：

```python
pipe('你好')
pipe(['你好', '讲个笑话'])
pipe([{'role': 'user', 'content': '你好'}])
pipe([('描述这张图', [image])])
```

`infer` 一开始就调用 `MultimodalProcessor.format_prompts(prompts)`（`lmdeploy/pipeline.py:118`），把这些形态归一化成统一的 message 列表。`stream_infer` 也在入口处做同样的事（`lmdeploy/pipeline.py:166`）。所以后面 `_request_generator` 拿到的 `messages` 已经是“对话消息列表”，而不是原始字符串。

聊天接口更特殊。`chat` 不只是把当前 prompt 转成 message，它还要把历史对话拼进去。`_history_to_messages` 会遍历 `session.history`，把每一轮的用户消息和助手回复依次追加，最后再追加本轮 prompt（`lmdeploy/pipeline.py:182`）。这就是为什么 `chat` 能记住上一轮说了什么：历史在 `Pipeline` 层被展开成 message 列表，再交给引擎。

## 4. GenerationConfig 与请求组装

`GenerationConfig` 是前台的“点单备注”：要不要采样、温度多少、最多生成多少 token、要不要返回 logprobs。`Pipeline` 允许你传一个配置给所有 prompt，也允许你传一个列表，每个 prompt 一份配置。

`_request_generator` 负责这件事（`lmdeploy/pipeline.py:338`）。如果 `gen_config` 是 `None`，它会为每个 prompt 创建默认的 `GenerationConfig()`；如果传入的是单个对象，就复制给每个 prompt；如果传入列表，就要求长度和 prompt 数量一致。长度不一致会直接抛 `ValueError`，不会悄悄截断。

组装出来的请求长这样：

```python
yield dict(session_id=session, messages=prompt,
           gen_config=gen_cfg, **kwargs)
```

这一行在 `lmdeploy/pipeline.py:372`。它很关键，因为它定义了 `Pipeline` 和 `AsyncEngine` 之间的契约：引擎不需要理解你传进来的是字符串、tuple 还是图片，它只看到 `session_id`、`messages`、`gen_config` 和额外参数。注释里还特意说明，`session_id` 这个名字是为了向后兼容，`AsyncEngine.preprocess` 接受的就是它。

这里还有一个容易忽略的点：`stream_response` 不是在这里消费的，而是被放进 `_infer` 的请求 dict，最后在 `_infer` 里被 pop 出来，再传给 `AsyncEngine.generate`。所以“流不流式”是前台和引擎之间的协议，而不是 prompt 格式的一部分。

## 5. Session：连续对话的账本

`chat` 是 `Pipeline` 最像“前台”的方法。它的核心逻辑是：

```python
if session is None:
    session = self.session_mgr.get()
session.update(prompt=prompt, response=None)
messages = self._history_to_messages(session.history, prompt)
generator = self.stream_infer(prompts=messages, sessions=session, ...)
```

这段在 `lmdeploy/pipeline.py:220` 附近。没有 session 就新建一个；有 session 就更新本轮 prompt；然后把历史展开成 messages，再走 `stream_infer`。

生成结束后，如果一切正常，`_gen()` 会把最终回复写回 session：

```python
session.response = resp
session.history.append((session.prompt, resp.text))
```

这行在 `lmdeploy/pipeline.py:244`。从这一刻起，下一轮 `chat` 就能在 `session.history` 里看到这一轮对话。你可以把 `Session` 想成前台的预订本：它记的不是 KV cache，而是“这位客人之前点了什么、后厨回了什么”。真正的 KV cache 和序列生命周期在引擎侧，由 [Scheduler](05_scheduler.md) 和 [CacheEngine](06_cacheengine.md) 管理。

`chat` 还有一个细节：如果 `stream_response=False`，它不会直接把生成器返回给你，而是用 `closing(_gen())` 把生成器跑完，然后返回更新后的 session。如果生成过程中抛异常，它会调用 `session.async_abort()` 中止会话，再把异常抛出去。这保证了“失败的一轮”不会悄悄污染历史。

## 6. 同步外壳怎样包住异步后厨

`Pipeline` 最像“胶水”的地方是 `_infer`（`lmdeploy/pipeline.py:379`）。它内部定义了一个 `_sync_resp`，核心只有四行：

```python
request = await self.async_engine.preprocess(**req)
input_token_len = request.input_token_len
async for out in self.async_engine.generate(request, stream_response=stream_response):
    que.put(out.to_response(idx))
```

这是 `lmdeploy/pipeline.py:386` 到 `lmdeploy/pipeline.py:389`。`preprocess` 把 message 列表变成引擎请求；`generate` 异步地吐出 `GenOut`；`to_response(idx)` 把它转成带批次下标的 `Response`；最后 `que.put` 把结果放进同步队列。

`infer` 这一侧则把队列里的输出聚合成最终回复：

```python
for g in self._infer(requests, multiplex=False, pbar=pbar):
    res = None
    for out in g:
        res = res.extend(out) if res else out
    outputs.append(res)
```

这段在 `lmdeploy/pipeline.py:128` 附近。`infer` 会等所有输出到齐，再把它们合并成一个 `Response`。如果输入是单个 prompt，它返回单个 `Response`；如果输入是 batch，它返回 `Response` 列表。

`stream_infer` 则相反：它把 `_infer(requests, multiplex=True)` 直接返回给你，所以你拿到的是生成器，可以边生成边消费。`chat(stream_response=True)` 也是走这条路，只不过它在生成器外面又包了一层 `_gen()`，用来在结束时更新 session。

## 7. 三种入口，三种使用姿势

| 入口 | 你给它什么 | 它给你什么 | 适合场景 |
| --- | --- | --- | --- |
| `infer` / `__call__` | 单个 prompt 或 batch | 一个 `Response` 或 `Response` 列表 | 脚本、离线批量推理 |
| `stream_infer` | prompt、session、`GenerationConfig` | `Response` 生成器 | 需要边生成边展示 |
| `chat` | 当前 prompt、可选 session | 更新后的 session 或流式生成器 | 多轮对话 |

`__call__` 只是 `infer` 的语法糖（`lmdeploy/pipeline.py:309`）。所以 `pipe('你好')` 等价于 `pipe.infer('你好')`。如果你不需要多轮会话，也不需要流式输出，直接用 `infer` 最省心。

## 8. 错误、关闭和资源

`Pipeline` 不会让所有异常都直接炸到调用方。`_infer` 里会捕获 `RequestError`，也会捕获通用异常，然后把错误包装成 `Response` 放回队列（`lmdeploy/pipeline.py:390`）。这意味着在一个 batch 里，某个请求失败不一定导致整个 batch 抛异常；你会在对应的 `Response` 里看到 `finish_reason='error'`、`error_code` 和 `error_message`。

这很方便，但也有代价：如果你只检查 `resp.text`，不检查 `finish_reason`，可能会把错误当成空回复。写生产代码时，至少要看一眼错误字段。

最后，`Pipeline` 是有资源的对象：它持有后台线程和 `AsyncEngine`。`close()` 会先关闭内部线程，再关闭引擎（`lmdeploy/pipeline.py:178`）。所以更稳妥的写法是：

```python
with pipeline('Qwen/Qwen2.5-7B-Instruct') as pipe:
    resp = pipe('你好')
```

`__enter__` 和 `__exit__` 已经在类里实现好了，退出时会自动调用 `close()`。

## 设计取舍

`Pipeline` 选择做“薄前台”，而不是把 tokenization、调度、KV cache 全塞进自己这里。这样做的好处是边界清楚：API server 可以直接使用 [AsyncEngine](02_asyncengine.md)，脚本用户则使用 `Pipeline`，两边共享同一套预处理和生成逻辑。代价是入口不止一个，`Pipeline` 和 API server 在默认参数、错误包装、session 管理上可能出现细微差异；读代码时必须分清“前台行为”和“引擎行为”。

第二个取舍是同步桥接。`Pipeline` 用后台事件循环线程和队列，把异步引擎包装成同步 API。对 Notebook 和脚本来说，这非常顺手；但它也意味着每次 `Pipeline` 调用都多了一层线程和队列的协调。高并发服务不应该靠创建大量同步 `Pipeline` 来堆吞吐，而应该让 API server 直接在事件循环里驱动 `AsyncEngine`。这就是为什么生产部署通常走 `lmdeploy serve`，而不是在 Web 框架里反复 `pipe(...)`。

第三个取舍是 session 的归属。`Pipeline` 持有 `session_mgr`，但真正的序列生命周期在引擎侧。`Pipeline` 的 session 更像“对话历史账本”，引擎的 session 更像“运行时资源句柄”。两者用同一个 `session_id` 串起来，注释里也承认这是向后兼容的命名（`lmdeploy/pipeline.py:370`）。好处是接口简单，坏处是读代码时容易把“聊天历史”和“KV cache 生命周期”混为一谈。

第四个取舍是错误处理。把异常包装成 `Response` 能让 batch 更健壮，但也可能掩盖程序错误。`_infer` 对通用异常记日志后返回内部错误，调用方如果只读文本，就会错过真正的失败原因。这是一个典型的“可用性优先于调试便利”的选择。

## 面试视角

**Q1：`Pipeline` 和 `AsyncEngine` 的边界是什么？为什么 `Pipeline` 不直接调度 token？**

回答骨架：`Pipeline` 是用户接口层，负责 prompt 归一化、session 管理、请求组装、同步/异步桥接和 `Response` 聚合；`AsyncEngine` 负责预处理、chat template、tokenizer、生成循环和引擎生命周期。把调度放在 `Pipeline` 会让 API server 无法复用同一套逻辑，也会让前台越来越胖。边界清晰的代价是两层之间要维护请求契约，比如 `session_id`、`messages`、`gen_config` 这些字段。常见错误是回答“`Pipeline` 负责 batch 调度和 KV cache 管理”，那其实是 [Scheduler](05_scheduler.md) 和 [CacheEngine](06_cacheengine.md) 的职责。

**Q2：为什么 `Pipeline` 要自己开一个后台事件循环线程？**

回答骨架：`AsyncEngine` 的接口是异步的，而多数脚本用户希望同步调用。`Pipeline` 用 `_EventLoopThread` 启动内部循环，把 `AsyncEngine` 挂上去，再通过队列把异步输出桥接回同步迭代器。好处是用户不需要写 `async/await`，坏处是多了一个线程和队列，极端高并发下不如直接在服务端事件循环里跑。常见错误是说“Python 的 GIL 会让同步调用自动变成异步”，这跟事实无关。

**Q3：`chat` 里的 session 和引擎里的 session 是一回事吗？**

回答骨架：不完全是。`Pipeline` 的 session 主要保存对话历史、当前 prompt 和最终 response，用来构造下一轮的 message 列表；引擎侧的 session 关联序列生命周期、调度状态和资源。`Pipeline` 把 session 对象作为 `session_id` 传给 `AsyncEngine.preprocess`，让引擎找到对应的运行时状态。这样设计让聊天接口简单，但命名容易误导。常见错误是直接说“session 就是 KV cache 的 id”，这只说对了一部分，而且忽略了历史账本这一层。

**Q4：一个 batch 里某个请求失败，`Pipeline` 会怎么处理？**

回答骨架：`_infer` 会捕获 `RequestError` 和通用异常，把错误包装成带 `finish_reason='error'` 的 `Response` 放回队列。这样其他请求还能继续完成，调用方拿到的是逐项结果，而不是整个 batch 抛出异常。代价是错误可能被当成空回复，所以生产代码要检查 `error_code` 和 `finish_reason`。常见错误是回答“一个失败整个 batch 回滚”，这不符合 `_infer` 的实际行为。

**Q5：生产环境应该直接用 `Pipeline` 吗？**

回答骨架：`Pipeline` 适合脚本、Notebook、离线批量和需要同步接口的场景；它的后台线程和队列桥接是为了开发体验。高并发服务通常让 API server 直接驱动 `AsyncEngine`，避免同步外壳带来的额外协调。`Pipeline` 不是性能最高的入口，但它是理解整个系统请求契约的最好入口。常见错误是把“最容易调用”当成“最适合高并发”。

现在你已经知道前台如何接单、写单、端菜。下一章 [AsyncEngine](02_asyncengine.md) 会走进后厨：看它如何把 message 列表变成 token、如何管理生成循环，以及它和真正干活的 [Engine](03_engine.md) 之间如何分工。