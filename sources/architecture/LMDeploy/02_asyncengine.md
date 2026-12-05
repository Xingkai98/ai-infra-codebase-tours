# Chapter 2: AsyncEngine

假设你昨天在 Notebook 里用 `pipe('你好')` 跑通了 Qwen，今天想把它包成 HTTP 服务给同事用。你打开 `lmdeploy serve api_server`，发现 —— 它也能跑，用的还是同一个模型、同一份 tokenizer、同一套 chat template。

可这两条路径对并发的期待完全不同：Notebook 里你一次只发一条，HTTP 服务里可能同时涌进 200 个请求。如果「加载模型 + 分词 + 套模板 + 记账」这套逻辑要在两个地方各写一遍，它们迟早会漂移。

`AsyncEngine` 就是为这件事存在的：把**模型、tokenizer、chat template、会话管理**焊成一个对象，上层的 [Pipeline](01_pipeline.md) 和 api_server 都只是它的外壳。用餐厅打比方，第 1 章的 `Pipeline` 是前台服务员，`AsyncEngine` 是**中央调度室**：前台把订单交进来，它负责翻译成后厨看得懂的工单、分配桌号、再把出菜结果送回去。真正掌勺的是 [Engine](03_engine.md)，再往下才是 [TurboMind](04_turbomind.md)、[Scheduler](05_scheduler.md) 和 [CacheEngine](06_cacheengine.md)。

## 1. 一次请求，三步走

忘掉构造函数，先看一次请求在 `AsyncEngine` 里的动线。它只有三个动作：

1. **`preprocess`**：把「一句自然语言 + 一组生成参数 + 一个会话」翻译成引擎能吃的输入张量和 token 长度。
2. **`generate`**：把翻译好的工单交给后端引擎，流式地吐回内部结构 `GenOut`。
3. **`to_response`**：把 `GenOut` 转成用户可见的 `Response`。

第 1 章里你已经见过 [Pipeline](01_pipeline.md) 的 `_infer`，它内部其实就是上面三步的同步包装。核心只有四行：

```python
request = await self.async_engine.preprocess(**req)
input_token_len = request.input_token_len
async for out in self.async_engine.generate(request, stream_response=stream_response):
    que.put(out.to_response(idx))
```

（`lmdeploy/pipeline.py` 的 `_infer` → `_sync_resp`，行号待核）

注意 `input_token_len` 这一行：它在真正生成之前就被单独抓出来，是为了即使生成阶段抛异常，也能回报「这条请求吃掉了多少输入 token」。这类细节解释了为什么 `preprocess` 和 `generate` 是两个方法，而不是一个巨大的 async generator——我们稍后在「设计取舍」里展开。

## 2. 工单长什么样

`preprocess` 的返回值不是随便一个 dict，而是一个专门的 dataclass：

```python
@dataclasses.dataclass(slots=True)
class PreprocessedRequest:
    session: Session
    inputs: dict[str, Any]
    input_token_len: int
    gen_config: GenerationConfig
    adapter_name: str | None
    consumed: bool = False
    trace: RequestTrace | None = None
```

（`lmdeploy/serve/core/async_engine.py:87-97`）

逐行读：

- `session`：这次请求挂在哪个会话上。会话里存着历史消息，也存着「桌号」。
- `inputs`：已经 tokenize 过、套好 chat template 的张量（或者多模态场景下的张量字典）。
- `input_token_len`：输入长度，用于统计、限流、错误上报，也是判断「超没超 `session_len`」的依据。
- `gen_config`：temperature、top_k、max_new_tokens 这些。
- `consumed`：**一次性**。一张工单只能交给后厨一次，重复提交会在 `generate` 里被拦下来。这个字段看着不起眼，但它是异步引擎的护栏：如果你 await 了一次 `generate` 又 await 第二次，第二次会失败而不是偷偷再生成一遍。

`slots=True` 也不是装饰：这类对象每个请求造一个，`slots` 省掉 `__dict__`，在高 QPS 下省的是实实在在的内存。

## 3. 构造一个 AsyncEngine：它到底持有什么

现在回头看构造函数。可以把它当成「调度室开张前要摆好的六样东西」。

**第一样：话术手册。** chat template 决定了 `messages` 列表怎么拼成一段字符串。

```python
self.chat_template = get_chat_template(model_path, chat_template_config, trust_remote_code=...)
self.tokenizer = Tokenizer(model_path, trust_remote_code=trust_remote_code)
self.prompt_processor = MultimodalProcessor(self.tokenizer, self.chat_template, ...)
```

（`lmdeploy/serve/core/async_engine.py:171-175`）

三者是一串：template 负责「怎么拼」，tokenizer 负责「拼完怎么切」，`prompt_processor` 负责把用户塞进来的图片、音频、URL 都挂到正确的位置上。把多模态处理放在 `AsyncEngine` 而不是 `Engine`，是个关键决定——`Engine` 只关心张量，它不该知道什么是 JPEG。

**第二样：模型档案。** `self.arch, self.hf_cfg = get_model_arch(...)`（`async_engine.py:177`）读出模型结构名和 HF config，随后 `session_len` 从 config 里推算并**回填**进 `backend_config`（`:178-180`）。这一步很重要：后面 `Engine` 拿到的配置里，`session_len` 一定已经不是 `None` 了。

**第三样：后厨。** 见下一节。

**第四样：桌号池。**

```python
self.session_mgr = SessionManager()
self.session_mgr.build_request_handle_pool(self.engine, self.backend_config.max_batch_size)
```

（`async_engine.py:213-214`）

`SessionManager` 不是简单的 `dict[session_id, Session]`。`build_request_handle_pool` 提前按 `max_batch_size` 备好一批请求句柄——可以理解成餐厅里预先摆好的桌牌，来了客人直接发，不用临时刻一块。这样在高并发下就少了一次分配。

**第五样：叫停广播的版本号。**

```python
self.epoch = 0
```

（`async_engine.py:218`）

一个整数，看着平淡，作用却很妙：`stop_all_session` 会把它 +1（`:386-391`），所有在旧 epoch 下创建的会话，之后再提交请求就会被判定为「过期的」，直接返回 `finish_reason='abort'` 的空结果。这就是「广播叫停」——不需要遍历成千上万个 task 去逐个 cancel。

**第六样：统计日志器。** `_build_stat_loggers`（`:263`）只有在 `backend_config.enable_metrics` 为真时才挂 `LoggingStatLogger` 和 `PrometheusStatLogger`。默认关，避免每步推理都多两次对象方法调用。

## 4. 后厨只有一个入口，但有两个厨房

`AsyncEngine` 对外是统一接口，对内是一个二选一的分发：

```python
if backend == 'turbomind':
    self.engine = self._build_turbomind(...)
elif backend == 'pytorch':
    self.engine = self._build_pytorch(..., speculative_config=speculative_config, ...)
else:
    raise ValueError(f'unsupported backend {backend}')
```

（`lmdeploy/serve/core/async_engine.py:184-196`）

两条分支分别返回什么？

- `_build_turbomind` → `turbomind.TurboMind.from_pretrained(...)`（`:245-247`），走的是 C++/CUDA 编译出来的原生引擎，见 [TurboMind](04_turbomind.md)。
- `_build_pytorch` → `lmdeploy.pytorch.engine.Engine.from_pretrained(...)`（`:257-261`），纯 Python + PyTorch 实现，见 [Engine](03_engine.md)。

关键点：**上层的 `preprocess` 和 `generate` 不认识这两个类**。它们只依赖 `self.engine` 暴露的接口契约。这正是「中央调度室」的价值——前厅的下单流程不因为换了厨房而改变。你甚至可以注意到 `_build_turbomind` 里有一句 `speculative_config is not None` 的告警（`:181-182`）：投机解码在 TurboMind 上不支持，所以这种情况下 `self.num_spec_token` 会被置 0（`:210`）。

## 5. preprocess 和 generate 各干了什么

```mermaid
sequenceDiagram
    participant C as Client
    participant F as Frontend
    participant A as AsyncEngine
    participant S as SessionManager
    participant E as BackendEngine
    C->>F: 提交自然语言请求
    F->>A: 请求预处理
    A->>S: 获取或新建会话
    S-->>A: 回传会话对象
    A->>A: 套用聊天模板并分词
    A-->>F: 返回标准工单
    F->>A: 请求生成
    A->>E: 提交异步推理任务
    E-->>A: 流式回传词元
    A-->>F: 逐个产出内部结果
    F-->>C: 组装成响应或数据流
```

图上把「前台」画成一个参与者，是有意的：`Pipeline` 和 api_server 在 `AsyncEngine` 眼里长得一模一样。

**`preprocess` 的产出是 `PreprocessedRequest`。** 它做四件事：从 `SessionManager` 拿会话（新建或复用）、套 chat template、tokenize、合并 `GenerationConfig`。合并这一步有个细节：`AsyncEngine` 在构造时读了模型的 `hf_gen_cfg`（`:176`），也就是模型权重目录里的 `generation_config.json`。用户不传参数时，用模型自带的默认值兜底，而不是硬编码一个 `temperature=0.7`。（具体的合并优先级在 `preprocess` 内部，待核。）

**`generate` 的产出是 `GenOut` 流。** `GenOut` 比 `Response` 多了很多内部字段：

```python
@dataclasses.dataclass
class GenOut:
    response: str
    input_token_len: int
    generate_token_len: int
    finish_reason: Literal['stop', 'length', 'error', 'abort'] | None = None
    token_ids: list[int] | None = None
    logprobs: list[dict[int, float]] | None = None
    ...
```

（`async_engine.py:53-69`，此处省略了 `logits`、`cache_block_ids` 等字段）

为什么要多一层？因为 `Response` 是**面向用户**的稳定契约（文本、token 数、结束原因），而 `GenOut` 是**面向系统**的：`cache_block_ids` 给 PD 分离（prefill/decode 分机部署）用，`routed_experts` 给强化学习的路由回放用，`cached_tokens` 给前缀缓存命中统计用。这些字段全部塞进 `Response` 会污染公共 API；全部丢掉又会让上层拿不到诊断信息。中间加一层 `GenOut.to_response(index)`（`:71`）做投影，是最省事的解法。

`index` 参数也值得一说：批量推理时，多个请求的输出会混在一个队列里，`index` 标记这个 `GenOut` 属于第几条 prompt，让上层能正确拼回数组。

## 6. 两种外壳，同一个内核

同一个 `AsyncEngine`，被两种截然不同的宿主环境嵌进去。

**Notebook / 脚本路径：** 用一条后台线程跑 asyncio 事件循环。

```python
self.async_engine = pipeline_class(model_path, backend=backend, ...)
self.internal_thread = _EventLoopThread(daemon=True)
self.session_mgr = self.async_engine.session_mgr
self.async_engine.start_loop(self.internal_thread.loop, use_async_api=False)
```

（`lmdeploy/pipeline.py:82-95`，参数列表有删减）

这里 `use_async_api=False`，意思是：`AsyncEngine` 知道宿主是同步的，它会用自己的一套机制把外部调用桥接进内部 loop。

**HTTP 服务路径：** 直接挂到 uvicorn 已经在跑的 loop 上，`use_async_api=True`。

```python
async_engine.start_loop(asyncio.get_running_loop(), use_async_api=True)
```

（`lmdeploy/serve/openai/api_server.py` 的 `create_lifespan_handler`，行号待核）

两个参数的区别，本质是「谁拥有 loop」：Pipeline 自己造一个，api_server 借用现成的。这决定了错误传播、取消语义、线程安全边界都不同——比如在 Pipeline 里，跨线程往队列里塞结果需要 `Queue`；在 api_server 里直接 `await` 就行。你在 `pipeline.py` 的 `_sync_resp` 里看到 `que.put(...)`，就是这个差异的直接后果。

`session_mgr` 也被 `Pipeline` 暴露出去（`pipeline.py:93`），因为 `chat()` 需要 `self.session_mgr.get()` 来创建新会话。`API Server` 那边同理，`ServerContext.create_session` 会给会话打上 `session.epoch = self.async_engine.epoch`（行号待核），这样才有第 3 节说的「过期判定」。

## 7. 叫停：为什么是版本号而不是逐个 cancel

`stop_all_session` 只有五行：

```python
async def stop_all_session(self):
    logger.info(f'stop all sessions, epoch {self.epoch} -> {self.epoch + 1}')
    self.epoch += 1
    await self.session_mgr.async_abort_all()
    logger.info('stopped all sessions')
```

（`lmdeploy/serve/core/async_engine.py:386-391`）

而后端的生成路径里，每个请求进来先过一道检查：

```python
epoch = session.epoch
if epoch is None or epoch == self.epoch:
    return None            # 新鲜，放行
...
return GenOut(response='', ..., finish_reason='abort', token_ids=[])
```

（`async_engine.py:287-295`，有删减）

为什么要两道机制？`async_abort_all()` 是尽力而为的：某些请求可能正卡在 CUDA kernel 里、或者刚被调度器捞起来还没进 abort 检查点。等它终于跑到 `generate` 的入口，epoch 检查会兜住它，返回一个 `abort` 而不是继续算。这相当于「先广播『所有人停手』，再在每道工序门口贴一张『旧工单作废』的告示」。

代价也很明确：这不是真正的取消，被 abort 的请求已经消耗的算力收不回来。但在推理场景里，能止损比能精确退还更重要。

## 设计取舍

**为什么 `preprocess` 和 `generate` 分开，而不是一个 async generator 一把梭？**

一把梭的写法更短，但会丢掉三样东西：

1. **输入长度。** 生成中途崩溃时，你仍然想上报「这条请求吃了 3000 个输入 token」，用来算成本和限流。分开之后 `input_token_len` 在 `generate` 之前就到手了（`pipeline.py` 的 `_sync_resp` 正是这么用的）。
2. **复用。** `get_ppl` 和 `get_reward_score` 需要「只算 logits、不生成」。它们复用同一套 preprocess，然后走 `async_get_logits`——一个 `generate` 里面塞不下这个分支。
3. **可见性。** 请求追踪（`RequestTrace`）想分别标记预处理耗时和生成耗时。合成一个函数，就只有总耗时。

代价是**一次性语义**：`PreprocessedRequest` 上的 `consumed` 字段（`:96`）必须由 `generate` 负责翻牌，否则同一张工单会被消费两次。这是个容易漏的坑。

**为什么 `Session` 归 `SessionManager` 管，而不是塞进 `Engine`？**

`Engine`（不管哪个后端）是纯计算单元：给它 token，它给你 token。它不应该知道「这是张三的第三轮对话」。如果会话状态混进引擎，你就得在 PyTorch 和 TurboMind 两条实现里各写一份历史拼接逻辑，还得保证两者对「多轮对话」的理解完全一致。把会话抽到 `SessionManager`，代价是每次请求多一次「按 id 查表」，收益是两种后端的输入格式天然对齐。

**为什么用 epoch 而不是逐 task cancel？**

逐 task cancel 需要维护 `task_id → asyncio.Task` 的映射，而这个映射只在「任务还活着」时有效。请求可能还没创建 task（在排队）、可能已经进 C++ 侧（无法 cancel）、可能刚好在切换状态。这三种情况下，你都得额外写兜底逻辑。epoch 用一个整数把「失效」这件事变成纯函数判断，执行路径统一。代价是资源回收延迟，以及在 `epoch` 递增的瞬间仍然可能有少量请求「擦边」进入计算。

**负载下会怎样？**

`build_request_handle_pool` 按 `max_batch_size` 预分配（`:214`），所以句柄池不会成为瓶颈，但它也**不会自动扩容**。如果并发请求数超过 `max_batch_size`，多出来的请求会在 `SessionManager` 层排队，而不是被拒绝——上游的限流逻辑（`Pipeline._get_limiter`、api_server 的 `ConcurrencyLimitMiddleware`）必须自己把关，否则队会无限长。

## 面试视角

**Q1：`AsyncEngine` 和 `Engine` 的职责边界在哪？**

要点：`AsyncEngine` 管**请求级**的东西——chat template、tokenizer、多模态预处理、会话生命周期、生成参数合并、内部结构到公共响应的投影。`Engine` 管**计算级**的东西——KV cache、调度、kernel 调用，它只看张量。判断标准：如果这段逻辑需要知道「用户说了什么」，它在 `AsyncEngine`；如果只需要知道「第几个 token」，它在 `Engine`。

常见错误答案：「`AsyncEngine` 是 `Engine` 的异步版本」。错——`AsyncEngine` 的 "Async" 指它对外暴露 async 接口，`Engine` 内部有自己的 loop，两者不是同步/异步的对应关系。

**Q2：为什么 `preprocess` 要返回一个 `PreprocessedRequest` 对象，而不是直接把参数传给 `generate`？**

要点：一是携带跨阶段的元信息（`input_token_len`、`trace`、`session`），`generate` 失败时这些信息仍然可用；二是把「一次性」语义显式化（`consumed` 字段）；三是给 `get_ppl`、`get_reward_score` 这类非生成路径一个可复用的中间产物。

常见错误答案：「为了类型安全」。类型安全只是副产品，真正的原因是生命周期管理。

**Q3：`Pipeline` 和 api_server 是怎么复用同一个 `AsyncEngine` 的？区别在哪一行？**

要点：差别在 `start_loop(loop, use_async_api=...)`。`Pipeline` 自建 `_EventLoopThread`（`pipeline.py:91`），传 `use_async_api=False`；api_server 用 uvicorn 正在跑的 loop，传 `use_async_api=True`。前者的结果是跨线程通信要过 `Queue`，后者可以直接 `await`。同一个内核，两种宿主，桥接层不同。

常见错误答案：「`Pipeline` 是同步的，所以它用的是同步版引擎」。不存在同步版引擎，只有同步的**外壳**。

**Q4：`stop_all_session` 为什么要引入 `epoch`？为什么不直接 cancel？**

要点：请求可能处于「已排队但未创建 task」「已进入 C++ 后端无法 cancel」「正在状态切换」三种不可控状态，逐个 cancel 需要为每种状态写兜底。epoch 把它降维成一次整数比较，在 `generate` 的入口做统一判定（`async_engine.py:287-295`）。代价是已消耗算力收不回、以及 epoch 递增瞬间的擦边请求。

常见错误答案：「epoch 是用来做分布式版本控制的」。在这里它只是一次单调递增的本地计数器，和分布式无关。

**Q5：多模态处理为什么放在 `AsyncEngine` 的 `prompt_processor` 里，而不是塞进模型前向？**

要点：图像解码、URL 抓取、base64 解析这些操作是 IO 密集且可能失败（`MediaInputError` 就是这么冒出来的，`async_engine.py:108-116`）。放在 `AsyncEngine` 意味着它发生在进入 `Engine` 之前——失败可以干净地映射成「预处理失败」的响应，不会污染 KV cache，也不会占用调度槽位；同时让 `Engine` 保持纯张量接口，PyTorch 和 TurboMind 后端不用各写一份媒体加载逻辑。

常见错误答案：「因为 `Engine` 不支持多模态」。两个后端都支持多模态输入，只是它们接收的已经是处理好的张量。

---

现在你知道 `AsyncEngine` 怎么把订单翻译成工单、怎么分派给后厨、怎么在出问题时止损。但「后厨」本身仍是个黑盒：它怎么把一张工单变成一串 token？PyTorch 后端那条路，从 `Engine.from_pretrained` 进去之后发生了什么？这就是下一章 [Engine](03_engine.md) 要拆开的东西。