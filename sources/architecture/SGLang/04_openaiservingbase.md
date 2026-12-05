# Chapter 4: OpenAIServingBase

## 一个开端问题：客户递过来的表单，后台看不懂

假设你的推理引擎已经启动好了。第 3 章的 [EngineBase](03_enginebase.md) 把"生成、清缓存、换权重"这几个按钮统一了，第 1 章的 [ServerArgs](01_serverargs.md) 把启动参数封盘了，第 2 章的 [ModelRegistry](02_modelregistry.md) 也能按架构名找到模型类。一切就绪。

然后第一个用户来了。他用的是 OpenAI 官方 SDK，发过来这么一份 JSON：

```json
{"model": "qwen2-7b", "messages": [{"role": "user", "content": "你好"}], "stream": true}
```

问题来了：这份 JSON 里**没有 token id，没有 KV cache 的 slot，没有 `max_new_tokens` 的合法范围检查，也没有 attention backend 的选择**。引擎内部真正吃的是 `GenerateReqInput` ——一个带 `input_ids`、`sampling_params`、`bootstrap_room`、`routed_dp_rank` 等几十个字段的内部结构体。两者之间隔着一道翻译工作。

更麻烦的是：`/v1/chat/completions`、`/v1/completions`、`/v1/embeddings` 三个端点的表单**长得都不一样**。Chat 有 `messages` 数组和 chat template 要渲染；Completion 有 `prompt` 可以是字符串也可以是 token id 数组；Embedding 根本没有"生成"这件事。如果每个端点各写一遍"校验 → 记日志 → 转换 → 分派流式/非流式 → 出错转成 OpenAI 错误格式"，那就是三份几乎一样、但细节各偏一点的代码。

`OpenAIServingBase` 就是这家餐厅的**前台接待员**：不管客户填的是哪张表，流程都一样——先核对表单有没有填错，再把客户的话翻译成后厨听得懂的术语，然后判断这单是"堂食等菜"（非流式）还是"边做边上"（流式），最后把人领到对应的窗口。它只规定**流程骨架**，每个端点自己填"这张表怎么核对""怎么翻译"。

读完本章，你会明白三件事：

1. 一个 `handle_request` 方法如何用模板方法模式，把五个步骤固定下来，只留三个钩子给子类；
2. OpenAI 的 `stream: true` 为什么会让错误处理的规则彻底改变；
3. 那些看起来和"生成"无关的小功能（LoRA 取名、路由 key、DP rank 请求头）为什么必须挂在这一层。

## 它到底规定了哪几个钩子

打开 `python/sglang/srt/entrypoints/openai/serving_base.py:28`，是一个很短的抽象基类。

```python
class OpenAIServingBase(ABC):
    """Abstract base class for OpenAI endpoint handlers"""

    def __init__(self, tokenizer_manager: TokenizerManager):
        self.tokenizer_manager = tokenizer_manager
```

构造函数只做两件事：抓住 `TokenizerManager`（这是真正把请求送进调度器的那只手），以及从可观测性配置里读出"允许的自定义标签白名单"。注意这里的守卫：只有当 `tokenizer_manager.server_args` 真的是第 1 章那个 `ServerArgs` 实例时，才去读白名单（`serving_base.py:34`）——因为测试里经常塞一个假的 manager 进来，此时读配置会直接炸。

然后是三个 `@abstractmethod`（`serving_base.py:141`、`serving_base.py:145`）：

| 钩子 | 回答的问题 | 谁来实现 |
|---|---|---|
| `_request_id_prefix()` | 我这一类请求的 id 前缀是什么？ | 返回 `"cmpl-"` 的 Completion 处理器等 |
| `_convert_to_internal_request()` | 这张 OpenAI 表单怎么翻译成 `GenerateReqInput`？ | 每个端点各写各的 |
| `_handle_streaming_request()` / `_handle_non_streaming_request()` | 结果怎么变成 SSE 或一个 JSON？ | 支持哪个就覆写哪个 |

注意后两个的默认实现**不是** `pass`，而是返回 501（`serving_base.py:156`、`serving_base.py:173`）：

```python
return self.create_error_response(
    message=f"{self.__class__.__name__} does not support streaming requests",
    err_type="NotImplementedError",
    status_code=501,
)
```

这是一个很关键的取舍：路由是在启动时静态挂上去的，没法在运行时判断"这个端点支不支持流式"。所以只能在收到请求后返回一个**结构化的** 501，而不是抛异常让 FastAPI 吐一个 500 加一坨 traceback。

还有一个钩子长得像抽象方法但不是：`_validate_request` 默认 `pass`（`serving_base.py:186`）。因为绝大多数字段校验（`temperature` 的取值范围、`messages` 非空）已经被 Pydantic 模型干掉了，强制每个子类写一个 `return None` 只是噪音。基类只留一个"如果你有跨字段的校验需求，就在这里加"的口子。

## 一次请求的完整旅程

`handle_request` 是这个类的心脏（`serving_base.py:82`）。它把五个步骤串成一条流水线，任何一步出事都会被捕获并转成 OpenAI 格式的错误。我们一段一段看。

**第一步：打卡。** 方法一进来就记下时间戳：

```python
received_time = monotonic_time()
```

这个 `received_time` 后面会被塞进 `adapted_request.received_time`（`serving_base.py:107`），用于计算排队时长。这是一条贯穿整个系统的可观测性线索——从客户端按下回车，到第一个 token 吐出来，中间每一段都有时间戳。

**第二步：核对表单。** 

```python
error_msg = self._validate_request(request)
if error_msg:
    return self.create_error_response(error_msg)
```

注意这里的返回值是**字符串而不是异常**。这个设计让校验函数写起来极其轻量：`return "Prompt cannot be empty"` 就完事了，不用关心错误码、不用 `raise`。

**第三步：记流水账。** 如果请求日志开着并且级别 ≥ 2，就把**原始的 OpenAI payload** 记下来（`serving_base.py:96`）。为什么要在转换**之前**记？因为转换之后就只剩下 token id 了，你再也看不出用户原本问的是什么。

**第四步：翻译。** 这是全章最值得琢磨的一行：

```python
loop = asyncio.get_running_loop()
adapted_request, processed_request = await loop.run_in_executor(
    None, self._convert_to_internal_request, request, raw_request
)
```

转换被扔进了**线程池**，而不是直接在事件循环里跑。原因写在注释里：jinja 渲染 chat template + 对整段 prompt 分词，在长 prompt 上能阻塞事件循环几十毫秒，而同一个 loop 上还挂着几百个其他连接的读事件。更妙的一点：Rust 写的 tokenizer 在分词时会**释放 GIL**，所以放进线程池是真正并行的，不是假并行。

代价是什么？每个请求多一次线程切换，而且转换函数里**不能 `await` 任何东西**——它是同步的。

**第五步：分诊。**

```python
if hasattr(request, "stream") and request.stream:
    return await self._handle_streaming_request(...)
return await self._handle_non_streaming_request(...)
```

判定条件是请求体里的 `stream` 字段。注意这里用了 `hasattr` 而不是直接访问：Embedding 请求根本没有 `stream` 字段，硬访问会 `AttributeError`。

**最后：所有异常汇流。**

```python
except HTTPException as e:
    return self.create_error_response(message=e.detail, err_type=str(e.status_code),
                                     status_code=e.status_code)
except ValueError as e:
    return self.create_error_response(message=str(e), err_type="BadRequest", status_code=400)
except Exception as e:
    logger.exception(f"Error in request: {e}")
    return self.create_error_response(message=f"Internal server error: {str(e)}",
                                      err_type="InternalServerError", status_code=500)
```

三类异常映射到三个 Open AI 风格的错误。特别注意 `HTTPException` 那一支：子类里 `extract_routed_dp_rank_from_header` 遇到非法 header 时会抛 `HTTPException(400)`（`serving_base.py:252`），抛出去之后又在这里被兜住，转成统一格式。这是一种"内层直接抛、外层统一收"的分工。

## 翻译出来的东西长什么样

我们看一个具体例子。`OpenAIServingCompletion._convert_to_internal_request`（`python/sglang/srt/entrypoints/openai/serving_completions.py:63`）的骨架是这样的：

```python
prompt_kwargs = {"text": prompt} if isinstance(prompt, str) else {"input_ids": prompt}
sampling_params = self._build_sampling_params(request)
adapted_request = GenerateReqInput(
    **prompt_kwargs,
    sampling_params=sampling_params,
    stream=request.stream,
    lora_path=lora_path,
    routed_dp_rank=effective_routed_dp_rank,
    ...
)
return adapted_request, request
```

三个要点：

1. **返回的是一个二元组。** 第一个是内部请求，第二个是"处理后的原始请求"——注意这里直接 `return request`，因为后续构造响应时还要用到 `request.echo`、`request.logprobs` 这些只有 OpenAI 层才懂的字段。
2. **`sampling_params` 是一个 dict，不是对象。** 它由 `_build_sampling_params` 拼出来，把 `temperature`、`top_p`、`stop` 等十几个字段原样搬过去。
3. **`logprob_start_len` 藏着一个坑。** 在 OpenAI 语义下，`echo=true` 加 `logprobs` 意味着"请把输入 token 的 logprob 也算上"，此时起始位置是 `0`；否则是 `-1`（只算输出）。这种"两个字段组合才决定第三个字段"的逻辑，正是必须放在转换层而不能丢给 Pydantic 的东西。

## 那些不属于"生成"的小事

基类里还有几个看着零碎、实际上没法放进子类的方法。

**`_parse_model_parameter`（`serving_base.py:40`）** 解析 `"base-model:adapter-name"` 这种语法，把 LoRA 适配器名拆出来。它有一个很值得学的细节：如果服务注册的模型名本身带冒号（比如一个 `s3://bucket/model` 的 URI），直接 `split(":")` 会把 `s3` 当成模型名。所以它先做两次精确匹配——先比完整的 served name，再比 `served_name + ":"` 前缀——都不中才真的切。

**`extract_routed_dp_rank_from_header`（`serving_base.py:252`）** 让 HTTP 请求头 `X-Data-Parallel-Rank` **覆盖**请求体里的 `routed_dp_rank`。为什么 header 优先？因为 header 是**网关**写的，body 是**客户端**写的。网关知道这次请求该落在哪个 DP rank 上（它有全局视野），客户端只知道自己想干什么。当两者冲突时，信基础设施。

**`extract_custom_labels`（`serving_base.py:224`）** 从 header 里读一个 JSON，但只保留白名单里的 key。想想如果不过滤会怎样：任何人都能把 `{"user_id": "..."}` 塞进你的监控标签里，几天之后你的指标系统就会被高基数标签撑爆。白名单是这个功能的**存在前提**，不是可选项。

**`create_streaming_error_response`（`serving_base.py:213`）** 返回的是一个 JSON **字符串**而不是 `ORJSONResponse`。原因见下一节。

## 一张图看清楚

```mermaid
sequenceDiagram
    participant C as Client
    participant H as Handler
    participant T as TokenizerManager
    participant E as Engine
    C->>H: POST chat completions with stream true
    H->>H: Validate request fields
    H->>H: Convert to internal request off loop
    H->>T: Start generation request
    T->>E: Forward to scheduler
    E-->>T: Token chunks
    T-->>H: Async content iterator
    H-->>C: Server sent event chunks
```

注意图里没有画出"校验失败直接返回"这条路径——那是一条提前结束的短路，画进去会让主干看不清。真实的 `handle_request` 每走一步都在看有没有出错。

## 流式请求把错误处理规则整个改写了

这是本章最反直觉的一点，值得单独拎出来。

非流式请求：你的方法从头跑到尾，拿到完整结果，然后 `return ORJSONResponse(content=..., status_code=200)`。中间任何一步出错，你可以改成 `status_code=400`，客户端看到的是正常的 HTTP 错误码。

流式请求：一旦你 `return StreamingResponse(...)`，HTTP 状态行和响应头就已经**发出去了**。这时候响应体里已经开始往外流字节，你**再也不可能**把状态码从 200 改成 500 了。第一个字节发出去的那一刻，契约就锁死了。

SGLang 的应对是两层：

**第一层：尽可能把错误挤在第一个字节之前。** `OpenAIServingCompletion._handle_streaming_request`（`serving_completions.py:216`）干了件很聪明的事：

```python
generator = self._generate_completion_stream(adapted_request, request, raw_request)
try:
    first_chunk = await generator.__anext__()
except ValueError as e:
    return self.create_error_response(str(e))
```

它先手动**拽出第一个 chunk**。如果生成器在这一步就抛 `ValueError`（也就是说这个请求根本活不过预填充阶段），此时 `StreamingResponse` 还没构造，函数可以直接返回一个干干净净的 400。只有成功拿到第一个 chunk，才把 `prepend_first_chunk()` 这个"把第一块接回去"的生成器交给 `StreamingResponse`。

**第二层：真正开始流之后出的事，走带内错误。** 这就是 `create_streaming_error_response` 存在的理由（`serving_base.py:213`）——它返回一个 JSON 字符串，可以被包成一个 SSE 事件的 data 部分，客户端在流里读到一个 `{"error": {...}}`，就知道这单废了。**状态码是 200，但语义是失败。**

这个代价是实在的：客户端不能只看 HTTP 状态码判断成败，必须解析流里的每一块。这也是为什么 `should_include_usage`、`finish_reason` 这些字段在流式协议里那么重要——它们是你唯一能表达"正常结束"和"异常结束"的手段。

## 设计取舍

**为什么用模板方法，而不是 FastAPI 的中间件或依赖注入？**

中间件能拦截所有请求，看起来更省事。但它产出的错误格式是 FastAPI 默认的 `{"detail": "..."}`，而 OpenAI 客户端期待的是 `{"object": "error", "message": ..., "type": ..., "code": ...}`。你当然可以在中间件里手动包一层，可一旦某个端点想返回 501 而不是 500，中间件就得开始猜。把流程封在一个基类方法里，每个子类天然继承正确的错误格式，而且能在出错时**回退到具体端点的上下文**（比如用 `self.__class__.__name__` 拼错误信息）。

**为什么转换要跑进线程池？代价在哪？**

收益前面说过：不阻塞事件循环，且能利用 Rust tokenizer 释放 GIL 的窗口。代价有三个。第一，每个请求多一次线程池调度开销，在极短 prompt（比如单 token 的 embeddings）上，这个开销可能和转换本身同量级。第二，转换函数被强制为同步的，任何需要 I/O 的转换（比如从对象存储拉一个 LoRA 配置）都得自己想办法。第三，线程池默认大小有限，如果某个模型的分词特别慢，线程池会变成新的瓶颈，此时事件循环是空闲的、但请求全卡在队列里排队。

**为什么 `_validate_request` 不设成抽象方法？**

因为绝大多数端点的校验靠 Pydantic 就做完了。设成抽象方法只会让每个子类写一行 `return None`，纯样板。代价是：读代码的人看到基类调用了一个"什么都不做"的方法，得自己去翻子类才知道有没有实现。这是"减少样板"和"减少追踪成本"之间的一次取舍，SGLang 选了前者。

**负载下哪里最先崩？**

`handle_request` 是每个请求的必经通道，这里多花 1 毫秒，乘以 1000 QPS 就是 1 秒的额外排队。最脆弱的是第三级日志那个 payload 序列化：把整个 OpenAI 请求转成 JSON 写盘，在长 `messages` 数组（多轮对话、RAG 上下文）上能做几十毫秒。所以它的门槛设在 `log_requests_level >= 2`——默认不开，开了就要知道自己在开什么。

## 面试视角

**Q1：模板方法模式在这里解决了什么问题？如果不用基类，你会怎么组织？**

思路：先点出"三个端点的流程完全一样，只有两个步骤不同"，所以把不变的部分上提、变化的部分做成钩子。然后说清代价：基类变成了所有端点都必须理解的隐式契约，加一个新步骤要改基类、影响所有子类。最后给边界：如果端点只有一两个，模板方法就是过度设计，直接复制粘贴更诚实。**常见错误答案**：只背"模板方法定义了算法骨架"这句教科书定义，说不出"因为路由是静态挂载的，所以不支持的流式只能用 501 表达"这种具体约束。

**Q2：为什么 `_convert_to_internal_request` 必须放进 `run_in_executor`？什么时候这个决定会反噬？**

思路：机制是"jinja 渲染 + 全 prompt 分词是 CPU 密集、阻塞事件循环，而 Rust tokenizer 释放 GIL 所以线程池能真并行"。收益是长 prompt 下不会拖垮同一 loop 上其他连接。反噬的场景：线程池打满后请求在队列里排队，此时事件循环是空闲的、连接是健康的，但延迟飙升，而且因为一切都"看起来正常"，监控很难定位。**常见错误答案**：说"因为要并行所以放线程池"——不对，单次转换内部没有并行，放线程池是为了**不阻塞别人**，不是为了**自己更快**。

**Q3：流式请求流到一半出错了，你能返回 500 吗？**

思路：不能，因为状态行和响应头在第一个字节发出时就已经定死。所以只能走**带内错误**：在 SSE 流里塞一个 `{"error": {...}}` 事件，客户端必须解析流内容才能发现失败。SGLang 的补偿手段是"尽可能把错误挤在第一个字节之前"——先手动 `__anext__()` 拽第一个 chunk，失败就地返回 400。**常见错误答案**：说"可以关掉连接让客户端感知"——那只是让客户端看到连接中断，仍然拿不到结构化的错误原因。

**Q4：`X-Data-Parallel-Rank` 请求头为什么优先于请求体里的 `routed_dp_rank`？**

思路：header 由网关写，body 由客户端写；网关有全局视野（知道哪台机器空闲、哪台已经过载），客户端只有局部意图。冲突时信基础设施。反过来的设计会让任何一个客户端都能强制把请求打到某个 DP rank 上，形成人为的热点。边界：但如果网关本身写错了 header，客户端没有任何手段纠正——这就是优先级的代价。**常见错误答案**：说"header 更安全所以优先"，把安全和优先级混为一谈。

**Q5：要新增一个 `/v1/rerank` 端点，你需要动哪几处？**

思路：三步。第一，新建 `OpenAIServingRerank(OpenAIServingBase)`，实现 `_request_id_prefix`、`_convert_to_internal_request`、以及 `_handle_non_streaming_request`（不支持流式就继承默认的 501）。第二，在协议层加一个 `RerankRequest`（Pydantic），它的字段决定了哪些校验被自动做掉。第三，在路由注册处把这个 handler 挂上去。注意：如果 rerank 的输入不走 tokenizer，`_convert_to_internal_request` 可能返回的不是 `GenerateReqInput` 而是 `EmbeddingReqInput`——这也解释了为什么 `handle_request` 里那个 `isinstance` 判断要同时检查两个类型。**常见错误答案**：只说"加一个 handler 类"，漏掉协议定义和路由挂载。

## 前台之后，后厨怎么动

到这里，一次 OpenAI 请求已经完成了它的前半生：校验过、记过账、翻译成了 `GenerateReqInput`、并且被判定了走流式还是非流式。接待员把单子递进了后厨。

但后厨还有自己的分工。模型前向传播的时候，一个 batch 里可能同时混着"预填充新 prompt"和"给已有请求生成下一个 token"——这两种计算的形状、用到的 kernel、能不能进 CUDA graph，全都不一样。引擎内部靠一个很小的枚举来区分它们，那个枚举只有十几个成员，却是整个调度器分派的依据。下一章 [ForwardMode](05_forwardmode.md) 会告诉你，这十几个值为什么一个都不能少，以及一个 `IntEnum` 是怎么被当成路由表用的。