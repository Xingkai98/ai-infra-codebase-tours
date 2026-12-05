# 后端 — vLLM

_核心端点：`POST /v1/chat/completions`_

vllm 是一个与 OpenAI 兼容的推理服务器，其核心是 `POST /v1/chat/completions`；该代码库揭示了一条请求路径：路由层很薄，集中在中间件和处理器中，并由异常庞大的数据库/模型面支撑。层计数——路由 0、中间件 7、处理器 6、服务 0、数据库 1,473、响应 6——表明请求塑形和持久化，而非传统服务抽象，承载了大部分实现。
## 管道

```mermaid
flowchart LR
    Route[Route<br/>0 files<br/>no route helper] --> Middleware[Middleware<br/>7 files<br/>AuthenticationMiddleware]
    Middleware --> Handler[Handler<br/>6 files<br/>exception_handler]
    Handler --> Service[Service<br/>0 files<br/>no service helper]
    Service --> Database[Database<br/>1473 files<br/>AutoWeightsLoader]
    Database --> Response[Response<br/>6 files<br/>ResponseParser]
    Response -.->|on_commit| OnCommit[stream logging after body]
```

### 第 1 层 — Route：本次爬取中有 0 个路由文件，没有突出的路由辅助程序
爬虫选中了零个路由文件，因此这里没有可供遍历的 URL 到函数映射；唯一形似路由的代码片段被归在 Database 下。三个最大的项是路由注册、路径匹配和端点绑定，而这三项在本层都不存在。这意味着第一跳是地图上的空白点，并不能证明应用没有路由。Shell 技巧：`grep -RInE "APIRouter|router\.|@app\." . | wc -l`。

### 第 2 层 — Middleware：7 个中间件文件，突出项是 AuthenticationMiddleware
接下来，中间件添加在处理器看到请求之前运行的共享检查。层计数显示 7 个文件，而可见片段显示 6 个，因此有一个中间件文件不在本摘录中。团队选择了身份验证、CORS 注册、请求 ID、扩缩容暂停、响应日志记录，以及一个 torch-compile 装饰器。三个突出的可见项是 AuthenticationMiddleware、init_entrypoints_middleware 和 log_response。Shell 技巧：`grep -RInE "add_middleware|@app.middleware|class .*Middleware" . | wc -l`。

### 第 3 层 — Handler：6 个处理器文件，突出项是 exception_handler
在共享检查之后，Handler 增加单请求验证和错误整形。计数显示 6 个文件，而可见片段显示 5 个，因此有一个 Handler 文件不在本摘录中。团队选择了用于通用、HTTP、验证和 vLLM 特定故障的 FastAPI 异常处理器，外加一个落在此处的多模态模型文件。三个突出的可见项是 exception_handler、validation_exception_handler 和 vllm_error_handler。Shell 技巧：`grep -RInE "exception_handler|RequestValidationError|HTTPException" . | wc -l`。

### 第 4 层 — Service：0 个服务文件，没有突出的服务辅助程序
现在 Service 本应添加业务规则和编排，但本次爬取有零个服务文件。三个最大的项是业务规则、编排和策略检查，而它们在这里都没有作为服务文件出现。逻辑很可能存在于处理器、引擎代码或此快照中的 Database 分类中。Shell 技巧：`grep -RInE "class .*Service|def .*service|business" . | wc -l`。

### 第 5 层 — Database：1473 个数据库文件，突出项是 AutoWeightsLoader
在 Service 之后，Database 本应添加存储或模型状态相关工作，但本次爬取的 Database 分类中充满了模型代码。计数显示 1,473 个文件，可见示例包括 fusers、API 模型路由、模型服务、适配器、AfMoE、AIMv2，以及一个 MiniMax 内核。三个突出的可见项是 AutoWeightsLoader、AfmoeForCausalLM，以及 MiniMax post-attention 内核。Shell 技巧：`grep -RInE "class .*Model|load_weights|nn\.Module" . | wc -l`。

### 第 6 层 — Response：6 个响应文件，突出项是 ResponseParser
最后，Response 为用户最终拿到的内容添加封装和解析。团队选择了一个流式响应解析器、模板验证、语法生成，以及轻量的推理和工具解析器包装器。三个突出的可见项是 ResponseParser、load_response_template 和 tool_call_structural_tag。Shell 技巧：`grep -RInE "class .*ResponseParser|ResponseTemplate|response_template" . | wc -l`。
## 代码

### 第 1 层 — 路由：标准
此处没有爬取任何路由文件，因此没有需要仔细阅读的自定义路由惯用法。

### 第 2 层 — 中间件：新颖
接下来，中间件是这个仓库不再像教科书式 FastAPI 应用的地方：HTTP 中间件文件是普通的 ASGI 可调用对象，但 `vllm/compilation/decorators.py` 将类装饰器用作围绕模型 `__call__` 的一种推理时中间件。令人惊讶的部分是，`@support_torch_compile` 会在导入/装饰时重写被装饰的类：它把 `TorchCompileWithNoGuardsWrapper` 追加到 `cls.__bases__`，保存旧的 `__init__`，随后安装一个 `__call__`，该 `__call__` 要么从磁盘加载 AOT 编译后的函数，要么标记动态输入并编译。这不是按 HTTP 请求进行的；而是按模型类进行的，并且它有意对方法解析顺序进行猴子补丁。

```python
    if TorchCompileWithNoGuardsWrapper in cls.__bases__:
        # support decorating multiple times
        return cls

    # take care of method resolution order
    # make sure super().__init__ is called on the base class
    #  other than TorchCompileWithNoGuardsWrapper
    cls.__bases__ = cls.__bases__ + (TorchCompileWithNoGuardsWrapper,)

    old_init = cls.__init__

    setattr(cls, IGNORE_COMPILE_KEY, False)

    def __init__(
        self: _T,
        *args,
        vllm_config: VllmConfig | None = None,
        prefix: str = "",
        **kwargs: Any,
    ) -> None:
        sig = inspect.signature(old_init)
        if vllm_config is None:
            if "vllm_config" in sig.parameters:
                vllm_config = get_current_vllm_config()
```

`@support_torch_compile` 惯用法在诸如 `vllm/model_executor/models/afmoe.py` 的模型类上反复出现，而普通 ASGI 风格则出现在 `authenticate.py`、`x_request_id.py` 和 `log_response.py` 中。

### 第 3 层 — 处理器：标准
处理器层遵循标准的 FastAPI 异常处理器模式——函数调用 `create_error_response` 并返回 `JSONResponse`，仅有消息清理作为局部润色。

### 第 4 层 — 服务：标准
此处没有任何服务文件，因此没有可检查的自定义服务层惯用法。

### 第 5 层 — 数据库：标准
尽管层名叫作数据库，这些文件并不是 ORM/仓储层——它们是 vLLM 模型执行器和模型注册表代码，因此不要在这里寻找持久化约定。

### 第 6 层 — 响应：新颖
最后，响应层确实是自定义的：vLLM 不是把 dict 交给框架的 JSON 编码器，而是根据检查点提供的 `response_template` 解析模型文本。`load_response_template` 会预先验证并编译字面量/正则锚点，然后 `ResponseParser` 使用 `regex` 部分匹配扫描传入文本，暂留可能的分隔符前缀，并发出 `region_open`、`region_chunk`、`region_close` 或 `region_malformed` 事件。`finalize()` 会把累积的区域转换为最终消息，因此流式和非流式使用同一个解析器。

```python
    def _process(self, events: list[dict], eos: bool) -> None:
        while True:
            watch = self._watchlist()
            best, hold_start = self._scan(watch, eos)

            if best is not None:
                kind, field, m = best
                if m.start() > self._pos:
                    self._accumulate(events, self._buffer[self._pos : m.start()])
                self._pos = m.end()
                if kind == "open":
                    self._close_current(events, m.start(), m.start())
                    self._open_explicit(events, field, m)
                else:  # "close" (always the implicit region's close here,
                    #   since explicit regions only expose their own close)
                    had_content = self._opened
                    self._close_current(events, m.start(), m.end())
                    # Zero-width close on an already-empty region would just
                    # re-fire next iteration -- bail out to make progress.
                    if not had_content and m.start() == m.end():
                        break
                continue

            # No committable match in the current buffer.
            if eos:
                if self._pos < len(self._buffer):
                    self._accumulate(events, self._buffer[self._pos :])
                    self._pos = len(self._buffer)
                self._close_current(events, self._pos, self._pos)
                break
```

同样的模板驱动解析模式在 `vllm/parser/chat_parsing/response_templates.py`、`vllm/parser/response_template.py`、`vllm/parser/response_template_grammar.py`、`vllm/reasoning/response_template_reasoning_parser.py` 和 `vllm/tool_parsers/response_template_tool_parser.py` 中反复出现。
## 跟踪

**端点：** `POST /v1/chat/completions`

**动作：** 用户提交一段聊天对话以及采样参数；服务器运行模型，并以 Server-Sent Events 形式将生成的 token 流式返回。

### 跟踪

```mermaid
flowchart LR
    Route --> Middleware --> Handler --> Service --> Database --> Response
    Response -.-> Logging
```

- **第 1 层 — 路由** *在 FastAPI 应用上挂载 OpenAI completions 路由器* — 此应用中的每个路由（包括这个 POST）都由 `init_entrypoints_middleware`（`vllm/entrypoints/serve/middleware/register.py:16`）中装配的中间件栈包裹。路由模块本身不在抓取集合中，但它共享的栈在。

- **第 2 层 — 中间件** *读取请求头和进程内标志，不触碰任何持久状态*：`AuthenticationMiddleware.__call__` 对 Bearer token 做哈希并以常量时间比较，拒绝没有 token 的非 `/v1` 路由（`vllm/entrypoints/serve/middleware/authenticate.py:53`）；`ScalingMiddleware.__call__` 除非路径是 `/health` 或 `/is_scaling_elastic_ep`，否则返回 503（`vllm/entrypoints/serve/elastic_ep/middleware.py:51`）；`XRequestIdMiddleware.__call__` 读取或生成一个 `X-Request-Id`（`vllm/entrypoints/serve/middleware/x_request_id.py:22`）。仅调试用的 `log_response`（`vllm/entrypoints/serve/middleware/log_response.py:139`）稍后会重新缓冲 SSE 响应体。

- **第 3 层 — 处理器** *校验请求体并将错误分派给集中式处理器* — 格式错误的 `stop`、错误的联合字段或过大的请求体会被 `validation_exception_handler` 捕获，它将错误限制为 10 条、每个输入 200 字符，以阻止 ~5,300× 的 Pydantic 放大（`vllm/entrypoints/serve/exception_handling/handlers/validation.py:172`）。成功的处理器（不在抓取集合中）驱动响应解析器；任何引擎侧异常都会经由 `vllm_error_handler`（`vllm_error.py:17`）路由。

- **第 4 层 — 服务** *将请求排队到异步引擎中，并与其他用户的请求一起批处理* — AsyncLLM 的 `generate` 路径不在抓取集合中，但其错误契约记录在 `engine_error_handler`（`vllm/entrypoints/serve/exception_handling/handlers/vllm_error.py:33`）中：`EngineGenerateError` 是按请求的且可恢复，`EngineDeadError` 是全局且致命的，而 200 之后的流式错误会作为下一个 chunk 发送，因为状态码已经在网络传输中。

- **第 5 层 — 数据库** *运行模型前向并写入 KV 缓存* — 这里抓取到的“数据库”桶实际上是模型代码。`AfmoeModel.forward`（`vllm/model_executor/models/afmoe.py:383`）由 `@support_torch_compile` 包裹（`afmoe.py:342`；见 `vllm/compilation/decorators.py:107`），后者可以在磁盘上重放预计算的 AOT 图（`torch_aot_compile/{hash}/rank_*/model`），而不是重新编译。*第一个外部状态边界：* 前向传播产生第一个采样 token 的时刻，就是状态一旦离开进程便实际上不可逆的临界点。

- **第 6 层 — 响应** *将原始 token 增量解析为 OpenAI 形状的 `DeltaMessage`，并以 SSE 流式发送* — `ResponseTemplateParser.parse_delta`（`vllm/parser/response_template.py:440`）使用 `_ResponseStream.feed`（`response_template.py:257`）驱动 `ResponseParser.feed`（`vllm/parser/chat_parsing/response_parser.py:244`）来拆分推理、内容和工具调用，`finalize` 在 EOS 时关闭各个区域（`response_parser.py:258`）。**第二个外部状态边界：** 一旦第一个 SSE `data:` 帧到达 socket，200 流就已经开始，客户端已经持有可据此行动的 token。200 之后，`log_response._log_streaming_response`（`log_response.py:92`）是唯一的异步工作——一个尽力而为的响应体记录器。

### 这条跟踪揭示了什么

vLLM 的请求路径中任何地方都没有事务提交横幅；“提交”就是写入 SSE socket 的第一个字节，而中间件、校验或调度中没有任何东西持有你可以回滚的状态。第 2–4 层是纯读取和校验，所以如果请求在那里终止，它是干净的。200 只承诺“流已开始”，而不是“生成成功”——`engine_error_handler` 自己的 docstring 指出，流式引擎死亡会作为 SSE 错误 chunk 报告，因为 HTTP 状态码已经刷出。

### 变体 — 无效请求体

用户发送带有 `"stop": {"bad": "shape"}` 的 `POST /v1/chat/completions`。第 2 层认证正常通过并交给 pydantic，pydantic 抛出 `RequestValidationError`；第 3 层在 `validation_exception_handler`（`validation.py:172`）中捕获它，并返回一个 400，错误列表被限制。第 4–6 层完全保持黑暗，因为请求从未到达引擎或解析器。

### 变体 — 没有 API 密钥的服务器

如果 `--api-key` 和 `VLLM_API_KEY` 都未设置，`init_entrypoints_middleware` 完全不会添加 `AuthenticationMiddleware`（`register.py:35`），因此第 2 层的 Bearer 检查被完全跳过。`OPTIONS` 预检也会在中间件的 `__call__` 中于认证之前被短路（`authenticate.py:56`）。第 3–6 层正常运行——改变哪些层亮起的是用户状态，而不是请求形状。

### 变体 — 加载 LoRA 适配器

另一种请求类型 `POST /v1/load_lora_adapter` 经由 `OpenAIServingModels.load_lora_adapter`（`vllm/entrypoints/openai/models/serving.py:157`）路由。这是抓取中唯一会改变引擎状态的端点：它调用 `engine_client.add_lora(lora_request)`（`serving.py:181`）——一个**外部状态边界**，引擎的适配器集合在此被修改，并由按 lora 名称加锁的 `lora_resolver_lock` 保护。第 5 层和第 6 层（模型前向和响应解析）在这类调用中从不运行。

### 变体 — 引擎在流中途死亡

模型通常会生成 token，但 GPU worker 已经死亡。HTTP 200 和 `text/event-stream` 头已经发送，第一批 chunk 可能已经在网络传输中。`engine_error_handler`（`vllm_error.py:33`）在流式路径中触发，但无法更改状态码——它将失败转换为 SSE 流内部的错误 chunk，并调用 `terminate_if_errored`。第 6 层的响应缓冲区就是客户端得知生成实际失败的地方，而这时距离第 3 层说 200 已经过去很久。

### 变体 — 服务器正在扩缩容

在弹性 EP 扩容或缩容期间，`ScalingMiddleware.__call__`（`elastic_ep/middleware.py:51`）对任何不在 `{"**/health**", "**/is_scaling_elastic_ep**"}` 中的请求返回 503，消息为 "The model is currently scaling."。第 3 层的处理器和引擎永远不会到达——请求在最外层边界被拒绝，且在任何 token 预算被消耗之前。