# 后端 — SGLang

_核心端点：`POST /v1/chat/completions`_

sglang 是一个 LLM 服务系统，主要通过 OpenAI 兼容的 `POST /v1/chat/completions` 端点对外暴露，而这个仓库将该请求映射到六层：路由、中间件、处理器、服务、数据库和响应。文件计数揭示了一个以处理器为主、无服务的 API——0 个路由文件、1 个中间件、9 个处理器、0 个服务、663 个数据库层文件，以及 5 个响应文件——因此编排位于处理器中，而持久化/模型代码在体量上占主导。这种分布是需要牢记的架构事实：薄传输边界、无服务抽象，以及 chat-completions 路径背后非常庞大的数据库层。
## 流水线

```mermaid
flowchart LR
    Route[Route<br/>0 files<br/>no router crawled] --> Middleware[Middleware<br/>1 file<br/>patch_app_http_middleware]
    Middleware --> Handler[Handler<br/>9 files<br/>Cosmos3MultiviewInputStage]
    Handler --> Service[Service<br/>0 files<br/>no service crawled]
    Service --> Database[Database<br/>663 files<br/>spatial_parallel_diffusers_decode]
    Database --> Response[Response<br/>5 files<br/>ResponseParser]
    Response -.-> OnCommit[after response<br/>reset caches and free KV pages]
    classDef gap fill:#fde2e2,stroke:#c0392b
    class Route,Service gap
```

### 第 1 层 — Route：0 个文件，抓取中没有 URL 到函数的表

这里最终没有 Route 文件，这意味着 URL 绑定位于 OpenAI 入口模块中，而爬虫从未把它们标记为路由。可以想象成一间在地图上空无一人的交换机房，但楼里每部电话仍然会响——SGLang 从 `srt/entrypoints` 挂载它的 chat-completions 和 generate 端点，而不是从 `routes/` 文件夹挂载。你预期会找到的三个最大部件是 FastAPI 应用工厂、兼容 OpenAI 的适配器端点，以及健康检查/分词器探测；它们一个都没有出现。因此，应把这里理解为下次抓取时要补齐的缺口，而不是服务器没有前门的证据。Shell 技巧：`grep -rn "APIRouter\|add_api_route\|app.post" python/sglang/srt/entrypoints | wc -l`。

### 第 2 层 — Middleware：1 个文件，`patch_app_http_middleware` 是唯一且精准的停靠点

Middleware 是第一个真正的停靠点，它加入了一个非常具体的部件：对 Starlette 的 `@app.middleware("http")` 装饰器的替代实现。团队选择了一个纯 ASGI 的 `_PureASGIDispatch` 垫片，它会原样透传 `receive`，因为 `BaseHTTPMiddleware` 的 `call_next` 会吞掉它并破坏 `request.is_disconnected()`——这意味着非流式请求在客户端挂断时永远无法中止。该文件中三个最大的条目是 dispatch 类本身、在真实响应已经发送后报告状态码的 `_SentResponse` 代理，以及原地替换 `app.middleware` 的 `patch_app_http_middleware` 安装器。这里没有认证或限流策略；在推理服务器上，这些检查应属于前面的网关。Shell 技巧：`grep -rln "add_middleware\|BaseHTTPMiddleware" python/ | wc -l`。

### 第 3 层 — Handler：9 个文件，`Cosmos3MultiviewInputStage` 是最大的校验器

Handler 是通用请求变成一个具体作业的地方，抓取发现共有九个文件在做这件事。团队选择了厚 handler 对象而不是薄函数：仅 Cosmos3 多视角输入阶段就解析每相机视角、从第一个控制片段检测宽高比分桶、在线程池上解码每个相机，并以相机主序打包它们。三个最大的条目是那个多视角流水线阶段模块、带有 triton 残差内核的 Magi2-preview 40 层 MoE DiT，以及拥有请求局部注意力缓存的 Cosmos3 多视角 transformer。两个较小的——`paged_view.py` 和 InternS2Preview 配置——确实很小。Shell 技巧：`grep -rln "def forward\|def verify_input" python/sglang/multimodal_gen/runtime/pipelines_core/stages | wc -l`。

### 第 4 层 — Service：0 个文件，业务规则藏在 handler 内部

Service 应该是说出“不要卖出缺货商品”的那一层，而抓取发现没有任何此类逻辑被隔离出来。这种缺失是真实存在的，但具有误导性：规则位于 `SamplingParams._adjust` 和 `validate_server_args` 中，请求会在那里被钳制、其画布被解析，不支持的并行会被拒绝。三个最大的规则集群是 Cosmos3 多视角画布与引导调整、禁止 `tp_size > 1` 和 ring attention 的序列并行校验，以及拒绝不支持的语义字段的响应模板校验。换句话说，这个代码库把 service 融合进了 handler，而不是为第四个文件夹付出代价。Shell 技巧：`grep -rn "def _adjust\|def validate_server_args\|def validate_" python/sglang/multimodal_gen/configs | wc -l`。

### 第 5 层 — Database：663 个文件——占抓取的 98%——且几乎都不是 SQL

Database 是数量爆炸的地方，而诚实的说法是，这一层对 SGLang 来说是命名不当的：它是模型权重、内核、VAE 解码器和配置包，而不是行和索引。团队选择了“读存储，而不是读查询”的划分，因此每个逐层张量视图、量化配置和流水线配置都被归到这里。在你实际能看到的文件中，三个最大的条目是把高度拆分到各 rank 再重新分组的 diffusers 空间并行解码辅助函数、用 `as_strided` 构建的分页 KV 视图辅助函数（因此大小为 1 的页仍然保留其槽步长），以及从 Pydantic 模型构建正则表达式的 Triton 字符生成示例。Shell 技巧：`find python/sglang/multimodal_gen -name "*.py" | wc -l`。

### 第 6 层 — Response：5 个文件，`ResponseParser` 是最突出的流式解析器

Response 是最后一站，并且它证明了自己的价值：五个文件把原始模型文本转回类型化消息和工具调用。团队选择了一个单一的增量式 `ResponseParser`，它会暂留部分分隔符、发出区域打开/分块/关闭事件，并使用调用工具的 JSON schema 强制转换工具参数。三个最大的条目是那个解析器、带有锚点和字段校验的 `ResponseTemplate` 加载器，以及把模板转换为约束解码语法的结构标签构建器。第五个文件，即 Responses-API 适配器，处理 Chat Completions 无法容纳的两种传输形态——自定义文本工具和重放的加密推理。Shell 技巧：`grep -rn "class .*Parser\|structural_tag\|load_response_template" python/sglang/srt/parser | wc -l`。
## 代码

### 第 1 层 — 路由：标准
路由文件为零，因此这个切片中没有自定义路由约定。

### 第 2 层 — 中间件：新颖
路由层为空；中间件是第一个意外所在。FastAPI/Starlette 常规的 `@app.middleware("http")` 位于 `BaseHTTPMiddleware` 上，其 `call_next` 会替换 ASGI 的 `receive`；这会破坏 `request.is_disconnected()` 和客户端中止处理。`patch_app_http_middleware` 在应用启动时运行，保存原始的 `app.middleware`，并针对 `"http"` 改为注册 `_PureASGIDispatch`。该类是纯 ASGI：它构建 `Request(scope, receive)`，调用用户的 dispatch，并且其 `call_next` 忽略替换后的请求，同时透传原始 `receive`，并用一个 send 包装器捕获响应状态。

```python
    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope, receive)
        status_code = 500

        async def call_next(_request):
            nonlocal status_code

            async def send_and_capture(message):
                nonlocal status_code
                if message["type"] == "http.response.start":
                    status_code = message["status"]
                await send(message)

            await self.app(scope, receive, send_and_capture)
            return _SentResponse(status_code)

        await self.dispatch(request, call_next)
```

本次爬取中没有同级中间件文件；这个在设置阶段运行的 ASGI shim 是理解这一惯用法的唯一位置。

### 第 3 层 — 处理器：标准
与中间件补丁相比，处理器文件是普通的模型/配置子类和辅助函数；没有需要学习的自定义请求处理器包装器。

### 第 4 层 — 服务：标准
由于本次爬取中没有服务文件，这里没有自定义服务约定。

### 第 5 层 — 数据库：标准
数据库层是大量运行时/模型支持，而不是自定义的数据访问惯用法；不要阅读全部 663 个文件并期待其中有一个 ORM。

### 第 6 层 — 响应：新颖
在那一大堆内容之后，响应层是第二个刻意设计的转折。这里的响应依附于 chat-completions 路径，但团队并不依赖单一序列化器；它加载由 checkpoint 定义的 `response_template`，并通过自定义区域事件解析流式文本。`load_response_template` 验证规范，并编译字面量或正则锚点，保留像 `can_extend` 这样的标志，以便解析器知道缓冲区边缘的匹配何时仍可能增长。`ResponseParser` 随后消费聊天前缀加上增量块，使用部分正则匹配来保持或提交分隔符；服务适配器派生出仅推理、工具提取和答案结束等变体，并将事件路由为 OpenAI 形状。

```python
    if literal_key in field:
        raw = field[literal_key]
        if isinstance(raw, str):
            literals = [raw]
        elif isinstance(raw, list):
            if not raw:
                raise ValueError(f"{scope}: '{literal_key}' list must contain at least one literal")
            if not all(isinstance(s, str) for s in raw):
                raise ValueError(f"{scope}: '{literal_key}' list must contain only strings")
            literals = list(dict.fromkeys(raw))  # dedupe, preserve first-seen order
        else:
            raise ValueError(f"{scope}: '{literal_key}' must be a string or list of strings, got {type(raw).__name__}")
        if any(s == "" for s in literals):
            raise ValueError(f"{scope}: '{literal_key}' literals cannot be empty strings")
        # Sort longest-first so alternation prefers the longer alternative when both could match.
        ordered = sorted(literals, key=len, reverse=True)
        can_extend = any(a != b and a.startswith(b) for a in literals for b in literals)
        pattern = "|".join(re.escape(s) for s in ordered)
        return re.compile(pattern, re.DOTALL), literals, can_extend
    if pattern_key in field:
```

相同的模板惯用法在 `response_parser.py`、`response_template_structural_tag.py`、`response_template.py` 和 `responses_adapters.py` 中反复出现。
## 追踪

**端点：** `POST /v1/chat/completions`
**操作：** API 客户端提交一个 chat completion 并等待回答——这是每个 SGLang 用户最先接触到的、兼容 OpenAI 的主力路径。

### 追踪

```mermaid
flowchart LR
Route --> Middleware --> Handler --> Service --> Database --> Response
Response -.-> Stream
```

- **第 1 层 — 路由** *将 URL 匹配到 Python 函数* —— Starlette 路由器将 `POST /v1/chat/completions` 解析到 `OpenAIServingChat.create_chat_completion`；本次抓取采样到 **零个** 路由文件，因此注册逻辑位于 `python/sglang/srt/entrypoints/http_server.py`，其中 `launch_server` 添加了 OpenAI 路由。此时尚未读取或写入任何内容（`http_server.py` —— 不在本次样本中）。

- **第 2 层 — 中间件** *让客户端断开连接对应用可见* —— `patch_app_http_middleware` 将 Starlette 的 `@app.middleware("http")`（一个 `BaseHTTPMiddleware`，其 `call_next` 会替换 ASGI 的 `receive` 通道）替换为 `_PureASGIDispatch`，后者的 `call_next` 将原始 `receive` 直接交给内部应用，因此 `request.is_disconnected()` 会如实反映状态（`http_middleware_patch.py:53`，分发逻辑位于 `:30`）。仅限进程内——没有外部状态。

- **第 3 层 — 处理器** *将 HTTP 转换为生成请求* —— `create_chat_completion` 校验 `ChatCompletionRequest`（`messages`、`tools`、`response_format`、`stream`），应用聊天模板和 tokenizer，并在调用 tokenizer 管理器之前构建 `GenerateReqInput`（规范位置为 `srt/entrypoints/openai/serving_chat.py` —— 本次样本中该路径有 0 个处理器文件）。仍然是只读。

- **第 4 层 — 服务** *将工作排入引擎内部队列* —— `TokenizerManager.generate_request` 通过 ZMQ 将请求转发到调度器进程，调度器再将其接纳进运行中的批次（`srt/managers/tokenizer_manager.py` —— 采样到 0 个服务文件）。仍然是只读；请求只是批次中的一行。

- **第 5 层 — 数据库** *运行模型并写入 KV 页——第一个外部状态边界* —— 模型运行器执行前向传播；每一层的 KV 缓冲区通过 `paged_kv_view` 以 `[num_pages, page_size, heads, dim]` 的形式查看，因此注意力读取的正是内核所期望的布局，而新写入的槽位是请求创建的 **唯一** 可变状态——共享 GPU 内存，而不是用户数据行（`paged_view.py:29`；模型类解析例如 `srt/models/interns2preview.py:4`）。这些槽位在请求完成时被释放。

- **第 6 层 — 响应** *解析 token 流并塑造回复* —— 反 token 化后的输出经过 `ResponseParser` / `ResponseTemplateStreamAdapter`（region 事件变成 `content`、`reasoning_content`、`tool_calls`），然后 JSON 响应体或 SSE 分块发出；对于 `store=false`，`encode_reasoning_state` 将推理轨迹打包进 `reasoning.encrypted_content`，以便由 **客户端** 持有状态（`response_parser.py:140`、`response_template.py`、`responses_adapters.py:206`）。

### 这条追踪揭示了什么

没有持久提交：没有订单表，没有消息行——KV 缓存是在前向传播期间写入的，之后被释放，因此 200 承诺的是“这些 token 已生成”，而不是“这条消息已存储”。中间件补丁 *就是* 中止机制：因为修补后的 `call_next` 保留 `receive` 不变，客户端挂断实际上会取消请求并释放其槽位，而原版 `BaseHTTPMiddleware` 会让断开连接不可见并泄漏 GPU 时间。处理器之后的一切都是塑造：服务器相当于“回执邮件”的东西是流式解析器，它宁可丢弃一个格式错误或被截断的工具调用，也不愿发出一个错误的调用。

### 变体 — 来自响应模板检查点的流式工具调用

一个使用工具的客户端请求 `stream: true`；第 3–5 层完全相同，但第 6 层改变了形态。`ResponseTemplateToolDetector.parse_streaming_increment` 在开标记匹配的瞬间（`_emit_tool_name`）发出工具 **名称**，并在 JSON 到达时发出参数增量；如果调用结束时没有闭合标记，`_is_unusable_tool_end` 会将其丢弃，`on_tool_dropped` 会留下一个不完整的调用，而不是伪造一个调用。

### 变体 — `store=false` 推理重放

一个无状态的 Responses-API 客户端重放其先前的推理和自定义工具；第 5 层从不接触任何持久化内容。第 6 层完成工作：`decode_reasoning_state` 解包压缩后的轨迹，`label_developer_content` 重新标记开发者消息，`namespace_function_names` 将 MADS 命名空间的工具名翻译回可调用名称——请求体就是数据库。

### 变体 — Cosmos3 多视角文本到视频请求

一个视频客户端访问多模态端点，服务层变成由多个阶段组成的流水线。`Cosmos3MultiviewInputStage` 用 ffmpeg 解码每个相机的 WSM 片段（`load_media_uint8_cthw` → `media_hw`、`load_video`），并从磁盘读取 LiDAR `.safetensors`——**一次真正的外部状态读取（磁盘/网络），也是这些追踪中的第一次**。接着，潜变量阶段对每个相机进行 VAE 编码，`Cosmos3MultiviewTransformer._forward_packed` 运行带掩码的跨视角注意力，空间并行解码器将高度重新拼接起来。

### 变体 — 被拒绝的 `parallel_tool_calls=False` 与 `tool_choice="auto"`

一个客户端请求了响应模板检测器无法强制执行的约束；`validate_structure_constraint_request` 在第 3 层内部抛出异常，因此第 4–6 层永远不会运行。这是系统中最廉价的失败模式——没有分配 KV 页，没有接触外部状态——这正是校验放在处理器中而不是更深层的原因。