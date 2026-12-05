# 接口 — TensorRT-LLM

**TensorRT-LLM Serve** —— 它读起来像一个与 OpenAI 兼容的文本 API，但其中最大的单一功能领域是扩散图像/视频生成，并且近三分之三的路由之所以存在，只是为了让一组 GPU 工作器能够相互发现、计时并重启彼此。

*下文使用的认证层级：* **public** = 无需认证，面向 API 客户端；**internal** = 服务间通信（coordinator、worker、launcher），不涉及用户密钥；**admin** = 需要 API 密钥或签名请求；**ops** = 无需认证，但面向基础设施（探针、抓取器）。

---

TensorRT-LLM 是 NVIDIA 的 LLM 推理与服务栈，而 TensorRT-LLM Serve 以与 OpenAI 兼容的文本 API 为其提供前端；同时，这个代码库揭示了一个更广泛的分布式系统：扩散图像/视频生成是其中最大的单一功能领域，并且近三分之三的路由都是内部服务间端点，使一组 GPU 工作器能够相互发现、计时并重启彼此。在 12 个功能组中，接口面分为无需认证的公共 API 客户端路由和内部 coordinator/worker/launcher 路由，其中 `POST /v1/videos` 是下方图示的端点。
## 功能菜单

### 视觉生成——图像与视频（10 个端点）
一个披着 OpenAI Images 外衣的扩散流水线。用户生成和编辑图像，提交异步视频任务，然后轮询、下载和删除它们——一个存在于推理服务器内部的小型任务队列。
- POST /v1/images/generations — 根据提示生成图像（公开）
- POST /v1/images/edits — 编辑上传的或引用的图像（公开）
- GET /v1/images/{image_id}/content — 按 id 和批次索引获取生成的图像（公开）
- POST /v1/videos — 提交异步视频任务，立即返回任务元数据（公开）
- POST /v1/videos/sync — 生成视频并等待其完成（公开）
- POST /v1/videos/generations — 同步路由的已弃用别名（公开）
- GET /v1/videos — 列出视频任务（公开）
- GET /v1/videos/{video_id} — 视频任务状态和元数据（公开）
- GET /v1/videos/{video_id}/content — 下载完成的视频（公开）
- DELETE /v1/videos/{video_id} — 删除视频任务（公开）

### Anthropic Messages 与批处理（8 个端点）
形状像 Claude 的客户端有自己的前门，通过转换为聊天请求并翻译回答案来实现。它包括一个内存中的批处理系统：提交许多 Messages，轮询它们，取消它们，并下载 JSONL 结果。
- POST /v1/messages — 服务一个 Anthropic Messages 请求（公开）
- POST /v1/messages/count_tokens — 计算一个 Messages 请求将消耗的输入 token 数（公开）
- POST /v1/messages/batches — 创建一批 Messages 请求（公开）
- GET /v1/messages/batches — 列出批次，按游标分页（公开）
- GET /v1/messages/batches/{batch_id} — 获取一个批次的状态（公开）
- DELETE /v1/messages/batches/{batch_id} — 删除已完成的批次（公开）
- POST /v1/messages/batches/{batch_id}/cancel — 取消进行中的批次（公开）
- GET /v1/messages/batches/{batch_id}/results — 以 JSONL 下载结果（公开）

### 运行时控制与性能分析（8 个端点）
GPU worker 被视为受管理的租户：停放和唤醒其内存、交换权重、记录性能分析窗口、询问内存去了哪里，并调整请求准入。同一想法的两代共存——签名的运行时控制和已弃用的 RL-control 密钥——它们永远不能同时开启。
- POST /start_profile — 开始一个运行时性能分析窗口（管理员）
- POST /stop_profile — 停止性能分析并将跟踪刷新到磁盘（管理员）
- POST /release_memory — 休眠/停放 GPU 内存，可选按标签（管理员，签名）
- POST /resume_memory — 唤醒停放的 GPU 内存（管理员，签名）
- GET /memory_status — 每个内存标签的当前停放状态（管理员，签名）
- GET /memory_report — 每个 rank 的内存细分，人类可读（管理员，签名）
- POST /update_weights — 将新权重推送到运行中的引擎（管理员，旧版 RL 密钥）
- POST/GET /_resource_governor/* — 准入和优先级控制，由 governor 注册（管理员）

### 核心文本生成（6 个端点）
新开发者首先会接触到的熟悉 OpenAI 界面：聊天、旧版完成、带存储响应的 Responses API 以及模型列表。解聚前端镜像了其中大部分，并将它们转发给上下文/生成 worker。
- POST /v1/chat/completions — 聊天补全，流式或非流式（公开）
- POST /v1/completions — 旧版提示补全，单个或批量提示（公开）
- POST /v1/responses — Responses API（公开）
- GET /v1/responses/{response_id} — 读回存储的响应（公开）
- DELETE /v1/responses/{response_id} — 忘记存储的响应（公开）
- GET /v1/models — 列出所服务的模型（公开）

### 可观测性与引擎状态（5 个端点）
关于引擎的数字而非从引擎输出的文本：迭代统计、GPU 能耗、Prometheus，以及编排器使用的两个原始状态排空端点。
- GET /metrics — 自上次抓取以来的迭代统计快照（运维）
- GET /energy_metrics — 累计 GPU 能耗，单位为焦耳（运维）
- GET /prometheus/metrics — Prometheus 抓取端点，多进程感知（运维）
- GET /v1/data_transceiver_state — 序列化的 KV 收发器状态，base64（内部）
- POST /kv_cache_events — 排空引擎的 KV 缓存事件队列（内部）

### 健康检查与服务器身份（5 个端点）
存活、就绪和我是谁。其中一个实际运行一次单 token 生成，这比大多数健康探针检查更强。
- GET /health — 就绪检查；如果引擎有致命错误则失败（运维）
- GET /health_generate — 通过执行最小真实生成进行健康检查（运维）
- GET /version — 正在运行的构建（公开）
- GET /server_info — 与路由相关的能力、块大小、渲染指纹（运维）
- GET /cluster_info — 集群拓扑，由前端上的协调器提供（运维）

### 嵌入与重排序（5 个端点）
仅编码服务器：将文本转换为向量，并针对查询对文档评分。多模态编码器复用聊天路径，但返回嵌入句柄而不是 token。
- POST /v1/embeddings — 嵌入字符串或预分词输入（公开）
- POST /v1/chat/completions — 在 MM_ENCODER 角色上，返回多模态嵌入句柄（公开）
- POST /rerank — 针对查询对文档评分（公开）
- POST /v1/rerank — 相同，Jina/Cohere 风格的版本化路径（公开）
- POST /v2/rerank — 相同，带 priority 字段的 v2 请求形状（公开）

### 集群存储（5 个端点）
一个微型 HTTP 键值存储，协调器和 worker 用它发布和发现集群状态。前端在集群模式下将这些代理到协调器，以便配置的公共 URI 保持有效。
- POST /set — 写入一个键（内部）
- GET /get — 读取一个键（内部）
- DELETE /delete — 删除一个键（内部）
- GET /expire — 使超过 TTL 的键过期（内部）
- GET /get_prefix — 按前缀列出键（内部）

### 引擎线协议契约，HTTP 之下（5 个操作）
protobuf 文件描述直接引擎 API——消息携带 HTTP 路由所转发的流式 token、终止错误、KV 会话和缓存事件。本次抓取中没有 `service` 块，所以这些是消息对隐含的操作。
- Generate (gRPC stream) — token、预填充就绪、结束原因、终止 EngineError（内部）
- Health — 就绪状态加上可选的适合角色的推理探测（内部）
- Abort — 取消一个请求、一个 KV 会话或所有内容（内部）
- GetKvEventSources — 订阅缓存事件的位置（内部）
- SubscribeKvEvents — 流式传输块存储/移除/清除事件（内部）

### 渲染与分词（3 个端点）
提示渲染和分词从生成中拆分出来，因此廉价的 CPU 进程可以渲染，GPU 进程可以执行。在 worker 上默认关闭，由环境标志控制。
- POST /v1/chat/completions/render — 将聊天消息渲染为提示 token id（公开，环境变量控制）
- POST /v1/completions/render — 将补全提示渲染为 token id（公开，环境变量控制）
- POST /_internal/tokenize — 使用服务器分词器编码字符串（内部）

### 时钟同步（2 个端点）
两个微小端点，存在是因为不同进程的性能指标必须共享一个时钟。前端使用 NTP 风格的最小延迟样本算法探测它们。
- GET /steady_clock_offset — 返回相隔 200 ms 的两个时间戳，用于往返估计（内部）
- POST /steady_clock_offset — 将测得的偏移应用于 worker 的稳定时钟（内部）

### 启动器转发（1 个端点组）
附加的前端进程不拥有集群范围的路由；它们通过 Unix socket 原样转发给启动器。
- FORWARDED_ROUTES（各种）— 启动器拥有的路径代理到启动器进程（内部）

---
## 导览

### 第 1 步 — 三种方言，一个引擎
入口层支持 OpenAI chat、legacy completions、Responses API 和 Anthropic Messages，并且为每种都提供一张 `/v1/models` 卡片。耐人寻味的是 Anthropic 层有多薄：它转换成 chat 请求，调用同一个处理器，再把结果转回去——包括针对流式响应的 SSE 重新封装。这个产品是一个引擎加适配器，而不是三个产品。

### 第 2 步 — 最大的功能不是文本
打开 visual-gen 路由器，端点数量就会骤增：图像生成与编辑，视频则获得完整的异步生命周期，包括列出、获取、内容与删除。最后这部分才是关键——其他所有路由都把请求当作一次性请求，但视频需要一个带可轮询状态的作业存储，完全就像一个构建系统。Diffusion 作为第二个产品被嫁接进同一个进程。

### 第 3 步 — 藏在 worker 里的批处理队列
回到文本侧，Anthropic 批处理端点是一个完整的小型作业系统：创建、带游标列出、获取、取消、删除，以及将结果下载为 NDJSON。它仅保存在内存中，代码里甚至有一条专门的错误消息，告诉你批处理在重启后不会保留。团队为处理批处理生命周期编写的代码超过了该批处理功能严格所需，这说明客户端确实在用它。

### 第 4 步 — 在这里渲染，在那里生成
渲染路由揭示了一种从“推理服务器”这个说法猜不到的分裂：一个仅用 CPU 的进程可以只挂载 `/v1/chat/completions/render` 和 `/v1/completions/render`，返回可直接运行的 token id，并让 GPU worker 执行它们，完全不需要模板逻辑。这就是把编译器/运行时分离应用到提示词上——而且存在一个 fingerprint 字段，使 worker 能判断它信任的渲染器是否就是正在与它通信的那个。

### 第 5 步 — 让整个集群保持诚实的管道
`/cluster_info` 和五个集群存储路由（`/set`、`/get`、`/delete`、`/expire`、`/get_prefix`）是一个手工编写的键值存储，用于 worker 发现。然后 `/steady_clock_offset` 本身就说明了问题：它取相隔 200 ms 的两个时间戳，丢弃慢样本，并拒绝应用一个它无法信任到 ±5 ms 的偏移量，因为来自不同主机的性能指标时间戳必须一致。这里存在一整套 NTP 实现，纯粹是为了让一张延迟图表对齐。

### 第 6 步 — 作为受管租户的 GPU
最后是管理接口：释放与恢复内存、更新权重、启动和停止 profile 窗口、请求内存报告，以及通过资源调控器调整准入。这些是签名请求是有原因的——它们可以在 GPU 运行中途将其挂起。这个功能组和整个 Anthropic 兼容层一样大，这一事实就是诚实的信号：这个产品由运维人员运行，而很大一部分工程工作都花在让他们无需重启就能操控它上。
## 操作流程

### 在发送流量前检查服务

**流程：** 在发送流量前检查服务  
**标题：** 开发者打开状态面板，查看模型是否已就绪。  
**副标题：** 4 条通道 · 4 个 HTTP GET · 加载指示器等待 Health。

```mermaid
flowchart LR
  Health --> Version --> Models --> Cluster
```

**通道 1 · Health。** 页面的第一个调用是分离式前端上的 `GET /health`。该处理程序向协调器询问集群是否已就绪，并且仅在就绪时返回 200；否则返回 503，以便 UI 继续等待。这是只读操作，也是加载指示器等待的通道。不会选择任何 worker，也不会有 KV cache 移动。

**通道 2 · Version。** 一旦健康检查通过，页面会请求 `GET /version` 并获取构建字符串。这是一个很小的身份检查，用于客户端报告 bug 时确认是哪个服务器构建做出的响应。它是只读操作，不会接触引擎。

**通道 3 · Models。** 模型选择器调用 `GET /v1/models`。在分离式前端上，这会向 context worker 请求所服务的模型卡，以便选择器显示正确的名称。它仍然是只读操作；不会创建生成请求。

**通道 4 · Cluster。** 最后，状态面板调用 `GET /cluster_info`。协调器返回其视角下的 context 和 generation workers，以便操作员查看两个池是否都存在。这是最后一次读取，并结束页面加载。

现在从只读检查切换到写操作密集的操作：用户发送提示词并等待生成的 token。

### 发送流式聊天消息

**流程：** 发送流式聊天消息  
**标题：** 用户输入提示词，并观看答案逐个 token 到达。  
**副标题：** 5 条通道 · 4 个事件 · 加载指示器先等待 Context，再等待 Generation。

```mermaid
flowchart LR
  Frontend --> Context --> Generation --> Stream
  Stream -.-> Metrics
```

**通道 1 · Frontend。** 浏览器向分离式服务器发送 `POST /v1/chat/completions`。包装层会验证请求体、检查请求的聊天模板权限、解析会话身份，并在接触任何 worker 之前启动请求指标。这是拥有客户端连接的通道，加载指示器从这里开始；它本身不生成文本。

**通道 2 · Context。** 协调器选择一个 context worker，服务会使用 `disaggregated_params.request_type=context_only` 调用该 worker 的 `POST /v1/chat/completions`。该 worker 渲染聊天模板、进行分词、运行 prefill，并写入提示词的 KV cache。它返回 prompt token id 和交接元数据，而不是最终答案；这是该操作中写操作密集的缓存构建部分。

**通道 3 · Generation。** 协调器随后使用 `generation_only` 参数调用 generation worker 的 `POST /v1/chat/completions`。该 worker 从 context 阶段拉取 KV cache，并开始解码 token，通过前端流式返回 SSE 块。这是加载指示器等待第一个可见 token 的通道，之后 UI 会随着块到达而更新。

**通道 4 · Stream。** 前端将 worker 的 SSE 流以 `text/event-stream` 转发给客户端。它会保留响应头直到第一个块，因此早期的 worker 错误会变成 HTTP 错误，而不是带有损坏响应体的 200。如果用户关闭标签页，转发会取消，上游请求会被中止。

**通道 5 · Metrics。** 在最后一个 token 之后，`RawRequestResponseHooks.on_resp_done` 会合并 context 和 generation 指标。性能指标写入器会追加一条 JSONL 记录，并更新 Prometheus 计数器和仪表。这在响应流结束后运行，因此不会阻塞用户。

下一个操作仍然是写操作，但它把 GPU 时间花在像素而不是 token 上。

### 生成图像并加载预览

**流程：** 生成图像并加载预览  
**标题：** 用户请求一张图像，然后浏览器获取生成完成的文件。  
**副标题：** 3 条通道 · 2 个 HTTP 调用 · 加载指示器先等待 Generate，再等待 Preview。

```mermaid
flowchart LR
  Request --> Generate
  Generate -.-> Preview
```

**通道 1 · Request。** 浏览器发送 `POST /v1/images/generations`，并携带提示词、尺寸、格式和响应格式。服务器会解析 VisualGen 参数，并在任何 GPU 工作开始前拒绝错误的客户端值。这是写操作入口，加载指示器从这里开始；只有参数有效时请求才会被接受。

**通道 2 · Generate。** visual-gen 引擎通过 `generator.generate_async` 运行扩散流水线，生成图像张量。服务器将其编码为 PNG、WebP 或 JPEG，或保存张量输出，然后返回包含 `b64_json` 或类似 `/v1/images/{image_id}/content?i=0` 的 URL 的 JSON。这是 GPU 密集的通道，用户等待它生成图像。

**通道 3 · Preview。** POST 响应返回后，浏览器会使用 `GET /v1/images/{image_id}/content?i=0` 访问该 URL。`get_image_content` 会在媒体存储目录中查找，并为匹配的文件返回 `FileResponse`。这是第二个 HTTP 调用，正是它让预览出现；它在生成响应之后运行。

这里写操作会作为批处理排队，因此用户创建工作后便可离开，而不必等待 token。

### 提交 Anthropic 批处理并收集结果

**流程：** 提交 Anthropic 批处理并收集结果  
**标题：** 用户上传许多 Messages 请求，然后轮询直到批处理完成。  
**副标题：** 4 条通道 · 3 个 HTTP 调用 · 加载指示器仅等待 Create。

```mermaid
flowchart LR
  Create -.-> Runner
  Create -.-> Poll
  Poll --> Results
```

**通道 1 · Create。** 客户端发送 `POST /v1/messages/batches`，并携带 Anthropic Messages 请求列表。`anthropic_create_batch` 会将批处理存储在内存中，并返回批处理 id 和处理状态。用户只需等待这个小的写操作；模型工作尚未完成。

**通道 2 · Runner。** 在 create 响应之后，`AnthropicBatchStore` 会通过 `_run_batched_message` 运行每个请求，该方法将 Anthropic 转换为 chat，并使用合成请求复用普通的 `openai_chat` 流水线。这意味着分词、渲染、生成和后处理的发生方式与正常聊天轮次完全相同，但没有活动的客户端 socket。这条通道是漫长的写操作密集部分；它在后台运行。

**通道 3 · Poll。** 客户端可以调用 `GET /v1/messages/batches/{batch_id}` 来读取 `processing_status`。当它显示 `ended` 时，工作已完成；在此之前，客户端应等待并再次轮询，而不是请求结果。这是只读状态检查，发生在 create 响应之后。

**通道 4 · Results。** 一旦结束，客户端会调用 `GET /v1/messages/batches/{batch_id}/results`。服务器返回按行分隔的 JSON，包含每个成功或出错的项目。这是交付已完成批处理的读取操作，在 create 响应之后和处理之后运行。

这一个仅限管理员：它可以释放和恢复 GPU 内存，因此位于请求签名之后。

### 暂停模型以进行维护

**流程：** 暂停模型以进行维护  
**标题：** 操作员释放 GPU 内存、检查后，再恢复服务。  
**副标题：** 4 条通道 · 3 个 HTTP 调用 · 加载指示器先等待 Release，再等待 Resume。

```mermaid
flowchart LR
  Auth --> Release
  Release -.-> Status
  Status --> Resume
```

**通道 1 · Auth。** 管理客户端发送 `POST /release_memory`，并携带运行时控制 API 密钥和已签名的请求头。`_require_runtime_control_auth` 会在处理程序运行前验证签名和重放缓存。错误的密钥或重放请求会得到 401，且不会触及内存。

**通道 2 · Release。** 处理程序调用生成器的 `release(tags)` 方法，可以直接在 AsyncLLM 上调用，也可以在阻塞式生成器的 worker 线程中调用。成功时返回 `{"status":"success"}`，模型的 GPU 内存已被暂停占用。这是操作员等待的管理写操作。

**通道 3 · Status。** 操作员再次使用运行时控制认证调用 `GET /memory_status`。生成器报告其当前内存状态，以便操作员在进行维护前确认暂停已生效。这是只读操作，发生在 release 响应返回之后。

**通道 4 · Resume。** 要恢复模型，操作员使用相同的认证调用 `POST /resume_memory`。处理程序调用 `resume(tags)`，并在内存恢复后返回成功。这是最终的管理写操作；只有在它完成后才会恢复服务。

最后，这个操作没有用户触发：它在分离式服务器启动期间触发，以便为指标对齐时钟。

### 启动时对齐 worker 时钟

**流程：** 启动时对齐 worker 时钟  
**标题：** 协调器在流量到达前测量每个 worker 的时钟偏移。  
**副标题：** 3 条通道 · 重复 2 个端点 · 无用户等待。

```mermaid
flowchart LR
  Startup --> Probe
  Probe -.-> Apply
```

**通道 1 · Startup。** 当分离式服务器准备 context 或 generation worker 时，`_sync_server_clock` 会向该 worker 打开一个 aiohttp 会话。没有浏览器或 API 客户端参与；这是协调器在启动时进行握手。它在 worker 被视为可接受请求之前运行。

**通道 2 · Probe。** 协调器在 worker 上调用 `GET /steady_clock_offset`。worker 记录 `receive_ts`，休眠 0.2 秒，记录 `transmit_ts`，并返回两者，以便协调器使用 NTP 公式计算延迟和偏移。它会重复一次预热加上最多五次探测，并保留延迟最小的样本。这条通道对 worker 是只读的，并在每次探测响应后运行。

**通道 3 · Apply。** 协调器使用取反后的最佳偏移调用 `POST /steady_clock_offset`。worker 将其存储在 `AdjustedSteadyClock` 中，并在多前端模式下将其发布给已连接的前端。这个写操作使性能指标时间戳可跨机器比较；它在探测响应之后运行，并且没有用户等待它。如果即使最佳往返时间也太慢，协调器会记录警告并跳过调整。
## 端点序列

**Endpoint:** `GET /v1/models`
**标题：** 模型选择器询问前端已加载哪个模型，而前端借用 worker 的答案。
**副标题：** 5 个参与者，8 条消息。

```mermaid
sequenceDiagram
    participant C as Client
    participant F as Disagg Frontend
    participant S as Disagg Service
    participant R as Context Router
    participant W as Context Worker

    C->>F: GET /v1/models
    F->>S: get_model
    S->>R: pick a ready context worker
    R-->>S: worker address
    S->>W: GET /v1/models
    W-->>S: model card JSON
    S-->>F: ModelCard object
    F-->>C: 200 with model list
    Note over C,W: no async fan-out — the answer ends the request
```

### 消息

1. **Client -> Disagg Frontend**: GET /v1/models 到达 OpenAI 兼容路由（openai_disagg_server.py:register_routes）
2. **Disagg Frontend -> Disagg Service**: get_model 委托给分离式服务（openai_disagg_server.py:get_model）
3. **Disagg Service -> Context Router**: 请求一个当前已就绪的上下文 worker（openai_disagg_server.py:_service.get_model）
4. **Context Router -> Disagg Service**: 所选 worker 的地址返回（openai_disagg_server.py:_service.get_model）
5. **Disagg Service -> Context Worker**: 通过 HTTP 将 GET /v1/models 转发给该 worker（openai_disagg_server.py:_service.get_model）
6. **Context Worker -> Disagg Service**: 该 worker 的 model card JSON（openai_disagg_server.py:_service.get_model）
7. **Disagg Service -> Disagg Frontend**: 前端可序列化的 ModelCard 对象（openai_disagg_server.py:get_model）
8. **Disagg Frontend -> Client**: 200 及模型列表——或者当尚无 worker 就绪时返回 503，或者返回 worker 自身状态及其未包装的消息（openai_disagg_server.py:get_model）

### 描述

此调用完全同步：客户端等待前端向上下文 worker 询问已加载哪个模型，返回客户端的箭头就是终点——其后没有任何内容运行。如果尚不存在上下文 worker，前端返回 503，以便选择器可以重试；worker 的拒绝会连同其状态和内部消息一起传回，而不是传回 worker 的 URL。

### 关键要点

读穿透代理：前端不保留模型卡的副本，而是借用 worker 的模型卡——始终是最新的，但缺失或缓慢的上下文 worker 会把页面加载变成 503 或停滞，且没有后台重试来挽救。