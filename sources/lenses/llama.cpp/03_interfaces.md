# 接口 — llama.cpp

llama.cpp server —— 令人意外的是，API 的最大部分并不是文本生成；而是模型生命周期控制台和多协议网关。

llama.cpp 是一个 C/C++ LLM 推理栈，其 server API 与其说是文本生成门面，不如说是包裹在多协议网关中的模型生命周期控制台。在九个功能组中，端点最大的一部分处理模型获取、状态和控制，生成路由则与下载和管理界面并列；图中所示的 `POST /models/download` 是最清楚的迹象，表明制品管理是 API 的一部分，而不是事后补充。端点带有 public、user 和 admin 访问标签，这使得控制台模型在路由层面可见。
## 功能菜单

### 模型生命周期与目录（8 个端点）
运维人员使用这个区域查看存在哪些模型、观察下载/加载过程，并在磁盘和内存之间移动模型。它是整个接口面中最大的集群，这说明该服务器是为托管和管理模型而构建的，而不仅仅是回答一个聊天请求。
- GET /models — 详细模型目录与状态（用户）
- GET /v1/models — OpenAI 兼容模型列表（用户）
- GET /models/sse — 实时下载/加载进度流（用户）
- POST /models/load — 将模型加载到内存（管理员）
- POST /models/unload — 卸载模型（管理员）
- POST /models/download — 通过 URL/名称下载模型（管理员）
- POST /models/upload — 上传模型文件（管理员）
- POST /models/delete — 删除模型文件（管理员）

### 聊天与文本生成（6 个端点）
这是工作台：普通补全、聊天、中间填充以及 OpenAI Responses 格式的请求都会命中同一个已加载模型。原生路径和兼容路径并排存在，因为不同客户端使用不同的方言。
- POST /completion — 原生文本补全（用户）
- POST /v1/completions — OpenAI 兼容文本补全（用户）
- POST /chat/completions — 原生聊天（用户）
- POST /v1/chat/completions — OpenAI 兼容聊天；接受 `X-Conversation-Id`（用户）
- POST /v1/responses — OpenAI Responses 兼容聊天（用户）
- POST /infill — 中间填充代码补全（用户）

### 服务器运维与可观测性（6 个端点）
这些是运行中服务器的仪表和操纵杆：健康检查、模型属性、Prometheus 指标，以及用于缓存/保存状态的槽位控制。即使同一个 API key 也能解锁推理，它们仍然是面向运维人员的。
- GET /health — 存活检查（公开）
- GET /v1/health — OpenAI 风格存活检查（公开）
- GET /props — 服务器和模型属性（用户）
- GET /metrics — Prometheus 指标（管理员）
- GET /slots — 列出生成槽位（管理员）
- POST /slots/{id_slot} — 保存/恢复/擦除一个槽位（管理员）

### UI 与静态资源（5 个端点）
服务器可以提供自己的浏览器 UI，以及用于防止旧 Service Worker 固定住过期构建的小型脚本。这些端点是公开的，因为页面必须在任何人输入 API key 之前加载。
- GET / — 内嵌 UI 索引（公开）
- GET /index.html — 内嵌 UI 索引（公开）
- GET /{asset} — 来自构建表的内嵌 UI 资源（公开）
- GET /sw.js — Service Worker 更新/移除兼容层（公开）
- GET /service-worker.js — Service Worker 更新/移除兼容层（公开）

### 嵌入与重排序（4 个端点）
同一个模型可以将文本转换为用于搜索的向量，并针对查询为文档打分。原生路径和 OpenAI/Cohere 风格路径都已暴露，因此检索应用无需翻译层即可接入。
- POST /embeddings — 原生嵌入（用户）
- POST /v1/embeddings — OpenAI 兼容嵌入（用户）
- POST /rerank — 原生重排序/文档打分（用户）
- POST /v1/rerank — OpenAI/Cohere 风格重排序（用户）

### 对话记忆（3 个端点）
当聊天携带 `X-Conversation-Id` 时，服务器可以将该线程保存在自己一侧，以便客户端之后获取或删除它。路径解码器的存在是为了让包含 `::` 这类字符的 ID 在传输过程中保留下来。
- GET /v1/conversations — 列出已存储的对话（用户）
- GET /v1/conversations/{id} — 读取已存储的对话（用户）
- DELETE /v1/conversations/{id} — 删除已存储的对话（用户）

### 提示词与 token 工具（3 个端点）
客户端使用这些端点统计 token 数量、将 token 还原为文本，并在发送请求前渲染模型的聊天模板。它们是 API 的量杯和搅拌碗。
- POST /tokenize — 将文本 token 化（用户）
- POST /detokenize — 将 token ID 还原为文本（用户）
- POST /apply-template — 渲染聊天模板（用户）

### Anthropic 兼容性（2 个端点）
Anthropic 风格客户端可以使用自己的 Messages 格式和 `x-api-key` 请求头，而不是 OpenAI 的。这是通往同一聊天引擎的第二扇前门。
- POST /v1/messages — Anthropic Messages 兼容聊天（用户）
- POST /v1/messages/count_tokens — Anthropic 风格 token 计数（用户）

### GCP Vertex 兼容性（2 个端点）
对于 Google Cloud Vertex AI 部署，服务器可以暴露一个健康检查别名，以及一个批量预测端点，将实例分发到内部处理程序。这是一个部署适配器，而不是一个单独的模型。
- GET {AIP_HEALTH_ROUTE} — GCP 健康检查别名，默认使用常规健康检查路由（公开）
- POST {AIP_PREDICT_ROUTE} — GCP 批量预测包装器，默认 `/predict`（用户）
## 导览

### 步骤 1 — 模型货架是最大的房间
最大的集群不是聊天；而是货架：列出、流式传输、下载、上传、加载、卸载、删除。这让服务器感觉像一个小型权重应用商店，而聊天端点只是可从中运行的应用之一。

### 步骤 2 — 文本工坊有好几扇前门
在这些模型控制背后，是实际的文本工坊：原生补全/聊天、OpenAI chat/completions/responses、Anthropic messages，以及 fill-in-the-middle。同一个引擎被包装成不同方言，因此现有客户端无需重写代码即可接入。

### 步骤 3 — 服务器会记住对话线程
当请求携带 `X-Conversation-Id` 时，服务器可以在自己这一侧保留会话；之后客户端可以列出、读取或删除它。路径解码器是一个小小的提示：ID 被视为真实键，而不是一次性标签。

### 步骤 4 — 同一个模型变成搜索工具
嵌入和重排序将生成转变为检索：向量用于查找内容，分数用于排序。原生路由与 OpenAI/Cohere 风格的路由并排存在，这正是搜索团队和应用团队使用不同 SDK 时会做的事。

### 步骤 5 — 运维面板内置于产品中
最后，健康检查、Prometheus 指标、槽位控制和嵌入式 UI 表明，这个产品是要就地运行和更新的。甚至 service-worker 垫片的存在，也是为了防止升级后缓存的旧 UI 误导你。
## 操作流程

### 打开 Web UI 并查看已加载的内容

**流程：** 打开 Web UI 并查看已加载的内容
**标题：** 一位好奇的用户在浏览器中打开 llama-server，并查看哪个模型已准备好聊天。
**副标题：** 5 条泳道，9 次端点调用；当 Slots 返回时，页面的加载遮罩会清除。

```mermaid
flowchart LR
Assets --> Health --> Catalog --> Props --> Slots
```

**泳道 1 · Assets。** 浏览器首先请求页面外壳。`GET /`（及其孪生路由 `GET /index.html`）返回内嵌 UI，并带有 `no-cache` 头；带哈希的 JavaScript 和 CSS 包通过 `GET /<asset-name>` 返回，并标记为 immutable，因此下一次访问会即时完成。这条泳道只是把框架放到屏幕上；这里不会发生任何模型工作。Service worker 也可能检查 `GET /service-worker.js`，但页面仍显示 "loading"，因为应用还没有与模型通信。

**泳道 2 · Health。** 外壳会立即询问服务器是否已唤醒。`GET /health` 和 `GET /v1/health` 在模型完成加载后返回 `{"status":"ok"}`，而在仍在预热时返回 `503` 和 "Loading model"。这些路由被有意设计为公开路由，不受 API key 检查约束，因此没有凭据的浏览器仍能渲染 "still loading" 横幅。这条泳道决定页面其余部分是否被允许尝试。

**泳道 3 · Catalog。** 在服务器健康时，UI 会询问菜单上有什么。`GET /v1/models`（以及较旧的 `GET /models`）返回模型 id 和元数据，用于填充标题栏和模型选择器。这条泳道才是用户的加载指示器实际等待的泳道，因为没有模型就没有东西可以聊天。它是只读且廉价的——一次查找，而不是一次生成。

**泳道 4 · Props。** 为了配置输入区，页面通过 `GET /props` 读取服务器范围的设置。响应包含聊天模板、默认生成参数、上下文大小和槽位数量——启动标志的只读镜像。不会修改任何内容，在每次页面加载时调用它也没问题。正是它让发送按钮的行为与服务器一致。

**泳道 5 · Slots。** 最后，UI 通过 `GET /slots` 检查容量，它列出每个并行解码槽位及其状态、当前提示和 token 计数器。如果每个槽位都忙，输入区会显示队列提示，而不是假装可以立即回答。此响应之后不会运行任何内容——页面已完全绘制，一旦最后一次读取返回，加载指示器就会消失。

---

一次只读页面加载是一种操作；现在看相反的情况：一个用户实际写下内容并期望得到 token 返回。

### 发送聊天消息并观看其流式输出

**流程：** 发送聊天消息并观看其流式输出
**标题：** 用户输入一个问题，点击发送，并在答案逐 token 出现时阅读它。
**副标题：** 5 条泳道，6 个事件；用户的第一个 token 等待 Stream。

```mermaid
flowchart LR
Chat --> Context --> Stream
Stream -.-> Memory
Stream -.-> Metrics
```

**泳道 1 · Chat。** 这是写入。`POST /v1/chat/completions` 携带整个消息数组、模型名称和 `"stream": true`。处理器验证 JSON，应用聊天模板，并把任务停放到一个空闲槽位上。下游的一切都是围绕这一次调用的簿记工作。

**泳道 2 · Context。** 在第一个 token 之前，服务器会检查提示是否放得下。它读取 `GET /props` 获取上下文大小，并在内部运行分词器（与 `POST /tokenize` 暴露的工作相同），如果溢出则截断或拒绝请求。用户从不会看到这条泳道，但它决定答案究竟能否开始。这里的失败是干净的 `400`，而不是中途死掉的流。

**泳道 3 · Stream。** 答案不是一个响应，而是许多个。端点切换到 `text/event-stream`，服务器将每个 token 作为 `data: {...}` 块推送，直到发送 `data: [DONE]`。这条泳道就是加载指示器等待的泳道——它在第一个块到达时解除阻塞，然后让光标在其余部分持续闪烁。与这次跟踪中的其他所有调用不同，连接会保持打开数秒或数分钟。

**泳道 4 · Memory。** 在最后一个 token 之后，如果启用了对话记忆，这一轮会被持久化。全新线程通过 `POST /v1/conversations` 打开，或者现有线程通过 `PATCH /v1/conversations/{id}` 追加。它在响应返回后运行，因此用户已经读完答案；这里的失败会丢失历史，但绝不会丢失回复。这正是将其置于关键路径之外的全部意义。

**泳道 5 · Metrics。** 同样在响应之后，服务器更新其计数器——提示 token、预测 token、首个 token 时间——之后 `GET /metrics` 会将这些暴露给 Prometheus。在此流程内部没有人调用它；它是安静的泳道，使下一次监控抓取变得有意义。

---

现在看一个没有人做出的操作：一个按定时器触发的计划检查器，无论是否有人在服务器附近。

### 正常运行时间监控器按定时器扫描服务器

**流程：** 正常运行时间监控器按定时器扫描服务器
**标题：** 一个监控代理以固定间隔轮询 health、catalog 和 metrics，循环中没有用户参与。
**副标题：** 4 条泳道，6 次端点调用；没有任何人在等待其中任何内容。

```mermaid
flowchart LR
Health --> Catalog --> Metrics --> Props
```

**泳道 1 · Health。** 探针以 `GET /health` 和 `GET /v1/health` 开始，这是两个公开的存活路由。`200` 表示模型已完成加载；`503` 和 "Loading model" 表示进程已启动但尚未提供服务。因为这些路径跳过 API key 检查，监控器不需要密钥就能区分 "alive" 和 "ready"。

**泳道 2 · Catalog。** 每隔几个周期，监控器会确认预期模型仍是已加载的那个。`GET /v1/models`（或旧版 `GET /models`）返回 id 和元数据；如果 id 发生变化，仪表盘会标记模型切换。这是一次读取，因此可以安全地对活动服务器运行，而不会扰动任何一个 token。

**泳道 3 · Metrics。** 真正的载荷是数字。`GET /metrics` 返回 Prometheus 文本，暴露请求计数、token 吞吐量、槽位占用率和首个 token 时间直方图。抓取器会存储它们；不会触发任何 LLM 工作，但抓取本身就是仪表盘关注的心跳。

**泳道 4 · Props。** 扫描偶尔还会读取 `GET /props`，以检查上下文长度、聊天模板和槽位数量，这样无需重启任何东西就能注意到配置变更。这里在响应之后不会运行任何内容，因为没有用户响应——定时器只是重新武装，循环再次开始。

---

还有一种操作形态：操作员做普通用户不能做的事情。

### 操作员删除已存储的对话

**流程：** 操作员删除已存储的对话
**标题：** 操作员移除一个对话的已存储记忆，使其不再在未来的提示中被重放。
**副标题：** 4 条泳道，3 次端点调用；操作员等待 Delete。

```mermaid
flowchart LR
Gate --> List --> Delete
Delete -.-> Metrics
```

**泳道 1 · Gate。** 在请求通过预路由中间件之前，没有任何内容会到达处理器。操作员发送 `Authorization: Bearer <key>`（或 `X-Api-Key`），服务器将其与配置的密钥列表进行比较。`GET /v1/conversations` 和 `DELETE /v1/conversations/{id}` 不是公开路由，因此缺少密钥会在这里得到 `401` JSON 错误，并且永远不会触及记忆。这正是该流程仅限管理员、而不是任何浏览器标签页都能做的事情的原因。

**泳道 2 · List。** 操作员首先找到目标。`GET /v1/conversations` 返回此服务器上已存储的线程，`GET /v1/conversations/{id}` 返回一个线程的轮次和元数据。两者都是读取；第二个是确认步骤，因为删除无法撤销。

**泳道 3 · Delete。** 实际的写入。`DELETE /v1/conversations/{id}` 移除线程并返回 `200` 或 `204`。这是操作员等待的泳道；当它返回时，该对话已从未来提示中消失。不存在部分状态——要么 id 存在并被移除，要么路由返回 `404`。

**泳道 4 · Metrics。** 响应之后，服务器的计数器发生变化：少一个对话，多一次删除，而 `GET /metrics` 导出的审计轨迹现在会反映这一点。没有最终用户看到这件事发生；下一个尝试重放该线程的人只会发现它不见了。这是事后泳道，使删除可被观察，同时又不暴露它。

---

最后，一种不同类型的请求：一个为另一套 API 构建的客户端，在入口处被翻译。

### 一个 Claude 风格的客户端发送消息

**流程：** 一个 Claude 风格的客户端发送消息
**标题：** 一个 Anthropic SDK 向兼容路由发起 POST，并以自己的形态收到答案。
**副标题：** 4 条泳道，4 个事件；客户端等待 Stream。

```mermaid
flowchart LR
Messages --> Chat --> Stream
Stream -.-> Memory
```

**泳道 1 · Messages。** 客户端说的是 Anthropic，而不是 OpenAI。`POST /v1/messages` 接受 Claude schema 中的 `model`、`max_tokens`、`system` 和 `messages`，并使用 `x-api-key` 进行认证。处理器是翻译器，而不是生成器：它验证 Anthropic 形态，并将其重写为内部聊天格式。

**泳道 2 · Chat。** 翻译后的请求被分派到正常的生成路径——也就是 `POST /v1/chat/completions` 背后的同一套机制。模型别名会被映射，使 Claude 模型名称解析为已加载的 GGUF，聊天模板的应用方式与原生浏览器请求完全相同。从这里开始，服务器的行为就如同用户在內置 UI 中输入了一样。

**泳道 3 · Stream。** 答案以 Anthropic 形态的 SSE 事件返回：`message_start`、一串 `content_block_delta` 块，然后是 `message_stop`。这是客户端的加载指示器等待的泳道，兼容层会重新划分块边界，以便未经修改的 Anthropic SDK 能够解析它们。对客户端来说，看起来像是 Claude 回答了；对服务器来说，是同一个槽位在做同样的工作。

**泳道 4 · Memory。** 在最后一个事件之后，如果对话记忆已开启，这一轮会通过 `POST /v1/conversations` 或 `PATCH /v1/conversations/{id}` 保存——与原生 UI 使用的是同一个存储。它在响应之后运行，因此慢磁盘永远不会延迟答案。这也意味着 Claude 风格的客户端和浏览器客户端会看到相同的历史，这正是把翻译放在边缘、而不是分叉生成路径的安静回报。
## 端点序列

**端点：** `GET /`
**标题：** 浏览器请求页面外壳，并从内存中获取它。
**副标题：** 4 个参与者，10 条消息。

```mermaid
sequenceDiagram
    participant B as Browser
    participant HS as HTTP Server
    participant MW as Middleware
    participant AS as Embedded UI Assets

    B->>HS: GET /
    HS->>MW: run pre-routing checks
    MW->>MW: set CORS and check origin
    MW->>MW: allow frontend while model loads
    MW->>MW: skip API key for UI asset
    MW->>HS: continue to route
    HS->>HS: check Accept-Encoding for gzip
    HS->>AS: find index.html
    AS->>HS: asset bytes and ETag
    HS->>B: 200 index.html or 304 Not Modified
    Note over B,HS: no async fan-out after this response
```

### 消息

1. **浏览器 -> HTTP 服务器**：GET / (server-http.cpp:566)
2. **HTTP 服务器 -> 中间件**：运行预路由处理器 (server-http.cpp:424)
3. **中间件 -> 中间件**：设置 CORS 头并检查来源 (server-http.cpp:440, 456)
4. **中间件 -> 中间件**：在模型加载期间允许前端资源 (server-http.cpp:394, 396)
5. **中间件 -> 中间件**：对公共 UI 路径跳过 API key (server-http.cpp:354)
6. **中间件 -> HTTP 服务器**：返回 Unhandled 并继续路由 (server-http.cpp:479)
7. **HTTP 服务器 -> HTTP 服务器**：检查 Accept-Encoding 是否支持 gzip (server-http.cpp:504)
8. **HTTP 服务器 -> 内嵌 UI 资源**：查找 index.html (server-http.cpp:531)
9. **内嵌 UI 资源 -> HTTP 服务器**：资源字节和 ETag (server-http.cpp:533)
10. **HTTP 服务器 -> 浏览器**：200 index.html 或 304 Not Modified，并带有 no-cache 和隔离标头 (server-http.cpp:534, 543, 544)

### 描述
此端点完全同步：浏览器会等待，而中间件即使在模型加载期间也放行 UI，并且 HTTP 服务器从内存返回内嵌的 `index.html`。对应的 `GET /index.html` 使用相同的处理器；响应之后没有数据库写入或后台扇出。

### 要点
从内存提供页面外壳并用 ETag 重新验证，因此用户能快速看到加载屏幕；代价是该端点不执行模型工作，所以加载指示器仍要等待 `/health` 和 `/slots`。