# 接口 — Ollama

Ollama —— 令人意外的是，最大的接口面是内部 runner 管道以及兼容性垫片，而不是核心的 generate/chat 调用；这里没有管理员层。

Ollama 是一个本地 LLM 运行时和 HTTP 服务器，其 API 覆盖模型生命周期操作和推理；代码库暴露了七个功能组，而不是一个干净、仅核心的接口面。最大的组是内部 runner 管道以及兼容性垫片，而 generate/chat 调用相对较小，并且没有管理员层。支撑本页的端点细节是 POST /api/pull，逐条消息展示，因为它代表了重度依赖管道设施的路径。
## 功能菜单

### 本地运行器 API（13 个端点）
该守护进程会启动一个很小的回环 HTTP 服务，实际执行加载、分词、生成、嵌入、语音合成和决策评分。它镜像了一些公开路径，但只能从本地 Ollama 进程访问。
- POST /v1/score — 对决策提示进行评分（公开：仅回环）
- GET /v1/status — 运行器状态和内存/上下文信息（公开：仅回环）
- GET /v1/models — 运行器模型健康/列表（公开：仅回环）
- POST /v1/models — 加载模型（公开：仅回环）
- DELETE /v1/models — 卸载/清理占位（公开：仅回环）
- POST /v1/completions — 内部补全流（公开：仅回环）
- POST /v1/tokenize — 对文本分词（公开：仅回环）
- POST /v1/detokenize — 对 token 反分词（公开：仅回环）
- POST /v1/embeddings — 内部嵌入（公开：仅回环）
- POST /v1/audio/speech — 内部语音合成（公开：仅回环）
- GET /health — 重定向到 /v1/status（公开：仅回环）
- POST /load — 重定向到 /v1/models（公开：仅回环）
- POST /completion — 重定向到 /v1/completions（公开：仅回环）

### OpenAI 与 Anthropic 兼容性（11 个端点）
Ollama 可以套用其他厂商的 API 形态，因此现有工具几乎无需或完全无需修改代码即可指向它。聊天、补全、响应、音频和 Anthropic 消息都位于这里。
- POST /v1/chat/completions — OpenAI 聊天补全（公开；云模型需要已登录用户）
- POST /v1/completions — OpenAI 文本补全（公开；云模型需要已登录用户）
- POST /v1/embeddings — OpenAI 嵌入（公开；云模型需要已登录用户）
- GET /v1/models — OpenAI 模型列表（公开）
- GET /v1/models/:model — 检索单个模型（公开；云模型详情需要已登录用户）
- POST /v1/responses — OpenAI Responses API（公开；云模型需要已登录用户）
- POST /v1/responses/compact — 压缩 Responses 会话（公开；云模型需要已登录用户）
- POST /v1/audio/transcriptions — 转录音频（公开；云模型需要已登录用户）
- POST /v1/audio/translations — 翻译音频（公开；云模型需要已登录用户）
- POST /v1/audio/speech — 合成语音（公开）
- POST /v1/messages — Anthropic Messages API（公开；云模型需要已登录用户）

### 模型库与创建（10 个端点）
这是包管理器和构建侧：拉取、推送、列出、检查、复制、删除、创建以及上传/检查 blob。用户将模型视为可安装的工件，而不仅仅是运行中的进程。
- POST /api/pull — 下载模型（公开；私有注册表需要已登录用户）
- POST /api/push — 上传模型（已登录用户）
- HEAD /api/tags — 列出本地模型，仅标头（公开）
- GET /api/tags — 列出本地模型（公开）
- POST /api/show — 显示模型详情（公开；云详情需要已登录用户）
- DELETE /api/delete — 删除本地模型（公开）
- POST /api/copy — 复制本地模型（公开）
- POST /api/create — 创建/导入模型（公开）
- POST /api/blobs/:digest — 上传 blob（公开）
- HEAD /api/blobs/:digest — 检查 blob 是否存在（公开）

### 账户与云服务（8 个端点）
一个小型已登录控制平面处理身份、余额、用量、退出登录、Web 工具和推荐。它按设计是混合式的：本地推理，云账户状态。
- POST /api/me — 我是谁（已登录用户）
- GET /api/balance — 账户余额（已登录用户）
- GET /api/usage — 账户用量（已登录用户）
- POST /api/signout — 将服务器退出登录（已登录用户）
- DELETE /api/user/keys/:encodedKey — 已弃用的密钥移除/退出登录（已登录用户）
- POST /api/experimental/web_search — 代理 Web 搜索（已登录用户）
- POST /api/experimental/web_fetch — 代理 Web 获取（已登录用户）
- GET /api/experimental/model-recommendations — 模型推荐（公开）

### 原生推理与嵌入（6 个端点）
Ollama 自身的请求形态很紧凑：生成、聊天、嵌入、旧版嵌入、列出运行中的模型以及 System One 评分。这是剥离兼容层后的核心产品界面。
- GET /api/ps — 列出运行中的模型（公开）
- POST /api/generate — 生成文本（公开；云模型需要已登录用户）
- POST /api/chat — 与模型聊天（公开；云模型需要已登录用户）
- POST /api/embed — 批量/多模态嵌入（公开；云模型需要已登录用户）
- POST /api/embeddings — 旧版单条嵌入（公开；云模型需要已登录用户）
- POST /v1/systemone — System One 决策评分（公开）

### 服务器健康与诊断（5 个端点）
小型公开探测用于回答“它正在运行吗？”和“这是什么版本/状态？”而无需接触模型或账户。
- HEAD / — 健康检查（公开）
- GET / — 健康检查（公开）
- HEAD /api/version — 版本检查（公开）
- GET /api/version — 版本检查（公开）
- GET /api/status — 云禁用状态（公开）

### Codex 桌面桥接（1 个端点）
一个兜底路由让同一个 Ollama 监听器代理 Codex 桌面流量。这是一个小赌注：编码智能体用户将通过 IDE 而不是聊天窗口到来。
- ANY {proxy.CodexDesktopPathPrefix}/*path — Codex 桌面代理（公开；按需上游认证）
## 导览

### 第 1 步 — 即插即用的伪装
面向用户的最大一类是兼容性：OpenAI chat、completions、responses、audio 和 Anthropic messages。这意味着 Ollama 给人的第一印象常常是另一家厂商的 API 形态，因此现有工具几乎无需或完全无需修改代码即可指向它。

### 第 2 步 — 引擎有自己的钥匙孔
窥探公共守护进程下面的一层，你会发现 runner 的 loopback API。它加载模型、分词、生成、嵌入、发声，并对决策评分，但只有本地的 Ollama 进程能够访问它；它是引擎舱，而不是展厅。

### 第 3 步 — 模型表现得像可安装的制品
因为 runner 只执行库所安装的内容，下一个接口面是包管理器：pull、push、list、show、copy、delete、create 以及 blob upload/check。正是在这里，Ollama 感觉不像聊天应用，而更像模型文件的容器注册表。

### 第 4 步 — 云账户是一个小型控制平面
本地库通过少量 sign-in、balance、usage 和 sign-out 路由与云账户关联，外加 web search/fetch 和 recommendations。这里没有管理员层级；账户控制是用户作用域的，这适合一个附带云账户的本地优先工具。

### 第 5 步 — 原生动词出奇地精简
经过所有这些管线之后，Ollama 自己的推理接口面只有六个路由：generate、chat、embed、legacy embeddings、list running models 和 System One decision scoring。规模之小就是线索：团队更多投入于融入其他生态系统，而不是发明新的请求形态。

### 第 6 步 — 一个路由押注于编码代理
最后的边缘是一个单一的 catch-all Codex desktop proxy，让同一个监听器充当编码代理流量的桥梁。这是一个单路由押注：Ollama 一些最重要的用户将通过 IDE 或代理到来，而不是聊天窗口。
## 操作流

### 在运行前检查已安装的模型
**流程：** 在运行前检查已安装的模型  
**标题：** 用户打开模型库并阅读某个模型的卡片。  
**副标题：** 3 条泳道，3 个事件，用户等待 Details。

```mermaid
flowchart LR
Tags --> Processes --> Details
```

**泳道 1 · Tags。** 应用首先通过 `GET /api/tags` 询问本地服务器安装了哪些内容。这个只读调用会返回模型名称、大小、摘要值和时间戳，用于模型库网格。不会加载任何内容，磁盘上也不会有任何变化。

**泳道 2 · Processes。** 如果屏幕显示“当前已加载”徽章，它会随后调用 `GET /api/ps`。这会读取调度器当前已加载的 runner 及其过期时间。它仍然是只读的；它只回答“这个模型是否已经预热？”

**泳道 3 · Details。** 用户点击某个模型卡片，因此应用会带上模型名称发送 `POST /api/show`。尽管方法是 POST，这仍然是一次读取：服务器打开 manifest，读取 config 层和 template 层，并返回能力、参数和许可证。加载指示器在这里停止，用户等待 Details。

### 从 Modelfile 创建自定义模型
**流程：** 从 Modelfile 创建自定义模型  
**标题：** 用户构建一个具名模型，并观察上传和 manifest 进度。  
**副标题：** 5 条泳道，每个文件一次检查和上传，再加上创建和刷新，用户等待 Stream。

```mermaid
flowchart LR
Check --> Upload --> Manifest --> Stream
Stream -.-> Refresh
```

**泳道 1 · Check。** 这个写操作密集的流程与浏览不同：用户正在更改模型存储。客户端读取 Modelfile，对每个引用的文件计算哈希，并通过 `HEAD /api/blobs/:digest` 询问服务器每个 blob 是否已经存在。如果服务器已经有这些字节，客户端可以跳过该文件的上传。

**泳道 2 · Upload。** 对于每个缺失的 blob，客户端会通过 `POST /api/blobs/:digest` 发送字节。服务器会对收到的内容计算哈希，并拒绝不匹配的情况，因此 digest 是客户端与服务器之间的契约。这是繁重的部分：大型模型文件在这里通过网络传输。

**泳道 3 · Manifest。** 一旦 blobs 存在，客户端会带上模型名称、文件映射、template、system prompt 和 parameters 调用 `POST /api/create`。服务器验证请求，写入 config 层，写入 manifest，并在允许时清理旧的未引用 blob。具名模型就是在这里真正进入本地模型库。

**泳道 4 · Stream。** 同一个 `POST /api/create` 请求会保持响应打开，作为 NDJSON 进度流。用户会看到诸如 “parsing GGUF”、“writing manifest”，以及最后的 “success” 等状态行。加载指示器与这条 Stream 泳道绑定。

**泳道 5 · Refresh。** 在最后的 success 行关闭流之后，客户端使用 `GET /api/tags` 刷新模型库。这个读取发生在响应返回之后，这就是图中使用虚线箭头的原因。新模型现在会出现在列表中。

### 从 OpenAI 兼容客户端与本地模型聊天
**流程：** 从 OpenAI 兼容客户端与本地模型聊天  
**标题：** 用户发送一条消息，并观察 token 到达聊天窗口。  
**副标题：** 5 条泳道，3 次端点调用，外加一个分块流，用户等待 Stream。

```mermaid
flowchart LR
Client --> Compat --> Chat --> Runner --> Stream
```

**泳道 1 · Client。** 这个推理流程不同于只读流程和写操作密集的流程：用户现在请求生成文本。客户端发送 `POST /v1/chat/completions`，带上模型名称、messages，并开启 streaming。用户会看到一个思考中的指示器，而不是已经完成的答案。

**泳道 2 · Compat。** OpenAI 兼容中间件接受 OpenAI 形态的请求，并将其转换为 Ollama 的内部聊天路径。它还会在允许本地路径继续之前，检查这是否是一个云端请求。对于本地模型，请求会继续交给普通的聊天处理器。

**泳道 3 · Chat。** 聊天处理器解析模型，检查 tools 或 thinking 等能力，并构建消息列表。它向调度器请求一个可以服务该模型的 runner。调度器要么复用已预热的 runner，要么启动一个。

**泳道 4 · Runner。** 本地 runner 执行模型工作。聊天路径使用 `POST /v1/tokenize` 对提示词进行分词，然后通过 `POST /v1/completions` 请求 MLX runner 进行生成。runner 会在生成分块产生时将其流式返回。

**泳道 5 · Stream。** 服务器将这些分块封装为流式响应，客户端会逐 token 渲染它们。用户等待 Stream：正是这条泳道让答案实时出现。当模型标记为完成时，响应关闭，聊天窗口稳定下来。

### 每夜健康探针检查服务器
**流程：** 每夜健康探针检查服务器  
**标题：** 自动化监控会验证服务器、版本、云状态和已加载的 runner。  
**副标题：** 4 条泳道，4 个事件，探针等待 Runner；无人等待。

```mermaid
flowchart LR
Reach --> Version --> Cloud --> Runner
```

**泳道 1 · Reach。** 这个流程键盘前没有人：定时监控触发，并以低成本的可达性检查开始。`HEAD /` 返回 200 和纯文本 “Ollama is running”，且没有响应体。如果这一步失败，探针可以提前停止并发出警报。

**泳道 2 · Version。** 接下来，监控使用 `GET /api/version` 询问哪个服务器构建正在运行。它会返回供仪表板和升级检查使用的版本字符串。这是只读操作，不会触碰任何模型。

**泳道 3 · Cloud。** 然后，探针使用 `GET /api/status` 读取云可用性。该端点报告云功能是否被禁用，以及该决定来自何处。这使操作员能够区分“服务器已启动”和“服务器已启动但云被有意关闭”。

**泳道 4 · Runner。** 最后，探针使用 `GET /api/ps` 检查已加载的 runner。它会返回当前在内存中的模型、它们的大小以及过期时间。探针为这最后一个响应等待 Runner，并且整个过程都不涉及用户加载指示器。

### 操作员审计服务器的云账户
**流程：** 操作员审计服务器的云账户  
**标题：** 操作员检查关联的是哪个云账户、其余额以及最近用量。  
**副标题：** 3 条泳道，3 个事件，操作员等待 Usage。

```mermaid
flowchart LR
Identity --> Balance --> Usage
```

**泳道 1 · Identity。** 这个仅限管理员的流程在操作员打开服务器的云账户面板时开始。面板调用 `POST /api/me`，询问这台服务器登录的是哪个 Ollama Cloud 账户。处理器使用服务器自身的身份，而不是任何随机调用者的 Authorization 头。

**泳道 2 · Balance。** 接下来，操作员使用 `GET /api/balance` 检查余额。处理器会刻意丢弃调用者的 Authorization 头，并让云代理使用服务器的密钥对请求签名。这就是为什么这是一种操作员/管理员操作：它会暴露服务器范围的账户状态。

**泳道 3 · Usage。** 最后，面板使用 `GET /api/usage` 读取最近的消耗。与余额一样，这是一个与所关联服务器账户绑定的、经过签名的云代理调用。操作员等待 Usage 以显示最后一个数字，审计就完成了。
## 端点序列

**端点：** `POST /api/show`  
**标题：** 使用同步的磁盘支持查找读取一个已安装模型的卡片。  
**副标题：** 6 个参与者，14 条消息。

```mermaid
sequenceDiagram
    participant CL as Client App
    participant GW as Gin Gateway
    participant SH as Show Handler
    participant MR as Model Registry
    participant FS as Manifest and Blob Store
    participant MD as GGUF Metadata Reader

    CL->>GW: POST /api/show with model name
    GW->>SH: bind JSON and call ShowHandler
    SH->>MR: parse model name and runner
    MR->>FS: read manifest for model
    FS-->>MR: manifest config and layer digests
    MR->>FS: read config blob
    FS-->>MR: config format family size and quant
    MR->>FS: read template system params license layers
    FS-->>MR: raw layer bytes
    MR->>MD: read GGUF metadata
    MD-->>MR: architecture pooling vision audio chat template
    Note over SH,MD: synchronous read-through and no background fan-out
    MR-->>SH: assembled model details
    SH-->>GW: 200 JSON with capabilities parameters license and Modelfile
    GW-->>CL: model card details
```

### 消息

1. **Client App -> Gin Gateway**：使用模型名称 POST /api/show (server/routes.go:1620)
2. **Gin Gateway -> Show Handler**：绑定 JSON 并调用 ShowHandler (server/routes.go:1620)
3. **Show Handler -> Model Registry**：解析模型名称和运行器 (server/routes.go:1630)
4. **Model Registry -> Manifest and Blob Store**：读取模型的清单 (server/images.go:739)
5. **Manifest and Blob Store -> Model Registry**：清单配置和层摘要 (server/images.go:739)
6. **Model Registry -> Manifest and Blob Store**：读取配置 blob (server/images.go:765)
7. **Manifest and Blob Store -> Model Registry**：配置格式、家族、大小和量化 (server/images.go:776)
8. **Model Registry -> Manifest and Blob Store**：读取模板、系统参数、许可证、层 (server/images.go:834)
9. **Manifest and Blob Store -> Model Registry**：原始层字节 (server/images.go:785)
10. **Model Registry -> GGUF Metadata Reader**：读取 GGUF 元数据 (server/images.go:805)
11. **GGUF Metadata Reader -> Model Registry**：架构、池化、视觉、音频、聊天模板 (server/images.go:811)
12. **Model Registry -> Show Handler**：组装后的模型详情 (server/images.go:895)
13. **Show Handler -> Gin Gateway**：包含能力、参数、许可证和 Modelfile 的 200 JSON (server/routes.go:1690)
14. **Gin Gateway -> Client App**：模型卡片详情 (server/routes.go:1690)

### 描述

此端点是同步直读：客户端等待，同时服务器读取清单、配置、模板、参数和许可证 blob，然后计算能力并构建 Modelfile 字符串。响应后没有异步扇出，因此缺失或格式错误的 blob 会使卡片失败，而不是返回部分数据。

### 关键要点

模式：同步直读——在响应之前完成所有磁盘读取。成本：每次打开卡片都要付出磁盘 I/O 代价，而缺失的 blob 会变成用户可见的错误，而不是后台修复。