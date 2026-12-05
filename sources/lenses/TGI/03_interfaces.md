# 接口 — TGI

Text Generation Inference (TGI) 看起来像一个单一的文本生成服务器，但其接口面揭示了一个兼容性枢纽：OpenAI、SageMaker、Vertex、KServe 以及一个内部 gRPC 模型服务契约都围绕同一个引擎。

下文使用的认证层级：`public` = 无内置认证；`user` = 生成路由上可选 Bearer API 密钥；`admin` = 运维 CLI 或内部后端 RPC。

text-generation-inference 是一个文本生成服务器，其 API 接口面实际上是一个兼容性枢纽：OpenAI 兼容路由、SageMaker、Vertex、KServe 以及一个内部 gRPC 模型服务契约都封装在同一个生成引擎之上。认证按层级划分为 `public`、生成路由上可选的 Bearer API 密钥（`user`），以及运维 CLI 或内部后端 RPC（`admin`）。其接口面涵盖九个功能组，其中 KServe 风格的推理通过 `POST /v2/models/{model_name}/versions/{model_version}/infer` 暴露。
## 功能菜单

### 内部模型服务器 RPC（16 个端点）
路由器通过 gRPC 与 Python 模型服务器通信。这些动词用于加载批次、预填充提示、解码 token、清除缓存并检查引擎；v2 是较旧的契约，v3 增加了更丰富的多模态/分块感知字段。
- gRPC `generate.v3.TextGenerationService/Info` — 模型能力以及 dtype/device 信息（管理员）
- gRPC `generate.v3.TextGenerationService/ServiceDiscovery` — 列出其他分片 URL（管理员）
- gRPC `generate.v3.TextGenerationService/ClearCache` — 清空批次缓存（管理员）
- gRPC `generate.v3.TextGenerationService/FilterBatch` — 在缓存批次中仅保留选定的请求（管理员）
- gRPC `generate.v3.TextGenerationService/Warmup` — 预热模型并调整缓存大小（管理员）
- gRPC `generate.v3.TextGenerationService/Prefill` — 预填充一个批次并解码第一个 token（管理员）
- gRPC `generate.v3.TextGenerationService/Decode` — 为缓存批次解码下一个 token（管理员）
- gRPC `generate.v3.TextGenerationService/Health` — 后端健康检查（管理员）
- gRPC `generate.v2.TextGenerationService/Info` — 旧版模型能力（管理员）
- gRPC `generate.v2.TextGenerationService/ServiceDiscovery` — 旧版分片发现（管理员）
- gRPC `generate.v2.TextGenerationService/ClearCache` — 旧版缓存清除（管理员）
- gRPC `generate.v2.TextGenerationService/FilterBatch` — 旧版批次过滤（管理员）
- gRPC `generate.v2.TextGenerationService/Warmup` — 旧版预热（管理员）
- gRPC `generate.v2.TextGenerationService/Prefill` — 旧版预填充/首个 token（管理员）
- gRPC `generate.v2.TextGenerationService/Decode` — 旧版解码（管理员）
- gRPC `generate.v2.TextGenerationService/Health` — 旧版健康检查（管理员）

### 操作员 CLI 与模型准备（8 个端点）
在服务器能够生成任何内容之前，操作员会启动后端、获取或转换权重，并且可以对模型进行量化。这些命令随主、Gaudi 和 Neuron 入口点提供。
- CLI `text-generation-server serve`（主后端）— 启动模型服务器（管理员）
- CLI `text-generation-server download_weights`（主后端）— 下载/转换模型权重（管理员）
- CLI `text-generation-server quantize`（主后端）— 对模型进行 GPTQ 量化（管理员）
- CLI `text-generation-server serve`（Gaudi 后端）— 启动 Gaudi 模型服务器（管理员）
- CLI `text-generation-server download_weights`（Gaudi 后端）— 下载/转换 Gaudi 权重（管理员）
- CLI `text-generation-server quantize`（Gaudi 后端）— 为 Gaudi 量化（管理员）
- CLI `text-generation-server serve`（Neuron 后端）— 启动 Neuron 模型服务器（管理员）
- CLI `text-generation-server download_weights`（Neuron 后端）— 获取 Neuron 模型权重（管理员）

### KServe 协议（6 个端点）
使用 `kserve` feature 构建时，TGI 使用 KServe v2 推理协议。模型平台可以发现版本、检查就绪状态并发送推理负载。
- POST `/v2/models/{model_name}/versions/{model_version}/infer` — 运行 KServe 推理（公开）
- GET `/v2/models/{model_name}/versions/{model_version}` — 模型版本元数据（公开）
- GET `/v2/models/{model_name}/versions/{model_version}/ready` — 模型版本就绪状态（公开）
- GET `/v2/health/live` — KServe 存活检查（公开）
- GET `/v2/health/ready` — KServe 就绪检查（公开）
- GET `/v2` — KServe 服务器元数据（公开）

### 健康与可观测性（5 个端点）
日常的“它是否存活以及正在提供什么服务？”界面。它在 API 密钥中间件之外暴露健康别名、模型信息和 Prometheus 指标。
- GET `/` — 根健康检查（公开）
- GET `/health` — 健康检查（公开）
- GET `/ping` — 健康别名（公开）
- GET `/info` — 所服务模型及限制信息（公开）
- GET `/metrics` — Prometheus 指标抓取（公开）

### 云平台兼容性（4 个端点）
这些适配器让 TGI 接入云 ML 平台：SageMaker 的 `/invocations`、Vertex 的 `/vertex`，以及 Google 的环境变量配置的预测和健康路由。环境变量配置的 Google 路由会在路由器的可选 API 密钥层之后添加。
- POST `/invocations` — SageMaker 兼容的生成/聊天/补全分发（用户）
- POST `/vertex` — Vertex 兼容的预测（用户）
- POST `$AIP_PREDICT_ROUTE` — Google Vertex 预测路由（公开）
- GET `$AIP_HEALTH_ROUTE` — Google Vertex 健康路由（公开）

### 原生文本生成（3 个端点）
核心生成菜单：单次提示、流式 token，以及 Hugging Face 推理兼容封装。这些是大多数应用直接调用的路由。
- POST `/` — HF 推理兼容的 generate 封装（用户）
- POST `/generate` — 生成完整文本响应（用户）
- POST `/generate_stream` — 通过 SSE 流式传输生成的 token（用户）

### OpenAI 兼容 API（3 个端点）
同一引擎之上的 OpenAI 形态门面，使现有 OpenAI 客户端可以列出模型并调用聊天或旧版补全。
- POST `/v1/chat/completions` — OpenAI 风格聊天补全（用户）
- POST `/v1/completions` — OpenAI 风格文本补全（用户）
- GET `/v1/models` — 以 OpenAI 格式列出所服务的模型（公开）

### 分词工具（2 个端点）
用于查看模型实际将读取内容的辅助工具：普通分词以及聊天模板加分词。
- POST `/tokenize` — 对输入文本进行分词（用户）
- POST `/chat_tokenize` — 应用聊天模板后分词（公开）

### API 文档（2 个端点）
面向开发者的自助文档界面：Swagger UI 和生成的 OpenAPI schema。
- GET `/docs` — Swagger UI（公开）
- GET `/api-doc/openapi.json` — OpenAPI schema（公开）
## 导览

### 步骤 1 — 核心承诺：向模型请求文本
这是产品的前门：发送一个提示词，获得完整回答，或在 token 到达时打开一个 token 流。三条 Native 文本生成路由是了解 TGI 用途的最简单方式。

### 步骤 2 — 兼容性面具
越过前门之后，TGI 戴着好几副平台面具：OpenAI 客户端、SageMaker 作业、Vertex 流水线和 KServe 模型服务器都能与同一个引擎对话。对于一个名称只承诺文本生成的产品来说，这是大量适配器代码。

### 步骤 3 — 真正的引擎是批处理 RPC 协议
在 HTTP 适配器之下，是一个更大的内部契约，包含跨 v2 和 v3 的 16 个 RPC：warmup、prefill、decode、cache clearing、batch filtering、shard discovery 和 health。这一组的规模就是线索——大部分工程工作在于高效地将批次送过模型，而不是公共 REST 包装层。

### 步骤 4 — 模型准备是独立的运维产品
在服务器能够生成任何内容之前，运维人员会启动后端、下载或转换权重，并可以对模型进行量化。CLI 界面将模型准备视为一等任务，并为主后端、Gaudi 后端和 Neuron 后端提供了不同变体。

### 步骤 5 — 开放的可观测性与文档区
健康检查、模型信息、Prometheus 指标、Swagger UI 和 OpenAPI schema 默认都是公开的。这使服务易于运维和集成，但也意味着可观测性和文档界面是有意开放的。

### 步骤 6 — 受保护的前门与侧门
生成路由可以置于 Bearer API key 之后，而 health、info、metrics、model listing、chat tokenization、KServe 以及由环境变量配置的 Google 路由则在该中间件之外。安全形态值得注意：主门可能上锁，但若干平台特定的侧门并未上锁。
## 操作流程

### 检查模型健康状况与身份
**流程：** 检查模型健康状况与身份
**标题：** 仪表盘询问服务是否存活以及加载了哪个模型
**副标题：** 4 条泳道，4 个事件，用户在 Health 上等待

```mermaid
flowchart LR
    Client --> Health --> RPC --> Info --> Models
```

**泳道 1 · 健康与可观测性。** 仪表盘的第一个问题是“你在吗？”它会调用 `GET /health`，通常也会调用 `GET /ping`。路由器检查自身状态并询问后端。这条泳道会阻塞加载指示器，因为服务已死会让其他读取都变得毫无意义。

**泳道 2 · 内部模型服务器 RPC。** 在 `GET /health` 内部，路由器向模型服务器发送 `gRPC Health`。模型服务器用一个简单的健康或不健康信号作答。这是一次只读探测，就像演讲前轻敲麦克风。

**泳道 3 · 健康与可观测性。** 一旦健康，仪表盘会读取 `GET /info`，以获取模型 id、版本、最大 token 数和并发限制。这是快速的路由器元数据，不是一次模型运行。它是只读的，对任何客户端都安全。

**泳道 4 · OpenAI 兼容 API。** 最后，仪表盘请求 `GET /v1/models`，以便 OpenAI 风格的客户端能看到所服务的模型名称。这也是一份很小的只读列表。响应之后没有泳道运行；该流程仅用于检查。

### 生成流式补全
**流程：** 生成流式补全
**标题：** 用户请求答案并实时观看 token 到达
**副标题：** 4 条泳道，3 种端点类型外加重复的 token 事件，用户在 RPC 上等待首个 token

```mermaid
flowchart LR
    Client --> Native -.-> Validate --> RPC --> Events
```

**泳道 1 · 原生文本生成。** 这个写操作密集的流程从用户向 `POST /generate_stream` 提交提示词开始。处理器设置 SSE 头并快速返回 HTTP 响应。不过用户的加载指示器还没有结束；它在等待第一个 token。这条泳道是门口，不是厨房。

**泳道 2 · 原生文本生成。** 在响应头发送之后，流式响应体会验证请求：分词、token 限制、参数以及并发许可。这发生在响应返回之后，因此验证错误可能作为流事件到达。它是开工前检查订单的门卫。

**泳道 3 · 内部模型服务器 RPC。** 路由器调用 `gRPC Prefill` 处理提示词并生成第一个 token，然后反复调用 `gRPC Decode` 生成其余内容。这条泳道会阻塞加载指示器，因为第一个可见 token 要等待 `Prefill`。每次 `Decode` 都会再添加一个 token，就像一次只摆一口食物。

**泳道 4 · 原生文本生成。** 路由器将每个 token 包装成 SSE 事件，并保持连接打开，直到模型发送 End 事件。这条泳道在响应流式传输期间运行，并在结束时记录时序和 token 指标。当最终事件到达时，客户端停止加载指示器。

### 运行定时监控扫描
**流程：** 运行定时监控扫描
**标题：** 计时器在无人参与的情况下检查健康状况并抓取指标
**副标题：** 4 条泳道，3 个事件，无用户等待；调度器自行触发

```mermaid
flowchart LR
    Scheduler --> Health --> RPC --> Metrics
```

**泳道 1 · 调度器。** 这个后续流程没有用户参与；cron 作业、Kubernetes 探针或 Prometheus 计时器会自行触发。它是每隔几秒醒来的闹钟。没有加载指示器，也没有人在等待。

**泳道 2 · 健康与可观测性。** 该作业调用 `GET /health` 或其 `GET /ping` 镜像，以询问服务是否存活。路由器在回答前检查后端。这是只读的，不会生成文本。

**泳道 3 · 内部模型服务器 RPC。** 在健康检查内部，路由器向模型服务器发送 `gRPC Health`。模型服务器给出是或否的信号。如果这一步失败，作业可以在用户察觉之前发出警报。

**泳道 4 · 健康与可观测性。** 然后该作业调用 `GET /metrics`，并接收 Prometheus 计数器、直方图和仪表。这也是只读的。响应之后没有泳道运行；调度器只是回去休眠。

### 准备权重并启动模型服务器
**流程：** 准备权重并启动模型服务器
**标题：** 操作员准备模型文件并为其他人启动服务器
**副标题：** 4 条泳道，7 个事件，操作员在 Download 和 Serve 上等待

```mermaid
flowchart LR
    Operator --> Download --> Serve --> RPC --> Health
```

**泳道 1 · 操作员 CLI 与模型准备。** 这个仅限管理员的流程从终端开始，而不是浏览器。操作员运行 `text-generation-server download_weights`，它会检查缓存、下载 safetensors 或 PyTorch 文件，并可能将 PyTorch 权重转换为 safetensors。终端会阻塞，直到文件就绪，就像在开餐厅前准备食材。

**泳道 2 · 操作员 CLI 与模型准备。** 接下来，操作员使用模型 id 和选项运行 `text-generation-server serve`。CLI 设置日志、解析 LoRA 适配器，并将模型加载到后端。操作员会等待这个启动步骤；用户还不能发送流量。

**泳道 3 · 内部模型服务器 RPC。** 在启动期间，模型服务器会收到 `gRPC Info` 请求，以获取 dtype、device、window size 和 speculate 设置。它还会收到 `gRPC Warmup` 来预热模型并调整 KV cache 大小。这是厨房在开门前进行练习服务。

**泳道 4 · 健康与可观测性。** 预热之后，`GET /health` 和 `GET /ping` 开始向负载均衡器返回健康状态。`GET /metrics` 可用于监控。这条泳道在服务器启动后运行；一旦进程开始提供服务，操作员的阻塞工作就完成了。
## 端点序列

**端点：** `GET /health`
**标题：** 仪表盘在询问加载了哪个模型之前，先检查服务是否存活。
**副标题：** 5 个参与者，9 条消息。

```mermaid
sequenceDiagram
    participant D as Dashboard
    participant R as TGI Router
    participant I as Infer Health
    participant B as Backend Client
    participant M as Model Server

    D->>R: GET /health
    R->>I: check health
    I->>B: probe backend health
    B->>M: gRPC Health probe
    M-->>B: healthy or unhealthy
    B-->>I: backend health result
    I->>I: cache health state
    I-->>R: healthy or unhealthy
    R-->>D: 200 OK or 503 unhealthy JSON
    Note over R,M: all work is synchronous and there is no async fan-out after this response
```

### 消息

1. **Dashboard -> TGI Router**：GET /health (router/src/server.rs:221)
2. **TGI Router -> Infer Health**：检查健康状态 (router/src/server.rs:231)
3. **Infer Health -> Backend Client**：读取缓存的健康状态并探测后端 (router/src/infer/mod.rs:360)
4. **Backend Client -> Model Server**：gRPC Health 探测 (proto/v3/generate.proto:22)
5. **Model Server -> Backend Client**：健康 RPC 结果 (proto/v3/generate.proto:26)
6. **Backend Client -> Infer Health**：后端健康结果 (router/src/infer/mod.rs:360)
7. **Infer Health -> Infer Health**：更新缓存的健康状态 (router/src/infer/mod.rs:362)
8. **Infer Health -> TGI Router**：健康或不健康 (router/src/infer/mod.rs:363)
9. **TGI Router -> Dashboard**：200 OK 或 503 unhealthy JSON (router/src/server.rs:232)

### 描述
此端点是完全同步的：仪表盘等待，同时路由器向模型服务器请求健康探测，响应行结束工作。响应之后没有异步扇出，因此健康结果是唯一决定返回 200 还是 503 的因素。

### 关键要点
在回答之前探测后端；代价是增加的延迟和耦合，因为缓慢或不健康的模型服务器可能阻塞或使健康检查失败。