# 接口 — Triton-Server

**NVIDIA Triton Inference Server** —— 令人意外的是，这个基础设施服务器不仅提供一个推理端点，还对外暴露与 OpenAI 兼容的 chat/completions/embeddings 接口以及完整的模型集群控制平面。

server 是 NVIDIA Triton Inference Server 的代码库，是一个推理基础设施服务器，其 API 接口范围比单一的 predict 端点更广：它对外提供与 OpenAI 兼容的 chat、completions 和 embeddings 路由，以及用于加载、卸载和生命周期操作的模型集群控制平面。该代码库将该接口范围组织为八个功能组，其中 public、user 和 admin 暴露标签在端点级别可见。
## 功能菜单

### 共享内存与缓冲区管理（10 个端点）
运维人员在此注册并检查系统共享内存和 CUDA 共享内存区域，以便高吞吐量客户端无需额外拷贝即可传递大型张量。
- GET `/v2/systemsharedmemory/status` — 列出系统共享内存区域（管理员）
- GET `/v2/systemsharedmemory/region/{region}/status` — 检查一个系统区域（管理员）
- POST `/v2/systemsharedmemory/region/{region}/register` — 注册一个系统区域（管理员）
- POST `/v2/systemsharedmemory/region/{region}/unregister` — 注销一个系统区域（管理员）
- POST `/v2/systemsharedmemory/unregister` — 注销所有系统区域（管理员）
- GET `/v2/cudasharedmemory/status` — 列出 CUDA 共享内存区域（管理员）
- GET `/v2/cudasharedmemory/region/{region}/status` — 检查一个 CUDA 区域（管理员）
- POST `/v2/cudasharedmemory/region/{region}/register` — 注册一个 CUDA 区域（管理员）
- POST `/v2/cudasharedmemory/region/{region}/unregister` — 注销一个 CUDA 区域（管理员）
- POST `/v2/cudasharedmemory/unregister` — 注销所有 CUDA 区域（管理员）

### 可观测性、健康检查与统计（8 个端点）
负载均衡器和运维人员在此检查存活/就绪状态、抓取指标，并检查服务器或模型统计信息。
- GET `/health/ready` — OpenAI 前端就绪探针（公开）
- GET `/metrics` — OpenAI 前端 Prometheus 指标（管理员）
- GET `/metrics` — Triton 指标服务 Prometheus 指标（管理员）
- GET `/v2` — 服务器元数据（公开）
- GET `/v2/health/live` — 服务器存活状态（公开）
- GET `/v2/health/ready` — 服务器就绪状态（公开）
- GET `/v2/models/stats` — 所有模型统计信息（管理员）
- GET `/v2/models/{model_name}[/versions/{model_version}]/stats` — 单个模型的统计信息（管理员）

### 日志记录与跟踪（6 个端点）
运维人员在此调整服务器日志记录，并开启、关闭请求跟踪，或将跟踪范围限定到特定模型。
- GET `/v2/logging` — 读取日志记录设置（管理员）
- POST `/v2/logging` — 更新日志记录设置（管理员）
- GET `/v2/trace/setting` — 读取全局跟踪设置（管理员）
- POST `/v2/trace/setting` — 更新全局跟踪设置（管理员）
- GET `/v2/models/{model_name}/trace/setting` — 读取模型跟踪设置（管理员）
- POST `/v2/models/{model_name}/trace/setting` — 更新模型跟踪设置（管理员）

### 模型生命周期与仓库（5 个端点）
运维人员在此为模型仓库建立索引，并通过 Triton 原生路由和 OpenAI 兼容前端加载或卸载模型。
- POST `/v1/models/{model_name}/load` — 通过 OpenAI 前端加载模型（管理员）
- POST `/v1/models/{model_name}/unload` — 通过 OpenAI 前端卸载模型（管理员）
- POST `/v2/repository/index` — 列出模型仓库内容（管理员）
- POST `/v2/repository/models/{model_name}/load` — 通过 Triton 仓库控制加载模型（管理员）
- POST `/v2/repository/models/{model_name}/unload` — 通过 Triton 仓库控制卸载模型（管理员）

### 模型目录与就绪状态（5 个端点）
客户端在此发现存在哪些模型、检查模型的元数据/配置，并检查模型是否就绪。
- GET `/v1/models` — 列出 OpenAI 兼容模型（用户）
- GET `/v1/models/{model_name}` — 获取一个 OpenAI 兼容模型（用户）
- GET `/v2/models/{model_name}[/versions/{model_version}]` — 模型元数据（公开）
- GET `/v2/models/{model_name}[/versions/{model_version}]/config` — 模型配置（公开）
- GET `/v2/models/{model_name}[/versions/{model_version}]/ready` — 模型就绪状态（公开）

### 推理与生成（4 个端点）
应用程序在此向特定模型发送实际的张量输入或提示生成请求。
- POST `/v2/models/{model_name}[/versions/{model_version}]/infer` — 标准 Triton 推理（用户）
- POST `/v2/models/{model_name}[/versions/{model_version}]/generate` — 非流式文本生成（用户）
- POST `/v2/models/{model_name}[/versions/{model_version}]/generate_stream` — 流式文本生成（用户）
- gRPC `/inference.GRPCInferenceService/ModelInfer` — 一元 gRPC 模型推理（用户）

### OpenAI 兼容 LLM API（3 个端点）
OpenAI SDK 用户在此针对 Triton 托管的模型调用聊天、文本补全和嵌入端点。
- POST `/v1/chat/completions` — 创建聊天补全（用户）
- POST `/v1/completions` — 创建文本补全（用户）
- POST `/v1/embeddings` — 创建嵌入（用户）

### Vertex AI 兼容性（3 个端点）
Vertex AI 自定义容器流量可访问其预测、健康和指标路由；预测和健康路径可配置，此处显示常用默认值。
- POST `/predict` — Vertex AI 预测（用户）
- GET `/health` — Vertex AI 健康检查（公开）
- GET `/metrics` — Vertex AI 指标（管理员）
## 导览

### 第 1 步 — LLM 应用熟悉的前门
最容易上手的接口面是 OpenAI 风格的 `/v1` API：聊天、文本补全和嵌入。开发者通常可以把现有的 OpenAI SDK 指向这个服务器，无需先学习 Triton 的原生路由，就能得到一个可用的 LLM 应用。

### 第 2 步 — 前门通向模型集群
通过这些熟悉的调用，接口面会扩展为一个模型集群控制台：模型可以被列出、检查、从仓库建立索引、加载和卸载。这就是提供单个模型的 API 与运维多个模型的服务器之间的区别。

### 第 3 步 — 性能基础设施是公开功能
在模型集群控制台之下，是一个更低层的性能接口面：用于系统缓冲区和 CUDA 缓冲区的共享内存管理。这些端点让高吞吐客户端无需通过网络栈复制大型张量，就能移交它们。

### 第 4 步 — API 背后有一间运维控制室
除了数据路径之外，服务器还暴露健康探针、Prometheus 指标、模型统计、动态日志记录和追踪设置。健康检查是公开的，而指标、统计、日志记录和追踪则读起来像是用于运行服务的管理员侧控制项。

### 第 5 步 — 意外之处：运行模型才是更大的故事
最后的意外之处在于，这个接口面中有很大一部分是关于运维模型而不是调用模型：最大的集群是共享内存管理，并且管理/运维端点的数量超过面向消费者的 LLM 调用。Triton 看起来不再像单一的 AI 端点，而更像一个小型操作系统，用于同时服务、调优和观测许多模型。
## 操作流程

### 在开始聊天前浏览模型目录
**流程：** 浏览模型目录  
**标题：** 用户打开模型选择器并查看有哪些可用内容。  
**副标题：** 3 条泳道，4 个事件，用户在 Catalog 上等待。

```mermaid
flowchart LR
Catalog -.-> Details -.-> Readiness
```

**泳道 1 · Catalog。** 选择器打开后需要有内容可显示，因此应用调用 `GET /v1/models`。该路由向所连接的引擎请求其模型列表，并将其包装成 OpenAI 风格的响应。这是唯一会阻塞加载指示器的泳道；其余泳道会在列表出现后填充状态徽章。

**泳道 2 · Details。** 当列表返回后，UI 选择高亮显示的模型并调用 `GET /v1/models/{model_name}`。该路由会在引擎的模型中搜索精确的 id，并返回一个模型对象；如果名称未知，则返回 404。它在 Catalog 响应返回后运行，因此用户可以在详情卡片填充时开始浏览。

**泳道 3 · Readiness。** 为避免提供尚不能回答的模型，页面会检查 OpenAI 前端上的 `GET /health/ready` 以及 Triton 上的 `GET /v2/models/{model_name}/ready`。前者询问所连接的推理引擎是否已准备好接收请求；后者询问该特定模型版本是否已就绪。两者都是只读操作，并在 Catalog 响应之后运行，因此它们只是装饰卡片，而不会延迟首次绘制。

---

这个流程是写操作密集型的：用户正在请求新的计算，而不仅仅是读取状态。

### 向具备文档感知能力的助手提问
**流程：** 文档感知助手提问  
**标题：** 用户提出问题；应用将其嵌入，检索上下文，然后流式返回答案。  
**副标题：** 5 条泳道，5 个事件，用户在 Generate 上等待。

```mermaid
flowchart LR
Embeddings --> EmbedInfer --> Chat --> Generate -.-> Stats
```

**泳道 1 · Embeddings。** 用户按下 Ask，应用首先需要为问题生成一个向量。它把查询文本通过 `POST /v1/embeddings` 发送到 OpenAI 兼容前端。前端验证请求并调用所连接引擎的嵌入路径。这是写操作密集型的步骤，因为它会创建新的模型输入，但通常很快，并隐藏在主加载指示器之后。

**泳道 2 · EmbedInfer。** 在引擎内部，嵌入请求会变成一次 Triton 推理调用：`POST /v2/models/{embedding_model}/infer`。Triton 解析 JSON 张量，运行嵌入模型，并返回向量。应用使用该向量在询问聊天模型之前查找相关文档块。没有用户会直接看到这条泳道；它是检索管道。

**泳道 3 · Chat。** 现在应用已拥有问题以及检索到的上下文，并调用 `POST /v1/chat/completions`，同时带上 `stream: true`。OpenAI 前端把聊天请求交给引擎，并准备一个带有 `text/event-stream` 的 `StreamingResponse`。这是用户的请求变成真正聊天补全的泳道，而不仅仅是一次查找。加载指示器仍在等待最终流式返回的答案。

**泳道 4 · Generate。** 引擎将该聊天请求转换为 Triton 的生成路由：`POST /v2/models/{chat_model}/generate_stream`。Triton 启动模型，将提示词转换成张量，并在生成 token 时以 SSE 块的形式流式返回。这是用户实际等待的泳道：答案会一个 token 一个 token 地出现。当最后一个块到达时，HTTP 响应就完成了。

**泳道 5 · Stats。** 流关闭后，应用的用量面板会调用 `GET /v2/models/{chat_model}/stats` 来刷新 token 和请求计数器。Triton 返回该模型的模型统计信息消息。这条泳道在答案已经可见之后运行，因此绝不会阻塞用户。产品正是通过这种方式记录问题已经发生。

---

并非每条追踪都从点击开始；这一条是定时任务，循环中没有用户参与。

### 运行夜间健康与容量巡检
**流程：** 夜间健康与容量巡检  
**标题：** 调度器在早高峰流量之前检查就绪状态、指标和模型统计信息。  
**副标题：** 4 条泳道，6 个事件，没有用户等待；调度器在 Health 上等待。

```mermaid
flowchart LR
Health --> Ready --> Metrics --> Stats
```

**泳道 1 · Health。** 调度器在 02:00 唤醒，并首先调用 OpenAI 前端上的 `GET /health/ready`。该路由检查是否已连接推理引擎，以及该引擎是否报告就绪。它还会调用 Triton 上的 `GET /v2/health/live`，以确认服务器进程仍存活。如果任一检查失败，任务可以提前停止并呼叫值班工程师。

**泳道 2 · Ready。** 接下来，任务通过 `GET /v2/health/ready` 向 Triton 询问服务器就绪状态。这与存活状态不同：它表示服务器已准备好接受推理，而不仅仅是正在运行。调度器会将其记录为单独的信号，这样一台存活但未就绪的服务器就不会被报告为健康。

**泳道 3 · Metrics。** 任务会抓取 `GET /metrics`，以捕获 Prometheus 风格的计数器和仪表值。在 OpenAI 前端上，这会以纯文本形式返回引擎的指标。调度器会存储此快照，供容量仪表板使用。这条泳道是只读的，可以在不接触任何模型的情况下运行。

**泳道 4 · Stats。** 最后，任务通过 `GET /v2/models/stats` 请求聚合模型统计信息，然后通过 `GET /v2/models/{model_name}/stats` 请求每个模型的统计信息。Triton 返回请求计数、延迟以及其他模型级统计信息。调度器会将其与昨天的快照进行比较，并在某个模型变慢或空闲时通过电子邮件发送报告。没有用户会看到这些请求；它们是产品在检查自己的脉搏。

---

这一条仅限管理员：操作员正在改变服务池能够做什么。

### 将新模型加载到服务池中
**流程：** 加载新模型  
**标题：** 操作员让某个模型可用，然后刷新目录。  
**副标题：** 4 条泳道，5 个事件，操作员在 Load 上等待。

```mermaid
flowchart LR
Repository --> Load -.-> Ready -.-> Catalog
```

**泳道 1 · Repository。** 操作员打开模型管理屏幕，并询问仓库中有哪些可用内容。控制台调用 `POST /v2/repository/index`；Triton 返回仓库索引，可选择只筛选出就绪模型。这是一个类似读取的 POST，因为该路由使用 POST 执行查询，但它此时并不加载任何内容。它告诉操作员要加载哪个模型名称。

**泳道 2 · Load。** 操作员点击 Load，控制台调用 OpenAI 前端上的 `POST /v1/models/{model_name}/load`。该路由检查是否连接了引擎，并调用引擎的 `load_model` 路径。然后引擎驱动 Triton 的仓库控制路由 `POST /v2/repository/models/{model_name}/load`。这条泳道会阻塞操作员的加载指示器，因为前端会等到模型完全加载并准备就绪。

**泳道 3 · Ready。** 加载响应返回后，控制台通过 `GET /v2/models/{model_name}/ready` 再次检查该模型。Triton 会回答该特定模型版本是否已准备好进行推理。这是响应后的确认，而不是加载本身的一部分。如果返回未就绪，即使加载调用成功，控制台也会显示警告。

**泳道 4 · Catalog。** 最后，控制台通过 `GET /v1/models` 刷新面向用户的列表。OpenAI 前端向引擎询问其当前模型，并返回更新后的目录。这在操作员的加载响应之后运行，因此其他用户只有在自己刷新时才会看到新模型。它闭合了管理员操作与产品状态之间的循环。

---

最后这一条是运维路径：它跳过普通聊天流量，并为高吞吐量预热设置共享内存缓冲区。

### 使用共享内存预热高吞吐量推理路径
**流程：** 共享内存预热推理  
**标题：** 操作员注册共享内存区域，并发送一次使用这些区域的预热推理。  
**副标题：** 5 条泳道，7 个事件，操作员在 Infer 上等待。

```mermaid
flowchart LR
RegisterSystem --> RegisterCuda --> Status --> Infer -.-> Cleanup
```

**泳道 1 · RegisterSystem。** 操作员的基准测试工具首先通过 `POST /v2/systemsharedmemory/region/{region_name}/register` 注册一个 CPU 共享内存区域。请求体提供 key、offset 和字节大小。Triton 会映射该区域，以便后续推理请求可以直接指向它，而不是通过 JSON 复制张量字节。这是管理员/运维的设置步骤，不是普通聊天用户会触发的事情。

**泳道 2 · RegisterCuda。** 接下来，该工具通过 `POST /v2/cudasharedmemory/region/{region_name}/register` 注册一个 GPU 区域。它会发送 base64 编码的 CUDA IPC 句柄、字节大小和设备 id。Triton 存储该映射，以便 GPU 张量可以就地读取。这是缓冲区管理泳道，可让高吞吐量推理成本更低。

**泳道 3 · Status。** 在发送工作之前，该工具会检查 `GET /v2/systemsharedmemory/status` 和 `GET /v2/cudasharedmemory/status`。这些路由会列出已注册的区域及其大小。操作员使用它们来确认这些区域对 Triton 可见。如果某个区域缺失，预热会在发送错误请求之前停止。

**泳道 4 · Infer。** 该工具发送 `POST /v2/models/{model_name}/infer`，并带指向共享内存区域的输入参数，例如 `shared_memory_region` 和 `shared_memory_byte_size`。Triton 解析 JSON 头部，附加共享内存缓冲区，并运行模型。这是操作员等待的泳道，因为它证明整个缓冲区路径可以工作。如果请求，响应也可以使用共享内存来存放输出。

**泳道 5 · Cleanup。** 推理响应返回后，该工具通过 `POST /v2/systemsharedmemory/region/{region_name}/unregister` 和 `POST /v2/cudasharedmemory/region/{region_name}/unregister` 注销这些区域。Triton 移除映射，以便其他进程可以复用该内存。这在计时请求之后运行，因此不会污染基准测试数字。这是清理泳道，使服务器保持整洁。
## 端点序列

**端点：** `POST /v1/models/{model_name}/load`
**标题：** 模型加载请求会阻塞，直到 Triton 表示模型已就绪。
**副标题：** 5 个参与者，12 条消息。

```mermaid
sequenceDiagram
    participant CL as Client
    participant FE as OpenAI Frontend
    participant EN as TritonLLMEngine
    participant TS as Triton Server
    participant MR as Model Repository

    CL->>FE: POST /v1/models/model_name/load
    FE->>EN: load_model model_name
    EN->>EN: check explicit mode and lock
    EN->>TS: server.load model_name
    TS->>MR: load model artifacts and backend
    MR->>TS: model ready
    TS->>EN: load returns
    EN->>TS: read model config and metadata
    TS->>EN: model metadata
    EN->>EN: build metadata and cache
    EN->>FE: Model object
    FE->>CL: 200 OK with Model JSON
```

### 消息
1. **Client -> OpenAI Frontend**：POST /v1/models/{model_name}/load（model_management.py:39）
2. **OpenAI Frontend -> TritonLLMEngine**：load_model model_name（model_management.py:51）
3. **TritonLLMEngine -> TritonLLMEngine**：要求显式模式并获取元数据锁（triton_engine.py:575-583）
4. **TritonLLMEngine -> Triton Server**：在工作线程上 server.load model_name（triton_engine.py:591）
5. **Triton Server -> Model Repository**：加载模型工件和后端（triton_engine.py:607）
6. **Model Repository -> Triton Server**：模型已加载并准备就绪（triton_engine.py:607）
7. **Triton Server -> TritonLLMEngine**：load 调用返回（triton_engine.py:591）
8. **TritonLLMEngine -> Triton Server**：读取模型配置和输入元数据（triton_engine.py:529-539）
9. **Triton Server -> TritonLLMEngine**：返回配置和元数据（triton_engine.py:530）
10. **TritonLLMEngine -> TritonLLMEngine**：构建 TritonModelMetadata 并将其缓存（triton_engine.py:597）
11. **TritonLLMEngine -> OpenAI Frontend**：返回 OpenAI Model 对象（triton_engine.py:599-604）
12. **OpenAI Frontend -> Client**：带 Model JSON 的 200 OK（model_management.py:51）

### 描述
这里的每一跳都是同步的：客户端等待前端请求引擎加载模型，而引擎在 Triton 的加载调用上阻塞一个工作线程，直到模型完全就绪。响应之后没有异步扇出；如果加载失败，调用方会直接收到错误。

### 关键要点
这是一次同步的控制面写入：只有模型就绪后才响应，因此代价是可能很长的阻塞请求，但响应后没有尽力而为的工作会丢失。