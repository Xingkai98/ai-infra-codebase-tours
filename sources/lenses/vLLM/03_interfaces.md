# 接口 — vLLM

**vLLM** —— 在熟悉的 OpenAI 兼容 API 之下，是一个完整的引擎与集群控制平面，而 `--api-key` 仅保护其中一部分。

vLLM 是一个 OpenAI 兼容的推理服务器，其 API 实际上是一个双层接口面：熟悉的 `/v1` 风格模型 API 位于用于调度、模型生命周期和弹性工作节点扩缩容的引擎与集群控制平面之上。代码库揭示了 14 个功能组和不均衡的认证：`--api-key` 仅保护接口面的一部分，而诸如 `POST /scale_elastic_ep` 的管理操作则位于单独的信任边界上。
## 功能菜单

### 引擎生命周期与维护（15 个端点）
运维人员用于内存、检查点、弹性和故障恢复的控制台。
- POST /sleep — 使引擎休眠（管理员）
- POST /release_kv_cache_memory — 释放 KV 缓存内存（管理员）
- POST /wake_up — 唤醒引擎（管理员）
- GET /is_sleeping — 检查休眠状态（管理员）
- POST /reset_prefix_cache — 重置前缀缓存（管理员）
- POST /reset_mm_cache — 重置多模态缓存（管理员）
- POST /reset_encoder_cache — 重置编码器缓存（管理员）
- POST /checkpoint/prepare — 准备检查点（管理员）
- POST /checkpoint/restore — 从检查点恢复（管理员）
- GET /checkpoint/status — 轮询检查点状态（管理员）
- POST /scale_elastic_ep — 扩缩弹性 EP（管理员）
- POST /is_scaling_elastic_ep — 检查弹性扩缩状态（管理员）
- POST /v1/fault_tolerance/apply — 应用容错指令（管理员）
- GET /v1/fault_tolerance/status — 读取容错状态（管理员）
- POST /collective_rpc — 运行集合 RPC（管理员）

### 运行时权重更新与生成控制（14 个端点）
训练循环握手：暂停服务、交换权重、验证校验和并恢复。
- POST /pause — 暂停生成（管理员）
- POST /resume — 恢复生成（管理员）
- POST /abort_requests — 中止进行中的请求以进行 RL 控制（管理员）
- GET /is_paused — 检查暂停状态（管理员）
- POST /init_weight_transfer_engine — 初始化权重传输（管理员）
- POST /shutdown_weight_transfer_engine — 关闭权重传输（管理员）
- POST /start_weight_update — 开始权重更新（管理员）
- POST /start_draft_weight_update — 开始草稿权重更新（管理员）
- POST /update_weights — 更新权重（管理员）
- POST /finish_weight_update — 完成权重更新（管理员）
- POST /update_weight_version — 设置权重版本（管理员）
- GET /weight_info — 获取权重版本（管理员）
- POST /weight_checker — 校验和/重置/比较权重（管理员）
- GET /get_world_size — 获取 world size（管理员）

### OpenAI 兼容聊天、补全与响应（6 个端点）
面向期望 OpenAI 风格生成端点的应用所熟悉的入口。
- POST /v1/chat/completions — 聊天补全（用户）
- POST /v1/chat/completions/batch — 批量聊天补全（用户）
- POST /v1/completions — 文本补全（用户）
- POST /v1/responses — 创建响应（用户）
- GET /v1/responses/{response_id} — 检索响应（用户）
- POST /v1/responses/{response_id}/cancel — 取消响应（用户）

### 横向扩展渲染/反渲染（6 个端点）
将廉价的提示词/token 转换与昂贵的 GPU 生成分离。
- POST /v1/chat/completions/render — 将聊天渲染为 token（用户）
- POST /v1/messages/render — 将 Anthropic 消息渲染为 token（用户）
- POST /v1/completions/render — 将补全渲染为 token（用户）
- POST /v1/responses/render — 将 Responses 请求渲染为 token（用户）
- POST /v1/chat/completions/derender — 反渲染聊天 token（用户）
- POST /v1/completions/derender — 反渲染补全 token（用户）

### 评分、重排序与分类（5 个端点）
用于搜索、排序和审核风格模型的文档评分与分类。
- POST /classify — 对文本进行分类（公开）
- POST /score — 对提示词对进行评分（公开）
- POST /v1/score — 旧版评分别名（用户）
- POST /rerank — 对文档进行重排序（公开）
- POST /v1/rerank — 旧版重排序别名（用户）

### 健康与就绪（4 个端点）
用于探测预加载权重缓存守护进程和多端口 DP 监督器。
- GET /health — 预加载守护进程健康（公开）
- GET /health — DP 监督器健康（公开）
- GET /ready — DP 监督器就绪状态（公开）
- GET /readyz — DP 监督器就绪状态别名（公开）

### 可观测性与诊断（4 个端点）
供运维人员了解服务器运行状态和配置情况的读数。
- GET /load — 服务器负载指标（公开）
- GET /version — 服务器版本（公开）
- GET /kv_event_sources — 每个 DP rank 的 KV 事件源（公开）
- GET /server_info — 完整的服务器/配置快照（管理员）

### Cohere 与 v2 兼容性（4 个端点）
面向 Cohere 的聊天以及嵌入/重排序兼容性；聊天路由通过环境变量/SDK 选择性启用。
- POST /cohere/v2/chat — Cohere v2 聊天（用户）
- POST /cohere/v2/chat/render — 将 Cohere 聊天渲染为 token（用户）
- POST /v2/embed — Cohere 风格嵌入（用户）
- POST /v2/rerank — v2 重排序（用户）

### 嵌入与池化（3 个端点）
用于搜索、聚类和模型内部机制的原始向量表示。
- POST /v1/embeddings — 池化嵌入（用户）
- POST /v1/embeddings — token 级嵌入变体（用户）
- POST /pooling — 原始池化（公开）

### 横向扩展 token 推理（3 个端点）
用于分离式服务的 token 输入/token 输出生成，以及中止控制。
- POST /inference/v1/generate — token 输入/token 输出生成（用户）
- POST /inference/v1/abort_requests — 中止 token 请求（用户）
- POST /abort_requests — 旧版 token 中止别名（公开）

### Anthropic Messages API（2 个端点）
可直接替换的 Anthropic 风格 Messages 接口，包括 token 计数。
- POST /v1/messages — Anthropic Messages 创建（用户）
- POST /v1/messages/count_tokens — Anthropic token 计数（用户）

### 决策 API（2 个端点）
面向在选项之间进行选择而不是聊天的模型的结构化决策端点。
- POST /v1/decisions — 结构化决策（用户）
- POST /v1/systemone — 结构化决策，“system one”风格（用户）

### 模型目录（1 个端点）
让 OpenAI 兼容客户端发现正在提供的模型。
- GET /v1/models — 列出所服务的模型（用户）

### 生成式评分（1 个端点）
对生成的候选项进行评分，而不是提供聊天对话。
- POST /generative_scoring — 生成式评分（公开）
## 导览

### 第 1 步 — 熟悉的正门
新开发者首先看到的是一个标准 OpenAI 形态的菜单：chat、completions、responses 以及模型目录。你无需了解 vLLM 的内部机制就能构建应用；该服务器正努力成为一个即插即用的推理端点。

### 第 2 步 — 惊喜：集群控制室
但在这扇熟悉的大门背后，是一个大得多的运维面：sleep/wake、缓存重置、检查点、弹性伸缩、容错以及集合 RPC。这意味着 vLLM 不仅是在回答提示词；它还在管理 GPU 内存和集群状态，而其中许多控制项并不由 `--api-key` 覆盖，因此它们需要网络层面的保护。

### 第 3 步 — 热切换模型
当模型本身发生变化时，RL/权重更新组会接管：暂停生成、启动权重传输、更新权重、完成，并比较校验和。这就是训练循环中的握手，使运行中的服务器无需完全重启即可获取新权重。

### 第 4 步 — 将渲染与生成拆分
对于横向扩展的部署，vLLM 将廉价的文本/token 工作与昂贵的 GPU 解码分开：render 端点将 chat/completion/response 请求转换为 token ID，derender 端点将 token 转换回 API 响应，而 `/inference/v1/generate` 运行 tokens-in/tokens-out 循环。这就是装配线，让不同机器分别执行预处理、生成和后处理。

### 第 5 步 — 多种方言，多种模型形态
最后，服务器还学会了其他方言和非聊天任务：Anthropic Messages、Cohere/v2、embeddings、pooling、classification、scoring、reranking、decisions 以及 generative scoring。这个产品不再那么像“一个聊天端点”，而更像“一个服务基座，能够承载多种厂商兼容的 API 形态并运行多种模型。”
## 操作流程

### 打开模型选择器
**流程：** 打开模型选择器  
**标题：** 客户端检查服务器是否存活，然后加载用户可选择的模型列表。  
**副标题：** 3 个通道，4 个端点事件，用户等待 Models。

```mermaid
flowchart LR
  Health --> Models
  Models -.-> Diagnostics
```

**通道 1 · Health。** 该操作从一个低成本存活检查开始。`GET /health` 询问健康与就绪组服务器是否正在接受工作。该通道只读且非常快。它阻塞加载指示器的时间刚好足以避免显示空的模型选择器。

**通道 2 · Models。** 选择器现在向模型目录询问它能提供什么。`GET /v1/models` 返回所服务的模型名称和元数据。这是用户等待的通道；当它返回时，选择器填充。它仍然是只读的，因此服务器上没有任何更改。

**通道 3 · Diagnostics。** 在选择器响应返回后，UI 可以从可观测性与诊断组悄悄获取 `GET /version` 和 `GET /load`。这些填充版本文本和服务器负载徽章，而不会阻塞用户。该通道在响应返回后运行，因此它获得一条虚线箭头。

下一个操作是写入而不是读取：用户发送聊天消息，并等待答案被渲染、生成并转换回聊天形式。

### 通过横向扩展发送聊天消息
**流程：** 通过横向扩展发送聊天消息  
**标题：** 用户提交一条聊天消息；网关渲染它，运行生成，并对回复执行反渲染。  
**副标题：** 3 个通道，3 个端点事件，在 Generate 完成繁重工作后，用户等待 Derender。

```mermaid
flowchart LR
  Render --> Generate --> Derender
```

**通道 1 · Render。** 聊天消息首先到达横向扩展的 Render 组。`POST /v1/chat/completions/render` 应用聊天模板，对消息进行分词，并构建引擎能够理解的 token 级请求。该通道还不生成文本；它准备工作。它阻塞加载指示器，直到请求准备就绪。

**通道 2 · Generate。** 准备好的请求进入横向扩展的 token 推理组。`POST /inference/v1/generate` 将 token ID 和采样参数发送给引擎，并等待模型产生输出。这是繁重的通道，GPU 工作和 KV 缓存读取在此发生。它在模型解码时阻塞加载指示器。用户尚未看到聊天形式的答案。

**通道 3 · Derender。** 生成的 token 由横向扩展的 Derender 组转换回聊天形式。`POST /v1/chat/completions/derender` 将引擎输出转换为带有普通消息文本和完成详情的 `ChatCompletionResponse`。这是用户等待的最后一个通道；当它返回时，答案出现。在此流程中，响应之后没有通道运行。

现在离开用户视角：一个定时任务在无人值守时醒来，并要求引擎保存可重启的检查点。

### 捕获定时检查点
**流程：** 捕获定时检查点  
**标题：** 夜间编排器排空引擎，等待安全的检查点状态，对存储做快照，并恢复服务。  
**副标题：** 3 个通道，3 个端点事件外加重复的 Status 轮询，定时任务等待 Status。

```mermaid
flowchart LR
  Prepare -.-> Status
  Status --> Restore
```

**通道 1 · Prepare。** 定时任务从引擎生命周期与维护组开始。`POST /checkpoint/prepare` 要求引擎排空请求并释放不应在检查点中捕获的状态。它在进程启动后即返回，而不一定在引擎完全准备好后返回。这是第一个事件，任务不会把它当作终点线。

**通道 2 · Status。** 由于 prepare 提前返回，任务轮询 `GET /checkpoint/status`，直到引擎报告 `PREPARED`。`503` 表示“仍在工作”，`200` 表示“可以安全捕获”，`500` 表示失败。这是定时任务等待的通道；没有人工加载指示器，只有在 prepare 响应后运行的轮询循环。它属于同一个引擎生命周期与维护组。

**通道 3 · Restore。** 在编排器于 API 之外对存储做快照后，它调用 `POST /checkpoint/restore` 来恢复缓存并恢复服务。该端点可以安全地重复投递，因此已在进行的恢复仍可返回成功。这是最后一个通道；当它完成时，普通流量可以再次流动。

最后，一条仅限操作员的路径：管理员在流量仍在流动时交换模型权重，然后验证并恢复。

### 在不中断流量情况下热交换权重
**流程：** 在不中断流量情况下热交换权重  
**标题：** 操作员暂停准入，加载新的权重版本，验证它，并恢复生成。  
**副标题：** 4 个通道，6 个端点事件，管理员等待 Transfer。

```mermaid
flowchart LR
  Pause --> Transfer --> Verify --> Resume
```

**通道 1 · Pause。** 操作员首先使用运行时权重更新与生成控制组。`POST /pause?mode=wait` 停止接受新的生成工作，并等待引擎到达安全点。这在权重即将变化时保护进行中的请求。它阻塞管理员，直到引擎准备好进行维护。

**通道 2 · Transfer。** 繁重通道以 `POST /start_weight_update` 开始更新，用 `POST /update_weights` 发送新张量，并用 `POST /finish_weight_update` 提交。finish 调用还可以与基线进行比较。这是管理员的主要等待：新权重实际上在此处移入引擎。所有这些端点仅限管理员；普通用户从不调用它们。

**通道 3 · Verify。** 在让流量重新进入之前，管理员使用 `action=checksum` 或 `action=compare` 通过 `POST /weight_checker` 检查结果。匹配的基线确认新权重已正确落地。该通道在恢复之前阻塞管理员。如果失败，操作员可以在打开门之前修复更新。

**通道 4 · Resume。** 最后一次调用是 `POST /resume`，它让引擎再次接受生成流量。在该调用返回后，用户可以在新权重上正常聊天。此路径中没有响应后通道；管理员的最终响应就是 resume 结果。
## 端点序列

**端点：** `POST /scale_elastic_ep`
**标题：** 客户端请求 vLLM 调整其数据并行引擎池的大小。
**副标题：** 7 个参与者，18 条消息。

```mermaid
sequenceDiagram
  participant CL as Client
  participant MW as Scaling Middleware
  participant API as API Server
  participant EC as Engine Client
  participant CO as Elastic EP Coordinator
  participant ST as Coordination Store
  participant EN as EngineCore Ranks

  CL->>MW: POST /scale_elastic_ep
  MW->>API: allow when not scaling or retired
  API->>API: validate JSON request
  API->>API: read new_data_parallel_size and drain_timeout
  API->>EC: scale_elastic_ep size and timeout
  EC->>CO: prepare scale operation
  CO->>ST: create epoch and bootstrap
  CO->>ST: publish PREPARING and current_epoch
  CO->>EN: start handshake for new ranks
  EN-->>CO: new ranks ready
  CO->>ST: wait for commit_ready from old ranks
  CO->>EN: pause scheduler and commit prepared elastic EP
  EN-->>CO: local reconfiguration finished
  CO->>ST: mark COMPLETED
  CO->>EN: resume scheduler and update DP size
  CO-->>EC: scaling finished
  EC-->>API: success
  API-->>CL: JSON scaled to N engines
  Note over CL,EN: no async fan-out after response
```

### 消息
1. **Client -> Scaling Middleware**：POST /scale_elastic_ep (elastic_ep/middleware.py:45)
2. **Scaling Middleware -> API Server**：在未扩缩容或未退役时允许 (elastic_ep/middleware.py:51)
3. **API Server -> API Server**：校验 JSON 请求 (elastic_ep/api_router.py:30)
4. **API Server -> API Server**：读取 new_data_parallel_size 和 drain_timeout (elastic_ep/api_router.py:44)
5. **API Server -> Engine Client**：scale_elastic_ep 大小和超时 (elastic_ep/api_router.py:65)
6. **Engine Client -> Elastic EP Coordinator**：准备扩缩容操作 (external_elastic_ep.py:651)
7. **Elastic EP Coordinator -> Coordination Store**：创建 epoch 并引导 (external_elastic_ep.py:404)
8. **Elastic EP Coordinator -> Coordination Store**：发布 PREPARING 和 current_epoch (external_elastic_ep.py:423)
9. **Elastic EP Coordinator -> EngineCore Ranks**：为新 rank 启动握手 (external_elastic_ep.py:431)
10. **EngineCore Ranks -> Elastic EP Coordinator**：新 rank 已就绪 (external_elastic_ep.py:460)
11. **Elastic EP Coordinator -> Coordination Store**：等待来自旧 rank 的 commit_ready (external_elastic_ep.py:627)
12. **Elastic EP Coordinator -> EngineCore Ranks**：暂停调度器并提交已准备好的 elastic EP (external_elastic_ep.py:797)
13. **EngineCore Ranks -> Elastic EP Coordinator**：本地重配置完成 (external_elastic_ep.py:500)
14. **Elastic EP Coordinator -> Coordination Store**：标记为 COMPLETED (external_elastic_ep.py:822)
15. **Elastic EP Coordinator -> EngineCore Ranks**：恢复调度器并更新 DP 大小 (external_elastic_ep.py:830)
16. **Elastic EP Coordinator -> Engine Client**：扩缩容完成 (external_elastic_ep.py:782)
17. **Engine Client -> API Server**：成功 (elastic_ep/api_router.py:65)
18. **API Server -> Client**：JSON 已扩缩容至 N 个引擎 (elastic_ep/api_router.py:66)

### 描述
此端点完全同步：客户端等待，期间 API 服务器校验请求，引擎客户端准备并提交调整大小，协调存储与 EngineCore ranks 就新拓扑达成一致。响应后没有异步扇出，因此错误输入、drain 超时或意外失败会以 400、408 或 500 返回，而不是在后台静默重试。

### 关键要点
仅在新拓扑提交后响应；代价是缓慢或失败的扩缩容会阻塞调用方，并且没有尽力而为的响应后重试来掩盖这一点。