# 接口 — LMDeploy

LMDeploy API Server —— 菜单中最大的部分不是聊天；它是一个包含 15 个端点的运维工具箱，用于健康检查、休眠/唤醒、权重切换和节点控制（层级：public = 无密钥，user = API 客户端，admin = 运维人员）。

lmdeploy 是一个 LLM 服务栈，其 API server 在推理之外提供了广泛的运维接口。代码库展示了六个功能组，其中最大的是一个包含 15 个端点的运维工具箱，用于健康检查、休眠/唤醒生命周期、运行时权重切换和节点控制，并划分为 public（无密钥）、user（API 客户端）和 admin（运维人员）层级。聊天功能是存在的——POST /v1/chat/completions 是图中所示的端点——但该 API 的重心是控制在线推理集群，而不仅仅是处理提示。
## 功能菜单

### 服务器运维、健康与权重手术（15 个端点）
运维人员在这里维持模型进程存活、暂停它、排空它，并替换其权重。这是聊天端点背后的控制室。
- GET /health — API 健康探测（公开）
- GET /health — 监控监听器健康探测（公开）
- GET /metrics — API Prometheus 指标（管理员，可选）
- GET /metrics — 监控监听器 Prometheus 指标（管理员，可选）
- GET /is_sleeping — 休眠状态（管理员）
- POST /sleep — 使引擎休眠（管理员）
- POST /wakeup — 唤醒引擎（管理员）
- GET /terminate — 终止 API 服务器（管理员）
- POST /abort_request — 中止请求或会话（管理员）
- POST /update_weights — 更新模型权重（管理员）
- GET /update_weights_from_ipc — 检查 IPC 权重更新就绪状态（管理员）
- POST /update_weights_from_ipc — 通过 IPC 接收权重（管理员）
- POST /init_weights_update_group — 初始化权重更新组（管理员）
- POST /update_weights_from_distributed — 接收分布式权重（管理员）
- POST /destroy_weights_update_group — 拆除权重更新组（管理员）

### 多节点代理与路由（10 个端点）
运维人员在这里注册模型服务器、监视节点状态，并将聊天流量发送到正确的后端。代理还承载 PD 分离的预热和缓存清理钩子。
- GET /v1/models — 代理的模型列表（公开）
- GET /nodes/status — 节点状态（管理员）
- POST /nodes/add — 添加节点（管理员）
- POST /nodes/remove — 移除节点（管理员）
- POST /nodes/terminate — 终止节点（管理员）
- GET /nodes/terminate_all — 终止所有节点（管理员）
- POST /distserve/connection_warmup — 预热 PD 连接（管理员）
- POST /distserve/gc — 收集迁移的缓存，未实现（管理员）
- POST /v1/chat/completions — 代理聊天分发（用户）
- POST /v1/completions — 代理补全分发（用户）

### 评分与 token 实用工具（7 个端点）
客户端在这里将提示词转换为 token、分数或决策结果，而不是自由形式聊天。这是更安静的评估与计数工作台。
- POST /v1/embeddings — 嵌入，turbomind 不支持（用户）
- POST /v1/encode — 编码/分词提示词（用户）
- POST /pooling — 奖励模型池化（用户）
- POST /get_ppl — 困惑度评分（用户）
- POST /v1/decisions — OpenAI 决策评分（用户）
- POST /v1/systemone — Systemone 决策评分（用户）
- POST /v1/messages/count_tokens — Anthropic token 计数（用户）

### 生成协议（5 个端点）
客户端在这里以自己已经使用的 API 方言请求文本。OpenAI chat/completions/Responses、Anthropic Messages 和原生 generate 都在此汇合。
- POST /v1/chat/completions — 模型服务器上的 OpenAI chat（用户）
- POST /v1/completions — 模型服务器上的 OpenAI 文本补全（用户）
- POST /generate — 原生 generate（用户）
- POST /v1/responses — OpenAI Responses（用户）
- POST /v1/messages — Anthropic Messages（用户）

### DistServe 分离控制（5 个端点）
引擎在这里协调独立的 prefill 和 decode 工作进程，并在它们之间移动缓存。这是用于 PD 分离式服务的底层管线。
- GET /distserve/engine_info — 引擎拓扑/配置信息（管理员）
- POST /distserve/p2p_initialize — 初始化 P2P 迁移（管理员）
- POST /distserve/p2p_connect — 连接 P2P 迁移（管理员）
- POST /distserve/p2p_drop_connect — 断开 P2P 迁移（管理员）
- POST /distserve/free_cache — 释放远程缓存（管理员）

### 模型发现（2 个端点）
客户端在这里发现服务器及其 Anthropic 兼容接口将接受哪些模型名称。
- GET /v1/models — 提供的模型列表（公开）
- GET /anthropic/v1/models — Anthropic 模型列表（公开）
## 导览

### 第 1 步 — 同一模型的多种面貌
用户可能以 OpenAI 聊天消息、OpenAI Responses 调用、Anthropic Messages 调用或 LMDeploy 原生 generate 调用的方式到来，而服务器会在他们所在之处予以对接。这种协议组合是产品最友好的技巧：无需重写每个客户端即可更换模型。

### 第 2 步 — 惊喜：比聊天更大的运维工具箱
在聊天协议之下，坐落着一个规模惊人的运维接口面：健康检查、休眠/唤醒、中止、终止，以及多条权重更新路径。这就是演示服务器与可在运行中排空、暂停和热切换的模型部署之间的区别。

### 第 3 步 — 代理是一个小型负载均衡器
除单个服务器之外，代理还增加了一个多节点路由接口面：注册节点、监视状态、终止节点，并将聊天或补全流量发送到正确的后端。它甚至具有 DistServe 预热和 cache-GC 钩子，因此它管理流量和生命周期，而不仅仅是透传请求。

### 第 4 步 — 评分是一等产品
菜单还揭示了一个隐藏在聊天端点旁边的评分与计数工作台：编码提示词、统计 token 数、计算困惑度、池化奖励模型输入，以及运行决策或 Systemone 评分。通俗地说，该技术栈既能写出答案，也能给输入打分。

### 第 5 步 — 分离式服务底层管道
最后，底层 DistServe 控制项表明，该服务器被设计为跨工作节点拆分推理：初始化并连接 P2P 会话、断开它们，以及释放远程缓存。这是服务拓扑机制，表明产品关心推理如何放置，而不仅仅是输出什么文本。
## 操作流程

### 浏览模型菜单并检查草稿的 token 账单
**流程：** 浏览模型菜单并检查草稿的 token 账单
**标题：** 一个 Anthropic 客户端选择模型，并在发送前预览 token 成本。
**副标题：** 4 条通道 · 2 个事件 · 用户在 Count 上等待

```mermaid
flowchart LR
    Client --> Models --> Count --> Tokenizer
```

**通道 1 · Client。** 用户打开一个 Anthropic 兼容的聊天客户端并选择一个模型。客户端首先通过 `GET /anthropic/v1/models` 请求菜单。这是只读发现，就像点餐前先看菜单。在此调用运行期间，用户会看到选择器正在加载。

**通道 2 · Models。** Anthropic 模型端点处理 `GET /anthropic/v1/models`。它读取共享服务器上下文中的模型列表，并将每个名称包装进一个 Anthropic 模型卡片。它还会为分页的客户端返回 first_id 和 last_id。不会创建引擎会话，也不会写入任何内容。

**通道 3 · Count。** 用户输入草稿后，客户端会携带必需的 `anthropic-version` 请求头调用 `POST /v1/messages/count_tokens`。该端点检查模型名称，将 Anthropic 消息和工具转换为 LMDeploy 的内部形式，并请求分词器渲染提示词。这仍然是只读操作：它统计提示词，但不生成也不预留会话。用户在此通道上等待 token 数量。

**通道 4 · Tokenizer。** 计数端点通过异步引擎运行聊天模板和分词器。`POST /v1/messages/count_tokens` 返回 `input_tokens` 作为成本预览。客户端可以在用户发送任何内容之前显示该数字。此响应返回后不会运行任何内容。

---

### 通过分离式代理发送流式聊天消息
**流程：** 通过分离式代理发送流式聊天消息
**标题：** 用户点击发送，代理将提示词工作与 token 生成拆分。
**副标题：** 6 条通道 · 3 个事件 · 用户在 Stream 上等待

```mermaid
flowchart LR
    Client --> Proxy --> Prefill --> Decode --> Stream
    Stream -.-> Cleanup
```

**通道 1 · Client。** 用户在聊天 UI 中输入消息并点击发送。客户端向代理发送 `POST /v1/chat/completions`，并带上 `stream: true`。这是写密集操作：它会创建会话、填充缓存并生成 token。加载指示器会一直显示，直到第一批流式内容到达。

**通道 2 · Proxy。** 多节点代理和路由层接收 `POST /v1/chat/completions`。它根据缓存的节点列表检查模型，并选择一个预填充节点。对于 DistServe，它将请求体重写为一个极小的预填充请求，带有 `max_tokens=1`、`stream=false`、`with_cache=true` 和 `preserve_cache=true`。然后它通过 `POST /v1/chat/completions` 调用预填充节点。用户仍在等待。

**通道 3 · Prefill。** 预填充引擎处理其 `POST /v1/chat/completions` 调用。它处理提示词，填充 KV 缓存，并返回 `cache_session_id`、`cache_block_ids` 和 `remote_token_ids`。该响应是解码侧的交接凭据。此通道是写密集的，因为它填充了解码请求将复用的缓存。代理现在知道提示词工作位于何处。

**通道 4 · Decode。** 代理选择一个解码节点，并确保预填充到解码的路径通过其 PD 连接池连接。它向解码节点发送 `POST /v1/chat/completions`，其中带有一个携带缓存交接的 `migration_request`。解码引擎从该缓存继续生成。在第一个分块返回之前，用户仍会看到加载指示器。

**通道 5 · Stream。** 解码节点通过代理将 SSE 分块流式返回给客户端。代理将其包装在其流式响应中，因此用户会看到文本逐 token 出现。这是用户等待的通道；当流开始到达时，加载指示器结束。直到最终的 `[DONE]` 分块，响应才算完成。

**通道 6 · Cleanup。** 流结束后，代理的后台任务调用其本地 `post_call` 记账，以减少未完成工作并记录延迟。聊天运行器和引擎清理会关闭会话并释放请求状态。此通道不调用任何公共端点；这是内部清理。由于它在响应返回后运行，因此用虚线箭头表示。

---

### 让代理心跳回收失效节点
**流程：** 让代理心跳回收失效节点
**标题：** 一个定时代理任务检查每个已注册节点并移除陈旧节点。
**副标题：** 5 条通道 · 3 个事件 · 无用户等待

```mermaid
flowchart LR
    Timer --> Nodes --> Health --> Registry --> Config
```

**通道 1 · Timer。** 代理中的一个守护线程按心跳间隔休眠并自行唤醒。它在没有任何用户或管理员请求的情况下运行 `remove_stale_nodes_by_expiration`。这是整个流程的定时触发。该任务存在是为了避免失效工作节点继续接收流量。

**通道 2 · Nodes。** 对于此跟踪，假设节点管理器中有三个已注册的节点 URL。代理逐一遍历它们。这是扇出点：一次定时器触发变成三次健康检查。节点列表来自缓存的注册状态，而不是来自用户。

**通道 3 · Health。** 对于每个节点，代理向该节点的 API 服务器发送 `GET /health`。这在此跟踪中产生三个端点事件。管理端点返回引擎健康监控器的快照，例如 healthy、sleeping 或 unhealthy。非 200 响应或连接错误会将该节点标记为陈旧。

**通道 4 · Registry。** 对于每个陈旧节点，代理调用其本地 `remove` 方法。这会从内存路由表中删除该节点，并从 PD 连接池中注销它。不涉及 `POST /nodes/remove` HTTP 调用；这是代理内部记账。健康节点保留在注册表中。

**通道 5 · Config。** 代理重写其 `proxy_config.json` 缓存，以便重启后不会让失效节点回来。新请求停止路由到该 URL。下一次心跳重复同样的清扫。没有任何用户等待这些操作。

---

### 在运行中的引擎上热交换权重
**流程：** 在运行中的引擎上热交换权重
**标题：** 管理员将引擎置于 IPC 就绪状态，更新权重并恢复服务。
**副标题：** 6 条通道 · 8 个事件 · 管理员在 Weights 上等待

```mermaid
flowchart LR
    Admin --> Health --> Sleep --> Status --> Weights --> Restore
```

**通道 1 · Admin。** 操作员打开管理控制台或 curl 会话并开始权重交换。这是仅管理员操作，因为它会更改引擎生命周期和模型权重。操作员首先希望在触碰任何东西之前获得安全基线。下面的每一步都阻塞于前一步。

**通道 2 · Health。** 操作员调用 `GET /health` 读取引擎健康监控器的快照。然后 `GET /is_sleeping` 检查引擎是否已经休眠。这些是只读检查，用于告诉管理员是否可以安全继续。不会创建生成或会话。

**通道 3 · Sleep。** 管理员调用 `POST /sleep?level=2` 让引擎休眠并释放 KV 缓存。然后 `POST /wakeup?tags=weights` 在不恢复 KV 缓存的情况下带回权重。这是 IPC 更新路径期望的状态：休眠且 `kv_cache` 不可用。引擎更改状态期间，管理员会等待。

**通道 4 · Status。** 管理员调用 `GET /update_weights_from_ipc` 询问 checkpoint-engine 工作进程是否就绪。该端点检查 PyTorch CUDA 后端、工作进程状态和休眠标签。它返回一个就绪标志和一条说明任何缺失条件的消息。如果未就绪，管理员在此停止。

**通道 5 · Weights。** 管理员发送带有 checkpoint-engine IPC 请求的 `POST /update_weights_from_ipc`。如果引擎未准备好，该端点会拒绝更新，然后通过 CUDA IPC 接收权重。成功后，它调用 `complete_weights_update`，以便引擎知道交换已完成。这是实际的权重手术，也是管理员等待的通道。

**通道 6 · Restore。** 管理员调用 `POST /wakeup` 让引擎恢复正常服务。然后 `GET /health` 和 `GET /is_sleeping` 确认引擎健康且已唤醒。这些调用发生在管理员操作完成之前，因此响应之后没有任何隐藏内容。现在流量可以路由回更新后的引擎。
## 端点序列

**端点：** `POST /v1/messages/count_tokens`
**标题：** Anthropic 客户端在发送前预览草稿的 token 账单。
**副标题：** 5 个参与者，9 条消息。

```mermaid
sequenceDiagram
    participant CL as Anthropic Client
    participant API as API Server
    participant CT as Count Tokens Endpoint
    participant AE as Async Engine
    participant TK as Chat Template + Tokenizer

    Note over CL: model already chosen from the model menu
    CL->>API: POST count_tokens with anthropic-version header
    API->>CT: dispatch Anthropic count route
    CT->>CT: validate model and convert messages and tools
    CT->>AE: render prompt for token counting
    AE->>TK: apply chat template and tokenize
    TK-->>AE: prompt token ids
    AE-->>CT: input_tokens count
    CT-->>API: Anthropic count response
    API-->>CL: 200 JSON with input_tokens
    Note over CT,AE: all work is synchronous and no session is created
    Note over CL,API: no background work follows this response
```

### 消息

1. **Client -> API Server**：使用 anthropic-version 请求头 POST /v1/messages/count_tokens (lmdeploy/serve/anthropic/router.py:18)
2. **API Server -> Count Tokens Endpoint**：Anthropic 路由器分派到 messages_count_tokens 注册项 (lmdeploy/serve/openai/api_server.py:488)
3. **Count Tokens Endpoint -> Count Tokens Endpoint**：校验模型，并将消息和工具转换为 LMDeploy 形式 (lmdeploy/serve/anthropic/router.py:18)
4. **Count Tokens Endpoint -> Async Engine**：请求引擎渲染用于计数的提示词 (lmdeploy/serve/anthropic/router.py:18)
5. **Async Engine -> Chat Template + Tokenizer**：应用聊天模板和分词器 (lmdeploy/serve/openai/api_server.py:216)
6. **Chat Template + Tokenizer -> Async Engine**：返回提示词 token id (lmdeploy/serve/openai/api_server.py:216)
7. **Async Engine -> Count Tokens Endpoint**：返回 input_tokens 计数 (lmdeploy/serve/anthropic/router.py:18)
8. **Count Tokens Endpoint -> API Server**：使用 input_tokens 构建 Anthropic 计数响应 (lmdeploy/serve/anthropic/router.py:18)
9. **API Server -> Client**：包含 input_tokens 且未创建会话的 200 JSON 响应 (lmdeploy/serve/anthropic/router.py:18)

### 描述
所有事情都在响应前同步发生：路由器校验并转换 Anthropic 请求，引擎渲染提示词，分词器返回计数。响应之后没有异步扇出，也不会创建引擎会话，因此客户端可以立即展示 token 账单并安全重试。

### 关键要点
只读预览，而不是快速响应的扇出：客户端快速获得 token 账单，并且没有需要回滚的异步工作，因为没有任何写入。