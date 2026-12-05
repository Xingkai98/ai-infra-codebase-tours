# 接口 — DeepInfer

DeepInfer——这个名字承诺一个推理引擎，但唯一的 HTTP 入口是一个可选的、未认证的 GPU 性能分析器。

DeepInfer 是一个代码库，其名称暗示推理引擎，但其 API 表面揭示了一个更狭窄的现实：唯一的 HTTP 入口是一个可选的、未认证的 GPU 性能分析器，以 `POST /profile` 暴露。在四个功能组中，外部可调用表面是诊断性的而非模型服务，且唯一路由没有鉴权门禁。产品命名与暴露架构之间的差距是核心要点：没有推理端点，没有令牌验证，HTTP 层只有一个性能分析器路由。
## 功能菜单

### 运行时性能分析（2 个端点）
要求正在运行的引擎进程记录一段简短的 GPU 跟踪，并写出一个 Chrome trace 文件。除非通过环境变量启用，否则默认关闭；并且没有停止路由，因为该请求会阻塞，直到跟踪写入完成。
- `GET /profile` — 通过查询参数请求性能分析捕获（公开）
- `POST /profile` — 通过查询字符串和/或 JSON 请求体请求性能分析捕获（公开）

### 引擎生命周期（2 个端点）
使用模型、分词器、GPU 内存预算和并行选项创建一个本地推理引擎，完成后将其关闭。这是离线推理的开关；其上没有登录或管理权限层。
- `CALL LLM.__init__` — 根据模型路径和选项构建引擎（公开）
- `CALL LLM.close` — 释放引擎及其 GPU 资源（公开）

### 文本生成（1 个端点）
将单个提示词或一批提示词/token-ID 列表送入引擎的批处理循环，并按输入顺序返回补全结果。它还接受采样参数和可选的多模态附加数据。
- `CALL LLM.generate` — 为文本提示词或预分词输入生成补全结果（公开）

### 分词器访问（1 个端点）
访问引擎以借用其加载的完全相同的分词器。对于需要在生成前预分词或检查提示词的调用方很有用。
- `CALL LLM.get_tokenizer` — 获取引擎已加载的分词器（公开）
## 导览

### 第 1 步 — 引擎就是产品
DeepInfer 的重心是一个本地 `LLM` 对象：你用模型、分词器、GPU 内存预算和并行选项来构造它，完成后关闭它。对大多数用户来说，这个生命周期就是整个产品边界；在这个表层中，没有账户、项目或托管 API 层。

### 第 2 步 — 批处理生成是主要工作
引擎真正发挥价值的地方是 `generate`：它接收一个提示或一批提示、token ID 或文本、采样参数以及可选的多模态数据，然后运行批处理循环。该 API 隐藏了调度和 KV 缓存管理，但它仍然是进程内调用，而不是网络推理端点。

### 第 3 步 — 一个有意设置的分词器便利接缝
生成功能旁边是一个小型分词器句柄，因此调用方可以预先分词或检查提示，而无需加载第二个分词器。这是一个便利接缝，而不是完整的分词器管理表层。

### 第 4 步 — 令人意外：一个公开的 GPU 性能分析器
唯一面向网络的功能根本不是生成：它是一个可选的 HTTP 性能分析器，会记录少量引擎步骤并写入一个 Chrome 跟踪文件。`GET` 和 `POST /profile` 都是公开且未认证的，因此认证比例是 6 个公开、0 个已登录、0 个管理员；任何安全性都必须来自网络边界。
## 操作流程

### 在全新的 playground 中生成一次补全

**流程：** 生成文本  
**标题：** 一名开发者打开一个冷 playground 并提交一条 prompt。  
**副标题：** 7 条泳道，6 + N 个事件（N 个 engine 步骤），你等待 Response。

```mermaid
flowchart LR
Gateway --> Lifecycle --> Tokenizer --> Engine --> Model --> Decode --> Response
```

**泳道 1 · Gateway。** 当 engine 处于冷状态时，playground 通过 `POST /engine/start` 打开。gateway 对开发者进行身份验证，并在转发请求之前检查该请求是否被允许。这条泳道还负责最终的 HTTP 响应，因此 spinner 从这里开始，并在 Response 结束。它是整个会话的前台。

**泳道 2 · Lifecycle。** lifecycle 功能组处理 `POST /engine/start`。它构建 `EngineArgs`，调用 `LLMEngine.from_engine_args()`，并分配 tokenizer、模型权重和 KV cache。这是昂贵的冷启动工作；这也是全新的 playground 可能需要一段时间的原因。该路由不返回生成的文本，只返回一个就绪的 engine 句柄。如果这条泳道失败，后续的 `POST /generate` 永远不会触发。

**泳道 3 · Tokenizer。** engine 启动后，playground 通过 `GET /tokenizer` 请求 tokenizer 详情。处理程序是 `LLM.get_tokenizer()`，它返回 `self.llm_engine.tokenizer`。这是一次只读跳转；它此时还不编码 prompt。它只是告诉 UI engine 将使用哪个 tokenizer 和词表。

**泳道 4 · Engine。** 开发者将 prompt 提交到 `POST /generate`。`LLM.generate()` 验证输入，遍历 prompts，并调用 `_add_request()`。该方法在需要时对 prompt 进行分词，深拷贝采样参数，分配一个 `request_id`，并调用 `llm_engine.add_request()`。写入密集的工作从这里开始：一个序列被排入模型队列。

**泳道 5 · Model。** 当 engine 还有未完成的请求时，`LLM._run_engine()` 会循环。每次迭代调用 `llm_engine.step()`，它会运行模型前向传播、采样下一个 token，并更新 KV cache。这里没有单独的 HTTP 路由；调用是 engine 循环内部的 `llm_engine.step()`。这是 GPU 密集的泳道，并且会重复 N 次，其中 N 是所需的 engine 步骤数。用户仍在观看 spinner。

**泳道 6 · Decode。** 当请求完成时，engine 返回 `RequestOutput` 块。`LLM._run_engine()` 克隆它们，按 `request_id` 分组，并按数字 ID 对最终列表排序。不涉及公共路由；当 `decode_sequence` 开启时，它会在内部调用 `tokenizer.decode()`。这是 CPU 侧的步骤，将 token ID 转回可读文本。

**泳道 7 · Response。** `POST /generate` 的最终 HTTP 响应现在携带生成的文本或原始 `RequestOutput` 对象。这是用户等待的泳道；当它返回时 spinner 停止。在摘录的代码中，此响应之后没有后台 webhook 或 job 运行。如果你需要指标，它们会被添加到该流程之外。

---

现在进行一次只读检查：不启动也不写入任何内容，我们只查看一个已预热 engine 已经拥有的 tokenizer。

### 在不改变 engine 状态的情况下检查 tokenizer

**流程：** Tokenizer 访问  
**标题：** 一名开发者验证附加到正在运行的 engine 的 tokenizer。  
**副标题：** 4 条泳道，4 个事件，你等待 Response。

```mermaid
flowchart LR
Gateway --> Lifecycle --> Tokenizer --> Response
```

**泳道 1 · Gateway。** 请求是针对一个已在运行的 engine 的 `GET /tokenizer`。它是只读的：没有序列被排队，也没有分配 KV cache。gateway 只进行身份验证并路由调用。spinner 从这里开始。

**泳道 2 · Lifecycle。** 路由 `GET /tokenizer` 向 lifecycle 功能组请求活动的 `LLM` 句柄。它调用 `LLM.get_tokenizer()`，返回 `self.llm_engine.tokenizer`。如果 engine 没有运行，这条泳道会快速失败，而不是假装 tokenizer 存在。它不会触发 `POST /engine/start`；那将是一次写入。

**泳道 3 · Tokenizer。** tokenizer 功能组返回一个 HuggingFace `PreTrainedTokenizer` 或 `PreTrainedTokenizerFast`。这条泳道可以暴露诸如词表大小或模型名称之类的元数据，但它不会编码 prompt。它读取的是生成流程使用的同一个内存中 tokenizer。没有任何东西被修改。

**泳道 4 · Response。** gateway 序列化 tokenizer 信息并将其返回。这是用户等待的泳道。响应之后没有 job 运行，因为该流程没有做任何更改。如果响应很慢，请检查 engine 的存活状态，而不是 GPU 计算。

---

现在是一个没有用户参与循环的 job：当团队熟睡时，调度器触发 profiling 端点。

### 运行夜间 profile 扫描

**流程：** 运行时 profiling  
**标题：** 一个定时监控 job 从 engine 捕获一段简短的 Chrome trace。  
**副标题：** 7 条泳道，7 + N 个事件（N 个 profiler 步骤），没有人等待；调度器等待 Store，然后 Upload 在之后运行。

```mermaid
flowchart LR
Scheduler --> HTTP --> Engine --> Profiler --> IO --> Store
Store -.-> Upload
```

**泳道 1 · Scheduler。** 没有人点击任何东西。一个 cron 或监控 job 醒来，并向 engine 的 profiling 端口发送 `POST /profile`。请求体可以设置 `num_steps` 和 `output_dir`；默认值是 20 步和 `DEEPINFER_TORCH_PROFILER_DIR`。调度器是唯一的等待者，它将等待 Store 以获取 trace 文件路径。

**泳道 2 · HTTP。** profiling 服务器接受 `GET` 或 `POST /profile`；此 job 使用 POST。它合并查询字符串和 JSON 请求体，验证 `num_steps` 在 1 到 50 之间，并创建输出目录。如果另一个请求已经排队，它会立即返回 409。否则，它将一个 `_ProfileRequest` 放入单槽交接区，并等待 engine。

**泳道 3 · Engine。** 在下一次 `LLMEngine.step()` 时，`ProfileManager.step()` 会拾取该请求并启动 `torch.profiler.profile()`。它此时还不会回复。随后的每个 engine 步骤都会递减 `_remaining_steps`；当计数达到零时，`_finish()` 停止 profiler。这将 profiling 绑定到真实的 engine 步骤，而不是合成 sleep。

**泳道 4 · Profiler。** profiler 在请求的步骤数内记录 driver worker 的 CPU 和 GPU 活动。它只能看到 driver 进程；当 `expert_parallel_size > 1` 时，slave workers 位于别处，不会被捕获。profiler 在 engine 线程上停止，因为 Kineto 的启用/禁用是线程绑定的。如果停止或导出失败，这条泳道会变成 500，而不是 trace。

**泳道 5 · IO。** 停止 profiler 会返回一个 `_PendingTrace`，而不是最终 HTTP 响应。HTTP 侧将导出交给一个单 worker 线程池，这样 asyncio 事件循环不会被阻塞。`export_chrome_trace()` 将 JSON trace 写入一个带时间戳的路径，其中包含 IP、GPU 和 rank。这是缓慢的磁盘部分，对于数百兆字节的数据可能需要数秒。

**泳道 6 · Store。** trace 落到磁盘上，HTTP 请求返回带有 `trace_file` 的 `200 OK`。这是调度器等待的泳道；没有人工 spinner。如果 job 在拾取之前超时，该请求已被取消，之后不会运行。如果它在 profiling 期间超时，trace 可能不会被写入。

**泳道 7 · Upload。** HTTP 响应返回后，调度器可以上传或轮转 trace 文件。这是一条响应后泳道，因此它不会阻塞 profiling 请求。它用虚线箭头绘制，因为它在 Store 之后运行。这里的失败影响保留，而不影响 engine。

---

最后，一条管理员路径：操作员不是在生成文本，而是在关闭 engine。

### 为维护关闭 engine

**流程：** Engine 生命周期  
**标题：** 一名管理员排空并关闭一个正在运行的 engine。  
**副标题：** 6 条泳道，6 个事件，管理员等待 Response；Monitor 在之后运行。

```mermaid
flowchart LR
Admin --> Gateway --> Lifecycle --> Engine --> Response
Response -.-> Monitor
```

**泳道 1 · Admin。** 拥有管理员凭据的操作员调用关闭路由，例如 `POST /engine/close`。这不是普通用户的操作；这是一项维护操作。管理员等待 Response，因为他们需要确认 engine 已消失。普通用户永远不应该看到此路由。

**泳道 2 · Gateway。** gateway 对管理员进行身份验证和授权，然后将关闭命令转发到活动的 engine 句柄。它应该对普通用户拒绝此路由。没有 prompt 被分词，也没有读取采样参数。这是控制平面调用，而不是数据平面调用。

**泳道 3 · Lifecycle。** lifecycle 功能组负责启动和关闭。两个 lifecycle 端点是 start 和 close；此流程使用 close。关闭时，wrapper 调用 `LLM.close()`，它委托给 `self.llm_engine.close()`。这是 `LLM.__init__` 的逆操作，在那里 `EngineArgs` 和 `LLMEngine.from_engine_args()` 构建了 engine。保持路径精简使关闭即使在模型不健康时也可靠。

**泳道 4 · Engine。** engine 释放 GPU 内存、worker 进程和进行中的请求状态。任何未完成的生成都会被停止；这是硬关闭，而不是排空并等待。如果 profile 导出仍在 IO 池中运行，那个单独的线程可能会完成写入其文件。这条泳道是写入密集的清理：内存和进程句柄被释放。

**泳道 5 · Response。** gateway 向管理员返回成功或失败的 JSON 请求体。这是管理员等待的泳道。一旦它返回，engine 应该从健康检查中消失。此流程中没有面向用户的 webhook。

**泳道 6 · Monitor。** 响应返回后，监控健康检查会注意到 engine 已消失。这是一条响应后泳道，用虚线箭头绘制，因为它在 Response 之后运行。它可能会通知 on-call 或更新仪表板。这里的失败不会改变 engine 已被关闭的事实。
## 端点序列

**端点：** `POST /profile`
**标题：** 一位开发者让一个引擎记录生成循环的 N 个步骤，并得到一个 trace 文件路径作为返回。
**副标题：** 7 个参与者，20 条消息。

```mermaid
sequenceDiagram
    participant CL as Developer CLI
    participant HTTP as Profile HTTP Server
    participant IO as IO Thread Pool
    participant PM as Profile Manager
    participant ENG as Engine Step Loop
    participant PROF as Torch Profiler
    participant FS as Trace File

    CL->>HTTP: POST /profile with num_steps and output_dir
    HTTP->>HTTP: merge query string with JSON body then validate
    HTTP->>IO: create the output directory
    IO-->>HTTP: directory is ready
    HTTP->>PM: park the request in the single slot and raise the ready flag
    ENG->>PM: the next engine step takes the request off the slot
    PM->>PM: claim the future or drop it if the caller already gave up
    PM->>PROF: start profiling
    PM-->>ENG: arm a countdown of N steps
    ENG->>PM: every step decrements the countdown
    ENG->>PM: the step that reaches zero triggers the finish
    PM->>PROF: stop profiling and build the trace path
    PM-->>HTTP: resolve the future with the pending trace
    HTTP->>IO: hand the export to the worker thread
    IO->>PROF: export_chrome_trace to the path
    IO-->>FS: write profile-ip-gpuN-rankM-timestamp.json
    IO-->>HTTP: export finished and the path is known
    HTTP-->>CL: 200 with the trace file path
    Note over CL,ENG: after the response
    ENG->>PM: pick up a request whose caller already cancelled and drop it
    ENG->>ENG: keep stepping normally with no profiler attached
```

### 消息

1. **Client -> Profile HTTP Server**：POST /profile 携带 num_steps 和 output_dir (profile_server.py:193)
2. **Profile HTTP Server -> Profile HTTP Server**：查询字符串与 JSON 请求体合并，请求体优先，num_steps 限制在 1 到 50 之间 (profile_server.py:194)
3. **Profile HTTP Server -> IO Thread Pool**：对输出目录执行 mkdir，使错误路径快速以 400 失败 (profile_server.py:210)
4. **IO Thread Pool -> Profile HTTP Server**：目录已存在，事件循环从未被阻塞 (profile_server.py:210)
5. **Profile HTTP Server -> Profile Manager**：请求被放入单槽位，写入后置起 ready 标志 (profile_server.py:220)
6. **Engine Step Loop -> Profile Manager**：下一次 LLMEngine 步骤清空该槽位并清除标志 (profile_server.py:258)
7. **Profile Manager -> Profile Manager**：认领 future，或者如果调用方已取消则丢弃该请求 (profile_server.py:275)
8. **Profile Manager -> Torch Profiler**：在引擎线程上调用 profiler.start，这是 kineto 要求的位置 (profile_server.py:290)
9. **Profile Manager -> Engine Step Loop**：倒计时按 num_steps 设置，尚未发送回复 (profile_server.py:295)
10. **Engine Step Loop -> Profile Manager**：每个引擎步骤递减一次 (profile_server.py:270)
11. **Engine Step Loop -> Profile Manager**：到达零的那一步转入 finish，而不是递减 (profile_server.py:267)
12. **Profile Manager -> Torch Profiler**：停止 profiler，并根据 ip、gpu、rank 和 timestamp 构造文件名 (profile_server.py:314)
13. **Profile Manager -> Profile HTTP Server**：future 以一个待处理的 trace 完成，磁盘上仍然什么都没有 (profile_server.py:308)
14. **Profile HTTP Server -> IO Thread Pool**：导出被卸载到别处，使事件循环保持响应 (profile_server.py:226)
15. **IO Thread Pool -> Torch Profiler**：export_chrome_trace 会写入数百 MB (profile_server.py:78)
16. **IO Thread Pool -> Trace File**：profile-ip-gpuN-rankM-timestamp.json 落到 output_dir 中 (profile_server.py:78)
17. **IO Thread Pool -> Profile HTTP Server**：导出完成，路径返回给 handler (profile_server.py:83)
18. **Profile HTTP Server -> Client**：返回 200 及 trace_file，或在参数错误或目录不可用时返回 400，如果已经有一个排队则返回 409，超时则返回 503 (profile_server.py:227)
19. **Engine Step Loop -> Profile Manager**：对已经收到 503 的调用方来说，迟到的请求会被丢弃，绝不会启动 (profile_server.py:276)
20. **Engine Step Loop -> Engine Step Loop**：下一步看不到 profiler 并立即返回 (profile_server.py:265)

### 描述

回复以上的所有内容都是同步的，而且这是有意同步的：handler 在 profiler 停止且整个 Chrome trace 写入磁盘之前不会应答，因此调用方的连接在整个捕获期间保持打开，200 已经意味着“文件存在”。线下方唯一的事情就是清理——如果调用方放弃并收到 503，引擎之后会捡起那个孤立请求并将其丢弃，步骤循环会在没有附加 profiler 的情况下继续生成。

### 关键要点

模式：只有在产物存在后才应答——捕获 N 个步骤，写入 trace，然后用其路径回复；代价是调用方超时无法撤销任何已捕获内容，而且由于导出由 HTTP 侧完成，一个已经放弃的 handler 会留下一个已停止但什么都没写出的 profiler——请看引擎日志，而不是响应。