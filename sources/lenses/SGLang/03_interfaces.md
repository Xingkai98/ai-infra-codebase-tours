# 接口 — SGLang

SGLang —— 令人意外的是，有多少 API 接口面专门用于在模型运行时更改、检查和卸载模型，而不仅仅是提供模型服务。

sglang 是一个 LLM 服务运行时和 HTTP API，它将 OpenAI 风格的推理端点与实时模型控制平面配对：在服务器运行时加载、检查、交换和卸载模型。该代码库公开了 14 个功能组，具有 public、user 和 admin 边界，并且 API 接口面明显偏向运行时模型生命周期操作，而不仅仅是生成。`POST /v1/responses` 已端到端绘制成图，因此该页面既可作为端点映射，也可作为控制平面清单。
## 功能菜单

### OpenAI 兼容推理（16 个端点）
进入模型的熟悉 OpenAI 形态入口：completions、chat、embeddings、scoring、audio、reranking 和响应检索。大多数应用代码会位于此处。
- POST /v1/completions — 文本补全（用户）
- POST /v1/chat/completions — 聊天补全（用户）
- POST /v1/embeddings — 嵌入（用户）
- POST /v1/classify — 分类（用户）
- POST /v1/tokenize — 对文本进行 tokenize（用户）
- POST /tokenize — 隐藏的 tokenize 别名（用户）
- POST /v1/detokenize — 对 token 进行 detokenize（用户）
- POST /detokenize — 隐藏的 detokenize 别名（用户）
- POST /v1/audio/transcriptions — 音频转写（用户）
- WS /v1/realtime — 实时转写 websocket（用户）
- POST /v1/score — 对查询/项目评分（用户）
- POST /v1/decisions — 带类型的决策/评分（用户）
- POST /v1/responses — Responses API（用户）
- GET /v1/responses/{response_id} — 检索响应（用户）
- POST /v1/responses/{response_id}/cancel — 取消后台响应（用户）
- POST|PUT /v1/rerank — 重排序文档（用户）

### 模型生命周期与权重更新（16 个端点）
在服务器保持运行的情况下热切换并检查模型：权重传输组、tensor/IPC/分布式更新、版本和校验和。
- POST /update_weights_from_disk — 从磁盘加载权重（管理员）
- POST /init_weights_send_group_for_remote_instance — 初始化远程权重发送组（管理员）
- POST /send_weights_to_remote_instance — 向远程实例发送权重（管理员）
- GET /get_remote_instance_transfer_engine_info — 已弃用的远程传输引擎信息（管理员）
- GET /remote_instance_transfer_engine_info — 按 rank 获取远程传输引擎信息（管理员）
- POST /init_weights_update_group — 初始化权重更新组（管理员）
- POST /destroy_weights_update_group — 销毁权重更新组（管理员）
- POST /update_weights_from_tensor — 从张量更新权重（管理员）
- POST /begin_weight_update — 打开权重更新会话（管理员）
- POST /end_weight_update — 关闭权重更新会话（管理员）
- POST /plugin_weight_update — 接收插件传输的权重（管理员）
- POST /update_weights_from_distributed — 分布式权重更新（管理员）
- POST /update_weights_from_ipc — IPC 权重更新（管理员）
- POST /update_weight_version — 提升权重版本（管理员）
- GET|POST /get_weights_by_name — 读取指定名称的权重（管理员）
- GET|POST /weights_checker — 计算权重校验和（管理员）

### 发现与模型信息（11 个端点）
加载了什么模型、服务器启动时使用了什么配置，以及每个 DP rank 承担了多少负载。
- GET /get_model_info — 已弃用的模型信息（公开）
- GET /model_info — 已加载模型信息（公开）
- GET /get_server_info — 已弃用的服务器信息（管理员）
- GET /server_info — 启动配置和实时调度器状态（管理员）
- GET /v1/models — 列出 OpenAI 模型（公开）
- GET /v1/models/{model:path} — 检索 OpenAI 模型（公开）
- GET /v1/model_info — 扩散模型路径信息（公开）
- GET /v1/models — 列出扩散模型（公开）
- GET /v1/models/{model:path} — 检索扩散模型卡（公开）
- GET /v1/actions/metadata — 动作模型元数据（公开）
- GET /v1/loads — 调度器负载指标（管理员）

### 健康、就绪与根路径（11 个端点）
为编排器、负载均衡器、SageMaker 以及 encoder/bootstrap sidecar 提供低成本的存活与就绪信号。
- GET|HEAD / — 根状态；SGLang 或 Ollama 根路径（公开）
- GET /ready — 主就绪状态（公开）
- GET /health — 主存活状态（公开）
- GET /health_generate — 通过生成一个 token 检查主健康状态（公开）
- GET /ping — SageMaker 健康检查（公开）
- GET /health — 编码器存活状态（公开）
- GET /health_generate — 通过虚拟编码检查编码器健康状态（公开）
- GET /health — bootstrap 存活状态（公开）
- GET /ping — 虚拟健康检查辅助端点（公开）
- GET /health — 虚拟健康检查辅助端点（公开）
- GET /health_generate — 虚拟健康检查辅助端点（公开）

### 缓存与 HiCache（10 个端点）
管理服务器对过去的记忆：radix-cache 刷新、HiCache 后端附加/分离、外部 ngram 语料库以及 L3 布局。
- GET|POST /flush_cache — 刷新 radix 缓存（管理员）
- POST /add_external_corpus — 添加 ngram 语料库（管理员）
- POST /remove_external_corpus — 移除语料库（管理员）
- GET /list_external_corpora — 列出语料库（管理员）
- POST /hicache/storage-backend/clear — 清空 HiCache 存储（管理员）
- PUT /hicache/storage-backend — 附加 HiCache 后端（管理员）
- DELETE /hicache/storage-backend — 分离 HiCache 后端（管理员）
- GET /hicache/storage-backend — HiCache 状态（管理员）
- PUT|DELETE /unified-cache/external-linker — 附加/分离外部缓存链接器（管理员）
- GET /get_hicache_l3_cache_layout — L3 对象键布局（管理员）

### 性能分析、追踪与监控（10 个端点）
用于性能工作的运维实验台：主运行时和编码器上的 profiler 启动/停止、trace level、GC 冻结、专家分布和指标。
- GET|POST /start_profile — 启动主运行时 profiler（管理员）
- GET|POST /stop_profile — 停止主运行时 profiler（管理员）
- GET|POST /start_profile — 启动编码器 profiler（管理员）
- GET|POST /stop_profile — 停止编码器 profiler（管理员）
- GET|POST /set_trace_level — 设置 trace level（管理员）
- GET|POST /freeze_gc — 冻结垃圾回收（管理员）
- GET|POST /start_expert_distribution_record — 开始专家分布记录（管理员）
- GET|POST /stop_expert_distribution_record — 停止专家分布记录（管理员）
- GET|POST /dump_expert_distribution_record — 转储专家分布记录（管理员）
- GET /metrics — Prometheus 抓取（管理员）

### 管理控制与运行时状态（9 个端点）
无需更改模型权重即可改变服务器行为或容量的运行时控制手段。
- POST|PUT /set_internal_state — 覆盖内部服务器参数（管理员）
- POST /dumper/{method} — 转发 dumper 控制调用（管理员；有条件）
- GET|POST /configure_logging — 更改请求日志记录（管理员）
- GET|POST /slow_down — 为测试故意减慢引擎（管理员）
- POST /pd_role_switch — 在运行时切换 prefill/decode 角色（管理员）
- POST /pause_generation — 暂停生成（管理员）
- POST /continue_generation — 恢复生成（管理员）
- GET|POST /release_memory_occupation — 释放 GPU 内存（管理员）
- GET|POST /resume_memory_occupation — 恢复 GPU 内存（管理员）

### 供应商兼容 API（9 个端点）
让客户端能够使用 Ollama、Anthropic、System One、SageMaker 或 Vertex 方言的兼容层。
- POST /api/chat — 兼容 Ollama 的聊天（用户）
- POST /api/generate — 兼容 Ollama 的生成（用户）
- GET /api/tags — 兼容 Ollama 的模型列表（公开）
- POST /api/show — 兼容 Ollama 的模型信息（公开）
- POST /v1/messages — Anthropic Messages API（用户）
- POST /v1/messages/count_tokens — Anthropic token 计数（用户）
- POST /v1/systemone — System One 决策（用户）
- POST /invocations — SageMaker 分发到 OpenAI 路由（用户）
- POST /vertex_generate — Vertex AI 预测（用户）

### 原生推理与请求实用工具（8 个端点）
原生 SGLang 请求路径，以及应用代码使用的会话和文本解析辅助工具。
- POST|PUT /generate — 原生生成（用户）
- POST|PUT /encode — 原生嵌入（用户）
- POST|PUT /classify — 原生分类/奖励（用户）
- POST /abort_request — 中止请求（用户）
- GET|POST /open_session — 打开会话（用户）
- GET|POST /close_session — 关闭会话（用户）
- POST /parse_function_call — 从文本解析工具调用（用户）
- POST /separate_reasoning — 从文本中拆分推理（用户）

### LoRA 适配器（7 个端点）
加载、卸载、合并和列出文本与扩散 transformer 的适配器。
- POST /load_lora_adapter — 从路径加载文本 LoRA（管理员）
- POST /load_lora_adapter_from_tensors — 从张量加载文本 LoRA（管理员）
- POST /unload_lora_adapter — 卸载文本 LoRA（管理员）
- POST /v1/set_lora — 设置扩散 LoRA（管理员）
- POST /v1/merge_lora_weights — 合并扩散 LoRA（管理员）
- POST /v1/unmerge_lora_weights — 取消合并扩散 LoRA（管理员）
- GET /v1/list_loras — 列出扩散 LoRA（公开）

### 编码器解耦（4 个端点）
编码器 worker 的点对点数据平面：将媒体转换为嵌入、暂存/发送它们，并交换解码器所需的元数据和目标 URL。
- POST /encode — 将图像/音频编码为嵌入（公开/对等）
- POST /send — 推送暂存的 Mooncake 嵌入（公开/对等）
- POST /scheduler_receive_meta_data — 获取编码元数据（公开/对等）
- POST /scheduler_receive_url — 注册嵌入目标（公开/对等）

### 多模态生成动作（3 个端点）
用于机器人风格模型的实时和批量动作/策略端点，包括 OpenPI websocket 兼容性。
- POST /v1/actions/generations — 批量动作生成（用户）
- WS /v1/actions/realtime — 流式动作生成（用户）
- WS /openpi/policy — OpenPI 策略流（用户）

### 弹性 EP 扩缩容（2 个端点）
面向 dp_attention 部署的异步专家并行扩容及其状态镜像。
- POST /scale_elastic_ep — 请求异步 EP 扩容（管理员）
- GET /is_scaling_elastic_ep — 镜像的扩缩容状态（管理员）

### 传输引擎引导（2 个端点）
一个按 rank 的小型注册服务，用于告知对等方传输引擎内存所在位置。
- PUT /register_transfer_engine_info — 注册 rank 传输引擎信息（管理员）
- GET /get_transfer_engine_info — 读取 rank 传输引擎信息（公开）
## 导览

### 第 1 步 — 前门：一个模型，多种方言
重心仍然在推理上：原生 `/generate`、OpenAI chat/completions、embeddings、reranking，外加 Ollama、Anthropic、SageMaker、Vertex 和 System One 适配器。客户端可以用几乎任何流行的模型服务方言接入，最终仍然落到同一个调度器上。

### 第 2 步 — 惊喜：用于热插拔模型的控制平面
如果推理是前门，那么最大的后室就是权重管理：从磁盘、tensor、IPC、分布式组、远程实例、版本和校验和进行更新。这不是一台“加载一次然后重启”的服务器；它生来就支持在运行过程中重新配置。

### 第 3 步 — 缓存是一个产品表面
一旦模型可以被替换，下一个问题就是它记住什么：radix-cache 刷新、HiCache attach/detach/clear、外部 ngram 语料库以及 L3 layout 查找。这里的缓存不是实现细节；它是运维人员管理的资源。

### 第 4 步 — 解耦有它自己的迷你 API
编码器路由将多模态工作从主进程中拆分出去：`/encode`、`/send`、元数据交换、目标注册，以及用于 rank info 的 transfer-engine 引导。这套机制让媒体编码可以作为独立、可发现的 worker 池运行。

### 第 5 步 — 用于动作和策略模型的独立侧翼
`/v1/actions` 和 `/openpi/policy` 端点表明，SGLang 还服务于机器人风格和实时策略工作负载，而不仅仅是文本、图像或 embeddings。扩散模型发现和 LoRA 路由进一步说明，这是一个多模型服务家族。

### 第 6 步 — 预警线与实验台
健康与就绪探针无处不在，第二组 profiling、tracing、expert-distribution 和 metrics 端点则为运维人员提供了一个用于诊断运行时的实验室。管理/控制端点与公共推理端点的比例就是线索：这个产品既为应用开发者构建，也同样为运维人员构建。
## 操作流程

### 在首次提示前选择模型

**流程：** 在首次提示前选择模型
**标题：** 聊天 UI 加载其模型选择器，然后检查所选模型实际能做什么
**副标题：** 4 条泳道 · 4 次端点调用 · 你在 Catalog 上等待列表，然后在点击时等待 Detail

```mermaid
flowchart LR
  Client --> Catalog --> Detail --> Capabilities
  Capabilities -.-> Metrics
```

**泳道 1 · Client。** 选择器挂载后立即询问服务器有什么：`GET /v1/models`，即 OpenAI 兼容的发现端点。不会生成任何内容——处理程序读取所服务的模型名，并且如果启用了 LoRA，则读取适配器注册表，然后返回一个 `ModelList`。这是 API 中最便宜的调用，并且在引擎尚未预热哪怕一个 token 之前调用也是安全的。

**泳道 2 · Catalog。** 每张返回的卡片携带 `id`、`root` 和 `max_model_len`，UI 用它们来确定其上下文计量器的大小。已加载的 LoRA 适配器会作为额外卡片出现，其 `parent` 指向基础模型。这是一个静态货架：没有每请求状态，没有调度，也没有 GPU。

**泳道 3 · Detail。** 当用户点击某个模型时，UI 通过 `GET /v1/models/{model}` 进行确认。拼写错误会以 404 返回，并带有 OpenAI 形状的 `model_not_found` 信封，因此它会在首次提示之前而不是之后被捕获。仍然完全是只读的。

**泳道 4 · Capabilities。** 另外两次读取决定输入区显示什么：`GET /model_info` 用于获取 `is_generation`、`weight_version`、`reasoning_parser`、`has_image_understanding`、`has_audio_understanding` 以及嵌入方案；`GET /server_info` 用于获取解析后的启动配置以及实时调度器状态。正是这些让图片回形针出现或保持隐藏。在最后一个响应之后，指标中间件记录这四次调用——这是原本只读手势中唯一的响应后工作。

那纯粹是读取；现在相反——一个在用户看到任何一个字符之前就要写入四个服务的手势。

### 附加一张照片并询问里面有什么

**流程：** 附加一张照片并询问里面有什么
**标题：** 一条聊天消息经由预填充、独立的视觉编码器、一次传输跳转和解码扇出
**副标题：** 6 条泳道 · Mooncake 路径上 7 次端点调用 · 你在 Decode 上等待第一个 token

```mermaid
flowchart LR
  Client --> Router --> Prefill --> Encoder --> Transfer --> Decode
  Router -.-> Abort
  Decode -.-> Metrics
```

**泳道 1 · Client。** 用户附加一张照片，输入“这里面有什么？”，并发送一个 OpenAI 形状的请求 `POST /v1/chat/completions`；发送按钮变成旋转指示器。到这里，用户的手势就结束了——下面的一切都是服务器在把消息扇出。

**泳道 2 · Router。** Rust 路由器将聊天请求体转换为引擎的原生形状，并在 PD 引擎上调用 `POST /generate`，以 SSE 打开回复。引擎运行其 JSON 契约校验门（`generate_contract_error`），并移交给 `serve_generate_request`，后者流式发送以 `[DONE]` 结束的 `data: {...}` 事件。路由器缓冲第一帧，这样早期失败仍能作为 HTTP 错误报告，而不是变成损坏的流。

**泳道 3 · Prefill。** 预填充调度器看到一张图像，并且不会自己运行视觉塔——它告诉编码器结果应该落在哪里：`POST /scheduler_receive_url`，携带 `req_id`、部件数量和解码器的接收 URL。注册发生在处理任何像素之前，因此编码器永远不必猜测目的地。在 DP 模式下，分发器将请求扇出到各个工作进程。

**泳道 4 · Encoder。** 这是编码器分离组在做真正的工作：`POST /encode` 校验请求、解码图像、运行视觉 Transformer、暂存嵌入，并发布其大小。多图像请求会以多个 `/encode` 调用的形式到达，每个部件一次。卡住的编码器会在这里表现为该调用上的 5xx，而不是解码器静默挂起。

**泳道 5 · Transfer。** 两个小端点把嵌入跨过间隙传输。`POST /scheduler_receive_meta_data` 会阻塞，直到编码发布 `embedding_size`、`embedding_len` 和 `embedding_dim`（如果一直没有发布则返回 504），这样接收方就能确定其缓冲区大小。`POST /send` 在 Mooncake 部署上驱动 RDMA 推送，而 zmq 后端会完全跳过它，因为 zmq 后端在 `/encode` 期间内联交付。

**泳道 6 · Decode。** 解码器现在拥有提示 token 加上图像嵌入，并开始生成；token 经由预填充流回，从路由器流出，并作为 OpenAI 数据块进入客户端。旋转指示器在第一个 token 时清除，而不是最后一个。如果用户在中途关闭标签页，路由器的丢弃保护会发送 `POST /abort_request`，携带请求的 `rid`，这样就不会有人继续为一个空房间生成，并且指标会在流关闭后写入。

现在完全移除人类——下一个流程按定时器运行，并且是决定上面的服务器是否会有流量的东西。

### 自行触发的健康探针

**流程：** 自行触发的健康探针
**标题：** 编排器按计划唤醒，并构造一个很小的真实请求，只是为了证明引擎没有卡住
**副标题：** 5 条泳道 · 4 次端点调用外加一次内部虚拟生成 · 没有用户等待；编排器在 Verdict 上等待

```mermaid
flowchart LR
  Orchestrator --> Ready --> Health --> Engine --> Verdict
  Verdict -.-> Metrics
```

**泳道 1 · Orchestrator。** kubelet、负载均衡器或 SageMaker 健康检查器按定时器唤醒，并探测每个副本。它首先询问 `GET /ready`，因为这是一次廉价的标志检查，然后询问 `GET /health`（别名为 `/health_generate`），后者被允许真正驱动引擎。在 SageMaker 上，等价物是 `GET /ping`，它必须在两秒内应答。

**泳道 2 · Ready。** `GET /ready` 调用 `tokenizer_manager.is_ready()`，并在不接触 GPU 的情况下返回 200 或 503。这条泳道使仍在加载的副本不进入负载均衡器，并在优雅排空期间将其切出。它故意是信息最少且最快的检查。

**泳道 3 · Health。** `GET /health` 构建一个单 token 的虚拟 `GenerateReqInput`——唯一的 `health_check_` rid、`input_ids=[0]`、`max_new_tokens=1`、`temperature=0`、`log_metrics=False`——除非生成被禁用或设置了诊断绕过环境变量。在 P/D 模式下，它会打上假的 bootstrap 主机和房间，这样探针就永远不会等待对等方。然后处理程序每秒轮询一次 `last_receive_tstamp`，直到 `HEALTH_CHECK_TIMEOUT`，默认 20 秒。

**泳道 4 · Engine。** 虚拟 token 会经过与真实请求相同的 tokenizer → scheduler → detokenizer 路径，这正是重点：卡住的调度器或死掉的集合通信会在这里显现，即使进程在操作系统看来仍然存活。编码器服务器有一个此泳道的同类版本——它的 `/health` 在编码分发锁下对 32×32 PNG 或 10 ms WAV 静音运行一次真正的编码，这样探针就永远不会与实时流量冲突。

**泳道 5 · Verdict。** 如果任何回复在超时内到达，处理程序返回 200 并将服务器标记为 `Up`；否则将其标记为 `UnHealthy` 并返回 503，以便编排器重启或驱逐该副本。键盘前没有人在等待——编排器在等待。响应之后，Prometheus 中间件增加响应计数器，这就是“它在抖动吗？”如何变成一张图，而不是一场日志搜寻。

还有一个，而且这个是被锁定的：它会改变每个未来请求所看到的内容，因此需要管理员密钥。

### 热切换新微调的权重

**流程：** 热切换新微调的权重
**标题：** 操作员暂停服务，在每个 rank 上加载新权重，提升版本，清除缓存，然后恢复
**副标题：** 5 条泳道 · 6 次端点调用 · 操作员在 Loader 上等待，这可能耗时数分钟

```mermaid
flowchart LR
  Operator --> Gate --> Loader --> Publish --> Resume
  Resume -.-> Metrics
```

**泳道 1 · Operator。** 发布脚本或值班工程师发送带有模式的 `POST /pause_generation`，然后发送带有新 `model_path` 和 `load_format` 的 `POST /update_weights_from_disk`，之后再发送 `POST /continue_generation`。这些属于模型生命周期和权重更新组。终端会阻塞在中间那个调用上——这正是它的意义所在。

**泳道 2 · Gate。** 应用前面的 API 密钥中间件将 bearer token 与 `(api_key, admin_api_key)` 进行比较，并且只允许携带管理员密钥的这些写入通过。普通推理 token 会在这里、任何处理程序运行之前失败。正是这条泳道使整个流程仅限管理员，而不是“任何拥有 URL 的客户端”。

**泳道 3 · Loader。** `POST /update_weights_from_disk` 将 `UpdateWeightFromDiskReqInput` 交给 tokenizer manager，后者暂停调度，将权重加载到每个 TP/PP rank，并用 `{success, message, num_paused_requests}` 应答。对于原地量化的检查点，`POST /begin_weight_update` 和 `POST /end_weight_update` 包围此调用，以便量化张量可以最终确定。如果操作员跳过了显式暂停，加载器会自行暂停——显式暂停只是让它变得可预测。

**泳道 4 · Publish。** `POST /update_weight_version` 提升客户端读回的版本，而 `POST /flush_cache` 丢弃 radix 缓存，这样用旧权重计算出的任何前缀都不会存活到由新权重服务的请求中。两者在请求仍在运行时都会拒绝——版本端点需要空闲引擎，而缓存端点如果生成处于活动状态则返回 400，这就是联锁。后续的 `GET /model_info` 现在会报告新的 `weight_version`。

**泳道 5 · Resume。** `POST /continue_generation` 将暂停标志翻转回来，排队的流量开始针对新权重进行调度。指标和访问日志在响应之后写入，后来的变更冻结审计会在这里读取是谁在何时做的。

同样的管理员门，不同的节奏：最后一个流程在工作完成很久之前就交回一张收据。

### 扩展专家并行组

**流程：** 扩展专家并行组
**标题：** SRE 请求一个更大的 EP 组，得到受理，然后轮询直到重新分片完成
**副标题：** 4 条泳道 · 2 个端点，其中一个被轮询 · 操作员在 Scale 上等待受理，然后在 Poll 上等待完成

```mermaid
flowchart LR
  Operator --> Gate --> Scale
  Scale -.-> Poll
  Poll -.-> Metrics
```

**泳道 1 · Operator。** SRE 判断专家并行组太小，并发送 `POST /scale_elastic_ep`，带有 `{"new_ep_size": 8}` 和可选的 `operation_id` 以保证幂等性。处理程序会在其他任何事情发生之前，以 400 拒绝非整数、布尔值或非正大小。它是这一整套中最小请求体，也是影响范围最大的那个。

**泳道 2 · Gate。** 前面有两个独立的检查：与权重发布相同的 API 密钥中间件，以及处理程序自己的 `get_exec().moe.elastic_ep_backend` 测试；如果部署从未使用 `--elastic-ep-backend` 启动，该测试会返回 404。先认证，后功能——两者都不能被对方跳过。

**泳道 3 · Scale。** 处理程序调用 `tokenizer_manager.scale_elastic_ep(ScaleElasticEPReqInput(...))`，并返回一个受理信封：`message`、`old_ep_size`、`new_ep_size`、`operation_id`。已经有一个冲突的扩展正在进行时，会以 409（`pending_ep_size is not None`）返回——这是 API 唯一的“忙碌”信号。启动进程、重新分片权重和重新初始化集合通信都在此响应返回之后于后台发生。

**泳道 4 · Poll。** 因为 POST 提前返回，脚本会循环调用 `GET /is_scaling_elastic_ep`，它镜像 tokenizer 的扩展状态，并在状态报告没有待处理事项时停止。这是一条真正的响应后泳道，因此被画成虚线。指标闭合循环，后续的 `GET /server_info` 会在 `internal_states` 中显示新拓扑。
## 端点序列

**端点：** `GET /model_info`
**标题：** 模型选择器从已加载状态中读取能力标志。
**副标题：** 5 个参与者，6 条消息。

```mermaid
sequenceDiagram
    participant C as Client
    participant API as HTTP API
    participant TM as Tokenizer Manager
    participant SC as Serving Config
    participant MET as Metrics
    C->>API: GET /model_info
    API->>TM: read model identity and generation flags
    API->>SC: read tokenizer path and sampling defaults
    API->>TM: read weight version and parser names and build model info fields
    API-->>C: 200 JSON capabilities
    Note over API,MET: async fan-out
    API-->>MET: record request metrics
```

### 消息
1. **Client -> HTTP API**：GET /model_info (http_server.py:866)
2. **HTTP API -> Tokenizer Manager**：读取模型标识和生成标志 (http_server.py:870-875)
3. **HTTP API -> Serving Config**：读取 tokenizer 路径和采样默认值 (http_server.py:874-876)
4. **HTTP API -> Tokenizer Manager**：读取权重版本和解析器名称并构建模型信息字段 (http_server.py:877-893)
5. **HTTP API -> Client**：200 JSON 能力 (http_server.py:895)
6. **HTTP API -> Metrics**：记录请求指标 (http_server.py:532)

### 描述
客户端仅等待来自 tokenizer manager 和 serving config 的内存读取；此路径上不存在调度器、GPU 或数据库写入。在 200 返回后，指标中间件会异步记录该调用。

### 关键要点
从缓存状态读取并快速响应，稍后观察：指标故障无法改变能力载荷，也无法阻塞模型选择器。