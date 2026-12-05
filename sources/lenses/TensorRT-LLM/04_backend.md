# 后端 — TensorRT-LLM

_核心端点：`POST /v1/responses`_

TensorRT-LLM 是一个围绕单一核心端点 `POST /v1/responses` 组织的后端，这里的文件分布严重偏向持久化：2,429 个数据库文件，相比之下只有 2 个处理程序文件和 3 个响应文件，而且完全没有专用的路由、中间件或服务文件。这种结构意味着路由和请求中间件由框架隐式提供，而不是手写实现；处理程序直接与数据库通信，没有将业务逻辑与存储分离的服务层。值得理解的实质性代码集中在两个处理程序和一个非常庞大的数据库层中。
## 流水线

```mermaid
flowchart LR
  R[Route<br/>0 files<br/>key helper none] --> M[Middleware<br/>0 files<br/>key helper none]
  M --> H[Handler<br/>2 files<br/>key helpers review_survey and k3_mla_decode_view]
  H --> S[Service<br/>0 files<br/>key helper none]
  S --> DB[Database<br/>2429 files<br/>key helper OpWrapper]
  DB --> Resp[Response<br/>3 files<br/>key helper prepare_response]
  Resp -.->|on_commit| Commit[store_response<br/>async history write]
  classDef layer fill:#eef4ff,stroke:#334,stroke-width:1px;
  classDef async fill:#fff4d6,stroke:#886,stroke-width:1px,stroke-dasharray: 4 3;
  class R,M,H,S,DB,Resp layer;
  class Commit async;
```

### 第 1 层 — 路由：0 个文件，本次抓取中没有专用路由器
本次抓取发现零个路由文件，因此在这个切片中没有可打开的 URL 到函数映射表。在商店结账场景中，这就像把你安排到正确桌位的迎宾；在这里，可见的 API 表面存在于已捕获文件之外。没有三个最大的条目可排名，因为数量为零——缺失本身就是发现。Shell 技巧：`grep -RIn "router\.\(get\|post\)" . | head -20`。

### 第 2 层 — 中间件：0 个文件，本次抓取中没有专用检查
中间件本会在处理器之前添加共享检查，但这个切片没有中间件。本次抓取显示零个中间件文件，因此没有可映射的认证、限流或请求预检查模块。在商店类比中，这是门口的保安；可见的响应代码导入了异步原语和锁，但它们位于响应辅助函数内部，而不是独立的中间件层。没有三个最大的条目可命名，因为数量为零。Shell 技巧：`grep -RIn "middleware" . | head -20`。

### 第 3 层 — 处理器：2 个文件，`review_survey` 和 `k3_mla_decode_view` 是突出的关卡
处理器层是一个请求被验证的地方，而这里本次抓取有两个专门的把关者。团队挑选了一个 agent-flow 调查审阅器和一个 Kimi K3 MLA 解码几何检查器。两个最大且唯一的条目是 `review_survey`，它会根据现有技术和引擎限制检查草拟的调查；以及 `k3_mla_decode_view`，它返回精确的解码步输入，或返回该 kernel 不适用的原因。两者都不是经典的 HTTP 处理器，因此应把它们理解为领域特定的“此请求能否继续”检查。Shell 技巧：`grep -RIn "def review_survey\|def k3_mla_decode_view" .`。

### 第 4 层 — 服务：0 个文件，本次抓取中没有专用业务规则层
服务层本应在验证之后承载业务规则，但本次抓取没有显示这样的层。数量为零，因此没有单一模块来应用诸如“不要出售缺货商品”之类的规则。最接近的行为分散在处理器检查和响应准备中，而不是集中在 service 文件夹下。没有三个最大的条目可排名；缺失的层本身最突出。Shell 技巧：`grep -RIn "class .*Service" . | head -20`。

### 第 5 层 — 数据库：2429 个文件，`OpWrapper` kernel 辅助工具最突出
数据库层是本次抓取中最大的部分，不过在这里它更接近 kernel 与 model-op 的储藏室，而不是 SQL 数据库。凭借 2429 个文件，这一层包含模型算子、kernel 包装器、基准测试工具和示例运行器。三个最突出的条目是 `MhcPostMapping`、`GdnPrefillConvPost` 和 `Qwen4ExpPostInject`，它们都围绕 `OpWrapper` 目录模式构建。在商店类比中，这是储藏室和备餐台：它执行请求其余部分所依赖的大量读写。Shell 技巧：`grep -RIn "class .*OpWrapper" . | head -20`。

### 第 6 层 — 响应：3 个文件，`prepare_response` 是最突出的打包辅助函数
响应层接收结果并将其打包给调用方，本次抓取有三个文件负责这项工作。选中的文件是 `response_utils.py`、`responses_utils.py` 和 `responses_web_search.py`。最突出的是 `prepare_response`，它会把缓存 token、上下文计数器、推测解码总量和可选 logits 快照到一个原生结果中；其所在文件还承载流式处理与对话历史辅助函数。在用户可见响应之后，诸如 `ConversationHistoryStore.store_response` 之类的异步历史工作是虚线 on_commit 分支。Shell 技巧：`grep -RIn "def prepare_response\|class ConversationHistoryStore" .`。
## 代码

### 第 1 层 — 路由：标准
路由为空——零个 route 文件——因此这里没有团队路由约定需要学习；请求入口点位于其他地方。

### 第 2 层 — 中间件：标准
中间件也为空——零个 middleware 文件——因此这次爬取没有显示出自定义横切请求流水线。

### 第 3 层 — 处理器：标准
处理器只有两个孤立的领域入口点（一个 survey 审查和一个 MLA 解码视图），而不是可复用的处理器约定，因此应把它们视为局部检查，而不是该层的模板。

### 第 4 层 — 服务：标准
服务为空——零个 service 文件——因此业务编排在这里并不位于服务层；它存在于模型、基准测试和示例代码中。

### 第 5 层 — 数据库：新颖
数据库是这个仓库不再像 Web 后端的地方：爬虫将模型内核和算子实现归到“database”下，因此其下没有 ORM 或仓储层。团队真正的约定是 `OpWrapper`：目录条目声明其认证支持的架构和形状“单元”，将 CUDA/Triton/Torch 启动封装在 `__call__` 中，并在 `reference` 中保留基准数学实现，同时在 `is_valid` 中放置显式前置条件。它是导入时元数据加上请求时内核启动，因此单个文件就能告诉你它覆盖哪些硬件和形状，以及如何测试它。

```python
    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        rows, hidden = x.shape
        out = torch.empty_like(residual, memory_format=torch.contiguous_format)
        torch.ops.trtllm.mhc_post_mapping(residual, x, post, comb, out, rows, hidden)
        return out

    def reference(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        rows, hidden = x.shape
        streams = residual.float().reshape(rows, MULT, hidden)
        coeff = comb.float().reshape(rows, MULT, MULT)
        out = post.float().reshape(rows, MULT, 1) * x.float().reshape(rows, 1, hidden)
        for k in range(MULT):
            out += coeff[:, k, :, None] * streams[:, k, None, :]
        return out.to(torch.bfloat16).reshape(residual.shape)
```

同样的 `OpWrapper` / `reference` / `is_valid` 惯用法在 `mhc_post_mapping.py`、`fused_kda_post_conv.py`、`gdn_prefill_conv_post.py`、`qwen4_exp_post_inject.py` 和 `post_nvfp4_handoff.py` 中重复出现。

### 第 6 层 — 响应：新颖
这里的响应建立在引擎原生 `LlmRequest` / `LlmResponse` 对象以及 OpenAI Responses 类型之上，而不是普通 HTTP 序列化器。团队将响应准备集中到 `prepare_response` 中：调用方选择何时发布重叠执行元数据，然后该辅助函数会快照缓存/上下文 token、每个位置的草稿数和接受数、推测总计、分离式上下文使用情况，以及可选的最近 logits。令人意外的一点是，发布与复制是分开的——重叠调度可以读取上一个原生迭代，而 Python 已经在采样下一个迭代。

```python
def prepare_response(
    request: LlmRequest,
    *,
    publish_metadata: bool = False,
    include_latest_logits: bool = False,
) -> LlmResponse | None:
    if publish_metadata:
        publish_execution_metadata(request)
    logits = request.py_result.get_latest_logits_unexcluded() if include_latest_logits else None
    response = request.create_response()
    if response is None:
        return None
    result = response.result
    result.cached_tokens = request.cached_tokens
    result.ctx_computed_tokens = getattr(request, "py_ctx_computed_tokens", 0)
    result.ctx_first_begin = getattr(request, "py_ctx_first_begin", -1)
    result.ctx_num_chunks = getattr(request, "py_ctx_num_chunks", 0)
    result.per_pos_drafted = copy(request.py_per_pos_drafted)
    result.per_pos_accepted = copy(request.py_per_pos_accepted)
    if request.py_total_draft_tokens > 0:
        result.spec_dec_totals = (
            request.py_total_accepted_draft_tokens,
            request.py_total_draft_tokens,
        )
    params = request.py_disaggregated_params
    if params is not None and params.ctx_usage is not None:
        result.ctx_usage = deepcopy(params.ctx_usage)
    if logits is not None:
        result.generation_logits = logits
    return response
```

同样的响应塑形习惯在 `tensorrt_llm/serve/responses_utils.py`、`responses_web_search.py`、`openai_protocol.py`、`chat_utils.py` 和 `harmony_adapter.py` 中反复出现。
## 追踪

**端点：** `POST /v1/responses`
**动作：** 已认证客户端向模型请求下一个 assistant 轮次，可选地继续已存储的对话，并可选地提供工具。

### 追踪

```mermaid
flowchart LR
  Route --> Middleware --> Handler --> Service --> Database --> Response
  Service -.-> WebSearch
  Response -.-> HistoryStore
```

- **第 1 层 — 路由** *接受 POST 并将请求体绑定到 Responses schema。* JSON 请求体会被解析为 `ResponsesRequest`，这是一个 pydantic 模型，携带 `input`、`instructions`、`tools`、`previous_response_id` 和 `stream`；这里没有 I/O，只有形状检查（`tensorrt_llm/serve/openai_protocol.py`，`ResponsesRequest`，在 `tensorrt_llm/serve/responses_utils.py:79` 导入）。抓取发现 **0 个路由文件**，因此 FastAPI 装饰器本身不在这个源码中——请求模型才是路由必须满足的契约。

- **第 2 层 — 中间件** *在任何 GPU 时间被消耗之前的准入控制。* 在上游检查 API key 之后，第一个真正的决策是声明的 `web_search` 工具能否被兑现：没有配置提供方时（且 `TRTLLM_WEB_SEARCH_UNAVAILABLE=reject`），请求会以 400 应答，否则请求继续处理，而该工具根本不会展示给模型（`tensorrt_llm/serve/responses_web_search.py`，`web_search_rejection_reason`，:118）。这是一个纯粹的闸门——在这里拒绝不会产生任何成本。

- **第 3 层 — Handler** *将对话塑造成 token id。* 每个输入项——消息、推理、函数调用、函数调用输出——都会变成一个 Harmony `Message`；新对话会获得一条 system 消息，以及一条携带 `instructions` 和函数工具的 developer 消息，然后整个内容会被展平为 token id 列表（`tensorrt_llm/serve/responses_utils.py`，`_parse_response_input` :185，`_construct_harmony_messages` :322，`_render_for_completion` :360）。仍然没有状态变更：被拒绝的输入会在这里抛出 `ValueError`，且发生在分配任何块之前。

- **第 4 层 — Service** *运行模型并驱动工具循环——当搜索启用时，这是第一个外部状态边界*（`responses_utils.py`，`_parse_output_message_harmony` :370；`responses_web_search.py`，`split_web_search_calls` :237）。Token id 进入 TRT-LLM 引擎；随着 assistant 轮次流式返回，harmony 适配器将其拆分为 `analysis` / `commentary` / `final` 通道，而以保留名称 `__trtllm_web_search` 发出的工具调用会被拦截并**由服务器**执行，而不是返回给客户端——该搜索是对第三方提供方的出站调用，此时失败不再能在本地恢复。

- **第 5 层 — Database** *读取并追加 KV cache——使 token 的过去成为真实的存储边界*（`tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3_mla/decode_view.py`，`k3_mla_decode_view` :38；`tensorrt_llm/_torch/pyexecutor/response_utils.py`，`prepare_response` :22）。每个解码步骤都会把请求的 slot 变成分页块表加序列长度，而内核直接从该池中读取过去的 K/V——错误的页偏移会静默损坏，而不是抛出异常。随后 `prepare_response` 将原生结果（缓存的 token、每个位置的 draft/accept 计数、可选的最新 logits）快照到 `LlmResponse` 中。**第二个边界：** GPU 内存会被修改，但对每个请求而言是幂等的。

- **第 6 层 — Response** *映射结束原因，并发出单个响应体或事件流。* `stop` 变成 `completed`，`length` 变成 `incomplete`，`timeout` 变成 `failed`（`responses_utils.py`，`finish_reason_mapping` :508）。流式客户端会收到 `response.created` → `response.output_text.delta` → `response.completed` 的 SSE 帧；缓冲客户端会得到单个 `ResponsesResponse`。最后一个字节之后，id 会被写入对话 LRU（虚线边）——**尽力而为**，后续轮次可能直接发现它已不存在。

### 这条追踪揭示了什么

提交边界位于第 4 层：直到并包括 handler 在内的所有内容，都是从 JSON 到 token ids 的纯函数，因此格式错误的请求或无法兑现的工具会被零成本拒绝，而 200 则承诺引擎确实进行了采样，且 `prepare_response` 的元数据是忠实的快照。推理服务器中的“数据库”不是行存储——它是 GPU KV cache 加上一个小的进程内 LRU（`ConversationHistoryStore`，16 个响应 / 32 个对话），这就是为什么对话连续性是一次缓存命中，而不是一项保证。这条路径上唯一真正外部的调用是 web 搜索提供方；其余一切都是本地状态，可以从单个进程进行推理。

### 变体 — 流式客户端

同一请求使用 `stream: true`。第 2 层到第 5 层逐字节完全相同地运行；只有第 6 层分支，返回由类型化事件（`ResponseCreatedEvent`、`ResponseTextDeltaEvent`、`ResponseCompletedEvent`）组成的 `StreamingResponse`，而不是单个 JSON 响应体，并且对话存储写入现在与最后一个 delta 竞争，而不是先于响应发生。

### 变体 — 继续对话

设置 `previous_response_id` 后，第 2 层和第 3 层的表现会不同：handler 会跳过构建全新的 system 加 developer 头部，改为通过 `ConversationHistoryStore.get_conversation_history` 拉取已存储的消息，然后只追加新的输入。如果 LRU 已经淘汰了该 id，查找会返回 `[]`，请求会悄悄变成一个全新的对话——这是静默的上下文丢失，而不是错误。

### 变体 — 客户端函数调用

这里模型会发出一个 `function_call`，其名称不是 `__trtllm_web_search`，因此 `split_web_search_calls` 会将其归类为 `client_call`，循环停止。第 6 层返回一个 `ResponseFunctionToolCall`，客户端必须自行执行它；在后续轮次中，第 3 层的 `_response_output_item_to_chat_completion_message` 会将其重放为一条 assistant `tool_calls` 消息外加一个 `tool` 结果——这正是当前如果客户端回传一个带命名空间的调用却缺少其命名空间时就会出问题的路径。

### 变体 — 被拒绝的请求

发送一个 `input_file` 内容部分，或解析器不认识的项目类型。第 3 层的 `_responses_part_to_chat_part` / `_parse_response_input` 会在接触引擎之前抛出 `ValueError`，因此不会计费任何 GPU 时间，也不会分配任何 KV 块；这种失败在构造上就是廉价的，而这正是让第 1–3 层没有副作用的设计意图。

### 变体 — 分离式上下文半程

这个请求来自编排器，而不是来自人：`_is_context_only` 看到 `disaggregated_params.request_type == "context_only"`，并且第 6 层的 `finish_reason_mapping("not_finished")` 会故意返回 `incomplete`。这里的“响应”是一次交接——第 5 层写入的 KV cache 是解码 worker 将要消费的载荷，因此 200 意味着“上下文已计算”，而不是“答案已就绪”。