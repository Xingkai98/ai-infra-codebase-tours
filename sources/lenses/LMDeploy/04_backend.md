# 后端 — LMDeploy

_核心端点：`POST /v1/chat/completions`_

lmdeploy 是一个 OpenAI 兼容的 LLM 服务栈，其核心端点是 `POST /v1/chat/completions`。所分析的端点路径在 HTTP 边缘很薄——0 个路由文件、0 个中间件文件、0 个服务文件、1 个处理器，以及 2 个响应文件——而 91 个数据库层文件承载了大部分实现。这种分布使该仓库读起来像是一个带有 OpenAI 兼容外观的运行时/服务系统，而非传统的 MVC API。
## 流水线

```mermaid
flowchart LR
    Route[Route<br/>0 files<br/>no key helper] --> Middleware[Middleware<br/>0 files<br/>no key helper]
    Middleware --> Handler[Handler<br/>1 file<br/>NamedCacheView]
    Handler --> Service[Service<br/>0 files<br/>no key helper]
    Service --> Database[Database<br/>91 files<br/>DeepseekV4ForCausalLM]
    Database --> Response[Response<br/>2 files<br/>make_response]
    Response -.->|on_commit| AsyncAfter[async after response<br/>stream finalize and separator resolution]
```

### 第 1 层 — Route：整个仓库中共 0 个文件，突出点是空结果
本次爬取发现 0 个 route 文件，因此突出点是空结果，而不是某个辅助函数。在 0 个文件的情况下，三个最大的项目是三项缺失：route 注册、方法匹配和端点绑定。把这一点当作一个缺口，用来确认 route 代码是位于爬取路径之外，还是由生成产生。Shell 技巧：`find . -type f \( -iname '*route*' -o -iname '*router*' \) | wc -l`。

### 第 2 层 — Middleware：整个仓库中共 0 个文件，缺失的共享检查点是突出点
接下来是 middleware，即 handler 运行前的共享检查点；这一层添加的是共享检查，而不是逐请求逻辑。本次爬取发现 0 个 middleware 文件，因此突出点就是这种干净的缺失。在 0 个文件的情况下，三项最大的缺失是身份验证、限流和请求日志记录。这可能意味着它们由框架提供，或位于爬取树之外。Shell 技巧：`find . -type f -iname '*middleware*' | wc -l`。

### 第 3 层 — Handler：缓存引擎中有 1 个文件，NamedCacheView 是突出点
handler 是这里第一个有真实文件的层，它添加了面向模型的缓存访问。团队选择了一个 handler 文件 `lmdeploy/pytorch/engine/cache_engine/view.py`，因此突出点是 `NamedCacheView` 映射包装器。它的三个最大职责是解析命名的缓存张量、使用 `row` 选择消费者行，以及使用 `layer` 选择模型层。这使它成为计划中的缓存规格与模型可触及的实际张量之间的狭窄关口。Shell 技巧：`grep -RIn "class NamedCacheView" lmdeploy | wc -l`。

### 第 4 层 — Service：整个仓库中共 0 个文件，缺失的 service 边界是突出点
handler 之后是 service，业务规则通常应位于此处；在这次爬取中，该层没有添加任何文件。本次爬取发现 0 个 service 文件，因此突出点是缺失的 service 边界。在 0 个文件的情况下，三项最大的缺失是规则校验、编排和跨存储决策。把这当作一个信号，用来检查这些决策是否被折叠进 handler 或模型中。Shell 技巧：`find . -type f -iname '*service*' | wc -l`。

### 第 5 层 — Database：91 个文件，DeepseekV4ForCausalLM 是突出点
这里的 database 层非常庞大，它添加的是模型侧机制，用于读写张量而不是 SQL 行。团队选择了模型和缓存侧的 91 个 Python 文件，其中 `deepseek_v4.py` 是突出点，因为它把 DeepSeek V4 attention、compressors、indexers 和 MoE blocks 接入一个 causal LM。三个最大的可见部分是 V4 attention 与 compressor 栈、DeepSeek V2 MoE 与 MLA 基础，以及 ChatGLM 和 CogVLM 多模态模型家族。这不是 SQL 意义上的数据库；它是模型权重和 KV 状态缓存的存储与计算层。Shell 技巧：`find lmdeploy/pytorch/models -type f -name '*.py' | wc -l`。

### 第 6 层 — Response：2 个文件，make_response 是突出点
最后，response 层添加了打包步骤，把模型输出转换为面向客户端的形式。团队选择了两个 response 文件，其中 `lmdeploy/serve/openai/responses/response.py` 是突出点，因为 `make_response` 组装状态、输出项、工具调用、使用量和错误元数据。另一个可见部分是 `response_parser.py`，它把文本流式处理到 reasoning、content 和 tool-call 通道，刷新最终解析器状态，并暴露异步 `resolve_content_separator` 尾部，用于释放工具调用后的换行。三个最大的关注点是最终响应构造、流式增量解析和 reasoning token 核算。Shell 技巧：`find lmdeploy/serve -path '*response*' -type f | wc -l`。
## 代码

### 第 1 层 — 路由：标准
此桶中不存在路由文件，因此路由交由周围的服务器/框架处理，也没有可检查的自定义路由约定。

### 第 2 层 — 中间件：标准
与路由层类似，此桶为空——中间件委托给框架的默认请求处理管线。

### 第 3 层 — 处理器：标准
与前面为空的层不同，唯一的处理程序文件是一个用于缓存张量的小型 `NamedCacheView` 映射工具，而不是 HTTP 处理程序；它遵循缓存引擎简单的 `Mapping` 模式。

### 第 4 层 — 服务：标准
与路由和中间件一样，这里没有服务模块；业务逻辑并未拆分到自定义服务层中。

### 第 5 层 — 数据库：新颖
与空的服务层不同，“数据库”桶完全不是 SQL——它是 PyTorch 模型库，因此框架中的实际情况是一个 `nn.Module`，其检查点键很少与运行时参数名匹配。每个模型使用 `build_*` 辅助函数构建 TP/量化层，然后由 `load_weights()` 方法将 Hugging Face 名称重写为融合或分片参数，对 MoE 使用 `load_weight(..., shard_id=...)` 和 `expert_id`。这在模型启动时运行，而不是按请求运行；在这里看到显式名称映射、跳过 tied/MTP 权重以及偶尔的 FP8 反量化是正常的。这就是团队的惯用做法：先映射检查点名称，然后让参数的加载器处理实际的分片。

```python
    def _load_expert(self, name: str, weight: torch.Tensor, params_dict: dict[str, nn.Parameter]):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ('.w13', '.w1', 0),
            ('.w13', '.w3', 1),
        ]
        if '.shared_experts.' in name:
            if name.endswith('.scale'):
                name = name.replace('.scale', '.weight_scale_inv')
            for param_name, shard_name, shard_id in stacked_params_mapping:
                if shard_name not in name:
                    continue
                name = name.replace(shard_name, param_name)
                param = params_dict[name]
                load_weight(param, weight, shard_id=shard_id)
                break
            else:
                load_weight(params_dict[name], weight)
            return

        # load other
        loaded_weight = weight
        expert_match = re.search(r'\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$', name)
```

相同的“先映射后加载”惯用做法也出现在 `lmdeploy/pytorch/models/deepseek_v2.py`、`deepseek_mtp.py`、`deepseek_v32.py`、`glm4_moe_mtp.py` 和 `chatglm2.py` 中。

### 第 6 层 — 响应：新颖
最后，响应层是模型输出被转换为 OpenAI `Response` 结构的地方，它和模型加载器一样自定义。这里的响应建立在 OpenAI SDK 的类型化模型之上，但由 `make_response()` 完成转换：结束原因变成状态/错误，推理和文本变成有序的输出项，工具调用被过滤并包装，使用量详情被填充，请求元数据被复制到响应中。`response_parser.py` 中的解析器是同一思路的流式一侧：它缓冲部分标签和 token ID，使推理/内容/工具调用通道不会泄漏协议标记。令人意外的是，这些是请求时适配器，而不是被动序列化器——它们决定状态、错误结构和通道顺序。

```python
    text = text or ''
    tool_calls = filter_parallel_tool_calls(tool_calls, request.parallel_tool_calls)
    status = _response_status_from_finish_reason(finish_reason)
    message_status = 'incomplete' if status == 'incomplete' else 'completed'
    incomplete_details = None
    if status == 'incomplete':
        incomplete_details = ResponseIncompleteDetails(reason='max_output_tokens')
    output: list[ResponseOutputItem] = []
    if reasoning_content:
        reasoning_status = 'completed' if status == 'completed' or text or tool_calls else 'incomplete'
        output.append(make_reasoning_item(reasoning_content, status=reasoning_status))
    if text or not (output or tool_calls):
        output.append(
            ResponseOutputMessage(
                id=message_id or f'msg_{shortuuid.random()}',
                type='message',
                role='assistant',
                status=message_status,
                content=[ResponseOutputText(type='output_text', text=text, annotations=[])],
            ))
    if tool_calls:
        for tool_call in tool_calls:
```

相同的适配器/解析器风格反复出现在 `lmdeploy/serve/openai/responses/protocol.py`、`lmdeploy/serve/parsers/response_parser.py`、`lmdeploy/serve/openai/utils.py`、`lmdeploy/serve/openai/protocol.py` 以及 `lmdeploy/serve/parsers/` 下的工具/推理解析器模块中。
## 轨迹

**端点：** `POST /v1/chat/completions`
**操作：** 已登录的 API 客户端提交聊天请求（messages + model），并取回助手的回复。

### 轨迹

```mermaid
flowchart LR
    Route --> Middleware --> Handler --> Service --> Database --> Response
    Response -.-> Metrics
```

- **第 1 层 — Route** *将 JSON 请求体解析为 `ChatCompletionRequest`，并交给异步处理器* — 此时尚未生成任何内容；格式错误的请求体会在这里以 422 失败（`lmdeploy/serve/openai/api_server.py`、`chat_completions_v1`；抓取返回了零个路由文件，因此这个模块是最外层边界）。

- **第 2 层 — Middleware** *检查 bearer 密钥和模型名——两者都是只读的* — `check_api_key` 比较 `Authorization: Bearer` 请求头，`check_request` 拒绝不在服务列表中的 `model`。不渲染提示词，也不分配内存。

- **第 3 层 — Handler** *通过聊天模板将消息渲染为 token id，构建 `GenerationConfig`，并等待引擎* — 这是请求加上已加载权重的纯函数；仍然没有写入（`lmdeploy/serve/openai/api_server.py`，即 `chat_completions_v1` 内对 `async_engine.generate(...)` 的调用）。

- **第 4 层 — Service** *将请求调度到运行中的批次，并将其包装进 `ResponseParser`* — `BaseResponseParser.__init__`（`lmdeploy/serve/parsers/response_parser.py:339`）选择推理/工具解析器类，并将状态机置为 `MODE_PLAIN`（对于 thinking 模型则为 `MODE_REASONING`）。`normalize_chat_request`（`:158`，在 `:389` 处调用）在这里升级已弃用的字段——`max_tokens→max_completion_tokens`、字符串 `stop→list`、工具调用参数 JSON→dict。

- **第 5 层 — Database** *运行 transformer，并将新的 K/V 行追加到分页缓存——这是第一个也是唯一一个外部状态边界* — 每个 decode 步骤都会写入 GPU 内存，而 `NamedCacheView.row` / `.layer`（`lmdeploy/pytorch/engine/cache_engine/view.py:68` 和 `:80`）解析某一层或某个消费者拥有哪一条物理缓存行；模型主体本身位于 `lmdeploy/pytorch/models/*` 下（例如 `DeepseekV2Model.forward`）。块按序列分配，在每一步追加，并在请求结束时释放。**不会向磁盘写入任何内容，也不会调用任何外部 API。**

- **第 6 层 — Response** *将增量片段组装成传输格式并返回* — `stream_chunk`（`lmdeploy/serve/parsers/response_parser.py:448`）为流式输出发出 `DeltaMessage` 块；`parse_complete`（同类中更靠后的位置）将 reasoning/content/tool 通道折叠为最终的 `(content, tool_calls, reasoning_content)` 元组以用于非流式输出。同级的 Responses API 通过 `make_response`（`lmdeploy/serve/openai/responses/response.py:103`）构建其对象，并在 `:46` 处硬编码 `store=False`。

### 这条轨迹揭示了什么

这里的提交边界不是表中的一行——而是在第 5 层分配、在请求结束时释放的一块 GPU KV 缓存内存，因此生成中途失败只会浪费计算资源。在非流式模式下，200 是一种承诺：完整回复已由 `parse_complete` 组装完成；在流式模式下，同一个 200 只承诺引擎已接受请求并开始执行，因为响应体仍在写入。此路径上没有任何外部调用，也没有任何持久化写入：聊天端点被有意设计为无状态，Responses API 甚至硬编码 `store=False` 来保持这一点。

### 变体 — 流式客户端

设置 `stream=true` 的用户会完全相同地走过第 1–5 层，但第 6 层的性质发生了变化：处理器返回 `StreamingResponse`（先返回响应头，后返回响应体），并且每个 token 在解析时就被追加。200 离开服务器的那一刻，KV 缓存*仍在被写入*，因此成功状态码意味着“生成已开始”，而不是“生成已完成”——而一个在流中途挂断的客户端会让第 5 层一直持有这些块，直到引擎注意到中止。

### 变体 — 工具调用客户端

发送 `tools=[...]` 和 `tool_choice='required'` 的客户端会以不同方式激活第 4 层：`__init__` 在引擎运行前根据工具 schema 构建一个引导解码的 `response_format`，而在流式输出时，解析器停在 `MODE_TOOL`，其中 `feed_tool_block` 会缓冲标记并发出结构化的 `DeltaToolCall`s，而不是文本。如果服务器启动时没有工具解析器，请求会在这里以 `ValueError` 失败——第 5 层和第 6 层永远不会运行。

### 变体 — 推理模型

访问 GLM/DeepSeek “thinking”模型的用户发送 `chat_template_kwargs={'enable_thinking': True}`；第 4 层构造推理解析器并以 `MODE_REASONING` 启动，因此相同的生成 token 会被拆分为 `reasoning_content`（位于结束标签之前）和 `content`（位于结束标签之后）。当 token-id 配置可用时，`requires_output_chunks` 会启用，处理器必须传入每一个原生批次——包括空文本批次——这样 `reasoning_tokens` 才能为第 6 层填充的 usage 块计数。

### 变体 — Responses API 客户端

调用 `POST /v1/responses` 而不是 `/v1/chat/completions` 的客户端会原样共享第 1–5 层，但第 6 层会把聊天序列化器换成 `make_response`（`lmdeploy/serve/openai/responses/response.py:103`），后者生成消息 id 和 reasoning item，并在 `:58` 处将结束原因映射为 `completed`/`incomplete`/`cancelled`。注意 `:46` 处的 `store=False`：即使请求提供了 `previous_response_id` 或 `conversation`，服务器也拒绝持久化——因此这个端点不像结账流程，完全没有第二个外部状态边界。

### 变体 — 被拒绝的请求

携带错误 bearer token 或提供未知 `model` 名称的调用方会在第 2 层被以 401/404 拦截；第 3 层永远不会渲染提示词，第 5 层永远不会分配 KV 块。这是系统中最廉价的失败——没有任何东西需要回滚，因为从未写入任何内容。