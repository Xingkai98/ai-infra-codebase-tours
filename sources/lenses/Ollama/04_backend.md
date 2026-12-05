# 后端 — Ollama

_核心端点：`POST /api/chat`_

ollama 是一个本地 LLM 运行时，它将 `POST /api/chat` 暴露为其核心 HTTP 端点。映射后的代码库以路由和中间件为主：6 个路由文件和 5 个中间件文件承载请求路径，而处理器层、服务层、数据库层和响应层各包含 0 个文件——因此聊天流程是在接近路由的位置实现的，而不是拆分为传统的控制器/服务/持久化模块。
## 流水线

```mermaid
flowchart LR
  Route[Route<br/>6 files<br/>createFileRoute and beforeLoad] --> Middleware[Middleware<br/>5 files<br/>Gin HandlerFunc and writers]
  Middleware --> Handler[Handler<br/>0 files<br/>none found]
  Handler --> Service[Service<br/>0 files<br/>none found]
  Service --> Database[Database<br/>0 files<br/>none found]
  Database --> Response[Response<br/>0 files<br/>middleware writers]
  Response -.->|on_commit| OnCommit[preload chat data and cloud status]
```

### 第 1 层 — 路由：6 个路由文件，`__root.tsx` 是启动外壳
团队选用了六个 TanStack 路由文件，其中 `__root.tsx` 作为应用外壳，`c.$chatId.tsx` 作为聊天入口，`onboarding.tsx` 作为受保护的设置流程。根路由预加载聊天数据和设置，而 `index.tsx` 重定向到主聊天，`onboarding.tsx` 检查 onboarding 版本。`connect.tsx` 和 `settings.tsx` 是包装共享布局的轻量屏幕。Shell 技巧：`find app/ui/app/src/routes -type f | wc -l`

### 第 2 层 — 中间件：5 个 Go 文件，`openai.go` 和 `anthropic.go` 是协议适配器
接下来是中间件，它是一道共享关口，负责转换协议请求并包装响应。团队在这里选了五个 Go 文件，主要包括用于 OpenAI 兼容聊天和 Responses 的 `openai.go`、用于 Messages 流式传输和 Web 搜索的 `anthropic.go`，以及用于后续聊天循环的 `web_search.go`。`metrics.go` 和 `thinking.go` 是用于 token 计算和模型 thinking 查找的小型辅助文件。Shell 技巧：`grep -R "func .*Middleware" middleware | wc -l`

### 第 3 层 — 处理器：0 个处理器文件，校验位于中间件中
在中间件之后，处理器层通常会校验单个请求，但本次梳理没有处理器文件。团队把这项工作合并进了中间件，由 `AnthropicMessagesMiddleware`、`ChatMiddleware` 和 `ResponsesMiddleware` 绑定 JSON、检查必填字段并重写请求体。流式传输和 Web 搜索分支仍留在这些相同的中间件函数中，而不是拆分出处理器。Shell 技巧：`find . -type f -name '*handler*.go' | wc -l`

### 第 4 层 — 服务：0 个服务文件，Web 搜索循环持有规则
接下来是服务层，业务规则通常会在校验后在这里被调用，而本次梳理没有服务文件。这些规则存在于中间件循环中，主要是 `anthropic.go` 中的 Anthropic Web 搜索循环、`openai.go` 中的 Responses Web 搜索循环，以及 `web_search.go` 中的共享后续聊天辅助函数。这些循环决定何时搜索、追加工具结果、在达到最大值时停止，并返回最终答案。Shell 技巧：`find . -type f -name '*service*.go' | wc -l`

### 第 5 层 — 数据库：0 个数据库文件，React Query 接触远程 API
然后是数据库层，也就是读取或写入持久状态的地方，而本次梳理没有数据库文件。可见的数据接触点是客户端 API 调用：`__root.tsx` 中的设置查询、`c.$chatId.tsx` 中的聊天加载器，以及 `preloadChatData` 中的启动预加载。React Query 在客户端缓存这些结果，而 Go 中间件只调用 Ollama 聊天 API。Shell 技巧：`find . -type f \( -name '*.sql' -o -name '*repository*.go' -o -name '*store*.go' \) | wc -l`

### 第 6 层 — 响应：0 个响应文件，写入器位于中间件中
最后，响应层会打包结果，而本次梳理没有单独的响应文件。团队把响应塑形放进了中间件写入器中：`AnthropicWriter` 用于 SSE Messages 事件，`ChatWriter` 用于 OpenAI 聊天块和结束块，`ResponsesWriter` 用于 Responses API 条目和错误。虚线 on_commit 边指向启动工作，例如 `preloadChatData` 和 `useCloudStatus`，这些工作在外壳渲染后尽力执行。Shell 技巧：`grep -R "func (w \*.*Writer) Write" middleware | wc -l`
## 代码

### 第 1 层 — 路由：标准
遵循 TanStack Router 的基于文件的模式——`createFileRoute`/`createRootRouteWithContext`、用于守卫和预加载的 `beforeLoad`/`loader`，以及用于渲染的组件；这里没有任何自定义路由包装器。

### 第 2 层 — 中间件：新颖
接下来，中间件是 Gin 普通的 `c.Next()` 链变成协议适配器的地方：响应通常直接从处理器流向 Gin 的 `ResponseWriter`，但在这里，团队会解析 OpenAI/Anthropic JSON，将其转换为 Ollama 的内部聊天请求，重写 `c.Request.Body`，并换入一个自定义 writer。中间件工厂在设置时运行，而所有解析/转换都在返回的 `gin.HandlerFunc` 内部按请求发生；`ChatMiddleware` 使用 `ShouldBindJSON`、`openai.FromChatRequest`、`bytes.Buffer` 和 `c.Writer = &ChatWriter{...}`，然后调用 `c.Next()`，使正常的 Ollama 处理器保持不变地运行。Web 搜索变体更进一步，拦截工具调用并在发出合成的工具/结果事件之前运行后续聊天循环。

```go
		var b bytes.Buffer

		thinking := modelThinking(thinkingLookup, req.Model)
		chatReq, err := openai.FromChatRequest(req, thinking)
		if err != nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
			return
		}

		if err := json.NewEncoder(&b).Encode(chatReq); err != nil {
			c.AbortWithStatusJSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}

		c.Request.Body = io.NopCloser(&b)

		w := &ChatWriter{
			BaseWriter:    BaseWriter{ResponseWriter: c.Writer},
			stream:        req.Stream,
			id:            fmt.Sprintf("chatcmpl-%d", rand.Intn(999)),
			streamOptions: req.StreamOptions,
		}

		c.Writer = w
		c.Next()
```

同样的惯用法在 `middleware/anthropic.go`、`middleware/openai.go`（其他请求中间件和 `ResponsesMiddleware`）以及共享的循环/辅助文件 `middleware/web_search.go` 和 `middleware/metrics.go` 中反复出现。

### 第 3 层 — 处理器：标准
继续向下，处理器层遵循标准模式——没有爬取任何处理器文件，因此没有需要仔细阅读的团队特定处理器惯用法。

### 第 4 层 — 服务：标准
接下来，服务层遵循标准模式——没有爬取任何服务文件，因此没有可检查的自定义服务层。

### 第 5 层 — 数据库：标准
然后，数据库层遵循标准模式——没有爬取任何数据库文件，因此这里没有自定义的数据访问惯用法。

### 第 6 层 — 响应：标准
最后，响应层在这一层遵循标准模式——没有爬取任何响应文件；有趣的响应转换位于中间件中，而不是单独的响应层。
## 追踪

**端点：** `POST /api/chat`
**操作：** 用户从应用发送一条聊天消息，并等待助手的流式回复。

### 追踪

```mermaid
flowchart LR
  Route --> Middleware --> Handler --> Service --> Database --> Response
  Response -.-> WebSearch
```

- **层 1 — 路由** *挂载将触发 POST 的聊天界面* —— URL 匹配的路由加载会话（当 `chatId` 为 `new` 时加载空白会话）并渲染 `<Chat />`；对 `/api/chat` 的实际 `fetch` 发生在客户端 API 模块中，由提交处理程序触发（加载器位于 `app/ui/app/src/routes/c.$chatId.tsx:18`，`<Chat />` 渲染位于 `:62`）。这里没有状态变更——只是把界面接起来。

- **层 2 — 中间件** *将原生请求直接透传* —— `/api/chat` 没有做格式转换的中间件；Gin 的路由器会把请求直接交给聊天处理器。你看到的写入器只位于 `/v1/chat/completions`（`middleware/openai.go:475`，`ChatMiddleware`）和 `/v1/messages`（`middleware/anthropic.go:1090`，`AnthropicMessagesMiddleware`）之前，因此原生路径会跳过二者。没有外部状态。

- **层 3 — 处理器** *绑定并校验请求* —— 处理器解码 `api.ChatRequest`，确认模型可用，并启动流式响应。该文件不在爬取范围内；它就是 `c.Next()` 会到达的 Gin 处理器。仍然是只读的——没有写入任何持久化内容。

- **层 4 — 服务** *运行模型——第一个外部状态边界* —— 调度器加载模型并执行提示词。对于云模型，这是一次发往提供方的出站 HTTP 调用，由 `isCloudModelName` 和 `internalcloud.Status()` 保护（`middleware/anthropic.go:1150`）；在本地则是 GPU 计算。这是请求在通过所有检查后可能失败的第一个点。

- **层 5 — 数据库** *不写入任何内容* —— Ollama 不在服务端持久化会话；此路径附近唯一持久化的对象是磁盘上的模型 blob，它在模型加载时读取一次。没有提交步骤，因此 HTTP 200 不会保证消息已保存——应用通过 react-query 预加载在客户端保留历史记录（`app/ui/app/src/routes/__root.tsx:22`）。

- **层 6 — 响应** *流式输出 token，并按客户端方言进行转换* —— 写入器在模型生成时发出 JSON/SSE 块，而 200 在 token 仍在流动时就已经到达这里。OpenAI 客户端会收到 `chatcmpl-*` 增量块和 `[DONE]`（`middleware/openai.go:55`）；Anthropic 客户端会收到 message/event 对（`middleware/anthropic.go:78`）。**第二个外部状态边界：** 如果模型发出 `web_search` 调用，写入器会停止透传，调用外部搜索后端，并在 **200 已经发出之后** 重新运行推理（`middleware/anthropic.go:160`、`:255`）。

### 这条追踪揭示了什么

Ollama 的聊天端点没有提交边界——它是一台无状态的 token 泵，因此 200 意味着“生成已开始”，而不是“消息已存储”。正常路径上唯一的外部状态就是模型运行时本身：本地是 GPU，云模型则是外部提供方。Web 搜索是唯一可能在客户端已经持有 200 之后才发生失败的地方，这就是 Web 搜索写入器会缓冲并重组响应，而不是仅转发块的原因。

### 变体 — OpenAI 兼容客户端

最常见的替代入口是将 OpenAI SDK 指向同一服务器。层 2 不再是透传：`ChatMiddleware` 解析 `ChatCompletionRequest`，将其转换为 `api.ChatRequest`，并在 `c.Next()` 之前替换请求体（`middleware/openai.go:475`）。然后层 6 将每个原生块转换为 `chatcmpl-*` 增量块，并以 `data: [DONE]` 结束（`middleware/openai.go:55`）；处理器、服务以及无数据库规则保持不变。

### 变体 — 使用 web_search 的 Anthropic 客户端

现在将客户端切换到 Anthropic 的 Messages API，并把内置的 `web_search` 工具交给模型。层 2 的 `AnthropicMessagesMiddleware` 会转换请求并设置 `relax_thinking`（`middleware/anthropic.go:1090`），然后层 6 换入 `WebSearchAnthropicWriter`，它会拦截工具调用，调用搜索后端（**外部状态边界**），并重新调用模型以生成 `server_tool_use` + `web_search_tool_result` 块（`middleware/anthropic.go:220`）。由于 200 已经提交，搜索失败会以带内错误事件的形式返回，而不是 5xx（`middleware/anthropic.go:160`）。

### 变体 — 在禁用云功能的安装上使用云模型

拿同一个 Anthropic 请求，在云功能已关闭的机器上以云模型为目标。层 2 会检查 `internalcloud.Status()`，并在处理器解析模型之前就以 403 中止（`middleware/anthropic.go:1150`）。服务从未被调用，没有联系任何外部提供方，也没有写入任何内容——这是系统中最廉价的失败。

### 变体 — 格式错误的请求

最后，是那种永远到不了推理阶段的失败：错误的请求体。层 2 会终止它——`ChatMiddleware` 在 `messages` 为空时返回 400（`middleware/openai.go:475`），而 `AnthropicMessagesMiddleware` 在缺少 `model`、`max_tokens` 或 `messages` 时返回 400（`middleware/anthropic.go:1090`）。处理器、服务、数据库和流式响应都不会运行；错误会由 `BaseWriter.writeError` 按客户端的方言序列化（`middleware/openai.go:47`）。