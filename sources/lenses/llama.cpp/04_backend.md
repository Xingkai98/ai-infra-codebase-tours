# 后端 — llama.cpp

_核心端点：`POST /v1/chat/completions`（浏览器自身的调用；`API_CHAT.COMPLETIONS`）_

llama.cpp 是一个 C/C++ 本地 LLM 推理引擎，具有与 OpenAI 兼容的 HTTP 接口；被追踪的核心端点是 `POST /v1/chat/completions`（`API_CHAT.COMPLETIONS`），即浏览器自身的调用。分析显示，其后端集中在 22 个服务文件和 18 个数据库文件中，由 4 个路由文件进行路由，没有单独的中间件、处理器或响应层文件。这意味着聊天补全行为和持久化被合并到服务和数据库代码中，而不是拆分到传统的控制器/中间件栈中。
## 流水线

```mermaid
flowchart LR
  Route[Route<br/>4 files<br/>loadAppRoute] --> Middleware[Middleware<br/>0 files<br/>none]
  Middleware --> Handler[Handler<br/>0 files<br/>none]
  Handler --> Service[Service<br/>22 files<br/>ChatService]
  Service --> Database[Database<br/>18 files<br/>modelsStore]
  Database --> Response[Response<br/>0 files<br/>none]
  Response -.->|on_commit| AfterResponse[After response<br/>stream callbacks and IndexedDB saves]
  classDef empty fill:#f8f8f8,stroke:#999,stroke-dasharray: 4 4;
  classDef hot fill:#e8f5e9,stroke:#2e7d32;
  class Middleware,Handler,Response empty;
  class Service,Database hot;
```

### 第 1 层 — 路由：4 个文件，`loadAppRoute` 是共享入口点
团队选择了 SvelteKit `+page.ts` 的 load 函数，并让这四个函数都保持精简：每个函数接收 `fetch` 并将其交给 `loadAppRoute`。三个最大的路由项是聊天根页面、按 id 动态聊天页面和 models 页面，settings 作为第四个同类项。这让 URL 匹配保持简单，并把真正的启动工作集中到路由之外。Shell 技巧：`find ui/apps/chat/src/routes -name '+page.ts' | wc -l`。

### 第 2 层 — 中间件：0 个文件，不存在共享检查模块
接下来，中间件会添加身份验证和速率限制等共享检查，但此仓库在该类别中有零个文件。团队没有选择单独的中间件文件，因此除了缺失本身之外，没有最大的条目可命名。这意味着共享检查要么位于路由 load 中，要么位于服务中，而不是中间件链中。Shell 技巧：`find . -iname '*middleware*' -type f | wc -l`。

### 第 3 层 — 处理器：0 个文件，没有按请求校验器模块
随后，处理器会校验单个请求，但本次扫描显示这里没有任何处理器文件。团队没有选择专用处理器类，因此三个最大的条目同样是缺失的，而不只是很小。因此请求校验被并入 ChatService 等服务，或并入路由的 load 辅助函数。Shell 技巧：`find . -iname '*handler*' -type f | wc -l`。

### 第 4 层 — 服务：22 个文件，ChatService 的流式传输与恢复是突出项
请求随后到达服务层，团队在这里放置了执行真正协议工作的无状态类。三个最大的可见部分是用于聊天补全和 SSE 恢复的 ChatService、用于 Hub 模型发现的 HuggingFaceService，以及用于传输和工具调用的 MCPService。ChatService 是突出项，因为它构建请求、解析 SSE、恢复流并预热 KV 缓存，同时不持有响应式状态。Shell 技巧：`rg -n "export class .*Service" ui/apps/chat/src/lib/services | wc -l`。

### 第 5 层 — 数据库：18 个文件，`modelsStore` 是该类别中的突出项，而 `DatabaseService` 负责 IndexedDB 工作
接下来，数据库层应读取或写入数据，本次扫描统计到该类别有 18 个文件。团队选择了用于会话、消息和群组的 Dexie IndexedDB 存储，但可见的 18 个文件切片主要由模型 UI 和模型状态占据。三个最大的可见项是 modelsStore、ModelPropsManager 和 ModelsManager 工具，而 DatabaseService 是真正负责持久化的辅助模块，具备事务和 readOnly 访问。Shell 技巧：`rg -n "new Dexie|class DatabaseService|\.transaction\(" .`

### 第 6 层 — 响应：0 个文件，不存在响应包装器
最后，响应层会打包结果，但本次扫描中没有任何响应文件。团队没有选择单独的序列化器、错误封装或状态映射器，因此三个最大的条目是缺失的。结果改为通过 SvelteKit load 返回值和 service 回调返回，图中虚线 `on_commit` 路径表示在用户收到响应后仍继续运行的流回调和 IndexedDB 保存。Shell 技巧：`find . -iname '*response*' -type f | wc -l`。
## 代码

### 第 1 层 — 路由：标准
遵循标准的 SvelteKit 模式——四个 `+page.ts` 文件各自导出一个 `load`，它除了委托给共享的 `loadAppRoute(fetch)` 初始化器之外什么都不做；轻量且可预测。

### 第 2 层 — 中间件：标准
接下来，中间件是空的——零个文件，也没有 `hooks.server.ts` 或 `hooks.client.ts`，因此没有需要了解的自定义请求管线。

### 第 3 层 — 处理程序：标准
处理程序也不存在——零个处理程序文件，也没有 `+server.ts` 端点，因为浏览器直接与 llama-server 通信。

### 第 4 层 — 服务：新颖
在 SvelteKit 中，你会期望服务端是 `+server.ts` 端点或 `+page.server.ts` 加载函数；这个应用两者都没有。真正的后端是 llama-server，浏览器直接调用它，因此服务层是唯一的 I/O 边界：每个服务都是一个只包含 `static` 方法的类，没有实例，也没有 Svelte runes，并且 `services/index.ts` 详细记录了这条规则。Stores 拥有所有响应式状态并调用这些静态方法；注意，甚至让重新加载后能续传 SSE 流的字节偏移量也由 `ChatService` 持久化保存，并限制为每个对话每 500 ms 最多写一次 `localStorage`，同时在 `pagehide`/`visibilitychange` 时刷新。

```ts
// throttled variant for the per-chunk read loop: writes at most once per
// conversation per STREAM_STATE_SAVE_INTERVAL_MS, holding the latest value
// pending until the interval elapses or flushStreamState() forces it out
static saveStreamStateThrottled(
	conversationId: string,
	bytesReceived: number,
	model?: string | null
): void {
	if (!conversationId) return;

	const tracker = ChatService.streamStateSaveTrackers.get(conversationId) ?? {
		lastSavedAt: 0,
		model: null,
		pendingBytes: null
	};

	tracker.model = model ?? null;

	if (Date.now() - tracker.lastSavedAt >= ChatService.STREAM_STATE_SAVE_INTERVAL_MS) {
		tracker.lastSavedAt = Date.now();
		tracker.pendingBytes = null;
		ChatService.writeStreamState(conversationId, bytesReceived, model);
	} else {
		tracker.pendingBytes = bytesReceived;
	}

	ChatService.streamStateSaveTrackers.set(conversationId, tracker);
}
```

相同的静态类形态在 `database.service.ts`（Dexie CRUD）、`mcp.service.ts`（MCP 传输）、`huggingface.service.ts`（Hub 获取与缓存）、`models.service.ts`（模型端点）以及 `conversation-transfer.service.ts`（JSONL/ZIP 导入导出）中反复出现。

### 第 5 层 — 数据库：标准
在服务之下，数据库分组并不像其标签所暗示的那样——这些文件是模型领域的 stores 和组件 barrel（使用 `$state` 的 `modelsStore`、由 `cacheVersion` rune 桥接的 `ModelPropsManager`，以及重新导出的 `index.ts` 文件），全都是教科书式的 Svelte 5 runes，而真正的 IndexedDB 代码是 `database.service.ts` 中的轻量 Dexie 封装。

### 第 6 层 — 响应：标准
最后，响应层是空的——零个文件，也没有自定义序列化器；服务返回类型化对象，由 SvelteKit 序列化它们，因此没有需要仔细阅读的 `serialize()` 辅助函数或信封。
## 追踪过程

**端点：** `POST /v1/chat/completions`（浏览器自身的调用；`API_CHAT.COMPLETIONS`）
**操作：** 用户输入一条消息并按下发送——每个聊天会话都会命中的唯一一次变更。

*(以下路径相对于 `ui/apps/chat/`。在追踪过程之前有一个诚实的说明：此仓库是浏览器应用——其中没有服务器端的中间件/处理器/响应层。它与之通信的“后端”是通过 HTTP 访问的 llama-server，因此逐层走查展示的是实际由什么扮演各个角色。)*

### 追踪过程

```mermaid
flowchart LR
Route --> Middleware --> Handler --> Service --> Database --> Response
Response -.-> Title
Response -.-> PreEncode
```

- **第 1 层——路由** *加载外壳，而不是消息*。进入 `/(chat)` 会运行 `loadAppRoute(fetch)`，它会预加载设置、模型列表和服务器属性，以便输入框已经知道哪个模型会回答以及它具备哪些模态（`src/routes/(chat)/+page.ts:4`）。

- **第 2 层——中间件** *并不存在——准入控制位于服务调用内部*。零中间件文件：空的系统消息会被丢弃，当所选模型没有视觉能力时图片部分会被剥离，这发生在请求体构建之前（`src/lib/services/chat.service.ts:930` `normalizeMessagesForApi`，过滤位于 `:1160`）。

- **第 3 层——处理器** *聊天存储会在其他任何事情之前提交用户这一轮*。也没有处理器文件：存储充当处理器——它在一次 Dexie 事务中写入消息分支（父级 `children`、会话 `currNode`），然后根据设置构建请求体——这个本地提交是**第一个持久状态变更，并且它在网络调用之前触发**（`src/lib/services/database.service.ts:204` `createMessageBranch`）。

- **第 4 层——服务** *向 llama-server 发起 POST——第一个出站的外部状态边界*。`sendMessage` 发送规范化后的消息、工具、采样参数、`sse_ping_interval: 1`、`return_progress: true`，以及 `X-Conversation-Id` 头，该头使此请求加入服务器的重放缓冲区；此时服务器端出现了此前不存在的 slot 和 KV cache（`src/lib/services/chat.service.ts:1200` `sendMessage`，`fetch` 位于 `:1460`）。

- **第 5 层——数据库** *将回复流式写入 IndexedDB*。`handleStreamResponse` 拆分 SSE 帧，转发内容/推理/工具调用增量，并每约 500 毫秒将解析后的字节偏移写入 `localStorage`，以便重新加载时能在行边界恢复；在 `[DONE]` 时，存储将最终内容、耗时和模型写入助手行（`src/lib/services/chat.service.ts:494` `handleStreamResponse`、`:1130` `saveStreamStateThrottled`、`database.service.ts:685` `updateMessage`）。

- **第 6 层——响应** *200 已经发出；响应体就是产物*。没有响应映射层——HTTP 响应*就是*答案，只有在流关闭时才确定；出错时会删除恢复键（`clearStreamState`），并为 UI 转换失败信息（`src/lib/services/chat.service.ts:435` `generateTitle`、`:980` `preEncode`，用于两个尽力而为的后续操作）。

### 这个追踪过程揭示了什么

提交边界位于客户端：用户消息在请求离开*之前*就已经持久化在 IndexedDB 中，而助手消息只有在流到达时才持久化——这与商店的先扣款后提交顺序相反，因为丢失已输入内容更糟，而生成总是可以重试。llama-server 被视为一个引擎加上一个短生命周期重放缓冲区，而不是记录系统。200 只承诺一个 SSE 流已经打开——并不承诺答案存在，也不承诺任何内容已被保存。

### 变体——答案仍在生成时用户重新加载

同一用户，在流进行中重新加载。第 1 层再次运行，但第 3 层现在向服务器询问 `POST /streams/lookup` 并探测重放路由，而不是发起一次新的补全；第 4 层变成从 `localStorage` 中的字节偏移开始的一次 `GET` 重放，而第 5 层只有在重放流到达 `[DONE]` 后才写入。

### 变体——无视觉能力的模型收到图片附件

用户将截图拖入纯文本模型。第 2 层会静默过滤 `image_url` 部分（音频路径则换入语音转写文本而不是波形）——第 4 层的请求体只携带文本。IndexedDB 中的附件行保持不变，因此之后切换到视觉模型时仍能找到该图片。

### 变体——服务器未运行

请求被拒绝或 fetch 抛出异常。第 4 层永远得不到流，第 5 层的最终写入永远不会发生，而第 6 层的错误路径会删除恢复键，并将 `TypeError: fetch` 映射为“无法连接到服务器——请检查服务器是否正在运行”。用户的消息行之所以保留下来，正是因为第 3 层在网络之前就已提交，所以点击重试的代价很低。

### 变体——模型调用工具

流中的 `delta.tool_calls` 会合并成一个 JSON 数组，而不是文本。第 5 层增加一次额外写入（一个保存结果的 `role: tool` 分支），处理器运行 `MCPService.callTool`——这是对第三方 MCP 服务器的第二次外部调用——然后带着更长的对话重新进入第 4 层。一个用户轮次，多次 POST。