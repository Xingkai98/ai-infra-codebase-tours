# Chapter 3: ChatRequest

凌晨两点，你写了一个二十行的脚本：读一个问题，`POST` 一次，打印答案。跑通了。你心满意足地去睡觉。

第二天产品经理来了，说：

- 要能连续对话，别每次都从零开始；
- 要能查天气，让模型自己决定什么时候调工具；
- 要能一边生成一边显示，不要等十秒钟才看到第一个字；
- 还要能让 Qwen 这种模型先"想一想"再回答。

你手里还是只有一个 `POST /api/chat`。这四个需求怎么塞进同一个请求体？

答案是：请求体是一张**点菜单**。这一章就把这张单子逐行读一遍——哪一行是"点哪道菜"，哪一行是"上一轮吃过什么"，哪一行是"允许后厨用哪些厨具"，哪一行是"一道道上，还是端齐了再上"。

> 本章引用的行号基于写作时的代码快照；如果你的本地仓库略有偏移，用符号名搜索即可，行为不会变。

---

## 3.1 先把菜单摊开

完整定义在 `api/types.go:139`。为了能在一屏里看清形状，先看节选：

```go
type ChatRequest struct {
	Model    string    `json:"model"`
	Messages []Message `json:"messages"`
	Stream   *bool     `json:"stream,omitempty"`
	Tools    `json:"tools,omitempty"`
	Options  map[string]any `json:"options"`
	Think    *ThinkValue    `json:"think,omitempty"`
}
```

真实结构体比这长得多——还有 `Runner`、`Format`、`KeepAlive`、`Truncate`、`Shift`、`Logprobs`、`TopLogprobs`、`DebugRenderOnly`。但骨架就是上面六行，剩下的都是"加料"。

注意一个细节：`Messages` 那个字段没有 `omitempty`。也就是说，即使你传一个 `nil`，JSON 里也会出现 `"messages": null`。服务端拿到它，多半只能报错。**点菜单可以不勾选配菜，但不能不写主菜。**

---

## 3.2 Model：点哪道菜

```go
Model string `json:"model"`
```

一个字符串，比如 `"llama3.2"`、`"qwen3:8b"`、`"ollama.com/library/gemma3"`。它会被服务端解析成一个 model name（第 5 章的 [manifest](05_manifest.md) 会讲这个名字怎么变成磁盘上的一组 blob），然后把对应的 GGUF 文件加载进显存（第 4 章 [gguf.Model](04_gguf_model.md)）。

对写请求的人来说，这一行最没有歧义。真正有歧义的是下一行。

---

## 3.3 Messages：这张桌子之前点过什么

如果 `Model` 是"点哪道菜"，`Messages` 就是"我们这桌已经吃到哪儿了"。它不是一个字符串，而是一个数组：

```go
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
	Thinking string `json:"thinking,omitempty"`
	Images  []ImageData `json:"images,omitempty"`
	ToolCalls []ToolCall `json:"tool_calls,omitempty"`
	// ... ToolName, ToolCallID
}
```

（`api/types.go:205`）

四个角色，像餐厅里的四种便签：

| Role | 谁写的 | 作用 |
|---|---|---|
| `system` | 开发者 | 开场前贴在墙上的店规："你是客服，不要骂人。" |
| `user` | 用户 | 顾客说的话。 |
| `assistant` | 模型 | 上一轮模型说的话，原样带回来。 |
| `tool` | 工具 | 工具执行结果，附上 `tool_name` / `tool_call_id` 说明它是哪次调用的回执。 |

**为什么必须原样带回来？** 因为服务端不记对话。每次请求都是一个全新的、自包含的世界。这一点和很多"聊天机器人"框架不同，值得停一下：

> 服务端唯一记住的，是"哪个模型还在显存里"。谁跟谁聊了什么，它一概不知。

这带来一个很实在的好处——你想改历史，随时可以改。CLI 里能回退一条消息、编辑后再发，靠的就是"历史在客户端"。代价我们留到「设计取舍」再算账。

还有个容错细节：`Message.UnmarshalJSON` 会把 `Role` 转成小写（`api/types.go:217` 附近），所以客户端发 `"User"` 也能被认出来。协议上的宽容，能省掉很多"为什么我在 Python 里发大写就不行"的工单。

至于 `Thinking` 字段——它是模型上一轮"心里想的那段话"。为什么要把它带回来而不是丢掉？因为渲染成 prompt 时，思维链也是前缀的一部分；丢掉它，前缀就变了，服务端的 KV 缓存就白算了。

---

## 3.4 Stream：一道道上，还是端齐了再上

```go
// Stream enables streaming of returned responses; true by default.
Stream *bool `json:"stream,omitempty"`
```

注意注释里那句 `true by default`。默认是流式的：服务端算出一个 token 就写一行 JSON 出来，客户端边收边打印。

这里用的是 `*bool` 而不是 `bool`，原因很朴素——**要区分三种状态**：

- `nil`：客户端没意见，用服务端的默认值（流式）；
- `&true`：明确要流式；
- `&false`：明确不要流式，等全部算完一次性给我。

如果用 `bool`，JSON 里缺省会被解成 `false`，"没意见"和"明确拒绝"就分不开了。同样的三态设计还出现在 `Think`、`Truncate`、`Shift` 上。

顺带澄清一个常见误解：**客户端并不需要为流式/非流式写两套代码。** 第 2 章的 [Client](02_client.md) 里，`Client.Chat` 永远走同一个 `c.stream(...)`，永远是"按行读"。非流式时，服务端只是写完唯一一行就关掉连接而已。流不流式是服务端的输出节奏，不是两种协议。

---

## 3.5 Tools：允许后厨动用哪些厨具

```go
Tools `json:"tools,omitempty"`
```

（`api/types.go:160`，注意它是**嵌入字段**，所以序列化出来就叫 `tools`。）

`Tools` 是一个 `[]Tool`，每个 `Tool` 里塞一段 JSON Schema：

```go
type ToolFunction struct {
	Name        string                 `json:"name"`
	Description string                 `json:"description,omitempty"`
	Parameters  ToolFunctionParameters `json:"parameters"`
}
```

看起来像 OpenAPI，因为它就是。你要写清楚：函数叫什么、干什么、要哪些参数、参数是什么类型。

**关键认知：模型不会执行任何工具。** 它只是生成一段符合约定的文本——比如 `<tool_call>{"name": "get_weather", ...}</tool_call>`——然后由 Parser 把这段文本切成结构化的 `ToolCall`（第 8 章 [Parser](08_parser.md)）。真正去调天气 API 的，是你的程序。调完了，你把结果包成一条 `role: "tool"` 的 `Message` 追加进数组，再发一次请求。这一来一回，就是一次"工具调用"。

所以 `Tools` 字段的本质是**说明书**，不是**执行器**。

这里还埋着一个容易被忽略的工程量：`ToolCallFunctionArguments` 用的是 `orderedmap.Map` 而不是 `map[string]any`。普通 map 在 `encoding/json` 序列化时会按键排序，可能改变 prompt 中的字节表示；`orderedmap` 保留调用参数/工具属性的原始插入顺序。为什么较真到字节级？因为这段 JSON 最终会进到 prompt 里，而 prompt 是 KV 缓存的前缀；顺序一变，前缀就变，缓存就废。工具越多，这个收益越大。

---

## 3.6 Think：要不要先想一下再上菜

```go
Think *ThinkValue `json:"think,omitempty"`
```

`*ThinkValue` 又是一个三态 + 多档位的设计。它可以是：

- `nil`：用模型自己的默认行为；
- `false`：别想了，直接答；
- `true`：想；
- `"low"` / `"medium"` / `"xhigh"`：按档位想（能不能认这些档位，取决于模型的 Renderer，第 7 章 [Renderer](07_renderer.md) 会讲）。

为什么要多态？因为不同推理模型对"思考"的表达能力不一样。有的只支持开关，有的支持三档，有的（比如某些 Qwen 变体）还能直接给出"低/中/超高"的强度指令。用一个字段表达全部，比加四个布尔字段干净。

**当模型不支持 thinking 时会怎样？** 服务端在渲染 prompt 之前就会检查能力集（`Model.CheckCapabilities`，`server/images.go`），直接返回 `does not support thinking`。这正是 `cmd/cmd.go` 里那句注释的意思：`pass Think here so we fail before getting to the chat prompt`——宁可在门口被拦下，也不要让顾客坐下、点完菜、等二十分钟才被告知"本店没有这道菜"。

---

## 3.7 剩下的加料

| 字段 | 一行解释 | 谁消费它 |
|---|---|---|
| `Runner` | 从 manifest list 里挑一个 runner 变体 | 调度器 |
| `Format` | 要求输出 JSON，或给一个 JSON Schema | 采样端 |
| `KeepAlive` | 这轮结束后，模型在显存里最多再待多久 | 调度器（默认 5 分钟，见第 1 章 [envconfig](01_envconfig.md)） |
| `Options` | `temperature`、`top_p`、`num_ctx` 等采样/运行参数 | 采样端 |
| `Truncate` | 超上下文时截断历史，而不是报错 | 渲染/截断逻辑 |
| `Shift` | 超上下文时滑动窗口 | 同上 |
| `Logprobs` / `TopLogprobs` | 要不要每个 token 的概率，要几个候选 | 采样端 |
| `DebugRenderOnly` | 只返回渲染后的 prompt，不真的跑模型 | 调试用 |

`Options` 是个 `map[string]any`，没有 `omitempty`，所以最省事的写法是**不写**，让服务端用模型自己的默认值。

---

## 3.8 一次请求的旅程

现在把这张菜单送进后厨，看看它经过哪些人：

```mermaid
sequenceDiagram
    participant U as User
    participant C as Client
    participant S as Server
    participant R as Renderer
    participant M as Model

    U->>C: Fill in model messages tools and flags
    C->>S: POST the chat request
    S->>R: Turn messages and tools into one prompt
    R->>M: Feed the prompt tokens
    M-->>S: Stream generated tokens
    S-->>C: Write one JSON object per line
    C-->>U: Invoke the response callback
```

中间那个"Turn messages and tools into one prompt"是最容易被低估的一步。`ChatRequest` 里是结构化的 `[]Message` 和 `[]Tool`，但模型只认识一串 token。谁来翻译？Renderer（第 7 章）。模型吐回来的是 token，谁再翻译成 `Message` 和 `ToolCall`？Parser（第 8 章）。**ChatRequest 是这条流水线的输入契约，两侧各有一个翻译官。**

还有一个能印证分层的细节：`llm/server.go` 里也定义了一个同名的 `ChatRequest`，但字段少得多：

```go
type ChatRequest struct {
	Messages []api.Message
	Tools    api.Tools
	Format   json.RawMessage
	Options  *api.Options
	Think    *api.ThinkValue
	Shift    bool
	// Logprobs, TopLogprobs
}
```

没有 `Model`、没有 `Stream`、没有 `KeepAlive`。不是漏了——是这几个字段在到达 runner 之前就已经被消费掉了：`Model` 用来选模型、`Stream` 决定 HTTP 层怎么写、`KeepAlive` 交给调度器计时。**每一层只带走自己需要的东西，剩下的剥掉。** 这是 API 层和运行时层解耦的标准姿势。

---

## 设计取舍

**1. 为什么 `GenerateRequest` 和 `ChatRequest` 几乎一样却不合并？**

备选方案很诱人：抽一个 `CommonRequest` 内嵌进去。但二者的差异不是"公共 + 独有"，而是语义不同——`GenerateRequest` 的 `Prompt` 是一整段原始字符串，`ChatRequest` 的 `Messages` 是结构化历史。合并之后，JSON 文档、字段注释、示例全都要分叉说明，读者反而更糊涂。

代价是实打实的：新字段要加两遍。`Logprobs` 和 `TopLogprobs` 就在两个结构里各出现了一次。哪天有人只加一边，就会出现"为什么 generate 能拿概率、chat 不行"的诡异 bug。

**2. 为什么 `Tools` 要自定义类型，而不是直接 `[]map[string]any`？**

因为顺序。Go 的 map 遍历顺序是随机的，同一个请求序列化两次，工具定义的字节可能不一样。而这段 JSON 会进 prompt，prompt 是缓存前缀，前缀一变缓存全废。所以 `ToolPropertiesMap`、`ToolCallFunctionArguments` 全部换成了 `orderedmap`。

代价是代码量：为了在保序的同时不丢掉未建模的 JSON Schema 关键字（`Extra map[string]any`），得手写 `MarshalJSON` / `UnmarshalJSON`（`api/types.go` 里有一整段 `unmodeledSchemaKeys` / `marshalWithExtra`）。这是拿"几百行胶水代码"换"每次请求的 prompt 字节级稳定"。

**3. 为什么 `Stream` / `Think` / `Truncate` / `Shift` 全是指针？**

三态。代价是每个调用方都要防 nil，写起来啰嗦。但换来的是**默认值可以演进**——今天默认流式，明天如果要按模型能力或 `Accept` 头动态决定，服务端只需要改默认值，老客户端（不传这个字段）自动跟上，不用发版。

**4. 无状态服务端 + 全量历史，代价是什么？**

好处：服务端可以随便扩缩容，多端各自维护上下文，用户能编辑历史。代价：**每轮都要重传全部历史**，token 成本随轮数平方增长；长对话的请求体越滚越大，带图片时更夸张（`ImageData` 就是 `[]byte`，进 JSON 会变 base64）。

兜底手段是 `Truncate` / `Shift`（上下文超限时不报错），以及服务端的 prompt 前缀缓存。但有个硬边界绕不过去：客户端读响应时用的是 `bufio.Scanner`，单行上限 8MB（`api/client.go` 的 `maxBufferSize`）。想让服务端一行吐回一个超大 JSON，是会被这个限制掐死的。真正的边界不在"能不能发"，而在"能不能收"。

---

## 面试视角

**Q1：`stream` 为什么用 `*bool` 而不是 `bool`？**

答：为了区分"未设置"和"显式 false"。用 `bool` 时 JSON 缺省会解成 `false`，服务端就无法分辨"客户端没意见，用你的默认值"和"客户端明确不要流式"。指针留出了默认值演进的空间——将来服务端想改默认行为，不传字段的老客户端会自动跟上。三 → 边界：代价是调用方必须处处判空，`*req.Stream` 裸解引用会 panic。

常见坑：答"指针省内存"或"nil 等价于 false"。前者错得离谱（指针反而更大），后者正好丢掉了这个设计存在的全部意义。

**Q2：流式响应在 HTTP 层长什么样？为什么不用 SSE？**

答：Ollama 用的是 ndjson——每行一个完整的 JSON 对象，`Content-Type: application/x-ndjson`，客户端按行读、按行解。相比 SSE，省掉了 `data:` 前缀和事件类型解析，任何语言的 HTTP 客户端都能消费；相比 WebSocket，它只需要单向流，不需要握手和心跳。机制 → 代价：没有 SSE 的 `Last-Event-ID` 重连语义，断线只能整轮重发；而且每行有 8MB 的缓冲上限。

常见坑：张口就说"用 WebSocket"。WebSocket 是双向的，这里只需要服务端单向推，用它纯属加复杂度。

**Q3：多轮对话的上下文存在哪里？**

答：客户端。服务端只保留"哪个模型在显存里"这类运行时状态，`Messages` 每次全量上传。好处是服务端无状态、可水平扩展、多端可各自维护历史、用户能编辑历史再重发。代价是每轮重传全部历史，token 成本 O(n²)，所以需要 `Truncate` / `Shift` 兜住上下文溢出。边界：一旦要做真正的多用户共享会话（比如服务端托管 session），这个模型就得推翻重来。

常见坑：答"服务端存 session"。真去看代码就会发现请求里带着完整历史，服务端根本没地方存。

**Q4：工具调用里的工具，到底是谁执行的？**

答：没人替你做。模型只是生成一段符合约定的文本，Parser 把它切分成结构化的 `ToolCall`；执行是你的程序的责任。执行完，你把结果包成 `role: "tool"` 的 `Message`（带上 `tool_name` / `tool_call_id` 对上是哪次调用），追加进 `Messages`，再发一次请求。所以 `ChatRequest.Tools` 是"工具说明书"，不是"工具本身"。这个往返还解释了为什么参数要保序：工具定义会进 prompt，顺序抖动会打掉前缀缓存。

常见坑：以为服务端会替你去请求天气 API。

**Q5：客户端传 `think: true`，但模型不支持思考，会怎样？**

答：服务端在渲染 prompt 之前就检查模型的能力集（`Model.CheckCapabilities`），直接返回 `does not support thinking`。这是刻意的"早失败"——比让用户看着光标闪三十秒才报错好得多。这也是为什么 `Think` 字段在加载模型时就会被传进去（`cmd/cmd.go` 里那句 `pass Think here so we fail before getting to the chat prompt`）。

常见坑：以为这个参数会被静默忽略。

---

菜单写到这里就完整了：主菜（`Model`）、历史订单（`Messages`）、厨具清单（`Tools`）、上菜方式（`Stream`）、要不要先想（`Think`）。

但后厨还有一件事没解决——它得先知道这道菜的原料长什么样。模型文件里到底存了什么？架构是什么、有多少层、上下文多长、用的是哪个 chat template？这些信息全都藏在 GGUF 文件的头部。下一章，我们拆开 [gguf.Model](04_gguf_model.md)，看看一块二进制是怎么变成"可被调度、可被渲染"的模型的。