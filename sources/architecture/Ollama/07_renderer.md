# Chapter 7: Renderer

你写了一个聊天界面，`POST /api/chat` 请求体是这样的：

```json
{"messages": [
  {"role": "user", "content": "你好"},
  {"role": "assistant", "content": "你好，有什么可以帮你？"},
  {"role": "user", "content": "刚才我说了几个字？"}
]}
```

第一轮它答得很正常。第二轮它答非所问，好像根本没看见前两句。换个模型，同样的请求体，又对了。

原因通常不在模型，而在**它看到的字符串**。LLM 读不懂 JSON，它读的是一段经过训练的、字节级固定模式：Qwen 系列期望看到 `<|im_start|>user\n...<|im_end|>` 这样的分节，Llama 3 期望 `<|start_header_id|>user<|end_header_id|>`，Gemma 又换一种。你发出的 JSON 其实只到达了服务器，从服务器到模型还有一段翻译要走。这一段翻译就是 `Renderer`。

这一章讲它怎么把 `api.Message` 对话、工具清单和 `think` 设置改写成模型认识的提示词字符串；下一章的 [Parser](08_parser.md) 讲反方向。

---

## 7.1 一端是结构，一端是字面

给模型的东西不止是「上一句说了什么」。翻回 [ChatRequest](03_chatrequest.md) 会看到，一条 chat 请求至少夹着四类语义：

- `Messages []Message`：历史，包含 `Role`、`Content`、`Thinking`、`ToolCalls`、`Images`；
- `Tools []Tool`：这次允许模型调用的函数列表；
- 每个 `Message` 里可能的 `ToolCalls` 和 `ToolCallID`：之前的工具调用与返回；
- `Think *ThinkValue`：是否思考、思考多深。

这些字段在源码里是明确存在的：`Messages` 在 `api/types.go:147`，`Tools` 在 `api/types.go:160`，`Think` 在 `api/types.go:167`；而 `Message` 本体在 `api/types.go:205`，其中 `Thinking` 在 `api/types.go:210`，`ToolCalls` 在 `api/types.go:212`，`ToolCallID` 在 `api/types.go:214`。

这些在 Go 侧都是结构体字段。模型读到的是**字节**。中间就要有人按一套约定把结构体逐字铺开——不是序列化，而是**排版**。排版错了，模型看到的分节不对，就会把历史当成新的系统指令，或者把工具定义当成聊天内容。

`Renderer` 的接口就三行（`model/renderers/renderer.go:10`）：

```go
type Renderer interface {
	Thinking() *model.Thinking
	Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error)
	LeadingBOS() string
}
```

三个方法，各做一件很具体的事：

- **`Render`**：核心。吃一整段历史、工具清单和 think 设置，吐一串可以直接送进 tokenizer 的字符串（`model/renderers/renderer.go:12`）。
- **`Thinking()`**：告诉调用方这个模型家族接受哪些 `think` 值（`model/renderers/renderer.go:11`）。比如原文提到 `qwen3.8` 的档位列表来自 `Thinking()`，但具体 `Values` 清单不在给定片段中，标「待核」；可核实的是，`server/model_thinking.go:70` 会通过 `resolveRendererName` 找到渲染器，并在 `server/model_thinking.go:84` 对 `qwen3.8` 把默认档位调成 `"medium"`（`server/model_thinking.go:85`）。有了它，服务器就能在**渲染前**拒绝一个不合法的 `think: "turbo"`，省下一次无用的模型调用。
- **`LeadingBOS()`**：返回字符串开头的 BOS token，没有就返回空串（`model/renderers/renderer.go:13`）。有些模型 tokenizer 会自动加，有些需要渲染器显式写，这里必须给一个统一答案。

注意 `Render` 的返回值是 `(string, error)`——它会拒绝。原文提到 `Qwen35Renderer.validateMessages` 在 qwen3.8 变体里硬性要求：历史里必须存在一条「不像工具回执」的 user 消息，否则返回错误。**待核：给定源码片段未包含 qwen35.go 这一段实现。** 但这个职责划分是合理的：这不是模型层能做的校验，属于渲染器的职责——只有它最清楚这套排版需要什么前置条件。

---

## 7.2 名字从哪来

`Server` 拿到 chat 请求后，先经过 [Model](06_model.md) 把模型名解析成一份配置，里面有 `Config.Renderer`——一个字符串。这个名字是在 `ollama create` 时写进配置的：`server/create.go:89` 会把请求里的 `R.Renderer` 写入 `config.Renderer`，`server/images.go:687` 也会在 `Model.String()` 里把 `m.Config.Renderer` 输出成 `renderer` 指令。原文说它还可能是服务器按模型元数据自动选出来的；自动选择的具体规则不在给定片段中，标「待核」。

拿到名字后，走同文的 `rendererForName`（`model/renderers/renderer.go:57`）：

```go
func rendererForName(name string) Renderer {
	if constructor, ok := registry.renderers[name]; ok {
		return constructor()
	}
	switch name {
	case "qwen3.5", "tev1":
		renderer := &Qwen35Renderer{isThinking: true, emitEmptyThinkOnNoThink: true, useImgTags: RenderImgTags}
		return renderer
	case "qwen3.8", "d3":
		return newQwen38Renderer()
	...
	default:
		return nil
	}
}
```

两条路：先在 `registry.renderers` 这张 map 里查（`model/renderers/renderer.go:58`），查不到再落到一个又长又直白的 switch（`model/renderers/renderer.go:61`）。前者给扩展和测试用（`Register` + `RendererConstructor`，见 `model/renderers/renderer.go:28` 和 `model/renderers/renderer.go:36`），后者是内置的一长串模型家族清单。比如 `qwen3.5`/`tev1` 在 `model/renderers/renderer.go:75`，`qwen3.8`/`d3` 在 `model/renderers/renderer.go:80`。返回 `nil` 不是错误——说明这个名字不想走自定义渲染器（`model/renderers/renderer.go:143`），交给别的路径：Go `TEMPLATE`（`OLLAMA_GO_TEMPLATE` 控制，见 `envconfig/config.go:GoTemplate`，该文件与行号不在给定片段中，标「待核」）或者 GGUF 自带的 `tokenizer.chat_template`。

如果调用方已经拿到名字并要直接渲染，会走 `RenderWithRenderer`：它先 `rendererForName`，为 `nil` 就返回 `unknown renderer` 错误（`model/renderers/renderer.go:40`、`model/renderers/renderer.go:43`）。

这几条路怎么选的「判决书」在 `server/images.go:383` 的 `selectedTemplateSource`：

```go
switch {
case m.Config.Renderer != "" && m.Config.Parser != "":
	return "renderer_parser"
case m.Config.Renderer != "":
	return "renderer"
case m.Config.Parser != "":
	return "parser"
case usesHarmony:
	return "harmony"
case shouldUseGoTemplate(m):
	return "go_template"
case m.HasChatTemplate:
	return "gguf_chat_template"
default:
	return "none"
}
```

对应源码行是 `server/images.go:385`、`server/images.go:387`、`server/images.go:389`、`server/images.go:391`、`server/images.go:393`、`server/images.go:395`、`server/images.go:398`。

一句话：**渲染器不是唯一解，是首选解**。走哪条路，取决于模型配置、有没有 GGUF chat_template、有没有 Go 模板、以及 `OLLAMA_GO_TEMPLATE` 的默认值。这个版本里 `renderer_parser` 的优先级最高，因为 Ollama 自己写了渲/解一对的模型家族，把它交给 llama-server 的 Jinja 模板容易在工具多轮、think 分节这些地方出错（下一章还会再碰这个话题）。

---

## 7.3 一次真实的翻译

光看接口体会不到排版有多琐碎。原文拿 `Qwen35Renderer` 当活标本，看它怎么把一条 `api.Message` 变成 ChatML。

**待核说明：给定源码片段不包含 `qwen35.go` 的内部实现，因此 7.3.1 到 7.3.5 中关于 `Qwen35Renderer` 的具体代码与分节细节保留原文，并统一标注「待核」。可核实的接线是：`server/prompt.go:146` 的 `renderPrompt` 在 `m.Config.Renderer != ""` 时调用 `renderers.RenderWithRenderer`（`server/prompt.go:147`、`server/prompt.go:149`）。**

它先算三件事：`isThinking` 是请求里的 `think` 覆盖渲染器默认值；如果有 `think` 就校验它合不合法；`reasoningInstructions` 是 qwen3.8 特有的推理档位提示（原文提到 `qwen38ReasoningInstructions`，待核）。

### 7.3.1 system 与工具清单（待核）

当历史第一条是 `system` 且带了 tools 时，它把两者合并到一个 system 轮：

```go
if len(tools) > 0 {
	sb.WriteString(imStartTag + "system\n")
	sb.WriteString("# Tools\n\nYou have access to the following functions:\n\n<tools>")
	for _, tool := range tools {
		b, _ := marshalWithSpaces(tool)
		sb.Write(b)
	}
	sb.WriteString(qwen35ToolPostamble) // 一段固定的调用格式说明
	...
	sb.WriteString(imEndTag + "\n")
}
```

这里有两个值得注意的排版决定：

- **工具不是作为一段 JSON 塞进 prompt**，而是逐条序列化进 `<tools>...</tools>` 块，并在其后追加 `qwen35ToolPostamble`——一段冗长的「调用必须包在 `<tool_call>` 里、必须写 `<function=name>`、不能带后缀」的协议说明。模型需要这段说明，不是因为服务器喜欢啰嗦，而是因为它跟下一章的 Parser 有**协议**：parser 认 `</tool_call>` 结尾，渲染器就负责把规则说清楚。**待核：给定片段未包含 Qwen35 的 postamble 实现。**
- **`imStartTag`/`imEndTag`** 就是 ChatML 的 `<|im_start|>` 和 `<|im_end|>`。如果你好奇常量值，可以搜这两个名字；这里只说结论：模型训练时看过这两个 token，任何别的分隔符都会让它失忆。**待核：常量定义不在给定片段中。**

### 7.3.2 用户轮、工具回执轮（待核）

循环里对 `user` 和「非首条 system」的处理很简洁：

```go
if message.Role == "user" || (message.Role == "system" && i != 0) {
	sb.WriteString(imStartTag + message.Role + "\n" + content + imEndTag + "\n")
}
```

`tool` 轮到得稍微绕一点——它连续出现时会被合并成一个 user 轮：

```go
} else if message.Role == "tool" {
	if i == 0 || messages[i-1].Role != "tool" {
		sb.WriteString(imStartTag + "user")
	}
	sb.WriteString("\n<tool_response>\n" + content + "\n</tool_response>")
	if i == len(messages)-1 || messages[i+1].Role != "tool" {
		sb.WriteString(imEndTag + "\n")
	}
}
```

为什么合并？因为在一轮里模型可能并行调用多个工具，返回时是好几条 `role: "tool"` 的消息。模型训练时的格式是**一个 user 轮里多个 `<tool_response>` 块**，不是多个 user 轮。渲染器必须把语义上的「一批工具回执」压成字面意义上的「一个 user 轮」。**待核：以上 Qwen35 合并逻辑不在给定片段中。**

### 7.3.3 assistant 轮的 think（待核）

这是全篇最绕的地方。assistant 历史里可能有 `Thinking` 字段（上一轮模型思考的原文），也可能没有；可能 `content` 里已经混着 `<think>...</think>` 标签，也可能没有。渲染器得决定往哪儿找：

```go
contentReasoning, content := splitQwen35ReasoningContent(
	content, message.Thinking, renderAssistantThinkBlock, variant != qwen35Renderer38)
```

`splitQwen35ReasoningContent` 的逻辑：如果 `message.Thinking` 非空且这一轮「开 thinking」，直接用它作为推理内容、`content` 原样保留；否则内容里出现 `</think>` 时按标签切开，切下来的部分当推理。这就能解释为什么 [ChatRequest](03_chatrequest.md) 的 `Message` 既有 `Thinking` 字段又要容忍内容里带标签——不同来源（客户端回传 vs 模型原始输出）走的通道不一样。`Message.Thinking` 字段本身可在 `api/types.go:210` 核实。

拿到 `contentReasoning` 之后，写出来只有两种形态：

```go
if renderAssistantThinkBlock {
	sb.WriteString(imStartTag + message.Role + "\n<think>\n" + contentReasoning + "\n</think>\n\n" + content)
} else {
	sb.WriteString(imStartTag + message.Role + "\n" + content)
}
```

`renderAssistantThinkBlock` 由 `alwaysRenderAssistantThinkBlock || (isThinking && i > lastQueryIndex)` 决定：qwen3.8 永远开一个 `<think>` 块（哪怕是空的），旧变体只在「最后一问之后」开——因为**只有最近一轮的思考才值得重放**，再早的历史开了也只是浪费 context。**待核：以上 Qwen35 条件判断不在给定片段中。**

### 7.3.4 工具调用字面（部分可核实）

assistant 轮里的 `ToolCalls` 按 Qwen 的 XML 风格铺开：

```
<tool_call>
<function=get_current_temperature>
<parameter=location>
San Francisco
</parameter>
<parameter=unit>
celsius
</parameter>
</function>
</tool_call>
```

`for` 遍历 `toolCall.Function.Arguments.All()` 时用的是**插入顺序**。这一点可以从 API 类型核实：`ToolCallFunctionArguments` 的注释明确说它按插入顺序保存（`api/types.go:240`），`All()` 也明确按插入顺序迭代（`api/types.go:277`），`Set` 同样保持插入顺序（`api/types.go:258`）。为什么在意顺序？模型自己对参数顺序敏感，训练数据里出现的顺序就是它期望的顺序；`map` 遍历顺序是会变的，所以 API 层专门用有序映射而不是 `map[string]any`。

### 7.3.5 prefill（待核）

最后一步很像写作文时先写「答：」。历史都渲染完之后，循环还会补一段：

```go
if lastMessage && !prefill {
	sb.WriteString(imStartTag + "assistant\n")
	if isThinking {
		sb.WriteString("<think>\n")
	}
}
```

这段的意义是：**把模型的起手式先写出来**。模型读到 `<|im_start|>assistant\n<think>\n` 就知道「接下来该我说话了，而且先进入思考」。这也是为什么 prefill 只在「最后一条不是 assistant」时才写：如果最后一条就是 assistant（用户在做 assistant prefix 续写），那本来就轮不到服务器加起手式。**待核：以上 Qwen35 prefill 逻辑不在给定片段中。**

把同一段历史拼起来，效果大概是（待核）：

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
今天北京天气怎么样？<|im_end|>
<|im_start|>assistant
<think>
需要调用天气工具。
</think>

<tool_call>
<function=get_weather>
<parameter=city>
Beijing
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
{"temp": 22, "condition": "晴"}
</tool_response><|im_end|>
<|im_start|>assistant
<think>
```

到这里，一个「工具多轮 + 显式思考」的对话被原样改写成模型能读懂的字节流。`Render` 的职责到此为止，接下来 tokenizer 和 llama-server 接手。

---

## 7.4 一张图串起来

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    participant R as Renderer
    participant L as LLM

    C->>S: Send chat history and tool list
    S->>R: Ask renderer for prompt string
    R-->>S: Return prompt with model tokens
    S->>L: Tokenize and run inference
    L-->>S: Stream generated tokens
    S-->>C: Stream chat response
```

图里没画 Model，但如果把 `Model` 塞进来，它做的事就是「根据 `Config.Renderer` 找一个具体渲染器」。逻辑顺序是：请求到达 → 请求体里 `model` 字段解析成 `Model`（[第 6 章](06_model.md)）→ `Config.Renderer` 决定 `rendererForName` 返回什么（`model/renderers/renderer.go:57`）→ 具体渲染器吐 prompt（`server/prompt.go:146`、`server/prompt.go:149`）→ tokenizer → 推理。调试时如果只想看 prompt，不走推理，可以打开 `DebugRenderOnly`（`api/types.go:177`；generate 侧在 `api/types.go:125`），`server/routes.go:716` 会直接返回渲染结果。

---

## 7.5 一份渲染器清单

不是所有渲染器长得都一样，但该做的事基本固定。检查任何一个 renderer 时，按这份清单过一遍：

1. **system 消息**：模型只认一条还是多条？原文说 qwen3.8 强制只有一条，`normalizeQwen38Messages` 会合并；**待核：给定片段未包含该实现。** 合并时是否保留原顺序？
2. **工具定义**：有没有固定的调用格式说明块？工具 JSON 是压缩还是带空格？原文提到的 `marshalWithSpaces` 等细节**待核**，因为不在给定片段中。
3. **assistant 的 think**：`Thinking` 字段在 `api/types.go:210`，`<think>` 标签两条来源都要覆盖吗？旧历史要不要重放思考？Qwen35 的具体规则**待核**。
4. **工具调用与回执**：`ToolCalls` 在 `api/types.go:212`，`ToolCallID` 在 `api/types.go:214`。多工具并行时，回执合并成一轮还是多轮？`ToolCallID` 有没有地方需要出现？Qwen35 的合并规则**待核**。
5. **图片**：放在 `<|vision_start|><|image_pad|><|vision_end|>` 这种内联位置，还是 `<img>` 标签？这是 `RenderImgTags` 那个全局开关在管的事（`model/renderers/renderer.go:26`）。`server/prompt.go:105` 的 `imageTaggedMessages` 也参与图片标记；当 `m.Config.Renderer != ""` 时它会跳过旧的 `[img-n]` 注入（`server/prompt.go:121`），只有在没有 renderer 时才走 `prefix + prompt` 的兼容路径（`server/prompt.go:135`）。
6. **prefill**：最后一条是 user 时，要不要补 assistant 起手式？`think` 为 true 时前缀有没有 `<think>`？**待核：Qwen35 prefill 细节不在给定片段中。**
7. **错误**：空历史、hist 里没有 user、system 带 image，这些算不算渲染失败？`Render` 本身返回 `(string, error)`（`model/renderers/renderer.go:12`），所以渲染器可以拒绝。原文提到的 `validateMessages` 是每个有强前置条件的渲染器都该有的东西——**待核：给定片段未包含该实现。**
8. **LeadingBOS**：有些 tokenizer 自动加 BOS，有些要显式写。接口在 `model/renderers/renderer.go:13`，辅助函数 `LeadingBOSForRenderer` 在 `model/renderers/renderer.go:48`。这里返回空串表示「我不加，交给 tokenizer」，语义上和「我不需要」不一样。

一个渲染器完整实现这八条，常常要 200 到 400 行。原文说 `Qwen35Renderer` 接近 400 行——**待核：行数统计不在给定片段中。** 审阅它的复杂度时，不要说「它凭什么这么长」，要说「它凭什么敢更短」。

---

## 设计取舍

**为什么不用一套放之四海而皆准的字符串模板？**

理想主义者会说：一个 Jinja 模板就能覆盖所有模型。现实是：

- 模型家族之间模板差异是**语义级**的。有的要求 system 只能一条，有的允许多条；有的工具调用必须是 XML，有的是 JSON，有的混着 BBCode；有的把 think 放在 `<think>` 里，有的放在特殊 token 之间。
- 模板语言写条件分支（「只有最近一轮的 assistant 才重放思考」）需要记住多少条历史——Jinja 能表达，但调试成本极高，一个空格错位整条 prompt 就崩了。
- 用 Go 写渲染器：能跑单元测试、能在 `Render` 里 return error（`model/renderers/renderer.go:12`）、能按模型家族拆分文件，让每个家族有独立的演化节奏。代价是 model 家族一多，代码量线性上升，跟上游 HF 模板也更容易 drift。

**为什么还留 GGUF chat_template 和 Go template 两条路？**

因为生态里模型源源不断，Ollama 不可能给每个新模型手写渲染器。这两条路是「自动识别 + 通用执行」的兜底：GGUF 里自带的 `tokenizer.chat_template` 常能覆盖 80% 的新模型；Go template 更老，但是个稳定的第三方扩展点。`selectedTemplateSource()` 的 switch 顺序解释了它们和 renderer 的关系——`renderer_parser` 优先（`server/images.go:385`），然后 `renderer`（`server/images.go:387`），再往后才是 harmony、go_template、gguf_chat_template（`server/images.go:391`、`server/images.go:393`、`server/images.go:395`）。**renderer 是优先解，其他是兜底**。真的出现工具多轮或 think 分节错乱，Ollama 团队通常会为那个家族写一个新渲染器。判断模板是否能支持工具往返，源码里还有 `chatTemplateHasToolRoundTrip`（`server/images.go:261`）和 `chatTemplateHasToolCallIDs`（`server/images.go:283`）这类检测函数。

**代价：**

- `RenderImgTags` 是个 **global flag**（`model/renderers/renderer.go:26`）。`server` 包在 `init` 时置 true（`server/routes.go:130`），其他上下文保持 false。这带来一个隐患：同一进程内不同请求没法用不同取值。真实场景里这个问题不大（一个 server 进程只一个用途），但单测要小心 reset。这算是「简化选项扩散」的一次妥协。
- 新字段扩散慢。想象几年后 `api.Message` 增加一个新字段（比如 `Reasoning` 或 `Citations`），每个 renderer 都要改一遍，不响应的那些静默丢弃该字段。这比单模板方案难受，但换来的是可控的正确性。

**负载下会不会坏？**

不会。渲染器是 CPU-bound 纯字符串拼接，除了 `RenderImgTags` 那个 flag 基本无共享状态，每个请求独立调用。真正的压力在于**长上下文**：历史翻倍时字符串大小翻倍，tokenizer 时延翻倍，但那不是渲染器独有的问题。渲染器本身在这个环节上不是瓶颈。

---

## 面试视角

**Q1：Renderer 和 Parser 看起来是反方向，为什么要拆成两个组件？直接合并成一个双向组件不是更省事？**

答：两个组件处理的是**两条不同生命周期**。Renderer 处理输入时是一次性、确定性、可重跑——同一个 `[]Message` 永远得到同一个 prompt。它的接口只返回 `(string, error)`（`model/renderers/renderer.go:12`）。Parser 处理输出时要**跨 chunk 保存状态机**：`<tool_call>` 的 `<` 可能落在 chunk A 结尾、`tool_call>` 落在 chunk B 开头，parser 必须记住已经看到了 `<tool_...` 这半截。**待核：Parser 的跨 chunk 状态机实现不在给定片段中，但这是拆分的主要理由。** 把它们做成一个接口，要么强迫 renderer 背上状态机，要么强迫每次渲染都重头初始化 parser 的历史，两种都不干净。模板方法论上还有一点：pair 分开更利于单测——渲染器的单测只看字符串，parser 的单测模拟流式 chunk。

常见误区：答成「renderer 也解析 prompt」。Render 不撒谎：它**只输出**。

---

**Q2：为什么 `think` 参数不是 `bool`，而是 `*ThinkValue` 这样一个包了 `any` 的结构？**

答：因为后训练模型把「思考强度」变成了**离散档位**，不是开或关。`ChatRequest.Think` 的类型就是 `*ThinkValue`（`api/types.go:167`）。原文说 qwen3.8 的 `Thinking()` 返回 `Values: []any{false, "low", "medium", "xhigh"}, Default: "xhigh"`——具体列表待核，因为给定片段没有这段；可核实的是，`server/model_thinking.go:84` 对 `qwen3.8` 会把默认档位设为 `"medium"`（`server/model_thinking.go:85`）。用户可以说「别思考」「轻度」「深度」。老模型只有 true/false，但接口必须容纳更细的档位，所以 `ThinkValue.Value` 是 `any`。渲染器 `Thinking()` 返回合法值列表，服务器在**渲染前**做合法性检查，比渲染完再让 llama-server 报错省事。`server/routes.go:520` 还会调用 `renderers.ResolveThinking` 把请求值和模型默认值合并。

常见误区：以为 `ThinkValue` 是 boolean 的简写。它确实是更宽的类型，但并不是「所有模型都支持所有档位」——每个 renderer 的 `Thinking()` 才是这个模型的实际档位清单（`model/renderers/renderer.go:11`）。

---

**Q3：模型渲染错了会怎样？如何定位是渲染器的锅还是别的层？**

答：症状分两类。**轻**：历史丢了一部分（比如 system 合并错、早轮思考被吞），模型回答里出现「你说的第一句是什么」这类失忆。**重**：模型把工具定义当成聊天内容回复，或者把 XML 标签原样打印出来，说明渲染器和 parser 的协议对不上。定位手法：用 `DebugRenderOnly`（`api/types.go:177`）打开，服务器会**返回渲染出的字符串而不跑推理**——`server/routes.go:716` 会构造 `DebugInfo.RenderedTemplate` 并直接返回。肉眼对一遍是不是该有的样子。把这段字符串喂给模型的人肉复现，能确定是 prompt 错还是模型本身的行为问题。如果 renderer 名字是 `nil`（走了兜底模板），再加一步：显式设置 `Config.Renderer` 再试。

常见误区：把渲染问题归因到「模型训练得不好」。99% 的多轮失忆是渲染器/模板的问题，模型只是忠实地按看到的字节回答。

---

**Q4：Ollama 已经有一整套 GGUF `chat_template` 的支持，为什么还要为每个模型家族手写 Go 渲染器？**

答：`chat_template` 是上游模型发布时自带的，理论上通用，但实际有三个坑：（1）Jinja 模板的**工具多轮**支持常常不完整——`chatTemplateHasToolRoundTrip` 这个检测函数（`server/images.go:261`）就是判断模板能否把 `tool_calls` 和 `tool_response` 都正确处理；（2）有些模板需要保留工具调用 ID，源码里用 `chatTemplateHasToolCallIDs` 检测 `[CALL_ID]` 和 `tool_call.id`（`server/images.go:283`），Go 模板带不了这个 ID，所以这类模板必须优先；（3）模板是自由文本，没法在编译期做类型检查，一个 `{{ messages[0].role }}` 的空指针错误要等到跑起来才崩。手写 Go 渲染器能覆盖这三条，代价是代码量，以及跟上游模板 drift 的风险。`selectedTemplateSource()` 的顺序（`server/images.go:383`）就是这场权衡的定稿：**能覆盖就用手写，覆盖不了才回退**。

常见误区：以为「手写渲染器绕开了 GGUF」。不是——模型结构、tokenizer、special token 全在 GGUF 里，渲染器只是排字符串的顺序。

---

**Q5：给 Ollama 加一个新模型家族，渲染器部分至少要做什么？**

答：四步。第一，在 `registry` 或 switch 里注册名字，`rendererForName` 能找到：要么 `Register`（`model/renderers/renderer.go:28`），要么在 switch 里加 case（`model/renderers/renderer.go:61`）；第二，实现 `Render`——大部分工作量在编排 system/user/assistant/tool/think 五种轮次，以及把工具定义和调用协议说清楚（`model/renderers/renderer.go:12`）；第三，实现 `Thinking()`，返回这个家族支持的档位列表（`model/renderers/renderer.go:11`），老模型一般 `{false, true}`，新模型可能带 `"low"/"high"`；第四，实现 `LeadingBOS()`（`model/renderers/renderer.go:13`），明确 tokenizer 自己会不会加 BOS。写完至少补两个测试用例：纯文本多轮 + 工具多轮，且要覆盖 think 的显式开和显式关。最后在 `Model.Config.Renderer` 通过 Modelfile 的 `RENDERER` 指令或者自动检测指到这个名字上；`server/create.go:89` 会把 create 请求里的 renderer 写入配置，`server/images.go:687` 会把它再输出成 Modelfile 指令。

常见误区：只做「纯聊天」用例。工具多轮才是真正的难点，即使模型家族本身支持工具，渲染器铺错一个换行都会让工具调用解析失败。

---

渲染到这里就结束了。模型的输出是一串 token，里面混着思考、正文、工具调用三个语义通道，而且通道之间的边界还得猜——有的模型用 `<think>` 标签标得清清楚楚，有的只在 special token 上做分隔。谁来把这锅汤重新倒回结构化的 `Message`？这就是下一章 [Parser](08_parser.md) 要解决的问题：它是 Renderer 的反向翻译，也是每个模型家族必须配对的另一半。