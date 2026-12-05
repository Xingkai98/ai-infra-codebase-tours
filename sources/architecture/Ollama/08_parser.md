# 第 8 章：Parser

你盯着终端，模型正在一个字一个字地往外吐。

前 200 个字很干净。然后屏幕上突然冒出一串东西：

```
好的，我查一下。
<tool_call>
<function=get_weather>
<parameter=city>
Beijing
</parameter>
</function>
</tool_call>
```

用户当然不想看到这些标签。用户想看到的是“正在查询北京的天气”，然后程序真的去调了一次天气接口，把结果补回对话。

问题在于，这串 token 是一片一片来的。它到达的顺序可能长这样：

```
帧 1: "好的，我查"
帧 2: "一下。\n<"
帧 3: "tool_ca"
帧 4: "ll>\n<function=get_weather>"
```

你不可能等全部到达再处理，因为“逐字显示”正是流式的意义。可你也不能一看见 `<` 就宣布工具调用开始——万一那只是正文里的“1 < 2”呢？

这就是 `Parser` 要解决的问题。它像一个传送带旁边的分拣员：每一帧送来几个字符，它必须当场决定这一件该进“正文”筐、“思考”筐，还是“工具调用”筐；而有些标签横跨两个包裹，它得先捏在手里，等下一件到了再决定。

`Parser` 和上一章的 [Renderer](07_renderer.md) 是一对反向操作：Renderer 把结构化对话压成模型认识的字符串，Parser 把模型吐出来的字符串还原成结构化结果。上一章讲的是“怎么问”，这一章讲的是“怎么听”。

> 本章引用的行号基于写作时的代码快照；如果你的本地仓库略有偏移，用符号名搜索即可，接口和状态机的形状不会变。

---

## 8.1 六个方法，一份契约

先看 `model/parsers/parsers.go:12` 定义的接口：

```go
type Parser interface {
	Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool
	Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error)
	PreservedTokens() []string
	ThinkingClose() []string
	HasToolSupport() bool
	HasThinkingSupport() bool
}
```

六个方法，分成三类，职责很清楚。

**第一类：一轮对话的生命周期。** `Init` 在一轮开始前调用一次，把工具清单、上一条消息（可能是一个 assistant 的预填充）、`think` 设置交给解析器。它返回一份“可能被改过的”工具清单：大多数解析器原样返回，但个别模型（比如 harmony）对工具名有额外约束，需要在这里做一次改名。`Init` 同时负责把累加器、状态、调用计数这些字段清零——这一点下面会专门讲。

**第二类：流式分拣。** `Add` 是核心。每一帧文本进来调一次，返回四样东西：

- `content`：这段可以立刻显示给用户的正文；
- `thinking`：这段是模型的“自言自语”，不该混进正文；
- `calls`：这段解析出了一个完整的工具调用；
- `err`：解析失败。

注意 `Add` 的 `done` 参数。它不是“这一帧是最后一帧”，而是“这是最后一帧”的信号——用来告诉解析器：别憋了，把累加器里剩下的东西全部当成正文吐出来。

**第三类：声明。** `PreservedTokens` 告诉底层 detokenizer：“这几个字符串你得原样留在输出流里。”解析器就是靠它们识别边界的。在 `llm/server.go:198`（行号待核）的 `CompletionRequest` 里，这个字段的注释写得很直白：parser tokens to render as text，非 llama-server 的 runner 会忽略它。`ThinkingClose` 同理，它告诉上游“思考段从哪个字符串结束”，好让 runner 在正确的位置设置停止条件。最后两个 `HasToolSupport` / `HasThinkingSupport` 是能力声明，8.6 节会详细说它们怎么被消费。

一句话总结这份契约：**解析器是一个有状态的流式转换器，外界只负责喂字符，它负责把字符变成 API 能表达的三样东西。**

---

## 8.2 名字到解析器：一张注册表

解析器不是凭空选的，它挂在模型的配置上。回看 [Model](06_model.md) 里那套装配流程：`server/model.go` 的 `parseFromModel` 会打开模型的 config blob，解码成一个 `model.ConfigV2`，其中就有一个 `Parser` 字段。

这个字段从哪来？创建模型时。`server/create.go` 的 `CreateHandler` 里有这么一句（行号待核）：

```go
config.Renderer = r.Renderer
config.Parser = r.Parser
config.Requires = r.Requires
```

也就是说，创建者（Modelfile 或 safetensors 导入流程）明确告诉服务器：这个模型该用哪个解析器。这个字符串一路写进 config 层，之后每次加载模型都能读到。

拿到名字之后，`ParserForName`（`model/parsers/parsers.go:40`，行号待核）负责把它变成实例。骨架就是这样一张 switch：

```go
func ParserForName(name string) Parser {
	if parser, ok := registry.constructors[name]; ok {
		return parser()
	}
	switch name {
	case "qwen3":        return &Qwen3Parser{...}
	case "qwen3-coder":  return &Qwen3CoderParser{}
	case "gemma4":       return &Gemma4Parser{...}
	case "passthrough":  return &PassthroughParser{}
	// ... 还有十几个
	default:             return nil
	}
}
```

三个细节值得停一下。

**每个名字返回一个新实例。** 这不是随手写的。解析器的状态（当前状态、累加器、调用序号）都挂在实例上，如果复用同一个实例，上一轮没闭合的半截标签会污染下一轮。所以注册表存的是构造函数，不是单例。

**注册表优先。** 有些解析器走 `Register` 显式注册（比如 harmony，它有自己的一套状态机），查找顺序是先注册表、后 switch。这让“内部默认实现”和“可插拔实现”能共存。

**找不到就返回 `nil`。** 这代表“这个模型不需要解析，输出原样就是正文”。`PassthroughParser` 是它的显式版本，行为一样：`Add` 直接 `return s, "", nil, nil`。区别只是 `nil` 表示“没配”，`passthrough` 表示“明确配了一个什么都不做的”。

---

## 8.3 状态机：两个状态，一个累加器

抽象讲完，看一个真实的解析器。`Qwen3CoderParser`（`model/parsers/qwen3coder.go:26`，行号待核）是个很好的样本，因为它只处理工具调用，逻辑干净。

它有两个状态（`model/parsers/qwen3coder.go:19` 附近）：

```go
const (
	toolOpenTag  = "<tool_call>"
	toolCloseTag = "</tool_call>"
)

const (
	qwenParserState_LookingForToolStart qwenParserState = iota
	qwenParserState_CollectingToolContent
)
```

状态机只有两条边：

```
LookingForToolStart  --看见 <tool_call>-->  CollectingToolContent
CollectingToolContent --看见 </tool_call>-->  LookingForToolStart
```

字段也就三个：`state`、`acc`（`strings.Builder`，累加器）、`callIndex`（这一轮第几个工具调用）。

`Add` 很短（`model/parsers/qwen3coder.go:60`，行号待核）：

```go
func (p *Qwen3CoderParser) Add(s string, done bool) (string, string, []api.ToolCall, error) {
	p.acc.WriteString(s)
	events := p.parseEvents()
	if done {
		// 把累加器里剩下的东西全部当成正文吐出去
	}
	// 把 events 翻译成 content 字符串和 []api.ToolCall
}
```

流程是：**先追加，再解析，最后翻译。** `parseEvents` 循环调用内部的 `eat`，一次 `eat` 只做一步状态转移，做完如果还能继续就再来一轮。这个“单步 + 循环”的结构，是为了让每一帧尽可能多地把**已经确定**的东西吐出来，同时**绝不吐不确定的东西**。

“不确定的东西”是这一节的关键词。看 `eat` 里的第一段（`LookingForToolStart` 状态）：

- 如果累加器里**完整包含** `<tool_call>`，那就把标签之前的内容作为正文事件吐出，状态切到 `CollectingToolContent`，返回“还能继续”。
- 否则如果累加器的**后缀**和 `<tool_call>` 的**前缀**有重叠，就把重叠之前的部分吐出去，重叠部分留在累加器里，返回“先停一下”。
- 否则就是纯正文，但**末尾的空白字符也要留住**，同样是“先停一下”。

第三条听起来有点怪：为什么正文末尾的空格和换行也要憋着？因为 `<tool_call>` 前面可能有一个换行，如果你把换行提前吐出去，等下发现其实是标签，那正文就多了一个不该有的换行。为了一个可能永远不会发生的坏情况，宁可晚一点点。

---

## 8.4 半截标签：`overlap` 的艺术

上一节提到的“后缀和前缀的重叠”，落在代码上就是 `overlap` 这个函数：

```go
func overlap(s, delim string) int {
	max := min(len(delim), len(s))
	for i := max; i > 0; i-- {
		if strings.HasSuffix(s, delim[:i]) {
			return i
		}
	}
	return 0
}
```

它回答的问题是：**`s` 的末尾有多少个字符，可能是 `delim` 的开头？**

拿 `<tool_call>` 举例。假设累加器当前是 `"答案是 42。<tool"`，那么：

- `overlap` 会依次试 `delim` 的长度 11 到 1；
- 试到长度 5 时，`"<tool"` 是 `"<tool_call>"` 的前 5 个字符，而它正好是累加器的后缀，于是返回 5。

于是 `eat` 知道：最后 5 个字符要留着，前面的 `"答案是 42。"` 可以安全吐出。

这个函数是流式解析的心脏。没有它，你要么等一个完整标签（正文延迟），要么一见到 `<` 就切状态（误判）。有了它，解析器可以在“我已经确定这部分不是标签开头”的那一刻就把字吐出去，延迟只发生在真正有歧义的几个字符上。

`trailingWhitespaceLen` 是配套的第二个工具：它数出字符串末尾有多少个空白字符（按 rune 数，不是按字节），用来决定“末尾空白要不要一起憋住”。两个函数加起来不到 20 行，却撑起了整个流式体验。

---

## 8.5 从 `<function=...>` 到 `api.ToolCall`

标签闭合了，累加器里现在是一段原始的工具调用文本：

```
<function=get_weather>
<parameter=city>
Beijing
</parameter>
</function>
```

这不是合法 XML——`<function=name>` 不是 XML 的语法。`parseToolCall`（`model/parsers/qwen3coder.go:220`，行号待核）分两步把它变成 `api.ToolCall`。

**第一步，`transformToXML`：语法改写。** 它用一条正则把 `<tag=abc>` 改写成 `<tag name="abc">`，同时对属性值做 XML 转义。然后它还要走一遍文本节点，把参数值里的 `<`、`>`、`&` 转义掉——否则模型在参数里写一句 `a < b`，`xml.Unmarshal` 会直接报错。这一步的实现里有个细节：遇到 `</function>` 时还要看当前是不是在 `parameter` 里面，因为参数值本身可能包含这段字面文本。

**第二步，类型强制。** `xml.Unmarshal` 之后，每个参数都还是字符串。但工具 schema 里声明的是类型：`count` 是 `integer`，`enabled` 是 `boolean`，`tags` 是 `array`。`parseTypedToolValue` 按一个固定的优先级尝试：

```
null → boolean → integer → number → array → object → string
```

模型写 `42`，声明是 integer，就得到 `int(42)`；模型写 `"42"`（带引号），声明是 string，就保持 `"42"`；模型写 `[1,2,3]`，声明是 array，就 `json.Unmarshal` 成 `[]any`。这个顺序是“最具体优先”，避免把 `true` 错误地当成字符串。

有一个细节容易被忽略：参数写进 `api.ToolCallFunctionArguments` 时保持了**插入顺序**（`api/types.go` 里用的是 `orderedmap`）。这不是为了好看——工具调用要回放给模型看，参数顺序变了，模型的下一轮输出可能就变了。有序 map 在这里是正确性的一部分，不是洁癖。

---

## 8.6 解析器反向定义模型能力

解析器不只是“读的时候用”。加载模型时，它会参与能力计算。看 `server/images.go` 的 `parserCapabilities`（`server/images.go:480`，行号待核）：

```go
func (m *Model) parserCapabilities(capabilities []model.Capability) []model.Capability {
	builtinParser := parsers.ParserForName(m.Config.Parser)
	if builtinParser == nil {
		return capabilities
	}
	if builtinParser.HasToolSupport() {
		capabilities = appendCapability(capabilities, model.CapabilityTools)
	}
	if builtinParser.HasThinkingSupport() {
		capabilities = appendCapability(capabilities, model.CapabilityThinking)
	}
	return capabilities
}
```

这段代码的意思是：**你在 config 里写了一个解析器名字，就等于声明“这个模型支持这一类输出”。**

这个声明是有后果的。`Model.CheckCapabilities` 会拿这份能力列表去校验请求。用户发来一个带 `tools` 的 [ChatRequest](03_chatrequest.md)，如果能力列表里没有 `tools`，请求会被直接拒绝，而不是跑完一轮再发现模型吐了一个解析不了的标签。

所以解析器的 `HasToolSupport` / `HasThinkingSupport` 不是注释，是协议的一部分。写一个新的解析器时，这两个方法的返回值要和它的 `Add` 实现一致——声称支持工具调用，却从来不产出 `calls`，就会让用户拿到一个“支持但永远为空”的字段。

反过来也有个边界：如果 `Config.Parser` 是一个未知字符串，`ParserForName` 返回 `nil`，能力不加，带 `tools` 的请求会被拒。这听起来很严，但它比“默默忽略工具调用、把标签当正文显示给用户”要好得多。

---

## 8.7 一次完整的往返

把链路串起来。下图是解析器在整条请求里的位置：

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    participant R as Renderer
    participant P as Parser
    participant L as Runner

    C->>S: 发送 chat 请求
    S->>R: 请求把消息渲染成提示词
    R-->>S: 返回提示词字符串
    S->>P: 初始化并传入工具清单
    P-->>S: 返回调整后的工具与需要保留的 token
    S->>L: 提交生成任务
    loop 每个流式片段
        L-->>S: 返回一段新文本
        S->>P: 追加片段
        P-->>S: 返回可显示内容与思考内容
        S-->>C: 逐块返回响应
    end
    S->>P: 告知生成结束
    P-->>S: 返回剩余内容与工具调用
    S-->>C: 返回带工具调用的完整响应
```

几个值得注意的时序点：

**初始化发生在提交生成任务之前。** 因为 `PreservedTokens` 和 `ThinkingClose` 要随 `CompletionRequest` 一起传给 runner。如果解析器声明了 `<tool_call>` 必须保留，而 runner 把这几个 token 吃掉了，解析器就永远等不到闭合标签。

**每一帧都调用 `Add`，不是攒一批。** 这是流式体验的来源，也是 `overlap` 存在的原因。

**`done` 是单独的调用。** 不是 `Add` 的最后一次调用带 `done=true`，而是生成结束后再调一次 `Add("", true)`。这个设计让“生成结束”和“最后一帧文本”解耦，不会出现“最后一帧既是内容又是结束信号”的歧义。

**工具调用在流式响应里是逐条出现的，不是最后一次性给。** 客户端每收到一条完整的 `calls`，就可以立刻执行它。这正是 [Client](02_client.md) 里 `ChatResponseFunc` 每帧回调的用法。

---

## 设计取舍

**一、每个模型家族一个解析器，而不是一套通用标签配置。**

选择：把 `<tool_call>`、`<function=...>` 这些标签写死在 Go 代码里，每个模型一个类型。

替代方案：把标签做成模板配置，运行时读配置拼一个通用状态机。

代价：新增模型要改代码、发版；注册表会越来越长（现在已经十几个）。

收益：标签边界精确，参数格式和 schema 的对应关系可以写死。比如 Qwen 的参数值是多行纯文本，Gemma 的参数是 JSON 字符串，这两种格式如果硬塞进一个配置化解析器，配置会膨胀成一门小语言。

结论：解析器是**模型训练格式的一部分**，不是用户可调的选项。把它写进代码，换来的是“同一个模型永远解析得一样”。

**二、逐帧解析，而不是攒完再解析。**

选择：每一帧都调 `Add`。

代价：每个解析器都要自己处理“半截标签”，`overlap` 和 `trailingWhitespaceLen` 会在多个解析器里重复出现，也容易漏掉某个前缀。

收益：用户看到的是逐字输出。如果攒完再解析，流式就退化成“等 5 秒然后一次性显示”，那 [ChatRequest](03_chatrequest.md) 里的 `stream` 字段就白设了。

**三、宁可晚一点，也绝不吐半个标签。**

选择：有歧义的后缀一律憋住，等下一帧。

代价：延迟增加几到几十毫秒；极端情况下（模型永远不闭合标签），累加器会一直涨到 `done`。

兜底在 `done` 分支：把累加器里剩下的全部当正文吐出去。用户在那种情况下会看到原始标签，但至少内容没丢——**“看得见脏东西”比“内容凭空消失”要好**。

**四、累加器的代价。**

`p.acc` 是一个 `strings.Builder`，工具调用的全部内容在闭合标签到达之前都缓存在里面。一个 10 KB 的 JSON 参数会被整体缓冲；`eat` 每帧都要重扫一遍 `p.acc.String()`，理论上是 O(帧数 × 累加器长度)。低负载下这完全不是问题，但如果你要部署到高并发环境，且模型频繁输出超大工具调用，这里是第一个该加限流的地方（比如超过某个阈值就强制 flush 或报错）。当前代码里没有这个上限——这是一个已知的、可以接受的取舍。

**五、解析器和 renderer 拆成两个接口。**

选择：两个独立接口，两份独立的模型名配置。

代价：配置里要同时写 `Renderer` 和 `Parser`，漏写一个就有一半链路走不通。`server/images.go` 里 `selectedTemplateSource` 专门为此写了一组分支（`renderer_parser` / `renderer` / `parser` / `harmony` / `go_template` / `gguf_chat_template`），就是为了在日志里说清楚“这一轮到底选了哪条路”。

收益：两边流向相反，失败模式也相反。renderer 出错，提示词不合法，模型输出会跑偏；parser 出错，内容会丢或事件会丢。分开之后可以单独替换、单独测试。

---

## 面试视角

**Q1：流式解析里，为什么不能等一个完整的工具调用标签到达再处理？**

先讲流式的基本约束：正文和工具调用在同一条流里，正文必须逐字可见，等待会毁掉整个体验。再讲机制：解析器要在“已经确定不是标签头”的那一刻就把前缀吐出去，把有歧义的后缀留在累加器里，这就是 `overlap` 和 `trailingWhitespaceLen` 的作用。最后讲边界：`done` 分支必须无条件清空累加器，否则标签永远不闭合时内容会消失。

常见错误：认为“标签不会被切分到多帧”，或者认为“逐帧跑一次 `regexp.FindAllString` 就够了”——后者既处理不了半截标签，也拿不到 `done` 时的兜底。

**Q2：工具参数为什么要做类型强制？**

先讲输入输出：模型输出的是文本，schema 声明的是类型。再讲机制：`parseTypedToolValue` 按 boolean → integer → number → array → object → string 的优先级尝试，最具体优先，避免把 `true` 当成字符串。最后讲边界：联合类型（`PropertyType` 有多个元素）走同一套优先级；声明为 boolean 但模型输出 `yes` 时会落到字符串兜底，而不是报错；`null` 在任何类型之前先判。

常见错误：认为“全部当字符串最安全”——那样客户端拿到的 `count` 是 `"42"` 不是 `42`，很多 SDK 会直接类型错误。

**Q3：解析器为什么是每次请求新建实例，而不是全局单例？**

先讲状态：解析器的 `state`、`acc`、`callIndex` 都挂在实例上，跨轮次复用会让上一轮的半截标签污染下一轮。再讲机制：`ParserForName` 返回的是新构造的对象，`Init` 在每个请求开始时重置这些字段。最后讲边界：`server/images.go` 里为了读能力，会临时 `ParserForName` 一次然后丢弃——只要不在两个请求之间共享，一次性的实例完全没问题。

常见错误：把解析器注册成全局单例“省内存”，然后在并发请求下看到内容串台。

**Q4：解析器怎么影响模型的能力声明？**

先讲位置：`server/images.go` 的 `parserCapabilities` 在加载模型时执行。再讲机制：`HasToolSupport` 为真就追加 `tools` 能力，`HasThinkingSupport` 为真就追加 `thinking`，这份列表会被 `CheckCapabilities` 用来校验请求。最后讲边界：`ParserForName` 返回 `nil`（名字未知）时能力不追加，带 `tools` 的请求会被拒——这是有意为之，比“静默忽略工具调用”安全。

常见错误：以为能力只由 GGUF 元数据或模板决定，忽略了 config 里那个 `Parser` 字符串的副作用。

**Q5：`PreservedTokens` 是干什么的？**

先讲问题：底层 runner 在 detokenize 之后可能把特殊 token 丢掉或转义，但解析器靠这些字面字符串识别边界。再讲机制：解析器声明这些字符串必须原样出现在输出流里，服务器把它们随 `CompletionRequest` 传给 runner。最后讲边界：非 llama-server 的 runner 会忽略这个字段；它也不是“允许模型生成”的白名单，只是“别在传输过程中改掉”。

常见错误：把它当成 stop token 列表或者允许生成的 token 集合。

---

## 尾声：八章之后

从 [envconfig](01_envconfig.md) 决定服务器监听哪个端口，到 [Client](02_client.md) 把请求送出去，到 [ChatRequest](03_chatrequest.md) 定义请求的形状，到 [gguf.Model](04_gguf_model.md) 和 [manifest](05_manifest.md) 把磁盘上的文件读成模型，到 [Model](06_model.md) 把零件装配成一份档案，到 [Renderer](07_renderer.md) 把对话翻译成提示词，再到这一章的 `Parser` 把模型的输出拆回结构化结果——你已经走完了一条完整的往返。

八章之后，如果你记住一件事，希望是这个：**每一层都在解决“表示”问题**。环境变量是一种表示，JSON 请求体是一种表示，GGUF 元数据是一种表示，模板字符串是一种表示，工具调用标签也是一种表示。整个系统做的，就是在这些表示之间来回翻译，并且保证每一次翻译都可逆、可失败、可解释。

解析器是这条链路上最后一环，也是最容易被低估的一环——它不做推理，不碰 GPU，不读一个字节的权重，但它决定了用户看到的到底是“正在查询北京天气”，还是一屏尖括号。