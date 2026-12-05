# Chapter 6: Model

> 本次重写仅用给定源码片段校验 `path:line` 引用；未在片段中的代码级细节保留原文并标注「待核」。

你给服务器发了一条请求，body 里只有 `model: "qwen3-vl:8b"`，还附了一张图。服务器要在一瞬间回答：这个模型会看图吗？图要交给哪个 projector？它支持工具调用吗？prompt 该套哪套模板？权重在磁盘哪几个分片？要不要用 draft 模型？该用哪个 runner？

名字只是门牌号。门后那台机器已经被拆成很多零件：manifest 里的层、GGUF 里的元数据、Modelfile 里的模板和参数、单独的 projector 文件。`Model` 就是把这些零件装配成的一份“机器人档案”：它不背权重，但它知道这个机器人会聊天、会看图还是只会做 embedding，该用哪个模板、哪个解析器、哪个 runner。

---

## 6.1 从装箱单到整机档案

[manifest](05_manifest.md) 已经把模型名变成一组摘要：哪几个 blob 是权重，哪个是 config，哪个是 template。可服务器不能拿着摘要直接跑推理。它还要回答：这些 blob 里哪个是主模型、哪些是分片、哪个是 projector、config 里写了什么、GGUF 元数据说它是什么架构。

`server/model.go:27` 的 `parseFromModel` 就是这条装配线的起点：它先解析 named manifest（`server/model.go:29`），再打开并解码 config blob（`server/model.go:47`、`server/model.go:51`），然后按媒体类型处理 `application/vnd.ollama.image.model`、projector、adapter、draft 这些层（`server/model.go:70`、`server/model.go:71`、`server/model.go:72`、`server/model.go:73`、`server/model.go:74`）。对需要读元数据的层，它调用 `gguf.ReadFileMetadata`（`server/model.go:80`），最后把 split GGUF 层归组（`server/model.go:95`）。注意，这里读的是目录和索引，不是权重正文——这正是 [gguf.Model](04_gguf_model.md) 讲过的区分。

```mermaid
sequenceDiagram
    participant CLI
    participant S as Server
    participant M as Manifest
    participant G as GGUF
    participant P as Profile

    CLI->>S: Request chat for model name
    S->>M: Parse named manifest
    M-->>S: Return layer digests
    S->>G: Read metadata from model blob
    G-->>S: Return architecture and tensors
    S->>G: Read metadata from projector blob
    G-->>S: Return vision or audio flags
    S->>P: Build runtime profile
    P-->>S: Return capabilities and template choice
    S-->>CLI: Stream response
```

图里的 `Profile` 就是本章的 `Model`。它不替代 [manifest](05_manifest.md)，也不替代 [gguf.Model](04_gguf_model.md)；它是把两者拼起来之后，服务器真正拿在手里用的那份“整机档案”。

---

## 6.2 档案袋里有什么

先看结构体节选（`server/images.go:66`）：

```go
// server/images.go:66（节选）
type Model struct {
	Name               string `json:"name"`
	Config             model.ConfigV2
	ShortName          string
	ModelPath          string
	ModelShardPaths    []string
	DraftPath          string
	DraftShardPaths    []string
	ParentModel        string
	HasChatTemplate    bool
	HasGoTemplate      bool
	PreferChatTemplate bool // set when GGUF chat_template should take precedence over Go TEMPLATE
	AdapterPaths       []string
	ProjectorPaths     []string
	System             string
	License            []string
	Digest             string
	ManifestDigest     string
	Runner             string
	Options            map[string]any
	GenerationDefaults model.GenerationDefaults
	Messages           []api.Message

	Template       *template.Template
	templateDigest string

	// Metadata of the model blob and of each projector, read from their
	// metadata files when the model is loaded.
	metadata          ggufMetadata
	projectorMetadata []ggufMetadata
	// runnerSelection is empty when the platform's default preference selected
	// the manifest, or the explicitly requested runner otherwise.
	runnerSelection string
}
```

实际字段可以按用途分成几组：

- **路径**：`ModelPath`、`ModelShardPaths`、`DraftPath`、`DraftShardPaths`、`AdapterPaths`、`ProjectorPaths`。它们告诉 runner 去磁盘哪里拿权重、投影器和可选的 draft 模型（`server/images.go:70`、`server/images.go:71`、`server/images.go:72`、`server/images.go:73`、`server/images.go:78`、`server/images.go:79`）。
- **身份**：`Name`、`Digest`、`ManifestDigest`、`ParentModel`。名字是给人看的，摘要才是内容身份（`server/images.go:67`、`server/images.go:82`、`server/images.go:83`、`server/images.go:74`）。
- **配置**：`Config`，类型是 `model.ConfigV2`（`server/images.go:68`）。里面有 `Renderer`、`Parser`、`Capabilities`、`ModelFormat`、`ModelFamily`、`ContextLen`、`EmbedLen` 等；这些字段在模板选择、能力聚合和 `/api/tags` 描述里被读取（例如 `server/images.go:385`、`server/images.go:204`、`server/images.go:102`、`server/images.go:503`、`server/model_list.go:198`）。
- **模板线索**：`Template`、`HasChatTemplate`、`HasGoTemplate`、`PreferChatTemplate`。它们决定 prompt 最终由谁渲染（`server/images.go:89`、`server/images.go:75`、`server/images.go:76`、`server/images.go:77`）。
- **元数据缓存**：`metadata`、`projectorMetadata`。这两个字段不导出，说明它们是内部缓存，不是 API 契约（`server/images.go:94`、`server/images.go:95`）。
- **选项与默认值**：`Options`、`GenerationDefaults`、`Messages`、`System`、`License`。它们给 `/api/show`、调度和默认生成参数用（`server/images.go:85`、`server/images.go:86`、`server/images.go:87`、`server/images.go:80`、`server/images.go:81`）。
- **执行**：`Runner`、`runnerSelection`。它们记录该用 manifest list 里的哪个 runner 变体，以及这个选择是不是用户显式指定的（`server/images.go:84`、`server/images.go:98`）。

所以 `Model` 不是“模型文件”，而是一份装配说明：**权重在哪、配置是什么、会不会看图、该用哪套模板、该交给谁跑**。

---

## 6.3 路径就是身份

> 待核：原文引用的 `server/sched.go:schedulerModelKey` 与 `server/sched.go:getRunner` 不在本次源码片段中，因此本节代码级细节标注「待核」；路径作为身份、别名共享 runner 的类比和结论保留。

一个很有意思的细节是：scheduler 给已加载模型建索引时，并不主要看模型名。原文展示了 `server/sched.go:schedulerModelKey`（行号与代码内容待核）的节选：

```go
// 待核：以下代码块来自原文，未包含在本次源码片段中。
if m.ModelPath != "" {
    if len(m.ModelShardPaths) > 0 {
        return strings.Join(m.modelPaths(), "\x00")
    }
    return m.ModelPath
}
```

为什么用路径，而不是 `llama3:latest` 这样的名字？因为名字是别名。两个不同名字可能指向同一份权重；同一个模型的不同 tag 也可能共享同一个 manifest。如果 scheduler 按名字建索引，同一份权重会被重复加载，VRAM 很快被吃光。

分片模型会把主文件和所有 shard 路径用 `\x00` 拼起来。文件路径里不可能出现 NUL，所以这个分隔符不会歧义。对于没有 `ModelPath` 的模型，比如 MLX safetensors，代码会退回 `ManifestDigest`、`Digest`、`Name` 等身份（`server/sched.go:schedulerModelKey` 的具体行为待核）。这里能由片段核实的是：`Model` 确实保存了 `ModelPath`、`ModelShardPaths`、`DraftPath`、`DraftShardPaths`、`ManifestDigest`、`Digest`、`Name` 这些候选身份字段（`server/images.go:67`、`server/images.go:70`、`server/images.go:71`、`server/images.go:72`、`server/images.go:73`、`server/images.go:82`、`server/images.go:83`）。

但路径 key 只是“候选 runner”。真正能不能复用，还要看 `runner.needsReload` 是否认为 options、projector 等条件一致（`server/sched.go:getRunner`，待核）。这就像图书馆按 ISBN 找书，但同一本书的不同借阅规则仍要再核对一遍。

---

## 6.4 能力不是拍脑袋：七层聚合

用户问“它能看图吗”，服务器不能靠模型名猜。`Model.Capabilities()` 会调用 `capabilitiesForTemplate`（`server/images.go:161`、`server/images.go:188`），把多个来源拼起来。七层调用在 `server/images.go:192`、`server/images.go:193`、`server/images.go:194`、`server/images.go:195`、`server/images.go:196`、`server/images.go:197`、`server/images.go:198` 依次展开：

```go
capabilities = m.configCapabilities(capabilities)
capabilities, modelArch = m.ggufCapabilities(capabilities, source)
capabilities = m.projectorCapabilities(capabilities)
capabilities = m.templateCapabilities(capabilities, source)
capabilities = m.parserCapabilities(capabilities)
capabilities = m.modelFamilyCapabilities(capabilities)
capabilities = m.filterUnsupportedCapabilities(capabilities, modelArch)
```

这七步像七张证词：

1. **config 层**：`Config.Capabilities` 是显式声明，优先级最高。创建模型时写入的能力会从这里进来（`server/images.go:203`、`server/images.go:204`）。
2. **GGUF 层**：读 `tokenizer.chat_template`、`decision.type`、`pooling_type`、`vision.block_count`、`audio.block_count`。若 `decision.type` 非空则加入 Decision；否则若有 `pooling_type` 则加入 Embedding；否则默认 Completion；有 vision/audio block 就加对应能力（`server/images.go:210`、`server/images.go:226`、`server/images.go:232`、`server/images.go:235`）。
3. **projector 层**：单独的投影器文件可能带来 vision 或 audio，下一节细讲（`server/images.go:443`）。
4. **Go template 层**：Modelfile 里的 `TEMPLATE` 如果声明了 `tools`、`suffix`、thinking 标签，就补上 tools、insert、thinking 能力（`server/images.go:287`、`server/images.go:299`、`server/images.go:302`、`server/images.go:306`）。
5. **parser 层**：内置 parser 如果支持工具或 thinking，也补上对应能力（`server/images.go:486`、`server/images.go:492`、`server/images.go:495`）。
6. **模型家族层**：例如 `gptoss` / `gpt-oss` 会补 thinking（`server/images.go:502`、`server/images.go:503`、`server/images.go:505`）。
7. **过滤层**：decision 模型会删掉 completion、insert、tools、thinking；某些模型会抑制 audio（`server/images.go:511`、`server/images.go:512`、`server/images.go:518`）。

`appendCapability` 会去重，所以同一个能力从 config、GGUF、parser 三处都出现，最终也只保留一份（`server/images.go:145`）。最后如果能力为空，`Capabilities()` 会打一条 warning（`server/images.go:161`、`server/images.go:164`）。

GGUF 里的判断很直接：

```go
if m.metadata.Valid("vision.block_count") {
    capabilities = appendCapability(capabilities, model.CapabilityVision)
}
if m.metadata.Valid("audio.block_count") {
    capabilities = appendCapability(capabilities, model.CapabilityAudio)
}
```

这也是为什么 embedding 模型不会因为名字里有 “chat” 就被误判：它看的是 `pooling_type`，不是名字（`server/images.go:226`）。

另外，`Capabilities()` 是给调度和推理用的内部视图；`publicCapabilities()` 更保守（`server/images.go:173`）。decision 模型对外只公开 decision 和显式声明的 vision/audio，不把基座模型继承来的多模态能力泄露给 API 调用者；`/api/tags` 的描述也使用 `publicCapabilities()`（`server/model_list.go:210`）。

---

## 6.5 投影器：给语言模型装上眼睛和耳朵

语言模型本身只处理 token。要让模型“看图”，需要一个单独的投影器把图像编码成语言模型能吃的向量；要“听音频”，也需要音频投影器。`ProjectorPaths` 就是这些外挂感官的文件路径，`projectorMetadata` 是它们的元数据缓存（`server/images.go:79`、`server/images.go:95`）。

`projectorCapabilities` 的逻辑很像给机器人装传感器（`server/images.go:443`）：

```go
if len(m.ProjectorPaths) == 0 {
    return capabilities
}
...
if !audioOnly {
    capabilities = appendCapability(capabilities, model.CapabilityVision)
}
```

关键在 `audioOnly`：如果所有 projector 都只带 audio、不带 vision，那就不能因为“有 projector”就误判模型会看图（`server/images.go:450`）。反过来，如果 projector 元数据读不到，`len(projectorMetadata) != len(ProjectorPaths)`，`audioOnly` 会为 false，代码会保守地保留 vision，避免把能看图的模型误判成不能看图（`server/images.go:450`、`server/images.go:454`）。

有些 projector 还会抑制 audio 能力，例如 `gemma3nv`（`server/images.go:588`、`server/images.go:590`）。这就像机器人装了麦克风，但驱动还没准备好，档案里先不写“会听”。

---

## 6.6 模板、渲染器、解析器：谁来塑造 prompt

`Model` 只决定“该用谁”，不亲自渲染。`selectedTemplateSource` 按优先级返回一个字符串（`server/images.go:383`）：

1. `Config.Renderer` 和 `Config.Parser` 都有：`renderer_parser`（`server/images.go:385`）
2. 只有 `Config.Renderer`：`renderer`（`server/images.go:387`）
3. 只有 `Config.Parser`：`parser`（`server/images.go:389`）
4. Harmony 格式：`harmony`（`server/images.go:391`）
5. Go template：`go_template`（`server/images.go:393`）
6. GGUF 自带 chat template：`gguf_chat_template`（`server/images.go:395`）
7. 都没有：`none`（`server/images.go:397`）

为什么 Renderer/Parser 排在模板前面？因为新模型可能不再用一段 Jinja 模板，而是用代码精确控制消息、工具调用和 thinking 标签。模板是“字符串拼接”，Renderer 是“按消息结构生成 prompt”，Parser 是“把模型输出拆回结构化 tool call 和 thinking”。这些细节分别留给 [Renderer](07_renderer.md) 和 [Parser](08_parser.md)。

当 Go TEMPLATE 和 GGUF chat_template 都能用时，服务器还会比较两者推导出的能力，特别是工具调用能不能回环、有没有 tool call ID。`shouldPreferChatTemplate` 会据此决定 `PreferChatTemplate`（`server/images.go:346`）；其中 `chatTemplateHasToolCallIDs` 专门识别 Mistral 风格的 `[CALL_ID]` 模板（`server/images.go:283`、`server/images.go:357`）。这就像两套翻译器都能用，但其中一套能保留对话里的引用编号，当然优先选它。

---

## 6.7 选项与运行器：默认值和执行者

`Options` 是模型自带的默认参数，通常来自 Modelfile 的 `PARAMETER`（`server/images.go:85`）。`GenerationDefaults` 是从 GGUF 元数据里读出的生成默认值（`server/images.go:86`）；`generationDefaultsFromMetadata` 负责从 `ggufMetadata` 中解析它们（`server/images.go:118`）。请求到来时，[ChatRequest](03_chatrequest.md) 里的 `Options` 会覆盖这些默认值。

`Runner` 则是执行者，不是模板。它来自 manifest list 的 runner 变体选择；`runnerSelection` 记录这个选择是不是用户显式指定的（`server/images.go:84`、`server/images.go:98`）。`api.GenerateRequest.Runner` 和 `api.ChatRequest.Runner` 都允许客户端请求某个 runner 变体（`api/types.go:GenerateRequest`，待核：该文件未包含在本次片段中）。

`Model.IsMLX()` 用 `Config.ModelFormat == "safetensors"` 判断是不是 MLX 模型；`isGGUF()` 则接受空字符串或 `"gguf"`（`server/images.go:101`、`server/images.go:105`、`server/images.go:106`）。这决定了后面是走 llama.cpp 还是 MLX runner。

在真正加载之前，服务器还会用 `CheckCapabilities` 检查请求需要的能力是否都在档案里；缺了 tools、vision、thinking 等能力，会返回具体错误，而不是等 runner 启动后才失败（`server/images.go:599`、`server/images.go:600`、`server/images.go:624`）。

---

## 设计取舍

**1. 在 Model 构建时聚合能力，而不是每次请求重新探测。**  
好处是 `/api/show`、调度和请求校验都能快速回答“会不会看图”，不用加载权重。代价是能力推导依赖元数据和字符串启发式，例如 chat template 里出现 `tools` 就认为支持工具调用（`server/images.go:257`、`server/images.go:258`）。如果启发式错了，可能要等实际推理才暴露。代码用 warning 和 `CheckCapabilities` 做兜底（`server/images.go:164`、`server/images.go:599`），但无法完全消除误判。

**2. 用路径而不是名字做 scheduler key。**  
待核：`server/sched.go` 未包含在本次片段中。按原文，这样两个别名可以共享同一个 runner，节省 VRAM。代价是 key 只代表“候选相同”，真正复用还要 `needsReload` 检查 options、projector 等。如果同一路径的不同变体交替请求，可能出现 runner 反复 reload，正确但不够快。

**3. Model 是只读快照，请求选项是另一层。**  
`Model` 里的 `Options` 是默认值（`server/images.go:85`），`ChatRequest.Options` 是每次请求的覆盖。这样同一个 `Model` 可以被多个请求共享；代价是调度器必须把两层选项合并后再判断 runner 是否可复用。请求侧覆盖的具体合并路径待核。

**4. 对外能力比内部能力更保守。**  
`publicCapabilities()` 会隐藏 decision 模型从基座继承来的多模态能力（`server/images.go:173`、`server/images.go:175`）。好处是 API 契约更干净，避免调用者以为某个 decision 模型能直接看图；代价是公开能力和实际服务能力不完全一致，调试时需要知道内部还有一份 `Capabilities()`。

---

## 面试视角

**Q1：`Model` 和 `gguf.Model`、`manifest` 有什么区别？**  
答题骨架：manifest 把模型名变成一组 blob 摘要；`gguf.Model` 是单个 GGUF 文件的元数据和张量目录；`Model` 是服务器运行时的整机档案，把路径、config、模板、projector、能力和 runner 拼在一起。它不保存权重，只保存“怎么加载、怎么使用”的信息。边界是：`Model` 的身份最终仍由 digest 和 manifest 决定，名字只是入口。常见错误是把 `Model` 说成“加载后的权重”。相关字段可见 `server/images.go:66`、`server/images.go:68`、`server/images.go:70`、`server/images.go:84`。

**Q2：能力是怎么算出来的？**  
答题骨架：`capabilitiesForTemplate` 按 config、GGUF、projector、Go template、parser、模型家族、过滤层依次聚合（`server/images.go:188`、`server/images.go:192`、`server/images.go:193`、`server/images.go:194`、`server/images.go:195`、`server/images.go:196`、`server/images.go:197`、`server/images.go:198`），`appendCapability` 去重（`server/images.go:145`）。GGUF 里 `pooling_type` 决定 embedding（`server/images.go:226`），`vision.block_count` / `audio.block_count` 决定多模态（`server/images.go:232`、`server/images.go:235`）；parser 和模板还能补 tools/thinking（`server/images.go:492`、`server/images.go:299`）。边界是启发式可能误判，所以有 `CheckCapabilities` 和 warning（`server/images.go:599`、`server/images.go:164`）。常见错误是只看 `Config.Capabilities`。

**Q3：为什么 scheduler 用路径而不是模型名做 key？**  
答题骨架：待核，`server/sched.go` 不在本次片段中。按原文，名字是别名，同一份权重可能被多个名字引用；用 `ModelPath` 加 shard 路径做 key，可以让这些名字复用同一个 runner，节省 VRAM。分片路径用 NUL 连接，避免歧义；没有路径时退回 manifest digest。边界是 key 只决定候选，`needsReload` 还要检查 options 和 projector。常见错误是认为模型名就是唯一身份。片段能核实的是 `Model` 持有 `ModelPath`、`ModelShardPaths`、`ManifestDigest`、`Digest`、`Name` 等字段（`server/images.go:67`、`server/images.go:70`、`server/images.go:71`、`server/images.go:82`、`server/images.go:83`）。

**Q4：projector 为什么单独存在？**  
答题骨架：语言模型只吃 token，图像/音频需要单独的编码器把媒体变成语言模型可消费的向量或特征；projector 独立存放后，模型可以按需装配“眼睛/耳朵”，也便于单独读取元数据判断 vision/audio 能力（`server/images.go:79`、`server/images.go:95`、`server/images.go:443`）。边界是 projector 不一定意味着 vision：audio-only projector 不应被误判为会看图（`server/images.go:450`）。常见错误是看到 `ProjectorPaths` 非空就直接认为模型具备 vision。