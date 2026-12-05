# 数据与 ML Pipeline — Ollama

> Lens：`ch14-ml-pipelines` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：22 个（server/model_caches.go, server/model_show_cache.go, server/model_show_cache_test.go, mlxrunner/cache/kvcache.go, mlxrunner/cache/rotating_attention_test.go, mlxrunner/model/quant.go, mlxrunner/tokenizer/tokenizer_reference_model_test.go, mlxrunner/model/dflash/cache_test.go…）

## 1. Ask the LLM to map the six stages

## 先给结论：这条流水线不是“推理”，是“模型打包”

对用户来说，这份源码里能完整闭合的端到端流程是 `create.Create`：把本地 safetensors 模型目录，变成 Ollama 能按名字引用的 manifest + blob 包。它对应类似 `ollama create` 的导入动作，不会产出文本答案；最终产品是“可运行的模型包”。

因此下表的 **THE NEURAL NET 是 0 行**：`mlxrunner/model/...`、`cache.KVCache`、attention 等是模型运行时的神经网络零件；它们不在这条导入数据流里。训练好的权重是旁边的 checkpoint：被读取、分类、可能量化/重打包、写进 blob，但“前向计算”不是这里的一个 stage。

形状不一定都是张量，所以部分行用“文件/库存对象”表示。

| # | Stage | In → Out | Net or glue | What the team picked |
|---|---|---|---|---|
| 1 | 输入装载 `ReadInventory` | `modelDir（config.json + *.safetensors 原始字节） → Inventory` | GLUE | 先把整个模型目录点成库存清单，而不是边读边写；这样后面能在写任何 blob 前完成验证和规划。 |
| 2 | 架构预处理 `prepare*Inventory` / `inferSafetensorsConfig` | `Inventory → Inventory' + model.ConfigV2` | GLUE | 为特殊架构写显式 prepare hook（如 Phonon、LFM3Speech、Clef、Qwen3_5 的 D3/Pplx、Inkling2），而不是硬塞进一个通用解析器。 |
| 3 | 验证与分类 `validate*` / `Classify` | `Inventory' + PipelineOptions → Classification{Kind, Quantize} + TensorImportTransform` | GLUE | 先判断来源是 float、block-FP8 还是 prequantized，再决定量化策略；能保留的源量化不无脑反量化重做。 |
| 4 | 规划与打包 `Plan` / `planPrequantized` | `Inventory' + Classification + policy → []BlobSpec` | GLUE | 把 weight 和它的 scale/bias/global_scale 融合成一个 blob（`prequantPatterns`），companion 不单独当模型层发布。 |
| 5 | 写权重 blob `WriteBlobs` | `[]BlobSpec + modelDir → []LayerInfo` | GLUE | 用内容寻址的 `store.WriteBlob` 写大块二进制；层信息只记 digest/name/size，让大文件可缓存、可去重。 |
| 6 | 导入 config/tokenizer 旁文件 `importConfigBlobs` | `*.json（除 model.safetensors.index.json） → []LayerInfo + configLayer` | GLUE | 所有配置（含 `tokenizer.json`）都作为 `application/vnd.ollama.image.json` blob 保存，而不是内联进 manifest。 |
| 7 | 发布 manifest `writeManifest` | `ManifestInfo{ModelConfig, ConfigLayer, Layers, Class} → manifest` | GLUE | manifest 最后写，作为“发布点”；它用 digest 引用 blob，并带 runner/format/capabilities/requires。 |

可选支线：`opts.DraftDir != ""` 时，`createDraftLayers` 会把 draft 模型按同一套导入逻辑再走一遍，层名/路径加 `draft/` 前缀，最后一起进 manifest。它不是主模型输入必经阶段，所以不占主表行。

## 这条流水线没有的阶段

- **没有 Encoder / Decoder 前向**：不跑 `selfAttention`、MoE、`unembed` 这些运行时模型层。
- **没有文本 tokenizer 的 prompt → token ids**：只把 `tokenizer.json` 当 JSON 字节导入，不调用 tokenizer。
- **没有 label map**：没有分类标签映射。
- **没有 decoding strategy**：没有 greedy / beam search / sampling。`dflash` 的 draft、KV cache、rollback 是推测解码运行时，没接在这条导入流里。

相邻但不同的流程是 `compatmigrate`：它从已有 manifest 加载 GGUF，再写转换后的 manifest；那是另一条数据搬运线。这里选 `create.Create`，因为它是源码里最完整、从原始 safetensors 字节开始、到最终 manifest 结束的入口。

## 2. Open each stage and read the code inside it

从片段看，这是 Ollama 的“模型导入 + MLX 推理”链路，不是单一模型脚本；下面按槽位给卡。未成卡的是完整用户文本预处理和最终采样器（beam search / top-p / temperature），片段里只看到 tokenizer 合同测试和投机解码回滚测试。

**Card 1（input loading）：`create/pipeline.go` 的 `Create` 用 `ReadInventory` → `Classify` → `Plan` → `WriteBlobs` 串起导入，并在写 blob 前拒绝不支持架构。**
用户交给系统的是一个包含 `config.json` 和 `model.safetensors` 的目录（以及可选 draft 目录）；入口先把张量名、dtype、shape 读成 `Inventory`，再按架构分流，最后写成 `Manifest.Layers`。它接受 Qwen3_5、Phonon、LFM3、Clef、Inkling2 等分支，但用 `validateMLXSource` 和 `validateRequires` 在写盘前拒绝不支持的架构和非法 semver；`TestCreatePipelineRejectsUnsupportedArchitectureBeforeWriting` 证明失败时不会写 blob 或发布 manifest。配置导入明确跳过 `model.safetensors.index.json`，只把其余 `.json` 写成 `application/vnd.ollama.image.json` blob。关键常量包括 `phononMinOllamaVersion` 和 `mediaTypeImageJSON`；指针见 `create/pipeline.go:36`（`Create`）、`:42`（`ReadInventory`）、`:81`（`validateRequires`）、`:90`（`validateMLXSource`）。输入形状不是固定图像张量，而是“张量名 + shape + dtype”的清单；输出是 manifest 层列表。

**Card 2（preprocessing / 权重预处理）：`create/prequant.go` 用 `prequantPatterns` 表把 NVFP4/MXFP8 的权重、scale、global scale 融合成 loader 可读的 `<base>.weight` 三元组，默认 group 16/32。**
这里预处理的不是用户文本，而是训练好的 checkpoint 张量；用户上传的压缩权重会被重新解释、打包和命名，之后运行时才能按统一格式加载。压缩张量的 U8 权重每 4 个字节重排成一个 U32 word，所以 `[rows, cols]` 变成 `[rows, cols/4]`；FP8 scale 可重标为 U8，global scale 可做倒数变换。`compressed-tensors-nvfp4` 用 `.weight_packed` + `.weight_scale` + `.weight_global_scale`，`modelopt-mxfp8` 用 `.weight` + `.weight_scale`，`mlx` 用 `.weight` + `.scales`，三种 producer 靠表驱动而不是各写一套逻辑。硬编码常量包括 NVFP4 的 `group_size=16`、MXFP8 的 `group_size=32`、`TransformRepackFP4`/`TransformRelabelU8`；指针见 `create/prequant.go:46`（`prequantPatterns`）、`:127`（`planPrequantized`）、`:260`（`matchPrequant`）。这个阶段把“别人家的量化文件”变成 Ollama loader 能读的 blob 规格，不改变模型数学。

**Card 3（encoder）：`mlxrunner/model/inkling2/attention.go` 的 `attend` 把 q/k/v 投影、相对位置偏置、sink、gate 和滑动窗口合成上下文，测试常量是 24 个 query head / 8 个 KV head、head width 128、距离表 1024。**
用户输入的一串 token hidden state 在这里被压成“每个 token 看哪些历史 token”的上下文向量；`selfAttention.attend` 先做 `project`，再算 `q`、`k`、`v`、相对位置表 `table` 和 sink，最后用 `RelativeAttentionInputs` 或 `relativeSDPA` 输出。输入大致是 `(rows, tokens, width)` 的投影结果和 `(rows, tokens, kvWidth)` 的 K/V，输出回到 `(rows, tokens, heads*headDim)`；`qwen4_exp/linear_attention.go` 的另一条路是 Gated DeltaNet 线性注意力，输入 `[B,L,H]`，输出 `[B,L,valueDim]`。权重依赖的硬常量包括 `headDim`、`heads`、`kvHeads`、`window`、`qkClip`、`relativeClip`、`rmsEpsilon`、`logFloor`、`logAlpha`，以及 `shortTargetRows` 这个短块融合阈值；测试文件把关键值钉在 `gateTestHeads=24`、`gateTestKVHeads=8`、`gateTestWidth=128`、`distances=1024`。指针见 `mlxrunner/model/inkling2/attention.go:42`（`attend`）、`:113`（`gatedShortAttention`）、`mlxrunner/model/qwen4_exp/linear_attention.go` 的 `Forward`，以及 `mlxrunner/model/inkling2/attention_gate_test.go:17` 的常量。注意这里既有全局注意力也有 1024 窗口的局部注意力，改窗口会直接改变模型看到的历史长度。

**Card 4（decoder/head）：`mlxrunner/model/inkling2/weights.go` 把 `unembed.weight` 当输出头，`laya` 的 `Unembed` 把 hidden 变成 4 个决策分数；自回归的“上一轮输出”则靠 `mlxrunner/cache/kvcache.go` 的 `step=256` KV 缓存续上。**
用户看到的下一个 token 或分类分数来自这一层：模型先把 hidden state 映射到词表 logits（或决策头分数），再把新 token 写回上下文；`inkling2/weights.go` 读 `textPrefix+"unembed.weight"`，形状是 `(VocabSize, HiddenSize)`，并可按 `UnpaddedVocab` 切掉 padding 词表。`laya/attention_test.go` 的 `m.Unembed(hidden).Reshape(-1)` 展示决策头：输入 `(B,T,H)` 的 hidden，输出每行 4 个分数；`draft_quant_test.go` 里还把 `LogitCap` 设为 30，说明输出分数会被截断。自回归解码时，上一轮 K/V 存在 `KVCache`，`NewKVCache` 的 `step: 256` 决定按 256 个位置扩容，读出的历史形状是 `[B,H,offset,D]`；`PrepareSnapshots/TakeSnapshots/Restore` 让投机解码能回滚。指针见 `mlxrunner/model/inkling2/weights.go:13`（`LoadWeights`）、`:17`（`unembed.weight`）、`:25`（`UnpaddedVocab` 切片）、`mlxrunner/cache/kvcache.go:37`（`step: 256`）、`:48`（`appendKV`）。完整采样器不在片段里，所以这里只到“输出头 + KV 缓存”为止。

**Card 5（tokenizer / label map）：`mlxrunner/tokenizer/tokenizer_reference_model_test.go` 从 manifest 的 `tokenizer.json` 层按 sha256 校验并缓存词表，下载超时 2 分钟、manifest 上限 16 MiB。**
这一层是“字节 ↔ token id”的字典合同；用户文本先按 `tokenizer.json` 切成 token id 序列，模型输出 id 后再反查成文本。片段没有展示 encode/decode 实现，只展示了这些 tokenizer 资产如何定位：测试从 `m.ConfigLayer("tokenizer.json")` 找到层，按 `layer.Size` 和 `sha256` 校验，再缓存到 `.cache/tokenizers`，避免每次重新下载。输入是 UTF-8 字节串，输出是 int32 token id 序列；词表大小由 JSON 和模型 config 决定，不是固定张量形状。硬编码常量包括环境开关 `FETCH_TOKENIZERS`/`VERIFY_TOKENIZERS`、`2*time.Minute` 超时、`16 << 20` 的 manifest 上限，以及层名 `"tokenizer.json"`；指针见 `tokenizer_reference_model_test.go:25`（`loadTokenizerReference`）、`:61`（`ConfigLayer`）、`:117`（`maxManifestSize`）。所以这张卡标记为“有词汇表合同和缓存校验，生产 tokenizer 实现未在片段中展开”。

**Card 6（checkpoints）：`mlxrunner/model/quant.go` 与 `inkling2/weights.go` 把 manifest/blob 里的 GGUF/safetensors 变成有形状校验的 `*mlx.Array`，header 最大 100 MiB，Qwen4 RMSNorm 读入后要 +1。**
用户下载的模型不是一堆散文件，而是 manifest 指向的 blob；这一层从 `manifest.BlobsPath(layer.Digest)` 打开 GGUF 或 safetensors，读 `config.json`、projector、tokenizer 等层，再把张量名映射成运行时权重。`readBlobTensorQuantInfo` 先读小端 header，拒绝超过 `100*1024*1024` 的 header，并解析 `quant_type`/`group_size`；`inkling2` 的 `weightReader.tensor` 会逐个校验名字和 shape，例如 `model.llm.embed.weight` 必须是 `(VocabSize, HiddenSize)`。`qwen4_exp/weights.go` 的 `loadNorm` 把零中心 RMSNorm 权重 `AddScalar(weight, 1)`，这是训练时约定，忘了 +1 会静默改变激活尺度。硬常量/前缀包括 `textPrefix = "model.llm."`、NVFP4 `group_size=16`、MXFP8 `group_size=32`、`UnpaddedVocab` 切片和 `fp32Output` 分支；指针见 `compatmigrate/source_model.go:15`（`loadSourceModelFromManifest`）、`mlxrunner/model/quant.go:23`（`readBlobTensorQuantInfo`）、`:34`（100 MiB 限制）、`mlxrunner/model/inkling2/weights.go:13`、`mlxrunner/model/qwen4_exp/weights.go:28`（`loadNorm`）。这也是模型迁移/兼容层所在：`compatmigrate` 会把源 manifest 的 GGUF 重写成新的 config 和 manifest。

**Card 7（decoding strategy / 可靠性层）：`mlxrunner/model/dflash/cache_test.go` 的投机解码一次写 2/5/8 行草稿、窗口 8，拒绝时用 `Restore(snapshot, offset)` 回滚，保证废提案不污染上下文。**
用户看到的是“模型一次猜多个 token，再逐段验证”；系统先把 proposal 行写进 KV cache，用 `PrepareSnapshots` 记下 accepted offset，验证失败就 `Restore` 回滚，成功才保留。测试 `TestRepeatedBlockRollback` 用 `width=2/5/8`、`window=8`、`initial=1/7/8/9/17` 覆盖每个接受位置，并用标量可见性 oracle 检查输出和 cache 偏移；`TestNoncausalWindowAndRollback` 还检查 proposal 行不能被错误因果 mask。输入形状是 `proposals [1,width,2]` 和 context `[1,1,n,2]`，输出是 attention 值并伴随 cache offset；`kvcache.go` 的 `PrepareSnapshots/TakeSnapshots/Restore` 是回滚边界。硬常量包括窗口 `8`、块宽 `2/5/8`、KV 扩容 `step: 256`，以及测试里的 `math.Max(1e-3, ...)` 容差；指针见 `dflash/cache_test.go:18`（`TestNoncausalWindowAndRollback`）、`:63`（`TestRepeatedBlockRollback`）、`mlxrunner/cache/kvcache.go:37`、`:190`（`Restore`）。这不是 beam search，也不是最终 top-k/top-p 采样器；片段没有温度、阈值或 fallback 的实现，所以只把“投机解码回滚”算作可靠性层。

## 3. Trace one clip through the code

代表输入：一个 **safetensors 模型导入任务**。具体取测试里的 `model.safetensors`，其中含 `model.embed_tokens.weight`（BF16，`[8,8]`）和 `model.norm.weight`（BF16，`[8]`）。这个代码切片里也有推理缓存、KV cache 和模型 show 缓存，但模型导入是这里能完整从原始字节追到最终 manifest 的端到端路径；它不是音频/图像，而是 Ollama 常见的模型文件输入。

| # | Step | 阶段（anatomy） | What runs | Where |
|---|---|---|---|---|
| 1 | 读模型目录 | input | `ReadInventory(modelDir)` 把 `model.safetensors` 和 `config.json` 的原始字节读成库存：`Inventory.RawConfig []byte`，以及 `map[string]SourceTensor`；示例 tensor 记录为 `model.embed_tokens.weight`，`BF16 [8,8]`。 | `create/pipeline.go:41` |
| 2 | 解析模型配置 | preprocess | `inferSafetensorsConfig(...)` 从 `config.json` 的 `{\"architectures\":[\"TestModel\"],\"dtype\":\"bfloat16\"}` 生成 `model.ConfigV2`，记录模型格式、能力和文件类型。 | `create/pipeline.go:75` |
| 3 | 判断来源类型 | preprocess | `Classify(inv, opts.Quantize)` 把大库存压成小枚举 `Classification{Kind: SourceFloat, Quantize: \"\"}`，决定后面是量化还是直接拷贝。 | `create/pipeline.go:101` |
| 4 | 建张量变换策略 | preprocess | `newTensorImportTransform(inv)` 根据架构和量化选项生成 `policy`，规定每个 tensor 是原样写、重打包还是量化。 | `create/pipeline.go:120` |
| 5 | 规划输出 blob | preprocess | `Plan(inv, class, policy)` 把 tensor 清单变成 `[]BlobSpec`；示例里两个权重 tensor 变成两个权重 blob 计划，每个计划带输出名、形状和源 tensor。 | `create/pipeline.go:131` |
| 6 | 写权重 blob | checkpoints | `WriteBlobs(ctx, specs, modelDir, store)` 按计划读取原始权重字节并写入 blob store，返回 `[]LayerInfo`；`model.embed_tokens.weight` 变成带 digest 的 `BF16 [8,8]` blob，`model.norm.weight` 变成 `BF16 [8]` blob。 | `create/pipeline.go:145` |
| 7 | 导入配置文件 | tokenizer/label map | `importConfigBlobs(...)` 把 `config.json` 等 JSON 文件写成 layer；`config.json` 的 JSON 字节变成名为 `config.json` 的 `LayerInfo`，并单独返回 `configLayer`。 | `create/pipeline.go:151` |
| 8 | 写 manifest | checkpoints | `writeManifest(ctx, modelName, ManifestInfo{...})` 把 `model.ConfigV2`、`configLayer` 和 `layers` 组装成最终 manifest；测试里调用者拿到 3 个 layer（2 个权重 + `config.json`），`ModelFormat=safetensors`、`FileType=BF16`，最后状态是 `successfully imported ...`。 | `create/pipeline.go:169` |

这条 trace 显示 ML 导入管道把“大块二进制数据”和“轻量控制信息”分开：原始权重只在 `WriteBlobs` 时流向内容寻址的 blob store，前面的步骤只传 `Inventory`、`Classification`、`policy` 和 `BlobSpec` 这类小描述。最终 manifest 是调用方和运行时之间的契约，后续只需要 digest 和 layer 元数据就能找到权重与配置。数据形状也从文件字节 `[]byte` 收缩成 tensor 描述、blob 计划，再展开成可寻址的 checkpoint 层，每一跳都有明确边界，便于缓存、重试和增量写入。
