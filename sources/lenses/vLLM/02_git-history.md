# Git 历史 — vLLM

_26,452 次提交，被解读为多个时代与一座坟墓。_

vllm 是一个高吞吐量 LLM 推理与服务引擎，围绕 PagedAttention、连续批处理、KV 缓存块管理器以及位于 OpenAI 兼容 HTTP 层之后的分布式执行器构建，用于张量/流水线并行。其 26,452 次提交历史揭示了五个截然不同的时代：从内核级服务速度到多 GPU 执行、调度器/引擎重写、运维加固，最后是广泛的模型接入——同时有六个先构建后删除的功能，展示了团队在哪里裁剪范围，而不是无限期保留每条路径。
## 各个时代

### 时代 1：让服务变快（2023-02 → 2024-03）

第一个押注很简单：让语言模型回答得足够快，以至于在 GPU 上提供服务感觉是实用的，而不是像科学项目。早期工作位于 `vllm/model_executor/`（运行模型层的循环）、`vllm/engine/`（服务调度器）、`vllm/entrypoints/`（HTTP 和 API 前门）以及 `tests/kernels/`（对手写 GPU 数学的检查）。团队不断扩大模型支持并调优 kernel——执行繁重数学计算的小型 GPU 程序——同时 `vllm/transformers_utils/` 抹平模型加载差异。到 2024 年初，注意力工作和第一批分布式工作出现了：注意力是 token 彼此查看的方式，分布式意味着把一个模型拆分到许多 GPU 上。这就是转变：单 GPU 速度不再是唯一的问题。

```mermaid
flowchart LR
  A["One GPU"] --> B["Fast serving"]
  B --> C["More models"]
  C --> D["Need scale"]
```

**转折点：** 第一批注意力和分布式代码树表明，单 GPU 速度只是基本门槛；下一个赌注是规模。

### 时代 2：跨 GPU 扩展（2024-04 → 2024-09）

在单 GPU 服务可用后，团队押注可以让同一引擎跨越许多 GPU、支持更多硬件后端，并支持文本之外的内容。`vllm/distributed/` 处理把模型拆分到多个 GPU 的协调问题，`vllm/multimodal/` 开始引入图像和音频与文本并列，`vllm/platforms/` 为不同硬件增加厂商特定路径。覆盖范围扩大了，但旧引擎开始在所有这些新的工作形态下吃紧。2024-10，一个独立的 `vllm/v1/` 目录树出现，团队面临选择：继续给旧引擎打补丁，还是从零构建下一个引擎。

```mermaid
flowchart LR
  A["One GPU"] --> B["Many GPUs"]
  B --> C["More backends"]
  C --> D["Clean sheet"]
```

**转折点：** 一个全新的 `vllm/v1/` 目录树出现，团队选择重写，而不是继续给旧引擎打更多补丁。

### 时代 3：重写引擎（2024-10 → 2025-07）

扩展工作暴露了天花板，因此团队押注全新引擎，而不是在第一个引擎上堆更多补丁。`vllm/v1/` 是新引擎，`tests/v1/` 在旁边成长，以便逐步检查重写。旧引擎在这里称为 V0；新引擎是 V1。有一段时间两者共存，虽然混乱但安全。然后团队开始公开删除 V0 的部分，把重写从副项目变成主路。

```mermaid
flowchart LR
  A["V0 engine"] --> B["V1 engine"]
  B --> C["Delete V0"]
  C --> D["Harden V1"]
```

**转折点：** 第一次大规模 V0 删除（`dd572c0`，48 个 V0 推测解码 worker 文件——一种先草拟再检查以加快生成的技巧）让旧引擎的退役成为现实，并把团队从编写 V1 转向加固它。（`dd572c0`）

### 时代 4：让它变得无聊（2025-07 → 2026-05）

一旦 V1 成真，团队押注下一个胜利是让平台变得无聊：可预测的发布、清晰的设置，以及覆盖长尾的测试。`vllm/config/` 成为设置的集中位置，`requirements/` 固定依赖，`.buildkite/test_areas/` 为 CI——自动化的构建和测试流水线——赋予清晰的责任归属，`docs/features/` 解释用户实际可以依赖什么。团队还整合硬件路径：`vllm/attention/` 在 2026-01 之后安静下来，用于 Google TPU 的旧 `torch_xla` 路径在 `e759637` 中被移除。转折点出现在 Rust 前端迁入时：前端是调用方与之对话的 API 服务器，而这个前端是用 Rust 编写的。

```mermaid
flowchart LR
  A["V1 works"] --> B["Config and CI"]
  B --> C["Fewer backends"]
  C --> D["Rust frontend"]
```

**转折点：** Rust 前端通过一次涉及 269 个文件的迁移落地（`39910f2`），给下一个时代一个新的前门和新的重心。（`39910f2`）

### 时代 5：成为模型发射台（2026-05 → 2026-11）

平台稳定后，团队押注它可以成为每个新模型落地的第一站，并且 API 前门应该用 Rust 编写。`vllm/models/` 成为新模型代码的家，`rust/src/` 发展 Rust 前端，`vllm/v1/` 持续创下新高，`tests/models/` 也同步成长。提交记录显示 Kimi K3.1、Mistral Large 4、MiniMax-M3.1-Flash 和 Inkling 2 带着专门的解码路径到来——为单个模型的 token 生成提供的快速通道。团队还在 `aac1b2a`（66 个文件）中退役旧的 Model Runner V1，而没有改变外部产物。还没有最终转折；团队仍在交付模型和 Rust 前端。

```mermaid
flowchart LR
  A["New models"] --> B["Specialized decode"]
  B --> C["Rust frontend"]
  C --> D["Ship faster"]
```

**转折点：** 还没有最终转折；团队仍在落地新模型和 Rust 前端。
## 阵容与氛围

### 时代 1：让服务变快

**阵容：**
- Woosuk Kwon（33%）—— 创始人，创建了 CacheFlow/vLLM，并负责核心调度器、缓存引擎和注意力内核。
- Zhuohan Li（10%）—— 构建了早期的 FastAPI/OpenAI 入口，并承担 LLaMA-2、调度和采样器修复。
- Simon Mo（5%）—— 后期维护者，持续推动 OpenAI API、CI、Ray 和文档运转。
- Antoni Baum（4%）—— 调优引擎和采样器，添加 Ray placement 和 Mixtral 专家并行，并改进 detokenization。
- Roy（3%）—— 模型加载和 tokenizer 修复者，从 safetensors 和 Yi 到 Mistral/LLaMA 迁移以及多节点推理。

_起初由创始人主导——Woosuk 约占全部提交的三分之一——Zhuohan 是明确的第二贡献者，同时一个不断扩大的服务、内核和模型支持贡献者圈子也在形成。_

**氛围：**
- 模型接入与加载（28%）—— 新模型系列、tokenizer、配置和权重加载修复不断扩大支持范围。
- 服务引擎与 API（24%）—— 调度器、块管理器、OpenAI HTTP 入口、Ray/NCCL 多 GPU 协调、前缀缓存和推测解码。
- 快速 GPU 数学（18%）—— PagedAttention（分页键/值内存）、CUDA graphs（回放的 GPU 启动计划）、GELU/RoPE/MoE 内核以及采样器加速，使批处理服务变得实用。
- 量化与 LoRA 适配器（10%）—— GPTQ/AWQ/SqueezeLLM/Marlin 压缩权重和 LoRA 附加适配器拓宽了低成本部署。
- 文档、测试、CI 与发布杂务（20%）—— 版本号提升、文档、lint、测试修复以及构建/Docker 工作让项目保持可发布。

_氛围是速度优先的服务：不断添加模型和内核，直到单 GPU 批处理变得平常，然后开始把工作拆分到多个 GPU 上，并叠加量化和适配器。_

### 时代 2：跨 GPU 扩展

**阵容：**
- youkaichao（11%）—— 维持多 GPU 基础管线运转：张量并行组、自定义 all-reduce 和分布式测试。
- Woosuk Kwon（6%）—— 创始人；在 TPU 启动、注意力调整和模型修复之间切换，而不是承担提交负载。
- Cyrus Leung（5%）—— 让多模态输入和 OpenAI/前端路径正常工作，随后围绕不断增长的功能面重组测试。
- Michael Goin（4%）—— 守护内核和量化层：FP8、Marlin、CUTLASS 和 C++ 风格检查。
- Cody Yu（4%）—— 调优核心服务性能——前缀缓存、推测解码管线和调度器修复。

_现在这是一支广泛的维护者团队：youkaichao 以约 11% 领先，Woosuk 不再是提交量的三分之一，前五名合计仅占约 30%，专家们覆盖分布式、内核、多模态和核心性能。_

**氛围：**
- CI、构建、文档和测试杂务（27%）—— clang-format 清理、测试重组、发布和 Docker 杂务、类型标注以及文档。
- 多 GPU 服务与硬件移植（20%）—— 流水线和张量并行、Ray 执行器、TPU/ROCm/Intel 路径。
- 量化内核与 LoRA（17%）—— FP8、CUTLASS、Marlin、AWQ/GPTQ、适配器内核和权重加载。
- 核心引擎、调度器和 API 正确性（24%）—— 分块预填充、前缀缓存、推测解码、OpenAI 服务器修复。
- 多模态与模型支持（12%）—— 视觉和音频输入、LLaVA/BLIP/Pixtral/Qwen2-VL、新模型配置。

_团队不再只是让一块 GPU 变快；他们正在连接许多 GPU 和新硬件，引入图像和音频，并用大量 CI、测试和兼容性维护来为这种覆盖范围付出代价。_

### 时代 3：重写引擎

**阵容：**
- Cyrus Leung（7.2%）—— 负责多模态输入管线以及文档和弃用清理的很大一部分。
- Michael Goin（5.0%）—— 持续推动量化和内核路径，外加 Docker、测试和 CI 夹具支持。
- youkaichao（4.5%）—— 核心管线——平台检查、插件、编译、内存/睡眠和环境开关——保持引擎可移植。
- Reid（3.7%）—— 重做示例和文档，尤其是结构化输出和命令行打磨。
- Russell Bryant（3.2%）—— 保持 CI 和流程健康，并帮助接入 V1 结构化输出。

_这是一支广泛的维护者团队，而不是创始人主导的团队：前五名仅占抽样提交的约 24%，而 Woosuk——在时代 1 占三分之一——已降至接近 2%。_

**氛围：**
- CI、文档、测试和构建（33%）—— Buildkite 作业、文档、Docker/依赖项、测试拆分和基准测试——让双引擎仓库保持可发布的脚手架。
- V1 引擎重写与 V0 退役（29%）—— 构建新引擎的调度器、过去 token 缓存、异步服务循环和文本组装，然后开始删除旧的 V0 后端。
- 内核、量化和硬件后端（17%）—— 矩阵数学内核、fp8/fp4 等低精度格式，以及 TPU/ROCm/CPU/XPU 硬件支持。
- 模型、多模态和 LoRA（13%）—— Qwen、DeepSeek、Llama、语音/视觉输入处理器和 LoRA——用于模型的小型可训练适配器。
- 前端/API 与服务功能（8%）—— OpenAI 兼容端点、工具调用、引导式解码、采样参数和 CLI 打磨。

_氛围是一次受控的拆除与重建：V1 工作和 V0 移除是主线，而庞大的 CI/文档/测试层让两个引擎都保持诚实。_

### 时代 4：让它变得无聊

**阵容：**
- Michael Goin（4.2%）—— 持续推动自动化构建与测试流水线、MoE（混合专家）内核和发布管线，经常解除红色构建的阻塞。
- Cyrus Leung（4.2%）—— 保持 API 入口、多模态输入、模型接口和 tokenizer 细节一致。
- Harry Mellor（4.2%）—— 全面梳理文档、模型接口和配置细节，使发布保持可预测。
- Isotr0py（3.0%）—— 保持模型和多模态路径——Ovis、Qwen、InternVL、嵌入——经过测试并正常工作。
- Woosuk Kwon（2.5%）—— 在退役 V0 遗留内容的同时，继续作为当前服务引擎的锚点。

_三个人各以约 4% 并列，前五名仅占抽样提交的约 18%，所以这是一支广泛的维护者团队——不是创始人主导——Woosuk 降至接近 2.5%。_

**氛围：**
- 前端、API、配置和文档（26%）—— 收紧 CLI/API 行为、设置、tokenizer 和面向用户的文档，让调用方遇到的意外更少。
- 缺陷修复与稳定性（26%）—— 在模型、内核、CI 和前端故障到达用户之前追查它们。
- CI、测试、构建和依赖固定（20%）—— 保持自动化构建与测试流水线以及固定依赖可预测。
- 内核、注意力、量化和性能（19%）—— 底层数学例程（内核）、注意力（模型如何权衡上下文）和量化（压缩数学）作为维护工作得到稳定调优。
- 模型与多模态支持（9%）—— 新的和调整后的模型支持持续进行，尤其是视觉/音频和嵌入模型。

_氛围是让它变得无聊的维护：修复故障、固定构建、澄清设置和文档、保持内核健康，同时模型支持和新的 Rust 前端（调用方与之通信的 API 服务器）继续悄然推进。_

### 时代 5：成为模型发射台

**阵容：**
- Andreas Karatzas（4%）—— 保持 AMD/ROCm 测试通道和 CI 脚本运转，并稳定附带 ROCm DeepSeek-V4.1 和注意力修复。
- Harry Mellor（3%）—— 负责清理工作：docstring/风格规则、CI 钩子、文档，以及专家权重加载和旋转位置处理等跨模型核心修复。
- Bugen Zhao（3%）—— 构建 Rust 入口：工具/推理解析器、tokenizer 标志、指标、请求/响应边界情况以及 /server_info。
- Wentao Ye（2%）—— 在 GLM/Kimi 解码、类型检查拆分、死代码移除和编译警告中追逐性能和代码健康。
- Kevin H. Luu（2%）—— 保持 CI、发布、CPU 和 ROCm 镜像诚实可靠，并稳定不稳定的模型和池化测试分片。

_一支广泛的维护者团队：前五名仅占抽样提交的约 14%，创始人 Woosuk Kwon 降至约 1%，所以这是社区规模的维护，而不是创始人主导的工作。_

**氛围：**
- 新模型发布与快速解码通道（30%）—— Kimi、MiniMax、DeepSeek、GLM、Qwen 和 Inkling 的新模型代码和单模型快速路径，以及它们所需的注意力、专家路由和数字格式内核。
- 服务内存与扩展修复（28%）—— 短期内存缓存和卸载工作、调度器和推测 token 修复、多 GPU 扩展、用于更快服务的图回放，以及旧 Model Runner V1 的悄然退役。
- CI、测试与发布维护（25%）—— ROCm/XPU 作业修复、测试分片和抗 flake、依赖固定、docker/构建变更以及类型检查/pre-commit 风格门禁。
- Rust API 入口（13%）—— Rust 服务器的聊天/工具/推理解析器、OpenAI/Anthropic 响应边界、tokenizer 标志、指标、TLS 和 RPC/适配器控制。
- 文档、安全与杂务（4%）—— 文档链接、治理说明、依赖安全升级和小型清理标签。

_氛围是发射台加管线：约 30% 的新模型和内核工作，28% 的服务内存/扩展修复，25% 的 CI/测试维护，同时 Rust 入口不断获得新功能。_
## 墓地

### ⚰ [Core] 移除 Model Runner V1 (#63373)
_2026-11-07 · `aac1b2a` · 66 个文件 · `/`_

**它是什么：旧引擎循环。** 服务器中负责把一批已批准的请求转成 GPU 工作、一次性对所有请求运行模型、并为每个请求挑选下一 token 的那部分——随之消失的还有所有只针对该路径编写的内容：一个针对 ngram proposer 的 212 行基准测试（一种通过匹配最近文本来猜测后续单词的廉价技巧）、571 行 logits-processor 设计文档（logits processors 是在采样前微调下一 token 分数的小型钩子）、可运行的自定义 logits-processor 示例，以及用于在 Mamba 模型上复用缓存提示工作的端到端测试（Mamba 是一个用压缩记忆代替完整注意力机制的新模型家族）。

**他们相信：一条快速路径可以承载一切。** 每个模型、每种服务设置、每种解码技巧都将经过一个手工调优的循环，这比一抽屉特殊情况更容易保持快速，也更容易推理。

**它为何消亡：替代者早已吸收了它。** 更新的 runner 已经发展出人们实际使用的每项功能的自己的版本——自定义 logits processors、用于推测解码的可插拔 draft-token proposers、Mamba 前缀复用、在批次中途换入换出请求——因此旧 runner 是带有重复测试套件的重复代码，而这个提交只是把重复项关掉。

**它意味着什么：引擎战争结束了。** 现在功能只写一次、只测试一次，团队剩余精力用于落地新模型（Kimi K3、Mistral Large 4、MiniMax-M3.1-Flash）和 Rust 前门，而不是维持第二条运行前向传播的方式。

```mermaid
flowchart LR
    A["Scheduled requests"] --> B["Old runner V1"]
    A --> C["New model runner"]
    B --> D["Tokens to user"]
    C --> D
```

*名称：* 备用引擎。 *标语：* 当备用引擎变成备件。 *墓志铭：* 它运行每个模型都没问题——直到每个模型只需要以同一种方式运行。

### ⚰ [Chore] 移除因 Transformers 5.16.1 而变得多余的 vendored 代码 (#60623)
_2026-10-09 · `2c99ee9` · 17 个文件 · `vllm/transformers_utils/`_

**它是什么：一架复制来的模型蓝图。** `vllm/transformers_utils/configs/` 下的十六个配置类——其中包括 AXK1、Nemotron-H、Qwen3-Next、Kimi K2.5、HyperCLOVAX——外加一个 Granite 4 Vision 图像处理器；每一个都是本地副本，这个小型 Python 类告诉 vLLM 某个 checkpoint 的形状：它有多少层、层有多宽、注意力如何缩放。

**他们相信：先发布模型，之后再向上游提需求。** 如果一个 checkpoint 在 Transformers 为其发布配置之前到来，把这个类复制进 vLLM 就能让团队第一天服务该模型——这是 launchpad 赌注，一次一个 fork 地付出代价。

**它为何消亡：副本开始说谎。** Transformers 5.16.1 在上游发布了这些类，而本地版本早已漂移——其中一个还悄悄丢掉了 checkpoint 的 rope scaling——因此这些重复项遮蔽了已经继续演进的真实代码；团队提高了最低版本并删除了大约 2,800 行。

**它意味着什么：上游现在是事实来源。** 同一个提交新增了一个 `transformers-upgrade` 技能，带有脚本，用于在删除前盘点已上游化的代码并对比配置与模型形状，因此 unvendoring 过程是一项写下来的常规流程，而不是一次性的救援。

```mermaid
flowchart LR
    A["New model ships"] --> B["Transformers lacks config"]
    B --> C["vLLM copies the class"]
    C --> D["Copy drifts"]
    D --> E["Transformers 5.16.1 ships it"]
    E --> F["Copy deleted"]
```

*名称：* 影印的蓝图。 *标语：* 当上游学会描述自己的模型。 *墓志铭：* 复制蓝图曾是最快的发布方式，直到蓝图开始自己到来。

### ⚰ [V0 Deprecation] 移除 V0 核心 (#25321)
_2025-09-21 · `c99db8c` · 17 个文件 · `vllm/`_

### c99db8c — 2025-09-21

**它是什么：V0 引擎室。** 一个 9,000 行的 Python 核心，带有调度器（接下来运行哪些请求、以什么批次运行）、块与前缀缓存管理器（保存注意力内存的簿记）、模型运行器，以及一个在每个 GPU 上执行模型的 worker。

**他们相信：一个核心可以完成所有事。** 用户想要高吞吐量服务，团队认为单个调度器和内存管理器可以批处理请求、复用共享提示工作，并让 GPU 保持忙碌，而无需第二个引擎。

**它为何消亡：V1 让它变得多余。** 一旦新的 V1 引擎能够服务请求，保留旧调度器、模型运行器和 worker 就意味着要维护两个引擎，并在注意力代码中保留兼容性引用。

**它意味着什么：无聊胜过重复路径。** 项目选择了一个受支持的核心，将 CI 和代码所有权指向 V1，而不是保留一条并行的 V0 路径。

*名称：* 旧引擎室。 *标语：* 当 vLLM 以第一个引擎换来唯一引擎。 *墓志铭：* 它排队、缓存并运行模型，直到新引擎让旧机器变得不必要。

### ⚰ [ROCm] 回滚 "[ROCm][Build] 并行编译 paged attention kernels（注意力构建快 7.6 倍） (#62475)" (#62983)
_2026-10-22 · `9d61ade` · 13 个文件 · `csrc/rocm/`_

**它是什么：一个并行编译的构建。** ROCm paged-attention kernels——GPU 代码中让模型重新读取它已经处理过的 token 的那部分——被拆分到十二个小文件中，每个文件对应一种数字格式和 head size 的组合，并用一个小的 `attention_dispatch.cu` 将调用路由到正确的文件。翻译单元就是一个由编译器单独编译成目标文件的源文件；十二个翻译单元意味着十二个核心可以同时工作。

**他们相信：构建时间是对每个 ROCm 开发者的征税。** `attention_kernels.cuh` 中的一条注释直白地说明了这个赌注：在单个文件中编译所有这些 kernel 变体“把约 10 分钟的 device code generation 串行化到一个核心上”。拆分它们让 ninja 可以并行编译——他们测得注意力构建快了 7.6 倍。他们甚至在 `CMakeLists.txt` 中添加了一个配置时检查，如果某个已实例化的 kernel 从未被分发，就让构建失败，这样任何并行文件都不会作为死重闲置在那里。

**它为何消亡：有人按了撤销，而提交没有说明原因。** `9d61ade` 是一个纯粹的回滚：十二个 `attention_paged_attn_*.cu` 文件被删除，`attention_dispatch.cu` 被删除，CMake 防护被删除，kernels 被折回单个 `attention.cu`，head-size 分支被内联。提交信息只有签核——没有 bug、没有事故、没有解释。无论触发原因是什么，这次取舍是在无声中做出的。

```mermaid
flowchart LR
  A["Twelve small files"] --> B["Parallel compile"] --> C["Fast build"]
  D["One big file"] --> E["Serial compile"] --> F["Slow build"]
```

**它意味着什么：模型发布优先于构建体验。** 在“Be the Model Launchpad”时代，优先事项是通过稳定的前门落地 Kimi K3.1 及其同类；十分钟的 ROCm 编译很烦人，但不稳定的构建布局更糟。团队采用了更慢、已知可用的形态并继续前进。

*名称：* 十二兄弟。 *标语：* 快七倍，直到有人按下撤销。 *墓志铭：* 拆分到十二个文件，又被埋回一个。

### ⚰ [Misc] 合并 csrc 共享头文件并修剪死代码 (#60721)
_2026-10-12 · `d79b52b` · 13 个文件 · `csrc/`_

**它是什么：CUDA 算子树的影子副本。** `csrc/` 下的每个 kernel——注意力、MoE 路由、量化 GEMM、缓存写入——都曾在 `csrc/libtorch_stable/` 下有一个第二个家，包括它自己的 822 行 `ops.h`、它自己的 1,171 行 `torch_bindings.cpp`、它自己的 `dispatch_utils.h`，以及一套重复的头文件。

**他们相信：编译一次，在任何 torch 上运行。** PyTorch 的 C++ 内部实现会在不同版本之间变化，而“稳定 ABI”是一个承诺：针对它构建的代码在这些变化中仍能继续工作。保留一份 kernels 的第二个副本就是对冲：一次构建 wheel，让用户升级 PyTorch 而无需等待重新构建。

**它为何消亡：每样东西都有两份副本，意味着每样东西都要修两份。** 那个时代不断为 Kimi K3.1、Mistral Large 4 和 MiniMax-M3.1-Flash 添加一次性解码路径，而每个新 kernel 都落在一棵存在两次的树中。这个提交把影子树排干回 `csrc/`——幸存的 `ops.h` 因 822 行的重复项被删除而增加了 848 行——然后修剪了不再被任何人调用的内容：一个生成 Marlin MoE kernels 的 315 行脚本、int8 per-token 量化器对、旧的 `cache.h`、`batch_invariant.hpp`（一个用于让结果不受同批次中其他内容影响的头文件），以及 `custom_collective_common.cuh`（用于自定义 all-reduce/all-gather 集合通信的共享辅助工具）。

**它意味着什么：C++ 层只有一个前门。** 所有 kernels 都幸存下来；只有重复的脚手架死了。团队押注：相比必须永远同步编辑的稳定 ABI 双胞胎，一个固定版本的单一构建更容易保持诚实。

```mermaid
flowchart LR
  A["Shadow stable tree"] --> C["Single csrc tree"]
  B["Duplicate ops headers"] --> C
  D["Dead kernel scripts"] --> E["Deleted"]
```

*名称：* 影子算子。 *标语：* 当保留两份副本的成本高于一份。 *墓志铭：* 每个 kernel 都有一个双胞胎，直到双胞胎本身成了工作。

### ⚰ [core] 通过 collective_rpc 实现平台无关执行器 (#11256)
_2025-01-15 · `ad34c0d` · 12 个文件 · `vllm/executor/`_

**它是什么：一座平台执行器动物园。** 诸如 `GPUExecutor`、`CPUExecutor`、`TPUExecutor`、`HPUExecutor`、`NeuronExecutor` 及其 Ray 变体之类的手写类，各自为一种硬件启动 worker 并运行模型步骤。

**他们相信：每种芯片都需要自己的指挥。** 广泛的硬件支持是赌注，团队认为每个平台都需要一个专用执行器，拥有自己的启动和分发代码，即使这意味着一次又一次复制同样的编排。

**它为何消亡：一个共享请求让这些副本变得多余。** 这个提交删除了那些按平台划分的执行器类，并把它们的工作折入 `ExecutorBase`、`UniProcExecutor`、`MpDistributedExecutor` 和 `RayDistributedExecutor`，因此引擎可以通过一条共享的 `collective_rpc` 路径要求任何 worker 运行一个具名方法。

**它意味着什么：核心不再关心底层是哪块芯片。** 平台怪癖移入平台模块和 workers，而引擎通过一种执行器形态与每个后端对话，使添加新硬件更便宜，并防止 V1 重写为每块芯片长出单独路径。

```mermaid
flowchart LR
  A["GPU executor"] --> D["Collective RPC"]
  B["CPU executor"] --> D
  C["TPU executor"] --> D
  D --> E["One executor base"]
```

*名称：* 执行器动物园（已于 2025-01-15 删除）。 *标语：* 当一个共享请求取代了许多硬件指挥。 *墓志铭：* 每个平台都有自己的门，直到一条共享走廊打开。