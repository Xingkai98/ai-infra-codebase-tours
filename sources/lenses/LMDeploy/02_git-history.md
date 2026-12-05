# Git 历史 — LMDeploy

_2,216 次提交，以时代和墓地的视角来解读。_

lmdeploy 是一个 LLM 推理与服务工具包，其 2,216 次提交的历史展示了一条有意为之的架构迁移：从借用外部引擎，到在旁运行 PyTorch 路径，再到通过自定义执行掌控热路径，随后快速吸收新模型，并整合为跨多种芯片的单一运行时。该代码库读起来更像是一份关于后端适配器、PyTorch 执行、内核级优化、模型接入补丁和特定设备运行时层的记录，而不是一个静态的服务 API。其五个命名时代和六个被删除的功能，使权衡在执行路径和硬件支持层面上清晰可见。
## 各个时代

### 时代 1：借用引擎（2023-06 → 2023-12）

LMDeploy 最初的承诺很简单：在 GPU 上快速把已下载的模型变成文本。团队一开始大规模提交了 FasterTransformer 代码（`src/turbomind/`，一次提交 229 个文件），借用一套经过验证的 C++ 和 CUDA 引擎——真正在 Nvidia GPU 上执行模型数学运算的部分——而不是从零编写一个。然后他们精简了它（`981a4610` 移除了 28 个未使用文件），并将其封装进 `lmdeploy/` 包，使用户拥有一条从模型文件到运行服务的路径。这个赌注是保留快速的原生引擎，并剥离这个产品不需要的一切。

```mermaid
flowchart LR
  A["FasterTransformer code"] --> B["TurboMind engine"]
  B --> C["First serving path"]
```

**转折点：** PyTorch 推理引擎重构（`344e126d`）增加了第二个运行时，因此单一原生引擎不再构成整个计划。（`344e126`）

### 时代 2：PyTorch 作为第二引擎（2023-12 → 2024-08）

下一个赌注是灵活性：为用户提供一个基于 PyTorch 的第二个运行时——许多模型作者已经在使用的 Python 机器学习框架——这样新模型可以在 TurboMind 为它们手写内核之前就能运行。`lmdeploy/pytorch/` 路径在这里成长起来，`lmdeploy/vl/` 则为视觉语言模型出现，这类模型既能读取图像也能读取文本。团队还修剪了旁路：移除了 Triton Inference Server 后端（`0d600d2c`）和遗留 AWQ 代码（`ab11c9dc`，AWQ 是一种权重压缩方法），以便团队能支持两个引擎，而不是若干维护不完整的引擎。当新的 GEMM 工作到来时——GEMM 是主导神经网络数学运算的矩阵乘法例程——团队不再只是增加一个后端；而是在投资自己的速度。

```mermaid
flowchart LR
  A["CUDA engine"] --> B["PyTorch engine"]
  B --> C["One API"]
  C --> D["Vision models"]
```

**转折点：** 一个包含 94 个文件的 GEMM 内核提交（`b28a1d04`）将重心从后端选择转移到内核性能。（`b28a1d0`）

### 时代 3：掌控热路径（2024-08 → 2025-04）

更锐利的赌注是掌控热路径——决定服务器每秒能产生多少 token 的少数矩阵运算。量化，或者说用更少的位存储模型权重，使模型能装进更小的 GPU，必须做到快而不只是小；来自 `b28a1d04` 的新内核证明了这一点。团队继续削减旁路（`61e8fbf6`、`c8e53d50`），并重构 TurboMind 的较低层（`c6e7fd57`），使更改可以落地而不必拖着整个引擎。对用户而言，这就是为什么量化模型可以成为一等部署目标，而不是一种妥协。

```mermaid
flowchart LR
  A["General kernels"] --> B["Weight-only GEMM"]
  B --> C["Faster tokens"]
  C --> D["Lower GPU cost"]
```

**转折点：** 低层 TurboMind 重构（`c6e7fd57`）通过使内核层足够模块化以支持更广泛的模型和硬件议程，结束了这个时代。（`c6e7fd5`）

### 时代 4：追逐新模型（2025-04 → 2026-03）

随着内核层更容易更改，赌注变成了覆盖范围：成为服务每个新模型家族的最快方式，并为其提供团队所需的运维功能。`lmdeploy/metrics/` 出现了，用于监视在线服务器；命令行工具（`lmdeploy/cli/`）获得更多关注；对 gpt-oss（`d0b6355b`）和 SDAR（`a96391b2`）等新家族的支持落地；FP8 工作（`4e6419d2`，一种 8 位数字格式）让低精度模型继续通过引擎运行。API 服务器的推理和工具调用解析器被重构（`00725586`）——解析器是将模型文本转换为结构化动作的小型翻译器。团队押注模型广度和运行服务器的日常工作会赢得用户。

```mermaid
flowchart LR
  A["Two engines"] --> B["New model families"]
  B --> C["Serving metrics"]
  C --> D["Operations focus"]
```

**转折点：** 注意力内核自注册（`a0595397`）——让内核自己声明自己，而不是为每个模型手工接线——结束了它：一旦存在如此多的模型和硬件情况，路由就必须成为一个系统，而不是不断增长的 if-else 链。（`a059539`）

### 时代 5：一个运行时，多种芯片（2026-03 → 2026-11）

当前的赌注是整合：让原生 PyTorch 运行时成为许多模型架构和许多种 AI 芯片的共同道路，同时 TurboMind 将其快速内核保留在更干净的分发器之后。`lmdeploy/pytorch/` 树成为重心；TurboMind 获得建模基础设施重写（`01ddf168`）和自注册注意力内核（`a0595397`）。DeepSeek V4（`9140d372`）、SM90 量化内核（`bc9a5548`、`530ea6b7`；SM90 是 Nvidia 的 Hopper GPU 代际）以及新架构支持（`347e6b32`）显示出模型和芯片矩阵正在扩大。CacheEngine 重新设计（`057d55a9`）对用户很重要，因为键值缓存是模型在对话期间的短期记忆；更好的分配意味着更长的聊天和更多并发用户。Ascend A3 迁移（`6a4daf62`）——Ascend 是华为的 AI 加速器家族——到原生 PyTorch 后端，指向一个由一个运行时服务 Nvidia 和非 Nvidia 芯片的未来。测试活动在 2026-11 达到峰值，这符合故事：更多代码路径，因此更多自动化检查。

```mermaid
flowchart LR
  A["Separate kernels"] --> B["Self-registering kernels"]
  B --> C["Many hardware targets"]
  C --> D["One PyTorch runtime"]
```

**转折点：** 这个时代仍然开放；Ascend A3 迁移到原生 PyTorch 后端是其方向的最新迹象，而不是一个干净的结局。
## 阵容与基调

### 时代 1：借用引擎

**阵容：**
- Lyu Han (lvhan028)（28%）—— 创始人式的负责人；负责 lmdeploy 包、TurboMind 接线、聊天模板、发布，以及许多早期的服务修复。
- AllentDan（14%）—— 负责面向用户的服务层：Gradio/WebUI、RESTful API 服务器、聊天会话、流式处理，以及基准测试打磨。
- Li Zhang（9%）—— 负责 TurboMind 核心性能与正确性：GEMM 调优、注意力偏置、W4A16、GQA 和注意力内核修复。
- Chen Xin（8%）—— 维持构建与平台故事：wheel 包、Docker/CI、Windows 支持，以及后来的图文聊天配套工作。
- q.yao（7%）—— 以 23 次提交与 tpoisonooo 并列；负责并行与生成相关配套工作，如 Python FFI、张量并行、流式处理、FlashAttention2 和 bf16。

_Lyu Han 推动了近三成提交；AllentDan、Li Zhang、Chen Xin 和 q.yao（与 tpoisonooo 并列）组成了紧密的核心，周围还有许多零散的文档和构建辅助工作。_

**基调：**
- 服务 API、聊天 UI 与流式处理（28%）—— 构建了 Gradio/WebUI 和 REST/OpenAI API 接口面，以及会话、聊天模板、CLI 客户端和 token 流式输出。
- 构建、打包与发布配套工作（24%）—— Docker、wheel 包、PyPI、CI、版本号提升、依赖项和平台修复让项目保持可发布。
- TurboMind 引擎与 GPU 性能（20%）—— 原生 C++/CUDA 引擎、注意力内核、张量并行、内存修复和基准测试。
- 文档、示例与社区打磨（19%）—— README、翻译指南、拼写错误、演示 GIF、issue 模板和图文聊天示例。
- 模型转换、量化与模型支持（9%）—— 4 位权重量化（W4A16/AWQ）、模型转换、Hugging Face 加载、tokenizer 修复，以及 Qwen 和 Yi 等新模型系列。

_这读起来像是在一次包含 229 个文件的大型提交中借来了一台赛车引擎，然后把大部分提交花在接通仪表盘、交付整车和编写手册上。_

### 时代 2：PyTorch 作为第二引擎

**阵容：**
- AllentDan（19%）—— 前台构建者，持续推动聊天模板、Gradio/API 服务、流水线、S-LoRA 和 VL 量化。
- q.yao（17%）—— PyTorch 引擎的主要园丁：新增模型支持（Mistral、Qwen、Gemma、DeepSeek）、LoRA、采样、缓存修复和性能调优。
- Lyu Han（15%）—— 发布负责人和文档牧羊人：版本号提升、用户指南、基准测试，以及移除 Triton 后端这一裁剪支线的操作。
- Chen Xin（13%）—— TurboMind/VL 修复者：注意力、embedding、采样、多 GPU 和视觉语言缺陷，使两个引擎和模型保持稳定。
- RunningLeon（8%）—— 服务/CLI 与 CI 维护者：自动后端选择、聊天 CLI、Docker/评估工作流和模型支持粘合工作。

_比时代 1 更分散：没有人接近 30%，但五人核心拥有约 72% 的抽样提交，由 AllentDan 和 q.yao 领跑，并伴有文档/测试辅助工作的长尾。_

**基调：**
- 发布配套、测试与文档（29%）—— 让项目保持可交付：版本号提升、CI、文档、基准测试，以及清理 Triton 服务器路径等遗留后端。
- TurboMind 内核与速度工作（21%）—— 手工调优的注意力和矩阵乘法（GEMM）内核、KV 缓存/前缀缓存工作，以及量化加速。
- 服务与聊天前门（20%）—— API 服务器、聊天模板、CLI、Gradio、会话和 OpenAI 兼容端点。
- PyTorch 引擎与模型引入（20%）—— 第二个运行时逐渐成熟：PyTorch 模型支持、LoRA 适配器、采样、缓存和性能调优。
- 视觉语言与多模态（10%）—— 视觉语言路径：支持图像的模型、视觉编码器、图像预处理和 VLM 服务。

_基调是构建第二引擎、打开视觉之翼、清理车库：PyTorch 和 VL 工作塑造了故事，而测试/文档/发布和内核调优让它保持诚实。_

### 时代 3：掌控热路径

**阵容：**
- Lyu Han（18%）—— 让产品保持可交付：VLM 重构、用户指南、服务修复、模型支持和发布。
- q yao（16%）—— PyTorch 引擎的速度修补者：注意力和 MoE 内核、CudaGraph、FP8、DP/EP 和长上下文调优。
- AllentDan（13%）—— 引擎与服务多面手：KV/W8A8/AWQ 量化、模型支持，以及 API/工具调用修复。
- Chen Xin（7%）—— TurboMind 和 VLM 模型赋能者：新模型支持、聊天模板、tokenizer 工作和注意力修复。
- Li Zhang（6%）—— 负责热路径押注：面向量化权重的矩阵乘法内核、MoE/TurboMind 支持，以及底层 TurboMind 手术。

_仍然是一个紧密的核心——Lyu Han、q yao 和 AllentDan 定下节奏——但板凳深度比时代 2 的 72% 五人核心更广，而 Li Zhang 的 6% 掩盖了他所锚定的内核和重构工作。_

**基调：**
- 量化内核与速度工作（34%）—— 矩阵乘法和注意力内核、8 位权重/激活量化、KV 缓存技巧、CudaGraph、DeepGEMM/FlashMLA 和长上下文调优。
- 新模型接入（22%）—— Qwen2/3、DeepSeek、InternLM3、Llama4、Gemma3、MiniCPM 和视觉语言模型，通常还包括聊天模板和量化变体。
- 引擎重构与清理（16%）—— TurboMind 底层抽象、PyTorch 引擎重构、VLM 模块、异步引擎、配置/IO 清理，使更改不会拖累整个引擎。
- 服务、API 与开发者工作流（17%）—— OpenAI 兼容 API 和工具调用、CLI、gradio、基准测试、发布、Docker、CI 和测试修复。
- 多后端广度（11%）—— Ascend/dlinfer、MACA、Cambricon、多卡/多节点，以及保持非 NVIDIA 路径推进的图模式工作。

_基调是掌控热路径：内核和量化工作是最大的一块，模型接入和重构让这些快速路径可作为一等部署使用。_

### 时代 4：追逐新模型

**阵容：**
- q yao（22%）—— 在 PyTorch 引擎的热路径上定下节奏——分布式执行、专家路由、调度器和注意力速度。
- Lyu Han（18%）—— 让产品围绕引擎保持连贯：发布、聊天模板、会话、指标和跨引擎修复。
- zxy（10%）—— 推动模型广度与多模态细节，覆盖 Qwen3-VL、GLM、InternVL 和视觉预处理。
- RunningLeon（9%）—— 负责分布式服务配套工作——多机服务、专家路由、权重同步、睡眠/中止行为以及 CLI 帮助。
- Chen Xin（7%）—— 守住服务器端点和后端粘合工作：/generate、sleep/wakeup、会话、解析器和 TurboMind 修复。

_q yao 超过 Lyu Han 成为节奏引领者，但这仍然是一个紧密的核心，专家板凳正在扩大——zxy 负责模型，RunningLeon 负责分布式服务，Chen Xin 负责服务器端点，Li Zhang/windreamer 紧随其后负责 TurboMind 和构建工具。_

**基调：**
- 引擎速度与多 GPU 服务（35%）—— 针对并行服务、专家路由、基于 Ray 的 worker、调度和长上下文速度的 PyTorch 引擎修复。
- 发布列车、测试和文档（23%）—— 版本号提升、CI 工作流、Dockerfiles、文档、lint 和依赖更新让列车保持运行。
- 服务器运维与 API 接口面（18%）—— 面向在线服务器的指标、CLI 标志、端点、会话、授权，以及工具/推理解析器。
- 新模型系列覆盖（14%）—— Qwen3-VL/3.5、GLM、InternVL、gpt-oss、SDAR，以及视觉预处理引入。
- 低精度与内核调优（10%）—— FP8（一种 8 位数字格式）、量化、长上下文注意力数学和 TurboMind 重构。

_基调是一场模型覆盖推进，它不断与真实服务工作碰撞：新系列到来，但大多数提交都用于让多 GPU 服务、内核和发布列车撑得住。_

### 时代 5：一个运行时，多种芯片

**阵容：**
- Lyu Han（18%）—— 在整个时代持续推进发布列车、服务 API 兼容性和 CI/构建配套工作。
- Q.Yao（13%）—— 推动原生 PyTorch 引擎的调度器、缓存、注意力和 DeepSeek V4 支持。
- zxy（11%）—— 负责模型与多模态集成，从 Qwen/Intern/GLM 支持到视觉预处理和服务修复。
- RunningLeon（11%）—— 让分布式服务和 draft-token 加速在多 GPU、Ray 和引擎边界情况下保持工作。
- Li Zhang（5%）—— 锚定 TurboMind 的快速内核和量化工作，尤其是针对 Nvidia 的 SM90 Hopper GPU。

_仍然是一个紧密的核心——四个人承担了略超过一半的抽样提交——但板凳深度比之前时代更广，周围有内核、模型、服务和 CI 方面的专家。_

**基调：**
- 原生 PyTorch 运行时与对话内存（33%）—— 调度器、KV 缓存、CUDA graph、前缀缓存和 Ascend A3 工作使原生引擎成为许多模型和芯片的共同道路。
- 服务 API 与聊天行为（24%）—— OpenAI/Anthropic/Responses 端点、工具调用、流式处理、指标和健康检查让服务接口面保持兼容和可调试。
- 测试、CI、发布与构建配套工作（20%）—— 随着更多代码路径需要自动化检查，测试、CI、文档、发布、Docker 和依赖工作增长，并在 11 月达到峰值。
- 模型接入与多模态（14%）—— DeepSeek V4、Qwen/GLM/Intern 系列和视觉语言路径到来，并被打通以跨运行时工作。
- TurboMind 内核与量化（9%）—— TurboMind 的快车道获得了建模重写、自注册注意力和更多面向 SM90 Hopper GPU 的量化内核。

_基调是在压力下整合：一个 PyTorch 运行时试图服务许多模型和芯片，而服务接口面、TurboMind 内核和不断上升的测试负载让整个系统保持诚实。_
## 墓地

### ⚰ 重构 turbomind（底层抽象）(#3423)
_2025-04-22 · `c6e7fd5` · 54 个文件 · `/`_

**它曾是什么：每一层都依赖的共享 GPU 底层管道。** 一个 `Tensor` 主要就是一个 `void*` 指针加一个类型标签，一个用于 GPU 内存的 `allocator`，`cublasMMWrapper` 和 `cublasAlgoMap` 用来调用 cuBLAS（NVIDIA 的矩阵乘法库——任何 transformer 核心的算术运算），并记住哪种 kernel 变体效果最好，还有位于每个 llama 层之下的 `BaseLayer`、`DenseWeight` 和 `cuda_fp8_utils`。

**他们曾相信：一小组工具能让热路径易于修改。** 如果张量、内存和矩阵乘法都来自同一个抽屉，新的量化 kernel 可以直接插入，而无需改动引擎的其余部分——调优一次，处处受益。

**它为何消亡：胶水层变成了承重墙。** 基于 `void*` 数据层层堆叠的模板、每次调用都缓存 cuBLAS 算法选择、手写的 dtype 转换，意味着一次改动会波及整个引擎。本次提交删除了这一堆东西，并在 `src/turbomind/core/` 中铺设了更薄的地基——`Buffer`、带有显式 `Layout` 和 `DataType` 的 `Tensor`、`Stream`、`Context`、`Module`——好让下一个 kernel 能自行落地。

**它标志着什么：热路径上更少、更锋利的原语。** 团队不再维护通用适配层，而是开始精心维护一个专为快速量化推理构建的小型核心。

```mermaid
flowchart LR
    A["Old Tensor"] --> B["Core Buffer"]
    C["cublasMMWrapper"] --> D["Core Tensor"]
    E["BaseLayer"] --> F["Core Module"]
```

*名称：* void* 阁楼。 *标语：* 当胶水层变成承重墙。 *墓志铭：* 它承载了一切，因此什么都无法移动。

### ⚰ [Fix] 移除未使用代码以减小二进制大小 (#181)
_2023-07-31 · `981a461` · 28 个文件 · `src/turbomind/`_

**它曾是什么：未使用的引擎分支。** 2023 年 7 月 31 日，这次提交删除了 6,434 行借用来的 FasterTransformer 代码：保留多个候选 token 序列的 beam search 解码器、在线 beam search GPU kernels（在显卡上运行的小函数）、使用较低精度数学以节省内存的 FP8 和 INT8 量化层、BERT 预处理和相对位置偏置 kernels，以及无用的激活变体。

**他们曾相信：更多引擎意味着更多选择。** 整体借用一套经过验证的 C++/CUDA 引擎看似是廉价的保险：用户可能希望通过 beam search 获得更好的答案，或通过 8 位和 FP8 数学获得更便宜的推理，因此团队在专注于让模型快速生成文本的同时保留了这些分支。

**它为何消亡：产品从未调用它。** LMDeploy 的路径使用采样和核心 LLaMA 层，使这些分支被编译进程序却不可达，因此团队用更小的构建和下载体积换掉了假设性的灵活性。

**它标志着什么：精简核心优先于继承来的完整性。** LMDeploy 将保留快速的原生引擎，但不再交付所借用代码中的每个可选分支，押注于更小、更专注的产物比完整工具箱更能服务用户。

*名称：* 备件箱。 *标语：* 一个没人打开的借来的工具箱。 *墓志铭：* 它让每次构建都更重，却没让任何答案更快。

### ⚰ 重构：更新 awq linear 并移除 legacy (#1940)
_2024-07-08 · `ab11c9d` · 13 个文件 · `lmdeploy/legacy/`_

**它曾是什么：一个遗留的 PyTorch 聊天循环。** 2024 年 7 月 8 日，仓库删除了 `lmdeploy/legacy/pytorch/`——面向 InternLM 和 Llama2 的模型专用 prompt 适配器、会话和模型包装器、跳过权重设置的 `LoadNoInit` 辅助工具，以及让普通 PyTorch 模型能够聊天的逐 token 解码器。

**他们曾相信：覆盖范围胜过自定义 kernels。** 小型适配器可以教会每个模型的 prompt 格式，因此新的模型家族可以在手工调优的引擎 TurboMind 拥有自己的数学例程之前先运行起来。

**它为何消亡：更新的 PyTorch 引擎胜出。** 团队选择了一条受维护的 PyTorch 路径，而不是两条半维护的路径，并把仍然有用的 AWQ linear 代码——AWQ 是一种通过更紧凑地存储模型权重来缩小权重的方法——移入共享量化中。

**它标志着什么：剪除旁路，保留两个引擎。** 项目正整合到 TurboMind 加一个 PyTorch 引擎上，用共享量化组件取代到处存在的模型专用胶水。

```mermaid
flowchart LR
    A["User prompt"] --> B["Model adapter"]
    B --> C["Legacy decode loop"]
    C --> D["Token by token"]
    D --> E["Removed July 2024"]
```

*名称：* 适配器阁楼。 *标语：* 当两条 PyTorch 路径已嫌多。 *墓志铭：* 一个手工接线的聊天循环，教会模型说话，然后为真正的引擎让路。

### ⚰ [ci] 重构 testcoverage 配置 (#4630)
_2026-06-02 · `bccff1e` · 12 个文件 · `autotest/`_

**它曾是什么：每台机器一份测试配方。** 十二个纯文本配置文件——用于 H 系列运行器的 `config_h.yml`、`config_3090.yml`、`config_5080.yml`，以及用于华为芯片的 `config_ascend.yml`，外加匹配的 `_legacy` 副本——每个文件都列出某一台 GPU 机器应运行的每个模型和每个测试用例，另外还有一个导入了约五十个 opencompass 基准数据集的基础评估文件。

**他们曾相信：每台机器一份列表能让 CI 保持直观。** 当几台机器上只有少量模型时，工程师可以打开自己运行器对应的文件，从上到下读完整份计划，并通过添加一行来接入新模型。

**它为何消亡：矩阵扩大时副本会漂移。** 随着芯片增多（SM90/Hopper kernels、Ascend A3 迁移）以及模型堆积（DeepSeek V4、Qwen3.5 家族，还有数十个），每个新条目都必须粘贴到每个机器文件中，而副本悄悄变得不一致。本次提交删除了这些单体文件，并将其替换为 `autotest/configs/<vendor>/<model>.yml` 下每个模型一个文件、一个说明各机器上内容所在位置的共享 `env_paths.yml`，以及一个重写的 `config_utils.py` 来组装一次运行。

**它标志着什么：每个模型只描述一次，让硬件来订阅。** 测试变成了以模型而非机器为键的目录——与运行时本身正在追求的同一项整合。

```mermaid
flowchart LR
    A["config_h.yml"] --> B["Every model listed"]
    C["config_3090.yml"] --> B
    B --> D["Model first configs"]
    D --> E["Hardware picks from catalog"]
```

*名称：* 十二文件动物园。 *标语：* 当一个模型住在每个文件里。 *墓志铭：* 同一个模型，十二个会忘掉它的地方。

### ⚰ 移除 benchmark 期间的手动模型转换 (#953)
_2024-02-21 · `24beeb6` · 12 个文件 · `benchmark/`_

**它曾是什么：一条手动 benchmark 转换命令。** 一个 shell 测试框架、八个每模型一个的 `.ini` 文件，以及两个仅限 torch 的 profiler；它们会压缩权重、把模型文件夹转换为 TurboMind 工作区、调优矩阵乘法设置并运行速度测试。

**他们曾相信：benchmark 应该是一份可复现的配方。** 每个模型一份配置将使每次量化、转换、调优和性能分析运行在不同机器和评审者之间都完全一致。

**它为何消亡：引擎学会了直接加载模型。** `profile_throughput.py` 和 `profile_generation.py` 增加了 backend 和 model-path 参数，因此旧的 convert/quantize 包装器重复了工作并被删除。

**它标志着什么：一条 benchmark 路径，两个引擎。** 团队希望从原始模型文件夹测量 TurboMind 和 PyTorch，而不是维护单独手工构建的工作区。

```bash
lmdeploy lite auto_awq ${model_path} --work_dir ${quantized_model_path}
lmdeploy convert ${model_name} ${model_path} --dst-path ${turbomind_model_path} --tp ${tp}
crudini --set ${turbomind_config_path} llama cache_max_entry_count ${cache_max_entry_count}
```

*名称：* 转换工作台。 *标语：* 当 benchmark 不再自行构建模型。 *墓志铭：* 它手工量化、转换和调优每个模型——直到引擎可以直接从磁盘读取模型。

### ⚰ 重构 pytorch 引擎 (#2104)
_2024-09-10 · `e8a1a33` · 9 个文件 · `lmdeploy/pytorch/`_

**它曾是什么：定制的模型管道。** 2024-09-10，Llama、Qwen、ChatGLM、Baichuan 和 DeepSeek 等模型家族各自带着自己的 PyTorch 接线，同时还有用于模型函数的辅助文件（`models/functional.py`）、LoRA 适配器（`models/peft.py`）、量化模块（`models/awq_modules.py`）、设备设置（`engine/devices`）和分布式权重加载（`weight_loader/dist_utils.py`）。

**他们曾相信：覆盖范围会赢得采用。** 他们认为如果自己的模型已被支持，用户就会选择这个引擎，因此扩大模型列表最快的方式就是让每个家族拥有自己的胶水并在本地调优。

**它为何消亡：这些副本阻塞了热路径。** 当融合 kernels、CUDA graphs、LoRA 和量化权重推理必须跨每个模型工作时，团队用共享的 `nn/` 层以及可插拔的 CUDA/default/Ascend 后端取代了每模型胶水。

**它标志着什么：速度的集中所有权。** 产品现在押注：量化模型可以成为一等部署目标，因为快速路径是共享的，而不是按模型家族重新实现。

```mermaid
flowchart LR
  A["Llama model"] --> D["Shared layers"]
  B["Qwen model"] --> D
  C["ChatGLM model"] --> D
  D --> E["CUDA backend"]
  D --> F["Default backend"]
```

*名称：* 模型动物园胶水。 *标语：* 当每个模型都带着自己的管道。 *墓志铭：* 由每模型快捷方式拼成的补丁，折叠进一个共享引擎。