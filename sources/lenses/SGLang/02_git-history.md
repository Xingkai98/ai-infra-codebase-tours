# Git 历史 — SGLang

*23,537 次提交，读作若干时代与一座墓地。*

sglang 是一个面向大语言模型与视觉语言模型的服务栈，围绕一种前端语言构建：该语言将结构化生成程序转换为约束解码；围绕一个基数树 KV 缓存构建：该缓存跨请求共享前缀；并围绕一个调度器构建：该调度器对工作进行批处理，并在张量并行 rank 之间重放 CUDA 图。它的 23,537 次提交可归入四个命名时代——Make It Serve、Own the Speed、Serve Whole Workloads、Make It a Product——而它们之间的差异主要是一个关于瓶颈转移至何处的故事：从让模型能够给出回答，到每 GPU 每秒 token 数，到跨多个副本的缓存感知路由，再到产品所需的端点与打包。
## 时代

### 时代 1：让它能提供服务（2024-01 → 2025-01）

第一个赌注很简单：证明语言模型服务器能够接收请求并返回 token——模型读写的小段文本——而不会沦为研究演示。初始投放（`2208508`，143 个文件）将运行时放入 `python/sglang/`，而 `test/srt/` 成为证明请求能进、token 能出的地方。Docker 和 GitHub Actions 在 2024 年夏天出现，这是队友能够安装并运行它的日常标志。专家混合模型——将每个输入发送给专门子网络——开始拥有自己的调优配置，因此速度已经悄然进入产品。

```mermaid
flowchart LR
  A["Initial runtime"] --> B["Borrowed kernels"]
  B["Borrowed kernels"] --> C["Own kernels"]
```

**转折点：** 团队尝试从 TensorRT-LLM 和 CUTLASS 借用 kernel 栈，随后第二天就删除了那棵第三方代码树（`3ee6223`）。kernel 是在 GPU 上运行的小函数。这次快速反转才是草创时代的真正终点：如果 SGLang 想要快，就必须拥有 GPU 层代码。（`3ee6223`）

### 时代 2：掌控速度（2025-01 → 2025-11）

随着借用 kernel 的实验结束，下一个赌注是让速度成为本家专长。`sgl-kernel/` 成为专为这个项目编写和测试 GPU 函数的地方；这项工作扩展到 `sgl-kernel/csrc/`、`sgl-kernel/python/` 和 `sgl-kernel/tests/`，同时 `python/sglang/` 作为服务核心持续增长。这是一段专注于更快注意力——模型中权衡哪些 token 彼此重要的部分——更快专家混合，以及更广硬件覆盖的时期。产品价值不是新界面，而是每秒更多 token 和每次请求更低成本。

```mermaid
flowchart LR
  A["Text models"] --> B["Custom kernels"]
  B["Custom kernels"] --> C["Faster serving"]
```

**转折点：** 2025 年 11 月，团队在一次涉及 246 个文件的投放中加入初始多模态生成支持（`7bc1dae`）。多模态意味着文本加上图像、音频或视频。这将产品从快速服务文本扩展到快速服务多种输入，纯速度赌注到此结束。（`7bc1dae`）

### 时代 3：服务完整工作负载（2025-11 → 2026-07）

一旦图像和其他模态进入范围，赌注就从单次模型调用扩展到围绕它的整个服务任务。新测试移入 `test/registered/` 和 `test/manual/`，建立起更清晰的分类法——一种测试归档系统——以便正确的检查在正确的时间运行。`sgl-model-gateway/src/` 作为前门出现，决定哪个 worker 获得请求并处理工具调用，即模型请求另一个程序执行某些操作。`sgl-router/src/` 持续增长，后来 `rust/sglang-server/` 作为 Rust 路径出现；Rust 是一种常被选用于快速网络服务的系统语言。到 2026 年春季，`docs_new/` 作为试验性文档站点出现。团队不再只是调优一个模型循环；而是在围绕许多模型、许多 worker 和许多请求类型构建基础设施。

```mermaid
flowchart LR
  A["Text serving"] --> B["Multimodal generation"]
  B["Multimodal generation"] --> C["Router and gateway"]
  C["Router and gateway"] --> D["Whole workloads"]
```

**转折点：** 旧的 Sphinx 文档树在 2026 年 7 月被移除（`50ed4c0`），同时 Mintlify 文档切换完成；Sphinx 是文档生成器，Mintlify 是托管式文档构建器。kernel 树也在那个月安静下来。团队已停止同时扩展每一层，并开始让产品清晰易懂且可支持。（`50ed4c0`）

### 时代 4：把它做成产品（2026-07 → 2026-11）

当前的赌注是将一个宽泛的服务引擎变成新队友可以采用的东西。新文档站点（`docs/docs/`、`docs/cookbook/`、`docs/src/`）和 cookbook 命令让常见任务可见，同时 `scripts/ci/` 和 `.github/workflows/` 成长为严肃的守门人。团队还大幅精简：移除无人维护的基准测试，重组旧 kernel 测试，整合测试清理，删除 Rust 渲染器 crate，最后在一次涉及 403 个文件的删除中移除 `sgl-model-gateway/`。这不是随机清理；而是团队砍掉侧翼功能面，以聚焦核心服务产品。

```mermaid
flowchart LR
  A["Many surfaces"] --> B["Docs cutover"]
  B["Docs cutover"] --> C["One product"]
  C["One product"] --> D["Prune and polish"]
```

**转折点：** 尚未出现收尾转折。2026 年 11 月的网关删除和 cookbook 导出是当前时代内部的整合动作，而不是已完成的交接。
## 阵容与基调

### 时代 1：让它能服务

**阵容：**
- Lianmin Zheng（32%）— 创始人兼负责人；编写了最初的服务器，并持续主导发布、运行时和 API 工作。
- Yineng Zhang（19%）— 构建与内核工作的主力；持续推动 CI、Docker、打包以及 sgl-kernel 相关工作（也以 zhyncs 提交）。
- Ying Sheng（8%）— 共同撰写了首个版本，并持续推动模型支持、基准测试和 API 修复。
- Liangsheng Yin（8%）— 核心运行时维护者；负责调度器、缓存和模型支持修复，保持请求路径健康。
- Byron Hsu（5%）— 引擎和路由器构建者；让异步/流式和多 worker 服务可供客户端使用。

_仍然由创始人主导且紧凑，有一位负责人和围绕构建、运行时与服务的小核心，同时更广泛的社区补充了模型和修复。_

**基调：**
- 服务引擎与 API（34%）— 保持“请求进、token 出”的路径运转：OpenAI 兼容端点、流式、调度器、缓存和分块预填充。
- 速度与 GPU 内核（22%）— 让它在真实 GPU 上更快：CUDA 图（预生成的 GPU 启动计划）、融合专家混合（专用子网络）、8 位浮点、sgl-kernel 和性能分析。
- 模型与聊天覆盖（17%）— 增加模型和聊天/视觉行为，使更多模型能以预期格式作答。
- 构建、测试与发布管道（17%）— 让它可安装、可测试：Docker、GitHub Actions、wheel、版本升级和 CI 偶发失败修复。
- 文档与示例（10%）— Readme、安装指南、性能分析文档和示例，帮助队友真正把它跑起来。

基调是“让它能服务”：大部分精力投入到把研究演示变成可运行服务器，然后强化速度、模型覆盖以及安装/测试管道，让人们可以使用它。

### 时代 2：掌控速度

**阵容：**
- Yineng Zhang（10%）— 提交数最高；负责 sgl-kernel 发布列车和大量 GPU 后端修复。
- Lianmin Zheng（8%）— 创始人；保持服务核心、代码同步和发布规范在正轨上。
- fzyzcjy（7%）— 负责专家分片和调度器内部，修复内存、重叠和专家通信痛点。
- Simo Lin（4%）— 构建了 Rust 路由器/网关及其不断增长的测试套件。
- Liangsheng Yin（3%）— 推动重叠调度、缓存 GPU 执行图和投机解码相关管道。

_仍以创始人为锚点，但不再是小核心：内核/发布、路由器、专家分片和调度器工作现在都有明确负责人。_

**基调：**
- CI、测试、文档与发布管道（35%）— 偶发测试重试、Docker 镜像、依赖升级、文档和版本发布。
- 服务运行时与可靠性（32%）— 预填充/解码分离服务、内存/缓存修复、调度、投机解码和请求处理。
- 内核与 GPU 性能（20%）— 更快的注意力、专家混合、量化、缓存 GPU 执行图和特定硬件内核。
- 路由器与网关（7%）— Rust 路由器、gRPC/OpenAI API 兼容性和路由测试。
- 模型与硬件覆盖（6%）— 新模型家族、图像/视频生成，以及 AMD/ROCm、Ascend、CPU 和 Blackwell 支持。

赌注是每秒更多 token 和每次请求更低成本，样本显示服务与内核速度是可见工作，很大一部分用于保持快速演进的仓库绿色通过的管道工作。

### 时代 3：服务完整工作负载

**阵容：**
- Liangsheng Yin（8%）— 保持 CI 绿色并理清调度器/核心管道，从测试注册到内存和会话修复。
- fzyzcjy（6%）— 负责网关负载均衡、调度器模拟，以及让路由行为可见的调试视图。
- Xiaoyu Zhang（5%）— 推动扩散模型覆盖及其背后的 JIT 内核和基准测试。
- Lianmin Zheng（3%）— 项目创始人；继续参与代码同步、发布 CI、服务器参数清理和投机解码修复。
- Mick（3%）— 保持扩散运行时可用，收紧精度、日志、预热和文档。

_一个广泛的维护者主导阵容：一位 CI/核心通才接近 8%，数位专家在 3-6% 左右，以及模型和平台贡献者的长尾，创始人仍在但不再是重心。_

**基调：**
- 内核与模型速度（32%）— 注意力、MoE、量化、CUDA 图、投机解码和新模型支持。
- 网关与分离式服务（22%）— 前门路由、worker 选择、PD 拆分、会话、请求处理和指标。
- CI、测试与发布管道（24%）— test/registered 归档系统、工作流、偶发测试修复、codeowners 和打包。
- 扩散与多模态工作负载（13%）— 图像/视频扩散模型、VLM 编码器和多模态数据传输。
- 文档、cookbook 与平台指南（9%）— Mintlify docs_new 站点、cookbook 配方、模型卡和 AMD/NPU/XPU 指南。

团队正在把快速单模型服务器变成许多工作负载的交换机：路由和测试管道与内核速度一样可见，扩散和真实文档站点完善了工作。

### 时代 4：把它做成产品

**阵容：**
- Liangsheng Yin（8%）— 这个时代的枢纽：CI/测试管道、调度器和内存缓存修复，以及投机解码工作都流经他。
- Mick（7%）— 负责扩散服务及其文档/cookbook 工作：ComfyUI、VAE、模型加载和图像/视频配方。
- Cheng Wan（6%）— 重构配置和并行运行时管道，使模型代码可以不再依赖临时标志。
- metamergebot（5%）— 一个类似机器人的自动化账户，持续落地小型跨栈修复和清理，尤其是内存缓存和 tokenizer/会话边缘。
- Xiaoyu Zhang（3%）— 负责 LTX、Wan、MOSS-Image 和其他图像/视频模型的扩散内核加速和融合算子。

_一个广泛的维护者主导阵容：前五名仅覆盖约 29% 的抽样提交，其中还混有一个自动化账户，创始人现在只是漫长平台/模型长尾中的一个声音。_

**基调：**
- 性能与内核调优（30%）— 融合内核、CUDA 图、量化 GEMM，以及 AMD/NPU/XPU 速度路径，无论大批量还是小批量都变得更快。
- 平台与模型启用（24%）— Kimi、Qwen、DeepSeek、GLM 以及扩散/视频模型的首日检查点和量化格式，还有 CPU/NPU/XPU/ROCm 移植。
- CI、测试与发布守门（20%）— 工作流统一、注册/夜间测试套件、覆盖率门禁、偶发测试跳过和 Docker 镜像修复，使门禁值得信赖。
- 核心服务与运行时重构（16%）— 调度器、内存缓存、配置/并行运行时、PD/分离和路由器清理，使服务核心更容易推理。
- 文档、cookbook 与剪枝（10%）— 文档站点和 cookbook 成为前门，同时旧基准、内核测试、Rust 渲染器和 sgl-model-gateway 被移除。

基调是底层产品化：仍然深入内核速度和平台移植，但团队把真正的精力花在文档、CI 门禁和删除侧表面，使核心服务器更容易被采用。
## 墓地

### ⚰ [重构] gateway：删除 sgl-model-gateway 及其遗留物 (#50732)
_2026-11-16 · `2588d80` · 403 个文件 · `sgl-model-gateway/`_

**它曾是什么：一个独立的模型路由器。** 这次删除 403 个文件，移除了一个位于模型 worker 之前的 Rust 网关；该网关决定每个 OpenAI 风格请求发往哪里，同时还移除了 Python/Go 绑定、一个 `sglang_router` 启动器、用于认证/日志/限流的插件钩子，以及 Kubernetes/OpenAI 服务器测试。

**他们曾相信：运维人员需要一扇统一的前门。** 一个独立网关可以让团队在许多模型 worker 之间路由流量，在引擎之外应用策略，并把整套系统部署到 Kubernetes 上，从而让 SGLang 更容易被采用。

**它为何消亡：它变成了第二个需要维护的产品。** 网关发展出了自己的绑定、测试框架、插件示例和部署清单，团队选择把这些精力重新投入到核心 serving 引擎中。

**它释放的信号：专注胜过铺开的表面。** 团队正在剪除侧翼表面，并押注新队友应该接触一个 serving 产品，而不是一个路由器加一个 crate 再加两套语言绑定。

```mermaid
flowchart LR
    Client["Client request"] --> Gateway["Model gateway"]
    Gateway --> WorkerA["Model worker A"]
    Gateway --> WorkerB["Model worker B"]
    Gateway --> Policy["WASM policy and retries"]
```

*名称：* 模型大厅。*口号：* 当路由长出了自己的产品。*墓志铭：* 它为每个模型造了一扇前门，然后房子变小了。

### ⚰ 回退对 MoE 的依赖 (#3230)
_2025-01-31 · `3ee6223` · 93 个文件 · `sgl-kernel/3rdparty/`_

**删除内容：** 2025-01-31 — `3ee6223`，“回退对 MoE 的依赖 (#3230)”。

**它曾是什么：一个随仓库内置的 MoE 引擎。** `sgl-kernel` 内的九十四个文件复制了 NVIDIA TensorRT-LLM/CUTLASS GPU 数学代码，这些代码让 mixture-of-experts 模型得以运行——把每个 token 发送给少数专家子网络，为每个专家分到的 token 做矩阵运算，并融合结果，还带有低精度 FP8、INT4 和 INT8 变体，以及针对不同 GPU 代际调优的路径。

**他们曾相信：快速的专家需要自定义 kernel。** 以有用速度 serving 一个 mixture-of-experts 模型，意味着要拥有针对门控、分组、量化专家数学的调优 GPU 代码，而不只是依赖通用矩阵乘法。

**它为何消亡：借来的 fork 代价太高。** 该提交是一次干净的 revert——删除了 23,828 行，没有新增任何内容——因此团队选择停止在 `sgl-kernel` 内继续携带 TensorRT-LLM 的 MoE 代码，而不是继续维护这个依赖。

**它释放的信号：一个更精简的 kernel 包。** MoE 不一定不再重要；这份沉重的 MoE 数学拷贝不再保留，项目选择了更清晰的边界，而不是一个深度内置的 fork。

*名称：* 借来的专家。*口号：* 当团队不再携带这些数学。*墓志铭：* 一条通往专家子网络的快车道，被归还给了它的供应商。

### ⚰ [基准测试] 移除 22 个无人维护的基准测试 (#34520)
_2026-08-12 · `9d2d737` · 77 个文件 · `benchmark/`_

**它曾是什么：22 次自己动手的测试驾驶。** 每个工作负载一个文件夹，每个文件夹里有一个 Python 脚本加一个 README：你自己在端口 30000 上启动服务器，然后向它推送流量。其中有 prefix-caching 运行（发送 10 个共享一段长公共前缀的 batch，并计时）、JSON 解码检查（`json_schema`、`json_jump_forward`、`long_json_decode`）、多轮聊天、agent 循环（`react`、`tree_of_thought_deep`、`generative_agents`、`dspy`），以及在 MMLU、GSM8K 和 HellaSwag 上把 SGLang 与另一个引擎进行比较的准确性评估。它们自带数据（`hotpotqa_100.jsonl`、`articles.jsonl`、`topic.jsonl`、`dataset.txt`）、数据集构建器和两张 PNG 结果图。`python/sglang/test/test_utils.py` 中的共享辅助函数也随它们一起删掉了 254 行。

**他们曾相信：只要你能说出一个工作负载，我们就能证明引擎能跑它。** 广度就是论据。新用户应该能在 `benchmark/` 中找到自己的用例——RAG、推理、工具调用 agent、结构化输出——复制脚本，然后看着引擎处理它。每个文件夹既是一个演示，也是一次推销。

**它为何消亡：没有人再驾驶它们。** 每个脚本都硬编码了自己的世界——像 `/models/meta-llama/Llama-3.2-3B` 这样的 tokenizer 路径、固定 endpoint、手写的 batching——而且 CI 中没有任何东西运行它们。随着 prompt API 和服务器接口面发生变化，它们悄悄坏掉，并一直坏着。文档站点和 cookbook 现在以维护中的形式展示同样的工作负载，而 `scripts/ci/` 才是真正把关变更的东西。

**它释放的信号：更少的表面，一个故事。** 产品不再试图对所有工作负载面面俱到，而是开始成为新队友可以采用的同一样东西。一套精选的 recipes 胜过一文件夹 22 个已经几个月没人运行过的脚本。

```python
@sgl.function
def text_qa(s, question, gen_len):
    s += "Q: " + question + "\n"
    s += "A:" + sgl.gen("answer", stop="\n", temperature=0, max_tokens=gen_len)

backend = RuntimeEndpoint("http://127.0.0.1:30000")
set_default_backend(backend)
```

*名称：* 借车场。*口号：* 22 次没人有时间进行的测试驾驶。*墓志铭：* 钥匙插在点火开关上，方向盘前却没人。

### ⚰ [技能] 移除过时的 llm-serving-auto-benchmark 技能 (#29487)
_2026-06-27 · `c36f166` · 46 个文件 · `.claude/skills/`_

**它曾是什么：一本 serving 基准测试食谱。** 一个 527 行的 Claude 技能（给 AI 编程助手用的操作手册）、38 个模型配置文件（YAML）、一个会渲染候选服务器命令的校验器，以及一个把 benchmark 行变成表格的比较器，全部旨在相同工作负载和延迟目标（SLA，即部署必须达到的速度目标）下，跨 SGLang、vLLM 和 TensorRT-LLM 测试同一个模型。

**他们曾相信：团队需要一份可重复的食谱。** 选择 serving 引擎（在 API 背后运行模型的程序）意味着要权衡几十种设置和 GPU 配置，因此一份共享的、配置驱动的食谱会让比较变得公平，而不是一次性行为。

**它为何消亡：食谱过期了。** 该技能已经警告服务器设置（flags）对版本敏感，而它手工维护的 YAML 和 `--help` 检查无法跟上快速变化的 SGLang、vLLM 和 TensorRT-LLM 发布节奏；每个框架内置的 benchmark 命令以及更窄的性能剖析技能接管了它。

**它释放的信号：实时工具胜过包装器。** 团队宁愿删除一份宽泛的指南，也不愿保留一份容易过时的规则副本，而像 `llm-torch-profiler-analysis` 和 diffusion benchmark profiling 这样的聚焦性能技能则保留了下来。

```mermaid
flowchart LR
A["Cookbook YAML configs"] --> B["Validate flag names"]
B --> C["Render candidate commands"]
C --> D["Launch each framework"]
D --> E["Normalize result rows"]
E --> F["Pick SLA winner"]
```

*名称：* 过期的食谱。*口号：* 当 serving flags 跑得比食谱卡还快。*墓志铭：* 它试图把三个快速变化的服务器装进 YAML，结果标签都掉了。

### ⚰ [杂项] rust：移除 sglang-renderer crate (#43451)
_2026-10-14 · `12dc623` · 45 个文件 · `/`_

**它曾是什么：一个面向模型的 OpenAI 形状前门。** 一个 13,000 行的 Rust crate（`sglang-renderer`），它接受与 OpenAI API 相同的 chat 和 completions 请求，应用模型的 chat template——把一段对话变成模型所期望的精确文本的格式规则——运行 tokenizer 把该文本切分成模型词表片段，应用 regex 和采样设置，并要么代理到正在运行的引擎，要么自行启动一个引擎。它自带 `/render` 和 `/tokenize` endpoint、一个 `render_only` CLI、一个 `docker/renderer.Dockerfile`，以及一个在每次 main 分支推送时发布 `sglang-renderer` 镜像的 workflow。

```mermaid
flowchart LR
    A["Chat client"] --> B["Renderer crate"]
    B --> C["Chat template"]
    C --> D["Tokenizer"]
    D --> E["Serving engine"]
```

**他们曾相信：prompt 格式化应该存在于一个带类型的地方。** 如果每个宿主——Python 服务器、Rust 服务器、CLI、测试——都能调用同一个 renderer，那么“这个模型希望它的对话如何格式化”就只有一个答案，而一致性检查可以指向它的 `render()` 函数，而不是在每个宿主上重新推导真相。

**它为何消亡：它是核心服务器已经走过的一条路径的第二份拷贝。** 团队删除了这个 crate、它的镜像流水线和它的 CODEOWNERS 条目；CI 变更检测通道从 `renderer` 重命名为保留下来的 `processor` 作业，模型一致性技能文档不再告诉人们检查“renderer 的 `render()`”，而是开始告诉他们检查各个宿主。保留一份并行的 chat template 和 tokenization 实现，意味着每次模型发布都有两样东西需要保持同步，而这道鸿沟不值得第二扇前门。

**它释放的信号：一条新队友可以采用的路径。** 这属于同一轮清理：移除了无人维护的 benchmark，并最终移除了 403 个文件的 `sgl-model-gateway/`——产品正在押注，serving 引擎要赢得采用，靠的是只有一条显而易见的路可走，由 `scripts/ci/` 把关、在 cookbook 中记录，而不是提供多个专门入口点。

*名称：* 第二扇前门。*口号：* 两个入口，背后一个引擎。*墓志铭：* 它正确渲染了每一个 prompt，却仍然无法证明自己应该成为第二种做法。

### ⚰ 移除自管理协议，因为它已被官方 oai spec 取代 (#17711)
_2026-01-25 · `7a1d7ab` · 22 个文件 · `sgl-model-gateway/src/`_

**它曾是什么：一本自制的 API 字典。** 在 `sgl-model-gateway/src/protocols/` 中，网关手工定义了用于 chat、completions、embeddings、rerank、tokenize、streaming chunks、validation 和 worker specs 的 Rust 数据形状与响应构建器——这是它自己在调用方与 worker 之间的 OpenAI 形状语言的本地副本。

**他们曾相信：网关应该拥有契约。** 作为许多模型和 worker 的前门，团队认为手工管理的协议层可以让他们控制验证、流式传输和路由，而不必等待外部规范。

**它为何消亡：官方规范赶上了。** 该提交说这些自管理协议已被官方 OAI spec 取代，因此保留一份平行副本只会增加漂移和维护。

**它释放的信号：标准胜过定制管道。** 网关现在更愿意说规范的 OpenAI 契约，而不是维护自己的方言，使兼容性成为更安全的产品押注。

*名称：* 自制字典。*口号：* 当网关不再写自己的字典。*墓志铭：* 它翻译每一个请求，直到官方语言已经足够。