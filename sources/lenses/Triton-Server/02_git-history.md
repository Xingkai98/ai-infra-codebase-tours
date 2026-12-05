# Git 历史 — Triton-Server

_3,911 次提交，作为时代与墓地来解读。_

server 是一个开源应用服务器/运行时，它已逐步从框架兼容层解绑为具有 OpenAI 兼容 API 接口面的可部署包。在 3,911 次提交中，这段历史揭示出一种围绕适配器与边界组织的架构——多框架运行时、抽取出的 monorepo 包、部署目标，以及一个以 OpenAI 协议通信的端点层——而不是单一的有明确主张的技术栈。五个时代和六个已删除功能表明，边界移动与减法对产品的塑造，不亚于新增端点。
## 时代

### 时代 1：将服务器开源（2018-11 → 2019-05）

产品起初是一个开源推理服务器，即运行已训练机器学习模型并响应预测请求的软件。早期判断是，开发者应该能够让 Triton 指向模型文件，并让它自动填充模型配置，也就是检查这些文件并为其填入设置。`src/core/`、`src/servers/` 和 `src/servables/` 承载了第一版，并且几乎立刻就出现了对 TensorRT 和 SavedModel 这两种常见模型格式的自动填充。

```mermaid
flowchart LR
  A["Closed engine"] --> B["Open source"]
  B --> C["Auto config"]
  C --> D["Smaller core"]
```

**转折点：** 他们移除了构建工具 Bazel 和 TensorFlow 的 serving 组件 TFserving，去掉了一套沉重的设置，并推动服务器走向更小的核心与可插拔后端。（`75e0899`）

### 时代 2：运行所有框架（2019-05 → 2020-09）

下一个判断：让 Triton 运行多种模型框架，而不是只运行一种，并用可重复的基准测试证明速度。后端是知道如何运行特定模型格式的适配器，例如 ONNX 这种常见模型文件格式。随着团队为 ONNX 和 ensemble 添加自动填充与校验，`src/backends/` 和 `qa/L0_model_config/` 不断扩展；ensemble 是把多个模型串联成一个答案。`qa/L0_perf_nomodel/` 把性能——即服务器每秒处理多少请求——转化为存储下来的对比运行，而不是一次性测量。

```mermaid
flowchart LR
  A["One framework"] --> B["Backend adapter"]
  B --> C["Many frameworks"]
  C --> D["Speed baselines"]
```

**转折点：** 将公共后端文件移入单独的后端仓库，是第一次大规模拆分，结束了所有后端机制都放在服务器仓库中的时代。（`c6d7b5e`）

### 时代 3：拆分单体仓库（2020-09 → 2022-03）

下一个判断：单体仓库，即一个包含许多项目的大文件夹，正在成为瓶颈，因此团队开始将其拆分成可按各自时间表发布的仓库。`src/clients/` 移到独立的客户端仓库，`docs/` 变成驻留在 GitHub 上的文档，旧版后端被移除，核心库的构建本身最终也离开。服务器仓库不再像一个仓库，而更像一个控制室，管理那些仍然一起发布的组件。

```mermaid
flowchart LR
  A["One big repo"] --> B["Clients split"]
  B --> C["Backends split"]
  C --> D["Core split"]
```

**转折点：** 将 `libtritonserver.so` 的构建移入核心仓库，结束了这次拆分：服务器仓库不再拥有引擎。（`d37e12e`）

### 时代 4：随处交付（2022-03 → 2024-10）

下一个判断：核心库离开服务器仓库后，这个仓库可以专注于采用，让 Triton 在团队已经工作的地方易于运行。`deploy/gke-marketplace-app/`、`deploy/gcp/`、`deploy/aws/` 和 `deploy/fleetcommand/` 将其打包用于云环境；`qa/L0_backend_python/` 和 `qa/python_models/` 支持用 Python 编写的模型；`docs/user_guide/` 和 `docs/customization_guide/` 以任务大小的片段解释产品。这是一个无需阅读全部源码就能投入生产的时代。

```mermaid
flowchart LR
  A["Core repo"] --> B["Cloud deploy"]
  B --> C["Python models"]
  C --> D["User guides"]
```

**转折点：** OpenAI 兼容前端的提交为 LLM 应用开发者打开了一扇新的大门，因此下一个时代将关乎请求兼容性，而不仅仅是部署。（`d60aa73`）

### 时代 5：兼容 OpenAI（2024-10 → 2026-11）

下一个判断：在 LLM 开发者，也就是基于大语言模型构建聊天和文本应用的人，已经所在的地方与他们相遇。许多人了解 OpenAI API，即 ChatGPT 风格应用使用的请求规则，因此 Triton 添加了 `python/openai/` 和一个 OpenAI 兼容前端。应用无需先学习 Triton 的模型配置，而是可以让现有客户端指向 Triton，并向自托管端点发送聊天式请求。

```mermaid
flowchart LR
  A["Triton config"] --> B["OpenAI client"]
  B --> C["Chat requests"]
  C --> D["Self hosted"]
```

**转折点：** 目前数据中还没有终点；OpenAI 兼容前端仍是贯穿 2026-11 的有效押注。
## 阵容与氛围

### 时代 1：将服务器开源

**阵容：**
- David Goodwin（72%）——创始人与主要推动者（也以 deadeyegoodwin 提交）；编写了核心服务器、autofill，以及大量构建/发布基础设施。
- GuanLuo（23%）——核心工程师，负责序列与 ensemble 工作、流式 API 以及早期 ONNX 后端。
- Hemant Jain（3%）——添加了端口选项、多端口测试以及早期 PyTorch/LibTorch 支持。
- 六位一次性贡献者（2%）——来自 Ryan Olson、tripti-singhal、Michele Toni、Niek Sanders、Cuda-GDB 和 유용환 的小型文档、客户端和测试修复。

_第一个时代由创始人主导：David Goodwin 贡献了约 72% 的提交，GuanLuo 承担了其余大部分工作，团队仍然是一个紧密核心加上临时加入者。_

**氛围：**
- 模型 autofill 与后端功能（32%）——自动填充 TensorRT、SavedModel 和 Caffe2 模型文件的配置，并为自定义、ONNX 和 PyTorch 模型新增 runner，支持字符串、可变形状、序列和 ensemble。
- 构建、打包与发布（21%）——CMake 转换、容器、版本号递增、客户端 tarball，以及用于单服务器部署的 Helm chart。
- API 与客户端（17%）——gRPC/HTTP 前端、流式与异步推理、进程内客户端、perf_client，以及响应形状修复。
- 测试与 QA（15%）——针对推理、生命周期、序列、ensemble、端口、版权和 CI 稳定性的 L0 测试。
- 文档与社区（14%）——针对 autofill、数据类型、可变形状、ensemble、ONNX 和部署的 README 与文档更新。

_这个时代感觉像是在打基础：团队让服务器能够处理多种模型格式和请求形状，同时搭建起开源项目所需的 API、测试和构建基础设施。_

### 时代 2：运行每一种框架

**阵容：**
- David Goodwin（39%）——创始人；以 David Goodwin/deadeyegoodwin 提交，并持续推动服务器架构、构建和前端工作。
- GuanLuo（24%）——负责大部分 ONNX/TensorRT 后端路径、ensemble 以及批处理/调度器工作。
- Tanmay Verma（15%）——推动 perf_client、批处理调优以及许多 V2 客户端/服务器测试修复。
- Hemant Jain（13%）——构建了共享内存支持、HTTP V2 服务器部分、S3 凭据和基准测试覆盖。
- David Zier（3%）——维持发布、基础镜像和版本标签持续运转。

_仍由创始人主导，但 David Goodwin 的份额从时代 1 的约 72% 降至 39%，而 GuanLuo、Tanmay 和 Hemant 现在承担着真正的专业分工。_

**氛围：**
- 构建、CI 与测试装置（31%）——构建脚本、打包、文档、版本号递增和测试框架让许多运行时保持可构建且测试通过。
- 框架适配器与模型配置（28%）——ONNX、TensorRT、PyTorch、Python/自定义后端、autofill、ensemble 和模型配置检查。
- 客户端/API 协议（17%）——HTTP/gRPC V2 路径、二进制与流式请求，以及 C++/Python 客户端库。
- 服务器调度与可靠性（14%）——动态批处理、队列、请求/响应生命周期、统计、追踪、就绪状态和错误处理。
- 性能基准测试（10%）——perf_client、共享内存与固定内存路径、CUDA graph 捕获，以及存储的基准测试基线。

_氛围是框架扩展加验证：适配器和模型配置是最大的产品主线，而庞大的测试/构建骨干将性能转化为可重复的运行，同时让许多运行时保持绿灯。_

### 时代 3：拆分 monorepo

**阵容：**
- David Goodwin（29%）——创始人；处理仓库拆分、容器构建和发布基础设施。
- Hemant Jain（15%）——后端与边缘平台专家；在拆分过程中保持 TensorRT、PyTorch 和 Jetson 正常工作。
- GuanLuo（12%）——核心推理机制负责人；负责批处理、后端生命周期、ensemble 和模型仓库代理。
- Iman Tabrizian（10%）——Python 后端负责人；添加了状态初始化和 BLS 测试，同时保持后端对容器友好。
- Tanmay Verma（9%）——性能与客户端工具负责人；构建了 perf_analyzer 后端、速率限制和响应缓存。

_David Goodwin 仍以 29% 成为最大贡献者，低于时代 2 的 39%，而 Hemant、GuanLuo、Iman 和 Tanmay 各自拥有清晰的专业分工——这是一个紧密核心，而非单打独斗的创始人。_

**氛围：**
- 仓库拆分与构建/发布基础设施（28%）——将客户端、后端、文档以及最终的核心移出服务器仓库；调整 Docker/build.py 和发布标签，使每个部分都能单独发布。
- QA 与平台验证（27%）——运行 L0 套件、内存增长检查、Jetson/Windows 覆盖和压力测试，以证明拆分后的部分仍然契合。
- 后端与推理运行时（22%）——在各部分迁移期间保持批处理、后端生命周期、ensemble、速率限制和响应缓存健康。
- 文档与部署衔接（13%）——文档和 Helm/GKE/AWS/SageMaker 部署配方解释了新的控制室式设置。
- 客户端/SDK 与性能工具（10%）——性能分析器、Python/Java 客户端和 SDK 容器工作为用户提供了驱动拆分后服务器的方式。

_这个时代感觉像受控拆除：团队将大部分精力花在将客户端、文档、后端以及最终的核心从服务器仓库中剥离出来，而测试和构建基础设施则证明各个部分可以独立发布。_

### 时代 4：随处交付

**阵容：**
- Misha Chornyi（10.5%）——发布负责人，持续推动版本号递增、容器标签和 README 更新。
- Iman Tabrizian（9.8%）——负责 Python 后端行为与追踪/请求基础设施，从 BLS 测试到 OpenTelemetry 上下文。
- Kris Hung（9.3%）——通过环境、生命周期和错误路径测试，确保 Python 后端与容器构建可靠。
- GuanLuo（8.8%）——构建了服务器端模型加载和 generate API 部分，然后编写测试将其固定下来。
- Ryan McCormick（8.5%）——调优指标、缓存和日志路径，并添加保持其稳定的测试。

_创始人主导的模式已经消失：David Goodwin 降至约 2%，而 Misha、Iman、Kris、GuanLuo 和 Ryan 各自承担约十分之一——这是一个由发布、Python、核心服务器和测试负责人组成的紧密核心，周围是广泛的专业人员梯队。_

**氛围：**
- 测试与 CI 加固（34%）——L0 测试修复、CI 报告和 flake 排查占据了该时代最大份额。
- 发布与依赖基础设施（16%）——ORT、vLLM、OpenVINO、CUDA 等的版本号递增、容器标签和升级让发布列车持续前进。
- Python 后端就绪度（15%）——BLS、解耦 API、conda 环境和 Python API 测试使 Python 模型成为一等公民。
- 随处交付的打包与文档（20%）——云部署文件夹、按任务划分的用户指南以及追踪/指标文档帮助团队无需阅读源码即可运行 Triton。
- 核心服务器与 LLM 功能（15%）——Generate 端点、请求取消、共享内存安全以及 gRPC/HTTP 修复充实了服务器的生产故事。

_氛围是生产就绪优先于发明创造：团队将大部分精力花在让服务器可安装、可测试和可解释上，然后在该时代接近尾声时添加对 LLM 友好的端点。_

### 时代 5：讲 OpenAI 的语言

**阵容：**
- Misha Chornyi（27%）——保持发布列车运转——默认分支版本号递增、Docker/build.py 变更，以及让所有内容一起发布的版本锁定。
- Yingge He（16%）——负责 OpenAI 前端的很大一部分及其 QA——认证、embeddings、多 LoRA、GA 文档，以及捕获回归的测试。
- Sai Kiran Polisetty（11%）——构建面向 LLM 的请求接口——usage、logprobs、模型控制——然后添加防止其被滥用的输入检查。
- J Wyman（6%）——解析与边界的安全网：溢出检查、路径遍历修复，以及解释防护栏的文档。
- mattwittwer（5%）——对边缘情况进行压力测试——数组大小限制、SageMaker/Vertex 限制、内存限制和 PyTorch AOTI 覆盖。

_创始人主导的轨迹已经消失：发布/构建负责人 Misha Chornyi 以 27% 位居阵容首位，Yingge He 和 Sai Kiran Polisetty 承担 LLM 前端，J Wyman/mattwittwer 则组成加固与 QA 梯队。_

**氛围：**
- QA 与 CI 救火（40%）——测试修复、不稳定的 L0 运行、模型生成脚本和 CI 稳定化主导日常工作。
- 发布与依赖基础设施（29%）——默认分支版本号递增、Docker/build.py 变更、ONNX/DCGM 版本和依赖锁定。
- 安全与可靠性加固（15%）——路径遍历拦截、边界与溢出检查、请求大小限制、取消和内存增长修复。
- OpenAI 兼容的 LLM 前端（7%）——面向 LLM 应用的 Chat/completions、embeddings、tools、usage/logprobs、LoRA、认证和模型控制。
- 文档与开发者指南（9%）——用户指南、发布说明、安全部署文档和 agent 技能。

_押注 OpenAI 是头条，但这个时代的氛围是一场漫长的生产加固转变：大多数提交让一个成熟的服务器保持可发布，而一小块战略性工作让它能够使用 LLM 开发者的 API 语言。_
## 墓地

### ⚰ 为 nomodel Benchmark 添加共享内存覆盖 (#1536)
_2020-05-29 · `639968e` · 522 个文件 · `qa/L0_perf_nomodel/`_

**它曾是什么：一个签入仓库的基准测试快照库（于 2020-05-29 被移除）。** 它保存了 `L0_perf_nomodel` 测试的 README 和各框架运行产物——`custom`、`graphdef`、`netdef`、`onnx`、`savedmodel`、`libtorch` 和 `plan`——涵盖 HTTP/gRPC 以及 min/16MB 延迟运行，并包含 CSV、指标、客户端日志和服务器日志。

**他们相信：为后端提供一把共同的标尺。** 如果每个框架和协议都生成相同的存储性能文件，团队就能公平比较 Triton 的速度并捕获性能回退，而不是相信一次性测量。

**为何消亡：基线货架变得陈旧。** 该提交移除了旧的分析和基线产物以及 README，同时添加了共享内存覆盖——共享内存是一种在客户端和服务器之间传递数据的更快方式——并且只保留了用于报告 JSON 的目录。

**它释放的信号：用全新的自动化取代签入的证据。** 基准测试并未消失；消失的是它的旧记录痕迹，这指向生成式报告和更广泛的传输测试矩阵。

*名称：* 基线货架。*标语：* 当旧数字为共享内存腾出空间。*墓志铭：* 基准测试存续了下来；它的记录痕迹被清扫一空。

### ⚰ 客户端迁移到 triton-inference-server/client 仓库
_2021-04-08 · `2d76475` · 153 个文件 · `/`_

**它曾是什么：仓库内的客户端工具箱。** 服务器仓库曾包含 C++ 和 Python 客户端库、`perf_analyzer` 负载测试工具、Java 和 Go 示例、测试客户端、共享内存辅助程序，以及用于 HTTP 和 gRPC 的示例程序；这是程序调用 Triton 服务器的两种方式。

**他们相信：客户端应位于服务器旁边。** 将客户端软件、示例和负载测试保留在服务器代码树中，可以让协议变更和发布保持同步。

**为何消亡：单一代码仓库无法单独发布它们。** 客户端有自己的用户和迭代节奏，因此整个 `src/clients/` 树被迁移到 `triton-inference-server/client`；它在这里被迁出，而不是被停止。

**它释放的信号：控制室，而非仓库。** 服务器仓库现在只交付必须一起发布的内容，而客户端 SDK、文档和旧后端则拥有各自的家和日程。

```mermaid
flowchart LR
    A["Triton server repo"] --> B["C++ client library"]
    A --> C["Python client library"]
    A --> D["Perf analyzer"]
    B --> E["Separate client repo"]
    C --> E
    D --> E
```

*名称：* 外迁客户端侧翼。*标语：* 当服务器不再随附自己的客户端。*墓志铭：* 他们没有失去客户端；而是给了它们自己的前门。

### ⚰ 移除 v1 构建选项和客户端 (#1492)
_2020-05-15 · `da80a06` · 80 个文件 · `src/clients/`_

**它曾是什么：旧的 V1 客户端栈。** V1 是应用与 Triton 通信的第一种约定方式，它是预先编写的 C++ 和 Python 代码，用于通过 HTTP 或 gRPC（两种网络协议）打包推理请求，并带有共享内存辅助程序、回调和序列客户端，以及可运行的图像、ensemble、简单、共享内存和序列示例，外加 C# 和 Go 示例客户端。

**他们相信：一扇容易进入的前门。** 如果 Triton 提供可用的客户端库和常见语言示例，团队就能采用该服务器，而无需为每次模型调用手写网络管道。

**为何消亡：V2 成了那扇门。** 2020 年 5 月 15 日，在较新的 V2 客户端被提升为默认后，V1 库、示例、选择客户端 API 版本的构建选项以及 CI 标志都成了需要维护的重复代码，并且 C#/Go 示例被撤下，因为它们仍需要移植到 V2。

**它释放的信号：一条客户端路径。** 该项目宁愿破坏旧集成，也不愿维护两套并行 API，因此文档、性能测试和示例现在都假定使用 V2，而 C#/Go 支持则在等待合适的移植。

*名称：* 旧前台。*标语：* 当新大厅让它变得多余。*墓志铭：* 它承载了最初的外部请求，随后被移除，以便每个调用者都从同一扇门进入。

### ⚰  自动补全健壮性变更 (#4607)
_2022-07-08 · `6a30a25` · 28 个文件 · `qa/L0_model_config/`_

`2022-07-08 · commit 6a30a25`

**它曾是什么：宽容的 TensorFlow 自动填充。** Triton 试图通过读取模型的 TensorFlow SavedModel 文件来填充模型的 `config.pbtxt`，而测试树将错误的输入名称、维度、类型、过多输入以及未知输入或输出都视为成功的自动填充用例，每个用例都有一个 44 行的预期结果。

**他们相信：更少配置意味着更容易采用。** 如果服务器能推断出那些乏味的输入和输出细节，团队就能放入一个 TensorFlow 模型并让它运行起来，而无需手写每一项设置。

**为何消亡：新的 TensorFlow 自动补全无法协调相互矛盾的元数据。** 这些用例从 `autofill_noplatform_success` 移入失败树，在失败树中预期答案是一条错误，表示自动填充无法判断是否支持批处理；需要严格错误的测试被固定为 `--strict-model-config=true`，并添加了 `--disable-auto-complete-config` 标志，以便测试可以关闭猜测。

**它释放的信号：少猜测，更清晰地失败。** Triton 仍然希望轻松上手，但它现在更倾向于显式错误，而不是一个看似合理、却掩盖损坏模型的配置。

*名称：* 乐观的自动填充器。*标语：* 当猜测配置不再是一种善意。*墓志铭：* 它让损坏的模型看起来可运行，直到服务器学会说不。

### ⚰ 移除 nvrpc，库构建不再需要 libevent (#591)
_2019-08-28 · `b1a0577` · 15 个文件 · `src/nvrpc/`_

**它曾是什么：自制的异步 gRPC 工具包。** 一个 `Server`、`Service`、`Executor`、`ThreadPool`，两个生命周期状态机——一个用于单请求/响应调用，另一个用于双向流式传输，即客户端和服务器持续交换消息——外加用于资源和 futures 的小型辅助程序，约 1,800 行代码，将 gRPC 的完成队列（它的回调邮箱）转变为推理服务器可以注册请求处理器的对象。

**他们相信：为每个框架提供一条快速管道。** 如果所有模型格式请求都通过一个可复用、带线程池的异步层运行，那么当 ONNX、ensemble 和未来后端不断增加时，服务器仍能保持快速。

**为何消亡：库构建摆脱了额外依赖。** 该提交称库构建不再需要 libevent，且服务器不再需要这个定制的 RPC 层，因此整个 `src/nvrpc/` 子目录被一次性删除。

**它释放的信号：使用标准工具，而非自有管道。** 团队将精力投向其后端适配器和存储性能比较，把 gRPC 视为可以直接使用的基础设施，而不是需要维护的框架。

```mermaid
flowchart LR
  A["Completion queue"] --> B["Executor"]
  B --> C["Thread pool"]
  C --> D["Unary lifecycle"]
  C --> E["Streaming lifecycle"]
  D --> F["RPC handler"]
  E --> F
```

*名称：* 回调铸造厂。*标语：* 当现成 gRPC 胜过手工打造的管道。*墓志铭：* 它给每个请求一个状态机，然后被逐个状态删除。

### ⚰ 简化 Triton 核心中剩余的自动填充逻辑 (#3567)
_2021-11-15 · `2d432ca` · 14 个文件 · `src/`_

**它曾是什么：按后端区分的配置自动填充。** 一个核心 `AutoFill` 注册表，加上用于 ONNX、PyTorch、TensorFlow 和 TensorRT 的辅助程序，会查看模型文件夹，检查预期文件，并填充模型配置中缺失的 `platform`/`backend` 字段——该配置告诉 Triton 它拥有何种模型以及应由哪个运行时执行它。

**他们相信：设置应当开箱即用。** 如果 Triton 能识别常见模型布局，操作人员就可以添加一个文件夹并跳过手写每个配置字段——更少的设置摩擦意味着更多模型运行起来，这正是开源服务器的采用赌注。

**为何消亡：解绑破坏了中央注册表。** 随着这四个后端迁移到各自仓库，核心不再能拥有它们的私有文件夹检查；该提交删除了子类和平台名称的 switch，在 `model_config_utils` 中留下一个更简单的通用处理流程。

**它释放的信号：核心是控制室，而不是模型百科全书。** Triton 核心将不再了解每个后端的文件约定，而是让后端仓库承载这些知识。

```mermaid
flowchart LR
  A["Model folder"] --> B["Core autofill registry"]
  B --> C["ONNX helper"]
  B --> D["PyTorch helper"]
  B --> E["TensorFlow helper"]
  C --> F["Model config filled"]
  D --> F
  E --> F
```

*名称：* 后端猜测台。*标语：* 当核心为每个后端猜测模型类型。*墓志铭：* 它读取文件夹，这样你就不必读，直到每个后端带着自己的规则搬走。