# Git 历史 — PyTorch

> **历史窗口说明**：PyTorch 完整历史远大于 3,001 个 commit；本页基于最近 3,001 个 commit（2026-10–2026-12），只反映最近约三个月的演进，不代表项目全史。

_3,001 次提交，可读作多个时代与一座坟场。_

pytorch 是一个张量与自动求导运行时，具有 C++ ATen 核心、Python 前端、基于 dispatcher 的算子接口层、CUDA/ROCm 后端，以及围绕 TorchDynamo 和 Inductor 构建的编译器栈。其 git 历史揭示出一个处于维护与对齐模式的成熟代码库：3,001 次提交划分为四个时代——保持核心稳定、让 AMD 成为一等公民、削减遗留内容、在 Dynamo 中对齐 CPython——且只有一个被删除的功能。因此，占据主导的工作是算子稳定性、ROCm/HIP 后端对齐、遗留路径移除，以及在 Dynamo 中对齐 CPython 语义，而不是全新 API 扩展。
## 各个时代

### 时代 1：保持核心稳定（2026-09 → 2026-10）

设想一次大型编译器冲刺之前的仓库：主 `torch/` 包是其他一切之下稳定的基础。这个时代是维护阶段——在编译器相关目录才刚刚开始活跃时，对 `torch/` 做小修复和维护。这个判断很简单：在追求速度之前先保持核心可用。当一次大规模的 AMD Inductor 测试重新启用（`a15550f`）落地时，平静结束了，团队注意力从核心维护转向在真实硬件上证明编译器。

```mermaid
flowchart LR
  A["Core upkeep"] --> B["AMD test push"]
  B --> C["Compiler focus"]
```

**转折点：** 大规模重新启用 AMD Inductor 测试，使硬件覆盖成为新的重心。（`a15550f`）

### 时代 2：让 AMD 成为一等公民（2026-10 → 2026-10）

核心稳定后，团队做出了下一个押注：Inductor——PyTorch 的编译器后端，负责将模型的操作转换为快速的低层例程——必须能在 AMD 显卡上被信任，而不仅仅停留在纸面上。在一次编译器工具链修复后，他们重新启用了一大批 Inductor 测试，因此 `test/inductor/`、`aten/src/` 和 `torch/_inductor/` 都被拉入同一次推进中。这与其说是关于一个新功能，不如说是把一套测试套件变成一个承诺：编译器能在这款硬件上工作。当 AMD 覆盖恢复后，团队从增加测试转向削减旧代码，首先从遗留的 TorchScript 量化工作流入手——这是一种为部署而缩小模型的方法。

```mermaid
flowchart LR
  A["AMD tests"] --> B["Inductor trust"]
  B --> C["Legacy cleanup"]
```

**转折点：** 遗留的 TorchScript 量化工作流被删除，标志着从增加硬件覆盖转向削减旧路径。（`6e9ef36`）

### 时代 3：削减遗留内容（2026-10 → 2026-11）

随着 AMD 覆盖恢复，下一个判断是减法：淘汰已弃用的公共 API 和旧 CI 路径——自动化构建与测试流水线——从而让项目需要承载的东西更少。TorchScript——一种在 eager Python 之外运行 PyTorch 模型的较旧方式——获得了最大力度的推进，同时还有 `.ci/` 中未使用的 `lumen_cli` 工具。已弃用意味着官方不鼓励使用，但仍为较旧用户保留；这项工作涉及 `torch/csrc/`、`test/cpp/`、`.ci/pytorch/` 和 `test/distributed/`。随后，一次涉及 254 个文件的 TorchScript 移除（`6dca9f6`）被回退（`4471d6f`），团队认识到整体删除比预期风险更高。

```mermaid
flowchart LR
  A["Old APIs"] --> B["Bulk removal"]
  B --> C["Revert lesson"]
  C --> D["Smaller slices"]
```

**转折点：** 大规模 TorchScript 移除被回退，促使团队以更小的切片淘汰 API，并转向 Dynamo 语义。（`4471d6f`）

### 时代 4：在 Dynamo 中匹配 CPython（2026-11 → 2026-12）

在 TorchScript 回退之后，团队选择了更有耐心的判断：让 Dynamo——通过将 Python 代码捕获为图（操作的映射）来加速 Python 代码的跟踪器——像标准 Python 解释器 CPython 一样，一次处理一个边缘情况。`test/dynamo_expected_failures/` 文件夹变成已知会失败的测试待办列表：提交加入内置类型变量、类关键字处理、datetime 包装以及正确的 eager Python 错误，同时 `torch/_dynamo/` 和 `test/dynamo/` 增加匹配的覆盖。有些尝试被回退并重试，这对语义打磨来说很正常。预期失败列表就是记分板，这项工作仍在持续到十二月。

```mermaid
flowchart LR
  A["Expected failures"] --> B["Dynamo fixes"]
  B --> C["CPython behavior"]
```

**转折点：** 这一片段中没有出现单一的结束提交；Dynamo 语义打磨仍在持续到十二月。
## 阵容与氛围

### 阶段 1：保持核心稳定

**阵容：**
- Bob Ren (7%) — 负责编译器和预编译基础设施，尤其是守卫序列化与模块级 Triton 内核。
- Tristan Rice (4%) — 推动分布式传输、c10d 后端以及 profiler/文档基础设施继续前进。
- Nikita Shulga (4%) — 处理 MPS 数学修复和打包细节，使构建与 wheel 保持健康。
- Isalia20 (3%) — 将 MPS 批量归一化、unique 和损失算子迁移到 Metal 内核。
- Jeff Daily (3%) — ROCm 的修复者：CK GEMM/SDPA 缺陷、测试重新启用以及 CI 标签更新。

_这是一个广泛而忙碌的团队，而不是由创始人主导的小作坊：Bob Ren 走在前面，但编译器和平台方向的常客分担了工作负载。_

**氛围：**
- 编译器与图捕获基础设施（30%）——Inductor、Dynamo、AOTAutograd 以及让 torch.compile 更稳定、更快的预编译工作。
- CI、文档与发布杂务（15%）——合并机器人、构建镜像、依赖固定、profiler 迁移以及文档整理。
- 硬件测试启用（16%）——XPU/ROCm/MPS 测试重构与重新启用，以覆盖更多硬件。
- 平台后端修复（16%）——Metal/MPS、ROCm/CK、CUDA 和 XPU 内核修复与移植。
- 分布式、性能分析与算子维护（23%）——c10d/FSDP/传输、Kineto profiler 以及 ATen/autograd/linalg 小修复。

_这是一段以维护为主的时间：编译器基础设施工作正在增加，但大多数日子都是小修复、测试重新启用和平台杂务，在追逐速度之前让核心保持可用。_

### 阶段 2：让 AMD 成为一等公民

**阵容：**
- Bob Ren (7%) — 负责编译器守卫和预编译缓存；该阶段排名第一的人类提交者。
- Tristan Rice (4%) — 推动分布式进程组与文档相关工作继续前进。
- Isalia20 (3.5%) — 将一长串 Apple MPS 内核迁移到 Metal。
- Nikita Shulga (3%) — 处理 MPS 和 CUDA 内核修复，以及构建清理。
- Jeff Daily (2.5%) — 围绕 AMD 硬件确保 ROCm 测试和内核保持可靠。

_一个广泛而扁平的团队：Bob Ren 以 7% 领先，但接下来四人位于 2.5% 到 4% 之间，自动合并/更新机器人贡献约 8% 的后台变更。_

**氛围：**
- 编译器驯服（28%）——Inductor、Dynamo 和 Triton 守卫修复，以及编译器簿记工作。
- 平台后端修复（26%）——MPS/Metal 移植、CUDA/ROCm 内核、分布式以及 profiler 基础设施。
- 加速器测试重新启用（19%）——重新开启 ROCm、XPU 和 MPS 测试，并按硬件打标签。
- CI 与发布基础设施（18%）——Docker 固定版本、哈希更新、合并机器人回滚以及工作流调整。
- 遗留清理（9%）——移除 TorchScript 量化、删除死代码以及 codemod。

_氛围是一场编译器与测试加固推进：Inductor/Dynamo 工作领先，AMD/ROCm 测试重新上线，而后期移除 TorchScript 量化是一次小而具有象征意义的减法。_

### 阶段 3：削减遗留内容

**阵容：**
- Bob Ren (6%) — 让 Dynamo 的守卫序列化与预编译缓存不会在真实模型上出错。
- Angel Li (4%) — 构建 C++ FakeTensor 路径，使导出和追踪能够在不分配真实张量的情况下推理形状。
- Guilherme Leobas (3%) — 负责 Dynamo 的 Python 对象协议——属性写入、描述符以及子类边界情况。
- Nikita Shulga (2%) — 移植 MPS/Metal 操作，并清理旧的构建与平台路径。
- Isalia20 (2%) — 为 prelu、unique、SDPA 和 argmax 编写 MPS/Metal 内核，并修复测试内存问题。

_一个广泛团队，而不是创始人作坊：Bob Ren 以 5.5% 领先，接下来四人位于 2% 到 4% 之间，合并/更新机器人贡献约 8.5% 的后台变更。_

**氛围：**
- 编译器与运行时引擎（29%）——Dynamo、Inductor、预编译缓存、fake tensor 和符号形状——将 Python 模型转化为快速内核的机制。
- 加速器内核与分布式基础设施（25%）——图形芯片和加速器内核，以及让分布式任务相互通信的消息层。
- CI、构建与遗留瘦身（22%）——工作流、wheel/CD 构建、合并规则、lint，以及移除 lumen_cli 和已弃用构建开关等旧路径。
- 测试集群重构与加速器启用（18%）——硬件分类标签、设备无关测试重写，以及 XPU/ROCm/MPS 测试重新启用。
- 文档、性能分析与检查点基础设施（6%）——文档迁移、性能分析修复、序列化工作以及 DCP 检查点基础设施。

_“做减法”的押注是真实的——TorchScript（较旧的模型导出路径）和旧 CI 路径被列入削减名单——但大多数日子是编译器和加速器加固，而 254 个文件的删除/回滚是一次响亮的教训，而不是日常工作的主体。_

### 阶段 4：在 Dynamo 中匹配 CPython

**阵容：**
- Bob Ren (4.5%) — 推动 Dynamo 的预编译/缓存基础设施与 Inductor 重构继续进行。
- Angel Li (4.2%) — 完善 C++ FakeTensor，即编译器用于在没有真实张量的情况下进行追踪的 fake 模式路径。
- Guilherme Leobas (3.0%) — 负责 Dynamo 的 Python 对象模型以及 bytearray、datetime 和属性设置等 CPython 边界情况。
- Jane Xu (2.2%) — 推动 CI/测试策略、Stable ABI 文档以及 TorchScript 公共 API 移除。
- gavinwang269 / gavin wang (2.2%) — 将设备特定的 Dynamo 和 Inductor 测试转变为设备无关测试套件。

_工作被广泛分担：Bob 和 Angel 分别以约 4.5% 和 4.2% 领先，无人达到 5%，合并/更新机器人贡献约 6% 的后台变更。_

**氛围：**
- Inductor 与编译器后端（23%）——AOTInductor、C++ FakeTensor、Triton/codegen 以及动态形状修复。
- 测试/CI 与设备无关重构（22%）——将仅 CUDA 测试转变为设备通用测试套件，以及机器人、构建和发布维护。
- 加速器后端启用（16%）——ROCm/AMD、Intel XPU、Apple MPS 和 CUDA 特定修复与测试启用。
- Dynamo 的 CPython 语义（11%）——一次一个边界情况地匹配 Python 行为；预期失败列表就是记分板。
- 训练栈与运行时基础设施（28%）——DTensor/FSDP、profiler/Kineto、Stable ABI、mkldnn 以及序列化清理。

_这是一个需要耐心的加固阶段，而不是围绕单一功能推进：编译器和测试/CI 工作占主导，而 Dynamo 的 CPython 边界情况是可见的记分板，后端杂务则让整个技术栈保持可用。_
## 墓地

### ⚰ [CI] 移除 lumen_cli (#202327)
_2026-10-29 · `8f4b6b3` · 37 个文件 · `/`_

**它是什么：一个 CI 构建辅助工具。** 一个 Python 命令行工具 `lumen_cli`，于 2026-10-29 被移除，旨在通过 `build external vllm` 等命令，为像 vLLM 这样的外部项目运行 CI——每次变更时的自动化构建和测试——并带有用于容器、环境变量、git、pip、YAML 设置及其自身测试的共享辅助工具。

**他们相信：一个工具可以驯服外部构建。** 团队押注一个共享的、由 YAML 驱动的 CLI 能让第三方构建和测试可重复，而不是为每个项目手工接线。

**它为何消亡：专用工作流完成了这项工作。** vLLM 的打包构建迁入了 `_vllm-build.yml` 和 `build-vllm-wheel.yml`，Torchtitan 迁入了 `test_torchtitan`，并且不再有任何工作流调用该 CLI。

**它表明：专用方案胜过通用胶水。** 仓库选择了直接工作流，而不是一个必须不断扩展以覆盖每个项目的内部工具。

```bash
python -m cli.run build external vllm
```

*名称：* Lumen 总机。*标语：* 当一个通用 CLI 失去了它仅有的工作。*墓志铭：* 它为外部构建转接，直到每个项目都获得直连线路。