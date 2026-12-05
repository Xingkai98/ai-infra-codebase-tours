# 目录结构与分层 — llama.cpp

> Lens：`ch17-folder-structure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：15 个（.editorconfig, .pre-commit-config.yaml, CMakeLists.txt, CMakePresets.json, Makefile, README.md, pyproject.toml, pyrightconfig.json…）

## 1. Read the root: Deduce the layout pattern

```json
{
  "folders": [
    {
      "name": ".devops",
      "role": "CFG",
      "desc": "开发与部署环境的配置文件，例如 Nix 相关设置，让不同机器用一致的方式搭环境。"
    },
    {
      "name": ".gemini",
      "role": "CFG",
      "desc": "Gemini AI 助手的项目级配置，告诉助手在这个仓库里该遵守什么规则。"
    },
    {
      "name": ".github",
      "role": "CFG",
      "desc": "GitHub 仓库的自动化配置，包括 issue 模板、actions 和 CI workflows，让检查、测试和发布流程自动运行。"
    },
    {
      "name": ".pi",
      "role": "CFG",
      "desc": "Pi AI 助手的项目级配置，约束助手在这个仓库里的行为。"
    },
    {
      "name": "app",
      "role": "OTHER",
      "desc": "一个很薄的应用入口和少量配套文件，把核心库能力接成可运行的程序。"
    },
    {
      "name": "benches",
      "role": "TEST",
      "desc": "性能基准测试，用可重复的测量观察推理速度和资源占用是否变差。"
    },
    {
      "name": "ci",
      "role": "BUILD",
      "desc": "持续集成脚本，把构建、测试和打包步骤串起来，在提交后自动检查。"
    },
    {
      "name": "cmake",
      "role": "BUILD",
      "desc": "CMake 构建模块，描述如何编译、链接以及查找第三方依赖。"
    },
    {
      "name": "common",
      "role": "OTHER",
      "desc": "多个工具和示例共用的辅助代码，像公共工具箱，避免每个程序重复实现同样功能。"
    },
    {
      "name": "conversion",
      "role": "OTHER",
      "desc": "把不同来源的模型转换成项目可读的 GGUF 模型文件格式，并提供转换脚本。"
    },
    {
      "name": "docs",
      "role": "DOCS",
      "desc": "面向用户和开发者的说明文档，覆盖安装、后端、模型和多模态等主题。"
    },
    {
      "name": "examples",
      "role": "OTHER",
      "desc": "一组可运行的小例子，展示怎样用这个库做批处理、聊天、嵌入、训练等具体任务。"
    },
    {
      "name": "ggml",
      "role": "MODEL",
      "desc": "底层的张量（多维数组）计算库和后端适配层，像发动机，让模型运算能跑在 CPU、CUDA、Metal 等硬件上。"
    },
    {
      "name": "gguf-py",
      "role": "MODEL",
      "desc": "Python 侧的 GGUF 模型文件读写工具，帮助检查和转换模型元数据与权重。"
    },
    {
      "name": "grammars",
      "role": "MODEL",
      "desc": "约束模型输出的语法规则文件，像给生成内容加交通规则，减少跑偏格式。"
    },
    {
      "name": "include",
      "role": "OTHER",
      "desc": "对外公开的 C/C++ 头文件，像接口目录，让外部程序知道可以调用什么。"
    },
    {
      "name": "licenses",
      "role": "DOCS",
      "desc": "第三方依赖的许可证文本，说明哪些代码可以用、需要怎样署名。"
    },
    {
      "name": "media",
      "role": "DOCS",
      "desc": "README 和文档里用到的图片、图标等展示素材。"
    },
    {
      "name": "models",
      "role": "MODEL",
      "desc": "模型相关的模板和配置，帮助定义不同模型的输入输出格式与聊天模板。"
    },
    {
      "name": "pocs",
      "role": "OTHER",
      "desc": "小型概念验证代码，用来试验新想法，不保证稳定或完整。"
    },
    {
      "name": "requirements",
      "role": "CFG",
      "desc": "Python 依赖清单，告诉环境要安装哪些包和版本。"
    },
    {
      "name": "scripts",
      "role": "BUILD",
      "desc": "开发和发布用的自动化脚本，例如拉取模型、跑测试、处理平台相关事务。"
    },
    {
      "name": "skills",
      "role": "CFG",
      "desc": "给 AI 编码助手用的技能说明和操作手册，帮助它按项目习惯完成常见任务。"
    },
    {
      "name": "src",
      "role": "MODEL",
      "desc": "核心推理代码，负责加载模型、组织计算和生成文本，是产品的主心脏。"
    },
    {
      "name": "tests",
      "role": "TEST",
      "desc": "自动测试，验证核心、工具、解析器和快照行为没有坏掉。"
    },
    {
      "name": "tools",
      "role": "CTRL",
      "desc": "面向用户的命令行工具和服务，例如 server、cli、quantize、tokenize，直接操控模型能力。"
    },
    {
      "name": "ui",
      "role": "VIEW",
      "desc": "聊天界面及其前端组件，用户在这里输入问题并看到模型输出。"
    }
  ],
  "pattern": "HYBRID",
  "reasoning": "顶层一边按技术层放 src、include、common、ggml、tests，一边按使用场景放 tools、examples、ui、docs，所以是混合布局。",
  "first_file": "README.md"
}
```

## 2. Open each folder: Contract or junk drawer?

**src/ — 推理引擎，llama.cpp 的心脏。**
- purpose：实现模型加载、上下文管理、图构建、采样等 llama 专属推理逻辑。
- contract：只是团队起名；CMake 显式列文件，不会自动扫描 `src/` 下每个文件。
- open_first：`src/llama.cpp`，看公开的 `llama_*` 调用怎样落到 context、model 和采样流程；只看文件夹名猜不到它是 C API 的主实现。

从 llama 自己的推理层往下，接下来是负责矩阵运算和硬件后端的底座。

**ggml/ — 张量计算和硬件后端的电机房。**
- purpose：提供张量、计算图、量化和 CPU/GPU 后端，是 llama.cpp 下面的通用数学库。
- contract：CMake 子项目契约；根 `CMakeLists.txt` 用 `add_subdirectory(ggml)` 把它当独立 CMake 项目接入，后端开关也在这里决定。
- open_first：`ggml/src/ggml.c`，看 `ggml_tensor` 和基础算子；从外面只会看到 “ggml” 这个名字，猜不到它内部有完整后端体系。

底座之上，所有工具还要共用一套参数、聊天模板和下载逻辑。

**common/ — 所有工具共用的工具箱。**
- purpose：放命令行参数、聊天模板、JSON、HTTP、下载、日志、采样等共享 C++ 代码。
- contract：半契约；`common/CMakeLists.txt` 显式列文件，`common/parsers/sources.cmake` 负责聊天解析器清单，不是自动扫描。
- open_first：`common/chat.cpp`，看 Jinja 聊天模板怎样把对话拼成模型输入；`common` 这个名字太像杂物抽屉。

共用逻辑再往上，就是用户真正会敲的命令和 HTTP 接口。

**tools/ — 用户直接使用的命令行和服务器。**
- purpose：放 `cli`、`server`、`completion`、`bench`、`mtmd` 等面向用户的工具。
- contract：CMake 子目录契约；每个工具要在 `tools/CMakeLists.txt` 里被加入构建，不是放进去就自动变成命令。
- open_first：`tools/CMakeLists.txt`，先看仓库到底提供哪些工具；只看 `tools/` 猜不到哪些是主入口。

这些工具又被一个统一入口包成单个 `llama` 命令。

**app/ — 统一二进制 `llama` 的外壳。**
- purpose：把 CLI、server、bench、quantize 等实现链接起来，生成一个统一的 `llama` 可执行文件并分发子命令。
- contract：CMake target 契约；`app/CMakeLists.txt` 定义目标并输出名为 `llama`，还会用 `licenses/LICENSE-*` 生成许可证清单。
- open_first：`app/llama.cpp`，看子命令分发；从外面会以为 `app/` 装着全部应用逻辑，实际它只是薄外壳。

用户入口之后，模型进来之前先要经过 Python 转换器。

**conversion/ — Hugging Face 模型转 GGUF 的转换器。**
- purpose：用 Python 类把各种 Hugging Face 模型架构转换成 GGUF 格式。
- contract：Python 注册契约；模型类用 `@ModelBase.register` 注册，`conversion/__init__.py` 里的 `TEXT_MODEL_MAP` 把架构名映射到转换实现。
- open_first：`conversion/__init__.py`，看注册表和架构映射；从外面猜不到这是插件式、一个模型一个类的结构。

转换器写出的 GGUF 文件，由旁边那个独立 Python 包负责读写。

**gguf-py/ — GGUF 文件格式的 Python 读写库。**
- purpose：提供 `gguf` 包，负责读写 GGUF 的元数据和张量；GGUF 是 llama.cpp 使用的模型文件格式。
- contract：Python 包路径契约；`pyproject.toml` 里写的是 `gguf @ ./gguf-py`，代码里导入的是 `gguf`，包名和文件夹名不一样。
- open_first：`gguf-py/gguf/gguf_writer.py`，看元数据 KV 和张量怎样写进文件；只看 `gguf-py` 这个名字猜不到包内布局。

后端和转换都就绪后，浏览器里的聊天界面是另一条产品线。

**ui/ — 浏览器聊天界面。**
- purpose：放 Llama Chat 前端，构建后可嵌进 `llama-server` 给用户聊天用。
- contract：构建选项契约；`LLAMA_BUILD_UI`、`LLAMA_USE_PREBUILT_UI` 决定是否构建或使用预构建 UI，`.editorconfig` 对 `ui/**` 单独放宽格式规则。
- open_first：`ui/package.json`，看前端构建命令和依赖；从 `ui/` 这个名字看不出它是网页还是 C++ 界面。

界面之外，仓库用最小示例教外部调用者怎么接 API。

**examples/ — 可复制的最小示例。**
- purpose：放小体量示例程序，展示怎样用 llama.cpp API 做加载、生成、嵌入等事情。
- contract：CMake 示例契约；根 `CMakeLists.txt` 在 `LLAMA_BUILD_EXAMPLES` 打开时 `add_subdirectory(examples)`，每个示例还要自己注册。
- open_first：`examples/simple/simple.cpp`，先看最短的“加载模型再生成”路径；示例很多，从目录名猜不到该从哪个开始。

示例是稳定的小抄，`pocs/` 则是更实验性的验证。

**pocs/ — 实验性概念验证。**
- purpose：放 proof-of-concept 程序，验证想法但不像 examples 那样承诺稳定。
- contract：CMake 子目录契约；只在构建 examples 时一起接入，具体实验要在 `pocs/CMakeLists.txt` 里列出。
- open_first：`pocs/CMakeLists.txt`，先看哪些实验真的被接进构建；`pocs` 这个名字太泛，猜不到内容。

实验代码之外，公开头文件定义了外部能依赖的边界。

**include/ — 公开 C API 的门面。**
- purpose：放安装给外部调用者的公共头文件，核心是 `llama.h` 和 C++ 包装 `llama-cpp.h`。
- contract：安装契约；根 `CMakeLists.txt` 把 `include/llama.h`、`include/llama-cpp.h` 设为 `LLAMA_PUBLIC_HEADERS`，并随 `llama` 库安装。
- open_first：`include/llama.h`，看稳定 C API 和 ABI 边界；从文件夹名猜不到这里是外部项目真正依赖的接口。

公开 API 之下，第三方单头文件库被集中托管。

**vendor/ — 第三方单头文件库的集中地。**
- purpose：放 nlohmann JSON、cpp-httplib、miniaudio、stb、subprocess 等第三方代码。
- contract：CMake alias 契约；根构建用 `add_subdirectory(vendor)` 接入，`common` 等目标链接 `vendor::nlohmann`、`vendor::sheredom`、`cpp-httplib`。
- open_first：`vendor/CMakeLists.txt`，看这些第三方库被包装成哪些 target；从外面看 `vendor` 很像垃圾抽屉。

第三方库由构建系统接入，构建系统自己的模块在 `cmake/`。

**cmake/ — CMake 模块和打包模板。**
- purpose：放工具链文件、编译选项、安装包配置、许可证辅助等 CMake 模块。
- contract：CMake 模块路径契约；根 `CMakeLists.txt` 把 `cmake/` 加进 `CMAKE_MODULE_PATH`，然后 `include(git-vars)`、`include(common.cmake)` 等按名字找文件。
- open_first：`cmake/common.cmake`，看全局编译选项和辅助函数；从外面猜不到构建系统的共同约定藏在这里。

构建规则也支撑 CI；`ci/` 专门跑自托管硬件上的重活。

**ci/ — 自托管硬件上的重 CI 脚本。**
- purpose：跑 GPU、SYCL、MUSA 等 GitHub 托管机器不够用的重负载 CI。
- contract：不是自动触发；`.github/workflows` 或开发者手动调用 `ci/run.sh`，用 `GG_BUILD_*` 环境变量开关不同后端。
- open_first：`ci/run.sh`，看环境变量怎样切换构建矩阵；只看 `ci/` 会误以为这里就是 GitHub Actions 配置。

真正由 GitHub 自动触发的配置不在 `ci/`，而在 `.github/`。

**.github/ — GitHub 自动化的入口。**
- purpose：放 GitHub Actions workflows、issue 模板、仓库自动化配置。
- contract：平台契约；GitHub 会自动读取 `.github/workflows/*.yml`，文件名和位置都有意义。
- open_first：`.github/workflows/build.yml`，看主构建矩阵；从外面会把 `.github` 当成仓库元数据，忽略它实际驱动 CI。

GitHub Actions 之外，容器和开发环境脚本放在 `.devops/`。

**.devops/ — 容器和开发环境脚本。**
- purpose：放 Dockerfile、容器构建脚本、自托管 runner 相关环境配置。
- contract：不是自动；Docker workflow 或文档会显式引用这里的文件，名字只是团队约定。
- open_first：`.devops/cuda.Dockerfile`，看 CUDA 容器镜像怎样准备；从文件夹名猜不到具体支持哪些硬件环境。

容器脚本之外，日常辅助脚本集中在 `scripts/`。

**scripts/ — 仓库级辅助脚本。**
- purpose：放数据准备、模型检查、benchmark 对比、量化辅助等一次性或半自动脚本。
- contract：不是自动；开发者或 CI 按路径调用，`.editorconfig` 只对 `scripts/*.mk` 单独设置 tab 缩进。
- open_first：`scripts/get-wikitext-2.sh`，看脚本更像数据准备而不是构建步骤；`scripts` 这个名字太容易变成杂物抽屉。

辅助脚本之外，随仓库分发的模型数据主要是聊天模板。

**models/ — 聊天模板等模型相关数据。**
- purpose：放 `models/templates/*.jinja` 等模型侧数据，Jinja 是模板语言，用来把系统提示和用户消息拼成模型输入。
- contract：半契约；`models/templates/*.jinja` 按模型名被聊天模板逻辑读取，`.editorconfig` 对它们单独关闭格式约束。
- open_first：`models/templates/README.md`，先看模板命名规则；从 `models/` 这个名字猜不到这里主要是文本模板而不是权重。

模板决定对话怎么拼，语法文件决定输出能长什么样。

**grammars/ — GBNF 语法样例。**
- purpose：放 GBNF 语法样例，GBNF 是 llama.cpp 用来限制模型输出格式的语法。
- contract：只是数据标签；CLI、server 或示例按需读取，不会自动扫描整个目录。
- open_first：`grammars/README.md`，先看 GBNF 怎么写；从外面会以为 `grammars` 是解析器源码。

语法样例之外，还有更原始的提示词样例。

**prompts/ — 提示词样例。**
- purpose：放纯文本 prompt 样例，用来测试或演示模型输入格式。
- contract：半契约；`.pre-commit-config.yaml` 明确排除 `prompts/.*.txt`，说明这些文件是故意保留原样的数据。
- open_first：`prompts/llama-v2.txt`，看最原始的提示词格式；从 `prompts/` 猜不到它和聊天模板的分工。

给人读的说明放在 `docs/`。

**docs/ — 开发和使用文档。**
- purpose：放构建、Docker、Android、多 GPU、模型转换、发布流程等任务型文档。
- contract：只是文档标签；没有工具自动读取整个目录，靠 README 和文档之间的链接维护。
- open_first：`docs/build.md`，新同事第一件要会的事就是构建；从外面猜不到文档是按任务而不是按模块组织。

文档之外，仓库还要验证行为。

**tests/ — 单元测试和集成测试。**
- purpose：放 C++ 测试和 Python 测试，验证推理、采样、解析器等行为。
- contract：CTest 契约；根 `CMakeLists.txt` 在 `LLAMA_BUILD_TESTS` 下 `include(CTest)` 并 `add_subdirectory(tests)`，测试目标要在 `tests/CMakeLists.txt` 注册。
- open_first：`tests/CMakeLists.txt`，先看哪些测试被 CTest 接管；从 `tests/` 这个名字猜不到测试怎样注册和分组。

测试保证正确性，`benches/` 关心速度和稳定性。

**benches/ — 基准测试脚本。**
- purpose：放性能基准脚本，和 `tools/llama-bench` 这类 C++ benchmark 分工，更多是跑场景和记录结果。
- contract：只是脚本标签；不会被 CMake 自动接入，`.editorconfig` 对 `benches/**` 单独放宽格式。
- open_first：`benches/bench.py`，看基准怎样调用 server 或模型；从外面容易把它和 `tools/llama-bench` 混在一起。

最后剩下的是随二进制分发的法律文本。

**licenses/ — 第三方许可证文本。**
- purpose：放随项目分发的第三方许可证，保证二进制和源码合规。
- contract：CMake glob 契约；`app/CMakeLists.txt` 用 `file(GLOB ... "licenses/LICENSE-*")` 收集文件，所以文件名必须以 `LICENSE-` 开头。
- open_first：`licenses/LICENSE-json`，看命名怎样被构建系统抓取；从 `licenses/` 这个名字猜不到文件命名本身会影响生成结果。

## 3. Trace one ticket across every layer it touches

## Ticket：为 Maincoder 架构补齐 Hugging Face → GGUF 转换支持

用户结果：运行 `llama-convert-hf-to-gguf` 指向 Maincoder-1B 的 HF 目录时，能生成带 `general.architecture = maincoder` 且 `rope_dimension_count` 来自 `head_dim` 的 GGUF 文件。

1. `convert_hf_to_gguf.py` — 入口/CLI：读取模型目录、`config.json`、输出路径和量化参数，选择转换器并触发写出 GGUF。
2. `conversion/__init__.py` — 路由/注册表：把 HF 架构名 `MaincoderForCausalLM` 映射到 `maincoder` 转换模块。
3. `conversion/maincoder.py` — 业务逻辑：注册 `MaincoderModel`，设置 `MODEL_ARCH.MAINCODER`，并把 `head_dim` 写成 `rope_dimension_count`。
4. `gguf-py/gguf/constants.py` — 数据/常量层：新增 `MODEL_ARCH.MAINCODER`、架构名 `maincoder`，并声明它复用的 GGUF 张量集合。
5. `tests/test-convert-hf-to-gguf.py` — 测试：用最小 Maincoder 配置跑转换，断言输出 GGUF 的架构名和 RoPE 维度。
