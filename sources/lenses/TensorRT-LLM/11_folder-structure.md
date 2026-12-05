# 目录结构与分层 — TensorRT-LLM

> Lens：`ch17-folder-structure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：15 个（jenkins/config/maintenance_stages.txt, cpp/tensorrt_llm/runtime/locality_domain/localityDomainResourceConfig.h, skills/trtllm-serve-config-guide/evals/files/trtllm-mini/README.txt, tensorrt_llm/_torch/configs/__init__.py, tensorrt_llm/_torch/locality_domain/__init__.py, tensorrt_llm/_torch/moe/kernels/cutedsl_megamoe/communication/nvlink_domain/__init__.py, .cmake-format.json, .editorconfig…）

## 1. Read the root: Deduce the layout pattern

```json
{
  "folders": [
    {
      "name": ".agents",
      "role": "OTHER",
      "desc": "存放 AI 编码代理的技能定义和工作流说明，帮助自动化代理按项目约定执行任务。"
    },
    {
      "name": ".claude",
      "role": "OTHER",
      "desc": "Claude 编码代理的技能、代理测试和配置，用于辅助维护团队处理开发任务。"
    },
    {
      "name": ".codex",
      "role": "OTHER",
      "desc": "Codex 代理的技能与配置，供自动化编码助手使用。"
    },
    {
      "name": ".devcontainer",
      "role": "CFG",
      "desc": "开发容器配置，让新成员能复现一致的本地开发环境。"
    },
    {
      "name": ".github",
      "role": "BUILD",
      "desc": "GitHub Actions、issue 模板和仓库自动化，支撑 PR 检查与协作流程。"
    },
    {
      "name": "agent-flow",
      "role": "CTRL",
      "desc": "代理工作流编排工具，包含后端、作业、工作流和测试，用于把多步骤代理任务自动跑起来。"
    },
    {
      "name": "cpp",
      "role": "MODEL",
      "desc": "C++ 核心实现，包含 CUDA 内核、运行时、执行器和测试，是高性能推理的底层代码。"
    },
    {
      "name": "docker",
      "role": "BUILD",
      "desc": "Docker 镜像与容器构建文件，用于打包和部署推理环境。"
    },
    {
      "name": "docs",
      "role": "DOCS",
      "desc": "项目文档源文件，面向用户和开发者说明安装、部署、功能和使用方法。"
    },
    {
      "name": "enroot",
      "role": "BUILD",
      "desc": "Enroot 容器运行配置，用于在集群环境里启动训练或推理容器。"
    },
    {
      "name": "examples",
      "role": "OTHER",
      "desc": "可运行示例与配置，展示如何服务、量化、评测和部署模型。"
    },
    {
      "name": "jenkins",
      "role": "BUILD",
      "desc": "Jenkins CI 脚本和配置，用于自动化测试、构建与性能流水线。"
    },
    {
      "name": "scripts",
      "role": "BUILD",
      "desc": "仓库辅助脚本，用于归因扫描、构建、发布和评测等日常自动化。"
    },
    {
      "name": "security_scanning",
      "role": "TEST",
      "desc": "安全扫描配置与示例，用于检查依赖、代码和流水线中的风险。"
    },
    {
      "name": "skills",
      "role": "OTHER",
      "desc": "可复用代理技能资料，当前包含 TensorRT-LLM 服务配置指南及评测样例。"
    },
    {
      "name": "tensorrt_llm",
      "role": "MODEL",
      "desc": "Python 包主体，包含 PyTorch 模型、算子、分布式、KV cache 和运行时接口，是用户调用库的主要入口。"
    }
  ],
  "pattern": "LAYER",
  "reasoning": "根目录先按技术职责和交付物分块：两套源码树、文档、示例、容器/CI、安全与代理配置，而不是按模型、服务、量化等业务功能分块。",
  "first_file": "README.md"
}
```

## 2. Open each folder: Contract or junk drawer?

**`tensorrt_llm/` — 心脏，用户 import 的那个包。**
- 目的：用户 `pip install tensorrt_llm` 之后，代码里 `import tensorrt_llm` 拿到的就是它；模型配置、PyTorch 执行路径、显存和流的管理都在这里，决定模型能不能跑起来、跑得多快。
- 契约：Python 包契约——目录名就是 import 路径，`__init__.py` 决定包初始化时执行什么，`__all__` 决定哪些名字算公开 API；改名会直接破坏用户的 import。
- 先打开：`tensorrt_llm/_torch/configs/__init__.py`。它会把 TRT-LLM 自己支持的模型配置“补注册”进 Hugging Face `transformers` 的 `CONFIG_MAPPING`，还专门覆盖 `nemotron_h` 来绕开上游的 `KeyError: '-'`；从包名完全看不出这层兼容垫片。

*Python 包只是外壳；再往下看，真正在 GPU 上干活的是 `cpp/` 里的原生代码。*

**`cpp/` — 引擎室，编译成机器码的重活。**
- 目的：用户感受到的吞吐和延迟，很大一部分由这层决定：Python 层调用的 CUDA kernel、attention、runtime 都在这里，最终编成 `.so` 给 wheel 用。
- 契约：CMake 构建契约——`CMakeLists.txt` 决定哪些源文件参与编译，头文件里的 `#pragma once`、命名空间和导出符号是给 C++ 调用方的接口，不是随手放的。
- 先打开：`cpp/tensorrt_llm/runtime/locality_domain/localityDomainResourceConfig.h`。它只在 `CUDA_VERSION >= 13040` 时启用 `CU_DEV_SM_RESOURCE_GROUP_PARAMS`，用 SM resource group 把 GPU 切成两个 locality domain；这种硬件和 CUDA 版本门槛，从 `cpp/` 这个名字根本猜不到。

*原生代码不是凭空来的；`3rdparty/` 管的是这些依赖从哪来、锁在哪个版本。*

**`3rdparty/` — 仓库的采购与库存。**
- 目的：用户拿到的是一个能复现的构建——每个 C++/Python 第三方依赖锁在哪个 commit、要不要打补丁、怎么加速重复 clone，都由这里记录。
- 契约：CMake `FetchContent` 契约——`3rdparty/CMakeLists.txt` 会读 `fetch_content.json`，按里面的 `name`、`git_repository`、`git_tag` 去下载；字段缺失或版本对不上，构建会直接报错（比如 MSA 和 CUTLASS 的版本校验）。
- 先打开：`3rdparty/fetch_content.json`。所有依赖的版本固定项都在这一处；`CMakeLists.txt` 只是执行者，改版本应该先看清单。

*依赖装好后，用户最先接触的是能直接跑的样例——`examples/`。*

**`examples/` — 可以直接借鉴的配置集。**
- 目的：新用户不用从零写代码——跑推理、起服务、挑 benchmark 参数，都能从这里找一份能跑的样例或调好的配置。
- 契约：一半是标签，一半是工具契约——`examples/configs/database/` 和 `curated/` 下的 `lookup.yaml` 被配置查找工具按固定名字使用，不只是命名上的约定；其他子目录更多是团队约定。
- 先打开：`examples/configs/database/lookup.yaml`。它像目录一样把 benchmark 调好的配方索引起来，告诉你哪个模型配哪份 config；从 `examples/` 这个名字猜不到入口是一份 YAML 索引。

*样例跑通后要查细节，就进 `docs/` 这本说明书。*

**`docs/` — 给人看的说明书。**
- 目的：用户和开发者查部署步骤、模型支持、开发指南都从这里开始，最终生成 NVIDIA 官网上的文档站。
- 契约：Sphinx 契约——`docs/source/conf.py` 配置构建和扩展，`source/` 下的目录结构决定页面 URL 和导航；不是随手放的 Markdown。
- 先打开：`docs/source/conf.py`。它列出文档构建用到的扩展和选项，能看出一个 `.md` 文件是怎么变成网站的；只看 `docs/` 目录名不会知道构建入口在这里。

*文档讲的是人怎么用；`scripts/` 讲的是机器怎么构建和检查。*

**`scripts/` — 开发者的工具箱。**
- 目的：维护者不用手敲一长串命令——构建 wheel（Python 安装包）、打包、检查测试列表这些重复劳动都脚本化，本地和 CI 用同一条命令做同一件事。
- 契约：主要是标签——没有框架强制目录结构，靠人和 CI 按文件名调用；但 `scripts/build_wheel.py` 这类入口是事实上的契约，`setup.py` 和 CI 都会引用它。
- 先打开：`scripts/build_wheel.py`。它是构建 wheel 的总入口，负责编译、收集 native 库、准备 `ATTRIBUTIONS.md`；从 `scripts/` 这个名字看不出哪个脚本是主入口。

*脚本在本地手动跑；`jenkins/` 把它们串成 CI 流水线。*

**`jenkins/` — CI 流水线的控制面板。**
- 目的：用户提交 PR 后，哪些测试阶段要跑、哪些因为机器维护要跳过，都在这里改；它决定一次提交会被怎样检查。
- 契约：工具契约——Jenkins 读 job 配置；`config/maintenance_stages.txt` 是自定义文本格式，被 CI 脚本按行解析：第一行非注释内容是 `Reason:`，后面每行是 stage 名或 `*` 通配符。
- 先打开：`jenkins/config/maintenance_stages.txt`。它用注释和通配符维护跳过列表，当前例子是跳过已退役的 `H100_PCIe-PyTorch-Perf-1`；从 `jenkins/` 这个名字完全看不出 CI 维护是靠一个手写文本文件。

*CI 管代码质量；`skills/` 管的是让 AI 也按团队的方式干活。*

**`skills/` — 给 AI 的操作手册。**
- 目的：维护者不用把团队规矩反复讲给 AI——专家工作流被写成 markdown，Claude Code 按步骤执行；发布到 NVIDIA skills 目录后，其他团队也能复用。
- 契约：目录契约——每个 skill 是 `skills/<name>/` 下的一包文件，NVSkills CI 只在这个位置校验和签名；`.claude/skills/<name>` 是指向这里的符号链接（快捷方式），所以 Claude Code 仍能发现它。
- 先打开：`skills/trtllm-serve-config-guide/evals/files/trtllm-mini/README.txt`。它说明这个 skill 自带一个裁剪过的迷你仓库做评测，只保留 `examples/configs/` 和 `docs/source/` 的一小部分；从外面看不出 skill 还要维护测试夹具。

*`skills/` 是对外发布的 AI 工作流；`.claude/` 是 Claude Code 在本地加载它们的配置。*

**`.claude/` — Claude Code 的本地接入点。**
- 目的：维护者用 Claude Code 辅助开发时，不用每次重复讲团队规矩——本地 skills 和 sub-agents（子代理）在这里登记。
- 契约：工具契约——Claude Code 启动时按约定扫描 `.claude/skills/` 和 `.claude/agents/`，不需要手动注册；放错目录就不会被加载。
- 先打开：`.claude/README.md`。它解释 skills 和 agents 的区别、命名前缀规则，以及为什么发布版 skill 放在 `skills/` 而这里用符号链接接进来；只看目录名不会知道这套加载约定。

*Claude Code 之外还有 Codex；`.codex/` 是它的多 agent 配置。*

**`.codex/` — Codex 的多 agent 开关。**
- 目的：维护者可以把审查 onboarding 进度这类任务并行交给 Codex，同时用配置限制线程数和嵌套深度，避免开太多 agent 失控。
- 契约：工具契约——Codex 读 `.codex/config.toml`，再按 `config_file` 指向去加载 `agents/*.toml`；文件名和字段名都是工具认的，不是团队随便起的。
- 先打开：`.codex/config.toml`。它只有几行，但能一眼看到 `multi_agent = true`、`max_threads = 6`、`max_depth = 1`，以及 `onboard_update_reviewer` 这个 agent 的入口；从 `.codex/` 这个名字猜不到具体默认值。

## 3. Trace one ticket across every layer it touches

# 选定 ticket

**Ticket：为 DeepSeek-V4.1 复合多模态 checkpoint 增加 `AutoConfig` / `AutoTokenizer` 注册，让 `trust_remote_code=False` 时也能加载。**

用户价值：用户拿到 DeepSeek-V4.1 checkpoint 后，不需要信任并执行远端自定义代码，就能启动服务、加载 tokenizer；纯文本 checkpoint 和 text+vision 复合 checkpoint 都能选中正确配置。

请求流：`AutoConfig.from_pretrained` → 配置注册钩子 → 配置类解析 → 配置加载器选择复合/文本配置 → 模型架构注册 → 模型主体与权重映射 → 测试。

1. `tensorrt_llm/_torch/configs/__init__.py` — 在 transformers 的 `CONFIG_MAPPING` 中补注册 `deepseek_v41`、`deepseek_v41_text`、`deepseek_v41_vision`，并维护 import 与 `__all__`。
2. `tensorrt_llm/_torch/configs/deepseek_v41.py` — 定义并解析 `DeepseekV41Config`、`DeepseekV41TextConfig`、`DeepseekV41VisionConfig`，承载 V4.1 新字段。
3. `tensorrt_llm/_torch/pyexecutor/config_utils.py` — `load_pretrained_config` 根据 checkpoint 是否带 text+vision 子配置，保留复合配置或降级为文本配置。
4. `tensorrt_llm/_torch/models/__init__.py` — 把 DeepSeek-V4.1 的模型架构注册进模型工厂/架构映射，让 loader 能找到实现类。
5. `tensorrt_llm/_torch/models/modeling_deepseek_v41.py` — 模型主体读取新 config 的 `compress_ratios`、FP8 block、router bias、Engram 等字段并搭建网络。
6. `tensorrt_llm/_torch/models/checkpoints/hf/config_loader.py` — 让 HF config loader 走注册后的 `AutoConfig`，正确处理 text/vision 子配置。
7. `tensorrt_llm/_torch/models/checkpoints/hf/weight_mapper.py` — 把 DeepSeek-V4.1 HF 权重名映射到 TRT-LLM 参数名，覆盖新增或改名字段。
8. `tests/unittest/_torch/configs/test_deepseek_v41_config.py` — 断言三种 `model_type` 能注册/解析，且 transformers 已自带时不覆盖原生类。
9. `tests/unittest/_torch/pyexecutor/test_config_utils.py` — 断言 composite checkpoint 和 text-only checkpoint 分别得到预期配置。
10. `tests/integration/test_deepseek_v41.py` — 用最小 checkpoint/tokenizer 端到端加载并跑一次生成，确认 `trust_remote_code=False`。

说明：第 4、6、7、8、9、10 项在爬取片段里未直接给出，是按 `__init__.py` 的 import 和注释里提到的 `pyexecutor.config_utils.load_pretrained_config` 依赖链推断的实际落点；落地时以仓库中同名或同职责文件为准。
