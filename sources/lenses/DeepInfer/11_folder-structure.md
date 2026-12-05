# 目录结构与分层 — DeepInfer

> Lens：`ch17-folder-structure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：15 个（Makefile, README.md, pyproject.toml, setup.py, deep_cluster/__init__.py, deepinfer/__init__.py, deepinfer/config.py, deepinfer/model_config_loader.py…）

## 1. Read the root: Deduce the layout pattern

{
  "folders": [
    {
      "name": "csrc",
      "role": "OTHER",
      "desc": "C++ 源码层，存放推理引擎的底层实现、计算图计时和工具代码，承担对性能敏感的工作。"
    },
    {
      "name": "deep_cluster",
      "role": "OTHER",
      "desc": "硬件与集群拓扑代码，负责识别可用硬件并整理多台机器、多块加速卡之间的连接关系。"
    },
    {
      "name": "deepinfer",
      "role": "OTHER",
      "desc": "项目的主 Python 包，包含程序入口、推理引擎、模型执行器、工作进程和分布式运行等核心代码。"
    },
    {
      "name": "doc",
      "role": "DOCS",
      "desc": "项目文档和配图，说明设计、使用方法和开发流程。"
    },
    {
      "name": "eval",
      "role": "TEST",
      "desc": "评测和基准测试代码，按 AIME、GPQA、HLE 等任务组织，用来衡量模型或系统表现。"
    },
    {
      "name": "examples",
      "role": "OTHER",
      "desc": "示例和演示代码，展示如何在不同场景使用项目，包括 sweep 和 yoco 等。"
    },
    {
      "name": "scripts",
      "role": "OTHER",
      "desc": "辅助脚本，用来准备环境、构建项目或执行日常维护任务。"
    },
    {
      "name": "tests",
      "role": "TEST",
      "desc": "自动化测试，按分布式、引擎、模型、ve 和 worker 等部分组织，用来防止改动破坏功能。"
    }
  ],
  "pattern": "LAYER",
  "reasoning": "顶层按 C++ 源码、Python 主包、文档、测试、示例和脚本等技术职责分层，而不是按业务功能拆分。",
  "first_file": "README.md"
}

## 2. Open each folder: Contract or junk drawer?

**deepinfer/ — 心脏，代码最多的一块。**
- Purpose: 这是让训练好的大模型真正回答问题的运行时：加载模型、读配置、跑 engine、暴露 entrypoints，并把 Hugging Face 的权重和分词器接进来。
- Contract: Python 包 + 编译扩展契约——`pyproject.toml` 收集 `deepinfer`/`deepinfer.*`，`setup.py` 编译 `deepinfer._C`，`deepinfer/__init__.py` 再按 `_so/<accelerator>-<arch>` 把平台相关的 `.so` 加进搜索路径；子目录名如 `engine/`、`entrypoints/` 是团队约定，不是框架魔法。
- Open first: `deepinfer/__init__.py`，因为它先告诉你导入期最反直觉的规则：这里禁止 `import torch` 或初始化 device，否则子进程会坏；同时它决定平台相关扩展从哪里加载。这些都不是从文件夹名能猜到的。

从推理运行时往外走，下一站不是模型，而是机器：同一套代码要跑在 NVIDIA 和 Ascend 上。

**deep_cluster/ — 机器的翻译层。**
- Purpose: 把“这是 NVIDIA 还是 Ascend、哪些设备可见、CPU/内存在哪个 NUMA 节点”这类机器差异收在一处，让上层推理代码不用到处写硬件判断。
- Contract: Python 包契约——`setup.py` 把 `deep_cluster.*` 一起打包，`__init__.py` 只 re-export 公共函数；没有框架会扫描这个目录，文件布局是团队自己定的。
- Open first: `deep_cluster/hardware/__init__.py`，因为它是硬件能力的公共菜单：`accelerator_kind`、`visible_devices`、`set_visible_devices` 等；`setup.py` 正是用 `accelerator_kind()` 决定编 CUDA 还是 NPU 扩展，这一点从 `deep_cluster/` 这个名字看不出来。

机器就绪后，最后从运行代码转到验证结果：怎么用公开基准证明这套推理是对的。

**eval/ — 用数据证明它跑得对。**
- Purpose: 离线跑 AIME 2026、HLE、GPQA Diamond 等基准：先生成模型答案，再单独打分，最后输出 Pass@1（单次生成答对的比率）等指标和可复查的原始输出。
- Contract: 团队约定，不是框架契约——一个 benchmark 一个目录（`aime/`、`hle/`、`gpqa/`），每个目录用 `run.sh` 串“生成 → 打分”两阶段；`pytest` 的 `testpaths` 是 `tests`，不会自动收集这里。
- Open first: `eval/score.py`（先看 `eval/README.md` 拿地图），因为它体现关键设计：打分读的是已经写好的 `raw_rank*.jsonl`，所以换 judge 或重算指标不用重跑模型；`eval/` 这个名字本身不会告诉你生成和打分是分开的。

## 3. Trace one ticket across every layer it touches

我选的 ticket：**修复 `DEEPINFER_ACCELERATOR` 非法值被静默当成 `nvidia` 的问题，让构建和导入在启动时按同一套规则选择扩展。**

用户影响：在 Ascend 机器上，如果环境变量拼错或探测失败，`import deepinfer` 可能去加载 NVIDIA 的 `_so`，真实错误被推到很深的 import 链里；这个 ticket 让错误在入口立刻出现，并提示合法值。

- `deepinfer/__init__.py` — 运行时入口：`import deepinfer` 时解析平台标签；显式非法 `DEEPINFER_ACCELERATOR` 直接抛错，只有未设置且探测失败才回退默认值。
- `deepinfer/environ.py` — 环境变量 handler：集中读取并规范化 `DEEPINFER_ACCELERATOR`，区分“未设置”和“非法值”。
- `deep_cluster/hardware/__init__.py` — 硬件逻辑公共 API：导出统一的加速器规范化函数，供运行时导入和构建脚本共用。
- `deep_cluster/hardware/device.py` — 硬件逻辑实现：统一 `nvidia`/`ascend` 探测与校验，非法值或未知平台抛出可读异常。
- `setup.py` — 构建入口复用同一逻辑：用统一校验结果选择 `NpuExtension` 或 `CUDAExtension`，不再把非法值当成 NVIDIA。
- `README.md` — 文档输出：说明合法值、未设置时的自动探测行为，以及非法值会 fail fast。
- `tests/test_import_platform_tag.py` — 测试运行时入口：显式 `nvidia`/`ascend` 选对 `_so` 目录，非法值立即报错，未设置时走探测。
- `tests/test_environ.py` — 测试环境变量解析：保留未设置状态，拒绝非法值。
- `tests/hardware/test_accelerator_kind.py` — 测试硬件探测与规范化：只返回受支持平台，未知平台报错。
- `tests/test_setup_accelerator.py` — 测试构建分支与运行分支选择一致：同一环境变量在 `setup.py` 和 `deepinfer` 中得到相同平台。
