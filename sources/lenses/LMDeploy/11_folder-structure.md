# 目录结构与分层 — LMDeploy

> Lens：`ch17-folder-structure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：15 个（autotest/configs/README.md, lmdeploy/hf_configs/__init__.py, lmdeploy/pytorch/configurations/__init__.py, .pre-commit-config.yaml, CMakeLists.txt, README.md, README_ja.md, README_zh-CN.md…）

## 1. Read the root: Deduce the layout pattern

```json
{
  "folders": [
    {
      "name": ".claude",
      "role": "CFG",
      "desc": "给 AI 助手用的项目配置和技能说明，帮助它按项目约定执行任务。"
    },
    {
      "name": ".github",
      "role": "BUILD",
      "desc": "GitHub 的协作与自动化配置，包括 issue 模板、持续集成脚本和工作流。"
    },
    {
      "name": "autotest",
      "role": "TEST",
      "desc": "面向真实模型和接口的自动化测试及配置，按模型厂商和接口类型组织。"
    },
    {
      "name": "benchmark",
      "role": "TEST",
      "desc": "性能基准测试脚本和数据，用来比较推理速度、吞吐等指标。"
    },
    {
      "name": "builder",
      "role": "BUILD",
      "desc": "构建 wheel 包、镜像等发布产物的脚本和配置。"
    },
    {
      "name": "cmake",
      "role": "BUILD",
      "desc": "CMake 构建模块，负责 C++/CUDA 部分的编译配置。"
    },
    {
      "name": "docker",
      "role": "BUILD",
      "desc": "Docker 镜像和容器构建相关文件，用于打包运行环境。"
    },
    {
      "name": "docs",
      "role": "DOCS",
      "desc": "英文和中文文档，覆盖安装、推理、量化、服务化和支持的模型。"
    },
    {
      "name": "eval",
      "role": "TEST",
      "desc": "模型效果评测脚本和配置，用于检查准确率等质量指标。"
    },
    {
      "name": "examples",
      "role": "OTHER",
      "desc": "示例代码，展示如何在应用里调用决策、轻量版等能力。"
    },
    {
      "name": "k8s",
      "role": "CFG",
      "desc": "Kubernetes 部署清单，用于在集群中配置和启动服务。"
    },
    {
      "name": "lmdeploy",
      "role": "MODEL",
      "desc": "主要的 Python 包，包含推理引擎、模型后端、服务接口、命令行和轻量版实现。"
    },
    {
      "name": "requirements",
      "role": "CFG",
      "desc": "不同环境或功能的 Python 依赖清单。"
    },
    {
      "name": "resources",
      "role": "OTHER",
      "desc": "静态资源文件，供项目运行或示例使用。"
    },
    {
      "name": "scripts",
      "role": "OTHER",
      "desc": "项目维护和开发用的小脚本，不是主运行代码。"
    },
    {
      "name": "src",
      "role": "MODEL",
      "desc": "C++/CUDA 源码，主要是 TurboMind 推理引擎的底层实现。"
    },
    {
      "name": "tests",
      "role": "TEST",
      "desc": "单元测试和集成测试，目录结构大体对应 `lmdeploy/` 里的代码模块。"
    },
    {
      "name": "tools",
      "role": "OTHER",
      "desc": "辅助工具，例如 Ascend 相关的工具脚本。"
    }
  ],
  "pattern": "LAYER",
  "reasoning": "顶层按源码、测试、文档、构建和依赖等技术职责分区，而不是按业务功能分区，因此是层次式布局。",
  "first_file": "README.md"
}
```

## 2. Open each folder: Contract or junk drawer?

> 跳过：该 prompt 需要具体 bug/ticket 占位符。


## 3. Trace one ticket across every layer it touches

> 跳过：该 prompt 需要具体 bug/ticket 占位符。

