# 目录结构与分层 — vLLM

> Lens：`ch17-folder-structure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：15 个（vllm/config/__init__.py, vllm/model_executor/layers/fused_moe/configs/README, vllm/model_executor/layers/quantization/utils/configs/README.md, vllm/transformers_utils/configs/__init__.py, vllm/transformers_utils/configs/speculators/__init__.py, .pre-commit-config.yaml, README.md, pyproject.toml…）

## 1. Read the root: Deduce the layout pattern

```json
{
  "folders": [
    {
      "name": ".agents",
      "role": "CFG",
      "desc": "AI 编码助手的技能说明和操作流程，帮助维护者按规范做代码审查、测试和内核调优。"
    },
    {
      "name": ".buildkite",
      "role": "BUILD",
      "desc": "持续集成流水线定义和脚本，自动执行构建、硬件测试和性能基准检查。"
    },
    {
      "name": ".claude",
      "role": "CFG",
      "desc": "Claude Code 的项目技能配置，和 .agents 中的技能内容对应，用来辅助日常开发。"
    },
    {
      "name": ".github",
      "role": "CFG",
      "desc": "GitHub 协作配置：Issue 模板和 Actions 工作流，负责自动检查与社区流程。"
    },
    {
      "name": "benchmarks",
      "role": "TEST",
      "desc": "性能基准测试和脚本，衡量不同模型、内核和硬件上的速度与吞吐。"
    },
    {
      "name": "cmake",
      "role": "BUILD",
      "desc": "CMake 构建脚本、外部项目和补丁，负责把 C++/CUDA 代码编译成可安装产物。"
    },
    {
      "name": "csrc",
      "role": "MODEL",
      "desc": "核心 C++/CUDA 算子源码，实现 attention、MoE、量化等推理计算，是引擎性能的关键部分。"
    },
    {
      "name": "docker",
      "role": "BUILD",
      "desc": "Docker 镜像构建文件、依赖包和启动入口，让用户能用容器运行服务。"
    },
    {
      "name": "docs",
      "role": "DOCS",
      "desc": "项目文档，覆盖安装、部署、设计、功能和模型支持。"
    },
    {
      "name": "examples",
      "role": "OTHER",
      "desc": "可运行的使用示例，展示离线推理、在线服务、分布式部署等场景。"
    },
    {
      "name": "recipes",
      "role": "CFG",
      "desc": "针对具体模型和平台的配置与启动配方，帮助用户复现推荐部署方式。"
    }
  ],
  "pattern": "LAYER",
  "reasoning": "根目录按技术角色和交付物分区（csrc、benchmarks、docs、examples、docker、cmake），而不是按聊天、批处理等产品功能分区，所以是 LAYER；更细的功能划分放在 csrc 内部。",
  "first_file": "README.md"
}
```

## 2. Open each folder: Contract or junk drawer?

**vllm/ — 引擎本体，代码的主心骨。**
- Purpose: 用户能启动模型服务、拿到流式输出，主要靠这个可安装的 Python 包；模型配置、量化和 kernel 调优表也都收在这里。
- Contract: 是 Python 打包/导入契约：`pyproject.toml` 只打包 `vllm*`，`vllm = "vllm.entrypoints.cli.main:main"` 把它注册成命令行入口；目录名一变，import 和安装都会坏。
- Open first: `vllm/config/__init__.py`，它把公开的 config 类集中导出，并用 `__all__` 明确“只暴露类和函数”；从外面看不会想到配置面有这么大。

看完引擎本体，下一站不是业务代码，而是保证每次提交都能被自动构建和测试的 CI（持续集成，提交后自动跑构建和测试）配置。

**`.buildkite/` — CI 流水线的总控台。**
- Purpose: 每次 PR（合并请求）能不能合并、哪些 GPU/CPU 测试要跑，靠这里的配置决定。
- Contract: 是 Buildkite/CI 工具契约：CI 会固定读取这个目录里的 YAML（一种配置文件格式）和 `job_dirs`；`ci_config.yaml` 还声明自动分片和“改到这些文件就跑全量”的规则。
- Open first: `.buildkite/ci_config.yaml`，它一眼给出 CI 的入口目录、自动分片开关和 `run_all_patterns`；新人很难从目录名猜到这些触发规则。

同样是配置，但 `.buildkite/` 管的是测试流水线，`.github/` 管的是 GitHub 侧的仓库自动化。

**`.github/` — GitHub 仓库自动化的接线盒。**
- Purpose: GitHub 上的自动任务、runner（跑任务的机器）和仓库规则，很多都从这里接入。
- Contract: 是 GitHub 工具契约：GitHub 固定在这个目录找 workflows 等配置；给出的 `scale-config.yml` 直接定义自托管 runner 的类型和规格。
- Open first: `.github/scale-config.yml`，它说明 CI 依赖 `linux.2xlarge` 这种 `c5.2xlarge` 临时机器；只看目录名不会知道机器类型和 `is_ephemeral` 设置。

配置看完了，最后从“怎么自动检查”换到“怎么量性能”，看 benchmark 区域。

**`benchmarks/` — 性能实验区。**
- Purpose: 想知道模型服务快不快、吞吐高不高、延迟稳不稳，相关脚本和说明放这里。
- Contract: 不是框架自动加载契约，Top-level 名字是团队选的；`benchmarks/__init__.py` 是空的，`pyproject.toml` 也只打包 `vllm*`，所以它更像靠文档维护的实验区，不是安装包的一部分。
- Open first: `benchmarks/README.md`，它直接说明这里曾放 benchmark 脚本，现在主要指向 CLI 文档；新人从目录名会以为这里全是可运行脚本，实际边界更松。

## 3. Trace one ticket across every layer it touches

## 我选的 ticket

**给 H200 上的 Mixtral 风格 MoE 增加 `fused_moe` 调优配置。**  
用户在新 GPU 上跑 MoE 模型时，vLLM 能按 batch 大小自动选中更合适的 kernel 参数，减少延迟、提高吞吐，而不需要改模型代码。

技术词先解释一下：`fused_moe` 是把多个“专家”网络的计算融合进一个 kernel 的 MoE 层；`E` 是专家数，`N` 是中间维度，`M` 是 batch/token 数。调优配置就是一张“不同 `M` 下用哪组 kernel 参数”的表。

## 按请求流动顺序的文件清单

- `vllm/model_executor/layers/fused_moe/layer.py` — 入口：MoE 层初始化时按当前设备、`E`、`N` 请求 kernel 配置。
- `vllm/model_executor/layers/fused_moe/config.py` — 解析：读取 JSON，按 `M` 找到最合适的配置；找不到时回退默认值。
- `vllm/model_executor/layers/fused_moe/configs/E=8,N=14336,device_name=NVIDIA_H200.json` — 数据：新增 `M → tuned config` 的映射表。
- `vllm/model_executor/layers/fused_moe/fused_moe.py` — 执行：把选中的配置传给 fused MoE kernel，产出计算结果。
- `benchmarks/kernels/benchmark_moe.py` — 后台/离线：复现调优 sweep，生成并验证上面这组 JSON。
- `vllm/model_executor/layers/fused_moe/configs/README` — 输出/文档：写明新文件的命名规则、生成方法和适用设备。
- `.buildkite/test_areas/kernels.yaml` — CI 门禁：把新增 kernel 测试挂到 Buildkite，满足 test tethering。
- `tests/kernels/test_fused_moe.py` — 测试：断言 H200 配置能被加载，kernel 输出与参考实现一致。
