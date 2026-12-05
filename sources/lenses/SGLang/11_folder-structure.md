# 目录结构与分层 — SGLang

> Lens：`ch17-folder-structure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：15 个（python/sglang/kernels/ops/gemm/configs/README.md, python/sglang/multimodal_gen/configs/__init__.py, python/sglang/multimodal_gen/configs/models/__init__.py, python/sglang/multimodal_gen/configs/models/bridges/__init__.py, python/sglang/multimodal_gen/configs/models/decoders/__init__.py, python/sglang/multimodal_gen/configs/models/dits/__init__.py, python/sglang/multimodal_gen/configs/models/encoders/__init__.py, python/sglang/multimodal_gen/configs/models/upsamplers/__init__.py…）

## 1. Read the root: Deduce the layout pattern

```json
{
  "folders": [
    {
      "name": ".agents",
      "role": "OTHER",
      "desc": "给 AI 编码代理使用的技能说明和工作流程，按任务拆成多个 skill，帮助代理在本仓库中完成开发操作。"
    },
    {
      "name": ".claude",
      "role": "CFG",
      "desc": "Claude 编码助手的规则和技能配置，规定代理在本仓库中应遵循的工作方式。"
    },
    {
      "name": ".devcontainer",
      "role": "CFG",
      "desc": "开发容器配置，让团队成员用一致的容器环境启动开发工作。"
    },
    {
      "name": ".github",
      "role": "BUILD",
      "desc": "GitHub Actions 工作流、Issue 模板、脚本和检查项，负责 CI/CD 与协作自动化。"
    },
    {
      "name": "assets",
      "role": "OTHER",
      "desc": "文档和展示用的图片、logo 等静态资源。"
    },
    {
      "name": "benchmark",
      "role": "TEST",
      "desc": "性能基准和评测脚本，用来测量模型、内核和运行时在不同场景下的速度与资源使用。"
    },
    {
      "name": "docker",
      "role": "BUILD",
      "desc": "Docker 镜像和部署配置，把服务打包成可运行的容器。"
    },
    {
      "name": "docs",
      "role": "DOCS",
      "desc": "教程、指南、参考文档和文档站点源码，是用户与开发者了解项目的主要入口。"
    },
    {
      "name": "examples",
      "role": "OTHER",
      "desc": "可直接运行的示例代码，展示如何使用不同前端、运行时和功能。"
    },
    {
      "name": "proto",
      "role": "OTHER",
      "desc": "Protocol Buffers 接口定义，规定服务之间或不同语言之间交换数据的格式。"
    },
    {
      "name": "python",
      "role": "CTRL",
      "desc": "主要 Python 实现，承载用户实际运行的模型服务、内核、命令行、多模态和测试代码。"
    },
    {
      "name": "rust",
      "role": "CTRL",
      "desc": "Rust 组件和 crate，提供 API 类型、gRPC、benchmark 等高性能或系统层能力。"
    }
  ],
  "pattern": "MONOREPO",
  "reasoning": "根目录按语言和交付物（python、rust、proto、docs、docker、benchmark 等）并列组织，像把多个可独立构建的组件放在同一仓库里，而不是按单一业务功能或 MVC 分层。",
  "first_file": "README.md"
}
```

## 2. Open each folder: Contract or junk drawer?

按 `python/sglang/` 下的顶层目录逛：先看运行时心脏，再看多模态产品配置，最后看底层性能调优。

**srt/ — 运行时心脏，先看这里。**
- Purpose: 让模型真正跑起来并对外服务，负责加载模型、调度请求、管理缓存并把结果返回给用户；“能问、能答、不卡”主要靠它。
- Contract: 主要是 Python 包契约——`__init__.py` 让 `sglang.srt.configs` 可以被 import；它不是路由器那种“放文件就自动注册”的框架契约，`srt` 是团队给核心运行时的命名。
- Open first: `python/sglang/srt/configs/__init__.py`（本次样本里唯一可见文件）。它空着反而有信息量：说明 `configs` 只是包边界，别把空目录当配置中心；先确认命名空间，再去找真正的运行时逻辑。

看完“怎么服务”，下一站是“生成什么”：从文本请求转到图片、视频、音频这些多模态产物。

**multimodal_gen/ — 多模态生成的产品配置层。**
- Purpose: 把扩散模型、编码器、VAE 等部件和采样参数组织成可复用的生成流水线，让用户能按模型和任务选择出图、出视频或出音频的配置。
- Contract: Python 包加公开导出约定——各层 `__init__.py` 用 `__all__`（公开导出清单）决定哪些配置类能被上层 import；`models`、`pipeline_configs`、`sample` 这些子目录是团队分类，不是框架自动扫描。
- Open first: `python/sglang/multimodal_gen/configs/models/__init__.py`。它先把多模态模型拆成 `ModelConfig`、`DiTConfig`（扩散 Transformer 主干）、`VAEConfig`（把潜变量还原成图像/视频的解码器）、`EncoderConfig`（把文字/图片变成向量的编码器）四类部件；先看这个骨架，后面 Flux、Wan、Hunyuan 等一长串名字才不会变成一锅粥。

最后往底层走：上面关心“生成什么、怎么服务”，这一层关心“矩阵乘怎么跑得快”。

**kernels/ — GPU 性能调优的底层工具箱。**
- Purpose: 放 GPU 核函数及其调优配置，让矩阵乘法这类重活跑得更快；用户侧感知就是同样硬件下生成/推理更快、更省。
- Contract: 有明确的文件名契约——配置加载器会按 `N={N},K={K},device_name=...,dtype=...,block_shape=...json` 找文件，JSON 里按 token 数映射 tile（分块）参数，`null` 表示回退到 CUTLASS（NVIDIA 的矩阵乘模板库）；这不是随手起的名字。
- Open first: `python/sglang/kernels/ops/gemm/configs/README.md`。它把命名格式、`null` 回退和“缺文件/缺 shape 走默认路径”讲清楚；不看它，光看一堆 JSON 文件名根本猜不到规则。

## 3. Trace one ticket across every layer it touches

我选的 ticket：**给 H100 上 `N=4096,K=4096` 的 per-token/per-channel W8A8 FP8 矩阵乘补一张 `triton_scaled_mm` 调优表；小 M 用 Triton tile，M=512 写 `null` 明确回退 CUTLASS。** 用户侧收益：这个形状的 FP8 线性层在常见 batch 下更快，同时不会误用慢配置。

- `python/sglang/kernels/ops/gemm/fp8_kernel.py` — 入口/处理器：`triton_scaled_mm` 调用 `get_w8a8_channelwise_fp8_configs` 读取配置；有 tile 就启动 Triton，`null` 或缺失就回退 CUTLASS。
- `python/sglang/kernels/ops/gemm/configs/N=4096,K=4096,device_name=NVIDIA_H100_80GB_HBM3,dtype=fp8_w8a8_channelwise.json` — 数据层：新增 M→tile 表（`BLOCK_SIZE_M/N/K`、`num_warps`、`num_stages`），并保留 M=512 的 `null` 回退点。
- `python/sglang/kernels/ops/gemm/configs/README.md` — 文档/输出：补充这个新配置的命名、body 和 `null` 语义示例，方便后续调参。
- `test/srt/kernels/test_fp8_kernel.py` — 测试：断言 loader 能按 N/K/device 找到新表，M=64 返回预期 tile，M=512 返回 `None` 并走 CUTLASS 回退。

没有独立后台任务；kernel 启动后直接产出结果张量。
