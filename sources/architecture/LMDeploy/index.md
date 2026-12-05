# lmdeploy

_Lens: beginner-tutorial_

LMDeploy 是一个面向大模型推理与在线服务的工具库，提供 Python Pipeline、异步引擎、PyTorch/TurboMind 后端、调度与 KV 缓存管理以及 OpenAI 兼容服务。它把模型加载、请求预处理、批处理调度、注意力计算和服务化接口串成一条可扩展的推理链路。

## Architecture

```mermaid
flowchart TD
    A0["Pipeline"]
    A1["AsyncEngine"]
    A2["Engine"]
    A3["TurboMind"]
    A4["Scheduler"]
    A5["CacheEngine"]
    A6["OpsBackend"]
    A7["AttentionImpl"]
    A0 -- "将推理请求委托给" --> A1
    A1 -- "构建并驱动 PyTorch 后端" --> A2
    A1 -- "构建并驱动原生后端" --> A3
    A2 -- "创建并驱动调度器" --> A4
    A2 -- "协调 KV 缓存分配与搬运" --> A5
    A2 -- "通过其构建算子实现" --> A6
    A6 -- "构建注意力实现" --> A7
    A4 -- "提供分页块映射与注意力元数据" --> A7
    A7 -- "读写其管理的 KV cache 张量" --> A5
```

## Chapters

- [Pipeline](01_pipeline.md)
- [AsyncEngine](02_asyncengine.md)
- [Engine](03_engine.md)
- [TurboMind](04_turbomind.md)
- [Scheduler](05_scheduler.md)
- [CacheEngine](06_cacheengine.md)
- [OpsBackend](07_opsbackend.md)
- [AttentionImpl](08_attentionimpl.md)

## 源码地图（本次实际读取）

- lmdeploy/__init__.py — 包初始化与顶层导出定义。
- lmdeploy/cli/entrypoint.py — CLI 入口，解析并分发命令。
- lmdeploy/api.py — 高层 Python 推理 API 封装。
- lmdeploy/pipeline.py — 推理管线，组织模型加载与生成。
- lmdeploy/serve/openai/api_server.py — OpenAI 兼容 API 服务入口。
- lmdeploy/serve/core/async_engine.py — 异步推理引擎，调度请求与执行。
- lmdeploy/pytorch/engine/engine.py — PyTorch 后端推理引擎实现。
- lmdeploy/pytorch/paging/scheduler.py — 分页调度的请求与序列管理。
- lmdeploy/pytorch/engine/cache_engine/engine.py — KV 缓存引擎，管理缓存分配。
- lmdeploy/pytorch/backends/base.py — 后端抽象基类与接口定义。
- lmdeploy/pytorch/backends/cuda/op_backend.py — CUDA 算子后端实现。
- lmdeploy/pytorch/backends/attention.py — 注意力后端抽象与接口定义。
- lmdeploy/pytorch/backends/cuda/attention/default.py — CUDA 默认注意力实现。
- lmdeploy/pytorch/models/module_map.py — 模型模块映射与注册表。
- lmdeploy/pytorch/models/llama.py — LLaMA 模型结构实现。
- lmdeploy/turbomind/turbomind.py — TurboMind 后端 Python 封装。
- src/turbomind/engine/engine.h — TurboMind 引擎类接口声明。
- src/turbomind/models/language_model.h — 语言模型基类接口声明。
- src/turbomind/kernels/attention/attention.h — 注意力 kernel 接口声明。
- src/turbomind/kernels/gemm/gemm.h — GEMM kernel 接口声明。

## 如何继续读这个仓库

- 先按上面的章节顺序读，每章末尾的「面试视角」用来自测。
- 遇到 `path:line` 就打开对应源码，对照教材里的数据流。
- 用 `rg '<symbol>'` 追一个符号的调用链，比从头读目录更快。
- 想深入某个子系统时，从 index 的架构图挑节点，再回到该章。
