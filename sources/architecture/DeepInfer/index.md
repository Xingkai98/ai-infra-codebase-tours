# DeepInfer

_Lens: beginner-tutorial_

DeepInfer 是一个基于 vLLM 改进的高性能 LLM 推理引擎，专为 DeepSeek 模型优化，支持离线批量推理、连续批处理和高效 KV cache 管理。
它通过分层抽象（入口、引擎、调度、执行）实现高吞吐与低延迟的生成服务。

## Architecture

```mermaid
flowchart TD
    A0["LLM"]
    A1["LLMEngine"]
    A2["Sequence"]
    A3["Scheduler"]
    A4["BlockManager"]
    A5["Worker"]
    A6["ModelRunner"]
    A7["InputMetadata"]
    A0 -- "封装并委托推理" --> A1
    A1 -- "调用以调度请求" --> A3
    A1 -- "驱动执行模型步" --> A5
    A1 -- "创建并管理请求生命周期" --> A2
    A3 -- "选择并调度请求" --> A2
    A3 -- "申请分配与回收 KV cache 块" --> A4
    A4 -- "为请求分配与回收 KV cache 块" --> A2
    A5 -- "委托执行模型前向与采样" --> A6
    A6 -- "读取请求状态以准备模型输入" --> A2
    A6 -- "构造并传递模型输入元数据" --> A7
```

## Chapters

- [LLM](01_llm.md)
- [LLMEngine](02_llmengine.md)
- [Sequence](03_sequence.md)
- [Scheduler](04_scheduler.md)
- [BlockManager](05_blockmanager.md)
- [Worker](06_worker.md)
- [ModelRunner](07_modelrunner.md)
- [InputMetadata](08_inputmetadata.md)

## 源码地图（本次实际读取）

- deepinfer/entrypoints/llm.py — LLM 推理服务入口，提供对外接口。
- deepinfer/engine/llm_engine.py — LLM 引擎核心，协调推理流程。
- csrc/pybind.cpp — C++ 核心与 Python 的 pybind 绑定。
- csrc/engine/scheduler.hpp — 调度器声明，管理序列调度。
- csrc/engine/sequence.hpp — 序列对象与状态定义。
- csrc/engine/input_metadata/prepare_tensor_input.hpp — 准备模型张量输入的辅助声明。
- deepinfer/worker/worker.py — 工作进程入口，执行引擎下发任务。
- deepinfer/worker/model_runner.py — 执行模型前向并生成结果。
- deepinfer/worker/cache_engine.py — 管理 KV 缓存分配与复用。
- deepinfer/config.py — 定义运行时与模型配置。
- deepinfer/model_executor/model_loader.py — 加载模型权重与结构。
- deepinfer/model_executor/models/deepseek.py — DeepSeek 模型实现。
- deepinfer/model_executor/models/deepseek_vl.py — DeepSeek 视觉语言模型实现。
- deepinfer/model_executor/models/decoder_layer.py — Transformer 解码层实现。
- deepinfer/model_executor/models/v4_modules/attn.py — V4 模块中的注意力实现。
- deepinfer/model_executor/models/v4_modules/mlp.py — V4 模块中的 MLP 实现。
- deepinfer/model_executor/input_metadata/input_metadata.py — 封装模型输入元数据。
- deepinfer/model_executor/parallel_utils/parallel_state.py — 维护分布式并行通信组状态。
- deepinfer/model_executor/eplb/__init__.py — EPLB 包初始化入口；具体功能待核。
- deepinfer/model_executor/layers/sampler.py — 从 logits 采样生成 token。
- deepinfer/model_executor/layers/tilelang_ops/ops.py — TileLang 算子封装与注册。
- deepinfer/model_executor/layers/tilelang_ops/cuda/fused_transform.py — CUDA 融合变换算子实现；细节待核。

## 如何继续读这个仓库

- 先按上面的章节顺序读，每章末尾的「面试视角」用来自测。
- 遇到 `path:line` 就打开对应源码，对照教材里的数据流。
- 用 `rg '<symbol>'` 追一个符号的调用链，比从头读目录更快。
- 想深入某个子系统时，从 index 的架构图挑节点，再回到该章。
