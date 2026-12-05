# vllm

_Lens: beginner-tutorial_

vLLM 是一个高吞吐的大语言模型推理与服务引擎，核心围绕配置、模型加载、设备执行、KV 缓存调度和异步服务展开。
它既提供 LLM 离线批量生成接口，也通过 AsyncLLM 和 OpenAI 兼容服务支持在线并发推理。

## Architecture

```mermaid
flowchart TD
    A0["VllmConfig"]
    A1["BaseModelLoader"]
    A2["AttentionBackend"]
    A3["WorkerBase"]
    A4["Executor"]
    A5["KVCacheManager"]
    A6["SchedulerInterface"]
    A7["LLMEngine"]
    A8["AsyncLLM"]
    A9["LLM"]
    A9 -- "封装并调用" --> A7
    A9 -- "通过 EngineArgs 生成配置" --> A0
    A8 -- "通过引擎核心使用执行器" --> A4
    A8 -- "驱动调度器处理在线请求" --> A6
    A7 -- "使用执行器执行模型" --> A4
    A7 -- "驱动调度器逐步调度" --> A6
    A6 -- "产出调度结果供执行" --> A4
    A6 -- "使用其分配和复用 KV 缓存" --> A5
    A4 -- "管理和调度" --> A3
    A3 -- "使用其加载模型权重" --> A1
    A3 -- "使用其执行注意力计算" --> A2
    A0 -- "配置" --> A7
    A0 -- "配置" --> A8
    A0 -- "配置" --> A4
    A0 -- "配置" --> A3
    A0 -- "配置" --> A6
    A0 -- "提供缓存配置" --> A5
    A0 -- "提供加载配置" --> A1
    A0 -- "约束后端选择" --> A2
```

## Chapters

- [VllmConfig](01_vllmconfig.md)
- [BaseModelLoader](02_basemodelloader.md)
- [AttentionBackend](03_attentionbackend.md)
- [WorkerBase](04_workerbase.md)
- [Executor](05_executor.md)
- [KVCacheManager](06_kvcachemanager.md)
- [SchedulerInterface](07_schedulerinterface.md)
- [LLMEngine](08_llmengine.md)
- [AsyncLLM](09_asyncllm.md)
- [LLM](10_llm.md)

## 源码地图（本次实际读取）

- vllm/entrypoints/cli/main.py — CLI 主入口，解析参数并分发命令。
- vllm/entrypoints/llm.py — 提供离线 LLM 类，封装同步推理接口。
- vllm/entrypoints/openai/api_server.py — 启动 OpenAI 兼容的 HTTP API 服务。
- vllm/v1/engine/llm_engine.py — V1 同步引擎，编排调度、执行与输出。
- vllm/v1/engine/async_llm.py — V1 异步引擎，提供异步推理与请求处理。
- vllm/v1/core/sched/interface.py — 定义调度器抽象接口和公共数据结构。
- vllm/v1/core/sched/async_scheduler.py — 实现 V1 异步调度器及调度流程。
- vllm/v1/core/kv_cache_manager.py — 管理 KV Cache 块分配、复用与回收。
- vllm/v1/executor/abstract.py — 定义执行器抽象基类与统一接口。
- vllm/v1/executor/multiproc_executor.py — 多进程执行器，向各 worker 分发任务。
- vllm/v1/worker/worker_base.py — 定义 Worker 基类与通用执行接口。
- vllm/model_executor/model_loader/base_loader.py — 定义模型加载器抽象基类。
- vllm/model_executor/model_loader/default_loader.py — 默认加载器，加载模型权重和配置。
- vllm/model_executor/models/llama.py — 实现 Llama 模型结构及前向计算。
- vllm/v1/attention/backend.py — 定义注意力后端抽象接口与元数据。
- vllm/v1/attention/backends/flash_attn.py — 实现 FlashAttention 注意力后端。
- vllm/distributed/device_communicators/base_device_communicator.py — 定义设备通信器抽象接口。
- vllm/distributed/device_communicators/cuda_communicator.py — 实现 CUDA 设备通信与集合操作。

## 如何继续读这个仓库

- 先按上面的章节顺序读，每章末尾的「面试视角」用来自测。
- 遇到 `path:line` 就打开对应源码，对照教材里的数据流。
- 用 `rg '<symbol>'` 追一个符号的调用链，比从头读目录更快。
- 想深入某个子系统时，从 index 的架构图挑节点，再回到该章。
