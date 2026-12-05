# TensorRT-LLM

_Lens: beginner-tutorial_

TensorRT LLM 是 NVIDIA 的大语言模型与视觉生成模型推理优化框架，通过专用 kernel、高效运行时和 Python 框架提升推理性能并支持定制扩展。代码库围绕高层 LLM API、请求执行器、调度队列、模型引擎、注意力与 KV cache 管理以及 OpenAI 兼容服务等核心抽象组织。

## Architecture

```mermaid
flowchart TD
    A0["LlmArgs"]
    A1["SamplingParams"]
    A2["LLM"]
    A3["GenerationExecutor"]
    A4["WaitingQueue"]
    A5["ModelEngine"]
    A6["ScheduledModelRunner"]
    A7["AttentionMetadata"]
    A8["KVCacheManager"]
    A9["OpenAIService"]
    A2 -- "读取总配置构建" --> A0
    A2 -- "委托执行请求" --> A3
    A2 -- "接收采样参数" --> A1
    A9 -- "封装为OpenAI接口" --> A2
    A9 -- "转换请求采样参数" --> A1
    A3 -- "提交请求入队" --> A4
    A3 -- "驱动推理执行" --> A5
    A5 -- "依据配置初始化" --> A0
    A5 -- "从队列调度请求" --> A4
    A5 -- "选择并运行runner" --> A6
    A5 -- "管理KV缓存生命周期" --> A8
    A6 -- "使用批布局信息" --> A7
    A7 -- "读取分页KV缓存" --> A8
```

## Chapters

- [LlmArgs](01_llmargs.md)
- [SamplingParams](02_samplingparams.md)
- [LLM](03_llm.md)
- [GenerationExecutor](04_generationexecutor.md)
- [WaitingQueue](05_waitingqueue.md)
- [ModelEngine](06_modelengine.md)
- [ScheduledModelRunner](07_scheduledmodelrunner.md)
- [AttentionMetadata](08_attentionmetadata.md)
- [KVCacheManager](09_kvcachemanager.md)
- [OpenAIService](10_openaiservice.md)

## 源码地图（本次实际读取）

- README.md — 项目说明与使用文档。
- tensorrt_llm/llmapi/__init__.py — LLM API 包初始化与导出。
- tensorrt_llm/serve/openai_service.py — 提供 OpenAI 兼容服务接口。
- tensorrt_llm/executor/executor.py — Python 执行器接口封装。
- tensorrt_llm/_torch/pyexecutor/model_engine.py — PyExecutor 模型引擎实现。
- tensorrt_llm/_torch/pyexecutor/scheduler/waiting_queue.py — 调度器等待队列实现。
- tensorrt_llm/_torch/pyexecutor/engine/runners/interface.py — 运行器接口定义。
- tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py — 解码运行器实现。
- tensorrt_llm/_torch/attention/attention.py — 注意力机制入口与抽象。
- tensorrt_llm/_torch/attention/backends/interface.py — 注意力后端接口定义。
- tensorrt_llm/_torch/attention/backends/fmha/gqa_decode.py — FMHA GQA 解码注意力实现。
- tensorrt_llm/_torch/pyexecutor/kv_cache/page_table.py — KV 缓存页表管理。
- tensorrt_llm/_torch/models/modeling_auto.py — 自动模型建模与加载分发。
- tensorrt_llm/_torch/models/modeling_llama.py — LLaMA 模型实现。
- tensorrt_llm/_torch/modules/decoder_layer.py — 解码层模块实现。
- tensorrt_llm/_torch/moe/fused_moe/interface.py — 融合 MoE 接口定义。
- tensorrt_llm/_torch/moe/fused_moe/fused_moe_trtllm_gen.py — TRT-LLM 生成融合 MoE 实现。
- cpp/include/tensorrt_llm/executor/executor.h — C++ 执行器接口头文件。

## 如何继续读这个仓库

- 先按上面的章节顺序读，每章末尾的「面试视角」用来自测。
- 遇到 `path:line` 就打开对应源码，对照教材里的数据流。
- 用 `rg '<symbol>'` 追一个符号的调用链，比从头读目录更快。
- 想深入某个子系统时，从 index 的架构图挑节点，再回到该章。
