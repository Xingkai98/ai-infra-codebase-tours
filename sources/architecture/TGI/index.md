# text-generation-inference

_Lens: beginner-tutorial_

该代码库是 Hugging Face Text Generation Inference（TGI）的核心实现，用 Rust router 负责请求接入、校验、排队与调度，用 Python server 执行模型推理和 token 生成。它通过 gRPC 协议衔接前后端，并围绕动态批处理、Paged Attention/KV Cache、张量并行与量化权重加载来高效服务大语言模型。

## Architecture

```mermaid
flowchart TD
    A0["TextGenerationService"]
    A1["Backend"]
    A2["Infer"]
    A3["Queue"]
    A4["Batch"]
    A5["Model"]
    A6["WeightsLoader"]
    A7["TensorParallelColumnLinear"]
    A2 -- "调度请求" --> A1
    A1 -- "加入待处理队列" --> A3
    A3 -- "组装成批次" --> A4
    A1 -- "通过 gRPC 调用推理接口" --> A0
    A0 -- "调用模型生成与预热" --> A5
    A5 -- "消费批次生成 token" --> A4
    A5 -- "组合张量并行线性层" --> A7
    A7 -- "使用加载器获取分片权重" --> A6
```

## Chapters

- [TextGenerationService](01_textgenerationservice.md)
- [Backend](02_backend.md)
- [Infer](03_infer.md)
- [Queue](04_queue.md)
- [Batch](05_batch.md)
- [Model](06_model.md)
- [WeightsLoader](07_weightsloader.md)
- [TensorParallelColumnLinear](08_tensorparallelcolumnlinear.md)

## 源码地图（本次实际读取）

- Cargo.toml — Rust 项目与工作区依赖配置。
- proto/v3/generate.proto — v3 生成服务 Protobuf 接口定义。
- backends/v3/src/main.rs — v3 后端服务入口。
- backends/v3/src/backend.rs — v3 后端核心逻辑实现。
- backends/v3/src/queue.rs — v3 后端请求队列管理。
- backends/v3/src/block_allocator.rs — v3 后端块分配器实现。
- router/src/lib.rs — router 库入口与模块导出。
- router/src/infer/mod.rs — router 推理模块入口。
- server/text_generation_server/cli.py — 服务器命令行参数解析与启动。
- server/text_generation_server/server.py — 文本生成服务器主服务实现。
- server/text_generation_server/models/__init__.py — 模型包初始化与导出。
- server/text_generation_server/models/model.py — 模型基类与通用接口定义。
- server/text_generation_server/models/custom_modeling/flash_llama_modeling.py — Flash Llama 自定义模型实现。
- server/text_generation_server/models/types.py — 模型相关类型定义。
- server/text_generation_server/utils/weights.py — 权重加载与处理工具。
- server/text_generation_server/utils/quantization.py — 量化相关工具。
- server/text_generation_server/layers/tensor_parallel.py — 张量并行层实现。
- server/text_generation_server/layers/attention/__init__.py — 注意力层包初始化与导出。
- server/text_generation_server/layers/attention/cuda.py — CUDA 注意力实现。
- server/text_generation_server/layers/attention/kv_cache.py — KV 缓存实现。

## 如何继续读这个仓库

- 先按上面的章节顺序读，每章末尾的「面试视角」用来自测。
- 遇到 `path:line` 就打开对应源码，对照教材里的数据流。
- 用 `rg '<symbol>'` 追一个符号的调用链，比从头读目录更快。
- 想深入某个子系统时，从 index 的架构图挑节点，再回到该章。
