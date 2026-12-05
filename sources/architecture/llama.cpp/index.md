# llama.cpp

_Lens: beginner-tutorial_

llama.cpp 是一个用 C/C++ 实现的大语言模型推理引擎，支持 GGUF 模型、CPU/GPU 后端和多种模型架构。它围绕模型加载、上下文推理、KV 缓存、计算图与采样构建了可复用的底层库和工具。

## Architecture

```mermaid
flowchart TD
    A0["gguf_context"]
    A1["llama_model_loader"]
    A2["llama_vocab"]
    A3["llama_model"]
    A4["llama_batch"]
    A5["llama_kv_cache"]
    A6["llm_graph_context"]
    A7["ggml_backend_t"]
    A1 -- "读取模型元数据和张量目录" --> A0
    A1 -- "加载超参数、词表和权重到" --> A3
    A3 -- "持有并使用词表" --> A2
    A2 -- "从加载器读取词表元数据" --> A1
    A4 -- "提供待写入缓存的 token 与位置" --> A5
    A5 -- "按模型层布局管理 K/V 缓存" --> A3
    A6 -- "使用模型权重和架构构建计算图" --> A3
    A6 -- "读取并追加 K/V 缓存" --> A5
    A6 -- "绑定批次输入为计算图输入" --> A4
    A7 -- "执行其构建的计算图" --> A6
```

## Chapters

- [gguf_context](01_gguf_context.md)
- [llama_model_loader](02_llama_model_loader.md)
- [llama_vocab](03_llama_vocab.md)
- [llama_model](04_llama_model.md)
- [llama_batch](05_llama_batch.md)
- [llama_kv_cache](06_llama_kv_cache.md)
- [llm_graph_context](07_llm_graph_context.md)
- [ggml_backend_t](08_ggml_backend_t.md)

## 源码地图（本次实际读取）

- CMakeLists.txt — 项目顶层 CMake 构建配置。
- src/CMakeLists.txt — 构建 llama 库的 CMake 配置。
- src/llama.cpp — llama 核心 API 的主要实现。
- src/llama-model.h — 定义模型结构及接口。
- src/llama-model-loader.h — 模型加载器接口定义。
- src/models/llama.cpp — Llama 模型架构的具体实现。
- src/llama-context.h — 推理上下文接口定义。
- src/llama-graph.h — 计算图构建相关接口定义。
- src/llama-kv-cache.h — KV 缓存接口定义。
- src/llama-kv-cache-iswa.cpp — iSWA 的 KV 缓存实现。
- src/llama-memory.h — 内存抽象接口定义。
- src/llama-vocab.h — 词表结构及接口定义。
- src/llama-sampler.h — 采样器结构及接口定义。
- common/sampling.cpp — 通用采样逻辑实现。
- src/llama-chat.cpp — 聊天模板与消息格式化实现。
- ggml/include/ggml-backend.h — GGML 后端 API 头文件。
- ggml/src/ggml-alloc.c — GGML 张量内存分配器实现。
- ggml/src/gguf.cpp — GGUF 文件格式读写实现。
- ggml/src/ggml-cpu/ggml-cpu.cpp — GGML CPU 后端实现。
- ggml/src/ggml-metal/ggml-metal.cpp — GGML Metal 后端实现。

## 如何继续读这个仓库

- 先按上面的章节顺序读，每章末尾的「面试视角」用来自测。
- 遇到 `path:line` 就打开对应源码，对照教材里的数据流。
- 用 `rg '<symbol>'` 追一个符号的调用链，比从头读目录更快。
- 想深入某个子系统时，从 index 的架构图挑节点，再回到该章。
