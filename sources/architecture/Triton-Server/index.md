# server

_Lens: beginner-tutorial_

该代码库是 NVIDIA Triton Inference Server 的服务器前端与 OpenAI 兼容前端实现，负责解析配置、创建推理服务器、启动 HTTP/gRPC/metrics 等端点，并在 Python 侧提供 OpenAI 风格的 API。它把底层 Triton 推理能力封装成可配置服务，并通过共享内存、追踪和多种前端适配不同部署场景。

## Architecture

```mermaid
flowchart TD
    A0["TRITONSERVER_Server"]
    A1["TRITONSERVER_ServerOptions"]
    A2["SharedMemoryManager"]
    A3["TraceManager"]
    A4["HTTPServer"]
    A5["HTTPAPIServer"]
    A6["triton::server::grpc::Server"]
    A7["LLMEngine"]
    A1 -- "用于创建" --> A0
    A5 -- "继承" --> A4
    A5 -- "调用" --> A0
    A5 -- "使用" --> A2
    A5 -- "使用" --> A3
    A6 -- "调用" --> A0
    A6 -- "使用" --> A2
    A6 -- "使用" --> A3
    A7 -- "对接" --> A0
```

## Chapters

- [TRITONSERVER_Server](01_tritonserver_server.md)
- [TRITONSERVER_ServerOptions](02_tritonserver_serveroptions.md)
- [SharedMemoryManager](03_sharedmemorymanager.md)
- [TraceManager](04_tracemanager.md)
- [HTTPServer](05_httpserver.md)
- [HTTPAPIServer](06_httpapiserver.md)
- [triton::server::grpc::Server](07_triton_server_grpc_server.md)
- [LLMEngine](08_llmengine.md)

## 源码地图（本次实际读取）

- src/main.cc — 服务主程序入口，初始化并启动流程。
- src/http_server.h — HTTP 服务器接口声明与封装。
- src/simple.cc — 待核。
- src/common.h — 公共常量、类型或工具声明。
- src/shared_memory_manager.h — 共享内存管理器接口声明。
- src/shared_memory_manager.cc — 共享内存管理器实现。
- src/grpc/grpc_server.h — gRPC 服务器接口声明。
- src/grpc/grpc_handler.h — gRPC 请求处理器接口声明。
- src/grpc/infer_handler.cc — 推理请求的 gRPC 处理器实现。
- src/python/tritonfrontend/_c/tritonfrontend_pybind.cc — 前端 Python 绑定的 C++ 扩展实现。
- src/python/tritonfrontend/_api/__init__.py — Python API 包初始化与导出。
- src/python/tritonfrontend/_api/_kservehttp.py — KServe HTTP 接口封装实现。
- python/openai/openai_frontend/main.py — OpenAI 兼容前端启动入口。
- python/openai/openai_frontend/frontend/frontend.py — 前端通用接口与协调逻辑。
- python/openai/openai_frontend/frontend/fastapi_frontend.py — 基于 FastAPI 的前端服务实现。
- python/openai/openai_frontend/frontend/fastapi/routers/chat.py — Chat 接口的 FastAPI 路由。
- python/openai/openai_frontend/engine/engine.py — 推理引擎抽象接口定义。
- python/openai/openai_frontend/engine/triton_engine.py — 基于 Triton 的推理引擎实现。
- python/openai/openai_frontend/engine/utils/triton.py — Triton 推理调用辅助工具。
- python/openai/openai_frontend/schemas/openai.py — OpenAI 兼容请求响应数据模型。

## 如何继续读这个仓库

- 先按上面的章节顺序读，每章末尾的「面试视角」用来自测。
- 遇到 `path:line` 就打开对应源码，对照教材里的数据流。
- 用 `rg '<symbol>'` 追一个符号的调用链，比从头读目录更快。
- 想深入某个子系统时，从 index 的架构图挑节点，再回到该章。
