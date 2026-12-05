# ollama

_Lens: beginner-tutorial_

这个代码库是 Ollama 的 Go 实现，包含命令行客户端、REST API、模型创建与分发、GGUF 解析、GPU 发现、推理服务调度以及聊天渲染与解析。它把本地或云端模型当作可通过 manifest 和 blob 管理的资源，并按硬件能力把请求调度到合适的推理进程。

## Architecture

```mermaid
flowchart TD
    A0["envconfig"]
    A1["Client"]
    A2["ChatRequest"]
    A3["gguf.Model"]
    A4["manifest"]
    A5["Model"]
    A6["Renderer"]
    A7["Parser"]
    A1 -- "读取主机与认证配置" --> A0
    A1 -- "发送聊天请求" --> A2
    A6 -- "渲染消息、工具与思考设置" --> A2
    A7 -- "读取工具与思考上下文" --> A2
    A5 -- "选择并调用" --> A6
    A5 -- "选择并调用" --> A7
    A5 -- "读取元数据与张量信息" --> A3
    A4 -- "提供清单与层以装配模型" --> A5
    A0 -- "配置 blob 存储路径" --> A4
```

## Chapters

- [envconfig](01_envconfig.md)
- [Client](02_client.md)
- [ChatRequest](03_chatrequest.md)
- [gguf.Model](04_gguf_model.md)
- [manifest](05_manifest.md)
- [Model](06_model.md)
- [Renderer](07_renderer.md)
- [Parser](08_parser.md)

## 源码地图（本次实际读取）

- cmd/cmd.go — 定义 Ollama CLI 根命令与子命令
- envconfig/config.go — 加载并解析环境变量配置
- api/types.go — 定义 API 请求与响应数据结构
- api/client.go — 实现 Ollama HTTP API 客户端
- server/create.go — 处理创建模型请求与 Modelfile
- server/images.go — 处理模型列表、显示、复制与删除等
- server/model.go — 处理生成、对话与嵌入推理请求
- server/download.go — 处理模型拉取与下载进度
- server/sched.go — 调度模型加载、卸载与运行器
- server/cloud_proxy.go — 代理云端模型请求与响应
- llm/server.go — 管理 llama.cpp 推理服务进程
- discover/runner.go — 发现可用推理运行器（待核）
- discover/llama_server.go — 发现 llama-server 可执行文件（待核）
- discover/gpu.go — 发现 GPU 设备与显存信息
- fs/gguf/gguf.go — 解析 GGUF 文件与元数据
- fs/gguf/model.go — 定义 GGUF 模型元数据结构
- model/renderers/renderer.go — 定义提示词渲染器接口与注册
- model/renderers/qwen35.go — 实现 Qwen3.5 提示词渲染器
- model/parsers/parsers.go — 定义输出解析器接口与注册
- model/parsers/qwen3coder.go — 实现 Qwen3 Coder 输出解析器

## 如何继续读这个仓库

- 先按上面的章节顺序读，每章末尾的「面试视角」用来自测。
- 遇到 `path:line` 就打开对应源码，对照教材里的数据流。
- 用 `rg '<symbol>'` 追一个符号的调用链，比从头读目录更快。
- 想深入某个子系统时，从 index 的架构图挑节点，再回到该章。
