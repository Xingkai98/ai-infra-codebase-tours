# 目录结构与分层 — TGI

> Lens：`ch17-folder-structure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：15 个（.pre-commit-config.yaml, Cargo.toml, Makefile, README.md, benchmark/Cargo.toml, benchmark/README.md, integration-tests/pyproject.toml, launcher/Cargo.toml…）

## 1. Read the root: Deduce the layout pattern

```json
{
  "folders": [
    {
      "name": ".github",
      "role": "CFG",
      "desc": "GitHub Actions 工作流和 issue 模板，负责持续集成、发布以及社区协作的自动化。"
    },
    {
      "name": "assets",
      "role": "OTHER",
      "desc": "图片、图标等静态资源，主要供文档和展示使用。"
    },
    {
      "name": "backends",
      "role": "OTHER",
      "desc": "面向不同硬件和运行时的推理后端实现，例如 Gaudi、Neuron、TensorRT-LLM、llama.cpp 以及 v2/v3 后端。"
    },
    {
      "name": "benchmark",
      "role": "TEST",
      "desc": "性能基准测试脚本和测量代码，用来比较不同配置的吞吐与延迟。"
    },
    {
      "name": "clients",
      "role": "OTHER",
      "desc": "调用推理服务的客户端库和 SDK，包括 Python 客户端及其测试。"
    },
    {
      "name": "docs",
      "role": "DOCS",
      "desc": "用户和开发者文档的源文件，包含教程、概念说明和参考页。"
    },
    {
      "name": "integration-tests",
      "role": "TEST",
      "desc": "端到端集成测试，覆盖服务、后端、模型以及测试用的固定数据和快照。"
    },
    {
      "name": "launcher",
      "role": "CTRL",
      "desc": "启动器程序，负责把服务进程及其依赖组装起来并启动。"
    },
    {
      "name": "load_tests",
      "role": "TEST",
      "desc": "负载和压力测试，用来评估并发请求下的服务表现。"
    },
    {
      "name": "nix",
      "role": "BUILD",
      "desc": "Nix 构建环境和依赖锁定文件，用于可复现的构建与开发环境。"
    },
    {
      "name": "proto",
      "role": "OTHER",
      "desc": "gRPC/Protobuf 接口定义，供 router、server 和 clients 共享通信契约。"
    },
    {
      "name": "router",
      "role": "CTRL",
      "desc": "请求路由器，接收客户端调用并把请求分发到合适的后端或模型服务。"
    },
    {
      "name": "server",
      "role": "MODEL",
      "desc": "核心推理服务器实现，包括模型加载、层实现、适配器和工具函数。"
    }
  ],
  "pattern": "MONOREPO",
  "reasoning": "顶层同时放着 router、launcher、server、clients、backends 等多个可独立构建或部署的组件，根目录的 Cargo.toml 像总目录一样串起 Rust 工作区，Python 包也各自成块。",
  "first_file": "Cargo.toml"
}
```

## 2. Open each folder: Contract or junk drawer?

**server/ — 模型真正干活的地方，整套服务的心脏。**
- Purpose: 接住提示词，让模型生成 token 并流式返回，是“文字生成”这个产品能力的核心。
- Contract: 半工具合同——Python 打包工具会读 `server/pyproject.toml`，`[project.scripts]` 定义了 `text-generation-server` 命令；但 `server/` 这个目录名只是团队标签，不是框架按目录自动注册。
- Open first: `server/pyproject.toml`，能一眼看到它是 Python gRPC 服务（gRPC 是一种进程间远程调用协议），以及 accelerate、bnb、quantize 这些 GPU/量化可选依赖，外面只看目录名猜不到。

从真正跑模型的进程往外走，下一步变成请求怎么排队、怎么不互相堵车——这是 Rust 写的网关层。

**router/ — 请求调度和 API 门面。**
- Purpose: 接住用户 HTTP 请求，把多个请求动态拼成批次（continuous batching，连续批处理），再通过 gRPC 发给后面的模型分片，让吞吐和延迟平衡。
- Contract: Cargo 合同——Rust 工具会读 `router/Cargo.toml`；但 Axum 路由不是按文件夹自动注册，`router/` 名字只是标签，真正路由写在代码里。
- Open first: `router/README.md`，它解释了 continuous batching 和 token streaming（逐 token 推送）为什么是这个目录的核心；只看名字 `router` 会以为只是普通 URL 路由表。

再往外一层，从长期运行的请求处理转到一次性的启动编排：怎么把上面这些进程和参数拉起来。

**launcher/ — 一条命令拉起整套服务。**
- Purpose: 给用户一个 `text-generation-launcher` 命令，解析模型名、端口、并行度等参数，负责启动和协调 Python 服务、router 等进程。
- Contract: Cargo 合同——`cargo install --path launcher/` 会读这里的 `Cargo.toml` 并产出命令；目录名是标签，不是框架约定。
- Open first: `launcher/Cargo.toml`，能看到包名、`clap` 命令行解析和 `pyo3`（Rust 调 Python 的桥）；从目录名只能猜到“启动”，猜不到它还要跨语言编排。

服务能跑之后，下一步不是改功能，而是量一量它跑得多快——进入测量工具。

**benchmark/ — 给服务测速的独立小工具。**
- Purpose: 向运行中的 TGI 发压测请求，统计吞吐、延迟等指标，帮用户判断部署是否够快。
- Contract: Cargo 合同——`[[bin]]` 明确声明了 `text-generation-benchmark` 可执行文件；`benchmark/` 是标签，不是框架自动发现。
- Open first: `benchmark/Cargo.toml`，`ratatui` 依赖说明它不是简单脚本，而是带终端界面的压测 CLI；外面只看名字猜不到界面和客户端依赖。

有了测量工具，还需要喂给它像真实用户一样的请求数据——这里从代码转到测试数据准备。

**load_tests/ — 准备压测“语料”的地方。**
- Purpose: 下载并过滤 ShareGPT、Orca 这类对话数据集，做成压测用的真实请求样本，让 benchmark 更像真实用户流量。
- Contract: Poetry 合同——Poetry 会读 `load_tests/pyproject.toml` 管依赖；`Makefile` 里的 `prepare_share`、`prepare_orca` 是团队约定，不是工具自动发现。
- Open first: `load_tests/Makefile`，它直接暴露了数据集从哪下载、怎么过滤；从目录名只能猜到“压测”，猜不到数据准备流程。

数据准备好后，最后用真实客户端把整套服务跑一遍——从数据准备转到端到端验收。

**integration-tests/ — 发布前的整套服务验收。**
- Purpose: 用 pytest 驱动真实容器和 OpenAI 兼容 API，检查完整服务从启动到返回结果是否正常。
- Contract: Python/pytest 合同——`pyproject.toml` 管依赖，pytest 按 `test_*.py` 这类文件名找测试；`integration-tests/` 本身只是标签，不会因为目录叫这个名字就自动注册测试。
- Open first: `integration-tests/pyproject.toml`，依赖里的 `pytest`、`docker`、`openai`、`syrupy` 说明它是端到端测试并带快照；从名字只能猜到“集成测试”，猜不到它真的会起 Docker 和调用兼容 API。

## 3. Trace one ticket across every layer it touches

## Ticket

选这张 ticket：**给 `/generate` 和 `/generate_stream` 增加 `min_p` 采样参数**。

`min_p` 是一个采样旋钮：模型每一步会给候选 token 分配概率。`min_p=0.1` 的意思是只保留“概率至少达到最高概率 token 的 10%”的 token，把长尾低概率 token 先裁掉，再采样。这样调用方可以用一个简单参数控制输出更集中还是更多样。

本 ticket 只做服务端 API 支持，不扩展 Python client 的类型定义；客户端仍然可以直接传 JSON。

---

## 文件流：入口 → 校验 → 队列 → 协议 → 服务端逻辑 → 输出 → 测试

1. `router/src/server.rs` — HTTP 入口：处理 `/generate` 与 `/generate_stream`，把 `GenerateRequest` 交给 infer 层。

2. `router/src/infer/types.rs` — 请求类型：在 `GenerateParameters` 中增加 `min_p: Option<f32>`，并让现有 `Deserialize` / `Serialize` / `ToSchema` 自动暴露到 OpenAPI。

3. `router/src/infer/validation.rs` — 参数校验：校验 `min_p` 在 `[0, 1]`，补上边界错误信息和单测；例如 `0` 表示不裁剪，`1` 只保留最高概率 token。

4. `router/src/infer/queue.rs` — 队列与 batching：构造发往 backend 的 gRPC 请求时，把 `min_p` 写入 `NextTokenChooserParameters`。

5. `proto/v3/generate.proto` — wire schema：在 `NextTokenChooserParameters` 中增加 `float min_p = ...;`，这是 router 与 Python server 之间的数据契约。

6. `server/text_generation_server/pb/generate_pb2.py` — 由 proto 重新生成：运行 `make gen-server` 更新 Python protobuf 绑定，不手改。

7. `server/text_generation_server/pb/generate_pb2.pyi` — 如果仓库提交了 mypy 类型桩，也由 `make gen-server` 同步重新生成。

8. `server/text_generation_server/models/flash_causal_lm.py` — 服务端主模型路径：从 `request.next_token_chooser_parameters.min_p` 读出参数，传给 `NextTokenChooser`。

9. `server/text_generation_server/models/causal_lm.py` — 非 Flash 的 causal 路径：如果该路径仍在维护，同步读取并传递 `min_p`，避免不同模型行为不一致。

10. `server/text_generation_server/utils/sampling.py` — 核心采样逻辑：在 softmax 后实现 `min_p` 过滤，保留 `prob >= min_p * max_prob` 的 token，再走现有 `top_k` / `top_p` 采样流程。

11. `server/tests/test_sampling.py` — 单元测试：验证 `min_p=0`、`min_p=1`、普通阈值、与 `top_k` / `top_p` 组合时的裁剪和归一化行为。

12. `integration-tests/tests/test_generate.py` — 端到端测试：向 `/generate` 发带 `parameters.min_p` 的请求，断言接口接受参数、返回正常生成结果，并覆盖 `/generate_stream` 的流式路径。

> 输出层不需要额外改文件：`/generate_stream` 继续复用现有 SSE/JSON 流式返回结构，`min_p` 只影响采样阶段，不改变响应格式。  
> 如果当前分支把 gRPC 请求组装拆到了 `backends/v3`，则第 4 步换成该 crate 中对应的 request builder；proto、Python 采样逻辑和测试顺序不变。
