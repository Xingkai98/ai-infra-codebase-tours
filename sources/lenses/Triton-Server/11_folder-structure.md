# 目录结构与分层 — Triton Server

> Lens：`ch17-folder-structure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：15 个（.pre-commit-config.yaml, CMakeLists.txt, README.md, pyproject.toml, enhancements/README.md, src/CMakeLists.txt, src/main.cc, deploy/alibaba-cloud/README.md…）

## 1. Read the root: Deduce the layout pattern

```json
{
  "folders": [
    {
      "name": ".github",
      "role": "CFG",
      "desc": "GitHub 仓库的自动化与协作配置，包含 CI 工作流、Issue 模板和 PR 模板。"
    },
    {
      "name": "deploy",
      "role": "CFG",
      "desc": "把服务部署到不同云平台和容器集群的配置与模板。"
    },
    {
      "name": "docker",
      "role": "BUILD",
      "desc": "构建容器镜像所需的 Dockerfile、入口脚本和运行环境配置。"
    },
    {
      "name": "docs",
      "role": "DOCS",
      "desc": "面向用户和开发者的使用说明、教程、协议说明与参考文档。"
    },
    {
      "name": "enhancements",
      "role": "DOCS",
      "desc": "记录重大功能改进提案的设计文档，类似技术方案目录。"
    },
    {
      "name": "python",
      "role": "CTRL",
      "desc": "用 Python 实现的 OpenAI 兼容 API 入口层，把外部请求接到推理服务。"
    },
    {
      "name": "qa",
      "role": "TEST",
      "desc": "按功能场景组织的大量测试套件，覆盖后端、客户端、性能和回归检查。"
    }
  ],
  "pattern": "LAYER",
  "reasoning": "顶层目录主要按技术职责划分——仓库配置、部署、容器构建、文档、Python 入口和测试——而不是按业务功能分块。",
  "first_file": "README.md"
}
```

## 2. Open each folder: Contract or junk drawer?

**src/ — 心脏：服务器可执行程序的源码。**
- purpose：用户通过 HTTP/gRPC（两种客户端和服务器通信的协议）发推理请求，真正把 Triton 服务启动起来、接上各个入口的代码在这里，是整个仓库最“重”的文件夹。
- contract：构建契约，不是框架魔法——根 `CMakeLists.txt` 明确把 `src/` 指定为 `triton-server` 的源码目录，`src/CMakeLists.txt` 再用 CMake（C/C++ 项目的构建工具）定义可执行文件 `main`，输出名是 `tritonserver`；`src` 这个名字本身只是团队习惯，工具真正读的是里面的 `CMakeLists.txt`。
- open_first：`src/main.cc`。它是程序入口，能一眼看到命令行参数、Triton 核心服务器，以及 HTTP/gRPC/metrics/SageMaker/Vertex AI 这些入口是怎么按编译开关接起来的；只看文件夹名猜不到这些“接线”都藏在这里。

看完“发动机”，接下来看团队在动工前怎么把想法写成可评审的提案。

**enhancements/ — 设计议事厅：TEP 提案和架构决策。**
- purpose：在改大功能或改架构之前，团队先在这里写 Triton Enhancement Proposals（TEP，增强提案），用模板、Code-Owner/Maintainer（代码负责人/维护者）和 Review Date（评审日期）把讨论定下来。
- contract：团队约定，不是工具强制——没有框架会自动扫描这个目录；`README.md` 里的模板命名和流程是大家要遵守的“议事规则”。
- open_first：`enhancements/README.md`。它解释 TEP 怎么起草、找谁做 Sponsor（推动者）、什么时候进入评审；从外面看“enhancements”很容易误以为是代码优化，而不是一套提案流程。

想法和代码都有了，最后看它们怎么被搬到真实机器和云上。

**deploy/ — 搬家说明书：把 Triton 部署到不同环境。**
- purpose：给用户和运维看的“怎么把服务器跑起来”的配方，覆盖 Alibaba Cloud PAI-EAS、AWS/GCP 的 Kubernetes、Fleet Command、GKE Marketplace、本地 Kubernetes，甚至还有一个 MLflow Triton 插件。
- contract：顶层 `deploy/` 只是分类标签，没有统一框架契约；但里面的 Kubernetes 子目录通常遵循 Helm 的约定（`Chart.yaml`、`values.yaml`、`templates/`，Helm 是 Kubernetes 的包管理器），MLflow 插件则遵循 Python `setup.py` 的打包约定。
- open_first：`deploy/k8s-onprem/README.md`。它不是最花哨的平台，但把 Helm 部署、模型仓库、Prometheus/Grafana 监控、扩缩容和负载均衡这条主线串起来；新人不看它，容易以为 `deploy/` 只是零散云厂商脚本。

## 3. Trace one ticket across every layer it touches

## 选的 ticket

**给 Prometheus metrics endpoint 增加可配置的 HTTP 工作线程数：新增命令行参数 `--metrics-thread-count`，默认值为 `1`，保持现有行为。**

产品意义：在大规模集群里，Prometheus 会按固定间隔高频拉取 `/metrics`。如果 metrics endpoint 永远只有单线程，监控请求可能排队，甚至影响排障时效。这个 ticket 让运维可以调大处理 `/metrics` 的 worker 数量，而不改变默认行为。

这条请求的流动路径是：

`tritonserver --metrics-thread-count=4`  
→ 命令行解析  
→ 写入内存中的 `TritonServerParameters`  
→ `main()` 启动 metrics 服务  
→ `HTTPMetricsServer::Create()`  
→ 底层 HTTP server 用指定线程数处理 `/metrics`  
→ 文档与测试

> 这个 repo 没有数据库式“数据层”；配置只存在内存里的 `TritonServerParameters`。也没有额外后台任务，metrics 服务是启动阶段拉起的 HTTP endpoint。

## 要改的文件（按请求流排序）

- `src/command_line_parser.cc` — 解析 `--metrics-thread-count`，校验必须是正整数，并写入参数对象。
- `src/command_line_parser.h` — 在 `TritonServerParameters` 增加 `metrics_thread_cnt_` 字段，声明默认值和解析入口。
- `src/main.cc` — 在 `StartMetricsService()` 中读取 `g_triton_params.metrics_thread_cnt_`，传给 `HTTPMetricsServer::Create()`。
- `src/http_server.h` — 修改 `HTTPMetricsServer::Create()` 签名，让它接收 metrics HTTP 线程数。
- `src/http_server.cc` — 创建 `HTTPMetricsServer` 时使用传入的线程数，替换现在硬编码的 `1 /* HTTP thread count */`。
- `docs/user_guide/metrics.md` — 记录 `--metrics-thread-count` 的默认值、用途和调优建议。
- `src/test/command_line_parser_test.cc` — 断言默认值为 `1`、合法值能解析、非法值会报错。
- `src/test/http_server_test.cc` — 更新 `HTTPMetricsServer::Create()` 的测试调用，并验证 metrics server 能按配置线程数启动、默认行为不回归。

不需要改 `src/CMakeLists.txt`：这里复用的是已经在 `main` 和 `http-endpoint-library` 中编译的现有文件；只有新增独立源文件或独立测试文件时，才需要改对应 CMake 列表。
