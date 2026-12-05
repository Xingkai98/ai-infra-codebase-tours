# 目录结构与分层 — Ollama

> Lens：`ch17-folder-structure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：15 个（CMakeLists.txt, CMakePresets.json, README.md, main.go, app/README.md, envconfig/config.go, envconfig/config_test.go, envconfig/parallel_test.go…）

## 1. Read the root: Deduce the layout pattern

```json
{
  "folders": [
    {
      "name": ".github",
      "role": "BUILD",
      "desc": "GitHub Actions 工作流、Issue 模板和仓库自动化脚本。"
    },
    {
      "name": "anthropic",
      "role": "CTRL",
      "desc": "兼容 Anthropic API 的请求和响应转换层。"
    },
    {
      "name": "api",
      "role": "CTRL",
      "desc": "对外 API 的类型定义、客户端代码和调用示例。"
    },
    {
      "name": "app",
      "role": "VIEW",
      "desc": "桌面客户端，包含界面、系统托盘、更新器和本地服务胶水代码。"
    },
    {
      "name": "auth",
      "role": "CTRL",
      "desc": "身份认证和权限校验逻辑。"
    },
    {
      "name": "cmake",
      "role": "BUILD",
      "desc": "用于编译原生和 MLX 组件的 CMake 构建配置。"
    },
    {
      "name": "cmd",
      "role": "CTRL",
      "desc": "ollama 命令行入口和 run/serve/pull 等子命令。"
    },
    {
      "name": "compatmigrate",
      "role": "OTHER",
      "desc": "旧版本数据或配置的兼容迁移逻辑。"
    },
    {
      "name": "create",
      "role": "CTRL",
      "desc": "从 Modelfile 创建自定义模型的流程。"
    },
    {
      "name": "decision",
      "role": "OTHER",
      "desc": "模型选择、路由或决策相关的内部逻辑。"
    },
    {
      "name": "discover",
      "role": "OTHER",
      "desc": "发现本地模型、硬件能力或服务端点的逻辑。"
    },
    {
      "name": "docs",
      "role": "DOCS",
      "desc": "用户与开发者文档，覆盖 API、集成和图片资源。"
    },
    {
      "name": "envconfig",
      "role": "CFG",
      "desc": "环境变量和运行时配置的解析。"
    },
    {
      "name": "format",
      "role": "OTHER",
      "desc": "输出或文本格式化工具。"
    },
    {
      "name": "fs",
      "role": "OTHER",
      "desc": "文件系统工具，以及 GGUF、safetensors 等模型文件的读写。"
    },
    {
      "name": "harmony",
      "role": "OTHER",
      "desc": "Harmony 格式或协议的解析与转换支持。"
    },
    {
      "name": "integration",
      "role": "TEST",
      "desc": "端到端与集成测试，以及配套测试数据。"
    },
    {
      "name": "internal",
      "role": "OTHER",
      "desc": "仅仓库内部使用的辅助包，如云、代理、引导和测试工具。"
    },
    {
      "name": "llama",
      "role": "MODEL",
      "desc": "对 llama.cpp 原生推理后端的封装。"
    },
    {
      "name": "llm",
      "role": "MODEL",
      "desc": "大语言模型推理的通用接口与实现。"
    },
    {
      "name": "logutil",
      "role": "OTHER",
      "desc": "日志记录工具。"
    },
    {
      "name": "manifest",
      "role": "MODEL",
      "desc": "模型清单 manifest 的读写与校验。"
    },
    {
      "name": "middleware",
      "role": "CTRL",
      "desc": "HTTP 中间件，如日志、鉴权、限流等。"
    },
    {
      "name": "ml",
      "role": "MODEL",
      "desc": "机器学习与张量相关的基础工具。"
    },
    {
      "name": "mlx",
      "role": "MODEL",
      "desc": "Apple MLX 原生库的绑定和构建封装。"
    },
    {
      "name": "mlxrunner",
      "role": "MODEL",
      "desc": "用 MLX 运行模型的执行器、缓存、分词器和模型架构实现。"
    },
    {
      "name": "model",
      "role": "MODEL",
      "desc": "模型元数据、提示词解析与渲染和模型相关逻辑。"
    },
    {
      "name": "openai",
      "role": "CTRL",
      "desc": "兼容 OpenAI API 的请求和响应实现。"
    },
    {
      "name": "parser",
      "role": "OTHER",
      "desc": "通用解析器工具。"
    },
    {
      "name": "progress",
      "role": "OTHER",
      "desc": "下载、加载等长任务的进度显示。"
    },
    {
      "name": "readline",
      "role": "VIEW",
      "desc": "命令行交互式行编辑和历史记录。"
    },
    {
      "name": "scripts",
      "role": "BUILD",
      "desc": "构建、发布和开发辅助脚本。"
    },
    {
      "name": "server",
      "role": "CTRL",
      "desc": "Ollama HTTP 服务、路由和请求处理。"
    },
    {
      "name": "template",
      "role": "MODEL",
      "desc": "聊天和提示词模板及模板测试数据。"
    },
    {
      "name": "thinking",
      "role": "OTHER",
      "desc": "模型“思考”或推理内容的解析与处理。"
    },
    {
      "name": "tools",
      "role": "OTHER",
      "desc": "工具调用 function calling 相关支持。"
    },
    {
      "name": "transfer",
      "role": "OTHER",
      "desc": "模型文件传输和下载逻辑。"
    },
    {
      "name": "types",
      "role": "OTHER",
      "desc": "跨包共享的数据类型和错误类型。"
    },
    {
      "name": "version",
      "role": "CFG",
      "desc": "版本号注入和查询。"
    }
  ],
  "pattern": "HYBRID",
  "reasoning": "顶层既有 server、cmd、types 这类技术层，也有 mlxrunner、template、anthropic 这类功能域，所以最符合 HYBRID。",
  "first_file": "AGENTS.md"
}
```

## 2. Open each folder: Contract or junk drawer?

**llama/ — 推理心脏，Ollama“能跑模型”的核心。**
- Purpose: 让用户在本机通过 llama.cpp/GGML 后端运行模型；这里承接上游推理引擎，并集中放置 Ollama 需要的兼容补丁和构建规则。
- Contract: 顶层名字更像团队约定，但里面的 `llama/server/CMakeLists.txt` 会被根 `CMakeLists.txt` 探测是否存在，`llama/compat/` 的补丁也会在 configure 时套到固定版本的 llama.cpp 上。
- Open first: `llama/README.md`，因为从目录名看不出升级 llama.cpp 不是改个版本号这么简单：还要重放补丁、确认 `_deps/` 是目标提交，并用真实请求验证流式输出、调度和显存行为。

从模型推理的核心往外走，下一步是用户实际打开的桌面端。

**app/ — 用户桌面入口，macOS/Windows 上看到的 Ollama 应用。**
- Purpose: 让用户下载、启动和配置桌面版 Ollama，包括 UI 和本地设置保存。
- Contract: 名字是团队选的标签；其中 `app/store` 是普通 Go package，但 `app/store/cloud_config.go` 上的 `//go:build windows || darwin` 是编译契约，只在桌面平台编进来。
- Open first: `app/store/cloud_config.go`，因为它揭示了用户点“关闭云功能”背后的隐藏规则：最终以 `OLLAMA_NO_CLOUD` 或 `~/.ollama/server.json` 为准，桌面端只是读写这个状态；从“app”这个名字完全猜不到这层优先级。

桌面端的行为又依赖一组可以被部署者覆盖的开关。

**envconfig/ — 配置翻译层，把环境变量变成代码里的默认值。**
- Purpose: 让部署者不用改代码，只用 `OLLAMA_HOST`、`OLLAMA_MODELS` 等环境变量调整服务行为。
- Contract: Go import path 契约——其他包通过 `github.com/ollama/ollama/envconfig` 引用它；不是框架扫描目录，公开函数和变量名就是 API。
- Open first: `envconfig/config.go`，因为这里的 `Host()`、`Models()`、`KeepAlive()` 等函数决定了所有环境变量的解析规则和默认值；单看变量名猜不到 `ollama.com`、空端口、无效值会怎样 fallback。

这些开关之外，Apple 芯片还有一条专门的构建与运行路径。

**mlx/ — Apple 芯片的专用推理后端构建入口。**
- Purpose: 让 Apple Silicon 用户可以用 MLX 后端跑模型，而不是只依赖默认 llama.cpp 路径。
- Contract: CMake 契约——CMake 会读取 `mlx/CMakeLists.txt`；它用 `FetchContent` 拉取 `mlx-c`，版本来自顶层 `MLX_C_VERSION`，并强制共享库和 RPATH 设置。
- Open first: `mlx/CMakeLists.txt`，因为从文件夹名看不出它其实是一份“按固定 tag 抓上游 `mlx-c`、再改写 MLX 版本字符串”的构建配方；`@loader_path`、`$ORIGIN` 这些细节更不会从外面显出来。

后端能不能真的工作，最后要靠端到端测试来验。

**integration/ — 端到端测试闸门，验证真实请求而不只是单元测试。**
- Purpose: 让维护者在发布前确认“装模型、跑请求、流式返回、GPU 路径”等真实流程没有坏。
- Contract: Go build tag 契约——默认 `go test ./...` 不会跑这里；要显式传 `-tags=integration` 加 `fast`、`release` 或 `library` 之一，测试文件才进入编译和执行。
- Open first: `integration/README.md`，因为从目录名只能猜到“集成测试”，猜不到三种 scoped tag 的覆盖范围、默认禁用规则，以及 Windows 必须自己起 server 这类运行约束。

测试告诉你代码是否可靠，仓库外层的协作规则则告诉人如何参与。

**.github/ — 仓库协作元数据抽屉，不是产品代码。**
- Purpose: 让外部用户和贡献者知道去哪求助、去哪报问题，并让 GitHub 显示正确的 issue 入口。
- Contract: GitHub 契约——GitHub 会读取 `.github/ISSUE_TEMPLATE/config.yml` 来生成 issue 模板配置和联系链接；这里的文件名和位置是工具规定，不是团队随便起的。
- Open first: `.github/ISSUE_TEMPLATE/config.yml`，因为它用几行配置决定了“空白 issue 是否允许”和“点 Help/Troubleshooting 会跳去哪”；从产品代码里完全看不出这些外部协作规则。

## 3. Trace one ticket across every layer it touches

我选的 ticket：**桌面端“禁用云功能”开关要安全落盘，并和共享配置层使用同一套来源判断**。

用户价值：用户切换云开关时，不会把 `~/.ollama/server.json` 里其他设置冲掉；排查“为什么云端不可用”时，能明确看到是环境变量、配置文件，还是两者共同生效。

按请求流涉及的文件：

1. `app/store/cloud_config.go` — 桌面设置入口/store 层：`CloudDisabled`、`CloudStatus` 调用共享 `envconfig` 判断来源；`SetCloudEnabled` 委托共享写入并在成功后刷新配置缓存。
2. `envconfig/config.go` — 共享业务逻辑与数据落盘层：集中实现 `NoCloud`/`NoCloudSource` 的 `env OR config` 优先级，并提供保留未知键的 `server.json` 写入和 `ReloadServerConfig`。
3. `envconfig/config_test.go` — 共享配置层测试：覆盖 `none/env/config/both`、无效 JSON 忽略、写入后缓存刷新。
4. `app/store/cloud_config_test.go` — 桌面 store 测试：覆盖 `CloudStatus` 来源、`SetCloudEnabled` 保留其他 JSON 键、写后桌面端立即看到新状态。

这个 ticket 没有额外的后台任务或渲染输出层；最终输出就是写回的 `server.json` 和 `CloudStatus` 的返回值。
