# Chapter 2: TRITONSERVER_ServerOptions

假设你已经跑起了 Triton，`curl` 也能通。现在你决定把模型仓库从 `/models` 换到 `/data/models-v2`，并把 verbose 日志从 0 调到 1，看看加载器到底卡在哪一步。问题是：你要在什么位置表达这两个诉求？

你可能会自然地想到「等 server 跑起来再改」。但只要看过 [第 1 章](01_tritonserver_server.md)里 `src/main.cc` 的骨架就知道，`TRITONSERVER_Server` 是不透明句柄，一旦 `TRITONSERVER_ServerNew` 返回，它的内部状态（已加载的模型、初始化好的 backend、GPU 显存和连接）就锁死了。你没有任何 C API 允许在运行时切换模型仓库路径。

所以真正的答案是：你必须**在厨房开门之前把菜单定下来**。这份「菜单」就是 `TRITONSERVER_ServerOptions`。本章把这份菜单拆开：它由什么组成、为什么它必须比 server 先创建、后销毁，以及在什么情况下你会踩坑。

## 一个「一次性」的配置抽屉

先看 `src/simple.cc` 里最精简的用法。这是整个 Triton C API 生态里使用 ServerOptions 的标准范本：

```cpp
TRITONSERVER_ServerOptions* server_options = nullptr;
FAIL_IF_ERR(
    TRITONSERVER_ServerOptionsNew(&server_options),
    "creating server options");
FAIL_IF_ERR(
    TRITONSERVER_ServerOptionsSetModelRepositoryPath(
        server_options, model_repository_path.c_str()),
    "setting model repository path");
```

这段在 `src/simple.cc:479-487` 附近（行号依编译配置，落在 main 函数中段）。三段话概括它的模式：

1. `ServerOptionsNew` 出一个空抽屉；
2. 一堆 `ServerOptionsSetXxx` 往抽屉里塞配置；
3. 最后 `TRITONSERVER_ServerNew(&server_ptr, server_options)` 拿抽屉去装配 server。

装配完成后，**抽屉本身立刻作废**。`src/simple.cc:520` 附近直接调用了 `TRITONSERVER_ServerOptionsDelete(server_options)`，server 里保存的只是它需要的那份内部拷贝，不是指针引用。

这跟常见的 builder 模式不同：很多框架在 build 之后还能「改 builder 再 build 一次」。Triton 的反模式在这里——**ServerOptions 就是一次性物品**，用后即焚，如果你还持有指针再调 Set，属于未定义行为。这种设计看似粗暴,但恰好对应了 Triton「server 一旦创建，配置不可变」的核心不变量。

## 抽屉里到底有什么

回到 `src/simple.cc:489-518` 附近，一份典型的最小配置长这样（已收窄）：

- `SetModelRepositoryPath` —— 模型仓库的绝对路径
- `SetBackendDirectory` —— `/opt/tritonserver/backends`,里面装着 `tensorrtllm`、`pytorch`、`python` 这些后端 `.so`
- `SetRepoAgentDirectory` —— 仓库代理目录,负责「模型版本管理」这类钩子
- `SetLogVerbose` —— 日志等级
- `SetStrictModelConfig` —— 是否强制每个模型必须有 `config.pbtxt`
- `SetMinSupportedComputeCapability` —— 最低要求的 CUDA Compute Capability

后面这条尤其容易被忽略。`src/simple.cc:513` 会用一个宏 `TRITON_MIN_COMPUTE_CAPABILITY` 填充默认值。这个值来自编译期,不是运行期探测——意味着你在 A100 上编译的 binary,如果推到 V100 上跑,它会**拒绝启动**,而不是给你一个含糊的 `cudaErrorNoKernelImageForDevice`。这类「早失败」的设计在 GPU 推理服务里是救命的。

## 从命令行到抽屉：两次转手

`src/main.cc` 的启动路径比 `simple.cc` 多一层。CLI 参数 (`--model-repository`、`--log-verbose`、`--backend-directory`) 并不是直接塞进 ServerOptions,而是先落进 `triton::server::TritonServerParameters` 这个中间层。`src/main.cc:350-360` 附近的代码：

```cpp
triton::server::TritonParser tp;
try {
  auto res = tp.Parse(argc, argv);
  g_triton_params = res.first;
}
```

然后是真正的封装点,`src/main.cc:373` 附近：

```cpp
triton_options = g_triton_params.BuildTritonServerOptions();
```

`g_triton_params` 是一个**兜底对象**——所有 CLI flag 都有默认值,`Parse` 只覆盖用户显式提供的那些。`BuildTritonServerOptions` 才负责把这份平坦的参数结构体翻译成 C API 的抽屉。为什么要分两层?

- `TritonParser` 能独立单测,不需要链接 `libtritonserver`；
- 不同前端(in-process Python、`tritonfrontend` 包)可以复用 `TritonServerParameters` 里的逻辑,而不是各自从零调 `ServerOptionsSetXxx`；
- 未来新增 flag 时,只需要改「参数层」+「Build 函数」两处,不必碰主流程。

## 生命周期顺序为什么这么硬

有一条顺序不能颠倒：**ServerOptions 必须先于 server 创建,后于 server 销毁**。

- **先于**:`TRITONSERVER_ServerNew` 会把抽屉里的字段全部读出来做校验。比如模型仓库路径必须是一个已存在的目录,backend 目录必须至少能找出一个 `.so`,min compute capability 必须能被当前 driver 满足。任何一项失败,`ServerNew` 直接返回 `TRITONSERVER_Error`。
- **后于**:这看起来很奇怪,既然已经 `Delete` 了,为什么还要求「后于 server 销毁」?因为 `ServerNew` 里有些字段会被**引用计数式持有**(比如 trace 配置的 `std::shared_ptr`),销毁顺序错了会导致 `libtritonserver` 内部状态不一致。`main.cc:374` 用 `ManagedTritonServerOptionPtr` 这个 RAII 包装来保证:无论中间是否抛异常,抽屉一定会被 Delete。

`src/main.cc:398` 附近那行 `TRITONSERVER_ServerNew(&server_ptr, triton_options.get())` 是关键交接点。过了这行,server 就完全掌管了自己从抽屉里读出来的所有配置。想改模型仓库?只能重开一个进程。

## 一次完整的握手

```mermaid
sequenceDiagram
    participant CLI as Command Line
    participant Parser as TritonParser
    participant Params as ServerParameters
    participant Options as ServerOptions
    participant Server as TRITONSERVER_Server

    CLI->>Parser: pass argv arguments
    Parser->>Params: populate parameter fields
    Params->>Options: build options drawer
    Options->>Server: read and validate fields
    Server->>Options: server takes internal copy
    Options-->>Params: drawer can be deleted
    Server->>Server: load models and start backends
```

注意最后两步:Options 在 Sequence 结束时被「还」给了 Params 层(实际是 Delete),而 Server 内部持有一份独立的拷贝,和原来的抽屉再没有指针关系。

## 设计取舍

**为什么不做成「运行时可变更」的配置对象?**

一个从 web 服务框架(Spring Boot、Django settings)迁移过来的工程师本能会问:为什么不能像 `app.config['X'] = Y` 那样在运行时改配置?因为 Triton 的 configuration 是被「深度绑定」到运行态的:

- backend 的 `.so` 一旦被 `dlopen`,后面切换 backend 目录意味着完全卸载 + 重新加载所有模型,期间所有 in-flight 请求都要失败；
- 模型仓库路径决定了 `ModeControl` 的轮询根目录,切换它等于清空内存里所有模型,不只是改一个字符串;
- 计算能力下限会被编进 CUDA context 创建时的属性,运行时改不了。

如果允许改,要么每次 Set 都触发一次「软重启」,要么你就得接受「配置看起来变了但实际没生效」的 bug 类。两条路都是坑,所以 NVIDIA 选了最土但最稳的一条:一次性。

**代价是什么?**

代价是 `main.cc` 里的这段启动逻辑无法被「热更新」。你在 Kubernetes 里滚动发布时,老 pod 的模型会一直被 hold 到新 pod 完全 ready 才断流;如果你想做「同一个进程里跑 A/B 两个模型仓库」,只能起两个 `TritonServer` 实例——`ServerNew` 允许你创建多个 server,但每个都独立持有自己的 Options 抽屉。

**在什么负载下会崩?**

- 如果你把 `SetMinSupportedComputeCapability` 设得过低(比如 `5.0`),而你的 engine 依赖一批走 Tensor Core 的 kernel,server 会启动成功,但**第一次推理时**才在 GPU 上崩,日志里只有晦涩的 `cudaErrorNoKernelImageForDevice`。所以不要为了「兼容更多 GPU」把这个值调低——它就是用来挡这个的。
- `SetStrictModelConfig(true)` 在动态模型仓库(反复增删模型)里会放大运维错误:一个缺 `config.pbtxt` 的模型会卡住整个 reload。如果你日常需要在 CI 里 push 半成品模型,考虑设为 `false` 让 server 从 ONNX/TRT engine 里探测。

## 面试视角

**Q1:为什么 `TRITONSERVER_ServerOptionsNew` 和 `TRITONSERVER_ServerNew` 是两次调用,而不是一个函数?**

参考答案骨架:ServerOptions 的构建过程允许分步 Set、允许失败重试、允许不同前端复用同一套 parameter 到 options 的翻译;`ServerNew` 则是重量级的、有副作用的操作——加载 `dlopen`、探测 GPU driver、读取模型仓库。把两侧拆开,可以让校验(轻)和装配(重)解耦,也让错误信息更具体(是「你的路径错了」还是「你的 CUDA 版本不够」)。

常见坑:有人会把 Options 的创建放在 server 创建之后,或者复用同一个 Options 创建两个 server——在某些 trace 场景下会得到「配置看起来生效了但实际没生效」的 bug。

**Q2:ServerOptions 在 `ServerNew` 之后还能不能改?**

不能。`ServerNew` 内部对需要的字段做了深拷贝或值语义持有,后续修改原始抽屉不会影响已创建的 server,而且再调任何 `SetXxx` 都是未定义行为。正确做法是 Delete,让 RAII 兜住。

**Q3:`SetMinSupportedComputeCapability` 和 `SetStrictModelConfig` 分别挡哪一类错误?**

前者挡「硬件不支持 kernel」,后者挡「模型定义缺失」。前者是**二进制兼容性**,后者是**配置完整性**。它们在 ServerNew 的不同阶段失败:前者在 CUDA context 初始化时,后者在遍历模型仓库解析 config 时。

常见坑:把 `min_compute_capability` 当作「能跑就行的提示」,实际上它会**阻断整个 server 启动**,而不只是拒绝某个模型。

**Q4:为什么 `main.cc` 要经过 `TritonServerParameters` 这一层再 Build?**

因为 CLI 参数解析是**文本领域**的事情,而 C API 是**类型领域**的事情。`TritonParser` 负责把 `"--log-verbose=1"` 拆成 `log_verbose_ = 1`,不依赖 `libtritonserver`;`BuildTritonServerOptions` 负责把结构体翻译成 C API 的 setter 序列。这层间接让 CLI 解析、in-process Python 前端 (`tritonfrontend` 包里的 `Options`)、C++ 库使用方这三个入口可以共享同一套「参数→options」的翻译逻辑,而不是三份重复的 setter 代码。

**Q5:如果我需要在运行时切换模型,应该怎么办?**

不能用 ServerOptions。你有两条路:(1) `ModelControlMode.EXPLICIT` + `TRITONSERVER_ServerLoadModel` / `UnloadModel`,在**同一个 server** 里做模型管理;(2) 起第二个 `TritonServer` 实例,用不同的 Options 抽屉,然后在前端做路由。第 (1) 条适合同仓库增删模型,第 (2) 条适合彻底隔离的场景。

## 接下来

厨房菜单已经敲定:模型仓库在哪、backend 从哪来、计算能力限制多少。但菜单里还有一格没写——**客人共享的那张桌子**。Triton 的 SharedMemory 机制让客户端可以把 tensor 数据放在一块双方都能访问的内存里,避免每次推理都 copy 一遍。这块内存由谁管、什么时候注册、什么时候释放?

下一章 [SharedMemoryManager](03_sharedmemorymanager.md) 会顺着这个线头往下走,看看 Triton 是如何在 system memory 和 CUDA IPC 之间穿针引线的。