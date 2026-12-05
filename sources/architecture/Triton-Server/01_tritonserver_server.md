# Chapter 1: TRITONSERVER_Server

你在终端敲下 `tritonserver --model-repository=/models`，几秒后日志里冒出 `Started HTTPService`。然后你用 curl 发一个 JSON 到 `/v2/models/resnet50/infer`，几百毫秒后拿到一组分类概率。

问题来了：HTTP 层只是把 JSON 翻译成结构体而已，它凭什么知道 resnet50 在哪个 GPU 上、输入张量该塞到哪里、要排多久的队？中间那个「知道一切」的东西，就是 `TRITONSERVER_Server`。

把它想成餐厅厨房：前台（HTTP/gRPC 服务员）把订单递进去，厨房负责找食材（模型）、安排灶台（模型实例）、按顺序出菜（调度），最后把菜装盘端出来（响应）。前台不需要知道后厨有几个灶，后厨也不关心客人是堂食还是外卖。

## 一个不透明句柄，一个进程级对象

打开 `src/main.cc`，你不会看到 `TRITONSERVER_Server` 的结构体定义。你只会看到一个指针：

```cpp
// Create the server...
TRITONSERVER_Server* server_ptr = nullptr;
FAIL_IF_ERR(
    TRITONSERVER_ServerNew(&server_ptr, triton_options.get()),
    "creating server");

std::shared_ptr<TRITONSERVER_Server> server(
    server_ptr, TRITONSERVER_ServerDelete);
```

（`src/main.cc:511-518`）

这就是 C API 的经典手法：**不透明指针（opaque pointer）**。头文件 `triton/core/tritonserver.h` 里只有 `typedef struct TRITONSERVER_Server_Object TRITONSERVER_Server;` 之类的声明，真实字段藏在 core 库内部（具体类名待核，不在本仓库中）。对外你只能通过 `TRITONSERVER_ServerNew`、`TRITONSERVER_ServerStop` 这类函数操作它。

好处很直接：库可以随便改内部结构，只要你重新链接；Python 包装（`python/openai/openai_frontend/main.py` 里的 `tritonserver.Server`）、pybind 前端（`src/python/tritonfrontend/_c/tritonfrontend_pybind.cc`）都能直接拿到同一个 `TRITONSERVER_Server*` 指针。

注意第二行：创建完之后立刻交给 `std::shared_ptr`，删除器是 `TRITONSERVER_ServerDelete`。这个细节很关键，后面会讲。

## 它到底封装了什么

官方描述是「模型加载、请求调度、响应返回」。拆开看：

**模型加载。** server 创建时（`TRITONSERVER_ServerNew`）就会去扫描 `--model-repository` 指定的目录，把每个模型的 `config.pbtxt` 读进来、加载后端、分配显存。之后如果开了轮询，主循环会定时戳它：

```cpp
while (!triton::server::signal_exiting_) {
  if (g_triton_params.repository_poll_secs_ > 0) {
    TRITONSERVER_ServerPollModelRepository(server_ptr);
  }
  // ... 等一个条件变量，最多等 poll 间隔
}
```

（`src/main.cc:535` 附近，行号待核）

这就是模型热更新的全部秘密——没有文件监听、没有 inotify，只有一个定时器在轮询。

**请求调度。** 每个前端把收到的请求翻译成 `TRITONSERVER_InferenceRequest`，加上输入张量、请求的输出名、优先级、超时，然后调用 `TRITONSERVER_ServerInferAsync`。注意是 **Async**：调用立刻返回，结果通过回调送回来。HTTP 线程把请求丢进去就可以去处理下一个连接了，这正是 Triton 能扛住大量并发请求的前提。

**响应返回。** 计算完了，模型需要一块内存写输出。谁来给？由调用方注册的 **Response Allocator** 决定。`src/simple.cc` 里的 `ResponseAlloc` / `ResponseRelease` 是最小示例，`src/http_server.h` 里的 `AllocPayload`、`InferResponseComplete` 是 HTTP 版本。如果请求用了共享内存，allocator 会直接把客户端注册的地址返回给模型——数据零拷贝地写进那块内存，网络层再从那里发给客户端。

## 一次推理的完整链路

把上面三段串起来：

```mermaid
sequenceDiagram
    participant C as Client
    participant F as Frontend
    participant S as Server
    participant M as Model
    participant A as Allocator
    C->>F: 发送推理请求
    F->>S: 翻译并异步提交
    S->>M: 入队并调度到模型实例
    M->>A: 请求输出缓冲区
    A-->>M: 返回内存地址
    M-->>S: 计算完成
    S-->>F: 触发响应回调
    F-->>C: 序列化为 JSON 返回
```

画成图才发现，「前台」和「后厨」之间只有两次真正的交互：一次是提交请求，一次是收响应。中间所有的事情——批处理合并、GPU stream 分配、KV cache 复用——都被 server 挡在门后了。

## 生命周期：为什么处处是 shared_ptr

回到 `src/main.cc`，创建完 server 之后发生的事，顺序是有讲究的：

```cpp
auto shm_manager = std::make_shared<triton::server::SharedMemoryManager>(...);  // 508
TRITONSERVER_ServerNew(&server_ptr, triton_options.get());                       // 513
StartTracing(&trace_manager);                                                    // 521
triton::server::RegisterSignalHandler();                                         // ~525
StartEndpoints(server, trace_manager, shm_manager);                              // ~530
```

（`src/main.cc`，部分行号待核）

`shm_manager` 先于 server 建好；`trace_manager` 在 server 创建后启动，但 **server 必须先于 endpoint 存在**——因为 `StartHttpService` 的签名就是 `const std::shared_ptr<TRITONSERVER_Server>& server`（`src/main.cc:130-136`）。HTTP 服务器、gRPC 服务器、metrics 服务器内部都各存一份 `shared_ptr` 副本。

为什么？因为这些 endpoint 跑在独立的线程池里，可能在你按下 Ctrl-C、主线程开始拆房子的时候，还有一个请求正卡在 `InferResponseComplete` 里。引用计数保证：最后一个持有者释放时，server 才真正析构。

退出流程也印证了这一点：

```cpp
StopEndpoints(&exit_timeout_secs);
TRITONSERVER_ServerSetExitTimeout(server_ptr, exit_timeout_secs);
TRITONSERVER_Error* stop_err = TRITONSERVER_ServerStop(server_ptr);
```

（`src/main.cc` 接近文件末尾，行号待核）

先停前端（不再收新请求），把超时时间告诉 server，再让 server 排空在途请求。顺序反过来的话，前端可能还在往一个已经不收请求的调度器里塞东西。

## 和其它组件的关系

`TRITONSERVER_Server` 是这八章里唯一一个「什么都沾一点」的对象，所以它周围的组件最好一次性认清：

- [TRITONSERVER_ServerOptions](02_tritonserver_serveroptions.md) 是它的**构造参数**，在 `ServerNew` 之前建好，用完立刻删（`src/simple.cc` 里那套 `ServerOptionsNew` / `ServerOptionsDelete`）。
- [SharedMemoryManager](03_sharedmemorymanager.md) 管的是「盘子」——客户端注册的共享内存块，让输出不用经过 CPU 中转。
- [TraceManager](04_tracemanager.md) 记录每个请求在各阶段的耗时。
- [HTTPServer](05_httpserver.md) / [HTTPAPIServer](06_httpapiserver.md) 是它的 HTTP 前台。
- [triton::server::grpc::Server](07_triton_server_grpc_server.md) 是 gRPC 前台。
- [LLMEngine](08_llmengine.md) 活在 Python 层，通过 `tritonserver` 包装间接持有同一个 server 指针。

看 `src/main.cc` 就会发现，`main()` 其实只做三件事：建 server、拉起一堆 endpoint、然后在一个 `while` 里等信号。真正的业务逻辑一行都没有。

## 设计取舍

**为什么是 C API + 不透明指针？** Triton 要能被 C++、Python、Go、Rust 同时调用，还要保证 ABI 稳定（升级 libtritonserver.so 不用重编客户端）。代价是：错误只能通过 `TRITONSERVER_Error*` 返回值传递，忘了 `TRITONSERVER_ErrorDelete` 就泄漏；没有异常、没有 RAII，所有资源都得手动配对。`src/main.cc:512-518` 那三行 `shared_ptr` 就是在给 C API 补 C++ 的 RAII。

**为什么一个进程只有一个 server？** 模型只加载一次，GPU 显存不重复占用，所有前端共享同一个批处理队列——这是吞吐的来源。代价是**没有租户隔离**：HTTP 前端被打满时，gRPC 前端的请求也得在同一个调度队列里排队。要继续扩，只能靠多进程或者 priority 参数（`TRITONSERVER_InferenceRequestSetPriorityUInt64`，见 `src/grpc/infer_handler.cc` 里 `priority` 参数的解析）。

**为什么是异步 + 回调？** 同步接口意味着「一个 HTTP 线程 = 一个在途请求」，线程数就是并发上限。异步接口让一个线程挂起成百上千个请求，CPU 只负责搬运数据，等待发生在调度器里。代价是回调地狱：`src/http_server.h` 里的 `InferRequestClass` 必须手动维护 `shm_regions_info_` 的生命周期，请求结束前不能让共享内存被注销。

**代价什么时候会咬人？** 在途请求数暴涨时，每个请求都持有一份 `shared_ptr<TRITONSERVER_Server>` 和若干 `shared_ptr<SharedMemoryInfo>`，引用计数的原子操作会成为热点；同时 `ServerStop` 的等待时间等于最长的那一个在途请求，所以 `SetExitTimeout` 是硬性保护，不是可选项。

## 面试视角

**Q1：`TRITONSERVER_Server` 为什么设计成不透明指针，而不是暴露一个 C++ 类？**

先讲机制：头文件只声明不定义，客户端拿到的永远是指针，所有操作走 `TRITONSERVER_ServerXxx` 函数。再讲取舍：这样 ABI 稳定、能跨语言绑定（Python / Go 都只认 C 符号），内部实现随便改。最后讲边界：失去类型安全和 RAII，错误码、内存释放全靠调用方自觉；真要用得舒服，得像 `src/main.cc:517` 那样自己包一层 `shared_ptr`。
*常见误区*：答成「为了隐藏实现细节 / 封装性」。封装只是副产品，真正的驱动力是 **ABI 兼容和语言无关性**——同一个 `.so` 要让 5 种语言的客户端都能链接。

**Q2：一个 HTTP 推理请求从进来到返回，经过哪些层？**

按顺序说：evhtp 收到请求 → `HTTPAPIServer::Handle` 解析协议、校验参数 → 构造 `TRITONSERVER_InferenceRequest` 并挂上 allocator 回调 → `TRITONSERVER_ServerInferAsync` 提交给调度器 → 调度器做动态批处理、派发到模型实例 → 模型通过 allocator 申请输出内存 → 完成后触发 `InferResponseComplete` → HTTP 层序列化成 JSON 写回 socket。关键点是**提交之后调用线程就返回了**，回调可能发生在完全不同的线程上。
*常见误区*：说成「HTTP 线程一路同步算完再返回」。这会把整个异步调度模型误解成同步 RPC，也解释不了为什么需要引用计数保活。

**Q3：为什么 endpoint 里存的是 `shared_ptr<TRITONSERVER_Server>` 而不是裸指针？**

因为 server 的析构和 endpoint 的线程是并发的。`StopEndpoints` 先停前端（`src/main.cc` 的 `StopEndpoints` 重载），但已经在飞的请求可能还在回调里引用 server；共享所有权保证最后一个使用者退出后才真正 `TRITONSERVER_ServerDelete`。代价是每次拷贝 `shared_ptr` 都要动原子引用计数，高并发下是可见的开销。
*边界*：如果 server 只被单线程使用，这套机制纯属浪费——这也是为什么 `src/simple.cc` 这种单线程示例只需要一个 `shared_ptr` 就够了。

**Q4：模型仓库里有新模型，Triton 怎么发现？**

不是文件监听，是**轮询**：`main()` 的等待循环里，只要 `repository_poll_secs_ > 0` 就调用 `TRITONSERVER_ServerPollModelRepository`（`src/main.cc:535` 附近，行号待核），它内部比对各模型的版本目录，发现新增就加载、发现缺失就卸载。轮询间隔就是「模型上线延迟」的上界，也是磁盘 stat 调用的频率。间隔设成 0 就完全不轮询，只能靠显式 load/unload API。
*常见误区*：说「inotify 监听到文件变化」。Triton 没有用 inotify，这也是为什么在 NFS 上也能工作。

**Q5：Ctrl-C 之后，server 是怎么优雅退出的？**

先由信号处理器置 `signal_exiting_` 唤醒主循环，然后 `StopEndpoints(&exit_timeout_secs)` 让 HTTP 停止接新连接、gRPC 进入 graceful stop，同时把剩余超时时间算出来；`TRITONSERVER_ServerSetExitTimeout` 把这个期限交给 core，`TRITONSERVER_ServerStop` 开始排空在途请求，超时就强杀。排空失败（返回 error）时 `main` 直接 `exit(1)`，因为这时线程和状态可能已经不一致了。
*常见误区*：以为 `TRITONSERVER_ServerStop` 是无条件立即停。它是有超时的，超时值正是从 `--exit-timeout-secs` 一路传下来的。

---

现在你知道厨房长什么样了：一个对象，三个职责，一堆线程围着它转。但厨房的规矩——开几个灶、从哪里进货、要不要留样、允许谁进后门——并不写在厨房里，而是写在开业前递交的那张配置单上。下一章我们打开这张单子：[TRITONSERVER_ServerOptions](02_tritonserver_serveroptions.md)，看看 `--model-repository`、`--load-model`、`--exit-timeout-secs` 这些参数最终是怎么变成 server 的行为的。