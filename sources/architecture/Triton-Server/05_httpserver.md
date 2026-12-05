# Chapter 5: HTTPServer

你在终端敲下 `curl -X POST http://localhost:8000/v2/models/resnet50/infer -d @req.json`，几百毫秒后拿到结果。中间发生了什么？

上一章说过，[TraceManager](04_tracemanager.md) 会给这条请求记一笔时间线；再往前，[TRITONSERVER_Server](01_tritonserver_server.md) 负责真正执行推理；[SharedMemoryManager](03_sharedmemorymanager.md) 负责把大块数据零拷贝搬进来。但所有这些组件，都没有一个字节愿意主动去碰 TCP socket。

那么，是谁在 8000 端口上 `listen`？是谁把二进制字节流切分成 HTTP 报文？是谁在收到一个 URI 后决定「这条路归治理接口，那条路归推理接口」？

答案是一层很薄的类：`HTTPServer`。它在 `src/http_server.h:80` 声明。本章就讲这一层。

## 前台不炒菜

把 Triton 想成一栋写字楼。`HTTPServer` 是大堂前台：

- 它管的是**门**：端口监听、连接进出、线程池。
- 它**不办业务**：不知道 resnet50 在哪个 GPU 上，也不解析 JSON 张量。
- 它只做一件事：看到有人进来，把访客引导到对应窗口。

这个「引导」在代码里就一行抽象：纯虚函数 `Handle(evhtp_request_t* req)`（`src/http_server.h:104`）。谁来继承它，谁就决定「这栋楼里有哪些窗口」。

## 它在启动流程里的位置

[第 1 章](01_tritonserver_server.md)讲过，`TRITONSERVER_ServerNew` 之后 server 已经固化；[第 2 章](02_tritonserver_serveroptions.md)讲过配置必须在开门前定好；[第 4 章](04_tracemanager.md)讲过 TraceManager 是在 server 之后才创建的。`HTTPServer` 属于第四类时序：**它比 server 更晚，因为它要拿着 server 的句柄才能干活。**

`src/main.cc` 里有三个全局句柄，分别代表三种「前台」：

```cpp
std::unique_ptr<triton::server::HTTPServer> g_http_service;
std::unique_ptr<triton::server::HTTPServer> g_metrics_service;
std::unique_ptr<triton::server::HTTPServer> g_sagemaker_service;
```

注意类型：三个都是 `HTTPServer`，但行为完全不同。这正是基类存在的意义——上层只认「前台」这个角色，不认具体是哪家前台。

启动动作发生在 `StartHttpService` 里：先 `HTTPAPIServer::Create(...)` 构造一个具体子类，再调 `(*service)->Start()` 真正开张。失败时 `service->reset()` 回滚。这个「先 Create 再 Start，失败就 reset」的三段式，是 Triton 里所有 endpoint 的统一节奏。

## 三件事：Start、Stop、Handle

整个基类对外只暴露三个动作，接口极窄（`src/http_server.h:82`）：

```cpp
virtual ~HTTPServer() { IGNORE_ERR(Stop()); }

TRITONSERVER_Error* Start();
TRITONSERVER_Error* Stop(
    uint32_t* exit_timeout_secs = nullptr,
    const std::string& service_name = "HTTP");
```

三个细节值得留意。

**第一，析构函数里兜底调用 `Stop()`。** 如果调用方忘了停，析构时也不会泄漏 socket 和线程。`IGNORE_ERR` 是因为析构函数不能抛异常，错误只能丢弃。

**第二，`Stop` 接受一个 `exit_timeout_secs` 指针。** 它不是「最多等这么久」，而是「最多等这么久，并把实际用掉的时间写回给你」。`main.cc` 的 `StopEndpoints(&exit_timeout_secs)` 拿到这个回写值，再传给 `TRITONSERVER_ServerSetExitTimeout`，让 core 知道前端已经消耗了多少退出预算。这是一个很实用的设计：优雅退出有全局预算，各组件依次扣减。

**第三，`Handle` 是纯虚的。** 基类不给任何默认实现。前台不能自己决定把客人送到哪个窗口，这是建筑图纸的事，不是前台的事。

## 监听：一个端口，几个线程

构造函数（`src/http_server.h:90`）的五个参数基本就是「这栋楼怎么开门」：

```cpp
explicit HTTPServer(
    const int32_t port, const bool reuse_port, const std::string& address,
    const std::string& header_forward_pattern, const int thread_cnt)
```

- `port` / `address`：绑哪个地址的哪个端口。
- `reuse_port`：对应 `SO_REUSEPORT`。允许多个进程绑同一个端口，由内核分发连接。Triton 用它支持多实例部署——比如起 4 个进程都绑 8000，每个只跑一个模型的子集，客户端不用改 URL。
- `thread_cnt`：事件线程数量，用于吞吐调优。
- `header_forward_pattern`：一个正则字符串，编译成 `re2::RE2 header_forward_regex_`（`src/http_server.h:122`）。它决定哪些 HTTP header 会被透传给 backend。细节留到 [HTTPAPIServer](06_httpapiserver.md)。

成员变量里还藏着一个关键结构（`src/http_server.h:124`）：

```cpp
evhtp_t* htp_;
struct event_base* evbase_;
std::thread worker_;
evutil_socket_t fds_[2];
event* break_ev_;
```

`evbase_` 是 libevent 的事件循环，`htp_` 是 evhtp 的服务器对象，`worker_` 是跑这个循环的线程。`fds_[2]` 是一对自管道（self-pipe），`break_ev_` 挂在上面的读端。

为什么需要自管道？因为 `event_base_loopbreak` 不是线程安全的。`Stop()` 通常由主线程调用，而事件循环在 `worker_` 线程里转，**你不能从外面直接叫停**。于是前台收到「关门」指令后，往 `fds_[1]` 写一个字节；事件循环读到这个字节，触发 `StopCallback`，由**循环自己**调用 loopbreak 退出。就像你不能冲进正在开会的会议室喊散会，只能递一张纸条进去。

## 连接台账：conn_cnt_ 与 accepting_new_conn_

优雅退出最难的部分不是「停止接受」，而是「什么时候算停干净了」。`HTTPServer` 用两个字段做台账（`src/http_server.h:130`）：

```cpp
std::mutex conn_mu_;
uint32_t conn_cnt_;
bool accepting_new_conn_;
```

配套两个 evhtp 钩子（`src/http_server.h:114`）：

```cpp
static evhtp_res NewConnection(evhtp_connection_t* conn, void* arg);
static evhtp_res EndConnection(evhtp_connection_t* conn, void* arg);
```

退出分两步走：

1. **关门**：把 `accepting_new_conn_` 置 false，不再接新连接。
2. **送客**：等 `conn_cnt_` 归零，或者等超时。已经在处理的请求跑完，不硬砍。

为什么用 `std::mutex` 而不是 `std::atomic`？因为这里要的是**两个字段的一致性**：判断「还能不能接新连接」必须和「当前有几个连接」在同一个临界区里读，否则会出现「刚检查完计数为 0，另一个线程正好接进来一个连接」的竞态。代价是每条连接两次加锁，但这个量级对网络 IO 来说完全可以忽略。

## 从 C 回调到 C++ 虚函数：Dispatch

evhtp 是 C 库，它的回调签名是 `void (*)(evhtp_request_t*, void*)`。基类本身不注册 `Handle`，而是注册一个静态桥接函数（`src/http_server.h:101`）：

```cpp
static void Dispatch(evhtp_request_t* req, void* arg);
```

`arg` 是 `this` 指针（构造时传进去的），`Dispatch` 把它转回 `HTTPServer*`，然后调用虚函数 `Handle(req)`。这是 C 库与 C++ 多态之间的标准桥接手法：**C 侧只认识一个函数指针和一个 `void*`，C++ 侧在这两个东西上重建类型信息。**

一旦 `Handle` 被调用，基类的职责就结束了。真正解析 `/v2/models/.../infer`、拆 JSON、找 shared memory region 的，是子类。

## 一次请求的完整时序

```mermaid
sequenceDiagram
    participant C as Client
    participant H as HTTPServer
    participant L as EventLoop
    participant S as Subclass
    participant T as TritonServer
    C->>H: Send POST infer request
    H->>L: Accept connection on listening socket
    L->>H: Invoke dispatch callback with request
    H->>S: Call virtual handle method
    S->>T: Submit inference request
    T-->>S: Return response
    S-->>C: Write JSON response
```

请注意这张图里 `HTTPServer` 出现了两次，但它做的事都极轻：一次是把连接交进循环，一次是把请求转给虚函数。它就像一个真的前台——登记、指路、结束。

## 四个前台，一个底座

打开 `src/http_server.h` 往下翻，你会看到同一个基类至少有这些子类：

| 子类 | 用途 | 端口默认值 |
|---|---|---|
| `HTTPMetricsServer` | Prometheus 指标 `/metrics` | 8002 |
| `HTTPAPIServer` | KServe v2 推理协议 | 8000 |
| `SagemakerAPIServer` | SageMaker 兼容协议 | 8080 |
| `VertexAiAPIServer` | Vertex AI 兼容协议 | 8080 |

四个协议天差地别：metrics 只回纯文本，KServe 要处理二进制张量和 JSON，SageMaker 有自己的一套 URL 约定。但它们在「如何监听端口、如何统计连接、如何优雅退出」上完全一样。

`HTTPMetricsServer` 是最小的那个子类，小到可以整段看完（`src/http_server.h:137` 起）：

```cpp
explicit HTTPMetricsServer(
    const std::shared_ptr<TRITONSERVER_Server>& server, const int32_t port,
    std::string address, const int thread_cnt)
    : HTTPServer(
          port, false /* reuse_port */, address,
          "" /* header_forward_pattern */, thread_cnt),
      server_(server), api_regex_(R"(/metrics/?)")
```

注意它把 `reuse_port` 写死成 `false`：metrics 端口不需要多进程分担，而且如果允许多实例绑同一端口，`curl /metrics` 会随机打到不同进程，指标就不完整了。一个构造参数的选择，背后是一个运维语义的决策。

## 大请求体与 chunked：两个防御钩子

基类里还有两个容易被忽略的静态函数（`src/http_server.h:109`）：

```cpp
static evhtp_res ChunkCountIncrement(
    evhtp_request_t* req, uint64_t chunk_len, void* arg);
static evhtp_res DiscardRequestBody(
    evhtp_request_t* req, evbuffer* buffer, void* arg);
```

从命名和注释看，`ChunkCountIncrement` 是为 `Transfer-Encoding: chunked` 准备的：限制非空 chunk 的数量。为什么需要它？因为 chunked 编码没有 `Content-Length`，海量非空 chunk 会带来处理开销。这个计数不限制 body 总大小，单个巨大 chunk 和大量零长度 chunk 的处理需由其他逻辑说明。

`DiscardRequestBody` 则处理另一个细节：当你已经决定拒绝这个请求（比如超过 `HTTP_DEFAULT_MAX_INPUT_SIZE`，见 `src/common.h:76`，默认 64MB），你不能直接关连接——那会让客户端看到的是「连接被重置」而不是一个清晰的 413 响应。正确做法是**边读边丢**，把 body 读完，再回错误，让 HTTP 连接状态保持干净。

（这两个钩子的完整注册与触发时机在 `http_server.cc` 里，本仓库快照未包含该文件，具体行号「待核」。）

## 设计取舍

**为什么用一个薄基类，而不是每个协议各写一套监听？**

因为「监听 + 连接管理 + 优雅退出」这三件事的正确性极难验证，且与业务无关。如果 Metrics 服务和 KServe 服务各写一遍 `SO_REUSEPORT`、各写一遍自管道唤醒、各写一遍连接计数，就会出现「metrics 能优雅退出但推理不能」这种荒谬的不一致。共享基类的收益不在于少写代码，而在于**只在一个地方验证正确性**。

代价是继承层次变深。`HTTPAPIServer` 已经有 `InferRequestClass`、`GenerateRequestClass` 这些内部类，再叠一层基类，读代码时需要在两三个文件之间跳。这是可读性换一致性的典型交易。

**为什么用 evhtp 而不是直接上 nginx 或者 Boost.Beast？**

evhtp 站在 libevent 上，依赖极轻，与 Triton 已有的 event 生态（信号处理、graceful shutdown）共用一套心智模型。它提供的抽象层级刚好：给你解析好的 `evhtp_request_t*`，但不管你怎么回。换成 nginx 意味着多一个进程和一份配置语言；换成 Beast 意味着 C++ 模板编译时间和更陡的 API。

代价很具体：**evhtp 只支持 HTTP/1.1**。没有 HTTP/2 多路复用，没有内置 TLS（Triton 的 HTTPS 靠前置代理或编译期选项）。如果客户端是浏览器，每个域名 6 条连接的上限会直接压住吞吐。这也是为什么 gRPC 走的是完全独立的 [triton::server::grpc::Server](07_triton_server_grpc_server.md)，而不是复用这层。

**固定线程数与 `SO_REUSEPORT` 的取舍**

`thread_cnt_` 是启动时定死的。运行中你无法加线程——这和第 2 章讲的「配置必须在开门前定下来」是同一套哲学：**运行时可变的参数越多，状态机的分支就越多**。代价是容量规划必须提前做对；调错了只能重启。

`reuse_port_` 同理。内核分发连接是哈希级的，不是严格轮询，所以多实例之间的连接数可能明显不均。流量小的时候看不出来，QPS 上万时某个进程可能先撞到 CPU 上限。

**连接计数用 mutex 而不是原子**

每条连接两次加锁，代价是纳秒级。收益是「停止接受新连接」和「读取当前连接数」这两个动作之间没有窗口期。如果换成两个原子变量，你需要小心的内存序（memory order）来避免重排，代码会变得难读，而且收益为零——因为这里根本不是瓶颈。

## 面试视角

**Q1：一个 HTTP 服务器的优雅退出需要哪些步骤？**

先停止 accept 新连接，再把「正在处理中」的请求跑完，最后才释放资源。关键是**中间那段等待要有超时上限**，否则一个卡死的客户端能让进程永远退不掉。落到实现上：用两个字段（是否接受新连接、当前连接数）加一把锁来维护状态，用一个超时预算控制等待，并且把「实际等待了多久」回写给上一层，让全局退出预算能正确扣减。

常见错误答案：只说「调用 shutdown 关掉 socket」。这会直接把 in-flight 请求切断，客户端看到的是连接重置而不是完整响应，对推理场景意味着一次白算的 GPU 时间。

**Q2：事件循环跑在独立线程，你怎么从别的线程让它停下来？**

不能直接调 `event_base_loopbreak`，它不是线程安全的。标准做法是自管道：准备一对 fd，把读端注册到事件循环上，其他线程往写端写一个字节，循环读到数据后触发回调，在回调里（也就是循环自己的线程上下文里）执行 loopbreak。这套手法在 libevent、libuv、Redis 里都出现过。

常见错误答案：用 `pthread_cancel` 或者直接对 `worker_` 线程发信号。前者会留下未释放的锁和半初始化的状态，后者会被信号处理函数的异步信号安全约束坑到。

**Q3：为什么要有 `SO_REUSEPORT`，它带来什么问题？**

它允许多个进程绑定同一个端口，连接由内核分发。好处是横向扩容不需要改客户端配置，也不需要额外的负载均衡进程。问题是分发不均匀：内核用的是哈希，短连接场景下可能出现明显的偏斜；而且它不感知后端负载，某个进程正在 GC 时照样会被塞连接进来。

常见错误答案：「它能让端口复用，避免 TIME_WAIT」。那个是 `SO_REUSEADDR`，解决的是重启时端口被占用的问题，跟多进程负载分发是两码事。

**Q4：如果允许用户 POST 一个 1GB 的请求体，会发生什么？**

内存会先炸。HTTP 服务器通常把 body 读进 `evbuffer`，而 Triton 的默认上限是 64MB（`src/common.h:76`）。所以必须有前置的大小闸门，并且要处理两种编码：有 `Content-Length` 的直接看头，`chunked` 的则要边读边计数、超限就切到「读完即丢」模式再回错误。只关连接不给响应，客户端会把它当成网络故障。

常见错误答案：「框架会自动限制」。大多数 HTTP 库默认**不**限制 body 大小，因为限制了就没法传大文件；这个决策必须由业务方做。

**Q5：为什么 Triton 把 HTTP 和 gRPC 写成两套独立的服务，而不共用一层？**

因为它们依赖的传输栈完全不同。HTTP/1.1 是文本协议、连接级并发；gRPC 是 HTTP/2、流式多路复用、protobuf 序列化，还有自己的 completion queue 和 handler 生命周期。硬要共用一层，抽象会退化成「两个 if 分支包着一个空函数」。Triton 选择只共用**业务层**（都是拿 `TRITONSERVER_Server` 句柄发推理请求），不共用传输层。

常见错误答案：「因为 gRPC 性能更好所以分开写」。性能不是理由，协议语义和并发模型不兼容才是。

## 下一章

你现在知道前台怎么开门、怎么指路、怎么关门了。但 `Handle(evhtp_request_t*)` 被调用之后发生了什么，这一章一个字都没讲——那是这栋楼里最大的一间窗口，同时要接待 KServe 推理、模型管理、系统状态、健康检查。

下一章 [HTTPAPIServer](06_httpapiserver.md) 就讲它：一个 URI 是怎么被正则表匹配到具体 handler 的，二进制张量和 JSON 是怎么共存在同一个 `Content-Type` 之下的，以及那个诡异的 `Inference-Header-Content-Length` 头到底在解决什么问题。