# Chapter 6: HTTPAPIServer

上一章我们把 [HTTPServer](05_httpserver.md) 比作写字楼大堂前台：它在 8000 端口上 `listen`，把字节流切成 HTTP 报文，看到有人进来就指向对应窗口。但前台不办业务。

那么问题来了：当 `curl -X POST http://localhost:8000/v2/models/resnet50/infer` 打到 8000 端口，谁负责把那段 JSON 读成 `{"inputs": [...]}`、判断出「这是一次推理而不是一次健康检查」、按 Triton 的内部表格重新填一份 `TRITONSERVER_InferenceRequest`、调用 [TRITONSERVER_Server](01_tritonserver_server.md) 去排队执行、最后再把张量结果填回 KServe 标准的 JSON 表格里？

答案就是本章的主角：`HTTPAPIServer`。它像银行里那个**专用业务窗口**——窗口上贴着「对公业务」的牌子，柜员只会办这一类单子，但他确实会办：按标准表格收单，交给核心服务器处理，再把结果填回表格还给客户。

> 本章行号基于当前仓库快照，版本升级后可能有几行漂移。

## 一、从 Create 的签名读出一部宪法

先看它在哪里被创建。打开 `src/main.cc:137`，`StartHttpService` 里只有一句：

```cpp
TRITONSERVER_Error* err = triton::server::HTTPAPIServer::Create(
    server, trace_manager, shm_manager, g_triton_params.http_port_,
    g_triton_params.reuse_http_port_, g_triton_params.http_address_,
    /* ...其余参数省略... */);
```

对比一下 `StartMetricsService` 里 `HTTPMetricsServer::Create(server, port, address, 1, service)` 只有五个参数，`HTTPAPIServer::Create` 的完整签名（`src/http_server.h:201`）要长得多。多出来的每一类参数，都是一条「这个类要办事」的证据：

| 参数 | 说明它要干什么 |
| --- | --- |
| `TRITONSERVER_Server` | 它必须能直接对核心服务器下指令 |
| `TraceManager*` | 它能给请求记时间线（[第 4 章](04_tracemanager.md)） |
| `SharedMemoryManager` | 它能查客户端注册的共享内存（[第 3 章](03_sharedmemorymanager.md)） |
| `max_input_size` | 它要执行请求体大小上限 |
| `RestrictedFeatures` | 它要按配置禁用某些 URI |

而 [HTTPServer](05_httpserver.md) 的构造函数只接收 `port / reuse_port / address / header_forward_pattern / thread_cnt`——全是「门」的参数。这就是两层抽象的边界：**传输层只知道往哪送，业务层才知道送去干什么**。

顺带一提，这个「多出来的参数表」不是随便长的。SageMaker 端点和 Vertex AI 端点复用了同一套骨架（`src/main.cc` 里 `SagemakerAPIServer::Create` 与 `VertexAiAPIServer::Create` 的调用点就在不远处），它们只是换了 JSON 协议的形状，收单、调 core、填表这三步完全一样。所以 `HTTPAPIServer` 被设计成一个**可继承的基类**，而不是一个一次性函数。

## 二、请求是怎么被分流的

`HTTPAPIServer` 覆写了父类的纯虚函数 `Handle(evhtp_request_t* req)`。上一章说过，`Handle` 是 [HTTPServer](05_httpserver.md) 留给子类的唯一接口。在这个接口里，`HTTPAPIServer` 做的事情非常朴素：**拿 URI 去和一堆 `re2::RE2` 正则做匹配**。

```cpp
// 概念示意，非逐字代码
if (RE2::FullMatch(path, infer_regex_))      { HandleInfer(req, ...); }
else if (RE2::FullMatch(path, model_regex_)) { HandleModelMetadata(req, ...); }
else if (RE2::FullMatch(path, health_regex_)){ HandleHealth(req, ...); }
else { /* 404 */ }
```

这像什么？像医院的**分诊台**。病人进来先说症状（URI），分诊护士决定你去内科、外科还是拍片室。分诊护士本身不看病，但她掌握一张「症状 → 科室」的对照表，而且这张表是医院（KServe 协议规范）规定的，不是她随便定的。

这里有个容易忽略的细节：**正则匹配发生在业务线程上，而不是在 evhtp 的 event loop 上**。上一章讲过 `HTTPServer::Dispatch` 会把请求从网络线程派发到工作线程池，`Handle` 是在工作线程里跑的。所以 `HTTPAPIServer` 里所有「读 JSON、做 base64 解码、拼字符串」的 CPU 活儿，都不会阻塞网络 IO。这是它能在 8 个线程下撑住不小吞吐的前提。

## 三、收单：从 JSON 到 TRITONSERVER_InferenceRequest

匹配到 `/v2/models/{name}/infer` 之后，真正的活儿开始了。这一段的核心动作只有一句：**把 KServe 的 JSON 表格，翻译成 Triton core 认识的 C 结构体**。

翻译过程分三步。

**第一步，切分请求体。** KServe 协议有一个「二进制张量扩展」：请求体可以不是纯 JSON，而是「一小段 JSON 头 + 一大段裸二进制」。分界线由 HTTP header `Inference-Header-Content-Length` 给出，这个常量定义在 `src/common.h:43`：

```cpp
constexpr char kInferHeaderContentLengthHTTPHeader[] =
    "Inference-Header-Content-Length";
```

如果客户端发了这个 header，前 N 个字节是 JSON 元数据，后面全部是二进制张量数据；如果没发，整个 body 就是 JSON。这个设计的动机很直接：一张 4K 图片 base64 之后体积膨胀约 33%，还要在服务端再做一次解码，纯属浪费。**能传裸字节就别传文本**。

**第二步，逐个输入定位数据源。** 对 JSON 里声明的每一个 input，服务端要回答一个问题：这块数据到底在哪？答案有三种：

1. 在 JSON 的 `data` 数组里（小张量，人类可读）；
2. 在 body 后半段的二进制区里，靠 `binary_data_size` 定位；
3. 在客户端事先注册好的共享内存 region 里，靠 `shared_memory_region` + `offset` 定位。

第三种情况就走 [SharedMemoryManager](03_sharedmemorymanager.md) 的 `GetMemoryInfo`，直接把 `mmap` 出来的指针交给 core，全程零拷贝。这也是为什么 `HTTPAPIServer::Create` 必须拿到 `shm_manager`。

**第三步，组装请求。** 依次调用 `TRITONSERVER_InferenceRequestNew`、`SetId`、`AddInput`、`AppendInputData`、`AddRequestedOutput`、`SetFlags`（序列标志位）、`SetPriorityUInt64`、`SetTimeoutMicroseconds` 等。到这里，一张内部工单就填好了。

## 四、一张工单：InferRequestClass

请求发出之后，HTTP 响应还没回来。这中间可能过了几百毫秒，甚至几秒。这段时间里，HTTP 那一侧必须记住「这张工单对应哪个 TCP 连接」「结果回来了往哪个 buffer 写」。

记住这件事的对象就是 `InferRequestClass`，声明在 `src/http_server.h:278`。它的类注释（`src/http_server.h:274`）只有三行，但信息量极大：

```cpp
// Object associated with an inference request. This persists
// information needed for the request and records the evhtp thread
// that is bound to the request. This same thread must be used to
// send the response.
```

「**同一个线程必须用来发送响应**」——这是整个类的设计基石。为什么？因为 evhtp 是一个 event-loop 模型：每个 `evhtp_request_t*` 属于某个特定的 event loop 线程，`evbuffer` 不是线程安全的。你在推理完成回调里（那个回调跑在 Triton core 的线程上）直接往 `req_` 里写数据，就是数据竞争。

所以 `InferRequestClass` 在构造时就把当前线程的 `evthr_t*` 存下来（成员 `thread_`），响应完成时通过 `ReplyCallback` 把活儿**投递回那个线程**再执行。用图看更清楚：

```mermaid
sequenceDiagram
    participant C as Client
    participant H as HTTPServer
    participant A as HTTPAPIServer
    participant S as CoreServer
    participant R as ReplyThread

    C->>H: POST v2 models resnet50 infer
    H->>A: Hand off the request
    A->>A: Parse JSON and build inference request
    A->>S: Submit async inference
    S-->>A: Response complete callback
    A->>R: Post reply to the bound evhtp thread
    R->>C: Write HTTP response
```

除了线程亲和，`InferRequestClass` 还扛着三件杂事：

- **`response_count_`**：一个 `std::atomic<uint32_t>`。普通的 KServe 推理一次只回一个响应，但 decoupled 模型（比如流式生成）可以回多个。计数器用来判断「这是中间分片还是最后一帧」。
- **`shm_regions_info_`**：一个 `shared_ptr` 的 vector。它不存数据，只存**引用**。作用是：只要这个请求还在飞，对应的共享内存 region 就不能被 unregister。这是典型的 RAII 保活手法——把生命周期问题变成引用计数问题。
- **`serialized_data_`**：`std::list<std::vector<char>>`。有些数据必须拷贝一份才能活到推理结束，比如 base64 解码后的字节、int8 元素从 protobuf 拆出来重排的结果。放进 list 而不是 vector，是因为 list 的节点地址稳定，core 拿到的指针不会因为扩容而失效——这一点非常关键，否则就会出现「指针指向已被 realloc 掉的缓冲区」的经典崩溃。

## 五、填表：响应往哪里写

推理完成后，core 会回调响应分配器（allocator）。这个回调的职责是：**你给我张量大小和偏好内存类型，我告诉你一个缓冲区指针**。

`HTTPAPIServer` 在这里做了一个三岔口决策，对应的结构体是 `AllocPayload::OutputInfo` 与它的 `enum Kind { JSON, BINARY, SHM }`（`src/http_server.h:225` 起）：

| Kind | 缓冲区在哪 | 适用场景 | 代价 |
| --- | --- | --- | --- |
| `JSON` | 一块临时的 `evbuffer`，稍后 base64 编码进 JSON | 客户端没要求二进制输出 | 一次编码 + 一次拷贝 |
| `BINARY` | 直接指向响应 body 的 `evbuffer` | 客户端传了 `binary_data_output: true` | 一次拷贝，无编码 |
| `SHM` | 客户端注册的共享内存地址 | 大张量、追求零拷贝 | 完全无拷贝 |

这个三岔口是 `HTTPAPIServer` 性能上最有意思的地方。同一个模型，客户端只要在请求里加一个参数，输出路径就从「GPU → 系统内存 → base64 字符串 → socket」变成「GPU → 共享内存 → 客户端自己读」。省掉的不只是两次拷贝，还有一次可能占满一个 CPU 核的 base64 编码。

不过这里有个坑：**allocator 回调跑在 core 的线程上，不是 evhtp 线程**。所以往 `evbuffer` 里写数据时，要么是写进一个「还没交给 evhtp 的私有 buffer」，要么就得走前面说的 `ReplyCallback` 投递。代码里选择了前者：先写私有 buffer，最后一次性投递发送。

## 六、三种错误出口

初学者常以为「出错就返回 500」。`HTTPAPIServer` 实际上有三个截然不同的错误出口，搞清楚它们对排查线上问题很有帮助：

1. **解析阶段失败**（JSON 语法错、缺少必填字段、`binary_data_size` 越界）：直接在 `Handle` 里返回 400，响应体是 KServe 标准的 `{"error": "..."}`。这时候根本没有创建过 `TRITONSERVER_InferenceRequest`。
2. **core 调用失败**（模型不存在、版本号找不到、请求被拒绝）：`ServerInferAsync` 立刻返回非空 `TRITONSERVER_Error*`，返回 400 或 404。这时候请求对象已创建但已销毁。
3. **执行阶段失败**（GPU OOM、backend 崩溃、超时）：`ServerInferAsync` 当时返回成功，错误在响应回调里才出现。这时候必须走完整的响应构造流程，把 error 塞进 KServe 的错误 JSON 里发回去。

这三条路径的代码位置完全不同，日志关键字也完全不同。线上看到 500 却只有一行 "inference failed"，八成是第三种情况——去查模型的 `stderr` 日志，而不是 HTTP 层。

## 设计取舍

**为什么用继承而不是组合？** `HTTPMetricsServer`、`SagemakerAPIServer`、`VertexAiAPIServer` 全都继承自 `HTTPServer`，而 SageMaker / Vertex AI 又继承自 `HTTPAPIServer` 覆写协议细节（`GetInferenceHeaderLength` 等方法在 `src/http_server.h` 里就是 `virtual` 的）。好处是复用彻底：分诊、收单、调用 core、填表这一整套流程一行不用重写，只改协议相关的几个钩子。代价是 `HTTPAPIServer` 变成了一个几千行的 god class，URI 正则、JSON 解析、base64 编解码、共享内存、追踪埋点、压缩协商全挤在一个类里，切分和单测都很费劲。

**为什么构造函数传十个参数而不是一个 options 结构体？** 这在 C++ 里几乎是「过时」的写法。原因大概是历史演进：参数是一个个加进来的，每次加都只是给 `Create` 多加一行，比新建一个 struct 再改所有调用点便宜。代价是新读者要被这个签名吓一跳，而且参数顺序错了编译器不一定报错（比如两个 `int32_t` 位置互换）。gRPC 那边（`src/grpc/grpc_server.h` 的 `struct Options`）就走的是 options 路线，两边的风格并不一致。

**线程亲和的代价。** 把响应投递回原 evhtp 线程，意味着一次跨线程唤醒和一次队列操作。在超高 QPS 下这是可观的开销——这也是为什么 Triton 后来在 gRPC 侧引入了「响应池」和「复用 completion queue」这类优化。但在 HTTP 侧，正确性优先：`evbuffer` 的线程安全问题绕不过去，宁可多一次唤醒也不能让响应花掉。

**`max_input_size` 的执行点是个边界。** 它在读 body 之前就检查 `Content-Length`，超限直接 413。但如果客户端用 `Transfer-Encoding: chunked`，`Content-Length` 不存在，就得靠 `ChunkCountIncrement` 这种钩子边读边累加，到上限就丢弃（`src/http_server.h:109` 声明的 `DiscardRequestBody` 就是干这个的）。这是 `HTTPServer::ChunkCountIncrement` 存在的原因——**传输层的限制必须由传输层执行**，业务层拦不住。

## 面试视角

**Q1：`HTTPServer` 和 `HTTPAPIServer` 的分工边界在哪？为什么非要拆两层？**

答：`HTTPServer` 管连接、线程池、URI 派发，通过纯虚函数 `Handle` 留出接口，它对「业务」一无所知；`HTTPAPIServer` 实现 `Handle`，负责 KFServing 协议解析、构造 `TRITONSERVER_InferenceRequest`、调用 core、组织响应。拆两层的价值在于：metrics 服务、SageMaker 端点、Vertex AI 端点可以复用同一套传输层，各自只写协议差异。**边界测试点**：如果把 `SharedMemoryManager` 从 `HTTPAPIServer` 的构造函数里拿掉，编译还能过吗？不能——说明它确实越过了传输层。

常见误区：说「HTTPServer 是抽象基类，HTTPAPIServer 是它的实现」，然后答不出为什么还需要 metrics 服务作为第三个子类。

**Q2：为什么响应必须回到 evhtp 原线程发送？直接回调里写不行吗？**

答：evhtp 是 event-loop 模型，`evhtp_request_t*` 和它关联的 `evbuffer` 属于某个特定线程，无锁、非线程安全。推理完成回调跑在 Triton core 的线程上，直接写 `evbuffer` 会产生数据竞争，轻则响应截断，重则崩溃。所以 `InferRequestClass` 在构造时记住绑定的 `evthr_t*`（`src/http_server.h:274` 的注释明说了这一点），完成时通过投递把发送动作送回原线程。**代价**：一次跨线程唤醒；**边界**：如果响应用的是共享内存且客户端自己读，那么写共享内存本身不涉及 evbuffer，但「通知客户端」这一步仍然要走原线程。

常见错误答案：「加个 mutex 保护 evbuffer 就行」。这行不通，因为 event loop 的唤醒机制本身依赖于线程模型的假设。

**Q3：KServe 的二进制张量扩展是怎么绕过 base64 的？**

答：客户端在 HTTP header 里给出 `Inference-Header-Content-Length`（`src/common.h:43`），服务端据此把 body 切成两段：前 N 字节是 JSON，描述每个 input 的名称、数据类型、shape 和 `binary_data_size`；后面全部是拼接的裸字节。服务端解析 JSON 后按顺序算出每个张量的偏移，直接把 `evbuffer` 里的指针传给 `TRITONSERVER_InferenceRequestAppendInputData`。响应方向同理，客户端传 `binary_data_output: true` 就能拿到裸字节而不是 base64 字符串。**收益**：节省约 33% 传输体积和一次 CPU 编码；**边界**：需要客户端支持这个扩展，老客户端只会发纯 JSON。

常见误区：以为二进制扩展省掉的是「解析」开销，其实主要省掉的是 base64 编解码和体积膨胀。

**Q4：输出用共享内存时，为什么需要引用计数保活？**

答：客户端可能在任何时刻调用 unregister 释放共享内存 region。如果服务端已经把指针交给了 core，region 被 `munmap` 掉，GPU 或 CPU 往那个地址写就会踩空。`InferRequestClass::AddShmRegionInfo` 保存的是一个 `shared_ptr<const SharedMemoryInfo>`，只要请求还在飞，引用计数就大于零，manager 就不会真正释放。请求对象析构时引用自动减一。这是用 RAII 把「谁负责释放」这个难题变成编译期可验证的引用计数。**边界**：如果客户端强杀进程，`munmap` 由内核完成，引用计数保护不到——但那时候请求本身也没了。

**Q5：如果要加一个新的端点协议（比如 OpenAI 的 `/v1/chat/completions`），你会怎么接？**

思路题。三条路：(a) 新建 `OpenAIAPIServer : public HTTPAPIServer`，覆写 `Handle` 加一条正则，复用收单/调 core/填表的骨架；(b) 在外层放一个完全独立的 FastAPI 服务，通过 Python in-process binding 直接调 core（这正是仓库里 `python/openai/openai_frontend/main.py` 的做法）；(c) 塞进 `HTTPAPIServer::Handle` 的正则表里。对比它们的取舍：方案 a 复用度高但 C++ 迭代慢；方案 b 迭代快但多一层进程内耦合、且拿不到 `HTTPAPIServer` 的共享内存直通；方案 c 最省事但会让 god class 更 god。**答题要点是要说出「复用哪一部分、放弃哪一部分」**，而不是只选一个。

## 下一章

到这里，8000 端口这条链路就闭环了：前台（[HTTPServer](05_httpserver.md)）接客，窗口（`HTTPAPIServer`）办单，core（[TRITONSERVER_Server](01_tritonserver_server.md)）干活，共享内存（[SharedMemoryManager](03_sharedmemorymanager.md)）搬货，追踪（[TraceManager](04_tracemanager.md)）记账。

但 Triton 不只开一个窗口。同一个 server 对象，还要同时伺候 8001 端口上的 gRPC 客户端。gRPC 用的是 HTTP/2、protobuf、completion queue、异步 RPC——几乎每一项都和 evhtp 那一套相反。那么，它的「专用业务窗口」长什么样？下一章我们去看 [triton::server::grpc::Server](07_triton_server_grpc_server.md)。