# Chapter 4: TraceManager

假设用户报告说：「同一张图片，我的推理请求昨天 200ms 出结果，今天变成 2s 了。」

你在 metrics 里看到 `nv_inference_request_duration_us` 的 p99 翻倍，但 p50 没变。你怀疑有些请求在模型队列里等太久，或者 backend 里发生了锁竞争。问题是：你手上只有聚合指标，看不到单个请求的具体时间线——这条请求在 HTTP 解析阶段花了多久？排队多久？还是 GPU 执行本身变慢了？你甚至无法在每次请求里插桩，因为 [第 1 章](01_tritonserver_server.md) 已经说过，`TRITONSERVER_Server` 是不透明句柄，一旦 `ServerNew` 返回，你没有任何 C API 能在运行时切进去挂探针。

`TraceManager` 就是解决这个问题的东西。它像行程记录仪：**平时不改变驾驶**，不会影响请求处理逻辑，也不修改推理结果；**但需要排查性能或问题时，能回看关键轨迹**。

## 它在启动流程中的位置

回顾 `src/main.cc` 的骨架。[第 1 章](01_tritonserver_server.md) 里已经讲过 `TRITONSERVER_ServerNew` 之后 server 就锁死了，而 [第 2 章](02_tritonserver_serveroptions.md) 告诉你配置必须在开门之前定下来。TraceManager 走的是第三套逻辑：**它在 Server 已经存在之后才被创建**，因为它的职责是「观察服务器」，而不是「配置服务器」。

看 `src/main.cc:354` 附近的 `StartTracing`：

```cpp
bool
StartTracing(triton::server::TraceManager** trace_manager)
{
  *trace_manager = nullptr;
#ifdef TRITON_ENABLE_TRACING
  TRITONSERVER_Error* err = triton::server::TraceManager::Create(
      trace_manager, g_triton_params.trace_level_, ...);
```

注意两点。第一，函数输出参数 `trace_manager` 是一个 `TraceManager**`，意味着它可能指向 `nullptr`——当编译时没有定义 `TRITON_ENABLE_TRACING` 时，整个函数体会被 `#ifdef` 吞掉，调用方拿到的是空指针。第二，`Create` 传入了**七个参数**：`trace_level`、`trace_rate`、`trace_count`、`trace_log_frequency`、`trace_filepath`、`trace_mode`、`trace_config_map`。这七个参数决定了整个追踪子系统的行为，我们会在后面逐个拆开。

在 main 的后续代码里，`trace_manager` 被**原样**传给 `StartEndpoints`：

```cpp
if (!StartEndpoints(server, trace_manager, shm_manager)) { ... }
```

`StartEndpoints` 内部再把 `trace_manager` 一层层转手给 gRPC 服务、HTTP 服务、Sagemaker API 服务和 Vertex AI 服务（`src/main.cc:268`、`:280`、`:293`、`:305`）。这就是整条链路的全部：**TraceManager 是前端（HTTP/gRPC）和 core 之间的一个共享指针，从不被塞进 `TRITONSERVER_Server` 里**。它甚至不属于 C API——读代码你会注意到它没有 `TRITONSERVER_` 前缀，类型是 `triton::server::TraceManager`，是纯 C++ 层的对象。

## 三个采样参数：rate、count、level

追踪最大的工程矛盾是：**你要的细节越多，对性能的影响就越大**。TraceManager 用三个正交参数来平衡。

- **`trace_level`** — 决定一次 trace 记录什么。`TIMESTAMPS` 只记时间戳；`TENSORS` 会把张量元数据也带上。后者更重，因为它会调用 backend 暴露的张量元数据接口。
- **`trace_rate`** — 采样率。假设设为 1000，意味着每 1000 个请求里抓 1 个。你永远抓不全，但 1/1000 的采样已经足够统计出 p50 和 p99 的异常。
- **`trace_count`** — 本次 tracing 最多采集多少条 trace。达到上限后停止采集（默认不限）；它不是事件环形缓冲区的大小。

打个比方：这就是车上的行车记录仪。`trace_rate` 决定仪器的录制触发频率（每 N 秒录一段 vs 全程录），`trace_count` 决定这次最多录多少段视频（录满就停），`trace_level` 决定录的是「只有时间戳」还是「带 GPS + 加速度」的高码率版本。你不想让它像监控摄像头一样 7×24 全程录——那会挤占驾驶本身需要的算力。

`trace_log_frequency` 和 `trace_filepath` 决定「何时/如何落盘」，`trace_mode` 决定输出格式（`TRITONSERVER_TRACE_MODE_TRITON` 是 Triton 自己的 JSON 格式，`TRITONSERVER_TRACE_MODE_OPEN_TELEMETRY` 走 OTel 协议）。`trace_config_map` 则用于给支持后端追踪的 backend 传额外配置。

## 一次请求里 Trace 怎么用

TraceManager 本身只是一个**容器 + 工厂**。真正的干活对象是它内部分配出来的 `Trace`。看 `src/http_server.h` 里 `InferRequestClass` 的成员声明：

```cpp
// Only used if tracing enabled
std::shared_ptr<TraceManager::Trace> trace_;
```

每个请求持有一份 `Trace` 的共享指针。这个 `shared_ptr` 很关键：它保证响应回调还在 fire 的时候，对应的 trace 对象不会被提前销毁。当请求生命周期结束、最后一个引用释放，Trace 才算完成。

HTTP 层的 OpenTelemetry 分布式追踪还有一个额外细节，在 `src/http_server.h:182` 附近的 `HttpTextMapCarrier` 里：

```cpp
class HttpTextMapCarrier : public otel_cntxt::propagation::TextMapCarrier {
 public:
  HttpTextMapCarrier(evhtp_kvs_t* headers) : headers_(headers) {}
  ...
  evhtp_kvs_t* headers_;
};
```

这个类做的事情是把 **OpenTelemetry 的 trace context 从 HTTP 头里读出来**。客户端如果带了 `traceparent` 头（W3C 标准），这条请求就能接入上游系统的分布式 trace 树——你的微服务调用链上，Triton 这一段不会出现断层。这是一个「非平凡」的工程决定：Triton 没有自己发明 trace header 格式，而是适配了业界标准。

gRPC 层对应地接收 `TraceManager*`，在 `src/grpc/grpc_server.h:190` 附近可以看到成员声明：

```cpp
std::shared_ptr<TRITONSERVER_Server> tritonserver_;
TraceManager* trace_manager_;
std::shared_ptr<SharedMemoryManager> shm_manager_;
```

注意这里是裸指针而不是 `shared_ptr`——TraceManager 的生命周期由 `src/main.cc` 里的 `StartTracing`/`StopTracing` 全权管理，前端只是「借」它。这种所有权分离是刻意的，下面设计取舍里会详细展开。

## 全景：一次请求的事件流程

```mermaid
sequenceDiagram
    participant Main as main.cc
    participant TM as TraceManager
    participant Front as HTTP or gRPC
    participant Req as Request
    participant File as TraceFile

    Main->>TM: Create manager with trace options
    Main->>Front: Pass trace_manager into endpoint
    Req->>Front: Incoming inference call
    Front->>TM: Allocate per request Trace
    TM-->>Front: Return Trace handle
    Front->>TM: Record timestamps along the path
    Note over TM: Background sampling and ring buffer
    TM->>File: Sample and serialize trace events
    Main->>TM: StopTracing deletes the manager
    TM->>File: Flush remaining buffer
```

整个流程有两个「时刻」值得留意。第一个是**请求到达时的 Trace 分配**：它在 `InferRequestClass` 构造的时候发生，`trace_rate` 的判定就在这里——如果这次没被采样，`trace_` 就是空指针，后续所有调用变成 no-op，开销几乎为零。第二个是**main 退出时的 `StopTracing`**：它负责把环形缓冲区里剩下的 trace 全部刷到文件，并释放 TraceManager。这意味着你**必须优雅退出**才能拿到完整 trace——`kill -9` 会把缓冲区里的最后一段轨迹一起带走。

`StopTracing` 的实现很朴素：

```cpp
bool
StopTracing(triton::server::TraceManager** trace_manager)
{
  delete (*trace_manager);
  *trace_manager = nullptr;
  return true;
}
```

和 `StartTracing` 一样，函数体被 `#ifdef TRITON_ENABLE_TRACING` 包着。`delete` 触发的析构流程会做最后一轮 flush。这就是为什么 main 里的调用顺序是 `TRITONSERVER_ServerStop` → **`StopTracing`** → 退出——必须保证 server 已经完全 stop，才能让所有 in-flight 请求的 trace 都完成，否则可能出现 trace 事件指向一个已经销毁的请求。

## 设计取舍

**为什么 TraceManager 不放进去 `TRITONSERVER_Server`？** 因为追踪是**前端关心的事**，不是 server core 关心的事。`TRITONSERVER_Server` 是给所有客户端共享的（HTTP、gRPC、in-process、Python bindings 都可能连它），如果追踪挂在 server 内部，就会变成所有客户端被迫启用；挂在 `main.cc` 那里，则只有通过 `tritonserver` 可执行文件启动的场景才拥有追踪。代价是：**用 Python `tritonserver` 库直接启 server 的场景实际上用不到 TraceManager**——这是你在排查「为什么我的 Python 部署没有 trace 文件」时要知道的坑。

**为什么采样而不全量？** 全量追踪意味着每一个请求都要走一次时钟读 + 事件压入环形缓冲区。假设 5 万 QPS，每条 trace 记 10 个事件，就是每秒 50 万次写操作。环形缓冲区本身是加锁或原子操作支撑的，这个开销在 p99 上必然可见。`trace_rate` 让你退一步：抓 1/1000，你损失了单条 trace 的完整性，但换来的是**整个系统不被观测行为本身扰动**。这是所有生产级 tracing 系统的共同妥协——Jaeger、Dapper、OTel 都一样。

**为什么 `trace_count` 是硬上限？** 因为这是一个**无界流不能被放进有界内存**的经典问题。请求无限多，trace 事件也无限多，你必须选一个显式的「丢旧留新」策略（环形缓冲区），并让用户显式设定容量。代价是：如果你设了 `trace_count=1000` 但问题发生在 5000 个请求之前，你抓不到那段历史。替代方案是流式写盘（写满就落盘、清空重来），但那会把 IO 抖动引入到推理线程里，反而扰动性能。落盘时机由 `trace_log_frequency` / `trace_filepath` 等参数控制，不是靠事件 buffer 满触发。

**性能崩溃点**：如果 `trace_level=TENSORS` 且 `trace_rate=1`（即每条都抓），你会把张量元数据的序列化放进响应路径里。大模型的张量元数据可能几百字节，序列化成 JSON 后就是几 KB 的字符串拼装。这在 QPS 高的场景下会让 CPU 成为瓶颈。**`TENSORS` 级别建议配合 `trace_rate >= 100` 使用**。

## 面试视角

**Q1：为什么 Triton 的 TraceManager 不在 `TRITONSERVER_Server` 里？**

骨架：因为追踪是**部署形态相关**的关注点，而不是推理引擎本身的能力。`TRITONSERVER_Server` 是一个 C API 的不透明句柄，设计目标是「一个进程里可能有多个实例」，如果每个实例内部都带追踪，就违反了「核心逻辑尽量少的状态」原则。反例（错误答案）是：「因为 C API 不支持」，其实 C API 完全有能力暴露 trace 相关接口，但 Triton 故意不做，因为它想把追踪留给前端。边界是：**Python bindings / in-process 场景下追踪就自然缺席**。

**Q2：`trace_rate` 和 `trace_count` 有什么区别？为什么两者都需要？**

骨架：`trace_rate` 控制**采样**——多少请求被选中；`trace_count` 控制**保留**——内存里能存多少条 trace 事件。前者解决「性能开销」问题，后者解决「内存消耗」问题。它们不能互相替代：如果 `trace_rate` 很高但 `trace_count` 很小，你抓得很勤但一转眼就丢了；如果 `trace_rate` 很低但 `trace_count` 很大，你抓得稀疏但内存里塞了一堆很久以前的记录。边界：**两个值都要在压测之后调，不能凭直觉设**。

**Q3：为什么用 `delete` 显式删除 TraceManager，而不是做成 `shared_ptr`？**

骨架：因为生命周期是**启动/关闭顺序敏感**的：TraceManager 必须在 server stop 之后、进程退出之前被删除，否则可能丢失最后几条 trace。用 `shared_ptr` 反而会让「谁持有最后一个引用」变得不透明——`main.cc` 里裸指针 + 显式 delete 是**强制线性化关闭顺序**的做法。错误答案：「因为是 C++ 不用 RAII」——纯属胡扯，这里完全可以是 `std::unique_ptr`，只是需要配合前面提到的 server/endpoint 顺序，作者选择了裸指针 + delete 来表达「这是我的责任，我会管好」。

**Q4：HTTP 层的 `HttpTextMapCarrier` 干什么用？**

骨架：它实现了 OpenTelemetry 的 `TextMapCarrier` 接口，从 `evhtp_kvs_t*`（HTTP 头）中读取 `traceparent` 之类的传播字段，让 Triton 能接入上游的分布式 trace 树。没这个类，Triton 就只能生成「孤立的」trace，无法和其他服务串起来。边界：**如果客户端不带 `traceparent` 头，Triton 就自己生成一个新的 trace root**，所以它是一个「可选的对接点」，不是必选项。

**Q5：`TRITON_ENABLE_TRACING` 编译开关意味着什么？**

骨架：它是**编译期是否引入 OTel 依赖**的开关。关掉时 `StartTracing` 返回空指针，所有下游收到 `nullptr` 后不再做追踪——相当于功能被物理删除，而不是被配置关闭。错误答案：「这个是运行时开关」——不是，它是 CMake 层的 `-DTRITON_ENABLE_TRACING=ON/OFF`。这意味着即使你写好了 trace 参数，如果发行版没开这个 flag，你也拿不到任何 trace——这是线上排查「为什么 trace 文件没生成」时第一件要确认的事。

## 下一章

TraceManager 管的是「怎么记录推理路径」。但真正**开始执行推理**、把 JSON 翻译成 request、再异步 fire 出去的那个东西，是 HTTP 前端。当你用 curl 打 `POST /v2/models/resnet50/infer`，它就在等这台机器应答——它如何解析 HTTP body，如何把每个输入塞进 GPU，如何在响应里把张量拼成 JSON？这就是 [HTTPServer](05_httpserver.md) 和 [HTTPAPIServer](06_httpapiserver.md) 要回答的问题。