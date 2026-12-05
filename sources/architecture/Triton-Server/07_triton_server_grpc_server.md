# Chapter 7: triton::server::grpc::Server

你之前一直用 HTTP 调 Triton。`curl -X POST http://localhost:8000/v2/models/resnet50/infer`，简单，[第 5 章](05_httpserver.md)和[第 6 章](06_httpapiserver.md)已经把这条路从 socket 到 JSON 都拆过了。现在你的同事走过来说：「生产环境请用 gRPC，走 8001 端口，速度更快，还支持流式推理。」

你把 Python 客户端从 `HTTPClient` 换成 `InferenceServerClient`，端口从 8000 改成 8001，跑通了。但你心里其实没底：8001 那端究竟是谁在监听？它和 8000 那套 `HTTPServer` 是什么关系？为什么它能「更快」？如果主线程把 CPU 打满了，健康检查还能秒回吗？

这些问题指向同一个类：`triton::server::grpc::Server`（`src/grpc/grpc_server.h:94`）。本章沿「请求进来 → 排队 → 处理 → 回包」这条线把它拆开。行号基于当前仓库快照，版本升级后可能有几行漂移。

## 从 `main.cc` 的两行代码看出身

打开 `src/main.cc`，你会看到 gRPC 服务和 HTTP 服务是两次独立的 `Create`+`Start`：

```cpp
// src/main.cc:~105 (StartGrpcService)
TRITONSERVER_Error* err = triton::server::grpc::Server::Create(
    server, trace_manager, shm_manager, g_triton_params.grpc_options_,
    service);
if (err == nullptr) {
  err = (*service)->Start();
}
```

而 `g_grpc_service` 是一个 `std::unique_ptr<triton::server::grpc::Server>`（`src/main.cc:~78`）。两者共享同一份 `server`（即 `TRITONSERVER_Server`）、同一个 `trace_manager`、同一个 `shm_manager`，但监听不同端口、用不同协议栈。

换句话说，gRPC 端点和 HTTP 端点**是两条完全平级的通道**，并不是谁包着谁。在 `StartEndpoints` 里，两者都是 `if (g_triton_params.allow_xxx_)` 独立开关（`src/main.cc:~250` 附近）。这就是为什么 [第 1 章](01_tritonserver_server.md)里说 `TRITONSERVER_Server` 是不透明句柄：谁想进厨房，都得先拿到这个句柄，然后自己解决自己的网络问题。

## 一条高速，三条车道

gRPC 的强项是 HTTP/2 的多路复用、二进制 protobuf、流式响应。这些特性用得好是一回事，用不好就成了瓶颈——gRPC 官方的 C++ 异步 API 是「完成队列（Completion Queue，CQ）」模型：所有 RPC 的生命周期事件（收到请求、发送完成、读流、写流……）都以「标签（tag）」的形式扔进一个队列，由工作线程 `cq->Next()` 不停地取出来处理。

如果只有一个队列，那么一次健康检查会和一次 3 秒钟的推理**争同一个工作线程**。这显然不可接受。所以 Triton 的做法是：**根据请求的性质拆成三条独立的车道**。

看 `src/grpc/grpc_server.h:151` 的成员声明：

```cpp
std::unique_ptr<::grpc::ServerCompletionQueue> common_cq_;
std::unique_ptr<::grpc::ServerCompletionQueue> model_infer_cq_;
std::unique_ptr<::grpc::ServerCompletionQueue> model_stream_infer_cq_;
```

三条 CQ，对应三类流量：

| CQ | 处理什么 | 谁在听 |
|-|-|-|
| `common_cq_` | 健康检查（`Check` / `Watch`）、模型元数据、模型配置、模型仓库索引、统计信息、系统/CUDA 共享内存注册 | `common_handler_`（单线程） |
| `model_infer_cq_` | 普通 `ModelInfer`（一元 RPC） | `model_infer_handlers_`（`infer_thread_count_` 个线程，默认 2） |
| `model_stream_infer_cq_` | `ModelStreamInfer`（双向流） | `model_stream_infer_handlers_`（同样是 N 个线程） |

这就像一个机场航站楼：普通旅客走普通安检通道，VIP 走 VIP 通道，工作人员走员工通道。三条队伍独立排队，谁也不会因为另一条队伍堵住而被卡住。健康检查永远走 `common_cq_`，就算 `model_infer_cq_` 里的请求已经堆成山，health check 也照样秒回——这正是 [第 1 章](01_tritonserver_server.md)里「不透明句柄 + 平级通道」设计的直接好处。

对应的三个 handler 就在紧贴着 CQ 的那几行（`src/grpc/grpc_server.h:155`）：

```cpp
std::unique_ptr<HandlerBase> common_handler_;
std::vector<std::unique_ptr<HandlerBase>> model_infer_handlers_;
std::vector<std::unique_ptr<HandlerBase>> model_stream_infer_handlers_;
```

`common_handler_` 是单数，`model_*_handlers_` 是复数。这个差异不是随手写的，而是刻意的：健康检查和元数据查询是轻量操作，一个线程足矣；推理是重操作，多线程可以并行榨干 GPU 分片的并发能力。这也是 `Options::infer_thread_count_{2}`（`src/grpc/grpc_server.h:~90`）的由来。

## HandlerBase：每条车道的「售票员」

`HandlerBase` 非常抽象，整个类只有一个虚函数 `Start()` 和 `Stop()`（见 `src/grpc/grpc_handler.h:78` 的完整定义）。但就是这两行接口，把「怎么跑完一次 RPC」的所有细节藏了起来。

```cpp
class HandlerBase {
 public:
  virtual ~HandlerBase() = default;
  virtual void Start() = 0;
  virtual void Stop() = 0;
};
```

真正的「一步步处理事件」的逻辑，被下沉到另一个接口 `ICallData`（`src/grpc/grpc_handler.h:83`）：

```cpp
class ICallData {
 public:
  virtual ~ICallData() = default;
  virtual bool Process(bool ok) = 0;
  virtual std::string Name() = 0;
  virtual uint64_t Id() = 0;
};
```

- `Process(bool ok)`：处理一次 CQ 事件。`ok` 表示这个 RPC 是否还活着（客户端还没挂断）。
- `Name()` / `Id()`：调试用的名字和唯一标识。

`HandlerBase::Start()` 内部会懒懒地起一个线程，循环 `cq->Next(&tag, &ok)`，每拿到一个事件就把 `tag` 强转成 `ICallData*`，调 `Process(ok)`。一旦某个 RPC 进入终态（回包发出去了），对应的 CallData 就销毁；而**每当一个 CallData 被「启动」处理，它必须立即创建一个「替补」**，否则队列会越等越空，新请求就没人接了。

这个「启动一个新的 CallData 来占坑」的动作，就是 gRPC 异步模型里最容易被忽略的一步。用一个类比：售票窗口有 2 个窗口（`infer_thread_count_ = 2`），但每次窗口处理完一个旅客，都要先叫「下一位」到窗口前等着——不是等人到了才开始叫号，而是叫号动作**本身**就是在保持排队。这个概念在 `src/grpc/infer_handler.cc` 的每个 `RequestXxx` 之后都能看到。

## 健康检查和推理为什么共享 `common` 这条道

一个自然的问题：健康检查这么轻、这么独立，为什么不给它单独开一条 CQ？答案是：**没必要**。健康检查是极高频但极快的操作（微秒级），和模型元数据、共享内存注册放在一起，对 `common_handler_` 单个线程几乎无压力。反而多开一条 CQ 意味着多一套线程和事件循环，得不偿失。这也是设计取舍里典型的一笔——「按重量级切，而不是按语义切」。

而 `model_infer_cq_` 和 `model_stream_infer_cq_` 之所以要分开，是因为一元推理和双向流是完全两种处理逻辑：一元推理的 CallData 是「收请求 → 异步推理 → 回一个响应 → 完事」，而流式推理的 CallData 是「收请求 → 异步推理 → 可能是 N 个响应 → 客户端取消 → 收尾」。`src/grpc/grpc_server.h` 顶部同时 `#include "infer_handler.h"` 和 `#include "stream_infer_handler.h"`，就是这两个不同实现的证据。

## 一次请求在 CQ 里的两次「过路」

所有 gRPC 异步 RPC 都会在 CQ 里出现**两次**：第一次是「请求到达」，第二次是「回包完成」。这是理解 `ICallData::Process` 的关键。

```
Client → gRPC → CQ (第一次) → Handler.Process → 提交给 Triton async infer
                                                          ↓
                             CQ (第二次) ← Finish() ← 组装 response ← Triton 回调
                                ↓
                            Handler.Process → 清理 CallData
```

用 mermaid 画出来，就是全章的骨架：

```mermaid
sequenceDiagram
    participant Client
    participant Server as gRPC Server
    participant CQ as Completion Queue
    participant Worker as Handler
    participant Triton as Core Server

    Client->>Server: send infer request
    Server->>CQ: request arrived
    Worker->>CQ: wait for next event
    CQ-->>Worker: return request tag
    Worker->>Triton: enqueue inference
    Triton-->>Worker: response ready callback
    Worker->>Server: prepare reply
    Server->>CQ: reply socket drained
    Worker->>CQ: wait for next event
    CQ-->>Worker: return finish tag
    Worker->>Server: done cleanup
    Server-->>Client: deliver reply
```

看清这个「两次过路」结构，你就理解了为什么 `HandlerBase::Start()` 里必须有一个 `while` 死循环——它不是「处理一次」就退出，而是「不停地把 CQ 里冒出来的事件认领下来」。这也是为什么 `src/main.cc` 里 `GracefulStop` 需要在停止时先 `DisableNewConnections()`，再等 `WaitForConnectionsToClose()`，最后才真正 shutdown gRPC——因为任何在飞的 CallData 都会继续往 CQ 里扔事件，你必须等这些事件处理干净。

## 优雅关闭：让车道先关入口，再清空路面

`src/main.cc` 的 `StopEndpoints`（`src/main.cc:~300`）给了 gRPC 服务更长的「台阶」：

```cpp
// src/main.cc (StopEndpoints, 优雅关闭分支)
TRITONSERVER_Error* err = g_grpc_service->GracefulStop(exit_timeout_secs);
```

`GracefulStop`（`src/grpc/grpc_server.h:113`）不是简单地 `server_->Shutdown()`。它里面的步骤大致是：

1. **`DisableNewConnections()`**：把 `accepting_new_conn_` 设成 `false`，并把 `server_` 的 `Shutdown` 设置为「不再接受新连接，但允许在飞的 RPC 走完」。
2. **`WaitForConnectionsToClose(exit_timeout_secs, service_name)`**：轮询 `conn_cnt_`（`src/grpc/grpc_server.h:~164`，一个 `std::atomic<uint32_t>`）直到计数归零或超时。
3. **`Stop()`**：粗暴地停掉所有 CQ 和工作线程，丢弃剩余 CallData。

这个两步设计是对生产环境的必要妥协：客户端能在 `exit_timeout_secs` 内收到自己的响应，运维也能保证进程一定会在有限时间内退出。计数器 `conn_cnt_` 由 `conn_mtx_`（`std::shared_mutex`）保护，在 RPC 开始/结束的时候增减——这也解释了为什么 `GracefulStop` 是唯一一个需要额外 `graceful_shutdown_thread_` 的环节（`src/grpc/grpc_server.h:~161`），因为它要异步等待，而不是阻塞主线程。

顺带提一句：从 `src/main.cc` 的调用顺序看，**HTTP 是先停的**（`g_http_service->Stop()`），gRPC 是**第二**个停的。这说明优雅关闭的语义是「先关快的一次性连接，再关长连接/流式连接」。如果你的客户端同时挂着 HTTP 和 gRPC，那么在收到 SIGTERM 后，gRPC 会比 HTTP 多活几十秒。

## `Options`：所有旋钮的目录

`src/grpc/grpc_server.h:78` 的 `Options` 是一个大的配置抽屉，里面嵌了三个小抽屉：

```cpp
struct Options {
  SocketOptions socket_;          // 地址、端口、reuse_port
  SslOptions ssl_;                // SSL / mTLS
  KeepAliveOptions keep_alive_;   // HTTP/2 keepalive 参数
  grpc_compression_level infer_compression_level_;
  int infer_thread_count_{2};              // 每类 handler 的线程数
  int infer_allocation_pool_size_{8};      // 请求/响应对象复用池
  int max_response_pool_size_{INT_MAX};    // 响应池上限
  RestrictedFeatures restricted_protocols_;
  std::string forward_header_pattern_;
};
```

对新生最有用的是这三个：

- `infer_thread_count_{2}`（`:90`）：直接影响 `model_infer_handlers_` 和 `model_stream_infer_handlers_` 的长度。模型是 request-bounded（例如 Python backend 的 GIL）而不是 GPU-bounded 时，调大这个值可以显著提高吞吐。
- `infer_allocation_pool_size_{8}`（`:94`）：gRPC 会预分配 `ModelInferRequest` / `ModelInferResponse` 对象并复用。在稳定高 QPS 下，这能把每次请求的 protobuf 构造开销压到接近零；但如果你把 in-flight 请求峰值设得比这个值大，多出来的部分就会走额外分配。
- `forward_header_pattern_`（`:101`）：允许把特定 HTTP/gRPC 头透传进 Triton 请求的 parameter 里。注意 gRPC 的 header 强制小写，所以 `kRestrictedProtocolHeaderTemplate`（`src/grpc/grpc_server.h:48`）里也是 `triton-grpc-protocol-` 全小写——这是个很容易踩的细节。

这些配置从哪里来？由 `g_triton_params.grpc_options_` 提供，最终由 `command_line_parser.h` 从命令行解析。这和 [第 2 章](02_tritonserver_serveroptions.md)的 `TRITONSERVER_ServerOptions` 是**两套完全独立**的选项系统：一个控制厨房，一个控制前台。改 gRPC 的线程数不会影响模型加载，改 ServerOptions 的模型仓库路径也不会重启 gRPC 监听。这个边界在排查「为什么改了后台配置但 8001 没反应」时特别重要。

## 设计取舍

**为什么用三个 CQ 而不是一个？**
最直接的原因是**隔离**。如果健康检查和推理共用一条 CQ，那么一次 3 秒的推理会占住工作线程，`GetModelConfig` 和 `ServerLive` 就要排队。对 Kubernetes 探针来说，一次超过 1 秒的健康检查响应可能直接导致 Pod 被重启。代价是代码复杂度：三个 CQ → 三个 handler 组 → 三套启动/停止逻辑（`src/grpc/grpc_server.h:151` 到 `:158`）。这个取舍在 Triton 这种「一半时间在推理、另一半时间在探活」的业务里是绝对划算的。

**为什么 `common_cq_` 只用一个 handler 线程？**
元数据查询、共享内存注册都是微秒级操作，单线程吞吐远超客户端能产生的 QPS。多线程只会带来 `conn_cnt_` 的争用和调试复杂度。代价是**极端情况**下（例如有人狂打 `GetModelConfig`），`common_cq_` 会堆积，健康检查响应会变慢——这时候就只能靠 `restricted_protocols_` 限制接口访问，而不是加线程。

**为什么 `infer_thread_count_` 默认 2 而不是跟核数？**
CPU-bound 的推理吃满两个线程已经足够；GPU-bound 的推理再多线程也只是把等待队列变长，反而增加内存压力。Triton 的策略是「默认保守，让用户显式调」——这和它在 [第 2 章](02_tritonserver_serveroptions.md)里「模型仓库路径必须显式给」的思路一脉相承。

**`GracefulStop` 的代价**
优雅关闭意味着 `SIGTERM` 后进程可能还要活 `exit_timeout_secs`（默认 30 秒）才能退出。在 Kubernetes 的 `terminationGracePeriodSeconds` 短于这个值时，Pod 会被 SIGKILL 强杀，优雅关闭等于没生效。这是一个「默认配置与部署环境的隐性耦合」，运维部署时必须对齐两个超时值。

**gRPC 相比 HTTP 的真实收益是什么？**
不是「带宽更省」（protobuf 确实更紧凑），而是**双向流 + 多路复用**。普通 `ModelInfer` 在 gRPC 和 HTTP 上的端到端延迟其实差不多；但当你要做 LLM 的流式输出、sequence batcher 的持续喂数据时，HTTP/1.1 的请求-响应模型根本不适用。这时 `model_stream_infer_cq_` 这条车道才是 gRPC 存在的真正理由。

## 面试视角

**Q1：为什么 Triton 的 gRPC 用异步完成队列，而不是每请求一个同步线程？**

答题骨架：gRPC 官方 C++ 推荐异步 CQ 模型，因为线程是稀缺资源。同步模型下每个在飞 RPC 占一个线程，1 万个在飞请求就要 1 万个线程，栈内存和上下文切换就吃光了 CPU。CQ 模型用少量 worker（`infer_thread_count_`）多路复用所有 RPC，线程数恒定。代价是编程复杂度——每次事件都要手动 `Process`，还要记得「创建替补 CallData 保持队列不空」。
常见错误回答：说「异步更快」但说不出具体原因。异步不会让单次请求变快，它只是**让吞吐不随并发数线性劣化**。

**Q2：为什么要拆成 `common_cq_` / `model_infer_cq_` / `model_stream_infer_cq_` 三条？合成一条不行吗？**

答题骨架：合成一条的后果是长尾请求会阻塞短请求——3 秒的推理会挡住 1 毫秒的健康检查，导致 Kubernetes 探针超时、Pod 被误杀。按「请求权重」拆车道的代价是 handler 数量增加、启动/停止逻辑变复杂，收益是**关键路径隔离**。注意：Triton 按「重量级」拆，而不是按「服务类型」拆（元数据和健康检查合并到 common 而不是每个都开一条）。
常见错误回答：认为每条 CQ 对应一个接口。实际上 `common_cq_` 承载了 8 个左右的 RPC 接口，本质是「所有轻量接口共享一条快速车道」。

**Q3：`HandlerBase` 和 `ICallData` 拆成两个接口，为什么不合并？**

答题骨架：职责不同。`HandlerBase` 是「车道管理员」——启停线程、绑定 CQ、处理 CQ 关闭；`ICallData` 是「单条 RPC 的状态机」——一次请求从收到到回包的全部状态。合在一起会让每个 CallData 都持有 CQ 生命周期管理的逻辑，而 CallData 是被高频创建销毁的（每请求一个）。分开后 CallData 只需要关心自己的状态转换，Handler 只创建一次、长期存活。
常见错误回答：说「接口粒度更细」但说不出成本收益。真正的收益是：Handler 的 change rate 低（跑道稳定），CallData 的 change rate 高（每种 RPC 一个子类），分开后修改一个不影响另一个。

**Q4：`GracefulStop` 是怎么做到的？如果客户端卡住怎么办？**

答题骨架：三步走——`DisableNewConnections` 让 gRPC 底层不再 accept 新连接；`WaitForConnectionsToClose` 轮询 `conn_cnt_` 这个原子计数器，等待所有在飞 RPC 结束；最后 `Stop()` 强制 shutdown 并清理。`exit_timeout_secs` 是硬上限，超过就直接 SIGKILL 级别的进程清理。这意味着「卡住的客户端」会阻塞别人退出——但只要总时长受 `exit_timeout_secs` 控制，进程一定会死。运维侧要把 `exit_timeout_secs` 设得小于 Kubernetes 的 `terminationGracePeriodSeconds`，否则优雅关闭形同虚设。
常见错误回答：认为 GracefulStop 会主动断开卡住的客户端。不会——它只会等，等到超时再放弃。

**Q5：健康检查为什么可以和推理共享「不阻塞」的保证？**

答题骨架：因为二者在**物理上**就不共享线程：`common_cq_` 和 `model_infer_cq_` 是两条独立的完成队列，各自有独立的 handler 线程。所以即使 `model_infer_handlers_` 全部被 3 秒推理占满，`common_handler_` 依然空闲，能秒回 `ServerLive`。这是 CQ 分离带来的直接结果。反过来说，如果健康检查和推理共用一条 CQ，就算 gRPC 再异步，那唯一的 handler 线程也只能串行处理，一样会被阻塞。
常见错误回答：认为 gRPC 的异步特性本身就保证了不阻塞。异步只是不阻塞**线程**，但同一线程上的事件仍然按到达顺序处理。分离线程才是真正让路径独立的机制。

## 接下来

到这里，你已经把 Triton 的三条入口通道（HTTP([第 5 章](05_httpserver.md))、HTTPAPIServer([第 6 章](06_httpapiserver.md))、gRPC）都看完了。三条通道通过同一个 `TRITONSERVER_Server` 句柄，把请求丢进厨房；厨房用 `SharedMemoryManager`([第 3 章](03_sharedmemorymanager.md))搬运大块数据，用 `TraceManager`([第 4 章](04_tracemanager.md))记录时间线，用 `TRITONSERVER_ServerOptions`([第 2 章](02_tritonserver_serveroptions.md))决定厨房大小。

但你可能已经注意到一个漏洞：所有前面的章节里，模型都是「经典模型」——输入张量、输出张量、一次推理。可近两年 Triton 上跑的最多的负载其实是 **LLM**：`ModelStreamInfer` 这一条车道承载了 `text_input` → `token` 流、`sequence_start/end` 的会话管理、KV cache 复用。这些东西不是 `TRITONSERVER_Server` 天然懂的，而是被一层新的引擎包了起来。

下一章《[LLMEngine](08_llmengine.md)》会带你走进这台引擎：它如何在 gRPC 流式通道之上实现 token 级的流式输出、如何与 vLLM / TensorRT-LLM 这类 backend 对接、以及为什么 Triton 的 LLM 路径需要一套和经典推理完全不同的抽象。在此之前，先记住这一章的核心：**gRPC 端点的本质不是协议适配，而是「把不同类型的 RPC 分到不同车道上，让它们互不打扰」**。