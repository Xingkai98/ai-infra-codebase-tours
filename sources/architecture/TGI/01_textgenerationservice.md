# Chapter 1: TextGenerationService

想象这样一个瞬间：你在网页聊天框里敲下"讲个笑话"，回车。接下来发生的事里藏着一个特别典型的分布式难题——**说自然语言的是一头（Rust 写的路由/HTTP 服务），跑模型推理的是另一头（Python + PyTorch + CUDA）**。两边用不同的语言、不同的进程、可能不同的机器，甚至连内存都不共享。

它们怎么把"这句话要模型补全 100 个 token"这个意图准确地传达给另一边？又怎么把"这是第 1 个 token 的 logprob、这是第 100 个 token 该结束了"这些碎片结果原样带回来？

答案是：**一份标准化的点菜单**。

在 text-generation-inference（TGI）里，这张菜单的官方文本就是 `proto/v3/generate.proto:5`。整套系统对外宣称的核心接口，都写在那个 `service TextGenerationService { ... }` 块里。这一章我们就是来看这张菜单上有几道菜、每道菜参数指向什么、为什么非得这么设计。

## 餐厅类比：前台、后厨、点菜单

把整个 TGI 部署想成一家餐厅：

- **前台**（Rust router）：接待客人（HTTP 请求），校验他想吃什么、给他排个号、告诉他"您的菜 3 分钟后到"。具体逻辑在 [Infer](03_infer.md) 和 [Backend](02_backend.md) 两章讲。
- **后厨**（Python 模型服务）：真正做菜的地方，一帮厨师（GPU）在这里炒菜（跑前向）。实现在 `server/text_generation_server/server.py:50` 附近的 `TextGenerationService` 类里。
- **点菜单**：两边共用的单据格式。**前台不关心后厨用什么锅**，后厨不关心客人怎么点单——只要单子按标准格式填完，谁来做都行。

TGI 把点菜单写死在 `.proto` 文件里，两边都根据它自动生成 stub 和序列化代码。所以只要菜单不变，任何一边换实现（Rust 换版本、Python 换模型、甚至切到别的推理后端）都不会影响另一边。这就是 gRPC + protobuf 的核心价值：**契约先行，实现自由**。

## 菜单上都有什么：8 个 RPC

打开 `proto/v3/generate.proto:5`，你会看到 8 个 `rpc` 方法。我按用途把它们分成三组。

**① 元信息类**（不涉及推理，只问"你是谁、你行不行"）

- `Info`：模型自我描述——token 上限、需不需要 padding、dtype 是 fp16 还是 bf16、支不支持 chunking、有没有启用 prefix caching。返回的 `InfoResponse` 里还有 `block_size`、`attention_impl` 两个字段，直接决定了 Rust 端 `Queue` 和 `BlockAllocator` 怎么建（见 `backends/v3/src/backend.rs:34` 附近 `BackendV3::new`）。
- `ServiceDiscovery`：多卡时告诉外面"还有其它 shard 在哪些 socket 上"。在 `server.py:83` 附近只返回 `server_urls`。
- `Health`：健康检查。`server.py:73` 里的实现非常朴素——分配两个 `2x2` 的 CUDA 张量，只要不炸就返回成功。这是"能碰 GPU、还没 OOM"的最小探针。

**② 生命周期类**

- `Warmup`：启动时"试菜"。让模型先跑一个小 batch，探出它到底能撑多大 context，顺便触发 CUDA graph、Exllama buffer、flashinfer handle 这类懒初始化。返回 `max_supported_total_tokens`、`max_input_tokens`、`max_total_tokens`——这三个数字会写回 Rust 端的启动配置。代码在 `server/text_generation_server/server.py:96`。
- `ClearCache` / `FilterBatch`：批管理。清空某个 batch 的 KV cache，或者在某个 batch 里剔除已经停了的请求。这俩 API 看起来不起眼，但是**显存不泄漏的关键**——后文会展开。

**③ 推理类**（重头戏）

- `Prefill`：把一整段 prompt 灌进去，跑第一遍前向，吐出"第一个生成的 token + 下一个 cached batch 的句柄"。实现在 `server.py:140` 附近。
- `Decode`：拿着 cached batch 的句柄，每次前进一步，生成一个 token。这是整个 TGI 里被调用最频繁的 RPC——每个 batch 每生成一个 token 就调一次。

这 8 个接口的**输入输出**就是本章剩下的全部内容。而在它们背后，真正支撑起来的抽象是 `Request`、`Batch`、`CachedBatch` 三层消息。

## 核心消息：从 Request 到 CachedBatch

推理类接口的参数不是裸字符串，而是三层嵌套。最外层是"篮子"：

```protobuf
message Batch {
  uint64 id = 1;
  repeated Request requests = 2;
  uint32 size = 3;
  uint32 max_tokens = 4;
  uint32 max_blocks = 5;
}
```

一次 prefill/decode 通常不是处理一个请求，而是一堆（为什么？参见 [Batch](05_batch.md) 那一章）。`id` 是这家餐厅给这一桌菜编的号，`max_tokens` 是预算——后厨拿这个数字提前把 KV cache 张量准备好，避免运行到一半才发现爆显存。这些字段的具体计算在 [Queue](04_queue.md) 里会讲透。

往下一层是 `Request`（`proto/v3/generate.proto` 里定义），关键字段：

- `input_chunks`：既可以是文本也可以是图片，多模态模型直接用这个字段兼容
- `parameters`：`NextTokenChooserParameters`，把 temperature、top_k、top_p、seed、repetition_penalty 一次性打包
- `stopping_parameters`：max_new_tokens、stop_sequences
- `blocks` / `slots`：**答案就在字段名里**——这是 PagedAttention 的物理落盘位置，后端不需要重复分配
- `cache_len` / `chunk_len`：prefix caching 和 prefill chunking 时表示"多少 token 可以从 KV cache 里直接复用"

而 `CachedBatch` 是"简化的 Batch 句柄"。真正的 KV cache 留在 Python 端的 `Cache` 对象里（`server.py:50` 附近构造 `Cache()` 后一路传递），Rust 只持有 `id`、`request_ids`、`size`、`max_tokens`。每次 decode，Rust 把这个句柄发回去，Python 从 cache 里 `pop` 出来继续跑——这样 **Rust 端不需要持有 GPU 上的任何东西**。这是跨进程解耦最有效的设计之一。

## 一次完整请求的旅程

具体到代码执行，一个请求会经过这些地方：

1. Rust 端 client 收到请求，交给 `BackendV3::schedule()`（`backends/v3/src/backend.rs`）投进 `Queue`；
2. 后台的 `batching_task` 循环通过 `queue.next_batch(...)`（`backends/v3/src/queue.rs:97`）拼出一个 `Request` 列表，包成 `Batch`；
3. 调 `ShardedClient::prefill(batch, cached_batch)`，在 gRPC 层被序列化成 `PrefillRequest`，发到 Python；
4. Python 的 `TextGenerationService.Prefill`（`server/text_generation_server/server.py:140`）拿到 `PrefillRequest`，反序列化成内部 `Batch`，调 `model.generate_token(batch)`；
5. 得到 `(generations, next_batch)`，把 `next_batch` 塞进本地 `Cache`，把 generations 和 next_batch 的**句柄**打包返回；
6. Rust 端收到后，把 `generations` 里的 token 通过 `filter_send_generations` 发给上层 stream，`next_batch` 留着做下一次 decode；
7. 如果这几个请求还没跑完，进入下一次 `decode` 循环；
8. 任何一个请求命中 stopping criteria，就把它从 entries 里摘掉；如果整个 batch 都空了，break，回到 3 等下一个 batch。

用 mermaid 串起来大概是这个样子：

```mermaid
sequenceDiagram
    participant R as Rust Router
    participant B as Backend Queue
    participant C as gRPC Client
    participant P as Python Model

    R->>B: Submit generation request
    B->>B: Batch requests together
    B->>C: Request prefill batch
    C->>P: gRPC Prefill call
    P->>P: Run prefill forward pass
    P-->>C: Return generations and next batch
    C-->>B: Prefill generations
    B->>C: Request decode token
    C->>P: gRPC Decode call
    P->>P: Run decode forward pass
    P-->>C: Return next token
    C-->>B: Token generations
    B->>R: Stream tokens back
```

注意这里有个**关键设计**：`Prefill` 和 `Decode` 是**两次独立的 RPC**，不是一次长连接。为什么？因为两次之间 batch 可能变——可能合并、可能拆分、可能有请求被取消。**"两次分离"给了调度器在每个边界上重新决策的机会**，代价是每个 token 都要跑一次完整的 gRPC 往返（几十微秒——对几十毫秒的模型前向来说不算负担）。

## 设计取舍

**为什么用 gRPC + protobuf，而不是 JSON/HTTP 或共享内存？**

- HTTP/JSON 的文本开销太大。一个 decode 请求里包含整批 request 的参数，每次都要序列化一遍，反序列化对 Python 的 CPU 是实打实的成本。protobuf 二进制、字段编号、可选字段，序列化通常快一个数量级。
- 共享内存理论上最快，但要求两个进程在同一台机器上、需要自己做同步；gRPC 天然支持 UDS / TCP、多 shard 联邦、健康检查。
- **代价**：编译期生成 stub，`generate.proto` 一改就要重新编译 Rust 和 Python 两边，破坏向后兼容；调试时得用 `grpcurl` 或自写工具，不能像 curl 那样直接打。

**为什么 `Prefill` 返回的是 `CachedBatch` 句柄而不是完整的 KV cache？**

- KV cache 可能几百 MB 到几 GB，绝对不可能走 gRPC。句柄 + 本地 Python cache 是最经济的方案。
- **代价**：Rust 端必须精确管理句柄的生命周期——一旦 Rust 说"我不需要这个 batch 了"却没通知 Python，Python 端的 cache 就漏了。这正是 `ClearCache` / `FilterBatch` 存在的原因。

**为什么 `CachedBatch` 只有 `request_ids` 却没有完整的 `Request` 列表？**

- 因为 decode 阶段不需要重新发 prompt 和参数。一次 decode 只要知道"哪几个 request 还在跑"和"这批的 KV 在哪"就够了。
- **代价**：如果有 request 中途被取消，Python 需要用 `FilterBatch` 重新对齐。`backends/v3/src/backend.rs` 的 `filter_batch` 就是干这个的。

**过载时会发生什么？**

当客户并发猛涨，`max_batch_total_tokens` 提前耗尽，`Queue::next_batch` 会不断把队首 entry 推回队尾（`backends/v3/src/queue.rs` 里"Over budget"分支）。这时候 gRPC 层看到的是**请求数没变但每个 batch 变小了**——GPU 利用率会下降，`tgi_batch_inference_count` 涨得比 tokens 快。这就是为什么 `InfoResponse` 必须把 `block_size` 报给 Rust 端：Rust 要靠它把 prefill_token_budget 向上取整到 block 的整数倍，否则最后一块 block 就浪费了。

## 面试视角

**Q1：为什么 TGI 的 Rust-Python 通信要用 gRPC，而不是 HTTP？**

A：核心原因是**低开销 + 强类型 schema**。gRPC 用 protobuf 二进制序列化，比 JSON 快好几倍；而且 `.proto` 文件天然是 Rust 和 Python 的契约，任何一方改字段都会被编译期/加载期发现。HTTP + JSON 适合对外 API（人可读、工具链丰富），但内部服务间调用更看重延迟和带宽。边界：如果你的部署里两边都在同一进程内（比如单 Python 进程的 vLLM），gRPC 反而变成负担，直接用函数调用更快。

**Q2：`Prefill` 和 `Decode` 为什么拆成两个 RPC，而不是合并成一个？**

A：因为在 prefill 和 decode 之间 batch 是可能变化的——可能合并、可能拆分、可能有请求被取消。拆开让每个阶段都有机会重新决策，调度器可以"prefill 快结束了，看看能不能再凑一批一起 decode"。而且 prompt 长度差异很大，prefill 的 batch size 和 decode 的完全不同（prefill 是计算 bound，decode 是访存 bound），拆开才能各自优化。边界：如果 batch 极小（比如单用户），两次 RPC 的固定开销占比会变大。

**Q3：`InfoResponse` 里的 `block_size` 为什么必须由后厨决定，而不是前台写死？**

A：因为物理 page 大小（通常是 16）取决于硬件和 attention 实现，Python 端知道 `SYSTEM` 是 cuda 还是 rocm、有没有 fp8 KV cache、attention_impl 是 flashinfer 还是 flashdecoding。前台如果写死 16，换到 rocm 或换到 fp8 就可能对不齐。这是"能力自描述"（capability discovery）的典型例子——**前端只做策略，后端报告自己的约束**。边界：如果前台缓存了 `InfoResponse` 却从不刷新（比如后端重启后 GPU 变了），就会出诡异 bug。

**Q4：为什么需要 `Warmup` 这个 API？生产环境不 warmup 会怎样？**

A：warmup 有两个目的：一是把 lazy 初始化的东西（CUDA graph、Exllama 的 kernel buffer、flashinfer 的 handle）跑热；二是**探测模型的最大 context 到底能开多大**——`max_supported_total_tokens` 是显存上限和 config 的结合。不做 warmup 直接上流量，第一个请求的延迟会突然飙高 100 倍以上，而且在多卡场景下可能因为 rank 0 和 rank 1 warmup 时间不同而出现超时。边界：如果模型有 dynamic shape（比如某些带 CUDA graph 的变体），warmup 只能覆盖一部分 shape，剩下的要 fallback。

**Q5：`ClearCache` / `FilterBatch` 的调用时机错了会怎样？**

A：`ClearCache` 用于"整个 batch 都不要了"（所有请求都被取消、或者出错重试），`FilterBatch` 用于"只剔除几个"。如果 Rust 端在 batch 已经空的情况下没触发 clear，Python 端的 `Cache` 就一直持有这块 KV，显存泄漏；反过来，如果 filter 传了错误的 request_ids 顺序，Python 端拼接 batch 时会错位，导致生成的 token 落到错的请求上——这种错误极难 debug，因为日志上看不出问题。边界：在多 shard 场景下，clear/filter 必须广播到所有 shard，否则某一个 shard 会残留。

---

现在你已经看清这份"点菜单"长什么样、为什么这么设计。但菜单本身不会做饭——真正决定"什么时候下单、下多少、什么时候催菜"的是 Rust 端那套后台调度逻辑。下一章我们进入 [Backend](02_backend.md)，看看 `sharded` 客户端如何把这份契约变成真正的请求流。