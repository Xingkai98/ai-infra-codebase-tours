# Chapter 2: Backend

凌晨两点，一张 GPU 卡掉了。监控面板上 HTTP 服务仍然是绿色的，端口还在监听，`/health` 也返回 200。但用户发来的每一条“讲个笑话”都超时了。

为什么？因为“HTTP 进程活着”和“推理后端还能干活”是两件完全不同的事。第 1 章我们看过那份标准点菜单 [TextGenerationService](01_textgenerationservice.md)：router 和 Python 推理服务之间用 gRPC 约定好了 `Prefill`、`Decode`、`Health` 这些菜。但菜单本身不会做菜。真正的问题是：**谁把校验后的请求送进后厨？谁决定这一批先做哪几桌？谁在 GPU 掉卡时把“暂停营业”的牌子挂出去？**

这一章讲的就是 router 里的 **Backend**。它不是模型，也不是 HTTP 层，而是夹在两者之间的调度台：收到订单，安排给具体执行系统，同时持续报告系统是否可用。

## 调度台不是厨房，而是厨房的接口

先看 `Backend` 这个 trait 长什么样。它定义在 `router/src/infer/mod.rs:31` 附近，整个接口非常薄：

```rust
#[async_trait]
pub trait Backend {
    fn schedule(
        &self,
        request: ValidGenerateRequest,
    ) -> Result<UnboundedReceiverStream<Result<InferStreamResponse, InferError>>, InferError>;

    async fn health(&self, current_health: bool) -> bool;

    fn start_health(&self) -> bool { false }

    fn name(&self) -> &'static str;
}
```

只有四个方法，但每个都值得琢磨。

`schedule` 接收的是 `ValidGenerateRequest`——注意，是**校验后**的请求。参数合不合法、token 有没有超长、stop sequence 是不是太多，这些在进入 Backend 之前已经由 validation 层处理完了。Backend 不负责“这单能不能接”，它负责“这单接下来怎么走”。

返回值更关键：不是 `Result<Response, Error>`，而是一个 **stream**。因为大模型生成不是一次性返回的，而是一个 token 一个 token 往外吐。用户看到第一个字的时间，和看到最后一个字的时间，可能差十几秒。如果 Backend 等到全部生成完再返回，聊天框会空白很久，流式体验就没了。

`health` 接收一个 `current_health: bool`，返回新的健康状态。这个参数不是装饰品，它让健康检查可以“分级”：当前健康时做轻量检查，当前不健康时做深度检查。后面会展开。

`start_health` 是启动时的初始健康状态，默认 `false`。`name` 返回后端名称，用于日志、指标和多后端选择。

你可以把 Backend 想成餐厅前台和后厨之间的**传菜口**：前台把点菜单递过来，传菜口不关心菜怎么做，但它知道单子该放进哪个队列、后厨现在能不能接单、以及出菜时怎么把盘子一片片递回前台。

## BackendV3 的三件套

真正实现这个 trait 的是 `BackendV3`，在 `backends/v3/src/backend.rs:18` 附近。它的字段很少：

```rust
pub struct BackendV3 {
    /// Request queue
    queue: Queue,
    /// Notify batcher on queue appends
    batching_task_notifier: Arc<Notify>,
    /// Client clone, used for health checks to skip the queue
    client: ShardedClient,
}
```

三个字段，对应三件事。

`queue` 是请求队列。所有通过 `schedule` 进来的请求，先被包装成 `Entry`，然后 append 到这个队列里。队列的内部实现、怎么按 token 预算挑请求、怎么分配 KV cache block，是下一章 [Queue](04_queue.md) 的内容。这里你只需要知道：**Backend 不自己保存请求，它把请求交给 Queue 保管**。

`batching_task_notifier` 是一个 `tokio::sync::Notify`。它的作用像传菜口的按铃：每来一个新订单，`schedule` 就按一下铃，唤醒后台的 batching task。如果没有这个铃，后台任务只能靠定时轮询，要么延迟高，要么空转浪费 CPU。

`client` 是 `ShardedClient`，负责和 Python 推理服务的多个 shard 通信。注意注释里那句 “used for health checks to skip the queue”——健康检查不走队列，直接问 shard。因为健康检查如果排在几百个生成请求后面，等它返回时故障可能已经持续几分钟了。

## schedule：把订单放进传菜口，然后递回一根管子

`schedule` 的实现集中在 `backends/v3/src/backend.rs:75` 附近。去掉错误处理和注释后，核心就四步：

```rust
let (response_tx, response_rx) = mpsc::unbounded_channel();

self.queue.append(Entry {
    request,
    response_tx,
    span: Span::current(),
    queue_time: Instant::now(),
    // ...
});

self.batching_task_notifier.notify_one();

Ok(UnboundedReceiverStream::new(response_rx))
```

第一步，创建一条 mpsc 通道。`response_tx` 交给后台任务，后台任务每生成一个 token 就往里塞一条消息；`response_rx` 被包装成 stream 返回给调用方。这条通道就是“出菜口”：厨房做好一份，就从这里递出来一份。

第二步，把请求包装成 `Entry` 塞进 `Queue`。`Entry` 里除了请求本身，还带了 `response_tx`、tracing span、入队时间。这些字段是后面做延迟统计和链路追踪用的。

第三步，`notify_one()` 按铃。后台 batching task 正卡在 `notifier.notified().await` 上睡觉，这一下就把它叫醒了。

第四步，返回 stream。调用方拿到的是一个 `UnboundedReceiverStream`，可以不断 `next().await`，直到收到 `InferStreamResponse::End` 或者错误。

整个 `schedule` 是**非阻塞**的：它不等待模型生成，只负责把请求放进队列并交回一根管子。真正的计算发生在后台任务里。这也是为什么 `schedule` 的返回类型是 `Result<Stream, InferError>`，而不是 `Result<Response, InferError>`——它只可能在你“连队列都放不进去”时失败，比如通道关闭。

用一张图看完整链路：

```mermaid
sequenceDiagram
    participant U as User
    participant R as Router
    participant B as Backend
    participant Q as Queue
    participant S as Shards

    U->>R: Send prompt over HTTP
    R->>B: Schedule validated request
    B->>Q: Append entry and notify
    Q-->>B: Return next batch
    B->>S: Prefill and decode over gRPC
    S-->>B: Stream generations
    B-->>R: Stream tokens through channel
    R-->>U: Stream SSE response
```

这张图里，Backend 既是入口也是出口：入口是 `schedule` 把 `Entry` 放进 Queue，出口是后台任务把 `Generation` 转成 `InferStreamResponse` 写回 `response_tx`。Queue 和 Shards 之间的“Return next batch”不是一次 RPC，而是后台 batching task 反复调用 `queue.next_batch()` 的结果。

## 后台 batching_task：一个不会退出的循环

`schedule` 只是把订单放进传菜口。真正做菜的是 `batching_task`，它在 `BackendV3::new` 里被 `tokio::spawn` 出去，函数体在 `backends/v3/src/backend.rs:120` 附近。

它的骨架是一个无限循环：

```rust
loop {
    notifier.notified().await;

    while let Some((mut entries, batch, span)) = queue
        .next_batch(None, max_batch_size, max_batch_prefill_tokens, max_batch_total_tokens)
        .await
    {
        let mut cached_batch = prefill(&mut client, batch, None, &mut entries).await;
        while let Some(batch) = cached_batch {
            // 尝试拼接新请求、decode 一个 token、过滤已停止的请求
            cached_batch = decode(&mut client, batches, &mut entries).await;
        }
    }
}
```

外层循环等 `notifier`。被唤醒后，内层 `while` 不断从 `Queue` 取 batch，直到队列里没有可用的请求。

取到 batch 后先做 `prefill`。Prefill 是“把用户输入的整段 prompt 一次性喂给模型，算出第一个 token 和 KV cache”的阶段。它返回一个 `CachedBatch`，里面记录了哪些请求还在跑、当前 batch 占了多少 token、下一个 token 该从哪个 slot 读写。

然后进入 `decode` 循环。每轮 decode 给每个还活着的请求生成一个 token，然后检查有没有请求命中停止条件（EOS、stop sequence、max_new_tokens）。命中的请求会从 `entries` 里删掉，并通过 `response_tx` 收到最后一条 `InferStreamResponse::End`。

这里有一个容易忽略的细节：**decode 循环里还会尝试拼接新请求**。如果模型支持 chunking，新请求可以和当前 batch 拼在一起做 prefill；如果不支持，新请求只能等当前 batch 空出来。这就是 `waiting_served_ratio` 和 `max_waiting_tokens` 这两个参数的用武之地。它们控制“当前 batch 要不要为了接新客而提前结束”，细节在 [Queue](04_queue.md) 和 [Batch](05_batch.md) 里讲。

## 健康检查：不是 ping，而是“真的能分配显存”

回到开头那个凌晨两点的故障。HTTP 端口还活着，但 GPU 掉卡了。Backend 的 `health` 方法就是用来发现这种事的。

实现很短，在 `backends/v3/src/backend.rs:95` 附近：

```rust
async fn health(&self, current_health: bool) -> bool {
    if current_health {
        self.client.device_health().await
    } else {
        self.client.model_health().await
    }
    .is_ok()
}
```

注意这个分支。如果当前状态是健康的，只调用 `device_health()`；如果当前已经不健康了，才调用 `model_health()`。

为什么？因为 `device_health()` 是轻量检查，只验证“shard 还能不能在设备上分配一小块内存”。Python 端的 `Health` 实现会真的执行一次 CUDA 分配，代码在 `server/text_generation_server/server.py:79` 附近：

```python
async def Health(self, request, context):
    if self.model.device.type == "cuda":
        torch.zeros((2, 2)).cuda()
    return generate_pb2.HealthResponse()
```

`torch.zeros((2, 2)).cuda()` 只分配 4 个 float，几乎不耗时，但它会触发 CUDA context 的检查。如果卡掉了、驱动崩了、显存被别的进程吃光了，这一行会抛异常，gRPC 返回错误，`device_health()` 失败，Backend 就把健康状态翻成 `false`。

而 `model_health()` 是深度检查。它可能会重新加载模型、重新建立 CUDA graph、重新分配 KV cache。这个操作很重，不能每次健康检查都做。所以设计成两级：**健康时只做轻量探活，不健康时才尝试深度恢复**。这就像一个值班医生：平时量个体温就行，真发烧了才做全面检查。

`start_health` 在 `BackendV3` 里返回 `true`，因为 v3 的启动流程包含 warmup，服务开始接受请求时后端已经就绪。默认 trait 实现返回 `false`，适合那些启动后还需要一段时间才能服务的后端。

`health` 的状态会被 `Infer` 保存在一个 `AtomicBool` 里。第 3 章 [Infer](03_infer.md) 会讲它怎么用这个状态做请求准入：不健康时直接拒绝新请求，而不是让它们排队等到超时。

## 后端名称：为什么需要 `tgi-v3`

`name` 方法返回 `"tgi-v3"`，在 `backends/v3/src/backend.rs:105` 附近。看起来无关紧要，但它是可观测性的一部分。

TGI 的 workspace 里不止一个后端：`backends/v2`、`backends/v3`、`backends/trtllm`、`backends/llamacpp`。它们实现同一个 `Backend` trait，但内部行为不同。`name` 会被写进日志、metrics 标签、甚至 `/info` 响应里。运维看到 `tgi-v3` 就知道请求走的是 v3 的 batching 逻辑，而不是 v2 的旧路径。

这也解释了为什么 `Backend` trait 要设计得这么薄：它是一层**多态边界**。router 的 HTTP 层、validation 层、chat template 层都不关心背后是 v3 还是 TensorRT-LLM，它们只依赖 `schedule`、`health`、`name` 这三个契约。新增一个后端，只需要实现这四个方法，不用改 router 的其余部分。

## 启动链路：Backend 先于 HTTP server

还有一个容易被忽略的点：Backend 不是 HTTP server 启动后才创建的。在 `backends/v3/src/main.rs:160` 附近，`main` 函数先调用 `connect_backend`，拿到 `(backend, backend_info)`，然后才启动 `server::run`。

```rust
let (backend, backend_info) = connect_backend(
    max_input_tokens,
    max_total_tokens,
    master_shard_uds_path,
    // ...
).await?;
```

`connect_backend` 会做几件事：连接所有 shard 的 Unix socket、调用 `Info` 拿到模型信息、调用 `Warmup` 让模型跑一次前向、根据 warmup 结果确定 `max_input_tokens` 和 `max_total_tokens` 的实际值。然后 `main` 才用这些值去校验参数：

- `max_input_tokens` 必须小于 `max_total_tokens`
- 如果模型不支持 chunking，`max_batch_prefill_tokens` 必须大于等于 `max_input_tokens`
- `max_batch_prefill_tokens` 不能超过 `max_batch_total_tokens`

这些校验发生在 HTTP server 启动之前。如果参数不合法，进程直接退出，不会出现“服务起来了但每个请求都 500”的情况。这是 Backend 作为“调度台”的另一面：它不仅调度请求，还在启动时决定了整个服务的容量边界。

## 设计取舍

**为什么 `schedule` 返回 stream，而不是 `Future<Response>`？**

因为生成是流式的。如果返回一个 `Future`，调用方必须等模型生成完所有 token 才能拿到结果，首 token 延迟会等于总生成时间。返回 stream 后，第一个 token 可以在 prefill 完成后立刻推给用户，后面的 token 逐个到达。代价是调用方要处理流式状态：什么时候算结束、中途出错怎么半途而废、客户端断开后怎么取消。TGI 用 `InferStreamResponse::End` 和 `response_tx.is_closed()` 来处理这些边界。

**为什么用 mpsc + Notify，而不是每个请求 spawn 一个任务？**

如果每个请求一个 tokio task，每个 task 自己调 gRPC，那么 batching 就无从谈起：每个请求独立走 prefill/decode，GPU 利用率会非常低。集中到一个 batching task 后，调度器拥有全局视野，可以把多个请求拼成一个 batch，一次前向算完。代价是单点：batching task 如果 panic，整个后端就停止调度。TGI 用 `tokio::spawn` 加无限循环来保证它不会正常退出，但 panic 仍然需要外层监控。

**为什么健康检查要分两级？**

如果每次 `/health` 都调 `model_health()`，健康检查本身就会成为负载：重新加载模型、重建 CUDA graph 可能耗时几秒，高频探活会把 GPU 打满。反过来，如果永远只调 `device_health()`，模型级故障（比如权重损坏、tokenizer 异常）就发现不了。两级设计把“探活”和“恢复”分开：健康时低成本确认设备可用，不健康时才付出高成本尝试恢复。代价是故障发现有一个窗口期：设备检查通过但模型已经算错时，健康检查仍然会报健康。

**为什么 prefill/decode 出错要丢弃整个 batch？**

看 `backends/v3/src/backend.rs` 里 `prefill` 的错误分支：一旦 `client.prefill()` 返回 `Err`，代码会 `client.clear_cache(Some(batch_id))`，然后 `send_errors(err, entries)`，把整个 batch 里所有请求都标记为失败。这是因为 batch 在 Python 端共享 KV cache 和 attention 状态，部分失败后很难确定哪些请求的 cache 还是干净的。丢弃整个 batch 是保守但安全的选择。代价是**错误放大**：一个请求触发 OOM，整批请求一起失败。在高负载下，这会表现为“雪崩式”超时。

**为什么 `Backend` trait 这么薄？**

因为它是多后端切换的边界。v2、v3、TensorRT-LLM、llama.cpp 的内部差异很大：有的用 paged attention，有的不用；有的支持 chunking，有的不支持；有的有独立的 warmup，有的没有。把接口压到 `schedule`、`health`、`name` 四个方法，router 的其余部分就不需要知道这些差异。代价是有些后端特有的能力（比如 speculative decoding 的细粒度控制）无法通过 trait 暴露，只能在具体实现内部处理。

## 面试视角

**Q1：为什么 `Backend::schedule` 返回的是 stream，而不是一次性响应？**

答案骨架：大模型生成是自回归的，每生成一个 token 都要做一次前向。如果等到全部生成完再返回，首 token 延迟会等于总生成时间，用户体验不可接受。返回 stream 后，prefill 完成就可以推第一个 token，后续 token 逐个到达。实现上，`schedule` 创建一条 mpsc 通道，把发送端交给后台 batching task，接收端包装成 `UnboundedReceiverStream` 返回。代价是调用方要处理流式生命周期：结束信号、错误传播、客户端断开后的取消。常见错误是只答“因为要流式输出”，却没有解释**谁在什么时候往 stream 里写数据**——是后台 batching task，不是 `schedule` 本身。

**Q2：健康检查为什么要分 `current_health` 两级？**

答案骨架：健康时只做轻量设备检查，比如在 CUDA 上分配一个 2x2 tensor，验证 context 还能用；不健康时才做深度模型检查，可能涉及重新加载权重或重建 cache。这样避免高频探活把 GPU 打满，同时在故障后给系统一个恢复机会。代价是故障发现存在窗口：设备可用但模型算错时，健康检查可能仍然报健康。常见错误是认为健康检查就是“ping 一下端口”，忽略了推理服务的健康必须触碰设备。

**Q3：如果 batching task panic 了，会发生什么？怎么发现？**

答案骨架：batching task 是 `tokio::spawn` 出来的后台任务，panic 后不会自动重启。此时 `schedule` 仍然能把请求 append 到 Queue，`notify_one` 也仍然会调用，但没有人消费队列，所有请求的 `response_rx` 永远等不到消息，表现为全部超时。发现手段包括：监控 `tgi_queue_size` 持续上涨、`tgi_batch_inference_count` 停止增长、以及进程级 panic 日志。常见错误是只答“服务会崩溃”——实际上 HTTP server 可能还活着，故障是静默的。

**Q4：为什么 prefill/decode 出错要 `clear_cache` 整个 batch，而不是只失败单个请求？**

答案骨架：batch 在 Python 端共享 KV cache 和 attention 状态，一个请求出错后，很难确定其他请求的 cache 是否仍然一致。`clear_cache(batch_id)` 把整个 batch 的缓存清掉，然后 `send_errors` 通知所有 `entries`，是保守但安全的选择。代价是错误放大：一个 OOM 会让整批请求失败。常见错误是认为可以“只重试失败的那个请求”——在 paged attention 下，block 是共享的，部分清理可能导致更隐蔽的脏读。

**Q5：新增一个推理后端，需要实现哪些东西？**

答案骨架：实现 `Backend` trait 的四个方法：`schedule` 把校验后的请求变成 stream，`health` 做健康检查，`start_health` 决定启动时是否健康，`name` 返回后端标识。然后在 `main` 里用对应的 `connect_backend` 建立连接，把 backend 传给 `server::run`。不需要改 HTTP 层、validation 层、chat template 层。常见错误是试图在 `schedule` 里做参数校验——校验应该在进入 Backend 之前完成，Backend 只负责调度。

## 下一章

现在你知道请求怎么被交给调度台，也知道调度台怎么报告“后厨还能不能干活”。但请求进入 Queue 之后，并不会立刻变成 batch。Queue 要按 token 预算挑请求、要处理 chunking、要分配 KV cache block、还要在“接新客”和“让当前 batch 跑完”之间做取舍。

下一章 [Queue](04_queue.md)，我们打开传菜口后面的那本排号簿。