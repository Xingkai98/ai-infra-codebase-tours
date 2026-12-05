# 异步队列、后台任务与事件 — TGI

> Lens：`ch11-queues-jobs-events` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：20 个（benchmark/src/event.rs, integration-tests/models/test_chat_stream_options.py, backends/v2/src/queue.rs, backends/v3/src/queue.rs, integration-tests/models/__snapshots__/test_completion_prompts/test_flash_llama_completion_many_prompts_stream.json, integration-tests/models/__snapshots__/test_completion_prompts/test_flash_llama_completion_stream_usage.json, integration-tests/models/__snapshots__/test_flash_qwen2_5_vl/test_flash_qwen2_5_vl_simple_streaming.json, integration-tests/models/__snapshots__/test_flash_qwen2_vl/test_flash_qwen2_vl_simple_streaming.json…）

## 1. Ask the LLM to map the async architecture

**单一写者队列 actor 框住整层。** 这个代码库把请求准入、批选择、预算判断都收进一个由 Tokio `mpsc` 驱动的后台 `queue_task`，外面只暴露 `Queue` 的发送端；`append` 是发一个命令，`next_batch` 再用 `oneshot` 要回一个批次，于是共享状态不需要加锁。不同寻常的是它没有用外部消息队列，而是把“排队 + 组 batch + v3 里的异步 block 分配”放在同一进程、同一条命令流里，并用无界通道和 tracing span 把请求生命周期串起来。

**Background jobs — 单写者批处理队列（Tokio mpsc + oneshot）。** 后台任务 lane 负责把用户请求排进队列，并在 token 预算内拼成下一个推理 batch，这直接决定吞吐和首 token 延迟。请求线程调用 `Queue::append`，把 `Entry` 包成 `QueueCommand::Append` 丢进 `mpsc::unbounded_channel`；调度端调用 `next_batch` 时再发 `QueueCommand::NextBatch`，并通过 `oneshot` 等待回包。`queue_task` 是唯一持有 `State.entries` 的写者，它顺序处理命令，所以 `VecDeque`、`next_id`、`next_batch_id` 和指标更新都不需要互斥锁。教科书替代方案是用 Redis/RabbitMQ 之类的外部队列加独立 worker，或者用 `Mutex<VecDeque>` 让请求线程自己抢锁。这里没走外部队列，是为了避免每条请求的序列化/反序列化和网络跳转，因为组 batch 需要立刻看到全局队列长度、token budget 和当前 capacity。v3 还把 `BlockAllocator::allocate().await` 放在 `next_batch` 里，让内存块不足时能把 entry 放回队首而不是阻塞整个队列。这种设计用无界通道换低延迟，代价是生产者过快时内存会先涨，需要指标和外部限流兜底。Files: `backends/v2/src/queue.rs`, `backends/v3/src/queue.rs`.

**Scheduled tasks (cron) — 无 cron，由帧预算定时循环占位。** 从由请求触发的后台批处理切到由时钟触发的循环，这个 lane 在代码里没有 cron 守护进程，只有 benchmark 的帧定时器。它每帧按 `fps` 算出一个 frame budget，先 sleep 到下一帧，再 poll 终端事件，超时则发一个 `Event::Tick`，用户看到的是 TUI 不会忙等、按键和 resize 能及时进入事件流。实现用 `tokio::select!` 同时等 `event_loop` 和 `broadcast::Receiver<()>`，关闭信号一到就取消循环，`mpsc::Sender<Event>` 把 `Key`/`Resize`/`Tick` 送给应用，`_shutdown_guard_sender` 用来在任务结束时释放守卫。教科书替代方案是 `tokio::time::interval` 或真正 OS cron/调度器，但这里需要把 crossterm 的非阻塞 poll 和帧预算放在同一个循环里，还要能优雅取消。它没有用 cron 表达式，因为这不是分钟级后台维护，而是交互式 benchmark 的每帧 tick；用 `sleep` 加 `last_frame.elapsed()` 可以避免漂移累积。这个 lane 只存在于 benchmark，不在推理服务请求路径上，所以不要把它误解成生产定时任务。Files: `benchmark/src/event.rs`.

**Outbound webhooks — 空；以 v3 异步 BlockAllocator 占位。** 从每个进程自己的时钟再换到对外通知方向：这个代码库没有 outbound webhook，所以按规则用最重且不归其他 lane 的异步子系统 `BlockAllocator` 占位。它发生在 batching 任务把 entry 放进 batch 之前：`State::next_batch` 根据 `input_length + max_new_tokens + speculate - 1` 向 `BlockAllocator` 申请 KV cache block，若没有足够空闲块就把请求放回队首并停止本轮组 batch。工具是 v3 的可选 `BlockAllocator` 和前缀缓存 radix tree；有 `prefix_caching` 时它会尝试复用匹配前缀，用户要 prefill logprobs 时则故意不传 `input_ids` 以禁用复用。教科书替代方案是启动时预分配固定 KV cache 槽位，或用同步 allocator 加锁管理空闲块。这里选异步 `allocate().await`，是因为 Paged Attention 需要按块动态分配，并且分配失败要作为“本 batch 满”的信号，而不是 panic 或阻塞整个进程。把它放在 `queue_task` 里面而不是拆成独立服务，减少了跨进程一致性成本，但也让 `queue_task` 承担了内存管理的复杂度。严格说它不是 webhook；这是一个空 lane 的占位，提醒读者本切片没有向第三方发 HTTP 回调的路径。Files: `backends/v3/src/queue.rs`（v2 没有 block allocator）.

**Real-time connections — 每请求流式响应通道（mpsc）。** 从内存块分配转向客户端的持续输出：这个 lane 是实时连接，具体做法是给每个队列 entry 绑定一条流式响应通道。一旦 batch 被推理运行时处理，`Entry.response_tx`（`mpsc::UnboundedSender<Result<InferStreamResponse, InferError>>`）就把 token chunk 或错误逐条推给等待的 `Infer` 流；客户端不需要等整段生成完才拿到第一个字。队列在组 batch 时还会用 `entry.response_tx.is_closed()` 过滤掉已断开的请求，避免给已经离开的客户端继续算 token。教科书替代方案是普通 request-response：生成完再一次性返回 JSON，或用独立 WebSocket hub 管连接；这里用 per-request mpsc，是因为推理层天然按 token 产出，通道比中央连接表更直接。集成测试快照显示输出是 `chat.completion.chunk` 序列，正是这种流式契约的外观证据，而不是队列内部实现。代价是 `UnboundedSender` 不提供背压，慢客户端可能让缓冲增长；生产上要靠上层限流、超时和取消来兜底。这些文件里看不到 HTTP/SSE 的具体传输，只能确认路由把流式响应接到了这条通道。Files: `backends/v2/src/queue.rs`, `backends/v3/src/queue.rs`, `integration-tests/models/__snapshots__/test_completion_prompts/test_flash_llama_completion_stream_usage.json`, `integration-tests/models/__snapshots__/test_tools_llama/test_flash_llama_grammar_tools_choice_stream.json`.

**Side-effect cascades — 直接 metrics/tracing，没有事件总线。** 最后从有明确网络目的地的流切到进程内旁路：这个 lane 的触发是 `queue_task` 处理命令之后的副作用，但代码里没有 `order.placed` 那种事件总线。`append` 成功后 `metrics::gauge!("tgi_queue_size").increment(1.0)`，`next_batch` 后把队列长度 `set` 回去，丢弃 closed entry 时累加 `tgi_request_failure{err="dropped"}`，批大小记 histogram。tracing 用 `Span::current()`、`info_span!("queued")`、`info_span!("batch")` 和 `info_span!("infer")` 把请求从排队到推理串起来，v3 还用 `.instrument(span).await` 包住异步的 `next_batch`。教科书替代方案是进程内 pub/sub 事件发射器或消息总线，让指标、日志、审计、取消等 listener 各自订阅 `request.queued` / `request.batched`。这里没上事件总线，是因为当前需要的“级联”只有观测和 dropped 计数，直接调用更便宜，也避免在单写者队列里再维护一套事件顺序。用户看不到这些代码，但队列长度、失败原因和 batch 大小决定了运维能否发现过载和慢客户端。严格说这是空事件的轻量占位；如果未来要加计费、审计或取消级联，才值得把这里升级成真正的 in-process event bus。Files: `backends/v2/src/queue.rs`, `backends/v3/src/queue.rs`.

```mermaid
flowchart LR
  subgraph PROC["进程内异步层（Tokio / Rust）"]
    direction LR
    REQ["请求入口<br/>append / next_batch"]
    JOB["背景任务<br/>Queue + queue_task<br/>单写者批处理"]
    CRON["定时任务<br/>terminal_event_task<br/>帧预算 Tick"]
    HOOK["出站 webhook<br/>空：BlockAllocator 占位"]
    RT["实时连接<br/>response_tx<br/>流式 token"]
    SIDE["副作用级联<br/>metrics + tracing"]
  end

  CLIENT["客户端"]
  MODEL["模型运行时 / GPU shards"]
  METRICS["Metrics / Tracing 后端"]
  TERM["终端 UI / crossterm"]
  DB[("数据库<br/>本切片未出现")]

  CLIENT -->|HTTP 请求| REQ
  REQ -->|Append| JOB
  REQ -->|NextBatch + oneshot| JOB
  JOB -->|Batch| MODEL
  MODEL -->|InferStreamResponse| RT
  RT -->|chunk / stream| CLIENT
  JOB -->|allocate blocks| HOOK
  JOB -->|gauge / counter / histogram| SIDE
  SIDE -.->|span / metrics| METRICS
  TERM -->|Key / Resize| CRON
  CRON -.->|benchmark Event::Tick| REQ
  DB -.->|未使用| JOB
```

## 2. Read each background job as a state machine

下面只把**自己维护状态的后台作业**当状态机看；`integration-tests/models/...` 里的 fixture 只是测试启动/健康检查，snapshot 是断言数据，`.dockerignore` 与作业无关，都跳过。按风险从低到高：终端事件循环 → v2 请求队列 → v3 请求队列。

## 作业 1 — 让 benchmark 的终端界面持续响应输入和刷新帧

它服务的是跑 benchmark 的人：终端要能收到按键、窗口大小变化，还要按固定 FPS 产生 `Tick`，否则界面看起来会卡住。代码在 `benchmark/src/event.rs`，由 benchmark 启动时 **boot** 阶段 spawn 出来，之后靠内部循环自驱动，不是 cron。  
**状态：** `启动 → 轮询运行（发 Key/Resize/Tick）→ 收到 shutdown 后退出`；状态少，风险低。  
**失败/恢复：** `event::poll/read` 用了 `expect`，终端事件读失败会直接 panic 并杀死任务；发送事件失败被 `unwrap_or(())` 忽略，所以接收端关掉后任务仍会跑到 shutdown 为止。正常退出靠 `broadcast::Receiver<()>`，任务结束时 drop `_shutdown_guard_sender` 给外层一个完成信号。

```rust
tokio::select! {
    _ = event_loop(fps, event_sender) => {}
    _ = shutdown_receiver.recv() => {}
}

async fn event_loop(fps: u32, event_sender: mpsc::Sender<Event>) {
    let per_frame = Duration::from_secs(1) / fps;
    let mut last_frame = Instant::now();
    loop {
        if let Some(sleep) = per_frame.checked_sub(last_frame.elapsed()) {
            tokio::time::sleep(sleep).await;
        }
        if event::poll(Duration::from_secs(0)).expect("no events available") {
            match event::read().expect("unable to read event") {
                event::Event::Key(e) => event_sender.send(Event::Key(e)).await.unwrap_or(()),
                event::Event::Resize(_w, _h) => {
                    event_sender.send(Event::Resize).await.unwrap_or(())
                }
                _ => (),
            }
        }
        if last_frame.elapsed() >= per_frame {
            event_sender.send(Event::Tick).await.unwrap_or(());
            last_frame = Instant::now();
        }
    }
}
```

这段把“轮询输入 + 发 tick”和“广播关机”放进一个 `select!`：正常路径跑事件循环，退出路径等 shutdown。

## 作业 2 — 把推理请求按 token 预算合批，装不下就回退队首

比上一个只会发事件的循环更危险的是，这个队列任务新增了“请求不能丢”的恢复故事：装不下要回退队首，客户端断开要过滤，批太小要整批放回。对用户来说，它把多个推理请求合成一个 batch，提高 GPU 利用率、控制排队延迟；代码在 `backends/v2/src/queue.rs`。`Queue::new` 在 **boot** 时 spawn `queue_task`，请求处理侧通过 `append` 以 **inline** 消息投递，批处理循环通过 `next_batch` 主动拉取并用 `oneshot` 等结果。  
**状态：** 隐含的 `Idle → Append → NextBatch 规划 → OverBudget/TooSmall 回退 → Return batch`，中等复杂度。  
**失败/恢复：** 预算超限、`min_size` 不够、客户端已断开都不是异常，而是塞回队首、过滤或返回 `None`；真正会“炸”的是 `response_sender.send(...).unwrap()` / `queue_sender.send(...).unwrap()` 这类通道发送失败，worker panic 后队列通道关闭，后续生产者也会 panic，恢复基本靠进程重启。

```rust
let (queue_sender, queue_receiver) = mpsc::unbounded_channel();
tokio::spawn(queue_task(
    requires_padding, block_size, window_size, speculate, queue_receiver,
));
Self { queue_sender }

while let Some(cmd) = receiver.recv().await {
    match cmd {
        QueueCommand::Append(entry, span) => {
            span.in_scope(|| state.append(*entry));
            metrics::gauge!("tgi_queue_size").increment(1.0);
        }
        QueueCommand::NextBatch {
            min_size, max_size, prefill_token_budget, token_budget,
            response_sender, span,
        } => span.in_scope(|| {
            let next_batch = state.next_batch(
                min_size, max_size, prefill_token_budget, token_budget,
            );
            response_sender.send(next_batch).unwrap();
            metrics::gauge!("tgi_queue_size").set(state.entries.len() as f64);
        }),
    }
}

// 装不下：放回队首，等下一轮
if prefill_tokens > prefill_token_budget
    || (prefill_tokens + decode_tokens + self.speculate) > token_budget
{
    self.entries.push_front((id, entry));
    break;
}
```

这段展示 `Queue::new` spawn worker、worker 串行处理 `Append`/`NextBatch`，以及预算不够时把 entry 塞回队首的核心回退。

## 作业 3 — 在 v2 合批之上接入 Paged Attention 块分配和前缀缓存

再往前一步，v3 把失败维度从 token 预算扩展到显存块分配：批可能因为拿不到 block 而暂缓，恢复方式是放回队首等块释放。对用户来说，它在同样合批之外尽量复用前缀缓存、按块管理 KV cache，并用 chunking/HPU padding 适配不同后端；代码在 `backends/v3/src/queue.rs`。触发方式同样是 `Queue::new` 在 **boot** 时 spawn、`append` 以 **inline** 消息投递、`next_batch` 被批处理循环拉取。  
**状态：** `Idle → Append → NextBatch → Allocating（await 块分配器）→ PrefixHit/Requeue → Return batch`，是这里状态最多、风险最高的作业。  
**失败/恢复：** `block_allocator.allocate(...).await` 返回 `None` 不是崩溃，而是把 entry 放回队首并跳出本轮，等后续释放块再试；若整个前缀命中，还会把 `prefix_len` 减 1 保留至少一个 postfix token。和 v2 一样，`send(...).unwrap()` 仍是硬失败点；另外 `next_batch` 变成 async 后，worker 在等待分配器时会串行阻塞其他队列消息。

```rust
let (queue_sender, queue_receiver) = mpsc::unbounded_channel();
tokio::spawn(queue_task(
    requires_padding, block_size, prefix_caching, window_size,
    speculate, max_batch_total_tokens, support_chunking, queue_receiver,
));
Self { queue_sender }

QueueCommand::NextBatch { min_size, max_size, prefill_token_budget,
    token_budget, response_sender, span } => {
    let next_batch = state
        .next_batch(min_size, max_size, prefill_token_budget, token_budget)
        .instrument(span)
        .await;
    response_sender.send(next_batch).unwrap();
    metrics::gauge!("tgi_queue_size").set(state.entries.len() as f64);
}

// 拿不到显存块：不是丢请求，而是放回队首
match block_allocator.allocate(tokens, input_ids).await {
    None => {
        tracing::debug!("Over budget: not enough free blocks");
        self.entries.push_front((id, entry));
        break 'entry_loop;
    }
    Some(mut block_allocation) => {
        if block_allocation.prefix_len == entry.request.input_length {
            block_allocation.prefix_len -= 1;
        }
        block_allocation
    }
}
```

这段展示 v3 的 worker 要 `await state.next_batch(...)`，而块分配失败时把 entry 放回队首并跳出本轮批处理。

## 3. Trace one user action across the async lanes it fires

我选“在聊天 UI 点击发送，发起一次流式生成请求”作为代表动作。它最中心：一次请求会同时打到 API 入口、queue、batching、inference stream、usage/metrics 几条 lane。爬取文件没有包含 HTTP handler，所以下面把测试 launcher/client 当作进入后端的边界；真实产品里它前面只多一层 Web 点击。

- **t = +0 ms — 用户/客户端 lane** (`integration-tests/models/test_chat_stream_options.py` L5–15).  
  真实产品里这一步是点击发送后建立流式 HTTP 请求；爬取文件里由测试 launcher 启动模型、`chat_client` 拿到 client 来触发同样入口。请求进入后端后，后续会走流式分支而不是等完整结果。

- **t = +1 ms — 队列入口 lane** (`backends/v3/src/queue.rs` L74–82, L225–234).  
  请求被包装成 `Entry` 后，`Queue::append` 不直接改队列，而是把 `QueueCommand::Append` 发到 `mpsc`（多生产者单消费者队列）。后台 `queue_task` 收到命令后调用 `State::append`，把 entry 推进 `VecDeque`，用户请求开始排队。

- **t = +2 ms — 批处理请求 lane** (`backends/v3/src/queue.rs` L84–114, L117–162).  
  batching 循环调用 `Queue::next_batch`，通过 `oneshot`（一次性回复通道）等待后台 task 返回结果；`queue_task` 收到 `NextBatch` 后串行执行 `state.next_batch(...).instrument(span).await`。这是把“一个用户请求”和“其他用户请求”拼成同一批的地方。

- **t = +5 ms — 组批/预算 lane** (`backends/v3/src/queue.rs` L237–285, L287–369).  
  `State::next_batch` 从 `VecDeque` 弹出 entry，先检查 `response_tx.is_closed()` 丢掉客户端已断开的请求，再用 `prefill_token_budget`、`token_budget` 和 `block_allocator.allocate` 决定哪些请求能进这个 batch。预算不够就 `push_front` 放回队列，避免前面的请求被挤掉。

- **t = +10 ms — 推理流 lane** (`backends/v3/src/queue.rs` L22–37, L141–158).  
  每个 `Entry` 都带一个 `response_tx: mpsc::UnboundedSender<Result<InferStreamResponse, InferError>>`，推理侧每产生一个 chunk 就 `send` 回流。客户端因此可以先看到 “Deep”，再看到 “ Learning”，而不是等整段生成完。

- **t = +1 s — 客户端流式渲染 lane** (`integration-tests/models/__snapshots__/test_tools_llama/test_flash_llama_grammar_tools_choice_stream.json` L1–120).  
  快照里 `delta.tool_calls[].function.arguments` 是一片片到达的，客户端要自己拼接 JSON。这就是“点击后响应已经流回，但完整工具调用还没成型”的中间态。

- **t = +2 s — 完成/usage lane** (`integration-tests/models/__snapshots__/test_flash_llama_completion_stream_usage.json` L1–120).  
  最后一个 `choices: []` 且 `usage` 非空的 chunk 表示生成收尾，`completion_tokens`、`prompt_tokens` 等用量在这里落定。若后续有计费、审计或指标聚合，它们消费这个收尾信号，而不是阻塞前面的 token 流。

- **t = +N min — 指标/清理 lane** (`backends/v3/src/queue.rs` L139–158, L281–284).  
  `queue_task` 在 append 时给 `tgi_queue_size` 加一，在 next_batch 后重设队列长度；被丢弃请求会计入 `tgi_request_failure{err="dropped"}`。用户早已拿到回复，系统仍在更新队列水位和失败计数。

**What this trace reveals**：这条路径的关键不是某个函数，而是三根通道：`mpsc` 把队列状态收进单个后台 task 串行化，`oneshot` 让 batching 调用方等一次结果，`response_tx` 把推理流单独接回客户端。这样 API 响应、流式 chunk、队列水位和失败计数彼此解耦；用户看到连续 token，后台看到可观测的队列和 batch。代价是所有 append/next_batch 都走同一队列 task，队列 task 的调度延迟会成为隐藏瓶颈。

- 第一个变体：用户点“停止生成”或直接关掉页面，产品上就是“我不想再等这个回复了”。系统不会立刻从 `VecDeque` 里找到它删除，而是在组批时用 `entry.response_tx.is_closed()` 发现接收端已断，跳过这个 entry 并给 `tgi_request_failure{err="dropped"}` 加一（`backends/v3/src/queue.rs` L281–284）。这避免为已经离开的用户继续分配推理预算。

- 换一个触发：用户不是要普通文本，而是要求模型必须调用 `get_current_weather` 工具。产品上这决定助手返回的是一段可执行工具调用，而不是闲聊文本；流式快照里 `delta.tool_calls[].function.arguments` 一片片到达，客户端要等 `}` 才拿到完整 JSON（`integration-tests/models/__snapshots__/test_tools_llama/test_flash_llama_grammar_tools_choice_stream.json` L1–120）。非流式版本则一次给出完整 `tool_calls`（同目录 `..._nostream.json` L1–40）。

- 换一个触发：用户一次提交多条 prompt，并要求全部流式返回。产品上用户会看到多个 `index` 的回复交错出现，而不是等第一条结束再开始第二条；快照里同一个流里穿插 `index: 0..3` 的 chunk（`integration-tests/models/__snapshots__/test_completion_prompts/test_flash_llama_completion_many_prompts_stream.json` L1–120）。对应后端把多个 `Entry` 放进同一轮 `State::next_batch`，共享 token 预算。

- 换一个触发：用户不在聊天框点击，而是在 benchmark 的终端界面按键或拖动窗口大小。产品上这是本地 TUI 的即时交互，不是服务端生成请求；`terminal_event_task` 用 `tokio::select!` 在事件循环和 shutdown 之间二选一，`event_loop` 把按键/`Resize` 通过 `mpsc::Sender<Event>` 发出，并按 fps 节流补 `Tick`（`benchmark/src/event.rs` L17–30, L33–65）。
