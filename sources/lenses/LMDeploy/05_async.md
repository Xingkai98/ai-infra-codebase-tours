# 异步队列、后台任务与事件 — LMDeploy

> Lens：`ch11-queues-jobs-events` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：20 个（lmdeploy/pytorch/engine/executor/base_worker.py, lmdeploy/pytorch/engine/mp_engine/base_worker.py, lmdeploy/pytorch/engine/mp_engine/zmq_engine.py, lmdeploy/pytorch/engine/mp_engine/zmq_rpc.py, lmdeploy/pytorch/kv_connector/mooncake/store/scheduler.py, lmdeploy/pytorch/kv_connector/mooncake/store/worker.py, lmdeploy/pytorch/kv_connector/mooncake/store/worker_threads.py, lmdeploy/pytorch/paging/prefill_scheduler.py…）

## 1. Ask the LLM to map the async architecture

## 1. 架构选择

**按进程和背压边界分层。** 这个代码库没有统一的 Redis/Celery 任务队列；它把异步工作拆在几种边界上：API 进程用 `asyncio` 和 SSE 流式响应，PyTorch engine 可以放进独立 spawn 子进程并通过 ZMQ RPC 通信，KV cache 搬运再下沉到 Mooncake 的 daemon 线程和 `queue.Queue`，C++ 侧则用带 `std::condition_variable` 的请求队列。最不寻常的是“没有一张全局任务表”，每一层靠自己的队列、future、lease 或进程 sentinel 做背压和停机，所以读代码时要先认清当前工作在哪个进程、哪个事件循环里。

## 2. 五条异步泳道

**后台任务 — Mooncake KV 收发线程。** 用户拿到 token 不必等 KV cache（键值缓存，模型推理时保存的注意力缓存）写入远端；调度器决定保存或加载时，把请求交给后台线程。触发点是把 `MooncakeStoreSaveRequest` 或 load 请求交给 `KVCacheStoreSendingThread` / `KVCacheStoreRecvingThread`，工作方向是“模型进程 -> 线程队列 -> 远端 Store”。具体约定是 `add_request()` 入队、`completion_callback` 回写 `_mark_save_finished()` / `_mark_load_finished()`，调度器再用 `_inflight_saves`、`_inflight_loads` 和 lease 判断哪些 block 还不能复用。教科书做法是直接在 forward 里同步 `store.put/get`，但网络或对象存储一慢就会拖住整个模型循环。所以团队把慢 I/O 移到 daemon 线程（随主进程退出的后台线程），用后台完成通知换吞吐，代价是状态从“函数返回值”变成“稍后回写的完成标记”。文件：`lmdeploy/pytorch/kv_connector/mooncake/store/worker_threads.py`、`lmdeploy/pytorch/kv_connector/mooncake/store/worker.py`、`lmdeploy/pytorch/kv_connector/mooncake/store/scheduler.py`。

与上一条由调度器一次性派发的 KV 搬运不同，这一条由每个模型 step 的 tick 驱动，属于“定时代替项”，因为代码里没有 cron。**定时代替项（无 cron）— 每 step 的 paging/prefill 调度。** 用户不会直接看到 cron，但请求排队、长上下文分片和远端 KV load 是否进入 batch 都由它决定。每轮 forward 前，`Scheduler.tick()` 推进一次调度时钟，`_PrefillScheduler` 重新排序 waiting 请求、决定长上下文是否分 chunk、以及是否允许远端 KV load 进入。触发不是墙钟时间，而是模型下一次要组 batch 的时刻；工具是 `_PrefillTurnPolicy`、`KVLoadCoordinator` 和 `Scheduler.tick()` 这套进程内调度器。教科书替代是 cron 或独立定时器周期扫描队列，但那和 LLM 的 token budget、显存块、长 prefill 分片对不上，容易产生空转或延迟抖动。团队选择按 step 需求驱动，让调度和实际 forward 同一个节奏，代价是调度逻辑必须自己维护等待、加载、保存的中间状态。文件：`lmdeploy/pytorch/paging/scheduler.py`、`lmdeploy/pytorch/paging/prefill_scheduler.py`。

和进程内的 step 调度不同，这一条把调用方向翻到进程外，是“外发 webhook 替代项”，因为代码里没有 webhook。**外发 webhook 替代项 — ZMQ 跨进程 RPC。** API 侧不直接碰 GPU，而是通过 `ZMQMPEngine` 把调用发给独立的 `mp_engine_proc` 子进程，这样 GPU 侧的长任务或崩溃不会直接把 API 进程拖死。触发点是 `_collective_rpc_async()` 或 `_collective_rpc_streaming_async()`，底层用 `AsyncRPCClient` 连到子进程里的 `AsyncRPCServer`，消息走 `zmq.ROUTER`，流式结果走 `StreamMailbox` 合并。教科书替代是 REST/HTTP webhook 或直接在 API 进程内调用 engine，但 HTTP 对高频小消息和流式 token 太重，直接调用又会让 GPU 崩溃或长任务拖死 API 进程。团队选 ZMQ（ZeroMQ，一个异步消息/套接字库）是因为它能做多路复用、流式回包和进程存活检测，`RPCServerDeadError` 会在子进程死掉时快速失败。文件：`lmdeploy/pytorch/engine/mp_engine/zmq_engine.py`、`lmdeploy/pytorch/engine/mp_engine/zmq_rpc.py`、`lmdeploy/pytorch/engine/mp_engine/base_worker.py`。

与后台 RPC 的请求/响应不同，这一条从服务器向客户端持续推送，属于真正的实时连接。**实时连接 — SSE 流式响应。** 用户看到的是 token 一个个冒出来，而不是等整段生成完；API 进程返回 `StreamingResponse`，用 async generator 逐个 token 拼成 SSE（Server-Sent Events，服务器单向事件流）。触发点是 `stream_messages_response()` 或 `stream_response()` 开始迭代解析后的 engine 输出，`_format_sse()` / `_sse()` 负责把每个 delta 包成 `event:` + `data:` 帧。教科书替代是 WebSocket 或轮询；WebSocket 对单向 token 流更重，轮询又浪费请求，所以团队用 HTTP SSE，并让 `ManagedStreamingResponse` 的 `cleanup_callbacks` 在客户端断开时只执行一次清理。`ProxyStreamingResponse` 还专门处理“第一个 chunk 就报错”的情况，避免已经发出 200 后无法改状态码。文件：`lmdeploy/serve/anthropic/streaming.py`、`lmdeploy/serve/openai/responses/streaming.py`、`lmdeploy/serve/utils/streaming_response.py`、`lmdeploy/serve/proxy/streaming_response.py`。

和前面所有显式派发不同，这一条不是把工作交给队列，而是在请求路径上顺手记录事件，属于“副作用级联”的轻量替代。**副作用级联 — 请求内事件与追踪，不是全局事件总线。** 用户不一定感知，但排障时能看到请求在 KV lookup、流式帧等节点发生了什么；调度器在 KV lookup 开始时会 `request.record_event(EventType.KV_LOOKUP_STARTED)`，把 `EngineEvent` 挂到该请求的 `engine_events` 上。流式层用 `trace_frame()` 包住每个 SSE 帧，`AsyncEngine` 里还接了 `metrics_processor` 和 `RequestStats` / `IterationStats` 这类统计。触发点是请求生命周期本身：谁处理这个请求，谁就顺手把事件写进请求本地的列表或 trace，而不是 publish 到一个全局 bus。教科书替代是进程内 pub/sub（发布/订阅）事件总线，让多个监听者各自订阅；这里没有采用，因为推理链路更怕额外 dispatcher 和跨请求耦合，请求本地事件更容易保持顺序和隔离。代价是它更像 observability hook，而不是可扩展的业务事件系统；要加新的副作用，通常得改请求路径或 trace writer。文件：`lmdeploy/pytorch/kv_connector/mooncake/store/scheduler.py`、`lmdeploy/serve/anthropic/streaming.py`、`lmdeploy/serve/openai/responses/streaming.py`、`lmdeploy/serve/core/async_engine.py`。

## 3. 架构图

```mermaid
flowchart LR
  subgraph APP["LMDeploy 应用内异步层（API 进程 + MP Engine 子进程）"]
    REQ["请求入口<br/>HTTP / AsyncEngine"]
    BG["后台任务<br/>Mooncake KV 收发线程<br/>queue.Queue + daemon threads"]
    SCH["定时代替项<br/>Paging/Scheduler tick<br/>每 step 调度"]
    RPC["外发 webhook 替代项<br/>ZMQ 跨进程 RPC<br/>AsyncRPCClient ↔ AsyncRPCServer"]
    RT["实时连接<br/>SSE 流式响应<br/>async generator"]
    EVT["副作用级联<br/>Request trace / EngineEvent"]
  end

  STORE[("Mooncake Store<br/>分布式 KV")]
  GPU["GPU / CUDA streams"]
  CLIENT["客户端 / 浏览器"]

  CLIENT -->|"HTTP 流式请求"| REQ
  REQ --> RT
  REQ --> RPC
  REQ -.->|"记录事件"| EVT
  RT -->|"逐 token SSE"| CLIENT
  RT -.->|"trace_frame"| EVT
  RPC <-->|"ZMQ ROUTER / async_stream_call"| SCH
  RPC <-->|"ZMQ ROUTER / streaming"| BG
  SCH -.->|"KV load/save 请求"| BG
  BG <-->|"batch_is_exist / put / get"| STORE
  SCH -->|"forward dispatch"| GPU
  SCH -.->|"EngineEvent"| EVT
```

## 2. Read each background job as a state machine

我按“状态数 + 失败路径”从低到高挑了 5 个真正有状态机的后台任务；`Queue<T>`、CUDA `Stream/Event`、`EngineInstancePool`、`AsyncEngine` 构造这些只是库默认或一次性 helper，不单独展开。

**Job 1 — 流式 HTTP 响应结束后只清理一次。**  
它保护的是服务端资源：客户端提前断开、fan-out 丢掉子响应、或 body 还没开始迭代时，也要把 engine session/生成器关掉，避免泄漏。代码在 `lmdeploy/serve/utils/streaming_response.py`，由 HTTP/ASGI 响应生命周期触发。  
States: `active`（响应已返回，body 可能还没跑）→ `closing`（`_close_task` 第一次被创建）→ `closed`（body iterator 的 `aclose` 和 cleanup callbacks 都跑完）。  
Failure mode: 每个 close/callback 单独 try/except；`CancelledError`/`GeneratorExit` 在清理内部被吞掉，其他异常只记日志，不阻断后续 callback；`asyncio.shield` 保证调用方被取消时清理任务不被二次打断。

```python
class ManagedStreamingResponse(StreamingResponse):
    def __init__(self, content, *, cleanup_callbacks=(), **kwargs):
        self._cleanup_callbacks = tuple(cleanup_callbacks)
        self._close_task = None
        super().__init__(content, **kwargs)

    async def _close(self):
        close_iterator = getattr(self.body_iterator, 'aclose', None)
        if close_iterator is not None:
            try:
                await close_iterator()
            except (asyncio.CancelledError, GeneratorExit):
                pass
            except Exception:
                logger.exception('Close response body iterator failed.')

        for callback in self._cleanup_callbacks:
            try:
                await callback()
            except (asyncio.CancelledError, GeneratorExit):
                pass
            except Exception:
                logger.exception('Streaming response cleanup callback failed.')

    async def close(self):
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        await asyncio.shield(self._close_task)

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.close()
```

这段代码把“关闭”做成一个幂等任务：`_close_task` 只建一次，`__call__` 的 `finally` 保证 ASGI 生命周期结束后一定走到 `close()`。

**Job 2 — Anthropic 兼容的 SSE 流式输出。**  
清理任务只关心“关没关”；下一个任务要把一条生成流拆成多个可切换的内容块，于是出现“当前块打开/关闭”的细状态。用户看到的是逐字/逐工具参数的流式回复；服务端把内部 token 流转成 `message_start`、`content_block_start`、`content_block_delta`、`content_block_stop`、`message_stop` 这些 SSE（Server-Sent Events，服务器推送事件）事件。代码在 `lmdeploy/serve/anthropic/streaming.py`，由 HTTP 流式请求触发。  
States: `message_start` → `current_block`（`thinking` / `text` / `tool_use`）→ `content_block_stop` → 下一个 block → final `message_delta`/`message_stop`；`RequestError` 进入 `error` 分支。  
Failure mode: `_results_or_error` 把 `RequestError` 变成可处理值；循环先 `_close_current_block` 发 `content_block_stop`（thinking 还补 `signature`），再发 `ErrorEvent` 并 return，客户端不会收到半开块。

```python
@dataclass
class _StreamBlockState:
    next_block_index: int = 0
    current_block: dict[str, Any] | None = None
    tool_blocks: dict[int, dict[str, Any]] = field(default_factory=dict)

def _close_current_block(state: _StreamBlockState) -> list[str]:
    block = state.current_block
    if block is None:
        return []
    events = []
    if block['kind'] == 'thinking':
        events.append(_format_sse(ContentBlockDeltaEvent(
            index=block['block_index'],
            delta=SignatureDelta(signature=LOCAL_THINKING_SIGNATURE))))
    events.append(_format_sse(ContentBlockStopEvent(index=block['block_index'])))
    state.current_block = None
    return events

def _start_text_or_thinking(state, kind):
    if state.current_block is not None and state.current_block['kind'] == kind:
        return []
    events = _close_current_block(state)
    block_index = state.next_block_index
    state.next_block_index += 1
    state.current_block = dict(kind=kind, block_index=block_index)
    content_block = StreamTextBlock(text='') if kind == 'text' else StreamThinkingBlock(thinking='')
    events.append(_format_sse(ContentBlockStartEvent(index=block_index, content_block=content_block)))
    return events

# RequestError 分支
for event in _close_current_block(block_state):
    yield event
yield _format_sse(ErrorEvent(error=anthropic_error_from_request(chunk)))
return
```

`current_block` 是唯一活动块；切换类型先 close 再 start，错误分支也先 close 当前块再发 `ErrorEvent`。

**Job 3 — Mooncake Store 的 KV cache 保存线程。**  
SSE 状态机仍在请求协程里；下一个任务把真正慢的 Store 写入丢到后台线程，于是出现队列、线程关闭和完成回调这些并发状态。它把 scheduler 判定可保存的 KV cache（推理时缓存的注意力键值，避免重复计算）异步写到 Mooncake Store，后续请求命中远程 prefix cache 就能少算一段 prompt，降低首 token 延迟；模型 forward 不被 Store I/O 卡住。代码在 `lmdeploy/pytorch/kv_connector/mooncake/store/worker_threads.py` 和 `worker.py`，由 worker 的 offload 线程触发。  
States: `accepting`（`_closed=False`，`sender.start()`）→ `queued`（`_SaveTask` 进 `request_queue`）→ `saving`（`batch_is_exist` 找 missing，再 `put`）→ `completed/failed`（`completion_callback(save_id, success)` 写 `_completed_saves`）→ `closed`（`_closed=True`，stop sentinel）。  
Failure mode: 关闭后 `add_request` 直接 `RuntimeError`；`batch_is_exist` 返回长度/类型不对会抛错并记日志；发送线程通过 completion callback 把失败记为 `False`，scheduler 侧可回退 save frontier，后续再补。

```python
# worker.py：启动发送线程
sender = KVCacheStoreSendingThread(
    store=store,
    registrations=registrations,
    row_block_sizes=row_block_sizes,
    num_gpu_blocks=self._cache_config.num_gpu_blocks,
    key_metadata=self.key_metadata,
    global_rank=self.global_rank,
    tp_rank=self.tp_rank,
    tp_size=self.tp_size,
    completion_callback=self._mark_save_finished,
    replicate_config=self._replicate_config,
    state_registrations=self._registered_state_regions,
)
sender.start()

# worker_threads.py：入队 + 完成登记
def add_request(self, request, ready_event):
    with self._state_lock:
        if self._closed:
            raise RuntimeError('Mooncake KV-cache sender is closed')
        self.request_queue.put(_SaveTask(
            request=request, ready_event=ready_event, enqueue_time=time.perf_counter()))

def _mark_save_finished(self, save_id: int, success: bool) -> None:
    with self._completion_lock:
        self._inflight_save_ids.discard(save_id)
        self._completed_saves[save_id] = success
```

生产者只往 `request_queue` 塞 `_SaveTask`，`_closed` 挡住关闭后的新任务，`completion_callback` 把成功/失败写回 `_completed_saves`。

**Job 4 — ZMQ MP Engine 子进程。**  
保存线程只写不读；下一个任务要跑一整颗引擎进程，失败不再是一个回调，而是进程死亡和所有 pending RPC 一起失败。它把 PyTorch engine 放进独立子进程，通过 ZMQ RPC（远程过程调用）提供推理和流式接口，让 API 进程不被 GPU 计算拖住；子进程死了父进程要快速失败，而不是挂住。代码在 `zmq_engine.py` 和 `zmq_rpc.py`，由 boot（构造函数 spawn）和 RPC 调用触发。  
States: `starting`（spawn，等 `rpc_server_port`）→ `ready`（`AsyncRPCClient` 建好）→ `serving`（子进程注册 `EngineWorkerBase` 方法，`server.run()`）→ `shutting_down`（SIGINT/SIGTERM 取消当前 task）→ `dead/closed`（`close` terminate/join/kill）。  
Failure mode: 子进程没发布端口就退出 → `RuntimeError`；sentinel/`is_alive` 检测死亡 → `_RPCServerLiveness.mark_dead` 把 `pending` futures 全部设 `RPCServerDeadError`；`close` 先 `terminate`，超时再 `kill`；`get_health_status` 直接返回 `alive=False`。

```python
with mp.Manager() as manager:
    self.shared_dict = manager.dict()
    condition = manager.Condition()
    self.proc = self.mp_ctx.Process(
        target=self._mp_proc, args=(self.shared_dict, condition),
        kwargs=target_kwargs, name='mp_engine_proc')
    self.proc.start()
    with condition:
        while 'rpc_server_port' not in self.shared_dict:
            if not self.proc.is_alive():
                raise RuntimeError('PyTorch ZMQ engine process exited before publishing RPC server port.')
            condition.wait(timeout=1)
    self.port = self.shared_dict['rpc_server_port']

# 子进程里
server = AsyncRPCServer()
with condition:
    shared_dict['rpc_server_port'] = server.port
    condition.notify()
engine = Engine.from_pretrained(...)
worker = EngineWorkerBase(engine)
for name, value in inspect.getmembers(EngineWorkerBase):
    if not name.startswith('_') and inspect.isfunction(value):
        server.register_method(name, getattr(worker, name))
try:
    await server.run()
finally:
    server.stop()
    engine.close()
    await engine.wait_tasks()
```

父进程用 `Condition` 等子进程发布 `rpc_server_port`；子进程注册 `EngineWorkerBase` 方法后跑 `server.run()`，`finally` 负责停 server、关 engine、等任务。

**Job 5 — Mooncake 远程 KV lookup/load 准入。**  
子进程管理只关心进程活着；最后一个任务跨越调度器和 worker 两侧，要同时追踪 lookup、paging（分页式 KV block 分配）和 load 完成，失败后还要避免重试。它让请求在 prefill 前先问 Mooncake Store 有没有可复用的远程 KV 前缀；命中后等 paging 分配目标 block，再发 load，用户看到的是更低的重复 prefill 成本。代码在 `lmdeploy/pytorch/kv_connector/mooncake/store/scheduler.py`（worker 侧在 `worker.py` / `worker_threads.py`），由调度器的 inline admission 触发，查询和加载是异步/offload。  
States: `no lookup` → `submitted`（`client.submit` / `client.lookup`）→ `positive plan`（`_lookup_plans`，等 paging 分配）或 `zero` → `pending load`（`_pending_loads`）→ `inflight load`（`_inflight_loads`）→ `completed`；失败进入 `_failed_load_requests`（该 request 的终态，不再重试 Store）。  
Failure mode: lookup 抛异常会取消 trace 并向上抛/回退本地；load 失败被记入 `_failed_load_requests`，之后 `_lookup_range` 直接返回 `(0, 0)`，同一 sequence 不再打 Store；`bind_compact_state_manager` 必须且只能在 admission 前绑定一次，`shutdown` 时 fail closed。

```python
def prefetch_lookups(self, requests: Sequence[SchedulerSequence]) -> None:
    client = self.client
    if client is None:
        return
    for request in requests:
        if len(client.queries) >= self._cache_config.max_batches:
            break
        req_id = int(request.seq_id)
        if (req_id in client.queries or req_id in self._lookup_plans
                or req_id in self._pending_loads or req_id in self._inflight_loads):
            continue
        token_len, recompute_blocks = self._lookup_range(request, request.num_history_ids)
        if token_len == 0:
            continue
        hashes = self._get_request_block_hashes(request, req_id, token_len, self._cache_config.block_size)
        try:
            client.submit(req_id, token_len, hashes, recompute_blocks=recompute_blocks)
        except Exception:
            self._cancel_trace_lookup(req_id)
            raise

# get_num_new_matched_tokens 里复用正结果
plan = self._lookup_plans.get(req_id)
if plan is not None:
    if plan.remote_token_len > num_computed_tokens:
        return plan.remote_token_len - num_computed_tokens, True
    self._lookup_plans.pop(req_id)

# _lookup_range 里的熔断
if int(request.seq_id) in self._failed_load_requests:
    return 0, 0
```

`prefetch_lookups` 只提交查询，`_lookup_plans` 保存正结果等 paging 分配；`_failed_load_requests` 是熔断标记，命中后 `_lookup_range` 直接返回 0，不再打 Store。

## 3. Trace one user action across the async lanes it fires

我选最中心的动作：**用户在聊天 UI 点 Send，发送一条消息并接收流式回复**；以 PyTorch backend + Mooncake Store 为例。turbomind 的 C++ `RequestQueue` 是平行实现，不在这次 trace 里。

- **t = +0 ms — 接入/流式响应 lane** (`lmdeploy/serve/utils/streaming_response.py` L26–L80).  
  用户点 Send 后，API 先把 session、result generator 等资源挂到 `ManagedStreamingResponse` 上，再交给服务器发送 SSE（Server-Sent Events，服务器推送事件）。`close()` 保证正常结束和客户端断连都只清理一次，响应对象先于第一个 token 存在。

- **t = +5 ms — 预处理/会话 lane** (`lmdeploy/serve/core/async_engine.py` L90–L100, L150–L214).  
  `AsyncEngine` 把请求包装成单次使用的 `PreprocessedRequest`，tokenizer 和 chat template 生成 `inputs` 与 `GenerationConfig`。`SessionManager` 从请求句柄池取一个 handle，后续取消、结束都靠它找回同一条会话。

- **t = +20 ms — 引擎实例池 lane** (`lmdeploy/pytorch/engine/mp_engine/base_worker.py` L109–L153, L221–L224).  
  `EngineWorkerBase.instance_async_stream_infer` 从 `EngineInstancePool` 借一个 engine instance，pool 用有界 `asyncio.Queue(maxsize=max_batch_size * 2)` 限制并发。取不到 instance 时请求就在这里 await，不会无限创建执行体。

- **t = +25 ms — ZMQ 跨进程 lane** (`lmdeploy/pytorch/engine/mp_engine/zmq_engine.py` L208–L219).  
  `ZMQMPEngine._collective_rpc_streaming_async` 通过 `AsyncRPCClient.async_stream_call` 发起 streaming RPC（远程过程调用），把 `sess_event` 和启动通知一起送到引擎子进程。HTTP 进程只持有 RPC 句柄，模型和 KV cache（模型生成时缓存的 Key/Value 张量）都在另一个进程里。

- **t = +30 ms — RPC 服务端/邮箱 lane** (`lmdeploy/pytorch/engine/mp_engine/zmq_rpc.py` L230–L300).  
  子进程的 `AsyncRPCServer._method_async_streaming_task` 为这次流创建 `StreamMailbox`，异步迭代模型 generator 并把结果 `publish` 进去；`get_stream_output` 再 `drain` 出快照。单槽邮箱会合并/替换尚未取走的输出，`EngineOutputGather` 则累积 token_ids 和 logprobs，慢消费者不会把内存撑爆。

- **t = +40 ms — 调度/分页 lane** (`lmdeploy/pytorch/paging/scheduler.py` L45–L62, L73–L160).  
  `SchedulerOutput` 为本步选出 running 序列、swap/copy map，并携带 `connector_block_ids` 与 `connector_logical_block_ids`。`Scheduler` 里已经建好 `kv_load_coordinator`、`_PrefillScheduler` 和 `kv_save_coordinator`，所以一次请求会同时影响“现在算哪些 token”和“之后哪些 block 可以异步保存”。

- **t = +50 ms — 远端 KV 查询 lane（启用 Mooncake Store 时）** (`lmdeploy/pytorch/kv_connector/mooncake/store/scheduler.py` L145–L175, L212–L260).  
  `MooncakeStoreScheduler.prefetch_lookups` 在等待窗口里提交有界 lookup，`get_num_new_matched_tokens` 再按本地已匹配前缀决定远端还能复用多少 token。命中时请求先进入 load coordinator，等 worker 把 KV 写进目标 block 后才继续 prefill。

- **t = +100 ms — 模型前向/输出 lane** (`lmdeploy/pytorch/engine/executor/base_worker.py` L202–L210).  
  worker 的 `forward_async` 把输入塞给 model agent，`get_output_async` 取回本步 `EngineOutput`，再经 `pack_output` 回到 RPC 邮箱。用户看到的文字就是在这里一步步产生，但 HTTP/SSE 响应可能已经先发了一半。

- **t = +150 ms — SSE 回传 lane** (`lmdeploy/serve/anthropic/streaming.py` L172–L330; `lmdeploy/serve/openai/responses/streaming.py` L40–L220; `lmdeploy/serve/proxy/streaming_response.py` L16–L64).  
  `stream_messages_response` 或 `stream_response` 把引擎 chunk 转成 Anthropic/OpenAI 格式的 SSE 事件，`ProxyStreamingResponse.stream_response` 先发第一个 chunk，再持续 `send` 后续 body。用户端看到逐字输出，服务端仍在同时推进模型、调度和可能的 KV load。

- **t = +2 s — 完成/清理 lane** (`lmdeploy/serve/utils/streaming_response.py` L37–L70).  
  最后一个 chunk 后，`ManagedStreamingResponse.close()` 对 body iterator 调 `aclose()`，并逐个执行 cleanup callbacks。无论正常完成还是客户端提前断开，都走同一条 exactly-once 清理路径；用户已经拿到回复，但后台 save 可能还没结束。

- **t = +5 s — KV 保存入队 lane** (`lmdeploy/pytorch/kv_connector/mooncake/store/worker.py` L167–L172, L197–L230).  
  `MooncakeStoreWorker._start_sender` 起一个 `KVCacheStoreSendingThread`，保存请求通过 `add_request` 放进线程安全队列，完成回调指向 `_mark_save_finished`。这一步只做入队和记账，不把 GPU 计算流卡住。

- **t = +10 s 到数分钟 — KV Store 写入 lane** (`lmdeploy/pytorch/kv_connector/mooncake/store/worker_threads.py` L232–L330).  
  后台线程 `_find_missing` 先 `batch_is_exist` 查重，`_put_missing` 再把 `connector_block_ids` 指向的 GPU block 片段写到 Mooncake Store。写完 `_mark_save_finished` 标记成功/失败，`connector_logical_block_ids` 的 lease（租约/占位）这时才释放，保证 block 不会在 I/O 完成前被复用。

**这条 trace 揭示了什么：** 这条 trace 的关键不是“请求进了模型”，而是响应路径和持久化路径被刻意拆开了：HTTP/SSE 只负责把增量 token 尽快送回浏览器，模型执行在另一个进程里通过 ZMQ 流式 RPC 推进，KV 落盘再往后排到 Mooncake 发送线程。`StreamMailbox` 的单槽合并和 `EngineOutputGather` 的累积让生产者和消费者速度不一致时不会无限堆积，而 `connector_logical_block_ids` 的 lease 把“用户已经看完”和“后台还能安全写盘”分开。失败路径也按同一套异步拓扑传播：后端进程一死，pending futures 和本地 stream waiters 会一起被唤醒，而不是让请求悬着。

**变体 A：用户中途点“停止生成”或直接关页面。**  
用户不再等回复，触发的是取消/断连 lane，而不是正常完成。`ManagedStreamingResponse.close()` 先关闭 body iterator 并执行 cleanup，`EngineWorkerBase.instance_async_cancel` 再从 instance pool 里取消 session；RPC 端收到 `CancelledError` 后 `stream_out.finish()`，`drop_stream_output` 丢弃被遗弃的流，避免后台继续占着执行体。

**变体 B：第二个用户发送相同长前缀，命中 Mooncake Store。**  
换一个触发：不是取消，而是“另一个请求来复用缓存”——这覆盖远端 KV 加载 lane。用户感觉是首 token 更快；调度侧 `prefetch_lookups` 先提交 lookup，`get_num_new_matched_tokens` 得到远端可复用长度，`KVLoadCoordinator` 把请求放进远程加载队列而不是普通 waiting。worker 侧 `KVCacheStoreRecvingThread` 把 KV 写进目标 block，完成后请求才回到 prefill/decode。

**变体 C：引擎子进程被 OOM kill，请求还在飞。**  
再换一个触发：不是正常流量，而是“模型进程突然没了”——这覆盖后端死亡/失败传播 lane。用户看到的是错误而不是一直转圈；`_RPCServerLiveness` 通过 sentinel 或 `is_alive` 发现后端死亡，`mark_dead` 失败所有 pending futures，并调用 `server_dead_callback` 唤醒本地 stream-init waiters。`ZMQMPEngine.get_health_status` 也会返回 `alive=False`，让上层把这次请求标成失败。

**变体 D：运维滚动重启，服务端发 SIGTERM。**  
最后一个触发：不是用户请求，而是“部署系统要关掉实例”——这覆盖服务端关闭/排干 lane。`ZMQMPEngine.close()` 停 RPC client、`terminate` 子进程，并按 `_process_shutdown_timeout` 等待；KV connector 实例给 60 秒释放外部 buffer。子进程里 `_mp_proc_async` 的 signal handler 取消 server task，`finally` 中 `server.stop()`、`engine.close()`、`await engine.wait_tasks()` 完成收尾，用户侧可能看到连接被优雅关闭。
