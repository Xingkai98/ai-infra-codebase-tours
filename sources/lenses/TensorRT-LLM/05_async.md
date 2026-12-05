# 异步队列、后台任务与事件 — TensorRT-LLM

> Lens：`ch11-queues-jobs-events` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：20 个（cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/streamingEventSink.cpp, cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/streamingEventSink.h, tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/deferred_input_prep/paged_mqa_schedule.py, tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__low_latency/ops/dsa/paged_mqa_logits_schedule.py, tensorrt_llm/_torch/pyexecutor/scheduler/gen_admission_queue.py, tensorrt_llm/_torch/pyexecutor/scheduler/waiting_queue.py, tensorrt_llm/scaffolding/contrib/AsyncGeneration/stream_generation.py, tensorrt_llm/scheduling_params.py…）

## 1. Ask the LLM to map the async architecture

# 异步架构地图

**把异步边界推到进程边缘，热循环保持同步。** 这套代码里没有通用的任务队列：引擎每次迭代的路径是同步的、锁范围很短的，所有真正的"慢活"要么被压成一个有界、可一次性取走的缓冲区（每次迭代 `drain` 一次），要么被推过 ZMQ / RPC / 进程边界。最不寻常的两处是：KV cache 的事件缓冲是**故意有损**的——硬性单迭代条目上限、丢弃计数器、日志按 2 的幂次节流，并且把相邻 block 合并成一条 wire 事件；以及准入控制是一个周期控制环，其状态必须在所有 rank 上逐位一致，因此它只消费 rank 0 广播下来的输入。

---

## 一、后台作业 —— 进程池 + ZeroMQ，独立于引擎线程

一个请求生成完毕后，它的结果离开引擎的 await 循环，被按 `client_id % num` 分片丢进 `ProcessPoolExecutor` 里的 `PostprocWorker` 子进程（detokenize、user hook、格式化都在那里做），每个子进程一个 ZeroMQ PULL 输入口、一个 PUSH 输出口。在 RPC/Ray 编排下不存在"每个 worker 直通前端"的管道，于是 `init_postproc_workers` 把每个子进程的 push 口都指向同一个本地 collector socket，再由一个守护线程以 1 秒超时轮询它，把已经成型的 `PostprocWorker.Output` 批次塞进 `_response_queue`——正是 `fetch_responses` 本来就在排空的同一个队列。教科书做法是把 detokenize 留在引擎线程里内联做，或者交给 Celery/RQ 那类持久化队列；前者会让引擎线程卡在 Python 分词上，后者对"逐 token 的流式输出"毫无价值，因为丢一条结果也无从重放。失败处理是显式的：进程池的 future 回调不会自动抛出子进程异常，所以 done-callback 只把该分片（`client_id % num == shard`）的待处理请求变成 `ErrorResponse`，不去污染下一条无关响应。文件：`tensorrt_llm/executor/postproc_worker.py`、`tensorrt_llm/executor/rpc_worker_mixin.py`、`tensorrt_llm/executor/worker.py`。

## 二、定时任务 —— 由时钟而非请求驱动的控制环与轮询

这里的触发者是时间本身：`AdaptiveSlack.on_clock` 最多每 `upd_s`（10 秒）跑一次，从 2000 条准入的滚动窗口里重算 slack 目标 `X` 和守卫 `G`，如果窗口内真正排过队的比例低于 `freeze` 就"hold"住 `X` 不降，`FirstTokenTimer.observe` 则在每轮清扫里丢掉超过 `ttl_s`（300 秒）还没见到首 token 的样本。I/O 侧同一个"时钟"表现为轮询：`fetch_responses` 用 0.1 秒的阻塞超时，postproc collector 用 1 秒 socket 轮询，`WorkerProcessMonitor` 在有 `os.pidfd_open` 的 Linux 上用 `select.poll` 监视子进程 pidfd。教科书替代方案是 APScheduler 那种真调度器，或者纯粹事件驱动的唤醒；前者会引入一个额外的调度线程和一套持久化语义，后者的问题是每个循环都必须重新检查 `shutdown_event` 才能在子进程全部静默死亡时自终止——1 秒轮询把这两件事一次解决。文件：`tensorrt_llm/_torch/pyexecutor/scheduler/gen_admission_queue.py`、`tensorrt_llm/executor/rpc_worker.py`、`tensorrt_llm/executor/rpc_worker_mixin.py`、`tensorrt_llm/executor/worker_process_monitor.py`。

## 三、出站扇出 —— 没有 webhook，用 RPC/MPI 往对端推（本槽位由最重的出站子系统填充）

推理服务器没有"给合作伙伴发 webhook"这种事，所以这个槽位放的是唯一纯出站方向的子系统：把结果和控制指令推给别人。结果出站是 `PostprocWorker._batched_put` 把一批响应按前端分桶、每条 lane 推一个子批次，`RpcWorkerMixin` 则把所有记录汇进单条 RPC 响应流。控制出站是 `AsyncLLM.collective_rpc` 把方法调用扇到所有 Ray worker，而关停是一次两阶段握手：rank 0 先用 `allgather` 收齐各 rank 的失败信息，再 `bcast` `retry` / `commit` 哨兵，保证没有任何 rank 会在对端还需要该通信组时先销毁 process group。教科书替代方案是 fire-and-forget HTTP 回调或消息中间件；但这里所有对端本来就在同一个 job 内、必须对顺序达成一致，集合通信广播天然给出"全有或全无"的语义，比自己造一套确认协议便宜得多。文件：`tensorrt_llm/_torch/async_llm.py`、`tensorrt_llm/executor/rpc_worker.py`、`tensorrt_llm/executor/rpc_worker_mixin.py`、`tensorrt_llm/executor/postproc_worker.py`。

## 四、实时连接 —— 按"至少 N 个新 token"返回的流式通道

和上一条的区别在于方向：这里不是把结果推给内部对端，而是把 token 一路送回到调用者的手里。`stream_generation_handler` 先 `await` `_aresult_step()` 共 `streaming_step` 次，然后用 `asyncio.create_task` 再探一次"有没有更多"，只要没立刻完成就 `cancel` 掉——这样一步返回的时机是"新 token 已就绪"，而不是"事件循环空转了一轮"。`cancel_flag` 被置位时直接 `abort()` 句柄并把 `end_flag` 打开。`AsyncLLM` 把这个通道绑在生命周期上：`pause_generation` 先设 `_paused`、`abort_all_requests()`，再通过 `collective_rpc("wait_for_engine_idle")` 等到引擎真空；`fetch_responses_loop_async` 则是一个只 yield 非空批次的 `AsyncGenerator`。教科书做法是每请求一条 WebSocket 配一个无界服务端缓冲；这里放弃它，因为流式契约被定义成"至少带 `streaming_step` 个新 token 返回"，一次有限探测就能给延迟封顶，而不需要一条会自己长胖的队列。文件：`tensorrt_llm/scaffolding/contrib/AsyncGeneration/stream_generation.py`、`tensorrt_llm/_torch/async_llm.py`、`tensorrt_llm/executor/rpc_worker_mixin.py`。

## 五、进程内事件级联 —— 带背压的 KV cache 生命周期观察者

最内层的触发者是 KV cache manager 改动一个 block：`StreamingEventSink` 就是那个观察者，`addStoredBlock` / `addRemovedBlock` / `addAllBlocksCleared` 共用一把 `mMutex`，`addStoredBlockUnlocked` 依次过滤 target lifecycle、压低未填满的 partial block、拒绝没有父节点的孤儿 block，然后要么把 hash 追加到队尾那条 `StreamingBlockStoredData`（父链连续时合并成一条 wire 事件），要么新起一条。`drainIterationEvents` 每个迭代把 `mPendingEvents` 整体 move 出来并清零 `mPendingEntries`——引擎任何时刻都不会因为一个回调而进入 Python。背压是设计出来的而不是事后补的：`reserveEntryUnlocked` 超过 `mMaxEntries` 就丢，`recordDroppedEventUnlocked` 只在第 1 次和 2 的幂次时打 warning，`addAllBlocksCleared` 则刻意不受条目上限约束。教科书做法是每个 block 一条事件直接发给传输层，或者引入通用 pub/sub 总线；前者会让 wire 协议爆炸，后者要在持锁区间里多一跳。另外 `addCacheLevelUpdated` 是空实现——这个事件面被有意裁剪到只剩 radix-tree 驻留，cache tier 的移动不外泄。文件：`cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/streamingEventSink.cpp`、`cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/streamingEventSink.h`。

---

```mermaid
flowchart LR
  subgraph INP["In-process executor（引擎进程）"]
    REQ["Request entry<br/>WaitingQueue"]
    ENG["Engine iteration loop"]
    SINK["StreamingEventSink<br/>lane 5"]
    CLK["GenAdmission clock<br/>lane 2, 10s"]
    AWAIT["await_response thread"]
    STR["stream_generation handler<br/>lane 4"]
  end
  PP["PostprocWorker pool<br/>lane 1, 独立进程"]
  COLL["postproc collector thread"]
  RPC["RpcServer / 前端<br/>lane 3"]
  RAY["Ray / 对端 rank<br/>lane 3 collective"]

  REQ --> ENG
  ENG --> SINK
  ENG --> AWAIT
  CLK -.->|重排准入顺序| REQ
  SINK -->|每次迭代 drain 一次| RPC
  AWAIT -->|按 client_id 分片| PP
  PP -->|ZMQ PUSH| COLL
  COLL -->|_response_queue| RPC
  RPC --> STR
  RPC <-->|bcast retry/commit| RAY
```

两点补充：`paged_mqa_schedule.py` 看起来像"预计算任务"，但它不是异步链路的一环——它是纯函数的 host 复刻，算完后被当作 packet copy 拷进 kernel 参数，服务的是 CUDA graph 捕获（`tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/.../paged_mqa_schedule.py`）。同理 `waiting_queue.py` 只是数据结构（含增量的 `QueuedLoadTracker`），排空它的节奏由 lane 2 的准入环决定。

## 2. Read each background job as a state machine

下面按“状态数 + 失败路径”从简到繁排。只列有明确生命周期的 job；纯函数 `paged_mqa_logits_schedule`、配置 dataclass `SchedulingParams`、`ray_gpu_worker.py` 的 import shim、完全交给 MPI 默认行为的 `mgmn_worker_node.py`，以及被动 poll 的 `WorkerProcessMonitor` 都不算这里的 job，跳过。

**Job 1 — 流式生成处理器**
它让 Agent/聊天 UI 在模型还没生成完时就拿到新 token，而不是等整段结束；这直接决定用户感知的 TTFT（首 token 时间）。代码在 `tensorrt_llm/scaffolding/contrib/AsyncGeneration/stream_generation.py`。

触发：inline async handler，由 `Worker.run_task` 调用。  
状态机：新建（`request_handle` 为空）→ 创建 `generate_async(..., streaming=True)` → 推进 `streaming_step` 步 → 未完成返回 partial，完成则 `end_flag=True`；`cancel_flag` 是终止分支。状态数 5（含取消），低风险。  
失败/恢复：取消会 `abort()` 并返回 `SUCCESS`；其他异常没有专门处理（代码里是 `# TODO: error handle`），只能由上层 worker 接住，没有自动重试。

```python
async def stream_generation_handler(worker,
                                    task: StreamGenerationTask) -> TaskStatus:

    async def get_step_or_more_tokens(task: StreamGenerationTask):
        if task.cancel_flag:
            task.end_flag = True
            task.request_handle.abort()
            return TaskStatus.SUCCESS

        for _ in range(task.streaming_step):
            await task.request_handle._aresult_step()
            if task.request_handle._done:
                break
        while not task.request_handle._done:
            async_task = asyncio.create_task(
                task.request_handle._aresult_step())
            if not async_task.done():
                async_task.cancel()
                break

        task.output_str = task.request_handle.outputs[0].text
        task.output_tokens = task.request_handle.outputs[0].token_ids
        if task.request_handle._done:
            task.end_flag = True

    sampling_params = worker.convert_task_params(task)
    if task.request_handle is None:
        task.request_handle = worker.llm.generate_async(
            task.input_str, sampling_params=sampling_params, streaming=True)
    await get_step_or_more_tokens(task)

    # TODO: error handle
    return TaskStatus.SUCCESS
```

这段是整个 job 的主干：首次进来创建流式 handle，之后每次只推 `streaming_step` 步，未完成就带着当前输出返回，完成或取消就置终止标记。

---

**Job 2 — RPC 后处理收集线程**
Job 1 只跟踪一个请求的 token 流；Job 2 开始处理多请求输出的扇入，并新增“后处理子进程死掉”的故障。它让 RPC/Ray 模式下分离出去的后处理进程把结果汇回唯一响应流；用户不会因为某个后处理 shard（按 `client_id` 取模分给后处理进程的分片）死掉而永久等待。代码在 `tensorrt_llm/executor/rpc_worker_mixin.py`。

触发：在 `init_postproc_workers` 里 boot 一次，之后由 daemon thread（随主进程退出的后台线程）轮询，不是 HTTP 触发。  
状态机：初始化 → 每 1 秒 poll collector socket → 收到 batch 放入 `_response_queue` → 收到 `None` 或 stop event 退出。状态数 4，中低风险。  
失败/恢复：子进程 future 抛异常时，`_make_on_postproc_worker_done` 会按 `client_id % num` 找出该 shard 的 pending 请求，生成 `ErrorResponse` 放回响应队列；如果该 shard 没有在途请求，就把异常放进 `_error_queue`，让后续提交浮出错误。

```python
        def _collect_postproc_outputs() -> None:
            self._postproc_collector.setup_lazily()
            while not (self.shutdown_event.is_set() or self._postproc_collector_stop.is_set()):
                if not self._postproc_collector.socket.poll(timeout=1000):
                    continue
                batch = self._postproc_collector.get()
                if batch is None:
                    break
                self._response_queue.put(batch)

        self._postproc_collector_thread = threading.Thread(
            target=_collect_postproc_outputs, name="rpc_worker_postproc_collector", daemon=True
        )
        self._postproc_collector_thread.start()
```

这段是典型的“后台 poll 循环”：socket 没数据就等 1 秒再看一次；收到 `None` 或 stop event 就退出；收到 batch 就塞进统一的响应队列。

---

**Job 3 — 后处理 worker 进程**
Job 2 只负责搬运已完成的结果；Job 3 真正维护每个请求的 record 和 hook 状态，失败时还要决定给前端发什么。它把 detokenize（把 token id 转回文字）、usage、格式化从推理主路径挪走，GPU 继续出 token，前端拿到可读 chunk。代码在 `tensorrt_llm/executor/postproc_worker.py`。

触发：由 `ProcessPoolExecutor` 启动、消费 IPC（进程间通信）输入队列，属于 offload/background process。  
状态机：boot（加载 tokenizer/hook，建 pull/push pipe）→ idle（等输入）→ handling（首个响应建 record，`_handle_response` 更新状态，选 formatter 或 `outputs[0]`）→ emitting（`_batched_put` 按 frontend 分桶推送）→ stop（`None` 哨兵发到所有 push pipe）。状态数 5，中风险。  
失败/恢复：`ErrorResponse` 直接透传并 `_end_record(client_id, "error")` 通知 hook 清理每请求状态；子进程整体死掉则由 Job 2 的 done callback 给该 shard 的在途请求补 `ErrorResponse`。

```python
    async def _batched_put(self):
        ''' Batched IPC send. '''
        async for batch in self._mainloop():
            if batch is None:
                for pipe in self._push_pipes:
                    await pipe.put_async(None)
                break
            assert isinstance(batch, list)
            if len(self._push_pipes) == 1:
                await self._push_pipes[0].put_async(batch)
                continue
            for frontend_id, sub_batch in enumerate(
                    bucket_responses_by_frontend(batch, len(self._push_pipes))):
                if sub_batch:
                    await self._push_pipes[frontend_id].put_async(sub_batch)
```

这段把 `_mainloop` 产出的 batch 推到前端：单前端走快路径，多前端按归属分桶；`None` 是停机的哨兵，会一路传到每个 push lane。

---

**Job 4 — KV cache 流式事件汇**
Job 3 的失败是进程级；Job 4 换成单进程内的事件汇，新增“内存上限、重复/孤儿事件”的失败路径。它把 KV cache block 的 stored/removed/all-cleared 生命周期变成可消费事件，供 cache-aware routing、调试和监控使用；同时用上限防止一次迭代把内存撑爆。代码在 `cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/streamingEventSink.cpp`。

触发：由 KV cache manager 在 block 变化时 inline 调用，每轮 `drainIterationEvents()` 取走。  
状态机：idle → collecting（`mStoredBlocks` 记录已发布 block）→ coalescing（连续子块塞进上一条 `StreamingBlockStoredData`）→ capped/dropped（`reserveEntryUnlocked()` 超限）→ drained（`drainIterationEvents` move 走并清空）；`addAllBlocksCleared` 是 reset 分支，会清掉 `mStoredBlocks`，并像 removal 一样绕过 entry cap。状态数 5 + 锁，中高风险。  
失败/恢复：构造和 `setTargetLifeCycle` 对非法参数抛 `invalid_argument`；孤儿 block 抛 `logic_error`；父块没发布、超上限、非目标 lifecycle、partial block 都走“丢弃 + 计数 + 首次/2 的幂次 warning”的恢复；所有 mutating 方法用 `mMutex` 保护。

```cpp
void StreamingEventSink::addStoredBlockUnlocked(Block const& block)
{
    if (!mTargetLifeCycle.has_value() || *mTargetLifeCycle >= block.storage.size())
        return;
    auto const* page = block.getPage(*mTargetLifeCycle);
    if (page == nullptr)
        return;
    if (!block.isFull() || page->numTokensInBlock < static_cast<int>(block.tokens.size()))
    {
        ++mStats.partialBlocksSuppressed;
        return;
    }
    if (mStoredBlocks.count(block.key) != 0)
        return;
    if (block.prev == nullptr)
        throw std::logic_error("Cannot publish an orphan KV cache block");

    // ... parent lookup, decodeEventBlock ...

    if (!reserveEntryUnlocked())
        return;
    mStoredBlocks.emplace(block.key, StoredBlock{blockHash, loraId});
    // ... append to the last StreamingBlockStoredData when parent matches ...
}
```

这段是事件汇的闸门：目标 lifecycle、完整 block、未重复、非孤儿、未超上限才进入；后面的 coalescing 把连续子块塞进同一个 wire event。

---

**Job 5 — RPC worker 主任务**
Job 4 用 mutex 保护一个进程内的状态；Job 5 把状态机扩展到多 rank，新增“所有 rank 必须一起退出”的恢复问题。它让 worker 进程启动引擎、在 rank 0 暴露 RPC 服务，并在退出时让所有 rank 一起完成清理；否则共享 MPI 池可能被复用但仍有 peer 在拆。代码在 `tensorrt_llm/executor/rpc_worker.py`。

触发：由进程入口 `RpcWorker.main_task` boot，RPC `shutdown` 触发退出。  
状态机：boot → follower `setup_engine` 后等 shutdown / leader `RPCServer` 起来服务 → shutdown attempt → allgather 成功则 ready → rank 0 `commit_shutdown` 广播 commit → 各 rank 置 `_rpc_shutdown_committed` 并 set `shutdown_event` → 退出。状态数 7，高风险。  
失败/恢复：`shutdown()` 可重入保护；collective 模式下本地异常先被抓住，`allgather`（每个 rank 把本地结果广播给所有人）汇总所有 rank 的失败，任何 rank 失败都会在 commit 前抛出；rank 0 可以广播 `_RPC_SHUTDOWN_RETRY` 让 follower 重试，只有 `_RPC_SHUTDOWN_COMMIT` 才真正唤醒主任务退出。

```python
if mpi_rank() != 0:
    worker.setup_engine()
    if worker._rpc_collective_shutdown:
        worker.engine.wait_shutdown()
    while worker._rpc_collective_shutdown:
        shutdown_error = None
        try:
            worker.shutdown()
        except BaseException as error:
            shutdown_error = error
        command = mpi_comm().bcast(None, root=0)
        if command == _RPC_SHUTDOWN_COMMIT:
            if shutdown_error is not None:
                raise shutdown_error
            worker._rpc_shutdown_committed = True
            worker.shutdown_event.set()
            break
        if command != _RPC_SHUTDOWN_RETRY:
            raise RuntimeError(f"Unexpected RPC shutdown command: {command!r}")
else:
    rpc_server = RPCServer(worker, num_workers=worker.num_workers, hmac_key=hmac_key)
    rpc_server.bind(rpc_addr)
    rpc_server.start()
    worker.shutdown_event.wait()
    rpc_server.shutdown()
```

这段把 worker 分成两条路径：rank 0 起 RPC 服务并等 `shutdown_event`；其他 rank 先建引擎，再反复执行 shutdown 并等 rank 0 的 retry/commit 指令。真正的退出权只在 commit 广播之后。

---

**Job 6 — 执行器 worker 停机任务**
Job 5 的难点是 rank 间协议；Job 6 在同一进程内还要拆引擎、响应线程、checkpoint loader 和 GPU 通信组，故障路径更多。它在缩容/重启时安全拆掉引擎、响应线程和 NCCL（NVIDIA GPU 间通信库）通信组，避免挂死和显存泄漏。代码在 `tensorrt_llm/executor/worker.py` 的 `GenerationExecutorWorker.shutdown()`。

触发：由 RPC shutdown 或 context exit 触发，不是周期任务。  
状态机：guard（`doing_shutdown` 防重入）→ 非 collective 则 rank-local 退出；collective 则 stop RPC server → stop `await_response_thread` → `engine.shutdown()` → `terminal_cleanup()`/checkpoint cleanup → allgather 失败 → 释放 MegaMoE symmetric buffer → `destroy_process_group()` → `self.engine = None` → gc/退出。状态数 9+，最高风险。  
失败/恢复：每一步的本地异常先记到 `shutdown_error`，在进入下一个 collective 阶段前用 `allgather` 汇总；只要有一个 rank 失败，所有 rank 都会在同一个屏障上看到错误并抛出，避免“一个 rank 还在用 process group，另一个已经 destroy”的经典挂死。

```python
if self.doing_shutdown:
    return
if not uses_collective_shutdown(getattr(self, "llm_args", None)):
    self._shutdown_rank_local()
    return
self.doing_shutdown = True
# ...
if self.rpc_server is not None:
    self.rpc_server.shutdown()
    self.rpc_server = None
if self.engine is not None:
    if self.await_response_thread.is_alive():
        self.await_response_thread.stop()
        self.await_response_thread.join()
    self.engine.shutdown()
    self._engine_shutdown_completed = True
# ...
shutdown_failures = mpi_comm().allgather(
    None if shutdown_error is None else f"{type(shutdown_error).__name__}: {shutdown_error}")
if shutdown_failures:
    raise ...
# ...
if torch.distributed.is_initialized():
    torch.distributed.destroy_process_group()
self.engine = None
```

这段把停机拆成可重入的 guard、先停 RPC/响应线程、再关引擎和通信组；每进入下一阶段前先 allgather，失败会变成所有 rank 共同看到的错误，而不是某个 rank 独自挂住。

## 3. Trace one user action across the async lanes it fires

# 追踪一次用户动作：点“发送”，要一段流式回答

选这个动作，是因为它同时踩到了入口、RPC、调度队列、GPU/前缀缓存、后处理进程池、KV 事件六条 lane，而且客户端拿到第一个 token 之后，还有副作用在别处慢慢落地。时间以一次典型在线流式请求为例。

## 级联步骤

- **t = +0 ms — 入口 lane**（`tensorrt_llm/scaffolding/contrib/AsyncGeneration/stream_generation.py` L64–68）。用户这一下“发送”被 `stream_generation_handler` 接住：它把任务里的采样参数转成 `sampling_params`，调用 `worker.llm.generate_async(..., streaming=True)`，拿到一个 `request_handle` 就立刻返回。此刻还没有任何 token——用户拿到的是一个“可以一段段取结果的把手”，不是一个完整答案。

- **t = +1 ms — RPC 传输 lane**（`tensorrt_llm/executor/rpc_worker_mixin.py` L44–60、`tensorrt_llm/executor/worker.py` L157–165）。请求经由 RPC 落到 rank 0 的 worker，`submit` 把它交给引擎；同时 `start()` 把 `await_response_thread` 这个后台线程拉起来，专门负责从引擎把响应捞回来。也就是说，“提交”和“收结果”从第一毫秒起就是两条独立的路。

- **t = +2 ms — 排队/排序 lane**（`tensorrt_llm/_torch/pyexecutor/scheduler/waiting_queue.py` L207–211）。请求被包成 `RequestQueueItem` 塞进 `FCFSWaitingQueue`，同时 `QueuedLoadTracker.add` 顺手把队列深度计数（上下文请求数/生成请求数）加一——这里刻意不做全队列扫描，靠增量维护，因为深度统计每个采样周期都要读。如果配置成优先级队列，则走 `PriorityWaitingQueue`；如果是 PD 分离的 GEN 侧，见下面的变体一。

- **t = +5–20 ms — 调度准入 lane**（`tensorrt_llm/_torch/pyexecutor/scheduler/waiting_queue.py` L220–224、`gen_admission_queue.py` L322–338）。调度器 `pop_request` 把请求取出，队列的 `queued_load` 相应减一；在 `auto` 准入策略下，`AdaptiveSlack.on_admit` 会记下这条请求的“工作量”和“GEN 排队时长”样本，用于每 10 秒滚动更新目标 X 和护栏 G。取出的请求这才进入 prefill。

- **t = +20–300 ms — GPU / 前缀缓存事件 lane**（`cpp/tensorrt_llm/batch_manager/kv_cache_manager_v2/streamingEventSink.cpp` L129–199）。prefill 把 key/value 张量写进 KV cache 块，块填满并被挂到前缀树（radix tree）上时，`addStoredBlockUnlocked` 在 `mMutex` 下做四件事：用 `wireHash` 把块摘要转成线上可传的 64 位整数；查 `mStoredBlocks` 去重；把“没填满”的块记进 `partialBlocksSuppressed` 直接压掉；最后把事件塞进 `mPendingEvents`，而且如果上一条也是 `BlockStored` 且父哈希对得上，就**直接并进上一条**，不新开一条。这是“副作用”第一次离开请求主路径，进入一个按 iteration 批量排空的缓冲区。

- **t = +300 ms–1 s — 后处理进程池 lane**（`tensorrt_llm/executor/rpc_worker_mixin.py` L62–195、`tensorrt_llm/executor/postproc_worker.py` L216–262）。引擎吐出的每条 `tllm.Response` 按 `client_id % num` 分片，丢给 `PostprocWorker` **独立进程**去做反分词（detokenize）和格式化。子进程算完后把 `Output` 批次推向本地 PULL 收集 socket，由 `_collect_postproc_outputs` 这个线程批量塞回 `_response_queue`——注意它仍复用 `fetch_responses` 原来就 drain 的那条队列，所以传输层完全没改。

- **t = +1 s 起 — 流式交付 lane**（`stream_generation.py` L39–62）。控制器这边循环 `await task.request_handle._aresult_step()`，每拿到一步就刷新 `output_str` / `output_tokens` / `logprobs`；`_done` 置位时把 `end_flag` 打成 `True`。用户一截一截看到文字，而上面所有 lane 里的事都还在继续跑。

- **t = +数秒到数分钟 — 缓存淘汰/遥测 lane**（`streamingEventSink.cpp` L201–213、L115–122、L58–65）。请求结束、块被淘汰时 `addRemovedBlockUnlocked` 先查 `mStoredBlocks` 拿回原始 64 位哈希，再把连续的删除合并成一条 `BlockRemoved`；整块缓存被清空时 `addAllBlocksCleared` 会插一条重置标记并清掉本地记忆。真正的消费者通过 `drainIterationEvents`（L58–65）在每个 iteration 边界一次性取走，`getStats()` 则暴露 `droppedEvents` / `partialBlocksSuppressed` / `nonTargetLifeCyclesIgnored` 这些“悄悄降级”的计数。

## 这次追踪说明了什么

真正关键的不是“链有多长”，而是**响应和副作用跑在两套时钟上**：客户端看到的 token 由响应线程 + 后处理进程池推进，KV 缓存事件却由引擎线程在 iteration 边界成批排空，二者谁也不等谁。正因为如此，每个边界都靠**单调标识**而不是“最后一步”来定序——请求 id 决定 postproc 分片、块哈希决定去重和父子串联、`client_id` 决定流式记录归属——这才让乱序和延迟变成可接受。也正因如此，每条 lane 都能局部失败：KV sink 超限只 `++droppedEvents` 并降级成告警，后处理子进程死了只 fail 它那一片请求，主路径不受牵连。

## 变体动作

**同一个“点发送”，发生在 PD 分离（prefill 和 decode 拆到不同 rank）部署里。** 用户观感一样，但请求是从 CTX rank 预填好再转过来的，所以 GEN 侧看不到真实到达时间。`gen_admission_queue.py` 的 `get_orig_elapsed_s` / `stamp_admission_times`（L167–171）从 `py_disaggregated_params.orig_elapsed_s` 反推出“原始到达时刻”并打在队列项上；`GenAdmissionWaitingQueue` 按 `(orig_arrival, seq)` 排序，`AdaptiveSlack.on_clock`（L252–338）用 rank 0 的一致输入每 10 秒更新 X/G，保证每个 rank 弹出同一批请求。

**上一个变体覆盖的是“请求来自另一个 rank”；这个覆盖“用户中途把流撤了”。** 用户关掉页面或点取消，`stream_generation_handler` 里 `cancel_flag` 为真（L40–43）会把 `end_flag` 置位并调用 `request_handle.abort()`；引擎侧把这请求从等待队列里按 id 摘掉（`remove_by_ids`，`QueuedLoadTracker.discard(..., all_items=True)` 负责把共享同一 id 的多条排队项一起清账）；后处理侧 `PostprocWorker._end_record`（`postproc_worker.py` L282–292）会通知用户 hook“这条不会再有最终 chunk 了”，避免 per-request 状态陪着 worker 一起变老。

**上一个变体是客户端主动撤回；这个覆盖服务端被动减员——后处理子进程挂了。** 如果某个 `PostprocWorker` 进程被 OOM 杀掉，`rpc_worker_mixin.py` 里的 `_make_on_postproc_worker_done` 会读 `fut.exception()`，为所有 `client_id % num == shard` 的在途请求构造 `ErrorResponse`，先把它们从 `_results` 里摘掉再推回 `_response_queue`；若该分片当时没有在途请求，就把异常停到后台错误路径，等下一次提交时浮出来，而不是让下一条无关响应背锅。

**再换一个触发者：不是用户，而是运维调用。** `AsyncLLM.pause_generation`（`tensorrt_llm/_torch/async_llm.py` L167–175）先把 `_paused` 置真、`abort_all_requests()`，再 `await collective_rpc("wait_for_engine_idle")` 等引擎彻底空下来；这期间任何新的 `generate_async` 都会直接抛错，直到 `resume_generation()` 把闸门重新打开——同一条入口 lane，被一个非用户动作整体按了暂停键。
