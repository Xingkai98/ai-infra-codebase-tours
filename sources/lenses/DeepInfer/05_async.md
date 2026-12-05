# 异步队列、后台任务与事件 — DeepInfer

> Lens：`ch11-queues-jobs-events` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：20 个（csrc/engine/pybind_scheduler.cpp, csrc/engine/scheduler.hpp, deepinfer/worker/__init__.py, deepinfer/worker/base.py, deepinfer/worker/cache_engine.py, deepinfer/worker/cuda_graph_runner.py, deepinfer/worker/decode_perf_cache.py, deepinfer/worker/dflash_cuda_graph_runner.py…）

## 1. Ask the LLM to map the async architecture

## 1. 架构选择

**用 ZOS 把调度和执行拆成前后两步。** 团队让 CPU 侧 scheduler 先产出下一步的 `SchedulerOutputs`，GPU 侧 `Worker` 用上一步的采样结果修正本步的 `seqlens_q/k`，并把 decode 的后处理推迟到下一步 forward 之后执行；所以“响应之后”的工作不是队列消费者，而是下一轮 forward 的旁路。不寻常的是 `SchedulerOutputs` 的 `clone_states/clone_blocks/zero_states` 和 `process_outputs` 返回数组都零拷贝借用内部/静态缓冲，注释明确要求本 step 消费完、禁止跨 step 持有，这迫使异步层围绕极短生命周期设计。

## 2. 五条 lane

**背景作业 — ZOS 的延迟 decode 后处理（没有 Redis/Celery 队列）。** 用户看到的是 token 更快地连续吐出：当前 decode 的采样结束事件不必立刻阻塞 CPU，`Worker.execute_model_step` 先把这一步的 `WorkerStepState` 存到 `prev_step_state`，等下一次 step 开头做完新的 forward，再回头 `_post_process_step`。触发点是“下一次 `execute_model_step`”，不是队列 worker；工具/约定是 `Worker._post_process_step`、`Worker.flush_inflight_reqs` 和 `EngineCallbacks.post_process_fn`，环境开关 `DEEPINFER_ZERO_OVERHEAD_SCHEDULING` 决定 decode 是否走延迟路径。教科书替代是每步 sample 后同步 `synchronize`、post-process、立刻返回 response；团队不用它，因为每 token 的 CPU-GPU 同步会打断流水线。文件：`deepinfer/worker/worker.py`、`deepinfer/worker/zos_status.py`、`deepinfer/worker/base.py`。

*从请求内的延迟后处理切到进程启动时的准备：触发点不再是下一步 forward，而是一次性 warm-up 和缓存加载。* **计划任务（cron）— 空位，用启动期 CUDA graph 捕获与 decode 性能缓存填充。** 用户感知的是首请求不因 graph capture 或测速抖动；`WorkerBase.warm_up_model` 会调用 `ModelRunner.capture_model`，`CudaGraphRunner.capture` 按 `build_graph_batch_sizes` 生成的 batch size 逐个捕获，`DFlashCudaGraphRunner` 也做同样的事。`DecodePerfCache` 在 `load_decode_perf_cache` 时清理过期文件、读最新曲线，`write_decode_perf_cache` 用 tmp + `os.replace` 原子落盘，并靠 TTL 而不是定时器失效。教科书替代是首个真实请求到来时再捕获/测速，或起一个 cron 定时刷新；团队没有 cron 守护进程，因为 GPU graph 捕获必须在服务就绪前完成，缓存也只是启动时读一次。文件：`deepinfer/worker/base.py`、`deepinfer/worker/cuda_graph_runner.py`、`deepinfer/worker/dflash_cuda_graph_runner.py`、`deepinfer/worker/decode_perf_cache.py`。

*从进程内准备切到跨进程方向：触发点变成 CP/DP 通信需求，工作从本 rank 流向对端 rank。* **出站 webhook — 空位，用跨 rank 控制面广播/allreduce 填充。** 用户感知的是多卡/多 rank 下输入元数据和采样参数保持一致；当 `context_parallel_group().size() > 1` 时，`_prepare_input_driver` 会把 `InputMetadata` 的扁平字典用 `broadcast_tensor_dict` 从 `src=0` 广播，follower 在 `_prepare_input_follower` 接收，sampler inputs 也有同样路径。`Scheduler::_dp_allreduce` 用 `c10d::ProcessGroup` 对数值做 allreduce，pybind 侧 `cp_broadcast_object` 则是更粗粒度的对象广播。教科书替代是第三方 webhook 或消息队列把事件推给外部服务；这里没有外部 webhook，团队直接用 NCCL/Gloo 进程组，因为控制消息必须和 GPU 执行同频、不能经外部 broker 绕一圈。文件：`deepinfer/worker/model_runner.py`、`csrc/engine/scheduler.hpp`、`csrc/engine/pybind_scheduler.cpp`、`deepinfer/worker/base.py`。

*从短促的跨 rank 广播切到长期在线的控制通道：触发点变成 worker 进程启动后反复等待方法调用。* **实时连接 — 空位，用常驻 slave worker 控制循环填充。** 用户感知的是 GPU worker 不用每个请求重新建 CUDA 上下文和进程组；`WorkerBase.start_slave_worker_loop` 在非 driver worker 上进入 `while True`，`cp_broadcast_object(None)` 收 `method` 和 `kwargs`，再 `getattr(self, method)(**kwargs)` 执行。这是长连接式控制面，不是 WebSocket；`set_pdeathsig(SIGKILL)` 保证父进程死掉时子进程被内核杀掉，`stop` 里用 `dist.barrier()` + `userbuffer.close()` 避免析构挂住。教科书替代是每任务 fork 一个进程或走 HTTP RPC；团队不用它，因为模型、KV cache、NCCL 通信子和 CUDA graph 都是重量级、必须常驻。文件：`deepinfer/worker/base.py`、`deepinfer/worker/worker.py`。

*最后从一条控制连接切到一次采样结果触发的扇出：触发点是 `sampler_output` 和 `scheduler_outputs`，工作在同一进程内分发给多个后处理动作。* **进程内事件级联 — `EngineCallbacks` 与 `Scheduler` 后处理。** 用户感知的是一次采样完成后，请求输出、序列状态、KV/state 块回收能一起推进而不丢生命周期；`Worker._post_process_step` 先同步 `sample_end_evt`，再 `model_runner.post_process`，然后调用 `engine_callbacks.post_process_fn`，把这一步的 `WorkerStepState` 变成 `request_outputs`。`Scheduler` 侧 `process_outputs` 提交 accepted/output token，`clone_and_zero_states_and_blocks` 在 CUDA stream 上批量克隆/清零，`SequenceMetadataPool.release` 归还池化元数据；pybind 注释反复提醒 `clone_states/clone_blocks/zero_states` 和返回数组是零拷贝借用，必须在本 step 消费完。教科书替代是发布 `order.placed` 式事件总线，让多个 listener 异步订阅；团队不用它，因为热路径上多一次事件分发就多一次分配和生命周期风险，直接回调更容易控制“下一步之前必须消费完”的约束。文件：`deepinfer/worker/worker.py`、`csrc/engine/pybind_scheduler.cpp`、`csrc/engine/scheduler.hpp`、`deepinfer/worker/zos_status.py`。

## 3. Mermaid 架构图

代码里没有数据库和第三方 webhook；图中用本地文件系统和对端 rank 进程组作为最接近的外部依赖。

```mermaid
flowchart LR
  subgraph P["DeepInfer 进程内异步层"]
    REQ["请求入口<br/>Worker.execute_model_step"]
    BG["背景作业<br/>ZOS 延迟 post-process"]
    TASK["计划任务 cron 空位<br/>启动期 CUDA graph + perf cache"]
    OUT["出站 webhook 空位<br/>broadcast / allreduce"]
    CONN["实时连接空位<br/>slave worker loop"]
    EVT["进程内事件级联<br/>EngineCallbacks / Scheduler"]
  end

  FS[("本地文件系统<br/>DecodePerfCache<br/>无数据库")]
  PEER["对端 rank / 进程组<br/>NCCL/Gloo"]
  GPU["GPU<br/>CUDA graphs"]

  REQ --> EVT
  REQ --> BG
  REQ --> OUT
  BG --> EVT
  BG --> GPU
  EVT --> GPU
  TASK --> GPU
  TASK --> FS
  OUT <--> PEER
  CONN <--> PEER
```

## 2. Read each background job as a state machine

先说明筛选口径：这些文件里没有 cron 或 HTTP 入口；我按“有自定义状态或恢复路径的后台任务”挑出 5 个，从状态少到多排。`pybind_scheduler.cpp` 的纯绑定、`runtime_config.py` 的环境变量、`cache_engine.py` 的布局计算、`schedule_mtp_varlen.py` 的纯 GPU kernel 不单独算 job，它们是 job 内部的一步或纯配置。

**Job 1 — 让 driver 把活分给 GPU worker。** 这是多卡推理的“传话员”：driver 进程把“加载模型”“执行一步”“关闭”等方法名和参数广播给每个 worker，用户请求才能被分到多张 GPU 上跑。代码在 `deepinfer/worker/base.py`，触发类型是 **boot**：`WorkerBase.__init__` 发现自己不是 driver worker，就进入循环；之后每个方法由 driver 通过 `cp_broadcast_object` 广播触发，属于 **offload/RPC**。  
**States**：boot → 等 RPC（阻塞）→ 执行方法 → 回到等 RPC；`stop()` 时走 barrier、关 userbuffer、`os._exit(0)`。  
**失败与恢复**：循环里没有 try/except，某个方法抛异常会离开循环并带走 worker 进程；父进程死掉时 `pdeathsig` 会给它发 `SIGKILL`，防止留下孤儿进程。恢复靠上层重启 worker，没有进程内重试。

```python
# deepinfer/worker/base.py
if not is_driver_worker:
    gc.collect()
    gc.freeze()
    self.start_slave_worker_loop()

def set_pdeathsig(sig: int = signal.SIGKILL) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_PDEATHSIG, sig, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), f"prctl(PR_SET_PDEATHSIG, {sig}) failed")

def start_slave_worker_loop(self) -> None:
    set_pdeathsig(signal.SIGKILL)
    while True:
        method, kwargs = cp_broadcast_object(None)  # driver 广播：方法名 + 参数
        getattr(self, method)(**kwargs)
```

说明：worker 的生命周期就是一个 `while True`：等 RPC、执行、再等；没有循环内重试，恢复单位是“重启进程”。

**Job 2 — 缓存 decode 性能曲线，省掉下次启动的重新测速。** RPC 循环只保证方法能送到 worker；这个 job 再往前走一步，它不怕方法抛异常，而是怕磁盘上留下半截 JSON 或过期文件，恢复故事从“重启进程”变成“缓存 miss 后重算”。它把不同 batch size 的 decode 耗时写到本地缓存，下次 warm-up 直接读，减少启动时间。代码在 `deepinfer/worker/decode_perf_cache.py`，触发类型是 **boot/warm-up + inline**：`warm_up_model` 里先读缓存，miss 时 profile 完再写；只有 rank 0 碰磁盘，其他 rank 通过 broadcast 拿结果。  
**States**：无缓存/过期 → rank 0 清理旧文件并读取 → 校验 batch_sizes → 命中返回；未命中 → profile → 写 `.tmp` → `fsync` → 原子 rename → 下次可用。  
**失败与恢复**：读写异常会被 catch 并打 warning，临时文件尽量删掉；缓存 miss 不影响启动，下一次运行重新算。清理阈值比读取 TTL 多 2 小时，避免并发进程读到一半文件被删。

```python
# deepinfer/worker/base.py（warm-up 里的触发点）
if envs.DEEPINFER_ENABLE_MTP_VARLEN:
    self.decode_perf_curve = self.model_runner.profile_decode_perf()

# deepinfer/worker/decode_perf_cache.py
def load_decode_perf_cache(self):
    if self.cache_dir is None:
        return None
    cached = None
    if dist.get_rank(group=self.group) == 0:
        now_s = int(time.time())
        os.makedirs(self.cache_dir, exist_ok=True)
        self._cleanup(now_s, self.ttl_s + 2 * 60 * 60)
        cached = self._read(now_s)
    out = [cached]
    dist.broadcast_object_list(out, src=dist.get_global_rank(self.group, 0), group=self.group)
    return out[0]

def write_decode_perf_cache(self, results):
    if self.cache_dir is None or dist.get_rank(group=self.group) != 0:
        return
    filename = f"{self.hash_key}.{uuid.uuid4().hex}.{int(time.time())}"
    tmp = os.path.join(self.cache_dir, filename + ".tmp")
    final = os.path.join(self.cache_dir, filename)
    with open(tmp, "w") as f:
        json.dump(results, f, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final)  # 原子改名，别人不会读到半个 JSON
```

说明：这就是“读缓存/写缓存”两段状态；写坏最多丢掉一次缓存，下一次重新 profile，不会影响请求正确性。

**Job 3 — 把 decode 的 GPU launch 录成 CUDA graph，降低每步开销。** 缓存坏了最多重算；CUDA graph capture 把失败点推进到启动期的一次性 GPU 资源分配，capture 失败会让整个 warm-up 起不来。CUDA graph 可以理解成“把一串 GPU 操作录下来，之后按一下 replay 重放”，减少每个 decode step 的 CPU launch 开销，用户侧看到的是更低延迟和更高吞吐。代码在 `deepinfer/worker/cuda_graph_runner.py`，触发类型是 **boot/warm-up + inline**：`warm_up_model` 调 `capture_model` 做 capture；每个 decode step 调 `replay`。  
**States**：未初始化 → 按 batch size 逐个 capture（warmup、录 graph、instantiate）→ ready → replay → `destroy()` 回到未初始化。  
**失败与恢复**：capture 里抛异常会中断 warm-up；`destroy()` 会清掉 graph、memory pool、stream。没有自动重试，恢复靠重启进程重新 capture。

```python
# deepinfer/worker/base.py（warm-up 里触发）
if self.model_runner.use_cuda_graph:
    self.model_runner.capture_model(self.gpu_cache)

# deepinfer/worker/cuda_graph_runner.py
def capture(self, model, kv_caches, prepare_input_fn, padding_seq_metadata):
    self.destroy()
    self.padding_seq_metadata_list = [padding_seq_metadata] * self.max_batch_size
    self.graphs = {}
    self.graph_memory_pool = None
    self.graph_stream = torch.cuda.Stream()

    for batch_size in reversed(self.batch_sizes):
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(
            graph,
            pool=self.graph_memory_pool,
            stream=self.graph_stream,
            capture_error_mode="thread_local",
        ):
            model_output = _run_model(
                model, kv_caches, input_metadata_source,
                input_metadata_device, not self.input_on_device,
            )
            output.copy_(model_output)
        graph.instantiate()
        self.graphs[batch_size] = CudaGraphData(
            graph, graph_handle, output,
            input_metadata_source, input_metadata_device,
        )

def replay(self, cuda_graph_data):
    cuda_graph_data.graph.replay()
    return cuda_graph_data.output
```

说明：capture 是启动期一次性状态迁移，replay 是每步的短路径；失败在启动期暴露，不会悄悄带到用户请求里。

**Job 4 — ZOS 下把上一步的后处理推迟到下一步，和下一次 forward 重叠。** 启动期 capture 的失败会立刻暴露；ZOS 的延迟后处理把失败推迟到下一步，必须显式 `flush` 才能回收上一步。ZOS 指 zero-overhead scheduling（异步调度），它把“收上一步的采样结果、写回请求输出”挪到下一步 forward 后面，减少等待，用户侧尾延迟更稳。代码在 `deepinfer/worker/worker.py`，触发类型是 **inline + offload/deferred**：每个 decode step 在 `execute_model_step` 里决定当场收尾还是把 `WorkerStepState` 挂到 `prev_step_state`。  
**States**：`prev_step_state = None` → 当前 decode step 存入 `prev_step_state` → 下一步先 `_post_process_step(prev)` → 再决定是否存当前步 → `flush_inflight_reqs()` 清空。  
**失败与恢复**：`_post_process_step` 会 `sample_end_evt.synchronize()`，确保 GPU 采样完成；如果 step 抛异常，代码没有 step 内重试，引擎需要调用 `flush_inflight_reqs()` 把上一份 inflight 状态收掉，否则上一步的输出和元数据还挂着。

```python
# deepinfer/worker/worker.py（execute_model_step 的核心顺序）
main_model_output = self.model_runner.execute_main_model(
    seq_metadata_list, self.gpu_cache, metadata_zos=metadata_zos, total_q=total_q
)
request_outputs = self._post_process_step(self.prev_step_state)  # 先收上一步的尾
sampler_output = self.model_runner.execute_sample(
    seq_metadata_list, input_metadata, model_output, self.gpu_cache
)
curr = WorkerStepState(
    seq_metadata_list=seq_metadata_list,
    scheduler_outputs=scheduler_outputs,
    sampler_output=sampler_output,
    is_prompt=is_prompt,
    is_placeholder=is_placeholder,
    sample_end_evt=sample_end_evt,
)
if is_prompt or not envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING:
    request_outputs = np.concatenate([request_outputs, self._post_process_step(curr)])
    self.prev_step_state = None
else:
    self.prev_step_state = curr  # 推迟到下一步，和下一次 forward 重叠

def flush_inflight_reqs(self):
    request_outputs = self._post_process_step(self.prev_step_state)
    self.prev_step_state = None
    return request_outputs
```

说明：这里的状态不是“有没有锁”，而是“上一份 step 的收尾有没有交出去”；`flush_inflight_reqs()` 是失败或关闭时的收尾阀门。

**Job 5 — 调度器一个 step：决定哪些请求上 GPU、哪些等下一轮。** ZOS 只跨一步；调度器一个 step 同时管 `waiting`、`running`、`finished`、`preempted`、`aborted` 和 block/state 分配，失败会影响整批请求。它不是单独的后台线程，而是每个 engine step 都会跑的队列状态机，直接影响公平性、吞吐和超时率。代码在 `csrc/engine/scheduler.hpp` 和 `csrc/engine/pybind_scheduler.cpp`，触发类型是 **inline**：engine 每步调 `schedule()`，worker 执行完再调 `process_outputs()`。  
**States**：`waiting` → 被 `schedule()` 选中（`prompt_run` 或 decode）→ `running` → `process_outputs()` 提交 token → `finished`；被抢占时回 `waiting` 等重算；取消时标成 `FINISHED_ABORTED`；最后 `free_seq()` 释放 block/state。  
**失败与恢复**：`abort_sequence()` 会同时扫 `running` 和 `waiting`，把未完成请求标成 `FINISHED_ABORTED`；`COMPLETION` engine 启动时强制 `stop_preempted_request=true`，因为它没有 prefill 通道重算被抢占请求。异常恢复靠 abort、preempt/recompute 和 `free_seq()` 释放资源，没有静默丢请求。

```cpp
// csrc/engine/pybind_scheduler.cpp
py::class_<Scheduler>(engine, "Scheduler")
    .def("add_sequence", &Scheduler::add_sequence, py::arg("seq"))
    .def("abort_sequence", &Scheduler::abort_sequence, py::arg("request_ids"))
    .def("schedule", &Scheduler::schedule, py::arg("sequence_metadata_pool"),
         "调度一个 step，返回 (seq_metadata_list, scheduler_outputs)。")
    .def("process_outputs", &Scheduler::process_outputs,
         py::arg("scheduler_outputs"), py::arg("accepted_token_ids"),
         py::arg("output_token_ids"), py::arg("so_status"))
    .def_readonly("waiting", &Scheduler::waiting)
    .def_readwrite("running", &Scheduler::running);

// csrc/engine/scheduler.hpp（节选）
std::vector<SequencePtr> abort_sequence(std::vector<std::string> &request_ids) {
    std::vector<SequencePtr> abort_seqs;
    auto abort_in_queue = [&](auto &queue, auto &request_id) {
        for (auto &seq : queue) {
            if (seq->request.request_id == request_id && !seq->is_finished()) {
                seq->schedule.status = SequenceStatus::FINISHED_ABORTED;
                num_aborted += 1;
                abort_seqs.push_back(seq);
            }
        }
    };
    for (auto &request_id : request_ids) {
        abort_in_queue(running, request_id);
        abort_in_queue(waiting, request_id);
    }
    return abort_seqs;
}
```

说明：入口只做两件事：新请求进 `waiting`，取消请求从 `running/waiting` 标成 `FINISHED_ABORTED`；真正的调度和提交在 `schedule()` / `process_outputs()` 里推进 `waiting → running → finished`。

## 3. Trace one user action across the async lanes it fires

# 追踪：用户提交一次生成请求，到 token 陆续回流的异步旅程

> 说明：这个仓库是纯推理引擎，没有 HTTP 框架或消息队列，因此本 trace 选出的“最中心异步扇出”是**一次生成请求从入队到流式返回 token**。在语义上它等价于电商里的“下单”：用户点下“发送/生成”的那一刻系统只确认收到请求，真正产生 side effect 的是后面调度、GPU 前向、采样、engine 回调、磁盘缓存几级异步通道接力。

---

**t = +0 ms — scheduling 入队 lane**（`csrc/engine/scheduler.hpp` L134–141，`Scheduler::add_sequence`）。
请求被包装成 `Sequence`，`request.arrival_time` 打点后被推入 `Scheduler::waiting` 队列；此刻并不分配 GPU 资源，只是登记“有人想生成”。

**t = +1 ms — 调度决策 + 零拷贝借用 lane**（`csrc/engine/pybind_scheduler.cpp` `Scheduler.schedule` 绑定，约 L88–91）。
调度线程从 `waiting` 里挑出本 step 的批次，构造 `SchedulerOutputs`，携带 `scheduled_seqs`、`prompt_run`、`num_batched_tokens`；同时把 `clone_states` / `clone_blocks` / `zero_states` 三个数组以**零拷贝借用**方式暴露给 Python——它们直接指向 `Scheduler` 的内部 `std::vector`，下一次 `schedule()` 会原地清空复用，所以消费方必须在本 step 内用完，不能把引用跨 step 保存。

**t = +1 ms — KV/state 分配 lane**（`csrc/engine/pybind_scheduler.cpp` `try_allocate_seq`、`engine.def("clone_and_zero_states_and_blocks", ...)`）。
`try_allocate_seq` 在 `BlockManagerMutexAcquire` 保护下同时申请 KV block 与 state slot；如果 `_can_allocate_with_state` 返回 `LATER`，请求会继续留在 `waiting`。fork 出来的 seq 会走 `Scheduler::_clone_state`（`csrc/engine/scheduler.hpp`，约 L218–230），把 `(旧 state, 新 state)` 写进 `clone_states`，等 Worker 一起在 CUDA stream 上做真实拷贝。

**t = +30 ms — 主模型 forward lane**（`deepinfer/worker/worker.py` `execute_model_step`，约 L90–130；`deepinfer/worker/model_runner.py` `_prepare_input_driver`）。
prompt 步走 eager 路径（`run_cuda_graph = not is_prompt and ...`），`SequenceMetadata` 先转成 `InputMetadata` 再 H2D 上卡。多 CP 的部署还会调用 `broadcast_tensor_dict` 把输入元数据广播到其它 context-parallel rank——这一步就是全部 CP rank 的同步点。

**t = +30 ms — sampler lane**（`deepinfer/worker/model_runner.py` `prepare_sampler_inputs` / `execute_sample`；`deepinfer/worker/worker.py` 约 L150–165）。
`execute_sample` 采样出本 step 的 `SamplerOutput`，携带 `sampled_token_ids_gpu`、`confidence_rates_gpu`、`num_accepted_tokens_gpu`。在 MTP varlen 模式下，`compute_seqlens_q_by_confidence_rates`（`deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py`）会按 confidence 排名重新分配下一 step 的 `seqlens_q`，把本次采样结果直接渗透到下一步的调度里。

**t = +30 ms — 上一步 post-process lane（ZOS 重叠）**（`deepinfer/worker/worker.py` `_post_process_step`，约 L250–290）。
启用 zero-overhead scheduling 时，decode 步的 post-process 被**故意推迟到下一步**：先 `sample_end_evt.synchronize()` 等上一步采样完成，再 `cuda_graph_timer.flush_out()` 回收 CUDA graph 计时，最后 `model_runner.post_process(...)` 落定 token。这就是这个系统里最显式的“异步 lane”：CPU 侧处理旧数据时，GPU 已经在跑新的 forward。

**t = +30 ms — engine 回调 + 流式返回 lane**（`deepinfer/worker/worker.py` 约 L270–295）。
`engine_callbacks.post_process_fn(step_state)` 把 token 交回 Engine，由 Engine 判断是否达到 `max_tokens` / EOS / stop string 等终止条件，并决定何时把增量 token 推给客户端。`seq_metadata_list` 通过 `SequenceMetadataPool.release` 归还对象池——如果这里忘记 release，下一次 `schedule()` 就借不到 metadata。

**t = +30 ms → +若干 decode loop — 持续调度 lane**（`csrc/engine/pybind_scheduler.cpp` `Scheduler.process_outputs`、`Scheduler.schedule`）。
Engine 把上一步采样结果喂回 `Scheduler.process_outputs`，返回 `first_token_latencies`（`float64[n]`）和 `pushed_tokens_before_finish`（`int32[n]`）——这两个数组同样是**零拷贝借用**进程级静态缓冲，下一次调用即被覆写。下一轮 `schedule()` 继续挑批次，ZOS 下 CPU 调度与 GPU 执行重叠进行。

**t = +数秒 — 收尾/释放 lane**（`csrc/engine/pybind_scheduler.cpp` `Scheduler.free_seq`、`get_finished_seqs_info`）。
生成完成或被 `abort_sequence` 打断时，`free_seq` 把 block/state 归还 `BlockManager`；`get_finished_seqs_info` 汇总所有 finished 序列。注意被 abort 的 seq 仍保留在队列里直到真正 `free_seq`，所以 `num_aborted` 只是一个计数器。

**t = +分钟级（冷启动旁路）— decode perf cache 落盘 lane**（`deepinfer/worker/decode_perf_cache.py` `load_decode_perf_cache` / `write_decode_perf_cache`）。
冷启动且 `DEEPINFER_ENABLE_MTP_VARLEN` 打开时，`model_runner.profile_decode_perf` 会为每个 batch size 测一条延迟曲线；rank0 通过 `open(tmp, "w") → fsync → os.replace` 原子写入 `DEEPINFER_DECODE_PERF_CACHE_DIR`，过期文件在下次启动时被 `_cleanup` 清掉。后续所有 rank 通过 `broadcast_object_list` 拿到同一条曲线，避免重复 profiling——这是用户完全看不见、但决定“第二台机器启动多快”的异步通道。

---

**What this trace reveals**：这个引擎把“一次生成”拆成**调度线程、GPU forward/sample、ZOS 延迟 post-process、engine 回调、跨 rank 广播、磁盘缓存**几级独立的流水线，彼此之间靠**零拷贝借用的 C++ 数组和显式 `pool.release`** 做生命周期约定——而不是靠消息队列。写 async 代码时最容易犯的两个错在这里都被迫显式化：**借来的 `clone_states` / `zero_states` / `first_token_latencies` 一旦跨 step 持有就会被下一次 `schedule()` / `process_outputs` 覆写**；而 ZOS 下 `prev_step_state` 把上一步的 `SchedulerOutputs`、`SamplerOutput` 和 `SequenceMetadata` 一起挂住，任何提前 `release` 都会让下一步的 `_post_process_step` 拿到悬空对象。整套设计追求的是**把 CPU 从 GPU 的同步点里踢出去**，代价是每个跨 lane 的对象都得自己算清楚“谁在什么时候还活着”。

---

## 变体动作

**变体 1 — 用户按“停止生成”或客服后台 `abort` 一个请求。**
触发是请求层面的“撤回”，而不是新提交。`Scheduler::abort_sequence`（`csrc/engine/scheduler.hpp` L143 起）会同时扫 `running` 和 `waiting` 两个队列——因为多模态预处理失败的 seq 会带着 `schedule.schedulable=false` 滞留在 `waiting`——把命中的 `SequenceStatus::FINISHED_ABORTED` 标上并 `num_aborted += 1`。真正释放 block/state 是在之后的 `free_seq` 与 `get_finished_seqs_info`，所以 abort 是一个“标记 + 排空”的两段式动作。

**变体 2 — 集群扩容：一台新 worker 冷启动，与用户请求完全无关。**
与变体 1 不同，这里的触发是**部署事件**而不是用户操作。`WorkerBase.__init__`（`deepinfer/worker/base.py`）依次走 `init_model → init_dist → init_cache_engine → warm_up_model → capture_model`；`profile_num_available_blocks` 先 `all_reduce` 出所有 rank 的最小可用 block 数，`warm_up_model` 里 `model_runner.capture_model` 按 `build_graph_batch_sizes` 为每档 batch size 抓一张 CUDA graph，同时 `DecodePerfCache.load_decode_perf_cache` 尝试从磁盘读回历史延迟曲线，命中就跳过 `profile_decode_perf`。这就是为什么“热集群”的第二次扩容往往比第一次快一个数量级。

**变体 3 — 用户发起一次多轮对话的第二轮。**
这次触发是**同一会话的下一轮 prompt**，但带上了上一轮已经落好的 KV block。`Scheduler::add_sequence` 在 `engine_type == EngineType::NORMAL` 时走 `seq->reserve_output_tokens()` + `seq->cache.block_table.reserve(_block_table_capacity(*seq))`，把历史 token 对应的 block 表容量提前预留；`Scheduler::schedule` 在挑批次时如果命中前缀缓存（`block_manager` 看到 block 仍被 pin 住），`num_cached_tokens_gpu` 会大于 0，从而只对新增 token 做 prefill。换句话说，变体 3 与主 trace 走的是同一条调度/forward/sample 链，但 **side effect 从“从头算”变成“只算增量”**，用户感知就是第二轮的首 token 延迟明显更低。

**变体 4 — 用户拉长 `max_tokens` 触发 chunked prefill。**
最后一个变体把触发放在**采样参数**而不是用户点击上：用户把 `max_tokens` 设得很大、prompt 又长。此时 `chunked_prefill = true` 会让 `Scheduler::schedule` 把一次超长 prefill 切成多个 step——`_adjust_chunk_size` 负责保证不会切在多模态图片中间（`_is_inside_image_pad_region`），`prompt_limit = max_model_len`；每个 chunk 仍复用主 trace 里那条 `execute_model_step → forward → sample → post-process` 通道，只是 `is_prompt=true` 会跨多个 step。这条变体的 side effect 不在生成出多少 token，而在于**调度层把“一个用户动作”摊平成多个异步 step**，从而把显存峰值压到可接受范围。
