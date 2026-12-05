# 异步队列、后台任务与事件 — SGLang

> Lens：`ch11-queues-jobs-events` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：20 个（python/sglang/srt/managers/async_d2h_copy_worker.py, python/sglang/srt/managers/scheduler_components/kv_events_publisher.py, python/sglang/srt/managers/scheduler_components/output_streamer.py, .claude/rules/schedule-batch-out-of-place-mutation.md, .github/workflows/amd-ci-job-monitor.yml, .github/workflows/xpu-ci-job-monitor.yml, benchmark/boolq/convert_parquet_to_json.py, benchmark/boolq/parquet_to_json.sh…）

## 1. Ask the LLM to map the async architecture

**把阻塞按类型拆边界，而不是建一个中央队列。** SGLang 让调度热路径只负责推进 batch，把 GPU→CPU 拷贝丢进专用后台线程，把遥测做成可丢的非阻塞 ZMQ 发送，把 token 流交给 detokenizer/Rust egress，把 Rust router 的 CPU 重活用 `block_in_place` 挪走。不寻常的是：这些边界各自采用不同的背压策略，并且 `ScheduleBatch` 被要求不可原地改、只能重绑，以免 overlap scheduler 里排队的旧快照被改坏。

**后台作业 —— 专用 daemon 线程 + `queue.Queue`。** 用户不会因为一次 GPU 到 CPU 的拷贝而看到整个 batch 卡住：调度线程把拷贝交给专用后台线程，自己继续发下一步。触发点是调度线程调用 `submit(copy_fn)`，它先在当前流上记录 `src_ready` 事件，再把待执行的拷贝函数放进 `queue.Queue`，立刻返回一张 `HostCopyDone` 票。worker 线程醒来后先等 `src_ready`，再切到私有的 `d2h_copy_stream` 执行拷贝，最后同步这个私有流；成功或失败都会 `set_done()`，消费者不会永久挂住。教科书做法是直接在调用线程上用 `cudaMemcpyAsync`，或者共享一个 CUDA stream 然后整条流同步。团队没走这条路，是因为在 NVIDIA Confidential Computing 下 D2H 的 async 拷贝会在发起时阻塞；共享流上的 blanket `synchronize()` 还会把调用方后来排的工作一起等掉，重新把两边耦合起来。C++ 侧 `queue.h` 也复用了“互斥锁 + 条件变量 + `close()`”的阻塞队列思路。文件：`python/sglang/srt/managers/async_d2h_copy_worker.py`、`python/sglang/kernels/jit/csrc/ngram_corpus/queue.h`。

**定时任务 —— GitHub Actions cron，外部定时器。** 触发方式从进程内提交换成了外部定时器：维护者每天能拿到一份 CI 任务健康快照，而不用有人守着看板。GitHub Actions 的 `on.schedule` 用 cron（定时表达式）在每天 UTC 午夜触发，PR 改到相关脚本时也会跑一次短窗口 smoke check，手动 `workflow_dispatch` 还能指定时间窗和 job 过滤。它先由 `fetch-actions-data` 调 `scripts/ci/utils/query_job_status.py` 或 `xpu_job_monitor.py` 拉取 GitHub Actions 数据，落成 `actions-job-snapshot.json` artifact，再用 `parse-workflows` 和 matrix 把报告拆成每个 job 一行。教科书做法是养一个常驻 cron daemon 或定时 Pod，自己管调度、重试和日志。团队选 GitHub Actions，是因为调度、artifact 传递、matrix fan-out 都是现成的，还能用 `concurrency` 取消同一 ref 的旧运行来限制 API 成本。文件：`.github/workflows/amd-ci-job-monitor.yml`、`.github/workflows/xpu-ci-job-monitor.yml`。

**出站 webhook 类 —— ZMQ 推送 KV 事件和指标。** 方向反过来：前一条是拉取 CI 数据，这一条是推理服务主动把 KV 缓存事件和指标推给外部订阅者，让缓存系统和监控面板能跟上状态，但接收端慢不能拖住推理。触发点是调度器每轮调用 `emit_kv_metrics()` 或 `publish_kv_events()`。指标走 `send_metrics_from_scheduler` 这个 ZeroMQ（进程间消息库）socket，用 `zmq.NOBLOCK` 发送；队列满或接收端不在时捕获 `zmq.Again`，只警告一次就丢弃这条辅助遥测。KV 事件则由 `EventPublisherFactory` 创建 publisher，把 `tree_cache.take_events()` 取出的事件包成 `KVEventBatch` 再发布，并用 `is_kv_publisher_rank` / `select_kv_publisher_dp_rank` 避免多 rank 重复发。教科书做法是同步 HTTP webhook 或阻塞式消息发送，保证每条都送到。团队没这么做，是因为辅助指标和 KV 事件不能反压调度器（接收端慢不能把发送端拖住）；宁可丢指标，也要让 token 生成继续走。文件：`python/sglang/srt/managers/scheduler_components/kv_events_publisher.py`。

**实时连接 —— token 流交给 detokenizer 或 Rust egress。** 还是向外写，但内容从可丢的遥测换成了用户正在等待的 token：生成过程中每有新输出，前端就能边收边显示，而不是等整段结束。触发点是 scheduler 每个 step 对活跃请求调用 `stream_output()`，再由 `_stream_output_generation()` 把本步结果送出去。`SchedulerOutputStreamer` 在初始化时选一个 `OutputSink`：默认走 Python detokenizer（把 token 解成文本），`--skip-tokenizer-init` 时走 tokenizer 路由，嵌了 Rust server 时走 Rust egress ring。Python 路径通过 `send_to_detokenizer` 这个 ZMQ socket 发 `BatchTokenIDOutput` 之类的帧，header 只发一次，之后发增量；Rust 路径则调 `rust_server.push_generation`，不再经过 Python detokenizer。教科书做法是先在 scheduler 里攒完整响应，最后一次性返回，或者让 scheduler 直接持有每个 HTTP/WebSocket 连接。团队把流式输出单独做成 sink，是为了让 detokenizer/Rust 前端负责解码和连接管理，scheduler 只负责产生 token；`defer_outputs` 还能把要晚点发的请求先扣住。文件：`python/sglang/srt/managers/scheduler_components/output_streamer.py`。

**填充格：CPU 卸载，不是事件级联。** 最后一条不再是队列或 socket，而是把 CPU 重活从 async runtime（异步运行时）上挪开；这个仓库没有通用进程内事件总线，所以我按题目要求用最重的非归类子系统填这一格，并标注它是“CPU 卸载”，不是事件级联。触发点是 router 收到请求后要做聊天模板渲染、tokenize、或者大 body 的 JSON 解析/重建，这些活会在一个 poll 里占住 tokio worker。`off_worker::run` 在多线程 tokio runtime 上用 `tokio::task::block_in_place`，先把当前 worker 的 async 职责交给别的线程，再执行阻塞工作；current-thread runtime、runtime 外、或已经在 blocking pool 上时就直接内联跑。`run_for_body` 还设了 `MIN_OFFLOAD_BODY_BYTES = 256 * 1024`，小于这个 body 的 JSON 解析直接内联，因为一次线程交接要几十微秒，比解析小 JSON 还贵。教科书做法是对所有 CPU 活都 `spawn_blocking`，或者干脆在 async worker 里做完。团队选 `block_in_place` 是因为它能在借用数据上工作，调用方签名不用改成 `'static`；阈值则避免小请求为交接付固定成本。文件：`sgl-router/src/off_worker.rs`。

定时任务天然在进程外，所以画在框外；这份源码没有数据库节点，外部边界主要是 ZMQ 订阅者、前端和 GitHub API。

```mermaid
flowchart LR
  subgraph P["SGLang 进程"]
    R["请求进入<br/>Router / Scheduler"]
    BG["后台作业<br/>D2H copy worker"]
    OUT["出站事件<br/>KV metrics/events"]
    RT["实时连接<br/>Output streamer"]
    SIDE["填充格：CPU 卸载<br/>Rust off_worker"]
    R --> BG
    BG -. "HostCopyDone" .-> R
    R --> OUT
    R --> RT
    R --> SIDE
  end

  SCH["定时任务<br/>GitHub Actions cron"]:::ext
  API["GitHub Actions API"]:::ext
  SUB["KV/指标订阅者<br/>ZMQ"]:::ext
  FE["Detokenizer / Rust 前端"]:::ext

  SCH --> API
  OUT --> SUB
  RT --> FE

  classDef ext fill:#f7f7f7,stroke:#666,stroke-dasharray: 4 2;
```

## 2. Read each background job as a state machine

## 背景任务：从最简单到最复杂

**Job 1 — 把重 CPU 活从 async runtime 上挪开。** 对用户来说，它保证聊天模板渲染、tokenize、JSON 重建这类慢活不会把整个 router 卡住：一个请求在算，其他请求仍然能被 accept、回 h2 PING、继续推流。代码在 `sgl-router/src/off_worker.rs`，由 HTTP 请求处理路径 inline 调用；只有当前是 multi-thread tokio runtime 时才 offload。  
**States:** 判断 runtime 类型 → `block_in_place(work)` 或直接 `work()` → 返回。状态数 2。  
**Failure mode:** `work` 的 panic/Err 原样抛给调用者，没有重试、没有后台线程；它只负责“别堵 runtime”，不负责业务恢复。

```rust
pub(crate) fn run<R>(work: impl FnOnce() -> R) -> R {
    match Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(work)
        }
        _ => work(),
    }
}

pub(crate) const MIN_OFFLOAD_BODY_BYTES: usize = 256 * 1024;

pub(crate) fn run_for_body<R>(len: usize, work: impl FnOnce() -> R) -> R {
    if len >= MIN_OFFLOAD_BODY_BYTES {
        run(work)
    } else {
        work()
    }
}
```

这个片段就是整个 job 的状态转移：multi-thread runtime 交给 blocking handoff，否则原地执行。

---

从 Job 1 的“无状态二选一”往前走一步，这里开始有 enabled/disabled 和可丢弃的辅助数据。

**Job 2 — 把 KV cache 的指标和事件发出去。** 对运维来说，它让调度器把“现在有多少请求、缓存用了多少、前缀命中率多少、哪些 KV block 变了”送给监控或事件消费者，同时明确不让辅助遥测拖慢推理。代码在 `python/sglang/srt/managers/scheduler_components/kv_events_publisher.py`，由 scheduler 初始化时根据 `kv_events_config` 决定是否启用，之后在调度循环里 inline 调用 `emit_kv_metrics()` / `publish_kv_events()`。  
**States:** `disabled` → `enabled`（创建 publisher）→ 每个 tick 的 `metrics-sent` 或 `metrics-dropped`，有事件时再 `event-batch-published`。状态数 3 左右。  
**Failure mode:** metrics 用 `zmq.NOBLOCK`，对端不可用或队列满就丢这一拍，并且只警告一次；事件发布在片段里没有兜底，异常会冒泡给 scheduler。  
**Recovery:** 指标下一拍自然重试，丢的是辅助数据，不影响主流程。

```python
def emit_kv_metrics(self):
    if not self.enable_kv_cache_events:
        return

    kv_metrics = KvMetrics()
    kv_metrics.request_active_slots = self.get_stats().num_running_reqs.total
    kv_metrics.request_total_slots = self.max_running_requests
    # ... fill other fields ...

    if not self.send_metrics_from_scheduler.closed:
        try:
            sock_send(
                self.send_metrics_from_scheduler, kv_metrics, flags=zmq.NOBLOCK
            )
        except zmq.Again:
            if not self.metrics_drop_warned:
                logger.warning(
                    "KV metrics receiver unavailable or queue full; dropping auxiliary metrics"
                )
                self.metrics_drop_warned = True

def publish_kv_events(self):
    if not self.enable_kv_cache_events:
        return

    events = self.tree_cache.take_events()
    if events:
        batch = KVEventBatch(ts=time.time(), events=events)
        self.kv_event_publisher.publish(batch)
```

这个片段展示了“辅助指标可丢、KV 事件单独走 publisher”的分工，也展示了 `zmq.Again` 的恢复路径：不重试，等下一拍。

---

比 KV 发布更进一步，这个 job 有真正的后台线程和队列，失败必须回传给调用方，而不是悄悄丢掉。

**Job 3 — 在后台线程做 device-to-host 拷贝。** 对产品来说，它让 overlap scheduler 在 NVIDIA Confidential Computing 这类 `cudaMemcpyAsync` 实际会阻塞的机器上，仍然能继续 launch 下一步，而不是卡在拷贝上。代码在 `python/sglang/srt/managers/async_d2h_copy_worker.py`，构造时 boot 出 daemon 线程，`submit()` 由调度器 inline 调用，真正的拷贝在 `sglang-d2h-copy-worker` 线程里跑。  
**States:** `idle` 等队列 → 收到 `(src_ready, copy_fn, done)` → `src_ready.synchronize()` → 在私有 stream 上 `copy_fn()` → `d2h_copy_stream.synchronize()` → `done.set_done(error)` → 回到 `idle`；`shutdown()` 塞 `None` 后线程退出。状态数 5。  
**Failure mode:** 拷贝异常被捕获、记录，并通过 `HostCopyDone.error` 传给 `synchronize()`，后者抛 `RuntimeError`，消费方不会读到无效 host tensor；worker 本身不自杀，继续处理下一项。  
**Recovery:** 每个 `done` 无论成功失败都会 set，避免调用方永久挂起；shutdown 只做 bounded join。

```python
def submit(self, copy_fn: Callable[[], None]) -> HostCopyDone:
    src_ready = self.device_module.Event()
    src_ready.record()
    done = HostCopyDone()
    self._queue.put((src_ready, copy_fn, done))
    return done

def _loop(self):
    self.device_module.set_device(self._device_index)
    while True:
        item = self._queue.get()
        if item is None:
            return
        src_ready, copy_fn, done = item
        error = None
        try:
            src_ready.synchronize()
            with self.device_module.stream(self.d2h_copy_stream):
                copy_fn()
            self.d2h_copy_stream.synchronize()
        except Exception as e:
            logger.exception("AsyncD2HCopyWorker copy failed")
            error = e
        finally:
            done.set_done(error=error)
```

这个片段是 producer 入队和 worker 循环的完整配对：`submit()` 只记 readiness 和入队，`_loop()` 负责等待、拷贝、同步、回传错误。

---

最后这个 gate 把失败恢复推到网络轮询层：它要处理 API 抖动、限流、分页和超时，而不仅是单次函数调用。

**Job 4 — 在 CI 里等一组 job 跑完。** 对开发者来说，它把“下一阶段能不能开始”变成一个可轮询的 gate：等 base-a 的矩阵分片、等 reusable workflow 的 shard，全部完成才放行；带 `parallel-stages` 标签时直接放行以并行调度。代码在 `.github/actions/wait-for-jobs/action.yml`，由 workflow step 触发，内部通过 HTTP 轮询 GitHub Actions jobs API。  
**States:** `start` → `label-check`（可短路 success）→ `polling` → `fetch-jobs`（ETag 304 缓存 / 分页）→ `evaluate`（全完成 success、有失败 fail-fast、等更多 shard）→ `sleep` 回 `polling`，或者 `timeout` / `api-error-failure`。状态数 6+。  
**Failure mode:** 单次 API 失败只 warning，连续 3 次才失败；遇到 primary rate limit 会等到 `x-ratelimit-reset`；job 级 `if:` 导致矩阵只产出一个 skipped entry 时，会按 `expected_count` 补齐；超时可由 `fail-on-timeout` 决定失败还是 warning。  
**Recovery:** 下一轮 poll 重试，ETag 让无变化时免费；但 timeout 和真实 job failure 是终止状态。

```javascript
const { resolveCiLabels } = require(
  `${process.env.GITHUB_WORKSPACE}/.github/scripts/ci-labels.cjs`
);
const { parallelStages } = await resolveCiLabels(github, context);
if (parallelStages) {
  core.setOutput('result', 'success');
  return;
}

let lastEtag = '';
let lastJobs = null;

async function fetchJobs() {
  const params = { owner, repo, run_id, per_page: 100, headers: {} };
  if (lastEtag) params.headers['if-none-match'] = lastEtag;

  try {
    const response = await github.request(url, params);
    lastEtag = response.headers.etag || '';
    lastJobs = response.data.jobs;
    return { jobs: lastJobs, cached: false };
  } catch (err) {
    if (err.status === 304 && lastJobs) {
      return { jobs: lastJobs, cached: true };
    }
    throw err;
  }
}
```

这个片段展示两个关键状态：标签短路和带 ETag 的轮询取数；真正的重试、失败和超时状态在后续 poll loop 里。

---

没有展开的：`benchmark/**`、`scripts/lint/check_workflow_job_names.py`、`queue.h`、`stream_metrics.py` 是基准、工具或原语；`scheduler_components/output_streamer.py` 是每个 scheduler step 的 inline 输出组装，不是独立队列 job；AMD/XPU monitor workflow 是报告 fan-out 管道，不是单个状态机，所以这里只取其中可复用的 `wait-for-jobs` gate。

## 3. Trace one user action across the async lanes it fires

# 追踪：在聊天框里按下「发送」

这个代码库的中心是推理服务，所以最中心的一次用户动作不是下单，而是**一次聊天补全请求**：用户在 UI 里点发送，router 收下请求并很快返回一个流式的 HTTP 响应，而真正干活的几条异步 lane 在响应已经开始的几秒甚至几分钟里继续跑。下面这条链走的是 `sgl-router` → SGLang scheduler → 若干旁路线程/socket。

---

## 1. 一次请求的异步级联

- **t = +0 ms · 入口与解析**（`sgl-router/src/off_worker.rs` L37–43）。
  router 先把请求体拿到手，看一眼大小：小于 `MIN_OFFLOAD_BODY_BYTES`（256 KiB）的 body 直接在当前 tokio worker（异步运行时里负责轮询所有连接的那个线程）上解析 JSON。理由是「线程交接」本身要花几十微秒，比解析一个小 body 还贵——这是整条链上第一个「值不值得异步」的判断。

- **t = +1 ms · off-worker（CPU 密集）**（`sgl-router/src/off_worker.rs` L17–28）。
  chat template 渲染和 tokenize **一律**走 `run()`，不看 body 大小：多线程 runtime 上用 `tokio::task::block_in_place` 先把当前 worker 的异步职责交给别的线程，再在原地跑同步代码。这样即使模板写成了死循环，受害的也只是这一次渲染，别的连接的 accept、h2 PING、流式字节都还在动。

- **t = +2 ms · 调度器输出流**（`python/sglang/srt/managers/scheduler_components/output_streamer.py` L233–251）。
  scheduler 把请求并进 batch，跑完 prefill 后调用 `stream_output`，把第一批 token 帧通过 `send_to_detokenizer`（一个 zmq socket，进程间消息队列）推给 detokenizer。`defer_outputs` 为真的请求会在这里被过滤掉，留到工作完成后再统一释放。

- **t = +50 ms · D2H 提交**（`python/sglang/srt/managers/async_d2h_copy_worker.py` L68–77）。
  当 scheduler 需要把某一步的结果从显存搬回主机内存时，`submit()` 只做两件轻活：在**当前** stream 上 `record()` 一个 `src_ready` 事件（GPU 上的一个「到此为止」标记），把 `(event, copy_fn, done)` 塞进 `queue.Queue`，然后立刻返回一个 `HostCopyDone`。调用方拿到的不是数据，是一张取货凭证。

- **t = +200 ms · D2H 拷贝线程（daemon）**（`async_d2h_copy_worker.py` L79–99，凭证的 `synchronize()` 在 L30–36）。
  `sglang-d2h-copy-worker` 这个后台线程等到 `src_ready`，在**私有**的 `d2h_copy_stream` 上执行 `copy_fn`，并且只同步这条私有流。私有是关键：共享流上的 `synchronize()` 会把调用方之后排的活一起等掉，等于把刚解耦的两头又焊回去。无论成败都会 `done.set_done(error=...)`，失败时消费者在 `synchronize()` 处收到 `RuntimeError`，而不是读到一份无效的主机张量。

- **t = +210 ms · KV 事件 lane**（`python/sglang/srt/managers/scheduler_components/kv_events_publisher.py` L110–117）。
  每一步结束后 `publish_kv_events` 把 `tree_cache.take_events()` 抽干，打成一个带 `time.time()` 时间戳的 `KVEventBatch` 交给 publisher。它走独立 socket，所以哪怕下游消费者卡住，也传不回 scheduler 的主循环。

- **t = +210 ms · 辅助指标 lane（故意允许丢）**（`kv_events_publisher.py` L72–102）。
  同一拍里 `emit_kv_metrics` 组装一个 `KvMetrics`，用 `zmq.NOBLOCK` 发出去；收到 `zmq.Again` 就丢掉这一拍，只记一条 warning 并把 `metrics_drop_warned` 置真。注意这里的取舍和上一条正好相反——遥测可以缺样本，缓存事件不行，所以它们在代码里被拆成两条 lane，而不是一个「事件总线」。

- **t = +2 s · 收尾与 egress**（`output_streamer.py` L261 起，`release_detokenize_state` 在 L202–204）。
  detokenizer 持续把帧解码成文本流回客户端，直到终止帧落地；随后 `DetokenizeReleaseReq` 让 detokenizer 把该请求的状态清掉，一次请求在服务端的生命周期才真正结束。

- **t = +几分钟 · 事件的远端消费**（`kv_events_publisher.py` L104–108 描述的 `describe_local_source`）。
  第 6 步发出的 KV 事件流是给外部 cache-aware 路由和观测端消费的，用来更新「哪个前缀现在住在哪个 worker 上」的视图。等用户屏幕上的回答早就结束了，这些事件还在改变别人的路由决策。

---

## 2. 这条链暴露了什么

这条链上几乎没有「等」这个动作，取而代之的是**每个边界都明确规定了谁可以让步、谁不可以**。D2H 那条 lane 用一条私有流加一次线程交接，把在 Confidential Computing 下会同步阻塞的 `cudaMemcpyAsync` 从调度器的时间线上摘了出去；KV 事件和指标被拆成两条 socket，是因为它们的正确性要求根本不同——一个不能丢，一个可以丢。

更值得注意的是：每一处解耦都附了一个**私有化约束**（私有 stream、`NOBLOCK`、CUDA event 而不是 stream wait），少任何一个，解耦都会从后门被重新焊回去。这也解释了为什么这些模块的 docstring 写得比实现还长——真正要维护的不是代码，是这些不变量。

---

## 3. 同一套机制的其他触发方式

**用户上传一段超长对话历史或一张大图，body 一次跨过 256 KiB。**
对产品的意义是「大请求不该拖慢小请求」，而这由 `run_for_body` 的一个 if 决定：小 body 内联解析，大 body 走 `block_in_place`（`off_worker.rs` L30–43）。有意思的是渲染和 tokenize 的线程归属完全没变——它们本来就不看大小，永远 offload；变的只是解析/重建这一段。

换一个触发源：不再是人点发送，而是一个 PR 被打上 `run-ci` 标签，让 CI 监控工作流从 webhook 里醒来。
此时 `fetch-actions-data` 只扫 0.34 小时窗口做一次冒烟，把 `actions-job-snapshot.json` 作为 artifact（GitHub Actions 里跨 job 传文件的机制）上传；`parse-workflows` 用 `yq` 解析出 job 名；随后 `pr-ci-reports` 以 matrix 展开成 N 个并行 job，每个都重新下载同一份 artifact 再渲染报告（`.github/workflows/amd-ci-job-monitor.yml`）。和主链的差别在交接媒介：这里是 artifact，不是 socket。

再换一个触发源：没有人操作，UTC 零点 cron 自己醒。
同一个 workflow 走 `on.schedule` 分支，窗口从 20 分钟变成完整 24 小时，跑完 PR / nightly / disagg 三组 matrix 之后，`nightly-xpu-status-dashboard` 需要 `[fetch-actions-data, nightly-reports]` 全部到齐，读 JSON 快照算成功率、按 90/70 阈值分档、用 shields.io badge 写进 `$GITHUB_STEP_SUMMARY`（`.github/workflows/xpu-ci-job-monitor.yml`）。和上一条正好相反——那一次是 fan-out，这一次是 fan-in，前面所有分支在这里汇合。

最后一个触发源是关停：没有新请求，只有一个停止信号。
`AsyncD2HCopyWorker.shutdown()` 往队列里放一个 `None` 哨兵，`_loop` 读到就 `return`；`join(timeout=2.0)` 是**有界**等待，因为它是 daemon 线程，即使队列没排空也不会拖住进程退出（`async_d2h_copy_worker.py` L101–106）。这提醒我们前面所有「不阻塞调用方」的设计都有一个出口条件，而出口本身也不能阻塞。
