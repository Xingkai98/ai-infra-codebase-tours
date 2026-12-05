# 异步队列、后台任务与事件 — PyTorch

> Lens：`ch11-queues-jobs-events` · 模型 `deepseek-flash` · 2026-12-06
> 选读文件：20 个（torch/csrc/profiler/kineto/libkineto/src/RocmStreamQueue.h, torch/_streambase.py, .github/ISSUE_TEMPLATE/disable-ci-jobs.md, .github/scripts/get_workflow_job_id.py, .github/workflows/job-filter.yml, .github/workflows/scheduled-rocm-mi200.yml, .github/workflows/scheduled-rocm-mi300.yml, c10/core/Event.h…）

## 1. Ask the LLM to map the async architecture

## 1. 架构选择

**把异步下沉到 stream/event，而不是应用层队列。** 这套代码没有 Redis/Celery 式的中心队列；host 只把 kernel、copy、free、event record 排进设备 stream，真正执行由 GPU 驱动和硬件队列决定。`c10::Stream` 把 CUDA/HIP/SYCL 统一成后端无关的值对象，当前 stream 按线程本地保存、每设备每优先级一个池子；只有 CI 的 ROCm 回归用 GitHub Actions cron 做真正的时间触发。

## 2. 五条异步 lane

**后台作业 — GPU stream 池，不是 Redis worker。** 这里的“后台”指 host 调用返回后，GPU 仍在自己的队列里继续跑；用户看到的是算子/拷贝已经提交，但结果要等 stream 排到。stream 可以理解成 GPU 的一条传送带：同一条带上的任务按顺序执行，不同带可以并行。触发点是一次 kernel launch、memcpy 或 memset 被 enqueue 到当前 stream，真正干活的是设备驱动和硬件队列。代码用 `c10::Stream` 做后端无关的值对象，CUDA 侧 `CUDAStream::getStreamFromPool()` 从每个设备、每个优先级各 32 条 stream 的池子里轮询取一条，XPU 侧用 `XPUStream::getStreamFromPool()` 管 SYCL queue，当前 stream 按线程本地保存。教科书做法是每次操作后 `cudaDeviceSynchronize()`，或者起一个中心 CPU worker 队列；前者会把并行度压成串行，后者要多一套进程、部署和日志，而 stream 池把“创建/销毁原生句柄”的成本摊掉。ROCm/HIP 的 stream 还做了懒初始化，native stream 故意不销毁，避免 CUDA runtime 先退出导致析构崩溃。对应文件：`c10/core/Stream.h`、`c10/core/Stream.cpp`、`c10/cuda/CUDAStream.h`、`c10/cuda/CUDAStream.cpp`、`c10/xpu/XPUStream.h`、`c10/xpu/XPUStream.cpp`。

**定时任务 — GitHub Actions cron。** 从设备队列切到仓库基础设施，触发者从一次 kernel launch 变成时钟：ROCm MI200/MI300 的回归任务每 3 小时自动跑一次。这里用 GitHub Actions 原生的 `on.schedule.cron`（cron 就是定时器，如 `0 0,3,6,9,12,15,18,21 * * *`）和 `workflow_dispatch` 手动入口，然后通过 `uses: ./.github/workflows/...` 扇出到可复用的 ROCm 测试 workflow，并 `secrets: inherit` 传凭据。教科书替代是外部 Jenkins/cron 服务或自建调度器；这里没有采用，因为 GitHub 已经提供触发器、权限（`id-token`、`actions`）和运行记录，不需要再养一套调度基础设施。CI 里另有 `job-filter.yml` 做 `workflow_call` 的作业名过滤，`get_workflow_job_id.py` 做带退避的 GitHub API 查询，但它们是控制面辅助，不是 cron 本身。对应文件：`.github/workflows/scheduled-rocm-mi200.yml`、`.github/workflows/scheduled-rocm-mi300.yml`、`.github/workflows/job-filter.yml`、`.github/scripts/get_workflow_job_id.py`。

**出站 webhook — 空；替代为 GPU 异步内存回收。** 这个代码库里没有向第三方 URL 发 HTTP 通知的 webhook，所以按说明把最重且不属于其他 lane 的异步子系统放进来：`CUDAMallocAsyncAllocator`。它管的是“释放”这件事：`freeAsync()` 不一定要在 host 上同步等 `cudaFree`，而是把 `cudaFreeAsync` 排进创建该指针的 stream；如果这块内存被多个 stream 用过，就用 `sync_raw()` 建临时 event，把创建 stream 和所有 recorded stream 都汇到一个 dummy unifying free stream，再在那个 stream 上异步释放。教科书替代是直接同步 `cudaFree` 或只用默认 caching allocator；前者会阻塞 host 并打断流水线，后者在 graph capture 下很难安全处理跨 stream 释放。这里还专门处理 CUDA graph capture：未捕获的指针在 capture 期间不立即释放，记到 `ungraphed_ptrs_defer_free_until_no_capture`，等 capture 结束再处理；capture 中的 free stream 也要在结束前重新 join，避免悬空节点。代价是 `general_mutex`、`ptr_info` 和一堆 capture 状态要一起维护。对应文件：`c10/cuda/CUDAMallocAsyncAllocator.cpp`。

**实时连接 — 空；替代为异步 trace 的 stream 对齐。** 这里没有 WebSocket/SSE 这类长连接，只有 profiler 采完数据后做一次“事后对账”：把 async 行和 runtime 的 kernel/copy/memset 行按 correlation id 对上，补回逻辑 stream。`RocmStreamQueue.h` 里的 `backfillAsyncStreams()` 先建 `streamByCorrelation`，再对没有 correlation 的行用 HSA queue 做 fallback；queue 有歧义就跳过，最后把原始 HIP stream 指针重映射成每设备的小整数索引，避免 UI 把 64 位地址当成 tid 显示错。`classifyRuntimeInternalDispatches()` 还会把实现 HIP memset/memcpy 的 GPU dispatch 标成内部调用，并处理一次 copy/fill 被拆成多行的情况。教科书替代是在采集时就带上 stream id，或者把 trace 实时推给前端；这里没这么做，因为 runtime 记录有时缺 stream/queue，且 split/ambiguous 情况需要批量消歧，事后处理更稳。对应文件：`torch/csrc/profiler/kineto/libkineto/src/RocmStreamQueue.h`。

**副作用级联 — 进程内 Event/stream 依赖。** 最后从观测后处理切到依赖传播：一个 `record()` 把 event 放进 stream 的工作队列，别的 stream 调 `block()`/`wait()` 时就会停下来等这个 event，像是在 GPU 队列之间传递信号灯。`c10::Event` 是后端无关的可移动、不可拷贝、非线程安全事件；它按 CUDA/HIP 的语义做版本化：event 被重新 record 会产生新版本，早先的 wait 只等它调用时看到的那个旧版本，`query()` 只看最新版本。CUDA 侧 `CUDAEvent::record()` 走 `cudaEventRecordWithFlags`，`block()` 走 `cudaStreamWaitEvent`，还支持 `cudaEventExternal` 给 graph capture 用；XPU 侧 `XPUEvent` 用 SYCL event、`ext_oneapi_submit_barrier` 或 `enqueue_wait_event` 实现同样的等待。教科书替代是 host 端 `synchronize()` 或轮询，或者应用层 pub/sub 事件总线；host 阻塞会把 CPU 也拖住，pub/sub 又表达不了设备侧的顺序依赖，所以这里直接用 event 让设备自己排队。对应文件：`c10/core/Event.h`、`c10/core/Stream.h`、`c10/cuda/CUDAEvent.h`、`c10/xpu/XPUEvent.h`。

## 3. Mermaid 架构图

没有数据库和第三方 webhook/长连接；外部依赖换成 GPU runtime、CUDA memory pool、GitHub Actions 和 profiler 数据。

```mermaid
flowchart LR
  subgraph P["PyTorch 异步层（进程内 lane 节点 + CI 控制面）"]
    Req["请求入口<br/>launch / free / event"]
    BG["Background jobs<br/>GPU stream pool"]
    SCHED["Scheduled tasks<br/>CI cron"]
    OUT["替代 outbound<br/>async 内存回收"]
    RT["替代 real-time<br/>trace stream 对齐"]
    EV["Side-effect<br/>Event record/block"]
  end

  GPU["GPU 驱动 / 硬件队列"]
  GH["GitHub Actions"]
  POOL["CUDA memory pool"]
  PROF["ROCm / Kineto profiler 数据"]

  Req --> BG
  BG -->|submit| GPU
  GH -->|cron| SCHED
  Req --> OUT
  OUT -->|cudaFreeAsync| POOL
  PROF -->|rows| RT
  Req --> EV
  BG -->|record| EV
  EV -->|wait/block| BG
```

## 2. Read each background job as a state machine

下面只把“有独立触发、生命周期和恢复故事”的后台路径当作 job；纯库原语或默认同步路径不单列。顺序按状态数和失败路径从简单到复杂。

**Job 1 — 定时跑 ROCm GPU 回归。** 它让 AMD MI200/MI300 的默认、分布式和 Inductor 测试每 3 小时自动跑一遍，用户还没碰到问题前就能发现回归。代码在 `.github/workflows/scheduled-rocm-mi200.yml` 和结构相同的 `.github/workflows/scheduled-rocm-mi300.yml`，由 `cron` 和手动 `workflow_dispatch` 触发；父 workflow 只负责 fan-out 到三个 reusable workflow。  
**States:** 定时触发 → 父 workflow 排队 → `default` / `distributed` / `inductor` 三个子 workflow 并行运行 → 成功或失败；没有额外状态。  
**Failure mode:** 子 workflow 失败就把这次 scheduled run 标红，不自动重试；下一轮 3 小时后的 cron 覆盖。非 `pytorch` 仓库会被 `github.repository_owner == 'pytorch'` 直接跳过。

```yaml
on:
  schedule:
    - cron: 0 0,3,6,9,12,15,18,21 * * * # every 3 hours
  workflow_dispatch:

jobs:
  default:
    if: github.repository_owner == 'pytorch'
    uses: ./.github/workflows/rocm-mi200.yml
    secrets: inherit

  distributed:
    if: github.repository_owner == 'pytorch'
    uses: ./.github/workflows/periodic-rocm-mi200.yml
    secrets: inherit

  inductor:
    if: github.repository_owner == 'pytorch'
    uses: ./.github/workflows/inductor-rocm-mi200.yml
    secrets: inherit
```

这段只展示父 workflow 的 cron 入口和三个子 workflow 的 fan-out；真正的测试逻辑在 `uses:` 指向的 reusable workflow 里。

**Job 2 — 给 CI 当前 job 找回 id 和名字。** 它让 CI 页面和后续脚本知道“我现在跑的是哪个 job”，避免只有 `GITHUB_JOB` 这种不唯一的 yaml id。代码在 `.github/scripts/get_workflow_job_id.py`，由 CI step 内联调用，并通过 HTTP 访问 GitHub API。  
**States:** 解析参数 → 有 `CHECK_RUN_ID` 就直接取 job → 取名字失败则退回 runner 搜索 → 分页拉 workflow run 的 jobs → 按 `started_at` 倒序 → 用 `RUNNER_NAME` 匹配 → 写 `GITHUB_OUTPUT`；异常时打印 fallback。  
**Failure mode:** `fetch_url` 对 HTTP 错误做重试，403/429 会尊重 `Retry-After`；但 `X-RateLimit-Remaining: 0` 时不再重试，避免烧共享配额。最终 `main` 捕获异常并打印 `workflow-${run_id}`，step 不因拿不到 job name 而硬失败，代价是 CI 元数据不完整。

```python
def retry_delay(
    status_code: int, response_headers: Message, backoff_timeout: float
) -> float:
    if status_code not in (403, 429):
        return backoff_timeout
    retry_after = response_headers.get("Retry-After", "").strip()
    if retry_after.isdecimal():
        return max(backoff_timeout, float(retry_after))
    return backoff_timeout

def find_job_id_name(args: Any) -> tuple[str, str]:
    ...
    if check_run_id := os.environ.get("CHECK_RUN_ID"):
        try:
            url = f"{PYTORCH_GITHUB_API}/actions/jobs/{check_run_id}"
            job = fetch_url(url, headers=REQUEST_HEADERS, reader=json.load)
            return (job["id"], job["name"])
        except Exception as e:
            print(f"Failed to get job {check_run_id}: {e!r}", file=sys.stderr)

    url = f"{PYTORCH_GITHUB_API}/actions/runs/{args.workflow_run_id}/jobs?per_page=100"
    jobs = fetch_jobs(url, REQUEST_HEADERS)
    jobs.sort(key=operator.itemgetter("started_at"), reverse=True)
    for job in jobs:
        if job["runner_name"] == args.runner_name:
            return (job["id"], job["name"])
    raise RuntimeError(f"Can't find job id for runner {args.runner_name}")
```

这段是“先直取、再分页搜索、最后软着陆”的主路径；`retry_delay` 是它唯一的外部失败退避策略。

**Job 3 — 给 ROCm profiler 的异步行补 stream。** 它让 profiler 时间线把 kernel/copy/memset 这些异步操作放到正确的 stream 轨道上，并避免把 64 位 HIP stream 指针当 tid 显示成巨大数字。代码在 `torch/csrc/profiler/kineto/libkineto/src/RocmStreamQueue.h`，由 profiler 后处理内联/offload 调用，不是 cron。  
**States:** 收集 runtime 行的 correlation→stream 映射 → 用 correlation 回填 async 行 → 用 HSA queue 做 fallback → 标记并跳过 ambiguous queue → 把 raw stream 或 queue key 重映射成小的 per-device index。  
**Failure mode:** 这里基本不抛异常，而是降级：没有 correlation 就提前返回；同一 queue 映射到多个 stream 就标成 ambiguous 并跳过；仍无 stream 时用高位标记的 queue id 兜底，避免显示冲突。

```cpp
  std::unordered_map<uint64_t, uint64_t> streamByQueue;
  std::unordered_set<uint64_t> ambiguousQueues;
  for (const auto* item : rows) {
    if (item->type != ROCTRACER_ACTIVITY_ASYNC) {
      continue;
    }
    const auto* async = reinterpret_cast<const rocprofAsyncRow*>(item);
    if (!isAsyncOp(*async) || async->stream == 0 || async->queue == 0) {
      continue;
    }
    if (ambiguousQueues.count(async->queue) > 0) {
      continue;
    }
    const auto [it, inserted] =
        streamByQueue.emplace(async->queue, async->stream);
    if (!inserted && it->second != async->stream) {
      streamByQueue.erase(it);
      ambiguousQueues.insert(async->queue);
    }
  }
  for (auto* item : rows) {
    if (item->type != ROCTRACER_ACTIVITY_ASYNC) {
      continue;
    }
    auto* async = reinterpret_cast<rocprofAsyncRow*>(item);
    if (!isAsyncOp(*async) || async->stream != 0) {
      continue;
    }
    const auto it = streamByQueue.find(async->queue);
    if (it != streamByQueue.end()) {
      async->stream = it->second;
    }
  }
```

这段展示 queue fallback 的核心：先建立无歧义的 queue→stream 表，再只给仍然缺 stream 的 async 行补值。

**Job 4 — 异步释放 CUDA 显存，并绕开 graph capture 的非法 free。** 它让 tensor 析构时不阻塞主机，把 `cudaFreeAsync` 排到正确的 CUDA stream；多 stream 使用时用 dummy unifying stream 等到所有 usage stream 都完成；CUDA graph capture 期间则避免对未捕获分配直接 free。代码在 `c10/cuda/CUDAMallocAsyncAllocator.cpp`，由 allocator/tensor 析构内联调用，free 动作异步落到 CUDA stream，属于 offload。  
**States:** 指针已跟踪 → `freeAsync` 拿 `general_mutex` → capture 中且未 captured 就警告并延迟 → 单 stream 直接在 creation stream 上 `cudaFreeAsync` → 多 stream 先让 dummy stream 等所有 recorded stream，再在 dummy stream 上 free → 减 `pytorch_used_bytes` → `ptr_info.erase`。  
**Failure mode:** `C10_CUDA_CHECK` 会在 `cudaFreeAsync`、event record/wait 等失败时抛异常；`TORCH_INTERNAL_ASSERT` 会抓住“指针不在 `ptr_info`”的内部错误。graph capture 的恢复故事是延迟：按文件里的 Note，未捕获分配被记到 `ungraphed_ptrs_defer_free_until_no_capture`，等 `notifyCaptureEnded` 再清账；capture 期间用过的 free stream 也会被记下来，结束前重新 join，避免悬空 free 节点。

```cpp
inline void free_impl(PtrInfo::iterator& it) {
  const auto& recorded_streams = it->second.recorded_streams;
  const auto& creation_stream = it->second.creation_stream;
  CUDAGuard g(creation_stream.device);

  if (recorded_streams.empty()) {
    C10_CUDA_CHECK(cudaFreeAsync(it->first, creation_stream.stream));
    if (capture_underway) [[unlikely]] {
      capture_free_streams.insert(creation_stream);
    }
  } else {
    auto dummy_unifying_free_stream =
        dummy_unifying_free_streams[creation_stream.device];
    sync_raw(creation_stream.stream, dummy_unifying_free_stream.stream);
    for (const auto& recorded_stream : recorded_streams) {
      CUDAGuard g_usage(recorded_stream.device);
      sync_raw(recorded_stream.stream, dummy_unifying_free_stream.stream);
    }
    C10_CUDA_CHECK(cudaFreeAsync(it->first, dummy_unifying_free_stream.stream));
    if (capture_underway) [[unlikely]] {
      capture_free_streams.emplace(
          dummy_unifying_free_stream.stream, dummy_unifying_free_stream.device);
    }
  }

  pytorch_used_bytes[creation_stream.device] -= it->second.size;
  ptr_info.erase(it);
}
```

这段是 worker body：单 stream 直接 free，多 stream 先用 dummy stream 建依赖再 free；`freeAsync` 在调用它之前已经拿锁并做完 capture 检查。

未单列的 `CUDAStream` / `XPUStream` 池、`CUDAEvent` / `XPUEvent` 的 `record` / `block`、`IStreamAdapter` 等更像底层原语或默认同步路径，没有独立的调度-恢复生命周期，按题意当噪声跳过；`RocmStreamQueue.h` 里的 `classifyRuntimeInternalDispatches` 是同一个 profiler 后处理的另一个 pass，没有再拆成独立 job。

## 3. Trace one user action across the async lanes it fires

这份代码库里没有网店；最能体现「一次动作扇出到多条异步车道」的，是用户调用一个 GPU 算子（例如 `x.add_(1)`）——Python 侧几微秒就返回，真正的执行、依赖、回收和归并都发生在后面几条车道上。

- **t = +0 ms — 派发与当前流解析**（`c10/cuda/CUDAStream.cpp` L239–L280、L300–L360）。用户的 `x.add_(1)` 进入 ATen 后立刻返回，CPU 不等 GPU；运行时做的第一件事是把 `c10::Stream` 翻译成原生 `cudaStream_t`。若是进程内第一次调用，`initCUDAStreamsOnce()` 会惰性建立 thread-local 的 current-stream 表和全局流池状态。

- **t = +1 ms — 流池取号**（`c10/cuda/CUDAStream.cpp` L380–L430）。如果这次调用被放在用户显式指定的 side stream 上，`getStreamFromPool()` 以 round-robin 从 32 个槽位里取一条；第 33 次请求会复用第 1 条，因此两者的 kernel 只能串行。在 ROCm 上 `initSingleStream()` 由 `call_once` 包住，原生 HIP 流要到第一次被真正使用时才创建。

- **t = +2 ms — 事件记录**（`c10/cuda/CUDAEvent.h` L150–L205）。`torch.cuda.Event.record()` 会把事件版本号加一，并向流里插入一条 `cudaEventRecordWithFlags`——它只是一个标记，不是屏障。同时 `trace_gpu_event_record` 钩子被触发，让 Python 侧的追踪器看到同一条边。

- **t = +3 ms — 跨流等待**（`c10/cuda/CUDAEvent.h` L207–L245）。另一条流调用 `wait_event` 时只执行 `cudaStreamWaitEvent` 就返回，CPU 不阻塞；GPU 真正走到这个标记处才会停下。整个模型里，`record`/`block` 这一对是唯一能让两条流产生先后关系的机制。

- **t = +4 ms — 异步分配器回收临时张量**（`c10/cuda/CUDAMallocAsyncAllocator.cpp` L160–L300）。这次调用产生的临时 tensor 开始析构时，`freeAsync()`/`free_impl()` 调用 `cudaFreeAsync` 把内存还给池子。若该指针被多条流用过，`free_impl` 会用 `sync_raw()`（内部是 event 的 create/record/wait/destroy）把各条流接到一条 dummy 的「统一释放流」上，再在那里释放，从而避免一条流误等另一条流。

- **t = +50 ms — 主机侧完成查询**（`c10/core/Stream.cpp` L8–L22）。主机唯一能知道 GPU 是否干完的方式是轮询 `query()` 或阻塞 `synchronize()`；`CUDAStream::query()` 把 `cudaErrorNotReady` 映射成 `false`，所以轮询很便宜、也不会抛错。绝大多数用户代码根本不会走到这里，这也是「异步」在体验上的含义：操作符返回时，工作可能还没开始。

- **t = +2 s — 事后归并 / profiler**（`torch/csrc/profiler/kineto/libkineto/src/RocmStreamQueue.h` L50–L150、L200–L270）。profiler 收到的是两张互不相干的表：HIP runtime API 行和 async GPU 行；`backfillAsyncStreams` 用 correlation id 把 runtime 行的流 id 抄到 kernel/copy/memset 行上，找不到时退回 HSA queue id，最后再重映射成小的 per-device 索引以便显示。`classifyRuntimeInternalDispatches` 则把内部 fill/copy kernel 重新标记成用户实际调用的 `memset`/`memcpy`，与 CUPTI 语义对齐。

**这条 trace 揭示了什么。** 整条链上没有任何一步是 CPU 在等 GPU：每个函数都只是把一条命令塞进某个队列后立刻返回，真正让两条流产生先后的只有 event 的 record/block 这一对。更关键的是，事后还原因果的 profiler 和负责回收的 allocator 用的是同一招——用 correlation id 或 event 把两张互不相干的表拼起来，这和 CI 里用空格分隔的字符串把 dispatch 和具体 job 对上，是同一种「携带标识的异步」。换句话说，这个代码库把异步拆成了三件独立的事：排队（stream）、占位（event、allocator pool）、事后对账（profiler、CI outputs），任何一环丢了标识，整条链就断了。

**变体一：定时任务自己醒来。** 凌晨三点，没人点任何按钮，CI 替团队跑 ROCm 回归。`scheduled-rocm-mi200.yml` 的 `on.schedule.cron` 每三小时触发一次，把 `default`/`distributed`/`inductor` 三个 job 交给 reusable workflow；`job-filter.yml` 再把 `jobs-to-include` 加工成两侧带空格的字符串，供下游 `contains()` 做子串匹配。runner 上的 `get_workflow_job_id.py` 用 `RUNNER_NAME` 反查 job id，遇到 403/429 会读 `Retry-After` 再退避重试。

**变体二：用户主动开一条 side stream 做 fork/join。** 用户想要「拷贝和计算重叠」，于是 `with torch.cuda.stream(s):` 从池里取一条流，让主流的 event 被 `record`、`s` 去 `block`，两条流在 GPU 上汇合。对用户来说，这只是几毫秒的重叠；对运行时来说，这是 event 机制最典型的一次跨流握手。

**变体三：用户把一整段执行录成 CUDA graph。** 用户想要重放时几乎零 CPU 开销，于是 `with torch.cuda.graph(g):` 开始捕获；此时 `capture_underway` 为真，`CUDAMallocAsyncAllocator` 会把未捕获指针的 `cudaFreeAsync` 推迟到 `notifyCaptureEnded`，event 也切到 `cudaEventRecordExternal`/`cudaEventWaitExternal`（ROCm 7.0+）。捕获窗口把「流」这个异步边界替换成了「图」这个更大的边界。

**变体四：外部库把一条已存在的队列递进来。** 用户接入自定义通信库时，`getStreamFromExternal` 要求传入的 `sycl::queue*` 是 in-order、且与本进程同 context，然后把指针本身直接塞进 `StreamId`（末位为 0 表示 external）。之后 `XPUStream::queue()` 用 `reinterpret_cast` 把指针取回来——异步的「所有权」在这里从 PyTorch 让渡给了外部库。
