# 异步队列、后台任务与事件 — llama.cpp

> Lens：`ch11-queues-jobs-events` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：20 个（ui/apps/chat/src/lib/utils/async-queue.ts, tools/server/server-models-sched.cpp, tools/server/server-models-sched.h, tools/server/server-queue.cpp, tools/server/server-queue.h, tools/server/server-slot-sched.cpp, tools/server/server-slot-sched.h, tools/server/server-stream.cpp…）

## 1. Ask the LLM to map the async architecture

**按“谁拥有状态”拆，而不是上一套通用 job runner。** llama-server 的异步层没有 Redis/Celery 式外部队列，而是把任务、结果、模型生命周期、流式会话分别放在几个进程内结构里：`server_queue` 用 `deque` + 条件变量串行推进任务，`server_response` 用等待集合把结果送回请求，router 侧 `server_models_sched` 自己管模型加载、驱逐和测量子进程。不寻常的是，连“可恢复 SSE 流”和“等模型测量结果”都用同一套 `mutex`/`condition_variable` 手写；底层 Hexagon 的 DMA/HMX/work-queue 只是计算内核硬件调度，不属于这五条业务 lane。

**Background jobs — 进程内 `server_task` 队列。** 用户提交一次补全或嵌入请求后，HTTP 线程不会直接跑推理，而是把任务丢进队列，自己等结果；这让慢推理和 HTTP 生命周期解耦，取消、延迟、批量结果都能按任务 id 管理。实现上 `server_queue::post()` 把 `server_task` 放进 `deque`，`start_loop()` 的 `process_new_tasks()` 逐个取任务，`callback_update_slots()` 推进推理，`server_response_reader::next()` 再从结果条件变量里取回。队列还分 `queue_tasks_deferred` 和 yielding 时被拒绝的 `queue_tasks_unhandled`，说明它不只是 FIFO，而是带槽位约束的调度器。教科书替代是外部 worker 队列（如 Redis + worker）或一线程一请求；团队没走，因为 llama 的 slot/KV cache 是有状态共享资源，必须在一个主循环里串行接触。这样做的代价是主循环成为吞吐瓶颈，但换来确定的状态顺序。Files: `tools/server/server-queue.cpp`, `tools/server/server-queue.h`, `tools/server/server-task.h`.

**Scheduled tasks — 流会话 TTL GC。** 触发从“请求入队”换成“时间到期”，用户侧的收益是断线聊天不会永久占内存。`stream_session_manager` 起一个 `gc_thread`，每 60 秒 `wait_for` 一次，把 `completed_at()` 超过 300 秒的会话从 `conversation_id -> session` 表里清掉；关闭时 `stop_gc()` 会 join 线程并 finalize 所有活会话，避免 reader 挂死。它只做清理，不触发新生成，所以触发面很窄。教科书替代是外部 cron 或 Redis TTL；团队没走，因为这些 `shared_ptr` 会话和 HTTP reader 都在同一进程，外部定时器还要跨进程发 cancel，反而不如进程内条件变量直接。代价是每个进程各自扫表，但省掉一个调度服务。Files: `tools/server/server-stream.cpp`, `tools/server/server-stream.h`.

**Outbound webhooks — 空 lane，替代为模型测量子进程调度。** 方向从进程内清理变成进程外测量：这条 lane 没有 webhook，按规则用最重的非其他类子系统——router 的模型内存测量与 LRU 驱逐来填。用户侧看到的是“换模型/多模型”时请求会排队等一会儿，而不是把显存打爆；router 先 `join()` 同一模型的等待者，`try_claim()` 拿到加载权，`make_room()` 再 `enqueue_measure()` 并等子进程回报内存。实现用 `measure_queue`、`measure_proc`、`server_subproc` 和 `models.cv`，测量结果通过 `handle_measured()`/`calibrate()` 回填每设备可用量，再按 LRU 卸载空闲实例。教科书替代是同步加载并让 OOM 兜底，或只信静态 `--models-max`；团队没走，因为 GPU 空闲量会变，且同一模型多个请求应共享一次加载。Files: `tools/server/server-models-sched.cpp`, `tools/server/server-models-sched.h`.

**Real-time connections — 可恢复 SSE 流会话。** 目的地从模型实例换成浏览器连接：生成结果不再只回当前 HTTP 响应，而是先写进可重放的流会话。`/v1/stream/*` 用 `conversation_id` 找 `stream_session`，producer 通过 `stream_pipe_producer::write()` 追加字节，reader 用 `read_from(offset, sink, should_stop)` 从任意偏移阻塞读；断线后客户端可以带 offset 回来重放，超过 4 MiB 会丢前缀并返回 `OFFSET_LOST`。教科书替代是直接把 SSE 写到 socket；团队没走，因为客户端一断生成就丢，且无法支持重连/多读者。客户端侧 `createAsyncQueue()` 也把回调式 API 包成 `AsyncIterable`（可 `await` 下一项的异步流），和服务器侧会话缓冲是同一思路的两端。Files: `tools/server/server-stream.cpp`, `tools/server/server-stream.h`, `tools/server/server-queue.cpp`, `ui/apps/chat/src/lib/utils/async-queue.ts`.

**Side-effect cascades — 进程内结果与状态回调扇出。** 最后，触发从连接读写换成一次结果或状态变化：一个结果要被多个等待者取走，睡眠/唤醒也要按注册顺序通知。`server_response::send()` 把 `server_task_result_ptr` 放进 `queue_results` 并 `condition_results.notify_all()`，`broadcast()` 则叫醒所有等待任务；`server_queue` 的 `callback_sleeping_state` 在进入睡眠时正序、退出时逆序调用，取消任务还会 `cleanup_pending_task()` 清掉待处理项。教科书替代是外部 pub/sub 事件总线；团队没走，因为这里所有监听者都共享 `mutex_tasks` 和槽位状态，外部总线会打散顺序、增加序列化成本。代价是回调必须小心锁边界，但换来“结果/睡眠/取消”在一个进程内有序完成。Files: `tools/server/server-queue.cpp`, `tools/server/server-queue.h`, `tools/server/server-task.cpp`, `tools/server/server-task.h`.

本切片没有数据库或第三方 webhook；下图外部节点只有 HTTP/SSE 客户端和 measure child 子进程。

```mermaid
flowchart LR
  subgraph PROC["llama-server 进程内异步层"]
    REQ["请求入口<br/>HTTP handlers"]
    JOB["Background jobs<br/>server_queue / response_reader"]
    CRON["Scheduled tasks<br/>stream_session GC"]
    MEAS["空 webhook 替代<br/>模型测量子进程调度"]
    RT["Real-time connections<br/>stream_session / stream_pipe"]
    EVT["Side-effect cascades<br/>server_response / sleeping callbacks"]
  end

  CLIENT["HTTP/SSE 客户端"]
  KID["measure child<br/>GPU/CPU 内存报告"]

  CLIENT -->|POST /v1/*| REQ
  REQ -->|post server_task| JOB
  REQ -->|join / try_claim| MEAS
  JOB -->|append SSE| RT
  JOB -->|send result| EVT
  EVT -->|wake reader| REQ
  CLIENT -->|GET /v1/stream + offset| RT
  RT -->|replay SSE| CLIENT
  CRON -->|TTL evict/cancel| RT
  MEAS -->|spawn| KID
  KID -->|memory JSON| MEAS
  MEAS -->|allow load| JOB
```

## 2. Read each background job as a state machine

下面按状态数从少到多排。我的判断标准是：状态越多、锁越多、失败路径越多，越值得先画状态图；只做同步决策、只是数据结构、或者只是底层运行时原语的，不算这章要读的产品级后台作业。

**Job 1 — 流式会话回收：断线重连的缓冲区不要漏内存。**  
用户看到的是“生成到一半断网，回来还能从上次位置继续读”。`stream_session` 把 SSE 字节写进一个有上限的缓冲区，HTTP 读者按 `offset` 拉；`stream_session_manager` 每 60 秒扫一次，把完成超过 300 秒的会话清掉。代码在 `tools/server/server-stream.cpp`，触发是 boot（`server_stream_session_manager_start()` 起线程）、timer（GC 间隔）、HTTP（创建/删除/查询会话）。  
States：GC 线程是 `sleeping → scan → sleeping`，`stop_gc()` 时进入 stopping；会话本身是 `live → done → expired/evicted`，`cancel()` 是旁路标记，只让生产者和读者停，不直接改缓冲区。  
Failure mode：扫描循环没有 try/catch；如果扫描本身抛异常，GC 线程会退出，之后只能靠进程 stop 或手动 evict 兜底。正常恢复点是 `evict_and_cancel()` 先 `cancel()` 再 `finalize()`，`stop_gc()` 把所有 live 会话 `finalize()`，保证卡在 `read_from()` 的读者醒来；读者 `offset` 落到已丢弃前缀时返回 `OFFSET_LOST`，上层重新拉全量。

```cpp
void stream_session_manager::gc_loop() {
    while (true) {
        {
            std::unique_lock<std::mutex> lock(gc_wake_mu);
            gc_wake_cv.wait_for(lock,
                std::chrono::seconds(STREAM_SESSION_GC_INTERVAL_SECONDS),
                [this] { return !running; });
            if (!running) return;
        }
        int64_t cutoff = now_seconds() - STREAM_SESSION_TTL_SECONDS;
        std::vector<stream_session_ptr> to_drop;
        {
            std::unique_lock<std::shared_mutex> lock(map_mu);
            for (auto it = sessions.begin(); it != sessions.end(); ) {
                int64_t completed = it->second->completed_at();
                // ... completed 非 0 且早于 cutoff 的会话进入 to_drop
            }
        }
        // ... 在 map_mu 外 finalize/erase，避免读者在锁内被唤醒
    }
}
```

这段代码说明 GC 线程平时睡在条件变量上，醒来只做一次有 TTL 的扫描，真正的唤醒读者要靠后面的 `finalize()`。

**Job 2 — 服务器任务泵：所有请求排成一条可睡眠的传送带。**  
用户看到的是所有 API 请求在 HTTP 响应之后真正排队执行：补全、embedding、取消、metrics、slot 操作都变成 `server_task`。`start_loop()` 是主传送带，`post()`/`defer()` 从 HTTP 或内部代码投递任务；`yield_to_queue()` 会把队列临时 offload 到 worker 线程，让长时间编码/解码期间还能处理 metrics。代码在 `tools/server/server-queue.cpp`，触发是 boot、HTTP、inline（内部 post）、offload（yield worker）。  
States：主循环是 `running → process_new_tasks → update_slots → waiting → sleeping → waking → running`，`terminate()` 进入 stopped；worker 是 `idle → yielding/busy → idle`，另有 stop；任务还有 `deferred` 和 `unhandled` 两个旁路队列。  
Failure mode：`process_new_tasks()` 的 callback 抛异常时，worker 把异常存进 `worker.exception`，跳出处理循环并清 `busy`，让主线程的 `yield_to_queue()` 继续；`yield_to_queue()` 在 rethrow 前把被拒绝的 `queue_tasks_unhandled` 按原顺序放回 `queue_tasks`，所以异常不会丢任务。主线程的 `callback_update_slots()` 在展示代码里没有 try/catch，异常会冒到上层，析构时 `worker_stop()` join 收尾。

```cpp
void server_queue::worker_loop() {
    while (true) {
        {
            std::unique_lock<std::mutex> lock(mutex_tasks);
            worker.cv.wait(lock, [&]{ return worker.stop || worker.busy; });
            if (worker.stop) return;
        }
        while (true) {
            bool terminated = false;
            try {
                terminated = process_new_tasks(true);
            } catch (...) {
                std::unique_lock<std::mutex> lock(mutex_tasks);
                worker.exception = std::current_exception();
                break;
            }
            std::unique_lock<std::mutex> lock(mutex_tasks);
            if (terminated || worker.stop || !worker.yielding) break;
            if (!queue_tasks.empty()) continue;
            condition_tasks.wait(lock, [&]{
                return worker.stop || !running || !worker.yielding || !queue_tasks.empty();
            });
        }
        {
            std::unique_lock<std::mutex> lock(mutex_tasks);
            worker.busy = false;
        }
        condition_tasks.notify_all();
    }
}
```

这段代码说明 worker 只在 yield 时醒，处理任务时不持锁，异常先暂存，最后清 `busy` 通知主线程继续。

**Job 3 — 模型调度与内存测量：冷启动、LRU 驱逐和 OOM 边界。**  
用户看到的是多模型服务器的“第一次点名冷模型要等加载”和“内存不够时自动腾地方”。请求先 `join()` 进队列，队首的 waiter 用 `try_claim()` 抢加载权；加载成功后 waiter 共享同一个模型实例，空闲模型按最久未使用（LRU）被 `tick()`/`make_room()` 驱逐。内存测量不在 router 进程里跑，而是 offload 到独立子进程，避免污染 GPU 状态。代码在 `tools/server/server-models-sched.cpp`/`.h`，触发是 HTTP（请求进队/claim）、timer 或任意线程（`tick()` 不阻塞）、offload（measure child）、boot/首次请求（`measure_unmeasured()`）。  
States：请求条目是 `waiting → loading/claimed → running（有 waiters）→ leaving`；模型是 `unloaded → queued → loading/spawned → ready/running → stopping/sleeping → unloaded`；内存是 `unmeasured → measuring → measured/failed`；测量队列是 `idle → measuring → idle`。至少 6 个状态，是本批最复杂。  
Failure mode：`claim_done(ok=false)` 只把 `loading` 清掉，条目留在原队列位置等下一次；`make_room()` 会等内存测量 settle，再循环卸载 LRU，直到 `limits_exceeded()` 为 false；如果所有 running 模型都 busy，`pick_victim()` 返回空，它直接返回，由 `load()` 报超限。测量子进程 300 秒超时会被杀；测量失败把状态置 `FAILED`，该模型不启用内存限制，并在 `n_attempts < 2` 时重试。`tick()` 只驱逐 idle 且没人排队的模型，忙的、正在加载的、已排队的不碰。

```cpp
bool server_models_sched::try_claim(std::unique_lock<std::mutex> & lk, const std::string & model_id) {
    check_lock(lk);
    if (queue.empty() || queue.front().model_id != model_id || queue.front().loading) {
        return false;
    }
    if (!has_capacity(lk)) {
        return false;
    }
    if (memory_enabled() && limits_exceeded(lk, model_id, false) && pick_victim(lk).empty()) {
        return false;
    }
    queue.front().loading = true;
    return true;
}

void server_models_sched::claim_done(std::unique_lock<std::mutex> & lk, const std::string & model_id, bool ok) {
    check_lock(lk);
    if (ok) {
        return;
    }
    for (auto it = queue.begin(); it != queue.end(); ++it) {
        if (it->model_id == model_id) {
            it->loading = false;
            return;
        }
    }
}
```

这段代码说明只有队首、有容量、且内存能腾出（或没有可驱逐对象）才把 `loading` 置 `true`；失败只回滚 `loading`，不丢队列位置。

我跳过了几类噪声：`ui/apps/chat/src/lib/utils/async-queue.ts` 是 inline 的异步迭代器适配器，不是后台作业；`server-slot-sched.cpp` 是同步选 slot 的决策函数；`server-task.cpp` 主要是任务/结果数据模型；`ggml` 里的 DMA/HMX/work queue 是底层运行时原语，不是这章要读的产品级后台作业。

## 3. Trace one user action across the async lanes it fires

## 这次追踪的动作：**聊天用户点击"发送"，等待流式回复**

这是这个代码库里最核心的一次点击。它同时点燃了 UI 侧的异步队列、服务器侧的任务队列、router 侧的模型调度器，以及可恢复流的字节缓冲 —— 一次点击，四条速度不同的通道。

---

**t = +0 ms — UI 异步队列（`ui/apps/chat/src/lib/utils/async-queue.ts` L28–49）。**
点击就把消息交给一个 `AsyncQueue`。`push()` 每写进一块数据就调用 `notify()` 唤醒等在 `for await` 上的迭代器，没有数据时迭代器挂在 `new Promise(resolve => wake = resolve)` 上。这就是 UI 不用 `setInterval` 而是"被唤醒"地逐块渲染打字机效果的原因。

**t = +10 ms — HTTP 入口 / 响应读取器（`tools/server/server-queue.h` L200–265）。**
`server_response_reader::post_task` 给这次请求分配一个新的 `server_task.id`，`add_waiting_task_id(id)` 把这个 id 登记进 `queue_results`，然后 `next()` 阻塞在 `condition_results` 上等结果。UI 那边看起来"开始收到了"，其实服务器还没开始推理。

**t = +20 ms — 主任务队列（`tools/server/server-queue.cpp` L28–48）。**
`server_queue::post` 把 `server_task` push 到 `queue_tasks` 尾部（类型是 `SERVER_TASK_TYPE_CANCEL` 时会先 `cleanup_pending_task` 把目标任务清掉），`time_last_task` 重置为当前时间，然后 `condition_tasks.notify_one()` 踢主循环。

**t = +30–100 ms — 主循环：挑一个 slot（`tools/server/server-queue.cpp` L237–290、`tools/server/server-slot-sched.cpp` 约 L240–300）。**
`start_loop` 里的 `process_new_tasks` 把任务取出来，调 `callback_new_task`，转给 `server_slot_sched::select`：优先选 prompt 为空的 slot，其次选最久未使用的（LRU）。`update_cache` 决定要不要先把旧 slot 的 prompt 存进 `server_prompt_cache` 再载入与新请求最相似的状态。

**t = +100 ms–数秒 — 模型调度：模型加载 / 就绪（`tools/server/server-models-sched.cpp` L95–108、L130–148、L160–200、L240–280）。**
只在开了 `--models-max` 或内存边缘时才有这一层。`join()` 把同一模型的多个等待者合并成一个 queue 条目；`try_claim()` 抢锁；若运行中模型数超了 `models_max`，`tick()` 里的 `pick_victim()` 会挑出空闲的 LRU 模型，`models.request_stop()` 异步卸载它；`make_room()` 在内存边缘超限时还会等一次 measure 子进程。这是"点击后几秒才落地"的第一类副作用。

**t = +200 ms 起 — 推理线程：逐 token 生产（`tools/server/server-task.cpp` L111–195、`tools/server/server-queue.cpp` L28–48）。**
`completion_token_output` 被 `server_response::send` 推给所有登记的 id_task；`task_result_state::update_chat_msg` 把增量 token 转成 `common_chat_msg_diff`，并在 tool call 场景下先用 `sent_tool_call_names` 压住未完成的函数名。

**t = +200 ms 起 — 可恢复流缓冲（`tools/server/server-stream.cpp` L95–125、L137–175）。**
`server_res_spipe` 通过 `stream_pipe_producer::write` 把每一段 SSE 字节追加到 `stream_session::append`，缓冲区有上限（4 MiB），超了从头部丢掉并把 `prefix_dropped` 累加上去。客户端断线了也不影响——`read_from(offset)` 可以按偏移重读，读到已被丢弃的偏移会返回 `OFFSET_LOST`。

**t = +200–500 ms — 回到 UI 异步队列（`ui/apps/chat/src/lib/utils/async-queue.ts` L28–49）。**
每个 SSE 数据块在前端被解析后再次 `push()`，`for await` 循环醒来，DOM 增量渲染。这是整个链路里唯一一处用户能"看见时间在动"的地方。

**t = +500 ms–几十秒 — 响应收尾（`tools/server/server-queue.h` L240–265、`server-queue.cpp` L28–48）。**
`wait_for_all` 等到所有 id_task 都完成；`remove_waiting_task_id` 逐个退订；退出前会 `queue.release_inflight()`，让服务器重新允许进入 idle 睡眠。如果中途用户点了"停止"，客户端发一个 `SERVER_TASK_TYPE_CANCEL`，`cleanup_pending_task` 把排队里的同 id 任务直接扔掉。

**t = +300 s — 可恢复流 GC（`tools/server/server-stream.cpp` 约 L328–365）。**
`stream_session_manager::gc_loop` 每 60 秒扫一遍，把 `completed_at` 早于 `now - 300 s` 的会话丢掉。这就是"几分钟后才清理"的那一类副作用。

**t = 数分钟 — prompt 缓存与模型快照（`tools/server/server-slot-sched.cpp` 约 L300–330、`server-models-sched.cpp` L125–160）。**
`server_prompt_cache::update()` 按字节或 token 上限裁掉旧缓存条目；空闲的模型过一会儿被 `pick_victim` 选中时，`on_unloaded` 清掉它 `effective` 里的内存快照，下次加载重新测量。用户不会看到它们，但它们确实还在后台动。

---

### 这段 trace 揭示了什么

一条点击触发的是**四条速度完全不同的异步通道**：UI 的 `AsyncQueue`（token 级唤醒，用 `Promise`）、服务器的 `server_queue`（任务级，用 `condition_variable` 加一个 worker 线程）、router 的 `server_models_sched`（模型级，用 `cv.wait` 和周期 `tick`）、以及 `stream_session`（字节级，用 `mutex` + `wait_for` 做 replay）。它们只通过"投递任务 + 结果队列"这两根共享线缆（`server_queue` / `server_response`）耦合，谁也不直接调谁，所以 HTTP 返回 200 之后，后台还能继续加载模型、裁 prompt 缓存、跑 300 秒后的 GC。"after the response" 说的不是**一个** job，而是**至少三件**各自带独立超时和淘汰策略的事情同时发生。

---

### 其他几个自然的变体

**变体 1 — 用户把标签页关掉，几分钟后再打开同一对话。**
用户以为生成停了，其实 `/v1/streams/:conv_id` 背后的 `stream_session` 还在继续 `append`（`server-stream.cpp` L95–125、L137–175），只是没人读。重新打开时客户端带上次的 offset 调 `read_from`；若 offset 已落在 `prefix_dropped` 之前，服务器返回 `OFFSET_LOST` 让前端从头重放。这是"前端消费速度"和"后端生成速度"彻底解耦后的代价，也是 `stream_session` 存在的全部理由。

**变体 2 — 用户在同一个对话里按"重新生成"。**
同一个 `conversation_id` 又发来一次请求，`stream_session_manager::create_or_replace` 先对旧 session 调 `cancel()`、再 `finalize()`（`server-stream.cpp` L185–215、L250–270）。旧的生产者下一次 `write` 前调 `is_cancelled()` 就会收手，但——注意——底层的 `llama` 推理仍按它自己的 EOS / max_tokens 跑完。"流被取消"不等于"生成被取消"，这个不对称是刻意留的。

**变体 3 — 另一个用户此刻发来请求，触发 LRU 驱逐。**
新用户 Y 对同一模型的请求走 `server_models_sched::join`，被并进同一个 queue 条目（同模型请求共享一个加载动作，这是 `n_waiters` 的作用）。如果 `models_max` 已满，`tick()` 里的 `pick_victim()` 选最近最少使用的空闲模型，`models.request_stop(victim)` 异步卸载它，`on_unloaded` 释放它的内存快照。Y 的请求会卡在 `models.cv.wait` 上直到驱逐完成，然后才 emit 第一个 token —— 这就是"为什么有时首字要等几十秒"背后的路径。

**变体 4 — 一次带 tool call 的流式响应。**
如果请求的是 OpenAI 或 Anthropic 风格的工具调用，`task_result_state::update_chat_msg`（`server-task.cpp` L118–195）在函数名还不完整时会先把它压在 `sent_tool_call_names` 里；只有参数足够长、名字稳定了才发出函数名 header，剩余参数随 token 持续追加。用户看到"函数名先闪一下，参数一段一段长出来"，正是这个抑制逻辑在起作用——它是 server 侧对"流式"语法的最后一次整形。
