# 异步队列、后台任务与事件 — Ollama

> Lens：`ch11-queues-jobs-events` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：20 个（integration/max_queue_test.go, llm/runner_job_other.go, llm/runner_job_windows.go, llm/runner_job_windows_test.go, mlx/stream.go, mlxrunner/retention_scheduling_test.go, mlxrunner/scheduler.go, mlxrunner/scheduler_test.go…）

## 1. Ask the LLM to map the async architecture

**进程内、分层调度，而不是一个通用消息队列。** Ollama 的异步层把“请求该由哪个 runner 服务”和“GPU 上这一轮怎么批处理”拆成两个调度器：`server.Scheduler` 管模型加载、换出、排队和回收，`mlxrunner.batchScheduler` 管已加载模型内部的 batch slot、prefix cache 和流式输出。它把背压、定时内存维护、实时流和 OS 级进程回收都收在同一个进程里，少了外部 broker，但状态更集中、和 GPU/模型生命周期耦合更深。

**后台作业（background jobs）— 进程内双调度器与 GPU 批处理。** 用户按下发送后，最贵的工作不在 HTTP handler 里做，而是把请求交给进程内调度器，由它决定复用已加载模型、重新加载、换出别的模型，还是直接拒绝排队。`server.Scheduler` 用 `pendingReqCh`/`finishedReqCh` 两个 channel 分开待处理请求和完成通知，后台 goroutine `processPending`、`processCompleted` 负责加载、驱逐和回收 runner。已加载模型内部的推理再交给 `mlxrunner.batchScheduler`：它把生成、speech、evaluation 等请求塞进 `batchSlot`，用共享 forward 批量推进，并通过 `mlx.DefaultStream`、`Stream.Synchronize` 把 MLX 工作串到 GPU 命令流上。教科书做法通常是每个请求起一个 goroutine 或丢进外部 Redis 队列，但模型和 GPU 状态是进程本地的，外部 worker 很难直接复用 KV cache 与 MLX stream。团队选择“有界进程内队列 + 串行加载路径”，所以队列满时用户会快速收到 `ErrMaxQueue` 的 busy 错误，而不是连接一直挂着。代价是调度器内部状态更多，`OLLAMA_MAX_QUEUE`、`OLLAMA_NUM_PARALLEL` 和 runner 生命周期要一起调。Files: `server/sched.go`, `server/sched_parallel_test.go`, `server/sched_test.go`, `integration/max_queue_test.go`, `mlxrunner/scheduler.go`, `mlxrunner/speech_scheduler_test.go`, `mlx/stream.go`, `mlx/include/mlx/c/stream.h`.

**定时任务（scheduled tasks，timer 而非 cron）— MLX 快照保留与内存维护。** 后台作业决定“谁来做”，定时器则决定“缓存什么时候瘦身”，让用户不会因为历史快照无限增长而突然变慢。MLX 批处理调度器在第一次 admission 时建立 `snapshotTimer` 和 `discover.MemoryMonitor`，用 `trimSnapshots` 按 `maxPagedOutBytes`/`snapshotLimit` 修剪 prefix cache 的历史快照。触发点是 `time.Timer` 到期，以及新请求 admission 时顺带做的一次 trim；这里没有常驻 cron daemon。教科书替代是独立后台任务或 OS cron 定时扫描，但快照是否可回收取决于当前 slot、cache 和 MLX active/peak memory，脱离调度器就没法准确判断。团队把维护挂在 batch scheduler 上，保证它和 GPU 工作在同一线程、同一观察窗口里，避免定时器和推理互相抢状态。代价是“定时任务”不是独立可观测的服务，测试需要直接驱动 timer 和 scheduler step。Files: `mlxrunner/scheduler.go`, `mlxrunner/retention_scheduling_test.go`.

**出站 webhook（outbound webhooks）— 无；以 Windows Job Object 子进程回收替代。** 这里没有 webhook；真正向外走的是对 runner 子进程的生命周期控制，用户关闭 Ollama 后不会留下占着 GPU 的孤儿进程。触发点不是业务事件，而是 `AddRunnerToJob(pid)` 在 runner 进程启动后被调用，把它加入 Ollama 的 job object。Job object 设置 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`，当 Ollama 进程退出或句柄关闭时，Windows 内核会杀掉所有已分配的 runner，不需要应用自己发 HTTP 回调。教科书替代是维护 PID 列表，在 `defer` 或信号处理里逐个 kill；但崩溃、强杀或异常退出时应用代码可能来不及跑。团队改用内核级生命周期绑定，换来“父进程死，子进程一定跟着死”的保证。代价是平台相关：非 Windows 的 `runner_job_other.go` 只是 no-op，行为要靠别处保证。Files: `llm/runner_job_windows.go`, `llm/runner_job_windows_test.go`, `llm/runner_job_other.go`.

**实时连接（real-time connections）— 流式 HTTP/UI 渲染。** 用户能边生成边看，靠的是实时连接：如果说出站副作用是进程退出时一次性发生，这条流则是每个 token 都在发生的反向流。客户端带 `stream=true` 请求 chat 后，服务端把 `llm.CompletionResponse` 一块块写回；测试里的 `mockRunner.CompletionFn` 逐条调用 `fn(resp)`，验证 parser 能在 chunk 到达时立刻产出 content、thinking 或 tool call。UI 侧用 `StreamingContext` 保存 `streamingChatIds`、`loadingChats` 和 `abortControllers`，让用户能同时跟踪多个流并取消。`StreamingMarkdownContent` 再用 `Streamdown` 的 `parseIncompleteMarkdown`/`isAnimating` 渲染半成品 Markdown，并用安全插件列表避免 raw HTML 和图片外链被直接渲染。教科书替代是轮询任务状态或等完整响应，但对话产品的体验要求“边生成边看”，轮询会多一跳且延迟更明显。代价是服务端和 UI 都要处理半截 JSON、半截 Markdown、取消和错误边界。Files: `server/routes_harmony_streaming_test.go`, `app/ui/app/src/contexts/StreamingContext.tsx`, `app/ui/app/src/components/StreamingMarkdownContent.tsx`, `app/ui/app/src/components/StreamingMarkdownContent.test.tsx`.

**副作用级联（side-effect cascades / in-process events）— Windows 消息泵。** 最后，进程内还有一类不是由 HTTP 请求触发、而是由 OS 消息触发的副作用链，它保证托盘用户点退出、打开设置或双击第二个 Ollama 图标时，动作不会卡住或跑错线程。Windows 托盘的事件循环是典型的 in-process event cascade：一个 `WM_COMMAND`、`WM_COPYDATA` 或自定义 `UI_REQUEST_MSG_ID` 消息进来，`wndProc` 会分派到退出、更新、打开设置、显示日志、处理 URL scheme 或聚焦窗口等动作。触发点是 Windows message pump 的 `GetMessage`/`DispatchMessage`，不是业务代码里的 `emit('order.placed')`。`TrayRun` 在主线程泵消息，`UI_REQUEST_MSG_ID` 和 `FOCUS_WINDOW_MSG_ID` 保证 UI 操作回到主事件线程；`WM_COPYDATA` 则把第二个 Ollama 实例的 URL scheme 转交给已存在实例。教科书替代是用进程内事件总线/发布订阅把 UI、托盘、更新器解耦；但 Win32 UI 有线程亲和性，很多动作必须回到消息线程执行。团队选择“OS 消息就是事件总线”，减少了一层自定义 dispatcher，也避免跨线程直接碰 UI。代价是事件名是 Win32 常量，副作用分散在 `wndProc` 的 switch 分支里，测试要用 `lifecycleApp` 这类假实现来隔离。Files: `app/wintray/eventloop.go`, `app/wintray/eventloop_test.go`.

```mermaid
flowchart LR
  Client[客户端/UI]
  Store[(外部存储<br/>模型/manifest)]
  Platform[平台/第三方<br/>MLX/GPU · Windows OS]

  subgraph InProc[Ollama 进程内]
    Entry[请求入口]
    BG[后台作业<br/>server+MLX 调度]
    SCH[定时维护<br/>snapshotTimer]
    JOB[出站副作用<br/>Windows Job Object]
    RT[实时连接<br/>流式 chunk]
    EV[进程内事件<br/>Windows message pump]
  end

  Client -->|HTTP/stream| Entry
  Entry --> BG
  BG --> RT
  RT -->|chunk| Client
  SCH -. timer/admit .-> BG
  BG --> SCH
  BG --> JOB
  JOB --> Platform
  BG --> Store
  BG --> Platform
  Platform -. OS 消息 .-> EV
  EV -->|托盘/UI 动作| Client
```

## 2. Read each background job as a state machine

范围说明：我只把“会自己推进状态、会失败并需要恢复”的生产代码算作后台 job；`*_test.go`、integration 测试、C 头文件、`.dockerignore`、以及 `StreamingMarkdownContent`/`StreamingContext` 这种纯 UI 状态容器不纳入。下面按状态数和失败路径从少到多排。

**Job 1 — 给 Windows runner 系上“生命绳”：进程级 Job Object 清理。** 它保证 Ollama 退出时，已经启动的模型 runner 不会变成占着 GPU/内存的孤儿进程。代码在 `llm/runner_job_windows.go`，由 runner 启动路径内联调用 `AddRunnerToJob(pid)` 触发；非 Windows 的 `llm/runner_job_other.go` 是 no-op。  
- 状态机：未初始化（`runnerJob == 0`） → 创建带 `KILL_ON_JOB_CLOSE` 的 Job Object → 把 runner PID 加入 job；多个 runner 共享同一个 job，Ollama 进程退出、句柄关闭时 Windows 杀掉所有已分配进程。  
- 失败/恢复：创建 job 或设置 `KILL_ON_JOB_CLOSE` 失败会返回 error，并保持 `runnerJob == 0`，下一次调用重试；`OpenProcess` 或 `AssignProcessToJobObject` 失败会把 error 交给调用方，该 runner 不会被保护。

```go
func AddRunnerToJob(pid int) error {
	runnerJobMu.Lock()
	defer runnerJobMu.Unlock()

	if runnerJob == 0 {
		job, err := createRunnerJob()
		if err != nil {
			return err
		}
		runnerJob = job
	}
	return assignProcessToJob(runnerJob, pid)
}

func createRunnerJob() (windows.Handle, error) {
	job, err := windows.CreateJobObject(nil, nil)
	if err != nil {
		return 0, err
	}

	info := windows.JOBOBJECT_EXTENDED_LIMIT_INFORMATION{}
	info.BasicLimitInformation.LimitFlags =
		windows.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
	if _, err := windows.SetInformationJobObject(
		job, windows.JobObjectExtendedLimitInformation,
		uintptr(unsafe.Pointer(&info)), uint32(unsafe.Sizeof(info)),
	); err != nil {
		_ = windows.CloseHandle(job)
		return 0, err
	}
	return job, nil
}
```

这段代码展示的是“无 job → 建 job → 分配 PID”的三态生命周期；关闭句柄就是终态清理。

**Job 2 — 托盘事件泵：把 Windows 消息变成 UI 动作。** 上一个 job 只在进程启动/退出时做一次清理；这个 job 开始处理持续到来的事件，因此新增了“消息处理到一半如何退出”的问题。它让托盘菜单、设置窗口、更新提示、第二实例的 URL scheme 都能落到正确动作。代码在 `app/wintray/eventloop.go`，由应用启动时的 `TrayRun` 消息泵触发，也会被外部 `WM_COPYDATA` 和自定义 UI 消息唤醒。  
- 状态机：消息泵运行中 → `GetMessage` 取消息 → `TranslateMessage`/`DispatchMessage` 分发 → `wndProc` 按消息类型执行动作；`WM_CLOSE` 销毁窗口，`WM_DESTROY` 投递退出消息，循环结束。  
- 失败/恢复：`GetMessage` 返回 `-1` 时记录错误并退出循环；UI 运行中收到 `WM_QUIT` 会转成 `UITerminate()` 并排空后续 `WM_QUIT`，避免误杀主应用；`quitOnce` 防止重复退出。

```go
for {
	ret, _, err := pGetMessage.Call(uintptr(unsafe.Pointer(m)), 0, 0, 0)
	if m.Message == WM_QUIT && t.app.UIRunning() {
		t.app.UITerminate()
		for {
			ret, _, err = pGetMessage.Call(uintptr(unsafe.Pointer(m)), 0, 0, 0)
			if m.Message != WM_QUIT {
				break
			}
		}
	}
	switch int32(ret) {
	case -1:
		slog.Error(fmt.Sprintf("get message failure: %v", err))
		return
	case 0:
		return
	default:
		pTranslateMessage.Call(uintptr(unsafe.Pointer(m)))
		pDispatchMessage.Call(uintptr(unsafe.Pointer(m)))
	}
}

switch message {
case WM_COMMAND:
	switch int32(wParam) {
	case quitMenuID:
		t.app.Quit()
	case updateMenuID:
		t.app.DoUpdate()
	}
case WM_CLOSE:
	pDestroyWindow.Call(uintptr(t.window))
	t.wcex.unregister()
case WM_DESTROY:
	defer pPostQuitMessage.Call(uintptr(int32(0)))
	fallthrough
case WM_ENDSESSION:
	// 删除托盘图标
}
```

这段代码是消息泵：取消息、翻译、分发；`WM_CLOSE`/`WM_DESTROY` 把循环收束到退出。

**Job 3 — 服务端调度器：把 HTTP 请求排队，决定加载、复用或驱逐模型。** 从托盘事件转向网络请求后，新的麻烦是并发和背压：请求可能排队、超限，或者触发模型重新加载。它决定用户请求是直接复用已加载 runner，还是进入队列等模型加载/驱逐。代码在 `server/sched.go`，由 HTTP 请求进入 `getRunner` 触发，`Run(ctx)` 在启动时拉起 `processPending` 和 `processCompleted` 两个后台 goroutine。  
- 状态机：请求创建 → 已加载 runner 可复用则直接 `useLoadedRunner`；否则进入 `pendingReqCh` 有界队列 → `processPending` 取出 → 检查 context、reload reason、最大 runner 数 → 驱逐/加载 → 通过 `successCh` 交给请求；完成后进入 `finishedReqCh`，过期的 runner 进入 `expiredCh`/`unloadedCh`。  
- 失败/恢复：队列满时立刻返回 `ErrMaxQueue`；请求 context 已取消则跳过；加载失败把 error 送到 `errCh`；加载时崩溃会设置 `oomRetryAttempted`，先 `evictAllAndWait` 再重试一次，避免无限循环。

```go
func (s *Scheduler) Run(ctx context.Context) {
	go func() { s.processPending(ctx) }()
	go func() { s.processCompleted(ctx) }()
}

if runner != nil && !runner.needsReload(c, req) {
	req.useLoadedRunner(runner, s.finishedReqCh)
} else {
	select {
	case s.pendingReqCh <- req:
	default:
		req.errCh <- ErrMaxQueue
	}
}

for {
	select {
	case <-ctx.Done():
		return
	case pending := <-s.pendingReqCh:
		pending.schedAttempts++
		if pending.ctx.Err() != nil {
			continue
		}
		if runner != nil {
			if reason := runner.reloadReason(ctx, pending); reason != "" {
				runnerToExpire = runner
			} else {
				pending.useLoadedRunner(runner, s.finishedReqCh)
				break
			}
		}
	}
}
```

这段代码展示 HTTP 请求如何进入有界队列，后台 goroutine 接着复用/重载模型，队列满时立刻返回 `ErrMaxQueue`。

**Job 4 — MLX 批调度器：把多个推理请求塞进 slot，边生成边维护缓存。** 服务端调度器解决的是“选哪个 runner”，这里再往下走一层，新的麻烦是同一个 runner 内多个请求如何共享 GPU slot、前缀缓存和取消信号。它让生成、评估、语音请求可以并发推进，同时在内存紧张时修剪 snapshot。代码在 `mlxrunner/scheduler.go`，由 `runBatchRequests` 长驻 goroutine 驱动，输入是 `r.Requests` 通道，另外还有 `snapshotTimer` 触发的维护事件。  
- 状态机：idle/active 扫描 slot → 收到 pending 或 maintenance → `admit` 检查 context、选择 slot、`trimSnapshots`、按请求类型进入 generation/evaluation/speech → `step` 推进 prefill/decode → `finish` 释放 slot；维护定时器触发时修剪缓存。  
- 失败/恢复：dispatch 出错会 `pending.reject(err)` 并退出循环；context 取消会返回；defer 清理会用 `context.Canceled` 结束所有 slot 并关闭 cache；取消的 admission 不修剪历史、不占 slot；语法编译错误会释放 slot 并给请求回 completion error。

```go
s := &batchScheduler{r: r, slots: make([]*batchSlot, max(1, r.parallel))}
defer func() {
	if s.snapshotTimer != nil { s.snapshotTimer.Stop() }
	if s.memory != nil { s.memory.Close() }
	r.snapshotLimitBytes = 0
}()

for {
	var pending queuedRequest
	var incoming chan queuedRequest
	active := false
	for _, slot := range s.slots {
		if slot == nil || !slot.busy() {
			incoming = r.Requests
		} else {
			active = true
		}
	}
	var maintenance <-chan time.Time
	if s.snapshotTimer != nil { maintenance = s.snapshotTimer.C }
	if !active {
		select {
		case <-ctx.Done(): return ctx.Err()
		case pending = <-incoming:
		case <-maintenance: snapshotChanged = true
		}
	} else {
		select {
		case <-ctx.Done(): return ctx.Err()
		case pending = <-incoming:
		case <-maintenance: snapshotChanged = true
		default:
		}
	}
}

func (s *batchScheduler) admit(pending queuedRequest) bool {
	if err := pending.context().Err(); err != nil {
		pending.reject(err)
		return false
	}
	index := s.selectSlot(pending)
	s.trimSnapshots(pending, index)
	switch req := pending.(type) {
	case request:
		s.admitGeneration(req, index)
	case *evaluationRequest:
		s.admitEvaluation(req, index)
	case *speechRequest:
		s.admitSpeech(req)
	}
	return true
}
```

这段代码是 MLX 调度器的心跳：有空 slot 就等请求或维护定时器，`admit` 选 slot 并修剪前缀缓存，后面 `step` 推进批处理。

## 3. Trace one user action across the async lanes it fires

我选的代表动作是：**在 Web UI 里点击发送一条带流式输出的聊天消息**。它从 UI 的“正在生成”状态出发，穿过服务器准入队列、模型加载/进程生命周期、推理批调度、流式渲染，最后在响应早已返回后仍留下引用计数、空闲卸载和缓存维护等异步副作用。

- **t = +0 ms — 前端流式状态** (`app/ui/app/src/contexts/StreamingContext.tsx` L27–51)。  
  点击发送后，聊天 UI 先把该 chat 放进 `streamingChatIds`/`loadingChats`，并保存一个 `AbortController`，所以界面会立刻进入“正在生成”且可取消的状态。

- **t = +10 ms — 请求准入/有界队列车道** (`server/sched.go` L208–244)。  
  `getRunner` 把请求包成 `LlmRequest`，先检查 `loaded` 里有没有可复用的 runner；没有就尝试写入 `pendingReqCh`。如果队列已满，它立刻返回 `ErrMaxQueue`（“server busy...”），这是第一个背压点：慢工作不会堵住 HTTP handler。

- **t = +20 ms — scheduler pending 车道** (`server/sched.go` L247–330)。  
  `Scheduler.Run` 启动的 `processPending` goroutine 从 `pendingReqCh` 取请求，检查 context 是否已取消，然后决定复用、重载或卸载模型。加载模型、腾 GPU 显存这类慢操作都被挪出了请求处理路径。

- **t = +100 ms 到数秒 — 模型加载/进程生命周期车道** (`server/sched.go` L258–330; `llm/runner_job_windows.go` L17–55)。  
  冷启动时 scheduler 会加载 runner；在 Windows 上，runner 进程通过 `AddRunnerToJob` 加入带 `KILL_ON_JOB_CLOSE` 的 Job Object（Windows 的进程容器）。这样即使聊天请求早已结束，Ollama 退出时子进程也不会变成孤儿。

- **t = +300 ms 到数秒 — 推理批调度车道** (`mlxrunner/scheduler.go` L192–356)。  
  如果该模型走 MLX runner，请求会进入 `Runner` 的 `Requests` 通道；`runBatchRequests` 在有空 slot 时 `admit` 请求，选择前缀缓存 slot，执行 prefill/decode，并通过 `Responses` 通道持续吐出 `CompletionResponse`。

- **t = +300 ms 到数十秒 — 流式渲染车道** (`app/ui/app/src/components/StreamingMarkdownContent.tsx` L133–260)。  
  前端每收到一个 chunk 就更新消息内容；`StreamingMarkdownContent` 在 `isStreaming` 时用受限的 rehype 插件和自定义 `img` 组件渲染，避免原始 HTML 或远程图片带来副作用。用户看到的是逐字出现的答案，而不是等完整结果生成完才显示。

- **t = 请求完成 — 完成/引用计数车道** (`server/sched.go` L57–61, L234–235, L247–255)。  
  流结束后 runner 把请求交回 `finishedReqCh`，`processCompleted` goroutine 负责递减 runner 引用计数。只要还有别的聊天在用同一个模型，模型就不会被卸掉；这是“HTTP 响应结束，但后台还在记账”的典型异步车道。

- **t = +sessionDuration（通常分钟级）— 空闲卸载车道** (`server/sched.go` L57–61, L111–125, L247–255)。  
  引用计数归零后，scheduler 通过 `expiredCh`/`unloadedCh` 在 `sessionDuration` 到期时卸载 runner，释放 GPU/内存。用户可能几分钟后回来才发现模型要重新加载，因为真正卸载发生在后台计时器触发时。

- **t = 响应后周期性 — 前缀缓存维护车道** (`mlxrunner/scheduler.go` L244–263, L341–355)。  
  对 MLX 且启用了前缀缓存（把已经算过的 prompt 开头保留下来，下一次可跳过重算）的请求，第一次 admission 会建立 `snapshotTimer` 和 `MemoryMonitor`。之后即使没有新请求，timer 也会唤醒 `runBatchRequests`，调用 `trimSnapshots` 修剪 paged-out 的 KV 快照，把内存侧效果延后释放。

**这条 trace 揭示了什么：** 它不是一条“后台线程”，而是多个有界通道和时间轮各管一段：`pendingReqCh` 管准入与背压，`finishedReqCh` 管引用计数，`expiredCh` 管延迟卸载，`snapshotTimer` 管缓存维护。用户看到的流式 token 只是最前面的一段，真正耗资源的加载、批推理、卸载和缓存修剪都在 HTTP 响应建立之后继续跑。也正因为如此，队列满时会立刻失败，而取消、完成、闲置过期分别走不同车道，不会互相阻塞。

**变体 A：用户中途点“停止”** — 第一个变体不是等待完成，而是取消。UI 的 `AbortController` 被触发并清掉对应聊天流状态（`app/ui/app/src/contexts/StreamingContext.tsx` L27–51）；服务端 `processPending` 看到 context 已取消会直接跳过（`server/sched.go` L270–273），MLX 的 `admit` 也会拒绝已取消请求，不建立 cache、不触发 retention（`mlxrunner/scheduler.go` L334–339；`mlxrunner/retention_scheduling_test.go` L65–105 覆盖该行为）。

**变体 B：用户放着不管，几分钟后模型被卸载** — 如果用户不是取消而是让页面闲置，触发的是定时过期车道，而不是取消或完成车道。聊天完成后 `finishedReqCh` 让 scheduler 递减 runner 引用计数；归零后 `expiredCh`/`unloadedCh` 在 `sessionDuration` 到期时卸载 runner 并释放显存（`server/sched.go` L57–61, L111–125；`processCompleted` 由 L247–255 启动）。用户下次回来会重新走冷加载，这就是“响应早结束了，资源却晚几分钟才释放”。

**变体 C：用户点托盘更新或打开 `ollama://` 链接** — 如果触发来自操作系统或另一个进程，而不是聊天窗口的 HTTP 请求，走的是 Windows 消息泵车道。`TrayRun` 的 `GetMessage`/`DispatchMessage` 循环把 `WM_COMMAND` 交给 `wndProc`，更新菜单调 `app.DoUpdate()`（`app/wintray/eventloop.go` L20–80）；`WM_COPYDATA` 则把 URL scheme 交给 `handleURLSchemeRequest`（`app/wintray/eventloop.go` L146–163, L264–281）。需要弹 UI 时，它通过 `UI_REQUEST_MSG_ID` 把请求投递回主事件线程再 `UIRun(path)`，保证窗口操作留在同一线程。
