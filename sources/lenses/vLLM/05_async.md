# 异步队列、后台任务与事件 — vLLM

> Lens：`ch11-queues-jobs-events` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：20 个（.buildkite/scripts/scheduled_integration_test/qwen30b_a3b_fp8_dp4_async_eplb.sh, .buildkite/scripts/scheduled_integration_test/qwen3_next_mtp_async_eplb.sh, vllm/distributed/eplb/async_worker.py, vllm/entrypoints/openai/responses/streaming_events.py, vllm/v1/core/sched/async_scheduler.py, vllm/v1/core/sched/request_queue.py, vllm/v1/worker/gpu/async_utils.py, vllm/v1/worker/sentinel/eplb_redistribute.py…）

## 1. Ask the LLM to map the async architecture

**按 GPU 执行边界拆分，而不是拆成外部 worker 集群。** vLLM 的请求先经 `AsyncScheduler` + `RequestQueue`（FCFS/Priority）做准入和排序，但真正的异步重活留在引擎进程/rank 内：EPLB 用后台线程、独立 `torch.Stream` 和 rank 间 collective 迁移专家，输出用 copy stream 异步搬回 CPU，流式响应再用 SSE 事件推给客户端。不寻常的是没有 Redis/Celery 式外部作业队列，而是用 `rearrange_event`、`pending_result`、`consumed_event`、`ft_reset_epoch` 这类进程内事件和版本号把主线程与后台线程绑在同一个 GPU 状态上。

**Background jobs — EPLB 专家迁移线程。** 当主循环判定需要重新平衡专家负载时，`rearrange_event` 唤醒一个每 EP rank 常驻的后台守护线程，它在独立 `torch.Stream` 上把专家权重搬到 `expert_buffer`，主线程下一轮 forward 再消费。团队用 `EplbPolicyProcess` 跑策略计算，用 `CpuGpuEvent` 做“主线程已消费/后台可覆盖”的握手，还通过 rank 间 all_reduce 协调继续或停止。教科书式做法是用 Celery/RQ 把迁移丢给外部 worker，或干脆在 forward 里同步搬；前者碰不到 CUDA 上下文和 EP rank 状态，后者会把推理卡住。这里选择“进程内后台线程 + GPU stream”，是为了让重拷贝与推理重叠，同时保持 rank 级一致性。文件：`vllm/distributed/eplb/async_worker.py`、`vllm/distributed/eplb/migration_scheduler.py`、`vllm/v1/worker/sentinel/eplb_redistribute.py`。

**Scheduled tasks (cron-like) — EPLB 步数/窗口驱动的重平衡计划。** 触发源从“事件唤醒的迁移执行”切换到“按步数/时间窗口的重新平衡计划”。EPLB 配置里的 `window_size` 和 `step_interval`（示例 `20/100` 或 `200/600`）决定多久收一次专家负载窗口、多久算一次新布局，`transfer_run_periodically` 用 0.1 秒超时等待 `rearrange_event`，所以它更像“搭在推理步上的调度器”而不是系统 cron。团队没有引入 APScheduler/OS cron，因为重平衡必须和模型 forward 的层推进、EP rank 的 collective 以及故障恢复版本号对齐。外部定时器只能按墙钟触发，无法安全知道 GPU 上哪一层已经迁移完。Buildkite 的 `scheduled_integration_test` 只是用 CI 定时跑这些配置，不是运行时 cron。文件：`vllm/distributed/eplb/async_worker.py`、`.buildkite/scripts/scheduled_integration_test/qwen30b_a3b_fp8_dp4_async_eplb.sh`、`.buildkite/scripts/scheduled_integration_test/qwen3_next_mtp_async_eplb.sh`。

**Outbound webhooks — 空槽，补位为 GPU→CPU 异步输出拷贝管线（非 webhook）。** 出站方向从“引擎内部的定时计划”切到“面向外部第三方”的槽位；但这里没有 webhook，所以用最重的非匹配异步子系统补位。每个模型 step 采样完成后，`AsyncOutput` 不立刻在 main stream 上做 `.cpu()`，而是让 `copy_stream` 等 main stream，再用 `async_copy_to_np` / `to_cpu_nonblocking` 把 token ids、logprobs、NaN 计数等搬回 CPU，最后 `get_output()` 在 `copy_event` 上同步取结果。教科书替代方案是同步拷贝，或者走外部消息队列把结果发给另一个服务；同步拷贝会阻塞下一个 forward，外部队列又要把 GPU 张量序列化并多一次网络往返。这里选 copy stream + blocking event，是为了让数据搬运和下一轮模型执行重叠，同时不引入外部依赖。没有数据库或第三方 webhook 目标参与这条链路。文件：`vllm/v1/worker/gpu/async_utils.py`。

**Real-time connections — OpenAI Responses API 的 SSE 事件流。** 方向反过来，从“把 GPU 结果搬回引擎”变成“把增量结果持续推给客户端”。当生成过程产生文本、reasoning、function call、MCP 或 code interpreter 的 delta/done 时，`StreamingState` 记录当前 output index、content index、item id，`emit_*_delta_events` 等纯函数把这些增量翻译成 OpenAI Response API 的 SSE 事件对象。教科书替代方案是 WebSocket 或客户端轮询；这里选 SSE，因为 Responses API 兼容的是单向 HTTP 流，SSE 更简单、穿过代理更稳，也不需要维护双向 socket 状态。事件里的 `sequence_number=-1` 是占位，真正顺序由上层流式处理器补；这层只负责把增量翻译成事件，连接生命周期留给上层 serving 层。文件：`vllm/entrypoints/openai/responses/streaming_events.py`。

**Side-effect cascades — 进程内事件与 epoch 失效链。** 最后，从“对外推送”收回到“进程内状态级联”，看一次调度或迁移会唤醒哪些后续动作。调度器每排一次请求，`AsyncScheduler._update_after_schedule` 就立刻给请求加输出占位符、写 `spec_token_ids`、更新结构化输出标志和 `next_decode_eligible_step`，这些状态会被后续 worker 读取。`RequestQueue` 的 `TalliedRequestQueue` 在 add/pop/prepend 时同步更新 workload tally，让调度决策带上队列统计；EPLB 后台线程则通过 `pending_result`、`worker_progress`、`consumed_event` 把“某一层迁移完成”级联给主线程，`ft_reset_epoch` 变化时又会把旧结果作废。教科书做法是上 Kafka/Redis Streams 或进程内 event bus，让监听者解耦；这里不这样做，因为级联要改的是同一份 GPU/rank 状态，外部总线会多一次序列化、延迟和一致性窗口。所以团队用共享对象 + Event + epoch 做“窄而快”的进程内事件。文件：`vllm/v1/core/sched/async_scheduler.py`、`vllm/v1/core/sched/request_queue.py`、`vllm/distributed/eplb/async_worker.py`、`vllm/v1/worker/sentinel/eplb_redistribute.py`。

```mermaid
flowchart LR
  classDef absent stroke-dasharray: 5 5,fill:#f8f8f8,color:#777;

  Client[OpenAI-compatible client]
  Disk[(Model weights / checkpoint disk)]
  GPU[GPU streams / EP ranks]
  NoDB[(No app database)]:::absent
  NoWebhook[No third-party webhook target]:::absent

  subgraph Engine["vLLM engine process / per-rank in-process box"]
    Req["请求入口 / 引擎步进<br/>AsyncScheduler + RequestQueue"]
    Cascade["Side-effect cascades<br/>in-process events + epoch"]
    Cron["Scheduled tasks<br/>EPLB step/interval planner"]
    BG["Background jobs<br/>EPLB migration thread"]
    Out["Outbound webhooks 空槽<br/>GPU→CPU async output copy"]
    RT["Real-time connections<br/>SSE streaming_events"]
  end

  Client -->|HTTP request| Req
  Req --> Cascade
  Req --> Out
  Req --> Cron
  Cron --> BG
  BG --> Cascade
  BG --> GPU
  Out --> RT
  RT -->|SSE events| Client
  Disk --> BG
  NoDB -.-> Req
  NoWebhook -.-> RT
```

## 2. Read each background job as a state machine

下面只列“有独立生命周期、会失败、需要恢复”的 job。`request_queue.py`、`async_scheduler.py`、`streaming_events.py`、`tasks.py` 不是后台 job；`.buildkite/intel_jobs/*.yaml` 多数只是 CI runner 的默认生命周期，故不单列。`vllm/v1/worker/sentinel/eplb_redistribute.py` 是 Job 3 的故障恢复分支，并入 Job 3 讲。

---

## Job 1 — 定时跑 Qwen3-30B FP8 DP4 异步 EPLB 精度门禁

它保护的是发布质量：在启用 EPLB（专家并行负载均衡）的 4 路 data parallel、FP8 MoE（混合专家）服务上跑 GSM8K，确认准确率不低于阈值，防止专家负载均衡把模型精度搞坏。文件在 `.buildkite/scripts/scheduled_integration_test/qwen30b_a3b_fp8_dp4_async_eplb.sh`，由 Buildkite 的定时集成测试（scheduled/cron）触发。

**状态机：** 初始化 → 启动 `vllm serve` 子进程 → 轮询 `/health` 直到健康 → 跑 `gsm8k_eval.py` → 读 JSON 断言 accuracy → `trap cleanup EXIT` 收尾；约 6 个状态，风险中低。  
**失败/恢复：** `set -euxo pipefail` 让任何一步失败就退出；`trap cleanup EXIT` 先 `kill`，最多等 10 秒，最后 `kill -9` 兜底；健康检查有 600 秒超时；恢复靠下一次定时任务重新起服务、重跑评测。

```bash
wait_for_server() {
  local port=$1
  timeout 600 bash -c '
    until curl -sf "http://127.0.0.1:'"$port"'/health" > /dev/null; do
      sleep 1
    done'
}

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    for _ in {1..20}; do
      kill -0 "${SERVER_PID}" 2>/dev/null || break
      sleep 0.5
    done
    kill -9 "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

VLLM_DEEP_GEMM_WARMUP=skip \
vllm serve "$MODEL" ... --port "$PORT" &
SERVER_PID=$!
wait_for_server "$PORT"
python3 tests/evals/gsm8k/gsm8k_eval.py --port "$PORT" \
  --num-questions "${NUM_Q}" --save-results "${OUT}"
python3 - <<PY
import json; acc=json.load(open('${OUT}'))['accuracy']
assert acc >= ${THRESHOLD}, f"${MODEL} ${BACK} accuracy {acc}"
PY
```

这段就是一次 job 的完整生命周期：起子进程、等健康、跑评测、断言，`trap` 负责无论成功失败都收尾。

---

比 Job 1 多出的是：server 生命周期被放进 backend 循环，失败恢复不再是“一次跑完”，而是“当前 backend 中止、后面的 backend 不再跑，已跑过的 backend 已经 cleanup”。对产品而言，它保护 Qwen3-Next-80B-A3B 在 MTP 投机解码（小模型先猜 token，大模型再验证）和异步 EPLB 下的精度，并分别验证不同 all2all backend（GPU 之间交换 token 的通信后端）。文件在 `.buildkite/scripts/scheduled_integration_test/qwen3_next_mtp_async_eplb.sh`，同样由 Buildkite scheduled/cron 触发。

**Job 2 — 定时跑 Qwen3-Next MTP + 异步 EPLB 的多 backend 精度门禁。**

**状态机：** 初始化平台分支 → 对每个 backend：启动 server → 等健康 → 跑 GSM8K → 断言 → cleanup → 端口 +1 → 下一个 backend；约 7 个状态，多了循环和平台分支。  
**失败/恢复：** 任一 backend 的 accuracy 断言失败或 server 起不来，`set -e` 让整个脚本退出；trap 清理当前 `SERVER_PID`；已经跑完的 backend 在循环里显式 cleanup；恢复靠下一次 scheduled run 从头重跑所有 backend。

```bash
for BACK in "${BACKENDS[@]}"; do
  VLLM_DEEP_GEMM_WARMUP=skip \
  vllm serve "$MODEL" \
    --enforce-eager \
    --tensor-parallel-size 4 \
    --enable-expert-parallel \
    --enable-eplb \
    --all2all-backend "$BACK" \
    --eplb-config '{"window_size":200,"step_interval":600,"use_async":true}' \
    --speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":1}' \
    --port "$PORT" &
  SERVER_PID=$!
  wait_for_server "$PORT"

  python3 tests/evals/gsm8k/gsm8k_eval.py --host http://127.0.0.1 \
    --port "$PORT" --num-questions "${NUM_Q}" --save-results "${OUT}"
  python3 - <<PY
import json; acc=json.load(open('${OUT}'))['accuracy']
assert acc >= ${THRESHOLD}, f"${MODEL} ${BACK} accuracy {acc}"
PY

  cleanup
  SERVER_PID=
  sleep 1
  PORT=$((PORT+1))
done
```

循环把每个 backend 变成一次独立的小生命周期，`cleanup` 和端口递增是循环能继续或停止的边界。

---

再往前走一步：这里不是一次性脚本，而是常驻线程；失败不再靠下一轮 cron，而是在线程内记录错误、用 epoch 丢弃在途结果、并用 `consumed_event` 解除主线程与后台线程之间的等待。对用户而言，它让 MoE 推理服务在不停机的情况下，把热门专家副本搬到更忙的 GPU 上，降低尾延迟；请求不会因为专家负载倾斜而突然变慢。文件在 `vllm/distributed/eplb/async_worker.py`，由引擎启动时 inline 拉起后台线程（`--enable-eplb` 且 `use_async:true`），之后靠 `rearrange_event` 事件驱动，不是 HTTP 请求触发。

**Job 3 — 异步 EPLB 专家搬迁 worker。**

**状态机：** `idle` 等 `rearrange_event` → 拷贝 `physical_to_logical_map` 到 CPU → 调 policy 算新映射 → 可选地按层排 migration batches → 逐层 `transfer_layer` → 发布 `pending_result` → 等主线程 `consumed_event` → 下一层 → 回到 `idle`；还有 `async_worker_stop`、`ft_reset_epoch`、跨 rank `all_reduce` 协调；约 8+ 个状态，是这里最复杂的。  
**失败/恢复：** 异常写进 `state.async_worker_error`；`EplbPolicyProcessError` 默认上抛，开启 fault tolerance 时只记日志并让线程继续；`ft_reset_epoch` 一旦变化，在途 rebalance 被丢弃；sentinel 的 `reset_eplb_async_state()`（在 `vllm/v1/worker/sentinel/eplb_redistribute.py`）会递增 epoch、清 `pending_result` 并 `record()` 唤醒等待中的 worker；每层还要跨 rank `all_reduce` 检查 `rebalanced`/`policy_error`，避免某些 rank 继续搬、另一些 rank 已停。

```python
# start_async_worker(): daemon 线程里跑 transfer_run_periodically(...)
while not state.async_worker_stop.is_set():
    if not state.rearrange_event.wait(stream=stream, timeout=0.1):
        continue
    if state.async_worker_stop.is_set():
        return
    _transfer_cycle(state, stream, is_profile)

# _transfer_cycle(): 每次只搬一层，发布 pending_result 后等主线程消费
while layer_idx < num_layers:
    transfer_metadata = transfer_layer(
        old_layer_indices=physical_to_logical_map_cpu[layer_idx],
        new_layer_indices=new_physical_to_logical_map[layer_idx],
        expert_weights=model_state.model.expert_weights[layer_idx],
        expert_weights_buffer=model_state.expert_buffer,
        communicator=model_state.communicator,
        ep_group=eplb_group,
        stream=stream,
        layer_idx=layer_idx,
    )
    if stream is not None:
        stream.synchronize()
    if state.async_worker_stop.is_set():
        return
    if state.ft_reset_epoch == reset_epoch:
        consumed_event = CpuGpuEvent()
        model_state.pending_result = AsyncEplbLayerResult(
            layer_idx=layer_idx,
            new_physical_to_logical_map=new_physical_to_logical_map[layer_idx],
            transfer_metadata=transfer_metadata,
            consumed_event=consumed_event,
        )
        while not consumed_event.wait(stream=stream, timeout=0.1):
            if state.async_worker_stop.is_set():
                return
```

上半段是 `idle → running` 的触发，下半段是 `running` 内的逐层状态和背压：后台线程必须等主线程消费完这一层，才能覆盖 buffer 搬下一层。

## 3. Trace one user action across the async lanes it fires

我选的动作：**在启用 async EPLB 的 Qwen3 服务里，用户点击“发送”发起一个流式生成请求（Responses API SSE）**。这是最中心的动作，因为它串起请求队列、异步调度、GPU→CPU 输出拷贝、SSE 流；如果部署开了 EPLB（expert parallel load balancing，按专家负载在后台搬 MoE 专家权重的机制），它贡献的专家负载还会在之后唤醒后台迁移线程。

- **t = +0 ms — 请求入队 lane** (`vllm/v1/core/sched/request_queue.py` L200–209). 用户点击发送后，调度器一侧把 `Request` 放进队列；`TalliedRequestQueue.add_request` 先转给 FCFS/Priority 队列，再向 workload tally 记账，让后续调度和指标知道“有新请求进来了”。

- **t = +1–5 ms — 异步调度 lane** (`vllm/v1/core/sched/async_scheduler.py` L18–61). `AsyncScheduler._update_after_schedule` 在排完一批后给 speculative decode 预留占位 token，并设置下一次可 decode 的 step；它让调度器不必等 GPU 真正采样完，就能继续准备下一步。

- **t = +5–50 ms — GPU 输出拷贝 lane** (`vllm/v1/worker/gpu/async_utils.py` L117–190). `AsyncOutput.__init__` 在 `copy_stream` 上等待主 GPU stream，然后非阻塞地把 sampled token ids、logprobs、mask 等拷贝到 CPU，并记录 `copy_event`；主线程可以继续跑。

- **t = +5–50 ms — 输出同步 lane** (`vllm/v1/worker/gpu/async_utils.py` L192–242). 当上层真正需要结果时，`AsyncOutput.get_output` 同步 `copy_event`，再把 NumPy 数组转成 Python list；这一步是异步输出和主调度之间的“取货点”，早取会等，晚取能重叠计算和拷贝。

- **t = +5–50 ms — SSE 流式返回 lane** (`vllm/entrypoints/openai/responses/streaming_events.py` L157–208). 第一个文本增量到达时，`emit_text_delta_events` 先发 `response.output_item.added` 和 `response.content_part.added`，之后每个增量发 `response.output_text.delta`；用户看到的是逐字/逐段冒出来的回答，而不是等整段生成完。SSE 指 Server-Sent Events，服务器把增量结果推给浏览器。

- **t = +0.1 s–数秒 — EPLB 等待/触发 lane** (`vllm/distributed/eplb/async_worker.py` L89–113; `.buildkite/scripts/scheduled_integration_test/qwen30b_a3b_fp8_dp4_async_eplb.sh` L38–47). 在开了 `--enable-eplb` 和 `"use_async":true` 的部署里，请求产生的专家负载会进入 EPLB 的窗口统计；当窗口滚动到阈值、主流程设置 `rearrange_event` 后，后台线程从 0.1 秒超时的等待中醒来并调用 `_transfer_cycle`。单个请求不保证立刻触发迁移，它是在为这个后台触发积累负载。

- **t = +数秒–数分钟 — EPLB 策略与迁移 lane** (`vllm/distributed/eplb/async_worker.py` L116–292). `_transfer_cycle` 把 `physical_to_logical_map` 拷到 CPU，调用 `run_rebalance_experts` L64–86 让策略算新映射，再按层调用 `transfer_layer` L227–247 把专家权重搬进 `expert_buffer`；每层完成后它发布 `pending_result` 和 `consumed_event` L258–280，等主线程消费完才继续下一层。这样专家权重的副作用在响应之后才落地，但不会把正在服务的 batch 写坏。

**这条 trace 揭示了什么：** 这条链的关键不是“后台线程随便跑”，而是把快路径和慢路径用事件、流和 epoch 隔开：请求路径只做排队、调度、异步拷贝和增量 SSE，EPLB 迁移则用 `rearrange_event`、`consumed_event`、`pending_result` 和 `ft_reset_epoch` 做握手与取消。用户感知的是毫秒到秒级的 token 流，而权重迁移可以拖到数分钟，并按层插入 forward 间隙。反过来，一旦故障恢复把 epoch 加一，后台线程会丢弃已经过期的迁移结果，避免把旧映射写回线上。

### 变体动作

1. **用户看到模型要调用工具时的流式请求**：模型决定调用天气 API、代码解释器或 MCP server，界面从“生成文字”切换成“生成工具参数”。这时 `emit_function_call_delta_events` (`vllm/entrypoints/openai/responses/streaming_events.py` L257–294) 会发 `ResponseFunctionToolCall` 的 `response.output_item.added` 和 `response.function_call_arguments.delta`；MCP 工具则走 `emit_mcp_delta_events` L297–340，多发 `response.mcp_call.in_progress` 和 `response.mcp_call_arguments.delta`。请求队列和异步输出拷贝仍然是同一条主路，只是 SSE 事件类型不同。

2. **如果这个新请求不是普通 FCFS，而是付费/交互式高优先级请求，它覆盖的是队列策略这条支路。** 用户点“优先回答”后，`PriorityRequestQueue.add_request` (`vllm/v1/core/sched/request_queue.py` L143–145) 用堆按 `Request` 的优先级和到达时间排序，而不是按先来后到排队。后面的 async scheduler、GPU 输出拷贝和 SSE 流不变，但用户感受到的排队延迟会明显不同。

3. **如果触发者从终端用户换成定时 CI/运维任务，覆盖的是“没有点击也会开始”的触发方式。** 到了计划时间，`.buildkite/scripts/scheduled_integration_test/qwen30b_a3b_fp8_dp4_async_eplb.sh` L38–53 会启动带 `--enable-eplb` 的 `vllm serve`，等 `/health` 通过后运行 GSM8K 评测脚本，批量生成请求进入同一套 request queue、async output 和 EPLB 负载窗口。它和用户点击的差别在入口：一个是人点按钮，一个是 scheduled job 自己点火。

4. **如果用户请求还在跑时某个 EP rank 超时/死亡，覆盖的是故障恢复这条异步支路。** `reset_eplb_async_state` (`vllm/v1/worker/sentinel/eplb_redistribute.py` L267–288) 会先把 `ft_reset_epoch` 加一，再清掉 `pending_result`，并 record `consumed_event` 叫醒可能在等的后台线程；async worker 在 `vllm/distributed/eplb/async_worker.py` L122–124 和 L258–280 看到 epoch 变了，就会丢弃这次已经过期的迁移。用户可能只感知到一次重试或延迟，但不会把旧专家映射写回线上。
