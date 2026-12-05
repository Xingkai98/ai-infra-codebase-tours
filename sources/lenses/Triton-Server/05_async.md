# 异步队列、后台任务与事件 — Triton Server

> Lens：`ch11-queues-jobs-events` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：20 个（qa/L0_async_work_queue/test.sh, qa/L0_batcher/queue_timeout_test.py, qa/L0_metrics/metrics_queue_size_test.py, qa/L0_model_queue/model_queue_test.py, qa/L0_model_queue/test.sh, qa/L0_request_cancellation/scheduler_test.py, qa/L0_sagemaker/sagemaker_generate_stream_test.py, src/grpc/stream_infer_handler.cc…）

## 1. Ask the LLM to map the async architecture

**队列加调度器，而非通用任务框架。** 从这组切片看，这套 async 层不是把工作丢进 Redis/Celery 那种独立 worker 队列，而是让每个模型自带请求队列、批处理/超时/优先级策略和模型实例；请求从 gRPC/HTTP 入口进来后，先排队，再由 scheduler 批量分派，响应通过 gRPC completion queue（完成队列）或 decoupled response sender 流出。异常点在于队列策略和解耦流是模型配置的一部分，超时、拒绝、取消、多响应都按请求/模型粒度处理，而不是全站统一的后台 job 系统。

**Background jobs — 异步推理工作队列与模型实例执行。** 对用户来说，慢模型不该卡住网络线程：调用方用 `async_infer` 提交后先拿到 future，真正的计算被放到模型队列，由模型实例在后台消费。这里选的是 Triton 自己的模型队列/实例执行路径，测试入口在 `qa/L0_async_work_queue/test.sh`，队列积压通过 `nv_inference_pending_request_count` 观察；`qa/L0_backend_python/async_execute/concurrency_test.py` 还验证同一实例上的异步执行能并发推进。这种拆法让网络层只做请求接纳（admission），不承担模型推理的抖动。教科书替代是像 Celery/Redis 那样搞独立 worker 池，但团队没走，因为推理需要和模型实例、批处理、GPU/CPU 内存、取消语义绑在一起，拆出去反而要多维护一套生命周期。文件：`qa/L0_async_work_queue/test.sh`、`qa/L0_metrics/metrics_queue_size_test.py`、`qa/L0_backend_python/async_execute/concurrency_test.py`。

**Scheduled tasks (cron) — 空槽填动态批处理与队列策略，不是 cron。** 触发点从“请求先入队、后台实例消费”切换到“队列自己按计时器和优先级决定何时发车”。用户感受到的是“请求有时等几毫秒凑批，有时超时被拒”，背后是每次入队触发的计时器，而不是每天定点跑的 cron。Triton 用 `max_queue_delay_microseconds`、`preferred_batch_size`、`default_queue_policy` 的 `timeout_action: DELAY/REJECT`、`max_queue_size` 和 `priority_levels` 来决定何时发车、谁先走、排不下时怎么办；`qa/L0_batcher/queue_timeout_test.py` 验证排队超时返回 `UNAVAILABLE` 和 `Request timeout expired`，`qa/L0_model_queue/model_queue_test.py` 覆盖 delay/reject/priority。教科书替代是用 cron 或固定间隔轮询把积压扫走，但团队没走，因为 cron 的分钟级粒度和全量扫描不适合毫秒级推理延迟目标（SLA），也不能按请求优先级和队列上限做背压（队列满了就拒绝或延迟）。文件：`qa/L0_batcher/queue_timeout_test.py`、`qa/L0_model_queue/model_queue_test.py`、`qa/L0_metrics/metrics_queue_size_test.py`。

**Outbound webhooks — 空槽填 BLS/ensemble 模型间出站调用，不是 HTTP webhook。** 方向从“队列把请求交给模型实例”变成“模型实例反过来调用另一个模型”；对用户来说，这意味着组合模型/ensemble 的一次请求会在后台接力调用多个模型。这个切片没有对外发 webhook 的代码；从模型视角看，最重的“出站”是父模型或 ensemble 步骤向另一个模型发起推理。BLS（Business Logic Scripting，模型内再调模型）实现上用 Python backend 的 `pb_utils.InferenceRequest`，可以 `exec(decoupled=True)` 或 `async_exec(decoupled=True)`，把子模型响应流拉回来再汇总；`decoupled_bls_stream` 里甚至用后台线程把 BLS 响应转发给父 response sender。这是一种进程内的 outbound call，只是目的地是另一个 Triton 模型而不是第三方 URL。教科书替代是发 HTTP webhook 或塞进外部 job 队列，但团队没走，因为子模型结果要马上参与父模型计算，还要继承请求上下文、批处理、取消和指标，跨进程会引入序列化和超时断链。文件：`qa/L0_backend_python/decoupled/models/decoupled_bls_stream/1/model.py`、`qa/L0_backend_python/decoupled/models/decoupled_bls_async_cancel/1/model.py`、`qa/L0_metrics/metrics_queue_size_test.py`（ensemble 用例）。

**Real-time connections — gRPC stream 与 SSE 长连接。** 触发点从“一次请求触发一次模型调用”换成“客户端先挂一条长连接，后续多个请求/响应共享它”；用户要的是“边生成边看到”，而不是等完整结果再返回。gRPC 侧用 `ModelStreamInferHandler` 和 `grpc::ServerAsyncReaderWriter` 在 completion queue（完成队列）上异步读请求、写响应，并用 `kAcceptPrefetch` 预挂 16 个 accept 请求，避免突发新流被 gRPC 的 30 秒未匹配规则取消。Python 测试用 `start_stream`/`async_stream_infer` 验证解耦模型（decoupled，一次请求可回多条响应）可以乱序、并发返回，SageMaker 测试则用 `text/event-stream` 的 SSE（Server-Sent Events，服务端推送事件）逐条发 `data:`。教科书替代是轮询或每个响应发一次普通 HTTP 请求，但团队没走，因为生成式/解耦模型一次请求可能对应多次响应，轮询会加延迟、连接开销和排序复杂度。文件：`src/grpc/stream_infer_handler.cc`、`src/grpc/stream_infer_handler.h`、`qa/L0_backend_python/async_execute/concurrency_test.py`、`qa/L0_sagemaker/sagemaker_generate_stream_test.py`、`qa/L0_backend_python/request_rescheduling/grpc_endpoint_test.py`。

**Side-effect cascades (in-process events) — decoupled response、取消与指标回调。** 最后，工作重心从“把响应写回连接”转到“响应/取消/失败在进程内继续触发哪些后续动作”；用户看到的是取消能立刻生效、流式响应能正常收尾。一个请求完成、失败或被取消时，不是只返回一个值，而是会触发一串进程内后续动作：发响应、写最终标记、更新 metrics、决定是否缓存、把取消传播给子请求。Triton 用 `response_sender.send(..., flags=TRITONSERVER_RESPONSE_COMPLETE_FINAL)`、`response_stream.cancel()`、`HandleCancellation` 以及 `nv_inference_request_failure{reason="CANCELED"}` 这类直接回调和状态机来串起来；`qa/L0_request_cancellation/scheduler_test.py` 验证排队中的 dynamic/sequence 请求能被取消且不污染缓存，`async_execute_decouple` 模型则每睡一段时间就 send 一条响应。教科书替代是上通用事件总线/pub-sub（发布订阅），但团队没走，因为推理响应的顺序、背压、取消和最终完成标记都绑定在单个请求状态上，走通用事件总线会多一层调度和丢失上下文的可能。文件：`qa/L0_request_cancellation/scheduler_test.py`、`qa/L0_backend_python/decoupled/models/decoupled_bls_async_cancel/1/model.py`、`qa/L0_metrics/ensemble_decoupled/async_execute_decouple/1/model.py`、`src/grpc/stream_infer_handler.cc`。

```mermaid
flowchart LR
  Client["客户端 / SageMaker 网关"]
  Repo["模型仓库"]
  Prom["Prometheus 抓取方"]
  DB[("数据库：本切片未见")]

  subgraph P["进程内异步层"]
    Entry["请求入口<br/>HTTP / gRPC"]
    Bg["Background jobs<br/>异步推理队列 + 模型实例"]
    Sched["Scheduled tasks<br/>批处理 / 超时 / 优先级"]
    Out["Outbound webhooks 替代<br/>BLS / ensemble 模型间调用"]
    Rt["Real-time connections<br/>gRPC stream / SSE"]
    Casc["Side-effect cascades<br/>response_sender / cancel / metrics"]
  end

  Client --> Entry
  Client <--> Rt
  Entry --> Sched
  Rt --> Sched
  Sched --> Bg
  Bg --> Out
  Out --> Sched
  Bg --> Casc
  Casc --> Rt
  Prom -. 抓取 /metrics .-> Casc
  Repo --> Bg
```

## 2. Read each background job as a state machine

下面把 Triton 的异步推理路径当成“后台作业族”来读：请求从进入系统、排队、执行、取消到流式返回，各自有不同生命周期。只列有非默认状态决策的路径；纯测试启动脚本、指标轮询、配置自动补全等噪声放在最后说明。

**Job 1 — 排队请求超时后尽快告诉调用方失败。**  
当模型实例已打满，后来的请求会先在队列里等；如果超过队列策略给的等待时间，用户不该一直挂着，而应收到明确失败。文件是 `qa/L0_batcher/queue_timeout_test.py`，由 gRPC `async_infer` 内联触发，随后交给服务端调度器 offload 到队列。  
**状态机生命周期：** submitted → queued → timeout → callback(error)。  
**失败/恢复：** 回调拿到 `StatusCode.UNAVAILABLE` 和 `Request timeout expired`；没有自动重试，调用方自己决定是否重发。

```python
def _generate_callback_and_response_pair(self):
    response = {"responded": False, "result": None, "error": None}

    def callback(result, error):
        response["responded"] = True
        response["result"] = result
        response["error"] = error

    return callback, response

def test_default_queue_policy_timeout_prompt_response(self):
    model_name = "dynamic_batch"
    with concurrent.futures.ThreadPoolExecutor() as pool:
        saturate_thread = pool.submit(
            self._triton.infer, model_name, self._get_inputs(batch_size=1)
        )
        time.sleep(2)
        callback, response = self._generate_callback_and_response_pair()
        self._triton.async_infer(
            model_name, self._get_inputs(batch_size=1), callback
        )
        time.sleep(2)
        time.sleep(2)
        self.assertTrue(response["responded"])
        self.assertEqual(response["result"], None)
        self.assertIsInstance(response["error"], InferenceServerException)
        self.assertEqual(response["error"].status(), "StatusCode.UNAVAILABLE")
        self.assertEqual(response["error"].message(), "Request timeout expired")
        saturate_thread.result()
```

这段代码展示了 `async_infer` 的“提交后等回调”模式：超时是回调的唯一出口，没有补偿逻辑。

**Job 2 — 队列准入控制决定请求是排队、延迟还是直接拒绝。**  
上一类只处理单个排队请求的超时；队列策略新增的是准入控制——请求可能在排队前就被 `max_queue_size` 拒绝，或者按 `timeout_action: DELAY/REJECT` 处理。文件是 `qa/L0_model_queue/model_queue_test.py` 和 `qa/L0_model_queue/test.sh`，由 HTTP/GRPC 推理请求触发，服务端调度器 offload 到队列。  
**状态机生命周期：** enqueue → admission(max_queue_size) → policy wait(delay/reject) → batch execute → response。  
**失败/恢复：** 立即返回 `Exceeds maximum queue size`，或等待后返回 `Request timeout expired`；失败计数进指标，没有重试。

```python
threads.append(
    threading.Thread(
        target=self.check_response,
        args=(1, dtype, shapes, 0, 0, (None, None)),
        kwargs=trial,
    )
)
threads.append(
    threading.Thread(
        target=self.check_response,
        args=(2, dtype, shapes, 0, 0, (100, 0)),
        kwargs=trial,
    )
)
threads[0].start()
time.sleep(0.2)
threads[1].start()
threads[2].start()

for t in threads:
    t.join()

try:
    self.check_deferred_exception()
except InferenceServerException as ex:
    self.assertTrue(
        "Request timeout expired" in ex.message(),
        'Expected error message "Request timeout expired", got: {}'.format(ex),
    )
```

这里团队用多线程同时发请求，故意制造队列压力，再断言拒绝/超时分支；生命周期由模型配置里的 queue policy 决定。

**Job 3 — 异步执行模型允许一个请求分多次返回。**  
队列策略关心请求能不能进入执行；异步执行模型新增的是执行中的多响应生命周期——一个请求可以多次 `send`，最后用 `COMPLETE_FINAL` 收尾，用户能看到流式/分段结果。文件是 `qa/L0_metrics/ensemble_decoupled/async_execute_decouple/1/model.py`，由 Triton 的 inline 模型执行触发，不是 cron。  
**状态机生命周期：** execute → 循环 sleep/send → 最后一次 send(COMPLETE_FINAL) → return None。  
**失败/恢复：** 异常交给 Triton 记录/返回给调用方；没有内建重试，调用方必须处理 error 或缺失的 final 标记。

```python
class TritonPythonModel:
    async def execute(self, requests):
        request = requests[0]
        wait_secs = pb_utils.get_input_tensor_by_name(
            request, "WAIT_SECONDS"
        ).as_numpy()[0]
        response_num = pb_utils.get_input_tensor_by_name(
            request, "RESPONSE_NUM"
        ).as_numpy()[0]
        output_tensors = [
            pb_utils.Tensor("WAIT_SECONDS", np.array([wait_secs], np.float32)),
            pb_utils.Tensor("RESPONSE_NUM", np.array([1], np.uint8)),
        ]

        response_sender = request.get_response_sender()
        for i in range(response_num):
            time.sleep(wait_secs.item())
            response = pb_utils.InferenceResponse(output_tensors)
            if i != response_num - 1:
                response_sender.send(response)
            else:
                response_sender.send(
                    response, flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL
                )

        return None
```

这段展示了 decoupled 模型的惯用法：`execute` 不返回普通响应列表，而是通过 `response_sender` 逐条发送，最后用 `COMPLETE_FINAL` 标记结束。

**Job 4 — 请求在真正执行前可以被取消。**  
多响应模型只管理正常完成；取消路径新增了可撤回状态——请求在排队、批处理或 sequence backlog 中都能被撤回，而且不能污染缓存或执行计数。文件是 `qa/L0_request_cancellation/scheduler_test.py`，由 gRPC `async_infer` 触发，取消由客户端 `future.cancel()` 内联调用。  
**状态机生命周期：** queued → cancel requested → CANCELED response → metrics 更新；sequence backlog 中取消一个请求会取消整条 sequence。  
**失败/恢复：** 回调收到 `StatusCode.CANCELLED`；已取消的请求不应执行，也不应把错误响应缓存起来。

```python
with concurrent.futures.ThreadPoolExecutor() as pool:
    saturate_thread_1 = pool.submit(
        self._triton.infer, model_name, self._get_inputs(batch_size=1)
    )
    saturate_thread_2 = pool.submit(
        self._triton.infer, model_name, self._get_inputs(batch_size=1)
    )
    time.sleep(2)

    callback, response = self._generate_streaming_callback_and_response_pair()
    queue_future = self._triton.async_infer(
        model_name, self._get_inputs(batch_size=1), callback
    )
    time.sleep(2)
    self.assertFalse(response["responded"])

    queue_future.cancel()
    self._assert_response_is_cancelled(response)

    saturate_thread_1.result(timeout=60)
    saturate_thread_2.result(timeout=60)
```

这段是取消路径的核心：先塞满执行槽，让下一请求停在队列里，再调用 `cancel()`，最后断言回调进入 `CANCELLED` 分支。

**Job 5 — 一个请求派生线程，把 decoupled BLS 响应逐条转发给客户端。**  
取消路径是单模型调用内的撤回；BLS 转发新增了跨模型的长生命周期——一个请求派生线程并在下游 decoupled 流上继续跑，需要自己发结束标记并等待收尾。文件是 `qa/L0_backend_python/decoupled/models/decoupled_bls_stream/1/model.py`，由 inline 模型执行触发，再 offload 到 BLS 下游模型。  
**状态机生命周期：** execute → spawn thread → BLS exec(decoupled=True) → loop responses → send → send(COMPLETE_FINAL) → inflight--。  
**失败/恢复：** 下游 error 或输出不匹配时发送 error + final；`finalize()` 轮询 inflight 线程数，避免模型卸载时线程还在跑。

```python
def execute(self, requests):
    for request in requests:
        thread = threading.Thread(
            target=self.response_thread,
            args=(
                request.get_response_sender(),
                pb_utils.get_input_tensor_by_name(request, "IN").as_numpy(),
            ),
        )
        thread.daemon = True
        with self.inflight_thread_count_lck:
            self.inflight_thread_count += 1
        thread.start()
    return None

def response_thread(self, response_sender, in_value):
    infer_request = pb_utils.InferenceRequest(
        model_name="square_int32",
        requested_output_names=["OUT"],
        inputs=[pb_utils.Tensor("IN", in_value)],
    )
    infer_responses = infer_request.exec(decoupled=True)

    for infer_response in infer_responses:
        output0 = pb_utils.get_output_tensor_by_name(infer_response, "OUT")
        output_tensors = [pb_utils.Tensor("OUT", output0.as_numpy())]
        response = pb_utils.InferenceResponse(output_tensors=output_tensors)
        response_sender.send(response)

    response_sender.send(flags=pb_utils.TRITONSERVER_RESPONSE_COMPLETE_FINAL)
    with self.inflight_thread_count_lck:
        self.inflight_thread_count -= 1
```

这里 `execute` 只负责启动线程，真正的状态机在线程里：调用 BLS、逐条转发、最后发 `COMPLETE_FINAL`，并用 inflight 计数防止 `finalize` 过早退出。

**Job 6 — 消费者达到阈值后主动取消下游 decoupled 流。**  
BLS 转发是被动把下游响应送到客户端；异步取消模型新增主动收手——消费者达到阈值后取消下游流，并把取消与真实错误区分开。文件是 `qa/L0_backend_python/decoupled/models/decoupled_bls_async_cancel/1/model.py`，由 inline 模型执行触发，再 offload 到下游 decoupled BLS。  
**状态机生命周期：** execute → await async_exec(decoupled=True) → iterate responses → sum → 达到 max_sum 时 `response_stream.cancel()` → 返回 SUM/IS_CANCELLED。  
**失败/恢复：** `TritonError.CANCELLED` 被当作可预期分支，设置 `is_cancelled=True`；其他 error 原样返回。下游若设置 `IGNORE_CANCEL`，仍可能继续发送，但本模型会停止消费。

```python
async def execute(self, requests):
    max_sum = (
        pb_utils.get_input_tensor_by_name(requests[0], "MAX_SUM").as_numpy().flat[0]
    )
    input = pb_utils.get_input_tensor_by_name(requests[0], "INPUT")
    ignore_cancel = pb_utils.get_input_tensor_by_name(requests[0], "IGNORE_CANCEL")

    infer_request = pb_utils.InferenceRequest(
        model_name="response_sender_until_cancelled",
        inputs=[input, max_response_count, delay, ignore_cancel],
        requested_output_names=["OUTPUT"],
    )
    response_stream = await infer_request.async_exec(decoupled=True)

    is_cancelled = False
    error = None
    response_sum = 0
    for infer_response in response_stream:
        if infer_response.has_error():
            if infer_response.error().code() == pb_utils.TritonError.CANCELLED:
                is_cancelled = True
            else:
                error = infer_response.error()
            break

        out = pb_utils.get_output_tensor_by_name(
            infer_response, "OUTPUT"
        ).as_numpy()[0]
        response_sum += out
        if response_sum >= max_sum:
            response_stream.cancel()

    return [
        pb_utils.InferenceResponse(
            output_tensors=[
                pb_utils.Tensor("SUM", np.array([response_sum], dtype=np.int32)),
                pb_utils.Tensor(
                    "IS_CANCELLED", np.array([is_cancelled], dtype=np.bool_)
                ),
            ],
            error=error,
        )
    ]
```

这段展示了嵌套取消的决策点：循环里既可能因为下游 error 退出，也可能因为业务阈值主动 `cancel()`，两种路径最后都汇合到普通响应。

**Job 7 — gRPC 双向流处理器协调读、写、完成和取消。**  
BLS 模型只管理单次模型调用；gRPC handler 新增连接级并发和取消通知——同一个流里可能有多个 in-flight 请求，读、写、完成、取消都在状态锁下协调。文件是 `src/grpc/stream_infer_handler.cc`，由 gRPC 双向流连接触发，不是后台 cron。  
**状态机生命周期：** START → READ → 发起 inference → WRITEREADY → COMPLETE/FINISH；同时有 cancellation notification 分支。  
**失败/恢复：** `HandleCancellation` 处理客户端取消；受限 header 直接 `Finish(UNAVAILABLE)`；服务关闭时停止接受新连接；完成时按 `finish_ok_` 选择 OK 或 CANCELLED。

```cpp
bool
ModelStreamInferHandler::Process(
    InferHandler::State* state, bool rpc_ok, bool is_notification)
{
  if (is_notification) {
    state->context_->SetReceivedNotification(true);
  }

  if (state->context_->ReceivedNotification()) {
    std::lock_guard<std::recursive_mutex> lock(state->step_mtx_);
    if (state->IsGrpcContextCancelled()) {
      if (is_notification) {
        LOG_VERBOSE(1) << "Cancellation notification received for " << Name()
                       << ", rpc_ok=" << rpc_ok << ", context "
                       << state->context_->unique_id_ << " step "
                       << state->context_->step_ << ", state "
                       << state->unique_id_ << " step " << state->step_;
      }
      bool resume = state->context_->HandleCancellation(state, rpc_ok, Name());
      return resume;
    } else {
      if (state->context_->HandleCompletion()) {
        return true;
      }
    }
  }

  bool finished = false;

  if (state->step_ == Steps::START) {
    if (!rpc_ok) {
      state->step_ = Steps::FINISH;
      return false;
    }
    StartNewRequest();
    if (ExecutePrecondition(state)) {
      state->context_->step_ = Steps::READ;
      state->step_ = Steps::READ;
      state->context_->responder_->Read(&state->request_, state);
    } else {
      state->context_->step_ = Steps::COMPLETE;
      state->step_ = Steps::PARTIAL_COMPLETION;
      ::grpc::Status status = ::grpc::Status(
          ::grpc::StatusCode::UNAVAILABLE,
          std::string("This protocol is restricted, expecting header '") +
              restricted_kv_.first + "'");
      state->context_->responder_->Finish(status, state);
      return !finished;
    }
  } else if (state->step_ == Steps::READ) {
    if (!rpc_ok) {
      state->context_->step_ = Steps::WRITEREADY;
      if (state->context_->IsRequestsCompleted()) {
        state->context_->step_ = Steps::COMPLETE;
        state->step_ = Steps::PARTIAL_COMPLETION;
        state->context_->responder_->Finish(
            state->context_->finish_ok_ ? ::grpc::Status::OK
                                        : ::grpc::Status::CANCELLED,
            state);
      } else {
        state->step_ = Steps::FINISH;
        finished = true;
      }
      return !finished;
    }
  }
}
```

这是整组里最复杂的状态机：`START/READ/WRITEREADY/COMPLETE/FINISH` 之外还有取消通知，锁只包住流状态与完成回调的交界，避免读线程和响应完成线程互相踩状态。

跳过不展开的噪声：`qa/L0_async_work_queue/test.sh`、`qa/L0_model_queue/test.sh` 等只是启动和断言；`metrics_queue_size_test.py` 主要轮询指标；`sagemaker_generate_stream_test.py` 是 HTTP SSE 客户端验证；`autofill_*` 是配置自动补全；简单的 `ensemble_decoupled` response loop 与上面的 async execute 模式重复，没有新的生命周期决策。

## 3. Trace one user action across the async lanes it fires

说明：抓取到的代码是 Triton Inference Server 的测试/服务端代码，没有订单、邮件、webhook。这里选最核心的异步动作：客户端发起一次会排队的 gRPC 异步推理请求，并在几秒后收到队列超时错误；“点击”对应客户端调用 `async_infer`。

## 1. 级联轨迹

- **t = +0 ms — client/API 异步车道** (`qa/L0_batcher/queue_timeout_test.py` L65–L76)。测试先把模型 slot 占满，然后客户端调用 `self._triton.async_infer(...)` 提交新请求；调用很快返回一个 future（稍后可取结果或取消的占位凭据），不会等推理完成。
- **t = +1–5 ms — gRPC ingress 异步车道** (`src/grpc/stream_infer_handler.cc` L121–L210)。`ModelStreamInferHandler::Process` 从流里读到 `ModelInferRequest`，检查模型版本和 transaction 属性，把非 decoupled 请求放进响应顺序队列，再构造 `TRITONSERVER_InferenceRequest` 交给 Triton core。
- **t = +5–10 ms — response 分配异步车道** (`src/grpc/stream_infer_handler.cc` L34–L72)。`StreamInferResponseAlloc` 和 `StreamInferResponseStart` 先为稍后返回的 tensor 预留 response 对象和输出 buffer，相当于先把回信信封准备好，等推理完成再填内容。
- **t = +10 ms — scheduler/queue 异步车道** (`qa/L0_batcher/queue_timeout_test.py` L76–L80; `qa/L0_metrics/metrics_queue_size_test.py` L130–L200)。请求进入模型队列；dynamic batcher（动态批处理，会把多个小请求拼成一批）可能为了凑 batch 而等待。此时 `nv_inference_pending_request_count` 这类 pending 指标会反映它还在排队。
- **t = +2 s — 排队等待/观测异步车道** (`qa/L0_batcher/queue_timeout_test.py` L78–L80; `qa/L0_metrics/metrics_queue_size_test.py` L181–L200)。模型 slot 仍被前面的请求占着，所以新请求继续等待；测试故意 sleep 让队列状态稳定，再从 `/metrics` 读到队列里还有 pending 请求。
- **t = +4 s — queue policy/timeout 异步车道** (`qa/L0_batcher/queue_timeout_test.py` L80–L86; `qa/L0_model_queue/model_queue_test.py` L200–L300)。队列策略的计时器到期：按配置可以 `DELAY`（继续等）或 `REJECT`（拒绝）；测试里客户端最终拿到 `UNAVAILABLE` 和 “Request timeout expired”。
- **t = +4 s — callback/response 异步车道** (`qa/L0_batcher/queue_timeout_test.py` L55–L62, L74–L86)。服务端完成后调用 `callback(result, error)`；`response["responded"]` 变成 `True`，`result` 是 `None`，`error` 是带状态码的 `InferenceServerException`。用户看到的是“请求超时”，不是模型输出。
- **t = +4.1 s — metrics/failure 异步车道** (`qa/L0_model_queue/model_queue_test.py` L100–L125, L230–L300)。失败计数器更新，`nv_inference_request_failure` 按 `REJECTED`/`OTHER` 等原因累加；测试直接抓 `/metrics` 文本来断言这些副作用已经落地。

## 2. 这条轨迹揭示什么

这条轨迹说明，异步系统的“已受理”只覆盖 enqueue 这一步；真正结果由一条跨 gRPC handler、scheduler queue、queue policy、response allocator 和 metrics 的状态机决定。超时不是网络错误，而是队列策略产生的一种正式异步结果，必须沿 callback 和 metrics 两条车道传出去。测试按 `L0_*` 分开验证每条车道，也说明排错要同时看队列、回调、指标和缓存，不能只看一次 HTTP/gRPC 返回值。

## 3. 同一套异步层的其他触发方式

- **用户点击“取消”** (`qa/L0_request_cancellation/scheduler_test.py` L74–L94, L143–L205)。用户点“取消”时，客户端调用 `queue_future.cancel()`，把取消信号送进同一条 gRPC 流。服务端 `Process` 收到 cancellation notification 后走 `HandleCancellation`，排队中的请求被移出队列；如果是 sequence backlog，取消一个还会取消整个 sequence。稍后 callback 收到 `CANCELLED`，`CANCELED` 指标加一，而且这个错误响应不会进缓存，后面相同请求仍会真正执行。
- **换个触发点：这次不是客户端取消，而是客户端用 HTTP/SSE 请求一段会分段返回的文本流** (`qa/L0_sagemaker/sagemaker_generate_stream_test.py` L51–L93)。`requests.post` 带 `Accept: text/event-stream`，服务端不是回一个完整 JSON，而是持续发 SSE 事件；`sseclient` 逐个读事件并拼接。这里新增的是 HTTP/SSE 和 decoupled 流式响应车道，用户会在几秒内看到一段段文本片段落地。
- **再换一个不需要用户点击的触发点：模型内部达到阈值后自己取消一条 BLS 响应流** (`qa/L0_backend_python/decoupled/models/decoupled_bls_async_cancel/1/model.py` L47–L91)。`execute` 里不断累加 `response_stream` 的输出，`response_sum >= max_sum` 时调用 `response_stream.cancel()`；下游 `response_sender_until_cancelled` 如果忽略取消就继续发，但调用方已经不再收。这里新增的是 backend/BLS 内部取消车道：没有新用户请求，取消由模型自己的业务阈值触发。
