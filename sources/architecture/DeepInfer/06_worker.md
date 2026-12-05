# Chapter 6: Worker

凌晨两点半，你的脚本已经跑完 32 条 prompt。屏幕上是 32 段文字，整整齐齐。可如果你在 `LLM.generate` 里打断点，会看到一个很奇怪的瞬间：`LLMEngine.step()` 返回了一串 `RequestOutput`，但模型前向、采样、后处理这些事，在 `LLMEngine` 的代码里几乎看不到。

它们去哪儿了？

答案是：`LLMEngine` 把这一 step 的“订单”交给了一个 GPU 上的执行者——`Worker`。如果 [LLMEngine](02_llmengine.md) 是餐厅经理，[Scheduler](04_scheduler.md) 决定这一轮让哪些客人上菜，[BlockManager](05_blockmanager.md) 管货架，那么 `Worker` 就是厨房里真正掌勺的厨师：开火、翻炒、装盘。经理不会翻锅，货架管理员不会翻锅，只有厨师会。

这一章我们就进后厨，看 `Worker` 如何把一个调度结果变成一行行 token。

---

## 一、Worker 坐在哪里

先回到 [LLMEngine](02_llmengine.md) 的装配线。引擎初始化时会创建 worker：

```python
# deepinfer/engine/llm_engine.py:186（行号待核，按 _create_scheduler 附近搜索）
self.scheduler = self._create_scheduler()
```

而 worker 的创建更早，在 `_init_workers` 里。非 driver 的 CP rank 会被 `SpawnProcessWithCrashHeader` 拉成子进程；rank 0 的 driver worker 则直接留在主进程里，因为采样、结构化输出、请求输出组装都需要在 driver 上完成。这个设计很像厨房：配菜间可以有很多个，但最后按铃出餐的只有一个窗口。

`Worker` 自己不决定“这一轮做几道菜”。它拿到的是 [Scheduler](04_scheduler.md) 已经排好的 `SchedulerOutputs`，以及这一步要执行的 `SequenceMetadata` 列表。它也不决定 KV cache 放在哪，那是 [BlockManager](05_blockmanager.md) 的账本。`Worker` 的职责窄得多，也硬得多：

1. 在当前 GPU 上跑模型前向；
2. 对采样结果做后处理；
3. 把 token 变成引擎能读的 `RequestOutput`；
4. 如果开了 ZOS，还要把“上一步的后处理”藏到“当前步的前向”后面。

这就是本章的主线。

---

## 二、一个统一入口：execute_model_step

打开 `deepinfer/worker/worker.py`，你会看到 `Worker.execute_model_step`。它是所有 step 的统一入口：prompt 步、decode 步、ZOS 开或关、甚至 placeholder 空跑，都走它。

```python
def execute_model_step(
    self,
    is_prompt: bool,
    is_placeholder: bool,
    seq_metadata_list: list[SequenceMetadata] | None = None,
    scheduler_outputs: SchedulerOutputs | None = None,
) -> np.ndarray[np.uint64]:
```

这个签名里的每个参数都值得解释：

- `is_prompt`：这一步是 prefill 还是 decode。prefill 要处理整段 prompt，decode 通常每个请求只进一个 token。
- `is_placeholder`：这一步是不是 CUDA graph 的 padding 空跑。graph 的 batch size 是固定的，真实 batch 不够时要用 dummy 请求补齐。
- `seq_metadata_list`：这一步真正要执行的请求元数据。它来自 [Sequence](03_sequence.md)，但已经裁剪成“本 step 需要看见的视图”。
- `scheduler_outputs`：调度器的完整输出，包含 finished、ignored、clone 等副作用信息。

返回值是 `np.ndarray[np.uint64]`——不是 Python 的 `RequestOutput` 对象，而是一组指针。为什么？因为请求输出由 C++ 对象池管理，`Worker` 只负责把指针交回引擎，具体克隆和释放由引擎侧控制。这个细节我们后面讲 `post_process` 时再展开。

`execute_model_step` 的函数体顺序非常关键。它不是“前向 → 采样 → 后处理”这么直白，而是：

1. 先跑**当前步**的 forward；
2. 再 post-process **上一步**；
3. 再 sample **当前步**；
4. 最后根据配置，决定当前步的 post-process 是当场做，还是留到下一步。

这个“错位”就是 ZOS（zero overhead scheduling）的核心。我们一步一步看。

---

## 三、第一步：把当前步送进 GPU

`execute_model_step` 一开始会先算 `total_q`，然后调用 `_correct_seqlens_qk`。如果是 driver worker 且不是 placeholder，它还要在 ZOS 下按上一步的采样结果修正 `seqlens_q/k`。

然后才是真正的模型执行：

```python
main_model_output = self.model_runner.execute_main_model(
    seq_metadata_list,
    self.gpu_cache,
    metadata_zos=metadata_zos,
    total_q=total_q,
)
```

`ModelRunner.execute_main_model` 在 `deepinfer/worker/model_runner.py:267（行号待核，按 execute_main_model 搜索）` 附近。它做两件事：准备 `InputMetadata`，然后 launch forward。如果这一步命中 CUDA graph，它会 replay 已捕获的 graph；否则走 eager 路径。

这里有一个很重要的工程约束：`execute_main_model` 内部**不允许出现 CUDA synchronize**。注释里写得很清楚，`IMPORTANT: This function must NOT contain any cuda synchronize.`。为什么？因为整个 Worker 的流水线是靠“异步 launch + 事件同步”来隐藏 CPU 开销的。如果 forward 里同步一次，后面的 overlap 全部失效，吞吐会立刻掉下来。

`ModelRunner` 会把输入 metadata、模型输出、graph size 打包成 `MainModelOutput` 返回。`Worker` 拿到之后，把 `model_output` 包进 `Movable`，然后立刻进入第二步：post-process 上一步。

---

## 四、第二步：为什么要先处理上一步

这是 ZOS 最反直觉的地方。当前步的 forward 已经 launch 出去了，GPU 正在算；此时 CPU 不干等，而是去处理上一步的采样结果。

```python
request_outputs = self._post_process_step(self.prev_step_state)
```

`_post_process_step` 在 `deepinfer/worker/worker.py:151（行号待核，按 _post_process_step 搜索）` 附近。它先对 `sample_end_evt` 做同步。这个 event 是上一步采样结束时记录的。由于 CUDA stream 的顺序性，上一步采样一定在当前步 forward 之前完成；所以 CPU 等这个 event 时，当前步 forward 的 kernel 已经在 GPU 上排队甚至开始执行了。CPU 处理上一步的 token 拼接、logprobs、结构化输出状态时，GPU 正在跑当前步的矩阵乘法。

这就是“厨师一边等锅热，一边把上一盘菜装盘”的并行。

但这里有一个代价：**CPU 侧的元数据会滞后一步**。在普通 MTP 或变长 decode 中，上一步采样接受几个 token，会改变当前步实际要喂给模型的 `seqlen_q`。而 [Scheduler](04_scheduler.md) 在排这一步时只能乐观估计。于是 `Worker._correct_seqlens_qk` 要用上一步的 `sampler_output` 在 GPU 上修正 `seqlens_q/k`，必要时再把修正后的 `seqlens_q` D2H 回 CPU，供 sampler 的 CPU 侧输入使用。

这段逻辑在 `deepinfer/worker/worker.py:220（行号待核，按 _correct_seqlens_qk 搜索）` 附近。它不改变模型结构，但它是 ZOS 能成立的关键补丁：调度器可以先开枪，Worker 再按真实弹着点修正。

---

## 五、第三步：采样当前步

当前步 forward 的 `model_output` 拿到后，`Worker` 调用：

```python
sampler_output = self.model_runner.execute_sample(
    seq_metadata_list,
    input_metadata,
    model_output,
    self.gpu_cache,
)
```

`execute_sample` 在 `deepinfer/worker/model_runner.py:301（行号待核，按 execute_sample 搜索）` 附近。它先 `prepare_sampler_inputs`，再调用 `model.sample`。如果是 driver worker，采样会真正选出 token；如果是 CP follower，它只参与必要的集合通信，不产生最终采样结果。这也是为什么 `Worker` 要区分 `is_driver_worker`：采样是 driver 的特权，否则随机数、结构化输出 mask、logprobs 会在多个 rank 上产生不一致。

采样之前，`Worker` 还会调用 `engine_callbacks.pre_sampler_sync_fn(scheduler_outputs)`。这个回调来自 [LLMEngine](02_llmengine.md) 的 `DeferredRelease`，用来释放上一步延迟回收的 `SequenceMetadata`、`RequestOutput` 和 block pin。它被放在采样前，是为了让释放动作和 GPU 采样 overlap，而不是在关键路径上干等。

采样结束后，`Worker` 记录 `sample_end_evt`，把当前步状态打包成 `WorkerStepState`。这个状态里包含：

- `seq_metadata_list`：这一步的请求元数据；
- `scheduler_outputs`：调度输出；
- `sampler_output`：采样结果；
- `is_prompt` / `is_placeholder`：步型；
- `sample_end_evt`：采样完成事件；
- `forward_events` / `sample_events`：计时探针；
- `graph_size`：CUDA graph 的 batch size。

然后进入第四步：当前步的 post-process 是当场做，还是留到下一步？

---

## 六、第四步：当场装盘，还是留到下一步

代码是这样的：

```python
if is_prompt or not envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING:
    request_outputs = np.concatenate(
        [request_outputs, self._post_process_step(curr_step_state)]
    )
    self.prev_step_state = None
else:
    self.prev_step_state = curr_step_state
```

如果这一步是 prompt，或者没开 ZOS，那么当前步的 post-process 当场完成。因为 prompt 步通常不是吞吐瓶颈，而且 prompt 的 logprobs、结构化输出状态需要尽快落回请求对象。

如果这一步是 decode 且开了 ZOS，就把 `curr_step_state` 存进 `prev_step_state`。下一步的 `execute_model_step` 会在 launch 完 forward 之后，再来处理它。这样 post-process 的 CPU 开销就被藏到了下一次 forward 的 GPU 时间里。

注意：这不是“延迟一轮再返回给用户”。`LLM._run_engine` 会在 `has_unfinished_requests()` 为 false 时调用 `flush_inflight_reqs()`，把最后一个 `prev_step_state` 冲掉。`flush_inflight_reqs` 在 `deepinfer/worker/worker.py:218（行号待核，按 flush_inflight_reqs 搜索）` 附近。它本质上就是再调一次 `_post_process_step`，然后清空 `prev_step_state`。所以用户不会丢最后一段输出，只是最后一步会多一次同步。

`_post_process_step` 内部做三件事：

1. `sample_end_evt.synchronize()`，等采样完成；
2. `cuda_graph_timer.flush_out()`，把 graph 内的计时探针刷出来；
3. `model_runner.post_process(...)`，执行 sampler 注册的 `post_funcs`，更新 prompt logprobs，必要时调用 `engine_callbacks.post_process_fn` 生成 `RequestOutput` 指针。

`post_process_fn` 是 driver 上的引擎回调。它把 `WorkerStepState` 变成 `np.ndarray[np.uint64]`，也就是一组指向 C++ 请求输出池的指针。`LLM._run_engine` 收到这些指针后，会调用 `RequestOutput.clone(raw_output)` 克隆一份，因为下一 step 这些池对象就可能被回收。这个“指针 + 池 + 克隆”的设计，是为了避免每步都分配大量 Python 对象，同时保证调用方读到的数据在下一次释放前有效。

---

## 七、一张图看清一个 step

下面这张时序图把上面的四步串起来。注意箭头方向：`Engine` 只负责发车，`Worker` 负责执行，`Model Runner` 负责准备输入和 launch kernel，`GPU` 负责真正算，`Sampler` 负责选 token。

```mermaid
sequenceDiagram
    participant E as Engine
    participant W as Worker
    participant R as Model Runner
    participant G as GPU
    participant S as Sampler

    E->>W: dispatch scheduler outputs
    W->>R: forward current step
    R->>G: launch model kernels
    W->>W: post process previous step
    W->>S: sample current step
    S->>G: launch sampling kernels
    W->>W: post process current step
    W->>E: return request outputs
```

图中没有画出来的是“上一步”的状态。`Worker` 用 `prev_step_state` 把上一步的采样结果暂存起来，等到下一步 forward 已经 launch 之后再处理它。这个小小的延迟，就是 ZOS 的全部秘密。

---

## 八、placeholder 与 CUDA graph：为什么会有空跑

`execute_model_step` 里有一个 `is_placeholder` 分支。它不是给真实请求用的，而是给 CUDA graph 的 padding 用的。

CUDA graph 要求固定的 batch size。假设当前真实 batch 有 13 个请求，但 graph 选择的是 16，那么 `ModelRunner` 会补 3 个 placeholder `SequenceMetadata`。这些 placeholder 的 `request_id` 是 `PLACEHOLDER_REQUEST_ID`，`block_table` 指向 dummy block，`mtp_info_write_slot` 是 0，采样侧会跳过它们。

`Worker` 在 placeholder 分支里会构造一个假的 `seq_metadata_list`，然后照样跑 forward。这看起来是浪费算力，但换来了两个好处：

1. 不需要为每个 batch size 重新 capture graph；
2. 不需要在 decode 关键路径上做动态 shape 的 kernel launch。

代价是 graph 的 batch size 越大，padding 浪费越多。所以 `CudaGraphRunner` 会选择“不小于当前 batch 的最小 graph size”，而不是永远选最大 graph。这个选择逻辑在 `deepinfer/worker/model_runner.py:190（行号待核，按 cuda_graph_runner.select 搜索）` 附近。`Worker` 只负责把 `graph_size` 和 `total_q` 传给 runner，具体选哪个 graph 由 runner 决定。

这也体现了 Worker 的边界：它不优化 graph 选择，不决定 padding 策略，只执行。

---

## 九、driver 与 follower：为什么采样只在 driver 上

在多卡 CP（context parallel）场景里，`LLMEngine._init_workers` 会创建多个 worker。rank 0 是 driver，其他 rank 是 follower。它们都跑模型 forward，因为 CP 要把序列切到不同卡上做 attention；但采样只在 driver 上做。

为什么？因为采样涉及随机数、top-p、结构化输出 mask、logprobs 组装。如果每个 rank 都独立采样，随机数状态和 mask 状态很难保证逐 token 一致；一旦不一致，后续 decode 的输入就分叉了。所以设计上把采样收敛到 driver，follower 只参与必要的集合通信。

在 `ModelRunner._prepare_input` 里，driver 会准备 `InputMetadata`，然后通过 `broadcast_tensor_dict` 把 metadata 广播给 follower。follower 走 `_prepare_input_follower`，从广播里恢复 `InputMetadata`，再 launch forward。这段代码在 `deepinfer/worker/model_runner.py:235（行号待核，按 _prepare_input_follower 搜索）` 附近。

`Worker` 在这里的角色是“保证 driver 和 follower 的步调一致”。它不负责通信本身，通信由 `ModelRunner` 和 `PG` 完成；但 `Worker` 决定什么时候调用 forward、什么时候 sample、什么时候 post-process。如果 driver 和 follower 的步型不一致，整个 CP 组会卡在 collective 上。

---

## 十、设计取舍

### 1. 为什么要把 post-process 延迟一步

最直观的实现是“forward → sample → post-process”同步做完。这样代码简单，状态清晰，调试也容易。但 decode 阶段每步都要做 token 拼接、logprobs 拷贝、结构化输出状态更新，这些 CPU 工作会直接暴露在关键路径上。

ZOS 的选择是：把 post-process 延迟到下一步 forward 之后。此时 GPU 正在跑当前步的 kernel，CPU 可以安全地处理上一步的样本。代价是：

- 需要维护 `prev_step_state`，多一份状态；
- CPU 侧 `seqlens_q/k` 会滞后，需要 `_correct_seqlens_qk` 在 GPU 上修正；
- 最后一步需要 `flush_inflight_reqs` 兜底；
- 调试时看到的“当前 step 输出”其实对应上一步的采样结果，心智负担更高。

如果负载很轻，ZOS 的收益不明显，复杂度却是实打实的。所以代码里用 `envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING` 控制开关，prompt 步也直接走同步路径。

### 2. 为什么 Worker 不检查 KV cache 是否够用

`Worker` 拿到 `seq_metadata_list` 后，默认 [Scheduler](04_scheduler.md) 和 [BlockManager](05_blockmanager.md) 已经保证了 KV block 可分配。它不会在 forward 前再检查一遍“会不会 OOM”。

这是职责分离的取舍。如果 Worker 也做资源检查，那么调度器和执行器就要共享同一套 block 账本，锁和状态同步会变得非常复杂；而且调度器已经持有 `BlockManagerMutex`，Worker 再查一遍等于重复劳动。代价是：一旦调度器估算错误，OOM 会直接在 Worker 的 kernel launch 上爆出来，错误信息不如调度器层清晰。所以生产环境里，`gpu_memory_utilization`、`max_num_batched_tokens`、`max_num_seqs` 这些参数要留足余量，不能把调度器逼到边界。

### 3. 为什么采样只在 driver 上做

把采样放到每个 rank 上，看似能并行，但实际上会引入随机数一致性和结构化输出状态同步问题。DeepInfer 的选择是“计算可以并行，决策必须单点”。driver 采样后，通过后续的输入广播让 follower 对齐。代价是 driver 的采样 kernel 成为单点，但在 decode 阶段，采样本身的算力开销远小于模型 forward，所以这个单点通常不是瓶颈。

### 4. placeholder 的浪费值不值

placeholder 会浪费一部分 GPU 算力，但换来的是稳定的 CUDA graph 执行路径。如果没有 placeholder，每个 batch size 都要走 eager 或重新 capture graph，kernel launch 开销和 graph 管理复杂度会更高。这个取舍在 decode 阶段尤其明显：decode 的每步计算量小，kernel launch 占比高，graph 的稳定性比几个 padding token 的算力更重要。

---

## 十一、面试视角

### Q1：Worker 和 ModelRunner 的职责边界是什么？

**回答骨架**：`Worker` 是 step 级编排器，决定 forward、post-process、sample 的顺序，维护 `prev_step_state` 和引擎回调；`ModelRunner` 是模型执行器，负责准备 `InputMetadata`、选择 CUDA graph、launch forward 和 sample kernel。`Worker` 不碰模型层，`ModelRunner` 不决定 step 的宏观顺序。边界的关键是“谁拥有跨 step 的状态”。

**常见误区**：把 `Worker` 说成“包含模型层的类”。实际上模型在 `ModelRunner.model` 里，`Worker` 只是调用它。

### Q2：为什么 ZOS 下要先 forward 当前步，再 post-process 上一步？

**回答骨架**：因为 CUDA 是异步的。当前步 forward launch 后，GPU 开始排队执行；此时 CPU 去等上一步的 `sample_end_evt`，等到了就处理上一步的采样结果。这样 CPU 后处理和 GPU 当前步 forward 重叠。代价是 CPU 元数据滞后，需要 `_correct_seqlens_qk` 修正。prompt 步和非 ZOS 步不走这个延迟路径。

**常见误区**：认为 post-process 永远延迟一步。实际上只有 ZOS decode 步才延迟，prompt 步当场做。

### Q3：ZOS 下 CPU 侧的 seqlens 为什么会不准？

**回答骨架**：调度器排步时只能乐观估计 MTP 接受几个 token；真实接受数要等上一步采样结束才知道。Worker 用上一步的 `sampler_output` 在 GPU 上修正 `seqlens_q/k`，必要时 D2H 回 CPU 供 sampler 使用。这就是 `_correct_seqlens_qk` 和 `prepare_zos_inputs` 存在的原因。

**常见误区**：认为调度器知道精确的 `seqlen_q`。在变长 decode 和 MTP 下，调度器只知道上界。

### Q4：placeholder step 是什么，为什么需要它？

**回答骨架**：placeholder 是 CUDA graph 的 padding 请求，用来把真实 batch 补到 graph 固定的 batch size。它用 dummy `SequenceMetadata`，block table 指向保留的 dummy block，采样侧会跳过。没有它，就要为每个 batch size 重新 capture graph，或者退回 eager，decode 的 kernel launch 开销会上升。

**常见误区**：把 placeholder 当成“用户请求的 padding token”。它不是用户请求，是执行层的空跑。

### Q5：`post_process_fn` 返回的 `uint64` 指针是什么？

**回答骨架**：它是 C++ `RequestOutputPool` 里对象的地址。`Worker` 只把指针交回引擎，引擎侧再 `RequestOutput.clone` 克隆一份，因为池对象在下一步可能被释放。这样做是为了避免每步分配大量 Python 对象，同时保证调用方读到稳定数据。`LLM._run_engine` 里的 `clone` 就是为此存在的。

**常见误区**：直接把指针当 Python 对象持有，或者在 clone 前跨 step 保存引用。池对象生命周期不由 Python GC 管理，很容易读到已回收内存。

---

## 十二、把厨房串起来

现在再回看 [LLMEngine](02_llmengine.md) 的 `step()`，你会看到一条完整的链路：

- [Scheduler](04_scheduler.md) 决定这一轮做 prefill 还是 decode，选哪些请求；
- [BlockManager](05_blockmanager.md) 保证这些请求的 KV block 可分配；
- `Worker` 拿着 `SchedulerOutputs` 和 `SequenceMetadata`，在 GPU 上跑 forward、sample、post-process；
- `post_process_fn` 把采样结果变成 `RequestOutput` 指针，交回 [LLM](01_llm.md) 拼成字符串。

`Worker` 不聪明，但它很稳。它不决定菜单，不决定货架，只负责把这一道菜做熟、装盘、按铃。

不过，`Worker` 自己也不直接碰模型层。它把“怎么准备输入张量、怎么选 CUDA graph、怎么把 `SequenceMetadata` 映射成 attention kernel 需要的 `block_tables` 和 `slot_mapping`”这些脏活，全部交给了下一个角色：`ModelRunner`。下一章，我们就打开这个“后厨配菜台”，看看 [ModelRunner](07_modelrunner.md) 如何把一张订单变成 GPU 能读的 `InputMetadata`。