# Chapter 2: LLMEngine

第 1 章里，你的脚本只写了一个 `for` 循环，把 32 条 prompt 扔进 [LLM](01_llm.md)，回来时屏幕上已经排好了 32 段文字。那一章我们把 [LLM](01_llm.md) 拆开看过：它只做三件事——tokenize、把请求塞进引擎、把引擎吐出的 token 拼回字符串。真正干活的不是它。

那么问题来了：`_run_engine` 里那个看起来平平无奇的循环

```python
while True:
    unfinished = self.llm_engine.has_unfinished_requests()
    step_outputs = self.llm_engine.step() if unfinished else self.llm_engine.flush_inflight_reqs()
```

**`step()` 到底做了什么？** 为什么这 32 条长度不同、进度不同、有的刚进来有的已经写了 180 个 token 的请求，能被同一个 `step()` 一起往前推一格？显存不够的时候，它凭什么知道该踢谁？

把 `LLM` 当成点餐前台，那 `LLMEngine` 就是**餐厅经理**：它不炒菜（不碰任何矩阵乘法），但它决定今晚接几桌、哪几桌先上、后厨有几口锅、食材仓还够不够下一轮。所有决策都收敛到 `step()` 这一个函数里。

---

## 一、开工之前：经理先清点家当

`LLMEngine.__init__` 是一条很长的装配线，读起来像装修清单。它按顺序做这些事：

1. 拆四份配置：`model_config`、`cache_config`、`parallel_config`、`scheduler_config`；
2. 拿 tokenizer（注意：引擎自己持有 tokenizer，但 `add_request` 只收 token id）；
3. `_init_workers()` 起 GPU 进程（`deepinfer/engine/llm_engine.py:255`）；
4. `_run_workers("load_model", ...)` 把权重搬到卡上；
5. `_init_cache()` 摸清显存余量，决定能开多少个 KV block（`deepinfer/engine/llm_engine.py:262`）；
6. 造 `BlockManager`、`Scheduler`、`SequenceMetadataPool`；
7. 造一个 `DeferredRelease`，专门管"什么时候才能把对象还回池子"。

第 5 步值得停一下。引擎不是拍脑袋决定 block 数量的，它先**试跑一遍**：

```python
self._run_workers("profile_num_available_blocks")
num_gpu_blocks = self.cache_config.num_gpu_blocks
if num_gpu_blocks <= 0:
    raise ValueError("No available memory for the cache blocks. ...")
max_seq_len = int(self.cache_config.block_size * num_gpu_blocks * 0.8)
```

`profile_run` 会拿 `max_num_seqs` 条假请求、总共 `max_num_batched_tokens` 个 token 真跑一次前向，量出峰值显存，再用剩余的显存反推能切成多少块 KV cache。多卡时所有 worker 各算一遍，取最小值——保证每张卡都放得下。

这个数字是整个引擎的**并发天花板**。它一旦定死，后面所有的调度、抢占、`FINISHED_PREEMPTED`，都是在这个预算里做的取舍。`BlockManager` 会在 [BlockManager](05_blockmanager.md) 里细讲，你现在只要记住：**block 就是食材仓里的格子，一个格子装 `block_size` 个 token 的 KV。**

---

## 二、订单进来：`add_request` 的三道手续

前台（[LLM](01_llm.md)）把字符串换成 token id 之后，调用 `engine.add_request(...)`。经理拿到订单做三件事。

**第一件，补齐默认参数。** 比如把 `sampling_params.eos_id` 填上引擎自己的 `eos_id`。这样下游采样器不用再回头问 tokenizer 要。

**第二件，多模态预处理。** 若模型带视觉能力，`multi_modal_processor.overwrite_prompt(...)` 会把占位 token 替换成真正展开的图像 token 序列。纯文本请求直接跳过。

**第三件，校验 token 是否合法。** 这一步很短但很关键：

```python
if prompt_token_ids.size == 0:
    raise ValueError("prompt must not be empty")

if min_token_id < 0 or max_token_id >= max_valid_token_id:
    logger.info(f"Drop request {request_id} from {user_id} due to invalid token ...")
    return None
```

注意这里的处理方式有两种：空 prompt 直接 `raise`，因为那是调用方的 bug；而越界 token 只是 `logger.info` 然后 `return None`——因为线上流量里真会有脏数据，一条脏请求不该把整个引擎带崩。

三道手续走完，引擎 `new` 一个 [Sequence](03_sequence.md)，交给 `Scheduler` 的 waiting 队列。到这里为止，引擎**没有做任何计算**，只做了一次转换和一次校验。这是刻意的边界：**引擎内部的世界里只有 token id，没有字符串。**

---

## 三、`step()`：一轮出餐

现在到正题。一次 `step()` 有五个角色参与，我们先把它们的关系画出来：

```mermaid
sequenceDiagram
    participant L as LLM
    participant E as LLMEngine
    participant S as Scheduler
    participant B as BlockManager
    participant W as Worker
    L->>E: add request with prompt token ids
    E->>S: enqueue sequence into waiting queue
    loop each step
        E->>S: schedule next batch
        S->>B: allocate KV blocks
        B-->>S: block table
        S-->>E: scheduled sequences
        E->>W: execute model step
        W-->>E: sampled tokens
        E->>S: append tokens and finish check
    end
    E-->>L: request outputs
```

拆成四拍来看。

**第一拍：调度。** `scheduler.schedule()` 返回一个 `SchedulerOutputs`，里面装着这一步要跑哪些 seq、这一步是 prompt 步还是 decode 步、每个 seq 要读哪些 block、`num_batched_tokens` 是多少。这一步是纯 CPU 计算，不碰 GPU。细节在 [Scheduler](04_scheduler.md)。

**第二拍：打包。** 引擎把 seq 列表转成 `SequenceMetadata`——这是给 GPU 侧看的轻量快照，只带 forward 需要的字段（token ids、block_table、seqlen_q/k、sampling 标量），不带整个 `Sequence` 对象的全部历史。为什么要多这一层？因为 `Sequence` 是长期存活的，而 `SequenceMetadata` 每步借一次、用完就还，走对象池。

**第三拍：执行。** 交给 driver worker 的 `execute_model_step`（`deepinfer/worker/worker.py:84`）。这个函数里写着清清楚楚的四拍循环，注释就贴在函数顶部：

```python
# 1. forward curr step
# 2. post process prev step
# 3. sample curr step
# 4. post process curr step
```

第 2 步插在第 1 步和第 3 步之间，是 **ZOS（zero-overhead scheduling）** 的手笔：把上一步的采样结果后处理，挪到这一步的前向计算期间做，让 CPU 干活和 GPU 干活重叠。这条流水线的细节在 [Worker](06_worker.md) 和 [ModelRunner](07_modelrunner.md)。

**第四拍：回写。** 采样出的 token 追加回 `Sequence`，检查是否命中 `max_tokens` 或 EOS，命中就把状态改成 `FINISHED_*` 并释放 block。

有个小细节值得初学者注意：`step()` 返回的不是 `RequestOutput` 对象数组，而是 `np.uint64` 的**指针数组**——对象本体还在引擎的 `request_output_pool` 里。所以 [LLM](01_llm.md) 的 `_run_engine` 里必须写 `RequestOutput.clone(raw_output)` 才能安全持有。这不是故弄玄虚，是为了避免每步都做一次 Python 对象的分配和回收。

---

## 四、一条请求的一生：状态机

上面反复出现 `FINISHED_*`。它们定义在 C++ 侧：

```cpp
enum class SequenceStatus {
    WAITING,
    RUNNING,
    SWAPPED,
    FINISHED_STOPPED,
    FINISHED_LENGTH_CAPPED,
    ...
};
```

（`csrc/engine/sequence.hpp:30`）

关键设计在紧跟着的那一行：

```cpp
inline bool is_finished(SequenceStatus status) { return status >= SequenceStatus::FINISHED_STOPPED; }
```

用**枚举顺序**做区间判断，而不是写一串 `||`。这样以后再加一个新的结束原因，只要把它排在 `FINISHED_STOPPED` 后面，所有"是否结束"的判断自动正确。很多引擎会漏掉某一个结束态导致请求永远不回收，这个小技巧就是在防这个 bug。

常见的几种结局：

| 状态 | 含义 | 谁会触发 |
| --- | --- | --- |
| `FINISHED_STOPPED` | 采样到 EOS | 采样器 |
| `FINISHED_LENGTH_CAPPED` | 达到 `max_tokens` | 调度器 |
| `FINISHED_IGNORED` | prompt 太长，直接拒 | 调度器 `_schedule_prefill` |
| `FINISHED_PREEMPTED` | KV 不够，被踢出重算 | 调度器 |
| `FINISHED_ABORTED` | 外部主动取消 | `abort_sequence` |

`FINISHED_PREEMPTED` 是最有意思的一个。它意味着"这条请求没做完，但我不想给你显存了"。引擎会把它扔回 waiting 队列，等以后重新 prefill。代价是**已经算过的 KV 白算了**，要重算；收益是**高优先级/低占用的请求能继续跑**。这是吞吐和公平性之间的一次硬碰硬的交易。

---

## 五、三种人格：NORMAL / PROMPT / COMPLETION

`EngineType` 让 `LLMEngine` 有三种工作模式：

- `NORMAL`：既做 prefill 也做 decode，离线评测就是这种；
- `PROMPT`：只做 prefill，算完把 KV 传出去；
- `COMPLETION`：只做 decode，从别人那里收 KV。

后两种合起来就是 PD 分离（Prefill / Decode disaggregation）。

有意思的是 `NORMAL` 模式下的调度决策。在数据并行（DP）组里，所有 rank 必须是同一种步型——要么全做 prefill，要么全做 decode，否则有的 rank 在算 prompt、有的在算 decode，通信对不上。于是 `_schedule()` 里有一场**投票**：

```cpp
bool is_any_point = (decode_step != 0) && (decode_step % prefill_any_attempt_interval == 0);
bool is_all_point = (decode_step % prefill_attempt_interval == 0);
...
do_prefill = (_dp_allreduce(want ? 1 : 0, c10d::ReduceOp::MIN) == 1);
```

（`csrc/engine/scheduler.hpp` 中的 `_schedule`，「行号待核」）

两类投票点：ALL 点要求全员都有 prefill 活才做（防止一个人干活九个人陪跑），ANY 点只要有一个 rank 有活就集体做（防止某个孤立 rank 的 prompt 被饿死）。这个机制在两处 `_dp_allreduce` 之间还夹了第二轮回投——确认这轮真的排出了东西，否则退回 decode。不然就会出现"running 队列满 + waiting 非空 → 空 prompt step → decode_step 归零 → 再投票 → 再空手"的死循环。

---

## 六、`DeferredRelease`：为什么不能立刻还东西

回到第二拍提到的对象池。每步产出的 `SequenceMetadata` 和 `RequestOutput` 都是借来的，用完要还。但"用完"的时间点并不等于 `step()` 结束的时间点——调用方（上层 Python）还没读完。

于是引擎做了一个 `DeferredRelease`：`step()` 里只做 `collect`（把要还的东西记下来），真正的 `release` 推迟到下一轮的 `pre_sampler_sync`，正好和 GPU 计算重叠。它还顺手处理了 block 的 `unpin`——克隆出来的 block 要等 clone kernel 跑完才能解引用，所以记一个 CUDA event，`synchronize()` 之后再还。

不做这一步会怎样？轻则读到被下一个请求覆写的内存，重则整个 batch 的结果串味。这类 bug 在测试里几乎不出现，只在压测时偶发——是最难查的那一种。

---

## 设计取舍

**为什么调度器在 C++ 而引擎在 Python？**
`step()` 每几十微秒就要跑一次，调度里包含对 waiting/running 队列的遍历、block 分配、DP 投票。放在 Python 里，GIL 和解释器开销会直接吃掉几个点的吞吐。于是 `Scheduler`、`BlockManager` 这些"每步都跑、逻辑纯粹、要加锁"的部分被搬到 C++（`csrc/engine/scheduler.hpp`），而"生命周期长、要跟 Python 生态打交道"的部分（tokenizer、worker 管理、输出组装）留在 Python。代价是**跨语言边界**：`SchedulerOutputs` 的字段要手工在 pybind 里暴露，`clone_states` 这类 vector 甚至是"借用存储"——Python 侧必须在下一次 `schedule()` 之前消费完，否则被清空。这是个很脆的约定。

**为什么 `add_request` 只收 token id？**
把 tokenize 挡在引擎外面，引擎就变成了一个纯粹的数字处理器：不依赖 transformers，不依赖具体 tokenizer 实现，可以独立测。代价是每个调用方（离线 `LLM`、未来的在线服务）都必须自己先 tokenize 一遍。

**为什么是 iteration-level 而不是 request-level batching？**
按请求分批的话，一个 batch 里最长的请求决定了整批的完成时间，短请求全在陪跑。按步分批，每一步重新组 batch，短请求做完立刻退出，新请求立刻补位。代价是状态机变复杂、每个 seq 的进度都要单独跟踪、还要处理"这一步到底是 prompt 还是 decode"的步型问题。vLLM 之后几乎所有主流引擎都选了这个方向，因为它对吞吐的提升是数量级的。

**代价与失效模式。**
KV 池耗尽时，引擎只能抢占——踢掉占用最多的请求，扔回 waiting。如果被踢的请求特别长，重算成本会很高，形成"越长的请求越容易被踢、越容易被踢越算不完"的饥饿。所以 `SchedulerConfig` 里有个 `stop_preempted_request` 开关：干脆不重算，直接以 `insufficient_system_resource` 结束掉。这是把"公平"换成了"可预测的失败"。

---

## 面试视角

**Q1：`LLMEngine` 和 `Scheduler` 的职责边界在哪？**

答：`LLMEngine` 是生命周期与资源的所有者——它持有 tokenizer、worker、`BlockManager`、对象池，负责把一个请求从"进来"管到"出去"。`Scheduler` 是纯粹的策略执行者，它只回答"这一步跑哪些 seq"，不持有任何跨步状态的所有权（seq 对象是共享指针）。这样拆分的好处是调度策略可以独立替换、独立测试；代价是两者的接口 `SchedulerOutputs` 变成了一份很重的契约，字段一改两边都要动。
*常见误区*：以为调度器负责分配显存。实际上分配是 `BlockManager` 做的，调度器只是调用 `can_allocate_nolock` 做决策。

**Q2：为什么需要 iteration-level scheduling？**

答：因为请求长度方差极大。按请求分批时，一个 batch 的实际耗时由最长的请求决定，GPU 在短请求结束后就空转。按步分批后，每步重新组 batch，短请求退出、新请求补位，GPU 利用率显著提高。代价是每步都要重新做一次调度决策（CPU 开销），且在 DP 场景下还要保证组内步型一致。
*常见误区*：说"按步调度就没有 padding 浪费了"。实际上 decode 阶段仍然要做 CUDA graph 的 batch padding，浪费只是从"尾部空转"变成了"pad 行"。

**Q3：请求被抢占（preempted）之后会发生什么？**

答：状态被置为 `FINISHED_PREEMPTED`，引擎把它从 running 队列取出、释放 block、重新塞回 waiting 队列，下一轮重新走 prefill。已经算过的 KV 全部丢弃，要重算——所以抢占是有实际成本的，尤其是长 prompt。如果配置了 `stop_preempted_request`，则不再重算，直接以失败结束，把不确定性换成了确定性。
*常见误区*：以为抢占是"把 KV 换到 CPU"。那是 swap，是另一条路径；这里的默认行为是 recompute。

**Q4：`DeferredRelease` 解决什么问题？不用会怎样？**

答：解决"对象池回收时机"和"调用方读取时机"不一致的问题。`step()` 返回的是池子里对象的指针，上层还没读完。如果当场归还，下一轮的对象分配可能复用同一块内存，上层读到的是别人的数据。`DeferredRelease` 把归还推迟到下一轮 `pre_sampler_sync`，顺便和 GPU 计算 overlap，还顺带处理了 block unpin 依赖的 CUDA event 同步。
*常见误区*：以为它是为了性能。性能是顺带的，首要目的是正确性。

**Q5：PD 分离下，为什么 DP 组内要投票决定步型？**

答：因为 DP 组内每一步都要走集合通信。如果 rank 0 在算 prefill、rank 1 在算 decode，两者的 tensor 形状和通信时机都对不上，allreduce 会挂死。所以必须全组统一步型。ALL 点要求全员有活才做，避免陪跑；ANY 点给孤立 rank 兜底，防止它的 prompt 饿死。投票之后还要再投一次，确认这轮真的排出了东西——否则空 prompt 会把 `decode_step` 清零，形成死循环。
*常见误区*：以为投票只是性能优化。它首先是正确性约束。

---

一条请求进来、被调度、被前向、被采样、被判断是否结束、被释放——整条路径上，每一拍都在操作同一个对象：那个装着 token ids、block_table 和状态的 `Sequence`。

它是引擎内部唯一贯穿始终的实体，也是下一章的主角。你可能会好奇：为什么它要同时存原始 token 和 compressed token？为什么 `block_table` 要预留容量？为什么一个 `Sequence` 可以被 fork 成两个分支？

这些问题的答案，藏在 [Sequence](03_sequence.md) 里。