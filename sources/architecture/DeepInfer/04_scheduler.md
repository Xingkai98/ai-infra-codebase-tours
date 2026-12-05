# Chapter 4: Scheduler

早高峰的十字路口，四个方向同时来车。如果红绿灯只认「谁先到谁先走」，那么一辆左转大货车就能把后面二十辆直行车全部堵死——直行车明明一秒就能过，却要陪着货车等它慢慢挪。

LLM 推理集群的入口就是这个路口。第 1 章的脚本一次性丢进 32 条 prompt，长度从 8 个 token 到 3000 个 token 不等；有的请求刚落地，有的已经写了 180 个 token 眼看就要 EOS。GPU 只有一张（或者说，一个 DP rank 上的一份算力），KV cache 只有固定数量的 block。**谁先上、谁后上、这一步到底让哪些请求通过路口**——这就是 `Scheduler` 的全部工作。

第 2 章我们把 [LLMEngine](02_llmengine.md) 的 `step()` 当黑盒看过一眼；第 3 章我们跟着 [Sequence](03_sequence.md) 学会了怎么读一张「订单单」。这一章我们打开订单夹，看经理怎么排菜。

> 说明：本章的 `path:line` 引用对应写作时的代码快照，行号可能随版本漂移；如果对不上，请按函数名搜索。

---

## 一、Scheduler 坐在哪里

在 `LLMEngine.__init__` 装配线的末尾，有这样一行：

```python
# deepinfer/engine/llm_engine.py:186
self.scheduler = self._create_scheduler()
```

构造它的时候，引擎把家底一股脑递了过去：`block_manager`（KV 块的账本）、`state_manager`（state 槽位的账本）、`tokenizer.eos_token_id`、`PG.data_parallel_group()`、以及整份 `SchedulerConfig`。这些东西拼起来，就是调度器能看见的**全部世界**。

注意它**没有**拿到什么：没有 `model`，没有 `torch.Tensor`，没有 `gpu_cache`。`Scheduler` 是一个定义在 `csrc/engine/scheduler.hpp` 里的纯 C++ 结构体，它一个 kernel 都不发射。它唯一的产出是一个叫 `SchedulerOutputs` 的清单：

```cpp
// csrc/engine/scheduler.hpp（SchedulerOutputs 成员裁剪）
std::vector<SequencePtr> scheduled_seqs;
bool prompt_run;          // 这一步是 prefill 还是 decode
int num_batched_tokens;   // 这一步总共要看多少个 query token
std::vector<SequencePtr> finished_seqs;
std::vector<SequencePtr> ignored_seqs;
```

`Worker` 拿到这份清单才会去算，[ModelRunner](07_modelrunner.md) 才会去准备 [InputMetadata](08_inputmetadata.md)。所以调度器的角色非常像**交通调度员**：他不修路、不开车，他只决定「这一批放哪几辆车过、朝哪个方向过」。

---

## 二、三个候车区

调度器内部只有三个 `deque`，名字起得非常直白：

| 队列 | 含义 | 类比 |
|---|---|---|
| `waiting` | 请求已登记，prompt 还没跑过 prefill | 候机厅里还没登机的人 |
| `running` | 已经跑过 prefill，正在一步步 decode | 已经登机、飞机在滑行 |
| `prompted` | prefill 已经发出去但结果还没回来 | 正在过安检，人还没到登机口 |

```cpp
// csrc/engine/scheduler.hpp
int get_num_unfinished_seqs() { return waiting.size() + running.size() + prompted.size(); }
bool has_unfinished_seqs() { return get_num_unfinished_seqs() > 0; }
```

第 1 章里 `_run_engine` 那个 `while True` 循环靠的就是 `has_unfinished_seqs()`——三个队列全空，整个推理才结束。

请求进来时走的是 `add_sequence`：

```cpp
// csrc/engine/scheduler.hpp（节选）
void add_sequence(std::shared_ptr<Sequence> seq) {
    seq->request.arrival_time = get_timestamp_ms();
    if (engine_type == EngineType::NORMAL) {
        seq->reserve_output_tokens();
        seq->cache.block_table.reserve(_block_table_capacity(*seq));
    }
    waiting.push_back(std::move(seq));
}
```

这两行 `reserve` 值得停一下。`reserve_output_tokens()` 按 `max_tokens` 预留输出长度的容量，`_block_table_capacity` 按「prompt + max_tokens 最多要多少个 block」预留 block table 的容量。目的只有一个：**让 decode 路径上永远不要发生 vector 扩容**。decode 每步只产 1 个 token，任何一次 `malloc` 的相对开销都会被放大成毫秒级的抖动。

---

## 三、一步之内，先决定「方向」

`_schedule()` 是调度器的总入口。前两件事是「清场」和「上锁」：

```cpp
// csrc/engine/scheduler.hpp
std::unique_ptr<SchedulerOutputs> _schedule() {
    py::gil_scoped_release release;
    BlockManagerMutexAcquire acquire{block_manager, state_manager};
    clone_states.clear();
    zero_states.clear();
    clone_blocks.clear();
    tokens_chunked_prefill_remaining = 0;
```

`py::gil_scoped_release` 释放 Python GIL——因为接下来这段是纯 C++ 计算，不该被 Python 挡住。`BlockManagerMutexAcquire` 是一把锁，把 KV 账本锁住，防止别的线程在这一步中途改账。

然后按引擎类型分三路：

```cpp
// csrc/engine/scheduler.hpp（节选）
switch (engine_type) {
case EngineType::PROMPT:     return _schedule_prefill(acquire);
case EngineType::COMPLETION: return _schedule_decode(acquire);
case EngineType::NORMAL:     /* 投票 */ break;
}
```

`PROMPT` 和 `COMPLETION` 是 PD 分离（Prefill-Decode disaggregation）的产物：一台机器专门做 prefill，一台专门做 decode。它们的调度毫无悬念，只有一件事可做。

麻烦的是 `NORMAL`——一台机器两种活都干，那么**这一步到底是 prefill 还是 decode**？

### 为什么要投票

在数据并行（DP）下，多个 rank 是绑在一起跑的。如果 rank 0 想跑 prefill、rank 1 想跑 decode，那么下一步的集合通信（allreduce、allgather）就会对不上——一个 rank 在等 prompt 的 broadcast，另一个 rank 已经在等 decode 的梯度，直接卡死。

所以步型必须全组一致。DeepInfer 的做法是**每步用一次 allreduce 投票**：

```cpp
// csrc/engine/scheduler.hpp（节选）
bool want = (get_gpu_cache_usage() <= GPU_CACHE_PREFILL_WATERMARK)
            && _has_prefill_waiting();
bool do_prefill;
if (is_any_point) {
    do_prefill = (_dp_allreduce(want ? 0 : 1, c10d::ReduceOp::MIN) == 0);  // ANY
} else {
    do_prefill = (_dp_allreduce(want ? 1 : 0, c10d::ReduceOp::MIN) == 1);  // ALL
}
```

这里有两个开关：

- `GPU_CACHE_PREFILL_WATERMARK = 0.9f`（`csrc/engine/scheduler.hpp:76`）：KV cache 已经用掉 90% 以上，就不要再灌新请求了，先把现有的 decode 完、把块腾出来。
- `_has_prefill_waiting()`：只看 `waiting.front()`，因为 `schedule.schedulable` 是单调的——队头不可调度，后面全部不可调度。只查队头能省掉一次全队列扫描。

### ALL 点和 ANY 点

如果每步都投票问「有人想 prefill 吗」，结果会是一个病态的平均：只要有 rank 手上有活，全组就跟着做 prefill，decode 的进度被无限打断。

所以 DeepInfer 设了两个**尝试点**：

- **ALL 点**（每 `prefill_attempt_interval` 个 decode step 一次）：必须全员都有活才做。防止「一个 rank 干活、其余 rank 陪跑空 prompt step」。
- **ANY 点**（每 `prefill_any_attempt_interval` 个 decode step 一次）：只要任一 rank 有活就一起做。这是给孤立 rank 的兜底，保证它的 prefill 最多等这么多个 decode step。

`SchedulerConfig._verify_args` 里要求这两个间隔都 `>= 1`（`deepinfer/config.py:230` 附近）。

### 第二轮投票：一个真实的死循环

第一轮投票只看「waiting 非空」。但 `_schedule_prefill` **有可能空手而归**——`running` 满了、KV 块不够了、队头 prompt 超长被 ignored 了。如果这时硬做一个空 prompt step，`decode_step` 会被清零，下一步又落在 ALL 点上，又投票，又空手……永远在投票。

代码里把这个坑写在了注释里，并加了第二轮 allreduce：

```cpp
// csrc/engine/scheduler.hpp（节选）
bool any_scheduled = (_dp_allreduce(outputs ? 0 : 1, c10d::ReduceOp::MIN) == 0);
if (!any_scheduled) {
    return _schedule_decode(acquire);
}
if (outputs) { return outputs; }
// 组内确有 rank 在做 prompt：本 rank 陪跑空 prompt step 保持步型一致
return _make_outputs({}, true, 0, {}, {}, {}, 0);
```

第二轮投票回答的是另一个问题：「**组里真的有人排出活了吗**」。如果全组都空手，就老老实实转 decode。这个细节说明调度器的复杂度不在「选哪个序列」，而在「多机多卡下怎么保证所有 rank 走同一条分支」。

```mermaid
sequenceDiagram
    participant L as LLM
    participant E as Engine
    participant S as Sched
    participant B as BlockMgr
    participant W as Worker

    L->>E: add request with prompt tokens
    E->>S: push sequence into waiting queue
    L->>E: call step
    E->>S: schedule for this step
    S->>S: vote prefill or decode across data parallel ranks
    S->>B: check whether KV blocks can be allocated
    B-->>S: ok or wait later
    S->>S: pick sequences and build scheduler outputs
    S-->>E: return scheduled list and batched token count
    E->>W: execute model step with the list
    W-->>E: return finished and updated requests
    E-->>L: append new tokens to output
```

---

## 四、prefill 调度：逐条过安检

`_schedule_prefill` 的核心是一个 `while (!waiting.empty())` 循环，从队头开始一条条尝试。它是本章最长的函数，但逻辑其实是一串**短路条件**：任何一条不满足就 `break`（等下一轮）或者 `ignored`（这条请求永远跑不了）。

按顺序：

**1）已经判死的直接扔进 ignored。** 被 abort 的、多模态处理失败的（`FINISHED_VE_FAILED`）、结构化输出失败的（`FINISHED_SO_FAILED`），不占 GPU，直接带 `finish_reason` 回传给调用方。

**2）队头不可调度就整体停下。** `if (!seq->schedule.schedulable) break;`——这是前面说的单调性假设。

**3）prompt 超长直接拒绝。**

```cpp
// csrc/engine/scheduler.hpp（节选）
if (seqlen > prompt_limit) {
    LOG_WARN("Input prompt ({} tokens, request_id {}) is too long ...", ...);
    seq->schedule.status = SequenceStatus::FINISHED_IGNORED;
    ignored_seqs.push_back(seq);
    waiting.pop_front();
    continue;
}
```

`prompt_limit` 的定义耐人寻味：

```cpp
prompt_limit = chunked_prefill ? max_model_len
                               : std::min(max_model_len, max_num_batched_tokens);
```

不开 chunked prefill 时，一条 prompt 必须**一次性**塞进一个 step 的 token 预算里。所以 `SchedulerConfig._verify_args` 才会在非 chunked 模式下要求 `max_num_batched_tokens >= max_model_len`——不然长 prompt 永远进不来。

**4）KV 块够不够？三种答案。**

```cpp
// csrc/engine/scheduler.hpp（节选）
auto can_allocate = _can_allocate_with_state(seq->get_num_blocks());
if (can_allocate == AllocStatus::LATER) {
    break;                       // 现在不够，等 decode 腾出来
} else if (can_allocate == AllocStatus::NEVER) {
    seq->schedule.status = SequenceStatus::FINISHED_IGNORED;  // 永远不够，拒了
    ...
}
```

`LATER` 和 `NEVER` 的区别是整个调度器的呼吸节奏所在：`LATER` 意味着「再等等就有」，所以 `break` 停在这里；`NEVER` 意味着「这条请求比整个 KV cache 还大」，只能拒。`_can_allocate_with_state` 还多做了一件事：如果 state 槽位（压缩注意力用的 state）开不出来，也按 `LATER` 处理——两本账要一起看。

**5）prefix cache 命中和 fork。** 如果 `seq->cache.block_table` 非空，或者 `branch_id` 以 `_` 开头，说明这条请求的 prompt 前缀已经在别人的块里了。这时不需要重新分配 prompt 的块，只需要为「新增的那一段」分配，并且把父请求的 state 克隆一份（`_clone_state`）。这是 prefix caching 的收益落地点。

**6）prompt 数量上限。** `num_curr_seqs + 1 > max_num_prompts` 就停。`max_num_prompts = max_num_seqs`，因为一条 prompt 至少要占一个序列槽位。

**7）attention 成本上限。** 这一条最容易被忽略：

```cpp
// csrc/engine/scheduler.hpp（节选）
if (prefill_sum_seqlen_k_remain < seq->get_len()) {
    LOG_WARN("prefill_sum_seqlen_k will exceed limit ({})", prefill_max_sum_seqlen_k);
    break;
} else {
    prefill_sum_seqlen_k_remain -= seq->get_len();
}
```

`max_num_batched_tokens` 限的是 **query 侧**的 token 数（Q 的长度），但 prefill 的计算量约等于 `sum(seqlen_q × seqlen_k)`。一条 100 token 的 prompt 去 attend 一段 128k 的 prefix cache，Q 只有 100，K 有 128k，attention 的 FLOPs 是 12.8M 而不是 10k。所以调度器额外维护一个 `prefill_max_sum_seqlen_k` 预算，按 `seq->get_len()`（即本步会看到的 K 总长）扣减。**只控 Q 不控 K，是新手最容易踩的性能坑。**

**8）切块（chunked prefill）。**

```cpp
// csrc/engine/scheduler.hpp（节选）
if (seq_workload > (max_num_batched_tokens - num_batched_tokens) / cp_align * cp_align) {
    new_workload = std::min(seq_workload,
                            (max_num_batched_tokens - num_batched_tokens) / cp_align * cp_align);
    seqlen_q = new_workload;
}
```

`/ cp_align * cp_align` 是向下取整到 CP（context parallel）的对齐粒度——`cp_align = cp_size > 1 ? cp_size * 2 : 1`。CP 切分要求 token 数能整除，所以预算也要跟着对齐。

**9）多模态不能切在图片中间。** `_adjust_chunk_size` 负责这件事：图片在 `token_ids` 里的布局是 `IMAGE + IMAGE_PAD × N`，如果切点正好落在 `IMAGE_PAD` 中间，ViT 特征就会和 LLM 侧对不齐。函数要么往前收缩（把整个图片挪到下一块），要么往后扩展（把整张图完整包含进来）。

**10）最后一道闸。**

```cpp
// csrc/engine/scheduler.hpp（节选）
bool is_chunked = seqlen_q < seq_workload;
if (is_chunked && !chunked_prefill) { break; }
if (seqlen_q < std::max(lookahead_tokens, 1)) { break; }
```

`lookahead_tokens` 是 MTP（投机解码）需要的前瞻窗口，一个块至少要能塞下它。

走完全部十关，才会执行真正带副作用的提交：

```cpp
// csrc/engine/scheduler.hpp（节选）
num_batched_tokens += (seqlen_q + cp_align - 1) / cp_align * cp_align;
if (seq->cache.block_table.empty()) { acquire.allocate_seq(*seq); }
```

**注意这个设计：所有检查都是无副作用的，所有副作用集中在最后一段。** 这样当你在第 7 关 `break` 时，前面 6 关什么都没改，队头序列干干净净地等着下一轮。如果反过来「边检查边分配」，一个中途 `break` 就会留下半个分配出去的块表，需要回滚逻辑——那是 bug 的温床。

---

## 五、decode 调度：不够了踢谁

`_schedule_decode` 的完整实现不在本章的代码切片里（「待核」），但从 `Sequence` 结构和配置项能反推出它的形状。

decode 步的每一行都很「瘦」：每条序列只贡献 1 个 query token（开 MTP 时是 `1 + nextn` 个），但每条都要读自己完整的 KV cache。所以 decode 的瓶颈不是算力，是**块的数量**。

当 `running` 队列里的序列要的块超过 `block_manager` 的存量时，调度器必须做一次选择——**抢占（preemption）**：

```cpp
// csrc/engine/sequence.hpp：FINISHED_PREEMPTED 的 finish_reason
case SequenceStatus::FINISHED_PREEMPTED:
    return "insufficient_system_resource";
```

`Sequence` 为此准备了专门的复位方法：

```cpp
// csrc/engine/sequence.hpp（节选）
void reset_for_recompute() {
    cache.reset_for_recompute();    // 丢掉 block_table / num_tokens / swa_valid_start
    schedule.reset_for_recompute();
    mtp.reset_for_recompute();      // 清 draft tokens，但保留 accepted_tokens
}
```

这套接口说明：**被抢占的序列之后要重新 prefill 一遍**。它已经算出来的 KV 全部作废，之前花的算力白扔。所以抢占是最后手段，不是第一选择。

两种策略并存，由 `stop_preempted_request` 决定：

- `false`（离线推理默认，见 `deepinfer/entrypoints/llm.py:63` 的 `kwargs.setdefault("stop_preempted_request", False)`）：把序列踢回 `waiting`，之后重算。
- `true`：直接终止，返回 `finish_reason = "insufficient_system_resource"`。

而 `COMPLETION` 引擎**必须** `true`：

```cpp
// csrc/engine/scheduler.hpp（节选）
TORCH_CHECK(engine_type != EngineType::COMPLETION || stop_preempted_request,
    "COMPLETION engine cannot recompute preempted requests (no prefill channel); "
    "it must be deployed with stop_preempted_request=true (--stop-preempted-request)");
```

因为 PD 分离里的 decode 机器根本没有 prefill 通道，抢占后无处可重算，只能杀。这条 `TORCH_CHECK` 是启动期的硬拦截——比运行到一半才发现「这个请求永远回不来」要好得多。

至于踢谁，`sequence.hpp` 里 `FINISHED_PREEMPTED` 的注释给了方向：「如果 kvcache 即将溢出，则占用 kvcache 最多的任务，会被我们强制终止」。踢占用最多的，能一次腾出最大的空间，代价是这条请求的沉没成本最高——这是「腾空间效率」和「公平性」之间的取舍。

---

## 六、产出清单

`SchedulerOutputs` 除了前面看的四个字段，还有一批给性能统计用的：

```cpp
// csrc/engine/scheduler.hpp（SchedulerOutputs 成员裁剪）
int64_t sum_seqlen_qxk;   // sum(seqlen_q × seqlen_k)，attention 的真实成本
int max_seqlen_k;
int min_seqlen_k;
double attn_tflops;
double total_tflops;      // 调度时刻的 MFU 估计，不可变
int num_cached_tokens_gpu;
```

`sum_seqlen_qxk` 就是前面 `prefill_max_sum_seqlen_k` 预算在事后算出来的实际值，交给 `StatsLogger` 折算成 MFU 记录下来。

还有三个引用字段：

```cpp
// csrc/engine/scheduler.hpp（节选）
const std::vector<int> &clone_states;
const std::vector<int> &clone_blocks;
const std::vector<int> &zero_states;
```

它们指向 `Scheduler` 自己的成员，是**借用**而非拷贝。这就是为什么 `_schedule()` 开头要 `clear()` 一遍，注释也写得很清楚：「Python 侧必须在下一次 schedule 前消费完」。零拷贝换来的是生命周期约束——一个典型的 C++ 性能优化代价。

---

## 设计取舍

**1）调度器用 C++ 写，不用 Python。**
decode 每步只产 1 个 token，一步的 GPU 时间可能是 3~8 ms。如果调度逻辑在 Python 里，`py::gil` 的获取释放、`Sequence` 对象的属性访问、`deque` 的引用计数，加起来很容易吃掉 1 ms 以上——相对开销 20%。写成 C++ 结构体后，`_schedule()` 第一件事就是 `py::gil_scoped_release`，整段决策不碰解释器。代价是：调试困难（没有 `pdb`）、跨语言边界要手工做 pybind 转换、`Sequence` 的字段必须镜像两份（Python 一份、C++ 一份）。

**2）步型用 allreduce 投票，不用中心协调者。**
替代方案是起一个单独的调度服务，统一决定全局步型。但那要多一跳网络、多一个故障点，并且和 DP 的集合通信本身没有协同。用 `allreduce(MIN)` 的好处是：它天然和后续的模型集合通信走同一条 NCCL 通道，两次投票的延迟被完全隐藏在上一层的计算后面。代价是：所有 rank 必须严格同步——任意一个 rank 卡住，全组陪等，没有「降级到单机」的退路。

**3）prefill 和 decode 不混批。**
混批理论上能提高 GPU 利用率，但会毁掉 ITL（inter-token latency）：一条 32k 的 prompt 会让同批次里所有 decode 请求的下一步多等几百毫秒。分开跑，decode 的延迟是稳定的；代价是 prefill 步里 decode 的算力闲置，prefill 步里 memory-bound 的 KV 读带宽也没人用。真正想要两者兼得，就要上 PD 分离（`EngineType::PROMPT` / `COMPLETION`）——那是用机器换 SLO。

**4）chunked prefill 是把双刃剑。**
它把长 prompt 切成多步，让 decode 不必等一整个 prefill。代价是：切块处要维护 `chunk_checkpoints`；多模态要额外做 `_adjust_chunk_size`；每一步都要重新读一遍已缓存的 KV；并且 `prefill_max_sum_seqlen_k` 的预算要跨块累计。如果拿不到收益（比如全是短 prompt 的负载），开 chunked prefill 纯属增加复杂度和降低吞吐。

**5）抢占优先「重算」而不是「换出」。**
另一条路是把被抢占序列的 KV 块 swap 到 CPU 内存，之后 swap 回来。DeepInfer 选择了重算（`reset_for_recompute`），说明在这套硬件上，**PCIe 带宽的重传成本 > 一次 prefill 的重算成本**。这条结论对长 prompt 不成立——一条 32k prompt 重算一次可能就是几百毫秒。所以真实系统里通常是混合策略：短序列换出，长序列重算。

**6）检查无副作用，提交集中在最后。**
`_schedule_prefill` 里十道关卡全部只读，`num_batched_tokens`、`allocate_seq`、`status` 的修改集中在确认调度之后。这消除了「中途 `break` 需要回滚」的整类 bug，代价是代码看起来「先判断后执行」两段式，读者必须读到末尾才知道副作用发生在哪。

---

## 面试视角

**Q1：continuous batching 和 static batching 的本质区别是什么？**

答案骨架：static batching 是「凑一批，等最长的那条跑完，再凑下一批」。它有两个致命问题——padding 浪费（短序列要补到最长）和队头阻塞（一条 200 token 的请求要陪一条 2000 token 的请求等 10 倍时间）。continuous batching 是**每个 step 重新组批**：这一步跑哪些序列、每条看多少 token，都由调度器在 `_schedule()` 里重新决定，一条序列结束后立刻腾出槽位给新来的。关键机制是 `SchedulerOutputs.num_batched_tokens` 每步重算，而不是在批创建时固定。

常见错误答案：说「continuous batching 就是动态 batch size」。batch size 只是表象——真正的变化是**批的边界从「请求生命周期」下沉到了「单个 step」**，所以每条序列的进度可以完全不同。

**Q2：为什么 prefill 和 decode 要分开调度？chunked prefill 解决了什么？**

答案骨架：prefill 是 compute-bound（一个大 GEMM 吃满 tensor core，Q 长度等于 prompt 长度）；decode 是 memory-bound（每步只算 1 个 token，但要把整份 KV cache 从 HBM 读一遍）。混在一起，kernel 选型两头不讨好，而且 prefill 的长计算会把 decode 的 ITL 顶到几百毫秒。chunked prefill 把长 prompt 切成不超过 `max_num_batched_tokens` 剩余预算的小块，让 decode 有机会插进来，把 ITL 控制在稳定范围。代价是每块要重新读已缓存的 KV，以及 `_adjust_chunk_size` 这类多模态边界处理。

常见错误答案：说「chunked prefill 就是流式输出 prompt」。它和流式输出完全无关——流式输出是 tokenizer/前端的事，chunked prefill 是调度层的切批。

**Q3：KV cache 不够时调度器怎么办？**

答案骨架：三层递进。第一层是**不让它不够**——`GPU_CACHE_PREFILL_WATERMARK = 0.9` 让 prefill 在水位高时让路，`prefill_max_sum_seqlen_k` 控住单步 attention 成本。第二层是**拒绝**——`_can_allocate_with_state` 返回 `NEVER` 时直接 `FINISHED_IGNORED`。第三层才是**抢占**——把 `running` 里的序列踢掉，标 `FINISHED_PREEMPTED`，之后要么重算（`reset_for_recompute`），要么直接终止（`stop_preempted_request=true`）。`COMPLETION` 引擎因为没有 prefill 通道，必须选终止。

常见错误答案：把 preemption 说成「换出到 CPU」。DeepInfer 这里走的是重算路线，`reset_for_recompute` 会清空 `block_table`、`num_tokens`、`swa_valid_start`，说明 KV 是被丢弃而不是搬运。

**Q4：DP 下多个 rank 怎么保证这一步做同一种活？为什么要两次投票？**

答案骨架：第一步用 `_dp_allreduce(want ? 1 : 0, MIN)` 决定步型，分 ALL 点和 ANY 点：ALL 点要求全员有活才做（防止陪跑），ANY 点是兜底（防止孤立 rank 饿死）。第二次投票回答的是另一个问题——`want` 只看 `waiting` 非空，但 `_schedule_prefill` 可能因为 slot 满或 KV 不够而空手。如果全组都空手还硬做 prompt step，`decode_step` 会被清零，下一步又落在 ALL 点，形成死循环。所以第二轮 `allreduce` 确认「组里真有 rank 排出了活」，没有就转 decode。

常见错误答案：只说「用 allreduce 投票保证一致」，漏掉第二轮。这个漏掉在面试里是明显的——因为第一轮投票根本无法保证 `_schedule_prefill` 会成功。

**Q5：prefix caching 命中后，调度器要做哪些特殊处理？**

答案骨架：判断条件是 `seq->cache.block_table` 非空或者 `branch_id` 以 `_` 开头。命中后，prompt 那一段的块不用重新分配，只需要为新增部分分配（`get_num_blocks() - num_reserve_blocks`）。同时要 `_clone_state`：为 fork 出的序列分配新的 state 槽位，把（旧 state, 新 state）记进 `clone_states`；如果 `num_tokens % block_size` 有尾巴，还要把最后一个不完整的块复制一份（`clone_blocks` 记录 src→dst）。所有这些克隆动作都在 `SchedulerOutputs` 里以「待执行」的形式传给 `Worker`，调度器自己不碰 GPU。

常见错误答案：以为命中后连 `num_prompt_tokens` 都不用算。实际上 `num_prompt_tokens = seq->get_len() - seq->cache.num_tokens` 正是「命中之后还剩多少个 token 要跑」，命中越多这个值越小。

---

调度器已经把清单开好了：这一步跑这几条，是 prefill 还是 decode，每条要看多少 token。但是——`_can_allocate_with_state` 凭什么说「现在不够，等一等」？那个 `AllocStatus::LATER` 背后，是谁在数块、谁在归还块、谁在判断一个 8 token 的请求要占几个 128 token 的块？

翻过这一页，就是账本本身。

下一章：[BlockManager](05_blockmanager.md)。