# Chapter 3: Engine

想象一下这个场景：你不是在 Notebook 里发一句话，而是在跑一个客服系统。上午十点，200 个请求同时涌进来。有的用户只问「在吗」（3 个 token 就结束），有的用户贴了一整份 8000 token 的合同让你分析。GPU 只有一张，显存只够放下这么多 KV cache，模型的权重也不会变。

现在问一个问题：**这一毫秒，先算哪几个请求？**

前台 [Pipeline](01_pipeline.md) 不知道，它只负责接单和端菜。中央调度室 [AsyncEngine](02_asyncengine.md) 也不知道，它管的是模型、tokenizer、会话这些「场地事务」。真正站在灶台前、盯着所有订单、决定这一锅下多少料、下一个先炒谁的，是本章的主角 `Engine`。

先把边界说清楚：`Engine` 特指 **PyTorch 后端**的那位厨师长。如果你把 `backend` 换成 `turbomind`，同样的订单会走进另一间厨房，那是下一章 [TurboMind](04_turbomind.md) 的事。

## 1. 从 AsyncEngine 跳进来的最后一次

第 2 章说过，`AsyncEngine` 会在构造函数里根据 `backend` 参数选一个「真引擎」。PyTorch 这条分支落在 `_build_pytorch` 上：`lmdeploy/serve/core/async_engine.py:192` 先判断 `backend == 'pytorch'`，然后进入 `_build_pytorch`（`lmdeploy/serve/core/async_engine.py:252`）。这个方法本身没有做任何聪明事，只是导入并转发：

```python
from lmdeploy.pytorch.engine import Engine
return Engine.from_pretrained(model_path,
                              engine_config=backend_config,
                              speculative_config=speculative_config,
                              trust_remote_code=trust_remote_code,
                              **kwargs)
```

导入语句在 `lmdeploy/serve/core/async_engine.py:259`，`from_pretrained` 的调用紧随其后。真正有意思的是 `from_pretrained` 内部的分叉：如果 `enable_mp_engine` 打开，多个 GPU 的 worker 会各自持有一个 `Engine`，由上层做代理；否则就是单进程里跑一个 `Engine`。这段内部逻辑本次片段没有包含 `lmdeploy/pytorch/engine/engine.py`，因此具体行号和分支细节**待核**。本章只讲单进程这条线，因为它是所有形态的最小骨架——你把这条线读懂了，多进程只是把它复制几份。

## 2. 开火之前：`__init__` 里到底盘了什么货

厨师长上班第一件事不是炒菜，是盘货：看看今天到了什么食材、几个灶能用、排班表怎么定。`Engine.__init__` 就是这段盘货流程，顺序几乎不能换：先更新 engine config，再做 `EngineChecker` 体检，随后分别构建 scheduler config、cache config、backend config、dist config，最后建 executor、加载权重、建 `Scheduler` 和请求管理器。本次片段没有包含 `lmdeploy/pytorch/engine/engine.py`，所以这一段的具体行号、字段顺序和 `ConfigBuilder` 细节**待核**；但职责划分是清楚的。

前五六步是「把用户随手写的 `PytorchEngineConfig()` 变成一组互相自洽的专业配置」。用户可能只填了 `session_len=8192`，剩下的 `block_size`、`max_batches`、`num_gpu_blocks`、`world_size` 全靠这一层补齐并互相校验。`EngineChecker` 则是体检：显卡够不够、dtype 认不认、block 大小合不合法。体检不过，引擎就不开门——这是好事，总比跑到一半 OOM 强。

紧接着是建执行器：`build_executor` 干的是最重的那件事——加载权重、按张量并行切分、把 HF 的模型层换成 lmdeploy 自己的重写版本，并把权重真正搬上 GPU。换层这件事在 `lmdeploy/pytorch/models/llama.py` 里看得很直观：`build_qkv_proj` 把 q/k/v 三个投影融成一个（`lmdeploy/pytorch/models/llama.py:36`），`Attention` 直接吃 `past_key_value` 和 `attn_metadata`（`lmdeploy/pytorch/models/llama.py:53`）。这不是「兼容 HF」，这是「重画一张更适合 GPU 的厨房动线图」。

权重搬进来时还要做名字映射。`LlamaForCausalLM.load_weights` 里的 `stacked_params_mapping`（`lmdeploy/pytorch/models/llama.py:396`）把 HF 的 `q_proj`、`k_proj`、`v_proj` 映射到打包后的 `qkv_proj`，把 `gate_proj`、`up_proj` 映射到 `gate_up_proj`。这一步走完，模型才真正从「论文里的 Llama」变成「lmdeploy 厨房里的 Llama」。

然后才是排班表和点单窗口：`Scheduler` 是排班表，`RequestManager` 是传菜口，`self.async_loop` 是被注册进去的心跳函数。最后一行很关键：**请求不是被 `await` 出来的，而是被推进队列、由引擎自己在心跳里成批取走的**。这个选择后面会反复出现。`RequestManager` 的绑定细节本次片段未包含，**待核**。

顺带提一句 `gc.set_threshold` 那类调参。Python 默认的垃圾回收阈值会在最不该触发的时候触发，带来几十毫秒的尾延迟尖刺。把阈值调大是典型的「延迟敏感路径」手法——不优雅，但有效。原文提到的具体行号在本次片段中无法核实，**待核**。

## 3. 传菜口：四种单子

`_bind_request_manager` 短得可以整段贴出来，它绑定四种请求类型：**开桌**（`ADD_SESSION`）、**撤单**（`STOP_SESSION`）、**结账**（`END_SESSION`）、**下单**（`ADD_MESSAGE`）。没有第五种。你可能会想：那「生成下一个 token」呢？那不是一张新单子，那是同一张单子的后续动作，由调度器在内部推进。`RequestManager` 的绑定代码本次片段未包含，**待核**；但 Scheduler 侧的会话入口是可以核实的。

开桌对应 `Scheduler.add_session`（`lmdeploy/pytorch/paging/scheduler.py:284`），它创建一个 `SchedulerSession` 并放进 `sessions` 字典。查询对应 `Scheduler.get_session`（`lmdeploy/pytorch/paging/scheduler.py:295`），返回已有的 session owner，否则返回 `None`。所以幂等判断在调度器侧有明确落点：同一个 `session_id` 开两次桌不会静默创建两个会话。这种设计在 HTTP 服务里是刚需——客户端重试是常态。

`_on_add_message` 则是把「一条 user message」变成调度器能看懂的序列（`SchedulerSequence`）并挂到会话上。它的具体实现在 `lmdeploy/pytorch/engine/engine.py` 里那一长串回调中，本次片段未包含，**待核**；但职责很清楚：**把自然语言转成 KV cache 和 token 序列的账**。撤单和结账也落在 Scheduler 上：`stop_session`（`lmdeploy/pytorch/paging/scheduler.py:431`）停止会话内所有序列，`end_session`（`lmdeploy/pytorch/paging/scheduler.py:450`）结束序列并在空会话时移除 session。它们要处理正在进行的 KV load，避免 worker 还在写 GPU 内存时就把 block 标成可驱逐。

## 4. 一个 step 的全流程

现在把上面的零件串起来。引擎的心跳是 `async_loop`，它每一拍做四件事：收单、问排班、开火、出餐。

```mermaid
sequenceDiagram
    participant AE as AsyncEngine
    participant RM as RequestManager
    participant E as Engine
    participant S as Scheduler
    participant X as Executor

    AE->>RM: submit add message request
    RM->>E: enqueue and wake the main loop
    E->>S: schedule prefill / schedule_running
    S-->>E: running batch and paging maps
    E->>X: run one model step
    X-->>E: return logits and written cache blocks
    E-->>AE: stream one token back
```

第三步和第四步是全书最核心的交互。`Scheduler.schedule` 负责挑出这一轮要**预填充**的请求（`lmdeploy/pytorch/paging/scheduler.py:362`），而且它被刻意限制为只做 prefill：如果 `is_prefill` 为假，它会直接抛错，提示 decode 容量应该走 `schedule_running`。`Scheduler.schedule_running` 则负责给正在**解码**的请求扩容 KV，并返回 `valid_mask`（`list[bool]`，`lmdeploy/pytorch/paging/scheduler.py:396`）。`Scheduler.schedule` 返回 `SchedulerOutput`，其定义如下（`lmdeploy/pytorch/paging/scheduler.py:46`）：

```python
@dataclass
class SchedulerOutput:
    running: SeqList
    swap_in_map: MapType
    swap_out_map: MapType
    copy_map: MapType
    connector_token_lens: tuple[int, ...] = ()
```

`running` 是这一锅下哪些料，后面三个 map 是备料调度：哪个 block 要从 CPU 搬回 GPU（`swap_in`）、哪个要搬走（`swap_out`）、哪个 block 要复制一份给共享前缀的请求（`copy`）。也就是说，**调度器不只是选请求，它同时在做显存的分页管理**。这部分展开就是第 5 章 [Scheduler](05_scheduler.md) 和第 6 章 [CacheEngine](06_cacheengine.md)。

拿到批次后，`self.executor` 跑一次前向，`sampling_strategy` 从 logits 里采样出下一个 token，然后回填响应。回填时有一次幂等保护：已经 `FINISH` 的响应不再重复投递。想象一下如果客户端已经收到「生成结束」，一秒后又收到一个 token，那会是多糟糕的体验。原文引用的 `response_reqs` 位于 `lmdeploy/pytorch/engine/engine.py`，本次片段未包含，**待核**；但「FINISH 后不重复投递」这个约束本身是成立的。

## 5. InferOutput：一张出餐票上写了什么

一次前向结束，引擎不会直接返回字符串，而是产出一个结构化的票：`InferOutput`。原文给出的字段包括 `session_id`、`resp`、`token_ids`、`finish`、`logits`、`cache_block_ids`。本次片段没有包含 `lmdeploy/pytorch/engine/engine.py` 中 `InferOutput` 的定义，因此字段顺序和默认值**待核**；但逐项看职责是清楚的。

`session_id` 是桌号；`resp` 是要端到出餐口的那盘菜；`token_ids` 是这一勺具体是什么（有些上层逻辑需要原始 token 而不是解码后的文本，比如 stop word 匹配、logprobs）；`finish` 说明这是不是最后一道；`logits` 留给需要打分或做约束解码的场景；`cache_block_ids` 是 PD 分离（prefill/decode 分到不同机器）时，把「备料在哪个筐里」递给下一台机器的凭据。一张出餐票上不只有菜，还有桌号、是否最后一道、用了哪个备料筐——这就是 `InferOutput` 的全部意义。它让「生成」这件事在系统内部是可追踪、可迁移、可审计的，而不只是一个字符串。

顺带看引擎对容量的自我认知。原文有一段算数：从 `num_gpu_blocks` 减去 reserved blocks，乘上 `block_size` 和 `dcp`，得到 `max_tokens`，再压到 `session_len` 上限。这段位于 `lmdeploy/pytorch/engine/engine.py`，本次片段未包含，具体行号和变量名**待核**；但它决定了你会不会被 OOM 打脸：**你能开多长的会话，不是配置说了算，是显存里真能放下多少个 block 说了算**。用户配了 32K，显存只够 8K，引擎会默默把上限压到 8K。

## 6. 设计取舍

**为什么拆成 config / executor / strategy / scheduler / request manager 五个件？**
因为它们的变更频率完全不同。`ConfigBuilder` 天天变（新模型、新量化），`Executor` 一年变几次（新硬件、新并行策略），`Scheduler` 的接口最稳定。合成一个 god object 的代价是：改一个默认值要重新理解全部代码。代价则是——初学者必须同时跳五个文件才能看懂一次前向，也就是你刚才经历的那段。

**为什么用队列 + 回调，而不是每个请求一个 coroutine 直接 `await forward()`？**
因为 batch。一个请求一次前向是最浪费 GPU 的做法；要拼 batch，就必须有一个「攒一攒再发车」的地方。`RequestManager` 就是那个攒的地方。代价是：单请求延迟变高（要等凑批），并且调度器成了单点——Python 侧的 GIL 加上单线程调度，在几千 QPS 时会先于 GPU 成为瓶颈。所以生产部署常见的是多副本 + 前置负载均衡，而不是一个巨大的 `Engine`。

**为什么 prefill 和 decode 要分开调度？**
两者的资源画像完全相反。prefill 是计算密集、一次吃几千 token、几乎不吃 KV 增长；decode 是访存密集、一次一个 token、每一步都要读写整个 KV。混在一起排，会让 decode 的尾延迟被长 prefill 拖垮。代价是显式区分带来了状态机复杂度（`WAITING` / `RUNNING` / `STOPPED` / `MIGRATION_WAITING` 等等，见 `lmdeploy/pytorch/paging/scheduler.py` 里的状态分支）。收益是尾延迟更可预测，调度器也能在 `schedule` 和 `schedule_running` 两条路径上分别做容量检查。

**`empty_init` 和 sleeping tags 又是怎么回事？**
`AsyncEngine` 这一层确实维护了 `is_sleeping` 和 `sleeping_tags`：`lmdeploy/serve/core/async_engine.py:203` 在 `empty_init` 时把标签初始化为 `{'weights', 'kv_cache'}`，`sleep()` 和 `wakeup()` 再按标签唤醒。它允许引擎先空着起来，权重和 KV cache 分两批唤醒，甚至中途 `sleep` 掉腾显存。这是给「多模型共享一张卡」和「RL 训练里反复换权重」准备的。代价是：引擎多了一个「睡着了」的状态，所有入口都要判断。原文提到的 `_block_new_inputs()` 位于 `lmdeploy/pytorch/engine/engine.py`，本次片段未包含，**待核**；但状态机每多一个状态，边界 bug 就多一批，这个判断不变。

**最大的隐性成本**：`Engine` 是有状态的、长生命周期的、单实例的。这意味着它很难被当成无状态函数去水平扩展，也意味着一次崩溃会带走所有会话。整个架构的复杂度，一大半是在为这个中心化买单。

## 7. 面试视角

**Q1：`AsyncEngine` 和 `Engine` 为什么要分成两层？**

答题骨架：`AsyncEngine` 持有的是「跨后端的公共资产」——tokenizer、chat template、session manager、stop words、请求日志；`Engine` 持有的是「后端相关的重资产」——权重、executor、scheduler、KV cache。分层的收益是 `backend='turbomind'` 和 `backend='pytorch'` 可以共用同一套上层 API，`pipeline` 和 api_server 完全不需要知道底下是谁。片段里能看到 `AsyncEngine` 在构造时建 `SessionManager`（`lmdeploy/serve/core/async_engine.py:216`），而 PyTorch 分支只是把模型路径和配置转给 `Engine.from_pretrained`。代价是多一层转发和一个 `GenOut` / `InferOutput` 的转换成本。边界在于：凡是需要访问模型内部张量的逻辑，都必须在 `Engine` 这一层；凡是面向用户语义的（模板、停止词），都在 `AsyncEngine`。

常见错误答案：「为了解耦」。这等于没说。要具体到哪部分资产归谁，以及换后端时哪一层不用改。

**Q2：请求为什么走 `RequestManager` 队列 + 回调，而不是每个请求一个 coroutine？**

答题骨架：机制上，队列让引擎可以「攒批」，把同一拍里到达的请求拼成一次前向，GPU 利用率从个位数拉到几十个百分点。回调（`bind_func`）让请求类型的分发是查表而不是 `if/elif`，加一种请求类型不用改主循环。代价是单请求延迟增加了一个「等批」的时间片，并且调度器是单线程的。边界在于：当 batch 已经打满（受 `max_batch_size` 和 KV 显存限制）时，再多的 coroutine 也不会更快，只会让队列更长。

常见错误答案：「异步比同步快」。异步不创造算力，它只是让等待更高效；在 GPU 打满的情况下，异步反而增加了上下文切换和调度的开销。

**Q3：`Engine.__init__` 里为什么要把 scheduler/cache/backend/dist 四套配置分开构建？**

答题骨架：因为它们服务的对象不同。`scheduler_config` 管批大小和淘汰策略，`cache_config` 管 block 数量和形状，`backend_config` 管算子实现选择，`dist_config` 管进程组拓扑。分开的好处是每一套都能独立演进、独立校验；坏处是它们之间有隐式约束（比如 `block_size` 必须整除 `session_len`），只能靠在 `ConfigBuilder` 里集中收口。边界在于：如果你发现某个配置项同时出现在两套里，那基本是设计漏了。原文的 `Engine.__init__` 细节本次片段未包含，**待核**；但「变更频率不同、校验边界不同」这个理由不需要看行号也能成立。

常见错误答案：「为了代码整洁」。真正的理由是变更频率和校验边界，不是为了好看。

**Q4：prefill 和 decode 在同一个调度器里怎么区分？**

答题骨架：`Scheduler.schedule(is_prefill=True, ...)` 只跑预填充（`lmdeploy/pytorch/paging/scheduler.py:362`），`schedule_running(...)` 只给正在解码的序列扩容 KV 并返回有效性掩码（`lmdeploy/pytorch/paging/scheduler.py:396`）。这样分是**故意的**：prefill 的 batch 形状由「这一轮能塞下多少 token」决定，decode 的 batch 形状由「当前有哪些 running 序列还需要下一个 block」决定。把两者混在一个入口里，调度器就要在一个函数里同时处理两套容量账本，任何一个 prefill 长请求都可能把 decode 的尾延迟拖爆。代价是状态机更复杂：序列要在 `WAITING`、`RUNNING`、`STOPPED`、`MIGRATION_WAITING` 等状态之间迁移，任何一次迁移都要同时维护 block 所有权和 connector 的租约。

常见错误答案：「prefill 和 decode 只是 token 数不同，放在一起调度更简单。」真正的区别不只是 token 数，而是计算密集与访存密集两种资源画像；分开调度不是为了名字好听，而是为了让两条路径各自可预测。