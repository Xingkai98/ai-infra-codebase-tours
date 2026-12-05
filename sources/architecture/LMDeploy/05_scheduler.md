# Chapter 5: Scheduler

上午十点，200 个并发请求打进来。GPU 只有一张，KV cache 只够放下大约六十条 4K 上下文。此刻第 200 个请求刚到，第 1 个请求还在 decode 第 800 个 token。问题很具体：

**这一毫秒，谁来决定新请求能不能挤进来？谁来决定某个旧请求要腾出车位？谁来判断下一步该先喂哪几条序列给 GPU？**

上一章 [TurboMind](04_turbomind.md) 讲的是“另一间用专用设备的中央厨房”，这一章我们回到 PyTorch 后厨，看看站在灶台边的那位**停车场管理员**——`Scheduler`。它不管菜怎么炒（那是 [Engine](03_engine.md) 和后面的 [OpsBackend](07_opsbackend.md)、[AttentionImpl](08_attentionimpl.md) 的事），它只干两件事：**给每辆进来的车分配车位**，**在车位不够时决定谁进、谁等、谁走**。

## 1. 从 Engine 到 Scheduler 的最后一次跳转

`Engine.__init__` 里有一段不起眼但决定一切的构造（`lmdeploy/pytorch/engine/engine.py:216`）：

```python
self.scheduler = Scheduler(
    scheduler_config,
    cache_config,
    seq_meta=self.seq_meta,
    kv_connector=scheduler_connector,
)
```

这三个入参分别回答三个问题：

- `scheduler_config`：一次最多放几辆车进 prefill、几个进 decode（`max_batches`），超长 prefill 要不要切块，前缀缓存怎么驱逐。`Scheduler` 在初始化时把它保存为 `self.scheduler_config`（`lmdeploy/pytorch/paging/scheduler.py:90`）。
- `cache_config`：停车场总共有多少车位（`num_gpu_blocks`），每个车位能停多少 token（`block_size`），要不要做 prefix caching。`Scheduler` 同样直接保存为 `self.cache_config`（`lmdeploy/pytorch/paging/scheduler.py:91`）。
- `kv_connector`：如果这套系统做了 PD 分离（prefill 和 decode 分开部署），Scheduler 还要负责通过 connector 把 KV 从 A 楼搬到 B 楼。构造函数参数里对应 `kv_connector`（`lmdeploy/pytorch/paging/scheduler.py:78`），实例保存为 `self.kv_connector`（`lmdeploy/pytorch/paging/scheduler.py:93`）。

## 2. 停车场的三样道具

要理解 Scheduler，先认清它手里的三样东西：

1. **`SequenceManager`**：车辆登记册。`Scheduler` 在初始化时创建 `self.seq_manager = SequenceManager(seq_meta)`（`lmdeploy/pytorch/paging/scheduler.py:116`）。从片段看，`SeqList` 就是 `list[SchedulerSequence]`（`lmdeploy/pytorch/paging/scheduler.py:42`）；每个序列的字段细节在 `messages.py`，片段外待核。
2. **`BlockManager`**：车位管理员。它由 `build_block_manager(cache_config)` 创建（`lmdeploy/pytorch/paging/scheduler.py:123`），在 `schedule_running` 中通过 `self.block_manager.allocate(seq, prealloc_size)` 给正在 decode 的序列续车位（`lmdeploy/pytorch/paging/scheduler.py:423`）。`free` 与 copy 的完整实现片段外待核。
3. **`SequenceLifecycle`**：放行/回收流程。它在初始化时接收 `seq_manager`、`block_manager`、`state_manager` 等对象（`lmdeploy/pytorch/paging/scheduler.py:140`）。一条序列从 WAITING 到 RUNNING 到 STOPPED 的每一次状态迁移，都从这里走；具体迁移分支在 `seq_states.py`，片段外待核。

再加两件进阶道具：

- **`BlockTrie`**：前缀缓存索引。`Scheduler` 用 `self.block_trie = BlockTrie(...)` 创建它（`lmdeploy/pytorch/paging/scheduler.py:136`）。多个请求共享同一段 system prompt 时，trie 能让它们复用同一批 block；具体 hash 与节点结构片段外待核。
- **`StateManager`**：给 SSM 类模型（Mamba、Gated Delta）用的“非 KV 状态”存储。`Scheduler` 通过 `build_state_manager(self.cache_config)` 创建 `self.state_manager`（`lmdeploy/pytorch/paging/scheduler.py:118`），`schedule_running` 中还会判断 `isinstance(self.state_manager, SSMStateManager)`（`lmdeploy/pytorch/paging/scheduler.py:407`）。

另外，容量不足时的驱逐策略由 `eviction_helper` 承担：`Scheduler` 在初始化时用 `build_eviction_helper(...)` 构造它（`lmdeploy/pytorch/paging/scheduler.py:160`）。

## 3. 序列的几种状态

`Scheduler` 里几乎所有方法，都从“按状态捞序列”开始。文件里有一组一眼就能读懂的方法：

```python
def num_waiting(self) -> int:
    return self.seq_manager.num_sequences(MessageStatus.WAITING)

def num_running(self) -> int:
    return self.seq_manager.num_sequences(MessageStatus.RUNNING)
```

其中 `num_waiting` 在 `lmdeploy/pytorch/paging/scheduler.py:256`，`num_running` 在 `lmdeploy/pytorch/paging/scheduler.py:265`。按状态取序列列表的入口也很直接：`waiting` 属性取 WAITING（`lmdeploy/pytorch/paging/scheduler.py:240`），`hanging` 属性取 STOPPED（`lmdeploy/pytorch/paging/scheduler.py:244`）。

四个主要状态：

- **WAITING**：刚到、还没拿到车位。prefill 队列就住在这里，对应 `waiting` 属性（`lmdeploy/pytorch/paging/scheduler.py:240`）。
- **RUNNING**：已经拿到车位、正在 decode，每一步只新增 1 个 token。`schedule_running` 会检查 `seq.status != MessageStatus.RUNNING`（`lmdeploy/pytorch/paging/scheduler.py:404`）。
- **STOPPED**：请求结束，但 block 还没来得及回收。它属于 `hanging`（挂起待清理）队列，对应 `hanging` 属性（`lmdeploy/pytorch/paging/scheduler.py:244`）。
- **READY**：已分配资源但还没被本轮调度选中的中间态。片段里能看到 `num_ready()` 统计 READY（`lmdeploy/pytorch/paging/scheduler.py:262`），但完整状态迁移在 `seq_states.py`，待核。

另外还有 `WAITING_FOR_REMOTE_KVS`、`MIGRATION_WAITING`、`MIGRATION_DONE`，它们是给 PD 分离用的（见 `schedule_migration`，`lmdeploy/pytorch/paging/scheduler.py:303`），本章不展开，知道它们存在即可。`migration_waiting` 和 `migration_done` 分别有属性视图（`lmdeploy/pytorch/paging/scheduler.py:248`、`lmdeploy/pytorch/paging/scheduler.py:252`）。

## 4. 两个调度入口：prefill 和 decode 分开走

这是 Scheduler 里最容易看错的地方：**它没有一个大而全的 `schedule()`**。prefill 和 decode 走两个完全不同的函数。

### 4.1 `schedule()`：选下一批 prefill

```python
def schedule(self,
             is_prefill: bool,
             prealloc_size: int = 0,
             allow_long_prefill: bool = True,
             prefer_long_prefill: bool = False):
    ...
    if not is_prefill:
        raise ValueError(
            'schedule only selects prefill work; use schedule_running '
            'for decode capacity admission')

    turn_policy = _PrefillTurnPolicy.from_flags(
        allow_long_prefill,
        prefer_long_prefill,
    )
    running = self._prefill_scheduler.schedule(
        waiting=self.waiting,
        stopped=self.hanging,
        num_ready=self.num_ready(),
        num_running=self.num_running(),
        turn_policy=turn_policy,
        prealloc_size=prealloc_size,
    )
    return SchedulerOutput(...)
```

`schedule` 的定义在 `lmdeploy/pytorch/paging/scheduler.py:362`，拒绝 `is_prefill=False` 的检查在 `lmdeploy/pytorch/paging/scheduler.py:371`，真正调用 `_prefill_scheduler.schedule(...)` 在 `lmdeploy/pytorch/paging/scheduler.py:380`。

要点：

- 它明确拒绝 `is_prefill=False` 的调用，把 decode 的准入**推给** `schedule_running`。
- 真正的选择逻辑在 `_PrefillScheduler`（`lmdeploy/pytorch/paging/scheduler.py:168` 构造）。它要同时考虑：
  - 这一轮最多选多少条（`max_batches`，在迁移调度里也能看到这个上限的计算：`lmdeploy/pytorch/paging/scheduler.py:311`）；
  - 每条 prompt 的 block 需求能不能凑齐；
  - 要不要分块做 chunked prefill（`_PrefillTurnPolicy` 用 `allow_long_prefill` 和 `prefer_long_prefill` 两个公开标志归一化出内部策略，`lmdeploy/pytorch/paging/prefill_scheduler.py:50`、`lmdeploy/pytorch/paging/prefill_scheduler.py:66`）；
  - prefix cache 能命中多少、省多少 block（tentative match 的入口 `match()` 在 `lmdeploy/pytorch/paging/prefill_scheduler.py:371`，内部调用 `self.block_trie.match(self.seq)` 在 `lmdeploy/pytorch/paging/prefill_scheduler.py:376`）。

### 4.2 `schedule_running()`：给已经在跑的序列续车位

decode 的难点不在“选谁”——已经在跑的序列通常不该被踹下去；难点在“**给它下一步腾出至少一个 token 的 block 空间**”。

```python
@record_function('schedule_running')
def schedule_running(self, running: SeqList, num_required_tokens: int = 1, prealloc_size: int = 1):
    ...
    valid_mask = [True] * len(running)
    for idx in reversed(range(len(running))):
        seq = running[idx]
        if seq.status != MessageStatus.RUNNING:
            valid_mask[idx] = False
            continue
        ...
        if eviction_helper.try_make_capacity_for(
            seq,
            self.hanging + self.waiting,
            prealloc_size,
        ):
            self.block_manager.allocate(seq, prealloc_size)
            self.block_trie.allocate(seq)
            continue

        self.preempt_seqs((seq, ))
        valid_mask[idx] = False
    return valid_mask
```

`schedule_running` 的定义在 `lmdeploy/pytorch/paging/scheduler.py:396`，`valid_mask` 初始化为全 `True` 在 `lmdeploy/pytorch/paging/scheduler.py:401`，状态不是 RUNNING 就置 `False` 在 `lmdeploy/pytorch/paging/scheduler.py:404` 和 `lmdeploy/pytorch/paging/scheduler.py:405`。续不上车位时调用 `preempt_seqs((seq, ))` 在 `lmdeploy/pytorch/paging/scheduler.py:427`，并把 `valid_mask[idx]` 置 `False` 在 `lmdeploy/pytorch/paging/scheduler.py:428`。

它返回 `valid_mask`：长度和 `running` 一一对应，`True` 表示这条序列这一步还能继续，`False` 表示车位**没能续上**，需要跳过甚至被踢回 WAITING。这个 mask 会被上游拿去过滤本步实际喂给模型的 batch。

注意两个默认参数：

- `num_required_tokens=1`：通常 decode 一步只生成 1 个 token。
- `prealloc_size=1`：如果开启了投机解码，一个 step 可能一次要预留好几个 token 的位置；投机解码路径的完整链路待核。

### 4.3 为什么非要拆成两个？

> 想一下停车场：**进场**是一次性分配一长条车位（prompt 可能 8000 token）；**在场**是每个红绿灯只需要挪一个格。两件事塞进同一个函数，你就得在里面写两套完全不同的优先队列和淘汰逻辑，还容易让“给 A 腾位”误伤“B 的 decode 进度”。拆开以后，长 prefill 切块、前缀驱逐、投机解码预留，都能各自加在各自的入口上，互不干扰。

从代码边界看，`schedule` 只接受 prefill，并在 `is_prefill=False` 时直接报错（`lmdeploy/pytorch/paging/scheduler.py:371`）；decode 的增长准入则走 `schedule_running`（`lmdeploy/pytorch/paging/scheduler.py:396`）。这种拆分让两类策略能分别演进。

## 5. 一步一步走：一次完整调用链

把上面所有零件串起来，一次请求从进来到吐出 token，Scheduler 参与的路径如下：

```mermaid
sequenceDiagram
    participant API as AsyncEngine
    participant E as Engine
    participant S as Scheduler
    participant BM as BlockManager
    participant CE as CacheEngine

    API->>E: add message for session
    E->>S: register waiting sequence
    E->>S: schedule prefill turn
    S->>BM: try make capacity for request
    BM-->>S: allocated block ids
    S-->>E: running sequences with block table
    E->>CE: read and write KV blocks
    E->>S: advance scheduler tick
```

拆开看四个动作：

1. **注册**。`Engine._on_add_message` 接收新消息（`lmdeploy/pytorch/engine/engine.py:430`），最终在 `_add_message` 中把 prompt 交给 Scheduler 管理：`scheduler = self.scheduler`（`lmdeploy/pytorch/engine/engine.py:486`），并通过 `sess.add_sequence(...)` 加入序列（`lmdeploy/pytorch/engine/engine.py:498`）。`AsyncEngine.generate` 的具体转发链路片段外待核。
2. **prefill 放行**。Engine 的调度循环调用 `scheduler.schedule(is_prefill=True)`，Scheduler 通过 `_PrefillScheduler` 选择 prefill（`lmdeploy/pytorch/paging/scheduler.py:380`）。要不到容量时，`eviction_helper` 负责尝试腾地方；它是在 Scheduler 初始化时构造的（`lmdeploy/pytorch/paging/scheduler.py:160`）。具体 prefill 驱逐细节在 `prefill_scheduler.py` 片段外待核。
3. **decode 续命**。下一步开始调 `schedule_running`，只要 block 够，序列就继续留在 RUNNING；续车位成功时调用 `self.block_manager.allocate(seq, prealloc_size)`（`lmdeploy/pytorch/paging/scheduler.py:423`）。
4. **回收**。请求结束 → 序列进 STOPPED → 下一次调度时 `BlockManager` 把 block 还回池子。停止和结束分别走 `stop_session`（`lmdeploy/pytorch/paging/scheduler.py:431`）和 `end_session`（`lmdeploy/pytorch/paging/scheduler.py:450`）；具体 block 回收细节在 `BlockManager` 实现，片段外待核。

## 6. `SchedulerOutput` 是什么

`schedule()` 和 `schedule_running()` 都会涉及一个 `SchedulerOutput`。它的定义在 `lmdeploy/pytorch/paging/scheduler.py:46`：

```python
@dataclass
class SchedulerOutput:
    running: SeqList
    swap_in_map: MapType
    swap_out_map: MapType
    copy_map: MapType
```

四个字段分别对应 `running`（`lmdeploy/pytorch/paging/scheduler.py:49`）、`swap_in_map`（`lmdeploy/pytorch/paging/scheduler.py:50`）、`swap_out_map`（`lmdeploy/pytorch/paging/scheduler.py:51`）、`copy_map`（`lmdeploy/pytorch/paging/scheduler.py:52`）。它们的含义正好对应停车场里的四种动作：

| 字段 | 停车场类比 | 什么时候非空 |
|------|-----------|------------|
| `running` | 本轮上场的车 | 永远有，至少一批 |
| `swap_in_map` | 从远处车库调一辆车回来 | CPU 上存着的 KV 需要搬回 GPU |
| `swap_out_map` | 把车临时挪去远处车库 | GPU 车位太紧，先挪出去 |
| `copy_map` | 把一辆车的车位腾给另一辆 | 前缀缓存复用、KV 迁移 |

后三个字段在代码里经常是空 dict。比如 `schedule()` 返回时就是 `SchedulerOutput(running=running, swap_in_map={}, swap_out_map={}, copy_map={})`（`lmdeploy/pytorch/paging/scheduler.py:388`）。空 dict 不是 bug——它表示“这一步不需要任何搬迁”，是正常快路径。另外还有几个 `connector_*` 字段，是给 KV connector 用的，例如 `connector_token_lens`（`lmdeploy/pytorch/paging/scheduler.py:55`）和 `connector_block_ids`（`lmdeploy/pytorch/paging/scheduler.py:58`），本章略过。

## 7. 那些不那么显然的边角

### 7.1 一次一步的进度计数

```python
def tick(self):
    """Mark one scheduler progress step (once per forward dispatch)."""
    self.scheduler_tick += 1
```

`tick` 的定义在 `lmdeploy/pytorch/paging/scheduler.py:186`，自增在 `lmdeploy/pytorch/paging/scheduler.py:188`。这个计数器只有加一，没人清零。它存在的意义是给健康检查用：`AsyncEngine._validate_scheduler_progress` 会盯着 `scheduler_tick` 有没有前进（`lmdeploy/serve/core/async_engine.py:306`），如果超过 `scheduler_stall_timeout` 秒没动，就返回 unhealthy 信息（`lmdeploy/serve/core/async_engine.py:331`）。换句话说，**Scheduler 的心跳就是它自己**。

### 7.2 最大上下文长度被 block 数 cap 住

`Engine._get_max_session_len`（`lmdeploy/pytorch/engine/engine.py:329`）：

```python
num_gpu_blocks = self.cache_config.num_gpu_blocks - self.cache_config.num_reserved_gpu_blocks
scheduler_block_size = self.cache_config.block_size * self.cache_config.dcp
max_tokens = num_gpu_blocks * scheduler_block_size
```

这段分别出现在 `lmdeploy/pytorch/engine/engine.py:332`、`lmdeploy/pytorch/engine/engine.py:334`、`lmdeploy/pytorch/engine/engine.py:335`。最后如果用户给了 `session_len`，还会取 `min(max_tokens, session_len)`（`lmdeploy/pytorch/engine/engine.py:343`）。

这句话的意思是：**即使模型支持 128K 上下文，能跑多长最终由 Scheduler 手里的车位总数决定**。这也是为什么有时候你把 `session_len` 设得很高，启动日志还是会打印一个更小的数字——它被 `num_gpu_blocks` 按住了。

### 7.3 前缀缓存和 `BlockTrie`

当 `cache_config.enable_prefix_caching` 为真时，`seq_meta.enable_prefix_caching` 会被设置（`lmdeploy/pytorch/paging/scheduler.py:96`），Scheduler 会建一个 `BlockTrie`（`lmdeploy/pytorch/paging/scheduler.py:136`）：把每个 block 的 token 内容算成一个 hash，多条请求如果有相同前缀，就能命中同一个 block，物理上省一份 KV。具体 hash 与节点结构片段外待核。

代价是 Scheduler 每次 prefill 都要多算一次 trie match，而且要处理“**共享 block 被某个序列需要写入时怎么拆**”的问题。prefill 侧的一次 tentative match 会调用 `self.block_trie.match(self.seq)`（`lmdeploy/pytorch/paging/prefill_scheduler.py:376`），失败时还要 rollback（`lmdeploy/pytorch/paging/prefill_scheduler.py:390`）。这就是为什么 `schedule()` 里 `_PrefillScheduler` 的逻辑远比 `schedule_running()` 复杂——它在做的其实是“带着记忆找车位”。

## 设计取舍

**为什么 seq 生命周期和 block 管理放在同一个对象里？** 因为它们在功能上耦合极紧：序列的状态一变，它立刻需要/释放 block；block 不够时，又必须回头去找哪些 STOPPED 序列可以抢先回收。`Scheduler` 初始化时同时持有 `block_manager`（`lmdeploy/pytorch/paging/scheduler.py:123`）和 `sequence_lifecycle`（`lmdeploy/pytorch/paging/scheduler.py:140`），后者又接收 `block_manager`、`state_manager` 等对象。硬拆成两个 service，只会让每一次操作都要跑两遍 IPC 或加两道锁。放在一个 Python 对象里，用单线程顺序调度，反而更简单。

**为什么不一开始就给每个请求预留最大可能的 block？** 因为 decoder 的输出长度是不可预知的。如果按 `session_len` 预留，一个 128K 的 `session_len` 就能让第二个请求永远进不来。所以 Scheduler 走的是“**增量分配**”：`schedule_running` 默认只要求 `num_required_tokens=1`、`prealloc_size=1`（`lmdeploy/pytorch/paging/scheduler.py:396`），并先计算 `num_required_blocks`（`lmdeploy/pytorch/paging/scheduler.py:414`），能续则 `allocate`（`lmdeploy/pytorch/paging/scheduler.py:423`）。这是用“偶尔驱逐”换“高并发”的经典取舍。

**代价是什么？** 一旦车位不够，`schedule_running` 会返回 `valid_mask=False`，那条序列会被短暂跳过甚至回退到 WAITING。`valid_mask` 初始为全 True 在 `lmdeploy/pytorch/paging/scheduler.py:401`，续不上时置 False 在 `lmdeploy/pytorch/paging/scheduler.py:428`。如果两个请求交替抢占，就会出现**抖动**：A 每步都要被 B 挤走，吞吐可能掉 30% 以上。生产上通常靠调整 `cache_max_entry_count` 或 `max_prefill_token_num`，让“水位”留足余量。

**SSM 模型带来了什么额外复杂度？** 纯 Attention 模型里，车位的物理位置没有语义；而 SSM 模型每一步要更新一份递归 state，所以 `StateManager` 必须和 `BlockManager` 一起分配、一起回收。`Scheduler` 初始化时会处理 `compact_state_capacity`（`lmdeploy/pytorch/paging/scheduler.py:80`）并构建 `state_manager`（`lmdeploy/pytorch/paging/scheduler.py:118`）；`schedule_running` 里还会对 `SSMStateManager` 做 promote 检查（`lmdeploy/pytorch/paging/scheduler.py:407`）。更完整的 SSM 生命周期细节在 `seq_states.py` / `state_manager.py`，待核。

## 面试视角

**Q1：Prefill 和 decode 为什么不用同一个 schedule 函数？**

A：Prefill 是一次性分配长条 block（可能几十上百个），decode 是每步只续 1 个 token；Prefill 的优化重点是分块（chunked prefill）和 prefix cache 命中率，decode 的优化重点是续不上车位时的优雅降级（`valid_mask`）。代码边界也很清楚：`schedule` 明确拒绝 `is_prefill=False`（`lmdeploy/pytorch/paging/scheduler.py:371`），decode 的容量准入走 `schedule_running`（`lmdeploy/pytorch/paging/scheduler.py:396`）。混在一起会导致两个策略互相污染。边界：如果开启了投机解码，decode 也需要一次预留多个 token，但依然走 `schedule_running` 的 `prealloc_size` 参数，而不是回到 prefill 路径；投机解码完整链路待核。

*常见坑*：答“因为性能原因分开更快”——这不是原因，分开是为了**策略可分别演进**。

**Q2：`SchedulerOutput` 里的 `swap_in_map` / `swap_out_map` 什么时候非空？**

A：当 GPU 车位不够、需要把某条序列的 KV 临时搬到 CPU 时（`swap_out`），或者把之前搬到 CPU 的 KV 搬回来继续用（`swap_in`）。`copy_map` 用于 prefix cache 复用和 PD 分离的 KV 拷贝。字段定义在 `lmdeploy/pytorch/paging/scheduler.py:50`、`lmdeploy/pytorch/paging/scheduler.py:51`、`lmdeploy/pytorch/paging/scheduler.py:52`。边界：这三个 map 都是空 dict 时是正常快路径，**不要以为空就代表 bug**。

*常见坑*：把 `copy_map` 和 `swap_in_map` 混为一谈。前者是 GPU 上 block 到 block 的拷贝，后者是 CPU 到 GPU 的搬运。

**Q3：为什么 `scheduler_tick` 只增不减？**

A：它是健康检查的心跳。`tick()` 只做 `self.scheduler_tick += 1`（`lmdeploy/pytorch/paging/scheduler.py:188`）。`AsyncEngine._validate_scheduler_progress` 通过“tick 是否在超时时间内前进”判断后端是否卡死（`lmdeploy/serve/core/async_engine.py:306`、`lmdeploy/serve/core/async_engine.py:331`）。清零会让健康检查误判为正常。边界：它是 per-engine 的，DP 部署时每个 rank 各有一个 Scheduler、各有一个 tick；DP 细节待核。

*常见坑*：以为它用于统计——统计走的是 `get_schedule_metrics()`（active_seqs、waiting_seqs 等），tick 只做 liveness。

**Q4：Prefix caching 的代价是什么？**

A：每次 prefill 都要在 `BlockTrie` 里做一次 match 和可能的 commit；共享 block 首次遇到写操作要拆（copy-on-write）；命中率不高时反而增加调度开销。trie 的构造在 `lmdeploy/pytorch/paging/scheduler.py:136`，prefill 侧 match 在 `lmdeploy/pytorch/paging/prefill_scheduler.py:376`，rollback 在 `lmdeploy/pytorch/paging/prefill_scheduler.py:390`。边界：如果几乎所有请求的 prompt 都不同，开 prefix caching 是净损失，应该关掉 `enable_prefix_caching`。

*常见坑*：以为开了 prefix caching 一定更快。实际上它是**场景相关**的优化。

**Q5：如果一条正在 decode 的序列因为 block 不够被 `valid_mask` 剔掉，会发生什么？**

A：这条序列本步不参与 forward，token 生成被延后；容量检查失败会立即走 preempt 路径，并没有“连续多步续不上才退回”的等待逻辑。`schedule_running` 会先构造 `valid_mask = [True] * len(running)`（`lmdeploy/pytorch/paging/scheduler.py:401`），失败时调用 `preempt_seqs((seq, ))`（`lmdeploy/pytorch/paging/scheduler.py:427`）并置 `valid_mask[idx] = False`（`lmdeploy/pytorch/paging/scheduler.py:428`）。边界：这就是为什么要给 block 留余量。KV 是否保留取决于 `preempt_seqs` 的具体实现，不能断言“KV 还在”。

*常见坑*：把“本步被 mask 掉”直接等同于“KV 被丢弃”或“KV 一定还在”。

## 下一章

Scheduler 决定“哪辆车停在哪个车位”。但车位本体从哪来、KV 张量长什么样、`swap_in` 究竟怎么把 CPU 上的一段内存搬到 GPU 上的某个 block 里？这些都不在 Scheduler 的职责范围内。下一章 [CacheEngine](06_cacheengine.md)，我们去看真正管理这堆车位硬件的人——`allocate_gpu_cache` 怎么按 `BlockCachePlan` 把一块显存切成 `[num_gpu_blocks, ...]`，以及 `swap_in` / `swap_out` 是怎么用一条独立的 CUDA stream 把 KV 搬来搬去的。