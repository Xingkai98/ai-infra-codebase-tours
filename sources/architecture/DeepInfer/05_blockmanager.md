# Chapter 5: BlockManager

想象你正在给 32 个请求存 KV cache。第 1 条 prompt 有 3000 个 token，第 2 条只有 5 个 token。如果按「每个请求预分配最大长度（4096 token）的连续显存」来算，32 × 4096 个 token 的 KV 直接就把显存吃穿了；如果改成「按需增长」，那么当第 1 条从 1000 个 token 长到 1001 个时，它后面那块显存可能已经被第 2 条占了，你只能把整段 KV 搬家——而 KV cache 是几百 MB 级别的东西，每步都搬一次，吞吐直接归零。

这就是所有 LLM 推理引擎都要面对的第一个内存问题：**KV cache 天生是「逐步变长」的，而显存天生是「连续」的**。

第 4 章我们看到 [Scheduler](04_scheduler.md) 决定「这一步让哪些请求通过路口」，但经理只负责排菜，不负责搬货架。真正管货架的人，是这一章的 `BlockManager`。它的工作可以用一句话概括：**管仓库。把显存切成固定大小的格子，谁要就给谁几格，谁用完就立刻收回来，账本上一格都不能错。**

> 说明：本章的 `path:line` 引用对应写作时的代码快照，行号可能随版本漂移；如果对不上，请按函数名搜索。

---

## 一、把「连续」问题切成「格子」问题

仓库管理员的第一个决定是货架尺寸。如果货架大小不固定，那么一批货搬走后留下的空隙可能再也塞不进新货——这就是**外部碎片**。如果货架大小固定，任何空货架都能装任何货，外部碎片就消失了，代价只是每批货的最后一格可能装不满（**内部碎片**）。

DeepInfer 用的是后者。KV cache 被切成 `block_size` 个 token 一格（`block_size` 由 `CacheConfig` 决定），总显存除以单格字节数，得到 `num_gpu_blocks`。然后：

```python
# deepinfer/engine/llm_engine.py:216
self.block_manager = BlockManager(cache_config.num_gpu_blocks)
```

注意这一行只传了一个整数。**`BlockManager` 不知道块里存的是什么，也不知道显存在哪张卡上，它甚至不碰 CUDA。** 它是一个纯 CPU 侧的记账对象：手上有一份「哪些块空着、哪些块被谁占着」的名单，仅此而已。真正的显存由 [Worker](06_worker.md) 和 `CacheEngine` 持有，模型 kernel 拿到的是一张 `block_table`（逻辑第 i 格 → 物理第几块），自己去寻址。

这个分层很重要：因为它不碰显存，所以它可以在调度阶段被「预演」——先问「够不够」，够才真的分配，不够就这一轮不调度。

紧接着还有一行同样形状的代码：

```python
# deepinfer/engine/llm_engine.py:217
self.state_manager = BlockManager(cache_config.num_state_seqs) if cache_config.bytes_of_state_per_seqs > 0 else None
```

同一个类，被复用来管理 SWA ring / compression state 的槽位。这说明 `BlockManager` 本质上不是一个「KV 专用类」，而是一个**定长槽位分配器**：给它总槽位数，它负责分配、持有、回收。

---

## 二、账本上的三个动作

一个仓库管理员每天只做三件事：查库存、出货、收货。`BlockManager` 的对外接口也正好是这三个。

### 动作一：查库存

```cpp
// csrc/engine/scheduler.hpp:247 (_can_allocate_with_state)
auto status = block_manager->can_allocate_nolock(num_blocks);
```

`can_allocate_nolock` 返回的不是 `bool`，而是一个三态枚举 `AllocStatus`。这个设计选择值得停下来看：

| 返回值 | 含义 | 调度器的反应 |
|---|---|---|
| `OK` | 现在就能给 | 立刻分配，请求进 batch |
| `LATER` | 现在不够，但等别人释放就有了 | **break**，这一轮先不调度它 |
| `NEVER` | 就算全世界都释放也不够 | 直接判死，标记 `FINISHED_IGNORED` |

`NEVER` 的存在非常关键。块总数是固定的，如果一个请求自己就需要比总块数更多的块（比如 prompt 长度超过了 KV cache 的物理上限），那它永远不可能被满足。如果这里只返回 `bool`，这个请求会一直卡在队头，而调度器在 `_schedule_prefill` 里遇到队头不可调度就 `break`，后面的请求全被它堵死——一个超长请求能拖垮整个服务。所以调度器在拿到 `NEVER` 时会做这件事：

```cpp
// csrc/engine/scheduler.hpp:... (_schedule_prefill)
seq->schedule.status = SequenceStatus::FINISHED_IGNORED;
ignored_seqs.push_back(seq);
waiting.pop_front();
```

日志里那句话写得很直白：`exceeds the capacity of block_manager`。

### 动作二：出货

```cpp
// csrc/engine/scheduler.hpp:... (_schedule_prefill，确定调度该 seq 之后)
if (seq->cache.block_table.empty()) {
    acquire.allocate_seq(*seq);
}
```

注意这里的注释：「确定调度该 seq，以下集中提交所有带副作用的操作」。调度器先做了一堆纯计算的判断（长度、chunk 切分、多模态边界），确认这个请求这一轮**真的**要跑，最后才一次性把副作用提交出去。分配块是其中最有代表性的一步——因为它是不可回退的。

`allocate_nolock(n)` 返回一个 `std::vector<int>`，也就是 n 个物理块号。这些块号被追加到 `Sequence` 的 `block_table` 里。从这一刻起，这个请求的第 k 个 token 就住在 `block_table[k / block_size]` 这块显存的第 `k % block_size` 个位置上。第 3 章我们看过 [Sequence](03_sequence.md) 的完整结构，`cache.block_table` 就是那张「我的货存在哪几个货架」的清单。

### 动作三：收货

回收这一侧，DeepInfer 做了一件不那么直觉的事：**它不立即回收**。

```python
# deepinfer/engine/llm_engine.py:106 (DeferredRelease.release)
if blocks_to_unpin.size() > 0:
    self.block_manager.unpin_blocks(blocks_to_unpin)
```

方法名叫 `unpin_blocks` 而不是 `free_blocks`，这个命名透露出：块上挂着某种占用标记或引用计数，回收是「解除占用」而不是「直接删除」。至于这个计数具体叫什么、在 `block_manager.hpp` 里怎么存的，「待核」——本章只能从调度器侧的用法反推它的语义。

---

## 三、一个请求到底需要几块？

`BlockManager` 不猜，它问 `Sequence`：

```cpp
// csrc/engine/sequence.hpp:... (Sequence::get_num_blocks)
int get_num_blocks() const {
    return (get_len() + schedule.total_inflight_tokens + get_nextn_len() + cache.block_size - 1) / cache.block_size;
}
```

这一行信息量很大。它不是「当前 token 数除以块大小」，而是把三样东西加在了一起：

- `get_len()`：已经确定的 token 数（prompt + 已生成）
- `schedule.total_inflight_tokens`：已经调度但还没跑完的 token
- `get_nextn_len()`：MTP 投机解码这一轮会额外产出的 draft token

也就是说，**块需求是乐观估算的，而且把「飞行中」的 token 也算进去了**。为什么？因为分配动作发生在调度时，而调度器必须保证「这一轮跑完之后，产生的所有 KV 都还有地方放」。如果只按当前长度算，跑到一半才发现没块了，那就只能在 GPU 正在算的时候去抢别人的块——那是不可能做到的。

代价是有时估多了，块被提前占住一会儿。收益是**分配永远发生在安全点上**。

---

## 四、为什么释放要「延后一轮」

回到刚才的 `DeferredRelease`。这个名字在 [LLMEngine](02_llmengine.md) 一章里出现过，但那里只当它是装配线上的一环；现在我们看它的实际工作。

它的模式非常朴素：**收集（collect）→ 下一轮释放（release）**。

```python
# deepinfer/engine/llm_engine.py:... (DeferredRelease.release，节选)
def release(self) -> None:
    if self.sequence_metadata_to_release:
        self.sequence_metadata_pool.release(self.sequence_metadata_to_release)
        self.sequence_metadata_to_release = []
```

为什么不能在这一步结束时立刻把块还回去？因为**这一轮的 GPU kernel 可能还在读它**。一个请求生成完 EOS，CPU 侧立刻知道「它结束了」，但 GPU 上最后那次 attention 的写回可能还在队列里。如果此时块立刻回到 free list，下一次 `allocate` 就会把它发给另一个请求，而这个请求的 KV 写入会和上一个请求尚未完成的读取撞在同一块显存上——结果是随机的数值污染，而且极难复现。

DeepInfer 的解法是用一轮的延迟换取无锁：

```python
# deepinfer/engine/llm_engine.py:... (DeferredRelease.release)
if self.clone_unpins_to_release is not None:
    states_to_unpin, blocks_to_unpin = self.clone_unpins_to_release
    self.clone_unpins_to_release = None
    self.clone_done_evt.synchronize()
```

`clone_done_evt` 是一个 CUDA event，在 fork 场景下由 GPU 侧记录，CPU 在这里 `synchronize()` 等它完成，然后才真正 unpin。注释写得很清楚：释放发生在 `pre_sampler_sync`，目的是「与 GPU 计算 overlap」——等待被塞进了本来就存在的同步点，而不是新加一次同步。

---

## 五、共享、fork 与拷贝：块不只是「有」或「没有」

到目前为止，块看起来只有两种状态：我的、不是我的。但 DeepInfer 还有一个更麻烦的场景：**fork**。

当调度器遇到一个 `branch_id` 以 `_` 开头的请求时（说明它是某个已有请求的分支），它不会从零开始分配：

```cpp
// csrc/engine/scheduler.hpp:... (_schedule_prefill)
int num_reserve_blocks = seq->cache.num_tokens / seq->cache.block_size;
int to_allocate_blocks = seq->get_num_blocks() - num_reserve_blocks;
auto new_blocks = block_manager->allocate_nolock(to_allocate_blocks);
```

前半段（`num_reserve_blocks`）继续复用它从父请求那里继承来的块，只对新增部分调用 `allocate_nolock`。这意味着那些被共享的块必须**在父请求结束之后依然活着**——否则子分支会读到一堆被回收的垃圾。这正是「引用计数」存在的理由：一块只有等所有引用它的请求都 `unpin` 了，才能真正回到 free list。

还有一个更细的点：如果共享的边界不在块边界上（`num_tokens % block_size != 0`），那最后一个共享块里混着「父请求的旧 token」和「子分支自己要写的新 token」，必须整块拷贝一份：

```cpp
// csrc/engine/scheduler.hpp:... (_schedule_prefill)
if (seq->cache.num_tokens % seq->cache.block_size) { // 有尾巴，需要 copy
    clone_blocks.emplace_back(seq->cache.block_table[num_reserve_blocks]);
    clone_blocks.emplace_back(new_blocks.front());
}
```

`clone_blocks` 是一个扁平的 `(源块, 目标块)` 配对数组，最终会被递交到 GPU 侧做一次块级 `memcpy`。这是 BlockManager 唯一需要和 GPU 协作的地方——而且它自己不做拷贝，只是把「谁要拷贝到谁」写进一张任务单。

---

## 六、把一次分配走完

下面这张图把上面所有零件串起来。注意第 4 个参与者 `Deferred`：它不代表某个类实例，而代表「延后一轮」这件事本身的执行者。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant B as BlockManager
    participant Q as Sequence
    participant D as Deferred
    participant W as Worker

    S->>B: ask whether N free blocks exist
    B-->>S: OK or LATER or NEVER
    S->>B: allocate N blocks and pin them
    B-->>Q: append block ids to block table
    S->>W: launch step using block table
    W-->>D: report sequences finished this step
    D->>B: unpin blocks one step later
    B-->>B: put blocks back on the free list
```

一个容易被忽略的细节是：`Scheduler` 在 `_schedule()` 的第一行就拿到了锁。

```cpp
// csrc/engine/scheduler.hpp:... (_schedule)
BlockManagerMutexAcquire acquire{block_manager, state_manager};
```

`BlockManagerMutexAcquire` 是一个 RAII 对象，同时锁住 KV 块和 state 槽位两个 `BlockManager`。这也解释了那些 `nolock` 后缀的方法名：`can_allocate_nolock`、`allocate_nolock`、`free_seq_nolock` —— **它们的契约是「调用方必须已经持有这把锁」**。这是一种很省事也很危险的 API 设计，用命名来代替编译器检查。

---

## 设计取舍

**1. 固定大小的块 vs 变长分配。**
固定块消除了外部碎片，任何空闲块都能接任何请求。代价是内部碎片：一个用了 3001 个 token 的请求要占 3001/16 ≈ 188 块，最后一块只装了 9 个 token，浪费约 44%。平均来看每条序列浪费半块。块越小浪费越少，但 `block_table` 越长、kernel 每步的间接寻址开销越大、元数据显存越多。16 是这两端之间的一个经验平衡点（vLLM 的默认值也是 16），换到更大模型或更长上下文时这个数字需要重新评估。

**2. 三态返回 vs 布尔返回。**
如果 `can_allocate` 只返回 `bool`，`NEVER` 的请求会永远排在 `waiting` 队头。而 `_schedule_prefill` 的策略是「队头不可调度就 `break`」——一个超长请求就能把整个队列锁死。三态把一个调度策略问题（等还是丢）上移给调度器，让 `BlockManager` 保持成一个纯记账对象。代价是每个调用点都必须处理 `NEVER`，漏掉一个就是线上事故。

**3. 一把大锁 vs 细粒度锁。**
整个 `_schedule()` 期间持锁，实现的复杂度最低，也不会有死锁。但在 NORMAL 引擎下，`_schedule()` 里会做 DP 组内的两次 `allreduce` 投票（见第 4 章），意味着**持锁时间包含了跨卡通信时间**。如果有一天需要一个后台线程来 abort 请求并回收它的块，那个线程会在这段时间里干等。这是「简单」换来的一笔明确的债。

**4. 延后一轮回收 vs 立即回收。**
立即回收省显存，但需要精确知道「这一块的最后一个读者是谁、什么时候读完」，而这在异步 kernel 队列里几乎无法廉价地回答。延后一轮用一点峰值显存换来了「永远不需要担心 use-after-free」。在显存紧张到要 OOM 的场景下，这一轮的延迟可能就是压垮骆驼的那根稻草——所以 `gpu_memory_utilization` 不能调到 1.0。

---

## 面试视角

**Q1：为什么 LLM 推理的 KV cache 要做成分页（paged）而不是连续分配？**

参考答案：KV cache 随生成长度逐步增长，长度不可预知。连续分配要么预分配最大长度（32 条 4096 token 请求直接把显存吃穿），要么按需 realloc 并拷贝（MB 级拷贝每步做一次，吞吐归零）。分页把显存切成固定块，通过 `block_table` 逻辑地址到物理块号间接寻址，外部碎片归零，代价只剩最后一页的内部碎片。另外分页让「共享」成为可能——两个序列可以指向同一块，只需在块上挂引用计数。
常见错误答案：「分页能减少显存占用。」它减少的是**碎片导致的浪费**，总 KV 大小一 token 都没少。

**Q2：`can_allocate` 为什么要返回 OK / LATER / NEVER 三态，而不是够/不够两态？**

参考答案：`LATER` 和 `NEVER` 的根本区别在于「等」是否有效。块总数固定，所以一个自身需求超过总块数的请求永远等不到，如果它卡在队头而调度器又采用「队头不可调度就 break」的策略，整个队列会被一个请求锁死。三态把「等」和「丢」的决策权交给调度器，`BlockManager` 保持纯记账。
常见错误答案：「NEVER 表示显存 OOM。」不对——NEVER 是**结构性**的不可满足（需求 > 总容量），和当前占用无关。

**Q3：`block_size` 怎么选？16 是随便定的吗？**

参考答案：两端权衡。块越大，内部碎片越严重（平均浪费半块），但 `block_table` 条目越少、kernel 寻址开销越低、元数据显存越省。块越小则相反，而且当块小于 attention kernel 的 tile 尺寸时，访存效率会明显下降。16 是常见的经验值。边界情况：如果 `block_size` 太小以至于一个 token 的 KV 跨多个块，kernel 就要做多次间接寻址，得不偿失。
常见错误答案：「越大越好，减少元数据。」忽略了最后一页的浪费会随块大小线性增长。

**Q4：一个请求生成完 EOS 之后，它的块能立刻还给 free list 吗？**

参考答案：不能。CPU 侧知道请求结束了，但 GPU 上最后一次 attention 的写回可能还在队列里；此时把块发给另一个请求会造成读写冲突，而且是随机、难复现的数值污染。DeepInfer 的做法是把块收集进 `DeferredRelease`，在下一轮的 `pre_sampler_sync` 释放，并用 CUDA event 保证 fork 场景下的块拷贝真的完成了。代价是峰值显存略高。
常见错误答案：「加个 `cudaDeviceSynchronize` 就行。」那会把整个流水线打断，与这套「把等待塞进已有同步点」的设计目标正好相反。

**Q5：fork 一个分支时，被共享的块什么时候能真正释放？**

参考答案：只要还有任何一个序列的 `block_table` 里引用着它，就不能释放；这本质上需要引用计数。而且共享边界不一定落在块边界上，最后一块里混着父请求的旧 token 和子分支的新 token，必须整块拷贝一份再把子分支指过去，否则父子会互相覆盖。这段逻辑在 `_schedule_prefill` 里，`clone_blocks` 记录的就是这次拷贝的源和目的。
常见错误答案：「父请求结束就释放父的块。」那子分支会读到已被覆盖的显存。

---

块分配好了，`block_table` 也写进了 [Sequence](03_sequence.md)。但账本是账本，显存是显存——真正把这些块号翻译成 GPU 地址、把 KV 写进去、把 attention 算出来的，是下一个角色。下一章 [Worker](06_worker.md)，我们跟着一次 `step()` 走进 GPU，看看这张 `block_table` 是怎么变成 kernel 参数的。