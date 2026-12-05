# Chapter 6: CacheEngine

上午十点，200 个并发请求打进来。第 5 章的 [Scheduler](05_scheduler.md) 刚刚做完决定：

```
seq 7  →  逻辑块 12, 13, 14
seq 9  →  逻辑块 15
seq 12 →  先 swap 出去，腾出 3 个块
```

看起来一切都很完美。但这里有个问题被 Scheduler 巧妙地跳过了：**「逻辑块 12」到底是什么？**

它在显存的哪个地址？它有多大？它里面装的是第 3 层的 K 还是第 3 层的 V？如果第 12 个块正好被两条序列共享，谁负责在其中一个写的时候拆一份出来？如果显存实在不够，要把它挪到内存里，谁来搬？如果这是一套 PD 分离的部署，prefill 机器算完的 KV 要交给 decode 机器，谁来打包发货？

Scheduler 是停车场管理员，它只发车位号。**真正管货架、管搬运、管发货的，是本章的主角 `CacheEngine`。**

用仓库打比方：Scheduler 在门口说「7 号车停 12、13、14 号位」，`CacheEngine` 是那个拿着叉车的人——他得知道 12 号位在哪个货架第几层，得在货架满了的时候把货搬到地下仓库，得在隔壁仓库来调货的时候把托盘打包送过去。注意力的 kernel 是来取货的顾客，它只认「12 号位」这个编号，剩下的事都归仓库管理员。

## 1. 先搞清楚「一块」有多大

`CacheEngine` 的一切都建立在**分页（paging）**这个概念上。它不是给每条序列预分配 `max_seq_len` 那么长的连续显存，而是把显存切成一格一格的固定大小块，按需发放。

三行代码就能说清楚分页的全部参数（`lmdeploy/pytorch/config.py`，`CacheConfig`，行号待核）：

```python
block_size = 64          # 一个块装 64 个 token 的 KV
num_gpu_blocks = 2048    # 显存里一共切出 2048 块
num_cpu_blocks = 512     # 内存里留 512 块做 swap 后备
```

于是显存能容纳的 KV 总量是 `64 × 2048 = 131072` 个 token 槽位。这个数字被 [Engine](03_engine.md) 拿去算 `max_session_len`——`_get_max_session_len()` 里就是这个乘法，还要先减去 `num_reserved_gpu_blocks` 留出的安全余量（`lmdeploy/pytorch/engine/engine.py`，行号待核）。

这里立刻出现一个关键分裂：

- **逻辑块号**：Scheduler 视角。seq 7 拿到 12、13、14，看起来是连续的。
- **物理块号**：`CacheEngine` 视角。12 号逻辑块可能真的落在第 1873 号物理位置，13 号落在第 4 号，完全不连续。

这跟操作系统的虚拟内存是同一套思路。好处是：逻辑块可以连续地描述一条序列，而物理块可以随意复用、交换、共享，上层完全不用关心碎片。分页的代价是每块末尾可能浪费——一条 100 token 的序列占 2 个块（128 槽位），浪费 28 个槽位，约 22%。vLLM 的 PagedAttention 论文报过账：朴素预分配的浪费率在 60%~80%，分页之后降到 4% 以下——因为浪费只发生在每条序列的**最后一块**，而不是整条序列。

还有一个小细节：一个「调度块」不一定等于一个「kernel 页」。`block_cache_plan.kernel_blocks_per_logical_block` 记录了这个倍数。当注意力 kernel 要求的物理形状和调度粒度对不上时，一个逻辑块会被拆成多个 kernel 页。`CacheEngine` 的搬运代码全程带着这个倍数在算（`lmdeploy/pytorch/engine/cache_engine/engine.py`，`_swap` 里 `block * pages_per_block + page`，行号待核）。

## 2. 施工图和施工队：BlockCachePlan

一个新手最容易犯的错，是以为 `CacheEngine` 自己决定「K cache 长什么样」。它不决定。

`CacheEngine.__init__` 的签名里有个强制关键字参数（`lmdeploy/pytorch/engine/cache_engine/engine.py:67`）：

```python
def __init__(
    self,
    cache_config: CacheConfig,
    rank: int = 0,
    tp_rank: int = 0,
    cache_stream: torch.cuda.Stream | None = None,
    *,
    block_cache_plan: BlockCachePlan,
) -> None:
```

`block_cache_plan` 是必填的、只走关键字。这个设计不是随手写的，它在说一件事：**仓库管理员不画图纸，图纸由工程师给。**

`BlockCachePlan`（`lmdeploy/pytorch/engine/cache_engine/plan.py`，行号待核）里装着三类信息：

1. `tensor_specs`——要开哪几块 tensor，每块什么 dtype、什么形状。CUDA 后端默认是 `[block_size, num_heads, head_size]`（`lmdeploy/pytorch/backends/cuda/op_backend.py` 的 `get_k_block_shape`），但 MLA、SSM 状态、量化 KV cache 的形状完全不同。
2. `model_cache_indices`——这些 tensor 按什么顺序排，才能变成模型层要的 `past_key_value`。
3. `kernel_blocks_per_logical_block`——上面说的那个倍数。

为什么要拆出这一层？因为形状是**后端 + 模型 + 量化策略**三者的函数，而搬运逻辑是**通用**的。如果把形状判断塞进 `CacheEngine`，每支持一个新模型就得改一遍搬运代码。拆开之后，`CacheEngine` 只做一件事：`allocate(num_logical_blocks, device)`。

## 3. 构造：四步把仓库建好

`__init__` 里真正干活的只有四行（`lmdeploy/pytorch/engine/cache_engine/engine.py:87`）：

```python
self.local_gpu_cache = self.allocate_gpu_cache()
self.local_cpu_cache = self.allocate_cpu_cache()
self._build_swap_pairs()
self._build_block_copy()
```

按顺序看。

**第一步，开显存。** `allocate_gpu_cache` 只有六行，但浓缩了整个设计（`lmdeploy/pytorch/engine/cache_engine/engine.py:122`）：

```python
def allocate_gpu_cache(self):
    self.gpu_allocation = self.block_cache_plan.allocate(
        num_logical_blocks=self.cache_config.num_gpu_blocks,
        device='cuda',
    )
    caches = self.gpu_allocation.tensor_views
    self._block_caches = self._build_block_cache_view(caches)
    return self._build_model_layer_cache(caches)
```

`allocate` 一次性把**所有层**的 K/V cache 都开出来，放进 `gpu_allocation`，返回一堆 `tensor_views`。注意 `device='cuda'` 是硬编码的——注释解释了原因：非 CUDA 的设备集成会在到达这一层之前，把「cuda」这个设备路径 patch 掉，所以这里保持统一写法。

**第二步，把 tensor 摆成模型要的样子。** `_build_model_layer_cache` 三行（`lmdeploy/pytorch/engine/cache_engine/engine.py:117`）：

```python
def _build_model_layer_cache(self, caches):
    caches = [caches[index] for index in self.block_cache_plan.model_cache_indices]
    return list(zip(*caches))
```

假设模型有 32 层，`caches` 里按 pool 顺序躺着 64 个 tensor（每层 K 一个、V 一个，或者 MLA 的合并版）。`model_cache_indices` 把它重排成层优先的顺序，`zip(*caches)` 再把它组成 `[(k0, v0), (k1, v1), ...]`。

这个形状正好对上第 3 章看过的模型代码——`LlamaModel.forward` 里那句 `past_key_value = past_key_values[idx]`，然后 `LlamaAttention` 用 `past_key_value[0]` 当 k_cache、`past_key_value[1]` 当 v_cache（`lmdeploy/pytorch/models/llama.py`，行号待核）。**仓库的货架编号，最终是由模型代码的索引方式倒推出来的。**

**第三步，校验 swap 配对。** `_build_swap_pairs` 把 CPU allocation 和 GPU allocation 的 pool 一一比对：`entry_axis` 必须相同、dtype 必须相同、去掉搬运轴之后的 payload shape 必须相同。任何一条不符就当场 `raise RuntimeError`。

这是典型的**早期失败**策略。等到真的要 swap 的时候才发现 dtype 对不上，那时候离崩溃只差一次 `index_copy_`，而调用栈已经深到看不出是谁的错。

**第四步，建块内复制器。** `_build_block_copy` 只有两行，但它把活儿转交给了后端：

```python
cache_backend = get_backend().get_cache_backend()
self._block_copy = cache_backend.build_block_copy(
    self.gpu_allocation,
    num_logical_blocks=self.cache_config.num_gpu_blocks,
    pages_per_block=pages_per_block,
)
```

CUDA 上这个 backend 是 `CudaCacheBackend`（`lmdeploy/pytorch/backends/cuda/cache.py`，由 `op_backend.py` 的 `get_cache_backend` 返回）。复用同一套后端抽象，意味着将来换硬件时，`CacheEngine` 一行都不用改。

## 4. 同一堆显存，三种看法

建好之后，这些 tensor 会被三拨不同的调用者用三种方式访问。这是初学者最容易绕晕的地方，值得单独说清楚。

**看法一：`gpu_cache`（模型层视角）**。返回 `self.local_gpu_cache`，就是上面那个 `[(k0,v0), (k1,v1), ...]` 列表。模型的每一层直接按索引取，完全不知道分页的存在。

**看法二：`block_caches`（算子视角）**。返回一个 `Mapping[str, torch.Tensor]`，按名字（比如 `'kv_cache'`、`'ssm_state'`）索引。如果某些 tensor 有特殊的消费者行布局，会返回 `NamedCacheView` 而不是普通 dict（`lmdeploy/pytorch/engine/cache_engine/engine.py` 的 `_build_block_cache_view`，行号待核）。第 8 章的注意力算子就走这条路——它按名要 cache，按 `block_offsets` 找位置。

**看法三：`connector_kv_caches`（网络视角）**。这个最讲究。它返回的 `MappingProxyType` 里，每个 value 是「一个物理 pool 的一整行」，key 形如 `cache_pool.0.row.3`。代码里有两条硬性约束（`lmdeploy/pytorch/engine/cache_engine/engine.py`，`connector_kv_caches`，行号待核）：

- `pool.entry_axis` 必须是 1，否则直接报错——外部 KV connector 只支持 row-major 的块池，因为只有这样才能稳定算出一页的字节偏移。
- 返回的 mapping 是**结构只读**的，并且调用方不能把这些临时行视图留到 `CacheEngine` 生命周期之后。

为什么同一个东西要有三种看法？因为三类消费者的心智模型不同，强行统一只会让每一边都变复杂。模型想的是「第几层」，算子想的是「哪个 cache 的哪个块」，网络想的是「哪段连续内存」。给每个人一副他们能看懂的地图，比逼所有人学同一张地图便宜。

## 5. swap：显存和内存之间的叉车

现在进入正题。当 Scheduler 决定把 seq 12 赶出去时，它会产出一个 `swap_out_map`，本质是 `dict[int, int]`——源块号到目标块号的映射。这个 map 一路传到 worker，最后落到 `CacheEngine.swap_out`（`lmdeploy/pytorch/engine/cache_engine/engine.py:288` 附近）：

```python
def swap_in(self, src_to_dst: dict[int, int]) -> None:
    self._swap(self._swap_in_pairs, src_to_dst)

def swap_out(self, src_to_dst: dict[int, int]) -> None:
    self._swap(self._swap_out_pairs, src_to_dst)
```

两个方法的差别只有一行：`_swap_in_pairs` 是 `(cpu, gpu, axis)`，`_swap_out_pairs` 在构造时被翻成了 `(gpu, cpu, axis)`。同一个 `_swap` 函数，方向反一下就能双向跑。

`_swap` 的核心循环（`lmdeploy/pytorch/engine/cache_engine/engine.py`，行号待核）：

```python
with torch.cuda.stream(self.cache_stream):
    for scache, dcache, entry_axis in cache_pairs:
        for idx in range(0, num_entries, entries_per_copy):
            sidx = src_idx[idx:idx + entries_per_copy]
            didx = dst_idx[idx:idx + entries_per_copy]
            sdata = scache.index_select(entry_axis, sidx)
            dcache.index_copy_(entry_axis, didx, sdata.to(dcache.device))
    self.swap_event.record(stream=self.cache_stream)
```

这里有三个值得停下来看的设计。

**第一，`torch.cuda.stream(self.cache_stream)`。** 搬运跑在一条专用 stream 上，不是计算 stream。原因很直白：GPU 在算第 N 步的时候，叉车可以同时把第 N+1 步要用的块搬进来。如果共用计算 stream，swap 就会成为一个必须串行等待的同步点，整个 pipeline 的吞吐会掉一个台阶。

**第二，`self.swap_event.record()`。** 独立 stream 的代价是正确性要自己保证。搬完之后必须在 `cache_stream` 上记一个 event，后续真正要用这块数据的地方得先 `wait_event`。这是典型的「用一小段同步代码，换一大段并行时间」。

**第三，`LOGICAL_BLOCKS_PER_COPY = 2`。** 这个常量限制每次 `index_select` 最多处理 2 个逻辑块（乘上 `pages_per_block` 就是实际的 kernel 页数）。为什么不一次性全搬？因为 `index_select` 会产生一个**临时的 device tensor**——搬 500 个块就是 500 块的额外显存峰值，本来显存就紧张，这一下可能直接 OOM。分片搬把峰值压到 2 块，代价是多几次 kernel launch。这是个非常显存的取舍：**显存是硬约束，launch 开销是软成本。**

还有一个细节藏在 `_swap` 开头：

```python
if not cache_pairs or not src_to_dst:
    return
```

空 map 直接返回，连 stream 都不进。Scheduler 在 decode 阶段每步都会传 `swap_in_map` 和 `swap_out_map`，绝大多数时候是空的。这个 early return 让「没有 swap」的常见路径几乎是零成本的。

## 6. copy：不是搬家，是复印

swap 是「从 A 库房搬到 B 库房」。还有一种操作是**原地复印**：把某个物理块的内容复制到另一个物理块，源块可能还要留着。

什么时候需要？前缀缓存。当两条序列共享同一个 prompt 前缀时，它们指向同一批物理块——省显存，也省了重复计算。但一旦其中一条要往这个块里写新 token，就不能直接写了，得先复制一份出来。这就是写时复制（copy-on-write）。

`copy_logical_blocks(copy_plan)` 干这件事（`lmdeploy/pytorch/engine/cache_engine/engine.py`，行号待核）：

```python
if copy_plan.size(1) == 0:
    return
block_copy.copy(copy_plan[0], copy_plan[1])
```

`copy_plan` 是个形状 `[2, num_pairs]` 的 `torch.long` tensor，两行分别是源和目标。方法体里有三道校验（必须是 tensor、必须二维且第一维为 2、必须 long），然后才转发给后端。

注意它跟 swap 的一个关键差别：**这里没有 `cache_stream`。** 注释写得很清楚——「Copy complete scheduler-sized blocks on the current stream」。因为写时复制是**计算的前置条件**：复制没完成，这一步的 attention 就不能算。放到别的 stream 上反而要加同步，得不偿失。

另一个差别：源和目标的索引是作为 **device tensor** 传进来的，全程不回读到 host。注释原话是「this device path never reads index values back to the host」。这是为了避免一次 GPU→CPU 同步——在这种每步都调的热路径上，一次同步可能就是几十微秒。

## 7. PD 分离：把 KV 当包裹发出去

前面说的都是单机内部的搬运。PD 分离（Prefill-Decode Disaggregation）是另一回事：prefill 机器算完 prompt 的 KV，把整块 cache 通过网络交给 decode 机器，decode 机器接着往下生成。

对 `CacheEngine` 来说，这是一次跨机器的物流。分三个阶段。

**阶段一：`p2p_initialize`。** 本地 `CacheEngine` 先确认自己的货物能被描述清楚——`_resolve_pd_cache_pools()` 会做一道硬检查：

```python
def _resolve_pd_cache_pools(self):
    if self.cache_config.block_size != self.cache_config.kernel_block_size:
        raise RuntimeError('PD migration does not support block_size != kernel_block_size.')
    return self.gpu_allocation.pools
```

为什么必须有这条限制？因为迁移是按「块」算偏移的。如果调度块和 kernel 页大小不一致，两端的块边界就对不齐，接收方拿到一段字节流也不知道该往哪个逻辑块里塞。这里选择**直接拒绝**，而不是做复杂的换算——换算逻辑一旦出错，表现是「生成结果变成乱码」，极难排查。

检查通过后，`describe_cache_pools` 把每个 pool 的形状、dtype、字节数打包成 `DistServeCachePoolInfo`，然后通过 `migration_backend_impl` 注册每一块显存的内存区域（memory region），返回一个 endpoint 描述。

**阶段二：`p2p_connect`。** 拿到远端的 pool 描述，`validate_cache_pool_layouts` 逐项比对。如果远端没给描述（老版本兼容），会走 `infer_remote_pool_without_metadata` 做推断。校验通过后缓存在 `_remote_pd_cache_pool_infos[remote_engine_id]` 里，后续迁移直接用。

**阶段三：`migrate`。** 真正的发货。输入是一批 `(remote_engine_id, [(src_block, dst_block), ...])`，先按远端引擎分组，再把「逻辑块对」翻译成「pool 级 assignment」——因为一个逻辑块可能横跨多个 pool（K 一个 pool、V 一个 pool、SSM 状态又一个 pool）。翻译完交给 `p2p_migrate` 异步执行。

整个链路长这样：

```mermaid
sequenceDiagram
    participant E as Engine
    participant C as CacheEngine
    participant B as MigrationBackend
    participant R as Remote Engine
    E->>C: Initialize PD link for remote engine
    C->>B: Build backend and register memory regions
    B-->>C: Return endpoint info and cache pools
    C-->>E: Return local endpoint description
    E->>C: Connect to remote endpoint
    C->>C: Validate local and remote pool layouts
    E->>C: Migrate finished prefill blocks
    C->>C: Group block pairs by remote engine
    C->>B: Send pool level assignment batch
    B->>R: Transfer KV pages over network
    R-->>E: Decode continues with migrated cache
```

## 8. 它和 Scheduler 到底怎么分工

到这儿可以画一条清晰的分界线了。第 5 章的 [Scheduler](05_scheduler.md) 产出的 `SchedulerOutput` 里有三个 map（`lmdeploy/pytorch/paging/scheduler.py`，`SchedulerOutput` dataclass，行号待核）：

| 字段 | 含义 | 谁来执行 |
|---|---|---|
| `swap_in_map` | 内存块 → 显存块 | `CacheEngine.swap_in` |
| `swap_out_map` | 显存块 → 内存块 | `CacheEngine.swap_out` |
| `copy_map` | 显存块 → 显存块（写时复制） | `CacheEngine.copy_logical_blocks` |

Scheduler 决定「做什么」，`CacheEngine` 决定「怎么做」。Scheduler 只认逻辑块号，`CacheEngine` 负责把它变成物理字节。这条边界非常硬——Scheduler 里没有一行代码知道 `block_size` 对应的显存形状是什么，`CacheEngine` 里也没有一行代码知道谁该被换出去。

顺便说一句，`CacheEngine` 还负责 `block_offsets` 这类元数据的物理侧准备——但那是第 8 章 [AttentionImpl](08_attentionimpl.md) 的地盘，这里先按下不表。

## 设计取舍

**为什么逻辑块和物理块要分开？**
收益是三个能力：前缀共享（两个逻辑块指向同一个物理块）、swap（物理块可以整体挪走而逻辑编号不变）、按需增长（序列变长时才申请新物理块）。代价是所有下游都要多一跳翻译——attention kernel 拿到的 `block_offsets` 是物理块号表，取 K/V 时要先查表再算地址。这一跳在 kernel 里是几行整数运算，几乎免费。如果强行用连续物理块，就回到了预分配时代，60%~80% 的显存浪费。

**为什么 swap 用独立 stream？**
收益是 swap 能和计算重叠，长上下文场景下吞吐能提升一个可观的比例。代价是正确性要自己维护：`swap_event` 必须被正确 wait，漏一处就是「偶尔读到旧数据」这种最恶心的 bug——它能跑通 99% 的测试，然后在线上偶发胡言乱语。另一个代价是临时显存峰值，所以才有了 `LOGICAL_BLOCKS_PER_COPY = 2` 的分片。

**为什么 swap pairs 在构造期就校验？**
收益是运行期零分支——`_swap` 里不需要 `if dtype 对不上`，直接 `index_copy_`。代价是构造期的失败无法降级：一旦 layout 不匹配，整个引擎起不来。这是个「宁可起不来，也不要跑出错结果」的立场，在推理系统里基本是共识。

**为什么 CacheEngine 不自己算形状？**
收益是多后端、多模型、多量化策略不需要动 `CacheEngine` 一行代码。代价是多了一层 `BlockCachePlan` 的间接，读代码时要多跳一次才能知道「K cache 到底长什么样」。这个代价对新读者不友好，但对维护者友好——加一个新模型只需要写一份 plan，不用碰搬运逻辑。

**PD 迁移为什么要求 `block_size == kernel_block_size`？**
牺牲了灵活性，换布局一致性。如果允许两者不等，迁移时要做跨块拼接，接收方还得处理「半个逻辑块」的中间状态。这个复杂度换来的收益微乎其微——真要调 `block_size`，部署时统一调就好了。

**CPU cache 全量预分配的问题在哪？**
`num_cpu_blocks` 在构造时就定死，`allocate_cpu_cache` 一次 `pin` 住全部内存。好处是 swap 时不会有分配失败的风险（这是一条不能失败的路径）。坏处是即使一条序列都没被换出，这块内存也一直占着——在容器内存限额紧张的部署里，这是个真实的成本。如果你发现服务启动就吃掉了几个 GB 的 host 内存，多半是这里。

## 面试视角

**Q1：KV cache 为什么要分页，而不是给每条序列预分配 `max_seq_len`？**

答：预分配按最大长度给每条序列留连续显存，实际生成长度往往只有最大长度的零头，浪费率 60%~80%。分页把显存切成固定大小的块（常见 64 token），按需发放，浪费只发生在每条序列的最后一块，PagedAttention 论文报告能压到 4% 以下。分页还顺带解锁了两个能力：前缀共享（多个逻辑块指向同一物理块）和 swap（物理块可以整体挪走而逻辑编号不变）。代价是 attention kernel 要多一次块表查找，以及块内碎片无法避免。

陷阱：很多人只答「省显存」，却答不出「分页之后 attention 怎么算」。追问到 `block_offsets` 是什么、kernel 怎么定位 K/V，就露馅了。

**Q2：swap 为什么放在独立的 CUDA stream 上？怎么保证正确性？**

答：放独立 stream 是为了让搬运和计算重叠——第 N 步在算的时候，第 N+1 步要用的块已经在搬了。如果共用计算 stream，swap 会变成一个必须串行等待的同步点。正确性靠 event：搬运结束后在 `cache_stream` 上 `swap_event.record()`，后续真正要读这块数据的地方必须先 `wait_event`。另外 swap 是分片执行的（每批 2 个逻辑块），因为 `index_select` 会产生临时 device tensor，一次性搬太多会导致显存峰值暴涨。

陷阱：只答「用独立 stream 更快」，不提 event 同步。独立 stream 不加同步是数据竞争，不是优化。

**Q3：前缀缓存命中时两个序列共享物理块，怎么防止互相写坏？**

答：写时复制。共享状态下两个序列的 `block_offsets` 指向同一个物理块，只读没问题。一旦某条序列要往这个块追加 token，`CacheEngine.copy_logical_blocks` 先把这个块复制到新的物理位置，然后修改这条序列的块表指向新块，源块留给另一条序列继续用。这个复制必须在**当前计算 stream** 上同步完成——它是本步 attention 的前置条件，不能异步。索引是 device tensor，不回读 host，避免 GPU→CPU 同步。

陷阱：说成「加锁保护」。GPU 上没有这种锁，正确的机制是复制而不是互斥。

**Q4：PD 分离里，为什么不让网络层直接读显存，而要让 CacheEngine 参与？**

答：三个原因。第一，网络层不知道显存布局——一个逻辑块可能横跨 K pool、V pool、SSM 状态 pool 三处，只有 `CacheEngine` 手上有 `pools` 的完整描述。第二，注册内存区域（memory region）必须由持有显存的一侧做，这是 RDMA 的前提。第三，两端布局必须校验一致，`validate_cache_pool_layouts` 比对的是 pool 级的形状和 dtype，网络层做不到这件事。所以 `CacheEngine` 在这里的角色是「报关行」：它把本地货物翻译成对方能看懂的单据。

陷阱：说「CacheEngine 负责传输」。它不传输，它负责描述、校验、翻译；真正的传输在 `migration_backend_impl` 里。

**Q5：`block_size` 怎么选？大了小了各有什么问题？**

答：`block_size` 是碎片和开销的权衡。小了（比如 16），块内碎片小，但块数变多——块表变长、kernel 里的间接寻址次数变多、swap 的元数据开销变大。大了（比如 256），块表短、kernel 效率高，但每条序列最后一块的浪费变大：block_size 为 256 时，一条 300 token 的序列占 2 块（512 槽位），浪费 41%。常见取值是 64，因为它在两边都还过得去。另外 `block_size` 还会和 kernel 的实现绑定——比如某些 FlashAttention 变体要求块大小是 64 的倍数，PD 迁移更是直接要求 `block_size == kernel_block_size`。

陷阱：只从「显存利用率」一个维度答。真实系统里 kernel 效率、swap 元数据开销、迁移布局约束，都会反过来限制这个值。

## 下一章

到这儿，仓库已经建好了：货架按逻辑块和物理块两套编号摆好，叉车能在显存和内存之间来回搬，跨机器的发货通道也通了。`CacheEngine` 保证了「货在正确的位置」。

但还有最后一个问题没回答：**谁来取货？**

注意力计算要拿到某一层的 K cache、V cache，加上当前的 query，算出 softmax。这一坨计算可以有很多种实现——Triton 写的 paged attention、FlashAttention 的 varlen 版本、FlashMLA 的稀疏版本、还有各种量化 KV 的专用 kernel。选哪个？什么时候选？同一个模型的不同层能不能用不同实现？

这就是下一章 [OpsBackend](07_opsbackend.md) 要回答的问题：谁来决定「这一层用哪把刀」。