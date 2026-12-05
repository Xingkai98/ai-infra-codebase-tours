# Chapter 7: AttentionBackend

## 一个开端问题：把 batch size 从 8 调到 16，输出成了乱码

想象你接手了一个已经跑通的推理服务。它稳定生成，日志干净。某天业务量涨了，你把并发上限从 8 提到 16，重启，压测。没有报错，没有崩溃，但生成的中文变成了乱码，偶尔还夹着上一个请求的片段。

排查了半天，最后发现问题出在一个只有 17 个 int32 的数组上：`kv_indptr`。它是在启动时按"最多 8 个请求"预分配的，长度 9。CUDA graph 捕获时录进了它的地址。你把 batch 提到 16，重放的时候 kernel 按 16 个请求去读这个只有 9 个元素的缓冲区——读到了别人家的显存。

这个 bug 不是"写错了某一行"，而是**契约没被遵守**：谁负责分配 `kv_indptr`？谁负责在重放前把它填好？谁决定这个 buffer 多大？谁保证填完之前调度器不改共享数据？

`AttentionBackend` 就是这份契约。它像**电源插座标准**：不同国家的电器内部电路千差万别，但只要插头是国标两孔，插上去就能用。`FlashInferMLAAttnBackend` 是一个满足国标的电器，`TritonAttnBackend` 是另一个。上层 `ModelRunner` 和 `EagerRunner` 不关心电器内部怎么绕线圈，只按标准插上去。

读完本章，你会明白三件事：

1. 为什么注意力元数据的初始化被拆成**三个**方法，而不是一个带参数的函数；
2. `AttentionBackend` 基类上那二三十个 `bool` 类属性到底是干什么用的；
3. 调度器怎么知道"attention 已经读完了，你可以改缓冲区了"——也就是 `SharedReadEnds` 这套 WAR 屏障。

## 契约只有三个方法

打开 `python/sglang/srt/layers/attention/base_attn_backend.py:85`，你会看到基类定义。它的文档字符串把契约写得非常直白：

```python
def init_forward_metadata(self, forward_batch: ForwardBatch):
    """Eager entry point. Default = ``_out_graph(fb) + _in_graph(fb)``."""
    self.init_forward_metadata_out_graph(forward_batch)
    self.init_forward_metadata_in_graph(forward_batch)
```

（`base_attn_backend.py:169`）

这一个方法把另外两个串起来。为什么是两个？因为**捕获（capture）和重放（replay）之间有一条硬边界**：`with torch.cuda.graph(g):` 里面录进去的东西，只能是 GPU 上跑的、形状固定的 kernel。任何 `.item()`、`.cpu()`、`.tolist()`、动态 shape 的 `torch.empty()`，录进去都会在重放时行为未定义——轻则读到旧值，重则段错误。

所以契约把元数据准备劈成两半：

| 方法 | 跑在哪 | 允许做什么 |
|---|---|---|
| `init_forward_metadata_out_graph(fb, in_capture=False)` | `with graph.capture():` 之外 | 读 CPU 数据、算动态 shape、建 wrapper、分配临时 workspace |
| `init_forward_metadata_in_graph(fb)` | `with graph.capture():` 之内 | 只能是可录制的、静态 shape 的 GPU op |

（`base_attn_backend.py:192` 与 `:218`）

`init_forward_metadata_in_graph` 的文档字符串里有一句像是给 CI 看的警告：

```python
"""Lint contract for overrides: body must NOT call ``.item()`` /
``.cpu()`` / ``.tolist()`` / dynamic-shape ``torch.empty()``."""
```

翻译成白话：这个函数里出现任何一个 `item()`，你的捕获图就是一具僵尸——重放时它会永远返回捕获那一刻的值。

`in_capture` 这个参数不是冗余的。`FlashInferMLAAttnBackend.init_forward_metadata_out_graph`（`python/sglang/srt/layers/attention/flashinfer_mla_backend.py`，行号待核）里，捕获分支会老老实实做一次 `seq_lens.sum().item()` 和 `seq_lens.cpu()` 来建 wrapper；而重放分支走的是另一条路——用 host 侧准备好的 pinned 数组喂给 wrapper，绕开任何同步。同一个方法名，两套身体。

顺带一提：旧的 `init_forward_metadata_capture_cuda_graph` 和 `init_forward_metadata_replay_cuda_graph` 已经从 ABC 中被彻底删除。文档字符串写得很客气："out-of-tree backends overriding those must migrate"。不客气地说就是：不迁移就别想编译过。

## 基类上挂满了开关

`AttentionBackend` 不是一个只有抽象方法的瘦接口。它是一个**胖子**——上面挂了二十多个类属性，几乎每个都是 `bool`，默认值基本都是 `False`：

```python
plans_padded_extend_rows: bool = False
supports_ragged_verify_graph: bool = False
max_window_sub_pools: int = 1
needs_cpu_seq_lens: bool = True
extend_dummy_seqs_capped_by_req_pool: bool = False
```

（`base_attn_backend.py:110` 起）

这套设计的逻辑是：**新后端只 override 它关心的那几个开关，其余全部继承默认值**。对比一下另一种做法——纯抽象基类，只留三个 `init_*` 方法，能力查询全走 `hasattr()`——你会立刻发现问题：`hasattr` 在热路径上是开销，而且拼错了属性名不会报错，只会永远返回 `False`。声明在基类上，拼错了 `AttributeError`，IDE 还能补全。

举两个具体的开关看看它们有多"具体"：

- `extend_dummy_seqs_capped_by_req_pool`（`base_attn_backend.py:253`）：注释写着"预分配 per-seq 元数据到 req-pool 大小的后端（比如 triton 的 `kv_indptr`），dummy extend batch 必须满足 `batch_size <= req_to_token_pool.size`"。`FlashInferMLAAttnBackend` 把它设成了 `True`，因为它的 `kv_indptr` 就是按 `max_bs + 1` 分配的。
- `data_type` / `kv_cache_dtype`（`base_attn_backend.py:136`）：默认 `None`。注释解释了原因——只有 MLA/MHA 的 fp8 fuse-rope 检查需要它们，但调用方希望**对任何后端都能直接读，不用 `getattr`**，包括那些根本没设这两个字段的 hybrid wrapper。

还有两个"结构性"字段值得单独提：

```python
attn_backend_list: Optional[list] = None   # wrapper 后端指向子后端
forward_metadata: Optional[object] = None  # 本轮元数据的快照位
```

（`base_attn_backend.py:143` 与 `:148`）

第一个是为了让 `HybridLinearAttnBackend` 这类"包装器后端"能被通用代码枚举出所有子后端；第二个是给 metadata glue graph（元数据粘贴图）用的——捕获前把 `forward_metadata` 快照下来，重放后恢复。**这两个字段声明在基类上，是为了让通用代码能不加 `hasattr` 地读**。这是同一套哲学的第三次出现。

还有一个 `@property`：

```python
@property
def kv_layers(self) -> KVLayerRouter:
    return self.token_to_kv_pool.layer_router
```

（`base_attn_backend.py:157`）

为什么每次访问都重新派生，而不是 `__init__` 里存一份？注释给了答案：frozen-KV MTP 的 draft worker 会把自己的 backend 的 pool **换成 target 的 pool**，读写必须跟着换。缓存一份就等于缓存了一个过期的指针。

## 调度器什么时候可以改缓冲区

现在回到开头那个乱码。假设你已经把 `kv_indptr` 分配对了，还有一个问题没解决：**调度器什么时候能安全地覆写 `seq_lens`？**

`seq_lens` 是一块 GPU 上的共享缓冲区。调度器每步都会往里写新的长度；attention 后端在 forward 里读它。如果调度器在 attention 还没读完的时候就把 `seq_lens` 改了，attention 就会用新的长度去读旧的 KV cache——数据竞争。

这叫 WAR（Write-After-Read）冲突。解决办法是让后端自己声明"我什么时候读完"：

```python
class SharedReadEnds(Enum):
    PRE_REPLAY = 1   # init_forward_metadata_out_graph 之后
    IN_REPLAY = 2    # init_forward_metadata_in_graph 之后
    POST_REPLAY = 3  # 元数据快照尚未实现
    UNKNOWN = 4      # 未审计 -> 整段前向的粗粒度 fence
```

（`base_attn_backend.py:71`）

默认实现（`base_attn_backend.py:286`）非常保守：

```python
def shared_read_ends(self, fm: ForwardMode) -> SharedReadEnds:
    if fm.is_decode() or fm.is_target_verify():
        return SharedReadEnds.IN_REPLAY
    return SharedReadEnds.UNKNOWN
```

decode 和 target verify 走 CUDA graph，图一重放完，共享数据就读完了，所以敢报 `IN_REPLAY`。而 prefill 走 eager，后端可能在 forward 的任意深位置还在读 `seq_lens`，无法静态判断，只能报 `UNKNOWN`——意思是"你等到整个前向结束再来问我"。

`resolve_prefill_shared_read_ends`（`base_attn_backend.py:293`）在这之上又加了两道闸：

```python
if envs.SGLANG_FORCE_COARSE_WAR_BARRIER.get():
    return SharedReadEnds.UNKNOWN
if forward_batch.forward_mode != ForwardMode.EXTEND:
    return SharedReadEnds.UNKNOWN
```

想优化 prefill 的屏障粒度？先打开 `SGLANG_ENABLE_PREFILL_WAR_READ_DONE`，再让你的后端通过"审计"——override `_snapshot_prefill_shared_reads` 并证明自己没有晚于 `PRE_REPLAY` 的共享读。出厂默认走最慢但最安全的路。这个取舍我们在后面「设计取舍」里再展开。

> 上一章 [BaseRunner](06_baserunner.md) 里提到的 `maybe_publish_prefill_shared_read_done`，就是拿这个方法返回的枚举去决定什么时候发布"大家可以改了"的信号。两个组件在这里握手。

## 看一个真实后端怎么填肉

`FlashInferMLAAttnBackend`（`python/sglang/srt/layers/attention/flashinfer_mla_backend.py`，类定义行号待核）是 MLA 模型的 FlashInfer 实现。它的构造函数干的第一件正经事，就是把所有"会被录进图里"的缓冲区**提前分配好**：

```python
max_bs = get_cuda_graph_max_batch_size(model_runner.req_to_token_pool.size)
self.kv_indptr = torch.zeros((max_bs + 1,), dtype=torch.int32, device=...)
```

（`flashinfer_mla_backend.py`，行号待核）

注意这里用的是 `get_cuda_graph_max_batch_size(...)`，不是 `req_to_token_pool.size`。注释解释得很清楚：DP attention / DeepEP / MegaMoE 场景下，MLP sync 会把请求数 padding 到 attn-tp 对齐，所以 dummy batch 可能比 req pool 还大。**这一个 `+1` 和对齐，就是开头那个乱码 bug 的正解**。

接着它建了四个 wrapper：

| wrapper | 用途 |
|---|---|
| `prefill_wrapper_ragged` | 非分页的 ragged prefill |
| `prefill_wrapper_paged` | 分页 MLA prefill |
| `prefill_wrapper_verify` | target verify（投机解码） |
| `decode_wrapper` | 单 token decode |

四个 wrapper 共享同一块 `workspace_buffer`，这块 buffer 通过 `get_buffer("flashinfer_mla_workspace", ...)` 从进程级缓存里取，大小来自环境变量 `SGLANG_FLASHFIRE_WORKSPACE_SIZE`（`envs.SGLANG_FLASHINER_WORKSPACE_SIZE`，拼写以源码为准，待核）。这样同一个进程里多个 backend 实例不会重复吃几 GB 显存。

再看一个细节：`decode_cuda_graph_metadata` 是一个以 batch size 为键的 `dict`。捕获时遇到新的 bs 就建一个新 wrapper 塞进去；重放时按当前 bs 取出来用。源码注释说明了为什么按 bs 而不是按 (bs, mode) 索引：

> Graph variants of one batch size share the wrapper: replay re-plans only this one, and every variant's kernels read it.

翻译：同 batch size 的多个图变体（比如不同的 ragged verify 布局）共用同一个 wrapper，重放时只重新规划这一个，所有变体的 kernel 都读它。**用一个对象换一次 host 侧规划，省掉重复的 begin_forward 开销。**

最后一个有意思的地方是 mask 的处理：

```python
self.causal = _planned_causal(model_runner.model)
```

`_planned_causal` 会遍历模型里所有的 `RadixAttention`，收集它们的 `attn_type`。如果发现模型同时混了 `ENCODER_ONLY` 和因果注意力层，直接抛异常——因为分页 MLA wrapper 在 plan 的时候只认一个 mask，混了就必错。

## 捕获、重放、eager 三种时序

把上面所有东西串起来，一次完整的生命周期是这样的：

```mermaid
sequenceDiagram
    participant R as EagerRunner
    participant B as AttentionBackend
    participant F as FlashInfer
    participant G as CudaGraph

    Note over R,G: 捕获阶段只需一次
    R->>B: 图外准备元数据并标记捕获
    B->>F: 规划分页索引与包装器
    R->>G: 开始捕获
    R->>B: 图内准备元数据
    B->>F: 只提交可录制的 GPU 操作
    R->>G: 结束捕获

    Note over R,G: 重放阶段每步一次
    R->>B: 图外刷新元数据
    R->>G: 重放图
    G->>F: 自动重跑录制好的 kernel
```

对应到代码，`EagerRunner._execute_decode`（`python/sglang/srt/model_executor/runner/eager_runner.py`，行号待核）里有一段很能说明问题：

```python
if forward_batch.needs_forward_metadata_init():
    if hasattr(model_runner.model, "prepare_forward_batch"):
        model_runner.model.prepare_forward_batch(forward_batch)
    model_runner.attn_backend.init_forward_metadata(forward_batch)
```

`init_forward_metadata` 在这里是**默认包装器**——它串行调用 `out_graph` 再调用 `in_graph`。eager 路径没有 `with graph.capture():`，所以 `in_graph` 里的东西会当场执行一遍。这就是为什么 `in_graph` 必须写成"可录制也行、直接跑也行"的形式：同一份代码，两种执行环境。

而在 `_execute_extend` 里有更完整的一段：

```python
model_runner.attn_backend.init_forward_metadata(forward_batch)
shared_read_ends = model_runner.attn_backend.resolve_prefill_shared_read_ends(
    forward_batch
)
maybe_publish_prefill_shared_read_done(
    model_runner, shared_read_ends, torch.get_device_module(model_runner.device)
)
```

（同上文件，行号待核）

三行代码，三件事：准备元数据 → 问"你读完了吗" → 发布信号。这就是 WAR 屏障的完整闭环。

## 设计取舍

**为什么是"胖基类 + 一堆默认 False 的类属性"，而不是"瘦基类 + 能力查询对象"？**

瘦基类听起来更干净：`AttentionBackend` 只有三个抽象方法，能力全部通过 `backend.capabilities().supports_ragged_verify_graph` 查。但代价是：每次能力查询都是一次函数调用 + 一次属性访问，而这些判断散落在捕获、重放、调度器投票等热路径上；更糟的是拼错字段名不会报错，只会静默地返回 `False`，然后你在三个月后的一个偶发超时里发现它。

胖基类的代价也很明显：基类文件三百多行，二十多个开关，新手第一眼看到会懵——"我需要实现哪些？"答案其实是"绝大部分不用管"。这是一种**为扩展性牺牲可读性**的选择，只有在"后端数量会持续增长"的前提下才划算。SGLang 显然赌了这一把。

**为什么把初始化拆成三个方法，而不是一个 `init(phase=...)`？**

拆开的好处是调用点是静态可查的：`in_graph` 的注释能写成一条 lint 规则，CI 可以 grep 这个函数体里有没有 `.item()`。一个带 `phase` 参数的统一入口做不到这件事——你没法静态判断某次调用走的是哪个分支。

代价是：后端作者可能把 host 逻辑错放进 `in_graph`，而这个错误**不会在启动时报错**，只会在捕获后重放时表现为"值永远停在捕获那一刻"。这是这类 bug 最典型的失败模式，也是为什么文档字符串要用大写加粗的语气写 "must NOT"。

**`SharedReadEnds` 默认 `UNKNOWN` 保守到什么程度？**

保守到 prefill 阶段整个前向都要围一道粗粒度 fence。在 DP attention + 大 batch prefill 的负载下，这意味着调度器线程会被阻塞到前向结束才能提交下一步的 batch——吞吐直接受损。所以才有 `SGLANG_ENABLE_PREFILL_WAR_READ_DONE` 这个 opt-in 开关：正确性默认兜住，性能靠审计后放开。这是**正确性优先、性能靠显式声明**的典型取舍，和 CUDA graph 本身"要么全对要么全错"的性格是一致的。

## 面试视角

**Q1：CUDA graph 捕获为什么要求 attention metadata 初始化拆成图内和图外两段？**

答：CUDA graph 只能录制 GPU 上形状固定的 kernel 序列。元数据准备经常需要读 host 数据——`seq_lens.sum().item()` 要一次设备到主机同步，`seq_lens.cpu()` 要一次拷贝，这些操作无法被录制，录进去重放时会永远返回捕获时刻的值。所以契约把逻辑分成 `out_graph`（图外，允许 CPU 交互和动态 shape）和 `in_graph`（图内，只能是纯 GPU 静态 op），再用 `init_forward_metadata` 这个默认包装器在 eager 路径上把它们串起来。边界在于：`in_graph` 里一旦混进 `.item()` 或动态 `torch.empty()`，bug 不会在启动时暴露，只在重放时表现为"数据陈旧"。

常见错误答案："因为图内不能调用 Python。" —— 不对，图内可以调用 Python，只是 Python 里发起的 GPU 操作必须是可录制且静态 shape 的。真正被禁的是**同步点**和**动态形状分配**。

**Q2：`kv_indptr` 为什么按 `max_bs + 1` 分配，而这个 `max_bs` 又要走 `get_cuda_graph_max_batch_size` 而不是直接用 `req_to_token_pool.size`？**

答：`kv_indptr` 的语义是"第 i 个请求的 KV 起始偏移"，要覆盖 batch 里第 0 到第 bs 个位置，所以长度是 `max_bs + 1`。不能直接用 req pool 大小的原因是：DP attention、DeepEP、MegaMoE 这些并行策略下，MLP sync 会把请求数 padding 到 attn-tp（以及 context parallel）的对齐宽度，dummy batch 因此可能比 req pool 还大。`get_cuda_graph_max_batch_size` 就是把这个 padding 算进去的函数。边界在于：这种后端要显式把 `extend_dummy_seqs_capped_by_req_pool` 设成 `True`，告诉通用代码"我的 extend dummy batch 不能超过 req pool"。

常见坑：把 `max_bs + 1` 写成 `max_bs`，然后在小 batch 下一切正常，一上并发就踩到下一个请求的元数据。

**Q3：`AttentionBackend` 为什么把 `data_type` 和 `kv_cache_dtype` 声明在基类上、默认 `None`，而不是让需要它们的后端自己加属性？**

答：因为调用方（比如 trtllm_mla 的 fuse-rope 路径）希望**对任何后端都能直接读这两个字段**，包括那些根本不关心的后端，也包括 `HybridLinearAttnBackend` 这种不设字段的包装器。如果不在基类声明，调用方就得写 `getattr(backend, "kv_cache_dtype", None)`——这在热路径上是额外开销，而且拼错字段名不会报错。声明在基类上让"读不到的字段"变成一个有明确语义的 `None`，而不是一个静默的 `AttributeError` 兜底。同样的哲学还出现在 `attn_backend_list` 和 `forward_metadata` 上。

常见错误答案："因为这样类型检查能过。" —— 部分对，但真正的收益是运行期语义：`None` 表示"这个后端不使用该概念"，而不是"我不知道"。

**Q4：调度器怎么知道 attention 已经读完共享缓冲区了？**

答：靠后端自己声明的 `shared_read_ends(forward_mode)`，返回一个 `SharedReadEnds` 枚举，按"读得有多晚"排序：`PRE_REPLAY` < `IN_REPLAY` < `POST_REPLAY` < `UNKNOWN`。默认实现对 decode 和 target verify 返回 `IN_REPLAY`（图一重放完就读完了），对 prefill 返回 `UNKNOWN`（保守，等到整个前向结束）。prefill 想优化粒度必须先打开 `SGLANG_ENABLE_PREFILL_WAR_READ_DONE`，再 override `_snapshot_prefill_shared_reads` 证明自己没有晚读。`resolve_prefill_shared_read_ends` 拿到结果后，`maybe_publish_prefill_shared_read_done` 据此发布信号，调度器的 WAR 屏障才开始放行。边界在于：报得太早 = 数据竞争；报得太晚 = 吞吐下降。

常见坑：以为 `UNKNOWN` 是"没实现"的意思。它其实是"未审计，按最坏情况处理"——一个语义明确的保守档位。

**Q5：如果让你新增一个 Triton 后端，你需要实现哪些东西？**

答：最小集是 `init_forward_metadata_out_graph` 和 `init_forward_metadata_in_graph` 两个方法（或者 override `init_forward_metadata` 保留独立 eager 实现）。然后按需 override 类属性：如果 `kv_indptr` 按 req pool 大小预分配，设 `extend_dummy_seqs_capped_by_req_pool = True`；如果不读 `seq_lens_cpu` / `seq_lens_sum`，设 `needs_cpu_seq_lens = False` 省掉一次主机拷贝；如果支持投机解码的 ragged verify，设 `supports_ragged_verify_graph = True`。构造函数里要预分配所有会被录进图的缓冲区，并在 `ServerArgs` 的 `ATTENTION_BACKEND_CHOICES` 里注册名字（见 [ServerArgs](01_serverargs.md) 里 `add_attention_backend_choices` 那段）。最后，如果你想让 prefill 的 WAR 屏障更细，还得 override `shared_read_ends`——但这是可选项，不做也不会错。

常见错误答案："继承 ABC 然后实现所有抽象方法。" —— 这个基类几乎没有 `@abstractmethod`，它靠的是**默认值 + 文档契约**，而不是编译器强制。你得自己读注释。

---

现在你已经知道"元数据什么时候准备、图什么时候捕获、数据什么时候读完"这三件事怎么对上。但还有一个问题悬着：这些 backend 实例**是谁创建的**？谁在启动时读 `ServerArgs` 里的 `--attention-backend` 字段，决定该 new 出 `FlashInferMLAAttnBackend` 还是别的？谁把这个实例挂到 `ModelRunner` 身上，又把它一路传到每个 `RadixAttention` 层的？答案在下一章：[TpModelWorker](08_tpmodelworker.md)。