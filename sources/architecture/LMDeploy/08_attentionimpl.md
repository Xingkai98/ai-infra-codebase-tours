# Chapter 8: AttentionImpl

一份长合同刚被切成 token，送进 Llama 某一层。模型层最终看到的，往往只是类似 `self.attn_fwd(...)` 的一次调用；原文中 `LlamaAttention.forward` 的具体行号待核。真正的问题是：**同一次调用，为什么 prefill 和 decode 会走出完全不同的性能路径？** 第 7 章 [OpsBackend](07_opsbackend.md) 讲的是工厂如何选中后端实现；本章往下走一步，看被造出来的 `AttentionImpl` 到底长什么样、拿到什么、如何把阶段差异关进 kernel。

可以把 `AttentionImpl` 比作**标准化灶台**：模型层只负责把 q、k、v 放上操作面板，指一下 KV cache 在哪，再递一张写着火候的工单 `AttentionMetadata`。面板背后是 FlashAttention、PagedAttention 还是别的 kernel，调用者不需要知道。这个类比成立的前提，是接口足够稳定，而阶段差异被 metadata 和 kernel 吸收。

## 1. 契约：一个抽象类，一组收敛参数

`AttentionImpl` 是一个继承 `ABC` 的泛型类，定义在 `lmdeploy/pytorch/backends/attention.py:132`。泛型参数 `T` 绑定 `AttentionMetadata`，意味着不同后端可以扩展自己的 metadata，而模型层只依赖基类字段。

构造函数把模型配置翻译成算子参数，入口在 `lmdeploy/pytorch/backends/attention.py:135`。其中三个默认值最关键：

- `scale` 缺省是 `1/sqrt(head_size)`，见 `lmdeploy/pytorch/backends/attention.py:149`；
- `num_kv_heads` 缺省等于 `num_heads`，即退化为 MHA；
- `v_head_size` 缺省等于 `head_size`。

GQA、MQA、MLA 的差异，最终都收敛到 `num_heads`、`num_kv_heads`、`v_head_size` 这几个数字上，而不是散落在模型层的 if 分支里。构造函数还接收 `alibi`、`sliding_window`、`logit_softcapping`、`causal`、`use_flash_mla` 等可选参数，`**kwargs` 则留给后端做逃生舱，避免某个后端的私有参数污染公共签名。

真正强制子类实现的是 `forward`，签名在 `lmdeploy/pytorch/backends/attention.py:206`。参数可以分三组：

- **本步新算出来的**：`query`、`key`、`value`。prefill 时是整段 prompt，decode 时 `query` 通常只有一个 token。
- **历史仓库**：`k_cache`、`v_cache`。它们是分页后的 block 张量，形状由后端决定，不是普通的 `[batch, seq, head, dim]`。
- **工单**：`attn_metadata`。它告诉实现“这是 prefill 还是 decode”“每条序列的 KV 有多长”“逻辑块号到物理块号怎么映射”。

剩余参数是可选钩子：`k_scales_zeros` / `v_scales_zeros` 给量化 KV cache 用，`learnable_sink` 给带 sink token 的模型用，`nsa_indices` 给稀疏注意力用。默认值全是 `None`，不用的模型一行都不用改。

还有一个容易忽略的接口边界：`fill_and_flatten_latent_kv_cache` 在基类中给出默认拒绝实现，见 `lmdeploy/pytorch/backends/attention.py:193`。这表示“可能需要”的能力先占位，默认 `NotImplementedError`，谁需要谁覆盖；而不是逼所有子类写空实现。这正是抽象层常用的手法：**公共签名保持窄，扩展能力按需打开。**

## 2. AttentionMetadata：灶台的操作面板

不同菜系需要不同按钮。`AttentionMetadata` 是基类，只放最通用的字段，定义在 `lmdeploy/pytorch/backends/attention.py:14`。其中真正决定行为的是：

| 字段 | 含义 | 谁在用 |
| --- | --- | --- |
| `is_decoding` | 本步是 decode 还是 prefill | 后端分派与 kernel 选择 |
| `block_offsets` | 逻辑块到物理块的页表 | KV cache 读写 |
| `q_seqlens` | 每条序列本步 query 长度 | 变长 kernel 的入口 |
| `kv_seqlens` | 每条序列的 KV 总长 | kernel 的变长上界 |
| `cu_seqlens_q/k` | 前缀和 | varlen kernel 的切段依据 |
| `quant_policy` | KV cache 量化策略 | 是否走量化/反量化分支 |

`block_offsets` 存的是**物理块号**，不是显存地址。第 6 章 [CacheEngine](06_cacheengine.md) 说过，块的实际地址由 cache 张量加块号算出来；kernel 只认块号。这是分页能跨进程、跨卡迁移的前提。

这些字段通常不是模型层逐层填的，而是 `OpsBackend.update_step_context` 在每步开始时统一构建。片段里 Ascend 后端的 `update_step_context` 也展示了这种职责：整理 dtype、前缀和、KV 起点和 attention mask。不同后端的 metadata 类可以继续扩展，例如 `V4AttentionMetadata` 单独服务 DeepSeek-V4 的稀疏注意力，而 `V4AttentionImpl` 也是独立 ABC，见 `lmdeploy/pytorch/backends/attention.py:101`。这说明：**通用注意力尽量共用面板，差异过大的注意力另开面板。**

## 3. 从 BuildSpec 到实现

第 7 章已经走过 `OpsBackend.build_op` 的分派链路（见 [OpsBackend](07_opsbackend.md)），这里只补最后一环：注意力用 `PagedAttentionBuildSpec` 打包构造参数，定义在 `lmdeploy/pytorch/backends/attention.py:224`。它是一个 `frozen=True` 的 dataclass，字段包括 `num_heads`、`head_dim`、`scale`、`num_kv_heads`、`v_head_dim`、`alibi`、`sliding_window`、`logit_softcapping`、`causal`、`use_flash_mla`、`mla_index_topk`、`learnable_sink`、`block_sparse_size` 等。

`frozen=True` 意味着 spec 可哈希、可缓存；`BuildSpec` 的泛型参数则声明“这个 spec 造出来的东西是 `AttentionImpl`”。以 Dlinfer 后端为例，`build_op` 中一旦 `isinstance(spec, PagedAttentionBuildSpec)` 命中，就构造 `DlinferAttentionImpl`，见 `lmdeploy/pytorch/backends/dlinfer/op_backend.py:79`。构造参数从 spec 字段一一映射过去，模型层不参与。

这类实现通常还会在构造时 import 并绑定 kernel 函数。Dlinfer 的 `DlinferAttentionImpl.__init__` 就把 `fill_kv_cache`、`paged_attention_fwd`、`sparse_attention_fwd` 存成实例属性；这样 `forward` 里是纯属性查找，不用每步走模块导入。对 decode 这种每 token 调一次的路径，这点开销也值得省。

## 4. 一次 forward 的共同骨架

以 Dlinfer 实现为例，`forward` 入口在 `lmdeploy/pytorch/backends/dlinfer/attention.py:66`。它先展开 metadata：

```python
block_offsets = attn_metadata.block_offsets
q_seqlens = attn_metadata.q_seqlens
kv_seqlens = attn_metadata.kv_seqlens
is_decoding = attn_metadata.is_decoding
```

然后调用 `fill_kv_cache` 写入本步 K/V，见 `lmdeploy/pytorch/backends/dlinfer/attention.py:112`。接着处理 `inplace`：如果允许原地写，就直接复用 `query` 的缓冲；否则新建输出张量。之后如果有 `nsa_indices`，走稀疏注意力分支；否则调用 `paged_attention_fwd`，见 `lmdeploy/pytorch/backends/dlinfer/attention.py:143`。注意，`is_decoding=is_decoding` 会作为参数传给 paged attention kernel，而不是在模型层展开成两个调用点。

原文曾以 `TritonAttentionImpl` 为例描述“三段式”的 Python 分叉，并提到 `default.py` 中的具体行号；这些细节不在本次片段中，相关行号待核。但从片段可证的 Dlinfer/Ascend 实现看，共同骨架是明确的：**先按 metadata 填 cache，再按 metadata 调 kernel，prefill/decode 的差异由后端在 kernel 或内部调度中吸收。** 这就是统一接口的价值：模型层永远只写一次 `self.attn_fwd(...)`。

下面这张图描述一次 forward 的完整动线：

```mermaid
sequenceDiagram
    participant M as Model
    participant A as AttentionImpl
    participant Meta as Metadata
    participant C as KVCache
    participant K as Kernel
    M->>A: pass query key value and cache tensors
    A->>Meta: read is_decoding and block_offsets
    A->>C: fill new K/V into pages
    alt decoding step
        A->>K: launch paged attention with is_decoding
        K->>C: gather KV pages by block table
        K-->>A: attention output
    else prefill step
        A->>K: launch varlen or paged prefill kernel
        K->>C: read/write KV according to metadata
        K-->>A: attention output
    end
    A-->>M: return attention output
```

## 5. decode 与 prefill：两条相反的取舍

decode 路径的核心是“按页读”。`paged_attention_fwd` 接收 `block_offsets`、`kv_seqlens`、`q_seqlens` 等 metadata，由 kernel 内部拿着页表逐页 gather KV。它不要求先把整条 KV cache 复制成连续张量，因此显存利用率更高，decode 也少了一次全量拷贝。代价是访存模式变随机：`block_size` 太小，每次 gather 只取少量 token，带宽会浪费在索引上；所以后端通常取 16、32 或 64，用块内连续性摊薄索引开销。

prefill 路径则相反。它通常需要先把本步新 K/V 写入分页 cache，再让 attention kernel 处理整段 query。原文提到 `flatten_kv_cache` 会把分页 KV 摊平成连续张量，再交给 varlen flash attention；这部分 CUDA 具体实现不在本次片段中，相关行号待核。但从接口设计上可以确认：基类专门给 latent KV 留了 `fill_and_flatten_latent_kv_cache` 钩子，见 `lmdeploy/pytorch/backends/attention.py:193`，说明“写入 + 摊平”是某些后端和模型的正式能力，而不是模型层临时拼出来的旁路。

一笔额外的全量 KV 拷贝，换来 kernel 可以用最简单的连续访存。这是一笔明确的账：prefill 的计算量大，拷贝占比相对可控；decode 每步只算一个 token，绝不能承受这种拷贝，所以走零拷贝分页读。**两条路径的取舍方向刚好相反，却共用同一个 `forward` 签名。** 这正是本章要强调的设计：接口统一，不代表内部实现统一；恰恰相反，接口统一是为了把内部差异关在门后。

## 6. 不是所有注意力都塞进同一个接口

`AttentionImpl` 旁边还有更小的抽象。`V4AttentionImpl` 定义在 `lmdeploy/pytorch/backends/attention.py:101`，服务 DeepSeek-V4 的稀疏注意力；它的 `forward` 接收 `kv`、`attn_sink`、`caches`、`slot`、`index_out` 等字段，与通用 `AttentionImpl` 差异太大。硬塞进同一个 ABC，会让所有其他模型都背上一堆 `None` 参数。所以它单独开接口，只保证“输入 q、kv、metadata，输出 hidden states”这一层语义一致。

非分页 flash attention 也单独抽象：`FlashAttentionImpl` 在 `lmdeploy/pytorch/backends/flash_attention.py:10`，`FlashAttentionBuildSpec` 在 `flash_attention.py:26`。这说明 LMDeploy 的抽象不是“一个大接口包打天下”，而是按能力边界拆：分页 KV 一套、非分页 flash 一套、V4 稀疏一套。公共部分复用，差异部分显式建模。

## 7. 谁来 new 这个实现

`OpsBackend.build_op` 是最后的分派点。Dlinfer 后端命中 `PagedAttentionBuildSpec` 后构造 `DlinferAttentionImpl`，见 `lmdeploy/pytorch/backends/dlinfer/op_backend.py:79`；命中 `FlashAttentionBuildSpec` 时构造 `DlinferFlashAttentionImpl`。构造完成后，`forward` 热路径里不再有 `isinstance`，只剩 metadata 读取和 kernel 调用。

这也是为什么 metadata 类要和后端配对。`get_attention_metadata_cls()` 返回哪一类，`OpsBackend.update_step_context` 就要构建哪一类；如果返回错类，配错要等运行期才报。泛型在这里不是“类型好看”，而是实际承担了后端契约的解耦：`AttentionImpl[T]` 和 `T` 绑定，后端可以自由扩展字段，模型层只依赖基类的 `is_decoding`、`block_offsets` 等通用字段。

## 设计取舍

**为什么抽象层放在 Python，而不是 C++？** 模型代码本身就是 Python，注意力是模型的一部分。放到 C++ 边界意味着每层都要序列化 metadata、跨语言传张量指针，dispatch 成本反而更高。代价是 Python 侧的类型分派和属性查找；但 `build_op` 只在构造时跑一次，`forward` 里全是本地属性，热路径没有 `isinstance`。

**为什么 metadata 要泛型化？** 如果用一个大而全的 dataclass，FA3 的调度元数据、FlashMLA 的 tile 元数据、DCP 的 rank-local KV 长度会全部堆在一个类里，每个后端都得忽略自己用不到的字段。泛型让 `AttentionImpl[T]` 和 `T` 绑定，后端可以自由扩展，上层只依赖基类字段。代价是 `OpsBackend.update_step_context` 必须和实现匹配，配错要等运行期才炸。

**为什么 `forward` 里保留统一入口，而不是拆成两个类？** 拆成 `PrefillAttention` / `DecodeAttention` 的话，模型层就得自己判断阶段并选对象，把调度细节泄漏到模型代码里。合并的好处是调用点唯一；代价是每个实现都要维护两条路径，测试覆盖必须两边都打满，否则很容易在 decode 上引入只有在长上下文才暴露的 bug。

**flatten 这笔拷贝值吗？** 在 4K 上下文、batch=1 的 prefill 下，它可能只占 attention 时间的个位数百分比；但上下文拉到 128K，拷贝量线性增长，占比会明显上升。替代方案是让 flash attention 直接吃分页 KV，省掉摊平，但 kernel 兼容性和调优成本高得多。LMDeploy 目前的选择是“先摊平、再调最优 varlen kernel”，把复杂度留在 Python 侧。原文中 CUDA 路径的具体占比和行号待核，但取舍方向是清楚的。

**`inplace=True` 的代价。** Dlinfer 的 `forward` 默认 `inplace=True`，见 `lmdeploy/pytorch/backends/dlinfer/attention.py:78`，原地复用 query 缓冲可以省一次分配。但在 CUDA Graph 捕获或 piecewise graph 下，输入缓冲是复用的，原地写会污染下一次 replay。所以实现需要额外机制裁掉 padding token 或在 eager boundary 做保护。接口的默认值图省事，边界情况就得靠额外机制兜底。

## 面试视角

**Q1：PagedAttention 在 decode 时如何避免拷贝 KV cache？**

A：靠 `block_offsets` 页表和 kernel 内的 gather。`AttentionMetadata` 携带每条序列的 `kv_seqlens` 和逻辑块到物理块的映射，paged attention kernel 按页表直接读 HBM，不构造连续的 KV 张量。收益是显存按需分配、可共享前缀；代价是随机访存，需要 `block_size`（16/32/64）来摊销索引开销。边界是块太小带宽崩、块太大内部碎片多。**常见错误**：说“先把 KV cache 复制到连续内存再算”——那正是 prefill 的 flatten，decode 恰恰要避免。

**Q2：prefill 和 decode 的 attention 在计算特征上有什么本质区别？**

A：prefill 的 `q_len` 是整段 prompt，矩阵乘规模大，是 compute-bound，kernel 追求 TFLOPS，所以走 varlen flash attention 或高效 prefill kernel；decode 的 `q_len=1`（或投机解码的 k），每步要把整条序列的 KV 读一遍，是 memory-bound，kernel 追求带宽，所以走分页 gather。7B 模型 decode 一个 token 要读约 `2 × layers × kv_heads × head_dim × seq_len` 字节的 KV，远大于权重读取之外的任何开销。**常见错误**：以为两者只是 batch 形状不同，实际上优化目标完全相反。

**Q3：为什么 `AttentionImpl` 要把 metadata 做成泛型，而不是固定一个类？**

A：不同后端需要的调度元数据不同：FA3 要 scheduler metadata，FlashMLA 要 tile scheduler metadata，DCP 要 rank-local KV 长度，V4 还要 `indices_in_kvcache`、`topk_length` 等字段。泛型让 `AttentionImpl[T]` 和具体 metadata 绑定，后端自由扩展，模型层只依赖基类的 `is_decoding`、`block_offsets` 等通用字段。代价是 `get_attention_metadata_cls()` 必须和 `build_op` 选的实现配对，配错要等运行期才报。**常见错误**：说泛型只是为了“类型好看”，忽略它实际承担了后端契约的解耦。

**Q4：GQA 在 `AttentionImpl` 这一层是怎么体现的？**

A：三个构造参数：`num_heads`、`num_kv_heads`、`v_head_size`。`num_kv_heads < num_heads` 就是 GQA，kernel 内部做 head 映射；KV cache 按 `num_kv_heads` 分配，显存省 `num_heads / num_kv_heads` 倍。TP 切分时还有 `num_replicate_key_value_heads`，把 KV head 复制到每张卡，避免跨卡通信。边界是 `num_kv_heads` 不能被 TP size 整除时的复制策略。**常见错误**：把 GQA 说成“在模型层复制 KV”，实际复制发生在 kernel 或权重加载阶段，cache 本身不复制。

**Q5：滑动窗口、ALiBi、logit softcapping 这些可选特性，如何不污染主路径？**

A：全部作为构造参数传给 kernel，kernel 内部用模板或分支处理。`sliding_window` 支持 `int` 或 `(left, right)` 元组，做双层窗口；`logit_softcapping` 在 softmax 前加 `tanh` 缩放；ALiBi slopes 用 `lru_cache` 按 head 区间生成，基类里能看到 `make_alibi_slopes` 的缓存装饰器，见 `lmdeploy/pytorch/backends/attention.py:170` 附近。代价是 kernel 变体组合爆炸，需要预编译和自动调优。**常见错误**：以为这些特性在 Python 层做 mask——那样每步都要构造 `[seq, seq]` 的掩码，长上下文下显存和时间都不可接受。

## 回头看这间厨房

到这里，本章把 `AttentionImpl` 拆成了四层：抽象契约负责稳定签名，metadata 负责描述本步火候，BuildSpec 负责把模型配置变成构造参数，后端实现负责把 prefill 和 decode 的差异关进 kernel。模型层看到的仍然只是一次 `self.attn_fwd(...)`；它背后至少有页表、阶段元数据和被选中的 kernel 在同时工作。

一个好接口不是把所有实现做成一样，而是让调用者不必知道它们哪里不一样。`AttentionImpl` 的价值正在于此：把复杂性关在门后，把一致性留给门前的调用者。