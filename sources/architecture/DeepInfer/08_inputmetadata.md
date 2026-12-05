# Chapter 8: InputMetadata

凌晨三点，`ModelRunner` 站在 GPU 门口，手里攥着 8 张 C++ 的 `SequenceMetadata`。每张卡片写着一个请求：seq_id 是多少、block_table 排到哪、下一个 token 从哪开始、prompt 已经缓存了多少 token。可厨房里那口叫 GPU 的锅不认识 C++ 对象，它只认识一排按字节对齐、按固定 stride 排布的 `torch.Tensor`。它不问"这个请求是谁"，只问"这一锅要下多少行、每一行从哪里开始看、能看到哪些历史 KV"。

把这一叠订单翻译成一张**本步骤的食谱卡片**，就是 `InputMetadata` 的全部工作。食谱卡片不会写着"整本菜谱"，它只写这一步要用的食材克数、下锅顺序、火候秒数。做完这一步它就作废，下一步再写一张新的。

第 7 章我们已经看过 [ModelRunner](07_modelrunner.md) 如何把前向包在"禁止 CUDA 同步"的笼子里；这一章我们拆开它递进去的那张卡片。

---

## 一、卡片上到底有什么

`InputMetadata` 定义在 `deepinfer/model_executor/input_metadata/input_metadata.py:27`，是一个 dataclass。它有三个共享字段，可以理解为食谱卡片的三个横栏：

```python
is_prompt: bool
input_ids: torch.Tensor
positions: torch.Tensor
```

- **`is_prompt`**：这一步是 prefill 还是 decode？模型层里到处是 `if input_metadata.is_prompt`，它决定了后面所有索引字段是 varlen 布局还是 paged 布局。
- **`input_ids`**：本步要喂进 embedding 的 token id。prefill 时是整段 prompt 拼成的一条长序列，decode 时是每条 seq 的最新一个 token。
- **`positions`**：每个 token 在**未压缩**序列中的位置。RoPE 要用它，压缩 KV 的索引也要用它。

除此之外基本都是**索引**：不是数据本身，而是告诉 kernel "去哪读"。

prefill 专用字段里，`cu_seqlens_q` / `cu_seqlens_k` 是 varlen 的分段前缀和——第 i 条请求的 query 从 `cu_seqlens_q[i]` 开始，能看到的历史到 `cu_seqlens_k[i]` 为止。`kv_swa_full_index` 是滑窗注意力每一行可见的 key 位置，`load_segments_swa` 是从 kv cache 历史窗口搬进连续 buffer 的块级描述。

decode 专用字段里，`block_tables` 是 varlen 的反面：每条 seq 一个 block id 列表，kernel 靠它做 paged 读取；`context_lens` 是当前位置；`kv_swa_index` 是每行可见的滑窗槽位；`kv_ca_index` 是压缩 KV 的可见位置。

和第 3 章 [Sequence](03_sequence.md) 的长久状态不同，这些字段**一步一换**。`Sequence` 关心的是"这条请求走到哪了"，`InputMetadata` 关心的是"这一小步 GPU 要读哪里"。

---

## 二、谁把卡片写出来

答案分两段：**C++ 拼张量，Python 包一层皮**。入口在 `ModelRunner._prepare_input_tensors`（`deepinfer/worker/model_runner.py`，行号待核）：

```python
input_metadata_dict = self.model.model_metadata.prepare_inputmetadata_dict(
    self.block_size, seq_metadata_list, out_dict,
    max_num_blocks=self.max_num_blocks,
    window_size=self.window_size,
    swa_block_size=self.swa_block_size,
    metadata_zos=metadata_zos,
)
```

为什么不在 Python 里拼？因为这一步每步都要跑，而且要遍历所有 `SequenceMetadata`：按压缩率分桶、算 slot mapping、拼 `load_segments`、为每条 seq 写 `positions_c`。Python 里每步几千次小循环，加锁加解释器开销，直接把 CPU 变成瓶颈。C++ 侧用一个公共参数包 `PrepareArgs`（`csrc/engine/input_metadata/prepare_tensor_input.hpp`，行号待核）把这些零散参数收拢起来，再分发给 `prepare_prompt_base` / `prepare_decode_base` / `prepare_prompt_v4` / `prepare_decode_v4`。

C++ 返回的是一本 `dict`，Python 侧最后做一次纯字段赋值：

```python
return self.model.model_metadata.input_metadata_class(
    is_prompt=is_prompt,
    num_reqs=len(seq_metadata_list),
    **input_metadata_dict,
)
```

`input_metadata_class` 是模型的元数据类属性——V4 模型返回 `InputMetadataV4`，VL 模型返回 `InputMetadataV4VL`。同一段构建代码，套不同 dataclass，这是"工厂返回 dict、类自己决定字段"的经典做法。

这里有一层容易被忽略的边界：`is_prompt` 和 `num_reqs` 是 Python 侧补的，不在 dict 里。前者决定了解析路径，后者在上下文并行（CP）时是 follower rank 唯一能知道"本批有多少条真实请求"的渠道——`num_reqs` 注释里写得直白：**excluding cudagraph padding, needed by non-driver CP ranks**（`input_metadata.py:52`）。

---

## 三、为什么还要 `compute_attn_info`

如果只看 C++ 返回的 dict，你会发现很多字段是"矮"的：`kv_ca_index_offset_len` 只存 `[start, count]` 两列，`kv_swa_full_index_pivots` 只存 4 个 pivot 位置。这是有意为之：**紧凑字段省 CPU、省显存，展开等到 forward 再说**。

真正喂给 kernel 的稠密索引在 `compute_attn_info` 里展开（`input_metadata.py:76`）。prefill 时它把 pivot 展开成 `kv_swa_full_index`，decode 时它需要 `block_size` 才能把"第几个压缩 token"换算成"物理块号 + 块内偏移"：

```python
if self.kv_ca_index is None and block_size is not None:
    width = (max_model_len // n + 127) // 128 * 128
    self.kv_ca_index[ratio] = get_kv_ca_index_decode(
        offset_len, width, block_size // n, self.block_tables)
```

仔细看 `width` 这一行：`+127 // 128 * 128` 是把可见范围向上对齐到 128。这个数字不是随意写的，稀疏注意力 kernel 要求每行索引向量对齐到 128，否则 kernel 侧要处理不规则行宽，性能直接塌掉。这是 InputMetadata 里很典型的"看起来该是数据，其实是硬件约束"的痕迹。

`compute_attn_info` 被调用的时机有两个：**模型 forward 的第一行**，和**CUDA graph replay 清空字段之后**。后一种情况引出了下一节。

---

## 四、CUDA graph 会把卡片擦干净

decode 走 CUDA graph。捕获时 `InputMetadata` 是一块固定在显存里的 buffer，replay 时只把新数据 `copy_` 进去，不重建对象。问题是：**有些字段是上一步 forward 里算出来的**，比如 `kv_ca_index`、`kv_swa_index`、`mlp_relu_schedule_metadata`、`flash_mla_sched_meta_dict`。如果 replay 前不清空，kernel 会读到上个 batch 的旧索引——形状对，内容错，答案会以最难 debug 的方式坏掉。

所以基类提供了一张"擦除清单"：

```python
@staticmethod
def get_clean_list() -> list[str]:
    """Fields to clear (set to None) when reusing a cudagraph."""
    return []
```

子类 `InputMetadataV4` 在这个基础上加了自己的字段（`input_metadata.py:71` 附近）。replay 前按清单置 `None`，forward 开始时 `compute_attn_info` 重新填。**捕获时和 replay 时的字段清单必须一致**，否则 graph 里记录的 kernel 参数和实际 buffer 内容对不上。

另一个后果是 ZOS（Zero Overhead Scheduling）路径。开启 ZOS 后，`_prepare_input` 传入 `out_dict`，C++ 直接把张量写进 GPU 的复用 buffer，`_prepare_input_tensors` 返回 `None`，`InputMetadata` 不再是每步 new 出来的对象，而是 `cuda_graph_used.input_metadata_device` 那个常驻对象。第 6 章 [Worker](06_worker.md) 提到的"CPU 不阻塞 GPU"，代价就是卡片必须**形状固定、按最大 batch 分配**，多出来的槽位用 placeholder 填。

---

## 五、一次前向的卡片流转

```mermaid
sequenceDiagram
    participant MR as ModelRunner
    participant CPP as PrepareCpp
    participant IM as InputMetadata
    participant MD as Model
    participant SP as Sampler

    MR->>CPP: hand over this step sequence metadata
    CPP->>IM: fill token ids positions and mask indices
    IM->>MD: forward with paged kv cache
    MD->>SP: hidden states of selected rows
    SP->>MR: sampled token ids
```

从图里能看出一条边界：`Sampler` **不读** `InputMetadata` 的索引字段，它读的是另一份 `SamplerInputs`——`selected_token_indices`、`selected_prompt_indices`、MTP 的首 token 位置都在那里。两份东西分开，是因为采样只关心"hidden state 的哪几行要算 logits"，而前向关心"每一行看哪些 KV"。硬塞在一起会让两个本来独立的子系统互相绑死。

`InputMetadata` 仍然保留了 `num_reqs`，是因为 CP > 1 时 follower rank 没有 `SamplerInputs`，但模型前向需要知道本批有多少条真实请求（不算 padding）。

---

## 六、子类与 mixin：一份卡片，多种模型

这个代码库支持的模型谱系很杂：V4 dense、VL 多模态、YoCo 截断、DFlash 投机。如果为每种模型复制一份 `InputMetadata`，字段会指数爆炸。实际做法是**基类 + 子类 + mixin**：

- `InputMetadata`（`input_metadata.py:27`）：跨模型共享的前向字段。
- `InputMetadataV4`：加 MLA / 压缩 KV 相关的 `positions_c`、`slot_mapping_store_swa`、`kv_ca_index`、`block_tables`。
- `InputMetadataVL`：加多模态的 `images_raw`、`cu_seqlens_vit`、`mm_token_type`。
- `InputMetadataV4VL`：同时继承 VL 和 V4，MRO 自动合并字段，`get_clean_list` 也不用重写——沿继承链自然落到 V4 的版本。
- `YocoMetadataMixin` / `DFlashMetadataMixin`：按功能切的横切字段，谁用谁继承，不污染主 dataclass。

这套结构的代价是字段数量膨胀。V4 版本的 `InputMetadata` 加上 mixin，实际字段接近 40 个，`kv_ca_index` 之类还是 `dict[str, Tensor]` 按压缩率分桶。新模型开发者第一次读会晕：**哪些字段是必填、哪些是某个 mixin 才用、哪些只在 prefill 有效**，代码里没有强制约束，全靠注释和命名约定。

---

## 设计取舍

**1. 为什么 InputMetadata 是每步重建，而不是挂在 Sequence 上？**
`Sequence` 是跨步持久状态，会被排队、抢占、重算；`InputMetadata` 是这一刻 batch 形状的视图。混在一起，一次批量重排就要把请求状态也跟着改，抢占逻辑会变得极难写。分开的代价是每步都要重新拼一遍张量——这正是 C++ 构建路径存在的理由。

**2. 为什么用 `torch.Tensor` 而不是 numpy？**
要上 GPU、要能进 CUDA graph、要支持 `pin_memory` 和异步 H2D。numpy 在这三件事上都不行。代价是字段类型更重，replay 时要显式 `copy_` 而不是直接换引用。

**3. 为什么"紧凑字段 + 惰性展开"？**
展开后的索引比紧凑字段大一个数量级：prefill 的 `kv_swa_full_index` 是 `[total_q, window_size]`，decode 的 `kv_ca_index` 是 `[total_q, pad128(max_model_len/ratio)]`。如果 C++ 一次算完，每步的 CPU 时间和显存都翻倍。惰性展开把成本挪到 forward 开始，而且只在对应 attention 层真正要读时才展开。代价是字段生命周期变成"两段式"：构造时是紧凑的，forward 前才变成稠密的，谁忘了调 `compute_attn_info` 就会拿到 `None` 字段。

**4. C++ 拼装的代价**
调试体验比纯 Python 差一截：字段名和 Python dataclass 靠字符串对齐，改一个名字要同步改 pybind 导出、CUDA graph 捕获、模型 forward 三处。行号容易漂移，出问题只能靠 `SPRINT_VARS` 式的变量打印去对。

**5. 负载下的脆弱点**
- **block_tables 的宽度**：`[total_q, max_num_blocks]`，`max_num_blocks` 按 `runtime_max_model_len` 算。请求一旦接近上限，这张表几乎铺满，显存占用不小。
- **每条 seq 的 load_segments 上限**：代码里假设"最多三条"（`total_k_swa = num_seqs * window_size` 的注释提到），超过要回退到更慢的 gather 路径。
- **CUDA graph 的 padding**：ZOS 下 InputMetadata 必须按最大 batch 分配，空闲槽位填 placeholder（`ModelRunner._placeholder_seq_metadata`）。padding 太多会稀释有效算力，padding 太少会反复重建 graph。

---

## 面试视角

**Q1：InputMetadata 和 SequenceMetadata 有什么区别？**
`SequenceMetadata` 是这一步被调度到的请求的 C++ 视图，带请求级状态（seq_id、block_table、sampling 参数、MTP 槽位）。`InputMetadata` 是从这些请求拼出来的"这一步 GPU 要的一组张量"，只有本步有效。类比：前者是订单，后者是后厨看的单子。常见错误是以为 `InputMetadata` 存的是 prompt 原文——它主要存索引，`input_ids` 只是其中一小块。

**Q2：为什么 prefill 用 `cu_seqlens`，decode 用 `block_tables`？**
prefill 把多条 prompt 拼成一条 varlen 长序列，每条请求的 query/key 边界靠 `cu_seqlens_q` / `cu_seqlens_k` 切分；decode 每 seq 只出一个 token，KV 在显存里离散成固定大小的 block，靠 `block_tables[seq][block_idx]` 做 paged 寻址。两套索引方式对应两种物理布局。常见错误是以为 prefill 也用 block_tables——prefill 确实会读 KV 历史（prefix cache），但读之前先按 `load_segments_swa` 搬进连续 buffer。

**Q3：为什么要 `compute_attn_info` 两次？**
一次在模型 forward 开头，一次在 CUDA graph replay 清空字段之后。因为 graph 复用同一块显存，不会自动清字段；`get_clean_list` 把上一步生成的调度元数据置 `None`，forward 开始重算。prefill 不走 graph，所以只调一次。漏掉这一步的典型现象是：单步正确，走 graph 后采样结果变成上一条请求的 token。

**Q4：ZOS 下 InputMetadata 有什么不同？**
`out_dict` 不为 `None`，C++ 直接写 GPU 复用 buffer，`_prepare_input_tensors` 返回 `None`，对象来自 `cuda_graph_used.input_metadata_device`，不是每步 new。好处是 CPU 不阻塞 GPU；代价是形状固定、按最大 batch 分配、多出来的槽位用 placeholder 填。

**Q5：多模态字段为什么不塞进 Sequence？**
图像原始字节（`images_raw`）和 `cu_seqlens_vit` 只在 prefill 用一次，之后模型只关心压缩后的 token 和 KV。放进 `Sequence` 会让 decode 阶段一直背着这份大 buffer；放进 `InputMetadata` 可以按 batch 切片、prefill 结束后随 dataclass 一起释放。这也是为什么 `InputMetadataVL` 不继承 `InputMetadataV4`，而是二者再组合出 `InputMetadataV4VL`——多模态字段和 V4 字段的生命周期不同，组合关系比继承关系更贴切。

---

八章下来，你跟着一条 prompt 走完了整条流水线：从 [LLM](01_llm.md) 的字符串入口，到 [LLMEngine](02_llmengine.md) 的 `step()`，到 [Sequence](03_sequence.md) 这张订单，到 [Scheduler](04_scheduler.md) 的排队、[BlockManager](05_blockmanager.md) 的货架、[Worker](06_worker.md) 的四个节拍、[ModelRunner](07_modelrunner.md) 的备菜，最后停在这张每步作废的卡片上。下一次你在 `generate` 里按下回车，希望你能看见这八层如何在一秒内叠起来——卡片的寿命只有一个 step，但整个系统的吞吐，就是由这一个个 step 叠出来的。