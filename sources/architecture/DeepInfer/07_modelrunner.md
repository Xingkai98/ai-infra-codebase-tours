# Chapter 7: ModelRunner

凌晨三点，你的脚本跑到了第 100 个 step。`Worker.execute_model_step` 里那四个节拍——前向、后处理、采样、再后处理——已经在第 6 章拆开看过了。但如果你把断点打在 `self.model_runner.execute_main_model(...)` 这一行上，会发现一个奇怪的事实：`Worker` 手里只有一串 C++ 的 `SequenceMetadata` 对象，而 GPU 只认识 `torch.Tensor`。

从「一屋子订单」到「一次 GPU kernel launch」，中间隔着一段没人愿意在 `Worker` 里写、但又必须有人写的脏活：把每个请求的 token id、位置、KV block 表、采样参数，一个一个填进张量；把 batch 不够长的部分用 placeholder 补齐；把模型前向包在「禁止 CUDA 同步」的笼子里；把采样器需要的索引算好递过去。

干这些活的人，就是本章的主角：`ModelRunner`。

> 说明：本章的 `path:line` 引用对应写作时的代码快照，行号可能随版本漂移；如果对不上，请按函数名搜索。

---

## 一、厨师与备菜助手

第 6 章说过，[Worker](06_worker.md) 是厨房里掌勺的厨师：它决定这一 step 的四个节拍怎么排，ZOS 打开时怎么把上一步的后处理和这一步的前向重叠起来。但厨师不会自己去冰箱翻食材，也不会自己磨刀——那是备菜助手的事。

`ModelRunner` 就是这位助手。它的职位描述只有一句话：**把 `SequenceMetadata` 列表变成模型能吃的一顿饭，然后把模型吐出来的东西变成采样器能吃的下一顿。**

它坐在 `WorkerBase` 的构造流程里，被 `Worker` 持有。你在 `deepinfer/worker/model_runner.py:58`（待核）能看到它的类声明，在 `deepinfer/worker/worker.py:108`（待核）能看到 `Worker.execute_model_step` 把「前向」这一步整个外包给它：

```python
main_model_output = self.model_runner.execute_main_model(
    seq_metadata_list, self.gpu_cache, metadata_zos=metadata_zos, total_q=total_q
)
```

注意这一行的输入输出：进去的是 `seq_metadata_list`（C++ 侧订单的视图），出来的是 `MainModelOutput`（里面有 `model_output` 和 `input_metadata`）。这中间发生的所有事情，`Worker` 都不关心。

备菜助手有个特点：**它不懂菜谱，但它知道每道菜要什么形状的盘子。** `ModelRunner` 不关心 DeepSeek 模型内部有几层 attention、MoE 怎么路由——那是 `Model` 的事；它只关心「这一 step 的输入应该长什么样」。

---

## 二、一次 decode step 的三个动作

把 `execute_model_step` 里属于 `ModelRunner` 的部分单独拎出来，一次 decode step 会经过三个动作，像一条流水线：

```mermaid
sequenceDiagram
    participant W as Worker
    participant MR as ModelRunner
    participant MM as Metadata
    participant M as Model
    participant S as Sampler
    W->>MR: execute main model
    MR->>MM: build input metadata
    MM-->>MR: device tensors
    MR->>M: launch forward
    M-->>MR: hidden states
    MR-->>W: main model output
    W->>MR: execute sample
    MR->>S: launch sampler
    S-->>MR: sampler output
    MR-->>W: sampler output
```

三个动作分别是：

1. **备菜**：`_prepare_input` 把 `SequenceMetadata` 列表翻译成 `InputMetadata`（一堆已经搬到 GPU 上的张量）。
2. **开火**：`execute_main_model` 调用模型前向；decode 时如果命中 CUDA graph，就是一次 `replay`。
3. **装盘**：`execute_sample` 准备 `SamplerInputs`，调用采样器，把 `SamplerOutput` 交回给 `Worker`。

`Worker` 只负责决定「什么时候做这三个动作、和上一步的后处理怎么重叠」，具体怎么做，全在 `ModelRunner` 里。

---

## 三、动作一：把订单翻译成食材

### 为什么不能直接喂 `SequenceMetadata`

[Sequence](03_sequence.md) 那张订单单是 C++ 结构体，里面存的是 `std::vector<int>` 的 token id、`std::vector<int>` 的 block table、Python 对象的采样参数。GPU kernel 不认识 `std::vector`，也不认识 Python 对象；它只认识一块连续的显存和几个 dtype、shape。

所以每次前向之前，必须有人把这些「逻辑上的订单」拍扁成「物理上的张量」：这一 step 所有请求的 token 拼成一条 `input_ids`，每个 token 的位置拼成一条 `positions`，每个 token 要写进 KV cache 的哪个 slot 拼成一条 `slot_mapping`……这些字段的完整清单，是第 8 章 [InputMetadata](08_inputmetadata.md) 的主题，本章不展开。

`ModelRunner` 在这一步的职责不是「知道每个字段是什么意思」，而是「把模型要的字段凑齐、搬到 GPU 上」。所以它把真正的字段构造委托给了模型自己：

```python
# deepinfer/worker/model_runner.py:138（待核）
input_metadata_dict = self.model.model_metadata.prepare_inputmetadata_dict(
    self.block_size, seq_metadata_list, out_dict,
    max_num_blocks=self.max_num_blocks, window_size=self.window_size, ...
)
```

这一行是整章最关键的委派：**模型通过自己的 `model_metadata` 告诉助手「我这种模型需要哪些输入字段」**。V4 模型有 `kv_ca_index`、`positions_c`；多模态模型有 `images_raw`、`cu_seqlens_vit`。`ModelRunner` 不需要为每种模型写一个 if-else，它只负责调用、然后 `input_metadata_class(...)` 把 dict 包成一个对象。

### 两条备菜路径：eager 与 CUDA graph

备菜有两种端法，取决于这一步走不走 CUDA graph。

**Eager 路径**：把构造好的 `InputMetadata` 里每个张量 `.cuda(non_blocking=True)` 搬到 GPU。简单直接，但每一步都要重新分配、重新拷贝。

**CUDA graph 路径**：decode 的 batch 形状虽然会变，但 kernel 的调用序列是固定的。`CudaGraphRunner` 事先把一批常见 batch size 的前向录成图，运行时按这一 step 的 `total_q` 选一张不小于它的图，把真实请求和 padding 请求拼在一起，直接 `replay`：

```python
# deepinfer/worker/model_runner.py:349（待核）
if run_cuda_graph:
    model_output = self.cuda_graph_runner.replay(cuda_graph_used)
```

这里的「padding 请求」就是 `_placeholder_seq_metadata` 造出来的假订单：`request_id` 是 `PLACEHOLDER_REQUEST_ID`，`block_table=[0]`，`seqlen_q=1`。它们不产生任何有意义的输出，只是把 batch 填到图要求的形状。真正的请求数量记在 `input_metadata.num_reqs` 里，采样器只看这个数，不看 padding。

### CP 多卡时的分工

如果开了 context parallel（CP > 1），备菜只在 driver rank 上做一次。其他 rank 不重复构造，而是通过 `broadcast_tensor_dict` 接收：

```python
# deepinfer/worker/model_runner.py:213（待核，按 _prepare_input_follower 搜索）
input_metadata_dict = broadcast_tensor_dict(src=0)
```

这是 `ModelRunner` 名字里「Runner」的另一层含义：它不只是单卡的执行器，还是 CP 组里输入元数据的唯一生产者。

---

## 四、动作二：开火

`execute_main_model` 的骨架非常短：

```python
# deepinfer/worker/model_runner.py:338（待核）
input_metadata, total_q, run_cuda_graph, cuda_graph_used, graph_size = self._prepare_input(...)
with forbid_cuda_sync():
    if run_cuda_graph:
        model_output = self.cuda_graph_runner.replay(cuda_graph_used)
    else:
        model_output = self.model(kv_caches=kv_caches, input_metadata=input_metadata)
```

三行代码，两个约束值得说。

**第一个约束：`forbid_cuda_sync()`。** 这个上下文管理器会在前向期间把任何隐式的 CUDA 同步变成错误。为什么？因为推理引擎的吞吐来自「CPU 一直往前跑，GPU 一直有活干」。如果在模型 forward 里不小心写了一个 `.item()` 或者 `.cpu()`，CPU 就会停下来等 GPU，整条流水线出现气泡。`ModelRunner` 用这个笼子把「模型代码不许同步」变成一条硬约束，而不是靠 code review。

**第二个约束：前向不能碰后处理。** 注意 `execute_main_model` 只负责 launch，不负责等结果。真正的 `sample_end_evt.synchronize()` 在 `Worker._post_process_step` 里（见 [Worker](06_worker.md)）。`ModelRunner` 的边界很清楚：**它发射 kernel，但不等待 kernel。**

---

## 五、动作三：装盘

模型吐出来的是 `CausalLMForwardOutput`，里面是一大块 `hidden_states`——这一 step 所有 token 的隐藏状态。但采样器不需要所有 token：prefill 时每个 prompt 只需要最后一个 token 的 logits；decode 时如果开了 MTP，还要把每个 draft token 的位置算进去。

这个「从所有 token 里挑出该采样的那些」的索引，就是 `SamplerInputs`。`prepare_sampler_inputs` 把它算好：

```python
# deepinfer/worker/model_runner.py:252（待核）
sampler_inputs = prepare_sampler_inputs(
    seq_metadata_list, self.nextn, yoco_prefill_truncation_mode, ...
)
```

这里有个容易忽略的细节：YoCo 截断开启时，prefill 的实际输出 token 数比原始 prompt 短，采样位置要按截断后的布局算；而 decode 永远是 full 布局。所以同一个函数要传一个 `yoco_prefill_truncation_mode`，prefill 用真实模式，decode 传 `"off"`。

`execute_sample` 最后调用 `self.model.sample(...)`。如果开了 MTP（`self.nextn > 0`），还要把 `kv_caches` 一起传进去，因为 MTP 的 draft forward 需要读写 KV cache。

采样完之后，`Worker` 会调 `ModelRunner.post_process`。它做两件事：执行 `sampler_output.post_funcs` 里挂着的延迟闭包（比如 prompt logprobs 的 `tolist()`、EPLB 的统计），以及 flush CUDA timer。这些工作放在这里而不是采样 kernel 里，是因为它们是 CPU 侧的后处理，可以和下一步的前向重叠。

---

## 六、两个旁路：profile 与 capture

除了正常推理，`ModelRunner` 还负责两个「看起来不像推理」的动作。

### profile_run：先空跑一遍，才知道能装多少 KV

引擎启动时，[LLMEngine](02_llmengine.md) 需要知道「这块 GPU 还剩多少显存能给 KV cache」。它不能靠猜，因为模型权重、激活、临时 buffer 的确切占用只有跑起来才知道。于是 `ModelRunner.profile_run` 用**最坏情况**的 dummy 输入跑一次完整前向：

```python
# deepinfer/worker/model_runner.py:445（待核，按 profile_run 搜索）
profile_seq_lens_q, profile_seq_lens_k = self._build_prompt_profile_seq_lens(...)
```

它构造 `max_num_seqs` 条假请求，每条的长度按 `max_num_batched_tokens` 分配，第一条的 `seqlen_k` 拉到 `runtime_max_model_len`——这是为了让 attention 的 KV 读取量达到峰值。跑完之后，`profile_num_available_blocks` 就能算出剩余显存能切出多少个 block，交给 [BlockManager](05_blockmanager.md)。

这个动作的代价是启动时多跑一次前向（几秒），换来的是精确的 KV 预算。如果跳过它，要么 KV 分配过多导致 OOM，要么分配过少浪费显存。

### capture_model：把 decode 前向录成录像带

CUDA graph 的录制也在这里。`capture_model` 遍历所有会被用到的 batch size，用 placeholder 请求跑一遍前向，把 kernel 序列录下来。录制期间不能用任何动态 shape 的操作，所以 `_placeholder_seq_metadata` 的 `seqlen_q=1`、`block_table=[0]` 必须严格固定。

---

## 设计取舍

**为什么把 `ModelRunner` 和 `Worker` 分开？**

`Worker` 管的是「时间」：这一步先 forward 还是先 post-process 上一步、ZOS 怎么重叠、采样完什么时候 sync。`ModelRunner` 管的是「空间」：输入张量长什么样、模型怎么调、采样索引怎么算。分开之后，换模型架构只需要换 `model_metadata` 和 `InputMetadata` 子类，`Worker` 的编排逻辑一行不动。

代价是调用链变长：`Worker → ModelRunner → model.model_metadata → InputMetadata`。初学者读代码时容易在 `prepare_inputmetadata_dict` 这一层迷路，因为它藏在模型对象里，而不是 `ModelRunner` 里。

**为什么字段构造放在模型侧，而不是 `ModelRunner` 里？**

因为不同模型的输入字段差异太大。V4 需要 `kv_ca_index` 这种压缩注意力索引，VL 模型需要 `images_raw` 这种多模态字段。如果 `ModelRunner` 里写一个巨大的 if-else，每加一个模型就要改一次核心执行器。把构造下放给 `model_metadata`，`ModelRunner` 就变成了一个「通用搬运工」——它只认 `InputMetadata` 这个接口，不认具体字段。

代价是 `ModelRunner` 对输入字段完全「无知」：它不知道 `total_q` 和 `num_reqs` 的区别，也不知道 `slot_mapping` 为什么有 `-1`。这些知识分散在各模型的 `model_metadata` 里，调试时要跟着模型走。

**CUDA graph 的取舍**

省下的是每步几十个 kernel 的 launch 开销（decode 时可能占 step 时间的 20%–40%），付出的是：padding 浪费的算力（batch 从 7 选到 8，多算一个假请求）、capture 时占用的显存、以及「输入必须固定形状」带来的约束。所以 prefill 不走 CUDA graph——prefill 的 `total_q` 从 1 到几万都有可能，录不过来；只有 decode 的 `total_q ≤ max_num_seqs × (1 + nextn)` 是有限集合。

**profile_run 的取舍**

多跑一次前向换精确预算。如果模型支持 `load_format="dummy"`，profile 用的甚至是随机权重，只关心显存形状不关心数值。代价是启动时间，收益是「不会因为 KV 分配拍脑袋而 OOM」。

---

## 面试视角

**Q1：`ModelRunner` 和 `Worker` 的边界在哪里？为什么不合并成一个类？**

答案骨架：`Worker` 负责 step 级编排——四个节拍的顺序、ZOS 下前向与后处理的重叠、采样完成事件的同步；`ModelRunner` 负责单次前向的内部细节——输入张量构造、CUDA graph 选择、采样输入准备。分开的收益是「换模型不改编排，改编排不改模型」。代价是调用链变长、调试时要跨两层。边界判断标准：**如果一段逻辑和「模型输入长什么样」有关，它属于 `ModelRunner`；如果和「什么时候做」有关，它属于 `Worker`。**

常见错误答案：说 `ModelRunner` 是「模型的一层封装」。这会忽略它其实不持有模型权重（权重在 `self.model` 里），它持有的是一堆执行策略（cuda graph runner、block size、max_num_blocks）。

**Q2：CUDA graph 在 LLM 推理里怎么用？为什么 decode 能录、prefill 不能？**

答案骨架：CUDA graph 把一串 kernel launch 录成一张图，replay 时只发一次 API 调用，省掉每步几十次 launch 的 CPU 开销。decode 的 batch 形状是有限集合（`total_q` 从 1 到 `max_num_seqs × (1+nextn)`），可以枚举录制；prefill 的 `total_q` 取决于 prompt 长度，从 1 到几万，不可能全覆盖。所以 `ModelRunner` 只在 `not is_prompt and self.use_cuda_graph` 时走 replay，prefill 走 eager。

常见错误答案：说「CUDA graph 能加速计算」。它加速的是 launch，不是 kernel 本身；计算量不变，padding 还会多算一点。

**Q3：`profile_run` 为什么必须在分配 KV cache 之前跑？它测的是什么？**

答案骨架：KV cache 的大小取决于「模型权重 + 激活 + 临时 buffer 之外还剩多少显存」，这个值只有跑一次最坏情况的前向才能测准。`profile_run` 构造 `max_num_seqs` 条请求、把第一条的 `seqlen_k` 拉到 `runtime_max_model_len`，让 attention 的 KV 读取和 MoE 的 dispatch 都达到峰值，然后读峰值显存。跑完之后 `profile_num_available_blocks` 用剩余显存除以 `bytes_per_block` 得到 block 数。

常见错误答案：说它「测模型精度」或「预热」。它不关心数值，只关心显存曲线。

**Q4：`InputMetadata` 为什么要按模型分不同子类？如果所有模型共用一套字段会怎样？**

答案骨架：不同模型的 attention 机制不同——V4 有压缩 KV 和 sparse index，需要 `kv_ca_index`、`positions_c`；VL 模型需要图像 patch 的 `cu_seqlens_vit`。共用一套字段意味着每个 kernel 都要处理大量「这个字段为 None」的分支，或者把无关字段也搬上 GPU 浪费带宽。分子类之后，`ModelRunner` 只依赖 `InputMetadata` 基类的接口（`is_prompt`、`num_reqs`、`recursive_fn`），字段差异被关在子类里。

常见错误答案：说「为了类型安全」。Python 没有编译期类型检查，真正的收益是 kernel 不用处理无关字段。

**Q5：ZOS 下 `seqlens_q` 为什么要修正？`ModelRunner` 在其中扮演什么角色？**

答案骨架：ZOS（zero overhead scheduling）让 CPU 在 GPU 还没采样完时就开始准备下一步的元数据，所以 CPU 侧的 `seqlens_q` 是基于「上一步的猜测」算的，可能和实际接受的 draft token 数不符。`Worker._correct_seqlens_qk` 在 GPU 上用上一步的 `num_accepted_tokens` 修正，然后把修正结果通过 `MetadataZOS` 传给 `ModelRunner._prepare_input_tensors`。`ModelRunner` 不负责修正逻辑，它只是把修正后的元数据喂进 input metadata 构造。

常见错误答案：说「ZOS 消除了所有同步」。它消除的是「等采样结果」这个同步点，但采样结果最终还是要用来修正下一步的输入，只是修正发生在 GPU 上、不阻塞 CPU。

---

## 下一章

到这里，`ModelRunner` 的三个动作都看过了：备菜、开火、装盘。但有一件事我们一直绕着走——那份「食材清单」`InputMetadata` 里到底有什么？`input_ids` 和 `positions` 为什么要分成两条？`slot_mapping` 里的 `-1` 是什么意思？`kv_ca_index` 为什么按压缩率分桶？

这些字段不是随便起的名字，每一个都对应一个 kernel 的访存模式。下一章，我们把 `InputMetadata` 这张清单摊开，逐项看它为什么长这样。