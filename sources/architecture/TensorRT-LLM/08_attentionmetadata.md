# Chapter 8: AttentionMetadata

先看一个真实的 decode 步骤。

调度器这一轮挑出了 64 条请求：其中 58 条是「上次生成完了，再来一个 token」的纯解码，3 条是 beam search，1 条开了 guided decoding，2 条是刚排到的长 prompt 要做 prefill。它们的 prompt 长度从 12 到 8000 不等，KV cache 分散在几百个 page 里，采样参数也各不相同。

`input_ids` 是一张 `[batch, seq]` 的 packed 张量，`position_ids` 也已经准备好。模型前向里最关键的一层是 attention——它需要知道：这 64 条请求里，哪几条属于 context 阶段？每条已经处理到第几个 token？每条在 KV cache 里对应哪些 page？beam 宽度是多少？有没有请求要看稀疏窗口？

这些信息既不在 `input_ids` 里，也不在 `position_ids` 里。它们全部装在另一个对象里：`AttentionMetadata`。

如果 [ScheduledModelRunner](07_scheduledmodelrunner.md) 是装配线上的工人，那么它手里拿的工单有两张：一张写着「这批输入怎么打包」，另一张写着「这批输入在 attention 这一关要怎么看」。后一张，就是这一章的主角。

## 它到底解决什么问题

一句话：`AttentionMetadata` 是**一次 attention 计算所需的批布局信息**，它不承载权重、不承载 hidden states、不承载 logits，它承载的是「**谁来对齐谁、看多长的历史、KV 从哪个 page 里读**」。

你可以把它想成合唱团的座位表。演出前，每个歌手的乐器、声部、起唱拍子都定了；但真正让合唱能对齐的，是导演手里那张座位表——它告诉所有人：第一排第二列唱女高音，从第 3 拍开始起唱；后排第 8 位要和左侧第 12 位一起进入副歌。`AttentionMetadata` 就是这张座位表：它不发声，但所有声部靠它对齐。

这个比喻很重要，因为它解释了一个初学者最容易困惑的现象：**同一个 `AttentionMetadata` 对象在 decode 的每一步都会被改写**。每生成一个 token，`seq_lens_kv` 会加一（`seq_lens` 在 decode 阶段通常保持为 1），KV 写入当前 page（块满时才分配新 page），`position_ids` 会往后挪。所以它不是一份「一次算完就丢」的配置，而是一份「随 batch 生命周期持续刷新的现场状态」。

## 它在代码里长什么样

定义在 `tensorrt_llm/_torch/attention/backends/interface.py:113`：

```python
@dataclass(kw_only=True)
class AttentionMetadata:
    max_num_requests: int
    max_num_tokens: int
    max_num_sequences: Optional[int] = None
    ...
```

前两个字段不是「本次 batch 的实际情况」，而是**容量上限**。真正的「本次 batch 有 64 条请求、总 token 数 640」不写在 `max_num_requests` 里，而是由 `seq_lens`、`num_contexts` 这些运行时字段动态表达。这是 TensorRT-LLM 里一个反复出现的模式：**静态容量与动态状态分字段**。静态容量供 warmup 与 CUDA graph 的 buffer 规划用；动态状态供这次前向用。

那 64 条请求的现场状态，分别在哪些字段里？

- `seq_lens`：`[num_requests]` 的 CPU tensor，每条请求的 query 侧长度。context 阶段是新 prompt 长度，generation 阶段是 1（或 spec decode 时是 draft 数）。
- `num_contexts`：本次 batch 里 context 阶段请求的数量。
- `position_ids`：`[num_tokens]` 的 token 位置。
- `kv_cache_params`：一个 `KVCacheParams`，里面装着 block table、max_kv_len 等 KV cache 侧信息。
- `runtime_features`：`AttentionRuntimeFeatures`（`interface.py:56`），描述本次 batch 用到了哪些可选能力——chunked prefill、cache reuse、speculative draft token 等。

初学者最容易把「max_num_requests」和「batch size」搞混。前者是常量，后者随时在变，真正的 batch size 藏在 `seq_lens.shape[0]` 里。

## 为什么同一个字段要存两份

`AttentionMetadata` 里有一个反直觉的设计：`seq_lens` 和 `seq_lens_cuda` 各存一份。

```
seq_lens       : CPU memory
seq_lens_cuda  : GPU memory
```

为什么？因为 attention 内核本身是 GPU 代码，它读 `seq_lens` 时需要一份 GPU 上的副本；但 logits processor、guided decoding、beam search 这些 CPU 侧的逻辑又需要频繁读长度、按条件做分支，如果每次都 `.item()` 就会引入 device-device sync，把 GPU 流水打断。

`interface.py:285` 附近的 `seq_lens` setter 展示了这份双份设计的关键约束：

```python
if self.is_cuda_graph and self._seq_lens_cuda is not None:
    self._seq_lens_cuda.copy_(self._seq_lens, non_blocking=True)
else:
    self._seq_lens_cuda = self._seq_lens.cuda(non_blocking=True)
```

注意 `is_cuda_graph` 分支：**用 `copy_` 而不是重新 `cuda()`**。理由很硬：CUDA graph 捕获时，`seq_lens_cuda` 指向的设备地址已经被写进图里，如果这里换一个新 tensor，等于换掉了一个 captured 的 input buffer，重放结果就全错了。所以 CUDA graph 模式下必须原地拷贝，只有非 graph 模式才允许新建 tensor。

这就是「为什么代码里一定要区分 CUDA graph 和非 CUDA graph 分支」的一个具体例子。第 6 章 [ModelEngine](06_modelengine.md) 讲了 CUDA graph 是整台发动机的加速档；这一章你会看到，加速档的代价会一路传导到最底层的数据结构里。

## 一个 decode 步骤里它是怎么被改写的

看下面的时序图，我们把 64 条请求的一次 decode 走一遍：

```mermaid
sequenceDiagram
    participant SR as ScheduledRunner
    participant DR as DecoderRunner
    participant AM as AttentionMetadata
    participant KV as KVCacheManager
    participant K as AttnKernel

    SR->>DR: forward with ScheduledRequests
    DR->>AM: rebuild metadata from batch
    AM->>KV: query pages for each request
    KV-->>AM: block tables and kv lengths
    AM-->>DR: seq_lens, num_contexts, block_tables
    DR->>K: launch attention with metadata
    K-->>DR: attention output
```

这条链上有三个关键动作值得注意：

第一，**AttentionMetadata 不是每轮重建一个新对象**。它通常在 warmup 阶段就按 `max_num_requests` 分配好所有 buffer，之后每轮只是 `copy_` 字段进去。这就是为什么 `seq_lens_cuda` 的 setter 里会检查「已经存在就不重建」。

第二，**query pages 这一步是同步的**。KV cache 里的 block table 是 attention 内核真正读地址的来源，`AttentionMetadata` 只能在 KV manager 把这一轮要读的 page 决定之后才能定稿。第 9 章 [KVCacheManager](09_kvcachemanager.md) 会展开这一层。

第三，**内核侧只读不写**。attention 内核拿到 `AttentionMetadata` 之后，不会回头改它任何字段。下一轮改写在进入 `forward` 之前完成。这种「一次写入、一次读取、绝不并发改写」的契约，是它能被 CUDA graph 重放的基础。

## 分发机制：为什么有多个子类

`AttentionMetadata` 在 `_torch/attention/attention.py:49` 被多个后端子类引用：

```python
from .backends import (AttentionForwardArgs, AttentionMetadata,
                       FlashInferAttentionMetadata, TrtllmAttentionMetadata)
```

不同 attention 后端需要不同字段。FlashInfer 后端需要它的 paged-KV 索引格式；TRTLLM 后端需要 C++ 侧的 `AttentionOp` 输入包；sparse attention 还需要额外的 sparse metadata。所以 `AttentionMetadata` 是一个**基类 + 多个后端特化子类**的谱系：`FlashInferAttentionMetadata` 和 `TrtllmAttentionMetadata` 都继承它，各自追加字段、各自实现自己的 `prepare()`。

这也解释了为什么 [ModelEngine](06_modelengine.md) 在初始化时要把 `attn_runtime_features` 一路传下来：

```python
self.attn_runtime_features = attn_runtime_features or AttentionRuntimeFeatures()
```

——在 `model_engine.py:232` 附近。`AttentionRuntimeFeatures` 决定的是「整台引擎允许开启哪些 attention 特性」，比如 `chunked_prefill: bool`、`cache_reuse: bool`、`has_speculative_draft_tokens: bool`。它跟 [LlmArgs](01_llmargs.md) 的关系是：`LlmArgs` 是用户层的开关（比如 `enable_chunked_prefill=True`），`AttentionRuntimeFeatures` 是引擎内部翻译后的运行时特性包，再往下就是 `AttentionMetadata.runtime_features` 这个字段，每个 attention kernel 自己决定要不要根据它走不同的实现分支。

三层配置：**用户 → 引擎 → 内核**。每一层都比上一层更细、更接近 GPU。

## 设计取舍

**为什么把这么多字段塞进一个对象，而不是拆成多个小对象？**

这是这一章最值得想清楚的取舍。

拆分的诱惑很直观：`seq_lens` 一个对象、`position_ids` 一个对象、KV params 一个独立结构，各管各的。但这样做会立刻撞上两个现实问题：

1. **CUDA graph 捕获要求输入是一个固定的 Python 对象**。TensorRT-LLM 的图捕获不是给每个 tensor 单独建 key，而是给整个 forward 的输入参数建 key。如果 metadata 拆成 5 个对象，每次重放都要新拼一个元组，地址变了 graph 就失效。所有字段放在一个对象里，对象的 `__dict__` 里每个 tensor 的地址都可以被复用。
2. **多后端特化需要就近扩展**。稀疏 attention 多几个字段、MLA 多几个字段、Mamba 多一段状态——如果每个都开一个新对象，调用栈里就会同时存在三四个不同名字的 metadata，装配工每次都要记得「这次用的是哪一个」。一个基类加特化子类，装配工只认一个类型名。

代价也很实在：**这个对象极难单测**。它同时依赖 CPU 内存布局、CUDA graph 约束、KV manager 状态，随便改一个字段的顺序就可能让捕获失败。这是 TensorRT-LLM 里 debug 成本最高的对象之一。另一个代价是新字段一旦加进来就几乎不可能删，因为 CUDA graph 的 warmup 路径要背下来整个对象的内存布局，删字段等于整个引擎重编译一遍。

如果你自己去实现一个推理引擎，更稳妥的做法是**把「内核输入包」（纯 tensor，一次性）和「批布局描述」（可变状态）拆成两层**。TensorRT-LLM 因为要兼容多个历史后端和多个 CUDA graph 变体，没有做这个拆分。这是典型的「历史包袱换扩展性」的取舍。

## 面试视角

**Q1：为什么 `seq_lens` 要有 CPU 和 GPU 两份？**

回答骨架：先讲内核读 GPU、CPU 侧 logits processor 读 CPU；再讲如果只有 GPU 一份，CPU 侧每次读取都要 `.item()` 引发 device sync，破坏 GPU 流水；最后讲 CUDA graph 模式下的 `copy_` 约束——重放时不能换地址，只能原地拷贝。常见错答：「为了做 batch 校验」。校验只需要 CPU 侧就够，不需要 GPU 副本。

**Q2：`max_num_requests` 和 batch size 是一回事吗？**

回答骨架：不是。`max_num_requests` 是引擎启动时按 `LlmArgs.max_batch_size` 分配的静态容量，供 buffer 规划与 CUDA graph 捕获；真正的 batch size 是 `seq_lens.shape[0]`，每轮随调度结果变化。`num_contexts` 是另一个动态量，表示本批里 context 请求数。常见错答：「batch size 就是 `max_num_requests`」——这会在压测时把显存估大好几倍。

**Q3：为什么 attention 内核只读 `AttentionMetadata`，不写回？**

回答骨架：一是并发安全，metadata 在进入内核前已定稿，内核没必要改；二是 CUDA graph 重放要求输入不可变，任何写回都会让下一次捕获失效；三是职责分离——按 [ScheduledModelRunner](07_scheduledmodelrunner.md) 的分工，批次组装在前，前向计算在后，两者边界清晰。常见错答：「写回是为了减少拷贝」——其实能写回的字段极少，不如重新构造。

**Q4：为什么 `AttentionMetadata` 不在 `ScheduledRequests` 里直接内联？**

回答骨架：`ScheduledRequests` 是调度器视角（哪些请求、什么 beam、什么 priority），`AttentionMetadata` 是内核视角（seq_lens、position_ids、block_tables）。两者生命周期不同：前者由 [WaitingQueue](05_waitingqueue.md) 生产、调度器消费；后者由 DecoderRunner 在进入 forward 时按需构建。内联会把调度器和 attention 后端耦合在一起。常见错答：「放在一起更省内存」——`AttentionMetadata` 的 buffer 尺寸由 `max_num_requests` 决定，本来就不跟单个 batch 一起释放。

**Q5：chunked prefill 开启后，`num_contexts` 和 `seq_lens` 会怎么变？**

回答骨架：chunked prefill 把一条长 prompt 切成多个 chunk 走多轮 prefill，每轮 `num_contexts` 里只算当前 chunk 贡献的那条请求；`seq_lens` 对该请求记录的是「本 chunk 的 query 长度」，而不是整条 prompt 长度；KV 侧的 `seq_lens_kv` 才记录累计到当前轮的 KV 长度。如果两者混用，attention 就只看到半条前缀，输出全错。常见错答：「chunked prefill 就是把 prompt 截断」——它不丢 token，只是分批进入 attention。

## 通向下一章

到这里，`AttentionMetadata` 已经把「谁来对齐谁、看多长历史」讲清楚了。但它还有一句最关键的话没讲完：**KV cache 是从哪读的。**

`block_tables`、`kv_cache_params`、`max_kv_len`——这些字段的内容不是调度器写的，也不是 attention 内核算出来的。它们是 `KVCacheManager` 的产物，是 [KVCacheManager](09_kvcachemanager.md) 决定「这条请求该占哪几个 page」之后填给它的。这就是下一章要拆开的东西：一本几百页的账本，如何记录每一个 token 落在哪一页、如何复用、如何回收。到那时候你会看到，`AttentionMetadata` 的字段不是凭空出现的，它是 KV cache 世界在 attention 世界里投下的影子。