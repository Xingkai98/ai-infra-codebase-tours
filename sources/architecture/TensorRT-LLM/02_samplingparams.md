# Chapter 2: SamplingParams

先看三个真实现场。

第一个：模型部署上线，同一句 prompt 连着发两次，一次答得像产品文档，一次答得像辞职信。产品经理问：是不是模型坏了？

第二个：用户点了一个「给我三个不同版本」的按钮，服务直接 OOM 崩了。显卡没变、模型没变、batch size 也没变。

第三个：你为了让评测可复现，把 seed 固定成 42，跑了两遍，结果还是不一样。

三个问题的答案都不在模型权重里，而在一个跟着每个请求走的小对象里：`SamplingParams`。第 1 章的 [LlmArgs](01_llmargs.md) 决定的是**这家店开多大、几口锅、多大冰箱**；`SamplingParams` 决定的是**这一桌客人要微辣还是变态辣、要几分糖、要几杯**。同一个厨房，同一批食材，因为这张点菜单不同，端出来的东西可以完全两样。

## 为什么它是 per-request 的，而 LlmArgs 不是

这是初学者最容易搞混的一点。

[LlmArgs](01_llmargs.md) 是**进程级**的：`max_batch_size`、KV cache 大小、量化方式、解码路径。它在启动时被读一次，之后引擎里所有请求共享同一套容量假设。你不会给某一个请求单独开一块 KV cache。

`SamplingParams` 是**请求级**的：它跟着这条请求穿过排队、调度、采样、后处理每一个环节。同一台服务器上，A 用户要 `temperature=0` 的稳定答案，B 用户要 `top_p=0.95` 的创意答案，C 用户要 `beam_width=4` 的最佳答案，三者可以同时在飞。它们在 Python 侧是三个独立的对象，从 `LLM.generate` 一路带到 C++ 的采样器里。

在 `tensorrt_llm/llmapi/__init__.py:11` 这一行能看到它的位置：

```python
from ..sampling_params import GuidedDecodingParams, SamplingParams
```

它和 `GuidedDecodingParams`（结构化输出/受控解码的配置）住在同一个模块 `tensorrt_llm/sampling_params.py`，并由 `llmapi` 这个对外门面直接导出。也就是说，**「怎么选词」和「只能从哪些词里选」被放在了同一层抽象**——这是后面理解 guided decoding 的关键。

## 三组旋钮：形状、惩罚、停止

`SamplingParams` 的字段很多，但可以分成三组，每一组回答一个不同的问题。

### 第一组：概率形状——「候选池长什么样」

模型的最后一层输出的是一个长度为词表大小的 logits 向量，比如 128K 个数。采样要做的第一件事，是把这个向量变成一个「只在前几个词里抽签」的分布。

| 字段 | 作用 | 类比 |
|---|---|---|
| `temperature` | 除以 logits，压平或拉尖分布 | 音量旋钮，不是选歌键 |
| `top_k` | 只保留概率最高的 k 个候选 | 餐厅只让你从前 5 道推荐里选 |
| `top_p` | 累积概率到 p 就截断 | 「给我 90% 的可能性」 |
| `min_p` | 低于 `max_prob * min_p` 的直接杀掉 | 按「相对高度」划线，比 top_p 更能砍长尾 |
| `seed` | 伪随机数种子 | 抽签前先摇匀的顺序 |

`temperature` 只改变分布的**形状**，不改变候选集合。`temperature → 0` 时分布会越来越尖，最终等价于 argmax；`temperature > 1` 时分布被压平，长尾词有更多机会。如果你的模型开始胡言乱语，先看这个数是不是被前端传成了 1.5。

`top_k` 和 `top_p` 是两种互补的截断思路：`top_k` 是**绝对数量**的截断，简单但和分布无关；`top_p` 是**相对质量**的截断，分布越尖候选越少，分布越平候选越多。所以 `top_k=50, top_p=0.9` 同时开的时候，是「先砍到 50 个，再从里面取到 90% 概率」的交集。

`min_p` 是较新的一派：它不关心累积概率，只关心「你比最强候选差多少倍」。这在长尾特别肥的模型上比 `top_p` 更稳——`top_p` 为了凑够 0.9 会被迫把一堆垃圾词拉进来，`min_p` 不会。

`top_p` 还有几个进阶字段：`top_p_min`、`top_p_decay`、`top_p_reset_ids`。它们让截断阈值随生成长度**衰减**（越写越保守），并在遇到某个 token（比如换行或段落分隔符）时**重置**。这是长文生成里用来对抗「越写越飘」的常用手段。

### 第二组：惩罚项——「别再说这个了」

模型有重复倾向，尤其是小模型和长文本。惩罚项在采样之前直接修改 logits。

| 字段 | 作用 |
|---|---|
| `repetition_penalty` | 出现过的 token 的 logit 除以（或乘以）这个系数，`>1` 抑制重复 |
| `presence_penalty` | 出现过就减一个常数，不看次数 |
| `frequency_penalty` | 按出现次数线性减，出现越多减越狠 |
| `prompt_ignore_length` | 前 N 个 token（prompt 部分）不参与惩罚计算 |
| `no_repeat_ngram_size` | 硬约束：禁止任何 n-gram 重复出现 |

前三个是**软惩罚**：改分数，但不禁用。`no_repeat_ngram_size` 是**硬约束**：直接把违规候选的 logit 打到负无穷。硬约束更强，但也更容易把模型逼进死角——如果一句话必须重复某个 n-gram 才通顺，它会被强行掐断。

`prompt_ignore_length` 这个字段经常被忽略，但它解决一个很实际的问题：RAG 场景里 prompt 塞了大段文档，如果把这些文档 token 也算进重复惩罚，模型会被莫名其妙地压制。

### 第三组：搜索与停止——「什么时候闭嘴」

| 字段 | 作用 |
|---|---|
| `max_tokens` | 最多生成多少个 token |
| `min_tokens` | 至少生成多少个 token，防止一句话就 EOS |
| `end_id` | 模型自己的结束 token id |
| `stop_token_ids` | 额外的停止 token 集合 |
| `ignore_eos` | 完全忽略 EOS，用于压测固定长度 |
| `beam_width` | beam search 的宽度 |
| `num_return_sequences` | 返回几条序列 |

`min_tokens` 是一个特别容易被低估的字段。如果你发现模型总是回一个空字符串或者一个「。」就结束，很可能不是模型坏了，而是它第一个 token 就吐了 EOS，而你没设最小长度。

这三组参数最终会被翻译成 C++ 侧的 `SamplingConfig`，定义在 `cpp/include/tensorrt_llm/executor/executor.h:62`。那里有一组 `check*` 静态函数（`checkTopK`、`checkTopP`、`checkTemperature`……）在构造函数里做校验，等于在 C++ 层又兜了一遍底。同一个文件里还写死了两条硬上限：

```cpp
static constexpr SizeType32 kMaxBeamWidth = 1024;            // executor.h:66
static constexpr SizeType32 kMaxBeamWidthArrayLength = 8;    // executor.h:68
```

`beam_width` 最大 1024，变长 beam 的调度表最多 8 段。这两条不是随便定的：beam 宽度直接乘在 KV cache 上，1024 已经是一个「理论上允许但实际会炸」的天花板。

## 一次请求的旅程

把上面这些字段串起来，一次带采样参数的生成大概是这样的：

```mermaid
sequenceDiagram
    participant U as User
    participant L as LLM
    participant E as Executor
    participant S as Sampler
    participant R as Runtime

    U->>L: send prompt with sampling params
    L->>L: fill defaults and validate fields
    L->>E: submit generation request
    E->>E: queue request and reserve capacity
    E->>S: hand params for the next step
    S->>R: ask for logits of this step
    R-->>S: return one logits row per sequence
    S->>S: apply penalty and temperature scaling
    S->>S: filter candidates with top k and top p
    S-->>E: return chosen token and stop flag
    E-->>L: emit streamed chunk
    L-->>U: yield text to caller
```

几个值得停一下的细节。

**「fill defaults」发生在 Python 侧，而且很早。** `LLM.generate` 收到 `SamplingParams` 后会做类型检查——`tensorrt_llm/executor/executor.py:39` 这一行把 `SamplingParams` 和 `LogprobParams` 一起导进来，后面 `generate_async` 里有一句 `assert isinstance(sampling_params, SamplingParams)`（行号待核）。这意味着你传一个 dict 进去会在提交之前就炸，而不是跑到 GPU 上才炸。

**「queue request」是 [WaitingQueue](05_waitingqueue.md) 的地盘。** 采样参数里的 `max_tokens` 直接决定了这个请求要占多少 KV cache 预算，调度器在准入时就要用到它。一个 `max_tokens=4096` 的请求和一个 `max_tokens=64` 的请求，对 KV cache 的压力差两个数量级。

**「one logits row per sequence」这句话里已经埋了 OOM 的伏笔。** 如果 `beam_width=4`，那这里返回的是 4 行；如果 `num_return_sequences=4` 走采样路径，那也是 4 条独立的序列。**请求数和序列数不是一回事**，这是第二个现场问题的根源。

**「stop flag」不是采样器一个人说了算。** `end_id`、`stop_token_ids` 是采样器能直接判断的；但 `max_tokens` 和 `min_tokens` 需要调度器知道这个请求已经跑了多少步。两者配合，`GenerationResult` 才知道什么时候该收尾。

## 三条选词路径

同样一份 `SamplingParams`，采样器内部会走三条完全不同的路径。

**贪心（greedy）。** 当 `top_k=1` 或者 `temperature` 极接近 0 时，直接取 argmax。这条路径最快，而且可以做一件很划算的优化：**只回传 token id，不回传整行 logits**。在 `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py` 的 import 里能看到 `GREEDY_TOKENS_KEY` 和 `greedy_tokens_usable`（行号待核），就是给这条快路径准备的。一个 128K 词表的 logits 行是 512KB（fp32），一个 token id 是 8 字节——差了五个数量级，这就是为什么「全贪心」的负载能跑出很高的吞吐。

**采样（sampling）。** 顺序是固定的：先应用惩罚项 → 再除以 temperature → 再 `top_k` 截断 → 再 `top_p` 截断 → 重新归一化 → 从多项分布里抽一个。这个顺序不能换。如果你先 `top_p` 再乘 temperature，等于在已经砍好的候选集上改变分布形状，语义就歪了。

**beam search。** 当 `beam_width > 1` 时，每一步保留 `beam_width` 条候选序列，按累计 logprob（经 `length_penalty` 修正）排序并剪枝。它不再是「抽签」，而是「搜索」。代价是每一步要算 `beam_width` 份 logits、维护 `beam_width` 份 KV cache，还要在 beam 之间做重排（reorder）——这也是为什么 [AttentionMetadata](08_attentionmetadata.md) 里会有一个 `cache_indirection` 字段，它就是用来在 beam 重排后把 KV cache 的读取顺序「指」回去的。

`num_return_sequences` 在两条路径上语义不同：采样模式下它是「独立生成 n 条」，beam 模式下它是「从 beam 里返回前 n 条」（不能超过 `beam_width`）。同一个字段，两种含义，是很多 bug 的来源。

## 输出开关：logprobs 和 n

`SamplingParams` 里还有一类字段不改变「选哪个词」，但改变「返回什么」。

`logprobs`、`prompt_logprobs`、`return_context_logits` 打开之后，context 阶段的 logits 就不能被丢掉。`tensorrt_llm/executor/executor.py` 里有一个 `_get_logprob_params` 方法（行号待核），它会根据 `prompt_logprobs` 是否为空、`return_context_logits` 是否为真，决定要不要设置 `drop_context_logits`。逻辑很直白：**用户没要，就丢；用户要了，就得留**。

这不是免费开关。一个 batch 里 4096 个 token 的 context logits 是 `4096 × 128K × 4B ≈ 2GB`。所以默认丢弃是必须的，而不是可选的优化。

`n`（或 `num_return_sequences`）同理：它把「一个请求」变成「一个请求下的多条序列」，KV cache 按倍数涨。第二个现场问题——点「给我三个版本」就 OOM——就是 `n=3` 撞上了当初按「请求数」而不是「序列数」估的 KV cache 预算。这个预算的细节在 [KVCacheManager](09_kvcachemanager.md) 里。

## 常见坑

**坑一：以为 `SamplingParams` 是全局配置。** 它跟着请求走，不是引擎配置。如果你的服务里所有请求都用同一个 `SamplingParams` 实例，那通常只是因为你没传，走了默认值。

**坑二：`n` 和 `beam_width` 一起放大。** 两倍 `n` 加四倍 beam，不是六倍显存，是八倍（如果语义允许叠加）或者直接被框架拒绝。看到 OOM 先算序列数，不是先降 batch。

**坑三：固定 seed 就以为能完全复现。** 采样是伪随机，但「第几个随机数」取决于执行顺序。batch 里其他请求的长短、CUDA graph 的捕获形状、TP 归约的切分方式，都会改变调用序列。seed 只能保证「同样的执行路径下」一致。

**坑四：`top_p` 和 `top_k` 同时设得很松。** `top_k=0` 表示不截断，`top_p=1.0` 表示不截断，两个都不截断就是纯按 temperature 采样——长尾垃圾词全在候选池里。

**坑五：在 TP 分片的 logits 上做 top-k。** 这个坑藏在引擎里：`ModelEngine` 里有一个 `enable_in_graph_sampling` 开关，如果模型的 LM head 不把输出 gather 回来（`lm_head_gather_output` 为 False），它会在初始化时**主动关掉**这个开关并打一条 warning（`tensorrt_llm/_torch/pyexecutor/model_engine.py`，行号待核）。原因是：在 vocab 的一个分片上做 top-k，选出的是「分片内最优」而不是「全局最优」，会静默地吐出错误的 token。这类错误最难查——不报错，只是答得不对。

## 设计取舍

**为什么参数是 per-request 而不是全局？** 因为推理服务天然是多租户的。一个客服机器人要稳定，一个创意写作工具要发散，它们共享同一份权重，但绝不能共享同一套采样参数。代价是每个请求都要序列化一份参数、跨进程传一次、在 C++ 侧再解析一次。如果做成全局，这些开销全省了，但服务就只能服务一种场景。

**为什么 C++ 侧要重复校验一遍？** Python 侧校验给的是「早失败」——构造对象时就抛异常，用户能立刻看到堆栈。C++ 侧校验（`executor.h` 里那一排 `check*` 静态函数）给的是「保底」——因为参数不只有 Python 这一个入口，还有 gRPC、C++ API、序列化反序列化。代价是同一套规则写两遍，容易漂移。这是一个典型的「宁可重复，不要漏网」的选择。

**为什么字段大量用 `std::optional` 而不是给默认值？** 因为「没设置」和「设成 0」语义完全不同。`top_k=0` 在 C++ 侧的含义是「不截断，保留全部」，而「没设置」应该回落到引擎默认值。如果用 `0` 当哨兵值，这两件事就分不开了。代价是每一层下传都要解包一次 optional，代码里到处是 `has_value()`。

**为什么采样参数和停止条件塞在同一个对象里？** 因为它们必须一起穿过整条流水线。拆成 `SamplingParams` 和 `StoppingParams` 两个对象，请求结构体里就多一个字段，序列化协议多一层，而且没人能保证两者不会在某个分支上被拆散。代价是这个对象越来越胖——现在已经包含了采样、惩罚、beam、logprobs、结构化输出五类字段，未来只会更多。

**最大的取舍：in-graph sampling。** 把采样放进 CUDA graph 里，能省掉一次独立 kernel 启动，对 decode 阶段的延迟有明显好处。但它要求 logits 是完整的（不能在 TP 分片上），这和「大模型必须做张量并行」直接冲突。引擎的选择是：默认关闭，显式打开且模型满足条件时才启用，不满足就降级并打 warning。牺牲一点性能，换正确性——这个取舍在所有推理引擎里都成立。

## 面试视角

**Q1：greedy、sampling、beam search 三者的区别，什么时候用哪个？**

答题骨架：greedy 每步取 argmax，确定、最快、但容易重复和无聊；sampling 按分布抽签，多样性好、但不可复现（除非固定 seed 且执行路径一致）；beam search 每步保留 k 条候选，按累计 logprob 打分，质量最好但显存和计算都乘 beam_width。选型的判据是任务：分类、抽取、代码补全用 greedy；对话、创意写作用 sampling；翻译、摘要这类有明确「最优解」的任务用 beam。最后补一句边界：beam 在开放式生成上反而更差，因为它优化的是似然，不是「好」——这是它最常被误用的地方。

常见错误回答：「beam search 一定比 sampling 好」。漏掉了 beam 会退化成重复短句、以及它在开放式任务上评分更低这两个事实。

**Q2：temperature、top-k、top-p 的执行顺序是什么？为什么不能换？**

答题骨架：先惩罚项（repetition/presence/frequency）→ 再除以 temperature → 再 top-k 截断 → 再 top-p 截断 → 重新归一化 → 抽样。原因在于每一层的语义：惩罚改的是原始 logits（应该基于真实概率），temperature 改的是分布形状（应该在完整候选集上做），top-k/top-p 是在「已经定形」的分布上做截断。如果先截断再调 temperature，等于在一个不完整的候选集上重新塑造分布，阈值就失去意义了。

常见错误回答：说「top-p 和 top-k 谁先都行」。实际上先 top-k 后 top-p 和先 top-p 后 top-k 结果可能不同，框架里必须定死一个顺序。

**Q3：beam search 的显存代价具体体现在哪？**

答题骨架：三层。第一层是 KV cache——每个 beam 是一条独立序列，`beam_width=4` 就是 4 份 KV；第二层是每步的 logits——要算 4 份（或者用一次 batched 前向算 4 行）；第三层是重排开销——beam 之间交换顺序时，KV cache 的读取顺序要通过 `cache_indirection` 之类的东西重定向，这是额外的索引和拷贝。所以「beam 只是多算几遍」是错的，它改变的是整个 batch 的布局。

常见错误回答：只说「显存乘 beam_width」，忽略了重排和 logits 的部分。

**Q4：固定了 seed，为什么两次生成还是不一样？**

答题骨架：seed 固定的是随机数序列，不是「所有非确定性」。真正影响结果的有：batch 内其他请求改变了 kernel 的执行形状（比如 batch 从 3 变成 5，归约顺序变了）、CUDA graph 捕获了不同的 batch size、TP 的 all-reduce 切分方式、浮点累加顺序。要让结果真正可复现，需要固定 batch 组成、关闭某些动态优化、并且用相同的并行配置。

常见错误回答：说「框架有 bug」。其实是分布式推理的固有性质，不是 bug。

**Q5：打开 logprobs 为什么会变慢、变占显存？**

答题骨架：因为要保留 context 阶段的完整 logits。不打开时，prefill 算完 logits 取出最后一个 token 就丢了；打开后，`[num_tokens, vocab_size]` 这一整块要留下来、还要传到 CPU。一个 4K prompt、128K 词表、fp32 的张量就是 2GB。所以 `tensorrt_llm/executor/executor.py` 里的 `_get_logprob_params` 才会根据用户是否真的要求 prompt logprobs 来决定 `drop_context_logits`。默认丢弃不是优化，是必须。

常见错误回答：以为 logprobs 只是「多返回一个数」，没意识到它背后是整个 context 的 logits 张量。

## 下一步

到这里，你已经知道一个请求的「口味」是怎么被写下来、怎么被翻译成采样动作、又在哪里可能翻车的。但 `SamplingParams` 只是一个数据结构——真正把它接过来、创建请求、管理生命周期、把结果流式吐回给调用方的，是下一章的主角。现在的问题变成了：**这个对象是谁收下的？它怎么把一个 Python 对象变成一个能被调度、能被中断、能被流式返回的请求？**

翻到 [LLM](03_llm.md)，我们从最外层的那个类开始，看看它是怎么把 [LlmArgs](01_llmargs.md) 和 `SamplingParams` 撮合到一起的。