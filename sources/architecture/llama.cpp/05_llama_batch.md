# Chapter 5: llama_batch

你在聊天框里一次贴了 3000 字的文章，点发送。模型不会一口气把 3000 个 token 全塞进注意力矩阵——显存放不下，KV cache 也不一定排得开。它需要先把这批 token 装进一个“原料篮”，标好每个 token 的位置、属于哪条序列、哪些 token 需要输出 logits，然后交给上下文去切分、排队、计算。

这个原料篮就是 **`llama_batch`**。它是一次推理请求的**逻辑输入批次**：可以只装一条序列的 10 个 token，也可以同时装三条会话、每条 200 个 token；可以用 token id 当原料，也可以直接塞 embedding 向量。它不负责计算，只负责把“这次要处理什么”完整、紧凑地描述清楚。

> 本章行号基于当前仓库快照，可能随重构漂移；函数名和文件名是稳定锚点。前四章已经讲过模型怎么加载、词表怎么建、`llama_model` 怎么保存静态结构，本章只关注“一次请求的输入”如何进入流水线。

## 5.1 为什么需要“批次”而不是“一个 token”

最朴素的推理是：来一个 token，算一次，输出一个 token。但这样 GPU 利用率极低——矩阵乘法还没热身，一次前向就结束了。实际推理会把多个 token 打包成一个 batch，一次性做矩阵乘，把吞吐拉起来。

`llama_batch` 就是那个“打包”的公开接口。它的字段很朴素，简化后大致是这样：

```c
struct llama_batch {
    int32_t n_tokens;
    llama_token  * token;
    float        * embd;
    llama_pos    * pos;
    int32_t      * n_seq_id;
    llama_seq_id ** seq_id;
    int8_t       * logits;
};
```

你可以把它想成一张**装箱单**：

| 字段 | 像什么 | 作用 |
|---|---|---|
| `n_tokens` | 这一篮有几件货 | 本批次 token 总数 |
| `token` | 货号 | 每个位置的 token id |
| `embd` | 半成品 | 直接给 embedding 向量，绕过词表 |
| `pos` | 货架层号 | 每个 token 在序列中的位置，RoPE 要用 |
| `n_seq_id` | 一件货属于几个订单 | 每个 token 关联几条序列 |
| `seq_id` | 订单号 | 具体属于哪些序列，KV cache 要用 |
| `logits` | 哪些货要出检测报告 | 逐 token 控制是否输出 logits/embeddings |

注意它全是**并行数组**：`token[i]`、`pos[i]`、`n_seq_id[i]`、`logits[i]` 描述同一个 token。这样设计对 C ABI 友好，也方便调用方零拷贝地复用缓冲区。代价是调用方必须自己保证这些数组长度一致、生命周期覆盖 `llama_decode` 调用。

在 `src/llama-context.h:177` 附近，`llama_context` 同时提供 `decode(const llama_batch &)` 和 `decode(const llama_batch_ext &)` 两个入口。前者就是本章的主角；后者是扩展版，支持混合 embedding、从其他上下文取隐藏状态行等更复杂场景。初学时先把 `llama_batch` 弄懂，扩展版只是在这个骨架上加字段。

## 5.2 token 还是 embd：两种原料不要同时抢方向盘

`llama_batch` 支持两种输入原料：

1. **token id**：`token` 数组非空，模型内部查 `tok_embd` 表，把 id 变成向量。
2. **embedding**：`embd` 数组非空，调用方直接给 `[n_embd, n_tokens]` 的浮点向量，模型跳过查表。

这对应多模态、自定义特征、或者“我已经算好 embedding，不想再查表”的场景。`src/llama-graph.h:143-147` 的 `llm_graph_input_embd` 就同时持有 `tokens`、`embd`、`mixed_tokens`、`mixed_embd` 等张量；`set_input` 时会根据 `ubatch` 里到底有没有 `embd` 来决定走哪条路。

一个常见误解是“token 和 embd 可以逐 token 混着来”。在基础 `llama_batch` 里，通常整批选一种模式；如果你确实需要“前 10 个 token 用 id，后 5 个用向量”，要看向量扩展版 `llama_batch_ext` 的混合路径，而不是在同一个 `llama_batch` 里随手把两个指针都填上。两个都填，行为取决于具体实现路径，容易埋坑。

对初学者，记住一句话：**token 是默认原料，embd 是特殊原料；一次基础批次里别让两者同时抢方向盘。**

## 5.3 pos 和 seq_id：模型怎么知道“第几个字、哪条会话”

位置 `pos` 不是装饰品。Transformer 的注意力本身对顺序不敏感，是 RoPE 把位置信息旋转进 Q/K 向量。`llm_graph_input_pos` 会把 `ubatch.pos` 写进图输入张量，后面每一层 `build_rope` 都读它。如果 `pos` 错了，模型会看到“顺序错乱”的文本，输出可能完全崩坏。

序列 ID `seq_id` 则决定 KV cache 的归属。一次 batch 里可以同时有多条序列：

- 会话 A 的 200 个 prompt token；
- 会话 B 的 50 个 token；
- 会话 C 的 1 个生成 token。

它们共用同一次前向计算，但 K/V 要写进各自序列的 cache cell。`n_seq_id[i]` 表示第 i 个 token 属于几条序列，`seq_id[i]` 是具体的序列 id 数组。一个 token 可以同时属于多条序列——典型的**前缀共享**或 beam search：同一段 system prompt 被多个 beam 复用，KV cache 可以只算一次、写多份。

如果调用方省略 `pos`、`n_seq_id`、`seq_id`，快捷路径通常会把整批当成**单序列、位置从 0 开始连续**。`llama_batch_get_one` 就是这种捷径：适合“一次性喂一段 prompt”的简单 demo。但在多会话 server、连续对话、beam search 里，你必须显式填清楚，否则 KV cache 会把不同会话的 token 混到同一个序列里。

`src/llama-memory.h:105` 的 `init_batch` 接口和 `src/llama-kv-cache.h:150` 的 `llama_kv_cache::init_batch` 都会拿着 `llama_batch_allocr` 去问：“这批 token 能不能塞进 cache？每个 token 应该落到哪个 cell？”具体 cell 分配是下一章 [llama_kv_cache](06_llama_kv_cache.md) 的内容；本章你只需要知道：**`seq_id` 是 batch 和 KV cache 之间的邮政编码。**

## 5.4 logits：不是所有 token 都需要“出报告”

`logits` 数组是逐 token 的 `int8_t` 开关：`1` 表示这个 token 要输出 logits（或 embedding），`0` 表示不用。为什么需要它？因为输出层投影很贵：`[n_embd] × [n_embd, n_vocab]`，对 15 万词表来说，每个 token 都算一遍是巨大浪费。

生成时通常只关心最后一个 token 的 logits——用它采样下一个 token。prompt 里前面的 token 只需要算 K/V，不需要出报告。所以 `logits` 让你精确控制“哪些位置值得做输出投影”。

在 graph 侧，`llm_graph_input_out_ids` 会收集 `ubatch.output` 为真的行号，最后只把这些行 gather 出来送进 lm_head。`src/llama-graph.h:280` 附近的 `out_ids` 就是这个选择结果。`llama_get_logits_ith(ctx, i)` 再按输出行号取回对应 token 的 logits。

常见坑：调用方以为 `logits` 数组里存的是“logits 值”。不是。它只是开关。真正的 logits 在 `llama_context` 的输出缓冲区里，通过 `llama_get_logits_ith` 读取。另一个坑是“我全填 1 也没事”——如果 batch 有 4096 个 token，你会分配 4096 × n_vocab 的 logits 缓冲，显存和带宽都会疼。

## 5.5 从 llama_batch 到 llama_ubatch：逻辑批次不等于物理批次

`llama_batch` 是**逻辑批次**：调用方说“这次我要处理这些 token”。但真正送进计算图的是 **`llama_ubatch`**（micro-batch）。两者不是一一对应。

为什么要拆？三个硬约束：

1. **`n_ubatch` 上限**：上下文一次能算的 token 数有限，通常是 512 或 1024。
2. **KV cache 槽位**：不是所有 token 都能连续塞进 cache，尤其多序列交错时。
3. **因果注意力**：同一序列的 token 必须按位置顺序处理，不能随便打乱。

`llama_batch_allocr` 就是那个“分拣员”。它做几件事：校验数组长度、补默认位置、把 token 按序列分组、尝试 `split_simple` 或 `split_equal` 切成多个 `llama_ubatch`，并给每个 ubatch 标好 `n_seq_tokens`、`n_seqs`、`n_seqs_unq`、`output` 等字段。

```mermaid
sequenceDiagram
    participant U as Caller
    participant B as Batch
    participant A as Allocr
    participant C as Context
    participant K as KVCache

    U->>B: Fill token ids positions and sequence ids
    B->>C: Submit logical batch to decode
    C->>A: Validate and split into micro batches
    A->>K: Ask for cache slots for each micro batch
    K-->>A: Return slot info
    A-->>C: Return micro batches with slot mapping
    C->>C: Build graph and compute
    C-->>U: Return logits for selected tokens
```

这张图里，`llama_batch` 只在最左边出现一次。之后在 context 内部流转的是 `llama_ubatch`。每个 ubatch 携带的是“这一小批 token、它们的位置、它们属于哪些序列、哪些要输出”，以及 KV cache 算好的槽位信息。`llama_context::process_ubatch` 再拿这些信息去建图、调度 backend、算注意力。

这也解释了为什么 `llama_decode` 的返回值不是“每个 token 一个结果”，而是“这次逻辑批次处理完了”。你要通过 `llama_get_logits_ith` 按输出行号去取，而不是假设第 i 个 token 一定对应第 i 行 logits——输出行号可能被 allocr 重排过。

## 5.6 它在流水线里的位置

把前几章串起来：

- [gguf_context](01_gguf_context.md) 和 [llama_model_loader](02_llama_model_loader.md) 把权重搬进内存；
- [llama_vocab](03_llama_vocab.md) 把文本变成 token id；
- [llama_model](04_llama_model.md) 保存静态结构和权重指针；
- 本章的 `llama_batch` 把“这次要算哪些 token”打包；
- 下一章 [llama_kv_cache](06_llama_kv_cache.md) 决定这些 token 的 K/V 写到哪个 cell；
- 再下一章 [llm_graph_context](07_llm_graph_context.md) 才真正建计算图。

所以 `llama_batch` 是“请求层”和“计算层”之间的合同：调用方负责说清楚要算什么，context 负责拆成硬件能吃的微批。合同写错，后面全错。

## 设计取舍

`llama_batch` 选择“扁平 C 结构 + 并行数组”，而不是 `std::vector<Token>` 这种 C++ 友好结构。好处是 ABI 稳定、零拷贝、调用方可以用栈数组或内存池复用；坏处是生命周期和长度一致性全压在调用方身上。一个指针悬空，`llama_decode` 里就是未定义行为。

它把“逻辑批次”和“物理微批”分开，而不是让调用方直接填 `llama_ubatch`。好处是调用方不需要知道 KV cache 槽位、不需要自己切因果注意力窗口；坏处是 allocr 变复杂，切分策略会影响性能。多序列交错严重时，`split_simple` 可能失败，退化到 `split_equal`，ubatch 数量变多，吞吐下降。

`logits` 用逐 token 开关而不是“只输出最后一个”的硬编码，是为了支持多序列、多输出、embedding 提取等场景。代价是调用方容易漏填或全填 1，导致输出缓冲区暴涨。高性能服务通常只给每个序列的最后一个 token 打开开关。

最后，`llama_batch` 允许一个 token 属于多条序列，这让前缀共享和 beam search 成为可能，但也让 `n_seq_id` 变成“指针的指针”，增加分配和遍历成本。这是灵活性和性能之间的典型折中：单序列场景可以走捷径，多序列场景才付出复杂度。

## 面试视角

**Q1：`llama_batch` 和 `llama_ubatch` 有什么区别？**
答：`llama_batch` 是调用方提交的逻辑批次，描述“这次要处理哪些 token、位置、序列、输出选择”；`llama_ubatch` 是 `llama_batch_allocr` 根据 `n_ubatch`、KV cache 槽位、因果注意力约束切出来的物理微批，真正送进计算图。一个逻辑 batch 可能对应多个 ubatch，输出行号也可能被重排。常见错误是认为两者一一对应，直接拿 batch 的下标去取 logits。

**Q2：为什么 `llama_batch` 用并行数组，而不是每个 token 一个结构体？**
答：并行数组对 C ABI 更稳定，调用方可以零拷贝复用缓冲区，token-only 的遍历也更连续。代价是长度一致性和生命周期要调用方保证。不是单纯为了省内存，而是为了跨语言绑定和高性能复用。常见错误是以为“数组 of struct 一定更快”，忽略了 C 接口和缓存访问模式。

**Q3：`pos` 和 `seq_id` 能不能省略？**
答：单序列、从 0 开始的 prompt 可以走快捷路径省略，`llama_batch_get_one` 就是这种场景。但多会话、连续对话、beam search 必须显式填，否则 RoPE 位置会错，KV cache 会把不同序列混在一起。常见错误是“生成第二个 token 时 pos 还写 0”，导致模型看到的位置永远停在开头。

**Q4：`logits` 数组里存的是 logits 吗？**
答：不是。它是逐 token 的开关，告诉 context 哪些位置需要做输出投影。真正的 logits 在 context 的输出缓冲区，通过 `llama_get_logits_ith` 读取。全填 1 会让每个 token 都投影到词表，显存和带宽都会炸。常见错误是把 `logits` 当结果数组，或者忘了给最后一个 token 打开开关。

**Q5：一个 token 为什么需要多个 `seq_id`？**
答：前缀共享和 beam search 会让同一个 token 同时属于多条序列，KV cache 可以只算一次 K/V、写多个 cell。代价是 `n_seq_id` 和 `seq_id` 变成二维结构，allocr 切分更复杂。常见错误是认为一个 token 只能属于一条序列，看到 `n_seq_id[i] > 1` 就以为数据坏了。

现在 `llama_batch` 已经把“要算什么”说清楚了，`llama_ubatch` 也切好了。但每个 token 的 K/V 到底写进哪一行 cache？多序列共享的前缀怎么复用？这就是下一章 [llama_kv_cache](06_llama_kv_cache.md) 要回答的问题。