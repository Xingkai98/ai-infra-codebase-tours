# Chapter 9: KVCacheManager

先看两个真实现场。

第一个：你上线了一个客服机器人，系统提示词 1800 个 token，用户问题平均 50 个 token。第一天 10 QPS 一切正常，第 100 个并发进来时服务 OOM。你打开 `nvidia-smi`，显存只用了 40%。

第二个：同一句系统提示词，10 个用户几乎同时提问。第一个请求 2 秒出结果，剩下 9 个每个也要差不多 2 秒——它们明明在算同一段历史，凭什么每个都从头来一遍？

第一个问题问的是**容量**：显存还剩 60%，为什么调度器说 KV cache 不够了？第二个问题问的是**复用**：已经算过的历史，为什么要重算 10 次？

两个答案都在同一个组件里：`KVCacheManager`。如果第 7 章的 [ScheduledModelRunner](07_scheduledmodelrunner.md) 是装配线工人、第 8 章的 [AttentionMetadata](08_attentionmetadata.md) 是工单，那 `KVCacheManager` 就是**仓库管理员**——它不生产任何东西，但它知道每个零件放在几号柜、哪些柜子是空的、哪些柜子可以借给别人复用。

## 它在链路里的位置

把前八章连起来看一眼：

- 第 1 章 [LlmArgs](01_llmargs.md) 决定 `max_num_tokens`、`max_seq_len` 和 `KvCacheConfig`，间接决定 KV cache 池总量；
- 第 2 章 [SamplingParams](02_samplingparams.md) 决定每个请求要生成多少 token——越长，柜子占越久；
- 第 4 章 [GenerationExecutor](04_generationexecutor.md) 是前台，接单时顺手带上 `cache_salt` 和 `kv_cache_retention_config`；
- 第 5 章 [WaitingQueue](05_waitingqueue.md) 是候客区，KV cache 撑不住时请求会被"退回来"；
- 第 7 章 [ScheduledModelRunner](07_scheduledmodelrunner.md) 每轮调 `forward`，需要在 KV cache 里为新 token 找空位；
- 第 8 章 [AttentionMetadata](08_attentionmetadata.md) 里有个 `kv_cache_manager` 字段，把 block table 递给 attention kernel。

`KVCacheManager` 就是夹在调度器和 attention 之间的那本账。调度器说"这 64 条请求各走一步"，它回答"这 64 条各需要第几号 page，第 17 号 page 归你、第 42 号归你"。attention 算完，新生成的 K 和 V 按这份 page 清单写回去。

## 储物柜比喻：什么是 paged KV cache

把 GPU 显存想象成一排储物柜，每个柜子叫一个 **page**，容量固定（常见是 32 或 64 个 token）。一个请求进来，`KVCacheManager` 按它需要的长度分配若干 page；请求结束，柜子清空、归还、下一个请求继续用。

这个设计叫 **paged KV cache**，核心思想就一句话：**不要给每个请求预留一整段连续显存，而是按页分配、按页回收**。

如果不用 paged，传统的做法是给每个请求预留 `max_seq_len` 那么长的连续空间。问题是 `max_seq_len` 通常配得很大（比如 32k），而实际请求可能只用到 500 个 token——剩下 31500 个槽位全浪费，而且因为要连续，还会产生碎片。所有请求预留加起来超过池子大小，就是开头那个"显存还剩 40% 却报 KV cache 不够"的现场：**显存不是没了，是被预留规则卡死了。**

按页分配之后，柜子不需要连续，碎片问题消失，利用率自然上去了。

## 一页 page 装多少东西

一个 page 里装的是这一层、这几个 token 的 K 和 V。在代码里，paged layout 有两种常见排法，`AttentionMetadata` 的注释里写得很清楚（`tensorrt_llm/_torch/attention/backends/interface.py`）：

```text
NHD: [max_num_pages, 2, page_size, num_kv_heads, head_dim]
HND: [max_num_pages, 2, num_kv_heads, page_size, head_dim]
```

第一个维度是 page 总数，第二个 `2` 是 K 和 V 两条流，后面几维是这一页里的 token 和 head。具体哪种排法看 attention kernel 的偏好，`KVCacheManager` 负责按配置切出来。

`KVCacheManager` 有两个实现，都在 import 段里出现：

```python
from ...pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from ...pyexecutor.resource_manager import KVCacheManager
```

分别是 `tensorrt_llm/_torch/attention/backends/interface.py:38` 和 `:40`。V1 是老的、形状标准的实现，管 K/V 两页；V2 是新的、更通用的实现，除了 K/V，还管 Mamba 状态、MLA 专用的分页、量化 page、混合精度 page 等等。具体选哪个由 `resolved_kv_cache_manager_is_v2` 决定（在 `tensorrt_llm/_torch/pyexecutor/model_engine.py` 里被调用，行号待核），判断依据包括 `kv_cache_config`、`max_beam_width`、是否 `sleep_config` 打开等。

## 三本账：分配、追加、回收

`KVCacheManager` 对外的行为可以归纳成三个动词，正好对应一个请求的生命周期。

**分配：请求进来时。**

调度器挑出这一批要跑的请求，对每条请求的 prompt，`KVCacheManager` 按 `ceil(prompt_len / page_size)` 算出需要几页，从空闲池里拿。拿到的页号记进这条请求的 block table（一张"第几页归我"的小表）。

**追加：每生成一个 token。**

decode 阶段每步只多一个 token。如果当前页还没满，直接往最后一页里塞；如果满了，再申请一页。所以一个 decode 步对 `KVCacheManager` 来说往往只是"哦，这个请求的最后一页还能用"或者"再加一页吧"。

**回收：请求结束或被打断。**

请求完成、被 abort、或者因为超长被强制截断，`KVCacheManager` 把它占的页全数归还。归还的页会进入空闲池，下一个请求可以立刻复用——这就是储物柜系统的日常。

三本账在代码里的落点，是 `KVCacheManager` 根据请求 id 维护的 block table、page 状态位（free / in use / shared）和引用计数。V2 把这套升级成了 `PageTableSpec`（`tensorrt_llm/_torch/pyexecutor/kv_cache/page_table.py:15` 的模块 docstring 第一句就是讲这个），把"每个 role 的字节如何在 rank 之间分布"也写进了规范里——同一个 page table 既要能描述单卡的 K/V，也要能描述多卡 TP 下每张卡只持有一部分 head 的 KV。

## 复用：为什么命中系统提示词能变快

回到开头第二个现场：同一句 1800 token 的系统提示词，10 个请求。

如果每次都从头 prefill，那 1800 token 的 K/V 要算 10 遍——等于让 GPU 白干 9 次。`KVCacheManager` 的**前缀复用**（block reuse / prefix caching）就是解决这件事的：它记下"这段 token 序列对应的 K/V 已经在第 X 页里了"，下一条请求来时，先拿 prompt 的前缀去查，命中就直接**共享那些页**，只对没命中的尾部重新算。

共享的页由引用计数保护：只要还有请求引用，任何一方都不会去清空它；最后一个用户释放后，页才真正回到空闲池。

但复用有代价——**跨用户污染**。如果 A 用户的历史被 B 用户命中，B 就能"隔着页表看到"A 的对话。防线是第 4 章 [GenerationExecutor](04_generationexecutor.md) 里 `generate_async` 带的 `cache_salt` 参数：salt 不同的请求进不同命名空间，前缀复用只在同一 salt 内生效。

`LlmArgs` 里的 `BlockReuseConfig` 控制复用策略的开和关；`KvCacheRetentionConfig`（在 `tensorrt_llm/_torch/executor/executor.py` 的 import 段里可以看到它从 `llmapi.llm_utils` 导出）则让用户能对某些请求指定"结束后别急着回收，留着给下一个命中"。

## 一张图串起来

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant K as KVCacheManager
    participant A as AttentionMetadata
    participant F as AttentionKernel

    S->>K: Request pages for new prompt
    K-->>S: Return page ids
    S->>A: Fill block table with page ids
    A->>F: Pass block table to attention
    F-->>A: Write keys and values into pages
    S->>K: Append one token per decode step
    K-->>S: Return page for new token
    S->>K: Free request when finished
    K-->>S: Pages returned to pool
```

注意这张图里**没有一条边是"模型前向"**。`KVCacheManager` 全在账本层面，根本不参与计算——它决定数据写哪儿，不决定数据怎么写。写这件事是 attention kernel 干的，中间的桥就是 [AttentionMetadata](08_attentionmetadata.md) 里的 block table。

## 压力来了会发生什么

如果空闲池真的用完了（所有页都在使用，没有一个还回来），`KVCacheManager` 分配不出来，这一步就不能跑满。这时调度器会做两件事之一：

**要么把请求退回去排队。** 就是第 5 章 [WaitingQueue](05_waitingqueue.md) 里 `prepend_request` 那条路径：请求没被吐掉，只是暂时挂起，等别的请求完成释放了柜子再来。"退回"不是"报错"，这是这套设计的关键——它把 KV cache 压力变成了排队延迟，而不是把用户打回去重试。

**要么做抢占（preemption）。** 把已经在跑的某条请求临时赶走（它的 K/V 暂存到 host，或者干脆扔掉下次重算），腾出页给更紧急的请求。成本是这条请求下次要重新跑一遍 prefill。

哪种策略由 `CapacitySchedulerPolicy`（`LlmArgs` 里的字段，见第 1 章 [LlmArgs](01_llmargs.md)）指定。默认行为偏向"尽量别抢占"，因为重算 prefill 比等一会儿更贵。

所以回头看开头第一个现场：**"显存还剩 40% 却报不够"不是因为显存真没了，而是因为空闲池的页已经分完，剩下的显存不在 KV cache 池里。** 那些显存可能被权重占着、被 workspace 占着、被别的池子占着——但它们不在"分页 KV cache"这个账本上。

## 设计取舍

**为什么按页分而不是连续分配？** 连续分配的好处是寻址简单——一个基址加一个偏移就能取到任何 token 的 K/V；坏处是碎片化严重，`max_seq_len=32k` 的请求即使只用了 500 token 也要占满整段。按页分配的代价是每次 attention 读 K/V 前都要先查 page table，多一层间接；换来的是碎片几乎为零、利用率接近 100%。在 GPU 显存这种"贵且少"的资源面前，多查一次表的成本完全值得。

**page 大小怎么选？** 32 或 64 token 是常见折中。page 太小（比如 4）：table 条目爆炸，attention kernel 每步都要遍历大量 page；page 太大（比如 512）：尾部浪费严重，短请求一进来就吃掉一整页的三分之二。32 这个数字背后是"平均请求长度 × 平均批大小"的经验值——它没有理论最优，只有跟负载匹配。

**为什么要有 v1 和 v2 两个实现？** v1 只处理标准 MHA/MQA/GQA 的 K/V 两本账，代号简单、路径短；v2 把 page 从"两个张量"抽象成"一堆 role + 一份 role layout"，因为混合精度 KV、MLA 的分页、Mamba 的循环状态、NVFP4 的 packed page 全都要塞进来。v2 的灵活性是拿最简单的"一个 dict 存 page id"的心智换来的——`tensorrt_llm/_torch/pyexecutor/kv_cache/page_table.py:34` 那行 `QUANT_MODES` 就是它在替所有量化格式背书。

**前缀复用的代价。** 命中的计算省了，但命中判断本身要花时间。更麻烦的是隔离——不同用户的 system prompt 有时字面一样，直接共享就泄露了。所以要多一层 `cache_salt` 的命名空间，这也是为什么 `GenerationExecutor.generate_async` 的签名里专门有这个参数。不加 salt 的复用是性能爱好者的天堂、安全团队的噩梦。

**池子预分配 vs 动态增长。** 现有实现走的是"启动时按 `max_num_tokens` 一次性 cudaMalloc 好"的路子。动态增长的替代方案在每个 step 都可能触发 cudaMalloc，那是毫秒甚至秒级抖动；预分配把痛苦挪到启动，代价是启动慢、且峰值达不到池子大小时会浪费——这就是为什么 `sleep_config` / `KvCacheConfig` 里有一堆入口让你按负载调池子大小。

## 面试视角

**Q1：什么是 PagedAttention / paged KV cache？跟 vLLM 的关系？**

答：核心想法是把 KV cache 切成固定大小的 page，按需分配、按需回收，用一张 block table 把逻辑位置映射到物理 page。TensorRT-LLM 的 `KVCacheManager` 跟 vLLM 的 PagedAttention 是同一个思路——分页来消除碎片、提高显存利用率，并且天然支持前缀复用（同一段前缀可以共享 page）。量化上可以说：连续分配下碎片率能到 60%+，分页之后能压到 5% 以内。边界情况：page 太小则表条目爆炸、attention 遍历开销大，太大则尾部浪费严重。

常见错误：把"分页"理解成"把 KV 量化"。两者完全独立——page 是分配单位，量化是精度单位。

**Q2：page 大小怎么选？为什么常见是 32 或 64？**

答：page 大小是"表遍历成本"和"尾部浪费"之间的平衡点。page 越小，平均每页浪费越少（最多浪费 page_size - 1 个 token 的槽位），但 attention 每步要遍历的 page 数量线性增加，kernel 侧的准备时间上升。page 越大，反过来。32/64 这个数量级来自"平均序列长度几百到几千 token、平均批大小几十"的经验折中。在超长 prompt 场景（比如 128k），page 可以适当调大，因为尾部浪费的相对比例被稀释了。

常见错误：认为"page 大小影响模型输出质量"。不影响任何计算，只影响显存布局和速度。

**Q3：前缀复用（block reuse）怎么工作？怎么防止跨用户污染？**

答：请求进来时，`KVCacheManager` 拿 prompt 的 token 序列算 hash（或者按 block 粒度算 hash），去已缓存 block 的索引里查。命中就共享那些 page，引用计数 +1；未命中的尾部正常 prefill。请求结束时引用计数 -1，归零的 page 才真正释放。防污染用命名空间：`GenerationExecutor` 的 `cache_salt` 参数让不同 salt 的请求进不同索引，只有 salt 相同的请求之间才可能共享 block。

常见错误：以为"命中就省了全部 prefill"。实际上只有完全匹配的前缀能省，中间错一个 token，后面全白算——这就是为什么做 RAG 时相同 system prompt 的位置、标点都要严格一致。

**Q4：KV cache 撑不住时调度器怎么办？**

答：两条路。一是**退回等待**：请求被 `WaitingQueue.prepend_request` 挂回队列，等有 page 释放了再来，用户体验是延迟，不是错误。二是**抢占**：把在跑的请求临时赶走，K/V 暂存 host 或直接丢弃，腾出 page 给更紧急的请求，被赶走的请求下次重跑 prefill。选择由 `CapacitySchedulerPolicy` 决定。抢占省 page 但贵在重算，退回省钱但用户等；通常默认偏退回，因为重算 prefill 的代价远大于等一轮。

常见错误：以为"OOM 就是显存不够"。KV cache 池用完跟显存实际剩余是两件事——池子满了不代表物理显存用尽了，中间还隔着权重、workspace、其他池子好几层账。

**Q5：v1 和 v2 的 `KVCacheManager` 有什么区别？**

答：v1 只处理"K/V 两个张量、按页分"，路径短、心智简单。v2 把 page 抽象成一份 `PageTableSpec` 加一组 `RoleLayoutV2`，每个 role 描述一段"在 page 里怎么排、跨 rank 怎么分"。多出来的能力覆盖混合精度 KV（低精度历史 + 高精度首尾 token）、MLA 的分页、Mamba 循环状态、NVFP4 的 packed page。代价是抽象层数多、调试路径长。选择由 `resolved_kv_cache_manager_is_v2` 根据 `kv_cache_config`、`max_beam_width`、`sleep_config` 等参数决定——如果配置里用到新特性，就自动上 v2；否则保持 v1 简单路径。

常见错误：把 v2 当成"性能更好的 v1"。两者的性能差异来自使用场景：纯 MHA 的普通 load 下 v1 和 v2 差别不大，v2 的优势只在需要混合精度、量化、Mamba 之类特性时才显现。

## 下一章

KV cache 的分页、复用、回收到这里就闭环了。你现在知道一条请求从进来到结束，它的历史信息被放在哪里、什么时候被算出来、什么时候被归还。这套账本对上层是透明的——用户不感知，调度器也不去管细节，只有 `AttentionMetadata` 在写它。

那么问题来了：如果一个**完全不懂这套账本**的 OpenAI 客户端敲开服务端的门，说"给我 `POST /v1/chat/completions`"——谁负责把 HTTP 请求翻译成 `SamplingParams` 和 `KvCacheRetentionConfig`、谁负责处理流式响应、谁负责在模型没准备好时返回 503？那是第 10 章 [OpenAIService](10_openaiservice.md) 要回答的事。