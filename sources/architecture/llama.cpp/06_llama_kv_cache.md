# Chapter 6: llama_kv_cache

你在一个 8 GB 显存的机器上跑 Qwen3-8B，贴进去一篇 3000 字的文档，按下回车。第一个 token 用了 1.2 秒，后面每个 token 只用了 40 毫秒。

奇怪的地方在这里：生成第 500 个 token 时，模型理论上要"看见"前面 3500 个 token，才能决定下一个词。如果每生成一个 token 都把 3500 个 token 重新过一遍 36 层 Transformer，那第 500 步应该和第 1 步一样慢。但它没有——它稳定地保持 40 毫秒。

省下来的时间，全靠本章的主角 **`llama_kv_cache`**。它把每一步算出来的 Key 和 Value 存起来，下一步直接查表，只算新来的那一个 token。

第 5 章《[llama_batch](05_llama_batch.md)》讲了"这次要处理哪些 token"怎么打包；本章讲这些 token 算完之后，它们的历史怎么被记住。

> 本章的 `path:line` 基于当前仓库快照，行号会随重构漂移，函数名和文件名才是稳定锚点。

## 6.1 为什么是 K/V，不是 Q

先把注意力的公式摆出来（简化版，忽略 scaling 和多头）：

```
attn = softmax(Q · Kᵀ) · V
```

对当前这一个新的 token 来说：

- **Q**（query）是"我想找什么"，它只属于当前这个 token，用完就扔，不需要存。
- **K**（key）是"我是谁、我能被谁找到"，历史 token 的 K 会被后面每一个新 token 反复查询。
- **V**（value）是"如果被找到，我贡献什么内容"，同样会被反复读取。

打个比方：KV cache 像一本**会议记录本**。Q 是你此刻提的问题，问完就过去了；K 是每个人胸前的名牌（"我是财务"、"我是法务"），V 是他们说过的话。新问题进来时，你翻名牌找人、读他们说过的话，而不是把整场会议重开一遍。

所以 `llama_kv_cache` 只存 K 和 V。

## 6.2 它在流水线上的位置

`llama_context` 持有一个 `llama_memory_ptr memory`，见 `src/llama-context.h`。这个 `memory` 的接口定义在 `src/llama-memory.h:104`：

```cpp
struct llama_memory_i {
    virtual llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;
    virtual llama_memory_context_ptr init_full() = 0;
    virtual llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) = 0;
    ...
};
```

注意这里的设计：**KV cache 不是唯一的一种 memory**。Recurrent 模型（Mamba、RWKV）用的是 `llama_memory_recurrent`，混合模型用 `llama_memory_hybrid`。它们都实现同一个 `llama_memory_i` 接口，所以 `llama_context` 不需要知道底下到底是哪种记忆。

`llama_kv_cache` 是这个接口最经典的实现，声明在 `src/llama-kv-cache.h:20`。它的构造函数参数有 16 个（`src/llama-kv-cache.h:99`），扫一眼就知道它要操心什么：

```cpp
llama_kv_cache(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,      // K 存成什么精度
                ggml_type   type_v,      // V 存成什么精度
                     bool   v_trans,     // V 是否转置布局
                     bool   offload,     // 是否放到 GPU
                     bool   unified,     // 多序列共用一段 cell 池
                 uint32_t   kv_size,     // 总容量，单位是 cell
                 uint32_t   n_seq_max,   // 最多几条并发序列
                 uint32_t   n_swa,       // 滑动窗口大小，0 表示不滑
                 ...
```

`kv_size` 通常就等于 `n_ctx`（上下文长度）。这个值在你 `llama_context_default_params()` 里设成 4096 时，就已经决定了后面所有内存分配的规模。

## 6.3 内存长什么样：一层一个张量，里面是一排排格子

不要想成"一个巨大的表"。真实布局是**每层两份张量**：

```
layers[0].k : [n_embd_head_k, n_head_kv, kv_size]
layers[0].v : [n_embd_head_v, n_head_v,  kv_size]
layers[1].k : ...
layers[1].v : ...
```

第三维 `kv_size` 就是**格子数**（cell）。每个格子存一个 token 在某一层、某一个 KV head 上的整个向量。

为什么按层分开而不是堆成一个大张量？因为每层计算时需要的是**那一层的** K/V 视图，如果全堆在一起，每次都要算偏移、做 view，图里多出一堆 reshape 节点。按层分开后，`layers[il].k` 直接就是指针，图构建时零成本。

算一下体积。Qwen3-8B 这类配置：36 层、8 个 KV head（GQA）、head dim 128、K/V 用 f16：

```
每 token 每层的 K+V = 2 × 8 × 128 × 2 字节 = 4096 字节
36 层 → 每 token 约 144 KiB
4096 上下文 → 约 576 MiB
```

这 576 MiB 在 `llama_context` 创建时**一次性分配**，之后不再增长。这个决定后面会详细讨论，它既是 llama.cpp 简单可靠的来源，也是它不够灵活的来源。

## 6.4 三个动作：找格子、写格子、读格子

一次 `llama_decode` 里，KV cache 参与三个动作。核心 API 都在 `src/llama-kv-cache.h` 的 preparation API 段：

```cpp
slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);  // 找位置
void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch); // 占位
ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur,
                    ggml_tensor * k_idxs, int32_t il,
                    const slot_info & sinfo) const;                   // 写
```

**第一步：`prepare`（`src/llama-kv-cache.h:223`）**。它拿到一串 ubatch（第 5 章讲过，一个大 batch 会被切成若干 ubatch），为每一个跑 `find_slot`（`src/llama-kv-cache.h:230`），问一个问题："这批 token 在该序列的上下文里，应该放进哪几个格子？"

**第二步：`apply_ubatch`（`src/llama-kv-cache.h:233`）**。它把格子的占用状态记下来——哪些格子现在归哪个 `seq_id`、存的是哪个 `pos`。这一步只动元数据（`llama_kv_cells`），不动 K/V 数据本身。

**第三步：`cpy_k` / `cpy_v`（`src/llama-kv-cache.h:214`）**。在图里生成一个 `ggml_set_rows` 之类的写操作，把当前算出来的 `k_cur`（形状 `[n_embd_head_k, n_head_k, n_tokens]`）按 `k_idxs` 指定的目标格子散写进去。

读的一侧对应 `get_k` / `get_v`（`src/llama-kv-cache.h:207`）：

```cpp
ggml_tensor * get_k(ggml_context * ctx, int32_t il,
                    uint32_t n_kv, const slot_info & sinfo) const;
```

它返回的是**整个 cache 的一个视图**，形状大致是 `[n_embd_head_k, n_head_k, n_kv]`。这个视图不做任何拷贝——它就是那块显存本身。后续的 flash attention 会直接在这个视图上做矩阵乘。

## 6.5 一次 decode 的完整流程

```mermaid
sequenceDiagram
    participant B as Batch
    participant C as Context
    participant K as KV Cache
    participant G as Graph
    participant S as Scheduler

    B->>C: submit tokens with sequence ids and positions
    C->>K: prepare ubatches and locate free cells
    K-->>C: slot info for every ubatch
    C->>G: build graph that reads cache and writes new rows
    G->>S: compute attention over stored cells
    S-->>C: logits for the requested output rows
    C->>K: apply ubatch and mark the cells as occupied
```

这张图里有两个容易忽略的细节。

**细节一：读和写发生在同一次图计算里。** 新 token 的 K/V 先被写进 cache，然后 flash attention 在包含新 token 的**完整视图**上做注意力。这就是为什么 `cpy_k` 和 `get_k` 都接受同一个 `il`——它们操作的是同一块显存。

**细节二：`apply_ubatch` 在计算之后。** 如果图计算失败（比如显存不够、用户 abort），格子还没被标记占用，状态是一致的。这个"先算后提交"的顺序，和数据库事务是一个思路。

图那一侧怎么接上？看 `src/models/llama.cpp:119`：

```cpp
inp_attn_type * inp_attn = nullptr;
if constexpr (embed) {
    inp_attn = build_attn_inp_no_cache();
} else {
    inp_attn = build_attn_inp_kv();   // ← decode 走这条
}
```

`build_attn_inp_kv()` 产出的对象是 `llm_graph_input_attn_kv`，它带着 `self_k_idxs` / `self_v_idxs`（这次要写哪些格子）和 `self_attn_mask`（哪些格子可见）。最后在 `src/models/llama.cpp:156` 交给 `build_attn`：

```cpp
cur = build_attn(inp_attn,
        model.layers[il].wo, model.layers[il].wo_b,
        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
```

`build_attn` 内部看到 `inp_attn` 是带 cache 的类型，就会走 `get_k` / `get_v` / `cpy_k` / `cpy_v` 那条路径。具体怎么把这些拼成一张图，是第 7 章《[llm_graph_context](07_llm_graph_context.md)》的内容。

## 6.6 前缀复用：为什么第一条消息慢，第二条快

你在同一个对话里问第二句话，它不会从零开始。因为上一次的 prompt 的 K/V 还在 cache 里。

怎么找到这批 token 能放进去的位置？`find_slot` 干的就是这件事。它从每个 stream 的 `v_heads`（一个游标）开始扫描格子表，找一段长度为 `n_tokens` 的连续空位。如果新 prompt 的前 200 个 token 和上次完全相同，它们的 K/V 已经在正确的位置上了——更准确地说，`llama-server` 会先做一次公共前缀匹配，把重复部分从 batch 里剔除，只喂"新增的那部分"。

这就是为什么 llama.cpp 在长对话里第二条消息的首 token 延迟（TTFT）会显著低于第一条。

也解释了那个坑：如果你 echo 了一句"请重新开始"，把序列 `seq_rm` 掉，cache 里那段就作废了，下次同样的前缀要重算。

## 6.7 多序列：cell 池子怎么分

`llama-server` 同时处理 4 个用户请求，就是 4 条 `llama_seq_id`。它们共享同一个 `kv_size` 的 cell 池。

两种策略，由构造函数的 `unified` 参数决定：

- **unified = false（旧式）**：把 `kv_size` 平均切成 `n_seq_max` 份，每条序列一块固定区域（一个 "stream"）。互不干扰，但如果只有一条序列在跑，它只能用 1/4 的空间，浪费严重。
- **unified = true（默认）**：所有序列共用一个池子，`find_slot` 动态分配。一条序列能吃掉全部容量，代价是会出现碎片——某条序列释放了中间的格子，但另一个长 prompt 要的连续区间跨不过去。

碎片问题怎么缓解？`find_slot` 有一个 `cont` 参数（`src/llama-kv-cache.h:230` 的签名里）：要求连续时必须连续，不要求时可以把一个 ubatch 拆到多段不连续的格子里——因为写操作是 `set_rows`，本来就是散写。

## 6.8 SWA：当模型只看最近 N 个 token

Gemma 2/3、GPT-OSS 这类模型用了**滑动窗口注意力**（Sliding Window Attention）：第 i 层（或其中一部分层）只关心最近 `n_swa` 个 token。旧的 K/V 会被直接丢弃。

如果给这些层也分配满 `n_ctx` 的 cache，就白白浪费显存。`llama_kv_cache_iswa` 解决这个问题，它把模型层分成两拨：

```cpp
const layer_filter_cb filter_base = [&](int32_t il) {
    if (filter && !filter(il)) { return false; }
    return !model.hparams.is_swa(il);      // 全注意力层
};
const layer_filter_cb filter_swa = [&](int32_t il) {
    if (filter && !filter(il)) { return false; }
    return  model.hparams.is_swa(il);      // 滑窗层
};
```

这段在 `src/llama-kv-cache-iswa.cpp:53` 附近。然后它建**两个** `llama_kv_cache`：一个全尺寸（`kv_base`，`src/llama-kv-cache-iswa.cpp:95`），一个 SWA 尺寸（`kv_swa`，`src/llama-kv-cache-iswa.cpp:102`）。

SWA 那个的容量公式很能说明问题（`src/llama-kv-cache-iswa.cpp:73`）：

```cpp
uint32_t size_swa = GGML_PAD(
    std::min(size_base, hparams.n_swa*(unified ? n_seq_max : 1) + n_ubatch),
    256);
```

`n_swa × n_seq_max` 保证每条序列都有自己完整的窗口，`+ n_ubatch` 是给当前正在写入的这批 token 留余量，`GGML_PAD(..., 256)` 是性能考虑（对齐到 256 让 GPU kernel 更好写）。

假设 `n_swa = 4096`、`n_ctx = 32768`、32 层里 24 层是 SWA，那 SWA cache 只要 1/8 的大小，省下来的显存相当可观。

注意它复用了 `llama_memory_i` 接口：`llama_kv_cache_iswa` 本身也是一个 `llama_memory_i`，对 `llama_context` 来说它就是"一个 memory"，透明地把操作转发给两个子 cache。`state_write` / `seq_rm` 之类的方法都要两边各做一次（`src/llama-kv-cache-iswa.cpp` 里那些一一对应的转发函数）。

## 6.9 状态保存：把记忆写成文件

`llama-server` 的 `--slot-save-path` 可以把一条序列的 KV cache 存成文件，下次直接加载。这就是 `state_write` / `state_read`：

```cpp
void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1,
                 llama_state_seq_flags flags = 0) const override;
void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1,
                 llama_state_seq_flags flags = 0) override;
```

关键在于：它不存整个 `kv_size` 大小的张量，只存**这条序列真正占用的格子**。实现里先算出一个 `cell_ranges_t`（一串 `[from, to)` 区间），然后只把这些区间里的字节写出去。加载时反向操作：`find_slot` 找到空位，把字节散写回去。

`seq_id = -1` 表示存整个 cache（所有序列）。这个对称的分支让"存一条"和"存全部"共用同一套代码。

## 6.10 精度取舍：K/V 也能量化

`type_k` / `type_v` 这两个参数让你用 `Q8_0`、`Q4_0` 甚至 `Q4_1` 存 K/V。512 MiB 的 f16 cache 换成 `Q8_0` 大约 256 MiB，换成 `Q4_0` 大约 128 MiB。

社区经验是：**K 比 V 敏感**。把 V 压到 `Q4_0` 通常看不出差别，但 K 压到 `Q4_0` 在长上下文上会明显掉分——因为 K 参与 softmax 的打分，量化误差会被指数放大；V 只是加权求和，误差被平均掉了。

llama.cpp 里的一个常见配置是 `-ctk q8_0 -ctv q4_0`。

## 设计取舍

**一次性预分配 vs 动态增长。** llama.cpp 选择在 `llama_context` 创建时把整个 `kv_size` 的 buffer 分配好，永不 realloc。好处巨大：地址稳定，CUDA graph 可以捕获整个 decode 图（第 8 章《[ggml_backend_t](08_ggml_backend_t.md)》会讲），不需要每次重捕获；坏处也很明显——`n_ctx = 32768` 但你只聊了 100 个 token 时，那 32K 的显存也照样占着。vLLM 的 PagedAttention 走的是另一条路：按 block 动态分配，几乎零浪费，代价是引入页表、地址不连续、CUDA graph 捕获变复杂。这是"简单快"和"省显存"之间的经典二选一。

**cell 粒度而不是 token 粒度。** cell 是固定大小的格子，每个格子就是一条 K/V 向量。这让 `seq_rm`、`seq_cp`、`seq_div` 这些序列操作变成纯粹的表操作——改元数据就行，不用搬数据。代价是碎片：一个长 prompt 要 300 个连续格子，池子里有 400 个空格子但被切成两段 200，`cont = true` 时就得等别人释放。

**`prepare` / `apply` 两阶段。** 这是为了支持"切 batch"。一个大 batch 可能被切成 5 个 ubatch，如果第一个 ubatch 能放下、第三个放不下，整个请求就要回退。两阶段设计让"占位"和"提交"分离，失败时状态干净。代价是每个 ubatch 都要多存一份 `slot_info`，在大 batch 下有一点内存和 CPU 开销。

**SWA 用两个独立 cache 而不是一个。** 一个 cache 里混着两种容量，`find_slot` 逻辑会变得复杂。分开后每个 cache 的代码路径完全一致，只是尺寸不同。代价是 SWA 层的 token 位置要在两边各维护一份，`seq_add` / `seq_div` 之类的操作要双写；`get_can_shift` 也因此要求两边容量相等，否则直接返回 false。

**高并发下的表现。** 当 `n_seq_max = 16`、每条序列都在写长 prompt 时，`find_slot` 的 O(kv_size) 扫描会成为热点（尽管有 `v_heads` 游标加速）。更严重的是碎片：16 条序列交错释放/申请，连续区间会碎得很厉害。这就是为什么 `llama-server` 在高压下会把 batch 切得更细——`init_batch` 会先试 `split_simple`，失败再试 `split_equal`，就是为了绕开碎片。

## 面试视角

**Q1：KV cache 到底省了什么？省了多少？**

答：省的是历史 token 的 K/V 投影计算，以及随之而来的注意力量。prefill 阶段处理 n 个 token 是 O(n²) 的注意力，decode 阶段每步只算新 token 的 Q/K/V，注意力变成 O(n)。所以生成第 k 个 token 时，无 cache 要 O(k²)，有 cache 只要 O(k)。第二个数字：Qwen3-8B 配置下每 token 约 144 KiB 的 cache，4096 上下文约 576 MiB。边界：cache 只省计算，不省显存——它是拿显存换算力；而且它依赖"前缀不变"，一旦 `seq_rm` 或位置重排，这段记忆就作废。

> 常见错误：只说"省了 K/V 的计算"，忘了注意力矩�阵本身的规模从 O(n²) 降到 O(n)，那才是大头。

**Q2：为什么 Q 不缓存，K 和 V 要缓存？**

答：Q 是当前 token 的"提问"，下一个 token 有它自己的 Q，旧 Q 永远不会再被用到。K 是历史 token 的"名牌"，后续每一个新 token 都要跟它做点积；V 是历史 token 的"内容"，被 softmax 权重加权求和。这两个都要被反复读取。数字上，GQA 下 K/V 的 head 数（8）远小于 Q 的 head 数（32），所以缓存 K/V 的开销本来就不大。

> 常见错误：把"K 和 V 是对称的"当作理所当然，忽略两者量化敏感度不同（K 参与 softmax，误差被指数放大）。

**Q3：多序列并发时，KV cache 怎么分配？会有什么问题？**

答：llama.cpp 有两种模式。非 unified 是"平均切块"，每条 `seq_id` 一块固定区域，简单但利用率低；unified 是"共享池 + 动态找位"，`find_slot` 从游标开始扫一段足够长的连续空地。问题是碎片：交错释放会产生大量短碎段，长 prompt 找不到连续区间。缓解手段是允许非连续（`cont = false`，用散写代替连续写）和把 batch 切细。

> 常见错误：以为可以像 vLLM 那样按需增长。llama.cpp 是预分配的，`kv_size` 在 context 创建时就定死，超了直接失败。

**Q4：什么情况下 KV cache 会失效，要重算？**

答：四种。一，`seq_rm(seq_id, p0, p1)` 删掉一段，之后的位置全错。二，`seq_div` 压缩位置（把 pos 除以 d），cache 里的 rope 编码要跟着重算，这是 `build_graph_shift` 那条路径。三，`seq_cp` 复制序列后，两条序列的格子不能共享写权限，得真复制。四，位置重排（比如把某条消息插到前面），K 里的 rope 相位就错了，必须重算。

> 常见错误：以为"cache 命中了就绝对正确"。它命中的前提是 token id 序列 **和** 位置序列都完全一致。

**Q5：K/V cache 量化为什么 K 更敏感？**

答：注意力分数是 `Q · Kᵀ / √d`，然后过 softmax。K 上一点量化误差，会在点积里被乘上 Q 的模长，再进指数函数——指数对输入的扰动极其敏感，错了 0.1 就可能让某个 token 的权重从 5% 变成 15%。V 只是加权求和的系数，误差被平均掉了。所以常见配置是 K 用 `Q8_0`、V 用 `Q4_0`。

> 常见错误：一刀切说"量化都会掉点"。实际上 V 压到 4 bit 在多数任务上几乎无损，K 压到 4 bit 在长上下文检索类任务上会明显退化。

---

到这里，你已经知道历史 token 的 K/V 存在哪、怎么被找到、怎么被读出来。但还有一个问题没回答：这些 K/V 视图、mask、位置索引，是**谁**把它们拼成一张可以交给 GPU 的计算图的？`build_attn` 里面到底发生了什么？

下一章《[llm_graph_context](07_llm_graph_context.md)》会拆开这台"图的装配线"。