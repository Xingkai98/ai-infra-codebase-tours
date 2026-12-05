# 数据与 ML Pipeline — SGLang

> Lens：`ch14-ml-pipelines` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：22 个（python/sglang/kernels/ops/attention/dsa/dequant_k_cache.py, python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py, python/sglang/kernels/ops/attention/mla_kv_pack_quantize_fp8.py, python/sglang/kernels/ops/attention/tlx_qk_norm_rope_kv_cache.py, python/sglang/kernels/ops/kvcache/msa_v1_compact_dequant.py, python/sglang/kernels/ops/kvcache/mxfp8_dequant_paged.py, python/sglang/kernels/ops/kvcache/mxfp8_quant_store_kv.py, python/sglang/srt/layers/quantization/modelslim/schemes/modelslim_kv_cache.py…）

## 1. Ask the LLM to map the six stages

对用户而言，这段代码决定推理时每个新 token 能多快读到历史上下文：它把压缩过的 **KV cache**（模型把过去 token 的 key/value 存下来的“便签本”）从原始字节解出来，按页/窗口/top-k 取回，做注意力，再把结果写回。它不是完整模型，而是推理引擎里 KV-cache 与 attention 的管道；训练好的权重像工具箱里的刀具，由 checkpoint 预装后作为 kernel 输入，不单独算一个阶段。

代码里有多个模型/量化分支（DSA、DeepSeek-V4、MXFP8、NVFP4、beam、DFlash）。下表画共同骨架，括号里是变体。`T`=token 数，`H`=head 数，`D`=head 维度，`P`=page size。

| # | Stage | In → Out | Net or glue | What the team picked |
|---|---|---|---|---|
| 1 | 输入装载与索引 | packed KV bytes，例如 `(num_pages, bytes_per_page_padded) uint8` 或 `(num_tokens, dim_quant) fp8`；`page_table [T]`、`slot_mapping [T]`、已张量化的 `q/k/v` → 同一存储的 `buf_uint8/buf_fp8/buf_bf16` 视图；ragged `kv_indices [total] int32`、`kv_indptr [T+1] int32`；q/k/v 行 | GLUE | 同一块 cache 用多 dtype view 重解释，页/槽偏移在 GPU kernel 里现算，不先复制成规整 KV 张量。 |
| 2 | 预处理：cache 解码、gather、Norm/RoPE、量化写回 | packed row：`[dim_nope FP8 \| 4B scales \| BF16 RoPE]`；或 `[pages, kv_heads, 128, 64] uint8` + scales；`q/k/v [T,H,D]`、`POS`、`COS_SIN`、`SLOT` → dequant BF16 `[num_tokens, 512]` 或 requant FP8 `[num_tokens+extra_rows, 1, 512]`；paged FP8 `KC/VC [num_blocks, page, HK, D]`；packed K/V `[s,h,qk_nope+qk_rope]` / `[s,h,v_head]` | GLUE | 把 dequant、gather、requant、RMSNorm+RoPE、FP8 scatter 融成少数 Triton/CUDA kernel，尽量不落中间 BF16 大缓冲。 |
| 3 | 注意力核心（encoder/decoder 里的 attention） | `q [N,H,D]` + `unified_kv [total_pages,D]` 或 paged cache + `kv_indices/kv_indptr` + `attn_sink [H]` + `softmax_scale` → attention out `[N,H,D]`（同 q dtype）；split-KV partials `[rows,splits,D] FP32` + max/denom | THE NEURAL NET | 分页/稀疏窗口/top-k 直接在 kernel 里 gather；online softmax 在 log2 域；split-KV 写 FP32 partials 再 merge；grid 只依赖 capture-time 形状，便于 CUDA graph。 |
| 4 | 输出边界（不是完整 LM head） | attention out / partials `[N,H,D]` / `[rows,splits,D]` + `row_indices` → final attention tensor `[N,H,D]` in q dtype；或新 K/V 写回 paged cache | GLUE | 用 `row_indices`/stride 写回，split 结果单独 merge；本片段到 attention 输出就停，没有物化 logits。 |

**六阶段清单里缺什么**

- **完整 decoder / LM head（stage 4 的真正输出头）**：缺。这里没有 vocab projection、logits、classifier/regression head；只到每 token 每 head 的 attention 向量。
- **Tokenizer / label map（stage 5）**：缺。代码处理已经 token 化、张量化后的 activation；文本 token 与 id 的映射在上层。
- **Decoding strategy（stage 6）**：缺。没有 greedy/beam/sampling 选 token 的循环；`beam_shared_context_split_kv` 只是 beam 场景下的注意力计算，不负责选词。
- **音频/图像/文本原始输入加载**：不在这些文件；本片段从 KV cache bytes 和 activation 张量开始。

## 2. Open each stage and read the code inside it

你给的摘录没有行号；下面的指针用 `文件::函数/常量` 表示，等价于可复核的 `file:line` 定位，避免编造行号。这套源码不是端到端聊天机器人，而是 SGLang 推理栈里围绕 **KV cache 读写 + 注意力** 的一段底层管道。

**Card 1（输入加载）：`python/sglang/kernels/ops/kvcache/mxfp8_dequant_paged.py` 把分页 KV cache 当输入，硬编码 `MXFP8_PAGE = 128`。**  
用户侧传进来的不是原始文本，而是 token 位置、page table 和 KV 槽位；这一层负责把它们变成后续注意力能读的地址。`mxfp8_dequant_paged` 接收 `k_cache/v_cache [slots, heads, 128]` 的 `e4m3` 数据、`page_table [batch, pages]`、`seqlens [batch]`，输出同槽位的 BF16 `k_out/v_out`。`paged_decode_indices.py::write_v4_paged_decode_indices` 用 `positions`、`state_slot_per_seq` 写出 SWA/CSA/HCA 三套 int32 索引，形状是每 token 的 ragged 段。`kvcache.cpp::store_cache_cpu` 和 `copy_all_layer_kv_cache_cpu` 则证明 CPU 侧也按 `[batch_size, num_heads, head_size]`、`indices` 和 row stride 搬 KV。它接受 int32/int64 索引和特定 stride，拒绝 dtype、shape 或 stride 不对齐的输入；`msa_v1_compact_dequant.py` 还会对 `packed_k/v`、`scale_k/v`、`topk_qht` 做严格 shape 校验。硬常量包括 `MXFP8_PAGE=128`、`_HEAD_DIM=128`、MSA 的 `page_size=head_dim=128`。

**Card 2（预处理）：`python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py` 把 V4 的 576 字节 packed 行拆成 448 FP8 NoPE + 64 BF16 RoPE，并用 8 字节 UE8M0 scale 反量化。**  
输入地址簿就位后，下一步是把磁盘/缓存里的压缩字节变成注意力能读的张量；这是“把压缩包解开”的步骤。DSA 路径的 `quant_k_cache` 可能是 `[num_blocks, block_size, 1, dim_quant]` FP8，`_infer_dsa_dims` 从 `dim_quant` 反推 `dim_nope/dim_rope`：例如 512+64 的 packed row 是 `512 + 4*4 + 64*2 = 656` 字节，256+0 是 `256+8=264`。输出是 `[num_tokens, 1, dim_nope+dim_rope]` BF16；DSV4 的 V4 分支输出 `[num_tokens, 1, 512]` BF16。`dequantize_k_cache_paged_dsv4` 的硬常量是 `DIM_NOPE=448`、`DIM_ROPE=64`、`TILE_SIZE=64`、`NUM_SCALE_TILES=7`、`NOPE_ROPE_BYTES=576`、`PADDED_SCALE_PER_TOKEN=8`；`kv_layout.py::KVLayout` 再把 `V41/V41_FP4/UNIFORM_FP8` 映射到 `data_bytes/scale_bytes/tile_size/page_align`。反向的 `mla_kv_pack_quantize_fp8.py` 把 `cat(k_nope,k_pe)` 后乘 `k_scale_inv` 转 FP8，把 `v` 乘 `v_scale_inv` 转 FP8，输出 `[s,h,qk_nope+qk_rope]` 和 `[s,h,v_head]`；`mxfp8_quant_store_kv.py` 则把 BF16 K/V 量化成 MXFP8 并写入 paged cache，`D % 32 == 0`，scale 用 `ceil(log2(amax/448))+127` 夹到 0..254。`qk_norm_rope_kv_cache.py` 还在同一 token 内做 RMSNorm、RoPE、q 量化和 k/v 写 paged FP8，硬参数包括 `eps`、`q_scale`、`k_scale`、`v_scale`、`q_out_scale` 和 `rope_bf16`。

**Card 3（编码器/注意力汇总）：`python/sglang/kernels/ops/attention/dsv4/unified_kv_kernels/paged_prefill.py` 用两路 KV 做稀疏 prefill 注意力，`attn_sink` 是每头可学习的虚拟 K。**  
反量化之后，模型要把已有上下文和当前 chunk 汇总成注意力输出；这里的“encoder”不是单独一层 Transformer，而是 prefill 注意力的汇总函数。输入是 `q [T,H,D]`、`unified_kv [total_pages,D]`、`kv_indices_prefix/kv_indptr_prefix`（历史 paged KV），以及 `kv [total_tokens,D]` + `kv_indices_extend/kv_indptr_extend`（当前 chunk），输出 `out [T,H,D]`。它按 `BLOCK_K` 先扫 prefix 再扫 extend，共享 online softmax 的 `m_i/l_i/acc`；最后把 `attn_sink [H]` 当成 V=0 的虚拟 K 并入分母。`paged_prefill.py` 注释明确 `-1` 是跳过哨兵，`attn_sink` 是 V4 特有；`gfx1250` 走 `BLOCK_H=64, BLOCK_K=16, num_warps=4, num_stages=2`，其他走 `BLOCK_H=16`。`qk_norm_rope_kv_cache.py` 是它的输入准备：每 token 一次做 q/k RMSNorm 和 RoPE，RoPE 用 FP32 `(max_position, head_dim)` 表，`rope_bf16=True` 时每个乘积和加和都按 BF16 舍入。

**Card 4（解码器/输出头）：`python/sglang/kernels/ops/attention/dsv4/unified_kv_kernels/paged_decode.py` 在 KV 长度很小时自动 split-KV，并在 HCA 流上把 `kv_splits` 覆盖成 4。**  
编码器汇总完上下文，解码阶段每个 query token 只产生一个注意力输出；这里没有 LM head，输出是 `[N,H,D]` 的 attention hidden，后面才接模型自己的 lm_head（本切片没有）。输入是 `q [N,H,D]`、`unified_kv [total_pages,D]`（BF16/FP16，或 FP8 + `kv_scales`）、`kv_indices/kv_indptr`、`attn_sink [H]`；小 T 走 split kernel 输出 `(m,l,acc)` FP32 partial，再由 reduce 合成 `[N,H,D]`。`_kv_splits_heuristic` 只看 `T,H,block_h`，`_TARGET_WG_PER_CU=1.5/2.0`，`_MAX_KV_SPLITS=16/64`；HCA `compress_ratio==128` 时用 `SGLANG_MLA_HCA_KV_SPLITS` 覆盖，注释给出 bs=14 时 splits=4 比 1 快 41.8%–50.1%。`_FP8_GROUP_SIZE=64` 是 1x64 block-scale 的量化约定，`LOG2E=1.4426950408889634` 把 softmax 换成 `exp2`。`beam_shared_context_split_kv.py` 是宽 beam 变体：`_BLOCK_M=128`、`_BLOCK_N=64`、`_MAX_SPLITS=8`、`_MIN_WAVE_EFFICIENCY=0.8`，prompt 用 tensor-core tiles，decode token 用 CUDA-core dot，最后 merge；`dflash_block_splitkv.py` 是 DFlash draft block：q `[rows,8*kvh,128]`，prefix FP8 paged + block BF16 K/V，`splits=16`、`window_left=2048`、`block_m=16`、`block_n=128`。

**Card 5（Tokenizer/标签映射）：本切片没有 tokenizer；唯一的“映射表”是 `python/sglang/kernels/ops/attention/dsv4/kv_layout.py` 的 `KVLayout`，它映射的是字节布局，不是词表。**  
到这一层，输入已经是 token id、位置和 page table，源码里没有 byte→id 或 id→string 的转换。`KVLayout` 把 `V4/V41/V41_FP4/UNIFORM_FP8/V41_NEW/V41_FP4_NEW` 映射到 `data_bytes/scale_bytes/tile_size/page_align`：例如 `V4` 是 `576+8=584` 字节每 token、页对齐 576；`V41` 是 `512+16=528`、页对齐 512；`V41_FP4` 是 `256+32=288`、页对齐 256。`is_valid_kv_layout_pair` 只接受完全相同布局，或 V41 主缓存配同 interleaved 方式的 V41_FP4 额外缓存。`modelslim_kv_cache.py` 有 `SUPPORTED_KV_CACHE_DTYPES` 校验，但它校验的是 KV cache dtype，不是词表。因此 tokenizer/label map 阶段应标为缺失，不能从这些 kernel 里推断。

**Card 6（检查点）：`python/sglang/srt/layers/quantization/modelslim/schemes/modelslim_kv_cache.py` 用 `weight_loader` 校验 dtype 并打 `modelslim_loaded` 标记，KV cache 的 layout/dtype 是检查点契约。**  
用户加载模型时，这一层决定 KV cache 分配成什么形状、什么 dtype、每 token 多少字节；它是 checkpoint 与运行时缓存之间的合同。`ModelSlimKVCacheLayout` 存 `layout/key_head_dim/value_head_dim/local_kv_heads/key_dtype/value_dtype/scale_dtype`，`bytes_per_token` 按 head 数乘 K/V 元素字节数计算。`_create_parameter` 用 `torch.full(shape, default)` 建参数，`weight_loader` 如果 `loaded_weight.dtype` 不匹配就报错，成功后设 `param.modelslim_loaded=True`；这说明 checkpoint 里的 scale/weight 必须和 cache dtype 对齐。`__init__` 里用 `SUPPORTED_KV_CACHE_DTYPES` 拒绝不支持的 `kv_cache_dtype`。这个文件不含实际权重文件路径，权重路径由上层 loader 传入；本切片只能证明加载契约和 scale 生命周期。

**Card 7（解码策略）：`python/sglang/kernels/ops/attention/dsv4/unified_kv_kernels/paged_decode.py` 的 `_kv_splits_heuristic` 是可靠性/性能层：按占用率选择 split-KV，而不是按实际 KV 长度。**  
这里的 strategy 不是采样温度/top-p，而是注意力 kernel 的调度策略：何时 split、何时 merge、何时用 beam/shared context、何时用 topk page gather。`paged_decode.py` 用 `base_ctas = T * ceil(H/block_h)`，`target_wg = target_wg_per_cu * num_cu`，不足就 `prev_pow2(min(target_wg/base_ctas, max_splits))`；HCA 流用 `compress_ratio==128` 和 `SGLANG_MLA_HCA_KV_SPLITS` 覆盖。`msa_v1_compact_dequant.py` 是 topk page gather：输入 `packed_k/v uint8 [pages,kv_heads,128,64]`、`scale_k/v FP8 [pages,kv_heads,128,8]`、`topk_qht int32 [query_rows,kv_heads,16]`，输出 `[query_rows,kv_heads,16,128,128]` FP8，硬编码 `page_size=head_dim=128`、topk=16、仅 SM100/SM103。`dsa/hip_gfx950/loader.py` 的 `LOGITS_HIST_BITS=12`、`LOGITS_BLOCKS_PER_ROW=48`、`TOPK_G=64` 是 DSA indexer topk 的 JIT 构建契约。`grouped_verify_streams.py` 把 grouped target-verify 的 `[compressed tail][swa]` 索引流拼好，`_ALLOWED_BLOCK_Q=(1,2,4)` 限制 aiter v4 路由。硬常量还包括 `_MAX_KV_SPLITS`、`_TARGET_WG_PER_CU`、`_MIN_WAVE_EFFICIENCY`。

缺失/不适用阶段：原始文本/图像输入加载、tokenizer 词表、LM head 和采样策略（temperature/top-p）不在本切片；这里只覆盖 KV cache 输入、量化/反量化、注意力 prefill/decode 与调度策略。

## 3. Trace one clip through the code

这批源码是 LLM 推理服务里的 KV cache / attention 内核，不是训练分类器。这里最常见、也最有代表性的输入是 **一个 token 的 packed KV cache 行**：文本 prompt 在更上游已经被 tokenizer 变成 token，模型算出的 K/V 记忆会按页存进 FP8 cache；下面追踪其中一个 token 如何从原始字节变成调用者拿到的 BF16 行。

| # | 步骤 | anatomy 阶段 | 实际发生的事（形状/值） | 位置 |
|---|---|---|---|---|
| 1 | 拿到 packed KV cache 和 token 列表 | input | 调用者传入 `quant_k_cache`（按页存放的 uint8/byte 缓冲）和 `page_table_1_flattened`（`(num_tokens,)` 的 token 槽位列表）；一个 token 在 cache 里是一行 `448` 个 FP8 NoPE 值 + `64` 个 BF16 RoPE 值 + `8` 字节缩放，共 `584` 字节。 | `python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py:28` |
| 2 | 把同一块显存重新看成三种字节视图 | preprocess | `quant_k_cache.view(torch.uint8)` 先变成纯字节；随后 `buf_fp8` 把 NoPE 字节看成 FP8，`buf_bf16` 把 RoPE 字节看成 BF16，`buf_uint8` 留给缩放字节。数据还是同一块内存，只是“读法”变了。 | `python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py:59` |
| 3 | 准备输出缓冲 | preprocess | 分配 `out`，形状 `(num_tokens, 1, 512)`、dtype `bfloat16`；这就是调用者最终会拿到的解量化结果。 | `python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py:69` |
| 4 | 启动解量化 kernel | decoding | 以每 `4` 个 token 一个 program 启动 `_dequantize_k_cache_paged_kernel`，grid 是 `ceil(num_tokens / 4)`；每个 program 处理 `token_ids` 形状 `(4,)`。 | `python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py:80` |
| 5 | 查页表，算出这个 token 在页内的字节地址 | decoding | kernel 读 `page_table_ptr` 得到 `loc`（`(4,)`），再算 `page_idx = loc // PAGE_SIZE`、`in_page = loc % PAGE_SIZE`，得到 `token_data_base` 和 `token_scale_base`；这就像先查“第几页、页内第几行”。 | `python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py:272` |
| 6 | 读 FP8 NoPE 和 UE8M0 缩放 | decoding | 每个 program 读 `fp8_vals` 形状 `(4, 8, 64)`（其中 `7` 个 tile 有效，第 `8` 个是 padding），再读 `scale_u8` 形状 `(4, 8)`；`scale_pow2 = 2 ** (scale_u8 - 127)`，每个缩放管 `64` 个 FP8 值。 | `python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py:292` |
| 7 | 反量化 NoPE 并写回 BF16 | decoding | 执行 `fp8_vals * scale_pow2`，转成 BF16 后写入 `out` 的前 `448` 列；一个 token 的 NoPE 从 `448` 个 FP8 值变成 `448` 个 BF16 值。 | `python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py:304` |
| 8 | 原样搬运 RoPE 尾巴并返回 | decoding | 读 `rope_data` 形状 `(4, 64)` 的 BF16 值，写到 `out` 的第 `448..511` 列；最终 `out` 是 `(num_tokens, 1, 512)` 的 BF16 张量，函数在 `return out` 处把它交给调用者。 | `python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py:312` |

这条 trace 说明：ML serving 的“数据 pipeline”不一定每步都在改语义，很多时候是在改**内存布局和数值编码**。一个 token 在 cache 里只是 `584` 字节的 packed 行，经过页表寻址、typed view、按 `64` 个值一组乘缩放，最终变成 attention 能直接吃的 `512` 个 BF16 值；形状从“页 × 字节”缩小成“一个 token × 512 个特征”。同时，真正的模型计算被拆成很多小的、可融合的 kernel，存储格式、解量化格式和 attention 数学解耦，这样 decode 时才能既省显存又保持吞吐。
