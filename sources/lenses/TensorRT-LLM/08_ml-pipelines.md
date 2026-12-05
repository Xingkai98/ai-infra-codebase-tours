# 数据与 ML Pipeline — TensorRT-LLM

> Lens：`ch14-ml-pipelines` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：22 个（tensorrt_llm/_torch/kv_cache_compression/triattention/triattention_kernels.py, tensorrt_llm/_torch/modeling_v2/catalog/attention/load_paged_kv_cache_for_mla.py, tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/attention/self_attn_indexer_k_norm_rope_fp8_cache_update.py, tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/attention/self_attn_indexer_q_side_k_cache_fused.py, tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/attention/self_attn_mla_rope_generation_h16_kv512_rope64_page32_mtp2_bf16_fp8.py, tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/attention/self_attn_prefill_mha_kv_gather_mxf8.py, tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/attention/self_attn_prefill_mla_rope_append_fp8q_h16_kv512_rope64_bf16_fp8.py, tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/load_chunked_kv_cache_for_mla.py…）

## 1. Ask the LLM to map the six stages

## 一页图：一次 LLM 请求在 TensorRT-LLM 里怎么走

一句话：这是 **decoder-only LLM 的推理服务管线**，不是训练管线。输入是文本 prompt；真正“神经网络”是 Transformer 的 attention 和 MoE；大量源码是在做 KV cache 的分页、量化、搬运、选择和回退。它**没有独立 encoder**。

主路径粗线：

`prompt bytes → token_ids → position/slot/block_table → 写 paged KV → context/prefill attention + MoE → decode attention（可选 TriAttention 稀疏选择 + 稀疏 KV fetch）+ MoE → logits → 采样/投机接受 → detokenize`

| # | Stage | In → Out | Net or glue | What the team picked |
|---|---|---|---|---|
| 1 | 输入加载 / tokenization | `prompt bytes → token_ids [T]` | GLUE | 把文本切词留在服务层，CUDA 核只吃 `token_ids/position_ids` 数组；不在 GPU pipeline 里做 tokenizer。 |
| 2 | 请求预处理与分页寻址 | `token_ids [T] + seq_lens [B] + block_table [B,NB] → position_ids [T], slot_mapping [T], cu_seqlens [B+1], cos_sin [max_pos,64,2]` | GLUE | 采用显式 paged KV：`KVCacheIndex`/`KVBlockArray` 用 `block_table`、`slot_mapping`、`tokens_per_block=32/64` 把逻辑 token 映射到池页，而不是每请求一条连续 KV。 |
| 3 | 新 token 写 KV cache | `indexer_k BF16 [T,128]` 或 `latent_cache [T,576] BF16` → `k_cache uint8 [num_blocks, block_size, 1, 132]` / FP8 latent `[blocks, block_size, 1, 576]`，并产出 `quant_q_buffer [T,16,576] E4M3` | GLUE | 把 LayerNorm + RoPE + E4M3 量化 + cache scatter 融成一个 CuTe kernel，直接写最终 cache 字节；GLM indexer 走 132B K cache（128 FP8 + ue8m0 scale），MLA 走 576B FP8 latent row。 |
| 4 | context/prefill 的 K/V 取数 | `pool [P,576] u8 + latent_new [T,576] bf16 + block_table → a_k [T_k,576] u8 + sfa_k, a_v [T_k,512] u8 + sfa_v`；chunked MLA 输出 `compressed_kv [N,512], k_pe [N,64]` | THE NEURAL NET | context 也读 MLA latent 行（512 latent + 64 rope），并直接产出 MXF8 的 A operand + e8m0 block scales，不先展开成完整 BF16 K/V。 |
| 5 | decode attention | `q [T,H_q,576] FP8 + paged FP8 latent KV [blocks, block_size, 1, 576] → attn_out [T,H_q,D] BF16` | THE NEURAL NET | decode 用 XQA JIT 的 MLA 专用 kernel（`head_size=576`、`num_q_heads=128`、`num_kv_heads=1`）读 FP8 KV、输出 BF16；线性投机验证路径从 QGMMA 回退 HMMA 以保精度。 |
| 6 | TriAttention 稀疏选择 + 稀疏 KV fetch | `score_scratch + decode_lengths [B] → selection_scores [B, selection_rows, WIDTH]`；`selected [numRows, selectionWidth] → outSlot/inFlightSlot + SparseWorkList` | GLUE | 先按 KV head/层归约分数并在 TP rank 间 max-fold，再只把未命中的历史 unit 从 host 拉进稀疏 cache；不每个 decode step 扫全量 KV。 |
| 7 | MoE 路由 / 专家混合 | `hidden [T,H]（MiniMax 是 6144）→ router_partials [T,npart,E=128] → top-4 expert ids/weights [T,4]` | THE NEURAL NET | 把 router 与 post-norm、o_proj 离线折叠成 hoisted weights（`router_hoist_weights.py`），运行时按 per-CTA job table/blob 取专家权重；128 专家 top-4，route scale 2.0。 |
| 8 | 输出头 / LM head | `hidden [T,H] → logits [T,vocab]` | THE NEURAL NET | 把 LM head 留在未爬取的 modeling 层，保持本段源码只做 attention/MoE/cache 的 kernel 特化；没有把词表投影塞进这些核。 |
| 9 | 解码策略与输出 detokenize | `logits [T,vocab] + draft_tokens → token_ids [B] → text bytes` | GLUE | 投机解码时用 `updateKVBlockArrayDraftTokenLocation2D` 按接受/拒绝回写并 rewind KV，而不是坏猜测后整段重算；detokenize 留在服务层。 |

**没有独立 encoder**：GLM/Kimi/MiniMax 这些是 decoder-only LLM；`prefill/context` 只是 decoder 的一次批量前向，不是 encoder。也没有 label map；输出是 token 词表，最后由服务层 detokenize。

**Checkpoint 在侧边，不是输入阶段**：权重从 checkpoint 加载；`router_hoist_weights.py` 在加载时把 router/post_norm/o_proj 折叠、量化、重排并打包成 blob；`CompileEngine::compile()` 在启动时 JIT 编 XQA kernel。两者都发生在请求流之外。

**缓存搬运旁路**：`CopyEngine::transfer` 在 GPU/HOST/DISK 之间搬 KV；只有 offload/restore 或 sparse miss 时才进入主路径的时间线。`kvCachePartialCopy` 也是块级拷贝工具，不是神经网络层。

## 2. Open each stage and read the code inside it

**Card 1（输入加载）：`load_paged_kv_cache_for_mla.py` 只做 gather，固定 R1 的 512+64 MLA 几何，page 32/64。**
用户请求进来时，系统不是重算历史，而是按 block table 从 paged MLA latent cache（把 KV 缓存切成固定大小页的池子）里把缓存前缀读出来。`LoadPagedKvCacheForMla.__call__` 接收 `num_contexts`、`cu_ctx_kv_lens`、`kv_cache_block_offsets` 和 pool 指针，输出 `compressed_kv [N, kv_lora_rank]` 与 `k_pe [N, qk_rope_head_dim]`；`load_chunked_kv_cache_for_mla.py:15` 的 chunked 版本则按 `cu_ctx_chunked_kv_lens` 把一个 chunk 拼成同样两段，并在 `is_valid` 里拒绝 `chunked_max_seq_len` 短于最长 chunk、或 `num_ctx_cached_tokens` 对不上的调用。硬编码在 `_R1`：`kv_lora_rank=512`、`qk_rope_head_dim=64`、`quant_mode=QM_FP8_KV_CACHE=128`（`load_paged_kv_cache_for_mla.py:15,34`）；page 大小覆盖 32 和 64（同文件 `CELLS`）。`kvCacheIndex.h:34` 用最高位区分 primary/secondary pool，`paged_kv_cache.h:33` 要求 `mTokensPerBlock` 是 2 的幂；`copyEngine.cpp` 的 `CopyEngine::transfer` 再把 KV 在 GPU/HOST/DISK 之间搬，GPU↔Disk 走 pinned-host 两跳。

**Card 2（预处理）：indexer/MLA 的 K 缓存更新把 LayerNorm、RoPE、FP8/MXFP8 量化和 scatter 融成一次 launch。**
这一槽把投影出来的原始 key/query 变成 attention 内核可直接读的字节：indexer-K 从 BF16 `[T,128]` 经过 row LayerNorm、前 64 lane RoPE（旋转位置编码）、e4m3 量化，最后写进 `[num_blocks, block_size, 1, 132]` 的 uint8 cache；MLA generation 则把 Q/K 做 GPT-J RoPE、把 Q 量化、把 latent KV 写入 paged cache，并顺手建 FMHA scale/counter 与 sequence-prefix 元数据。关键常量包括 `_FUSED_CAT_HEAD_DIM=128`（64 PE + 64 NOPE）、`_FUSED_CAT_FP8_MAX=448.0`、`_INDEXER_K_NORM_EPS=1e-6`、`F32_INPUT_PITCH=160`（`self_attn_indexer_k_norm_rope_fp8_cache_update.py:45-60`），以及 MLA 的 `NUM_HEADS=16`、`KV_LORA_RANK=512`、`ROPE_DIM=64`、`TOKENS_PER_BLOCK=32`、`DEFAULT_PREDICTED_TOKENS_PER_SEQ=2`、`DEFAULT_MAX_BLOCKS_PER_SEQ=513`（`self_attn_mla_rope_generation_h16_kv512_rope64_page32_mtp2_bf16_fp8.py:78-93`）。prefill 侧还有 `WORK_GROUPS=153` 的 32-token tile 分解（`self_attn_prefill_mla_rope_append_fp8q_h16_kv512_rope64_bf16_fp8.py:84-99`），以及 MXF8 gather 的 `LAT=576`、`_ROWS_PER_CTA=4`、`_THREADS=288`、`_UNIT_CODE=127`、`_MIN_AMAX=1e-12`（`self_attn_prefill_mha_kv_gather_mxf8.py:62-69`）。`self_attn_indexer_q_side_k_cache_fused.py` 还把 q 侧 RoPE/FP8 pack 和 K 更新放进同一个 grid，减少两次短 kernel 的启动与 PDL 交接开销。改 page size、head dim 或 FP8 max 会直接改变 cache 字节和 attention 读到的数值。

**Card 3（编码器/context attention）：paged FMHA 把 block table 当页表，context MLA 仍走 BF16，FP8 只开 generation。**
这里把 prefill/context attention 当作“编码器”阶段：模型要把整段 prompt 压成每层 hidden states，它按 `Kv_block_array`/`KVBlockArray` 的 `mTokensPerBlockLog2` 把 token 地址拆成 page + offset，再在页内做 causal attention。输入是 `[T, H]` hidden states 加 block table/序列长度，输出仍是 `[T, H]` 的 hidden states 给下一层，不是最终词表 logits。硬约束是 `tokens_per_block` 必须为 2 的幂（`cpp/kernels/fmha_v2/src/fmha/paged_kv_cache.h:33`，`kvCacheUtils.h` 的 `KVBlockArray` 同此约定）；MLA 的 head_size 是 576（512 latent + 64 rope），而 `fp8-mla-kv-cache.md:18-21` 明确 `mFP8GenerationMLA` 只在 SM90/100、且与 `mFP8ContextFMHA` 互斥，所以 context 路径保持 BF16、generation 路径才吃 FP8 KV。

**Card 4（解码器/head）：decode attention 由 XQA JIT 按参数选 QGMMA/HMMA/MLA，MoE router 再把 token 分到 top-4 expert。**
生成阶段每个 token 的 hidden state 先进入 decode attention：`CompileEngine::compile()` 根据 SM、head 数、KV head 数、beam width、tokens per block、数据类型和 RoPE 类型编译一个 XQA kernel，MLA 分支甚至断言 `head_size==576 && num_q_heads==128 && num_kv_heads==1`、Q/KV 都是 E4M3、且 RoPE 已在外层做完（`compileEngine.cpp:116`）。attention 输出继续进 MoE router：`router_hoist_weights.py` 把 router 权重与 post norm、o_proj 折叠，运行时按 `TOP_K=4` 选专家，`H=6144`、`E=128`、`ROUTE_SCALE=2.0`、`EPS=1e-6` 是这一层写死的几何/数值（`router_hoist_weights.py:13-18`）。本切片没有最终 LM head / 词表 logits 的代码，所以“输出 token”这一最后一跳只能标为缺失。

**Card 5（tokenizer/label map）— 本切片缺失。**
没有 tokenizer、vocab、label map 文件；这些文件只处理已经变成 token id 的请求和 KV cache，字节→id、id→字节的契约在外部 Python/服务层。

**Card 6（checkpoints）：权重先折叠再按 MXFP8 128×4 布局打包成每 CTA 的 blob/table。**
训练权重不是原样喂给 kernel：`build_rank` 先 `fold_router` 把 router 与 post norm 折成 `W' = W_r diag(1+g)`，再 `fold_oproj` 用 fp64 累加把 `W'` 与反量化后的 o_proj 折成 `W''`；`build_jobs` 再按 LPT（最大任务优先的装箱）把 expert/列块分配到 CTA，生成 `blob`、`table [grid,maxj,4]` 和 `span [grid,2]`。输入 checkpoint 形状是 `router`、`post_norm`、`o_w_e4m3 [H,Ko]`、`o_sf_u8 [H,Ko/32]`，输出是 kernel 可直接 `cp.async.bulk` 的 packed 权重；`H=6144`、`E=128`、`EMPTY=-2147483648`、`ROUTE_LINE_U64=16`、`RCTR_STRIDE=32` 都在 `router_hoist_weights.py:13-24`。`sf128x4_index` 实现 128×4 swizzle，`check_swizzle_against` 用三字节平面探针验证 vLLM 的 `_swz` 与它互逆（同文件 `:27-52`）。这意味着换 checkpoint 精度或 scale 布局时，必须重新生成 blob，而不是只换一个张量指针。

**Card 7（解码策略）：speculative decoding 用 accepted draft tokens 回写/回退 KV，稀疏选择用 top-k 分数和 work list 决定读哪些页。**
这一层负责“哪些 token/页值得看、草稿 token 被接受后 KV 怎么对齐”：`updateKVBlockArrayDraftTokenLocation2D` 用 `numAcceptedTokens[i] - 1` 算每条序列要保留的 draft 数，并把 accepted indices 写回 block KV（`speculativeDecoding/kvCacheUpdateKernels.h` 的 2D 版本）；`triattention_kernels.py` 先按 decode window 算每行 mean/inv_std，再做 per-KV-head reduce 和 TP max-fold，最后给 top-k 选择器提供分数，`STD_EPSILON=1e-6` 是 z-normalization 的下限（`triattention_kernels.py:15`）。`sparseCacheKernels.h` 的 `SparseResolveArgs` 把选中的 unit ordinal 解析成 cache slot，未命中就生成 compact work list 去 host 取，`kNoSparseSlot=-1` 标记 padding（`sparseCacheKernels.h:28`）。输入是 draft tokens、past KV lengths、selection scores/ordinals，输出是更新后的 KV 位置、选中的 slot 和 hit/miss 统计。

## 3. Trace one clip through the code

## 一个 token 的“体积蜕变”之旅

选择这条 `GLM-5.2` 上下文（预填充）流水线里的**新 token 行**作为代表输入——比如用户提示词里的“你”字，经 tokenizer 变成 id、再经投影层后，得到一个 576 维的 bf16 向量（`c_kv[0:512] | rope(k_pe)[512:576]`）。这是这条流水线最常见的形状：每一个上下文 token 都会经过同一段代码，被**压成 e4m3 字节**，好让后续的 K/V 扩展 GEMM 快速读取。

| # | 步骤 | 卡 | 做了什么 | 在哪 |
|---|---|---|---|---|
| 1 | 一个 token 行进入 kernel | input | 一次上下文步骤有新 token `T=8` 个、缓存 token `C=0` 个；该 token 的 576 维 bf16 行已在 `latent_new` 里就位（每个元素由投影算子产生） | `self_attn_prefill_mha_kv_gather_mxf8.py`（docstring 里的 "new row"，`latent_new` 参数） |
| 2 | CTA 定位到自己那一行 | input | 288 线程的 CTA 分 `_ROWS_PER_CTA=4` 行、每行 72 个 `_VEC=8` 的元素；`work = blockIdx * 4 + row_in_cta = 5`，`if work >= num_cached: t = 5 - 0 = 5` | `glm52_self_attn_prefill_mha_kv_gather_mxf8_kernel` |
| 3 | 把该 token 的 576 个 bf16 值装进寄存器 | preprocess | 按 8 元素一个 chunk（`_VEC=8`）`autovec_copy` 读 `latent_new[5]`，得到 72 个 chunk；每 8 个值进入 `f[0..7]` | 同一 kernel |
| 4 | 求 32 元素块的最大绝对值 | preprocess | 4 条 lane 各负责 8 个值，先用两次 `shuffle_sync_bfly(1, 2)` 合并出整个 32 元素块的 `amax`；每个 32 元素块是一个量化块 | 同一 kernel |
| 5 | 量化到 2 的幂 + e4m3 | preprocess | `scale = max(amax, 1e-12) / 448` 向上取整到 2 的幂（`2^e`，`e` 转成字节 `code`）；每个 bf16 值乘 `1/2^e` 后压成 e4m3 字节，即成对的 `_pack_e4m3x2` | 同一 kernel（`_pack_e4m3x2`） |
| 6 | 把 8 字节写到目标位置 | output | `a_k[dst, 0:576] u8` 每个 chunk 写 8 字节；前 512 个 chunk 再复制一份到 `a_v[dst, 0:512] u8`；每个 32 元素块在 `sfa_k`/`sfa_v` 里按 128x4 swizzle 写一个 `code` 字节 | 同一 kernel（`_sf_offset`） |
| 7 | 下游 K/V 扩展 GEMM 使用 | encoder | `a_k` 乘以 `kv_b_expand_k_mxf8` 的权重得 K；`a_v` 乘以 `kv_b_expand_v512_mxf8` 的权重得 V；K/V 再送到上下文 FMHA 做注意力 | 文件 docstring 里 `kv_b_expand_{k,v512}_mxf8` 的说明 |

### 这条追踪揭示了什么

数值上，这条流水线在 576 维向量这一层做了**面积-精度交换**：先把 bf16 的 1152 字节压成 e4m3 的 576 字节 + 18 个 e8m0 块缩放因子（≈594 字节），把后续 GEMM 的带宽需求砍半；这样处理的代价是每 32 个元素才有一个缩放因子，容差从这里进来，但下游 GEMM 的混合精度累加把它吸收掉。工程上，它把“求 amax → 量化 → 打包 → 写不同布局”全塞进一个 CTA：用 `shuffle_sync_bfly` 代替共享内存归约，用 `stride_order` 决定地址，没有跨 kernel 的中间张量——这正是 ML 流水线里“数据入口先瘦身、到达消费者时再摊开”的典型形状。

**形状变化概要：** `latent_new[t]` bf16 `[576]` → 18 个 32 元素块 → `a_k [T_k, 576] u8` + `sfa_k`（每行 18 个 e8m0 字节） → 下游 GEMM 展开成 `K [T_k, head_dim]`，进入上下文注意力。
