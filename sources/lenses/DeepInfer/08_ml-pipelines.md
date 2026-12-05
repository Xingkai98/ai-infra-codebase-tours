# 数据与 ML Pipeline — DeepInfer

> Lens：`ch14-ml-pipelines` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：22 个（deepinfer/model_executor/layers/tilelang_ops/asc/kv_quant.py, deepinfer/model_executor/layers/tilelang_ops/asc/load_paged_kv_cache.py, deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py, deepinfer/model_executor/layers/tilelang_ops/cuda/load_paged_kv_cache.py, deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py, deepinfer/model_executor/layers/tilelang_ops/load_paged_kv_cache.py, deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py, deepinfer/model_config_loader.py…）

## 1. Ask the LLM to map the six stages

> 产品视角：用户给一段文本，系统先切成 token，Transformer 读上下文并预测下一个 token，采样器反复选 token，最后再把 token 变回文本。下面只画这条主线；分页 KV cache、量化、索引搬运是让长上下文跑得快的“传菜带”。

记法：`Q=total_q`，`K=total_k`，`V=vocab_size`，`B=block_size`，`P=num_blocks`，`H=num_heads`，`D=head_dim`，`S=num_segments`。  
代码里的最终产物是 `SamplerOutput` 里的 token id / logprob，不是人类可读文本。

| # | Stage | In → Out | Net or glue | What the team picked |
|---|---|---|---|---|
| 1 | Input loading：请求文本进入系统 | `prompt bytes → input_ids [Q] int32 + positions [Q] int32` | GLUE | 文本先由外部 tokenizer 变成 token id；本切片没有 tokenizer 源码，入口从 `InputMetadata` / `SamplerInputs` 开始。 |
| 2 | Preprocessing：批处理、分页 KV cache 准备 | `token ids [Q] + slot_mapping [n] int32 + load_segments [S,4] int32 → InputMetadata + paged KV cache [P,B,1,288/528] uint8 + kv_index [Q,topk] int32` | GLUE | 把 FP8/FP4 量化、scale 和分页搬运写成 TileLang kernel；main cache 用每 token `[data|scale]` 交错布局，而不是展开成稠密 bf16 再算。 |
| 3 | Encoder / model body：自回归 Transformer 的注意力切片 | `q [Q,H,D] bf16 + KV（prefill: [K,1,D] bf16；decode: paged cache [P,B,1,288/528] uint8）+ kv_index [Q,topk] int32 → attn_out [Q,H,D_v] bf16` | THE NEURAL NET | 用稀疏 MLA / FlashMLA，V4.1 直接读 paged FP8/FP4 KV cache；不是 dense attention，也不是先反量化成完整 bf16 cache。 |
| 4 | Decoder / head：LM head 产出 logits | `hidden_states [Q,hidden] bf16 → logits [Q,V] fp32` | THE NEURAL NET | `get_logits` 用 `bf16_gemm_nt` 算全词表 logits；可选 `force_topk` 只保留 top-k 空间，减少采样计算。 |
| 5 | Decoding strategy：采样循环与投机验证 | `logits [Q,V] fp32 + temperature/top_p/top_k/seeds → sampled_token_ids [Q] int32（+ logprobs / accept 结果）` | GLUE | `fused_sample` 做 temperature、top-k/top-p、log-softmax 和采样；MTP 投机 token 走接受/拒绝规则，拒绝时按 residual probability 重采样，而不是 beam search。 |
| 6 | Tokenizer / label map：token id 映射回文本 | `sampled_token_ids [Q] int32 → text bytes` | GLUE（缺失） | 本切片没有 detokenizer；`SamplerOutput` 只交 token id，可读文本映射在仓库外或未给出，因此这里明确标为缺失。 |

**旁路，不计入输入流**：`model_config_loader.load_model_config` 读 HF `config.json`；`model_loader.get_model` / `load_hf_checkpoint` 在 meta 设备建模型并加载权重，`checkpoint_load_watchdog` 管加载超时。权重是侧边装载的 checkpoint，不是用户输入经过的一站。

**KV cache 管道说明**：`store_kv_cache_tl`、`load_paged_kv_cache_tl`、`kv_quant.py`、`get_kv_index.py`、`kv_index_cat.py` 支撑第 2–3 行；布局定义在 `cache_common.py` 的 `V41_FORMAT`（FP8，528 B/token）和 `V41_FP4_FORMAT`（FP4，288 B/token）。

## 2. Open each stage and read the code inside it

下面按槽位卡片写；源码里没有完整 tokenizer，也没有完整 Transformer 层，我按能读到的阶段落卡并标出缺席槽位。

**Card 1（输入加载）：`deepinfer/model_executor/layers/tilelang_ops/asc/load_paged_kv_cache.py` 用 `load_segments` 把分页 KV cache 拉成连续 token 行，`-1` 页补零。**
用户看不到这一步，但模型每读一段历史 KV，都是它把“书架上的一页”取下来。输入是 `[num_segments,4] int32`，每行 `[src_block_id, src_begin, src_end, dst_offset]`；`src_block_id == -1` 写零，输出是 `[total_k, output_dim]` 的 BF16 或量化值/scale。Ascend 分支限制 `index_batch_size in (1,4)`，且只有 index cache 且 `block_size in (32,64)` 才允许 4；CUDA 分支用 `token_tile=min(block_size,8/32)` 控制每次搬多少 token。Python wrapper 在 NPU 上对 `total_k >= 16384` 且 mostly full pages 启用 `index_batch_size=4`。文件指针：`asc/load_paged_kv_cache.py:L25-L39`（断言）、`L73-L80`（strides）、`cuda/load_paged_kv_cache.py:L24-L33`、`load_paged_kv_cache.py:L89-L94`。

**Card 2（预处理）：`.../asc/kv_quant.py` 与 `.../asc/store_kv_cache.py` 把 BF16 KV 量化成 FP8/FP4，主缓存一行同时写 value 和 scale。**
上一张卡只把 KV 页搬到连续内存，这张卡再把它们压成更省空间的低比特表示：输入 `kv [n, layout.num_elements] bf16` 和 `slot_mapping [n] int32`，输出 `cache [num_blocks, block_size, 1, bytes_per_token] uint8`，`slot == -1` 的 token 直接跳过。V41 的 FP8 格式是 512 个元素、每 32 个共享一个 `ue8m0` scale，约 528 B/token；FP4 格式是 512 个元素、每 16 个共享一个 `e4m3` scale，约 288 B/token，定义在 `cache_common.py:L101-L120`。`make_kv_quant_impl` 只接受 `group_size in (16,32)` 和 `sf_format in ("ue8m0","e4m3")`，且 FP4+e4m3 必须 group16（`asc/kv_quant.py:L100-L103`）；`quantize_value` 在 L153-L174 做乘 inverse、饱和和 FP4 sticky-bit 打包。`store_kv_cache` 会按 `tokens_per_tile`、`rows_per_step` 和 UB 容量选 tile，主缓存 records 连续写 `[data | scale]`，index cache 仍按页内 data/SF 分区（`asc/store_kv_cache.py:L52-L122`）。这些格式常量不是训练权重，但 attention 读 cache 时必须和写入时完全一致，改错不会报错，只会读出一堆“看起来像数”的噪声。

**Card 3（编码器）：`.../layers/attention_backend.py` 直接依赖 `flash_mla` 的稀疏 MLA，头数只接受 64 或 128。**
KV 已经就位，接下来这张卡才真正做注意力计算，把 query 和历史 KV 压成上下文摘要。输入 `query [total_q, num_heads_q, head_dim]` 和 `kv_a_with_mqa [total_k, 1, head_dim]`，输出 `[total_q, num_heads_q, head_dim_v]` 和 `lse [total_q, num_heads_q]`。如果头数不在 `FLASH_MLA_HEAD_CHOICES=(64,128)`，`_pad_attention_heads` 会补零到下一个允许值，算完再切回原头数（L5-L19）。prefill 走 `prefill_attn_varlen_sparse`（L20-L53），decode 走 `decode_mla_mqa_sparse`（L54-L130），都吃稀疏 `indices` 和调用方传入的 `softmax_scale`。源码里能看到的编码器只是 attention 后端，不包含完整 Transformer 层；所以这张卡只负责“读哪些 KV、怎么加权求和”，不负责生成下一层 hidden state。

**Card 4（解码器/输出头）：`sampler_utils.py` 用一次 BF16 GEMM 把 hidden states 投成词表 logits，`_PROMPT_LOGPROB_CHUNK_SIZE=8192` 控制分块。**
注意力给出上下文向量后，输出头把它变成词表里每个 token 的分数。输入 `hidden_states [total_q, hidden_size]` 和 `embedding [vocab_size, hidden_size]`，输出 `logits [total_q, vocab_size]` float32；`get_logits` L21-L29 用 `bf16_gemm_nt` 做 GEMM，并断言最后一维等于 `vocab_size`。`compute_prompt_logprobs` L85-L117 按 8192 行一块算，避免一次把整个 prompt 的 logits 都留在显存里。这张卡只产出打分，不决定采样；真正的 token 选择在后面的解码策略卡。

**缺席槽位（Card 5，tokenizer/label map）：源码里没有 tokenizer 实现。** 词表契约只以 `vocab_size` 和 `embedding` 矩阵出现在 `sampler.py:L74-L90` 与 `sampler_utils.py:L21-L29`；也就是说这条 pipeline 假设上游已经给 token id，字节到 id 的转换不在本次源码里。

**Card 6（检查点）：`model_loader.py` 从 HF 目录加载权重，30 分钟 watchdog 超时直接 `os.abort()`。**
在跑这些计算之前，权重必须先从磁盘进到设备；这是横切前置条件，不参与 tensor 形状变换。用户给的是 HF 模型目录：`load_model_config` 读 `config.json` 并要求存在 `vl_aligner`（`model_config_loader.py:L9-L20`），`get_model` 在 `torch.device("cuda")` 下构建并断言所有参数都在 CUDA（`model_loader.py:L72-L88`）。`build_model_on_meta` L131 先在 meta 设备上搭参数容器，`load_hf_checkpoint` L141-L156 用 `HFCoverage` 校验 missing/shape，再在 `checkpoint_load_watchdog(timeout=30*60)` 里加载权重。关键常量是 `30*60` 秒超时（L50），以及 `assert "vl_aligner"` 和 `p.is_cuda`；这些条件不满足会直接失败，不会静默降级。

**Card 7（解码策略）：`sampler.py` 把 logits 变成 token，支持 top-k/top-p、黑名单、结构化输出 mask 和 MTP 投机验证。**
有了 logits 之后，最后一步才是决定输出哪个 token，以及要不要接受草稿 token。输入 `logits [total_q, vocab_size]` 和每个请求的 sampling 参数，输出 `SamplerOutput`，里面是 sampled/verified/predict token 及 logprob。`Sampler.__init__` L74-L90 读 `DEEPINFER_SAMPLER_FORCE_TOPK`、`DEEPINFER_USE_NEXTN_DECODE` 和 `DEEPINFER_DECODE_TOKEN_BLACKLIST`；`forward` L95 起按 prefill/decode 分流。`process_sampling` L119 起先 `topk`，再 `fused_sample` 做 temperature/top-p/top-k/log-softmax，并在 MTP 路径上用 draft logprob 做 rejection。这些阈值和 mask 是运行时可靠性层，不是权重的一部分；改 `force_topk` 或 blacklist 会直接改变用户看到的输出。

## 3. Trace one clip through the code

对用户来说，决定“下一个词是什么”的并不是一个黑盒步骤，而是一串形状不断变化的数据：一个 BF16 KV 特征行先被压成 FP8+scale 存进 paged cache，再被读回、送进 attention，最后变成词表上的一个 token ID。这里选最常见的一类输入——**一行 KV 特征**（不是图片/音频）：它是每个 token、每个 attention 层都会写进缓存并读出的数据。下面把这一行从原始 BF16 字节追到 caller 拿到的 token ID；更外层的 tokenizer 把 token ID 变成文字，不在本次爬取文件里。

| # | Step | Card | What runs | Where |
|---|---|---|---|---|
| 1 | 把 BF16 KV 行整理成固定宽度 | input | `store_kv_cache` 用 `_flatten_kv` 把输入整理成 `(n, 512)` BF16，一行的原始字节是 `512 × 2 = 1024 B`。 | `deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py:23-30,53-54` |
| 2 | 选缓存格式并准备 store kernel | preprocess | `resolve_kv_cache_layout` 和 `split_kv_cache` 把 V41 FP8 cache 看成 `(num_blocks, block_size, 1, 528)` uint8，一行是 `512 B 数据 + 16 B UE8M0 scale`。 | `deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py:50,62-74` |
| 3 | 按 32 个元素一组求 scale | preprocess | CUDA store kernel 把一行拆成 `groups=16` 组、每组 `32` 个 BF16；`reduce_absmax` 得到 `(16,)` amax，再生成 `(16,)` uint8 scale 和 `(16,)` float32 乘数。 | `deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py:103-124` |
| 4 | 量化并写进 paged cache | preprocess | `T.cast(channel * scale, T.float8_e4m3fn)` 把 `(16,32)` BF16 变成 `(16,32)` FP8；按 `slot_mapping` 写入 `(512,)` FP8 值和 `(16,)` scale，合计 `528 B/行`。 | `deepinfer/model_executor/layers/tilelang_ops/cuda/store_kv_cache.py:125-132` |
| 5 | 从 paged cache 读回并反量化 | preprocess | `load_paged_kv_cache` 分配 `(total_k, 512)` BF16 输出；load kernel 读 `uint8` scale，`reinterpret` 成 FP32 后乘 FP8 值，再 `T.cast(..., T.bfloat16)` 写回 `kv[dst, channel]`。 | `deepinfer/model_executor/layers/tilelang_ops/load_paged_kv_cache.py:70-105`；`deepinfer/model_executor/layers/tilelang_ops/cuda/load_paged_kv_cache.py:101-126` |
| 6 | attention 消费 KV 行 | encoder | `decode_mla_mqa_sparse` 拿 query `(total_q, num_heads, head_dim)` BF16 和 paged key cache，调用 `flash_mla_with_kvcache`，输出 attention `(total_q, num_heads, head_dim_v)` BF16。 | `deepinfer/model_executor/layers/attention_backend.py:72-130` |
| 7 | hidden state 投成词表 logits | decoder/head | `gather` 取出待采样行 `(num_reqs, hidden_size)`，`get_logits` 调 `bf16_gemm_nt` 得到 `(num_reqs, vocab_size)` FP32。 | `deepinfer/model_executor/layers/sampler.py:140-141`；`deepinfer/model_executor/layers/sampler_utils.py:20-28` |
| 8 | 抽一个 token 返回给调用方 | decoding | `process_sampling` 可选 `topk` 到 `(num_reqs, force_topk)`，`fused_sample` 做 temperature/top-p/top-k/log-softmax 和随机采样，返回 `candidate_token_ids` `(num_reqs,)` int32，再由 `SamplerOutput` 交给 caller。 | `deepinfer/model_executor/layers/sampler_utils.py:150-195`；`deepinfer/model_executor/layers/sampler.py:224-232,300-315` |

这条 trace 揭示出 ML pipeline 的核心不是“一个大模型函数”，而是一串有明确数据契约的 stage：`(n,512)` 的 BF16 特征行先变成 `528 B` 的量化缓存记录，再变回 `(total_k,512)` 的 BF16，最后被采样器压成 `(num_reqs,)` 的离散 token ID。每个 hop 都在改变形状、精度或存储位置，而缓存、量化和 kernel 只是把这些边界接起来的“管道”。真正对用户有意义的输出，是最后那一小撮 token ID；前面的所有长张量、scale 和 cache 行，都是为了稳定、便宜地把它们算出来。
