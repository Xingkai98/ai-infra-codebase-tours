# 数据与 ML Pipeline — llama.cpp

> Lens：`ch14-ml-pipelines` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：22 个（src/llama-kv-cache-dsa-iswa.cpp, src/llama-kv-cache-dsa-iswa.h, src/llama-kv-cache-dsa.cpp, src/llama-kv-cache-dsa.h, src/llama-kv-cache-dsv4.h, src/llama-kv-cache-iswa.cpp, src/llama-kv-cache-iswa.h, src/llama-kv-cache-msa.cpp…）

## 1. Ask the LLM to map the six stages

> 先看用户/产品视角：用户发来一条消息，系统先按模型训练时的格式拼提示词，再把提示词切成 token、放进小批，查表变成向量，跑 RWKV 层，最后吐出词表上的分数（logits）；采样器和 detokenizer 再把它变成下一个词和可读文字。**这份片段能坐实到 logits，采样/detokenize 没给实现。**  
> 变量：`T`=token 数，`B`=序列数，`U`=ubatch 数，`E=n_embd`，`V=n_vocab`。

**主线：RWKV/ARWKV 文本生成**

| # | Stage | In → Out | Net or glue | What the team picked |
|---|---|---|---|---|
| 1 | 输入装载 / 聊天模板 | `list[message] → prompt string` | GLUE | 选 `llama-cpp-rwkv-world.jinja` 的 `System/User/Assistant` 模板，而不是通用 ChatML；提示词格式和 RWKV 训练语料绑定。 |
| 2 | 预处理 / tokenize + ubatch 切分 | `prompt string → T×(token_id,pos,seq_id) → U×llama_ubatch` | GLUE | tokenizer 本身不在片段里；可见的团队选择是先 `split_simple`、失败再 `split_equal`，不固定切最大 batch。 |
| 3 | Encoder / RWKV body | `token ids → [E,n_seq_tokens,n_seqs]`（`build_inp_embd`），再经 `n_layer` 层 `[E,T,B] → [E,T,B]` | NEURAL NET | 用 RWKV 的 time-mix/channel-mix 线性注意力，而不是标准 Transformer self-attention + KV cache。 |
| 4 | Decoder/head | `[E,T] → [V,T] logits` | NEURAL NET | `build_lora_mm(model.output, cur)` 直接把隐藏状态投到词表，不在 head 里做 softmax 或 argmax。 |
| 5 | 解码策略 / sampling（片段未展示） | `[V,T] logits → next token id` | GLUE | 模型图只吐 `res->t_logits`，把 greedy/top-p 等采样留给外部 sampler 链，运行时能换策略。 |
| 6 | Tokenizer/label map / detokenize（片段未展示） | `token id(s) → text` | GLUE | 片段里没有 detokenizer；团队把 token 到可读文字的映射留在图外，而不是塞进模型图。 |

**旁路：checkpoint**  
`llama_model_loader` 把 GGUF 文件映射/读成 `tok_embd`、`time_mix_*`、`output` 等张量；这是权重上桌，不是用户输入经过的阶段。

**旁支：KV cache / memory placement**  
`llama_kv_cache_dsa_iswa`、`llama_kv_cache_iswa`、`llama_kv_cache_msa` 做的是 `llama_ubatch → slot_info → K/V cells` 的插槽管理；对 Transformer 模型是 GLUE 阶段，但对上面 RWKV 主线不是必经阶段。团队选择按注意力类型拆多个 cache，而不是一个万能 cache。

**旁支：wavtokenizer-dec**  
`token ids → tok_embd → conv1d/posnet/convnext → audio features`，是音频 token 解码器，输出不是文本，也没有文本采样器。

**底层**  
`ggml/src/ggml-et/et-kernels/src/mul_mat_*` 是第 3/4 行内部矩阵乘的实现，不是新阶段。

## 2. Open each stage and read the code inside it

**Card 1（输入加载/批处理）：`src/llama-kv-cache-iswa.cpp` 的 `init_batch` 先把一次 batch 拆成 ubatch，拆不动就直接失败。**  
用户看到的是“这条请求能不能跑”；这里不解析文本，只接收已经 token 化/嵌入好的 batch。输入是 `llama_batch_allocr` 里的 `n_tokens` 个 token，输出是 `std::vector<llama_ubatch>` 以及 `sinfos_base/sinfos_swa`（DSA 版还多 `sinfos_mla/sinfos_lid`），每个 ubatch 后面会对应一组缓存格子。`unified` 模式先试 `split_simple`，失败再退到 `split_equal`；如果 `balloc.get_n_used() < balloc.get_n_tokens()`，返回 `LLAMA_MEMORY_STATUS_FAILED_PREPARE`，请求被拒绝（`llama-kv-cache-iswa.cpp:115`、`llama-kv-cache-dsa-iswa.cpp:129`）。SWA 缓存强制按 256 对齐（`llama-kv-cache-iswa.cpp:73`、`llama-kv-cache-dsa-iswa.cpp:53`），这是性能常量，不是模型权重的一部分。DSA 版做同样的两段式拆分，保证 full-attention 和 SWA 两半拿到同一批 ubatch。

**Card 2（预处理/缓存落位）：`src/llama-kv-cache-dsa.cpp` 把 indexer 强行改成单 key head，`slot_info` 决定每个 token 写到哪个 cell。**  
这张卡补上了上一张没有的“把 ubatch 映射到具体缓存格子”的能力；原始图像/音频的 resize 或 mean/std 归一化不在这批文件里，这里预处理的是 token→cell 的落位。`llama_kv_cache::prepare()` 返回 `slot_info_vec_t`；每个 `slot_info` 里 `idxs` 是 `std::vector<uint32_t>`，形状可理解为 `[n_stream][n_tokens]` 的 cell 编号（`llama-kv-cache.h:33-42`）。DSA 的 lightning indexer 使用 MQA，代码把 `n_head_kv_arr` 全填成 1，并把 `n_embd_head_k_full` 设为 `indexer_head_size`（`llama-kv-cache-dsa.cpp:45-46`）；如果 `indexer_kpool > 0`，宽度再乘 2 并把 rope pattern 清零（`:50-52`）。MSA 用两份同步 cache，`get_n_pos()` 把位置桶补到 256 的倍数（`llama-kv-cache-msa.cpp:264`）；DSV4 则在 raw/SWA token cache 之外再加 compressed K-only block cache（`llama-kv-cache-dsv4.h:84-88`）。这些常量决定了缓存布局，换掉就必须重新验证对齐和索引，不能当成普通超参。

**Card 3（编码器/主干）：`src/models/rwkv7-base.cpp` 的 time-mix 把序列压成循环状态，硬编码 `-0.606531` 和 `1e-12`。**  
这张卡补上了上一张没有的“把 token 变成上下文向量”的能力；对用户来说，它决定模型能不能记住前文。输入是 `build_inp_embd` 得到的 `(n_embd, n_seq_tokens, n_seqs)` 张量（`src/models/rwkv7.cpp:132`），每层先做 token shift，再

## 3. Trace one clip through the code

对用户来说，输入是一句聊天文本，输出是“下一个 token 的概率分布”；下面选普通文本 prompt 作为代表（这是 llama.cpp 最常见路径；仓库里也有音频 `wavtokenizer` 解码器，但那是专用分支）。这批 `llama_kv_cache_*` 文件是 attention 模型的 plumbing；这里用 RWKV 文本模型追踪 `token → logits`，因为它的图代码在片段里完整可见。`n_tokens` 是 token 数，`n_embd` 是每个 token 的向量宽度，`n_vocab` 是词表大小。

| # | Step | Card | What runs | Where |
|---|---|---|---|---|
| 1 | 套聊天模板，变成一段 prompt | input/preprocess | `messages` 经模板拼成 `User: 你好\n\nAssistant:`；对用户是一句自然语言，对下一层是一串 UTF-8 字节，调用方 tokenizer 再切成 `[n_tokens]` 个整数 token id（tokenizer 不在这些片段里）。 | `models/templates/llama-cpp-rwkv-world.jinja:14` |
| 2 | 从 checkpoint 取 embedding 表并查表 | checkpoints/encoder | `tok_embd` 的形状是 `[n_embd, n_vocab]`；`build_inp_embd(model.tok_embd)` 用每个 token id 取一行，得到 `[n_embd, n_tokens]` 的向量表。 | `src/models/rwkv7.cpp:49,132` |
| 3 | 归一化并整理成 3D | encoder | `build_norm(..., LLM_NORM, 0)` 做 token norm，再 `ggml_reshape_3d` 成 `[n_embd, n_seq_tokens, n_seqs]`；这里把“很多 token”排成“每个序列一段”。 | `src/models/rwkv7.cpp:133,145` |
| 4 | 读上一 token 的状态并拼接 | encoder | `build_rwkv_token_shift_load` 取出旧 `token_shift`，`ggml_concat(att_shift, view(att_norm, n_seq_tokens-1))` 生成 `x_prev`；形状回到 `[n_embd, n_seq_tokens, n_seqs]`，相当于把“前一个 token”接到当前序列前面。 | `src/models/rwkv7.cpp:147,157` |
| 5 | 跑 WKV time-mix 并更新 recurrent state | encoder | `build_rwkv7_time_mix` 算出 `r/w/k/v/a`，reshape 到 `[head_size, head_count, n_tokens]`，调 `ggml_rwkv_wkv7(..., wkv_state)` 得 `[n_embd, n_tokens]` 隐藏状态；同时用 `ggml_cpy` 把新 `wkv_state` 写回 recurrent memory。 | `src/models/rwkv7-base.cpp:29,106,110` |
| 6 | 过 channel mix / FFN 并加残差 | encoder | `build_rwkv7_channel_mix` 做 `relu`、平方、线性门控，再 `ggml_add(cur, ffn_inp)` 加回残差；每个 token 的隐藏向量仍是 `[n_embd, n_tokens]`。 | `src/models/rwkv7.cpp:192`、`src/models/rwkv7-base.cpp:8` |
| 7 | 最终 norm + 输出头，得到词表打分 | decoder/head | `build_norm(output_norm, ..., LLM_NORM, -1)` 得 `[n_embd, n_tokens]`，`build_lora_mm(model.output, cur)` 乘 `[n_embd, n_vocab]` 权重，得到 `[n_vocab, n_tokens]` 的 logits，并赋给 `res->t_logits`。 | `src/models/rwkv7.cpp:202,207,210` |
| 8 | 调用方从 logits 抽下一个 token | decoding | 图在 `res->t_logits = cur` 处把 `[n_vocab, n_tokens]` 交给调用方；sampler 取最后一个位置的 `[n_vocab]` 分布选一个 token id，detokenizer 再变回文字（sampler/detokenizer 不在本片段，属于 caller 边界）。 | `src/models/rwkv7.cpp:210` |

这条 trace 的主线是形状契约：`[n_tokens]` 的整数 token 先变成 `[n_embd, n_tokens]` 的稠密向量，再进入 `[head_size, head_count, n_tokens]` 的 recurrent 计算，最后压成 `[n_vocab, n_tokens]` 的打分表；每一步只改变一个维度，调试时就能在 handoff 上定位问题。权重是 checkpoint 里稳定的 `[n_embd, n_vocab]` 表，运行时状态（`wkv_state`/KV cache）是可变的 plumbing，模型数学只占一小段，大量代码在搬 tensor、切 ubatch、对齐位置和序列。对用户来说，最终只看到 sampler 选出的一个 token，但背后是这些 shape 和 buffer 在流水线上精确交接。
