# 数据与 ML Pipeline — TGI

> Lens：`ch14-ml-pipelines` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：22 个（integration-tests/models/test_flash_llama_fp8_kv_cache.py, backends/gaudi/server/text_generation_server/layers/attention/kv_cache.py, integration-tests/models/__snapshots__/test_flash_llama_fp8_kv_cache/test_flash_llama_fp8_kv_cache.json, integration-tests/models/__snapshots__/test_flash_llama_fp8_kv_cache/test_flash_llama_fp8_kv_cache_all_params.json, integration-tests/models/__snapshots__/test_flash_llama_fp8_kv_cache/test_flash_llama_fp8_kv_cache_load.json, server/text_generation_server/layers/attention/kv_cache.py, integration-tests/models/test_compressed_tensors_w8a8_int_dynamic_weight.py, integration-tests/models/__snapshots__/test_compressed_tensors_w8a8_int_dynamic_weight/test_compressed_tensors_w8a8_int_dynamic_weight.json…）

## 1. Ask the LLM to map the six stages

对用户来说，这条 pipeline 是一个“文本进、文本出”的聊天/补全服务：你通过 HTTP 发一句 prompt，后端把文字切成 `token`，用加载好的 LLM 分片先在 GPU 上读完整段 prompt，再一个 token 一个 token 地生成，按温度/top-p 等参数选词，最后把 token 拼回文字并返回 JSON。

小词典：`token` 是文本小片段的整数 id；`logits` 是模型给词表里每个 token 的原始打分；`KV cache` 是已读上下文的缓存，避免每生成一个词都重读整段 prompt；`prefill` 是先把 prompt 一次读进去、填好缓存。  
`B`=批大小（单条请求为 1，`n=4` 的 load 测试为 4），`L`=prompt token 数，`V`=词表大小，`H`=hidden size。  
下表按实际数据流排列；`#6` 是解码循环，逻辑上在 `#4` 出 logits 后、`#5` 反解前反复执行，所以编号顺序和物理执行顺序略有交叉。

旁载 checkpoint（不是 stage）：测试通过 `launcher(...)` 启动时加载 `neuralmagic/Meta-Llama-3-8B-Instruct-FP8-KV`、`danieldk/Qwen2.5-1.5B-Instruct-w8a8-int-dynamic-weight`、`neuralmagic/Llama-3.2-3B-Instruct-quantized.w8a8` 等模型；`KVCache` / `KVScales` 从 `Weights` 里读 `k_scale` / `v_scale`（或 `kv_scale` fallback），这是模型配套资源，不是数据流的一步。

| # | Stage | In → Out | Net or glue | What the team picked |
|---|---|---|---|---|
| 1 | 输入加载 | `HTTP/JSON bytes → prompt str`（chat 时 `messages[] → 模板化请求`） | GLUE | 走 OpenAI 兼容的 `/v1/completions`、`/v1/chat/completions` 和 `InferenceClient`，用户发文本请求拿 JSON；另一队可能用 gRPC、CLI 或批量文件。 |
| 2 | 预处理 / 分词 + 批处理元数据 | `prompt str` 或 `messages[] → input_ids (B,L)`，并生成 `position_ids`、`slots`、`block_tables`、`cache_lengths` | GLUE | 用模型自带 Hugging Face tokenizer（chat 加模板）把文本变 token id，再用 `metadata_kernels.py` 里的 Triton/索引逻辑准备 paged KV 的 block table 和 slot；另一队可能用自定义 tokenizer 或不分页 cache。 |
| 3 | Prompt prefill（编码器合并进 decoder） | `(B,L) token ids + paged KV → 每层 K/V cache + (B,L,H) hidden` | THE NEURAL NET | 用 decoder-only Llama 架构，把 prompt 的“编码”做成一次 prefill 并把 K/V 写入 `KVCache`；测试里还选 `kv_cache_dtype="fp8_e4m3fn"` 和 `num_shard=2`；严格按 checklist 它没有独立 encoder，这里记作合并后的编码阶段。另一队可能用独立 encoder-decoder 或全精度 KV cache。 |
| 4 | Decoder / LM head | prefill 时 `(B,L,H) → (B,L,V)`；生成时 `(B,1,H) → (B,V) logits` | THE NEURAL NET | 用分片的 Transformer decoder + LM head 输出词表打分，权重可走 FP8 KV cache 或 `compressed-tensors` 的 w8a8 量化；另一队可能用 bf16 全精度或不同量化格式。 |
| 6 | 解码策略（选择下一个 token） | `(B,V) logits + 请求参数 → (B,1) next token id / stop` | GLUE | 支持采样式解码：`temperature`、`top_p`、`top_k`、`typical_p`、`repetition_penalty`、`watermark`、`seed`，并用 `max_new_tokens`、`stop_sequences`、EOS 停；另一队可能固定 argmax 或只用 beam search。 |
| 5 | Tokenizer 反解（输出映射） | `token id(s) → 文本片段 / generated_text` | GLUE | 用模型 tokenizer 把 id 解回文字，并在响应里保留每个 token 的 `id/logprob/special/text` 和 `finish_reason`；这里没有分类 `label map`；另一队可能只返回整段字符串或只返回 token id。 |

生成循环可以读成：`#4` 出 logits → `#6` 选下一个 token → `#5` 解成文本 → 把新 token 塞回输入继续 `#4`，直到 `length` 或 `eos_token`。除 `#3`、`#4` 是 THE NEURAL NET，其余都是 GLUE/plumbing。缺少/不适用：没有独立 encoder、没有图像/音频的 resize/spectrogram、没有分类 label map。

## 2. Open each stage and read the code inside it

说明：这份摘录不是完整 TGI 模型实现，而是集成测试、KV cache 和 Triton metadata kernel 的一部分。下面按题目槽位顺序出卡；实际运行时 tokenizer 会早于 attention metadata 预处理，但卡片编号仍按 scaffold。未出卡：**Card 3 Encoder**，因为摘录里的 Llama/Qwen/BLOOM 都是 decoder-only 文本生成模型，没有独立 encoder；KV cache 不是 encoder，它只是解码器的历史缓存。

**Card 1（输入加载）：`integration-tests/models/*.py` 用 `launcher(...)` 把模型 ID 和启动参数写死，并在 240–300 秒健康检查通过后才把 client 交给用例。**
用户能提交三种东西：单段 `generate("What is deep learning?", ...)` 文本、`chat(messages=[{role, content}])` 对话消息、以及 `/v1/completions` 的单条或字符串列表 prompt。输入形状分别是 `str`、`List[Dict[role, content]]`、`List[str]`；输出不是文本，而是已就绪的 `client` 或 HTTP JSON 响应。硬编码入口包括 `num_shard=2`、`kv_cache_dtype="fp8_e4m3fn"`、`quantize="compressed-tensors"`、`disable_grammar_support=False`，模型 ID 如 `neuralmagic/Meta-Llama-3-8B-Instruct-FP8-KV` 和 `danieldk/Qwen2.5-1.5B-Instruct-w8a8-int-dynamic-weight` 也是常量。拒绝路径在 KV cache 层：不支持的 FP8 组合会抛 `ValueError`，例如 HPU 的 `torch.float8_e5m2`、ROCm 的 `float8_e5m2`、IPEX CPU 的 `float8_e4m3fn`（`server/text_generation_server/layers/attention/kv_cache.py:68-84`）。证据见 `test_flash_llama_fp8_kv_cache.py:6-10`、`:23-25`，`test_chat_llama.py:6-7`、`:20-29`，`test_completion_prompts.py:29-36`。

**Card 2（预处理）：`server/text_generation_server/models/metadata_kernels.py` 用 Triton kernel 搬运 block table 并生成 attention 索引，核心布局常量是 `BLOCK_SIZE=256`，复制 next ids 时用 `BLOCK_SIZE=16`。**
在请求被接住之后，这个槽位不碰自然语言，而是把批处理元数据变成 GPU kernel 能直接读的扁平数组。输入是二维 `block_tables`、`input_lengths`/`cache_lengths` 列表或张量；输出是长度 `sum(input_lengths)+sum(cache_lengths)` 的一维 int32 `block_tables_ragged`，或 padded 的 `(batch, stride_block_tables)`，以及一维 `position_ids`/`slot_indices`。`block_tables_to_ragged` 在 L51-96 做 ragged 转换，`prepare_position_slot_ids` 在 L126-142 生成位置和槽位，`copy_next_input_ids_inplace` 在 L99-123 把接受的 token 写回 `all_input_ids`。这些不是模型权重常量，而是 kernel 布局常量：L47、L85、L141、L159 写死 256，L122 写死 16；`has_triton()` 只在 CUDA 上启用（L18-27），否则走 Python 循环 L87-94。改 cache 布局或 block 大小时，这些 kernel 和 `kv_cache.py` 的缓存形状必须一起改，否则索引会错位。

**Card 4（解码器/注意力缓存）：`server/text_generation_server/layers/attention/kv_cache.py` 是 325 行的分页 KV cache 实现，FP8 只认真 `float8_e4m3fn`，缓存形状随 attention 后端切换。**
预处理把索引准备好后，解码器每生成一个 token 都要把当前层的 key/value 写进历史缓存，这个槽位就是那块“历史记忆”。对用户来说，它让长对话不用每步重算全部历史；输入是当前 step 的 `key`/`value` 张量和 `slots` 槽位，输出是更新后的 `key_cache`/`value_cache`，下一步 attention 从这里读。默认分支的缓存形状是 `key_cache: (num_blocks, num_heads, head_size // x, BLOCK_SIZE, x)`、`value_cache: (num_blocks, num_heads, head_size, BLOCK_SIZE)`，其中 `x = BLOCK_SIZE // element_size`（L86-90、L121-133）；flashinfer/flashdecoding 分支用 `(num_blocks, BLOCK_SIZE, num_heads, head_size)`（L92-106）。硬编码约束包括 `BLOCK_SIZE` 来自 globals、FP8 dtype 集合 `{torch.float8_e5m2, torch.float8_e4m3fn}`（L68）、`KVScales` 的 scale 必须是单元素张量（L43-48），以及 HPU 后端直接拒绝 `float8_e5m2`（`backends/gaudi/.../kv_cache.py:51-53`）。`store` 在 L171-240 调 `paged_reshape_and_cache`，CUDA 用 `paged_attention.reshape_and_cache`（L253-267），ROCm 用 `vllm._custom_ops`（L268-284），IPEX 用 `ipex.llm.modules.PagedAttention`（L285-303），HPU 用 `index_copy_` 和 `torch.ops.hpu.cast_to_fp8_v2`（`backends/gaudi/.../kv_cache.py:153-187`）；真正的 transformer 层和 `lm_head` 不在摘录里，所以这张卡只覆盖解码器的缓存基础设施。

**Card 5（Tokenizer/标签映射）：摘录没有 tokenizer 实现，但 `integration-tests/models/__snapshots__/test_flash_llama_fp8_kv_cache/test_flash_llama_fp8_kv_cache.json` 把“文本 ↔ token id”的契约钉死，例如 id `18682` 对应 `" Deep"`、id `6975` 对应 `" learning"`。**
缓存只认识张量，不认识文字；要跨过这个边界，需要 tokenizer 把字节串切成 token 再映射成 id，反过来再把 id 映射回文本。输入是用户 prompt `str` 或 chat message 的 `content`，输出是变长 token id 序列，批处理时再变成 padded `(batch, max_seq_len)` 或 ragged 张量；snapshot 里的 `tokens[].id` 和 `tokens[].text` 就是这条双向映射的落点。硬编码契约在快照里：`test_flash_llama_fp8_kv_cache.json:9-18` 固定了 id `18682`/`6975` 和对应文本，`test_flash_llama_fp8_kv_cache.py:28-33` 又断言生成文本和 `generated_tokens == 10` 必须完全一致。这不是分类器的 label map，而是语言模型的词表；换 tokenizer 或换模型家族，这些 id、logprob 和快照会立刻不匹配。摘录没有 `tokenizer.json` 或 tokenizer 代码，所以这张卡只按快照表现出来的契约出卡。

**Card 6（检查点）：`get_kv_scales` 从权重里按名字取 `{prefix}.k_scale` / `{prefix}.v_scale`，找不到就退回 `{prefix}.kv_scale`，再找不到就用 `1.0`；这是 FP8 KV cache 和训练时量化校准之间的接口。**
tokenizer 定下了 id，缓存定下了布局，接下来要确定这些张量从哪个训练好的文件里来，以及量化 scale 存在哪里。输入是 `Weights` 对象和层前缀 `prefix`，输出是 `KVScales`，它同时保存 GPU tensor 和 CPU float 两套 scale；`KVScales.__post_init__` 要求每个 scale 是单元素张量（`server/.../kv_cache.py:43-48`）。硬编码名字是 `{prefix}.k_scale`、`{prefix}.v_scale`、`{prefix}.kv_scale`，默认 scale 是 `torch.tensor(1.0, dtype=torch.float32)`（L313-323）；HPU 后端同样实现（`backends/gaudi/.../kv_cache.py:190-205`）。集成测试把完整 checkpoint 来源写成 HF 模型 ID，例如 `neuralmagic/Meta-Llama-3-8B-Instruct-FP8-KV`、`neuralmagic/Llama-3.2-3B-Instruct-quantized.w8a8`，并用 `quantize="compressed-tensors"` 指定加载器（`test_flash_llama_fp8_kv_cache.py:7-9`、`test_compressed_tensors_w8a8_int.py:7-9`）。完整权重加载器不在摘录里；这张卡只覆盖 KV scale 这条检查点读取路径，scale 缺失时默认 1.0 等于不缩放，错了会悄悄改变 logits 和生成文本。

**Card 7（解码策略）：测试把可靠性层固定成一组显式参数：`max_new_tokens=10`、`temperature=0.5`、`top_p=0.9`、`top_k=10`、`typical_p=0.9`、`repetition_penalty=1.2`、`seed=0`、`stop_sequences=["test"]`、`watermark=True`；真正的采样器代码不在摘录里。**
最后，模型每步给出下一个 token 的分数，这个槽位决定怎么从分数里挑 token、什么时候停、以及回归测试期望什么输出。输入是 `(batch, vocab_size)` 的 logits/probs 和这些参数，输出是 token 序列、`finish_reason`（`length` 或 `eos_token`）、`generated_tokens`，以及可选的 `tokens[].logprob`。硬编码策略在 `test_flash_llama_fp8_kv_cache.py:42-55`：`repetition_penalty=1.2`、`temperature=0.5`、`top_p=0.9`、`top_k=10`、`truncate=5`、`typical_p=0.9`、`watermark=True`、`seed=0`；负载测试在 `:67-69` 固定 `max_new_tokens=10, n=4`。动态权重量化测试用 `max_new_tokens=1000` 允许模型自然结束（`test_compressed_tensors_w8a8_int_dynamic_weight.py:28-32`），快照里 `finish_reason` 为 `eos_token`、`generated_tokens` 为 76（`.../test_compressed_tensors_w8a8_int_dynamic_weight.json:3-5`）；completion 测试则用 `temperature=0.0` 做确定性输出（`test_completion_prompts.py:31-36`）。摘录没有 beam search、fallback threshold 或 sampler 实现，所以这张卡只描述测试暴露出来的解码契约。

## 3. Trace one clip through the code

## 追踪对象

选文本提示 `"What is deep learning?"` 作为代表输入；这是该服务最主流的输入形态，也是这份裁剪源里测试直接覆盖的路径。用户看到的是“一句问题进、一段续写文本出”，中间其实经历了 `22` 个 UTF-8 字节 → token id → 分页 FP8 KV cache → 10 个生成 token → 一句文本的连续变形。

| # | Step | 阶段（anatomy） | What runs | Where |
|---|---|---|---|---|
| 1 | 用户提交问题 | input | 测试把 `"What is deep learning?"` 作为一条 `str` 请求交给客户端；它是 `22` 个 UTF-8 字节，并附带 `max_new_tokens=10`。 | `integration-tests/models/test_flash_llama_fp8_kv_cache.py:24-26` |
| 2 | 把文字切成 token | preprocess | 服务端在 `generate()` 内部把这条文本编码成 `input_ids (1, L)`（本条提示约为 `L≈5` 个 token）；具体 tokenizer 文件未在这份裁剪源中展开。 | `integration-tests/models/test_flash_llama_fp8_kv_cache.py:24-25` |
| 3 | 选定 FP8 KV cache | checkpoints | 启动参数把模型固定为 `neuralmagic/Meta-Llama-3-8B-Instruct-FP8-KV`、`num_shard=2`、`kv_cache_dtype="fp8_e4m3fn"`；缓存 dtype 变成 `torch.float8_e4m3fn`。 | `integration-tests/models/test_flash_llama_fp8_kv_cache.py:6-10` |
| 4 | 读取 KV 缩放系数 | checkpoints | `get_kv_scales()` 从权重读 `k_scale`/`v_scale`，没有就回退 `1.0`；得到标量 tensor，`KVScales` 再转成 CPU float 供内核使用。 | `server/text_generation_server/layers/attention/kv_cache.py:310-325` 和 `:43-48` |
| 5 | 生成长度到槽位的映射 | preprocess | `prepare_position_slot_ids()` 用 `cache_lengths (1,)`、`cu_seqlen (2,)`、`cu_slots (2,)` 算出 `position_ids (L,)` 和 `slot_indices (L,)`，给每个新 token 指定缓存槽。 | `server/text_generation_server/models/metadata_kernels.py:126-142` |
| 6 | 分配分页 KV 缓存 | encoder | `KVCache.__init__` 按 paged attention 布局分配两块 FP8 cache：K 为 `(num_blocks, num_heads, head_size // x, BLOCK_SIZE, x)`，V 为 `(num_blocks, num_heads, head_size, BLOCK_SIZE)`。 | `server/text_generation_server/layers/attention/kv_cache.py:68-133`（分配在 `:122-133`） |
| 7 | 把新 K/V 压进缓存 | encoder | `KVCache.store()` 收到 `key/value (L, H, D)`、`slots (L,)` 和标量 scales；scale 非 `1.0` 时先 `fp8_quantize`，再以 `kv_cache_dtype="fp8"` 调 `paged_reshape_and_cache` 写入。 | `server/text_generation_server/layers/attention/kv_cache.py:171-198` 和 `:253-267` |
| 8 | 逐 token 解码 | decoding | 每步用缓存注意力产生 `(1, vocab_size)` 的 logits，再采样或取 argmax 成 `(1,)` 的 token id；重复 `10` 次后得到 `10` 个生成 token。 | `integration-tests/models/test_flash_llama_fp8_kv_cache.py:24-26`；`integration-tests/models/__snapshots__/test_flash_llama_fp8_kv_cache/test_flash_llama_fp8_kv_cache.json:5` |
| 9 | token id 拼回文字 | tokenizer/label map | tokenizer 把 `10` 个 id 还原成 `10` 段文本并拼成 `" Deep learning is a subset of machine learning that involves"`，响应里的 `details.generated_tokens` 为 `10`。 | `integration-tests/models/test_flash_llama_fp8_kv_cache.py:28-33`；snapshot `...json:72` |

这条追踪把用户看到的一行字和机器里的张量接了起来：`22` 字节问题先变成 `(1, L)` 的 token id，再在每层注意力里变成 `(L, H, D)` 的 K/V，被压进分页 FP8 KV cache，最后只吐出 `10` 个 token 的 id 和一句文本。真正决定架构的不是最后的字符串，而是中间的缓存契约：`dtype`、`BLOCK_SIZE`、`slots` 和 `scales` 必须一路对齐；任一环形状或精度错了，用户端只会看到答非所问或崩溃。FP8 让缓存更省内存，但把“缩放系数”和“分页元数据”变成了跨模块的隐形接口，这也是数据管道里最容易被低估的 plumbing。
