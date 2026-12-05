# 数据与 ML Pipeline — LMDeploy

> Lens：`ch14-ml-pipelines` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：22 个（src/turbomind/kernels/attention/kv_cache_utils_v2.h, lmdeploy/pytorch/engine/model_agent/kv_connector.py, lmdeploy/pytorch/kernels/ascend/fill_kv_cache.py, lmdeploy/pytorch/kernels/cuda/fill_kv_cache.py, lmdeploy/pytorch/kernels/cuda/flatten_kv_cache.py, lmdeploy/pytorch/kernels/dlinfer/fill_kv_cache.py, lmdeploy/pytorch/weight_loader/model_weight_loader.py, src/turbomind/kernels/attention/quantization.h…）

## 1. Ask the LLM to map the six stages

## 一页地图：LMDeploy / TurboMind 的 LLM 推理管线

用户侧看到的是“文本进、文本出”：输入 prompt，分词后让 Transformer 先并行读完整段（prefill），再逐 token 生成（decode）；为避免每步重算历史，每层注意力的 K/V 被写进分页 KV cache。  
**注意**：这批源码主要覆盖权重加载、KV cache 分配/读写/量化/迁移；完整 tokenizer、Transformer forward、采样循环没有出现在抓取文件中，所以下表把“能证明的”和“未覆盖的”分开写。

```text
raw prompt bytes
  │  [1] 输入加载（未覆盖）
  ▼
prompt / EngineRequest
  │  [2] tokenizer（未覆盖）
  ▼
input_ids [B,S]
  │  [3] prefill Transformer（THE NEURAL NET）
  ├──> K/V states [tokens, kv_heads, head_dim]
  │        │  [4] fill_kv_cache / invokeProcessKV_v2
  │        ▼
  │   paged KV cache [num_blocks, block_size, kv_heads, head_dim]
  ▼
hidden [B,S,H]
  │  [5] 读/整理 cache + [6] decode loop（THE NEURAL NET）
  ▼
logits [B,1,V]
  │  [8] decoding strategy（未覆盖）
  ▼
next_token [B,1] → [7] detokenizer（未覆盖）→ text

侧栏 checkpoint：safetensors/PT shards → ModelWeightLoader / WeightQuantizer → TurboMind runtime
侧栏 cache setup：BlockCacheRequest[] → BlockCachePlan → CacheAllocation → CacheEngine
```

| # | Stage | In → Out | Net or glue | What the team picked |
|---|---|---|---|---|
| 1 | 输入加载 | `raw prompt bytes`（变长）→ `prompt / EngineRequest` | GLUE | 输入读取放在上层 engine/API；`kv_connector.py` 只接收 request metadata，不在缓存层解析文本或文件。 |
| 2 | 预处理 / 分词 | `prompt [B]` → `input_ids [B,S]` + position/RoPE 参数 | GLUE | tokenizer 本身未在这批文件中；能确认的是团队把 RoPE 配置集中到 `RopeConfig` / `init_rope_kernel_param`，而不是散落在 attention kernel 里。 |
| 3 | 编码器 / prefill（decoder-only Transformer） | `input_ids [B,S]` → `hidden [B,S,H]`；每层 `K/V [tokens,kv_heads,head_dim]` | THE NEURAL NET | 采用 TurboMind 的 attention 权重布局，并在 prefill 时通过 `invokeProcessKV_v2` 把 K/V 写进分页缓存，而不是保留一整段连续全序列缓存；forward 本体未抓取。 |
| 4 | KV cache 写入 / 量化 | `K/V states [tokens,kv_heads,head_dim]` → `KCaches/VCaches [num_blocks,block_size,kv_heads,head_dim]`；量化时底层为 `uint8` + scale/zero | GLUE | 用 `BlockOffsets` 页表把 K/V scatter 到 paged cache；`fill_kv_cache` 同时覆盖 FP8、INT4/INT8、TurboQuant，并支持 DCP 分片；页宽/stride 运行期传入，避免为每个上下文长度重编译 Triton。`quantization.h` 的 `ConvertKvCache` / `quant()` 支撑设备端量化。 |
| 5 | KV cache 读取 / 整理 | `paged cache [num_blocks,block_size,...]` → 连续 K/V `[heads,sum_seq,head_dim]`（`v2` header 注释为 `[H,2,sum_k_len,D]`） | GLUE | 选择“需要时 flatten 成连续布局”的路径：`flatten_kv_cache` / `invokeFlattenKV_v2`，读取时按量化策略反量化；另一条备选是 attention 直接读 paged cache。 |
| 6 | 解码器 / 输出头 | `hidden [B,1,H]` → `logits [B,1,V]`（每步一个 token） | THE NEURAL NET | 自回归 decode 复用第 4/5 行的 KV cache，避免重算历史；但 `lm_head` / 输出投影未在这批文件中出现，不能确认 head 的具体实现。 |
| 7 | 输出 token 映射 / detokenizer | `token_id [B,1]` → 文本片段 | GLUE | 未覆盖：抓取源没有 tokenizer/detokenizer；团队把 token id 到文本的映射放在 KV/cache plumbing 之外。 |
| 8 | 解码策略 | `logits [B,V]` → `next_token [B,1]` | GLUE | 未覆盖：greedy / beam / sampling 的选择不在这些文件里；缓存层只负责保存和读取状态，不决定怎么选下一个 token。 |

**侧栏说明**：  
- **权重不是输入阶段**：`ModelWeightLoader` 读 safetensors/PT shards，`WeightQuantizer` 可做离线权重量化，`ModelLoader.export` 把权重提交给 TurboMind runtime。  
- **cache setup 也不是 per-input 阶段**：`cache_engine/README.md` 把生命周期写成 `BlockCacheRequest[] → BlockCachePlan → CacheAllocation → CacheEngine`；`CacheEngine` 负责 CPU/GPU 分配、swap、PD migration 和 connector 的 cache rows。  
- **KV connector 是旁路**：`kv_connector.py` 在模型执行前 `start_kv_connector_step` 加载外部 KV，cache 写完后 `start_kv_connector_save`，执行后 `finish_kv_connector_step`；它不改变文本阶段顺序。  
- **缺少/不适用**：没有音频频谱、图像 resize、分类 label map；也没有独立 encoder-decoder 两套网络——这里是 decoder-only LLM，prefill 和 decode 共用同一套 Transformer 权重。

## 2. Open each stage and read the code inside it

这份源码是 LMDeploy/TurboMind 的推理基础设施切片，不是完整聊天服务：它主要覆盖模型权重装载、注意力配置、KV cache 准备/搬运和缓存引擎。下面按槽位读；没有代码的槽位直接标“缺席”，最后补一张这批文件真正占大头的 cache engine 卡。

**Card 1（input loading）：本批源码没有用户输入入口。** 没有 HTTP/CLI/请求解析、prompt 校验或 tokenizer 调用；`model_path` 是模型权重输入，不是用户输入，所以这个槽位只能标缺席。证据：`lmdeploy/turbomind/model_loader.py:18-26` 只接收 `model_path/model_comm/gpu_count`，`model_weight_loader.py:38-59` 只判断检查点格式。

**Card 2（preprocessing / KV cache 准备）：`lmdeploy/pytorch/kernels/cuda/fill_kv_cache.py` 用 Triton 把 K/V 写进分页缓存，量化策略常量 `Q_POLICY_TURBO=42` 是这里最显眼的硬编码。** 对用户来说，这一步决定长对话和长 prompt 能不能被切成固定大小的 page 反复读取，而不是每轮重算全部历史；注意它不是把文字变成 token 的前置预处理，而是模型内部 K/V 的缓存预处理。输入是新算出的 `key_states/value_states`（按 `stride_kss/stride_ksh/stride_ksd` 索引，通常是 `[tokens, heads, head_dim]`）以及 `QStartLoc/QSeqLens/KVSeqLens/BlockOffsets` 块表；输出是写进 `KCaches/VCaches` 的 `[num_blocks, block_size, heads, head_dim]` 物理缓存。prefill 用 `page_offs = tl.arange(0, BLOCK)` 一次覆盖一个 block，decode 只写 `history_seqlen % DCP_SIZE == DCP_RANK` 的那一个位置，`DCP_SIZE/DCP_RANK` 让 context parallel 的每个 rank 只写自己那一片。量化分支在 L17-L20 选了 `NONE/INT4/INT8/TURBO`，FP8 分支用 `fp8_min/fp8_max` 夹紧；反向的 `flatten_kv_cache.py` 用 `_dequant_int4`（每字节两个 4-bit）和 `_dequant_int2`（每字节四个 2-bit）把缓存摊平成 `[heads, sum_k_len, dim]`。跨后端看，`ascend/fill_kv_cache.py` 和 `dlinfer/fill_kv_cache.py` 只是把同样参数转给 `ext_ops.fill_kv_cache`，所以 shape/quant 契约是后端无关的。证据：`fill_kv_cache.py:17-20`、`_fill_kv_cache_kernel`、`_fill_kv_cache_fp8_scalar_kernel`、`fill_indexed_key_cache`；`flatten_kv_cache.py` 的 `_flatten_kv_cache`、`_dequant_int4`、`_dequant_int2`；TurboMind 对应入口在 `src/turbomind/kernels/attention/kv_cache_utils_v2.h` 的 `invokeProcessKV_v2` / `invokeFlattenKV_v2`。

**Card 3（encoder / attention 配置）：`src/turbomind/models/attention_weight.cc` 把 `head_num/kv_head_num/qk_rope_dim` 变成注意力权重和 RoPE 参数，默认 `base=10000` 是权重训练时依赖的契约。** 对用户来说，这一层决定模型如何把 prompt 里的位置和上下文关系编码进 hidden state；它不是独立 encoder，而是 decoder-only LLM 的 attention 子层。输入是 `core::AttentionConfig`（`hidden_dim`、`head_dim`、`head_num`、`kv_head_num`、`q_lora_rank`、`kv_lora_rank`、`qk_rope_dim`、`v_head_dim` 等），输出是一个 `AttentionWeight` 模块，里面挂 `w_qkv/wo/q_proj/q_a_proj/q_b_proj/kv_a_proj` 和 `q_norm/k_norm/q_a_layernorm/kv_a_layernorm`。`init_rope_kernel_param` 把配置翻成 `RopeKernelParam`：`scale_factor = -log2(base)/dim`，Yarn 用 `2*PI` 和 `yarn_beta_fast=32/yarn_beta_slow=1` 算 ramp，Llama3 用 `llama3_high_freq_factor=4/low=1` 算 alpha/beta，mrope 按 `mrope_section` 选 interleaved/chunked。硬编码/默认值在 `attention_weight.h` 的 `RopeConfig` 和 `AttentionConfig`：`base=10000.f`、`yarn_beta_fast=32.f`、`llama3_high_freq_factor=4.f`、`causal=true`、`softmax_scale=0.f`。证据：`attention_weight.cc:11-30`、`:36-90`；`attention_weight.h:13-95`；KV 的写入/摊平入口在 `kv_cache_utils_v2.h`。

**Card 4（decoder/head）：本批源码没有 LM head/logits 生成。** `AttentionWeight` 只管 attention 权重和 RoPE，`kv_cache_utils_v2.h` 只管 K/V 缓存；没有 `lm_head`、`logits`、`argmax/sample` 代码，所以不能把 attention 子层冒充成完整 decoder。

**Card 5（tokenizer/label map）：本批源码没有词表契约。** 没有 tokenizer、vocab、special token 或 detokenizer；输入字节如何变 id、输出 id 如何变文字都不在这批文件里。

**Card 6（checkpoints / 权重装载）：`lmdeploy/pytorch/weight_loader/model_weight_loader.py` 同时读 safetensors 和 PyTorch 分片，`ModelLoader.export()` 再把权重送进 TurboMind。** 用户换模型、换量化版本或加载 adapter 时，这个阶段决定显存里到底放哪套权重、哪些层是 dummy、哪些 tensor 需要 rename。输入是 `model_path` 和分片索引（`SAFE_WEIGHTS_INDEX_NAME` / `WEIGHTS_INDEX_NAME`），输出是每个 `torch.nn.Parameter` 被 `load_weight`/`default_weight_loader` 填好；`process_weights_after_loading` 先跑所有 `update_weights()`，再跑所有 `process_weights_after_loading()`，让 online-FP8 和 MLA 的 `kv_b_proj` 吸收发生在正确顺序。关键依赖/常量：`safe_open` 流式读 safetensors，`torch.load(weights_only=True, map_location='cpu')` 读 PyTorch，`rename_weight` 改名，`_is_dummy_mod` 前缀跳过；`ModelLoader._bind_runtime` 建 `Context` 和 `attn_tp/mlp_tp/ep/model_tp/dense_tp` 并行组，`export()` 用 `create_checkpoint` + `Prefix(ckpt)` 调 `self.model.model(...)`。量化权重也在检查点侧准备：`lite/quantization/weight/quantizer.py` 支持 4/8-bit、per-channel/per-tensor/per-group 的 absmax/minmax，`quant_utils.py` 的 `quant_blocked_fp8` 用 `block_size=128`、`amax.clamp_min(1e-6)` 和可选 `ue8m0` 缩放。证据：`model_weight_loader.py:19-35`、`:115-189`、`:192-215`；`model_loader.py:28-80`；`attention_weight.h:85-100` 的 `ATTENTION_WEIGHT_CHILDREN` 是权重名字契约；`quantizer.py:37-150`、`quant_utils.py:29-75`。

**Card 7（decoding strategy）：本批源码没有采样/beam/阈值层。** 没有 temperature/top_p/top_k、beam search、fallback 或停止条件；缓存和 attention 只提供“算下一 token 之前”的基础设施。

**Card 8（额外：KV cache 引擎）：`lmdeploy/pytorch/engine/cache_engine/plan.py` 把模型配置固化成 `BlockCachePlan`，`layout.py` 用 `alignment=256` 分配真实 cache pool。** 对产品来说，这一层决定一台机器能同时服务多少并发、能缓存多长历史、CPU/GPU 之间怎么换页，以及 PD 分离时哪些字节可以迁移。输入是 `ModelConfig` + `CacheConfig`（`num_gpu_blocks/num_cpu_blocks/block_size/kernel_block_size/quant_policy`）和 built operator 收集到的 `BlockCacheRequest[]`，输出是 `BlockCachePlan`，再 `allocate(num_logical_blocks, device)` 得到 `CacheAllocation`（`pools` + `tensor_views`）。`BlockCacheGeometry` 要求 `logical_block_size >= kernel_block_size` 且整除，`kernel_blocks_per_logical_block = logical_block_size // kernel_block_size`；`CacheDesc` 默认 `alignment=256`，`schema.py` 里 `_MLA_FP8_HEAD_DIM=656` 是 MLA FP8 的硬编码头维度。`layout.py` 提供 `PackedBlockCacheLayout`（多层打成一个 uint8 pool）、`RowBlockCacheLayout`（每个 row 独立 pool）、`ContiguousBlockCacheLayout`（每个 spec 独立 typed tensor）和 `Composite`；`collector.py` 按模块注册顺序收集 request 并给同名 cache 分配连续的 `consumer_row`。`engine.py` 的 `CacheEngine` 持有 GPU/CPU allocation，`swap_in/swap_out` 用 `index_select`/`index_copy_` 按逻辑 block 搬；外部 KV 连接由 `model_agent/kv_connector.py` 在模型执行前 `start_load_kv`、执行后 `start_save_kv`/`get_finished`，并通过 `connector_kv_caches` 暴露 `entry_axis == 1` 的 pool row。证据：`schema.py:16-22`、`:35-70`、`:150-205`；`plan.py:24-90`；`layout.py:18-160`；`collector.py:10-44`；`engine.py:45-230`；`kv_connector.py:11-56`；PD 字节规划在 `migration.py` 的 `build_cache_pool_assignments`。

## 3. Trace one clip through the code

> 代表输入：一条文本 prompt 在 decode 阶段产生的单个 token 的 K/V 向量（文本是这套推理管线最常见的数据）。为便于读 shape，假设 `B=1`、`q_len=1`、`H_kv=8`、`D=128`、`kernel_block_size=64`、`quant_policy=NONE`、dtype=`bf16`。给定源码不包含 tokenizer 和 sampler：原始文本 bytes 到 token id、以及最终 token 文本都在切片外完成；下面追踪这些文件真正处理的 KV cache 路径，终点是 attention 调用者拿到的扁平 KV。

| # | 步骤 | 解剖阶段 | 实际运行 | 文件与行号 |
|---|---|---|---|---|
| 1 | 定型 cache 的块几何 | preprocess | `build_block_cache_plan()` 用 `BlockCacheGeometry(logical_block_size, kernel_block_size)` 算出 `kernel_blocks_per_logical_block`；示例 `logical=128, kernel=64`，所以一个调度块含 `2` 个物理页。 | `lmdeploy/pytorch/engine/cache_engine/plan.py:84-108` |
| 2 | 描述每层 K/V 载荷 | preprocess | `build_k_cache_desc()` / `build_v_cache_desc()` 生成 `CacheDesc`，每层 K 形状为 `[kernel_block_size, H_kv/world_size, D]`，示例 `[64, 8, 128]`，dtype 由 quant policy 决定。 | `lmdeploy/pytorch/engine/cache_engine/schema.py:104-133` |
| 3 | 分配 GPU 分页 cache | preprocess | `CacheEngine.allocate_gpu_cache()` 调 `BlockCachePlan.allocate()`；`PackedBlockCacheLayout` 先分配 uint8 池 `[L, num_kernel_blocks, pool_size]`，再视图成 K/V `[L, num_kernel_blocks, 64, 8, 128]`。 | `lmdeploy/pytorch/engine/cache_engine/engine.py:116-126`、`layout.py:82-97` |
| 4 | 读取请求页表和长度 | input | `_fill_kv_cache_kernel` 读 `QStartLoc`、`QSeqLens`、`KVSeqLens`、`BlockOffsets`；decode 时算出 `history_seqlen = kv_seqlen - q_seqlen`，块表是 `[B, max_blocks]`，长度是 `[B]`。 | `lmdeploy/pytorch/kernels/cuda/fill_kv_cache.py:154-181` |
| 5 | 算出 token 落在哪个 page/slot | encoder | kernel 用 `kv_block_id`、`page_offs`、`block_off` 把当前 token 映射到分页 cache；每个 program 面对一个 head 的 `[BLOCK, BLOCK_D]` 地址块。 | `lmdeploy/pytorch/kernels/cuda/fill_kv_cache.py:181-192` |
| 6 | 把 K/V 写进分页 cache | encoder | `tl.load(ks_ptrs)` 取 K/V 的 `[BLOCK, BLOCK_D]` 切片，`tl.store(kc_ptrs)` 按 mask 写到 cache 的 `[block_off, page_offs, head_id, :]`；cache 视图仍是 `[num_kernel_blocks, 64, H_kv, D]`。 | `lmdeploy/pytorch/kernels/cuda/fill_kv_cache.py:204-209` |
| 7 | 把分页 KV 拉平 | decoder/head | `_flatten_kv_cache` 按 `seqlens` 和 `block_offsets` 逐页读 `kc`/`vc` 的 `[BLOCK_BS, BLOCK_DK]`，写到连续输出 `ko`/`vo` 的 `[start_loc+offs, :]`；最终布局是 `[H, sum_k_len, D]`。 | `lmdeploy/pytorch/kernels/cuda/flatten_kv_cache.py:86-114` |
| 8 | 交给 attention 调用者 | decoder/head | `invokeFlattenKV_v2_()` 把 `params.linear_iter_params.kv_cache` 传入 flatten，注释明确目标是 `[H, 2, sum_k_len, D]`；attention 侧按每个 head 的 `[seq_len, D]` 读 K/V 去算下一个 token。 | `src/turbomind/kernels/attention/kv_cache_utils_v2.h:91-114` |

这条 trace 里真正改变数据形状的地方都被前置成显式契约：`CacheDesc`/`BlockCachePlan` 先定 dtype、块大小、head 数和 payload 对齐，后面的 Triton kernel 只按 stride/offset 搬字节。这样 cache 写入、量化和 flatten 可以独立替换，但任何 stride 或 shape 约定不一致都会直接表现为错答或慢查询；对用户来说，答案 token 在 attention 之后才产生，前面这些 KV 操作是保证“答案出得来”的 plumbing。这也解释了为什么 ML pipeline 里大量代码不是模型本身，而是像仓库货架一样管理 shape、dtype 和地址。
