# 数据与 ML Pipeline — PyTorch

> Lens：`ch14-ml-pipelines` · 模型 `deepseek-flash` · 2026-12-06
> 选读文件：22 个（.ci/docker/common/cache_vision_models.sh, aten/src/ATen/native/cpu/FlashAttentionKernel.cpp, aten/src/ATen/native/cpu/GridSamplerKernel.cpp, aten/src/ATen/native/cpu/GridSamplerKernel.h, aten/src/ATen/native/cpu/WeightNormKernel.cpp, aten/src/ATen/native/cpu/WeightNormKernel.h, aten/src/ATen/native/mps/kernels/Attention.h, aten/src/ATen/native/mps/kernels/DecodeAttention.h…）

## 1. Ask the LLM to map the six stages

## 一页地图：模型字节 → 图 → 融合算子 → 输出张量

先说人话：这份源码不是“用户上传图片/文本 → 返回答案”的完整应用，而是 PyTorch 内部零件：模型装载器 + 各后端高性能算子内核 + 一个 CI 缓存 torchvision 模型的脚本。因此最诚实的主链止于**输出张量或缓存权重**，不是人类可读答案。

| # | Stage | In → Out | Net or glue | What the team picked |
|---|---|---|---|---|
| 1 | Input loading（NNAPI 模型字节） | `serialized_model: bytes[model_length]` + `buffer_ptrs/buffer_sizes` → `SerializedModel*` 及 operand/value/operation 数组视图 | GLUE | 自定义 v1 二进制格式，4 字节对齐并手工做边界检查；不是 ONNX/FlatBuffers/protobuf。 |
| 2 | Preprocessing / graph assembly（模型图与权重装配） | `SerializedOperand[] + SerializedValue[] + SerializedOperation[] + model_inputs/outputs` → 填好的 `ANeuralNetworksModel*` | GLUE | 逐项调用 `Model_addOperand`、`Model_setOperandValue`、`Model_addOperation` 装配图，权重作为 operand value 灌入；没有图像 resize 或 tokenization。 |
| 3 | Encoder / compute（融合 attention） | `Q[B,H,Lq,D] + K[B,H_kv,Lkv,D] + V[B,H_kv,Lkv,Dv]` → `O[B,H,Lq,Dv]`，可选 `LSE[B,H,Lq]` | THE NEURAL NET | 用 flash/memory-efficient attention 融合 `QK^T`、mask、softmax、`PV`；不先物化完整 `Lq×Lkv` attention 矩阵。 |
| 4 | Output write（epilogue，只写张量） | kernel 内 accumulator/threadgroup/shared memory → 输出 tensor `O` 和可选 `LSE` | GLUE | 在 kernel 内直接写 `out`/`logsumexp`，省掉单独后处理 kernel；但这不是分类头。 |

## 六阶段清单对照

1. **Input loading**：有，但入口是 NNAPI 的**模型字节**，不是用户样本。
2. **Preprocessing**：有“模型图/权重装配”，没有应用层数据预处理。
3. **Encoder**：有 attention 计算内核；`GridSamplerKernel.cpp`、`WeightNormKernel.cpp`、quantized `IndexKernel.h` 是旁路算子，不是这条链的前后阶段。
4. **Decoder/head**：缺失。源码没有执行分类/回归头；`cache_vision_models.sh` 只实例化 `mobilenet_v2(pretrained=True)` / `mobilenet_v3_large(pretrained=True)` 并缓存权重，没有 forward。
5. **Tokenizer/label map**：缺失。没有 tokenizer，也没有 ImageNet label map。
6. **Decoding strategy**：缺失。没有 greedy/beam/argmax 循环；`DecodeAttention.h` 的 “decode” 是短 Q 序列的 attention 计算，不是文本解码。

## Checkpoint（旁挂，不算阶段）

- `cache_vision_models.sh`：`torchvision.models.mobilenet_v2(pretrained=True)` / `mobilenet_v3_large(pretrained=True)` → 把权重缓存到 `~/.cache/torch/hub/`。
- NNAPI 路径：权重通过 `Model_setOperandValue` 写进 operand；它是参数，不是输入阶段。

## 另一条旁路：CI 缓存链

`cache_vision_models.sh` 本身是一条 CI 缓存链：`pip_install` 安装 nightly `torch`/`torchvision` → 生成 `/tmp/torchvision_import_script.py` → 实例化 MobileNet v2/v3 触发权重下载 → 清理并卸载包。最终产物是缓存权重，不是推理答案。

## 2. Open each stage and read the code inside it

阅读结论：这批源码不是一条端到端产品推理流水线，而是 PyTorch 的算子/加载器切片。能串成“数据进到答案出”的只有 attention/SDPA 这条小流水线；`GridSampler` 是另一条空间采样预处理支线，`cache_vision_models.sh` 是 CI 检查点预热，`NNAPI` 是模型装载器。下面按槽位只给有代码证据的卡片，缺失槽位在末尾标出；行号按爬取片段起点估算，可能随版本偏移。

**Card 1（输入加载）：`gemm_kernel_utils.h` 的 `DISPATCH_TYPES` 只放行 fp32/f16/bf16，`nnapi_model_loader.cpp` 用 `version==1` 限定模型二进制格式。** 对 attention 路径，用户不会把原始字节直接送进模型，先要过 tensor 校验：CUDA 输入必须是 dense 且 contiguous，或最后一维 contiguous；MPS kernel 则按 stride 读 Q/K/V；NNAPI 路径接受的是序列化模型，先读 `SerializedModel` 头，再逐段恢复 operand/value/operation。Q/K/V 进入时通常是 `[B,H,L,D]` 或 `[B,K,H,D]` 的四维张量，输出是已验证的指针/stride，或一个 `ANeuralNetworksModel`，还不是答案。硬编码包括 `DISPATCH_TYPES` 的三种 dtype、`CHECK_NOSPARSE_CONTIGUOUS_CUDA` 的连续性要求、NNAPI 的 `version == 1`、计数 `< 1<<24`，以及 `SOURCE_IMMEDIATE=0 / SOURCE_NUMBERED_BUFFER=2 / SOURCE_NUMBERED_MEMORY=3`，后者未实现。证据：`gemm_kernel_utils.h:16`、`:50`、`:55`；`nnapi_model_loader.cpp:32`、`:128`、`:140`。

**Card 2（预处理）：`GridSamplerKernel.cpp` 用 `ComputeLocationBase` 把 `[-1,1]` 的网格坐标变成输入图上的插值坐标，`align_corners` 决定缩放常数。** 它接受输入 `[N,C,Hin,Win]` 和网格 `[N,Hout,Wout,2]`，对每个输出位置先做 unnormalize：`(in+1)*((size-1)/2)`，再按 padding mode clip/reflect，最后插值成 `[N,C,Hout,Wout]`。所以这是图像 warp/ROI 采样的形状变换，不是把图片缩成正方形分类输入。硬编码包括 `max_val=size-1`、`scaling_factor=(size-1)/2`、`twice_span=(size-1)*2`、`empty=size<=1`，以及 Bilinear/Nearest/Bicubic 和 Zeros/Border/Reflection 枚举。MPS 侧 `GridSamplerParams` 还把 size-one 维度的 stride 强制为 0，并用 `safe_conv` 把尺寸/stride 收进 `idx_t`。证据：`GridSamplerKernel.cpp:147`、`:154`、`:171`；`GridSampler.h:6`、`:12`、`:37`。

**Card 3（编码器）：`FlashAttentionKernel.cpp`、`DecodeAttention.h` 和 `kernel_forward.h` 把 Q/K/V 压成每行 query 的 softmax 加权摘要。** Q/K/V 以 `[B,H,Q,D]`、`[B,H,K,D]` 进来，CPU flash 会转成 `[B,Q,H,D]`；mask 可能是 2D 或 4D，并会被 `reshape_attn_mask_to_4d` 扩到 `[B,H,qSize,kvSize]`。编码器先算 `score = Q·K * scale`，再沿 key 维做 online softmax；概念上的分数矩阵是 `[B,H,Q,K]`，但 flash 实现不把它完整落盘。硬编码/模板常数包括 CPU 的 `q_split_size`/`kv_split_size`、`sdp::calculate_scale(query, scale)`，MPS 的 `kDecodeMaxQueries=8`、`kDecodeSimdgroups=32`、`kDecodeBlocks=32`、`kTwoPassMinKeys=1024`、`kDecode2PassSimdgroups=8` 和 `kDecodeTiles={32,64,96,128,256,512}`，CUDA 的 `kAlignLSE=32` 与 `kQueriesPerBlock/kKeysPerBlock/kMaxK` 模板。证据：`FlashAttentionKernel.cpp:230`、`:360`；`Attention.h:13`、`:16`、`:35`；`DecodeAttention.h:14`；`kernel_forward.h:85`、`:120`。

**Card 4（输出头）：`DecodeAttention.h` 的 `sdpa_vector` 把 softmax 权重乘回 V，写出 `[B,H,Q,Dv]` 和 `lse`；这里没有自回归 token decoder。** 编码器留下的是每个 query 的 max/sum 与输出累加器，输出头做 `o = Σ exp(score-max) * V / Σ exp(score-max)`，并在 MPS 里用 `threadgroup outputs` 跨 simdgroup 求和、除以 `safe_sum` 后写 `out`。形状上 Q 的 batch/head/query 保留，最后一维变成 V 的 `Dv`，同时 `lse` 是 `[B,H,Q]`；CUDA 路径写 `output_ptr` 与 `logsumexp_ptr`，CPU flash 用 fused 的 `_exp_reduce_sum_fusion_kernel` / `_mul_reduce_max_fusion_kernel`。硬编码保护包括全 mask 行 `safe_sum = 1e-6f`、`prefill_lse` 对全 mask 返回 `+inf`、`mask_log2e` 把有限负哨兵饱和到 `-FLT_MAX`，以及 `kAlignLSE=32` 的 LSE 对齐。证据：`DecodeAttention.h:11`、`:160`；`Attention.h:95`、`:104`；`kernel_forward.h:120`；`epilogue_pipelined.h:50` 的 `ApplyEpilogueOp` 把 `row_id` 传给 OutputOp。

**Card 6（检查点）：`cache_vision_models.sh` 是 18 行 CI 脚本，用 nightly CPU torchvision 触发 `mobilenet_v2`/`mobilenet_v3_large` 预训练权重缓存。** 它不把权重加载进某个推理服务，而是在 CI 里先把 `torchvision.models.mobilenet_v2(pretrained=True)` 和 `mobilenet_v3_large(pretrained=True)` 跑一遍，让权重落到 `~/.cache/torch/hub/`，然后卸载 `torch`/`torchvision` 清理环境。输入是 CI 的 Python 环境，输出是磁盘上的缓存权重和干净的 pip 环境；没有 batch/sequence 形状，也没有 label map。硬编码包括两个 MobileNet 变体、`--pre`、`--index-url https://download.pytorch.org/whl/nightly/cpu` 和临时脚本 `/tmp/torchvision_import_script.py`。证据：`cache_vision_models.sh:8`、`:9`、`:11`、`:14`、`:17`。

缺失槽位：**5 Tokenizer/label map 不存在**，源码里没有 vocabulary、label map、detokenize 或类别名映射，NNAPI 只处理数值 operand；**7 Decoding strategy 不存在**，`DecodeAttention.h` 的 “decode” 是短 query 的 attention 计算，不是 beam search、temperature、threshold 或 fallback。独立的用户原始输入清洗、产品级 checkpoint loader、自回归 decoder 也没有出现。`WeightNormKernel.cpp` 是训练期权重参数化（按行求 L2 norm，再算 `w = v * g/norm`），`IndexKernel.h` 是量化 index/masked_fill 分发，它们不在这条 attention 数据流上，因此不单独占槽位。

## 3. Trace one clip through the code

这份抓取是 PyTorch 库内核切片，不是完整 App；同一批文件里能看到 attention、`grid_sample`、`weight_norm`、NNAPI loader 等多条路径。出现最多、最能代表 LLM 推理数据路径的是 attention，所以我选一次 decode step 的一条 query token：`B=1, H=8, Q=1, D=128, V=128, N=256, H_kv=2, gqa_factor=4`。原始 bytes 先由框架装进 Metal buffer，下面从 kernel 入口开始追踪。

| # | 步骤 | 阶段 | 发生了什么（形状/值） | 位置 |
|---|---|---|---|---|
| 1 | 接收 raw buffer 和 strides | input | `queries (1,8,1,128)`、`keys/values (1,2,256,128)` 以 `const device T*` 和步长参数进入 kernel；`out (1,8,1,128)`、`lse (1,8,1)` 是写出口。 | `aten/src/ATen/native/mps/kernels/DecodeAttention.h:24-41` |
| 2 | 把 GPU 线程网格定位到一条 query | input | `tid/tpg` 被拆成 `batch_idx=0`、`head_idx=0..7`、`q_seq_idx=0`、`kv_head_idx=head_idx/4`，并算出 `o_offset` 指向 `out` 的对应 token。 | `aten/src/ATen/native/mps/kernels/DecodeAttention.h:82-92` |
| 3 | 加载并缩放 query，清零输出累加器 | preprocess | 每个 lane 只拿 `qk_per_thread=D/32=4` 个 float：`q[4] = scale * queries[...]`；同时 `o[4]=0` 作为 `V=128` 的局部输出和。 | `aten/src/ATen/native/mps/kernels/DecodeAttention.h:100-106` |
| 4 | 逐 key 算点积分数 | encoder | 对 `N=256` 个 key 循环：每个 lane 读 `k[4]`，算 `q[0..3]*k[0..3]` 的部分和，再用 `simd_sum` 合成一个标量 `score`。 | `aten/src/ATen/native/mps/kernels/DecodeAttention.h:112-130` |
| 5 | 加 mask 并做在线 softmax | encoder | 一个 key 的 `score` 更新 running `max_score` 和 `sum_exp_score`；`factor` 与 `exp_score` 都是标量，代表当前 key 的归一化权重。 | `aten/src/ATen/native/mps/kernels/DecodeAttention.h:132-149` |
| 6 | 用 exp 权重累加 value | decoder/head | 每个 lane 用 `o[4] = o[4]*factor + exp_score*values[0..3]` 把 `values (1,2,256,128)` 加权汇入局部输出向量。 | `aten/src/ATen/native/mps/kernels/DecodeAttention.h:151-154` |
| 7 | 跨 simdgroup 合并 max/sum 并写 LSE | decoder/head | 32 个 simdgroup 的 partial `max_score/sum_exp_score` 先写入 `max_scores[32]`、`sum_exp_scores[32]`，再 `simd_max`/`simd_sum` 合成一个标量；`lse[o_offset]` 写回。 | `aten/src/ATen/native/mps/kernels/DecodeAttention.h:167-179` |
| 8 | 归一化并写回一条输出 token | decoding | 32 路输出部分和在 `outputs[32*32]` 中交叉合并，除以 `safe_sum` 后每个 lane 写 `out[i]`；最终 caller 得到 `out (1,8,1,128)` 的一条 attention 向量。 | `aten/src/ATen/native/mps/kernels/DecodeAttention.h:181-195` |

这条 trace 显示 ML 推理的“答案”在底层只是形状受控的 float tensor：`queries/keys/values` 经过点积、softmax、加权和，最后变成 `out` 和一个可选的 `lse`。真正让 pipeline 可替换的是 shape、stride、mask 这些接口契约，而不是某个大模型类；同一个 kernel 靠模板参数 `D/V/HAS_MASK/PADDED` 复用到不同 head dim 和 mask。工程上最关键的 plumbing 是两处 reduction（32 lane 的点积求和、32 simdgroup 的 softmax/output 合并），它们决定了数值稳定性和并行效率。
