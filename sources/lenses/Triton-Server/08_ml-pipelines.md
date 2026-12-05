# 数据与 ML Pipeline — Triton Server

> Lens：`ch14-ml-pipelines` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：22 个（qa/L0_response_cache/cache_key_model.py, qa/L0_response_cache/generate_cache_key_models.py, python/openai/openai_frontend/engine/utils/tokenizer.py, qa/L0_backend_onnxruntime/gen_io_pooling_models.py, qa/L0_batcher/preserve_ordering_cache_test.py, qa/L0_custom_model_config/test.sh, qa/L0_initializer_as_input/generate_test_model.py, qa/L0_io/gen_libtorch_model.py…）

## 1. Ask the LLM to map the six stages

先给结论：这批源码不是一条统一的大模型推理流水线，而是 Triton Server 的 QA / 模型生成器集合。下面沿最完整、最可验证的请求路径画图：客户端 → Triton HTTP/gRPC → Python backend 的 `cache_key` 模型 → `SUM`/`MAX` → 响应；`response cache` 是旁路。其他 ONNX / LibTorch 文件主要是替换中间“模型计算”那一格。

| # | Stage | In → Out | Net or glue | What the team picked |
|---|---|---|---|---|
| 1 | Input loading | 客户端 NumPy `(M,N) int32`（batch 版 `(B,D)`）→ HTTP/gRPC 请求字节 | GLUE | 客户端用 `InferInput` + `set_data_from_numpy(binary_data=True)` 直接发二进制张量，而不是发 JSON/base64 或让服务端读文件。 |
| 2 | Preprocessing / request normalization | HTTP/gRPC 请求字节 → `INPUT` NumPy 数组 `(M,N) int32` | GLUE | Triton 按 `config.pbtxt` 校验 name/dtype/dims；模型侧只做 `pb_utils.get_input_tensor_by_name(...).as_numpy()`，不在服务端做归一化、缩放、tokenization。 |
| 2b | Response cache lookup（旁路） | 请求 key（输入张量 + `parameters`）→ 命中则直接拿缓存的 `SUM`/`MAX`，未命中才进模型 | GLUE | 团队选择启用 Triton 内置 `response_cache { enable: true }`，而不是在业务层自己写缓存；重复请求可以跳过下面的模型计算。 |
| 3 | Encoder | 跳过：`(M,N) int32` 不压成 learned embedding，直接按行处理 | GLUE | 这里没有 CNN/Transformer 编码器；另一个团队可能先把每行编码成向量再输出。 |
| 4 | Decoder / head（模型计算） | `(M,N) int32` → `SUM (M,) int64`、`MAX (M,) int32`；batch 版 `(B,D) int32` → `(B,1)` | GLUE（手写归约，不是 `THE NEURAL NET`） | 团队用 `max(axis=-1)` 和 `sum(axis=-1, dtype=int64)` 做归约，支持配置 `reduction=max` 和请求参数 `scale`；另一个团队可能训练分类/回归 head，或换成 ONNX/LibTorch 计算图。 |
| 5 | Tokenizer / label map | 跳过：输出名 `SUM`、`MAX` 本身就是最终机器可读结果 | GLUE | 没有 class-id→label 映射，也没有 detokenization；另一个团队可能把输出 id 映射成人类可读标签或文本。 |
| 6 | Decoding strategy | 跳过：没有逐 token 循环；cache hit 时直接返回缓存的张量 | GLUE | 这里靠确定性归约和响应缓存；另一个团队可能实现 argmax、beam search、sampling 等生成循环。 |

**检查点 / 权重（不在请求主路）**：`cache_key` 这条路径没有训练权重。`generate_engine.py` 是旁路：HF/TensorRT-LLM 模型路径 → `LLM(...)` → `engine.save(engines_path)`；`tokenizer.py` 只是加载并缓存 tokenizer。它们是“准备模型/词表”的离线或启动步骤，不是一次输入经过的 stage。

**这条路径缺少**：`THE NEURAL NET`、真正的 tokenizer、label map、decoding loop。若把 ONNX / LibTorch 测试模型换进来，Stage 4 会变成 `Add`/`Sub`/`MatMul` 等计算图；若把 `generate_engine.py` 的 TensorRT-LLM 引擎换进来，encoder/decoder 会在引擎内部，但爬取源码没有给出 per-prompt 的生成循环，不能在这张图上假装它存在。

## 2. Open each stage and read the code inside it

这份 crawl 不是一个完整的生产 pipeline，而是 Triton 的 QA/plumbing 集合；最接近“数据进、答案出”的主链是 OpenAI frontend + TensorRT-LLM。`qa/L0_*` 多数在测缓存、批处理、队列、配置和实例更新，我会把它们当服务端管道，不把测试脚本硬说成模型层。下面按 slot 只给有源码证据的卡，缺失槽位在卡间点明。

**Card 1 (输入加载 / input loading): `qa/L0_libtorch_instance_group_kind_model/client.py` 把 QA 输入合同硬编码成两个 `[1,16]` FP32 张量。**
用户侧看到的是两个固定长度向量：`INPUT0` 是 0..15，`INPUT1` 是 32..47，客户端用 `httpclient.InferInput("INPUT0", [1,16], "FP32")` 和 `INPUT1` 建请求（`client.py:58-65`）。模型必须返回同形状的 `OUTPUT__0` 和 `OUTPUT__1`，测试才用 `input0+input1` 与 `input0-input1` 对比（`client.py:79-86`）。这里没有 OpenAI 文本入口；真正的文本输入加载产品代码不在这份 crawl 里，只有 gRPC/HTTP QA 客户端。失败路径由 `InferenceServerException` 和 `client_timeout` 体现，例如缓存测试里请求超时/无响应会 `self.fail`（`preserve_ordering_cache_test.py:54-66`）。硬编码的 `16`、FP32 和数值区间是测试合同，不是训练权重常量。

**Card 2/3 (preprocessing / encoder): 这两个槽位在这份源码里没有独立实现。**
文本 tokenization 我放到后面的 tokenizer 卡，不把它重复成图像式 resize/normalize；这份 crawl 里没有 `(720,1280,3)→(224,224,3)` 这类 shape transform。也没有一个单独把输入压成 hidden representation 的 encoder 文件；LLM 是 decoder-only，编码和生成都在 TensorRT-LLM engine 内部。

**Card 4 (decoder/head): `qa/L0_openai/generate_engine.py` 用 TensorRT-LLM `LLM` 构建 decoder，并硬编码 `dtype="float16"`、`max_batch_size=128`。**
这一槽位把“模型路径”变成可服务的生成引擎：`LLM(model, dtype="float16", max_batch_size=128, build_config=config, guided_decoding_backend="xgrammar", lora_config=lora_config)` 在 `generate_engine.py:44-51`。输入是 token id 序列，输出在 TensorRT-LLM 内部变成 logits/next-token；源码没有写死 `seq_len` 或 `vocab_size`，只限制 batch 到 128。`BuildConfig(plugin_config=PluginConfig(gemm_plugin="auto"))` 在 L35，`float16` 和 `gemm_plugin="auto"` 会改变数值/性能路径，换掉它们可能让同一权重表现不同。这个文件不包含 `forward` 实现，真正的 decoder 在 `tensorrt_llm` 依赖里；所以这里更像“decoder 的装配说明书”，不是完整网络代码。

**Card 5 (tokenizer / label map): `python/openai/openai_frontend/engine/utils/tokenizer.py` 是约 106 行的 tokenizer 适配层，并原地缓存 `all_special_ids`、`all_special_tokens` 和 `len`。**
用户文本先经过这一层变成模型可读的 token id，生成结束后再靠同一套 vocabulary 把 id 变回文本；源码本身不定义词表，词表合同来自 `AutoTokenizer.from_pretrained`（`tokenizer.py:90-95`）。进入的是模型名/路径和 `trust_remote_code`、`tokenizer_revision` 等参数，出来的是 HuggingFace tokenizer 对象；没有固定张量 shape，只有变长 token 序列。`get_cached_tokenizer` 在 L48-L50 缓存特殊 token 集合和长度，避免 transformers 每次重算；`CachedTokenizer` 在 L52-L67 原地替换 `__class__`。硬编码的 `tokenizer_mode="auto"`、`trust_remote_code=False` 和 slow/fast 分支（L70-L106）会改变分词结果；换 `tokenizer_name` 或 revision 等于换 vocabulary，权重会看不懂新 id。

**Card 6 (checkpoints): `qa/L0_openai/generate_engine.py` 把 HuggingFace 权重加载/编译成 TensorRT-LLM engine，并保存到 `engines_path`；LoRA 适配器的目标层和 rank 是硬编码的。**
这一槽位决定“训练好的东西从磁盘哪里来、以什么格式被服务”：`LLM(model, ...)` 接收 HF model id/path，`engine.save(engines_path)` 在 `generate_engine.py:53` 写出 engine 目录。`LoraConfig(lora_target_modules=["attn_q","attn_k","attn_v"], max_lora_rank=8, max_loras=4, max_cpu_loras=8)` 在 L37-L42，说明 LoRA 只挂在 attention 的 q/k/v 上；LoRA 可以理解成给大模型加几张可替换的小便签，换 target modules 或 rank 会让已有 adapter 对不上。`dtype="float16"`、`max_batch_size=128`（L46-L47）也是 checkpoint/engine 构建常量，不是运行时随便调的。仓库里其他 QA 还会生成 TorchScript `.pt`（`gen_libtorch_model.py:87-91`）和 ONNX `.onnx`（`gen_io_pooling_models.py`），说明 Triton 的 checkpoint 可以是多种文件格式；但 LLM 主链对应的是 TensorRT-LLM engine。

**Card 7 (decoding strategy): `qa/L0_openai/generate_engine.py` 把生成可靠性层设成 `guided_decoding_backend="xgrammar"`，没有 beam search、fallback 或阈值代码。**
用户看到的“答案”不是裸 logits，而是被结构化约束后的 token 序列；xgrammar 在 `generate_engine.py:49` 被传给 `LLM`，负责 guided decoding/语法约束，像给生成器一条带护栏的车道。源码没有展示 beam width、temperature、top-p 或 fallback 分支；这些策略要么在 TensorRT-LLM 内部默认值里，要么不在这份 crawl 中。能确定的硬编码只有 `guided_decoding_backend="xgrammar"`，它不改变权重，但会改变输出是否合法、是否满足 JSON/grammar 约束。`max_batch_size=128` 和 `dtype="float16"` 在 L46-L47 是 serving 常量，不是 decoding 采样参数。

## 3. Trace one clip through the code

代表输入选 `cache_key` Python 模型的一次 infer 请求：输入是 INT32 矩阵 `[[1, 5, 2], [4, 3, 0]]`，shape 为 `(2, 3)`，请求参数为 `{"scale": 2}`。假设这是 response cache miss，所以请求会进入 `execute()`；若缓存命中，Triton 会在模型代码之前直接复用旧响应。这个模型不是神经网络，下面的 `encoder` 只能类比为“把一行数字压成一个代表值”的归约步骤。

| # | 步骤 | 解剖阶段 | 发生了什么（含形状/值） | 位置 |
|---|---|---|---|---|
| 1 | 声明输入契约 | `input` | 配置声明 `INPUT` 是 `TYPE_INT32`、`dims: [-1, -1]`，且 `max_batch_size: 0`，所以本例按非批处理矩阵处理。 | `qa/L0_response_cache/generate_cache_key_models.py:35-36` |
| 2 | 请求进入 `execute()` | `input` | `requests` 列表长度为 `1`，循环取出这个请求准备处理。 | `qa/L0_response_cache/cache_key_model.py:41-43` |
| 3 | 把张量暴露成 NumPy 数组 | `preprocess` | Triton 已把协议里的原始字节还原成张量；`as_numpy()` 后得到 `data`，shape `(2, 3)`，值 `[[1, 5, 2], [4, 3, 0]]`，dtype `int32`。 | `qa/L0_response_cache/cache_key_model.py:44` |
| 4 | 解析请求参数 | `preprocess` | `request.parameters()` 被 JSON 解析成 `{"scale": 2}`，后面用来缩放输出。 | `qa/L0_response_cache/cache_key_model.py:45` |
| 5 | 沿最后一维算最大值 | `encoder` | `data.max(axis=-1, keepdims=False)` 把每行压成一个最大值，得到 `maximum = [5, 4]`，shape `(2,)`，dtype `int32`。 | `qa/L0_response_cache/cache_key_model.py:46` |
| 6 | 沿最后一维求和 | `encoder` | `data.sum(axis=-1, dtype=np.int64, keepdims=False)` 把每行求和并提升为 `int64`，得到 `total = [8, 7]`，shape `(2,)`。 | `qa/L0_response_cache/cache_key_model.py:47` |
| 7 | 按 `reduction` 选择 `total` | `decoder/head` | 本例 `self.reduction` 是默认值 `"sum"`，所以不覆盖，`total` 仍是 `[8, 7]`、shape `(2,)`、dtype `int64`。 | `qa/L0_response_cache/cache_key_model.py:48-49` |
| 8 | 用 `scale` 缩放 `total` | `decoder/head` | `[8, 7] * 2` 得到 `[16, 14]`，shape 仍为 `(2,)`，dtype 为 `int64`；注意 `maximum` 不受 `scale` 影响。 | `qa/L0_response_cache/cache_key_model.py:50` |
| 9 | 构造两个输出张量 | `decoder/head` | 封装 `SUM = [16, 14]`（`int64`，shape `(2,)`）和 `MAX = [5, 4]`（`int32`，shape `(2,)`）。 | `qa/L0_response_cache/cache_key_model.py:51-56` |
| 10 | 返回响应给调用方 | `decoding` | `responses` 长度为 `1` 并被返回；Triton 再按输出配置把 `SUM` 和 `MAX` 序列化回调用方，调用方最终拿到 `SUM=[16, 14]`、`MAX=[5, 4]`。 | `qa/L0_response_cache/cache_key_model.py:59`；输出声明见 `qa/L0_response_cache/generate_cache_key_models.py:38-39` |

这条 trace 说明 ML 流水线的核心不是“调用模型”四个字，而是一连串带契约的 handoff：输入配置固定 dtype 和维数，`execute()` 里每一步都产生新的 shape/dtype，最后再按输出配置交还给调用方。`max` 和 `sum` 本身很简单，但把它们放进 Triton 后，缓存、请求参数、张量封装和响应序列化这些“管道”决定了调用方能不能稳定拿到结果。
