# Chapter 4: llama_model

你已经在第 2 章把 4 GB 权重从磁盘搬进了内存，在第 3 章建好了词表。现在 `llama-server` 收到第一个请求，`"今天天气怎么样"` 被切成 6 个 token id。接下来要算注意力了。

可是算之前，代码得先回答一串非常具体的问题：第 17 层的 Q 权重指针是多少？`n_head` 是 32 还是 40？这个模型用的是 RMSNorm 还是 LayerNorm？`n_embd_head_k` 和 `n_embd_head_v` 相等吗？这 32 层里有没有 MoE 专家？

这些问题的答案不能每次都去翻 GGUF 文件——那太慢了。它们必须被**一次性解析出来、固定在某个对象里**，之后每次推理直接查。这个对象就是本章的主角 **`llama_model`**。

一句话概括：`llama_model` 是一台**装好的大脑**。它保存静态结构（多少层、多宽）和静态参数（每个权重张量的指针），但**不保存任何运行时状态**——没有"现在读到第几个 token"，没有 KV cache，没有 logits 缓冲。那些属于 `llama_context`。

> 本章所有 `path:line` 基于当前仓库快照，行号仅供参考；函数名和文件名是稳定的锚点。

## 4.1 加载流水线：loader 交货，model 上架

回到 `src/llama.cpp` 里的 `llama_model_load`。这是整个加载流程的中枢，只有二十来行，但每一行都对应一个阶段（`src/llama.cpp:270` 附近）：

```cpp
llama_model_loader ml(metadata, set_tensor_data, set_tensor_data_ud, fname, splits,
                      file, params.load_mode, params.check_tensors,
                      params.no_alloc, params.load_mtp, ...);
ml.print_info();
std::unique_ptr<llama_model> model_ptr(llama_model_create(ml, params));
```

注意这里的分工。第 2 章的 [llama_model_loader](02_llama_model_loader.md) 是**仓库管理员**：它拿着文件句柄、装箱单（第 1 章的 [gguf_context](01_gguf_context.md)）、以及一张"每个张量在文件第几个字节"的偏移表。它自己不理解"什么是注意力头"。

而 `llama_model_create` 是**工厂**：它读一下 `ml.get_arch()`，然后按架构名分派到具体子类——`llama_model_llama`、`llama_model_qwen3`、`llama_model_deepseek2`……这些子类都继承自 `llama_model_base`，因此 `llama_model_load` 后面可以用统一接口调用它们：

```cpp
model->load_hparams(ml);
model->load_vocab(ml);
model->load_stats(ml);
model->print_info();
// ... vocab_only 时到此为止
model->load_tensors(ml);
```

四步，顺序不能乱。这个顺序本身就是本章最重要的设计决策，4.3 节会解释为什么。

## 4.2 它到底存了什么

打开 `src/llama-model.h`，`struct llama_model` 的字段可以分成四堆：

**第一堆：身份标签。** `llm_arch arch`（`LLM_ARCH_LLAMA`、`LLM_ARCH_QWEN3`……）告诉代码"这模型长什么样"；`llm_type type`（`LLM_TYPE_7B`、`LLM_TYPE_8x7B`、`LLM_TYPE_30B_A3B`）只是一个**规格标签**，纯给人看的，不参与计算。那个 enum 从 `LLM_TYPE_14M` 一路排到 `LLM_TYPE_2_8T_A50B`，像一份模型尺寸的花名册（`src/llama-model.h:28` 起）。

**第二堆：超参数。** 一个 `llama_hparams hparams`，里面是 `n_embd`、`n_layer()`、`n_head()`、`n_head_kv()`、`n_ff`、`n_ctx_train`、`f_norm_rms_eps`、rope 的各个缩放参数、`n_expert`、`n_expert_used`……这是整台大脑的**电气规格表**。

**第三堆：词表。** 一个 `llama_vocab vocab`，第 3 章 [llama_vocab](03_llama_vocab.md) 的主角。它挂在 model 下面，因为词表大小 `n_vocab` 直接决定 embedding 矩阵的第二维。

**第四堆：权重指针。** 这是最大的一块：

```cpp
struct ggml_tensor * tok_embd   = nullptr;
struct ggml_tensor * output_norm = nullptr;
struct ggml_tensor * output      = nullptr;
std::vector<llama_layer> layers;
```

注意：**不是一个 `void*` 大块内存**。每个权重都是一个独立的 `ggml_tensor *`，自带 shape、type、stride 和数据指针。这个选择贯穿整个项目——它让"第 17 层的 Q 权重"这种访问变成一次数组下标加一次成员访问，而不是手工算偏移。

打个比方：`llama_model` 像一栋**已经建好的公寓楼**。`hparams` 是建筑图纸（几层、每层几户），`layers` 是每户的门牌号，`ggml_tensor *` 是指向每户家具的地址。而 `llama_context` 是**住进去的人**——不同的住户（context）共用同一栋楼，但各过各的日子。

## 4.3 为什么 hparams 和 tensors 必须是两遍

看 `src/models/llama.cpp:3` 的 `load_arch_hparams`：

```cpp
void llama_model_llama::load_arch_hparams(llama_model_loader & ml) {
    uint32_t n_vocab = 0;
    ml.get_key(LLM_KV_VOCAB_SIZE, n_vocab, false)
        || ml.get_arr_n(LLM_KV_TOKENIZER_LIST, n_vocab, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    // ... 按 n_layer 猜一个 llm_type
}
```

这里只读元数据（KV 对），不碰任何一个权重字节。为什么必须先做这一步？因为下一阶段的每一行都依赖它：

```cpp
tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"),
                         {n_embd, n_vocab}, 0);
```

`{n_embd, n_vocab}` 里的两个数，都得从 `hparams` 来。如果先建张量再读超参，你连"这个张量该是多大"都不知道，更别说校验文件里的形状对不对了。

所以顺序是硬的：**先读地址簿，再按地址簿取货**。`load_arch_hparams` 填 `hparams`，`load_arch_tensors` 用 `hparams` 去创建张量（`src/models/llama.cpp:40` 附近开始）。

顺带一提，`load_arch_hparams` 里那个 `switch (hparams.n_layer())` 是纯粹的**启发式猜测**：40 层猜 13B，80 层且 `n_head == n_head_kv` 猜 65B，否则 70B。猜错了不影响计算，只影响日志里打印的型号名。这是刻意的——`llm_type` 不参与任何运算路径。

## 4.4 逐层构造：一个 for 循环，两种分支

`load_arch_tensors` 的骨架非常朴素：

```cpp
for (int i = 0; i < n_layer; ++i) {
    auto & layer = layers[i];
    layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i),
                                    {n_embd}, 0);
    create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head,
                      n_embd_k_gqa, n_embd_v_gqa, 0);
    layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i),
                             {n_embd_head_k * n_head, n_embd}, 0);
    // ...
}
```

三个细节值得停下来看。

**`tn(...)` 是名字生成器。** `tn(LLM_TENSOR_ATTN_NORM, "weight", 17)` 会拼出 `blk.17.attn_norm.weight` 这样的字符串，然后交给 loader 去 `weights_map` 里查。这就是为什么 GGUF 里的张量名必须严格匹配——拼错一个点，加载就失败。

**`create_tensor_qkv` 隐藏了 QKV 的存储差异。** 有些模型（原始的 LLaMA）把 Q、K、V 存成三个独立矩阵 `wq` / `wk` / `wv`；有些模型（很多量化版本和推理优化版）融合成一个大矩阵 `wqkv`。这个 helper 负责判断当前文件是哪一种，然后填充不同的字段。调用方不需要知道。

**最后一个参数是标志位。** `0` 表示"必需，缺了就报错"。而可选张量会传 `TENSOR_NOT_REQUIRED`：

```cpp
layer.wo_b = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "bias", i),
                           {n_embd}, TENSOR_NOT_REQUIRED);
```

绝大多数 LLaMA 系模型的注意力没有 bias，但代码不能假设。`TENSOR_NOT_REQUIRED` 让缺失变成 `nullptr`，图构建时再判断。

## 4.5 TENSOR_DUPLICATED：一个指针，两顶帽子

`load_arch_tensors` 里有一段特别值得读：

```cpp
output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"),
                       {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
if (output == NULL) {
    output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"),
                           {n_embd, n_vocab}, TENSOR_DUPLICATED);
}
```

大模型通常在最后有一个独立的 `output.weight`（lm_head），和输入 embedding 矩阵是两份不同的参数。但小模型为了省参数，会**把输入 embedding 矩阵转置复用**作为输出投影——这叫 tied word embedding。

`TENSOR_DUPLICATED` 告诉 loader："这个张量已经在文件里被读过了，别再复制一份数据，把指针指向原来那块就行。"对 7B 模型来说，这能省下 `4096 × 152064 × 2 字节 ≈ 1.2 GB`。对 1B 模型来说，这是能不能塞进手机的分水岭。

## 4.6 MoE：同一份代码，靠 nullptr 分叉

最精彩的地方是 FFN 部分：

```cpp
if (n_expert == 0) {
    layer.ffn_gate = create_tensor(..., {n_embd, n_ff}, 0);
    layer.ffn_down = create_tensor(..., {n_ff, n_embd}, 0);
    layer.ffn_up   = create_tensor(..., {n_embd, n_ff}, 0);
} else {
    layer.ffn_gate_inp  = create_tensor(..., {n_embd, n_expert}, 0);
    layer.ffn_gate_exps = create_tensor(..., {n_embd, n_ff, n_expert}, ...);
    layer.ffn_down_exps = create_tensor(..., {n_ff, n_embd, n_expert}, 0);
    layer.ffn_up_exps   = create_tensor(..., {n_embd, n_ff, n_expert}, 0);
}
```

同一栋楼，Dense 模型和 MoE 模型用的是**同一个 `llama_layer` 结构体**。区别只有两点：形状多了一维 `n_expert`，字段名多了 `_exps` 后缀（还有一个 `ffn_gate_inp` 路由器）。

后来在图构建的时候，判断依据就一句：`layer.ffn_gate_inp == nullptr` 就是 dense。用空指针表达"这层没有专家"，比加一个 `bool is_moe` 字段或者搞个继承体系都便宜——毕竟 `llama_layer` 里本来就有一百多个可能为空的指针，多一个不算什么。

顺带说，后面的 `if (hparams.n_ff_shexp > 0)` 分支是给 Granite MoE 这类"共享专家"架构准备的——所有 token 都会走一遍的专家，和路由专家并列存放。

## 4.7 整个加载的时序

把上面这些串起来，一次 `llama_model_load_from_file` 的完整对话是这样的：

```mermaid
sequenceDiagram
    participant L as Loader
    participant M as Model
    participant H as HParams
    participant V as Vocab
    participant B as Backend

    M->>L: Open file and parse metadata
    L-->>M: Architecture name and key value pairs
    M->>H: Fill embedding width layer count head count rope settings
    M->>V: Load token list scores and merge rules
    M->>L: Request tensor by layer name and expected shape
    L->>L: Check shape against metadata
    L-->>B: Allocate buffer and copy weight bytes
    B-->>M: Return tensor pointer
    M->>M: Attach pointer to the layer slot
    M-->>M: Repeat for every layer
```

注意最后三步在循环里重复 `n_layer × (每层张量数)` 次。一个 32 层的 LLaMA，每层大概 9 到 12 个张量（加上可选的 bias 和 rope 因子），总共三百多次分配。

## 4.8 静态，所以只读

现在来看最关键的一句话。`src/llama-context.h` 里，`llama_context` 的成员声明是：

```cpp
const llama_model & model;
```

**引用 + const。** 不是 `llama_model *`，不是 `std::shared_ptr<llama_model>`。这意味着：

1. 一个 `llama_model` 可以被任意多个 `llama_context` 同时引用。
2. 通过 context 永远改不动 model。
3. context 的生命周期必须短于 model——`llama_model_free` 的时候所有 context 必须已经销毁。

这个设计直接决定了 llama.cpp 的**部署形态**：一个 `llama-server` 加载一次权重（4 GB），开 8 个 slot（8 个 context），内存只多出 KV cache 和计算缓冲，而不是 8 × 4 GB。这是"服务端并发"和"本地单机跑一个"能共用同一套代码的根本原因。

代价也很明确：**所有每次推理会变的东西，都必须挤进 `llama_context`**。翻一眼 `src/llama-context.h` 就知道那有多挤——logits 缓冲、embeddings 缓冲、KV cache 指针、backend scheduler、threadpool、采样器表、output_ids、swap 列表、各种事件对象……context 是个巨大的、可变的、per-request 的怪物。而 model 干干净净，一辈子不变。

## 4.9 print_info：给人类看的那一面

加载快结束时有一句 `model->print_info()`。你在终端看到的就是它：

```
llm_load_print_meta: model type   = 8B
llm_load_print_meta: model params = 8.03 B
llm_load_print_meta: n_ctx_train  = 131072
llm_load_print_meta: n_embd       = 4096, n_layer = 32, n_head = 32, n_head_kv = 8
llm_load_print_meta: n_ff         = 14336
llm_load_print_meta: type         = Q4_K - Medium
```

前几行的数据来源正好对应本章讲的四堆内容：`llm_type` 是身份标签，`model params` 是 loader 统计的元素总数，`n_ctx_train` / `n_embd` / `n_layer` / `n_head` 来自 `hparams`，`type` 来自 loader 的 `ftype`。

有个细节很妙：`n_head = 32, n_head_kv = 8` 这一行说明这是 **GQA**（分组查询注意力），4 个 Q 头共享 1 组 KV。这个比例直接决定 KV cache 的大小——第 6 章 [llama_kv_cache](06_llama_kv_cache.md) 会用到它。

## 设计取舍

**为什么权重是一堆散装指针，而不是一整块 buffer？**

散装的好处：每个张量有名字（调试时 `ggml_get_name(t)` 直接打印 `blk.17.attn_q.weight`）、有类型（可以在同一模型里混用 Q4_K 和 F16）、可以放在不同 backend（前 20 层在 GPU、后 12 层在 CPU，或者专家权重放 CPU 内存）。第 8 章 [ggml_backend_t](08_ggml_backend_t.md) 会展开这一点。

代价是**字段爆炸**。`struct llama_layer` 里有一百多个 `ggml_tensor *` 成员——从 `attn_norm` 到 `dflash_ctx_mix`，覆盖几十种架构的所有可能张量。算一下开销：120 个指针 × 8 字节 = 960 字节/层，32 层约 30 KB。相对 4 GB 权重是零。所以内存上无所谓，**贵的是维护成本**：每加一个新架构，都可能要往这个结构体里加几个字段，而所有架构共享它。

**为什么 hparams 和 tensors 分两遍？**

因为张量的名字和形状都依赖超参数。你不可能在不知道 `n_embd` 的情况下问 loader 要 `{n_embd, n_vocab}` 形状的 embedding 矩阵。

代价是**无法流式加载**：必须先把整个 KV 区读完（通常几 MB），才能开始搬第一个权重字节。对 4 GB 模型来说这几 MB 的额外延迟可以忽略；但如果有人想做一个真正的边下边加载，这个两阶段结构就是障碍。

**为什么 model 不可变，而不是把 KV cache 也放进去？**

如果 KV cache 在 model 里，那么"一个模型服务多个会话"就必须做共享内存管理，一崩全崩。分开之后，context 崩了直接销毁重建，model 毫发无损。

代价是 context 变成了一个两千行的巨型结构体，里面塞了二十几个 `std::vector` 和 `unique_ptr`。新人第一次打开 `llama-context.h` 大概率会晕。

**mmap 下会发生什么？**

`llama.cpp` 里有一句注释很说明问题：`t_load_us` 会被清零，"loading time will be recalculated after the first eval, so we take page faults deferred by mmap() into consideration"。

这就是 mmap 模式的真面目：加载时只建立映射，不读数据。第一次前向传播时每碰一个页就触发一次 page fault，从磁盘读 4 KB。**首 token 延迟会因此暴涨几秒到几十秒**，但之后权重留在 page cache 里，就快了。这套设计把加载成本摊到了推理里，用户体验上是"看起来秒开，实际上第一个请求很慢"。`t_load_us` 重算就是承认这件事。

**MoE 靠 nullptr 分叉，代价是什么？**

省了一次虚函数调用，也省了一个 `bool` 字段。但判断逻辑散落在图构建代码各处——`models/llama.cpp` 里一句 `if (model.layers[il].ffn_gate_inp == nullptr)`，别的地方可能又是别的写法。新增架构时如果忘了初始化某个指针，它默认是 `nullptr`，会被误判成"这层没有专家"，而不是报错。

## 面试视角

**Q1：`llama_model` 和 `llama_context` 的分工是什么？为什么这样切？**

答：model 保存**静态**的东西——架构类型、超参数、词表、所有 `ggml_tensor *` 权重指针，加载后只读。context 保存**动态**的东西——KV cache、logits 缓冲、backend scheduler、采样器、当前 batch 状态。切分依据是"是否随请求变化"。收益是多个 context 可以共享一份 4 GB 权重，服务端 8 并发只需一份内存。代价是 context 变成一个巨大的、可变的、难以测试的结构体。

*常见误区*：说"model 持有 KV cache"。KV cache 在 context 里，而且是由 [llama_kv_cache](06_llama_kv_cache.md) 独立管理的对象，通过 `llama_memory_i` 接口挂到 context 上。

**Q2：为什么加载必须先 `load_hparams` 再 `load_tensors`？**

答：张量的名字和形状都依赖超参数。`blk.17.attn_q.weight` 的形状是 `{n_embd, n_embd_head_k * n_head}`，里面的三个数全部来自 `hparams`。而且加载时要拿这个形状去和 GGUF 元数据里的形状比对，形状不匹配直接抛异常——这是防止加载错模型的第一道防线。所以是严格的两阶段：先读规格表，再按规格表取货。

*常见误区*：以为两遍是为了性能（"先扫一遍算总大小"）。其实不是为了性能，是为了**依赖顺序**——名字生成器 `tn(...)` 在 `n_layer` 未知时根本没法工作。

**Q3：`TENSOR_DUPLICATED` 是干什么的？**

答：处理 tied word embedding。很多小模型不单独存 `output.weight`，而是复用 `token_embd.weight` 作为输出投影。`TENSOR_DUPLICATED` 告诉 loader"这个张量的数据已经在别处读过了，不要再分配一块内存，把指针指过去"。对 7B 模型（`n_embd=4096, n_vocab=152064`）能省约 1.2 GB；对 1B 模型这是能否跑在手机上的关键。`TENSOR_NOT_REQUIRED` 是另一回事——那是"可选，缺了就是 nullptr"。

*常见误区*：把两个标志混为一谈。`NOT_REQUIRED` 是"可以不存在"，`DUPLICATED` 是"存在但别复制数据"。

**Q4：一个 `llama_model` 能同时被多少个 context 用？有什么限制？**

答：代码上没有硬上限，实际受内存和调度限制。因为 `llama_context` 里是 `const llama_model &`，所以 model 必须比所有 context 活得久——`llama_model_free` 时必须先销毁全部 context，否则是悬垂引用。

*常见误区*：以为并发场景下需要给每个 context 加载一份模型。不是的，权重是只读共享的，每个 context 只额外占 KV cache 和计算缓冲。真正需要多份的场景是**不同量化**或**不同 LoRA**——那才是不同的 model。

**Q5：GGUF 里声明的张量形状和代码里写的不一致会怎样？**

答：`llama_model_loader::check_tensor_dims` 会在 `create_tensor` 里被调用，比对期望的 `ne[]` 和文件里的实际维度。不一致就抛 `std::runtime_error`，被 `llama_model_load` 的 catch 块捕获，最终打印 `error loading model: ...` 并返回 `nullptr`。这是"加载期失败"而不是"推理期崩溃"——非常重要的设计，因为推理期崩溃通常表现为段错误或静默错误输出，极难排查。`TENSOR_ALLOW_RESHAPE` 标志允许某些张量在元素总数不变的前提下改变维度划分（主要用于量化块的对齐）。

*常见误区*：以为会"自动适配"。不会，llama.cpp 在形状上是严格校验的，因为形状错了之后 `ggml_mul_mat` 会算出垃圾数据而不报错。

## 下一章

现在你有一台装好的大脑：`hparams` 知道它有多宽，`layers` 知道每层权重在哪，`vocab` 能做翻译。可是它一次只认一个整数序列。当 10 个用户同时发消息、每个 prompt 有 512 个 token、还要把长 prompt 切成多个 micro-batch 分次喂进去的时候，这些 token 要怎么打包成一个矩形送进计算图？哪些 token 要输出 logits，哪些不用？多个序列怎么在同一个 batch 里互不干扰？

这就是下一章 [llama_batch](05_llama_batch.md) 要解决的问题。