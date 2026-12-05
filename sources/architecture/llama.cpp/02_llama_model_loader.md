# Chapter 2: llama_model_loader

你敲下 `llama-server -m Qwen3-8B-Q4_K_M.gguf`，终端开始打点：`....` 一路滚到 100%，几十秒后模型开口说话。这 4 GB 字节在这段时间里到底被谁搬动了？

第 1 章《[gguf_context](01_gguf_context.md)》已经回答了一半：文件里有一张装箱单，写着每个张量叫什么、什么形状、位于文件第几个字节。但装箱单不会自己把家具搬进屋。真正动手的是本章的主角 **`llama_model_loader`**。它扮演仓库管理员：拿着清单，一件件核对货号与尺寸，决定这件货该上哪个货架（普通内存还是显存），然后亲手搬过去。中途只要发现某件货的“地址 + 长度”已经超出仓库的墙，它会立刻停下并报错——而不是等你半夜推理时才发现地板塌了。

## 2.1 它在流水线上的位置

`llama_model_loader` 不是“加载函数的全部”，而是加载流程里那个**唯一持有文件句柄和元数据的人**。上层 `llama_model_load` 把它建出来，然后连续问它三次问题：

```cpp
llama_model_loader ml(metadata, set_tensor_data, set_tensor_data_ud, fname, splits,
                      file, params.load_mode, params.check_tensors, params.no_alloc,
                      params.load_mtp, params.kv_overrides, params.tensor_buft_overrides);
ml.print_info();                      // ① 打印张量数、字节数、量化类型
model->load_hparams(ml);              // ② 读超参数，只碰 KV
model->load_vocab(ml);                // ③ 读词表，只碰 KV
model->load_tensors(ml);              // ④ 真正搬权重
```

这四步的顺序很重要：**先只读元数据，再读张量**。因为“第 5 层的 Q 权重应该有多大”这件事，本身要由超参数算出来。没有 `n_embd` 和 `n_head`，你就不知道该去清单上找 `[4096, 4096]` 还是 `[4096, 1024]`。

这三个阶段的消费方分别是第 4 章的模型结构、第 3 章的词表和 `GGML` 张量本身。注意 `ml` 是**同一个对象**贯穿全程——它不是“读一遍文件的新手”，而是一个持续在岗的管理员。（这段流水线在 `src/llama.cpp` 的 `llama_model_load` 里，具体行号「待核」。）

## 2.2 构造函数：上岗第一天的盘点

构造函数的第一件事不是读权重，而是**给文件里的每一个张量建档**。建档逻辑就写在 `llama_tensor_weight` 的构造函数里，短得惊人：

```cpp
const int tensor_idx = gguf_find_tensor(gguf_ctx, ggml_get_name(tensor));
if (tensor_idx < 0) { throw std::runtime_error("tensor ... not found"); }

offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tensor_idx);
if (offs + ggml_nbytes(tensor) < offs || offs + ggml_nbytes(tensor) > file->size()) {
    throw std::runtime_error("... model is corrupted or incomplete");
}
```

（`src/llama-model-loader.h:40`、`src/llama-model-loader.h:44`、`src/llama-model-loader.h:45`）

这里有三层意思，每一层都值得停一下：

1. **偏移是两段相加**。GGUF 里记录的张量偏移是相对于数据区起点的，不是相对于文件起点。所以必须先加 `gguf_get_data_offset`。这是新手最容易写错的一行。
2. **`offs + nbytes < offs` 是在防整数溢出**。如果文件被截断或元数据被篡改，`offs` 可能是个接近 `SIZE_MAX` 的值，加完就绕回小数字，直接判“没越界”。这个比较是仓库管理员的最后一根安全带。
3. **检查发生在“建档”时，而不是“搬运”时**。这就是 fail-fast：宁可启动时报一句 `model is corrupted or incomplete`，也不要等跑到第 17 层时才段错误。

这些档案最终被放进一个按名字索引的表里：

```cpp
std::map<std::string, llama_tensor_weight, weight_name_comparer> weights_map;
```

（`src/llama-model-loader.h:126`）

注意第三个模板参数——一个自定义比较器。它用 `sscanf(a.c_str(), "blk.%d.", &a_layer)` 把张量名里的层号抠出来（`src/llama-model-loader.h:56`），先按层号排，再按字典序排。为什么要多此一举？因为后面按顺序读盘时，**同一层的张量在文件里往往也是相邻的**，按层排序能让读取更接近顺序 IO，而不是在 4 GB 文件里反复横跳。这是一个典型的“用一行 `sscanf` 换磁盘寻道次数”的小把戏，代价是它对命名格式有硬假设——如果哪天模型不再用 `blk.N.` 前缀，排序就退化成纯字典序，只损失性能不损失正确性。

## 2.3 把元数据翻译成超参数：get_key 家族

第二类职责是把清单上的 KV 对变成结构体字段。loader 暴露了一整族模板方法：

```cpp
template<typename T> bool get_key(const std::string & key, T & result, bool required = true);
template<typename T> bool get_key(enum llm_kv kid, T & result, bool required = true);
```

（`src/llama-model-loader.h:209`、`src/llama-model-loader.h:212`）

两个重载分别接受**字符串键**和**枚举键**。枚举版本来自 `LLM_KV`，把 `LLM_KV_VOCAB_SIZE` 翻译成 `llama.vocab_size` 这样的实际名字——把“键名拼写”这个易错点集中到一处。第三个参数 `required` 是关键：设为 `false` 时，键不存在会返回 `false` 而不是抛异常，让调用方能写“二选一”的兼容逻辑。真实用例在 Llama 架构里：

```cpp
uint32_t n_vocab = 0;
ml.get_key(LLM_KV_VOCAB_SIZE, n_vocab, false)
    || ml.get_arr_n(LLM_KV_TOKENIZER_LIST, n_vocab, false);
```

（`src/models/llama.cpp:5`）

读作：“先看有没有显式的 `vocab_size`；没有的话，数一数 tokenizer 数组有多长。”这就是仓库管理员的日常——清单版本不统一时，用备用字段兜底，而不是直接崩。

顺带一提，构造参数里有 `kv_overrides`（`src/llama-model-loader.h:127`）。它允许命令行强行覆盖某些超参数，比如把 `n_ctx_train` 改大。设计上它只影响“读出来的值”，不影响文件本身——loader 是只读的。

## 2.4 create_tensor：本章的心脏

真正好玩的是第三阶段。模型代码不再“读文件”，而是像点菜一样报名字：

```cpp
tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
if (output == NULL) {
    output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
}
```

（`src/models/llama.cpp:37`、`src/models/llama.cpp:41`、`src/models/llama.cpp:45`）

`create_tensor` 的签名在 `src/llama-model-loader.h:240`，它干五件事：

1. **拼名字**。`tn(LLM_TENSOR_TOKEN_EMBD, "weight")` 生成 `token_embd.weight`；带层号的会生成 `blk.0.attn_q.weight`。
2. **拿元数据**。用 `get_tensor_meta` 去清单里查——查不到，且调用方标了 `TENSOR_NOT_REQUIRED`，就返回 `nullptr`；否则抛异常。
3. **校验形状**。`check_tensor_dims`（`src/llama-model-loader.h:234`）把清单里记录的 `ne[]` 和代码期望的形状逐一比对。这一步是“尺寸对不对”的答案所在：如果文件是 4096 维而代码以为是 5120 维，说明你的 GGUF 和这份代码不匹配，越早发现越好。
4. **挑货架**。根据名字后缀（`_exps` 走专家权重、`output` 走输出层、其余走普通层）和 `tensor_buft_overrides`，决定这个张量该进哪种 buffer type。用户传 `-ngl 99` 时，这一层就把大部分层判给 GPU buffer。
5. **分配并登记**。在对应的 `ggml_context` 里建张量，累加 `n_elements` / `n_bytes`。

第 4 步的“挑货架”不是每个张量单独调一次 `malloc`。loader 维护了一张按 buffer type 分组的 map：

```cpp
struct ctx_key { ggml_backend_buffer_type_t buft; bool lazy; };
std::map<ctx_key, ggml_context_ptr, ctx_key_comparator> ctx_map;
```

（`src/llama-model-loader.h:165`）

也就是说：**同一个 backend 的所有权重，最终会被塞进同一个大 buffer**。这是性能上的关键决定——GPU 上每次分配都要和驱动打交道，几百个张量各分一次会慢得离谱；合并成十几个大分配，启动时间能差出好几倍。

还有一个细节藏在 `matmul_weight_bufts`（`src/llama-model-loader.h:168`）：量化张量的 scale 必须和它的矩阵权重放在**同一种 buffer** 上，否则算子跑起来会因为跨设备访问变慢。所以 loader 要额外记住“这个名字的权重用了哪个 buft”，供后续 scale 张量按图索骥。

### flags：一个 int 里塞下的六种例外

`create_tensor` 的最后一个参数是位标志，定义在 `src/llama-model-loader.h:65` 起：

| 标志 | 含义 | 典型场景 |
|---|---|---|
| `TENSOR_NOT_REQUIRED` | 找不到就返回 `nullptr` | 可选 bias、旧版模型没有的 norm |
| `TENSOR_DUPLICATED` | 复用已有张量的数据 | tied embedding |
| `TENSOR_SKIP` | 建个空壳占位，不读数据 | 训练时才用的槽位 |
| `TENSOR_ALLOW_RESHAPE` | 形状不同但元素数相同就接受 | 转置过的权重 |
| `TENSOR_READ_LAZY` | 按行按需读（`src/llama-model-loader.h:70`） | PLE / engrams 这类巨大的 embedding |
| `TENSOR_NO_SCALE` | 这个权重没有量化 scale | 已经是 F32 的张量 |

`TENSOR_DUPLICATED` 出现在上面那段代码里不是巧合：Llama 系模型经常把输入 embedding 和输出投影绑成同一块权重（tied embeddings）。文件里只有一份 `token_embd.weight`，但模型需要两个指针。管理员的做法不是复制 4 亿个浮点数，而是**两个名字指向同一份数据**——省内存，也省一次读盘。

## 2.5 真正的搬运：load_all_data

元数据、形状、货架都定好之后，才轮到搬货。入口是 `load_all_data`（`src/llama-model-loader.h:267`），它按 buffer 逐个处理，中间通过 `load_data_range`（`src/llama-model-loader.h:264`）取数据。取数据有两条路径：

- **mmap 路径**：文件被映射进地址空间，`load_data_range` 直接返回映射里的指针，然后通过 `set_tensor_data` 把这段字节拷到设备 buffer。零次 `fread`，但会触发缺页中断。
- **read 路径**：不开 mmap 时，`load_data_range` 把数据读进一块临时 buffer 再拷走。多一次内存拷贝，但页面不会被内核长期占用。

`use_mmap` / `use_direct_io` 就是构造时根据 `params.load_mode` 定下的（`src/llama-model-loader.h:80`）。选择 mmap 之后，进程的 RSS 不会暴涨，页缓存还能被同一台机器上的第二个进程共享——这是本地跑多个 llama-server 实例时省内存的主要原因。代价是首次推理要付缺页的账，所以 `src/llama.cpp` 里那句“loading time will be recalculated after the first eval”并非随手一写。

搬运过程中 loader 一直在更新 `size_done` / `size_data` 两个计数（`src/llama-model-loader.h:139`），进度回调就是靠这两个数算出百分比。你终端里那一串点，本质上是这两个 size_t 的比值。

下面这张图把整个生命周期串起来：

```mermaid
sequenceDiagram
    participant U as Caller
    participant L as Loader
    participant G as GGUF
    participant M as WeightMap
    participant B as Backend

    U->>L: Construct loader with the file name
    L->>G: Read key value pairs and tensor table
    G-->>L: Names shapes types and offsets
    L->>M: Record name offset and size for every tensor
    M-->>L: Report any tensor that falls outside the file
    U->>L: Ask for each layer tensor by name
    L->>M: Look up the recorded weight
    M-->>L: Return offset and size
    L->>B: Allocate one host buffer per buffer type
    L->>B: Stream bytes into the tensor
    B-->>U: Weights ready in memory
```

## 2.6 出问题时的线索

管理员还负责“事后追责”。`print_info()` 会打印张量数、总字节数、量化类型（`ftype_name()`，`src/llama-model-loader.h:274`）。更细的线索是这几个字段：

```cpp
size_t n_tensors_moved = 0;
std::string first_tensor_moved_name;
ggml_backend_buffer_type_t first_moved_from_buft = nullptr;
```

（`src/llama-model-loader.h:171` 起）

它们记录“有多少张量因为目标 backend 不支持这个算子，被迫换了个货架”。如果你看到 `n_tensors_moved` 很大，说明模型的部分权重没按预期落到 GPU 上——这正是排查“为什么显存没用满但速度很慢”的第一现场。同时 `print_info()` 输出的 `n_created` 与 `n_tensors` 若不一致，通常意味着某些 `TENSOR_NOT_REQUIRED` 的张量确实不在文件里，属于正常；但如果差了成百上千个，就要怀疑 GGUF 和代码版本对不上。

至此，loader 的工作结束了：一个填满的 `weights_map`、一组分配好的 backend buffer、一份校验过形状的张量清单。它把这三样交给第 4 章的 `llama_model`，然后退场。

## 设计取舍

**为什么把边界检查放在建档时，而不是读取时？**
放在读取时的好处是启动快——不用遍历全表。但代价是错误暴露得太晚：用户可能已经等了 30 秒，读到第 20 层才崩。当前设计选择在构造 `llama_tensor_weight` 时就对每个张量做一次 `offs + nbytes` 判断（`src/llama-model-loader.h:45`），成本是几万次整数加法（相对 4 GB IO 可以忽略），换来的是“损坏文件在第 0 秒就报错”。这个取舍在移动端尤其明显——SD 卡上的 GGUF 被截断是真实存在的场景。

**为什么用字符串键而不是张量索引？**
用索引更快、更省内存。但 GGUF 是自描述格式，不同架构的张量集合差异巨大，代码必须能“按需取”。如果按索引，模型代码就要硬编码“第 37 号是第 5 层的 Q 权重”——这会让新架构的适配工作变成噩梦。代价是名字比较和哈希开销：几万个张量每次查找都要比字符串，`weights_map` 因此在 `llama-model-loader.h:126` 上付出了可观的常数。缓解办法是排序 + `std::map`，让相邻层的查找落在相近的位置，对缓存友好一些。

**为什么按 buffer type 合并分配？**
替代方案是每个张量一次 `ggml_backend_buft_alloc_buffer`。这会带来两个问题：GPU 驱动分配有固定开销（毫秒级），几百个张量就是几百毫秒；而且 backend 对 buffer 数量可能有上限。合并成 `ctx_map`（`src/llama-model-loader.h:165`）里的十几个大块，分配次数降到两位数。代价是**灵活性**：同一块 buffer 里的张量生死与共，无法单独释放某一个。对只读的权重这不是问题，但对于想动态换 LoRA 的场景就不合适——这也是为什么 LoRA 走的是另一套适配器路径而不是复用 loader。

**mmap 默认开启值不值？**
值，但要看场景。省一次全量拷贝、支持多进程共享页缓存，这两点在本地部署里非常划算。代价是首次推理的缺页成本被记到了推理时间里，表现为“第一个 token 特别慢”。如果模型跑在 NFS 或慢速 SD 卡上，mmap 的随机缺页可能反而比顺序 `fread` 更糟——这就是 `LLAMA_LOAD_MODE_DIRECT_IO` 存在的理由。没有普适答案，只有“你的存储是什么”。

**加载是单线程 I/O，扩展性有限。**
`load_all_data` 是一个顺序循环，`size_done` 单调递增。想加速只能靠并行读 + 多 buffer，但那会让进度条语义变复杂（多个线程的完成度如何合并？）以及 mmap 缺页竞争。当前的实现选择了简单可预测，代价是极快的 NVMe 上也吃不满带宽。

## 面试视角

**Q1：GGUF 里记录的张量偏移是相对于文件起点还是数据区起点？**

答：相对于数据区起点。`gguf_get_tensor_offset` 返回的是相对偏移，必须加上 `gguf_get_data_offset` 才是文件内绝对位置（`src/llama-model-loader.h:44`）。之所以这么设计，是因为 header 和 KV 段的长度随元数据变化，把偏移做成相对量可以让写入方在不知道最终布局时先占位。代价是每个读者都必须记得加这个基数——漏加的表现是“读到了完全错乱的浮点数，但程序不崩”，非常难查。

常见错误：直接用偏移去 `fseek`，在小模型上碰巧能跑（因为数据区起点恰好对齐到某个小值），换大模型立刻爆炸。

**Q2：为什么边界检查里要写 `offs + nbytes < offs`？**

答：防整数回绕。`offs` 和 `nbytes` 都是 `size_t`，如果文件被恶意构造或截断，两者相加可能溢出回一个小值，从而绕过 `> file->size()` 的判断。加上这次比较，等于问“加完之后变小了吗”，变小就说明溢出。这是一个 C/C++ 里处理不可信长度的标准套路，同样的写法在 `gguf.cpp` 的读取逻辑里也能看到。

常见错误：只写 `offs + nbytes <= file->size()` 就认为安全，忽略了溢出分支。

**Q3：mmap 加载的权重能被 GPU backend 直接使用吗？**

答：不能。mmap 只是把文件映射进**主机地址空间**，GPU 需要的是设备显存里的 buffer。所以 `load_data_range` 拿到主机指针后，仍然要通过 `set_tensor_data` 把字节拷贝到设备 buffer（`src/llama-model-loader.h:264`）。mmap 省掉的是“read 到临时 buffer”这一次拷贝，不是“拷贝到设备”那一次。真正零拷贝的路径需要 `buffer_from_host_ptr` 这类能力，而它要求设备支持统一寻址——多数独立显卡不满足。

常见错误：以为开了 mmap 就不占内存。实际上页缓存仍然占，只是计入 page cache 而非进程 RSS，且可被回收。

**Q4：`create_tensor` 为什么要传期望形状？不能从文件里读出来就用吗？**

答：因为形状是**语义**，不只是数字。文件里写着 `[4096, 4096]`，但代码需要知道这是 Q 权重还是 O 权重，才能决定它在图上怎么连。`check_tensor_dims`（`src/llama-model-loader.h:234`）做的是“双向确认”：代码说我要 `[n_embd, n_ff]`，文件说我有 `[4096, 14336]`，两边对上才继续。如果不对，最可能的原因是模型架构版本不匹配，或者把 Q4_K_M 和 Q8_0 的元数据张冠李戴。早失败远好于跑到第 3 层时算子报 shape mismatch。

常见错误：认为形状校验是性能负担。实际上它是几万次整数比较，相对于读 4 GB 完全可忽略。

**Q5：`TENSOR_DUPLICATED` 和 `TENSOR_SKIP` 有什么区别？**

答：`DUPLICATED` 表示“这个张量的数据已经由另一个张量读进来了，我只要一个指向同一份数据的指针”——典型是 tied embedding（`src/models/llama.cpp:45`），两个名字一份内存，零额外开销。`SKIP` 表示“这个张量我暂时不需要数据，但要在图里留个位置”，通常用于训练相关的槽位。前者是共享，后者是占位。混淆二者的后果是：用 `SKIP` 处理 tied embedding，会导致推理时读到全零权重，输出变成乱码——而且不报错。

常见错误：看到“文件里没有 `output.weight`”就直接 panic，而正确做法是先试 `TENSOR_NOT_REQUIRED`，失败再回退到 `token_embd.weight` 并标 `TENSOR_DUPLICATED`。

## 下一站

`llama_model_loader` 只负责“把东西搬进屋”。它不知道 `token_embd.weight` 是被当成输入 embedding 还是输出投影用，也不知道 `blk.5.attn_q.weight` 在图上接哪根线——这些都属于模型结构本身。不过在结构之前，还有一个更基础的问题：那几万个 token 到底长什么样？`"hello"` 是怎么变成 `[15339]` 的？下一章《[llama_vocab](03_llama_vocab.md)》会打开词表这只黑箱，看看 loader 从 KV 里读出的 `tokenizer.ggml.*` 字段，是怎么变成一套能切词、能反解、还能处理中日韩的规则的。