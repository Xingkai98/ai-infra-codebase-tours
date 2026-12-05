# 第 1 章：gguf_context

你从 Hugging Face 下载了一个 4GB 的模型文件，扩展名是 `.gguf`。你运行 `llama-server -m model.gguf`，几秒钟后开始生成文本。

这中间发生了什么？加载器怎么能在一堆二进制字节里，精准地找到第 17 层的 Q 权重？怎么知道它用的是什么归一化、多少个头、词表有多大？

答案就是 **`gguf_context`**。它就像你拆家具前看的那张**装箱单**：它不搬家具，不组装螺丝，只告诉你“这块板在第 3 号箱，那块在 7 号箱”。有了这张清单，真正的组装工作交给后续的加载器（[llama_model_loader](02_llama_model_loader.md)）。

## 1.1 从一个字节流到“目录”

你可以把 GGUF 文件想成一个三明治：

```
+-------------------+
|  Header            |  magic (4 bytes) + version + n_tensors + n_kv
+-------------------+
|  KV pairs          |  "llama.block_count" = 32 这样的元数据
+-------------------+
|  Tensor info       |  每个张量的名称、形状、类型、文件偏移
+-------------------+
|  Padding           |  对齐到 alignment
+-------------------+
|  Tensor data       |  真正的 float16 / Q4_K 权重字节
+-------------------+
```

前四段都是“目录”，最后一段是“货物”。`gguf_context` 的职责，就是**把前四段解析成内存里的结构化对象**，而最后一段并不拷进内存——它只记录“从第 N 个字节开始”。

这种设计很关键：模型动辄几十 GB，如果解析时把权重拷一遍，加载时间翻倍、内存浪费翻倍。所以 `gguf_context` 只保存**偏移和大小**，真正的权重字节交给 mmap 或者后续按需读取。

## 1.2 gguf_context 的内部结构

看 `ggml/src/gguf.cpp` 里的定义（大约在第 220 行附近）：

```cpp
struct gguf_context {
    uint32_t version = GGUF_VERSION;
    std::vector<struct gguf_kv> kv;
    std::vector<struct gguf_tensor_info> info;
    size_t alignment = GGUF_DEFAULT_ALIGNMENT;
    size_t offset    = 0;
    size_t size      = 0;
    void * data      = nullptr;
};
```

拆开看：

- **`version`** —— 文件格式版本。llama.cpp 只支持 v2 和 v3，读到 v1 直接报错退出。为什么？v1 的元数据布局不统一，留着会让所有读取路径都背上脏代码。
- **`kv`** —— 键值对数组。每一条 `gguf_kv` 带一个 `key` 字符串、一个 `type`（u32 / string / array 之类）和已经解析好的二进制内容。例如 `general.architecture = "llama"`、`llama.block_count = 32` 都住在这里。
- **`info`** —— 张量目录。每一条 `gguf_tensor_info` 除了名字、形状、类型，还预先塞了一个 `ggml_tensor t` 作为“形状壳子”。这样后续代码能直接查 `ggml_nbytes(tensor)` 拿到字节数，不用重复算。
- **`alignment`** —— 张量数据区的对齐边界，默认 `GGUF_DEFAULT_ALIGNMENT`（通常是 32 字节）。对齐是为了让 SIMD 读、mmap 拼接、GPU 上传都能一步到位。
- **`offset` / `size`** —— 张量数据区在文件中的起始位置和总长度。这两个值和 `info` 里的偏移量配合，能锁定每个权重在哪几个字节里。
- **`data`** —— 一个可选的裸指针，指向已经加载进内存的权重数据。绝大多数情况下是 `nullptr`，因为大家更喜欢 mmap，不把几十 GB 塞进堆。

## 1.3 解析流程：从字节到结构

解析入口在 `ggml/src/gguf.cpp:380` 附近的 `gguf_init_from_reader`。它不直接操作 `FILE`，而是接收一个 `gguf_reader` 对象。这一层抽象让同一个解析器同时支持本地文件、内存块和分片文件。

解析顺序大致如下：

```mermaid
sequenceDiagram
    participant App as App
    participant Reader as Reader
    participant Ctx as Context
    participant Loader as Loader
    participant Model as Model

    App->>Reader: Open the GGUF file
    Reader->>Ctx: Parse file header and counts
    Ctx-->>Reader: Reject bad magic or version
    Reader->>Ctx: Read key value pairs one by one
    Reader->>Ctx: Read tensor directory entries
    Ctx-->>Reader: Return populated context
    Reader-->>App: Return gguf_context pointer
    App->>Loader: Pass metadata with file path
    Loader->>Ctx: Find tensor by name and compute offset
    Ctx-->>Loader: Return file offset and shape
    Loader->>Model: Map or copy weight bytes
    Model-->>App: Model ready for inference
```

几处关键动作：

1. **魔数检查**：读前 4 个字节，必须是 `GGUF`。日志里会打印成可打印字符，方便排错（`ggml/src/gguf.cpp:408` 附近）。
2. **版本检查**：如果版本号超过当前支持的上限，或者低到 v1，直接拒绝。大端序机器读小端序文件时版本号会变成 `0x30000000` 之类——解析器专门用 `version & 0x0000FFFF` 判断是不是被端序坑了。
3. **张量数量 / KV 数量**：都做了上限检查（防止恶意文件申请几个 TB 内存）。
4. **逐个读 KV**：根据 `type` 分派到 `gguf_read_emplace_helper<T>`。重复 key 会直接报错，避免后面查找时出现二义性。
5. **逐个读张量目录**：名字、维度、类型、相对偏移，填进 `info`。

读完之后，`gguf_context` 就是一个完整的内存对象。它**不持有文件句柄**，也不持有权重字节——纯粹的“目录”。

## 1.4 谁在消费这份目录？

第一个消费者是 `llama_model_loader`。它的 `llama_tensor_weight` 构造函数（`src/llama-model-loader.h:36` 附近）有一段很典型的代码：

```cpp
const int tensor_idx = gguf_find_tensor(gguf_ctx, ggml_get_name(tensor));
if (tensor_idx < 0) {
    throw std::runtime_error(format("tensor '%s' not found in the model", ggml_get_name(tensor)));
}
offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tensor_idx);
```

注意这里有两步加法：`gguf_get_data_offset` 给出数据区在文件里的起点，`gguf_get_tensor_offset` 给出这个张量在数据区内部的相对偏移。相加就得到了**绝对文件偏移**。

紧接着是边界检查：

```cpp
if (offs + ggml_nbytes(tensor) < offs || offs + ggml_nbytes(tensor) > file->size()) {
    throw std::runtime_error(format("tensor '%s' data is not within the file bounds, model is corrupted or incomplete", ggml_get_name(tensor)));
}
```

`offs + nbytes < offs` 是在防整数溢出——如果文件超过 4GB 而有人错误地用了 `uint32_t`，这一步会提前拦住。第二个条件则检测文件被截断的情况。模型下载断了、磁盘满了，都会在这里暴露。

第二个消费者是那些**从外部提供 metadata** 的 API。`llama_model_init_from_user` 在 `src/llama.cpp` 里接收一个 `struct gguf_context * metadata` 参数，允许调用方自己解析好元数据再传给模型加载器。这在推理服务里很有用：同一份解析结果可以给多个模型实例复用，省掉重复解析头部的开销。

第三个消费者是**分片加载**。当模型被拆成多个文件（`model-00001-of-00002.gguf` 之类），每个分片都有自己的 `gguf_context`，`llama_model_loader` 会用 `uint16_t idx` 记录这个权重来自第几个分片。

## 1.5 一个容易忽视的细节：张量形状

`gguf_tensor_info` 里有一个 `struct ggml_tensor t` 成员。这不是巧合，也不是浪费。

初看之下，我们只要记录 `ne[0..3]` 和 `type` 就够了，为什么用一个 `ggml_tensor`？因为 GGML 里大量指针运算（`ggml_nbytes`、`ggml_row_size`、`ggml_type_size`）都是作用在 `ggml_tensor *` 上的。如果目录里只存离散字段，每个消费者都要临时构造一个张量、或者写一个专门版本的字节计算函数。直接存 `ggml_tensor` 把“形状”和“大小”放在同一个地方，消费者拿到就能用。

代价是 `ggml_tensor` 结构体本身不小（包含名字指针、多个维度、类型枚举、运算符等），每个张量会多占几十字节。但对于一个几万到几十万张量的模型来说，总开销在 MB 量级，相比几十 GB 的权重不值一提。

## 1.6 一份目录，多个视图

`gguf_context` 最大的价值，是它**只负责描述，不负责加载**。

这个分离带来几个直接好处：

- **不同加载策略共享同一份目录**：mmap、`mlock`、直接 I/O、从网络流式读取——目录解析一次就够了。
- **检查张量是否存在可以在真正分配内存之前进行**：`llama_model_loader` 会先用 `require_tensor_meta` 检查名字和形状，再决定要不要分配缓冲区。如果模型缺了某个必需权重，报错发生在分配内存之前，不会白白耗掉几十 GB。
- **允许外部程序只读目录做检查**：比如量化工具只需要知道有哪些张量和量化类型，不需要真的把权重跑一遍。把元数据解析分离出来让这类工具省下了大量 I/O。

## 设计取舍

**为什么把元数据和权重分开存储？**
GGUF 文件格式采用“头 + 数据”的布局，头部可以一次性完整读入内存。成本是：读取时必须先完整解析 KV 对，再做张量目录，最后才到数据区。如果某个模型有一万个 KV 条目，解析头部要花掉几百毫秒。但好处更明显：任何工具只要读最前面几十 KB 就能知道这个模型的全部结构，不必触碰海量权重。这就像一本书的目录——读目录几秒钟，读正文几小时。

**为什么用相对偏移而不是绝对地址？**
`gguf_context` 里记录的偏移量都是**相对于数据区起点**的，不是文件绝对位置。这样分片模型、内存块读取、从网络流读取都能复用同一套解析逻辑。代价是每次要用时都得做一次加法。`llama_tensor_weight` 构造函数里那两行加法就是这个代价。

**为什么对齐是 32 字节？**
`GGUF_DEFAULT_ALIGNMENT` 通常设为 32。这不是随便挑的：现代 SIMD 指令（AVX2 是 32 字节，AVX-512 是 64 字节）读取对齐数据时性能最好，GPU 的 DMA 拷贝也对齐边界更友好。把张量数据对齐到 32 字节，可以让 `mmap` 返回的指针天然满足大部分访问模式的约束。如果某个后端要求更严格的对齐（比如 64 字节），它可以通过 padding 自己解决，不需要让整个格式跟着变。

**为什么不允许重复 KV 键？**
解析时一旦发现重复键就报错退出。这是为了杜绝“后一个覆盖前一个”这种隐式行为——那样会让文件语义依赖读取顺序，导致不同工具的读取结果不一致。代价是写文件时没法用“追加后再覆盖”的方式修补元数据，必须重写整个头部。

**这个设计在什么情况下会崩？**
- **文件被截断**：边界检查会拦住，但前提是每个消费者都做了检查。`llama_tensor_weight` 做了，但自定义读取器可能忘。正确做法是尽量走统一的 `gguf_get_tensor_offset` 加 `ggml_nbytes` 这条路径。
- **超大张量数量**：`n_tensors` 做了上限保护，防止恶意文件让解析器申请 TB 级内存。但合法的大模型确实可能有十几万张量，目录本身会占几百 MB。这时候 `gguf_context` 的内存开销就不再可以忽略。
- **权重被外部修改**：`gguf_context` 一旦解析完成就不再看文件。如果在 mmap 建立之前有人改了文件，目录里记录的偏移和实际数据就对不上了。这不是 bug，而是“快照”式设计的固有假设。

## 面试视角

**Q1: `gguf_context` 和 `ggml_context` 有什么区别？**
`gguf_context` 负责**文件格式**的解析——把 GGUF 文件头读成 KV 表和张量目录，它关心的是字节偏移和元数据语义。`ggml_context` 负责**内存张量图**的管理——分配张量、管理生命周期、支持计算图。二者名字相近但职责不同。`gguf_context` 是“读文件的”，`ggml_context` 是“算图的”。在模型加载时，第一次把 `gguf_context` 的目录转成 `ggml_context` 里的张量，是加载器和模型之间的桥梁。常见错误是把它们混为一谈，说“gguf_context 用来分配权重内存”，这是错的。

**Q2: 为什么 GGUF 需要对齐？默认值是多少？**
默认对齐是 `GGUF_DEFAULT_ALIGNMENT`，通常是 32 字节。对齐允许张量数据在 mmap 之后天然满足 SIMD 访问要求，也让 GPU DMA 拷贝可以按块进行。代价是文件尾部会填充一些零字节，形成一个很小的空间浪费。如果某个后端需要更严格的对齐，它在加载时会自行做 padding，不需要改变文件格式本身。面试时可以顺带提一句：对齐是**文件格式级别的约定**，不是加载器的临时行为。

**Q3: 解析器如何防止损坏的文件导致崩溃？**
有三层防线：第一，魔数和版本检查在读取一开始就拦住非法文件；第二，KV 数量和张量数量做了上限检查，避免恶意文件触发超大内存分配；第三，`llama_tensor_weight` 构造函数里做了边界检查，包括整数溢出检查（`offs + nbytes < offs`）和文件大小检查。不过这些检查分散在各个层，不是集中在一处。边界检查的完备性依赖每个消费者自觉调用。一个常见的错误答案是“解析器会验证全部边界”，实际上 `gguf_context` 本身不持有文件大小，验证发生在 `llama_model_loader` 这一层。

**Q4: 为什么要用 `gguf_reader` 做一层抽象？**
`gguf_reader` 把“从哪里读”和“怎么解析”分开。同一个解析器可以处理本地文件、内存块、网络流或者预读进内存的分片。它的接口只有 `read<T>` 和 `seek` 几个方法，实现起来非常轻。代价是每读一个字节都要经过回调，性能略低于直接 `fread`，但相比动辄几百 MB 的头部，这点 overhead 可以忽略。这种“用一个薄回调层换来输入源无关性”的模式在解析器里很常见，类似 C++ 标准库的 `std::istream`，或者 Python 的 `io.BufferedReader`。

**Q5: 模型分片加载时，`gguf_context` 怎么配合？**
每个分片有自己独立的 `gguf_context`，`llama_model_loader` 用一个 `uint16_t idx` 记录每个权重来自哪个分片，用 `std::vector<llama_files>` 管理所有已打开的文件。加载时先用分片 0 的目录建立“全局清单”，再逐个分片把张量填进去。关键点是：**分片的元数据必须一致**——分片 0 声明了模型架构和总层数，其他分片不能再改这些值。如果分片间元数据不一致，`llama_model_loader` 会报错或者行为未定义。这也是为什么切分工具需要在每个分片里重复写入核心元数据。

**Q6: 如果 `gguf_context` 解析完成之后文件被修改，会发生什么？**
`gguf_context` 解析完就不再依赖文件句柄，但它记录的偏移量是基于文件当时的内容。如果文件后来被修改（追加、截断、重写），偏移量仍然有效但指向的内容可能已经不对。对于 mmap 加载方式，mmap 建立之前的修改会反映在映射里；建立之后的修改行为取决于操作系统，可能读到旧值、新值，或者 SIGBUS。这不是安全漏洞，而是“快照”式设计的固有假设：加载器和文件修改不应该并发发生。如果要支持热更新，必须重新建立 `gguf_context` 并重新走一遍加载流程。

## 小结

`gguf_context` 是一份关于模型文件的**结构化清单**：

- 它解析 GGUF 头部，把 KV 元数据和张量目录装进内存；
- 它不持有权重字节，只记录偏移；
- 它不关心 mmap、量化、分片这些加载策略，只保证描述准确。

下一章，我们会看到这份清单如何被 [llama_model_loader](02_llama_model_loader.md) 消费——它会根据目录找到每个权重，决定分配什么样的后端缓冲区，并把 mmap 映射好的字节真正装进模型。从“目录”到“实物”，是加载器的工作，也是我们下一章的故事。