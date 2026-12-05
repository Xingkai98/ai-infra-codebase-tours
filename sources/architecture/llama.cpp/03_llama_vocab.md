# Chapter 3: llama_vocab

你在终端里敲下“今天天气怎么样”，模型回了一句“看起来要下雨了”。可模型从没见过“天”这个字——它的输入层是一张 4096 × 152064 的 float 矩阵，只认识整数下标。中间那层把“天”变成 `12345`、把 `12345` 变回“天”的东西，就是本章的主角 **`llama_vocab`**。

第 2 章《[llama_model_loader](02_llama_model_loader.md)》讲完了 4GB 权重怎么从磁盘搬进内存，但那些都是数字。一个只会做矩阵乘法的模型，必须先把文字换成 token id。`llama_vocab` 就是这本字典 + 这位翻译官：输入文字，输出 token；输入 token，输出文字；顺带告诉你哪个 token 是“句号”、哪个是“结束符”、哪个应该被禁止生成。

## 3.1 它在流水线上的位置

回到 `llama_model_load`（`src/llama.cpp`）。前两章的主角依次出场：`llama_model_loader` 打开文件，解析出 GGUF 元数据，然后 `llama_model` 依次做三件事：

```cpp
model->load_hparams(ml);
model->load_vocab(ml);
model->load_stats(ml);
```

`load_vocab` 这一行之后，`llama_model` 里就多了一个 `llama_vocab` 对象，此后整个生命周期只加载一次、只读共享。它在整条链路里的位置可以这么理解：

- **前**：吃 `llama_model_loader` 从 GGUF 元数据里取出的 KV 对（`tokenizer.ggml.model`、`tokenizer.ggml.tokens`、`tokenizer.ggml.merges` 等）。
- **后**：给用户 API 提供 `llama_tokenize` / `llama_detokenize`，给采样器提供 `llama_vocab_is_eog`，给第 5 章《[llama_batch](05_llama_batch.md)》提供 token id 数组，给第 4 章《[llama_model](04_llama_model.md)》提供 `n_vocab`（输出矩阵宽度）。

它的公开接口几乎是纯查询，唯一的“写”操作就是构造时的 `load()`：

```cpp
void load(llama_model_loader & ml, const LLM_KV & kv);
```

这一行来自 `src/llama-vocab.h:109`（行号待核）。`LLM_KV` 是 llama-arch.h 里的一个 key 命名器，把“tokenizer 的 pre 类型”翻译成 GGUF 里的实际字符串键。

## 3.2 它到底存了什么：一本带索引的字典

`llama_vocab` 对外是个结构体，对内是个 **`pimpl`**：

```cpp
struct llama_vocab {
    struct impl;
    std::unique_ptr<impl> pimpl;
};
```

（`src/llama-vocab.h:249` 附近，具体行号待核。）为什么用 pimpl？因为 `llama.h` 是 C 头文件，要被无数第三方绑定（Python、Rust、Go）包含。把 `std::string`、`std::vector`、`unordered_map` 这些 C++ 容器藏进 `impl`，头文件里就只剩一个裸指针，ABI 稳定、编译快。代价是每次访问都要多一次指针跳转——对于一个每次生成都要调用几万次的对象，这点开销可以忽略。

`impl` 里大致有这么几样东西：

1. **`std::vector<token_data> id_to_token`**——下标是 token id，值是文本、分数、属性。
2. **`std::unordered_map<std::string, llama_token> token_to_id`**——反向索引，`text_to_token` 用它。
3. **`std::map<std::pair<..>, int> bpe_ranks`**——BPE 模型的合并优先级表。
4. **一堆特殊 token 的 id**：`special_bos_id`、`special_eos_id`、`special_unk_id`……
5. **`std::vector<llama_token> cache_special_tokens`** 和 piece 缓存。
6. **`std::vector<char> precompiled_charsmap`**——SentencePiece 的规范化表。

`token_data` 是这本字典的“词条”：

```cpp
struct token_data {
    std::string      text;
    float            score;
    llama_token_attr attr;
};
```

三个字段分别回答三个问题：**这个 id 长什么样**、**这个 id 有多“常见”（Unigram 模型用分数选词）**、**这个 id 属于哪一类**。

`attr` 是位标志，通常在 `llama.h` 里定义：`LLAMA_TOKEN_ATTR_NORMAL` / `UNKNOWN` / `CONTROL` / `USER_DEFINED` / `UNUSED` / `BYTE`。它是 `llama_vocab::is_control()`、`is_byte()` 这些便捷函数的底层依据。

## 3.3 三个正交的概念：类型、预分词、属性

新手最容易把这三件事混在一起，其实它们互不隶属：

| 概念 | 是什么 | 谁决定 | 典型值 |
|---|---|---|---|
| **vocab_type** | 词汇表用什么算法组织 | GGUF 里的 `tokenizer.ggml.model` | `BPE`、`SPM`、`WPM`、`UGM`、`RWKV`、`PLAMO2` |
| **pre_type** | 在 BPE 之前怎么切分原始文本 | GGUF 里的 `tokenizer.ggml.pre` | `llama3`、`gpt2`、`qwen2`、`deepseek-llm`…… |
| **token_attr** | 单个 token 的语义标签 | `tokenizer.ggml.token_type` 数组 | control、byte、user-defined |

`vocab_type` 决定**算法**：BPE 按合并规则自底向上合，SPM 按 Unigram 概率切词，WPM 按词表最长匹配。

`pre_type` 决定**切分策略**。它被定义成一个巨大的枚举，目前有 60 多种：

```cpp
enum llama_vocab_pre_type {
    LLAMA_VOCAB_PRE_TYPE_DEFAULT        = 0,
    LLAMA_VOCAB_PRE_TYPE_LLAMA3         = 1,
    LLAMA_VOCAB_PRE_TYPE_GPT2           = 7,
    LLAMA_VOCAB_PRE_TYPE_QWEN2          = 11,
    // ... 几十种模型各自的正则节奏
    LLAMA_VOCAB_PRE_TYPE_RAON           = 68,
};
```

为什么要枚举而不是直接存一个正则字符串？因为嵌入式设备、WebAssembly 上没有 `std::regex` 的高性能实现，而且正则表达式的行为在 libstdc++ / libc++ / MSVC 之间并不完全一致。用枚举 + 手写扫描器，可以让 `llama.cpp` 在没有正则库的情况下仍然保证分词结果逐字节可复现。

这三个概念只要有一个对不上，输出就是灾难：文本能跑通、不报错，但生成的句子会明显跑调。这是 GGUF 转换脚本最常见的 bug 来源。

## 3.4 双向翻译：tokenize 与 detokenize

对外最常用的两个方法，签名如下（`src/llama-vocab.h:163` 附近，待核）：

```cpp
std::vector<llama_token> tokenize(
        const std::string & raw_text,
                     bool   add_special,
                     bool   parse_special = false) const;
```

三个参数的语义很重要：

- `add_special = true`：在结果头尾插入 BOS / EOS。**prompt 的首轮**通常为 true，后续轮次为 false，否则会插出一堆重复的 BOS 干扰注意力。
- `parse_special = true`：把文本里出现的 `<|im_start|>` 之类字符串识别为特殊的 control token，而不是拆成多个普通字符 token。聊天模板拼出来的 prompt 必须开这个开关。
- 两者是独立的。`add_special=true, parse_special=false` 是“普通文本对话”；`false, true` 是“我已经把模板渲染完了，别再动它”。

反向的 `detokenize` 多一个 `remove_special` 参数，作用对称：把 control token 从输出流里剔掉，而不是打印成 `<|im_end|>` 这样的字面量。

单 token 翻译走另一条更细的通道：

```cpp
int32_t token_to_piece(
      llama_token token, char * buf, int32_t length,
      int32_t lstrip, bool special) const;
```

`lstrip` 是个容易忽略的参数：BPE 模型里有的 token 前面带一个空格（`" world"`），流式输出时如果直接拼接，会得到 `"helloworld"`。`lstrip` 告诉函数“把前导空格砍掉”，由上层控制何时砍。第 5 章《[llama_batch](05_llama_batch.md)》之后，流式界面能正确显示 `Hello world` 而不是 `Helloworld`，靠的就是这个参数。

因为 `token_to_piece` 被调用得极其频繁，还有一个返回 `const std::string&` 的缓存版本：

```cpp
const std::string & token_to_piece(llama_token token) const;
```

它首次调用时把结果存进 `impl` 里的 piece 缓存，后续直接返回引用，零分配。

## 3.5 特殊 token：给每个符号起个名字

模型内部并不区分“逗号”和“句末”，所有 token 一视同仁。但**上层逻辑**需要区分：采样器要知道哪个 token 表示“停止”，模板渲染要知道哪个是 `pad`，FIM（fill-in-the-middle）功能要知道哪个是“中间填充开始”。

`llama_vocab` 把这些查询封装成一组成员函数：

```cpp
llama_token token_bos() const;   // begin of sentence
llama_token token_eos() const;   // end of sentence
llama_token token_eot() const;   // end of turn（对话轮次）
llama_token token_eom() const;   // end of message
llama_token token_unk() const;   // unknown
```

（`src/llama-vocab.h:140` 附近，待核。）这套 API 的关键设计是：**如果模型没有定义某个特殊 token，返回 `LLAMA_TOKEN_NULL`（通常是 -1），调用方自己判断**。而不是抛异常，也不是返回 0——因为 0 在很多词表里是一个合法的普通 token。

最常被外部使用的是 `is_eog`（End of Generation）：

```cpp
if (b.bias == -INFINITY && llama_vocab_is_eog(vocab, b.token)) {
    throw std::invalid_argument("EOG tokens cannot be banned ...");
}
```

这段来自 `common/sampling.cpp`，是采样器初始化时的安全检查：用户用 logit bias 禁止某个 token 时，如果那个 token 是 EOG 之一，直接报错——因为把 EOG 全禁了，模型会永远停不下来。`is_eog` 内部会一次性检查 eos、eot、eom 三个 id，因为不同模型的“停止符”语义不一样。

另一个有用的 getter 是 `get_suppress_tokens()`，返回一个不该被采样的 token id 列表（例如某些控制 token）。同样在 `common/sampling.cpp` 里，这些 token 会被自动加上 `-INFINITY` 的 logit bias。

## 3.6 一次 tokenize 的完整旅程

把上面的部件串起来，调用 `tokenize("Hello, 世界!", add_special=true, parse_special=false)` 时，内部大致经过这几站：

```mermaid
sequenceDiagram
    participant A as Caller
    participant V as Vocab
    participant P as PreTokenizer
    participant B as BPEMerger
    participant M as Model

    A->>V: tokenize raw text with add special flag
    V->>V: normalize and select pre type
    V->>P: split text into chunks
    P-->>V: chunk list
    V->>B: merge pair with lowest rank
    B-->>V: merged tokens
    V->>V: append BOS if configured
    V-->>A: token id list
    A->>M: forward token ids as batch
```

逐步拆开：

1. **规范化**。SentencePiece 模型会先查 `precompiled_charsmap`，做 Unicode NFC 归一化、去重音、小写化。`normalizer_options` 结构体（`src/llama-vocab.h:99` 附近，待核）就是这些开关的容器：

```cpp
struct normalizer_options {
    bool nfc           = false;
    bool lowercase     = true;
    bool strip_accents = true;
};
```

2. **预分词**。根据 `pre_type` 走不同的扫描器。`LLAMA3` 用 GPT-4 风格的正则节奏，`QWEN2` 有自己的中文处理，`WHITESPACE` 直接按空白切。切出来的是“候选词块”而不是 token。

3. **BPE 合并**（如果 `vocab_type == BPE`）。对所有相邻词块对，查 `bpe_ranks`，反复合并 rank 最小的那一对，直到没有可合并的。这就是 `find_bpe_rank` 的用武之地：

```cpp
int find_bpe_rank(std::string_view left, std::string_view right) const;
```

它返回 `(left, right)` 这对合并的优先级，越小越先合。SPM 模型跳过这一步，改用 Unigram 概率 Viterbi 搜索。

4. **加特殊 token**。`add_special = true` 时，按 `get_add_bos()` / `get_add_eos()` 的配置在前面或后面塞 BOS/EOS。这两个开关同样来自 GGUF 元数据。

5. **返回**。此时的 `std::vector<llama_token>` 会被上层塞进 `llama_batch`，交给第 4 章《[llama_model](04_llama_model.md)》的 embedding 查表。

**注意第 4 步的位置**：BOS 是**最后**才加的，不参与 BPE 合并。这个顺序看起来很自然，但它是有代价的——见后面的设计取舍。

## 3.7 几个容易被忽略的字段

在 `llama_vocab` 的 getter 里，有一大批 `get_*` 开关，它们决定了 tokenizer 在边缘情况下的行为。挑几个最关键的：

- `get_add_space_prefix()`：某些 SentencePiece 模型在句首隐式加一个空格（因为训练语料里每个词前面都有空格）。
- `get_treat_whitespace_as_suffix()`：反过来的模型，把空格当成前一个词的尾巴。
- `get_metaspace_prepend_scheme()`：HuggingFace 的 `▁` 前缀策略，有 `NEVER` / `FIRST` / `ALWAYS` 三档。
- `get_clean_spaces()` / `get_remove_extra_whitespaces()`：训练时是否合并连续空白。
- `get_ignore_merges()`：快速分词时的捷径，牺牲一点点准确率换速度。

`max_token_len()` 则是一个纯粹的性能参数：告诉上层“最长 token 有多少字节”，让流式输出预先分配缓冲区，避免频繁 realloc。

这些字段的正确性直接影响输出，但它们在 GGUF 里全是可选 key——缺失时用默认值。这也是为什么不同转换工具产出的 GGUF 有时表现略有差异：不一定是 token 表错了，可能是某个开关的默认值不一样。

## 设计取舍

**为什么用枚举而不是正则表达式来描述 pre_type？**
`llama_vocab_pre_type` 有 60 多个值，每个值对应一种手写扫描器。如果用 `std::regex`，代码会短得多，但在嵌入式、WebAssembly、以及 MSVC 的 `std::regex` 实现上会遭遇三重问题：性能不可预测、Unicode 语义不一致、编译体积暴涨。枚举的代价是 `llama-vocab.cpp` 里堆了大量分支代码，好处是**分词结果在不同平台上逐字节可复现**——对一个要求“同一份 GGUF 在任何机器上生成同样结果”的项目，这是不可让渡的。

**为什么 BOS/EOS 在 BPE 之后才加？**
这是“简单优先”的选择。BOS 是特殊 token，本来就不该参与合并，先合并再追加，逻辑最直白。代价是：如果某个模型的 BOS 会参与预分词（比如它本身就是一个可合并的前缀 token），这种顺序就会产生偏差。真实世界里没人这么设计，所以社区接受了这个约定，代价就是它成了一个**隐式契约**——任何新模型如果违反，就得在 `pre_type` 里单独打补丁。

**pimpl 的成本**
每个公开方法都要过一次 `pimpl->` 指针跳转，且无法内联。对一个每次生成要调用上万次的 `token_to_piece` 来说，这是个固定开销。项目用两个手段抵消：`token_to_piece(token)` 的 `const std::string&` 重载缓存了结果，`find_bpe_rank` 用 `string_view` 避免构造临时 `std::string`。但对热路径（真正跑分词的那部分）依然有可见开销——这也是为什么社区里偶尔有人提议“把 impl 摊平”，但每次都因为 ABI 兼容性被否决。

**负载下的表现**
`llama_vocab` 是只读的，构造之后无锁。所以它天然对多线程友好：一百个并发请求同时 `tokenize` 不会有任何竞争。唯一的成本是内存：15 万词的 SPM 词表在内存里要占 30-50 MB。对于同时加载多个模型的场景，这是笔不小的开销；但相比 4GB 的权重，它是零头。

---

## 面试视角

**Q1：`llama_tokenize` 里的 `add_special` 和 `parse_special` 有什么区别？各自什么时候开？**

答：`add_special` 控制首尾是否插入 BOS/EOS，`parse_special` 控制文本里出现的 `<|im_start|>` 之类的字面量是否被识别为特殊 token 而非普通字符。首轮 prompt 通常两个都开；渲染好模板后二次拼接时，`add_special` 要关，否则会重复插 BOS。常见错误答案是“`add_special` 就是加特殊 token”——这个回答混淆了“插入”和“识别”，而后者是完全不同的代码路径。

**Q2：为什么 `token_bos()` 返回 `LLAMA_TOKEN_NULL` 而不是 0？**

答：因为 0 在很多词表里是合法的普通 token（有些是 `<unk>`，有些是句号）。如果统一返回 0，调用方就无法区分“模型没定义 BOS”和“BOS 的 id 恰好是 0”。返回 -1 让上层显式处理缺失情况，代价是每个调用点都要判断一次。常见错误答案是“返回 0 兼容旧版本”——这属于凭直觉编造的理由。

**Q3：`pre_type` 和 `vocab_type` 各自决定什么？为什么 GGUF 里要分开存？**

答：`vocab_type` 决定算法（BPE / SPM / WPM / Unigram），`pre_type` 决定切分正则的“风味”。同一个 BPE 算法，Llama 3 和 GPT-2 的预分词节奏完全不同，所以必须分开描述。分开存的好处是转换工具可以独立配置这两层，坏处是任意一个配错都会静默产生错误输出。常见弯路是认为“BPE 就是 GPT-2”，忽略 pre_type 的存在。

**Q4：`llama_vocab` 是线程安全的吗？为什么？**

答：构造后完全只读，所以对多线程并发调用是安全的，不需要加锁。这里的前提是构造期已经完成了所有 `unordered_map` / `vector` 的构建，运行期零写入。唯一需要注意的地方是 `token_to_piece` 的缓存，这也是只写一次的懒初始化——正确实现下它是 racily-init-safe 的，但这条实现细节通常被面试官拿来当加分项。常见错误答案是“凡是 `pimpl` 就要加锁”——pimpl 和线程安全完全无关。

**Q5：为什么 `detokenize` 要区分 `remove_special` 和 `unparse_special`？两者不是重复吗？**

答：不重复。`remove_special` 是把特殊 token 从输出里**剔除**（流式界面常用，因为用户不想看到 `<|im_end|>`），`unparse_special` 是把它**还原成字面文本**（调试或日志场景，你想看到它们）。两个都不开时，特殊 token 被当作普通 token 处理。这三个组合覆盖了三种真实用户需求，缺一会逼着上层自己在字符串上做二次处理——既慢又容易出错。

---

你现在知道了文字怎么变成 token id 数组。但那些 id 怎么变成 4096 维的向量？模型怎么知道第 12345 号 token 对应哪个 embedding 行？答案在下一章：《[llama_model](04_llama_model.md)》——它拿着 `llama_vocab` 给的 `n_vocab` 去查 `tok_embd` 这张巨大的表。