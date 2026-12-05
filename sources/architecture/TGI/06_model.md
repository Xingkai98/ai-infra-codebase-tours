# Chapter 6: Model

想象周五晚上，后厨收到一张点菜单：Batch 里塞了 30 个请求，有的要补全 100 个 token，有的只写了一个字。Rust 侧的 [Queue](04_queue.md) 已经按 token 预算把它们打包成 proto Batch，[Batch](05_batch.md) 这一章也讲过这辆班车长什么样。现在班车停在后厨门口，谁上车炒菜？

Python 端必须有一个对象，接过这 30 个请求，调用自己的神经网络、KV cache、tokenizer，算出下一个 token，再把“这一批新 token + 下一批还能继续的请求”交回去。这个对象就是 `Model`。

如果把 TGI 想成一家餐厅，`Model` 是**主厨**：他不负责接待客人（[Infer](03_infer.md) 经理负责），也不负责排班（[Queue](04_queue.md) 安检线负责），更不写点菜单（[TextGenerationService](01_textgenerationservice.md) 定义菜单）。他只看懂 Batch，然后决定这批菜怎么一起下锅。

## 主厨的岗位说明书：Model 是抽象基类

`Model` 定义在 `server/text_generation_server/models/model.py:29（待核）`，是一个 `ABC`。它不直接实现某个 Llama 或 Mistral，而是规定所有模型必须长什么样：

```python
class Model(ABC):
    def __init__(self, model_id, model, tokenizer, requires_padding, dtype, device, ...):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.requires_padding = requires_padding
        self.dtype = dtype
        self.device = device
```

注意 `self.model` 才是 `torch.nn.Module`。`Model` 本身不是网络，它是**每个 GPU 分片上的服务对象**：包着网络、tokenizer、设备信息、`rank` / `world_size`。`world_size` 和 `rank` 后面会被张量并行的线性层用到，第 8 章 [TensorParallelColumnLinear](08_tensorparallelcolumnlinear.md) 会展开。

构造完还会调 `check_initialized()`（`model.py:176（待核）`），检查有没有参数还停在 `meta` 设备上。如果有，说明权重没加载完整，直接报错。权重怎么加载是下一章 [WeightsLoader](07_weightsloader.md) 的事，这里主厨只确认食材都真的搬进了厨房。

## 四道招牌菜：batch_type、generate_token、warmup、decode_token

`Model` 把能力拆成几个抽象方法。子类（`CausalLM`、`FlashCausalLM`、`VlmCausalLM`、`Seq2SeqLM`……）负责实现它们，`server.py` 负责调用。

### 1. `batch_type`：今天来的是哪种班车

```python
@property
@abstractmethod
def batch_type(self) -> Type[B]:
    raise NotImplementedError
```

`batch_type` 返回一个**类**，不是实例。每个模型自己决定用哪种 Batch：普通因果语言模型用 `CausalLMBatch`，多模态模型用 `VlmCausalLMBatch`，seq2seq 用 `Seq2SeqLMBatch`。

为什么需要这个？因为 `server.py` 收到 proto `Batch` 后，得把它变成 Python 对象：

```python
batch = self.model.batch_type.from_pb(
    request.batch, self.model.tokenizer, self.model.dtype, self.model.device
)
```

`from_pb` 是 `Batch` 抽象类的方法（`server/text_generation_server/models/types.py:13（待核）`）。不同 Batch 对 input_ids、images、position_ids 的解析方式不同，所以必须由模型告诉 server：“我吃这种格式。” 第 5 章 [Batch](05_batch.md) 讲了 proto 里的 `Batch` 长什么样，这一章是它在 Python 侧的落地。

### 2. `generate_token`：真正下锅

```python
@abstractmethod
def generate_token(self, batch: B) -> Tuple[List[Generation], Optional[B], Tuple[int, int]]:
    raise NotImplementedError
```

这是主厨的核心动作。它接收一个 Batch，跑 forward、采样、判断停止条件，然后返回三样东西：

- `List[Generation]`：每个请求这一轮新生成的 token、logprob、文本、停止原因；
- `Optional[B]`：下一轮还要继续的 batch 状态。如果所有请求都停了，返回 `None`；
- `Tuple[int, int]`：forward 和 decode 的耗时，用来填 proto 里的 `forward_ns` / `decode_ns`。

`server.py` 的 `Prefill` 和 `Decode` 都会调它（`server/text_generation_server/server.py:150（待核）`）。调用完把 `next_batch` 塞进 `Cache`，等下一次 Decode 再取出来。

注意：`generate_token` 不是“生成一整个回答”，而是“生成一轮 token”。一个 100 token 的回答会被拆成 100 次调用，每次带上上一轮的 KV cache 状态。这就是为什么它要返回 `next_batch`——主厨不自己保管剩菜，交给餐厅的 Cache 保管。

### 3. `warmup`：开业前先空烧一锅

```python
def warmup(self, batch, max_input_tokens, max_total_tokens):
    self.generate_token(batch)
    total = sum(len(i) for i in batch.input_ids)
    if max_total_tokens is None:
        max_total_tokens = total
    if max_input_tokens is None:
        max_input_tokens = max_total_tokens - 1
    return None, max_input_tokens, max_total_tokens
```

`warmup` 收一个 dummy Batch，先真的跑一次 `generate_token`。这一步会触发 CUDA 内存分配、kernel 编译、CUDA graph 捕获，某些量化后端还会在这里创建全局 buffer。

然后它根据 batch 里的 input 长度算 `max_input_tokens` 和 `max_total_tokens`，返回给 Rust router。`server.py` 的 `Warmup` 会把这三个值包成 `WarmupResponse`（`server.py:100（待核）`）。第一个返回值 `max_supported_total_tokens` 默认是 `None`，表示“没有额外上限”；子类可以覆盖。

如果不 warmup，第一个真实请求会突然遇到显存分配和 kernel 编译，延迟飙高，甚至 OOM。主厨开业前先空烧一锅，就是为了让第一桌客人不等。

### 4. `decode_token`：把 token ID 翻译成人话

```python
def decode_token(self, all_input_ids, prefix_offset=0, read_offset=0, skip_special_tokens=False):
    prefix_text = self.tokenizer.decode(all_input_ids[prefix_offset:read_offset], ...)
    new_text = self.tokenizer.decode(all_input_ids[prefix_offset:], ...)
    if len(new_text) > len(prefix_text) and not new_text.endswith("�"):
        return new_text[len(prefix_text):], read_offset, len(all_input_ids)
    return "", prefix_offset, read_offset
```

流式输出时，每生成一个 token 就要立刻推给用户。但 tokenizer 的 decode 不是简单拼接：它可能根据上下文决定加不加空格，也可能把一个多字节 UTF-8 字符拆成多个 token。如果每次把整个序列重新 decode，复杂度是 O(n²)，还会重复输出。

`decode_token` 用两个 offset 做增量解码：先 decode 前缀，再 decode 从 `prefix_offset` 到当前的全部，两者相减就是新文本。如果新文本以 `�` 结尾，说明这个 token 只是某个字符的一半，先返回空字符串，等下一个 token 再试。代码注释自己叫它 “Hack to hopefully support generate_stream for the maximum number of tokenizers”（`model.py:148（待核）`）——它不是理论最优，但兼容性最好。

### 5. `info`：告诉前台后厨有什么设备

```python
return InfoResponse(
    requires_padding=self.requires_padding,
    dtype=str(self.dtype),
    device_type=self.device.type,
    window_size=self.sliding_window,
    speculate=self.speculate,
    support_chunking=self.support_chunking,
    use_prefix_caching=PREFIX_CACHING,
    attention_impl=ATTENTION,
    block_size=BLOCK_SIZE,
)
```

`info` 返回 `InfoResponse`（`model.py:104（待核）`），Rust router 用它来配置 Queue 的 block allocator、是否支持 prefill chunking、是否需要 padding。比如 `requires_padding=True` 时，Queue 不会用 paged attention block 分配器；`support_chunking=True` 时，Queue 才会把超长 prefill 切成 chunk。第 4 章 [Queue](04_queue.md) 的 `BlockAllocator` 就是靠这些字段决定行为的。

## 从 gRPC 到 forward：一次 Prefill 的旅程

把上面这些串起来，一次 Prefill 的调用链像这样：

```mermaid
sequenceDiagram
    participant R as Router
    participant S as Service
    participant M as Model
    participant B as Batch
    participant C as Cache

    R->>S: Prefill request with batch data
    S->>M: Ask for the batch class
    M-->>S: Return concrete batch class
    S->>B: Build batch object from request
    B-->>S: Batch object
    S->>M: Ask model to generate token
    M->>B: Run forward and sample next token
    B-->>M: Generations and next batch state
    M-->>S: Return generations and next batch
    S->>C: Store next batch state
    S-->>R: Prefill response with first token
    R->>S: Decode request with cached batch id
    S->>C: Pop cached batch state
    C-->>S: Batch object
    S->>M: Ask model to generate token
    M-->>S: New token and next batch state
    S->>C: Store next batch state
    S-->>R: Decode response with new token
```

关键点是：`Model` 不处理 gRPC 和 Cache，但会通过 info 暴露 proto InfoResponse。它只认 `Batch`。`server.py` 的 `TextGenerationService` 负责把 proto 翻译成 `Batch`、调 `generate_token`、把 `next_batch` 存进 `Cache`、再把 `Generation` 翻译回 proto。这种分工让模型实现可以保持“纯 PyTorch”，不用关心传输层。

## 设计取舍

**为什么用抽象基类，而不是让每个模型自己实现 gRPC？**  
如果每个模型直接实现 `Prefill` / `Decode`，batching、Cache、proto 序列化、健康检查这些逻辑会被复制几十遍。抽象基类把“协议适配”和“模型计算”切开，`server.py` 只写一次。代价是引入泛型 `B` 和动态派发，静态类型检查更弱；但相比 GPU forward 的时间，Python 方法调用开销可以忽略。

**为什么 `generate_token` 返回 `next_batch`，而不是把 KV cache 藏在 Model 里？**  
因为 batch 状态需要被 Rust 侧的 `ClearCache`、`FilterBatch` 操作，还要支持 `concatenate` 做 chunking。状态放在 `Cache` 里，server 可以按 batch id 精确删除或过滤。代价是每个 Batch 类型都要实现 `to_pb`、`from_pb`、`filter`、`concatenate`；过滤时还可能复制张量。如果状态藏在 Model 里，这些操作会变成“让模型自己删请求”，接口会脏得多。

**为什么 warmup 要真的跑一次 forward？**  
只加载权重不够。CUDA graph、量化 kernel、FlashAttention workspace 都是第一次 forward 才分配。warmup 用 dummy batch 把这些一次性开销提前付掉，顺便算出 `max_input_tokens` / `max_total_tokens`。代价是启动变慢；如果 dummy batch 的形状和真实流量差太远，显存估算会偏乐观。

**为什么 `decode_token` 用 prefix/read offset，而不是每次全量 decode？**  
全量 decode 是 O(n²)，长回答越到后面越慢，而且 tokenizer 的 cleanup 逻辑可能重复加空格。增量 decode 是 O(1) per token，代价是要处理 UTF-8 半个字符的情况，注释里也承认这是个 hack。边界是：某些 tokenizer 的 cleanup 算法依赖完整上下文，增量 decode 可能和全量 decode 结果不完全一致。

**为什么 `info` 要把 `requires_padding`、`block_size` 这些细节暴露给 Rust？**  
因为 batching 和显存分配发生在 Rust 侧，它必须知道 Python 模型的约束。代价是两边要同步：如果 `block_size` 或 `support_chunking` 报错，Queue 的 block allocator 会算错，表现为请求卡住或显存浪费。

## 面试视角

**Q1：Model 在 TGI 里负责什么？不负责什么？**  
A：它负责每个 GPU 分片上的模型计算：包住 `torch.nn.Module` 和 tokenizer，定义 `batch_type`、`generate_token`、`warmup`、`decode_token`。它不负责 HTTP、gRPC、排队、批处理策略、Cache 管理。机制是 server 层把 proto Batch 翻译成 Python Batch，再调 `generate_token`；边界是它只做一轮 token 生成，不保存跨轮状态。常见错误：把 `Model` 当成 `torch.nn.Module`，或者以为它自己处理 gRPC。

**Q2：为什么要有 `batch_type`？没有会怎样？**  
A：不同模型需要不同的 batch 布局：纯文本模型只需要 input_ids 和 position_ids，多模态模型还要 images，seq2seq 还要 encoder 输出。`batch_type` 让 `server.py` 用 `self.model.batch_type.from_pb(...)` 多态地构造正确的 Batch。没有它，server 就得写一堆 `if model_type == ...`，每加一个模型改一次。常见错误：以为所有模型共用同一个 Batch 类。

**Q3：`generate_token` 的返回值里 `next_batch` 有什么用？为什么不让 Model 自己保存 KV cache？**  
A：`next_batch` 是下一轮 decode 需要的状态：KV cache 的 block 表、slot、每个请求的 offset、还没停的请求列表。server 把它存进 `Cache`，下一轮 `Decode` 按 batch id 取出来。让 Model 自己保存的话，Rust 侧的 `ClearCache`、`FilterBatch`、`concatenate` 就没法精确操作。代价是 Batch 要实现序列化和过滤逻辑。常见错误：以为 `next_batch` 是“最终回答”，其实它只是下一轮的输入状态。

**Q4：warmup 为什么不能只加载权重？它到底做了什么？**  
A：它跑一次 dummy `generate_token`，触发 CUDA 内存分配、kernel 编译、CUDA graph 捕获，某些量化后端还会创建全局 buffer；然后根据 dummy batch 的 input 长度算 `max_input_tokens` 和 `max_total_tokens`，返回给 router。不做的话，第一个真实请求会承担这些一次性开销，延迟尖峰甚至 OOM。常见错误：以为 warmup 只是“把模型放到 GPU 上”，其实权重加载在更早的 [WeightsLoader](07_weightsloader.md) 阶段。

**Q5：`decode_token` 的 `prefix_offset` / `read_offset` 解决什么问题？什么情况下返回空字符串？**  
A：它做增量 detokenization：decode 前缀和当前全量，两者相减得到新文本，避免每 token 全量 decode 的 O(n²)。如果新文本以 `�` 结尾，说明当前 token 只是多字节 UTF-8 字符的一半，返回空字符串，等下一个 token 再拼。边界是某些 tokenizer 的 cleanup 逻辑依赖完整上下文，增量 decode 可能和全量 decode 有细微差异。常见错误：每生成一个 token 就 `tokenizer.decode(整个序列)`，长回答会越来越慢。

主厨的岗位说明书到这里就清楚了：他接收 Batch，调用自己的网络和缓存，产出一轮 token，再把下一轮的状态交回去。但主厨的菜谱再漂亮，也得有食材。下一章 [WeightsLoader](07_weightsloader.md) 就是仓库管理员：它从 safetensors 里按名字取出张量，做张量并行切分、量化、搬到 GPU。没有它，`Model` 的 forward 只能对着 `meta` tensor 发呆。