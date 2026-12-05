# Chapter 1: LLM

凌晨两点，你写了一个离线评测脚本：把 32 条 prompt 喂给一个 70B 模型，让它各写 200 个 token。你把 `for` 循环写完，回车，然后去泡咖啡。回来时，屏幕上一行行文字已经整整齐齐地躺好了。

这中间到底发生了什么？你的脚本只认识 prompt 字符串和输出字符串，它完全不知道什么叫 KV cache，不知道显存要切成多少块，更不知道有 8 张卡正在同时工作。可是它拿到了答案。

把这一切藏起来的，就是这一章的主角：`LLM` 类。

## 前台的三件事

想象一家餐厅。你走进门，不会直接冲进后厨去翻锅——你面对的是点餐前台。你只需要说“我要一份牛肉面”，前台负责三件事：

1. **把菜名翻译成后厨听得懂的话**（你给的是 prompt 字符串，后厨要的是 token id）。
2. **把订单排进队列**（一次来 32 个客人的订单，后厨按自己的节奏合并处理）。
3. **把后厨端出来的半成品装盘**（后厨吐出 token id，你要的是文字）。

`LLM` 在整个 DeepInfer 系统中就是这么一个位置极薄、职责极清晰的门面。它本身不做任何推理计算，全部的“烹饪”工作都发生在它内部持有的一个 `LLMEngine` 对象里。你可以用一行代码验证这种“薄”：

```python
# deepinfer/entrypoints/llm.py:81
self.llm_engine = LLMEngine.from_engine_args(engine_args)
```

这一行是 `LLM.__init__` 里唯一一句真正把系统“点着”的代码。之后 `self.llm_engine` 就是后厨，而 `LLM` 里剩下的全部代码，都是在做“前台该做的事”。

## 建筑工地阶段：`LLM(...)` 里发生了什么

在你能调用 `generate` 之前，构造函数已经干了不少事。让我们按顺序看。

### 第一件事：给引擎参数设默认值

```python
# deepinfer/entrypoints/llm.py:67
kwargs.setdefault("disable_log_stats", True)
kwargs.setdefault("stop_preempted_request", False)
```

这两行的读法是：“除非用户明确要求，否则我不要那些每步打印的统计日志，而且被抢占的请求直接终止、不要重算。”

为什么离线推理的默认值和在线服务不一样？因为你在跑评测脚本时，终端上滚动的每行 JSON 统计都是噪音；而在在线服务里，这些是排查 P99 延迟的唯一线索。同一个引擎，两种使用姿势，默认值就该不一样。

紧接着：

```python
# deepinfer/entrypoints/llm.py:69
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
```

这一行是个经典的坑。HuggingFace tokenizer 默认会在 fork 出来的子进程里起多线程；而 `LLM` 后面要 fork 出一堆 GPU worker 进程。父进程里已经起好的线程池在 fork 后会变成僵尸，tokenizer 就会随机卡死。所以这里在 fork 之前先把并行关掉。

### 第二件事：把散装参数收进 `EngineArgs`

```python
engine_args = EngineArgs(
    model=model,
    tokenizer=tokenizer,
    ...
    offline_inference=True,
    **kwargs,
)
```

注意 `offline_inference=True` 这个开关。它一路传到 [LLMEngine](02_llmengine.md)，告诉引擎“我在跑批处理，不在做在线服务”。引擎读到它之后会调整一些行为——比如关闭统计日志、优化调度循环的形态。

### 第三件事：交给 `LLMEngine.from_engine_args`

这是整个构造函数里最重的一步。`EngineArgs` 会被拆解成四个配置对象——模型配置、显存配置、并行配置、调度配置——然后交给 `LLMEngine` 的构造函数。

`LLMEngine` 会做的事非常多：加载 tokenizer、fork GPU worker 进程、加载模型权重、跑一次 profiling 测出还剩多少显存能当 KV cache、初始化 [BlockManager](05_blockmanager.md)、初始化 [Scheduler](04_scheduler.md)。

这些内容属于 [第 2 章](02_llmengine.md)，这里你只要记住一件事：**从构造函数返回的那一刻起，8 张卡上的模型权重已经加载完毕，KV cache 已经切好块，随时可以接单。**

### 第四件事：准备一个计数器

```python
# deepinfer/entrypoints/llm.py:82
self.request_counter = Counter()
```

这个计数器生成 `"0"`、`"1"`、`"2"`……这样的 request id。注意它是 `LLM` 这一层的，不是引擎那一层的。为什么前台要自己管编号？答案藏在后面“排序”那一段。

## 一次 `generate` 的三段旅程

现在假设你调用了你的脚本主循环：

```python
llm = LLM(model="/path/to/model", gpu_memory_utilization=0.85)
results = llm.generate(prompts=my_32_prompts, sampling_params=sp)
```

### 第一段：参数归一化

`generate` 的签名允许你传 `prompts`（字符串列表）或者 `prompt_token_ids`（已经 tokenize 好的 id 列表）。

```python
# deepinfer/entrypoints/llm.py:114
if prompts is None and prompt_token_ids is None:
    raise ValueError("Either prompts or prompt_token_ids must be provided.")
```

这个检查的意思是“两条路你必须走一条”。如果你的 prompt 已经在别处 tokenize 过了（比如你从磁盘读的是 token 数组），传 `prompt_token_ids` 可以省掉一次分词；如果传的是字符串，`LLM` 会帮你现场分词。

紧接着，单个字符串也会被自动包成单元素列表——这样 `generate` 内部永远只处理“一批”，不用分两种代码路径。

### 第二段：逐条下单

对每一条 prompt，`generate` 都会调用一次 `_add_request`：

```python
# deepinfer/entrypoints/llm.py:148
sampling_params = copy.deepcopy(sampling_params)
```

这一行值得停一下。为什么每条请求都要把采样参数深拷贝一份？

因为在引擎内部，`SamplingParams` 是**可变**的。比如 `eos_id` 会被引擎回填成 tokenizer 的实际 EOS token id。如果你传同一个 `SamplingParams` 对象给 32 条请求，而引擎对每条请求都去改写它，那 32 条请求就会互相踩踏。

这里的深拷贝买到的是“每条请求有自己独立的采样配置”，代价是 32 次小对象的拷贝。对于离线批量推理（秒级到分钟级），这点开销可以忽略；但如果这个类被塞进在线服务的请求热路径里，这就是一个需要重新权衡的点。

然后是分词：

```python
# deepinfer/entrypoints/llm.py:153
prompt_token_ids = self.llm_engine.tokenizer.encode(prompt)
```

注意到了吗？tokenizer 是**引擎持有**的，但调用它的是 `LLM`。这是前台和后厨的一处交叠：tokenizer 需要和模型配置保持一致（同一个 vocab、同一个 special token 表），所以它必须跟着引擎一起构造；但“怎么把字符串变成 id”这个动作，属于前台该干的翻译活。

分词之后还有一句：

```python
prompt_token_ids = np.asarray(prompt_token_ids, dtype=np.int32)
```

为什么是 `np.int32` 而不是 Python list？因为这条数据最终要跨进 C++ 那一侧（`csrc/engine/sequence.hpp` 里的 `SequenceData` 构造函数直接吃 `py::array_t<int32_t, py::array::c_style>`）。用 NumPy 数组传，C++ 可以零拷贝地读走；用 Python list 传，就得逐个元素转换。这类“在 Python/C++ 边界上选对容器类型”的细节，是这套系统能在 Python 里跑出接近 C++ 吞吐量的关键之一。

### 第三段：跑引擎主循环

所有请求都下单之后，`generate` 的最后一句话是：

```python
# deepinfer/entrypoints/llm.py:139
return self._run_engine(use_tqdm)
```

`_run_engine` 的核心是一个死循环：

```python
# deepinfer/entrypoints/llm.py:173
while True:
    unfinished = self.llm_engine.has_unfinished_requests()
    step_outputs = self.llm_engine.step() if unfinished else self.llm_engine.flush_inflight_reqs()
```

用大白话翻译这段：

- “后厨还有没做完的菜吗？”
- “有就让他推进一轮（`step`）；没了就把灶上最后那盘端出来（`flush_inflight_reqs`）。”

`flush_inflight_reqs` 这个名字看着奇怪，但它解决的是一个真实的性能问题。在 `LLMEngine` 开启“零开销调度”（ZOS）时，decode 步的**后处理**会被故意延后一步，好和下一步的 GPU 前向计算重叠（详见 [第 2 章](02_llmengine.md) 里 `DeferredRelease` 的部分）。所以当 CPU 侧认为“所有请求都完了”时，GPU 上可能还有最后一轮结果没有回传。`flush_inflight_reqs` 就是那个“把灶上最后一盘端下来”的动作。

循环体里还有两行细节：

```python
# deepinfer/entrypoints/llm.py:178
output = RequestOutput.clone(raw_output)
```

为什么要 clone？因为 `raw_output` 是从一个对象池里借出来的。这个池子在**下一次 `step()` 开始时**就会被回收、复用。如果你不在这一刻把内容复制走，手上这个引用下一秒就变成别人的数据了。用生活化的比喻：后厨递给你的是一块可以重复使用的托盘，你得赶紧把菜倒进自己的碗里，再把托盘还回去。

```python
# deepinfer/entrypoints/llm.py:184
request_ids = sorted(outputs, key=int)
```

这一行是“为什么前台要自己管编号”的答案。引擎完成请求的顺序是**完全不确定的**：短的先完成、长的后完成，甚至同一个批次里后来的可能先结束。但用户传进来的是 `["prompt_a", "prompt_b", ...]`，他期望拿回来的也是同样顺序的 `["result_a", "result_b", ...]`。所以 `LLM` 把结果按 request id 的**数值**排一遍，恢复成输入顺序。

用 `key=int` 而不是按字符串排，是因为字符串排序会把 `"10"` 排到 `"2"` 前面。这是只有用递增整数计数器才享受得到的便利。

### 最后一站：token id 变回文字

```python
# deepinfer/entrypoints/llm.py:187
results = [self.llm_engine.tokenizer.decode([x.token_id for x in output]) for output in results]
```

一个请求会产生**多个** `RequestOutput`（每个 step 一个），每个里带着这一步新生成的那个 token id。把所有这些 `token_id` 按顺序拼起来，才是一条完整的输出。

注意这一行受 `self.decode_sequence` 开关控制。如果你在构造时传了 `decode_sequence=False`，返回的就是原始的 `list[list[RequestOutput]]`，一个 token 都没解码。

## 全景图

```mermaid
sequenceDiagram
    participant U as User
    participant L as LLM
    participant E as LLMEngine
    participant W as Worker
    U->>L: Call generate with a list of prompts
    L->>L: Tokenize each prompt into token ids
    L->>E: Add request with sampling params
    loop Until no unfinished requests
        L->>E: Step one scheduling round
        E->>W: Run one forward and sample
        W-->>E: Newly generated tokens
        E-->>L: Request outputs for this step
        L->>L: Clone and append outputs by request id
    end
    L->>L: Decode token ids back to text
    L-->>U: Return one string per prompt
```

这张图里你能看到 `LLM` 出现的每一处：它既负责开头（tokenize）、也负责中段（驱动循环）、还负责结尾（decode）。`LLMEngine` 负责的是中间那一大块“调度 + 前向 + 采样”，而 `Worker` 才是真正摸 GPU 的那一层（见 [第 6 章](06_worker.md) 和 [第 7 章](07_modelrunner.md)）。

## 返回值：字符串，还是结构体？

`generate` 的类型标注是 `list[list[RequestOutput] | str]`。这个 union 看着别扭，但它精确表达了两种使用姿势：

| `decode_sequence` | 返回内容 | 适合谁 |
|---|---|---|
| `True`（默认） | `list[str]` | 评测脚本、人眼阅读 |
| `False` | `list[list[RequestOutput]]` | 下游程序消费 |

第二种姿势为什么有用？因为 `RequestOutput` 里除了 `token_id`，还带着 finish reason（是自然结束还是被长度截断）、logprob、top-k 候选等等。如果你的下游要做“拒绝采样”或者“用 logprob 做过滤”，那你就不能让它提前 decode 成字符串——字符串里没有这些信息。

这也解释了为什么 `decode` 放在 `LLM` 这一层而不是引擎里：引擎不该假设调用者想看文字。它只负责产出 token，装盘是前台的事。

## 收尾

```python
def close(self) -> None:
    self.llm_engine.close()
```

`LLM.close()` 只是把调用转给引擎，但这一转不能省。引擎的 `close` 里做的是：停掉统计线程、关掉结构化输出的线程池、给所有 worker 发停止信号。这些都不是 Python 的引用计数能自动完成的——GPU 进程不会因为你删了一个变量就自己退出。

另外 `LLMEngine` 定义了 `__del__` 来兜底调用 `close`，但依赖 `__del__` 在进程退出时执行是不可靠的（顺序不确定、可能被异常吞掉）。所以写长期运行的脚本时，显式 `close()` 是一个好习惯。

## 设计取舍

### 取舍一：薄壳 vs 直接暴露引擎

为什么不让用户直接 `import LLMEngine`？因为引擎的接口是**给调度器看的**，不是给人看的。

`LLMEngine.add_request` 要求你传 `np.ndarray[np.int32]`、要求你做 token 值域校验、要求你理解 `multi_modal_data` 的格式。这些对内部调用者（比如未来的在线服务层）是合理的，但对“我只想把 32 条 prompt 跑一遍”的人是灾难。

所以 `LLM` 承担了所有的“人机接口转换”：字符串转 id、单条转列表、None 转默认采样参数、乱序结果转有序、id 转文字。代价是：**这层壳本身有一些无法绕过的开销**——比如每条请求的 `deepcopy`、每个 step 的 `RequestOutput.clone()`、以及最终的一次性 decode。

如果某天你需要极致吞吐，这些开销就变成负担。那时候的解法不是“去掉 LLM”，而是“绕过 LLM 直接写引擎循环”——这正是 [第 2 章](02_llmengine.md) 要讲的事。

### 取舍二：为什么是同步阻塞的死循环

`_run_engine` 是一个朴素的 `while True`，没有 `asyncio`、没有回调、没有线程。用户调用 `generate` 期间，这个线程就一直卡在里面。

对于离线批处理，这是**正确的选择**。你不需要在等待生成的 30 秒里干别的事；引入 `asyncio` 反而会带来事件循环和 CUDA 流的交互复杂度，以及“协程切换时 GIL 怎么表现”这类没完没了的问题。

代价也很清楚：**这套 API 不支持流式输出**。你不可能用 `LLM.generate` 做一个“字字蹦出来”的聊天界面——那需要在线服务层，本版本不包含。同样地，它也不支持中途取消：你唯一能做的就是 `close()`，而那会把所有请求都干掉。

### 取舍三：为什么排序要依赖 request id 的数值性

用 `Counter` 生成 `"0"`、`"1"`、`"2"`，然后 `sorted(outputs, key=int)`——这比维护一个“输入顺序 → 结果”的字典要简单得多。但它的正确性**建立在两个隐含假设上**：

1. request id 一定是能转成 int 的字符串；
2. 请求不会在中途被重新编号。

如果你的业务需要“request id 是用户给的 UUID”，那 `key=int` 会直接抛异常。这时候就需要在 `LLM` 里额外维护一层映射。当前实现选择了“简单但脆弱”的那一边——对离线批处理场景来说，这个赌注是划算的。

### 取舍四：clone 的成本

每个 step 每个请求都 `clone` 一次 `RequestOutput`。如果一个请求生成了 500 个 token，那就是 500 次小的对象复制。听起来很多，但相比一次 transformer 前向的耗时，这些拷贝都在微秒量级。

反过来，如果不 clone 呢？你就得让引擎延迟释放输出对象，直到调用者读完。那意味着对象池要被外部消费者“按住不放”，引擎的显存/内存复用节奏被调用者绑架。这比多复制几份要糟得多——**把生命周期管理握在自己手里，宁可付一点拷贝成本**，是这类系统的通行做法（[第 3 章](03_sequence.md) 的 `Sequence` 生命周期也遵循同样的思路）。

## 面试视角

### Q1：`LLM` 和 `LLMEngine` 的分工边界在哪里？为什么不合并成一个类？

**答题骨架**：先说清职责——`LLM` 是面向人的接口层，做参数归一化、tokenize/decode、结果排序；`LLMEngine` 是面向机器的执行层，做调度、显存管理、多卡协调。再说为什么这个边界画在这里：引擎的接口契约需要是“无歧义、强类型、零转换”的，而人的输入天然是“有歧义的、字符串的、乱序的”。最后说代价：多了一层壳就多了一层拷贝和一次循环跳转，需要时可以被绕过。

**常见误区**：答“因为要封装，面向对象就是要分层”。这是空话。真正的理由是**两种接口契约不一样**，不是因为“分层好看”。

### Q2：`_run_engine` 里为什么要 `RequestOutput.clone()`？

**答题骨架**：先讲机制——`RequestOutput` 来自引擎的对象池，池在下一 step 会被回收复用，所以借用期只有一个 step。再讲后果——不 clone 的话，你手里那份数据下一秒会变成别的请求的结果，症状是“输出内容张冠李戴”这种极难排查的 bug。最后讲替代方案和它的代价——延迟释放需要引擎配合，会破坏池的复用节奏。

**常见误区**：答“防止被修改”。方向对了但没说到点子上：不是怕被改，是怕**整个对象被回收后重新初始化**。

### Q3：如果一次传 1000 条 prompt 但 `max_num_seqs=256`，会发生什么？

**答题骨架**：先说 `LLM` 这一层完全不感知这个限制——它只会老老实实把 1000 条都 `add_request` 进去。真正的限制在 [Scheduler](04_scheduler.md)：每条 step 它最多挑 256 条放进 running 集合，剩下的留在 waiting 队列里排着。再说用户观感：程序不会崩溃。running 集合任意时刻最多 256 条；每完成一条，Scheduler 就从 waiting 动态补一条，1000 条会以流水方式推进，而不是串行跑 4 批。最后提醒边界：如果这 1000 条里有超长 prompt 超过 `max_model_len`，那条会被标记成 `prompt_length_exceeded` 直接返回，而不是排队等。

**常见误区**：答“会 OOM”。不会——正是因为怕 OOM，`max_num_seqs` 才存在。超出部分排队，不是报错。

### Q4：`decode_sequence=False` 什么场景下有用？

**答题骨架**：先说它返回的不是字符串而是 `RequestOutput` 列表。再说它的价值在于保留 **token 级别元数据**：finish reason、logprob、top-k 候选、以及 MTP 场景下的 draft/accept 信息。然后举场景：拒绝采样、置信度过滤、多候选重排、离线蒸馏（要拿 teacher 的 logprob）。最后说代价：调用者要自己做 decode，而且要自己处理“多条 `RequestOutput` 拼接成一条完整序列”这件事。

**常见误区**：答“性能更好因为不解码”。实际上 decode 只是一个额外的字符串拼接，在总耗时里占比很小；真正的收益是**信息不丢失**。

### Q5：为什么 `generate` 里对每条请求都要 `deepcopy` 采样参数？

**答题骨架**：先讲机制——`SamplingParams` 不是只读的，引擎会往里写 `eos_id` 之类的字段。再讲后果——共享同一个对象时，32 条请求会互相覆盖配置，症状是“随机某几条请求用了别人的 temperature”。最后讲这个决定的边界——在离线批处理里，32 次小拷贝无所谓；但如果真要把这个类放进每秒几千请求的在线路径，就该考虑改成不可变对象或者显式传递覆盖值。

**常见误区**：答“防止用户事后改参数”。这只占一半理由，更主要的是**引擎自己会改**。

## 下一步

到这里，你已经知道前台是怎么接单、怎么装盘的了。但还有个巨大的黑箱没打开：那个被 `from_engine_args` 创建出来的 `LLMEngine`，它是怎么把 8 张卡组织起来的？它怎么知道这一步该做 prefill 还是 decode？它又是怎么在显存快满的时候决定牺牲哪条请求？

这些问题都在下一章。[第 2 章：LLMEngine](02_llmengine.md) 会带你走进后厨。