# Chapter 3: Infer

周五下午，一个网页上用户连点了两次“重新生成”，又新开了三个标签页；隔壁团队正在跑 200 条离线评测。GPU 只有一张，单批 token 预算只有 4096。那么问题来了：这 205 个请求里，**哪些现在就被接受，哪些直接被拒**？谁有这个权力？

第 2 章的 [Backend](02_backend.md) 回答不了这个问题——它只负责“怎么排队、怎么下发、怎么把流接回来”，它甚至不知道 HTTP 是谁。第 1 章的 [TextGenerationService](01_textgenerationservice.md) 更回答不了，那只是一张菜单。

这个决定权在 **Infer**。

把 TGI 想成一家餐厅。后厨是 Python + GPU（真正做菜），调度台是 Backend（决定哪桌先做），而 **Infer 是餐厅经理**。经理不做菜，也不写菜单，他干四件事：

- 站在门口**数人头**——同时接待多少客人是有上限的，满了就说“稍等，现在满座”；
- **看单子填得对不对**——客人写“不要香菜但要香菜”这种自相矛盾的要求，得当场拦下来；
- 把客人的自然语言**翻译成后厨能懂的行话**——这就是聊天模板；
- 菜是分几批端上来的，经理负责**拼成一整道菜**再上桌。

这一章我们就跟着经理走一遍。

## 经理的口袋里只有五样东西

先看 `Infer` 这个结构体长什么样。它在 `router/src/infer/mod.rs:49`：

```rust
pub struct Infer {
    validation: Validation,                          // 校验 + 分词
    backend: Arc<dyn Backend + Send + Sync>,         // 第 2 章那位调度台
    pub(crate) chat_template: Option<ChatTemplate>,  // 聊天模板
    limit_concurrent_requests: Arc<Semaphore>,       // 并发闸门
    backend_health: Arc<AtomicBool>,                 // 后端健康快照
}
```

有意思的地方在于**它没有什么**：没有队列，没有 GPU 句柄，没有模型状态，没有任何缓存。Infer 是纯编排层——它只持有“规则”和对别人的引用。

这也解释了为什么 `Infer` 是 `Clone` 的：每个 HTTP 连接进来都会 clone 一份，而 clone 的代价只是几次 `Arc` 计数加一。

## 第一道闸门：不限流就会爆内存

`generate_stream` 是整套逻辑的入口。它做的第一件事不是校验，而是抢座位（`router/src/infer/mod.rs:112`）：

```rust
let permit = self
    .clone()
    .limit_concurrent_requests
    .try_acquire_owned()
    .map_err(|err| {
        metrics::counter!("tgi_request_failure", "err" => "overloaded").increment(1);
        tracing::error!("{err}");
        err
    })?;
```

注意是 `try_acquire_owned` 而不是 `acquire`。**不等**。坑位占满就立刻返回 `InferError::Overloaded`。

为什么不等？因为 TGI 的背压策略是“拒绝”而不是“排队”。如果 router 里再排一层队，客户端看到的延迟会从“立刻失败”变成“30 秒后失败”，而 GPU 那边还在老老实实地算一个已经没人要的请求——用户早把标签页关了，token 却还在烧。宁可让客户端立刻收到 429 然后自己决定要不要重试。HTTP 接口文档在 `router/src/server.rs:253` 声明了 `429 Model is overloaded`；具体错误到响应码的映射实现待核。

闸门的容量来自启动参数 `--max-concurrent-requests`。原文称默认 128，但该默认值不在当前源码片段中，待核。

### permit 为什么不留在 Infer 手里？

看这个函数的返回值（`router/src/infer/mod.rs:199`）：

```rust
Ok((permit, input_length, final_stream))
```

permit 被**交还给调用方**了。这不是随手写的——因为在 Rust 里，`OwnedSemaphorePermit` 是不可 Clone 的，谁拿着它谁就占着一个坑位，drop 时自动归还。Infer 把 permit 和 stream 一起返回，等于在说：

> 生成的时长 = 这个 stream 被消费的时长。你拿着 permit 多久，就占座多久。

如果 Infer 自己把 permit 藏在 stream 的闭包里，调用方就无法控制“什么时候算完”；如果干脆不返回，限流就静默失效了。这是 Rust 里典型的用类型表达契约。

## 第二道闸门：校验与 seed 回写

拿到座位之后才轮到看单子。核心代码从 `router/src/infer/mod.rs:123` 开始：

```rust
let mut local_request = request.clone();
let valid_request = self.validation.validate(request).await?;

let seed = valid_request.parameters.seed;
local_request.parameters.seed = Some(seed);
let input_length = valid_request.input_length;
let max_total_new_tokens = valid_request.stopping_parameters.max_total_new_tokens;
let mut generation_stream = self.backend.schedule(valid_request)?;
```

三件事值得说：

1. `validate` 消费掉原始请求，返回 `ValidGenerateRequest`——一个“保证字段合法、已经分好词、input_length 已知”的类型。这就是 Infer 和 Backend 之间的合同：Backend 拿到的永远是干净的。
2. 校验失败会返回 `InferError::ValidationError`，同时打点 `tgi_request_failure{err="validation"}`。
3. `local_request` 是一份 clone，**而且 seed 被写回了**。

第 3 点看起来人畜无害，其实是下一节“续写”能用、能正确的关键。如果校验阶段给没有 seed 的请求补了一个随机 seed，而这个 seed 没写回 `local_request`，那么同一个逻辑请求第二次被调度时就会换一个 seed——用户会看到前半段一种风格、后半段另一种风格。

紧接着把预算上限也记下来：`max_total_new_tokens` 用来判断“还要不要继续”。记住它。

然后一行就把活儿派下去了（`router/src/infer/mod.rs:134`）：

```rust
let mut generation_stream = self.backend.schedule(valid_request)?;
```

Infer 不知道 batch、不知道 KV cache、不知道 paged attention，它只知道 `Backend::schedule` 会还回来一个 `Stream<Item = Result<InferStreamResponse, InferError>>`。这个流是整章的核心抽象——后厨不是一次端一整桌，而是一颗 token 一颗 token 往外蹦。

## 后厨端上来的是三种盘子

```rust
pub enum InferStreamResponse {
    Prefill(Vec<PrefillToken>),
    Intermediate {
        token: Token,
        top_tokens: Vec<Token>,
    },
    End {
        token: Token,
        top_tokens: Vec<Token>,
        generated_text: GeneratedText,
        start: Instant,
        queued: Instant,
    },
}
```

定义在 `router/src/infer/mod.rs:376`。

- `Prefill` 是可选的，只有用户要 `decoder_input_details` 时才出现，装的是输入 prompt 每个 token 的 logprob；
- `Intermediate` 就是普通的中间 token；
- `End` 是最后一颗 token + 汇总文本 + 两个时间戳。`start` 是第一次真正进 batch 的时刻，`queued` 是第一次入队的时刻——两者之差就是纯排队延迟，会原样传进最终的 `InferResponse`，让客户端能把首 token 延迟拆成“排队”和“计算”两段。

## 一张图看完一次请求

```mermaid
sequenceDiagram
    participant C as Client
    participant I as Infer
    participant V as Validation
    participant B as Backend

    C->>I: Send generate request
    I->>I: Try to acquire one concurrency permit
    alt Permit pool is empty
        I-->>C: Return overloaded error immediately
    end
    I->>V: Validate and tokenize the request
    V-->>I: Valid request with resolved seed
    I->>B: Schedule the validated request
    B-->>I: Stream of generation events
    loop Until the stream ends
        B-->>I: Prefill tokens or a single token
        I-->>C: Forward the chunk to the client
    end
    B-->>I: End event with finish reason and timings
    alt Finish reason is length and token budget remains
        I->>V: Validate the continued request
        V-->>I: Valid request again
        I->>B: Schedule the continuation
    end
    I-->>C: Final aggregated response
```

## 经理最像人的地方：续写

这是整章最难，也最漂亮的一段。

先摆出矛盾：batch 层有 `max_batch_total_tokens` 和 `max_batch_prefill_tokens` 这样的预算（[Queue](04_queue.md) 会详细讲怎么算；原文称 `max_batch_total_tokens` 默认 4096，该默认值在当前片段中未覆盖，待核）。一个超长请求不可能一次塞进一批里。但用户可能明明白白写着 `max_new_tokens = 2000`。

两个选择：(a) 拒绝超过预算的请求；(b) 把一次逻辑生成切成若干次 `schedule`，结果无缝拼起来。TGI 选 (b)。

判据在这里（`router/src/infer/mod.rs:164`）：

```rust
if matches!(generated_text.finish_reason, FinishReason::Length)
    && total_generated_tokens < max_total_new_tokens
{
    local_request.inputs.push_str(&generated_text.text);
    all_generated_text = all_generated_text.or(Some(generated_text));
```

翻译成人话：

1. 后端说“我停了，原因是 `Length`”——不是 EOS，不是命中 stop sequence，是撞到了**本次调度**的上限；
2. 而且全局计数器显示，离用户要的 `max_total_new_tokens` 还差得远；
3. 于是把这一轮产出的文本 `push_str` 进 `local_request.inputs`，把输入变成“原始 prompt + 已生成部分”，然后重新走一遍 `validate` → `schedule`。

新一轮的 prefill 会把“原文 + 已生成”整体再喂一次——听起来血亏，但 [Queue](04_queue.md) 里的 block allocator 做 prefix caching，绝大部分前缀会直接命中、不重算。

对一个正在看 SSE 的用户来说，这一切完全透明：`Intermediate` 事件照常一颗一颗往外吐，只有 router 内部知道“这张单子被重新下了一遍”。

还有两点细节：

- `all_generated_text` 这个累加器在续写分支里会把 text 拼起来，并把 `generated_tokens` 用全局计数器覆盖、`finish_reason` 换成最新的。如果不刷新 `generated_tokens`，最终返回的用量会少报。
- 续写时如果 `validate` 失败（比如拼起来的输入超过了 `max_input_tokens`），它不是报错，而是把已经拿到的内容当成正常结束 yield 出去，然后 `break`。这是**优雅降级**：用户拿到“部分结果 + finish_reason=length”，总比拿一个 500 好。

## 同一套逻辑，两种输出形态

Stream 是唯一真相。两个消费者吃它：

- SSE handler 把每个事件直接转发给浏览器；
- `generate()` 则把它攒成一个完整的 `InferResponse`：

```rust
while let Some(response) = stream.next().await {
    match response? {
        InferStreamResponse::Prefill(t) => result_prefill = t,
        InferStreamResponse::Intermediate { token, top_tokens } => {
            result_tokens.push(token);
            result_top_tokens.push(top_tokens);
        }
        InferStreamResponse::End { .. } => { /* 收尾 */ }
    }
}
```

循环结束后有个容易被忽略的检查：**如果没收到过 `End`，直接返回 `InferError::IncompleteGeneration`**（`router/src/infer/mod.rs:295`），而不是返回一个半截的 `InferResponse`。理由很朴素：返回半截响应等于对客户端撒谎说“生成完了”。

另一处小气但有意义的地方：`top_tokens` 只会在 `top_n_tokens > 0` 时才保留，否则整条链路都丢弃——每颗 token 带着 top-n 候选是一笔不小的内存。

## best_of：同一个问题问 N 遍

```rust
let mut infer_responses: Vec<InferResponse> = try_join_all(
    (0..best_of).map(|_| self.generate(request.clone()))
).await?;
```

注意是 `try_join_all` 而不是 `for` 循环 `await`（`router/src/infer/mod.rs:331`）。N 个 clone 的请求**并发**跑——GPU 本来就是靠 batch 吞吐的，串行跑三次不如三次一起进队列被 [Queue](04_queue.md) 合成一批。

选优的指标是**平均每 token logprob**：

```rust
let sequence_logprob = response.tokens.iter()
    .map(|token| token.logprob).sum::<f32>() / response.tokens.len() as f32;
```

为什么取平均而不是求和？因为 logprob 恒为负数：序列越长，求和越小。用求和的话，这个指标会系统性地偏向**短序列**，跟“哪个回答更可信”根本不是一回事。取平均把长度因素消掉了，比较的就变成纯粹的“每个 token 有多确信”。

`best_of` 有硬上限 `max_best_of`。原文称默认 2，但该默认值不在当前片段中，待核。超了会在 `validate_best_of` 阶段就被拒。原因很实际：每个 best_of 分支都占一个并发位。如果放开，一个用户就能用 `best_of=32` 把 128 个坑位吃掉四分之一。

函数最后返回 `(best_response, rest)` 两个值——具体消费者在 `router/src/server.rs` 里，相关代码位置待核。

## 聊天模板：把对话翻译成模型方言

模型不是天生懂 `[{"role": "user", "content": "你好"}]` 这种 JSON 的。每个模型家族有自己的一套方言：`<|user|>...<|assistant|>`、`[INST]...[/INST]`、`<start_of_turn>`……

翻译发生在启动时，只做一次（`router/src/infer/mod.rs:71`）：

```rust
let chat_template = tokenizer_config
    .chat_template
    .or(processor_config.chat_template)
    .and_then(|t| match t {
        ChatTemplateVersions::Single(template) => Some(template),
        ChatTemplateVersions::Multiple(templates) => templates
            .into_iter()
            .find(|t| t.name == "default")
            .map(|t| t.template),
    })
    .map(|t| ChatTemplate::new(t, tokenizer_config.bos_token, tokenizer_config.eos_token));
```

三个取舍藏在里面：

- 先看 `tokenizer_config`，没有再看 `processor_config`。VLM 常常把模板塞在 processor 里，这样两处都能覆盖。
- 如果 `chat_template` 是个数组（一个模型带多套模板），只取 `name == "default"` 那个。硬编码 `"default"` 是个明确的取舍——支持“用户自选模板”需要一整套 API 参数，收益不划算。
- 找不到模板时，`apply_chat_template` 返回 `InferError::TemplateError(TemplateNotFound)`，**不静默回退**成“把 messages 拼成字符串”。静默回退最坑：用户会拿到一个格式错误但看起来正常的 prompt，模型输出会变得莫名其妙，排查成本极高。渲染本身用的是 minijinja，实现在 `router/src/infer/chat_template.rs`。

## health：一个会记忆的布尔值

```rust
pub(crate) async fn health(&self) -> bool {
    let health = self
        .backend
        .health(self.backend_health.load(Ordering::SeqCst))
        .await;
    self.backend_health.store(health, Ordering::SeqCst);
    health
}
```

这段在 `router/src/infer/mod.rs:357`。关键在参数：它把**当前的健康状态**传给后端。第 2 章讲过 Backend 的两级检查——健康时只做便宜的 `device_health`（能不能在显存上分配），不健康时做重的 `model_health`（尝试重新拉起来）。这个“记忆”就存在 Infer 的 `AtomicBool` 里。

还有一处被动探测：生成过程中任何一次错误，立刻把健康标记打 false。不用等下一轮 health probe——真实请求失败本身就是最可靠的探测结果。这个设计让健康状态不是“定时猜”，而是“用真实流量记忆”。

## 设计取舍

**1. 限流放在进程内的信号量，而不是分布式限流。**
好处：零协调、O(1)、不需要 Redis。代价：多副本部署时全局并发 = 副本数 × 128，热点副本依然会超卖。真正保护 GPU 的其实不是这个信号量，而是 [Queue](04_queue.md) 的 batch 预算；信号量保护的是 router 自己的内存（每个挂着的请求都对应一个 SSE 连接和一堆 buffer）。替代方案是 token bucket + 全局配额，但那会让“拒绝”变成“等待”，p99 更不可控。

**2. 续写放在 router，不放在 Python。**
因为“这一批能塞多少 token”只有 router 侧知道：`max_batch_total_tokens`、`prefill_token_budget` 都是在 `backends/v3/src/backend.rs` 的 `batching_task` 里动态算出来的，Python 只负责“这一批算一次 forward”。把“请求太长”的处理放在知道预算的一侧，才能保证每一批都塞得满。代价是重复 prefill 和重新分词——靠 prefix caching 和 tokenizer 的稳定性摊销。

**3. 限流满了就拒绝，不排队。**
代价是突发流量下成功率下降，客户端必须实现重试。但排队对于一个“用户随时可能关掉标签页”的系统是负资产：请求被取消了 GPU 还在算，除非显式 `clear_cache`。

**4. permit 交给调用方持有。**
换来了 stream 可以被提前 drop、也可以被 SSE 慢慢消费的灵活性。代价是：如果哪天有人重构时忘了把 permit 传下去，限流会**静默**失效——没有编译错误，没有运行时告警，只是保护消失了。这是这类“资源守卫”设计的通病，缓解手段只有 code review 和压测。

**5. best_of 并发而非串行。**
代价是单请求可能吃掉 N 个并发位，最坏情况 128 × 2 = 256 个逻辑请求抢 128 个坑，会有一半直接被 `Overloaded` 拒掉。这其实是有意的：超卖时优先保证**已经接受**的请求跑完，而不是让所有请求都变慢。

**6. 续写失败时静默降级。**
用户拿到部分结果 + `finish_reason=length`，比 500 好。代价是监控上这种“降级结束”和正常的长度截断长得一模一样，只能靠日志区分——这是埋点上的债。

## 面试视角

**Q1：TGI 的并发限流为什么用 `try_acquire` 而不是 `acquire`？**
答：信号量容量 = `max_concurrent_requests`，`try_acquire` 满了立刻返回 `Overloaded` 让客户端尽早退避；因为推理请求一旦排队，排队时间不可控，而客户端超时后 GPU 仍在算，形成幽灵请求；代价是突发流量下成功率下降，需要客户端重试；边界是单副本，多副本时全局并发是 N × 128。
常见错误：说成“因为 async 里不能 await 信号量”或“`acquire` 会死锁”——都不是原因。

**Q2：一个请求要 2000 个 token，但单批预算只有 512，TGI 怎么处理？**
答：Backend 返回 `finish_reason = Length`；Infer 检查 `total_generated_tokens < max_total_new_tokens`，把这一轮生成的文本追加到 `local_request.inputs`，重新 `validate` 后再 `schedule`；对 SSE 用户透明，因为中间 token 照常流出；如果续写校验失败，则把已有结果作为 `End` yield 并 `break`，实现优雅降级；代价是重复 prefill，靠 prefix caching 摊销。

**Q3：为什么 `generate_stream` 要把 permit 和 stream 一起返回？**
答：因为 `OwnedSemaphorePermit` 的归还时机应该由消费者决定：SSE handler 只要还在消费 stream，就应当占着并发位；stream 被 drop 或消费完，permit 才自动释放。把 permit 留在 Infer 内部会让“请求何时算结束”变得模糊，而不返回又会让限流静默失效，所以用返回类型把契约显式化。