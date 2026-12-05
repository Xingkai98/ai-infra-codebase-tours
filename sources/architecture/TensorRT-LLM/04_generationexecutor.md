# Chapter 4: GenerationExecutor

先看一个真实现场。

你写了个脚本，把 300 条 prompt 一次性丢进 `llm.generate()`。前 136 条一切正常，第 137 条的时候引擎抛了一个异常：某个请求的 prompt 长度超过了 `max_seq_len`。这时候应该发生什么？

- 整个进程崩掉，剩下 163 条陪葬？
- 还是这一条报错，其他 299 条照常跑完？

把场景换一下：不是 prompt 太长，而是 GPU 显存炸了（CUDA OOM）。答案还一样吗？

这两个问题，就是 `GenerationExecutor` 存在的理由。它是整个框架的**前台**：顾客点单，它把订单交给后厨，持续回报进度，处理退单，并且在厨房真的着火时拉下卷帘门。第 3 章的 [LLM](03_llm.md) 是整台机器按下「生成」按钮的那一下，这一章我们钻进按钮后面，看是谁在接单。

## 前台在哪儿

先定位。`GenerationExecutor` 定义在 `tensorrt_llm/executor/executor.py:78`，并在 `tensorrt_llm/executor/executor.py:52` 被明确导出：

```python
__all__ = [
    "GenerationExecutor",
    "CppExecutorError",
]
```

注意它是个 `ABC`（抽象基类）。这不是实现细节，而是它的核心设计意图：**它只规定前台要会做哪几件事，不规定前台是站在大厅里的真人，还是电话转接系统**。

你在 `tensorrt_llm/executor/executor.py:47` 能看到两种实现被 `TYPE_CHECKING` 引用：

```python
if TYPE_CHECKING:
    from .._torch.disaggregation.kv_cache_transceiver import KvCacheTransceiver
    from .proxy import GenerationExecutorProxy
    from .worker import GenerationExecutorWorker
```

`GenerationExecutorWorker` 是同进程里直接干活的前台；`GenerationExecutorProxy` 是把订单转给另一个进程的前台。上层调用方不用关心是哪一种——这正是抽象接口的价值。

而 [LLM](03_llm.md) 就是那个调用方。第 3 章我们看到 `llm.generate(...)` 最终返回 `RequestOutput`，中间那层「提交并等待」的胶水，就是本章的主角。

## 前台只会两件事

翻开类定义，你会发现一个反直觉的事实：这个抽象类的抽象方法只有两个（`tensorrt_llm/executor/executor.py:110` 与 `:114`）：

```python
@abstractmethod
def submit(self, request: GenerationRequest) -> GenerationResult:
    pass

@abstractmethod
def abort_request(self, request_id: int) -> None:
    pass
```

**提交**和**取消**。就这两个。

生成呢？进度回报呢？生命周期管理呢？它们全都建立在这两个动词之上，用具体方法（非抽象）实现。这是一个非常克制的设计：不同的后端实现「怎么把订单送进厨房」的方式天差地别（同进程函数调用 vs 跨进程 IPC vs 网络），但「提交订单」和「退单」这两个语义是共通的。

顾客点单之后不是站在厨房门口等，而是拿到一张取餐凭证。`submit` 返回的就是这张凭证：`GenerationResult`（定义在 `tensorrt_llm/executor/result.py`）。你可以拿它读流式 token，可以等最终结果，也可以把它丢掉——但丢掉之后这个请求仍然在后台跑。

## 装修前台的构造函数

再看构造函数。抛开 postprocess 相关的两个参数，它做的事情其实是一份「前台必备物件清单」（`tensorrt_llm/executor/executor.py:80` 起）：

```python
self._error_queue = Queue()
self.doing_shutdown = False
self._fatal_error: Optional[BaseException] = None
self._last_client_id: int = 1
self._is_llm_executor = is_llm_executor
```

四样东西，对应四件事：

| 字段 | 类比 | 作用 |
| --- | --- | --- |
| `_error_queue` | 意见簿 | 后厨出事时记一笔，前台下次翻到时再处理 |
| `doing_shutdown` | 卷帘门开关 | 防止关门动作被递归触发 |
| `_fatal_error` | 事故记录 | 记录第一个不可恢复的错误 |
| `_last_client_id` | 号码牌计数器 | 给每个请求分配递增 ID |

`_last_client_id` 的推进方式值得一提，见 `_get_next_client_id`（`tensorrt_llm/executor/executor.py:190` 附近「待核」）：

```python
self._last_client_id = (self._last_client_id + 1) & ((1 << 64) - 1)
return self._last_client_id
```

用 `& ((1 << 64) - 1)` 而不是 `%`，是因为这是 64 位无符号回绕。服务跑得够久、请求够多，这个计数器真的会绕回来——不过那要 2 的 64 次方次请求，属于「物理上不会发生但代码必须正确」的那类细节。

构造函数最后还注册了一个退出钩子（`tensorrt_llm/executor/executor.py:88`）：

```python
atexit.register(
    lambda ref, finalizer=type(self).shutdown: finalizer(obj)
    if (obj := ref()) is not None else None,
    weakref.ref(self))
```

用 `weakref.ref` 而不是直接持有 `self`，是为了不阻止 GC 回收 executor。如果脚本中途就把 `llm` 变量删了，atexit 触发时 `ref()` 返回 `None`，于是什么也不做——既不泄漏，也不报错。

## 两个方便方法：给顾客的菜单

抽象方法只有两个，但调用方不该被迫手工拼 `GenerationRequest`。于是基类提供了两个具体方法，把「填单子」这件事包掉。

第一个是 `generate_async`（`tensorrt_llm/executor/executor.py:118`「待核」）。它的参数列表长到有 20 个，但真正重要的只有三步：

```python
self._maybe_initialize_iteration_results()
request = GenerationRequest(prompt_token_ids, sampling_params=sampling_params, ...)
result = self.submit(request)
```

> 说明：第二行在原文件里跨了十几行，为了控制篇幅这里做了压缩，字段名是一致的。

注意第 1 章 [LlmArgs](01_llmargs.md) 和第 2 章 [SamplingParams](02_samplingparams.md) 在这里会合：`LlmArgs` 早就在构造函数里被吃掉了，决定的是**这家店多大**；`SamplingParams` 则是此刻跟着这条请求走进来的那张点菜单，被原样塞进 `GenerationRequest`。

压缩之后还有一行小细节（`tensorrt_llm/executor/executor.py:172` 附近「待核」）：

```python
result = self.submit(request)
# release memory in time
if hasattr(request, "multimodal_params"):
    del request.multimodal_params
return result
```

多模态参数可能是一大坨图像/视频的中间张量。`submit` 之后引擎已经拿到自己需要的东西了，这时候立刻 `del` 掉，是不让这份内存在调用方手里多活一秒。

第二个是同步版 `generate`（`tensorrt_llm/executor/executor.py:205` 附近「待核」）。它处理两种输入：单条 prompt，或者一批 prompt。核心逻辑就是「拆开、逐个提交、然后逐个等」：

```python
unbatched = isinstance(prompt_token_ids[0], int)
if unbatched:
    prompt_token_ids = [prompt_token_ids]

for i, p in enumerate(prompt_token_ids):
    future = self.generate_async(p, sampling_params=sp, ...)
    futures.append(future)

for future in futures:
    future.result()

if unbatched:
    futures = futures[0]
return futures
```

这段代码值得读两遍。它**先全部提交，再全部等待**，而不是「提交一个等一个」。这在餐厅里就相当于：先把十桌的单一起下了，再去挨桌等菜——后厨因此可以合批，吞吐完全不一样。这个「先批量提交」的顺序，是同步 API 还能保持吞吐的关键。

顺带一提 `_maybe_initialize_iteration_results`（`tensorrt_llm/executor/executor.py:262` 附近「待核」）：当 `_is_llm_executor` 为真时，每次提交都会把 `_iter_stats_result` 和 `_iter_kv_events_result` 这两个单例 `IterationResult` 标记为 `mark_undone()`。这样下一次读统计时就知道「你上次读完之后又有新数据了，等一下再读」。这就是「持续回报进度」的实现方式。

## 一个请求的完整旅程

把上面这些串起来，就是下面这张图。左边是调用方（你在 [LLM](03_llm.md) 里按下的那一行），右边是引擎、错误队列。

```mermaid
sequenceDiagram
    participant U as LLM
    participant E as Executor
    participant W as Worker
    participant Q as Error Queue
    U->>E: generate async with prompt tokens
    E->>W: submit a generation request
    W-->>E: hand back a result handle
    E-->>U: return the future right away
    U->>W: block on result for the final text
    W-->>Q: push any background failure
    U->>E: poll for errors before next read
    E->>Q: drain the error queue
    Q-->>E: hand back the first failure
    E-->>U: raise it in the calling thread
```

请注意箭头不再是「同步调用 → 返回结果」：`submit` 立刻返回，真正的等待发生在调用方读结果的时候。而错误是**绕了一圈才回来的**：后厨（Worker）出问题时没法直接把异常抛进调用方线程，只能放进 `Error Queue`，等调用方下次来翻。

## 错误的两种命运

前台最关键的能力，是把「一桌客人的问题」和「厨房着火」区分开。这段逻辑在 `_handle_background_error`（`tensorrt_llm/executor/executor.py:290` 附近「待核」）里，骨架如下：

```python
if isinstance(error, RequestError):
    # 单请求错误，可以被捕获后忽略
    ...
elif isinstance(error, str):
    error = RequestError(error)
else:
    self._set_fatal_error(error)
    self.shutdown()
raise error
```

三种输入，两种命运：

- **`RequestError`**：这条请求自己的问题（prompt 太长、参数非法）。它被包裹后重新抛出，`_fatal_error` 不变，服务继续。
- **字符串**：被当成 `RequestError` 处理，只是顺手打一行 debug 日志。这说明错误在生产链路上已经被转成文本了，信息量有损，但至少不会误杀服务。
- **其他任何 `BaseException`**：CUDA OOM、NCCL 超时、C++ 侧崩溃。走 `_set_fatal_error` + `shutdown()`。为什么这么狠？因为显存炸过之后，KV cache 里的块可能已经对不上了，CUDA context 也可能废了。继续接单只会返回垃圾，还不如拉闸。

回到开头那两个场景：第 137 条 prompt 太长 → 只有它死，剩下 163 条照常跑完；GPU OOM → 整个 executor 关停，所有在飞的请求都失败。**这个区别不是拍脑袋定的，是错误分类决定的。**

`_set_fatal_error` 自己只有几行（`tensorrt_llm/executor/executor.py:335` 附近「待核」）：

```python
if self._fatal_error is None:
    self._fatal_error = error
    logger.error(f"Fatal engine error recorded: {repr(error)}")
```

只记第一个。代码注释里老实承认了一个 TOCTOU race：两个线程可能同时通过 `is None` 检查。但后果只是日志里换一个错误——反正两个都是致命的，两个都会触发 shutdown。

## 健康检查：不用读结果也能问「还活着吗」

上面那套机制有个空白：**如果调用方从此不再读结果，错误就永远不会被发现**。比如一个 OpenAI 兼容的服务，客户端断连了，服务端没人去 `result()`，那 OOM 之后这个实例会一直挂着装死。

于是有了 `check_health()`（`tensorrt_llm/executor/executor.py:355` 附近「待核」）。它返回一个布尔值，判断三件事：

```python
if self.doing_shutdown or self._fatal_error is not None:
    return False
```

外加把错误队列**整个倒空**。注释里特别说明了为什么不复用 `_handle_background_error`：后者是给主线程用的，会调 `shutdown()` 然后 `raise`；从事件循环线程或者健康检查线程里调它会重入。

倒空也有讲究——必须**全倒**，不能只取一个。否则队列里如果「`RequestError` 在前、fatal error 在后」，第一次健康检查取到 `RequestError` 就停了，真正的致命错误要等到下一次才暴露。

`is_shutdown()`（`tensorrt_llm/executor/executor.py:350` 附近「待核」）则是更轻量的一问，只看两个标志位，不碰队列。

## 谁负责关门

最后一块是生命周期。`shutdown` 是 `staticmethod`（`type(self).shutdown` 出现在 atexit 的 lambda 里就是这个意思），意味着它不依赖实例状态——解释器退出时，即使对象已经被回收了一半，也能安全调用。

`doing_shutdown` 这个 flag 的存在理由写在注释里：后台线程抛错时会触发 `shutdown()`，而 `shutdown()` 过程中又可能触发新的错误。如果不设这个闸，就会递归关门，最后变成一个栈溢出。

## 设计取舍

**为什么抽象方法只有两个？**

如果换成「把所有逻辑都塞进基类」的模板方法模式，`GenerationExecutor` 会变成一个巨大的、牵一发动全身的类。现在的做法相当于定义了一个**最小契约**：后端只需要回答「怎么提交」和「怎么取消」，其余全部复用。代价是基类里那些具体方法必须写得足够通用——`generate_async` 那 20 个参数就是代价的一部分，其中不少后端可能根本不支持。

**为什么用队列传错误，而不是让 Future 携带异常？**

每个请求有自己的 `GenerationResult`，它可以携带自己那条请求的异常。但引擎级错误**不属于任何请求**——OOM 的时候可能有 200 个请求同时失败，也可能一个都没有。队列是广播语义，Future 是点对点语义。用队列的代价是：错误发现是延迟的，必须等到调用方下次轮询。

**为什么区分 per-request 和 fatal？**

因为两类错误的恢复成本差了几个数量级。一条请求参数不合法，重试改参数就行；一次 CUDA OOM，整个进程的显存状态都不可信了。粗暴地「一律 shutdown」会让一条坏 prompt 打挂整个服务；反过来「一律吞掉」会在引擎已经废了之后继续返回垃圾 token。分类靠 `isinstance` 判断，所以字符串错误会被**当成 per-request 处理**——这是一个有意的保守选择：宁可漏杀，不可误杀。

**负载下会怎样？**

三个薄弱点：

1. `_error_queue` 是无界的。如果每个请求都在报 `RequestError` 而调用方从不 drain（比如只做批量生成、从不检查健康状态），队列会一直涨。
2. `check_health` 的 drain 和正常读取会**竞争**同一个队列。健康检查消费掉的错误，正常读取就拿不到了。这在实践中通常没问题（健康检查只关心 true/false），但语义上确实有损。
3. `_set_fatal_error` 存在注释里承认的 TOCTOU race。后果可控（都是致命错误），但如果未来有人在这里加「根据错误类型决定恢复策略」的逻辑，这个 race 就会变成真 bug。

## 面试视角

**Q1：为什么 `submit` 返回的是 `GenerationResult` 句柄，而不是直接返回生成的文本？**

答：生成是增量过程，一次提交可能产出成百上千个 token，流式场景下调用方需要边收边用。句柄把「提交」和「等待」解耦，调用方可以先提交一百条再去挨个等，让引擎有机会合批。代价是多了一层间接和一份必须被管理的资源——忘记读结果或忘记 `abort` 都会留下悬挂的请求。边界在于：同步 API 并没有绕过这套机制，`generate` 只是 `generate_async` 加 `result()` 的糖。

常见错误答案：「因为要支持多线程。」单线程照样可以异步，异步的核心是「提交」和「完成」在时间上分离，跟线程数无关。

**Q2：后台线程抛异常了，主线程怎么知道？**

答：走 `_error_queue`（`tensorrt_llm/executor/executor.py:94`）。后台把异常对象塞进队列，主线程在下一次读结果时用 `get_nowait()` 取出来重新抛出。之所以不能直接 `raise`，是因为 Python 的异常无法跨线程传播。取舍是错误发现变成延迟的，所以额外提供了 `check_health()` 做主动探测。边界：如果调用方从此不再读任何结果，错误会永远躺在队列里——这正是健康检查存在的理由。

常见错误答案：「用 `signal` 通知主线程。」信号只在主线程有效，而且 handler 里几乎不能做任何有意义的操作，根本不是这套场景的解法。

**Q3：一个请求报错和引擎崩溃，处理方式有什么区别？为什么？**

答：`RequestError` 和字符串被当作单请求错误，只重抛不关停；其他 `BaseException` 走 `_set_fatal_error` 加 `shutdown()`。理由是恢复成本不同：参数问题改一改就能重试，而 OOM 之后 KV cache 和 CUDA context 都可能已经损坏。边界在于分类是靠 `isinstance`，字符串会被保守地当成 per-request，这意味着某些本该致命的错误可能被漏掉。

常见错误答案：「任何异常都 shutdown 最安全。」这会让一条坏 prompt 打挂整个服务。

**Q4：`check_health` 为什么不直接调用 `_handle_background_error`？**

答：因为 `_handle_background_error` 的契约是「只能从主线程调用，会 shutdown 并 raise」。从事件循环线程或监控线程调用它会造成重入——shutdown 过程中又触发新的健康检查，然后又 shutdown。`check_health` 只读加 drain、返回布尔值、不抛异常，因此可以安全地从任意线程调用。它还刻意**全量倒空**队列，防止一个 `RequestError` 挡住后面的 fatal error。

常见错误答案：「因为 `check_health` 要求更快。」性能不是主要动机，正确性和可重入性才是。

**Q5：`atexit` 为什么要用 `weakref.ref(self)` 而不是直接注册 `self.shutdown`？**

答：直接注册等于在 atexit 的全局表里放了一个强引用，executor 就永远无法被 GC 回收——哪怕用户已经删掉了 `llm` 变量。用弱引用之后，atexit 触发时 `ref()` 返回 `None` 就跳过，既不泄漏也不报错。边界是：如果对象在脚本结束前就被回收了，GPU 资源必须已经在别的地方释放过，否则会泄漏显存。这也是为什么 `shutdown` 是 `staticmethod`：解释器退出阶段，实例状态可能已经被拆得七零八落。

常见错误答案：「为了防止循环引用。」`weakref` 解决的是「全局表持有活对象」的问题，循环引用有 GC 管。

## 下一章

现在你知道前台长什么样，也知道它只有两个动作：提交和取消。

但按下 `submit` 之后，请求并不会直接飞到 GPU 上。它先要**排队**——谁排在前面？新来的请求会不会插队？优先级高的请求能不能抢在低优先级前面？如果一次只能塞 8 条进 GPU，剩下的 292 条在哪儿等着？

那是前台柜台下面那块排号屏幕的事。下一章 [WaitingQueue](05_waitingqueue.md) 会告诉你这块屏幕是怎么实现的，以及为什么「先进先出」和「优先级队列」在数据结构上的差距，会直接变成延迟曲线上的差距。