# Chapter 8: LLMEngine

想象你开了一家小型印刷厂。客户把一段手写稿递到前台，几分钟后拿到一本装订好的小册子。前台不会自己排版、不会自己开印刷机、也不会自己裁纸——它只做一件事：**确认这份稿子走完每一道工序，然后在小册子出来的那一刻交还给客户**。

如果你问客户“你的册子是怎么做出来的”，他大概会说“交给前台就行了”。但真正的问题是：**前台怎么知道什么时候该把稿子递给排版、什么时候该去印刷机旁边等、什么时候该把成品拿回来？**

`LLMEngine` 就是 vLLM 里的这个前台。你已经在前七章里分别见过了排版车间（[VllmConfig](01_vllmconfig.md)）、油墨与纸张（[BaseModelLoader](02_basemodelloader.md)）、印刷机型号（[AttentionBackend](03_attentionbackend.md)）、每台机器的操作员（[WorkerBase](04_workerbase.md)）、车间主管（[Executor](05_executor.md)）、纸张仓库管理员（[KVCacheManager](06_kvcachemanager.md)）和总调度室（[SchedulerInterface](07_schedulerinterface.md)）。

本章要回答的是：**是谁把这些车间串成一条流水线，让一段 prompt 变成 token？**

---

## 一、一条装配线上的三个工位

先把最朴素的场景摆出来：你用 `LLM` 跑一次离线推理，一段 prompt 进去，一段文本出来。

很多人会以为这中间是“模型 forward 了一下”。实际上，一个请求要穿过三个物理位置完全不同的工位：

| 工位 | 干什么 | 在哪张卡上 |
| --- | --- | --- |
| `InputProcessor` | 渲染模板、tokenize、打包成 `EngineCoreRequest` | CPU |
| `EngineCore` | 调度、分配 KV cache、跑前向、采样出 token | GPU |
| `OutputProcessor` | detokenize、判断 stop 条件、组装 `RequestOutput` | CPU |

`LLMEngine` 把这三个工位钉在同一张工作台上。看它的构造函数骨架（`vllm/v1/engine/llm_engine.py:57`，行号待核）：

```python
self.renderer = renderer = renderer_from_config(self.vllm_config)
self.input_processor = InputProcessor(self.vllm_config, renderer)
self.output_processor = OutputProcessor(
    renderer.tokenizer,
    collect_stats=self.collect_stats,
    stream_interval=self.vllm_config.scheduler_config.stream_interval,
)
self.engine_core = EngineCoreClient.make_client(...)
```

四行代码，一条装配线就搭好了。左边是原料入口，右边是成品出口，中间那个 `engine_core` 是唯一碰得到 GPU 的环节。

注意 `OutputProcessor` 的构造参数里有一个 `stream_interval`——它来自 `scheduler_config`。这是一个很值得玩味的细节：**引擎把调度器的配置借给了输出侧**，因为“多久往前端吐一次增量 token”本质上是一个和调度节奏相关的决定。

---

## 二、建厂：`from_engine_args`

装配线不是凭空出现的。真实的启动路径是这样的（`vllm/v1/engine/llm_engine.py:150`，行号待核）：

```python
vllm_config = engine_args.create_engine_config(usage_context)
executor_class = Executor.get_class(vllm_config)
return cls(
    vllm_config=vllm_config,
    executor_class=executor_class,
    log_stats=not engine_args.disable_log_stats,
    multiprocess_mode=enable_multiprocessing,
)
```

三步，一步都不能少：

1. **把命令行收拢成一张总单**——这就是第 1 章 [VllmConfig](01_vllmconfig.md) 讲的事，本章不重复。
2. **选后厨主管**——`Executor.get_class` 根据 `parallel_config` 决定用 `UniProcExecutor` 还是 `MultiprocExecutor`，见第 5 章 [Executor](05_executor.md)。选择逻辑在 `vllm/v1/executor/abstract.py:66`（行号待核）。
3. **决定门面开在哪**——`multiprocess_mode` 决定引擎核心跑在同一个进程里，还是跑在另一组进程里。

第三步是这一章最容易被忽略、但最影响架构理解的一步。

### 同一个门面，两种后台

当 `multiprocess_mode=False` 时，`EngineCoreClient` 造出来的是一个进程内的直通客户端。此时 `LLMEngine.__init__` 里还会执行一段只在单进程下成立的代码：

```python
self.model_executor = self.engine_core.engine_core.model_executor
```

也就是说，`model_executor` 这个属性**只有在单进程模式下才存在**。它是一段 v0 时代留下来的兼容路径。多进程模式下，模型执行器住在另一个进程里，主进程根本拿不到它。

同时，代码还做了一件很体贴的事：

```python
model = self._get_driver_model_for_cleanup()
if model is not None:
    self._finalizer = weakref.finalize(
        self, LLMEngine._cleanup_instance_caches, weakref.ref(model))
```

它用一个弱引用终结器，保证引擎对象被回收时能主动解开那些钉住模型字节码的钩子，把显存还回去。这是一条“装配线停工后要打扫厂房”的规则。

---

## 三、上料：`add_request` 做了什么

现在第一个请求来了。你调用 `engine.add_request(...)`，这个方法在 `vllm/v1/engine/llm_engine.py:250` 附近（行号待核）。它的第一条语句不是业务逻辑，而是防御：

```python
if not isinstance(request_id, str):
    raise TypeError(f"request_id must be a string, got {type(request_id).__name__}")
```

把类型校验放在最前面，是为了让错误在**注册任何状态之前**抛出——否则你会得到一个半登记的请求，后面清理起来很麻烦。

接着是真正的工作，分两半：

```python
request = self.input_processor.process_inputs(request_id, prompt, params, ...)
req_id = request.request_id
self.output_processor.add_request(request, prompt_text, None, 0)
self.engine_core.add_request(request)
return req_id
```

这三步的顺序有讲究：

- **先算**：`process_inputs` 把 prompt 渲染、tokenize、补上默认参数，产出一个 `EngineCoreRequest`。
- **再挂账**：`output_processor.add_request` 在输出侧登记“我欠这个客户端一个结果”。注意此时还什么都没有生成，但账已经记上了。
- **最后投料**：`engine_core.add_request` 把请求丢进调度队列。

如果顺序反了会怎样？假设先投料再挂账：GPU 可能在 `output_processor` 还没准备好接结果的时候就已经吐出了第一批 token，这些 token 就会掉在地上。**先挂账再投料**，本质上是一个“接收端先就位”的协议。

### 一个请求变成 n 个请求

`SamplingParams.n > 1` 时，`add_request` 走的是另一条分支：

```python
parent_req = ParentRequest(request)
for idx in range(n):
    request_id, child_params = parent_req.get_child_info(idx)
    child_request = request if idx == n - 1 else copy(request)
    child_request.request_id = request_id
    self.output_processor.add_request(child_request, prompt_text, parent_req, idx)
    self.engine_core.add_request(child_request)
```

一个用户请求被拆成 n 个子请求，各自有独立的 `request_id`，但共享同一个 `ParentRequest`。调用方拿到的仍然是那个父 id。

这是一个很务实的设计：**调度器不需要知道“n 采样”这回事**。在它眼里只有 n 个普通请求，各自跑各自的。等到输出侧需要用 `parent_req` 和 `idx` 把这些兄弟重新拼回一个结果。复杂度被压在了引擎层和输出层，没有污染调度器。

顺带一提，最后一个子请求复用的是原始对象而不是拷贝（`request if idx == n - 1 else copy(request)`），省一次深拷贝。这种小气的地方在热路径上到处都是。

---

## 四、一个节拍：`step()`

装配线搭好了，料也上了。现在需要有人喊“走一步”。

`step()` 就是这个节拍器，定义在 `vllm/v1/engine/llm_engine.py:377` 附近（行号待核）。它的注释把动作标成两拍：

```python
# 1) Get EngineCoreOutput from the EngineCore.
outputs = self.engine_core.get_output()
# 2) Process EngineCoreOutputs.
processed_outputs = self.output_processor.process_outputs(...)
```

**第一拍问“有货吗”，第二拍把货拆包。** 注意这里没有“提交新请求”的动作——新请求是异步地从 `add_request` 那条路进入 `engine_core` 的。`step()` 只负责把已经算出来的东西取回来。

这个不对称非常重要：引擎主循环是**拉模式**，而不是“推一步、等一步”。调度器在 `EngineCore` 内部自己决定这一步算哪些请求，`LLMEngine` 只关心结果。

### 空转也要跟着跑

多卡数据并行时，还有一个容易被忽略的分支：

```python
if self.dp_group is not None and not getattr(
    self.engine_core, "last_step_model_executed", True
):
    self.engine_core.execute_dummy_batch()
```

如果这一步这个 DP rank 没有真正跑前向，它仍然要塞一个 dummy batch 进去。原因很朴素：**集合通信是集体动作，少一个人就卡死**。别的 rank 在做 all-reduce，你这边袖手旁观，那所有卡就一起挂着。

`has_unfinished_requests` 里也有对称的一段，通过 `ParallelConfig.has_unfinished_dp` 把所有 DP rank 的“还没干完”聚合成一个全局判断，并把 `should_execute_dummy_batch` 置位。这是一个典型的“局部空闲、全局同步”问题。

### 请求怎么被撤销

`abort_request` 只有两行：

```python
request_ids = self.output_processor.abort_requests(request_ids, internal)
self.engine_core.abort_requests(request_ids)
```

先摘输出侧的账，再让核心里撤单。顺序和前面对上了：**接收端先关门**。这样即使 GPU 上还有一批 token 在路上，它们到达时也不会被错当成某个新请求的结果。

---

## 五、把镜头拉远：一次请求的完整路径

```mermaid
sequenceDiagram
    participant U as User
    participant E as LLMEngine
    participant I as InputProcessor
    participant C as EngineCore
    participant O as OutputProcessor
    U->>E: add request with prompt
    E->>I: tokenize and build engine request
    I-->>E: engine core request
    E->>O: register pending output
    E->>C: enqueue request
    U->>E: step
    E->>C: get output
    C-->>E: engine core outputs
    E->>O: detokenize and check stop
    O-->>E: request outputs
    E-->>U: list of request output
```

这张图里有一个值得反复看的地方：`LLMEngine` 出现在每一条边的端点，但它**自己不算任何东西**。它不 tokenize、不跑前向、不 detokenize。它的全部价值在于**持有那三个组件的引用，并规定它们的调用顺序**。

这就是所谓的“门面”（facade）模式。门面不干活，门面负责让调用方以为只有一个东西在干活。

---

## 六、它其实叫“Legacy”

翻到 `vllm/v1/engine/llm_engine.py:55`（行号待核），你会看到这个类的 docstring 只有一行：

```
Legacy LLMEngine for backwards compatibility.
```

这句话值得停下来想一想。`LLMEngine` 在 v1 架构里已经不再是那个“核心引擎”了——真正的核心是 `EngineCore`，跑在另一组进程里，管着调度器、KV cache 和执行器。`LLMEngine` 保留下来，是因为有大量代码（包括 `LLM`，见第 10 章 [LLM](10_llm.md)）依赖这个同步接口。

于是它的职责被压缩成了一个非常具体的形状：**同步 + 阻塞 + 单线程**。`step()` 一调用就阻塞到结果回来；`add_request` 一调用就同步地做完了 tokenize。

这个形状在离线批量跑的时候很舒服，但在在线服务里就致命了——一万个并发连接，你不可能为每个连接起一个线程去阻塞在 `step()` 上。

所以这里的取舍不是“同步好不好”，而是“要不要为了兼容保留一个明显不适配在线场景的形状”。vLLM 的答案是：保留，但把它和异步门面彻底分开。

---

## 七、设计取舍

**取舍一：门面持有三个组件，而不是继承它们。**

`LLMEngine` 完全可以继承 `InputProcessor` 或者自己实现 tokenize。它选择了组合。好处是三个组件的生命周期和测试都独立，坏处是每次请求都要经过三次方法转发。在每秒几万 token 的吞吐下，这几次转发当然是噪声；但换来的是 `InputProcessor` 可以被 `AsyncLLM` 复用（见第 9 章 [AsyncLLM](09_asyncllm.md)），一行不改。**这是用一点点调用开销买组件复用。**

**取舍二：`step()` 是拉模式，不是推模式。**

主循环写成“问一次、拿一批”，意味着引擎的节奏由调用方掌握。离线场景下这很方便：你想跑多久跑多久，想在哪一步停下看结果就在哪一步停。代价是引擎自己没法决定“什么时候该继续跑”——它必须被反复调用。

这也解释了后面 `has_unfinished_requests` 为什么要做得那么细：既然调用方要自己判断“还要不要再来一次”，那这个判断就必须绝对可靠，包括多 DP rank 的聚合。判断错了，要么提前退出丢结果，要么空转烧 CPU。

**取舍三：n 采样在引擎层扇出。**

另一种做法是让调度器感知 `n`，在采样时一次出 n 个 token。vLLM 没有这么做。扇出的好处是调度器完全无感，坏处是 n 个兄弟请求会**各自占一份 KV cache**——即便它们的 prompt 完全一样。

等等，那不就浪费了吗？不会。第 6 章 [KVCacheManager](06_kvcachemanager.md) 里的前缀缓存会把相同 prompt 的块共享掉，只有真正分叉之后的块才各占一份。**扇出把复杂度交给了缓存，而不是交给了调度。**

**取舍四：多进程模式拿不到 `model_executor`。**

为了兼容 v0，单进程模式下暴露了 `self.model_executor`；多进程模式下这个属性根本不存在。这意味着任何写 `engine.model_executor.xxx` 的代码都是隐式单进程绑定的。这是一个已知的、被 docstring 承认的债务——只要还有旧代码在用，就不能删。

**系统压力下会发生什么？** 当请求量远超 GPU 能力时，`add_request` 依然会飞快地返回（它只做 CPU 侧的活，然后把请求丢进队列），但 `step()` 拿回来的输出会越来越稀疏。队列长度会持续增长，直到 `scheduler_config` 里配置的上限把它挡住。这就是为什么在线服务必须走 [AsyncLLM](09_asyncllm.md)——同步门面在这种压力下没有背压，只会把内存吃光。

---

## 八、面试视角

**Q1：`LLMEngine` 和 `EngineCore` 是什么关系？**

答：`LLMEngine` 是同步门面，负责把输入处理、核心执行、输出处理串成固定顺序；`EngineCore` 是真正管调度、KV cache 和前向的核心。二者之间通过 `EngineCoreClient` 通信，可以是进程内直通，也可以是跨进程 IPC。`LLMEngine` 的 docstring 自己承认它是 legacy，保留是为了向后兼容。**常见误区**：以为 `LLMEngine` 里存着模型或者调度器——它在多进程模式下两个都拿不到。

**Q2：为什么要先 `output_processor.add_request` 再 `engine_core.add_request`？**

答：这是接收端先就位的协议。如果先投料，GPU 可能在输出侧还没建好账目时就产出了第一批 token，这些 token 无处可去。反过来，先挂账再投料，最坏情况是账挂了但结果一直没来（由 abort 清理）。**常见误区**：认为顺序无所谓，反正都是内存操作。

**Q3：`n > 1` 时为什么在引擎层扇出而不是在调度器里处理？**

答：扇出后调度器眼里只有 n 个普通请求，不需要任何特殊分支；prompt 相同的部分由前缀缓存共享，不会重复占 KV cache。代价是输出侧需要 `ParentRequest` 把兄弟请求的结果重新拼装，并且要处理某个子请求先完成的情况。**常见误区**：以为扇出会导致 n 倍的 KV cache 浪费——实际上共享前缀的部分是复用的。

**Q4：DP 场景下，某个 rank 这一步没活干会怎样？**

答：它必须执行一个 dummy batch 参与集合通信，否则其他 rank 会在 all-reduce 上永久阻塞。`has_unfinished_requests_dp` 会聚合所有 rank 的状态，并在需要时置位 `should_execute_dummy_batch`。**常见误区**：以为“没请求就跳过这一步”是优化——在数据并行里那是死锁。

**Q5：`step()` 为什么是拉模式而不是推模式？**

答：拉模式把节奏交给调用方，离线推理时可以精确控制每一步、随时检查中间结果；引擎本身不需要维护一个后台循环。代价是调用方必须自己判断“还要不要再调一次”，这个判断的正确性由 `has_unfinished_requests` 保证。在线场景下这个形状不合适，所以要换 [AsyncLLM](09_asyncllm.md)。**常见误区**：以为 `step()` 会提交新请求——它只取结果。

---

## 九、下一章

到这里，你已经看清了这条装配线的三个工位、上料协议、节拍器，以及它为什么被贴上“legacy”的标签。

但还有一个问题悬在半空：**在线服务里，一万个连接同时在等 token，谁来当那个不停喊“走一步”的人？** 如果每个连接都自己调 `step()`，那就成了一万个线程抢一把锁。

下一章 [AsyncLLM](09_asyncllm.md) 会给你答案：它把同一个装配线包进一个 asyncio 事件循环，用一条后台输出流把结果分发给所有等待者。你会发现，`LLMEngine` 里那些看起来笨拙的同步调用，在异步门面下全部变成了“可被 await 的边界”。