# Chapter 4: WorkerBase

假设你已经敲下 `vllm serve`，配置文件已经收拢成一张总单（第 1 章 [VllmConfig](01_vllmconfig.md)），权重文件已经从 HuggingFace 下载好（第 2 章 [BaseModelLoader](02_basemodelloader.md)），连注意力 kernel 都选好了发动机（第 3 章 [AttentionBackend](03_attentionbackend.md)）。

现在，第一个请求进来了。**是谁把真正的 token 喂给那张显卡的？**

答案不是 `LLMEngine`，不是 `Scheduler`，也不是那个体积庞大的 `Attention` 模块。是每张卡上蹲着的一个小角色：`WorkerBase` 的一个子类实例。

---

## 一、后厨的灶台

想象一家后厨里有 8 个灶台。老板（引擎）只管发号施令：“3 号桌的宫保鸡丁，开始做。” 但真正抄起锅铲的，是每个灶台前的那位厨师。每位厨师有自己的灶、自己的锅、自己的那份食材；他们之间不能互相借锅，只能通过传菜口（进程间通信）交换半成品。

`WorkerBase` 就是这位厨师。它是**单设备执行单元的抽象**：一个进程、一张卡、一份模型权重、一个模型 runner。它的职责只有四件事：

1. 把这张卡初始化好（`init_device`）；
2. 把权重搬到这张卡上（`load_model`）；
3. 跑一次前向（`execute_model`）；
4. 从 logits 里采样出 token（`sample_tokens`）。

在本章之前出现过的所有东西，都是“发号施令”或“准备材料”的环节。**从本章开始，我们终于站到了灶台前。**

---

## 二、WorkerBase 记录了什么

先看构造函数（`vllm/v1/worker/worker_base.py:57`）：

```python
def __init__(
    self,
    vllm_config: VllmConfig,
    local_rank: int,
    rank: int,
    distributed_init_method: str,
    is_driver_worker: bool = False,
) -> None:
```

五个参数，每个都对应厨师入职工牌上的一栏：

- `vllm_config`：总单。后面会拆成 `model_config`、`cache_config`、`parallel_config` 等十几个引用（`worker_base.py:76` 起），随用随取；
- `local_rank`：**本机第几张卡**——“你在 3 号灶台”；
- `rank`：**全局第几号**——“你是全公司第 7 号员工”。在 8 卡 tp=4、pp=2 的部署里，这两个数字不一样；
- `distributed_init_method`：分布式进程组怎么握手；
- `is_driver_worker`：是不是**主厨**。主厨负责接收指令、把 `scheduler_output` 广播给其他灶台，其他人只管炒菜。

构造函数里还做了件容易被忽略的事（`worker_base.py:93`）：

```python
self.parallel_config.rank = rank
```

这行把 rank 写回了共享的 `vllm_config`。听起来危险——配置被改了？其实安全：每个 worker 进程拿到的 `VllmConfig` 是跨进程 pickle 过来的一份**副本**，各改各的，互不影响。

最后，`device` 和 `model_runner` 被留成 `None`（`worker_base.py:100`）：

```python
self.device: torch.device | None = None
self.model_runner: nn.Module | None = None
```

**构造函数不碰硬件。** 这时厨师刚领完工牌，还没进厨房。真正的开火在后面。

---

## 三、一个 worker 的一天

`WorkerBase` 的方法按时间顺序排下来，就是一份值班表：

| 阶段 | 方法 | 干什么 |
|---|---|---|
| 到岗 | `init_device`（:183） | 选定 CUDA 设备、设置随机种子、初始化通信组 |
| 备料 | `load_model`（:223） | 调用第 2 章的 loader，把权重搬上卡 |
| 试锅 | `compile_or_warm_up_model`（:132） | 跑几轮假 batch，捕获 CUDA graph，测显存 |
| 炒菜 | `execute_model`（:227） | 按 `scheduler_output` 跑一次前向 |
| 装盘 | `sample_tokens`（:238） | 从 logits 采样 |
| 收工 | `shutdown`（:260） | 释放资源 |

先看最不起眼的 `init_device`：

```python
def init_device(self) -> None:
    """Initialize device state, such as loading the model or other on-device
    memory allocations.
    """
    raise NotImplementedError
```

基类里只有一句 `raise NotImplementedError`。这并非“偷懒”，这正是本章反复出现的模式：**`WorkerBase` 定的是契约，并非菜谱。**

再看前向那一对方法：

```python
def execute_model(
    self, scheduler_output: SchedulerOutput
) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
    """若返回 None，必须紧接着调用 sample_tokens。"""
    raise NotImplementedError
```

注意返回类型里的 `None`。这不是失败，是**“前半程跑完了，采样还没做”**的信号。为什么要把一次前向拆成两段？因为结构化输出需要先用 grammar 算出一个 bitmask，再拿它去约束采样。执行器执行 `execute_model`、调度器那边算出 bitmask、执行器再调用 `sample_tokens`。具体流程到第 7 章 [SchedulerInterface](07_schedulerinterface.md) 再展开。

---

## 四、为什么整个类里几乎没有实现

翻一遍 `WorkerBase`，你会发现 20 多个方法清一色 `raise NotImplementedError`。真正的实现在子类里：`GPUWorker`、`CPUWorker`、`XPUWorker`、`TPUWorker`……它们各自实现同一套方法名。

为什么不用鸭子类型（有 `execute_model` 就行），非要立一个基类？

因为**调用方需要知道该调用谁**。`Executor` 拿到 `vllm_config` 之后，靠一个字符串类名去找 worker 类（`vllm/v1/executor/abstract.py` 的 `Executor.get_class`，行号待核）。名字从 `parallel_config.worker_cls` 里读出来，可能是 `"vllm.v1.worker.gpu_worker.Worker"`，也可能是用户自己写的插件类。如果只有鸭子类型，`Executor` 就无从知道“这个字符串对应的类应该长什么样”。基类就是这份**约定**。

而真正把字符串变成对象的，是 `WorkerWrapperBase`（`worker_base.py` 后半部分，行号待核）。每个 worker 进程里先造一个 wrapper，再由它反射加载真正的类：

```python
worker_class = resolve_obj_by_qualname(parallel_config.worker_cls)
if worker_extension_cls:
    worker_class.__bases__ = worker_class.__bases__ + (worker_extension_cls,)
```

第二行是 vLLM 里挺有意思的一手：**运行时动态改继承链**。用户传入一个 `worker_extension_cls`，它会被塞进基类元组里，于是子类凭空多出几个可供 `collective_rpc` 调用的方法，而原 worker 类一行都不用改。就像给厨师配了一把通用扩展刀，不用改他的工牌。

---

## 五、谁在叫这些方法

Worker 自己不跑循环。它蹲在那儿等人点单。点单的人是 `Executor`。

一次“做这道菜”的完整往返大约是这样：

```mermaid
sequenceDiagram
    participant E as Executor
    participant P as WorkerProc
    participant W as WorkerBase
    participant R as ModelRunner

    E->>P: Spawn one process per rank
    P->>W: Build worker and inject extensions
    E->>W: Init device
    E->>W: Load model weights
    E->>W: Compile or warm up model
    E->>W: Execute model with one scheduler step
    W->>R: Run the forward pass for the batch
    R-->>W: Return logits and sampled tokens
    W-->>E: Return model runner output
```

关键在 `Executor` 那一侧。它发出去的不是某一个 worker 的调用，而是**同一条 RPC 广播给所有 worker**（`vllm/v1/executor/abstract.py` 的 `collective_rpc`，行号待核）：

```python
output = self.collective_rpc("execute_model", args=(scheduler_output,))
return output[0]
```

`collective_rpc` 返回一个列表，每个 worker 一个结果；`execute_model` 取 `output[0]`——也就是 driver（rank 0）那份。其他 worker 的结果被丢弃，它们本就只是同步算完、不返回数据。

这也解释了 `worker_base.py:100` 那句 `self.model_runner: nn.Module | None = None` 的含义：**模型 runner 不是 worker 的一部分，而是 worker 手里的工具**。worker 管生命周期和通信，runner 管真正的 kernel 调用。职责分离得很干净。

---

## 设计取舍

**为什么 worker 必须是独立进程，而不是线程？**

Python 有 GIL，但这不是核心理由——真正的原因是**故障隔离**和**显存隔离**。一个 worker 进程崩溃，不会把整个引擎带崩；`MultiprocExecutor` 会启动一个 worker 监控线程，配合每个 worker 的“死亡管道”检测异常，再通过 `register_failure_callback` 通知上层。如果换成线程，一处 CUDA illegal memory access 就能把整台服务带走。代价是：所有控制面消息都要跨进程序列化。所以 vLLM 明确建议 `collective_rpc` **只传控制消息**（方法名 + 小参数），数据面另外走共享内存队列（`rpc_broadcast_mq`）。这是典型的“控制面消息轻量传递、数据面高性能传输”的分工。

**为什么 `execute_model` 和 `sample_tokens` 拆成两段？**

因为结构化输出需要在“模型吐完 logits”和“采样出下一个 token”之间插入一步：用 grammar 算 bitmask。如果合成一个方法，就得把 grammar 逻辑塞进 worker 内部，worker 会和 `StructuredOutputManager` 耦合。拆开的代价是：**调用方必须记住“返回 None 就要补采样”**。这是个隐式契约，漏了就会拿到空结果——所以 docstring 里专门写了那句“Should be called immediately after”。

**为什么 `WorkerBase` 不是 `ABC`？**

`Executor` 和 `AttentionBackend` 都继承了 `ABC`，唯独 `WorkerBase` 没有。这不是疏忽。第一，`worker_extension_cls` 的动态继承需要能改 `__bases__`，`ABC` 的元类会带来额外摩擦；第二，测试和插件场景下希望能直接实例化一个“空壳”来探路。代价是：忘了实现某个方法不会在实例化时被拦下，只会在调用时抛 `NotImplementedError`——错误暴露得更晚，但报错信息更贴近现场。

**高负载下会怎样？**

Worker 是整个系统的**串行瓶颈**：一次调度步只能对应一次 `execute_model`。如果单卡的 batch 已经打满，再多的请求只能堆在 scheduler 的等待队列里（第 7 章会讲）。另外，`probe_forward`（`worker_base.py:159`）特意**返回错误而不是抛出异常**，因为执行器要读完每个 worker 的回复，否则 reply 队列会错位——这是 `collective_rpc` 这类广播 RPC 的经典坑。

---

## 面试视角

**Q1：`WorkerBase` 和 `Executor` 的职责边界在哪？**

`WorkerBase` 是**单设备**抽象，负责一张卡上的生命周期：初始化设备、加载权重、执行前向、采样。`Executor` 是**多设备编排**层，负责把同一个方法名广播给所有 worker，收集并聚合结果。判断标准很简单：代码里出现“这张卡”就是 worker 的事，出现“所有卡”就是 executor 的事。`Executor` 本身不持有模型，只持有 `WorkerBase` 的句柄列表。边界划在“设备内”和“设备间”之间。

**常见误区**：以为 `Executor` 会直接调 `model.forward()`。不会，它只会调 `collective_rpc("execute_model")`。

**Q2：为什么 worker 要用独立进程而不是线程？**

三个理由：故障隔离（一个 rank 的 CUDA 错误不会杀掉整个引擎）、显存隔离（每个进程独立管理自己的 allocator）、以及可以跨机器（Ray 后端下 worker 可以在别的节点上）。代价是所有调用都要序列化，所以 vLLM 把控制面和数据面拆开：RPC 只传方法和元数据，真正的 `SchedulerOutput` 走共享内存队列。这也解释了为什么 `collective_rpc` 的文档里明确写了“建议只传控制消息”。

**常见误区**：只答“GIL”。GIL 在纯 CUDA 计算场景下不是主要矛盾，故障隔离才是。

**Q3：`execute_model` 返回 `None` 是什么意思？**

不是失败，是“前向跑完了但还没采样”。这时调用方必须立刻调用 `sample_tokens`。这样设计是为了给结构化输出留出插入点：在 logits 和采样之间要先算出 grammar bitmask。代价是调用方多了一个隐式契约，漏掉就会拿到空输出。

**常见误区**：以为 `None` 表示 batch 为空或者 worker 出错。空 batch 会返回一个空 `ModelRunnerOutput`，而不是 `None`。

**Q4：`WorkerBase` 里全是 `NotImplementedError`，为什么不直接定义成 `ABC`？**

因为它需要支持运行时的多继承注入。`WorkerWrapperBase.init_worker` 会把 `worker_extension_cls` 动态拼到 `worker_class.__bases__` 上，`ABC` 的元类会给这种操作带来额外摩擦。另外测试时希望能直接实例化一个空壳来探路。代价是错误暴露得更晚——不是实例化时，而是调用时。

**常见误区**：以为这是设计遗漏。其实 `Executor` 和 `AttentionBackend` 都用了 `ABC`，唯独 `WorkerBase` 没有，说明这是有意为之。

**Q5：一个 worker 挂了会怎样？**

`MultiprocExecutor` 在启动时给每个 worker 建了一条“死亡管道”，并启动监控线程持续盯着。某个 worker 进程退出，监控线程会检测到，把 executor 置为 failed 状态，然后触发 `register_failure_callback` 注册的回调，上层据此把整个引擎标记为不健康。也就是说，**默认策略是“一损俱损”**，而不是让剩下的 rank 继续跑——因为 TP/PP 组里的任何一环缺失都会让集合通信直接挂死。

**常见误区**：以为 vLLM 能自动从单个 rank 故障中恢复。容错是独立的可选特性（`enable_fault_tolerance`），不在默认路径上。

---

## 下一章

现在你知道每张卡上蹲着一位厨师，知道他的值班表、他的工牌、以及他手里那口叫 `model_runner` 的锅。

但你还没看到**大堂经理**。是谁在启动时挨个把厨师招进来、分配灶台号、把同一句“开炒”同时喊给八个人听？是谁在某个厨师倒下时第一个发现？

下一章 [Executor](05_executor.md)，我们走上大堂。