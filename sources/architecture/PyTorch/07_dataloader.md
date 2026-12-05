# Chapter 7: DataLoader

你已经写好了 [Dataset](06_dataset.md)：给它一个下标，它返回一张图片和一个标签。但训练循环里写的是另一件事：

```python
for x, y in loader:
    pred = model(x)
    loss = criterion(pred, y)
```

这里的 `x` 带着 batch 维度，`y` 是一整批标签；每一轮顺序还不一样，最好后台还有几个人同时备菜。Dataset 只回答“第 17 页是什么”，不回答“怎么把 64 页装订成一本、每轮换一种装订顺序、还要几双手同时装”。

这中间的缺口，就是 `DataLoader`。它像餐厅里的传菜员：后厨（Dataset）只做单份菜，传菜员按订单把菜分批装盘，按桌号换顺序，还能叫多个跑堂同时端菜。

## 三个缺口，一个传菜员

先看手动补上这三个缺口会是什么样：

```python
indices = torch.randperm(len(dataset)).tolist()
batch = [dataset[i] for i in indices[:64]]
xs = torch.stack([x for x, _ in batch])
ys = torch.tensor([y for _, y in batch])
```

这段代码做了三件事，正好对应 DataLoader 的三个职责：

1. **组批**：把 64 个单样本叠成一个 `[64, ...]` 的 [Tensor](01_tensor.md)。模型里的 `nn.Linear` 要的是二维输入，不是一条一维向量。
2. **打乱**：每个 epoch 重新抽一个下标排列。固定顺序会让梯度带上周期性偏差，SGD 的噪声反而被削弱。
3. **并行**：GPU 算一个 batch 可能只要 20ms，从磁盘读 64 张图、解码、做增广却可能要 200ms。没有人并行备菜，GPU 就只能等。

DataLoader 把这三件事收成一行构造：

```python
loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,
    num_workers=4,
    collate_fn=pad_collate,
    pin_memory=True,
)
```

`DataLoader` 从 `torch/utils/data/__init__.py:3` 导出；`default_collate` 在 `torch/utils/data/__init__.py:4`；`get_worker_info` 在 `torch/utils/data/__init__.py:6`。这些名字你在文档里都见过，接下来我们把它们放回一条时间线上。

## 参数地图：谁负责哪一段

先别急着看源码，先把构造参数按“传菜员的工作环节”分堆：

- `dataset`：相册本身。它只保证 `dataset[i]` 返回一个样本，`len(dataset)` 返回页数；细节在 [Dataset](06_dataset.md)。
- `batch_size=64`：每盘装多少份。
- `shuffle=True`：每轮重新抽签。它和 `sampler` 互斥；你给了 `sampler`，就不能再写 `shuffle=True`。
- `num_workers=4`：叫几个跑堂。`0` 表示主进程自己端菜。
- `collate_fn=pad_collate`：装盘规则。默认是 `default_collate`，遇到变长序列要自己写。
- `pin_memory=True`：把装好的盘先放到传送带旁边的固定托盘，方便直接推上 GPU。
- `drop_last=True`：最后一批不足 64 份时丢掉。训练时如果模型里有 BatchNorm，最后一个小 batch 会让统计量抖动，很多人会开它。
- `batch_sampler`：直接提供“每一批用哪些下标”。它一旦出现，`batch_size`、`shuffle`、`drop_last` 都必须让位。

这些约束不是装饰。`shuffle`、`sampler`、`batch_sampler` 三者只能选一个组合；具体检查在 `torch/utils/data/dataloader.py`（行号待核）的构造逻辑里。

## 一次 `next(loader)` 的旅程

DataLoader 自己不是迭代器，它是可迭代对象。每次 `for ... in loader` 开始一个新 epoch，它会新建一个 iterator；这也是每轮能重新 shuffle 的原因。下面这张图把一次取 batch 拆成五段：

```mermaid
sequenceDiagram
    participant L as Loop
    participant D as Loader
    participant S as Sampler
    participant W as Worker
    participant C as Collate

    L->>D: Request next batch
    D->>S: Draw sample indices
    S-->>D: Return index list
    D->>W: Fetch samples by index
    W->>W: Load one sample per index
    W-->>D: Return sample list
    D->>C: Stack samples into tensors
    C-->>D: Return batch tensors
    D-->>L: Deliver batch
```

读成一句话：**Sampler 只出下标，Worker 只按下标取单样本，Collate 只负责把单样本叠成 batch。** 三者各管一段，谁也不越界。

- Sampler 在 `torch/utils/data/__init__.py:36` 导出。`RandomSampler` 在 `:35`，`BatchSampler` 在 `:34`，`DistributedSampler` 在 `:32`。
- 单进程时，取样本和 collate 都在主进程完成；多进程时，worker 负责取样本，collate 也在 worker 里做，主进程只收成品。
- `DataLoader` 的迭代器实现分单进程和多进程两套，在 `torch/utils/data/dataloader.py`（行号待核）里。你不需要记住类名，只需要记住“下标 → 单样本 → batch”这条流水线。

## 多进程：为什么需要 worker，以及 worker 里发生了什么

`num_workers=0` 时，所有事都在主进程做。好处是调试简单：你在 `dataset.__getitem__` 里打断点，调试器会正常停下。坏处是取数据时 GPU 只能干等。

`num_workers>0` 时，DataLoader 会启动 worker 进程。主进程把下标放进队列，worker 从队列取下标、调用 `dataset[i]`、把样本放进数据队列，主进程再从数据队列收 batch。每个 worker 有自己的 Python 解释器，所以 Python 层面的解码、增广可以真正并行——这绕开了 GIL。

代价是：worker 里的 dataset 是另一份拷贝（spawn 模式下要 pickle）。你在主进程里改 `dataset` 的字段，worker 不一定看得到。这也是 `worker_init_fn` 存在的原因：每个 worker 启动时，你可以在里面给随机数种子、给文件句柄、给每个 worker 分片。

```python
def worker_init_fn(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
```

`torch.initial_seed()` 在 worker 里已经包含 worker id 的偏移，所以每个 worker 的种子不同。`get_worker_info()` 还会返回 `id`、`num_workers`、`seed`、`dataset`，你可以用它做更细的分片。

如果你用的是 `IterableDataset`（在 `torch/utils/data/__init__.py:26` 导出），每个 worker 会拿到一份 dataset 副本；不自己按 `worker_id` 分片，四个 worker 会把同一份数据各读一遍。Map-style Dataset 不需要这一步，因为 Sampler 已经把下标分好了。

`prefetch_factor` 默认是 2，且只在 `num_workers>0` 时生效：每个 worker 提前准备 2 个 batch。4 个 worker 就是最多 8 个 batch 在排队。它把“取数据”的延迟藏到“算上一个 batch”的背后。代价是内存：一个 batch 若占 200MB，8 个就是 1.6GB。

`persistent_workers=True` 让 worker 跨 epoch 存活，省掉每个 epoch 重新 spawn 的几百毫秒；但 worker 里的 dataset 状态也会跨 epoch 保留，写代码时要小心。

## `collate_fn`：把“一个样本”变成“一个 batch”

默认的 `default_collate` 像一只很守规矩的装箱员：

- 看到 tensor，就沿新维度 `torch.stack`；
- 看到 int/float，就转成 tensor；
- 看到 str，就原样放进 list；
- 看到 dict，就递归地对每个 value 做同样的事。

它不会自动 pad 变长序列。遇到长度不一的 tensor，`torch.stack` 会直接报错，因为形状对不上。这时你要自己写：

```python
def pad_collate(batch):
    xs, ys = zip(*batch)
    xs = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True)
    return xs, torch.stack(ys)
```

`pad_sequence` 会在短序列后面补零，`batch_first=True` 把 batch 维放回第 0 维。`collate_fn` 在 worker 里执行，所以你的 pad 逻辑也是并行跑的；但不要在 collate 里做 GPU 操作，worker 通常不碰 GPU。

## `shuffle`、Sampler 与 epoch

`shuffle=True` 不是 DataLoader 自己洗牌，它只是帮你构造一个 `RandomSampler`。每次 `for ... in loader` 开始一个新 epoch，`RandomSampler.__iter__` 会重新抽一个排列。

`DistributedSampler` 按 rank 切分下标；每个 epoch 必须调用 `sampler.set_epoch(epoch)`，否则所有 epoch 的顺序一样，shuffle 就白做了。

`BatchSampler` 包在 Sampler 外面，把一个个下标攒成 list。`batch_size`、`shuffle`、`drop_last` 最终都作用在它身上。你直接给 `batch_sampler` 时，DataLoader 就不再自己拼 batch，这也意味着你要自己处理最后一批不足的情况。

`len(loader)` 的算法也跟着这些参数走：不丢最后一批时是向上取整，`drop_last=True` 时是向下取整。

## `pin_memory`：数据到 GPU 的最后一公里

`pin_memory=True` 把 batch 放进页锁定内存。这块内存不会被操作系统换出，CUDA 可以用 DMA 直接把它拷到 GPU，而不必先经过一个临时缓冲区。配合 `non_blocking=True`，H2D 拷贝可以和当前 batch 的计算重叠：

```python
for x, y in loader:
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)
```

代价是：页锁定内存是有限资源，pin 太多会拖慢系统，甚至触发 OOM。只在确定要走 CUDA 时开；CPU 训练或数据已经在 GPU 上时，它没有收益。

## 设计取舍

### 为什么多进程而不是多线程

PyTorch 选进程，不选线程，核心原因是 GIL。数据加载里大量时间花在 Python 的 `__getitem__`、PIL 解码、numpy 增广上；这些代码即使释放一部分 GIL，Python 字节码本身仍然串行。进程各有解释器，能真正并行。

代价是 dataset 要 pickle、tensor 要经过 IPC、worker 启动有延迟。替代方案是线程池，或者把增广写成 C++/CUDA 扩展；前者受 GIL 限制，后者要求用户写扩展。边界是：如果 dataset 很小、模型很重，`num_workers=0` 反而更快；如果增广是纯 CUDA，多进程也没意义。

### 为什么 collate 是函数，而不是 Dataset 的方法

把“怎么拼 batch”从 Dataset 里拿出来，是为了让 Dataset 只关心单样本。Dataset 可以复用于不同 batch 策略；collate 可以在 worker 里并行；分布式切分也在样本级，不在 batch 级。

替代方案是 Dataset 直接返回 batch，但那样 Sampler 就失去意义，shuffle 和 sharding 都要在 Dataset 里重写。代价是默认 collate 必须靠类型猜测，遇到 ragged 数据要用户自己写。

### 为什么 Sampler 独立于 Dataset

shuffle 是每轮训练的策略，不是数据的属性。把 Sampler 独立出来，`RandomSampler`、`SequentialSampler`、`WeightedSampler`、`DistributedSampler` 可以自由组合。

代价是 Sampler 和 Dataset 必须共享同一个下标空间；`IterableDataset` 没有下标，所以它不能用 Sampler，只能靠 `get_worker_info()` 自己分片。

### 预取与内存的权衡

`prefetch_factor` 是拿内存换 GPU 利用率。太小，worker 供不上，GPU 空转；太大，队列里的 batch 占满主机内存，特别是图像/视频任务。负载高时，worker 数量超过 CPU 核数会导致上下文切换和缓存抖动，反而更慢。经验值是每块 GPU 4 个 worker，但从 GPU 利用率和 CPU 利用率两个数字反推，比背口诀可靠。

## 面试视角

**Q1：`num_workers` 应该设多大？**

机制：每个 worker 是一个进程，独立跑 `dataset[i]` 和 collate；`prefetch_factor` 让每个 worker 提前准备 batch。数字：常见起点是每块 GPU 4 个 worker，然后看 `nvidia-smi` 的 GPU 利用率和 `top` 的 CPU 利用率；GPU 利用率低而 CPU 没满，可以加；CPU 满了但 GPU 还饿，说明瓶颈在 Python 增广，应该优化代码而不是加 worker。边界：worker 会复制 dataset、占用内存、增加 IPC；数据小或模型重时 0 到 2 个就够。常见错误是“越多越好”，结果 CPU 过度订阅，吞吐反而下降。

**Q2：为什么 DataLoader 用多进程而不是多线程？**

机制：CPython 的 GIL 让同一进程里的 Python 字节码一次只能一个线程执行；数据加载的 `__getitem__`、PIL 解码、numpy 增广很多是 Python 层或会反复拿 GIL 的代码。多进程各有解释器，能真正并行。代价：dataset 要 pickle 到 worker，tensor 要经过 IPC，worker 启动要时间。边界：如果增广全是释放 GIL 的 C 扩展或 GPU 算子，线程也能并行，但 PyTorch 选择了统一的进程模型。常见错误是“多线程也能并行 IO，所以没区别”，忽略了 CPU 增广仍然串行。

**Q3：`pin_memory` 到底做了什么？**

机制：它把 batch 放进页锁定内存，CUDA 的 DMA 可以直接从这块内存读数据到显存；配合 `non_blocking=True`，拷贝能和计算重叠。没有 pin 时，PyTorch 往往要先拷到一个临时的 pinned 缓冲区，再拷到 GPU，多一次拷贝和同步。代价：pinned 内存是稀缺资源，pin 太多会拖慢系统。边界：只在 CUDA 的 H2D 路径上有收益；CPU 训练、数据已经在 GPU 上、或没有 `non_blocking` 时收益很小。常见错误是“开了 pin_memory 就一定更快”，小 batch 或同步拷贝下可能没区别。

**Q4：`shuffle=True` 在每个 epoch 是怎么生效的？**

机制：DataLoader 构造 `RandomSampler`；每次 `__iter__` 时，Sampler 用 generator 抽一个新的下标排列。`DistributedSampler` 还要每个 epoch 调 `set_epoch(epoch)`，否则各 rank 的排列不变。边界：`shuffle` 和 `sampler` 互斥；`IterableDataset` 没有下标，不能用 `shuffle`。常见错误是“shuffle 只在第一次打乱”，或者用 DistributedSampler 忘了 `set_epoch`，导致每个 epoch 顺序一样。

**Q5：`collate_fn` 默认怎么处理 dict 和变长序列？**

机制：`default_collate` 递归处理容器：dict 对每个 value 递归 collate，list/tuple 按位置递归，tensor 用 `torch.stack` 沿新维度叠，数字转 tensor，字符串保留为 list。变长 tensor 会让 `torch.stack` 报错，因为它要求形状一致。边界：collate 在 worker 里跑，所以自定义 collate 也是并行的；不要在 collate 里做 GPU 操作。常见错误是“default_collate 会自动 pad”，它不会，变长序列必须自己写 collate。

## 下一章

现在 `x, y` 已经整齐地躺在 GPU 上了。下一章，`loss.backward()` 会从标量 loss 出发，沿着计算图反向走，决定每个算子先算还是后算、在哪个设备上算、什么时候并行。数据传送带把菜送到了后厨，接下来要看的是后厨的调度系统：[Engine](08_engine.md)。