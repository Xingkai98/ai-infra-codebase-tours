# 第 6 章：Dataset

## 一个让你主动停下来的问题

你已经看过很多次这个训练循环：

```python
for x, y in loader:
    pred = model(x)
    loss = criterion(pred, y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

前几章里，我们把 `model` 拆成了 [Module](05_module.md) 的 `__call__`，把 [Tensor](01_tensor.md) 拆成能参与运算的电子表格，把 kernel 分发拆成了 [DispatchKeySet](02_dispatchkeyset.md) 和 [Dispatcher](03_dispatcher.md)。现在，请把目光移到循环的第一行：

```python
for x, y in loader:
```

有没有想过一个很具体的问题：**当 `loader` 把第 17 个 `(x, y)` 递到你手上时，它怎么知道第 17 张图片在磁盘的哪个路径、对应的标签是猫还是狗？**

`loader` 并不知道。它只负责顺序、批大小、并行和组装。真正知道“第 17 个样本长什么样”的，是这一章的主角：`Dataset`。

先垫一句：**`Dataset` 像一本数据相册。它只回答两个问题：“相册有多少页？”和“第 i 页是什么？”。**

## 相册的本职工作：让索引变成样本

打开 `torch/utils/data/__init__.py`，你会看到它把一组名字从 `torch.utils.data.dataset` 里导出：

```python
# torch/utils/data/__init__.py:22-31
from torch.utils.data.dataset import (
    ChainDataset, ConcatDataset, Dataset, IterableDataset,
    random_split, StackDataset, Subset, TensorDataset,
)
```

其中 `Dataset` 和 `IterableDataset` 是两个最核心的抽象 `torch/utils/data/__init__.py:25-26`。它们不是“大而全的框架”，而是两个很小的接口约定。

Map-style 的 `Dataset` 约定只有两个方法：

```python
class Dataset:
    def __getitem__(self, index):
        ...
    def __len__(self):
        ...
```

`__len__` 告诉调用方“这本相册有多少页”，`__getitem__` 回答“第 `index` 页是什么”。返回类型没有硬性规定：一个 Tensor、一个 `(Tensor, label)` 元组、一个字典，甚至嵌套结构都行。关键在于：它把索引和样本之间的对应关系封装起来，调用方不用关心背后是图片、CSV、音频还是数据库游标。

Iterable-style 的 `IterableDataset` 约定更简单：

```python
class IterableDataset:
    def __iter__(self):
        ...
```

它不保证第 `i` 个样本能被随机访问，只保证从头到尾能把样本吐一遍。流式日志、网络爬取的数据、数据库游标，都属于这种。

## 为什么需要这一层抽象

你可能会想：不就是一个索引到数据的映射吗？直接在训练循环里写 `for path in files:`，然后 `PIL.Image.open(path)` 不就好了？

因为一旦要让数据加载**并行**、**打乱**、**按批次聚合**，问题立刻变得不平凡：

- 如何把随机索引分配给多个 worker，而不是每个 worker 都从零开始扫一遍？
- 如何让 `shuffle=True` 时每个 epoch 顺序不同，但同一 epoch 内又可复现？
- 如何让一个 batch 里的样本自动合并成一个高维 Tensor？

这些问题属于“取数策略”，不属于“样本本身”。`Dataset` 把“样本是什么”从“怎么取、怎么拼、怎么并行”里拆了出来。后续 [DataLoader](07_dataloader.md) 只依赖 `Dataset` 的两个方法，就能搭配各种 Sampler、BatchSampler、worker 策略。这是第 7 章的内容，本章只需记住接口的分界线。

## DataLoader 怎么知道该走哪条路

PyTorch 在 `torch/utils/data/dataloader.py` 里定义了一个内部枚举 `_DatasetKind`，把 Dataset 分成两类：

```python
class _DatasetKind:
    Map = ...
    Iterable = ...
```

`torch/utils/data/__init__.py:2` 把 `_DatasetKind` 和 `DataLoader` 一起导出。`DataLoader` 的构造函数会判断传入对象是 `IterableDataset` 的实例，还是走 Map-style 路径，并把结果记录在 `self._dataset_kind` 里。所以 `Dataset` 在 PyTorch 里更像一个**协议**：你不必继承某个基类，只要实现 `__getitem__` 和 `__len__`，就能被 `DataLoader` 接受。

这也解释了为什么 `TensorDataset` 只花了几行代码：它把若干个 Tensor 沿第 0 维打包，`__len__` 返回样本数，`__getitem__` 返回每个 Tensor 的第 `i` 行。`torch/utils/data/__init__.py:30` 导入了它，说明这是日常使用频率最高的 Dataset 实现之一。

## 一次取样的流水线

把视角拉近：`DataLoader` 迭代到一个索引，并调用 `Dataset.__getitem__` 时，中间会发生什么？

```mermaid
sequenceDiagram
    participant U as User
    participant DL as DataLoader
    participant D as Dataset
    participant F as Disk

    U->>DL: 开始一个 epoch
    DL->>D: 按索引取样本
    D->>F: 打开对应文件
    F-->>D: 返回原始字节
    D->>D: 解码并做变换
    D-->>DL: 返回单个样本
    DL->>DL: 堆叠成批次
    DL-->>U: 返回批量数据
```

这张图的重点是：**`Dataset` 只负责“取一个样本”这一格**。它不决定取多少个、按什么顺序取、要不要并行取。那些是 `DataLoader` 和 Sampler 的职责。

## 组合：相册也可以套相册

`torch/utils/data/__init__.py` 里还导出了一组组合器，`torch/utils/data/__init__.py:29-31`：

- `TensorDataset`：把多个 Tensor 对齐成样本集合；
- `Subset`：从已有 Dataset 里切出一个索引子集；
- `ConcatDataset`：把多个 Dataset 首尾相接；
- `ChainDataset`：为 `IterableDataset` 做类似的事；
- `StackDataset`：把多个 Dataset 的第 `i` 个样本叠起来，而不是首尾相接。

这些类都遵循同一个协议，所以可以自由嵌套。你可以把 `Subset` 套在 `ConcatDataset` 上，再套一层 `StackDataset`。这很像 UNIX 管道：每个工具只做一件小事，但拼起来能解决复杂问题。

## 设计取舍

`Dataset` 的设计走了“协议 + 组合”而不是“单一基类 + 继承”。这个选择有几个具体含义：

**优点：协议非常小。** 只有 `__getitem__` 和 `__len__` 两个方法。用户不需要 `import` 任何基类就能接入。第三方库（HuggingFace `datasets`、TorchVision、WebDataset）都按这个协议实现，所以它们和 `DataLoader` 可以无缝混用。

**代价一：错误延迟到运行时才暴露。** 如果你写了一个 `__getitem__` 返回 `None` 的 Dataset，`DataLoader` 在构造时不会报错，直到迭代到第一个 batch 才可能在 `collate_fn` 里崩掉。协议越薄，静态检查越难。

**代价二：Map-style 的随机访问假设未必成立。** 对磁盘上的文件夹，`len` 和“第 i 页”都很自然。对数据库或流式数据，随机访问代价很高。`IterableDataset` 支持这种情况，但它在多 worker 下会有语义问题：默认每个 worker 拿到的是迭代器的独立拷贝，不自己做分片就会产生重复样本。

**边界**：`Dataset` 不负责“怎么取”（Sampler、BatchSampler）、“取几个”（batch size）、“要不要多线程”（`num_workers`）。这些问题一旦混进 Dataset，复现性和性能调优都会变难。所以它的职责被刻意压到最小。

## 面试视角

**Q：Map-style Dataset 和 IterableDataset 的关键区别是什么？**

A：Map-style 用 `__len__` + `__getitem__` 描述“有多少样本、第 i 个是什么”，天然支持随机访问，适合 Sampler 做 shuffle 和切片。IterableDataset 只用 `__iter__` 描述“从头到尾能吐出什么”，适合流式数据。机制上，`DataLoader` 在 `torch/utils/data/__init__.py:2` 引用的 `_DatasetKind` 区分两条路径；代价是前者假设随机访问廉价，后者在多 worker 下必须自己处理分片。边界是：能用 Map-style 就优先用它。

> 常见误区：把 IterableDataset 理解成“不能打乱的 Dataset”。它确实通常不打乱，但也可以做缓冲池 shuffle；关键差异是“能不能用索引定位”。

**Q：`__getitem__` 返回字典、元组还是 Tensor 更好？**

A：协议不规定返回类型，只规定返回“一个样本”。元组最省事，配合默认 `collate_fn` 可以直接堆成 batch；字典更可读，但要求所有样本的键一致；Tensor 只适合单模态。机制上，`collate_fn` 会沿返回结构的第 0 维做堆叠。代价是字典的键必须一致，且嵌套过深会增加 collate 的复杂度。边界是：返回结构只承载“这个样本需要的信息”，不要把整条数据流水线的中间产物都塞进去。

> 常见误区：以为 Dataset 必须返回 Tensor。返回 PIL Image、numpy array、甚至字符串都可以，协处理逻辑应该在 `collate_fn` 或 transform 里。

**Q：为什么 Dataset 不负责打乱和分批？**

A：因为打乱和分批是策略，不是数据。PyTorch 把它们拆给了 Sampler（决定顺序）和 BatchSampler（决定怎么切），`DataLoader` 负责编排。机制上，Dataset 只回答“第 i 个是什么”，Sampler 回答“这一轮按什么顺序取”。代价是用户需要理解三个概念，但换来的是 shuffle、分布式采样、加权采样都能独立组合。边界是：把打乱写进 `__getitem__` 里，随机种子、worker 隔离、可复现性都会变得很难管理。

> 常见误区：在 Dataset 的 `__init__` 里做 `random.shuffle`。多 worker 模式下，每个 worker 会独立执行 `__init__`，导致不同 worker 看到的顺序不一致。

**Q：`Subset` 和 `ConcatDataset` 不会复制数据，这是怎么做到的？**

A：它们保存的是底层 Dataset 的引用，外加一点索引逻辑。`Subset` 只记录索引列表和底层 Dataset，`__getitem__(i)` 实际调用底层对应索引；`ConcatDataset` 记录每个子 Dataset 的长度，通过边界判断索引落在哪个子集。机制上这是组合模式：外层负责路由，内层负责真正取数。代价是索引访问多一层间接跳转，对性能几乎没影响，但嵌套太深会让调试栈变长。边界是：这些类假定底层 Dataset 本身可索引。

> 常见误区：以为 `Subset` 会复制一份数据。它不会，改底层 Dataset 会反映到 `Subset` 上。

**Q：多 worker 下 IterableDataset 为什么会重复数据？**

A：因为 `DataLoader` 为每个 worker 创建独立进程，每个进程都会调用 `iter(dataset)`。如果 Dataset 的 `__iter__` 从头开始读文件，每个 worker 就读到完整数据。解决办法是让 `__iter__` 根据 `get_worker_info()` 里的 `worker_id` 和 `num_workers` 做分片。机制上，worker 之间不共享迭代器状态。代价是分片逻辑必须由用户自己写，而且不同 worker 的读取速度可能不均。边界是：如果数据源本身不支持分片，就只能单 worker 或先做离线切分。

> 常见误区：以为 `DataLoader` 会自动给 IterableDataset 分片。它不会，`DataLoader` 只负责启动 worker 和收结果。

## 过渡到下一章

到这里，你已经知道 `Dataset` 只做两件事：报告“有多少样本”，以及回答“第 `i` 个样本是什么”。但光有相册还不够——还得有人决定**按什么顺序翻页**、**一次翻几页**、**叫几个人一起翻**。这些正是 [DataLoader](07_dataloader.md) 的工作。下一章我们会看到，它如何在 `Dataset` 之上叠加 Sampler、BatchSampler 和 worker 进程，把“单页读取”变成“批量流水线”；再往后，[Engine](08_engine.md) 和 [Optimizer](09_optimizer.md) 分别接管梯度计算和参数更新，整个训练循环的每一块才全部落位。