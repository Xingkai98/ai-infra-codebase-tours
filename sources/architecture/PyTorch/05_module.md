# Chapter 5: Module

## 从一句 `model(batch)` 说起

假设你已经把前四章拆完：知道 [Tensor](01_tensor.md) 是能参与运算的电子表格，知道 [DispatchKeySet](02_dispatchkeyset.md) 是贴在那张表格上的快递面单，知道 [Dispatcher](03_dispatcher.md) 是电话总机，知道 [DispatchStub](04_dispatchstub.md) 是后厨领班。现在你写好了一个三层小网络：

```python
model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
)
out = model(batch)
```

两个让人抓耳的问题冒出来：

1. `model(batch)` 为什么不是 `model.forward(batch)`？多套这一层括号是干嘛的？
2. 训练时 `optimizer.step()` 怎么找到三层里所有可学习权重，包括 `Linear` 内部那两个没人显式交代过的 `weight` 和 `bias`？

前四章我们一路往下走，从 Tensor 走到 kernel。这一章掉头往上，看 `nn.Module` 如何用一张极简的接口，把「一堆 [Tensor](01_tensor.md)」和「一堆算子调用」组织成一个能端到端训练的整体。

先垫一句：**`Module` 像一块带插槽的乐高积木——背面写着「我的参数在这」，侧面写着「往这里插我」。你只要拼，框架负责遍历整棵树。**

## 三个账本：`_parameters`、`_buffers`、`_modules`

任何一个 `Module` 实例，被创建之后最核心的状态就是三个字典：

```python
self._parameters  # 需要梯度的 Tensor
self._buffers     # 不需要梯度但需要保存/搬运的 Tensor
self._modules     # 子 Module，递归下去
```

（具体代码在 `torch/nn/modules/module.py`，本仓库快照未收录该文件，本章以 `torch/nn/modules/conv.py` 和 `torch/nn/modules/__init__.py` 的实际用法为准。行号部分标注待核，逻辑是确定的。）

为什么不合成一个字典？因为三个账本的**下游消费者完全不同**：

- `_parameters`：optimizer 要更新，autograd 要建图。只有这里的 Tensor 参与训练。
- `_buffers`：BatchNorm 的 `running_mean`、`running_var`，模型的注册常量。它们会被 `state_dict()` 保存、被 `.to(device)` 搬运，但**绝不能被 optimizer 更新**。
- `_modules`：容器，本身不是参数，但 `named_parameters()` 要递归走进去。

如果合成一个字典，optimizer 每次 step 都得多问一句「这个 Tensor 到底要不要更新」。合在一起省了点内存，但会让每条下游路径都变慢、且极易出错。

看一下 `torch/nn/modules/__init__.py:1`：

```python
from .module import Module  # usort: skip
```

这一行把 `Module` 直接放在 `torch.nn` 门面最前面。其他所有层——`Linear`、`Conv2d`、`BatchNorm2d`、`Transformer`——都继承它。

## `self.weight = Parameter(...)` 背后的暗号

`torch/nn/modules/conv.py:14` 有：

```python
from .module import Module
```

接着在 `torch/nn/modules/conv.py:42` 附近（行号待核，`_ConvNd` 类定义位置），你会看到卷积层的 `__init__` 里两行并列的写法：

```python
self.weight = Parameter(torch.empty((...), **factory_kwargs))
# ...
self.register_parameter("bias", None)   # 当 bias=False 时
```

（`torch/nn/modules/conv.py:120-136` 附近，行号待核。）

两行表面差不多，实际做的事完全不同：

- `self.weight = Parameter(...)` 走 Python 的 `__setattr__`，被 `Module.__setattr__` **拦截**，识别到值是 `Parameter` 类型，自动写进 `_parameters["weight"]`。
- `self.register_parameter("bias", None)` 是**显式声明**：「我有一个叫 bias 的槽，现在是空的」。`None` 也要占位，否则 `load_state_dict` 加载一个带 bias 的 checkpoint 会因为找不到名字而报错。

这就是为什么你可以自然地写：

```python
self.fc1 = nn.Linear(784, 128)
self.fc2 = nn.Linear(128, 10)
self.bn  = nn.BatchNorm1d(128)
```

而不用手动 `add_module(...)`。`__setattr__` 检查 `value` 的类型，然后决定把值塞进哪个账本。伪代码：

```python
value = Parameter(...)        -> _parameters
value = Module(...)           -> _modules
value = Tensor(...)           -> 普通属性，不注册
value = list of Modules       -> 不注册！必须用 ModuleList
```

最后一行是最常见的坑。很多人写过：

```python
self.layers = [nn.Linear(10, 10) for _ in range(5)]
```

训练的时候发现 `model.parameters()` 空空如也，梯度永远是 None。因为 Python `list` 不在 `Module` 的识别范围内，里头的 `Linear` 从未被注册。

修法很简单：

- `self.layers = nn.ModuleList([...])`
- `self.layers = nn.Sequential(*[...])`

两个都是 `Module` 子类，是「值得被注册的东西」。

## `__call__` 和 `forward`：为什么要多套那一层

回到开头第一个问题：

```python
out = model(batch)         # 好
out = model.forward(batch) # 能跑，但通常不是你想要
```

`Module.__call__` 里做几件事：

1. 调用 `_call_impl`；
2. 触发所有 `forward_pre_hook`（可以改输入、做统计）；
3. 调用 `forward()`——你自己写的那个；
4. 触发所有 `forward_hook`（可以拿输入输出做特征提取、可视化、梯度裁剪）；
5. 触发全局的 `full_backward_hook`（如果有注册）并返回结果。

hooks 是 `Module` 一个被严重低估的价值：不改一行模型代码，就能在第 N 层挂一个探针。`torch.fx`、特征提取、量化观察、昇腾/GPU 性能剖析，全都靠这套钩子。直接调 `forward` 会跳过所有 hooks，也就跳过了几乎所有推理调试的可能性。

代价？每次多一层 Python 函数栈。在普通训练里可忽略；但在超大模型（上万 Module 实例）里会累积成可观测的开销，这也是为什么 `torch.compile` 的 FX 追踪会把这层 `__call__` 逻辑直接折叠进图里。

## 递归：`named_parameters()` 和 `train()` 如何穿透整棵树

```python
for p in model.parameters():
    optimizer_ = torch.optim.SGD(model.parameters(), lr=0.1)
```

`parameters()` 会把整棵嵌套的 Module 树跑一遍。思路：

```python
def named_parameters(self, prefix="", recurse=True):
    for name, param in self._parameters.items():
        yield prefix + name, param
    for name, mod in self._modules.items():
        yield from mod.named_parameters(prefix + name + ".", recurse)
```

注意两个细节：

**细节一：去重**。如果两个 `Linear` 共享同一个 `Parameter`（比如语言模型里的 weight tying，`self.head.weight = self.embed.weight`），`named_parameters` 内部用一个 `memo` 集合记录已经产出的 Tensor 身份，第二次见到就跳过。否则 `optimizer.step()` 会对同一块 Tensor 做两次更新，等效学习率翻倍——这个 bug 在没有 loss 异常时会静默存在很久。

**细节二：`train()` / `eval()` 也走同一棵树**。

```python
for mod in self._modules.values():
    mod.train(mode)
```

所以 BatchNorm 和 Dropout 切换行为的机制，根本不是框架魔法：`Module.train()` 递归把自己和所有子模块的 `self.training` 设为一个布尔值，然后各层在自己的 `forward` 里读它。

## 一张时序图：`model(batch)` 的微观路径

```mermaid
sequenceDiagram
    participant U as User
    participant M as Outer Model
    participant H as Hook Manager
    participant L as Child Layer
    participant P as Parameter

    U->>M: Call with input tensor
    M->>H: Run forward pre hooks
    M->>L: Enter child forward
    L->>P: Read weight tensor
    L->>L: Compute linear output
    L-->>M: Return output
    M->>H: Run forward hooks
    M-->>U: Return output tensor
```

这张图里没有出现的、但一直在后台做工的是 [Dispatcher](03_dispatcher.md) 和 [DispatchStub](04_dispatchstub.md)：`L.compute` 那一步最终会落到 `F.linear(...)`，再被派发到 CPU AVX 或 CUDA kernel。前几章讲过的东西，这里不重复。

## 和 Optimizer、Engine、DataLoader 的连接

这一章是承上启下的一章，得说明它跟后面几章怎么接：

- **跟 [Optimizer](09_optimizer.md) 的连接**：`Optimizer.__init__` 拿到 `params` 后，会把它存成 `param_groups`（`torch/optim/optimizer.py` 的 `Optimizer` 类，行号待核）。optimizer 完全不知道 Module 结构——它眼里只是一个扁平的 Tensor 列表。所以 **Module 漏注册一层，optimizer 就永远碰不到那层**。
- **跟 [Engine](08_engine.md) 的连接**：`loss.backward()` 走的是 autograd engine 的反向图，跟 Module 边界无关。autograd 只认 Tensor 和它的 `grad_fn`，不认 Module。
- **跟 [DataLoader](07_dataloader.md) 的连接**：`model(batch)` 里的 `batch` 来自 DataLoader，Module 接口只要求 `forward` 的入参能被它拆出来即可。
- **跟 [Tensor](01_tensor.md) 的连接**：Module 里的 `Parameter` 就是 `Tensor` 的子类，梯度、`.data`、`requires_grad` 全继承自 Tensor。

## 设计取舍

**取舍一：用 Python 的 `__setattr__` 魔法自动注册，还是显式 `add_module` / `register_parameter`？**

PyTorch 选了魔法。代价是：`self.layers = [Linear(), ...]` 会静默失败，且排查成本高——它不报错，只在训练没进展时让你挠头。收益是：写模型时非常自然。对比 Keras 强制 `add`、Flax 有些实现要求纯函数式声明，PyTorch 的选择最「Pythonic」，但也最容易在这个点让人栽跟头。整个生态的补偿方式是：`nn.ModuleList` / `nn.ModuleDict` / `nn.ParameterList` 全是官方容器，把「魔法识别不了」变成「改用容器」。

**取舍二：三个账本分开，还是一个字典？**

分开的成本是每条管理逻辑（`state_dict`、`.to()`、`.cuda()`、`train()`）都要同时考虑三个容器，代码膨胀。好处是语义边界绝对清晰——optimizer 只需遍历 `_parameters`，不用操心 BatchNorm 的统计量。若合成一个字典，optimizer 必须显式判断「这个 Tensor 要不要梯度」来决定是否更新，那就慢了、也容易错。

**取舍三：`__call__` 里加 hooks 这一层。**

成本：每次前向多一层函数调用 + 迭代两个（通常为空的）hook list。收益：无需改模型代码就能插桩。在普通训练里这个开销可忽略；在 100k 量级 Module 的超大图模型里，这一层会变成热路径，这也是为什么 `torch.compile` 和 FX 追踪会在捕获期直接绕过 `__call__` 逻辑。

**取舍四：`Parameter` 作为独立类型 vs 直接用 `Tensor` 当参数。**

PyTorch 选了独立类型。`Parameter` 是 `Tensor` 子类，但 `isinstance(p, Parameter)` 是**判定「这是否可学习权重」的唯一官方方法**。如果全靠「属性名不在 `_buffers` 里」来区分，那么 BatchNorm 的统计量就会被误认为可更新权重，一步 step 就把模型跑坏。

**取舍五：递归 vs 显式注册参数列表。**

递归的代价是每次 `parameters()` 调用都要遍历整棵树（虽然可以缓存），收益是模块化——子模块可以自由拆分、嵌套、复用，父级不用知道细节。如果改成显式注册参数列表，每个 `TransformerBlock` 都要手动汇总内部所有 `Linear` 的权重，模型代码会膨胀十倍，且每改一次结构都要重新对齐。

## 面试视角

**Q1：`__setattr__` 是怎么让 `self.fc = nn.Linear(...)` 自动成为子模块的？**

答：`Module` 重写了 `__setattr__`，在赋值的瞬间判断 `value` 的类型。如果是 `Parameter`，写入 `self._parameters`；如果是 `Module`，写入 `self._modules`；否则走普通 `object.__setattr__`。这也解释了两个常见故障：(a) 把一个 list of Modules 赋给属性，不会触发注册，必须用 `nn.ModuleList`；(b) 把一个 `Parameter` 先存在 list 里再赋值，也会绕过注册。边界是：`nn.ParameterList` 和 `nn.ParameterDict` 是官方提供的显式容器，用它们代替裸 list 就行。

常见错误：认为「Python 靠名字约定识别子模块」（完全不对），或认为「`__init__` 结束时会自动扫描 `self` 的 `__dict__`」（不会——注册发生在每次赋值时）。

**Q2：`forward()` 和 `__call__()` 的区别是什么？为什么不直接调 `forward`？**

答：`Module.__call__` 是框架注入 hooks 的位置——`forward_pre_hook`、`forward_hook`、`full_backward_hook` 都靠它触发；`forward()` 是你自己实现的纯计算函数。直接调 `forward` 就跳过所有 hook，比如用 `forward_hook` 抓中间层做特征提取就失效了。开销约为每次调用多一层 Python 函数栈；在极端量级会被 `torch.compile` 折叠掉。边界：hooks 只在 `__call__` 路径上生效，`torch.jit.script` 和 FX traced 图中对 hooks 的处理方式不同。

常见错误：认为「`forward` 是私有的，不该直接调用」。说法不准确——它是设计给你 override 的，只是调用入口应该是 `__call__`。

**Q3：`model.parameters()` 如何避免重复收集共享参数？**

答：`named_parameters` / `parameters` 内部用一个 `memo` 集合存已产出 Tensor 的 `id()`，遍历过程中见到同一个 Tensor 第二次就跳过。共享示例：语言模型里常见的 weight tying，`self.head.weight = self.embed.weight`。如果没有 memo，`optimizer.step()` 会对同一块 Tensor 做两次更新，等效把学习率翻倍，而且不会报错。

常见错误：以为去重靠「`==` 比较」，实际上靠对象标识（同一块内存）；`==` 算子会产生新的 Tensor 和新的节点。

**Q4：`Parameter` 和 `Tensor` 有什么本质区别？**

答：`Parameter` 是 `Tensor` 的子类，构造函数默认 `requires_grad=True`，并且被 `Module.__setattr__` 识别为「可学习权重」。这是一个**类型标记**，不是一个特殊的计算能力。如果你把一个 `Parameter` 从 Module 里摘出来当普通 Tensor 用，它仍然带着 `requires_grad=True`，autograd 仍然会为它建图。它的价值在于让 optimizer、`state_dict`、`.to(device)` 等下游机制有确定的分流依据。

常见错误：以为「`Parameter` 有专属的求导路径」。没有，它就是 `Tensor` 的一个 subclass。

**Q5：`train()` 和 `eval()` 在嵌套模型里怎么传播？**

答：`Module.train(mode=True)` 把自己 `self.training = mode`，然后递归调用 `self._modules` 里每个子模块的 `train(mode)`。BatchNorm 和 Dropout 的 `forward` 里读 `self.training` 决定走训练还是推理分支。注意一个坑：`train()` 只传播 `training` 标志位，不会切换参数 `requires_grad`——如果你要做「冻结部分层」，需要手动 `for p in layer.parameters(): p.requires_grad = False`，跟 `eval()` 是完全不同的事情。

常见错误：混淆「eval 模式」和「不计算梯度」。`eval()` 不关闭 autograd，`torch.no_grad()` 才是。写推理代码时必须两个都上。

## 下一章预告

到这里你已经会「拼装」模型了：把 [Tensor](01_tensor.md) 组合成 `Module`，`Module` 嵌套成完整网络，参数被 organized 到能被 [Optimizer](09_optimizer.md) 找到。但一个真实训练流程里，模型不是从天上掉下来的——它要一批批吃数据。下一章 [Dataset](06_dataset.md) 我们看 PyTorch 怎么把「一条样本」抽象成可索引、可拼接、可跨进程搬运的对象。