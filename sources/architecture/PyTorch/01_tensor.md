# Chapter 1: Tensor

## 先看一个让人困惑的现象

假设你刚写完人生第一个训练循环：

```python
for x, y in loader:
    pred = model(x)
    loss = criterion(pred, y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

你大概会盯着 `loss.backward()` 这一行发愣：它没有返回值，也没有告诉你“对谁求导”，可下一行 `optimizer.step()` 就能从每个参数的 `.grad` 里读到正确的梯度。这中间到底发生了什么？

把这个问题拆开，其实是三个更小的问题：

1. `x`、`pred`、`loss` 这些对象里究竟存了什么，让它们能互相做运算？
2. `loss` 怎么知道自己是经由哪些运算、从 `model` 的哪些权重算出来的？
3. 梯度算完之后，为什么落到 `.grad` 里，而不是别的地方？

这三个问题的答案都指向同一个东西：`Tensor`。它是 PyTorch 里最小的“可参与运算的单位”，同时又是最大的一块地基——后面所有的 [Module](05_module.md)、[Optimizer](09_optimizer.md)、[Engine](08_engine.md) 都建立在它之上。这一章我们把它拆开，看清楚它到底由几层东西叠起来。

一句话先垫底：**Tensor 像一张能参与运算的电子表格**。它既存数，也记形状，还记得自己“该怎么被求导”。

## 第一层：Tensor 是个句柄，不是数据本身

新手最容易有的错觉是：`x = torch.randn(1000, 1000)` 之后，`x` 这个变量里就装着那 400 万个浮点数。不是的。

`x` 只是一个很小的句柄（handle），真正的数据在另一块堆内存里。C++ 侧的结构大致是：

```text
at::Tensor  ──►  TensorImpl  ──►  Storage  ──►  连续的一维内存
                 （元数据）        （引用计数）      （真正的数字）
```

`TensorImpl` 里装的是“怎么解释这块内存”：形状、步长、数据类型、设备、以及“我是不是需要梯度”。数据本身在 `Storage` 里，`Storage` 带引用计数，可以被多个 Tensor 共享。

这个设计带来一个非常关键的推论：**拷贝一个 Tensor 对象很便宜**。传参、返回、放进容器，拷贝的都只是那个句柄，底层几 MB 的数据一动不动。这也是为什么 PyTorch 里到处传 `Tensor` 却不怕性能问题。

引用计数怎么管？看 `aten/src/ATen/core/Tensor.h:54` 的注释：`TensorRef` 存在的目的是把一个可能未定义的 `TensorBase` 转成 `at::Tensor`，**同时不增加引用计数**（“without bumping refcount”）。对应的构造函数在 `aten/src/ATen/core/Tensor.h:62`，它用的是 `Tensor::unsafe_borrow_t{}` 这个显式的“我只借用、不拥有”标记。

为什么要这么抠？因为反向传播过程中会构造海量临时 Tensor。如果每一个临时对象都要对引用计数做一次原子加、一次原子减，这个开销在热点路径上会非常显眼。于是有了借用语义：我知道这个对象的生命周期被我外面那个东西管着，我就不掺和了。代价是——用错了就是悬垂指针。

析构时的动作在 `aten/src/ATen/core/Tensor.h:13`：`ref_.unsafeReleaseTensorImpl()`。名字里的 `unsafe` 提示了它绕过常规的所有权检查，也是同一个取舍的另一面。

## 第二层：形状和步长，是电子表格上的“选框”

既然数据是一维连续的，那“二维矩阵”从哪来？答案是元数据。

- `sizes`：每一维有多长，比如 `[3, 4]`。
- `strides`：沿着每一维走一步，在底层一维内存里要跨多少个元素。

`torch.arange(12).view(3, 4)` 并没有复制数据，它只是把同一块 12 个元素的内存重新解释成 `sizes=[3,4], strides=[4,1]`。而 `.t()` 连内存都不碰，只把 `sizes` 和 `strides` 对调成 `[4,3]` 和 `[1,4]`。

这就像一张电子表格：数据永远是那张铺开的大表，而你眼前的“视图”只是用鼠标框出来的一个矩形选区。换个框法，看到的形状就变了，但单元格还是那些单元格。

代价立刻出现——共享会导致别名（aliasing）：

```python
x = torch.arange(12)
v = x.view(3, 4)
t = v.t()
x[0] = 999          # t[0][0] 也变成 999 了
```

三个 Tensor 句柄，一份内存。原地修改任何一个，其他两个都会“莫名其妙”地跟着变。这也是为什么 PyTorch 需要一整套版本计数器（version counter）来检测“这个 Tensor 在别处被原地改过没有”，否则反向传播拿到的梯度就是错的。

顺带一提：`.view()` 要求内存布局连续，`.reshape()` 在必要时会悄悄复制一份。区别就在这里——前者永远共享，后者可能不共享。

## 第三层：每个 Tensor 自带一张“路由标签”

数据有了，形状有了，可还有一个问题：同一个 `add`，在 CPU 上和在 CUDA 上跑的是完全不同的代码。框架怎么知道该走哪条路？

答案藏在 `c10/core/DispatchKeySet.h:51` 的注释里：**每个 tensor 都持有自己的 `DispatchKeySet`**，Dispatcher 通过收集所有输入 tensor 的键集、做并集、再分发到具体的功能实现。

`c10/core/DispatchKeySet.h:62` 进一步说明：一个 tensor 可以有多个类型 id，比如一个 Variable tensor 同时也是一个 CPU tensor，`DispatchKeySet` 记录的就是“哪些 id 生效”。

用快递打比方：包裹上不是贴一张标签，而是贴一组标签——“易碎”“冷链”“同城”。分拣中心按优先级挑出最具体的那条处理流程。张量也一样，一个需要求导的 CPU 张量身上至少挂着：

- `AutogradCPU`（我要记图）
- `CPU`（我在 CPU 上）
- `Dense`（我是稠密布局）

优先级最高的是 `Autograd`。所以当你在 `requires_grad=True` 的张量上调用 `add` 时，最先落到的不是做加法的内核，而是 autograd 的包装内核——它先把“这次运算”记进图里，然后 redispatch 到真正做加法的 CPU 内核。

这套机制本身值得单独一章，细节见 [DispatchKeySet](02_dispatchkeyset.md) 与 [Dispatcher](03_dispatcher.md)。这里你只需要记住一句：**Tensor 自带路由信息，运算符不关心你在哪台设备上**。

## 第四层：requires_grad 与 grad_fn，把运算串成一张图

回到开头那个谜题：`loss.backward()` 凭什么知道该对谁求导？

因为每个 Tensor 除了数据、形状、路由标签之外，还多带两个字段：

- `requires_grad`：一个布尔值，表示“我这个张量需不需要梯度”。用户创建的叶子张量由你自己设；运算结果的这个值由输入推导而来。
- `grad_fn`：一个指向“产生我的那个运算”的指针。叶子张量这里是 `None`。

一次 `y = x * 2 + b`，会生成两个中间 Tensor，每个都带着自己的 `grad_fn`（`MulBackward0`、`AddBackward0`）。这些 `grad_fn` 互相引用，就织成了一张有向无环图，方向是“从输出指向输入”。

于是 `loss.backward()` 只需做一件事：从 `loss` 出发，沿着 `grad_fn` 反向走一遍，每到一个节点就调用它的反向公式，把算出来的梯度累加到更上游的 `.grad` 上。

真正干活的是 autograd 引擎，`torch/csrc/autograd/engine.h:3` 的开头注释把它说得很直白：从输出变量和它们的梯度出发，反向传播到“根”变量，也就是那些由用户用 `requires_grad=True` 创建的变量。

还有个细节值得一提：`torch/csrc/autograd/engine.h:38` 定义了 `MAX_DEPTH = 60`。反向传播如果在某个节点里又触发了一次反向（reentrant backward，比如梯度惩罚、二阶导数），深度超过 60 就会切换到一个新线程去执行，避免单线程持锁过多导致 TSAN 报死锁。这是一个非常工程化的补丁式设计——它不优雅，但它让“在 backward 里再 backward”这种写法能跑起来。

另外，不是所有 dtype 都能求导。`torch/autograd/__init__.py:7` 明确写了：目前只支持浮点类型（half、float、double、bfloat16）和复数类型（cfloat、cdouble）。整数张量的 `requires_grad` 会被直接拒绝——因为整数域上导数没有意义。

如果你想在 C++ 侧插一脚，`aten/src/ATen/core/Tensor.h:77` 的 `Tensor::register_hook` 就是入口：它接受一个回调，在梯度回传到这个张量时被调用，还能返回一个新的梯度替换掉原来的。很多“梯度裁剪”“梯度可视化”的工具就是挂在这上面的。

## 一次前向加反向的完整时序

把上面四层合起来看，一次 `c = a + b` 再 `c.backward()` 大致是这样流动的：

```mermaid
sequenceDiagram
    participant U as User
    participant A as Tensor a
    participant B as Tensor b
    participant R as Result c
    participant E as Engine
    U->>A: Build left operand with grad enabled
    U->>B: Build right operand with grad enabled
    A->>R: Produce result and record grad function
    B->>R: Produce result and record grad function
    U->>R: Call backward on the scalar result
    R->>E: Hand over the recorded graph
    E->>A: Accumulate gradient into leaf
    E->>B: Accumulate gradient into leaf
```

注意两个容易忽略的点。

第一，`c` 里并不存 `a` 和 `b` 的值，存的只是一个 `AddBackward0` 节点，这个节点里保存了反向所需的最少信息（对加法来说，什么都不用存；对 `exp` 来说，要存输出值本身）。这是显存占用的主要来源——你训练时的每一层激活值，只要反向还没走到，就一直挂在显存里。

第二，梯度是**累加**的，不是覆盖的。`E->>A: Accumulate gradient` 里那个动词很关键。这也是为什么训练循环里必须写 `optimizer.zero_grad()`：不清理的话，第二次迭代的梯度会叠在第一次上面。很多人第一次见这个 API 会觉得多余，理解了这个语义之后就会发现它是必然的。

## 把镜头拉远

现在可以回答开头那三个问题了：

- **存了什么？** 一个句柄，指向 `TensorImpl`，`TensorImpl` 指向带引用计数的 `Storage`。
- **怎么知道从哪来？** `grad_fn` 把每次运算串成一张反向 DAG，《[Engine](08_engine.md)》负责遍历它。
- **梯度落到哪？** 引擎沿着 DAG 走完，把结果累加到每个叶子的 `.grad` 上（`.grad` 本身也是一个 Tensor）。

在真实模型里，这张网会大得多。一个 `nn.Conv2d` 的 `self.weight` 是一个 `Parameter`（`Tensor` 的子类，默认 `requires_grad=True`），前向时它会和输入做卷积，产生一个带 `Conv2dBackward` 的输出；这个输出继续往下走，经过几十层，最后变成 `loss`。反向时，`Conv2dBackward` 要同时算出“对输入的梯度”（继续往上传）和“对权重的梯度”（写进 `weight.grad`）。下一轮 `optimizer.step()` 就是读 `weight.grad` 去更新 `weight`——而且这一步必须在 `torch.no_grad()` 里做，否则“更新权重”这个动作本身又会被记进图里，越滚越大。

## 设计取舍

**为什么不把数据内联在 Tensor 里？** 因为句柄语义让“传参”和“返回”变成零拷贝，也让多设备、多布局能用同一个类型表示。代价是多一次指针跳转，以及必须手工管理生命周期——`unsafe_borrow_t` 这样的东西就是代价的具体体现。

**为什么路由用位集而不是虚函数？** 虚函数一个对象只能表达“我是谁”，表达不了“我同时是 AutogradCPU、CPU、Dense，请按优先级挑最具体的那个”。位集还让“取交集、取并集、判断优先级”退化成几个 64 位整数运算，快到几乎免费。代价是 64 位的上限，以及混合设备输入的语义变得受限——文档里明说，目前只有“CUDA kernel 接收一个标量 CPU 张量”这一类场景被优雅支持。

**引用计数为什么允许绕过？** 反向传播路径上临时对象太多，每次 `shared_ptr` 的原子操作都会变成可观的开销。借用语义换来了性能，代价是必须靠注释和 `unsafe_` 前缀提醒使用者“这里出问题不会有人替你兜底”。

**视图共享内存带来什么？** 省内存、省拷贝，但让别名分析变难，也让“原地修改”变成一个必须被追踪的危险动作。版本计数器是补丁，不是根治。

**反向图的内存成本。** 每个中间张量都要活到反向结束。这就是为什么 batch size 一大就 OOM，也是为什么 `torch.no_grad()` 在推理时效果那么明显——不是算得更快，而是根本不建图。

## 面试视角

**Q1：`torch.Tensor` 和 `Storage` 是什么关系？**

答题骨架：Tensor 是句柄，Storage 是真正的一维内存块，中间夹着 TensorImpl 记录形状、步长、dtype、device。多个 Tensor 可以共享一个 Storage（这就是 view 的实现基础）。拷贝 Tensor 对象不复制数据。边界：共享意味着别名，原地修改会互相影响，需要版本计数器兜底。

常见错误答案：“Tensor 就是多维数组，Storage 就是它的 flatten 版本，两者一一对应。”——错在一一对应，`t()` 之后两个 Tensor 共享同一份 Storage。

**Q2：`.view()` 和 `.reshape()` 有什么区别？**

答题骨架：`view` 要求内存布局能直接重解释，做不到就报错；`reshape` 在做不到时会复制一份新的。所以 `view` 保证共享，`reshape` 不保证。想看一个张量是否连续，用 `.is_contiguous()`。

常见错误答案：“两者完全一样，只是名字不同。”——在非连续张量上，`view` 会直接抛异常，而 `reshape` 会默默复制，这在性能敏感的代码里是两回事。

**Q3：为什么 `requires_grad` 只对浮点和复数类型有效？**

答题骨架：梯度是连续域上的导数，整数域上没有有意义的导数概念。`torch/autograd/__init__.py:7` 明确列出了支持的类型集合。边界：`bool` 张量同样不支持；如果你需要对整数做可微处理，通常要先 cast 成 float。

常见错误答案：“因为整数运算没有反向公式。”——不准确，真正的原因是数学上无定义，框架是在防呆而不是在偷懒。

**Q4：为什么 `.grad` 是累加而不是覆盖？**

答题骨架：一个张量可能在图里被用到多次（比如残差连接里 `x` 既走主路又走捷径），每条路径都会贡献一份梯度，引擎没法在算第一份时就覆盖掉。累加是唯一正确的语义。推论：必须手动 `zero_grad()`。边界：可以用 `set_to_none=True` 让 `.grad` 变成 `None` 而不是全零张量，省一次写显存。

常见错误答案：“因为 PyTorch 想让你能手动叠加多个 loss 的梯度。”——那是用法，不是原因，原因是多路径贡献。

**Q5：Tensor 怎么知道该调到 CPU 内核还是 CUDA 内核？**

答题骨架：每个 Tensor 带一个 `DispatchKeySet`（`c10/core/DispatchKeySet.h:51`），Dispatcher 把所有输入张量的键集做并集，取优先级最高的功能位，去算子表里找对应的内核。找不到就走 fallback。这套机制让运算符本身完全设备无关。

常见错误答案：“因为调用了 `x.cuda()` 之后 Tensor 类型变了。”——类型没变，变的只是元数据和键集。设备信息是 TensorImpl 的字段，不是 C++ 的类型。

## 下一章

Tensor 说“我身上挂着 `AutogradCPU` 和 `CPU` 两个标签，请按优先级挑一个”。可这两个标签具体长什么样？它们怎么被表示、怎么被比较、怎么在几十个功能位和十几个后端位之间快速做集合运算？

答案是一个 64 位的位集，以及一套精心设计过的编码规则。那就是下一章：[DispatchKeySet](02_dispatchkeyset.md)。