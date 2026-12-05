# Chapter 8: Engine

## 一行 `loss.backward()` 之后的静默

第 7 章我们把 [DataLoader](07_dataloader.md) 拆到了底：它负责把第 17 页到第 80 页装订成一批，按新的顺序、用几个进程同时备菜。训练循环于是能顺畅地跑到第二行：

```python
for x, y in loader:
    pred = model(x)
    loss = criterion(pred, y)
    loss.backward()          # ← 就是这一行
    optimizer.step()
    optimizer.zero_grad()
```

现在请把目光停在这一行上。它没有返回值，没有参数说明"对谁求导"，也没有打印任何东西。可只要它执行完，模型里三层 `Linear` 的 `weight` 和 `bias`，一共六个张量，它们的 `.grad` 就都填好了正确的数值。

这中间发生了什么？换句话说：

1. `loss` 只是一个标量张量，它凭什么知道自己是经由哪些运算、从哪些权重算出来的？
2. 知道了之后，是谁在图上走？按什么顺序走？
3. 同一个权重被用了两次，为什么梯度是相加而不是覆盖？

第 1 章我们说 [Tensor](01_tensor.md) 是一张能参与运算的电子表格。这一章要补上它背面那一层：**每张表在参与运算时，还顺手记了一张"我是怎么被算出来的"的路线单**。而负责沿着这张路线单把包裹送回去的，就是 `Engine`。

先垫一句：**`Engine` 像一支物流回程车队。前向的时候，货车把货物从仓库（叶子张量）一站站送到客户手里（`loss`）；反向的时候，车队沿着同一条路线倒着开，把"误差包裹"从客户那里一站站送回每个仓库，同一个仓库收到几个包裹就全部堆进收货口（`.grad`）。**

## 路线单是前向时就写好的

很多人以为反向传播时 Engine 才去"分析图"。不是。图在 forward 的那一刻就已经长出来了。

看这段代码：

```python
w = torch.randn(3, requires_grad=True)
x = torch.randn(3)
y = (w * x).sum()
```

`w * x` 执行时，[Dispatcher](03_dispatcher.md) 按 [DispatchKeySet](02_dispatchkeyset.md) 找到一个 `AutogradCPU` 的包装 kernel。这个 kernel 做两件事：先用真正的 CPU kernel 算出数值结果，然后新建一个反向节点（C++ 里叫 `Node`，Python 里你看到的是 `grad_fn`），把"我的输入是 `w` 和 `x`"记在它的 `next_edges()` 上，最后把这个节点挂到结果张量的 `TensorImpl` 上。

所以 `y.grad_fn` 不为空，`y.grad_fn.next_functions` 指向 `mul` 和 `sum` 的节点，一层层往回指到 `w`。这就是计算图——它不是一个显式构造的数据结构，而是**一堆张量通过 `grad_fn` 指针互相牵着形成的一张有向无环图**。

`torch/csrc/autograd/engine.h:5` 的注释把 Engine 的职责写得很直白：

> Engine implements backpropagation from output variables and their gradients to "root" variables (variables created by the user with requires_grad=True).

注意 "and their gradients" 这半句。Engine 的输入不只是"哪个张量"，还有"这个张量上的初始梯度是多少"。这就是为什么 `backward()` 对非标量张量会要求你传 `grad_tensors`——它需要那个起点。对 `loss` 这种标量，`torch/autograd/__init__.py` 里的 `_make_grads` 会悄悄补上一个 `torch.ones_like(loss)`，相当于"最终误差对自身求导等于 1"。

## 三个数据结构，撑起一次反向

Engine 的代码不长，但里面有三样东西必须分清，否则后面全乱。

**第一个是 `Node`。** 它就是前向时挂上去的反向节点，一个节点对应一个算子（`mul`、`sum`、`relu`、`linear`……）。节点知道自己的 `next_edges()`——也就是"我的梯度该往哪几个上游送"。

**第二个是 `GraphTask`。** 它代表**一次 `backward()` 调用**的全局状态。你可以把它想成本次配送任务的调度板：上面记着每个节点"还差几个包裹才凑齐"，还记着这次要不要保留图、要不要建高阶图。`torch/csrc/autograd/engine.h:157` 附近的 `execute` 系列函数，做的就是创建并驱动一个 `GraphTask`。

**第三个是 `NodeTask`。** 它才是真正在队列里流动的东西：

```cpp
struct NodeTask {
  std::weak_ptr<GraphTask> base_;
  c10::intrusive_ptr<Node> fn_;
  InputBuffer inputs_;
  bool isShutdownTask_;
};
```

`torch/csrc/autograd/engine.h:62`

一个 `NodeTask` = "请对 `fn_` 这个节点执行反向，它的输入梯度已经攒在 `inputs_` 里了"。`inputs_` 的类型是 `InputBuffer`，这个类型很关键，下一节专门说。

## `InputBuffer`：梯度相加就发生在这一格

先回答开场第三个问题：`y = w * w`（同一个张量用两次），为什么 `w.grad` 是 `2w`？

因为 Engine 从来不是"算出一个梯度就立刻写进 `.grad`"。它先把梯度**送到目标节点的输入缓冲区**，攒着。一个节点有两条边指向它，就有两个 `NodeTask` 往同一个 `InputBuffer` 里塞东西；第二个塞进来时，发现这一格已经有值，就执行加法（准确说是 `+=`，走的是 `Tensor` 的加法算子）。

等这个节点的所有输入都到齐了（靠 `GraphTask` 里的依赖计数判断），才把它打包成一个新的 `NodeTask` 推进队列。所以：

- **相加发生在 `InputBuffer` 里**，不在 `.grad` 里；
- `.grad` 只在叶子节点上被写一次（可能多次累加，如果你不 `zero_grad` 的话）；
- "到齐才执行"保证了每个节点只被算一次，不会重复计算。

这就像物流站点的收货口：同一个仓库今天收到三批货，不是每来一批就入库一次，而是三批都到齐、点清件数后一次性入库。

## `ReadyQueue`：不是先进先出，是"最急的先走"

队列听起来应该是 FIFO。但 `ReadyQueue` 是一个 `std::priority_queue`，用的是自定义比较器：

```cpp
if (t2.isShutdownTask_) return true;
else if (!t1.fn_ || t1.isShutdownTask_) return false;
else if (!t2.fn_) return true;
else if (t1.getReentrantDepth() == t2.getReentrantDepth())
  return t1.fn_->sequence_nr() < t2.fn_->sequence_nr();
else return t1.getReentrantDepth() < t2.getReentrantDepth();
```

`torch/csrc/autograd/engine.h:100` 附近

三个优先级从高到低：

1. **shutdown 任务最优先**——Engine 要退出了，先把队列清空。
2. **重入深度小的优先**。重入（reentrant）指的是你在一个反向节点里又调了一次 `backward()`，比如 `gradgradcheck`、或者自定义 `Function` 里手动求二阶导。深度小的先跑，避免把线程栈撑爆。
3. **同深度下，`sequence_nr` 大的优先**。这个数字是节点创建时分配的单调递增序号，前向越晚创建的越大。反向时越靠后的节点应该越先执行——所以按序号**降序**出队。

这一条就是"反向传播必须按拓扑序"的落地方式。Engine 不需要事先做拓扑排序，它靠"依赖计数 + 优先级队列"在运行时自然得到正确的顺序。

## 一次完整的配送

把上面几块拼起来，一次 `loss.backward()` 的路径是这样的：

```mermaid
sequenceDiagram
    participant U as User Code
    participant E as Engine
    participant G as GraphTask
    participant Q as ReadyQueue
    participant N as Node

    U->>E: call backward on loss
    E->>G: count dependencies from root
    G->>Q: push root node task
    Q->>E: pop highest priority task
    E->>N: evaluate with accumulated input buffer
    N->>Q: push next edges that are ready
    Q->>E: pop next task
    E->>U: return when queue is empty
```

逐格看：

**第一步，`compute_dependencies`。** 从一个或多个 root 节点出发做一次 DFS，统计图里每个节点被多少条边依赖。这一步只数数，不算梯度。为什么需要？因为后面靠"计数减到 0"来判断"包裹到齐了"。

**第二步，塞入起始梯度。** 对 `loss` 而言，起始梯度是 `ones_like(loss)`。这个 `NodeTask` 被推进 root 对应的 ready queue。

**第三步，主循环。** 线程从队列里 `pop()` 出一个 `NodeTask`，调 `evaluate_function`。里面会调 `fn_->apply(inputs)`，拿到 `variable_list` 形式的输出梯度，然后按 `fn_->next_edges()` 分发出去，同时把目标节点的依赖计数减一。减到 0 的，打包成新的 `NodeTask` 入队。

**第四步，写 `.grad`。** 当目标节点是叶子（没有 `grad_fn`，也就是用户用 `requires_grad=True` 直接创建的张量，或者 `nn.Parameter`），`evaluate_function` 会把梯度累加到它的 `.grad` 上，而不是继续往前送。这就是 `accumulate_grad` 那条路径。

**第五步，收尾。** 队列空了、`outstanding_tasks_` 归零，`execute` 返回。此时所有该填的 `.grad` 都填好了。

## 为什么要有多个队列

`Engine` 里有个成员：

```cpp
std::vector<std::shared_ptr<ReadyQueue>> device_ready_queues_;
```

`torch/csrc/autograd/engine.h:230` 附近

注意是"队列们"。每个 device 一个，CPU 还有自己的一份线程本地队列。原因是反向 kernel 也得分设备执行：一个节点的梯度如果在 CUDA 上算，那就必须回到 CUDA 的线程上跑，不能随便丢给 CPU 线程池。这跟第 4 章 [DispatchStub](04_dispatchstub.md) 里的"同一个菜单、不同灶具"是同一个道理，只是这里分的是**执行线程的归属**，不是指令集。

所以 Engine 在启动时会为每个 device 起一组 worker 线程（`thread_main`），每个线程死循环地从自己的 `ReadyQueue` 里 `pop()`。CPU 侧则是用调用 `backward()` 的那个线程，加上重入时临时起的新线程。

这里有个很实际的设计细节：`torch/csrc/autograd/engine.h:41` 定义了

```cpp
static constexpr int MAX_DEPTH = 60;
```

意思是重入反向最多嵌套 60 层，超过就切换到新线程，避免一次持有太多锁被 TSAN 判死锁。这是个用"换栈"换"安全"的典型妥协——60 这个数字不是数学推导出来的，是踩过坑之后拍的。

## 设计取舍

**为什么用"依赖计数 + 就绪队列"，而不是一次性拓扑排序？**

拓扑排序需要先把整个图遍历一遍、算出一个线性顺序，然后严格按顺序执行。问题是：PyTorch 的图是可以被 `create_graph=True` 动态扩展的（高阶导），而且反向过程中用户可能通过 hook 插入新节点。一次静态排序根本不成立。依赖计数是增量的：节点什么时候凑齐什么时候跑，图变了也不影响。代价是每次分发都要做一次原子减一和一次哈希查找，这部分开销在 GPU 上被 kernel 时间淹没，但在小算子上确实可见。

**为什么 `InputBuffer` 用可变缓冲而不是函数式拼接？**

函数式拼接（每次 `torch.cat`）会生成一堆中间张量，内存瞬间翻倍。可变缓冲直接在原地 `+=`，峰值内存只跟最大 fan-in 有关。代价是它不可重入：如果两个线程同时往同一个 buffer 里写，需要加锁。Engine 用"依赖计数保证只有一个线程能触发该节点"绕开了这个问题，但这要求计数逻辑绝对正确，一旦有 bug 就变成数据竞争。

**为什么 `.grad` 是累加而不是覆盖？**

因为梯度下降在数学上就是"所有路径的贡献求和"。这一层语义交给了 Engine 而不是 [Optimizer](09_optimizer.md)，所以用户如果忘记 `zero_grad()`，第二步就会拿到 `g1 + g2`，训练直接跑偏。这是个**故意不做得太贴心**的选择：把累加暴露出来，让"梯度累积"这个技巧（小 batch 攒大 batch）成为可能。代价是新手最常犯的错就是忘了清零。

**多线程的代价是什么？**

每个 device 一组线程，意味着 Engine 是个长期存活的对象（`get_default_engine()` 返回进程级单例），`stop()` 必须显式调用。另外 `ReadyQueue` 的 `pop()` 里有一把 `std::mutex` 和条件变量，图中节点很多时队列本身会成为热点。实践中大多数模型的反向时间是 GPU-bound，队列争用被掩盖了；但如果你在 CPU 上跑一个几千个 elementwise 小算子的图，这部分开销就浮出水面了。

**`retain_graph` 到底保留了什么？**

保留的是那张由 `grad_fn` 指针串起来的图结构，以及各个节点里 `SavedVariable` 缓存的中间激活值。默认 `retain_graph=False`，是因为这些缓存往往跟激活值一样大——不释放的话，第二个 epoch 就开始 OOM。这也是为什么"第二次 `backward()` 报错"其实是个保护，而不是 bug。

## 面试视角

**Q1：`loss.backward()` 没有参数，怎么知道该对谁求导？**

答：图在前向时就建好了，`loss.grad_fn` 指向产生它的节点，顺着 `next_edges()` 一路能走到所有 `requires_grad=True` 的叶子。`backward()` 做的事情只是：以 `loss` 为 root 遍历这张图，找到所有叶子，把梯度沿边送回去。对非标量输出，PyTorch 要求你显式给 `grad_tensors`，因为"雅可比矩阵"没法隐式定成一个标量起点；标量则默认用 `ones_like` 补上。

常见误区：以为 `backward()` 会"搜索"哪些张量需要梯度。实际上它只沿着图的边找，没有建图的张量（比如在 `torch.no_grad()` 里算出来的）根本不在图上，永远拿不到梯度。

**Q2：`y = w * w`，为什么 `w.grad` 是 `2w`？**

答：反向时 `mul` 节点会向两条边都发梯度。两条边都指向同一个 `w` 的叶子节点，于是两个 `NodeTask` 会往同一个 `InputBuffer` 里塞；第二份到达时执行 `+=`，得到 `w + w`。关键点是累加发生在缓冲区，不是 `.grad`。

常见误区：答成"PyTorch 检测到重复就特殊处理"。没有特殊路径，就是普通的加法，只不过发生得很早。

**Q3：`retain_graph=False` 之后，第二次 `backward()` 为什么报错？**

答：图结构其实还在（节点对象没那么快被回收），被释放的是节点里 `SavedVariable` 缓存的中间激活值——那些值在反向计算里是必需的。第二次跑时 `unpack()` 会抛 "Trying to backward through the graph a second time"。如果要多次反向（比如 GAN 里），必须 `retain_graph=True`，并且自己承担内存代价。

常见误区：以为 `retain_graph=False` 会把整个计算图对象删掉。删的是缓存，不是结构。

**Q4：反向传播为什么要多线程？`device_ready_queues_` 解决什么问题？**

答：反向 kernel 有设备归属。CUDA 上的 kernel 必须在 CUDA 流里执行，而 CPU 线程不能直接调度 GPU 流。Engine 为每个 device 起一组 worker 线程和一条 `ReadyQueue`，节点被分派到对应设备的队列里。这样多个设备的反向可以并行推进，也避免了一条全局队列上所有线程互相抢锁。

常见误区：以为多线程是为了"并行计算同一个节点"。不是，同一个节点永远只被算一次，多线程是为了让不同设备的节点能同时跑。

**Q5：`create_graph=True` 时 Engine 有什么不一样？**

答：反向过程中产生的每一步运算本身就是可微的算子，所以它们会再建一层图（二阶图），写进 `.grad` 的梯度上带 `grad_fn`。Engine 里对应的是 `reentrant` 路径——反向节点内部又调 `backward()`。这也是 `MAX_DEPTH = 60` 和"重入时另起线程"存在的理由：栈会一层层加深，需要兜底。代价是内存和编译时间都上一个量级，所以 `gradgradcheck` 只在测试里跑。

常见误区：把 `create_graph=True` 跟 `retain_graph=True` 混为一谈。前者是"反向的产物也要能再求导"，后者是"这次反向用到的缓存别释放"，两个开关正交。

## 下一站：谁来用这些梯度

到这里，六个张量的 `.grad` 都已经写好了。Engine 的任务结束了——它只负责把包裹送到仓库门口，不负责卸货。真正拿着这些梯度去改权重的是下一个角色：它要知道学习率、动量、权重衰减，还要知道怎么把几百个参数分组批量更新。

下一章 [Optimizer](09_optimizer.md)，我们接着看这场训练的最后一环。