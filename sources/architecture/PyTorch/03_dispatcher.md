# Chapter 3: Dispatcher

你写下这行代码时，有没有想过一个很具体的问题：

```python
y = x.relu()
```

`relu` 只有一个名字，但 PyTorch 里可能有 CPU 版本、CUDA 版本、Autograd 包装版本、稀疏版本、量化版本，甚至还有你通过 `torch.library` 自己注册的版本。**是谁在这么多实现里，挑出唯一一个真正被调用的函数？**

第 2 章我们把 [DispatchKeySet](02_dispatchkeyset.md) 讲成了一张快递面单：每个 [Tensor](01_tensor.md) 随身带着一叠标签，告诉系统“我该被谁处理”。但面单本身不会送货。真正拿着面单去分拣、去转接、去叫人的，是这一章的主角：`Dispatcher`。

先垫一句：**`Dispatcher` 像电话总机。它不负责和你聊天，只根据来电标签，把电话转到正确部门。**

## 总机的一天：一行 relu 的旅程

把 `x.relu()` 拆开看，调用方其实只做了三件事：

1. 把 `x` 交给 `relu` 这个算子；
2. 告诉总机“这是一通打给 relu 的电话”；
3. 等一个 `Tensor` 回来。

但总机内部要回答三个问题：

- 这通电话该走哪个 `DispatchKey`？
- 这个 `DispatchKey` 对应的 kernel 注册了吗？
- 如果没有，是走 fallback，还是直接报错？

可以用一张时序图把这条路径画出来。图里只有五个参与者：用户代码、Dispatcher、算子条目、CPU kernel、fallback。

```mermaid
sequenceDiagram
    participant U as User Code
    participant D as Dispatcher
    participant O as Operator Entry
    participant K as CPU Kernel
    participant F as Fallback
    U->>D: Call activation operator
    D->>D: Merge input keysets and TLS keys
    D->>O: Look up operator by name and overload
    O-->>D: Return highest priority kernel
    alt concrete kernel exists
        D->>K: Invoke kernel with typed arguments
        K-->>D: Return result tensor
    else no concrete kernel
        D->>F: Invoke backend fallback
        F-->>D: Return result or hand off to lower priority kernel
    end
    D-->>U: Return result tensor
```

这张图里最容易被忽略的是中间那一步：**“合并输入张量的 keyset 和 TLS 里的 keys”**。`x` 自己带着标签，但当前线程可能还开着 `torch.no_grad()`、`torch.autograd`、`Functionalize`、`FakeTensor` 等模式，这些模式也会往 keyset 里加标签。所以 Dispatcher 看到的不是单个张量的面单，而是“所有相关面单叠在一起”的结果。

## 注册：先建分机表，再接线

总机要能转接，前提是有人先把分机表建好。PyTorch 的算子注册分两层：

第一层是 **schema**，也就是“这个算子长什么样”。比如 `relu` 接收一个 `Tensor`，返回一个 `Tensor`。schema 由 `registerDef` 登记，代码在 `aten/src/ATen/core/dispatch/Dispatcher.h:275`。它只定义合同，不提供实现。

第二层是 **kernel**，也就是“某个 `DispatchKey` 下到底由哪个函数干活”。kernel 由 `registerImpl` 挂到某个算子的某把钥匙上，代码在 `aten/src/ATen/core/dispatch/Dispatcher.h:288`。

用示意代码看，大概是这样：

```cpp
m.def("relu(Tensor self) -> Tensor");
m.impl("relu", DispatchKey::CPU, TORCH_FN(relu_cpu));
m.impl("relu", DispatchKey::AutogradCPU, TORCH_FN(relu_autograd));
```

第一行是 schema，后两行是给不同 `DispatchKey` 接不同分机。注意：**同一个算子可以有很多 kernel，但每个 `DispatchKey` 最多只有一个 concrete kernel**。如果同一个 key 被注册两次，Dispatcher 会在注册阶段就报错，而不是等到调用时才随机选一个。

`registerImpl` 返回一个 `RegistrationHandleRAII`。这个名字很直白：注册是 RAII 管理的，handle 析构时 kernel 会被注销。PyTorch 的很多算子注册发生在静态初始化阶段，所以“谁先注册、谁后注册”并不完全由你控制。也正因为如此，Dispatcher 允许先注册 kernel、后注册 schema，最后再用 `findDanglingImpls` 检查有没有“只有分机、没有总机号码”的孤儿实现，见 `aten/src/ATen/core/dispatch/Dispatcher.h:369`。

## 调用：三步选 kernel

真正调用时，入口是 `Dispatcher::call`，模板声明在 `aten/src/ATen/core/dispatch/Dispatcher.h:204`。它做的是典型的“总机动作”：

1. **收集 keyset**：把所有输入张量的 `DispatchKeySet` 做并集，再叠加当前线程的 TLS keys。
2. **选最高优先级 key**：`DispatchKeySet` 内部的 functionality 位是有顺序的，Autograd 高于 backend，backend 高于普通功能键。总机永远先看优先级最高的那一位。
3. **查表并调用**：拿着算子名和 overload 找到 `OperatorEntry`，再按选中的 key 取出 `KernelFunction`，最后调用它。

这里有两个容易混淆的句柄：

- `OperatorHandle` 指向“这个算子”的条目，像分机表里的一个条目引用；
- `TypedOperatorHandle<Return(Args...)>` 额外携带函数签名，让调用点在编译期就知道参数和返回类型。

所以 `call` 是 **unboxed** 路径：参数是真正的 C++ 类型，调用开销小。相对地，Python、JIT、自定义算子经常走 **boxed** 路径，参数被塞进 `IValue` 栈，入口是 `callBoxed`，见 `aten/src/ATen/core/dispatch/Dispatcher.h:232`。boxed 更灵活，但多了一层装箱拆箱。

## 优先级和 redispatch：总机不是只转一次

假设你在训练模式下调用 `x.relu()`，而且 `x` 是 CUDA 张量。它的 keyset 里可能同时有 `AutogradCUDA` 和 `CUDA`。总机先看到 `AutogradCUDA` 优先级更高，于是先叫 Autograd kernel。

但 Autograd kernel 并不想自己算 relu。它只想做一件事：在计算图上记一笔“这里发生过 relu”。记完之后，它需要把电话继续转给真正的 CUDA kernel。这个“继续转接”的动作就是 `redispatch`，声明在 `aten/src/ATen/core/dispatch/Dispatcher.h:222`。

`redispatch` 的关键在于：它接收一个**已经去掉当前 key** 的 keyset，然后按这个新 keyset 再选一次最高优先级。这样 Autograd 层不会无限递归地调用自己，同时又能把控制权交给下层 kernel。

这也解释了一个常见现象：**为什么 `torch.no_grad()` 会让某些算子变快？** 不是因为 no_grad 改了 kernel 实现，而是因为 TLS 里的 Autograd key 被拿掉了，总机一开始就选了 CPU/CUDA kernel，少了一次 Autograd 转接。

## fallback：没人接的分机

总机最怕的不是打错电话，而是分机表里根本没有这个部门。PyTorch 的兜底机制是 **backend fallback**，注册入口是 `registerFallback`，见 `aten/src/ATen/core/dispatch/Dispatcher.h:328`。

fallback 不是“默认实现”，更像“这个 backend 对这类算子的统一接待处”。比如 Autograd 可以为大量算子注册统一的 fallback：先记录 autograd 节点，再 redispatch 到下层。这样就不需要为每个算子手写一遍 Autograd 包装。

但 fallback 也有代价：它会把“缺少具体 kernel”的问题延后到运行时。有时你看到 `Could not run 'aten::xxx' with arguments from the 'CUDA' backend`，本质就是总机转到了 CUDA 部门，发现没有具体分机，也没有可用的 fallback，只能挂断。

## 设计取舍

`Dispatcher` 的核心取舍是：**用运行时查表换扩展性**。

如果 PyTorch 只用虚函数，每个算子就得有一组继承体系；如果只用 `if/else`，每加一个 backend 就要改所有算子。Dispatcher 选择“每个算子一张分派表”，注册时往表里填 kernel，调用时按 keyset 选一格。好处是 CPU、CUDA、XLA、自定义 backend、Python dispatcher 都能在不改核心代码的情况下接入；代价是每次调用都要做 keyset 合并、最高优先级选择、表索引和间接函数调用。

第二个取舍是 **每个算子一张表，而不是全局一张大表**。每个算子一张表，查表路径短、缓存局部性好；但内存会随“算子数量 × runtime key 数量”增长。全局表更省内存，但每次调用多一次哈希查找。PyTorch 目前选择前者，因为算子调用是热路径，注册是冷路径。

第三个取舍是 **fallback 的便利性 vs 错误的延迟暴露**。fallback 让 backend 可以用一份代码接待大量算子，减少重复注册；但它也可能掩盖“某个算子在这个 backend 上其实没实现”的事实。所以 Dispatcher 既提供 fallback，也提供 `checkInvariants` 和 `findDanglingImpls` 这类检查工具，把部分问题前移到测试阶段。

第四个取舍是 **redispatch 的可组合性 vs 调用链深度**。redispatch 让 Autograd、Functionalize、FakeTensor 这些层可以像洋葱一样一层层包住真正的 kernel；但层层转接会让调用栈变深，调试时看到的栈帧也更多。如果某一层忘记去掉当前 key，还可能造成无限递归。所以 `redispatch` 的约定很强：**你传进去的 keyset 必须已经去掉当前 key**。

## 面试视角

**问题一：一个张量同时有 `AutogradCPU` 和 `CPU`，Dispatcher 会调用哪个 kernel？**

答题骨架：先看 `DispatchKeySet` 的优先级顺序，Autograd 是 functionality key，优先级高于 backend key；总机会先选 `AutogradCPU`，调用 Autograd kernel；Autograd kernel 记录完计算图后，通过 `redispatch` 去掉 `AutogradCPU`，再把电话转给 `CPU` kernel。边界是：如果你在 `torch.no_grad()` 或 `inference_mode()` 里，TLS 不会加入 Autograd key，总机就直接选 `CPU`。常见错误是以为“两个 kernel 都会自动执行”，其实第二个是第一个主动 redispatch 过去的。

**问题二：`registerDef` 和 `registerImpl` 有什么区别？**

答题骨架：`registerDef` 注册的是 schema，也就是算子的签名合同；`registerImpl` 注册的是某个 `DispatchKey` 下的具体 kernel。一个算子只能有一份 schema，但可以有很多份 impl。实现可以先于 schema 注册，所以静态初始化结束后要用 `findDanglingImpls` 检查孤儿 impl。常见错误是以为 `registerImpl` 会顺便创建 schema，实际上它只接线，不印电话号码本。

**问题三：为什么需要 `redispatch`，kernel 里直接调用另一个 kernel 不行吗？**

答题骨架：直接调用会绕过 keyset 的优先级计算，容易把当前层又调回来，造成递归；`redispatch` 明确要求传入一个去掉当前 key 的 keyset，保证总机继续往低优先级走。它还保留了其他 key，比如 FakeTensor、Functionalize 仍然可以参与后续分派。边界是：如果 keyset 没去掉当前 key，就会无限转接；如果去掉太多，又会跳过本该执行的层。常见错误是把 `redispatch` 当成“直接指定某个 backend 的函数调用”，其实它仍然是一次完整的分派。

**问题四：boxed 和 unboxed 调用路径有什么区别？**

答题骨架：unboxed 走 `Dispatcher::call`，参数是真实 C++ 类型，速度快；boxed 走 `callBoxed`，参数在 `IValue` 栈上，适合 Python、JIT、动态自定义算子。boxed 的代价是装箱拆箱和类型检查，但换来的是“调用点不需要知道具体签名”。边界是：高性能 kernel 通常希望走 unboxed，而跨语言边界只能走 boxed。常见错误是以为 boxed 只是“多一层函数调用”，忽略了 `IValue` 的构造和栈操作成本。

**问题五：fallback 是不是“默认实现”？**

答题骨架：fallback 是某个 `DispatchKey` 在没有具体 kernel 时的统一接待处，不是算子的语义默认值。它常用于 Autograd 这种“对大量算子做同一件事”的场景：先记录节点，再 redispatch。fallback 可以减少注册样板代码，但会把缺失 kernel 的错误推迟到运行时。常见错误是把 fallback 当成“万能 kernel”，结果在自定义 backend 上得到语义不完整的实现。

## 下一章

现在你已经看到总机怎么根据 `DispatchKeySet` 选 kernel、怎么 redispatch、怎么用 fallback 兜底。但总机只负责“选到 CPU 这个部门”。CPU 部门内部还有更细的分机：AVX2、AVX512、SVE、VSX……这些不是 `Dispatcher` 选的，而是 `DispatchStub` 在运行时根据 CPU 能力挑的。下一章 [DispatchStub](04_dispatchstub.md) 会接着讲：当总机把电话转到 CPU 之后，CPU 内部怎么再选一次最快的那台分机。