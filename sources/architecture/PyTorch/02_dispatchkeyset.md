# Chapter 2: DispatchKeySet

## 一行代码背后的三个问题

看这行代码：

```python
y = x.relu()
```

如果 `x` 是一个带 `requires_grad=True` 的 CUDA 张量，这行代码实际上可能触发不止一个内核。先有人检查 view 和版本计数，再有人记录 autograd 图，最后才轮到真正的 CUDA kernel 做逐元素比较。如果你在 `torch.no_grad()` 里，第二步会被跳过；如果你在 `torch.compile` 里，中间还会插进来 FakeTensor 和 Functionalize 的 handler。

那么问题来了：**是谁在决定"先叫谁、后叫谁、谁可以跳过"？**

答案不在 `Tensor` 的数据里，也不在 `relu` 的实现里，而在一个你可能从没注意过的 64 位整数上——`DispatchKeySet`。每一个 `TensorImpl` 都随身带着它，就像快递面单。第 1 章我们说过 [Tensor](01_tensor.md) 是分层叠起来的，这一章我们就专门看最上面那层标签纸。

先垫一句：**`DispatchKeySet` 不是"这个张量是什么类型"，而是"这个张量希望被哪些人处理、按什么顺序处理"。**

## 面单上的标签不是一个，是一叠

你以为一张面单只有一个目的地。实际上一张面单可以同时贴「冷链」「易碎」「加急」三张标签，分拣中心从优先级最高的那张开始看。

`DispatchKeySet` 就是这样一叠标签。一个普通的 CUDA 训练张量，它的标签可能是：

- `AutogradCUDA` — "我是求导图的一部分，别绕过我"
- `ADInplaceOrView` — "如果有人要原地改我或者取我的 view，先过我这一关"
- `CUDA` — "我住在显存里，计算请找 GPU"

三个标签，一个 64 位整数。

这就是 `DispatchKeySet` 名字里 "Set" 的意思：它不是单个 `DispatchKey`，而是一个**集合**。`DispatchKey` 是"标签的种类"，`DispatchKeySet` 是"这一张面单上贴了哪几张"。

## 为什么不给每个 key 一个 bit

最直觉的做法是：`DispatchKey::CPU` 占第 1 位，`DispatchKey::CUDA` 占第 2 位，`DispatchKey::SparseCPU` 占第 3 位……一位一个 key，简单直接。

PyTorch 一开始也想这么干，然后撞上了一面墙。`c10/core/DispatchKeySet.h:87` 附近的注释把这个墙写得很清楚：

> The problem is that total number of keys grows quadratically with [#backends] x [#functionalities]

翻成人话：后端有 12 个（CPU、CUDA、XLA、MPS、XPU、HIP、MTIA、HPU、PrivateUse1……），功能有 5 类（Dense、Sparse、SparseCsr、Quantized、Autograd）。但用户真正想要的是两者的**组合**——`SparseCUDA`、`QuantizedCPU`、`AutogradXLA`……12 × 5 = 60 个 key，再加上 functorch、nested tensor、functionalize 这些不带后端的纯功能 key，64 位立刻不够用。

所以 PyTorch 把 64 位劈成两段：

```text
高位                                                          低位
┌──────── 功能位：有序，高位优先 ────────┬──── 后端位：无序 ────┐
│ Autograd │ ADInplaceOrView │ ... │ Dense │ CPUBit │ CUDABit │ ... │
└────────────────────────────────────────┴──────────────────────┘
```

- **功能位**（功能 = "怎么处理"）：`Dense`、`Sparse`、`Quantized`、`AutogradFunctionality`……这些是**有序**的，位置越高优先级越高。
- **后端位**（后端 = "送到哪儿"）：`CPUBit`、`CUDABit`、`XLAGit`……这些是**无序**的，就像"北京""上海"之间没有谁优先。

于是 `DispatchKey::CUDA` 这个组合键，在位集里并不是一个 bit，而是**两个 bit 同时亮起**：`Dense` 功能位 + `CUDABit` 后端位。真正的运行时 key 是这两段的笛卡尔积里的一格。

这个设计把 64 位的容量从"60 多个 key"变成了"12 个后端 × 50 个功能"的可行压缩。代价是：**任何问"这个 key 在不在"的代码，都必须理解组合语义**。

## 拆开那个 64 位整数

`DispatchKeySet` 的核心只有一个成员，`repr_`，一个 `uint64_t`。`c10/core/DispatchKeySet.h:65` 那句注释说得很直白：

> The internal representation is as a 64-bit bit set (this means only 64 tensor type ids are supported).

构造函数 `DispatchKeySet(DispatchKey k)` 做的工作，就是把一个枚举值翻译成 bit。它有三个分支（`c10/core/DispatchKeySet.h:206`）。

**分支一：`Undefined`。** 直接给 0。这就是第 1 章里"未定义张量"在分派层面的样子——一张空面单，没有任何标签。

**分支二：纯功能键**（`k <= EndOfFunctionalityKeys`）。

```cpp
uint64_t functionality_val = 1ULL
    << (num_backends + static_cast<uint8_t>(k) - 1);
repr_ = functionality_val;
```

注意 `+ num_backends`：功能位是被抬到后端位**之上**的。减 1 是因为 `Undefined` 占了 0 号位置但不出现在位集里，所以 `Dense` 得落在最低的那一个功能位上。

**分支三：运行时组合键**（`k <= EndOfRuntimeBackendKeys`）。这里才是关键：

```cpp
auto functionality_k = toFunctionalityKey(k);   // 例如 CPU -> Dense
uint64_t functionality_val = 1ULL << (num_backends + uint8_t(functionality_k) - 1);

auto backend_k = toBackendComponent(k);          // 例如 CPU -> CPUBit
uint64_t backend_val = backend_k == BackendComponent::InvalidBit
    ? 0 : 1ULL << (uint8_t(backend_k) - 1);

repr_ = functionality_val + backend_val;
```

（`c10/core/DispatchKeySet.h:219` 和 `:238` 附近）

这就是"一个组合键点亮两个 bit"的实现。`DispatchKey::CPU` 走进去，`Dense` 位和 `CPUBit` 位同时亮起；`DispatchKey::SparseCUDA` 走进去，`Sparse` 位和 `CUDABit` 位同时亮起。

所以 `DispatchKeySet(DispatchKey::CPU).has(DispatchKey::CPU)` 为真，而且 `.has(DispatchKey::Dense)` 和 `.has(DispatchKey::CPUBit)` **也都为真**。注释里那段例子（`c10/core/DispatchKeySet.h:109`）就是在强调这一点：位集里同时含有"组合后的成品"和"拼装它的零件"。

## 集合运算：并、交、和那个奇怪的减号

`repr_` 是一个整数，所以集合运算就是位运算。这三个都是 `constexpr`，编译器能直接算出来：

```cpp
constexpr DispatchKeySet operator|(DispatchKeySet other) const {
  return DispatchKeySet(repr_ | other.repr_);
}
constexpr DispatchKeySet operator&(DispatchKeySet other) const {
  return DispatchKeySet(repr_ & other.repr_);
}
```

（`c10/core/DispatchKeySet.h:315` 和 `:319` 附近）

并集用于**合并多个输入张量的标签**。`relu(x, y)` 里 `x` 在 CUDA、`y` 在 CPU，分派器要把两边的 keyset 并起来才知道该找谁。交集用于**筛选**，比如"这个张量是否同时满足某几个条件"。

然后是那个必须单独讲一嘴的减号：

```cpp
// Compute the set difference self - other,
// but ONLY for the functionality keys.
constexpr DispatchKeySet operator-(DispatchKeySet other) const {
  return DispatchKeySet(repr_ & (full_backend_mask | ~other.repr_));
}
```

（`c10/core/DispatchKeySet.h:327` 附近）

看 `full_backend_mask | ...` 那一项。它的意思是：**不管你想减掉什么，后端位永远保留。**

用面单的比喻：你可以撕掉「加急」这张标签，但你撕不掉「北京」这个目的地。因为目的地不是"处理方式"，而是这张面单**本身**的属性。一个 CPU 张量减去 `CPU` 键之后，它不会变成"没有后端的张量"——它仍然住在 CPU 上。

代码里这条规则有个正式名字，注释里链接到了 `Note [Removing keys from DispatchKeySet Only Affects Functionality Keys]`。它的实际用途是：**redispatch**。一个 autograd 内核处理完之后，要把 `AutogradCUDA` 这张标签撕掉、把控制权交还给 `CUDA` 后端，就写 `dispatch_key_set - DispatchKeySet(DispatchKey::AutogradCUDA)`。

## 分派现场：谁先拿到包裹

现在把镜头拉近到一次真实调用。`relu` 的调用链大致长这样：

```mermaid
sequenceDiagram
    participant U as User
    participant D as Dispatcher
    participant A as Autograd
    participant C as CPU
    U->>D: Call relu with one tensor argument
    D->>D: Union the keysets of every input
    D->>A: Route to the highest priority key
    A->>D: Redispatch with that key removed
    D->>C: Route to the remaining backend key
    C->>U: Return the computed tensor
```

四步，每一步都只和那些 bit 打交道：

1. **取并集**：把 `relu` 的所有输入张量的 `repr_` 或起来，得到一个"这次调用涉及的全部标签"。
2. **找最高位**：在结果里找**最高的那一个 1 位**。因为功能位在高位，最高的 1 位必然是一张功能标签，它就是这个调用的优先级最高处理者。具体方法在 `DispatchKeySet` 里有专门的接口（`highestPriorityTypeId`，实现的行号「待核」）。
3. **查表**：拿着这个 `DispatchKey` 去该算子的运行时表里查一格，直接拿到 `KernelFunction`。
4. **可能重来**：如果拿到的是 autograd 内核，它做完记录工作之后会调用 `redispatch`，把刚才那张标签减掉，再走一遍 2、3 步。这就是减号存在的理由。

第 2 步"找最高位"是整条链上唯一有点反直觉的地方。它没有排序、没有比较、没有遍历——就是一次 `std::countl_zero` 之类的位运算。这也是为什么功能位的**顺序**必须写死在枚举里：优先级不是运行期配置，而是编译期的位序。

`aten/src/ATen/core/dispatch/Dispatcher.h` 里 `redispatch` 的注释（行号「待核」）特别强调了一句：这个版本把传入的 keyset **原样当作分派依据**，不会再帮你把最高位掩掉。所以调用方必须自己负责那次减法。

## 你其实每天都在改 keyset

`DispatchKeySet` 不是只有 C++ 才会碰。你写的每一行 `with torch.no_grad():` 都在动它。

机制是这样的：除了每个张量自己带的 keyset，还有一个**线程局部的 keyset**（TLS）。分派的时候，两者的并集会参与计算。`torch.no_grad()` 并没有修改任何张量的数据，它只是往 TLS 里加了一张 `Autograd` 标签的"反向"——让 autograd 那一位在合并时被压下去。

同样的机制还出现在别的角落。比如 `torch/distributed/__init__.py` 里的 `breakpoint` 函数（行号「待核」），在调用集合通信 `barrier` 之前做了这么两件事：

```python
guard = torch._C._DisableTorchDispatch()
torch._C._set_meta_in_tls_dispatch_include(False)
try:
    barrier()
finally:
    ...
```

`_DisableTorchDispatch` 就是在 TLS 里塞一张"别让 Python 侧的 handler 接单"的标签，`_meta_in_tls_dispatch_include` 则控制 Meta 键要不要参与合并。之所以要这么绕，是因为调试器希望 `barrier` 走真实后端，而不是被用户的 `__torch_dispatch__` 拦截。

这套设计的好处是：**改行为的成本是一次 TLS 写入，而不是遍历并修改每一个张量。** 坏处是：同一个张量在不同线程、不同 `with` 块里，行为可以完全不同。调试 `torch.compile` 时那种"这段代码单独跑没事、放进 `no_grad` 里就炸"的现象，很多都源于此。

## 设计取舍

**为什么是 64 位定长，而不是变长容器？**

因为 `DispatchKeySet` 需要被 `TensorImpl` 内联持有、被按值传递、被塞进 TLS、被频繁位运算。`std::vector<DispatchKey>` 每次拷贝都要分配内存，一次 `relu` 光传参就得 malloc 几十次。用 `uint64_t` 的话，整个 keyset 就是一个寄存器能装下的值，传给内核是零成本。

代价写在 `c10/core/DispatchKeySet.h:36` 的 `static_assert` 里：

```cpp
static_assert(c10::num_runtime_entries < 65536,
    "The dispatcher currently only supports up to 2^16 runtime entries");
```

运行时表项数被硬性限制在 65536 以内（因为 `FunctionalityOffsetAndMask` 的 `offset` 是 `uint16_t`），而 64 位位集本身也意味着功能位数有上限。想加新 key 的人必须先去 enum 中间腾地方。

**为什么功能位和后端位要分两段，而不是直接一个 key 一个 bit？**

因为 12 × 5 的笛卡尔积装不进 64 位。分成两段后，同一个后端的所有功能共享同一个后端 bit，同一个功能的所有后端共享同一个功能 bit，实际占用从 O(后端 × 功能) 降到 O(后端 + 功能)。

代价是所有"这个 key 在不在"的判断都变复杂了。`has_any` 里就有一段很长的 `TORCH_INTERNAL_ASSERT_DEBUG_ONLY`（`c10/core/DispatchKeySet.h:293` 附近），专门抓一种错误用法：拿一个"带后端的功能键"去 probe，因为 `AutogradCPU | CUDABit` 这种组合会产生你意想不到的匹配。这个断言只在 debug 构建里生效——release 构建下写错了不会报错，只会静默分派到错误的内核。

**为什么减号只清功能位？**

如果允许清后端位，就可能造出"没有任何后端"的张量。下游内核拿到它，既不知道数据在哪个设备上，也没法回退。PyTorch 选择让后端位成为不可变的身份，想换后端就得造一个新张量（`x.to("cpu")` 是一次真实的拷贝，不是撕标签）。

代价是 `redispatch` 的写法有点绕：你必须精确地只减那一个功能键，减多了会掉到 fallback，减少了会死循环。

**压力下的表现呢？**

位运算本身几乎免费（一两个 CPU 周期）。真正的成本在**查表之后**：如果某个 `(算子, DispatchKey)` 组合没有注册内核，分派器不会立刻报错，而是去爬一条 fallback 链。注册的 fallback 越多，一次 miss 就越慢。这也是为什么 PyTorch 对"给所有 key 注册通用 fallback"这件事一直很克制。

## 面试视角

**Q1：为什么 PyTorch 不把每个 `DispatchKey` 直接映射成 `DispatchKeySet` 里的一个 bit？**

答题骨架：先说功能 × 后端的笛卡尔积会让 key 数量按乘积增长（12 后端 × 5 功能就已经 60 个），再说 PyTorch 把 64 位切成"高位的功能段 + 低位的后端段"，一个运行时 key 点亮两个 bit。然后指出代价：任何 `has` 判断都要理解组合语义，`has_any` 甚至要在 debug 构建里加断言防止误用。最后收边界：如果未来后端数量爆炸，这个压缩也会失效。

常见错误答案："因为 64 位够用。"——这是把结论当原因。64 位恰恰是**不够**直接映射才被迫做压缩的。

**Q2：一个 CUDA 训练张量做 `relu`，autograd 和 CUDA kernel 谁先执行？为什么？**

答题骨架：先讲分派器把所有输入张量的 keyset 并起来，再取其中**最高的一个 1 位**——因为功能位被放在高位，而 `Autograd` 系列的枚举值高于 `Dense`，所以 autograd 先拿到。然后讲 autograd 内核做完记录后调用 `redispatch`，用 `keyset - DispatchKeySet(AutogradCUDA)` 剥掉自己这张标签，控制权才落到 CUDA 内核。最后收边界：`torch.no_grad()` 不改变张量，它改的是 TLS 里的 keyset，让合并结果里 autograd 那一位被压掉。

常见错误答案："`requires_grad=True` 会触发一次额外的 Python 回调。"——不，eager 模式下这是纯 C++ 的位运算加查表，没有 Python 参与。

**Q3：`DispatchKeySet` 的 `operator-` 为什么只清功能位？如果我想把一个 CUDA 张量变到 CPU，该怎么做？**

答题骨架：先指出实现里 `full_backend_mask | ~other.repr_` 那一项保证了后端位永远保留，理由是后端是张量的身份而非处理方式，清掉会产生"无家可归"的张量。再说想换设备必须造新张量，`to("cpu")` 是一次真实的数据搬运。最后收边界：正因为后端不可清，`redispatch` 必须精确地只减一个功能键，减错了要么掉 fallback 要么死循环。

常见错误答案："用 `x - DispatchKeySet(DispatchKey::CUDA)` 把 CUDA 键去掉就变成 CPU 张量了。"——数据还在显存里，去掉标签只会让分派器找不到内核。

**Q4：TLS 里的 dispatch key 是干什么的？`torch.no_grad()` 会修改张量吗？**

答题骨架：先说分派时会合并"张量自带的 keyset"和"线程局部的 keyset"，所以改行为不必遍历所有张量。再说 `no_grad` 就是在 TLS 层面压掉 autograd 那一位，张量的 `repr_` 一个字节都没变。然后举 `torch/distributed/__init__.py` 里 `_DisableTorchDispatch` 的例子，说明这套机制也用于让调试代码绕开用户的 `__torch_dispatch__`。最后收边界：TLS 是线程局部的，跨线程行为可能不一致。

常见错误答案："`no_grad` 会把张量的 `requires_grad` 改成 `False`。"——不会，`requires_grad` 是 `TensorImpl` 上的独立字段，`no_grad` 只影响分派。

**Q5：如果 PyTorch 要支持第 65 个运行时 key，会发生什么？**

答题骨架：先说 `repr_` 是 `uint64_t`，功能位加后端位共享这 64 位，直接加会溢出。再说即使位集塞得下，`FunctionalityOffsetAndMask` 的 `offset` 是 `uint16_t`，`num_runtime_entries` 有 65536 的硬上限（`c10/core/DispatchKeySet.h:36` 的 `static_assert`）。然后指出真正的麻烦在于功能位的**顺序**：新 key 插在 enum 中间会改变所有已有 key 的相对优先级。最后收边界：所以 PyTorch 加 key 时非常保守，通常优先复用已有 key 或走 fallback。

常见错误答案："改一下 `uint64_t` 为 `__int128` 就行了。"——位宽只是第一层，有序语义和表索引宽度才是更难的部分。

## 下一章

现在你知道面单上贴了什么、优先级怎么定、减号为什么只清功能位。但还有一个关键角色没登场：**是谁拿着面单去查那张表？**

`DispatchKeySet` 只是数据，它自己不会分派。真正做"取并集 → 找最高位 → 查表 → 调内核 → 必要时重来"这套流程的，是 `Dispatcher`——一个全局单例，维护着所有算子的运行时表，还要处理并发注册、fallback 链和 Python 侧的 `__torch_dispatch__` 拦截。

下一章 [Dispatcher](03_dispatcher.md)，我们去看那张表长什么样。