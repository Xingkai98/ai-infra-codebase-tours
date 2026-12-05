# Chapter 4: DispatchStub

## 同一行 relu，为什么在两台机器上跑得不一样快

设想你把同一份 PyTorch wheel 装到两台机器上：一台是 2015 年的老 Xeon，只支持 SSE；另一台是 2023 年的新 Xeon，支持 AVX-512。同一份二进制、同一行 `y = x.relu()`，第二台机器上快好几倍。

如果 `relu` 的 CPU kernel 在编译时就被写死成一个函数，这件事不可能发生。

第 3 章我们讲过 [Dispatcher](03_dispatcher.md) 怎么根据 [DispatchKeySet](02_dispatchkeyset.md) 把一次调用转给「CPU 部门」或「CUDA 部门」。但这里有个粒度问题：Dispatcher 面单上写的 key 是 `CPU`，它只知道「这是一个 CPU 张量」，**不知道这颗 CPU 到底支持 AVX2 还是 AVX-512**。CPU 这个 key 在编译期就定死了，而「这台机器有没有 AVX-512」是运行时才知道的事实。

所以 CPU kernel 内部必须再分一次发。这一层分发就是 `DispatchStub`。

先垫一句：**`DispatchStub` 像餐厅后厨的领班。菜单上只有一道「宫保鸡丁」，但后厨有燃气灶、电磁炉、柴火灶三套灶具。领班不换菜，只根据今天厨房里哪套灶最快，把同一份配菜交给对应的灶。**

## 为什么不能把指令集塞进 DispatchKey

你可能会想：既然 Dispatcher 已经能按 key 分发，为什么不加几个 key，叫 `CPU_AVX2`、`CPU_AVX512`？

答案在 [DispatchKeySet](02_dispatchkeyset.md) 的内部表示里：key 被压进一个 64 位整数，每个 key 占一位。Dispatcher 的 key 空间已经被 backend × functionality 的笛卡尔积吃得很紧。如果再按「每个 backend × 每种指令集」展开，位数会爆炸。更关键的是，**指令集是运行时属性，不是张量的属性**：一个 CPU 张量在编译期不知道自己会落在哪颗 CPU 上，它的 `DispatchKeySet` 里也没法提前写「我是 AVX-512 张量」。

真正合适的位置是「算子实现内部」：同一个 `relu` 算子，对 CPU 这个 key 只注册一个入口函数，入口函数里再根据 CPU 能力挑具体的 kernel。这正是 `DispatchStub` 干的事。

`aten/src/ATen/native/DispatchStub.h:61` 处定义的 `CPUCapability` 枚举就是这套二级 key：

```cpp
enum class CPUCapability {
  DEFAULT = 0,
  AVX2 = 1,
  AVX512 = 2,
  NUM_OPTIONS
};
```

上面是 x86 分支的取值；ARM 上会换成 `SVE128`/`SVE256`，Power 上换成 `VSX`，s390x 上换成 `ZVECTOR`，见 `aten/src/ATen/native/DispatchStub.h:61-75`。

## 三段式：声明、定义、注册

`DispatchStub` 的用法被三个宏切成三段，像一张「存根—实体—柜台」的登记流程。

第一段，在头文件里声明一个 stub：

```cpp
using elu_fn = void(*)(TensorIteratorBase&, const Scalar&, const Scalar&, const Scalar&);
DECLARE_DISPATCH(elu_fn, elu_stub);
```

`DECLARE_DISPATCH` 展开后是一个继承自 `DispatchStub<fn, 自己>` 的空结构体，再 `extern` 出一个全局实例。它的作用是让其他 `.cpp` 知道「有这么一张登记表叫 `elu_stub`」。

第二段，在某个 `.cpp` 里给它一块实体内存：

```cpp
DEFINE_DISPATCH(elu_stub);
```

展开就是 `struct elu_stub_DECLARE_DISPATCH_type elu_stub;`——把声明变成定义，让链接器有东西可以指。

第三段，在每个具体 kernel 文件里登记函数指针：

```cpp
REGISTER_DISPATCH(elu_stub, &elu_kernel);
```

这会在静态初始化时把 `&elu_kernel` 写进 `elu_stub` 的某个槽位。CPU 版本走 `REGISTER_ARCH_DISPATCH`，CUDA 版本走 `REGISTER_CUDA_DISPATCH`，每个宏对应一个设备槽。

`aten/src/ATen/native/Activation.cpp` 里能一口气看到二十多个 `DEFINE_DISPATCH`，比如 `DEFINE_DISPATCH(elu_stub);`、`DEFINE_DISPATCH(threshold_stub);`——每个激活函数一张登记表。

## 调用时发生了什么

真正调用时，代码只写一行：

```cpp
elu_stub(device_type(), *this, alpha, scale, input_scale);
```

`elu_stub` 是那个全局结构体实例，`operator()` 被调用，第一个参数是设备类型，后面是算子参数。**关键就在这个 `operator()` 里。**

它先走一条针对 CPU 的快路径。`aten/src/ATen/native/DispatchStub.h:240` 附近的注释说得很直白：CPU 是唯一一个 kernel 在运行时才确定、并惰性缓存在 `cpu_dispatch_ptr` 里的设备；其他设备的指针在注册时就写死了。所以快路径只做一件事：

```cpp
if (device_type == c10::DeviceType::CPU) {
  if (void* fptr = impl.cpu_dispatch_ptr.load(std::memory_order_relaxed)) {
    return reinterpret_cast<FnPtr>(fptr);
  }
}
```

这是一次 relaxed 原子读。如果读到非空，说明之前已经选过 kernel，直接拿去调用。`cpu_dispatch_ptr` 是「写一次、之后只读」的缓存，值一旦非空就永远指向静态代码，所以 relaxed 就够——见 `aten/src/ATen/native/DispatchStub.h:212` 的成员声明。**热路径上没有任何锁、没有分支预测失败、没有系统调用。**

如果缓存是空的（第一次调用），或者设备根本不是 CPU，就落到慢路径 `impl.get_call_ptr(...)`（声明在 `aten/src/ATen/native/DispatchStub.h:104` 的 `try_get_call_ptr` 是同一套参数的无异常版本）。慢路径负责查表、挑 kernel、写缓存、并在找不到时报错。

把它画成时序图：

```mermaid
sequenceDiagram
    participant C as Caller
    participant S as DispatchStub
    participant P as Cache
    participant I as Impl
    participant K as Kernel

    C->>S: call with device type and arguments
    S->>P: relaxed load of cached pointer
    alt pointer already cached
        P-->>S: return kernel address
    else first call or non cpu device
        S->>I: get call pointer on slow path
        I->>I: choose best cpu capability
        I-->>S: return kernel address
        S->>P: store kernel address once
    end
    S->>K: indirect call through function pointer
    K-->>C: return result
```

注意图里只有一个间接调用：`S->K`。这是 `DispatchStub` 的全部运行时开销——一次原子读 + 一次函数指针调用。

## 慢路径里到底挑了什么

慢路径的核心是 `DispatchStubImpl::choose_cpu_impl`。它按「从快到慢」的顺序试：先看 `AVX512` 槽有没有注册，有就用；没有再试 `AVX2`；再没有就用 `DEFAULT`。这套优先级顺序由 `CPUCapability` 的枚举值和构建时的 `HAVE_*_CPU_DEFINITION` 宏共同决定。

这里有一个容易被忽略的点：**「注册了什么」和「这台机器支持什么」是两件事。** 一份官方 wheel 通常会把 `DEFAULT`、`AVX2`、`AVX512` 三份 kernel 都编进去（用不同 `-mavx2`、`-mavx512f` 编译），但运行时只挑机器真正支持的最高一档。`get_cpu_capability()` 会去问 cpuinfo。如果 wheel 只为 `DEFAULT` 编了 kernel（比如某些嵌入式构建），那慢路径就直接落到 `DEFAULT`，不会因为机器支持 AVX-512 就去调一个不存在的函数。

`DEFAULT` 槽永远是最后的安全网。`REGISTER_NO_CPU_DISPATCH` 这个宏会一次性把 `DEFAULT`、`AVX2`、`AVX512` 全部注册成 `nullptr`，表示「这个 stub 在 CPU 上没有实现」。调用时会命中 `ErrorType::MissingDeviceKernel`，而不是空指针崩溃。

## 为什么 GPU 不需要这套东西

对比一下就很清楚。CUDA 的 kernel 在注册时就用 `set_cuda_dispatch_ptr` 直接写进 `cuda_dispatch_ptr`（`aten/src/ATen/native/DispatchStub.h` 里 `DispatchStub` 的 `set_cuda_dispatch_ptr` 方法）。为什么 GPU 不需要「运行时挑最快版本」？

因为在同一个进程里，你只会用到一个 GPU 后端：要么 CUDA，要么 ROCm，要么没有。GPU 的「能力」也是由驱动在启动时固定的，同一个 wheel 不会在一张 A100 和一张 V100 上跑出两种指令集路径——至少 PyTorch 的 `DispatchStub` 层不负责这件事（cuDNN/cuBLAS 内部会自己做，但那是它们的事）。CPU 不一样：**同一个 Linux 进程可能跑在任何一代 x86 上，而发行版要发一份通用 wheel。** 这个「一份二进制、多种微架构」的矛盾只能靠运行时选择解决。

`DispatchStub` 里除了 CPU 还留着 CUDA、HIP、MPS、MTIA、XPU、HPU、PrivateUse1 的槽位，但它们都只是「注册时写死、调用时直接读」的普通指针，没有 CPU 那条 lazy 缓存路径。`DispatchStub.h` 顶部的注释明确说了：如果你要加新设备，就在 `DispatchStubImpl` 里加一个 `dispatch_ptr` 成员，再更新 `get_call_ptr` 的 switch。

## 设计取舍

**为什么不用虚函数或 std::function？** 因为每个 stub 都是一个全局静态对象，而且算子调用频率极高。虚函数需要一次 vtable 解引用，`std::function` 可能带堆分配或至少一次间接跳转；模板化的 `DispatchStub<FnPtr, Tag>` 把类型信息在编译期就消掉，运行时只剩一个裸函数指针。代价是每个 stub 都要单独实例化一份 `operator()`，代码体积随 stub 数量线性增长——`DispatchStub.h` 顶部的注释专门提到这一点，这也是为什么把非模板部分拆进 `DispatchStubImpl` 来抑制膨胀。

**为什么 `cpu_dispatch_ptr` 用 `std::atomic` 而其他设备用裸指针？** CPU 的指针是「第一次调用时才写」的，可能发生在多线程的第一次前向里；两个线程同时首次调用同一个 stub，必须保证只有一个写、另一个看到完整值。其他设备的指针在静态初始化阶段就写完了，之后只读，裸指针足够。这里用的是 `memory_order_relaxed` 而不是 `seq_cst`：写入的值是指向静态代码的地址，读者不需要和别的内存操作建立顺序，只需要保证「要么看到空、要么看到完整地址」，relaxed 原子性就够。

**代价是什么？** 三件事。第一，宏污染：`DECLARE_DISPATCH`、`DEFINE_DISPATCH`、`REGISTER_*_DISPATCH` 是一整套必须配套使用的宏，写错一个就链接失败，而且报错信息不友好。第二，每个 stub 是一个全局对象，有静态初始化顺序问题，这也是为什么 `DispatchStub` 禁止拷贝、禁止移动。第三，`DispatchStub.h` 里的 `TODO` 写得很诚实：「CPU instruction set selection should be folded into whatever the main dispatch mechanism is」——这套机制是历史遗留的旁路，理想情况下它应该并进 [Dispatcher](03_dispatcher.md) 里，但那样会让 Dispatcher 的 key 空间承担运行时属性，不划算。

**负载下会怎样？** 热路径是一次 relaxed 原子读 + 一次间接调用，没有锁、没有分配、没有 syscall。多线程下所有线程读同一个 `cpu_dispatch_ptr`，缓存行会处于 shared 状态，不会因为「读」而互相弹缓存。真正的成本在第一次调用：慢路径要查表、可能触发 cpuinfo 初始化，但这是一次性的。如果有很多不同的 stub 在启动时被并发首次调用，会有短暂的原子写竞争，但每个 stub 只写一次，之后彻底安静。

## 面试视角

**Q1：`DispatchStub` 和 `Dispatcher` 有什么区别？为什么不合并？**

答题骨架：先说 Dispatcher 按 `DispatchKeySet` 在「backend + functionality」层面分发，key 是编译期固定的 64 位集合（见 [DispatchKeySet](02_dispatchkeyset.md)）；再说 CPU 指令集是运行时属性，同一个 `CPU` key 下还要按 AVX2/AVX512 再挑一次，这就是 `DispatchStub`。合并的障碍是 key 空间：如果给每种指令集开一个 key，位数会随 backend × 指令集爆炸，而且张量本身不该携带「我跑在哪颗 CPU 上」的信息。常见错误答案：「`DispatchStub` 是 Dispatcher 的 CPU 版本」——它俩是两级分发，不是替代关系。

**Q2：`cpu_dispatch_ptr` 为什么可以用 relaxed 内存序？**

答题骨架：它是 write-once 缓存，写入的值是指向静态代码的地址，读者不需要和任何其他内存操作建立 happens-before；只需要保证「读到非空时读到的是完整指针」，relaxed 原子性足够。对比：如果写入的是一个需要构造的对象，就必须用 release/acquire 配对。常见错误答案：「因为它是 atomic 所以随便用 relaxed」——原子性不等于顺序性，relaxed 能用的前提是数据本身不可变、且不承担同步其他数据的职责。

**Q3：一个 CPU 上同时注册了 AVX2 和 AVX512 kernel，调用会选哪个？如果机器只支持 AVX2 呢？**

答题骨架：慢路径按 `CPUCapability` 的优先级从高到低试：AVX512 → AVX2 → DEFAULT；机器只支持 AVX2 时，AVX512 槽虽然有值但不会被选中，最终落到 AVX2。再补一句：如果构建时根本没编 AVX512 kernel，那个槽是空的，选择逻辑会自动跳过。常见错误答案：「按注册顺序选最后一个」——顺序由枚举优先级决定，不由注册顺序决定。

**Q4：为什么 `REGISTER_DISPATCH` 要在静态初始化阶段完成？如果漏了会怎样？**

答题骨架：`REGISTER_*_DISPATCH` 展开成一个静态对象，它的构造函数在 `main` 之前把函数指针写进对应槽位；漏注册时槽位是 `nullptr`，调用会命中 `ErrorType::MissingDeviceKernel` 而不是段错误，因为慢路径会检查。补充：这也是为什么 `DispatchStub` 禁止拷贝/移动——它被设计成全局单例，生命周期贯穿整个进程。常见错误答案：「漏注册会在编译期报错」——宏展开后语法合法，只有链接或运行时才暴露。

**Q5：如果两个线程同时首次调用同一个 stub，会发生什么？**

答题骨架：两个线程都读到 `cpu_dispatch_ptr` 为空，都进慢路径，都算出同一个 kernel 地址，然后都尝试写。因为是 atomic store，最终值一致；后写的覆盖先写的，但值相同，所以无害。这是一个「幂等竞争」，不需要额外加锁。代价是可能重复计算一次选择逻辑，但只在首次调用发生。常见错误答案：「需要加锁保护」——如果写入的值不依赖竞争结果，CAS 或锁都是过度设计。

## 下一章

到这里，一个算子从 Python 调用到真正 kernel 的路径已经完整了：`Tensor` 带着标签，`DispatchKeySet` 决定走哪个部门，`Dispatcher` 转接电话，`DispatchStub` 在 CPU 部门内部再挑一台最快的灶。但用户平时写的不是 `torch.relu`，而是 `nn.ReLU()`、`nn.Linear(...)`。这些「层」是怎么把参数、前向逻辑、设备迁移串起来的？下一章 [Module](05_module.md) 会回答。