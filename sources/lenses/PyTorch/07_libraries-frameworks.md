# 库与框架结构 — PyTorch

> Lens：`ch13-libraries-frameworks` · 模型 `deepseek-flash` · 2026-12-06
> 选读文件：22 个（c10/core/AllocatorConfig.cpp, c10/core/AllocatorConfig.h, c10/core/QEngine.h, torch/_library/__init__.py, torchgen/api/__init__.py, torchgen/static_runtime/__init__.py, torchgen/static_runtime/config.py, aten/src/ATen/core/BackendSelectFallbackKernel.cpp…）

## 1. Map every module into the library's own tiers

# PyTorch 片段库的模块依赖地图与分层

> 行数按输入片段估算；被截断的文件标“约”。`A -> B` 表示 `A` 直接 `#include` / `import` `B`。

## 依赖地图

| 模块 | 直接依赖 |
|---|---|
| `c10/core/AllocatorConfig.cpp` | 输入内：`c10/core/AllocatorConfig.h`；输入外：`c10/util/Exception.h`、`c10/util/env.h`、`<algorithm>`、`<array>`、`<bit>`、`<limits>` |
| `c10/core/AllocatorConfig.h` | 输入外：`c10/core/DeviceType.h`、`c10/util/Exception.h`、`<atomic>`、`<mutex>`、`<string>`、`<unordered_set>`、`<vector>` |
| `c10/core/QEngine.h` | 输入外：`c10/util/Exception.h`、`<cstdint>`、`<string>` |
| `torch/_library/__init__.py` | 输入外：`torch._library.autograd`、`torch._library.fake_impl`、`torch._library.simple_registry`、`torch._library.utils`、`torch._library.fake_class_registry`、`torch._library.triton` |
| `torchgen/api/__init__.py` | 无 |
| `torchgen/static_runtime/__init__.py` | 无 |
| `torchgen/static_runtime/config.py` | 输入外：`torchgen.model` |
| `aten/src/ATen/core/BackendSelectFallbackKernel.cpp` | 输入外：`torch/library.h` |
| `aten/src/ATen/core/MT19937RNGEngine.h` | 输入外：`c10/util/irange.h`、`<array>`、`<cmath>`、`<cstdint>` |
| `aten/src/ATen/core/MetaFallbackKernel.cpp` | 输入外：`ATen/core/dispatch/Dispatcher.h`、`c10/core/impl/PyInterpreter.h`、`torch/library.h` |
| `aten/src/ATen/core/PhiloxRNGEngine.h` | 输入外：`c10/macros/Macros.h`、`<array>`、`<cmath>`、`<cstdint>`，可选 `cuda.h`、`<math.h>` |
| `aten/src/ATen/core/PythonFallbackKernel.cpp` | 输入内：`aten/src/ATen/core/PythonFallbackKernel.h`；输入外：`c10/core/impl/TorchDispatchModeTLS.h`、`c10/core/impl/PythonDispatcherTLS.h`、`ATen/record_function.h` |
| `aten/src/ATen/core/PythonFallbackKernel.h` | 输入外：`ATen/core/TorchDispatchUtils.h` |
| `aten/src/ATen/core/VariableFallbackKernel.cpp` | 输入外：`ATen/core/dispatch/Dispatcher.h`、`ATen/core/VariableHooksInterface.h`、`torch/library.h` |
| `aten/src/ATen/core/boxing/BoxedKernel.h` | 输入内：`aten/src/ATen/core/boxing/OperatorKernel.h`；输入外：`c10/core/DispatchKeySet.h`、`c10/util/intrusive_ptr.h`；底部包含 `BoxedKernel_impl.h` |
| `aten/src/ATen/core/boxing/BoxedKernel_impl.h` | 无直接 include；由 `BoxedKernel.h` 包含 |
| `aten/src/ATen/core/boxing/KernelFunction.cpp` | 输入内：`aten/src/ATen/core/boxing/KernelFunction.h`；输入外：`ATen/core/dispatch/Dispatcher.h`、`<sstream>` |
| `aten/src/ATen/core/boxing/KernelFunction.h` | 输入内：`aten/src/ATen/core/boxing/BoxedKernel.h`；输入外：`ATen/core/ATen_fwd.h`、`ATen/core/stack.h`、`c10/core/DispatchKeySet.h`、`c10/util/TypeList.h`、`c10/util/intrusive_ptr.h`、`<atomic>`、`<memory>`、`<type_traits>`；底部包含 `KernelFunction_impl.h` |
| `aten/src/ATen/core/boxing/KernelFunction_impl.h` | 输入内：`aten/src/ATen/core/boxing/impl/WrapFunctionIntoRuntimeFunctor.h`；输入外：`WrapFunctionIntoFunctor.h`、`boxing.h`、`make_boxed_from_unboxed_functor.h`、`<type_traits>` |
| `aten/src/ATen/core/boxing/KernelFunction_test.cpp` | 输入内：`aten/src/ATen/core/boxing/KernelFunction.h`；输入外：`gtest`、`ATen/ATen.h`、`ATen/core/boxing/impl/test_helpers.h`、`ATen/core/op_registration/op_registration.h` |
| `aten/src/ATen/core/boxing/OperatorKernel.h` | 输入外：`c10/util/intrusive_ptr.h` |
| `aten/src/ATen/core/boxing/impl/WrapFunctionIntoRuntimeFunctor.h` | 输入外：`c10/util/TypeTraits.h` |

---

## Tier 1 — 扩展作者直接接触的入口：公共 API、配置查询和引擎选择

用户或后端扩展通常只 `include/import` 这些名字；它们定义契约，不负责内部装配。

`torch/_library/__init__.py`（6 行）是 PyTorch 自定义 op/library 的 Python 包门面，把 autograd、fake impl、registry、triton 相关工具集中导出。设计点：它只做 re-export/聚合，不把实现塞进入口，避免导入顺序和循环依赖变复杂。

`c10/core/QEngine.h`（52 行）定义 `QEngine` 枚举和 `toString`，让用户或后端选择量化算子引擎，例如 `FBGEMM`、`QNNPACK`、`ONEDNN`。设计点：枚举值显式写死并保持与 Python 侧 `get_qengine_id()` 同步，跨语言 ABI 才稳定。

`c10/core/AllocatorConfig.h`（约 300 行，输入片段截断）声明 `AcceleratorAllocatorConfig` 和 `ConfigTokenizer`，提供 allocator 配置键、环境变量字符串解析接口和一组静态 getter。用户或后端通过它读取 large segment、split size、expandable segments、pinned 策略等。设计点：单例 + 静态 getter + 可注册 device parser hook，让 CUDA/XPU 等后端共享通用配置，又保留后端扩展点。

列出本层文件：`ls torch/_library/__init__.py c10/core/QEngine.h c10/core/AllocatorConfig.h`

---

**Tier 2 — 内部运行时装配层：把公共配置和 dispatch key 接到真实执行路径。** 上一层是“名字”，这一层是“接线”：它在首次调用、注册 fallback 或包初始化时让名字生效。

`c10/core/AllocatorConfig.cpp`（约 344 行）实现 allocator 配置单例；首次 `instance()` 时读 `PYTORCH_CUDA_ALLOC_CONF`、`PYTORCH_HIP_ALLOC_CONF`、`PYTORCH_ALLOC_CONF`，按 `key:value` 列表解析并设置 large segment、max split、GC threshold、roundup、expandable、pinned 等。设计点：使用 construct-on-first-use 单例并固定解析顺序，避免静态初始化顺序问题，也保证 `large_segment_size_mb` 先被读取。

`aten/src/ATen/core/BackendSelectFallbackKernel.cpp`（5 行）为 `BackendSelect` dispatch key 注册 fallthrough fallback，让没有专门 `BackendSelect` kernel 的 op 继续走后续 key。设计点：用一行 fallthrough 表达“继续下一条路由”，而不是写一个空实现。

`aten/src/ATen/core/MetaFallbackKernel.cpp`（30 行）为 `Meta` key 注册 boxed fallback；当 Meta/fake tensor 没有 fake impl 或 Meta kernel 时抛出带指引的错误。设计点：错误信息直接引导用户补 fake impl，服务 `torch.compile`/`torch.export` 的调试体验。

`aten/src/ATen/core/PythonFallbackKernel.cpp`（约 190 行）实现 `Python`、`PythonDispatcher`、`PythonTLSSnapshot`、`PreDispatch` 的 fallback；处理 TorchDispatchMode、Python tensor subclass、TLS 快照和 redispatch。设计点：用线程局部 `tls_on_entry` 加 guard 保证进入 Python 前 dispatch 状态为空，避免重入时状态污染。

`aten/src/ATen/core/PythonFallbackKernel.h`（34 行）声明 `RestorePythonTLSSnapshot` 和 `MaybeSetTLSOnEntryGuard` 两个 RAII guard。设计点：把 TLS 的保存和恢复封装成 RAII，异常路径也能自动恢复。

`aten/src/ATen/core/VariableFallbackKernel.cpp`（约 100 行）给 `Autograd*` 和 `ADInplaceOrView` 注册 fallback；没有 autograd kernel 的自定义 op 会 fallthrough，或走 `VariableHooksInterface` 的“未实现”提示。设计点：mobile 构建用 fallthrough 省二进制和开销，非 mobile 才走 autograd fallback。

`torchgen/api/__init__.py`（0 行）是 `torchgen.api` 的空包标记，让生成器代码有命名空间。设计点：空文件也是有意的包边界，不在这里做副作用 import。

`torchgen/static_runtime/__init__.py`（0 行）是 `torchgen.static_runtime` 的空包标记。设计点：同上，保持包导入轻量。

列出本层文件：`ls c10/core/AllocatorConfig.cpp aten/src/ATen/core/BackendSelectFallbackKernel.cpp aten/src/ATen/core/MetaFallbackKernel.cpp aten/src/ATen/core/PythonFallbackKernel.cpp aten/src/ATen/core/PythonFallbackKernel.h aten/src/ATen/core/VariableFallbackKernel.cpp torchgen/api/__init__.py torchgen/static_runtime/__init__.py`

---

**Tier 3 — 无 I/O 的纯核心：dispatch 抽象、RNG 算法和代码生成配置，可被替代 runtime 或 fork 复用。** 上一层的 fallback 依赖这些核心类型；这里不读环境变量、不注册 key、不碰 Python，只提供调用约定和纯逻辑。

`aten/src/ATen/core/MT19937RNGEngine.h`（约 165 行）实现 Mersenne Twister `mt19937_engine` 和 POD state，供 PyTorch 随机数状态保存/恢复和 CPU RNG 使用。设计点：自己实现而不是直接用 `std::mt19937`，因为要匹配既有随机序列和跨平台行为。

`aten/src/ATen/core/PhiloxRNGEngine.h`（约 220 行）实现 Philox 4x32 counter-based RNG，支持 seed、subsequence、offset 和 host/device 调用约定。设计点：counter-based 随机流可以按线程或 block 并行切分，适合 GPU/多线程；固定轮数保留兼容性。

`aten/src/ATen/core/boxing/OperatorKernel.h`（30 行）定义 `OperatorKernel` 基类，所有可被 dispatcher 持有的 kernel functor 都继承它。设计点：继承 `intrusive_ptr_target`，让 kernel 实例用 c10 的侵入式引用计数管理生命周期。

`aten/src/ATen/core/boxing/BoxedKernel.h`（约 170 行）声明 `BoxedKernel`，保存 boxed kernel 函数指针和可选 functor，并提供 `makeFromFunction`、`makeFromFunctor`、`makeFallthrough` 等工厂。设计点：把“函数指针 + functor”打包成值对象，dispatcher 可以复制、比较，并快速判断 fallthrough。

`aten/src/ATen/core/boxing/BoxedKernel_impl.h`（约 105 行）是 `BoxedKernel` 的内联实现，真正执行 `callBoxed` 和模板工厂。设计点：头文件内联减少热路径跳转；`isFallthrough` 直接比较函数指针。

`aten/src/ATen/core/boxing/KernelFunction.h`（约 245 行）声明 `KernelFunction`、`KernelToken`、`SafeKernelFunction`，同时支持 boxed 和 unboxed、SymInt 与非 SymInt 调用。设计点：一个对象里保存多个函数指针，优先走 unboxed 快路径，箱式调用只在必要时兜底。

`aten/src/ATen/core/boxing/KernelFunction_impl.h`（约 300 行，输入片段截断）实现 `KernelFunction::call` 的核心逻辑；根据参数是否含 SymInt、是否有 sym/unboxed 函数指针，选择直接调用还是走 `BoxedKernelWrapper`。设计点：用模板和 `if constexpr` 把 boxing/unboxing 决策编译期展开，保持热路径低开销。

`aten/src/ATen/core/boxing/KernelFunction.cpp`（55 行）实现 `fallthrough_kernel`、`ambiguous_autogradother_kernel` 以及 `KernelFunction::dumpState` 和相等性调试。设计点：fallthrough 是 dispatcher 特殊短路的标记，如果真的执行到这里，说明注册方式错了，所以直接断言。

`aten/src/ATen/core/boxing/impl/WrapFunctionIntoRuntimeFunctor.h`（约 55 行）把任意 runtime functor、lambda 或函数指针包装成继承 `OperatorKernel` 的 functor。设计点：用 traits 推导返回值和参数列表，让 dispatcher 可以统一持有不同类型 callable。

`torchgen/static_runtime/config.py`（约 280 行，输入片段截断）为 static runtime 代码生成维护“手写 op 名单”和逐 op 测试参数覆盖；`is_hand_written` 判断某个 native function/view group 是否应特殊处理。设计点：把 op 名单和测试数据放在纯 Python 配置里，生成器不碰运行时状态，容易审查和扩展。

列出本层文件：`ls aten/src/ATen/core/MT19937RNGEngine.h aten/src/ATen/core/PhiloxRNGEngine.h aten/src/ATen/core/boxing/OperatorKernel.h aten/src/ATen/core/boxing/BoxedKernel.h aten/src/ATen/core/boxing/BoxedKernel_impl.h aten/src/ATen/core/boxing/KernelFunction.h aten/src/ATen/core/boxing/KernelFunction_impl.h aten/src/ATen/core/boxing/KernelFunction.cpp aten/src/ATen/core/boxing/impl/WrapFunctionIntoRuntimeFunctor.h torchgen/static_runtime/config.py`

---

**Tier 4 — 测试与外部依赖边界：验证 dispatch 行为，并标出库外输入。** 上一层是运行时要复用的核心，这一层不进入主链，而是用测试固定核心行为，并列出真正的外部契约。

`aten/src/ATen/core/boxing/KernelFunction_test.cpp`（约 320 行，输入片段截断）用 gtest 覆盖 boxed/unboxed、带返回值/无返回值/多返回值、in-place/out-of-place kernel 的调用。设计点：测试直接构造 fake kernel 和 dummy `OperatorHandle`，不依赖真实算子，能快速定位 boxing 层回归。

外部依赖边界包括：C++ 标准库（`<algorithm>`、`<array>`、`<atomic>`、`<bit>`、`<cmath>`、`<cstdint>`、`<limits>`、`<memory>`、`<mutex>`、`<sstream>`、`<string>`、`<type_traits>`、`<unordered_set>`、`<vector>`）；c10 工具（`c10/util/Exception.h`、`c10/util/env.h`、`c10/util/irange.h`、`c10/macros/Macros.h`、`c10/core/DispatchKeySet.h`、`c10/util/intrusive_ptr.h`、`c10/util/TypeList.h`、`c10/util/TypeTraits.h`、`c10/core/DeviceType.h`）；ATen 内部契约（`ATen/core/ATen_fwd.h`、`ATen/core/stack.h`、`ATen/core/dispatch/Dispatcher.h`、`ATen/core/VariableHooksInterface.h`、`ATen/record_function.h`、`c10/core/impl/TorchDispatchModeTLS.h`、`c10/core/impl/PythonDispatcherTLS.h`、`c10/core/impl/PyInterpreter.h`）；注册入口 `torch/library.h`；代码生成模型 `torchgen.model`；测试框架 `gtest`；可选 CUDA 头 `cuda.h`。设计点：这些不是输入里的实现模块，而是库必须遵守的外部契约。

列出本层测试文件：`ls aten/src/ATen/core/boxing/KernelFunction_test.cpp`；列出外部 include 边界：`grep -Rh '^#include' c10/core aten/src/ATen/core torch/_library torchgen | sort -u`

---

## 引擎点名

真正“调用进来就干活”的引擎在 dispatch 调用路径上，最值得先看两个模块：

1. `aten/src/ATen/core/boxing/KernelFunction_impl.h`：`KernelFunction::call` 在这里决定走 SymInt/unboxed 快路径还是退回 boxed 调用，是每次 kernel 调用的热路径。
2. `aten/src/ATen/core/boxing/BoxedKernel_impl.h`：`BoxedKernel::callBoxed` 在这里真正取出 functor 和函数指针并执行，是 fallback 和 boxed kernel 的兜底引擎。

配置侧也有一个“首次使用即解析”的引擎 `c10/core/AllocatorConfig.cpp` 的 `instance()/parseArgs()`，但按“请求/调用进来后执行”的主引擎来看，dispatch 的这两个模块更核心。

## 2. Open each module and find the data structure it bets on

下面按“先调用主路径，再配置/核心算法，最后其余叶子模块”的顺序走。这里的“控制流”指一次用户请求在主路径上怎样被分派、转交和推进，不是任意 `if/for`。

## **`KernelFunction` / `BoxedKernel`：一次算子调用最后怎么落到具体 kernel**

你在 Python 里调用 `torch.add` 或自定义算子时，dispatcher 先选出一个 kernel，最后会进到这套 boxing 结构把它叫起来。`unboxed` 表示参数已经按 C++ 类型拆好；`boxed` 表示参数装在 `Stack`/`IValue` 里，需要时再自动装箱/拆箱。它押注的数据结构是 `BoxedKernel` 里的 `intrusive_ptr<OperatorKernel> functor_` 加一个函数指针，以及 `KernelFunction` 里保存的 unboxed 函数指针。可以把它想成电话总机：不管内线还是外线打进来，最后都接到同一个分机。

```cpp
// File: aten/src/ATen/core/boxing/BoxedKernel_impl.h:35-58
inline void BoxedKernel::callBoxed(
    const OperatorHandle& opHandle,
    DispatchKeySet dispatchKeySet,
    Stack* stack) const {
  TORCH_INTERNAL_ASSERT_DEBUG_ONLY(
      boxed_kernel_func_ != nullptr,
      "Tried to call BoxedKernel::callBoxed() on an uninitialized BoxedKernel.");
  (*boxed_kernel_func_)(functor_.get(), opHandle, dispatchKeySet, stack);
}

template <BoxedKernel::BoxedKernelFunction* func>
inline BoxedKernel BoxedKernel::makeFromFunction() {
  return BoxedKernel(
      nullptr, // no functor_ object
      &make_boxed_function<func>);
}

inline BoxedKernel BoxedKernel::makeFallthrough() {
  return BoxedKernel(
      nullptr, // no functor_ object
      &fallthrough_kernel);
}
```

一句话：`callBoxed()` 就是取保存的函数指针并带上 `functor_` 调下去；`makeFallthrough()` 把“继续下一个 key”也编码成特殊函数指针。重点看 `KernelFunction_impl.h`、`BoxedKernel_impl.h`，辅助看 `OperatorKernel.h`。

## **`PythonFallbackKernel.cpp`：把算子调用交给 Python 世界**

上一张卡只解决“kernel 已经选出来后怎么调用”，这张卡解决“调用目标落在 Python 对象上时怎么转交”。当你使用 `__torch_dispatch__`、`TorchDispatchMode` 或带 Python 对象的 tensor 子类时，C++ dispatcher 会走到这个 fallback。它先看 TLS（线程本地存储，保存当前线程的 dispatch 状态）里有没有 mode；有就交给 mode 的 `PyInterpreter`，没有就找参数里第一个带 Python 对象的 Tensor 解释器。它押注的数据结构是 `thread_local std::optional<LocalDispatchKeySet>` 和 `PyInterpreter*`。这段代码还会把 Python key 从 keyset 里去掉后 redispatch，避免绕回自己。

```cpp
// File: aten/src/ATen/core/PythonFallbackKernel.cpp:38-78
void pythonFallback(const c10::OperatorHandle& op, c10::DispatchKeySet dispatch_keys, torch::jit::Stack* stack) {
  at::impl::MaybeSetTLSOnEntryGuard tls_guard;
  c10::impl::ExcludeDispatchKeyGuard exclude_guard(after_Python_keyset);

  const auto& schema = op.schema();
  const auto num_arguments = schema.arguments().size();

  const auto mode_stack_len = c10::impl::TorchDispatchModeTLS::stack_len();
  if (mode_stack_len > 0) {
    RECORD_FUNCTION("PythonDispatchMode", torch::jit::last(*stack, num_arguments));
    const auto& cur_torch_dispatch_mode_state = c10::impl::TorchDispatchModeTLS::get_stack_at(mode_stack_len - 1);
    cur_torch_dispatch_mode_state->pyinterpreter()->dispatch(op, stack);
    return;
  }

  RECORD_FUNCTION("PythonSubclass", torch::jit::last(*stack, num_arguments));

  bool tensors_with_python_key_present = false;
  c10::impl::PyInterpreter* interpreter = nullptr;
  for (const auto& ivalue : torch::jit::last(*stack, num_arguments)) {
    if (ivalue.isTensor()) {
      auto* t = ivalue.unsafeToTensorImpl();
      if (t->key_set().has(c10::DispatchKey::Python)) {
        tensors_with_python_key_present = true;
      }
      if (!interpreter && t->pyobj_slot()->load_pyobj()) {
        interpreter = c10::impl::getGlobalPyInterpreter();
      }
    }
```

一句话：先 mode 后 subclass，最后按 interpreter 走 Python dispatch 或去掉 Python key 后 redispatch。重点看 `PythonFallbackKernel.cpp`、`PythonFallbackKernel.h`。

## **`VariableFallbackKernel.cpp`：autograd 没实现时怎么继续**

上一张卡处理 Python 侧的转交，这张卡处理 autograd 侧的兜底。当自定义算子没有注册 autograd kernel、但 tensor 又带 Autograd key 时，dispatcher 会进这个 fallback。它的策略不是做自动微分，而是要么走 `VariableHooks` 的“未实现”提示，要么在没编译 autograd 的构建里直接 fallthrough 到后面的 key。它押注的数据结构是 `DispatchKey` 到 fallback 的注册表，以及 `VariableHooksInterface` 这个间接层。移动端为了省体积和性能，直接把 fallback 设成 fallthrough。

```cpp
// File: aten/src/ATen/core/VariableFallbackKernel.cpp:36-60
void autograd_fallback(
    const c10::OperatorHandle& op,
    c10::DispatchKeySet dispatch_keys,
    torch::jit::Stack* stack) {
  if (!at::impl::HasVariableHooks()) {
    op.redispatchBoxed(dispatch_keys & c10::after_autograd_keyset, stack);
    return;
  }
  at::impl::GetVariableHooks()->basic_autograd_not_implemented_fallback(
      op, dispatch_keys, stack);
}

#define AUTOGRAD_FALLBACK torch::CppFunction::makeFromBoxedFunction<&autograd_fallback>()
#endif

TORCH_LIBRARY_IMPL(_, AutogradOther, m) {
  m.fallback(AUTOGRAD_FALLBACK);
}

TORCH_LIBRARY_IMPL(_, AutogradCPU, m) {
  m.fallback(AUTOGRAD_FALLBACK);
}

TORCH_LIBRARY_IMPL(_, AutogradXPU, m) {
  m.fallback(AUTOGRAD_FALLBACK);
}
```

一句话：没有 autograd hooks 就 redispatch 到 `after_autograd_keyset`；有 hooks 就交给它报告未实现；多个 Autograd key 共用同一个 fallback。重点看 `VariableFallbackKernel.cpp` 和它引用的 `VariableHooksInterface.h`。

## **`AcceleratorAllocatorConfig`：启动时把环境变量变成 allocator 设置**

上一张卡是算子调用时的兜底，这张卡换成启动时的配置解析：用户设的环境变量怎么变成 allocator 的数值开关。你在启动 PyTorch 前设置 `PYTORCH_ALLOC_CONF` 这类环境变量时，最后会进到这个单例。它用 `ConfigTokenizer` 把 `key:value,key:[...]` 拆成字符串 token，再按 key 调用不同解析函数，填到 `large_segment_size_`、`max_split_size_`、`roundup_power2_divisions_` 等字段。它押注的数据结构是 `std::vector<std::string> config_`（token 列表）和一组配置字段；`roundup_power2_divisions_` 用 16 个桶对应 1MB 到 64GB 的 size 区间。可以把它想成“行李打包规则表”：先读规则，后面 allocator 每次分配都来查表。

```cpp
// File: c10/core/AllocatorConfig.cpp:260-300
  ConfigTokenizer tokenizer(env);

  for (size_t i = 0; i < tokenizer.size(); ++i) {
    const auto& key = tokenizer[i];
    if (key == "large_segment_size_mb") {
      i = parseLargeSegmentSize(tokenizer, i);
    }
  }
  max_non_split_rounding_size_ = large_segment_size_.load();

  bool max_round_threshold_set{false}, max_cached_size_set{false};
  for (size_t i = 0; i < tokenizer.size(); i++) {
    const auto& key = tokenizer[i];
    if (key == "large_segment_size_mb") {
      i = tokenizer.skipKey(i); // handled previously
    } else if (key == "max_split_size_mb") {
      i = parseMaxSplitSize(tokenizer, i);
    } else if (key == "max_non_split_rounding_mb") {
      i = parseMaxNonSplitRoundingSize(tokenizer, i);
    } else if (key == "garbage_collection_threshold") {
      i = parseGarbageCollectionThreshold(tokenizer, i);
    } else if (key == "roundup_power2_divisions") {
      i = parseRoundUpPower2Divisions(tokenizer, i);
    } else if (key == "expandable_segments") {
      i = parseExpandableSegments(tokenizer, i);
    } else if (key == "pinned_use_background_threads") {
      i = parsePinnedUseBackgroundThreads(tokenizer, i);
    } else if (key == "pinned_max_round_threshold_mb") {
      i = parsePinnedMaxRoundThreshold(tokenizer, i);
      max_round_threshold_set = true;
    } else if (key == "pinned_max_cached_size_mb") {
      i = parsePinnedMaxCachedSize(tokenizer, i);
      max_cached_size_set = true;
    } else {
      if (getConfigParserHook()) { /* ... */ }
      i = tokenizer.skipKey(i);
    }
    if (i + 1 < tokenizer.size()) {
      tokenizer.checkToken(++i, ",");
    }
  }
```

一句话：先单独读 `large_segment_size_mb`，再从左到右扫 token，用 key 分派到具体解析函数；未识别 key 留给设备 hook 校验。重点看 `AllocatorConfig.cpp`、`AllocatorConfig.h`。

## **`MT19937RNGEngine` / `PhiloxRNGEngine`：随机数发生器的状态机**

上一张卡把配置读进字段，这张卡进入无 I/O 的计算核心：随机数怎么在固定大小状态上滚动。`torch.rand` 这类操作最终要一个确定性、可保存/恢复的随机数状态。MT19937 押注在 `std::array<uint32_t, 624>` 的 624 个状态字上，每次取数先 twist 整块状态，再做 tempering；Philox 押注在 `UINT4 counter_`、`UINT4 output_`、`UINT2 key_` 上，用计数器分组生成 4 个 32 位数。它们都是“无 I/O 核心”：不决定请求怎么路由，只负责把种子/偏移变成随机位流。注意 MT19937 为了性能和分布兼容性没有直接用 `std::mt19937`。

```cpp
// File: aten/src/ATen/core/MT19937RNGEngine.h:126-150
  inline uint32_t operator()() {
    if (--(data_.left_) == 0) {
        next_state();
    }
    uint32_t y = *(data_.state_.data() + data_.next_++);
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= (y >> 18);

    return y;
  }

private:
  mt19937_data_pod data_;

  inline void init_with_uint32(uint64_t seed) {
    data_.seed_ = seed;
    data_.seeded_ = true;
    data_.state_[0] = seed & 0xffffffff;
    for (const auto j : c10::irange(1, MERSENNE_STATE_N)) {
      data_.state_[j] = (1812433253 * (data_.state_[j-1] ^ (data_.state_[j-1] >> 30)) + j);
    }
    data_.left_ = 1;
    data_.next_ = 0;
  }
```

一句话：`operator()` 从 state 数组取一个字并 temper；`next_state()` 每次刷新 624 个状态字；Philox 的 `single_round` 用 counter/key 做同类固定状态变换。重点看 `MT19937RNGEngine.h`、`PhiloxRNGEngine.h`。

## **其余模块：数据、配置、导入和叶子注册**

这些模块在本次“请求/调用路由”的意义上都不掌握控制流：要么是纯数据/枚举/导入/测试，要么只是 dispatcher 的叶子注册，不会决定一次算子调用怎样在多个阶段之间转交。

- `c10/core/QEngine.h`：量化引擎的 `enum class QEngine` 和 `toString()`，纯数据与字符串转换。
- `torch/_library/__init__.py`：自定义库辅助函数的导入面，本身不驱动调用。
- `torchgen/api/__init__.py`、`torchgen/static_runtime/__init__.py`：空包标记文件。
- `torchgen/static_runtime/config.py`：代码生成配置，押注在 `frozenset` 的 hand-written op 名单和测试参数覆盖表上；它只影响生成结果，不跑运行时请求。
- `aten/src/ATen/core/BackendSelectFallbackKernel.cpp`：一行 `makeFallthrough()` 注册，让 BackendSelect key 继续走下一个 key。
- `aten/src/ATen/core/MetaFallbackKernel.cpp`：Meta tensor 没有 fake impl/Meta kernel 时直接报错的叶子 fallback，不做路由。
- `aten/src/ATen/core/PythonFallbackKernel.h`：Python TLS 恢复/守卫的声明，支撑 Python fallback 那张卡。
- `aten/src/ATen/core/boxing/OperatorKernel.h`：kernel functor 的基类，只是可被 `intrusive_ptr` 管理的数据外壳。
- `aten/src/ATen/core/boxing/impl/WrapFunctionIntoRuntimeFunctor.h`：把 lambda/函数指针包成 `OperatorKernel` 的适配器，属于 boxing 支撑件。
- `aten/src/ATen/core/boxing/KernelFunction_test.cpp`：测试用的假 kernel 和断言，不是生产控制流。

## 3. Trace one real request through the modules

下面按给定文件内容计行号。我选择追踪**一次带 `DispatchKey::Python` 的自定义算子调用**：例如对 Tensor 子类或激活的 `TorchDispatchMode` 调用 `torch.ops.my::op(x)`。这是 PyTorch 库最核心的服务——**dispatcher 把算子分派到正确 kernel**；而 `PythonFallbackKernel` 是 C++ dispatcher 回到 Python `__torch_dispatch__` 的桥。最终返回的是写回 `torch::jit::Stack` 的 `IValue`（Tensor、标量等），不是逐字节拷贝 Tensor 存储。

---

## 1. 请求追踪

**1. 导入先把注册表和桥装好**  
导入 `torch._library` 时，Python 入口先把 autograd、fake impl、simple registry、Triton 辅助等模块挂进进程。它不处理这次请求，但后续自定义算子要能找到注册规则和 Python 桥。

```python
import torch._library.autograd
import torch._library.fake_impl
import torch._library.simple_registry
import torch._library.utils
from torch._library.fake_class_registry import register_fake_class
from torch._library.triton import capture_triton, triton_op, wrap_triton
```

`torch/_library/__init__.py` L1-L6 · Tier: Python import/entry  
说明：导入阶段完成“库能力装载”，真正的请求从下一步进入 C++ dispatcher。

**2. 请求进入 dispatcher 的 boxed 入口**  
导入完成后，Python 侧发起一次算子调用，跨进 C++ dispatcher 的 boxed 边界。boxed 表示参数已经打包成 `Stack`（`IValue` 的向量），`KernelFunction` 不需要知道具体 C++ 参数类型。

```cpp
inline void KernelFunction::callBoxed(
    const OperatorHandle& opHandle,
    DispatchKeySet dispatchKeySet,
    Stack* stack) const {
  boxed_kernel_func_.callBoxed(opHandle, dispatchKeySet, stack);
}
```

`aten/src/ATen/core/boxing/KernelFunction_impl.h` L92-L96 · Tier: C++ dispatcher/boxing  
说明：`KernelFunction` 把调用原样交给内部持有的 `BoxedKernel`。

**3. `BoxedKernel` 调用注册好的函数指针**  
这个入口不运行业务逻辑，它把调用交给真正持有函数指针的 `BoxedKernel`；函数指针可能指向普通 kernel，也可能指向 backend fallback。

```cpp
inline void BoxedKernel::callBoxed(
    const OperatorHandle& opHandle,
    DispatchKeySet dispatchKeySet,
    Stack* stack) const {
  TORCH_INTERNAL_ASSERT_DEBUG_ONLY(
      boxed_kernel_func_ != nullptr,
      "Tried to call BoxedKernel::callBoxed() on an uninitialized BoxedKernel.");
  (*boxed_kernel_func_)(functor_.get(), opHandle, dispatchKeySet, stack);
}
```

`aten/src/ATen/core/boxing/BoxedKernel_impl.h` L41-L48 · Tier: kernel storage/boxing  
说明：`boxed_kernel_func_` 是注册阶段存下的函数指针；这里通过它进入具体 fallback 或 kernel。

**4. Python fallback 接住请求**  
对带 `Python` key 的 Tensor，dispatch 表选中的不是普通 CPU kernel，而是 Python fallback。它先设置线程级 dispatch 状态 guard，然后优先检查是否有 `TorchDispatchMode`。

```cpp
void pythonFallback(const c10::OperatorHandle& op, c10::DispatchKeySet dispatch_keys, torch::jit::Stack* stack) {
  at::impl::MaybeSetTLSOnEntryGuard tls_guard;
  c10::impl::ExcludeDispatchKeyGuard exclude_guard(after_Python_keyset);

  const auto& schema = op.schema();
  const auto num_arguments = schema.arguments().size();

  const auto mode_stack_len = c10::impl::TorchDispatchModeTLS::stack_len();
  if (mode_stack_len > 0) {
    RECORD_FUNCTION("PythonDispatchMode", torch::jit::last(*stack, num_arguments));
    const auto& cur_torch_dispatch_mode_state = c10::impl::TorchDispatchModeTLS::get_stack_at(mode_stack_len - 1);
    cur_torch_dispatch_mode_state->pyinterpreter()->dispatch(op, stack);
    return;
  }
```

`aten/src/ATen/core/PythonFallbackKernel.cpp` L52-L68 · Tier: C++↔Python bridge  
说明：如果存在 dispatch mode，mode 的 `PyInterpreter` 直接接管；否则继续扫描 Tensor 参数。

**5. 扫描 `Stack` 找到 Python 解释器**  
没有 mode 时，fallback 在参数 `Stack` 里找第一个带 Python 对象或 `Python` key 的 Tensor。`PyInterpreter` 是 C++ 侧调用 Python 的把手。

```cpp
for (const auto& ivalue : torch::jit::last(*stack, num_arguments)) {
  if (ivalue.isTensor()) {
    auto* t = ivalue.unsafeToTensorImpl();
    if (t->key_set().has(c10::DispatchKey::Python)) {
      tensors_with_python_key_present = true;
    }
    if (!interpreter && t->pyobj_slot()->load_pyobj()) {
      interpreter = c10::impl::getGlobalPyInterpreter();
    }
```

`aten/src/ATen/core/PythonFallbackKernel.cpp` L81-L90 · Tier: Python interpreter bridge  
说明：找到 `interpreter` 后，C++ 就能调用 Python 的 `__torch_dispatch__` 或 dispatch mode 实现。

**6. 用户 Python 代码接管，或移除 Python key 继续下沉**  
如果 Tensor 真有 `Python` key，就调用 `(*interpreter)->dispatch(op, stack)` 进入用户 Python 代码。如果只有 `pyobj` 而没有 `Python` key，或者用户显式 `redispatch`，就移除 `Python` key 后继续走 C++ 下游，避免无限回到同一个 fallback。

```cpp
c10::DispatchKeySet keyset = dispatch_keys.remove(c10::DispatchKey::Python);
c10::impl::LocalDispatchKeySet local_keyset = c10::impl::tls_local_dispatch_key_set();
c10::impl::ForceDispatchKeyGuard no_python_guard(
  local_keyset.included_.remove(c10::DispatchKey::Python),
  local_keyset.excluded_
);
op.redispatchBoxed(keyset, stack);
```

`aten/src/ATen/core/PythonFallbackKernel.cpp` L118-L127 · Tier: redispatch guard  
说明：`redispatchBoxed` 把同一个 `Stack` 交给下一个 dispatch key，常见下一步是 Autograd fallback 或后端 kernel。

**7. Autograd fallback 继续下沉**  
如果 Python 侧选择继续 redispatch，或者请求一开始就没有 Python key，下一棒可能是 Autograd fallback。自定义算子通常没有专门 Autograd kernel，这个 fallback 负责安全地跳过 Autograd key 或走 VariableHooks 的“未实现 autograd”路径。

```cpp
void autograd_fallback(
    const c10::OperatorHandle& op,
    c10::DispatchKeySet dispatch_keys,
    torch::jit::Stack* stack) {
  if (!at::impl::HasVariableHooks()) {
    op.redispatchBoxed(dispatch_keys & c10::after_autograd_keyset, stack);
    return;
  }
  at::impl::GetVariableHooks()->basic_autograd_not_implemented_fallback(op, dispatch_keys, stack);
}
```

`aten/src/ATen/core/VariableFallbackKernel.cpp` L44-L56 · Tier: Autograd fallback  
说明：没有 VariableHooks 时直接 mask 掉 Autograd key 继续下沉；有 hooks 时交给 autograd 的通用未实现处理。

**8. 后端 kernel 写回结果，最终以 `IValue` 返回**  
请求最终落到注册的后端 kernel（例如 CPU 实现），它把输出写回 `Stack`。如果调用方是 unboxed C++ 路径，`BoxedKernelWrapper` 再把 `Stack` 里的输出解包成 `Return`；如果是 Python 调用方，binding 再把 `IValue` 转成 Python 对象。

```cpp
return impl::BoxedKernelWrapper<Return(Args...)>::call(
    boxed_kernel_func_,
    opHandle,
    dispatchKeySet,
    std::forward<Args>(args)...);
```

`aten/src/ATen/core/boxing/KernelFunction_impl.h` L185-L189 · Tier: C++ boxing return  
说明：返回时 `Stack` 已被输出 `IValue` 替换；Tensor 的数据字节仍在存储/分配器里，Python 拿到的是包装对象或标量值。

---

## 2. 变体请求

**变体 A：`TorchDispatchMode` 处于激活状态**  
第 4 步改走 `TorchDispatchModeTLS::stack_len()` 分支，直接调用 mode 的 `pyinterpreter()->dispatch(op, stack)`；第 5、6 步的 Tensor 扫描和 redispatch 不再发生。原因是 mode 是线程级拦截，优先于逐个 Tensor 找 Python 子类。

**变体 B：Tensor 只有 `pyobj`，没有 `Python` key，或用户显式 redispatch**  
第 6 步走 `dispatch_keys.remove(c10::DispatchKey::Python)` + `op.redispatchBoxed`；第 7 步 Autograd fallback 和第 8 步返回照常。原因是移除 Python key 后，dispatcher 不会再次回到同一个 Python fallback。

**变体 C：普通 CPU Tensor 上的 custom op，没有 Python key**  
第 4、5、6 步不亮；第 3 步之后直接进入第 7 步 `autograd_fallback`，再下沉到 CPU kernel，最后第 8 步返回。原因是普通 Tensor 没有 Python 拦截，dispatcher 按 Autograd/CPU key 继续走。

**变体 D：Meta tensor 且没有 fake impl / Meta kernel**  
不会产生普通返回值，而是由 `metaFallback` 接管并抛 `TORCH_CHECK_NOT_IMPLEMENTED`。对应代码在 `aten/src/ATen/core/MetaFallbackKernel.cpp` L7-L20。原因是 `Meta` key 命中但没有实现，fallback 明确报错而不是继续计算。

**变体 E：BackendSelect-only 或 factory op**  
第 3 步之后可能先命中 `BackendSelectFallbackKernel.cpp` L3-L5 的 fallthrough，dispatcher 直接跳过这个 key，后续步骤不变。原因是 `BackendSelect` 只是“选择后端/继续跳转”的标记，本身没有业务逻辑。

**变体 F：首次内存分配触发 `PYTORCH_ALLOC_CONF` 解析**  
如果请求换成“首次分配器初始化”，则从 `AcceleratorAllocatorConfig::instance()`（`c10/core/AllocatorConfig.cpp` L44-L64）进入 `parseArgs`（同文件 L266）和 `ConfigTokenizer`；第 4-7 步完全不亮。原因是这是配置解析路径，不是算子 dispatch 路径。
