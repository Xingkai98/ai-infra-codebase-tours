# 库与框架结构 — vLLM

> Lens：`ch13-libraries-frameworks` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：22 个（rust/src/engine-core-client/src/lib.rs, rust/src/engine-core-client/src/runtime.rs, vllm/model_executor/hw_agnostic/layers/__init__.py, vllm/model_executor/kernels/__init__.py, vllm/model_executor/kernels/attention/__init__.py, vllm/model_executor/kernels/attention/dsa/__init__.py, vllm/model_executor/kernels/linear/__init__.py, vllm/model_executor/kernels/linear/cute_dsl/__init__.py…）

## 1. Map every module into the library's own tiers

## 依赖图：输入里出现的文件谁拉谁

```text
rust/src/engine-core-client/src/lib.rs
├── runtime.rs
└── client、coordinator、error、metrics、mock_engine、prompt_block_hasher、
    protocol、test_utils、transport、tests
    （这些模块在输入中未给内容，不臆造其内部依赖）

vllm/model_executor/kernels/linear/__init__.py
├── linear.base
├── mixed_precision/__init__.py
│   └── conch、cpu、cutlass、dynamic_4bit、exllama、humming、machete、
│       marlin、MPLinearKernel、rdna3_w4a16、rdna_hybrid_w4a16、
│       triton_w4a16、xpu、zentorch
├── mxfp4/__init__.py
│   └── mxfp4.base
├── mxfp6/__init__.py
│   └── mxfp6.base
├── mxfp8/__init__.py
│   └── mxfp8.Mxfp8LinearKernel
├── nvfp4/__init__.py
│   └── nvfp4.base
├── scaled_mm/__init__.py
│   └── aiter、BlockScaledMMLinearKernel、cpu、cutlass、flashinfer、
│       marlin、pytorch、rocm、ScaledMMLinearKernel、triton、xpu、zentorch
├── 各 precision 目录下的具体 provider 实现
├── layers.quantization.utils.humming / quant_utils
└── vllm.envs、vllm.logger、vllm.platforms、torch、
    [运行时] vllm.config

vllm/model_executor/layers/fused_moe/__init__.py
├── activation
├── config.py
├── fused_moe_method_base
├── layer
├── modular_kernel
├── routed_experts
├── router.fused_moe_router / router.gate_linear
├── runner.moe_runner / runner.shared_experts
├── unquantized_fused_moe_method
├── vllm.triton_utils
└── [HAS_TRITON] experts.*、fused_moe.fused_experts、
    router.fused_topk_router、router.grouped_topk_router

vllm/model_executor/layers/fused_moe/config.py
├── activation
├── quantization.utils.ocp_mx_utils / quant_utils
├── vllm.config / vllm.config.kernel
├── vllm.distributed
├── vllm.envs、vllm.logger、vllm.platforms
├── vllm.utils.import_utils / math_utils
├── torch
├── [TYPE_CHECKING] modular_kernel
└── [可选] triton_kernels.matmul / triton_kernels.matmul_ogs

vllm/model_executor/layers/attention/__init__.py
└── attention.attention、chunked_local_attention、cross_attention、
    encoder_only_attention、mla_attention、mm_encoder_attention、
    prefill_prefix_lm_attention、rswa_attention、static_sink_attention、
    attention_layer_base、torch

vllm/model_executor/kernels/mhc/__init__.py
└── .aiter、.cpu、.flashinfer_mega、.tilelang、.torch、.triton

空包标记，无导入：
hw_agnostic/layers/__init__.py
kernels/__init__.py
kernels/attention/__init__.py
kernels/attention/dsa/__init__.py
kernels/linear/cute_dsl/__init__.py
layers/__init__.py

configs/*.json：无导入；它们是 fused_moe 调优时按文件名/设备/形状查的数据表。
```

---

## Tier 1 — 别人 import 的入口：上层模型代码先碰到的门面与选择器

`rust/src/engine-core-client/src/lib.rs`（≈24 行）是 Rust crate 的公开门面：声明内部模块，并重新导出 `EngineCoreClient`、`Error`、`EngineId` 等稳定名字。设计选择是内部模块尽量私有，只把调用方需要的 API 放出来，这样内部重构不会破坏外部 import。

`vllm/model_executor/kernels/linear/__init__.py`（≥360 行，输入截断）是线性 kernel 的稳定导入接口和选择表：它重新导出各 precision/provider 的 kernel，并用 `_LINEAR_BACKEND_KERNEL_MAP` 把 `--linear-backend` 映射到具体 kernel 类。设计选择是把所有导出集中到一个 `__init__.py`，即使 `scaled_mm`、`mixed_precision` 等目录后面重组，调用方 import 的路径也尽量不变。

`vllm/model_executor/layers/fused_moe/__init__.py`（≈172 行）是 MoE（Mixture of Experts，混合专家）层的对打包：它重新导出 `FusedMoEConfig`、router、runner、experts 等名字，并在 `HAS_TRITON` 时导入注册 `fused_experts` 和各 expert 后端。设计选择是用条件导入隔离 Triton 依赖，没有 Triton 时给占位函数，避免模型类因为缺算子直接 import 失败。

`vllm/model_executor/layers/attention/__init__.py`（≈42 行）是 attention 层的公开包：重新导出 `Attention`、`MLAAttention`、`MMEncoderAttention` 等，并提供 `is_deferred_attention_layer` 判断某个 attention 层是否需要延迟加载后处理。设计选择是用一个统一 helper 收住类型判断，调用方不用逐个记住哪些 attention 类需要特殊后处理。

列出本层文件：`printf '%s\n' rust/src/engine-core-client/src/lib.rs vllm/model_executor/kernels/linear/__init__.py vllm/model_executor/layers/fused_moe/__init__.py vllm/model_executor/layers/attention/__init__.py`

---

## Tier 2 — 内部胶水和子包门面：Tier 1 拉起后，把 provider 与平台差异拼起来

这一层不被最终用户直接当作入口，但被 Tier 1 的 `__init__.py` 或运行时路径拉起；它负责把不同后端、不同精度、不同平台的实现收进各自的小门面。

`rust/src/engine-core-client/src/runtime.rs`（≈79 行）包装 Tokio `Runtime`，在 drop 时用 `shutdown_background` 后台关闭，并给 ZMQ 任务建带序号的多线程 runtime；线程数可由 `VLLM_RS_ZMQ_WORKER_THREADS` 控制。设计选择是 `ManuallyDrop` 加后台 shutdown，避免嵌套 runtime 直接 drop 阻塞当前线程。

`vllm/model_executor/kernels/linear/mixed_precision/__init__.py`（≈66 行）是 mixed precision kernel 子包的门面：汇总 Conch、CPU、Cutlass、Exllama、Humming、Marlin、XPU 等实现和 `MPLinearKernel` 基类。设计选择是用显式 `__all__` 固定导出名单，子目录重组时调用方仍按稳定名字 import。

`vllm/model_executor/kernels/linear/mxfp4/__init__.py`（≈12 行）导出 `MxFp4LinearKernel` 和 `MxFp4LinearLayerConfig`；`mxfp6/__init__.py`（≈12 行）导出 `MxFp6` 基类与配置；`mxfp8/__init__.py`（≈12 行）导出 `Mxfp8LinearKernel` 与配置；`nvfp4/__init__.py`（≈12 行）导出 `NvFp4` 基类与配置。设计选择都是只暴露基类/配置，不在这里选具体 provider。

`vllm/model_executor/kernels/linear/scaled_mm/__init__.py`（≈77 行）是 scaled matrix multiply 子包的聚合门面：把 CPU、Cutlass、FlashInfer、Marlin、PyTorch、ROCm、Triton、XPU、Zentorch 等实现统一导出。设计选择是让上层只认 `FP8ScaledMMLinearKernel`、`Int8ScaledMMLinearKernel` 等稳定名字，具体 provider 藏在子模块里。

`vllm/model_executor/kernels/mhc/__init__.py`（≈41 行）把 MHC 相关算子按后端聚合：aiter、cpu、flashinfer_mega、tilelang、torch、triton 各导出一组同名函数。设计选择是“同名不同后端”统一从包入口暴露，后端选择留给平台/调用方。

空包标记不做事，只让 Python 包可导入并保持路径稳定：`vllm/model_executor/hw_agnostic/layers/__init__.py`（≈2 行，仅 SPDX 头）、`vllm/model_executor/kernels/__init__.py`（0 行，空文件）、`vllm/model_executor/kernels/attention/__init__.py`（≈2 行，仅 SPDX 头）、`vllm/model_executor/kernels/attention/dsa/__init__.py`（≈2 行，仅 SPDX 头）、`vllm/model_executor/kernels/linear/cute_dsl/__init__.py`（0 行，空文件）、`vllm/model_executor/layers/__init__.py`（0 行，空文件）。设计选择是让 `__init__.py` 保持空或只放 SPDX 头，避免 import 时产生副作用。

列出本层文件：`printf '%s\n' rust/src/engine-core-client/src/runtime.rs vllm/model_executor/kernels/linear/mixed_precision/__init__.py vllm/model_executor/kernels/linear/mxfp4/__init__.py vllm/model_executor/kernels/linear/mxfp6/__init__.py vllm/model_executor/kernels/linear/mxfp8/__init__.py vllm/model_executor/kernels/linear/nvfp4/__init__.py vllm/model_executor/kernels/linear/scaled_mm/__init__.py vllm/model_executor/kernels/mhc/__init__.py vllm/model_executor/hw_agnostic/layers/__init__.py vllm/model_executor/kernels/__init__.py vllm/model_executor/kernels/attention/__init__.py vllm/model_executor/kernels/attention/dsa/__init__.py vllm/model_executor/kernels/linear/cute_dsl/__init__.py vllm/model_executor/layers/__init__.py`

---

## Tier 3 — 数据与语义核心：MoE 的量化/路由规则和调优表，换 kernel 时这些表还成立

这一层不是用户 import 的门面，也不是平台胶水；它定义 MoE 的量化形状、路由方法和调优参数，所以被 Tier 1/2 横向依赖。

`vllm/model_executor/layers/fused_moe/config.py`（≥340 行，输入截断）定义 MoE 的量化描述、路由方法枚举、`GroupShape` 转换和 `FusedMoEQuantConfig` 等核心数据结构；它决定 expert 输出如何缩放、router 的 top-k 结果如何解释。设计选择是用 dataclass/Enum 把量化策略表达成数据，而不是散落在各个 kernel 里；部分重依赖放到 `TYPE_CHECKING` 或可选导入，减少启动时的硬依赖。

`vllm/model_executor/layers/fused_moe/configs/E=1,N=14336,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a16.json`（≈146 行）是 A100 上 `int8_w8a16` MoE GEMM 的调优表：按 batch/M 大小给出 `BLOCK_SIZE_M/N/K`、`GROUP_SIZE_M`、`num_warps`、`num_stages`。设计选择是纯 JSON、按文件名编码专家数、输出维度、设备和量化类型，运行时按 key 查表，不改代码就能加设备/形状。

`vllm/model_executor/layers/fused_moe/configs/E=1,N=14336,device_name=NVIDIA_A100-SXM4-80GB.json`（≈146 行）是同样形状下的默认 dtype 调优表，和 dtype-specific 文件并列；`config.py` 里的 `_get_config_dtype_str` 负责决定该找哪个文件名。设计选择是把“量化方案 → 文件名后缀”的规则放在代码里，把具体数字留在 JSON 里。

`vllm/model_executor/layers/fused_moe/configs/E=1,N=1792,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a16.json`（≈218 行）是更小 `N=1792` 的 int8 调优表，并多出 5120 以上的大 M 分档。设计选择是表的大小随 M 分档增长，纯数据文件便于后续用脚本重新调优或合并。

列出本层文件：`printf '%s\n' vllm/model_executor/layers/fused_moe/config.py vllm/model_executor/layers/fused_moe/configs/E=1,N=14336,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a16.json vllm/model_executor/layers/fused_moe/configs/E=1,N=14336,device_name=NVIDIA_A100-SXM4-80GB.json vllm/model_executor/layers/fused_moe/configs/E=1,N=1792,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a16.json`

---

## Tier 4 — 库外依赖：真正提供线程、张量、可选 Triton kernel 的底座

`tokio` 是 `runtime.rs` 的异步 runtime 底座；`std` 提供环境变量、原子计数和 `ManuallyDrop`。`torch` 被 `linear/__init__.py`、`attention/__init__.py`、`fused_moe/config.py` 用来表达张量、dtype 和 `nn.Module`。`triton_kernels` 只在 `config.py` 里按版本可选导入，用来拿 `PrecisionConfig`；没有它，量化配置仍能表达，但对应 Triton 路径不可用。另有一批 `vllm.envs`、`vllm.logger`、`vllm.platforms`、`vllm.config`、`vllm.distributed`、`vllm.utils.*` 是 vLLM 自身但未在输入中展开的内部依赖，图中用 `…` 表示，不臆造其内部 tier。

列出本层依赖名：`grep -RhoE '^(import|from) [A-Za-z0-9_.]+' rust/src/engine-core-client/src vllm/model_executor | sort -u`

---

## Engine 模块点名

在这个切片里，真正把请求/调用导向执行的是两个“注册/选择中心”：

1. `vllm/model_executor/kernels/linear/__init__.py`：`_LINEAR_BACKEND_KERNEL_MAP` 把 `--linear-backend` 映射到具体 kernel 类，`_get_linear_backend` 从当前 vLLM config 取后端；线性层最终要经过它选实现。
2. `vllm/model_executor/layers/fused_moe/__init__.py`：在 `HAS_TRITON` 下导入并注册 `fused_experts`、router 和各 expert 后端；MoE 前向的执行入口从这里被拉起。

真正的数学在未提供的 experts/kernel 实现里，但在这个输入片段中，调度和注册中心就是上面两个文件。Rust 侧的 `runtime.rs` 是 `engine-core-client` 的运行时底座，负责让 ZMQ 异步 I/O 真正跑起来，不是业务引擎本身。

## 2. Open each module and find the data structure it bets on

下面按“先入口、再支撑、最后纯配置核心”的顺序走。判断标准是：会不会创建/销毁运行时、会不会选择或注册后端、会不会改变全局配置、会不会把模型配置翻译成调用分支；纯 re-export 和 JSON 调参表不单独开控制流卡。

---

**`rust/src/engine-core-client/src/lib.rs`：引擎客户端对外的第一道门**

你要在 Rust 侧创建 vLLM 的引擎客户端时，编译器首先看到的就是这个文件；它不亲自处理请求，而是把客户端、协议、传输和错误类型摆到台面上。它像一个总目录：哪些模块私有，哪些模块公开，哪些类型可以直接 `use`，都在这里定。它押注的数据结构是 `EngineCoreClientConfig` 和 `EngineCoreClient` 这组公开类型（以及 `EngineId`），因为外部代码通过它们建立连接、发请求、读流。`mod` 声明是内部零件，`pub use` 是柜台上的成品；后面的 `client.rs` 和 `transport.rs` 才是真正干活的地方。

```rust
// rust/src/engine-core-client/src/lib.rs:4-21
mod client;
mod coordinator;
mod error;
mod metrics;
pub mod mock_engine;
mod prompt_block_hasher;
pub mod protocol;
pub mod runtime;
#[cfg(any(test, feature = "test-util"))]
pub mod test_utils;
mod transport;

pub use client::{
    AbortCause, CoordinatorMode, EngineCoreClient, EngineCoreClientConfig, EngineCoreOutputStream,
    EngineCoreStreamDelivery, EngineCoreStreamOutput, RequestObserver, TransportMode,
};
pub use error::{Error, Result};
pub use transport::{ENGINE_CORE_DEAD_SENTINEL, EngineId};
```

一句话：`mod` 把实现收进来，`pub use` 把用户真正要碰的客户端类型摆出去；重点看 `client.rs`、`transport.rs`、`lib.rs`。

---

上一张卡只决定外部能看到什么；这张卡开始负责这些客户端背后的 Tokio 运行时怎么创建、怎么退出。

**`rust/src/engine-core-client/src/runtime.rs`：客户端运行时“走的时候自己收摊”**

当引擎客户端要在后台跑异步网络任务时，你不需要自己记住关掉 Tokio runtime；这个文件把它包成一个“走的时候自己在后台收摊”的对象。Tokio runtime 是 Rust 的异步任务调度器，像一个线程池加定时器；ZMQ 是这里用来传消息的套接字库。它押注的数据结构是 `BackgroundShutdownRuntime(ManuallyDrop<Runtime>)`：用 `ManuallyDrop` 防止普通析构阻塞，再在 `Drop` 里调用 `shutdown_background()`。`build_zmq_runtime()` 还给每个 runtime 编线程名、读环境变量调 worker 数，方便多引擎共存时排查问题。

```rust
// rust/src/engine-core-client/src/runtime.rs:15-22
pub struct BackgroundShutdownRuntime(ManuallyDrop<Runtime>);

impl Drop for BackgroundShutdownRuntime {
    fn drop(&mut self) {
        // Safety: The runtime is only dropped once here.
        let runtime = unsafe { ManuallyDrop::take(&mut self.0) };
        runtime.shutdown_background();
    }
}

// rust/src/engine-core-client/src/runtime.rs:55-66
pub(crate) fn build_zmq_runtime() -> BackgroundShutdownRuntime {
    let sequence = ZMQ_RUNTIME_SEQUENCE
        .get_or_init(|| AtomicUsize::new(0))
        .fetch_add(1, Ordering::Relaxed);

    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(zmq_worker_threads())
        .thread_name_fn(move || format!("vllm-zmq-{sequence}"))
        .enable_all()
        .build()
        .expect("failed to build vLLM ZMQ runtime")
        .into()
}
```

一句话：结构体负责非阻塞收尾，`build_zmq_runtime()` 负责按配置造出多线程 Tokio runtime；重点看 `runtime.rs`，再顺着 `client.rs` 看谁调用它。

---

离开 Rust 客户端，这张卡换成 Python 侧的线性层入口：它不创建运行时，而是决定外部导入哪个线性 kernel 实现、以及后端覆盖从哪里读。

**`vllm/model_executor/kernels/linear/__init__.py`：线性 kernel 的稳定前台和映射表**

你在 vLLM 里跑量化模型时，线性层最终会落到某个硬件/精度专用的 kernel（底层矩阵乘实现，不是操作系统内核）；这个文件就是那堆 kernel 的稳定前台。它像一个换乘大厅：`mixed_precision`、`mxfp4`、`nvfp4`、`scaled_mm` 的实现都先在这里登记，其他模块只从这里拿，不必追着内部目录改名跑。它押注的数据结构是 `_LINEAR_BACKEND_KERNEL_MAP: dict[str, set[type[LinearKernel]]]`，把 `--linear-backend` 的字符串映射到一组可用的 kernel 类；`_get_linear_backend()` 再处理全局配置和按量化方案覆盖。`_batch_invariant_fp8_kernel()` 是控制流的分叉口：它先检查 kernel 能不能实现，再对非 Triton 后端发出确定性执行警告。

```python
# vllm/model_executor/kernels/linear/__init__.py:279-291
def _get_linear_backend(*, quantization: str) -> str:
    """Get the linear_backend setting from the current vllm config."""
    from vllm.config import get_current_vllm_config_or_none

    if (config := get_current_vllm_config_or_none()) is None:
        return "auto"
    overrides = config.kernel_config.linear_backend_per_quant
    if overrides is not None and (override := overrides.get(quantization)):
        logger.info_once(
            "Applied linear backend override for %r: %r", quantization, override
        )
        return override
    return config.kernel_config.linear_backend

# vllm/model_executor/kernels/linear/__init__.py:306-315
# Kernel classes covered by each --linear-backend value.
_LINEAR_BACKEND_KERNEL_MAP: dict[str, set[type[LinearKernel]]] = {
    "b12x": {
        B12xFp8BlockScaledMMKernel,
        B12xMxFp4LinearKernel,
        B12xMxfp8LinearKernel,
        B12xNvFp4LinearKernel,
        B12xNvFp4W4A16LinearKernel,
        B12xTensorFP8ScaledMMLinearKernel,
    },
```

一句话：先把后端字符串解析成配置值，再用映射表把它翻译成具体 kernel 类；重点看 `linear/__init__.py`、`linear/base.py`、`linear/scaled_mm/ScaledMMLinearKernel.py`。

---

线性层入口只覆盖单层矩阵乘；这张卡进入 MoE 层入口，负责把路由、专家执行和可选 Triton 后端按条件装配起来。

**`vllm/model_executor/layers/fused_moe/__init__.py`：MoE 层入口和临时配置开关**

跑 MoE 模型（混合专家，每个 token 只走少数专家）时，这个文件是 `vllm.model_executor.layers.fused_moe` 的门厅：它把路由、专家权重、共享专家和 runner 一次性摆出来。它押注的数据结构是一个模块级 `_config: dict[str, Any] | None`，像一张临时贴纸，用 `override_config()` 在调用期间贴上、结束后撕回原样。另一个开关是 `HAS_TRITON`：有 Triton 才导入并注册一批 fused experts 和 top-k 路由函数，没有 Triton 就放占位函数，让模型类导入时不至于炸。所以它既是公开 API 的汇总，也是“可选后端注册 + 临时配置覆盖”的控制点。

```python
# vllm/model_executor/layers/fused_moe/__init__.py:51-64
_config: dict[str, Any] | None = None

@contextmanager
def override_config(config):
    global _config
    old_config = _config
    _config = config
    yield
    _config = old_config

def get_config() -> dict[str, Any] | None:
    return _config

# vllm/model_executor/layers/fused_moe/__init__.py:94-98
if HAS_TRITON:
    # import to register the custom ops
    from vllm.model_executor.layers.fused_moe.experts.batched_deep_gemm_moe import (
        BatchedDeepGemmExperts,
    )
```

一句话：全局 `_config` 用上下文管理器临时替换，`HAS_TRITON` 决定可选专家实现是否被导入注册；重点看 `fused_moe/__init__.py`、`fused_moe/config.py`、`fused_moe/layer.py`。

---

MoE 入口只做装配和开关；这张卡落到它依赖的路由/量化配置核心，负责把模型配置翻译成具体的路由方法和量化描述。

**`vllm/model_executor/layers/fused_moe/config.py`：路由方法和量化描述的翻译词典**

当模型说自己是 DeepSeekV3、Llama4、MiniMax2 或普通 softmax top-k（每 token 选前 k 个专家）时，最终要变成 kernel 能读懂的枚举；这个文件就是那本翻译词典，也顺带把量化（把权重/激活压成更低位宽）参数收进一个描述对象。它押注的数据结构是 `RoutingMethodType`（路由方法的整数编号）和 `FusedMoEQuantConfig`（四个 `FusedMoEQuantDesc`，分别描述两层激活和两组专家权重怎么量化）。`get_routing_method_type()` 是纯判断树：看 scoring 函数、要不要 renormalize、有没有专家偏置和分组，返回对应的路由类型。这些判断不碰 I/O，只在内存里把配置整理成后续 kernel 可消费的形状。

```python
# vllm/model_executor/layers/fused_moe/config.py:163-184
def get_routing_method_type(
    scoring_func: str,
    top_k: int,
    renormalize: bool,
    num_expert_group: int | None,
    has_e_score_bias: bool,
) -> RoutingMethodType:
    if scoring_func == "sqrtsoftplus":
        # DeepSeek V4 uses sqrtsoftplus routing with optional routing bias
        # and top-k renormalization.
        if renormalize:
            return RoutingMethodType.DeepseekV4
        else:
            return RoutingMethodType.Unspecified

    if has_e_score_bias:
        if scoring_func == "sigmoid":
            if not renormalize:
                return RoutingMethodType.Unspecified
            if (num_expert_group or 0) > 0:
                return RoutingMethodType.DeepSeekV3
            return RoutingMethodType.MiniMax2
        else:
            return RoutingMethodType.Unspecified
```

一句话：路由类型不是猜出来的，而是由几个模型开关逐层判断出来；重点看 `fused_moe/config.py`，再对照 `fused_moe/__init__.py` 的导出和 `fused_moe/router/` 的调用方。

---

**`其余模块`：门牌、目录和调参表，不掌握调用流**

剩下的文件可以看成三类：空壳 `__init__.py`、纯 re-export 的 `__init__.py`、以及 `fused_moe/configs/*.json` 调参表。空壳只放 license；re-export 只维护 `__all__` 和稳定导入路径，像把不同柜台的商品贴到同一张价目表上；JSON 只给 Triton/CUTLASS 之类 kernel 提供 `BLOCK_SIZE_*`、`num_warps` 等性能参数。`layers/attention/__init__.py` 里有一个 `is_deferred_attention_layer()` 谓词，但它只回答“这个层要不要后加载处理”，真正的调用时机由外部流程决定，所以仍归到辅助模块。`mhc/__init__.py` 也只是把 CPU/GPU/Triton/TileLang 等 pre/post 实现摆出来，不在这里选路。因此这些模块没有创建/销毁运行时、没有后端选择分支、没有上下文管理器改全局状态，不单独开控制流卡；它们押注的是 `__all__` 列表和 JSON 字典，而不是请求或调用走向。

## 3. Trace one real request through the modules

## 先说结论：我挑的是哪一条请求

这份语料里能真正"从 import 一路剥到出栈"的公共路径不止一条，但**绝大多数文件——`fused_moe` 的 `__init__.py`、`config.py`，以及那一整排 `E=1,N=14336,...json`——都是为同一件事服务的：一个量化 MoE 层（Mixture of Experts，混合专家层）做一次 forward**。这是 vLLM 推理里每个 token 都会经过、且被调用成千上万次的路径。所以我以它为主线路。

另外两块语料我也交代一下：`rust/src/engine-core-client` 是同一台引擎的**传输层**（走 ZMQ 的客户端），我把它放进变体里；`vllm/model_executor/kernels/linear/__init__.py` 是**稠密线性层**的核选择器，也放进变体。

> 说明：语料是截断的，`fused_experts`、`TritonExperts` 的内核体没有被抓到，所以最后一步我只能引到"交给核的那份契约"为止，出栈部分用文字补齐。行号按片段顺序估算，标为 `≈L`。

---

## 请求轨迹：一次量化 MoE forward

**1. 模型文件的一行 import，把整条专家链路装进进程**（`vllm/model_executor/layers/fused_moe/__init__.py` ≈L112，tier：包对外表面 / import 层）

任何 model 文件写下 `from vllm.model_executor.layers.fused_moe import FusedMoE, FusedMoEConfig` 的那一刻，Python 会先执行这个 `__init__.py`。真正干活的函数不是在这里定义的，而是**在这里被绑定**——而且被 `HAS_TRITON` 挡了一道：没有 Triton（GPU 核函数编译器）就只挂占位 lambda。

```python
if HAS_TRITON:
    # import to register the custom ops
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
        TritonExperts,
        TritonWNA16Experts,
    )
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        fused_experts,
        get_config_file_name,
    )
```

一句话：这次 forward 后面要用的"选哪个专家核"和"读哪份调优表"两个能力，全在这一步被注册，`import` 就是请求的起点。

---

**2. 跨过包边界，进入量化参数的"合同"**——上一层给的是函数名，这一层给出的是数据结构：layer 的 quant method 会先构造一个 `FusedMoEQuantConfig`。

**2. 激活和两组权重各封一张量化描述符**（`vllm/model_executor/layers/fused_moe/config.py` ≈L225，tier：数据结构层）

用户感知不到它，但它是整条路径的"合同"：把激活 `a1/a2`、两个专家矩阵 `w1/w2` 的 dtype、分组形状、scale、zero-point 全写进一个 dataclass。后面的核函数只看这个对象，不再看零散开关。

```python
@dataclass
class FusedMoEQuantConfig:
    _a1: FusedMoEQuantDesc
    _a2: FusedMoEQuantDesc
    _w1: FusedMoEQuantDesc
    _w2: FusedMoEQuantDesc
    is_scale_swizzled: bool = True
    is_scale_transposed: bool = False
    ...
    def __post_init__(self):
        assert not self.per_act_token_quant or self.block_shape is None, (
            "illegal quantization"
        )
```

一句话：`__post_init__` 里那条断言是唯一的合法性闸门，非法组合（per-token 量化 + block 量化同时开）在这里就炸，而不是等 GPU 上算出脏数据。

---

**3. 跨过"语义"边界，把粗粒度开关翻译成分组形状**——合同里的字段从哪来？从几个布尔和一个小列表翻译而来。

**3. `GroupShape` 决定缩放因子是按 token 还是按块**（`vllm/model_executor/layers/fused_moe/config.py` ≈L90，tier：量化语义层）

这就是"精度省在哪"的分水岭：per-tensor 是整层一个缩放，per-token 是每个 token 一个，`(128,128)` 是 DeepSeek 那种块状缩放。翻译错一位，数值就会系统性偏移。

```python
def _quant_flags_to_group_shape(
    quant_dtype, per_act_token_quant, per_out_ch_quant, block_shape,
) -> tuple[GroupShape | None, GroupShape | None]:
    if block_shape is not None:
        assert not per_act_token_quant
        assert not per_out_ch_quant
        a_shape = GroupShape(row=block_shape[0], col=block_shape[1])
        w_shape = GroupShape(row=block_shape[0], col=block_shape[1])
    else:
        a_shape = None if quant_dtype is None else GroupShape.PER_TENSOR
        if per_act_token_quant:
            a_shape = GroupShape.PER_TOKEN
```

一句话：走 `block_shape` 分支还是 `else` 分支，直接决定第 2 步合同里 `block_shape` 属性是 `[128,128]` 还是 `None`。

---

**4. 跨进文件系统命名：方案名被压成后缀字符串**——分组形状还在内存里，这一步开始决定"去磁盘上找哪个文件"。

**4. `"int8_w8a16"` 这种字符串是在这里诞生的**（`vllm/model_executor/layers/fused_moe/config.py` ≈L48，tier：调优表选择层）

产品视角：同一张卡、同一个模型，换一种量化方案就得换一套 Triton 的 block size，否则性能掉一半。这一步就是把"用了什么量化"翻译成文件名里 `dtype=` 那一段。

```python
def _get_config_dtype_str(
    dtype, use_fp8_w8a8=False, use_fp8_w8a16=False,
    use_int8_w8a16=False, use_int4_w4a16=False, ocp_mx_scheme=None,
) -> str | None:
    if use_fp8_w8a8:
        return "fp8_w8a8"
    elif use_int8_w8a16:
        return "int8_w8a16"
    elif ocp_mx_scheme is not None:
        return None          # 注释明说：MX 方案暂时不找 w_mxfp4_a_mxfp4.json
    elif dtype == torch.float:
        return "float32"
    return None
```

一句话：返回 `None` 不是错误，是"文件名里不要 `dtype=` 这一段"，未量化或 MX 仿真都走这条。

---

**5. 跨出进程，落到磁盘上的 JSON 调优表**——字符串拼成路径，`try_get_optimal_moe_config` 去读它。

**5. 按 (专家数, 中间维, GPU 型号, dtype) 四元组定位文件**（`vllm/model_executor/layers/fused_moe/configs/E=1,N=14336,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a16.json` L1，tier：调优数据层）

`get_config_file_name`（第 1 步绑定的那个）拼出文件名，JSON 的**顶层键是 token 数 M**，值是 Triton 的 launch 参数。产品上这意味着：batch 从 1 涨到 4096，同一份文件会给你四组不同的 block size，不需要重新编译。

```json
{
  "1":   { "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 128,
           "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 4 },
  "2":   { "BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 128,
           "GROUP_SIZE_M": 64, "num_warps": 4, "num_stages": 3 },
  ...
  "4096":{ "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64,
           "GROUP_SIZE_M": 16, "num_warps": 4, "num_stages": 4 }
}
```

一句话：注意这份文件是 `dtype=int8_w8a16`，和它旁边那份不带 `dtype=` 的 A100 文件是**同目录的两个兄弟**——第 4 步返回什么，决定这次读哪一个。

---

**6. 跨进 GPU 核：路由方式定下来，launch 参数交出去，输出张量离开这一层**——这是这一层的最后一跳，也是"字节"开始往回走的地方。

**6. 路由契约 + 调优参数一起喂给 `fused_experts` / `TritonExperts`**（`vllm/model_executor/layers/fused_moe/config.py` ≈L150 决定路由；执行体在 `fused_moe.py`，本次语料未抓取其源码）

`get_routing_method_type` 把 `scoring_func` / `renormalize` / `num_expert_group` / 是否有 bias 折成一个 `RoutingMethodType` 枚举，告诉核用哪种 top-k 组合；第 5 步的 `BLOCK_SIZE_*`、`num_warps`、`num_stages` 则是网格配置。

```python
def get_routing_method_type(
    scoring_func, top_k, renormalize, num_expert_group, has_e_score_bias,
) -> RoutingMethodType:
    if scoring_func == "sqrtsoftplus":
        return RoutingMethodType.DeepseekV4 if renormalize else RoutingMethodType.Unspecified
    if has_e_score_bias and scoring_func == "sigmoid":
        if (num_expert_group or 0) > 0:
            return RoutingMethodType.DeepSeekV3
        return RoutingMethodType.MiniMax2
    if scoring_func == "softmax":
        return RoutingMethodType.RenormalizeNaive if renormalize else RoutingMethodType.Default
    return RoutingMethodType.Unspecified
```

一句话：这一层吐出的不是 token，而是**专家输出张量**；它回到 decoder layer 与 shared expert、残差相加，最后经 lm_head → logits → 采样器 → detokenizer，才变成 HTTP 响应里那几个字节。

---

## 三个以上变体：哪些步骤会亮得不一样

### 变体 A：未量化的 bf16/fp16 MoE（最常见的对照组）

- **第 2 步**：`_a1.dtype` 为 `None`，`is_quantized` 属性返回 `False`，合同里 scale/zp 全空。
- **第 4 步**：`_get_config_dtype_str` 一路落到最后的 `return None`。
- **第 5 步**：文件名退化成 `E=1,N=14336,device_name=NVIDIA_A100-SXM4-80GB.json`——就是语料里那份不带 `dtype=` 的兄弟文件，`BLOCK_SIZE_K=256` 的模式明显更激进（无量化反量化开销）。
- 第 1、3、6 步基本不变。

### 变体 B：DeepSeek 风格 128×128 block FP8

- **第 3 步**：`block_shape` 非空，走第一个 branch，返回 `GroupShape(row=128, col=128)` 而不是 `PER_TENSOR`。
- **第 2 步**：`is_scale_transposed=True` 这个字段开始有意义（block scale 是否按 `[G, M]` 列主序排），`block_shape` 属性也会返回 `[128,128]`。
- **第 4 步**：`use_fp8_w8a8=True`，直接命中第一行 `"fp8_w8a8"`，文件名换成 `dtype=fp8_w8a8`。
- **第 6 步**：如果同时 `scoring_func="sigmoid"` + `renormalize=True` + `num_expert_group>0`，路由类型变成 `RoutingMethodType.DeepSeekV3`，核走分组 top-k 分支。

### 变体 C：同一模型、不同 batch size 与不同 GPU

- **第 5 步独亮**：batch=1 取 JSON 的 `"1"` 键（`BLOCK_SIZE_M=16, GROUP_SIZE_M=1`），batch=4096 取 `"4096"` 键（`BLOCK_SIZE_M=64, GROUP_SIZE_M=16`）——同一份文件，两条完全不同的网格。
- 如果 `device_name` 换成语料里没有的卡，`get_config_file_name` 会落到启发式默认值（这段源码不在抓取范围内），第 5 步的"查表命中"变成"查表未命中 → 兜底"。
- 第 1–4 步完全不变。

### 变体 D：换成稠密线性层，而不是 MoE

- **第 1 步**：入口从 `fused_moe/__init__.py` 换成 `vllm/model_executor/kernels/linear/__init__.py`，一次性 import 几十个 provider 的实现类。
- **第 2–3 步**：变成 `_get_linear_backend(quantization=...)` 先读 `config.kernel_config.linear_backend_per_quant` 覆盖，再拿 `_LINEAR_BACKEND_KERNEL_MAP` 把 backend 名映射成一组候选类。
- **第 4–5 步消失**：线性核没有按 GPU 型号命名的调优 JSON，`_get_config_dtype_str` 这条线用不上。
- **第 6 步**：变成 `LinearKernel.apply`，且多了 `_batch_invariant_fp8_kernel` 这条旁路（ROCm 上强制走 Triton 以保证 batch 不变性）。

### 变体 E：入口换成 Rust 的 `EngineCoreClient`

- **第 1 步**：不再走 Python import，而是 `EngineCoreClient` 的构造；`build_zmq_runtime()`（`runtime.rs` ≈L50）读 `VLLM_RS_ZMQ_WORKER_THREADS`，默认起 4 个 worker 线程，线程名带 `vllm-zmq-{sequence}` 后缀。
- **第 4–5 步**：整段被 ZMQ 的编解码协议替代——调优表不在客户端读，而在引擎进程内读。
- 唯一共同点：第 6 步仍然是"把参数交给核、把张量写回去"，只不过回程是 `EngineCoreOutputStream` 的流式分块。
