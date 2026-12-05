# 库与框架结构 — TGI

> Lens：`ch13-libraries-frameworks` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：22 个（backends/gaudi/server/text_generation_server/layers/__init__.py, backends/gaudi/server/text_generation_server/layers/attention/__init__.py, backends/gaudi/server/text_generation_server/layers/awq/quantize/__init__.py, backends/gaudi/server/text_generation_server/layers/compressed_tensors/__init__.py, backends/gaudi/server/text_generation_server/layers/gptq/__init__.py, backends/gaudi/server/text_generation_server/layers/moe/__init__.py, backends/gaudi/server/text_generation_server/models/__init__.py, backends/gaudi/server/text_generation_server/models/custom_modeling/__init__.py…）

## 1. Map every module into the library's own tiers

说明：输入里 `gptq/__init__.py`、两个 `models/__init__.py`、`configuration_gemma3.py`、`idefics_config.py` 在爬取内容中被截断；下面这些文件的 LOC 标为“约/截断”，其余按可见内容计数。外部库不是本库模块，放在 Tier 4 说明。

## 依赖地图（先看谁 import 谁）

- `models/__init__.py`（`server/` 与 `backends/gaudi/`）→ `layers/__init__.py`、`layers/attention/__init__.py`、`custom_modeling/*` 配置、`utils/adapter`、`adapters/lora`。
- `layers/__init__.py` → `tensor_parallel`、`linear`、`speculative`、`layernorm`、`conv`、`lora`（这些实现文件未在输入中）；Gaudi 版额外 → `fp8`。
- `layers/attention/__init__.py` → `.common`、`.kv_cache` + 平台分支：`server/` 走 `.cuda/.rocm/.ipex`，`backends/gaudi/` 走 `.hpu`。
- `layers/moe/__init__.py` → `layers/__init__.py`、`.fp8`、`.unquantized`、`.fused_moe`（Gaudi）或 `marlin`/`.gptq_marlin`（server）。
- `layers/gptq/__init__.py` → `utils.weights`、平台 `.hpu` 或 `.ipex/.triton`、`awq.quantize`、`awq.conversion_utils`。
- `layers/marlin/__init__.py` → `.fp8`、`.gptq`、`.marlin`。
- `layers/awq/quantize/__init__.py` → `.hpu` 或 `.ipex/.cuda`。
- `layers/compressed_tensors/__init__.py` → `.loader`。
- `metadata_kernels.py` → `torch`、`triton`、`utils.import_utils`、`utils.log`。
- 配置类 → `transformers`；`config.h` 无 import；`.pre-commit-config.yaml` 是工具链。

---

## Tier 1 — 公共入口与模型工厂：用户代码最先碰到的门面

**`server/text_generation_server/models/__init__.py`（约 600+ 行，截断）**  
这是通用后端的模型登记表和工厂入口。用户传 `model_id`、量化方式、`speculate` 等参数，`get_model` 把它们变成具体的 `Model` 对象。要留意的设计是：可选模型用 `try/except ImportError` 包起来，导入失败只降级 `FLASH_ATTENTION`，不会让整个包起不来；`ModelType` 枚举同时维护模型类型、显示名和 Hugging Face URL。

**`backends/gaudi/server/text_generation_server/models/__init__.py`（约 400+ 行，截断）**  
这是 Gaudi/HPU 后端的同名模型入口，职责和上面一样，但导入的是 HPU 版 `FlashCausalLM`、`FlashVlmCausalLM` 等实现。它的设计选择是“后端复制一份模型登记表”：HPU 不支持的模型和 attention 能力在导入阶段就被筛掉，而不是等运行到一半再报错。

**`server/text_generation_server/layers/__init__.py`（35 行）**  
这是通用后端的层组件门面，把 `TensorParallelColumnLinear`、`TensorParallelRowLinear`、`get_linear`、`SpeculativeHead`、LoRA 层等重新导出。用户或内部模型代码只需要 `from text_generation_server.layers import ...`。设计上它利用导入副作用给 `load_layer_norm`、`load_conv2d` 挂上 `load` 方法，所以这个 `__init__` 不只是空转发。

**`backends/gaudi/server/text_generation_server/layers/__init__.py`（36 行）**  
这是 Gaudi 版层门面，和通用版几乎一样，但多导出 `Fp8Linear`。设计选择是保持与通用版同名 API，让模型代码尽量不用关心底层是 CUDA 还是 HPU；差异集中在 `fp8` 等后端实现里。

列出本层文件：

```bash
ls server/text_generation_server/models/__init__.py \
   backends/gaudi/server/text_generation_server/models/__init__.py \
   server/text_generation_server/layers/__init__.py \
   backends/gaudi/server/text_generation_server/layers/__init__.py
```

---

## Tier 2 — 内部运行时与后端适配：门面后面真正干活的零件

上一层只负责“选哪条路”；这一层是选完路之后真正加载权重、跑 attention、跑 MoE 的机械部件。

**`server/text_generation_server/layers/attention/__init__.py`（41 行）**  
它按 `SYSTEM` 把 attention 请求分派到 CUDA、ROCm 或 IPEX 实现，并导出 `KVCache`、`get_kv_scales`。用户看到的是“模型能跑 attention”，背后是平台分支。设计选择是启动时就决定平台：不支持的 `SYSTEM` 直接 `ImportError`，避免运行时才发现没 kernel；`KVCache` 放在最后导入，是为了确保 `reshape_and_cache` 已定义。

**`backends/gaudi/server/text_generation_server/layers/attention/__init__.py`（36 行）**  
这是 HPU 版 attention 门面，导出 HPU 的 `attention`、`paged_attention`、`paged_attention_mla`、`set_block_mapping`，并额外提供 `HPUPagedAttentionMetadata`、`KVCompressCache`。设计选择是把 HPU 特有的 metadata 裁剪函数一起导出，调用方不需要知道 HPU 的 block mapping 细节。

**`server/text_generation_server/layers/awq/quantize/__init__.py`（9 行）**  
它根据 `SYSTEM` 选择 IPEX 或 CUDA 的 `WQLinear`，这是 AWQ 量化线性层的入口。设计选择是“没有 fallback”：平台不匹配时就不导出 `WQLinear`，让上层明确知道当前环境不支持该 kernel。

**`backends/gaudi/server/text_generation_server/layers/awq/quantize/__init__.py`（4 行）**  
Gaudi 版 AWQ 量化入口，直接导出 HPU 的 `WQLinear`。设计选择是极薄：只做一件转发，把后端差异完全收进 `.hpu`。

**`server/text_generation_server/layers/compressed_tensors/__init__.py`（4 行）**  
导出 `CompressedTensorsLoader`，让模型加载 compressed-tensors 格式的量化权重。设计选择是只公开 loader，不暴露内部解析细节，调用方拿到的就是一个统一“权重加载器”。

**`backends/gaudi/server/text_generation_server/layers/compressed_tensors/__init__.py`（4 行）**  
Gaudi 版同名入口，同样只导出 `CompressedTensorsLoader`。设计选择是保持与通用版相同的公开名，后端差异留在 `.loader` 内。

**`server/text_generation_server/layers/gptq/__init__.py`（约 350 行，截断）**  
它定义 `GPTQWeight` 和 `GPTQWeightsLoader`，负责读取 GPTQ/AWQ 量化权重，并决定用 Exllama、IPEX 还是 Triton 的量化线性层。用户看到的是“量化模型能加载并推理”。设计选择是大量使用惰性导入：只有真的要用 Exllama 或 AWQ kernel 时才 import；`use_exllama` 还受 bits、`desc_act`、`HAS_EXLLAMA` 共同控制，缺少可选 kernel 时能降级或给出明确报错。

**`backends/gaudi/server/text_generation_server/layers/gptq/__init__.py`（约 330 行，截断）**  
Gaudi 版 GPTQ 权重加载器，保持 `GPTQWeight`/`GPTQWeightsLoader` 的接口，但线性层走 `.hpu.QuantLinear`，没有 Exllama 分支。设计选择是“同一套 loader 协议，不同后端线性实现”，这样模型加载代码不需要为 HPU 改一套权重读取逻辑。

**`server/text_generation_server/layers/marlin/__init__.py`（16 行）**  
导出 Marlin 相关能力：`GPTQMarlinFP8Linear`、`GPTQMarlinWeightsLoader`、`MarlinWeightsLoader`、`can_use_gptq_marlin`、`repack_gptq_for_marlin`。它让 GPTQ 权重可以改打包成 Marlin kernel 能吃的格式。设计选择是门面很薄，真正的 CUDA Marlin 细节藏在 `.fp8`、`.gptq`、`.marlin` 子模块里，可选 kernel 不污染主入口。

**`server/text_generation_server/layers/moe/__init__.py`（约 300 行）**  
它定义 MoE 层的 `Protocol`、慢速但通用的 `DenseMoELayer`、以及按权重加载器选择后端的 `SparseMoELayer`。用户看到的是“混合专家模型能把每个 token 路由到少数专家”。设计选择是用 `runtime_checkable` 的 `Protocol` 代替多重继承，避免 `nn.Module` 继承链变乱；`SparseMoELayer.is_supported` 先判断 loader 能不能用 fused kernel，不能就明确拒绝。

**`backends/gaudi/server/text_generation_server/layers/moe/__init__.py`（约 260 行）**  
Gaudi 版 MoE 层，同样有 dense fallback 和 sparse 选择，但只支持 unquantized/FP8 等 HPU 路径，不接 Marlin。设计选择是保留同一套 `MoELayer` 协议，但 fused top-k 从 `.fused_moe` 或 `moe_kernels` 取，HPU 专属 kernel 在导入期就绑定好。

**`server/text_generation_server/models/custom_modeling/__init__.py`（0 行）**  
空文件，只用来把 `custom_modeling` 标成 Python 包。设计选择是故意不在包导入时做任何副作用，避免导入一个目录就触发大量模型实现。

**`backends/gaudi/server/text_generation_server/models/custom_modeling/__init__.py`（0 行）**  
Gaudi 版空包标记。设计选择同上：包边界保持安静，具体模型模块按需导入。

列出本层文件：

```bash
ls server/text_generation_server/layers/{attention,awq/quantize,compressed_tensors,gptq,marlin,moe}/__init__.py \
   backends/gaudi/server/text_generation_server/layers/{attention,awq/quantize,compressed_tensors,gptq,moe}/__init__.py \
   server/text_generation_server/models/custom_modeling/__init__.py \
   backends/gaudi/server/text_generation_server/models/custom_modeling/__init__.py
```

---

## Tier 3 — 无 I/O 的核心：纯配置、编译期常量与索引计算

这一层不负责“请求进来怎么走”，而是提供可被 fork 或别的 runtime 复用的纯逻辑：配置类只存参数，Triton 文件只做索引/搬运，C 头文件只给编译期常量。

**`server/text_generation_server/models/custom_modeling/gemma3/configuration_gemma3.py`（约 300+ 行，截断）**  
它定义 `Gemma3TextConfig`，把 Gemma3 的层数、hidden size、RoPE、sliding window、soft-capping 等参数收进一个 `PretrainedConfig` 子类。用户看到的是“加载 Gemma3 时配置能被正确解析”。设计选择是文件头明确写着由 `modular_gemma3.py` 自动生成，不要手改；核心逻辑就是纯数据校验和默认值，不碰模型权重。

**`server/text_generation_server/models/custom_modeling/idefics_config.py`（约 400+ 行，截断）**  
它定义 Idefics 的视觉配置、Perceiver 配置和总配置三个 `PretrainedConfig` 类，负责保存多模态模型的图像/文本参数。设计选择是用 `model_type = "idefics"` 和 `attribute_map` 把 Hugging Face 的配置字段映射到内部字段，纯配置、无运行时 I/O。

**`server/text_generation_server/models/metadata_kernels.py`（350 行）**  
它提供 Triton kernel 和 Python fallback，用来做 block table 的 padded/ragged 转换、position/slot id 准备、next input id 拷贝、slot 过滤。用户看到的是“长序列批处理时索引整理得更快”。设计选择是 `has_triton()` 只在 CUDA 上启用 Triton，否则走普通 Python 循环；这些函数只做张量索引和搬运，不读文件、不发请求，所以可被别的 runtime 复用。

**`server/exllamav2_kernels/exllamav2_kernels/config.h`（15 行）**  
这是 ExllamaV2 kernel 的 C 预处理器配置，定义最大 GEMM 行数、权重数，以及 2/3/4/5/6/8 bit 的量化模式开关。设计选择是全部用编译期宏：哪些 bit 模式编进 kernel 在编译时决定，运行时没有配置解析开销。

列出本层文件：

```bash
ls server/text_generation_server/models/custom_modeling/gemma3/configuration_gemma3.py \
   server/text_generation_server/models/custom_modeling/idefics_config.py \
   server/text_generation_server/models/metadata_kernels.py \
   server/exllamav2_kernels/exllamav2_kernels/config.h
```

---

## Tier 4 — 外部依赖与工具链：库站在这上面，但不属于库的内部模块

这一层不是本库源码模块，而是依赖图必须画出的“地基”。核心运行依赖包括 `torch`（张量/模型）、`transformers`（配置与模型基类）、`triton`（GPU kernel）、`loguru`（日志）、`huggingface_hub`（模型下载）、`pydantic`（配置校验）、`compressed_tensors`（压缩权重格式）、`moe_kernels`（MoE fused top-k）。设计上这些依赖大多被放在函数内部或 `try/except ImportError` 里，可选 kernel 缺失时尽量降级而不是让整个服务起不来。

**`.pre-commit-config.yaml`（24 行）**  
这是仓库工具链配置，不是运行时模块。它固定了 `check-yaml`、`end-of-file-fixer`、`black`、`cargo-check/fmt/clippy`、`ruff` 等钩子。设计选择是版本全部 pin 住，保证本地和 CI 的格式化/静态检查行为一致。

列出本层文件与外部 import：

```bash
ls .pre-commit-config.yaml
rg -n "^(import|from) (torch|transformers|loguru|huggingface_hub|pydantic|compressed_tensors|triton|moe_kernels)" server backends
```

---

## Engine call-out

如果只点两个模块，我点 **`layers/attention/__init__.py`** 和 **`layers/moe/__init__.py`**（`server/` 与 `backends/gaudi/` 各有一份对应实现）。原因是：请求真正进入前向计算后，attention 模块决定每个 token 怎么读 KV cache、走哪个平台的 paged attention；MoE 模块决定每个 token 被路由到哪些专家、用 dense fallback 还是 fused sparse kernel。`models/__init__.py` 是入口和工厂，负责把 `model_id` 变成具体模型；`metadata_kernels.py` 是热路径旁边的索引加速器，但最核心的每-token 计算引擎在 attention 和 MoE 这两层。

## 2. Open each module and find the data structure it bets on

按“顶层模型工厂 → 注意力后端 → 量化权重 → MoE → 批次元数据”走一遍。`server/` 与 `backends/gaudi/` 是同一职责的两套后端镜像；下面以 `server/` 为主，HPU 镜像在收尾卡说明。

---

## 卡片 1：**`models/__init__.py`：用户启动时选模型的门厅**

这是你从模型 ID 走到具体推理实现的门厅。它先用 `ModelType` 枚举把 `llama`、`qwen2`、`mixtral` 等用户可见类型映射到 Hugging Face 的模型类型、下载地址和“是否多模态”；然后在导入时试探 Flash Attention 模型是否可用，失败就把 `FLASH_ATTENTION` 关掉，只保留非 Flash 路径。真正的 `get_model()` 再结合配置、量化方式和 LoRA 适配器，决定实例化哪个 `Model` 子类。它押注的数据结构是 `ModelType` 枚举和 `__all__` 这张“当前环境可用模型类”的表。

```python
# server/text_generation_server/models/__init__.py:64-91,117-123
FLASH_ATTENTION = True

try:
    from text_generation_server.models.flash_causal_lm import FlashCausalLM
    from text_generation_server.models.vlm_causal_lm import VlmCausalLM
    ...
    from text_generation_server.layers.attention import SUPPORTS_WINDOWING
except ImportError as e:
    log_master(logger.warning, f"Could not import Flash Attention enabled models: {e}")
    SUPPORTS_WINDOWING = False
    FLASH_ATTENTION = False

if FLASH_ATTENTION:
    __all__.append(FlashCausalLM)
    __all__.append(IdeficsCausalLM)

class ModelType(enum.Enum):
    DEEPSEEK_V2 = {
        "type": "deepseek_v2",
        "name": "Deepseek V2",
        "url": "https://huggingface.co/deepseek-ai/DeepSeek-V2",
    }
```

一句话：导入期的 `try/except` 把“环境有没有 Flash 模型”变成全局能力开关，后面的工厂只在这张能力表里挑实现。  
重点看：`server/text_generation_server/models/__init__.py`、`models/model.py`、`models/flash_causal_lm.py`。

---

上一层只决定“用哪个模型类”，这一层进一步决定同一个注意力调用落到哪套硬件内核上。

## 卡片 2：**`layers/attention/__init__.py`：注意力后端的硬件路由**

这是每次 `attention` / `paged_attention` 调用背后的硬件路由。它先看环境变量 `USE_FLASH_ATTENTION` 是否被显式关掉，再看 `SYSTEM` 是 `cuda`、`rocm` 还是 `ipex`，然后从对应子包导入 `attention`、`paged_attention` 和 `SUPPORTS_WINDOWING`。最后它导入 `KVCache`，并用注释强调：必须先定义好 `reshape_and_cache`，KV 缓存才能安全构造。它押注的数据结构是“平台字符串 → 具体内核函数”的分派表，以及 `KVCache` 这组缓存张量。

```python
# server/text_generation_server/layers/attention/__init__.py:1-33
import os
from text_generation_server.utils.import_utils import SYSTEM
from .common import Seqlen

if os.getenv("USE_FLASH_ATTENTION", "").lower() == "false":
    raise ImportError("`USE_FLASH_ATTENTION` is false.")
if SYSTEM == "cuda":
    from .cuda import SUPPORTS_WINDOWING, attention, paged_attention
elif SYSTEM == "rocm":
    from .rocm import SUPPORTS_WINDOWING, attention, paged_attention
elif SYSTEM == "ipex":
    from .ipex import SUPPORTS_WINDOWING, attention, paged_attention
else:
    raise ImportError(f"System {SYSTEM} doesn't support flash/paged attention")

from .kv_cache import KVCache, get_kv_scales

__all__ = [
    "attention", "get_kv_scales", "paged_attention",
    "SUPPORTS_WINDOWING", "KVCache", "Seqlen",
]
```

一句话：整个文件就是一次导入时分支，`SYSTEM` 决定后续所有 attention 调用指向 CUDA、ROCm 还是 IPEX 实现。  
重点看：`layers/attention/__init__.py`、`layers/attention/cuda.py`、`layers/attention/kv_cache.py`。

---

模型和注意力后端定了之后，下一步是把磁盘上的量化权重变成可调用的线性层；这一层开始接触 GPTQ/AWQ 的打包权重量。

## 卡片 3：**`layers/gptq/__init__.py`：量化权重的装载与内核选择**

这是 GPTQ/AWQ 模型加载时最关键的翻译层。`GPTQWeightsLoader` 从权重文件里取出 `qweight`、`qzeros`、`scales`、`g_idx`，必要时把 AWQ 的打包格式转成 Exllama/GPTQ 格式；`GPTQWeight.get_linear()` 再根据 `use_awq_kernel`、`use_exllama`、`SYSTEM` 决定返回 `WQLinear`、`ExllamaQuantLinear` 还是 Triton/IPEX 的 `QuantLinear`。它押注的数据结构是 `GPTQWeight` 这个 dataclass：四个量化张量加位宽、分组大小和两个内核开关，就是后续所有量化矩阵乘法的“配方”。

```python
# server/text_generation_server/layers/gptq/__init__.py:29-75
@dataclass
class GPTQWeight(Weight):
    qweight: torch.Tensor
    qzeros: torch.Tensor
    scales: torch.Tensor
    g_idx: Optional[torch.Tensor]
    bits: int
    groupsize: int
    use_awq_kernel: bool
    use_exllama: bool

    def get_linear(self, bias: torch.Tensor):
        if self.use_awq_kernel:
            from text_generation_server.layers.awq.quantize import WQLinear
            return WQLinear(...)
        elif self.use_exllama:
            from text_generation_server.layers.gptq import ExllamaQuantLinear
            return ExllamaQuantLinear(self, bias)
        else:
            if SYSTEM == "ipex" and not (...):
                from .ipex import QuantLinear
            else:
                from .triton import QuantLinear
            return QuantLinear(self.qweight, self.qzeros, self.scales,
                               self.g_idx, bias, self.bits, self.groupsize)
```

一句话：`get_linear()` 是量化层的工厂，同一个 `GPTQWeight` 可以被 AWQ、Exllama、Triton/IPEX 三套内核解释。  
重点看：`layers/gptq/__init__.py`、`layers/gptq/triton.py`、`layers/gptq/ipex.py`、`layers/awq/quantize/__init__.py`。

---

线性层解决的是单个矩阵乘法；MoE 还要多解决“每个 token 只走少数专家”的路由和批处理。

## 卡片 4：**`layers/moe/__init__.py`：专家路由与稀疏执行的装配**

这是 Mixture-of-Experts 模型里决定“用慢而通用的全专家层，还是用融合内核的稀疏专家层”的地方。`DenseMoELayer` 会把所有专家都算一遍再按路由权重加权，适合没有融合内核的量化格式；`SparseMoELayer` 则根据 `weights.loader` 的具体类型选出 `UnquantizedSparseMoELayer`、`FP8SparseMoELayer` 或 `GPTQMarlinSparseMoELayer`。它押注的数据结构是 `MoELayer` 协议和 `WeightsLoader` 类型，因为这两者决定实际执行哪条专家计算路径；`forward()` 本身只是把调用委托给内部 `self.moe`。

```python
# server/text_generation_server/layers/moe/__init__.py:168-216
class SparseMoELayer(nn.Module):
    def __init__(..., weights: Weights, ...):
        super().__init__()
        if (
            isinstance(weights.loader, DefaultWeightsLoader)
            and isinstance(weights.loader.weight_class, UnquantizedWeight)
        ) or isinstance(weights.loader, HybridFP8UnquantLoader):
            if isinstance(weights.loader, HybridFP8UnquantLoader) and weights.loader.to_fp8:
                cls = FP8SparseMoELayer
            else:
                cls = UnquantizedSparseMoELayer
        elif isinstance(weights.loader, GPTQMarlinWeightsLoader) and can_use_marlin_moe_gemm(...):
            cls = GPTQMarlinSparseMoELayer
        else:
            raise ValueError(...)
        self.moe = cls(...)

    def forward(self, x: torch.Tensor, *, gating_output: torch.Tensor) -> torch.Tensor:
        return self.moe(x, gating_output=gating_output)
```

一句话：构造函数就是一条选择链，先看 loader 能不能支持，再实例化对应专家层；`forward()` 只是转发。  
重点看：`layers/moe/__init__.py`、`layers/moe/unquantized.py`、`layers/moe/fp8.py`、`layers/moe/gptq_marlin.py`。

---

专家层算的是模型内部张量；到了批次级别，还要把变长请求的 block table 整理成内核能读的元数据。

## 卡片 5：**`metadata_kernels.py`：批次元数据的张量打包**

这是推理批次进入 attention 前的“装箱工”。它把每个请求的 `block_tables` 从二维补齐格式压成 ragged 一维格式，给 FlashInfer 之类的内核使用；也负责把新 token、位置 id、slot 索引写进连续张量。关键函数 `block_tables_to_ragged()` 先判断 `has_triton()`：有 Triton 就启动 `triton_block_tables_to_ragged`，否则用 Python 循环兜底。它押注的数据结构是 `block_tables` 和 `cu_seqlen` 这组“按请求切段”的索引，后面的内核都按这套切段读数据。

```python
# server/text_generation_server/models/metadata_kernels.py:50-98
def block_tables_to_ragged(...):
    total_len = sum(input_lengths) + sum(cache_lengths)
    block_tables_ragged = torch.empty(
        total_len, dtype=torch.int32, device=block_tables.device
    )

    if has_triton():
        cu_seqlen = input_lengths_tensor.new_zeros(input_lengths_tensor.shape[0] + 1)
        torch.cumsum(input_lengths_tensor + cache_lengths_tensor, out=cu_seqlen[1:], dim=0)

        def grid(meta):
            return (
                triton.cdiv(max_current_length, meta["BLOCK_SIZE"]),
                len(cache_lengths),
            )

        triton_block_tables_to_ragged[grid](
            cu_seqlen, block_tables, block_tables_ragged,
            block_tables.shape[1], BLOCK_SIZE=256,
        )
    else:
        offset = 0
        for i, (input_length, cache_length) in enumerate(zip(input_lengths, cache_lengths)):
            seq_len = cache_length + input_length
            block_tables_ragged[offset : offset + seq_len] = block_tables[i][:seq_len]
            offset += seq_len
    return block_tables_ragged
```

一句话：这是一张“有 Triton 走内核、没有就退循环”的路径图，输出是后续 attention 直接消费的 ragged block table。  
重点看：`models/metadata_kernels.py`、`layers/attention/common.py`、`layers/attention/kv_cache.py`。

---

## 收尾卡：其余模块是导出表、常量或纯配置

剩下的模块不承担请求/调用控制流，最多只有导入期的小分派或纯数据声明。`layers/__init__.py` 和 `layers/marlin/__init__.py` 是“把常用类摆到台面上”的导出表；`layers/compressed_tensors/__init__.py` 只重导出 `CompressedTensorsLoader`；`layers/awq/quantize/__init__.py` 只有按 `SYSTEM` 选 `WQLinear` 的小分支，不驱动主调用流程；`models/custom_modeling/__init__.py` 是空文件；`server/exllamav2_kernels/exllamav2_kernels/config.h` 是编译期位宽/行数常量；`gemma3/configuration_gemma3.py` 和 `idefics_config.py` 是模型配置 dataclass，只保存超参数；`.pre-commit-config.yaml` 是仓库工具配置。`backends/gaudi/` 下的同名模块是 HPU 侧镜像，职责相同，只是把 CUDA/ROCm 内核换成了 HPU 内核。

## 3. Trace one real request through the modules

> 选择追踪：标准 CUDA server 路径的一次普通 decoder-only 文本生成请求（单条 prompt，先 prefill 再逐 token decode）。这是 TGI 最中心、最常跑的操作；Gaudi/HPU 是同一请求的硬件后端变体。  
> 说明：抓取片段缺少 HTTP/gRPC 入口、sampler 和 tokenizer，因此库内入口从 `get_model()`/模型 forward 边界切入，出口到“token id 值”为止；最后一步说明 server 如何把它变成 UTF-8 bytes。长文件行号为近似行。

---

**1. 库先导入公开的层 API，请求会用到哪些“积木”在这里定下来**（`server/text_generation_server/layers/__init__.py` L1-L9，tier: package import）

```python
from text_generation_server.layers.tensor_parallel import (
    TensorParallelColumnLinear,
    TensorParallelRowLinear,
    TensorParallelEmbedding,
)
from text_generation_server.layers.linear import (
    get_linear,
    FastLinear,
)
```

解释：模型代码从这里拿线性层、embedding、LoRA 等基础层；这是“从 import 开始”的入口。

**2. 请求的模型 ID 被模型工厂变成具体 `Model` 对象**（`server/text_generation_server/models/__init__.py` L≈600，tier: model factory）

```python
def get_model(
    model_id: str,
    lora_adapter_ids: Optional[List[str]],
    ...
) -> Model:
    global FLASH_ATTENTION
    if speculate is not None:
        set_speculate(speculate)
```

解释：`get_model()` 根据模型类型、量化方式和硬件能力选 `FlashCausalLM` 等实现；模型通常加载一次，后续请求复用；`speculate` 控制是否启用推测解码。

**3. 普通 decode 选中 paged attention 和 KV cache 实现**（`server/text_generation_server/layers/attention/__init__.py` L9-L26，tier: attention dispatch）

```python
if SYSTEM == "cuda":
    from .cuda import (
        SUPPORTS_WINDOWING,
        attention,
        paged_attention,
    )
...
from .kv_cache import KVCache, get_kv_scales
```

解释：`SYSTEM` 决定走 CUDA、ROCm 还是 IPEX；普通 decode 会调用 `paged_attention`，历史 K/V 存在 `KVCache` 的分页里。

**4. 给新 token 发“座位号”和“历史位置号”**（`server/text_generation_server/models/metadata_kernels.py` L121-L137，tier: metadata kernel）

```python
def prepare_position_slot_ids(...):
    def grid(meta):
        return (
            triton.cdiv(max_input_length, meta["BLOCK_SIZE"]),
            len(cache_lengths),
        )
    triton_prepare_position_slot_ids[grid](
        cache_lengths, cu_seqlen, cu_slots, position_ids, slot_indices, BLOCK_SIZE=256
    )
```

解释：Triton kernel 并行写 `position_ids`（第几个 token）和 `slot_indices`（KV cache 哪一格），像给每个 token 分座位；`block_tables_to_ragged` 也会把 block table 转成 attention 能顺序读的格式。

**5. Paged attention 读历史、写当前，产出每层 hidden state**（`server/text_generation_server/layers/attention/__init__.py` L26-L35，tier: KV cache / attention）

```python
from .kv_cache import KVCache, get_kv_scales

__all__ = [
    "attention",
    "get_kv_scales",
    "paged_attention",
    ...
]
```

解释：`paged_attention` 用 block table 找到历史 KV 页，`KVCache` 保证当前 K/V 写回；实际 CUDA kernel 在 `.cuda` 中，抓取片段未展开。

**6. 若模型是 MoE，路由器只把 token 送给 top-k 个专家**（`server/text_generation_server/layers/moe/__init__.py` L≈160，tier: MoE）

```python
if self.n_expert_group is not None and self.topk_group is not None:
    topk_weights, topk_ids = grouped_topk(
        x, gating_output, self.topk, ...
    )
else:
    topk_weights, topk_ids = fused_topk(
        x, gating_output, self.topk, self.renormalize
    )
...
out += h * weights[:, i].view(-1, 1)
```

解释：`DenseMoELayer` 先算所有专家再加权；生产路径更多用 `SparseMoELayer.forward` 委托 fused kernel，只算被选中的专家，避免浪费。

**7. 量化/线性层把 hidden state 变成词表 logits**（`server/text_generation_server/layers/gptq/__init__.py` L36-L65，tier: linear/quantization）

```python
def get_linear(self, bias: torch.Tensor):
    if self.use_awq_kernel:
        from text_generation_server.layers.awq.quantize import WQLinear
        return WQLinear(...)
    elif self.use_exllama:
        from text_generation_server.layers.gptq import ExllamaQuantLinear
        return ExllamaQuantLinear(self, bias)
    else:
        from .triton import QuantLinear
        return QuantLinear(...)
```

解释：GPTQ/AWQ 权重不是普通矩阵，`get_linear` 选对 kernel；未量化模型走 `layers/linear.get_linear`；最后 `lm_head` 产出整个词表的 logits。

**8. 采样出的 token id 被写回下一步输入，最终由 server 编码成 UTF-8 bytes**（`server/text_generation_server/models/metadata_kernels.py` L95-L119，tier: decode loop）

```python
triton_copy_next_input_ids_inplace[grid](
    all_input_ids,
    cache_lengths,
    input_lengths,
    prompt_lengths,
    next_input_ids,
    cu_accepted_ids,
    all_input_ids.shape[1],
    BLOCK_SIZE=16,
)
```

解释：`next_input_ids`（采样到或推测验证后的 token id）被复制进 `all_input_ids` 继续 decode；遇到 EOS/长度上限后，server 的 tokenizer 再 detokenize 并 `.encode("utf-8")` 返回字节。sampler/tokenizer 源码不在抓取片段中，但库内返回值就是 token id。

---

### 变体请求

1. **普通 dense 模型（如非 MoE 的 Llama/Mistral）**  
   第 6 步不执行；attention、metadata、KV cache 相同，MLP 改用 `TensorParallelColumnLinear` / `TensorParallelRowLinear`。  
2. **GPTQ/AWQ 量化请求**  
   第 7 步变化最大：`GPTQWeightsLoader` 先读 `qweight`、`qzeros`、`scales`，`GPTQWeight.get_linear` 再选 `WQLinear`、`ExllamaQuantLinear` 或 Triton `QuantLinear`；CUDA 上还可能走 `can_use_gptq_marlin` 重打包到 Marlin。  
3. **长上下文或连续批处理 decode**  
   第 4 步的 `block_tables_to_ragged`、`prepare_position_slot_ids`、`slots_filtering` 更突出；第 5 步 paged attention 要跨更多 block 读历史 KV。  
4. **推测解码（speculative decoding）**  
   `layers/__init__.py` 暴露 `SpeculativeHead`；第 8 步的 `cu_accepted_ids` 会一次写回多个被接受的 draft token，而不是只写一个采样 token。  
5. **Gaudi/HPU 后端请求**  
   第 3 步不走 `.cuda`，而走 `backends/gaudi/server/text_generation_server/layers/attention/hpu.py`；第 7 步 AWQ 走 `layers/awq/quantize/hpu.py`，并且 Gaudi 的 `layers/__init__.py` 还暴露 `Fp8Linear`。
