# 库与框架结构 — TensorRT-LLM

> Lens：`ch13-libraries-frameworks` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：22 个（tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/cross_layer_expert_prefetch/__init__.py, tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/indexer_layer_front/__init__.py, tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/kernels/k3_moe_engines/__init__.py, tensorrt_llm/_torch/modeling_v2/models/minimax_m3/kernels/attention/index_score_runtime.py, tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp4/kernels/hoist/tp4c1/api/__init__.py, tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp4/kernels/hoist/tp4c1/kernels/moe/engine/__init__.py, tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp4/kernels/hoist/tp4c1/kernels/moe/engine/fused/__init__.py, tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp4/kernels/hoist/tp4c1/runtime/__init__.py…）

## 1. Map every module into the library's own tiers

## 范围说明

下面只根据给定爬取片段建图；完整 TRT-LLM 中还有大量文件未出现在输入里。箭头右边的“未给出”表示该 import 目标不在本次输入中，不代表库里不存在。行数按爬取内容计，末尾空行不计；`modelConfig.h` 是截断片段，按已有 284 行计。

---

## 依赖图：谁 import 谁

```text
GLM_PREFETCH
  -> ...dispatch                         (未给出)
  -> .spec_experts                       (未给出)

GLM_INDEXER_FRONT
  -> ...native_ops                       (未给出)
  -> ...dispatch.register                (未给出)
  -> .cp_indexer_decode                   (未给出)
  -> .query_proj                          (未给出)
  -> .rope                                (未给出)

M3_INDEX_RUNTIME
  -> cutlass
  -> torch
  -> cutlass.cute
  -> tensorrt_llm.logger
  -> .m3_index_score                      (未给出)
  -> tensorrt_llm._torch.kernels.blackwell.cute_ptx_utils  (方法内，未给出)
  -> tensorrt_llm._utils                  (方法内，未给出)

TP4C1_API
  -> .contracts                           (未给出)
  -> .ctx                                 (未给出)
  -> .modules                             (未给出)
  -> .params                              (未给出)
  -> .pdl                                 (未给出)
  -> .stage                               (未给出)
  -> .variant                             (未给出)

PY_MODEL_CONFIG
  -> dataclasses
  -> typing
  -> .._utils                             (未给出)
  -> ..llmapi.kv_cache_type               (未给出)
  -> ..quantization                       (未给出)

CPP_MODEL_CONFIG
  -> tensorrt_llm/common/assert.h
  -> tensorrt_llm/common/logger.h
  -> tensorrt_llm/common/quantization.h
  -> tensorrt_llm/runtime/common.h
  -> tensorrt_llm/runtime/loraModule.h
  -> tensorrt_llm/runtime/speculativeDecodingMode.h
  -> tensorrt_llm/runtime/speculativeDecodingModule.h
  -> tensorrt_llm/common/tllmDataType.h
  -> <array>

无出边、只做包声明或文档说明的文件：
KIMI_K3_MOE
MOE_ENGINE
MOE_FUSED
TP4C1_RUNTIME
M3_LAYER_TP8
GLM5_LAYERS
GLM_KERNELS
GLM_ACT
GLM_ATTN_K
GLM_COMM
GLM_COMMON
GLM_ELEM
```

`.claude/*.md` 是参考文档，不是可 import 的运行时模块；它们不进入上面的 import 图。

---

## Tier 1 — 入口与公共契约：把“调用哪个名字”稳定下来，并给出运行时配置的数据形状。

**Tier 1 是模型 setup 或外部代码最先碰到的面。** 这里大多数文件都很薄，复杂实现被推到同包的其他文件里。

- `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/cross_layer_expert_prefetch/__init__.py` (29 行)  
  把 `link_layers` 和 `join` 注册到 `dispatch`，让模型的 `setup_aliases` 和 forward 末尾能找到跨层专家预取钩子。设计选择：`__init__.py` 只做注册和导出，真正的每层钩子放在 `spec_experts`，所以入口稳定、实现可换。

- `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/indexer_layer_front/__init__.py` (53 行)  
  注册 `dsa_proj`、`mla_rope_generation`、`cp_indexer_decode` 三个入口，并导出 `IndexerFrontConfig` 和 `IndexerFrontQueryProjection`。设计选择：三个 fork 共用一个包名，调用方只认 dispatch 名字，不需要 import 子模块。

- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp4/kernels/hoist/tp4c1/api/__init__.py` (53 行)  
  这是 `tp4c1` 的 Slot API 门面，重新导出 contracts、ctx、modules、params、pdl、stage、variant，并给出 `API_VERSION="2.3"`。设计选择：文件头明确写“Import from here, not from submodules”，用 `__all__` 固定公共面。

- `tensorrt_llm/runtime/model_config.py` (103 行)  
  定义 Python 侧 `ModelConfig` dataclass，承载 batch、层数、KV cache、量化、LoRA、Mamba/RNN 等运行时配置。设计选择：`from_model_config_cpp` 允许从 C++ 绑定构造一个“部分初始化”的 Python 配置，Python 和 C++ 字段可以不完全一致。

- `cpp/include/tensorrt_llm/runtime/modelConfig.h` (284 行，截断片段)  
  C++ 侧 `ModelConfig`，定义模型变体、层类型、KV cache 类型、RnnConfig，并用 `getFirstLocalLayer`、`getNbLayers`、`getNbAttentionLayers` 等方法计算 pipeline parallel 下的层分配。设计选择：层拆分和 LoRA 层计数放在配置类里，运行时问配置要答案，而不是在各处重算。

列出本层文件：

```bash
ls \
  tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/{cross_layer_expert_prefetch,indexer_layer_front}/__init__.py \
  tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp4/kernels/hoist/tp4c1/api/__init__.py \
  tensorrt_llm/runtime/model_config.py \
  cpp/include/tensorrt_llm/runtime/modelConfig.h
```

---

## Tier 2 — 目标模型的内部装配：把模型目录映射成内核子包和 layer 命名空间。

**第一层解决“从哪里进来”，这一层解决“模型目录里的内核怎么分组”。** 这里很多 `__init__.py` 只是包声明，设计意图是让 import path 本身表达结构，并避免一 import 包就拉起重依赖。

- `tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/layers/__init__.py` (3 行)  
  声明 GLM5-Next 的 layers 包，说明里面有 KDA、sparse MLA、FFN 和 mHC。设计选择：layer 包只做命名空间，具体实现按 layer 类型分文件。

- `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/__init__.py` (7 行)  
  说明该 target 的 CuTe DSL kernels 按 `ops/` 类别拆成子包，`common/` 放多个类别共用的 helper。设计选择：用目录约定表达 kernel 分类，不在根 `__init__` 里汇总 import。

- `.../glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/activation/__init__.py` (2 行)  
  空包声明，给 activation kernel 一个 import path。设计选择：保持空 `__init__`，避免 import 包时编译或加载内核。

- `.../kernels/attention/__init__.py` (2 行)  
  空包声明，给 attention kernel 一个命名空间。设计选择同上：包边界清晰，加载惰性。

- `.../kernels/comm/__init__.py` (2 行)  
  空包声明，给通信 kernel 一个命名空间。设计选择：目录名直接成为 API 的一部分。

- `.../kernels/common/__init__.py` (2 行)  
  空包声明，放跨类别共享 helper。设计选择：把“共用”显式放在 `common`，减少类别之间的横向 import。

- `.../kernels/elementwise/__init__.py` (2 行)  
  空包声明，给 elementwise kernel 一个命名空间。设计选择：kernel 类别与子包一一对应。

- `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/kernels/k3_moe_engines/__init__.py` (2 行)  
  Kimi K3 MoE engines 的包占位。设计选择：只给目录一个 import 身份，不在这里拉起 engine 实现。

- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/kernels/m3_layer/__init__.py` (14 行)  
  Minimax M3 的 layer 包占位，只有 license 头。设计选择：包声明与实现分离，layer 代码放在同目录其他文件。

- `.../tp4c1/kernels/moe/engine/__init__.py` (3 行)  
  说明 MoE engine 把 routed experts、shared expert、combine 以及“推入下一个 front”放在一个 kernel 里。设计选择：一个 engine 包对应一次融合的 MoE 执行单元。

- `.../tp4c1/kernels/moe/engine/fused/__init__.py` (3 行)  
  说明这里是 host launch 代码和按配置加载的 CuTe DSL kernel。设计选择：host 侧 launch 与 device 侧 kernel 放在同一 fused 子包，但职责分开。

- `.../tp4c1/runtime/__init__.py` (3 行)  
  说明 runtime 包管 arenas、comm arena、preload、receipt、BuildContext，并注明 `debug.py` 是唯一读环境变量的地方。设计选择：把环境变量读取收口到一个文件，方便排查和替换。

列出本层文件：

```bash
ls \
  tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/layers/__init__.py \
  tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/__init__.py \
  tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/kernels/{activation,attention,comm,common,elementwise}/__init__.py \
  tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/kernels/k3_moe_engines/__init__.py \
  tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp8/kernels/m3_layer/__init__.py \
  tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp4/kernels/hoist/tp4c1/kernels/moe/engine/__init__.py \
  tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp4/kernels/hoist/tp4c1/kernels/moe/engine/fused/__init__.py \
  tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp4/kernels/hoist/tp4c1/runtime/__init__.py
```

---

## Tier 3 — 内核编译核心：把配置变成可缓存的 CuTe kernel，并让多个 decode step 复用一次编译。

**装配层只摆目录；真正把配置变成可运行 kernel 的代码在这一层。** 在给定文件里，这一层最实质的模块是 `IndexScoreRunner`。

- `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/kernels/attention/index_score_runtime.py` (127 行)  
  `IndexScoreRunner` 判断当前 GPU、dtype、head dim、page size、decode query 长度是否支持 index scorer；然后用 CuTe fake tensor 构造 `IndexDecodeScoreKernel` 并 `cute.compile`，结果按 `(q_dtype, num_heads, max_decode_query_len, head_dim, split_k, early)` 缓存在 `kernel_cache`。设计选择：batch、query-token 数、page 数、block-table 宽度保持 symbolic，所以同一个编译结果可以服务该 key 下多个 decode step。

列出本层文件：

```bash
ls tensorrt_llm/_torch/modeling_v2/models/minimax_m3/kernels/attention/index_score_runtime.py
```

---

## Tier 4 — 外部依赖：库自己的代码脚下的 DSL、运行时和头文件。

**前三层都是库自己的代码；这一层是它们依赖的外部工具和基础头文件。** 这里不按库内模块分 tier，只列依赖角色。

- `cutlass` / `cutlass.cute`：CuTe DSL、fake tensor、`cute.compile`、TMA 相关布局和编译选项。`index_score_runtime.py` 的编译核心全靠它。
- `

## 2. Open each module and find the data structure it bets on

## **`ModelConfig`：启动时决定“每张卡分到哪些层”的设置对象**

这是你在启动引擎时最终会读到的设置对象：它告诉 runtime 模型有多少层、每层是 attention 还是 recurrent，以及在 pipeline parallel（把模型按层切到多张 GPU）下本 rank 应该分到哪些层。它不跑模型，但后面所有 layer 计数、LoRA 层分配、KV cache 形状都从它这里拿答案。这个模块押在 `mLayerTypes` 这个“按 layer 顺序排列的枚举数组”上；`countLocalLayers()` 只是在这个数组的一个切片里数某类层出现几次。如果 `mLayerTypes` 为空，代码会退化到“均匀分布”假设，所以混合层模型要特别小心。C++ 的 `ModelConfig` 是原生实现，Python 的 `@dataclass ModelConfig` 是给 Python 侧看的镜像和转换入口。

```
// cpp/include/tensorrt_llm/runtime/modelConfig.h:156-173
[[nodiscard]] SizeType32 countLocalLayers(
    LayerType layerType, SizeType32 pipelineParallelism = 1, SizeType32 pipelineParallelismRank = 0) const
{
    TLLM_CHECK_WITH_INFO(pipelineParallelism > 0, "Invalid pipelineParallelism: %d", pipelineParallelism);
    auto const firstLocalLayer = getFirstLocalLayer(pipelineParallelism, pipelineParallelismRank);
    auto const numLocalLayers = getNbLayers(pipelineParallelism, pipelineParallelismRank);
    auto const firstLocalLayerIt = mLayerTypes.cbegin() + firstLocalLayer;
    return std::count(firstLocalLayerIt, firstLocalLayerIt + numLocalLayers, layerType);
}

[[nodiscard]] SizeType32 getFirstLocalLayer(
    SizeType32 pipelineParallelism = 1, SizeType32 pipelineParallelismRank = 0) const
{
    auto const numBaseLayers = mNbLayers / pipelineParallelism;
    auto const numExtraLayers = mNbLayers % pipelineParallelism;
    // If num_layers % pp_size = n != 0, first n ranks get one extra layer
    return pipelineParallelismRank * numBaseLayers + std::min(pipelineParallelismRank, numExtraLayers);
}
```

一句话：层归属完全由 `mLayerTypes` 和 pipeline parallel 的除法取余决定；这就是 `ModelConfig` 押的数据结构。  
接着看：`cpp/include/tensorrt_llm/runtime/modelConfig.h`、`tensorrt_llm/runtime/model_config.py`。

---

## **`IndexScoreRunner`：decode 时 index-score kernel 的编译与缓存调度器**

上一张卡看的是配置如何分层的静态决定；这张卡接着负责的是运行前把 index-score kernel 编译成可复用变体。它是 decode 阶段 index scorer 的“编译调度器”：先判断当前 GPU、dtype、head dim、page size 是否支持，再按 dtype、head 数、query 长度、head dim、split_k、early issue 这些参数编译并缓存 kernel。它押在 `kernel_cache` 这个 dict 上，key 是那组参数元组；同一个 key 的后续 decode step 直接复用编译结果，不会重复编译。`is_supported()` 把不支持的形状挡在门外，`_compile()` 只在 cache miss 时干活。

```
# tensorrt_llm/_torch/modeling_v2/models/minimax_m3/kernels/attention/index_score_runtime.py:53-75
    @classmethod
    def _compile(
        cls,
        q_dtype: torch.dtype,
        num_heads: int,
        max_decode_query_len: int,
        head_dim: int,
        split_k: int,
        early: bool,
    ) -> None:
        from tensorrt_llm._torch.kernels.blackwell.cute_ptx_utils import TORCH_TO_CUTE_DTYPE

        key = (q_dtype, num_heads, max_decode_query_len, head_dim, split_k, early)
        if key in cls.kernel_cache:
            return
        cute_dtype = TORCH_TO_CUTE_DTYPE[q_dtype]
        page_size = cls.SUPPORTED_PAGE_SIZE
        sym_total_tokens = cute.sym_int()
        sym_batch = cute.sym_int()

        # 16-element divisibility on every non-innermost stride is what the TMA descriptors for Q and K assume.
        def _sym_stride():
            return cute.sym_int64(divisibility=16)
```

一句话：`key` 元组 + `kernel_cache` 就是整套编译复用逻辑；命中就返回，不命中才进入 CuTe 编译。  
接着看：`tensorrt_llm/_torch/modeling_v2/models/minimax_m3/kernels/attention/index_score_runtime.py`、同目录的 `m3_index_score.py`。

---

## **`indexer_layer_front`：把 full-layer query front 挂到 dispatch 表**

kernel 编译缓存解决的是算子级选择；这张卡再往上走一层，负责把 full-layer query front 的三条实现挂到 dispatch 表里。对使用者来说，这就是“按名字拿实现”的入口：`dsa_proj` 管 absorbed query 投影，`mla_rope_generation` 管 MLA 的 rope 生成，`cp_indexer_decode` 管跨 rank 的 decode indexer。它押在 `register(...)` 维护的 dispatch 表上，key 是 `(module_name, entry_point)`；调用方只认名字，不直接 import 具体 kernel。这个文件本身很薄，真正的计算在 `query_proj.py`、`rope.py`、`cp_indexer_decode.py` 里。

```
# tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/indexer_layer_front/__init__.py:15-24,37-45
"""indexer_layer_front: the full-layer query front.

Requires ``absorbed_query``, ``indexer_topk``, ``draft_absorbed_query``, ``rope_kv_append`` and
``cross_rank_topk`` (the selector closure). Three forks, each byte-identical to the package it
forks:

* ``query_proj.dsa_proj``: absorbed_query's / draft_absorbed_query's full-layer query kernel
  (``kernels.front_qproj_indexer_kernel``) triggering its dependents after
  each program's last global load and reading positions after its wait.
"""
from ... import native_ops
from ...dispatch import register
from .cp_indexer_decode import try_cp_indexer_decode
from .query_proj import IndexerFrontConfig, IndexerFrontQueryProjection, dsa_proj
from .rope import mla_rope_generation

register("indexer_layer_front", "dsa_proj", dsa_proj)
register("indexer_layer_front", "mla_rope_generation", mla_rope_generation)
register("indexer_layer_front", "cp_indexer_decode", try_cp_indexer_decode)
```

一句话：三个 `register(...)` 是这张卡的全部控制流：把名字映射到函数；具体 query/rope/CP decode 逻辑在三个子模块。  
接着看：`indexer_layer_front/query_proj.py`、`rope.py`、`cp_indexer_decode.py`。

---

## **`cross_layer_expert_prefetch`：跨层 MoE expert 预取的生命周期钩子**

单层 query front 是“这一层怎么算”；这张卡把视角拉到跨层，负责在模型 setup 和 forward 结束时安排 MoE expert 预取。它的用户可见效果是：在 MoE 模型里提前把下一层可能用到的 routed expert 权重拉到 L2 缓存，减少真正计算时的等待。它押在每个 MoE layer 的 `_expert_prefetch_link` 上：`link_layers()` 在 setup 时把 `ExpertPrefetchLink` 挂到各层，`join()` 在目标模型 forward 结束时收尾。这个 `__init__.py` 只做导出和注册，钩子方法的实现都在 `spec_experts.py`。

```
# tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/kernels/cross_layer_expert_prefetch/__init__.py:15-29
"""cross_layer_expert_prefetch: cross-layer speculative routed-expert L2 prefetch.

Registered entry points: ``link_layers(layers, num_hidden_layers)`` (from the
model's ``setup_aliases``) and ``join()`` (end of the target model's forward).
Per-layer hooks are methods of the ``ExpertPrefetchLink`` bound to each MoE layer
as ``_expert_prefetch_link``.
"""

from ... import dispatch
from .spec_experts import ExpertPrefetchLink, config, join, link_layers

dispatch.register("cross_layer_expert_prefetch", "link_layers", link_layers)
dispatch.register("cross_layer_expert_prefetch", "join", join)

__all__ = ["ExpertPrefetchLink", "config", "join", "link_layers"]
```

一句话：`dispatch.register` 把 `link_layers` 和 `join` 挂到跨层预取的入口；真正的每层钩子在 `spec_experts.ExpertPrefetchLink`。  
接着看：`cross_layer_expert_prefetch/spec_experts.py`，本文件只负责导出和注册。

---

## **汇总卡：剩下的都是门面、命名空间和参考资料，不掌握控制流**

- `tp4c1/api/__init__.py` 是 Slot API 的门面，只 re-export `Contract`、`BuildCtx`、`Stage`、`Variant`、`PdlSpec` 等类型；没有执行逻辑。
- 一组只有版权头或一句 docstring 的 `__init__.py`：`k3_moe_engines`、`glm_5_2.../kernels/{activation,attention,comm,common,elementwise}`、`minimax.../moe/engine`、`.../moe/engine/fused`、`.../runtime`、`glm5_next/.../layers`、`m3_layer`。它们是包边界/命名空间，告诉读者内核按 ops 分类或层按组件分类，但文件本身没有分支、循环或调用。
- `glm_moe_dsa/.../kernels/__init__.py` 只有说明“每个 subpackage 对应一个 `ops/` 类别，`common/` 放共享 helper”，也不掌握控制流。
- `.claude/skills/.../api-core.md`、`api-runtime-utils.md`、`kernel-triton-writing/.../api-core.md` 和 `perf-regression-cookbook/.../model-engine-per-request-attr-overhead.md` 是 API 参考/性能案例文档，不是运行时代码；它们描述怎么写 kernel 或怎么排查回归，不会在请求路径上执行。

结论：上面四张卡覆盖了配置决策、kernel 编译缓存、单层 dispatch、跨层预取生命周期；其余模块都是门面、空包标记、docstring 或文档，没有 request/call control flow。

## 3. Trace one real request through the modules

## 选定的 common-case

我选 **一次 `IndexScoreRunner._compile(...)` 的新变体编译请求**。  
理由：给定样本里大量文件只是 `__init__.py` 注册壳或包文档，看不到完整模型 forward；而 `index_score_runtime.py` 是少数能从入口参数一路走到 `cute.compile`、最终产出 GPU 可执行字节的闭合路径。它服务的是 decode 阶段的 index scorer：同一组 `(dtype, heads, query length, head dim, split_k, early)` 首次编译，之后命中缓存。

最终“bytes”不是 HTTP 响应，而是 `cute.compile` 生成的 GPU 可执行体；运行时它会把 `Float32` score 写回 score 缓冲区，供注意力选择器使用。

---

**1. 导入先接上编译器与内核类**（`index_score_runtime.py` L8-L14，Tier 0: import boundary）：  
Python 导入时并不执行 GPU 内核，只是把 CuTe DSL 编译器、CUTLASS 类型和实际 kernel 类绑定进来；像先把车床和图纸装好。

```python
import cutlass
import torch
from cutlass import cute

from tensorrt_llm.logger import logger
from .m3_index_score import IndexDecodeScoreKernel
```

解释：`cute` 是后续编译入口，`IndexDecodeScoreKernel` 是待编译的 GPU kernel 描述。

---

**2. 编译请求到达入口：先查缓存表**（`index_score_runtime.py` L65-L67，Tier 1: runtime API）：  
用户要的是一份可复用的 GPU 程序，不是每次重新解释 Python；入口先把六个参数压成 cache key，命中就直接返回。

```python
key = (q_dtype, num_heads, max_decode_query_len, head_dim, split_k, early)
if key in cls.kernel_cache:
    return
```

解释：只有“新变体”才继续往下编译；cache hit 时后面所有编译步骤都不发生。

---

**3. 跨进 CuTe 类型系统：把 PyTorch 参数翻译成编译期规则**（`index_score_runtime.py` L68-L75，Tier 2: CuTe compile setup）：  
这里把 PyTorch 的 dtype 翻成 CuTe dtype，并用符号整数表示运行时才知道的维度；`divisibility=16` 是在满足 TMA 的访存对齐要求。

```python
cute_dtype = TORCH_TO_CUTE_DTYPE[q_dtype]
page_size = cls.SUPPORTED_PAGE_SIZE
sym_total_tokens = cute.sym_int()
sym_batch = cute.sym_int()

def _sym_stride():
    return cute.sym_int64(divisibility=16)
```

解释：`symbolic int` 是“编译时未知、运行时才定”的整数；这样 batch、token 数、page 数可以留到运行时变化。

---

**4. 创建 fake tensors：给编译器看的“形状模具”**（`index_score_runtime.py` L77-L100，Tier 2: CuTe compile setup）：  
真实数据还没来，编译器只需要知道张量的形状、步幅、对齐和 dtype；fake tensor 就是没有数据的占位张量。

```python
q_fake = cute.runtime.make_fake_tensor(
    cute_dtype,
    (sym_total_tokens, num_heads, head_dim),
    stride=(_sym_stride(), _sym_stride(), 1),
)
...
fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
```

解释：Q/K、block table、score、sequence length 都先以“模具”形式描述；因此一份编译结果能服务很多 decode step。

---

**5. 选调度策略并实例化 kernel**（`index_score_runtime.py` L101-L112，Tier 2: CuTe compile setup）：  
真正决定 GPU 代码形态的 flags 在这里进入 kernel：是否 early issue、预取深度、是否 prestage old block；不同选择会产生不同二进制。

```python
kernel = IndexDecodeScoreKernel(
    cute_dtype,
    num_heads,
    max_decode_query_len,
    split_k,
    head_dim,
    prefetch_old=True,
    early_issue=early,
    prefetch_depth=cls.EARLY_PREFETCH_DEPTH if early else 0,
    prestage_old=early and cls.PRESTAGE_OLD,
    early_trigger=cls.EARLY_TRIGGER,
)
```

解释：`early=True` 会限制/改变预取行为；它是 variant 请求里最直接会改编译结果的一个开关。

---

**6. 跨进编译器：`cute.compile` 生成 GPU 程序并放入缓存**（`index_score_runtime.py` L117-L126，Tier 3: CuTe compiler）：  
这是从 Python 设置跨到 CUTLASS/CuTe 编译器的边界；编译器接收 kernel 描述和 fake tensors，产出可调用的编译对象。

```python
cls.kernel_cache[key] = cute.compile(
    kernel,
    q_fake,
    k_fake,
    bt_fake,
    score_fake,
    sl_fake,
    fake_stream,
    options="--enable-tvm-ffi",
)
```

解释：`_compile` 本身返回 `None`，真正产物被放进 `cls.kernel_cache[key]`；后续 decode step 直接复用这个 callable。

---

**7. 最终产物：cubin 字节与运行时的 score 输出**（`.claude/skills/kernel-cute-writing/references/api-core.md` L62-L72，Tier 4: GPU binary/runtime）：  
编译对象里带着 GPU 可执行字节；运行时用真实张量调用它，kernel 把 `Float32` score 写回 score 缓冲区，供后续选择器消费。

```python
compiled = cute.compile(fn, *args, options="")
compiled(*runtime_args)

# Access generated code
compiled.__ptx__    # PTX assembly string
compiled.__cubin__  # Binary kernel bytes
compiled.__mlir__   # MLIR IR string
```

解释：`__cubin__` 是最终 GPU 二进制字节；本样本的 `_compile` 只到“缓存可执行体”，launch 与写回由后续调用同一 callable 完成。

---

## 变体请求

1. **Cache hit：同一配置再次请求**  
   只点亮步骤 1 和步骤 2；步骤 2 的 `if key in cls.kernel_cache: return` 直接返回，不进入 CuTe 类型翻译、fake tensor 创建和编译。  
   原因：六个 key 参数完全相同，复用已有 cubin。

2. **`early=True` 与 `early=False` 切换**  
   步骤 2 的 key 不同，步骤 5 的 `early_issue`、`prefetch_depth`、`prestage_old` 改变，步骤 6 重新编译出不同 GPU 代码。  
   原因：early issue / prefetch 策略影响访存调度，必须生成不同二进制。

3. **`is_supported` 判定失败：head_dim/page_size/block_q 不满足**  
   在进入步骤 2 之前，`is_supported` 的返回条件就会失败，步骤 3-7 全部不执行，调用方走 fallback 路径。  
   原因：源码固定 `SUPPORTED_HEAD_DIM=128`、`SUPPORTED_PAGE_SIZE=IndexDecodeScoreKernel.BLOCK_K`，并限制 `num_heads * max_decode_query_len <= MAX_BLOCK_Q`。

4. **改变 `split_k`、`num_heads` 或 `max_decode_query_len`**  
   步骤 2 生成新 key，步骤 3-6 完整重跑，cache 中多一个编译变体；运行时再按新 key 取 callable。  
   原因：这些参数进入 kernel 模板和 fake tensor 形状，不能复用旧 cubin。

5. **dtype 不在 `TORCH_TO_CUTE_DTYPE` 中，或 GPU 不是 SM 100f**  
   `is_supported` 直接返回 `False`，不会走到 `cute.compile`；这是硬件/类型层面的快筛。  
   原因：CuTe 编译路径只支持映射表里的 dtype 和目标 SM。
