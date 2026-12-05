# 库与框架结构 — LMDeploy

> Lens：`ch13-libraries-frameworks` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：22 个（lmdeploy/pytorch/engine/model_agent/__init__.py, lmdeploy/hf_configs/__init__.py, lmdeploy/lite/apis/__init__.py, lmdeploy/lite/apis/calibrate.py, lmdeploy/lite/model/__init__.py, lmdeploy/lite/modeling/__init__.py, lmdeploy/pytorch/backends/ascend/model_config.py, lmdeploy/pytorch/configurations/__init__.py…）

## 1. Map every module into the library's own tiers

## 依赖图：从 import 开始

先看样本内真正的文件级依赖。**唯一直接指向另一个输入文件的 import 是**：

```text
lmdeploy/pytorch/engine/executor/base_worker.py
└── imports lmdeploy.pytorch.engine.model_agent
    └── lmdeploy/pytorch/engine/model_agent/__init__.py
        └── imports .agent（未在输入中展开）
```

其余输入文件大多依赖**未在样本中展开的 LMDeploy 内部模块**或第三方库，例如：

```text
engine/__init__.py            -> .engine, .engine_instance
cache_engine/__init__.py      -> .engine, .schema, .state
mp_engine/__init__.py         -> 懒加载 .zmq_engine, .ray_engine
configurations/__init__.py    -> .builder + 动态导入 configuration 子模块
kernels/__init__.py           -> .w8a8_triton_kernels
kernels/ascend/__init__.py    -> 懒加载 ..default, .apply_rotary_pos_emb, .fused_moe 等
lite/model/__init__.py        -> .mixtral, .qwen, .base
lite/apis/calibrate.py        -> lmdeploy.archs, lite.quantization, lite.utils, vl.model.builder
config_builder.py             -> lmdeploy.messages, pytorch.config, pytorch.transformers
executor/__init__.py          -> lmdeploy.messages, pytorch.config, .base, 懒加载具体 executor
executor/base_worker.py       -> model_agent, distributed, devices, disagg 协议
mp_engine/base_worker.py      -> messages, disagg 协议, 懒加载 engine_instance
```

一句话概括：**这个库的入口很薄，真正的复杂度集中在“配置构造、worker 包装、model agent、执行器选择”这一圈；再往下是分布式的数据协议和纯计算函数。**

---

## Tier 1 — 用户或上层首先碰到的公共入口与门面：先让人能构造、导入和调用。

这一层不是算法核心，而是把稳定名字暴露出来：`Engine`、`build_mp_engine`、`config_from_pretrained`、`calibrate`、内核公开函数。设计上普遍很薄，重要实现藏在同包的其他文件里。

`lmdeploy/pytorch/engine/__init__.py`（5 LOC）是 PyTorch 引擎的公共门面，只重新导出 `Engine` 和 `EngineInstance`。用户写 `from lmdeploy.pytorch.engine import Engine` 时看到的就是它；设计选择是“瘦 `__init__`”，避免一导入包就把引擎循环、worker 和重依赖全部拉起来。

`lmdeploy/pytorch/engine/mp_engine/__init__.py`（14 LOC）提供 `build_mp_engine()`，按 `backend` 字符串懒加载 `ZMQMPEngine` 或 `RayMPEngine`。它相当于“多进程/分布式引擎的选择开关”；设计选择是延迟 import，让一个后端的依赖不会拖累另一个后端。

`lmdeploy/hf_configs/__init__.py`（43 LOC）负责“先让 Transformers 正常读配置，失败再注册 LMDeploy 自带配置”的兜底路径。对用户来说，某些没有 `auto_map` 或 Transformers 原生不认识的模型也能加载；关键设计是 `config_from_pretrained()` 先走 `AutoConfig`，失败后读取 `model_type`、调用 `register_config()`，最后再退回 `PretrainedConfig`。

`lmdeploy/lite/apis/__init__.py`（1 LOC）只是 Lite API 包的命名边界，没有运行逻辑。设计选择是保持空 `__init__`，让具体 API 由调用方显式导入，减少 import 副作用。

`lmdeploy/lite/apis/calibrate.py`（输入截断，可见约 310 LOC）是量化和校准工作流的高层入口：它把模型架构名映射到 decoder layer、norm、head 名称，判断 LLM/VLM，加载 tokenizer 和模型，并把待校准层与 head 放到 CPU、其余层放到设备。用户角度，它服务于“给模型做校准/量化”的操作；关键设计是把大量模型家族差异放进 `LAYER_TYPE_MAP`、`NORM_TYPE_MAP`、`HEAD_NAME_MAP` 这类声明式表里，而不是散落在流程代码中。

`lmdeploy/lite/model/__init__.py`（9 LOC）导出 Lite 的 `MODELS` 注册表，并通过导入 `mixtral`、`qwen` 触发注册副作用。用户拿到的是一个统一模型注册入口；设计选择是“导入即注册”，因此这些子模块的 import 顺序和存在性会影响注册结果。

`lmdeploy/pytorch/kernels/__init__.py`（15 LOC）把 `w8a8_triton_kernels` 里的量化矩阵乘、per-channel/per-token 量化、RMSNorm 动态量化函数暴露成扁平 API。对模型算子来说，它是一组可直接 import 的优化内核名字；设计选择是用一个公开门面隐藏具体 Triton 实现文件。

列出这一层：`ls lmdeploy/pytorch/engine/__init__.py lmdeploy/pytorch/engine/mp_engine/__init__.py lmdeploy/hf_configs/__init__.py lmdeploy/lite/apis/__init__.py lmdeploy/lite/apis/calibrate.py lmdeploy/lite/model/__init__.py lmdeploy/pytorch/kernels/__init__.py`

---

## Tier 2 — 运行时编排与构造：把用户请求接到正确的进程、worker、输入队列和缓存配置上。

上一层的门面背后不是数学模型，而是“谁来执行、在哪个进程执行、配置怎么派生、worker 怎么启动”。这一层是请求真正进入系统时的胶水。

`lmdeploy/pytorch/engine/cache_engine/__init__.py`（12 LOC）导出 `CacheDesc`、`CacheEngine`、`StateCacheEngine`，是 KV cache 分配和生命周期管理的包门面。对用户来说它代表缓存能力入口；设计选择是把描述、状态、引擎拆到 `.schema`、`.state`、`.engine`，但保持稳定的导入路径。

`lmdeploy/pytorch/engine/model_agent/__init__.py`（54 LOC）定义 `build_model_agent()`，把模型路径、`ModelConfig`、`CacheConfig`、`BackendConfig`、`MiscConfig`、设备上下文和分布式上下文组装成 `BaseModelAgent`。它是 worker 侧模型执行对象的构造入口；设计选择是显式注入 `device_ctx` 和 `dist_ctx`，调用方没传时才从全局 manager 取当前上下文。

`lmdeploy/pytorch/engine/config_builder.py`（输入截断，可见约 258 LOC）里的 `ConfigBuilder` 把 `PytorchEngineConfig` 派生为 scheduler、cache、backend、dist、misc、MemDecode、SpecDecode 等配置。用户看到的是引擎配置，背后是大量默认值和约束；关键设计是把派生逻辑集中在一个 builder 里，并在需要时懒加载 `dflash_utils` 等特定路径。

`lmdeploy/pytorch/engine/executor/__init__.py`（约 280 LOC）是执行器总装配点：`build_executor()` 先校验 ReplaySSM、稀疏 MLA cache policy、DCP 量化限制，构造 `ModelConfig`，再根据 `uni`、`mp`、`ray` 选择具体 executor。对用户来说，它决定“这次请求在哪种执行后端里跑”；设计选择是先把不合法组合挡在模型和缓存分配之前，再延迟导入具体 executor。

`lmdeploy/pytorch/engine/executor/base_worker.py`（约 215 LOC）里的 `WorkerWrapperBase` 是 worker 侧生命周期包装：初始化进程组、构建 model agent、构建 cache/graph runner、转发 forward、收集输出、sleep/wakeup、处理 KV connector 和 PD disaggregation API。用户感知到的是“worker 能启动、能算、能停”；关键设计是它几乎不包含算法，只把调用委托给 `model_agent`，从而把 worker RPC 和模型执行分开。

`lmdeploy/pytorch/engine/mp_engine/base_worker.py`（约 270 LOC）是 MP/Ray 传输层基类：`StreamMailbox` 用单槽 mailbox 合并流式输出，`EngineInstancePool` 复用 `EngineInstance`，`EngineWorkerBase` 把 engine 方法暴露给远端 worker。用户角度，它支撑跨进程流式推理；设计选择是用原子 `drain()` 和可序列化的 `StreamError` 处理并发输出与错误传播。

`lmdeploy/pytorch/engine/model_agent/inputs_maker.py`（约 160 LOC）提供 `DefaultForwardInputsMaker` 和 `DPForwardInputsMaker`：前者直接从输入队列取数据，后者在没有真实请求时制造 dummy 输入，并在 sleep、预处理队列、attention-TP 集合通信之间做协调。用户角度，它保证 DP 场景下某个 rank 没请求也不会让其他 rank 卡住；关键设计是“真实输入优先、必要时 dummy 兜底”，同时通过 TP/DP collective 对齐状态。

`lmdeploy/pytorch/engine/model_agent/kv_connector.py`（47 LOC）是 model agent 和 KV connector 之间的薄钩子：开始 load、开始 save、结束并收集 `KVConnectorOutput`。用户看到的是 KV cache 连接器的接入点；设计选择是只传 `connector_step` 布尔值，把连接器协议细节留在 `lmdeploy.pytorch.kv_connector`。

`lmdeploy/pytorch/engine/model_agent/profiler.py`（95 LOC）里的 `AgentProfiler` 负责在 worker 上按延迟/持续时间启动 torch profiler，并导出 Chrome trace；Ascend 设备会走专门的 `_build_npu_profiler`。用户角度，它用于定位性能问题；关键设计是懒加载设备后端 profiler，并在 DP 且 `duration <= 0` 时直接禁用 profiler，避免不确定行为。

`lmdeploy/pytorch/configurations/__init__.py`（15 LOC）用 `pkgutil.walk_packages()` 自动导入所有 configuration 子模块，并导出 `AutoModelConfigBuilder`。用户角度看，它让模型配置 builder 自动注册；设计选择是“自动发现”而不是维护显式列表，因此新增子模块会通过 import 副作用进入注册表。

列出这一层：`ls lmdeploy/pytorch/engine/cache_engine/__init__.py lmdeploy/pytorch/engine/model_agent/__init__.py lmdeploy/pytorch/engine/config_builder.py lmdeploy/pytorch/engine/executor/__init__.py lmdeploy/pytorch/engine/executor/base_worker.py lmdeploy/pytorch/engine/mp_engine/base_worker.py lmdeploy/pytorch/engine/model_agent/inputs_maker.py lmdeploy/pytorch/engine/model_agent/kv_connector.py lmdeploy/pytorch/engine/model_agent/profiler.py lmdeploy/pytorch/configurations/__init__.py`

---

## Tier 3 — 可复用的核心原语与设备后端：尽量不依赖 engine/worker，也能被别的 runtime 或后端复用。

再往下剥，剩下的是“没有请求循环也能成立”的东西：纯 loss 计算、DP 元数据协议、Ascend 配置数学、内核懒加载表。它们越少 import 上层，越容易被 fork、测试或替换后端。

`lmdeploy/pytorch/engine/model_agent/scoring.py`（70 LOC）里的 `compute_input_ce_loss()` 计算每条序列的交叉熵和，用于 `Pipeline.get_ppl` 语义的评分，并支持 chunked prefill 通过 `prev_last_logit` 补算跨 chunk 边界。用户角度，它给出困惑度/评分所需的 loss；关键设计是纯 `torch` 函数，不 import engine，并且只保留标量归约，不把完整 `[num_tokens, vocab]` logits 搬下设备。

`lmdeploy/pytorch/engine/model_agent/dp_utils.py`（142 LOC）提供 `DistGatherScalar`、`DPForwardMeta`、`GatheredDPForwardMeta`，把 DP forward 的 `is_decoding`、`num_tokens`、`batch_size` 等元数据序列化并 all-gather。用户角度，它支撑数据并行时的步调协调；关键设计是用 dataclass 和按 spec/microbatch 开关选择字段，而不是传松散 dict。

`lmdeploy/pytorch/backends/ascend/model_config.py`（36 LOC）提供 Ascend 侧配置适配：`load_modelslim_config()` 读取 `quant_model_description.json` 并写入 `hf_config.quantization_config`，`configure_qwen3_5_states()` 计算 Qwen3.5 线性注意力需要的 state cache shape。用户角度，它让 Ascend 量化模型和特定模型结构能被共享 builder 正确配置；设计选择是由共享 builder 显式调用，而不是反向 import 上层，避免循环依赖。

`lmdeploy/pytorch/kernels/ascend/__init__.py`（34 LOC）是一张 Ascend 内核懒加载表：`apply_rotary_pos_emb`、`fused_moe`、`paged_attention_fwd`、`rms_norm` 等名字通过 `__getattr__` 在第一次访问时 import 具体实现。用户角度，它让 Ascend 内核可以按名字使用而不必一次性加载所有原生库；关键设计是 `_EXPORTS` 映射 + 懒加载，缺失的内核只在实际用到时报错。

`lmdeploy/lite/modeling/__init__.py`（1 LOC）只是 Lite modeling 的命名空间占位，没有运行逻辑。设计选择是保持空包，避免 import 时引入副作用，把具体 modeling 实现留给子模块。

列出这一层：`ls lmdeploy/pytorch/engine/model_agent/scoring.py lmdeploy/pytorch/engine/model_agent/dp_utils.py lmdeploy/pytorch/backends/ascend/model_config.py lmdeploy/pytorch/kernels/ascend/__init__.py lmdeploy/lite/modeling/__init__.py`

---

## Tier 4 — 外部依赖边界：LMDeploy 把脏活交给谁。

这一层不是 LMDeploy 自己的模块，而是它依赖的外部世界。`torch` 提供张量、CUDA 流和 `torch.distributed` 集合通信；`transformers` 提供 `AutoConfig`、`AutoTokenizer`、`PretrainedConfig`；Python 标准库的 `asyncio`、`json`、`pathlib`、`importlib`、`pkgutil`、`gc` 负责异步队列、文件读取、懒加载和垃圾回收调参。另一个容易混淆的边界是 `lmdeploy.utils`、`lmdeploy.messages`、`lmdeploy.archs`、`lmdeploy.pytorch.config` 等：它们不是 Tier 4 的外部库，而是**样本未展开的 LMDeploy 内部模块**。查看外部 import 边界可运行：`rg '^(from|import) (torch|transformers|asyncio|json|pathlib|importlib|pkgutil|gc|copy|os|functools)' lmdeploy`

---

## Engine call-out：真正“接到请求后干活”的模块

一个是 `lmdeploy/pytorch/engine/executor/__init__.py`。它的 `build_executor()` 决定请求最终进入 `uni`、`mp` 还是 `ray` 执行器，并在构造 `ModelConfig`、校验缓存策略之后才创建 executor。也就是说，**请求从配置世界进入执行世界的第一道真实分派发生在这里**。

另一个是 `lmdeploy/pytorch/engine/model_agent/__init__.py`。它的 `build_model_agent()` 构造 `BaseModelAgent`，而 `executor/base_worker.py` 的 `WorkerWrapperBase.build_model()` 正是调用它来建立 worker 侧模型执行对象。真正的 forward 算法在未展开的 `.agent` 里，但从样本可见的边界看，**model agent 是 worker 上承载模型执行的入口**。

## 2. Open each module and find the data structure it bets on

下面按启动链路走：**配置翻译 → 执行器选择 → worker 生命周期 → DP 输入控制 → 多进程流式输出**。每张完整卡都点出它押注的数据结构。

---

## **`engine/config_builder.py`：把用户配置翻译成引擎内部配置**

用户通常在 `PytorchEngineConfig` 里写 `max_batch_size`、缓存比例、投机解码方法等，这个文件负责把它们变成调度器、KV cache、后端、分布式和投机解码各自认识的配置对象。它不是单纯赋值：会按 `dp/tp/ep`、`dllm_block_length`、`cudagraph_capture_batch_sizes` 和 `speculative_config.method` 做分支，避免非法组合进入执行器。它押注的数据结构是 `PytorchEngineConfig`，所有内部配置都从这一份用户意图推导出来。

```python
# lmdeploy/pytorch/engine/config_builder.py:226-252
        def _build_draft_dist_ctx(dist_config, draft_arch):
            if speculative_config.method in ('deepseek_mtp', 'qwen3_5_mtp', 'hy3_mtp'):
                draft_dist_config = dist_config
            elif speculative_config.method == 'dflash':
                from lmdeploy.pytorch.spec_decode.dflash_utils import (
                    validate_dflash_dist_config,
                    validate_dflash_runtime_config,
                )
                validate_dflash_dist_config(dist_config)
                validate_dflash_runtime_config(cache_config=cache_config, backend_config=engine_config)
                draft_dist_config = copy.deepcopy(dist_config)
            elif speculative_config.method == 'eagle3' and draft_arch == _EAGLE3_DEEPSEEK_ARCH:
                draft_dist_config = dist_config
            else:
                draft_dist_config = DistConfig()
            return draft_dist_config

        specdecode_config = None
        if speculative_config is not None:
            draft_model = speculative_config.model
            if draft_model and not os.path.exists(speculative_config.model):
                draft_model = get_model(draft_model, engine_config.download_dir, engine_config.revision)
```

一句话：投机解码不是简单开关，而是按 `method` 选择并校验 draft 模型的并行上下文。重点看：`config_builder.py`、`config.py`、`messages.py`。

---

执行器之前还有一层配置翻译，配置定好后，启动阶段要决定“用哪种执行器跑模型”。

## **`engine/executor/__init__.py`：启动时决定用哪种执行器跑模型**

这是你创建 `Engine` 后，启动阶段真正把模型路径、并行配置和缓存配置变成执行器的地方。它先检查一些只支持特定硬件/模型的组合，再把零散参数整理成 `ModelConfig`，最后按 `uni` / `mp` / `ray` 选择单卡、多进程或 Ray 执行器。对用户来说，单卡还是分布式、是否启用 ReplaySSM 等启动行为，都是在这里被钉死的；它押注的数据结构是 `ModelConfig` 和 `CacheConfig` 这对启动契约。

```python
# lmdeploy/pytorch/engine/executor/__init__.py:109-145
    model_config = ModelConfig.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        dtype=dtype,
        hf_overrides=misc_config.hf_overrides,
        dist_config=dist_config,
        is_draft_model=False,
        spec_method=None if specdecode_config is None else specdecode_config.method,
        num_spec_tokens=0 if specdecode_config is None else specdecode_config.num_speculative_tokens,
        model_format=misc_config.model_format,
        device_type=device_type,
        block_size=cache_config.block_size,
        enable_replayssm=cache_config.enable_replayssm,
        replayssm_buffer_len=cache_config.replayssm_buffer_len,
    )
    if distributed_executor_backend == 'uni':
        from .uni_executor import UniExecutor
        return UniExecutor(
            model_path=model_path,
            model_config=model_config,
            cache_config=cache_config,
            backend_config=backend_config,
```

一句话：这段代码只做两件事——把参数压成 `ModelConfig`，按 backend 返回具体 `Executor`。重点看：`executor/__init__.py`、`config_builder.py`、`executor/base.py`。

---

配置和执行器定好后，真正在每个进程里干活的是 worker 包装器。

## **`engine/executor/base_worker.py`：worker 的生命周期总开关**

每个执行器进程启动后，真正把模型跑起来的是 worker 包装器；`WorkerWrapperBase` 是它的实现。它负责初始化进程组、构建模型、构建 cache、构建计算图、启动循环，以及转发 forward 请求。它自己不实现模型细节，而是把大部分请求交给一个 `model_agent`；因此排查 worker 行为时，先看它把哪些调用委托出去。它押注的数据结构是 `self.model_agent`，这个对象把模型、缓存和输入输出串成单一线程/协程的控制面。

```python
# lmdeploy/pytorch/engine/executor/base_worker.py:78-110
    def build_model(self):
        """Build model."""
        self.device_ctx = DeviceContext(device_type=self.device_type)

        self.model_agent = build_model_agent(
            model_path=self.model_path,
            model_config=self.model_config,
            cache_config=self.cache_config,
            backend_config=self.backend_config,
            misc_config=self.misc_config,
            device_ctx=self.device_ctx,
            dist_ctx=self.dist_ctx,
            adapters=self.adapters,
            specdecode_config=self.specdecode_config,
            trust_remote_code=self.trust_remote_code
        )
        self.model_agent.build_model()

    def get_free_mem(self):
        return self.model_agent.get_free_mem()

    async def forward_async(self, inputs):
        """Start forward."""
        self.model_agent.set_forward_inputs(inputs)

    async def get_output_async(self):
        ret = await self.model_agent.get_output_async()
        ret = self.pack_output(ret)
        return ret
```

一句话：worker 的 `build_model` 只是创建 `model_agent` 并让它 `build_model()`；后续 forward/cache/stop 也全是委托。重点看：`executor/base_worker.py`、`model_agent/__init__.py`、`model_agent/agent.py`。

---

worker 收到请求后，最先要解决的是“这一步有没有输入、没输入时怎么不拖住其他 DP rank”。

## **`model_agent/inputs_maker.py`：DP 场景下决定这一步喂真输入还是假输入**

在多数据并行（DP）时，每个 rank 必须一起进入 forward，即使本地没有请求；否则集合通信会有人等不到。这个文件用两个队列区分“还在 CPU 预处理”和“已经 CUDA-ready”的输入，并用 CUDA event 标记上一轮 forward 是否完成；如果没有真输入，就生成 dummy 输入占位。它押注的数据结构是 `_pre_in_que` 和 `_in_que` 两个 `asyncio.Queue`，以及 `DPForwardMeta` 这类跨 rank 元数据。

```python
# lmdeploy/pytorch/engine/model_agent/inputs_maker.py:61-91
    def _make_dummy_forward_inputs(self):
        """Make dummy forward inputs."""
        is_decoding = self.cache_config.role != EngineRole.Prefill
        dist_config = self.dist_ctx.dist_config
        batch_size = 2 if dist_config.enable_microbatch else 1
        batch_size = min(self.cache_config.max_batches, batch_size)
        meta = self.model_agent.make_dummy_meta
        model_inputs = self.inputs_strategy.make_dummy(batch_size,
                                                       is_decoding,
                                                       device=self.device,
                                                       vocab_size=self.model_config.vocab_size,
                                                       meta=meta)
        extra_inputs = self.inputs_strategy.make_dummy_extra_inputs(model_inputs, meta=meta)
        return_logits = self.model_agent.spec_agent.is_enabled()
        forward_inputs = dict(inputs=model_inputs, extra_inputs=extra_inputs, return_logits=return_logits)
        return forward_inputs

    def _has_pending_real_inputs(self):
        if self._is_sleeping():
            return False
        return self._in_que.qsize() > 0 or self._pre_in_que.qsize() > 0
```

一句话：dummy 输入不是空转，它让所有 DP rank 保持同一节奏；两个队列的 backlog 决定是否还值得等真输入。重点看：`inputs_maker.py`、`dp_utils.py`、`agent.py`。

---

到了多进程/Ray 这一层，worker 还要把“流式 token”安全地跨进程送到调用方。

## **`engine/mp_engine/base_worker.py`：流式输出和实例池的交通规则**

多进程/Ray 调用方看到的结束、取消和流式推理，最终落到 `EngineWorkerBase` 这组接口。内部用 `EngineInstancePool` 限制同时跑多少个引擎实例，避免取消请求排不上队。流式输出没有为每个 token 建队列，而是用一个单槽 `StreamMailbox` 合并待发送输出，再用 `asyncio.Event` 叫醒等待者；这样进程间只搬运最新快照，而不是无限堆积。它押注的数据结构是 `StreamMailbox` 和有界 `asyncio.Queue`，前者管输出合并，后者管实例复用。

```python
# lmdeploy/pytorch/engine/mp_engine/base_worker.py:37-76
@dataclass
class StreamMailbox:
    """Single-slot coalescing mailbox shared by MP stream backends."""
    event: asyncio.Event = field(default_factory=asyncio.Event)
    output: Any = None
    pending: bool = False
    done: bool = False
    error: StreamError | None = None

    def publish(self, output: Any):
        if self.done:
            raise RuntimeError('Cannot publish output after stream completion.')
        self.output = output
        self.pending = True
        self.event.set()

    def finish(self):
        self.done = True
        self.event.set()

    def fail(self, error: BaseException):
        self.error = StreamError.from_exception(error)
        self.done = True
        self.event.set()

    def drain(self):
        poll_result = StreamPollResult(
            output=self.output if self.pending else None,
            has_output=self.pending,
            done=self.done,
            error=self.error,
        )
        self.output = None
        self.pending = False
        self.error = None
        self.event.clear()
        return poll_result
```

一句话：`publish/finish/fail` 只改一个槽位并 set event，`drain` 原子取走，所以慢消费者不会堆出无界内存。重点看：`mp_engine/base_worker.py`、`mp_engine/zmq_engine.py`、`mp_engine/ray_engine.py`。

---

## **其余模块：注册表、导出、辅助数据结构和离线工具**

这些模块不接管在线 `Engine` 的请求调度、worker 转发或流式状态机；它们要么是导出/注册，要么是辅助数据结构，要么是平台适配和纯计算：

- **入口与导出**：`pytorch/engine/__init__.py`、`engine/cache_engine/__init__.py`、`configurations/__init__.py`、`lite/apis/__init__.py`、`lite/modeling/__init__.py`、`kernels/__init__.py`、`kernels/ascend/__init__.py`、`mp_engine/__init__.py`。它们主要把类或函数暴露给上层，或者按包名自动导入。
- **简单工厂与注册**：`model_agent/__init__.py` 的 `build_model_agent` 只是补默认 context 后构造 `BaseModelAgent`；`hf_configs/__init__.py` 负责 `AutoConfig` 失败时手动注册本地 config；`lite/model/__init__.py` 汇总模型补丁模块。
- **辅助数据结构与通信元数据**：`model_agent/dp_utils.py` 用 `DPForwardMeta`、`GatheredDPForwardMeta`、`DistGatherScalar` 收集 DP rank 的状态；`kv_connector.py` 是 KV connector 的薄钩子；`profiler.py` 管理 profiling 的启动和导出。
- **平台适配与纯计算**：`backends/ascend/model_config.py` 把 Ascend 的量化描述和状态缓存形状写进 config；`model_agent/scoring.py` 只做交叉熵打分；`lite/apis/calibrate.py` 是离线校准工具，不在在线推理主链路上。

一句话：把它们放在一起看，核心在线控制流只有前面几张卡；其余模块是在提供配置、数据结构、导出和离线能力。

## 3. Trace one real request through the modules

我选的核心路径是：**一次普通流式文本生成请求**，即用户让模型“接着写”，库边生成边把 `EngineOutput` 片段返回。它最接近 LMDeploy 每天反复处理的中心工作；模型加载、executor 选择属于启动期，不是每请求主路径。

入口从导入可见：`lmdeploy.pytorch.engine` 暴露 `Engine` / `EngineInstance`（`lmdeploy/pytorch/engine/__init__.py` L2-5）。下面从真正进入请求的流式入口开始。

Tier 说明：Tier 1 传输/引擎池，Tier 2 worker/executor，Tier 3 model agent/输入装配，Tier 4 模型/缓存，Tier 5 输出/传输。

---

**1. 请求从流式入口进入引擎池**  
用户发起“流式生成”后，请求先进入一个实例池：池子借出一个 `EngineInstance`，然后把该实例产生的片段逐个 `yield` 出去。这里 `yield` 可以理解成“不是等全部生成完再返回，而是一段一段交出去”。

```python
async def async_stream_infer(self, *args, **kwargs):
    """Send stream inference request."""
    async with self.instance() as instance:
        async for result in instance.async_stream_infer(*args, **kwargs):
            yield result
```

`lmdeploy/pytorch/engine/mp_engine/base_worker.py` L149-153，Tier 1：引擎池/传输  
一句话：实例池负责借还 `EngineInstance`，真正的流式推理委托给实例。

---

**2. Worker 把请求转交给 `EngineInstance`**  
跨过“池 → 实例”的边界：池子只是门厅，`EngineWorkerBase` 才是把流式请求接到实例池上的 worker 侧入口。

```python
async def instance_async_stream_infer(self, *args, **kwargs):
    """Send stream inference request."""
    async for result in self.instance_pool.async_stream_infer(*args, **kwargs):
        yield result
```

`lmdeploy/pytorch/engine/mp_engine/base_worker.py` L253-256，Tier 1：worker 入口  
一句话：worker 不自己算模型，它把请求交给 `EngineInstancePool` 并保持流式转发。

---

**3. 请求跨进 worker，输入被推给 model agent**  
跨过“引擎进程 → worker 执行器”的边界：调度器决定这一小步要跑哪些 token 后，worker 包装器把本步输入交给 model agent。`RPC`（远程过程调用）在这里像跨进程打电话，把输入送进模型执行侧。

```python
async def stop_async(self):
    await self.model_agent.stop_async()

async def forward_async(self, inputs):
    """Start forward."""
    self.model_agent.set_forward_inputs(inputs)
```

`lmdeploy/pytorch/engine/executor/base_worker.py` L189-194，Tier 2：worker/executor  
一句话：`forward_async` 不做计算，它把输入放进 model agent 的前向队列。

---

**4. 输入装配器取出真实 prompt，必要时用占位输入**  
跨过“worker 队列 → 模型 batch”的边界：输入装配器把排队数据变成可前向的 batch。普通单卡走 `DefaultForwardInputsMaker.get()`（L29-31）；数据并行 `dp > 1` 时走 `DPForwardInputsMaker`，空闲 rank 也要进入前向，所以会准备 dummy inputs（占位输入），像餐厅让空闲厨师也站在工位上参加点名。

```python
async def get(self):
    """get."""
    # # wait until has inputs or prev forward finish
    while not self._has_pending_real_inputs() and not self._ready_event.query():
        await asyncio.sleep(_PREPROCESS_POLL_INTERVAL)

    await self._yield_to_forward_rpc()
```

`lmdeploy/pytorch/engine/model_agent/inputs_maker.py` L164-169，Tier 3：model agent/输入装配  
一句话：它负责等待真实输入、处理预处理队列，并在没有本地请求时决定是否用占位输入。

---

**5. 如果请求带外部 KV 缓存，模型执行前先预取**  
跨过“普通输入 → 外部 KV 缓存”的边界：带 connector metadata 时，KV 连接器先把元数据绑定到 worker，再调用 `start_load_kv()` 预取缓存；没有元数据就直接返回 `False`，普通请求在这里是空操作。`KV cache` 是已算过的上下文键值缓存，像把之前读过的书页折角，避免重复读。

```python
def start_kv_connector_step(
    connector: KVConnectorBase | None,
    metadata: KVConnectorMetadata | None,
) -> bool:
    """Bind and submit connector work before model execution."""
    if metadata is None:
        return False
```

`lmdeploy/pytorch/engine/model_agent/kv_connector.py` L12-18，Tier 3/4：model agent/KV 连接器  
一句话：有外部缓存请求时先预取；普通生成请求在此直接跳过。

---

**6. 模型跑完前向，worker 取回输出**  
跨过“输入 → 模型前向 → 输出”的边界：model agent 内部会执行 attention/MLP、写 KV cache、采样下一个 token（这部分 `BaseModelAgent` 细节未在本批片段展开），worker 只等待结果并打包。

```python
async def get_output_async(self):
    """Get output async."""
    ret = await self.model_agent.get_output_async()
    ret = self.pack_output(ret)
    return ret
```

`lmdeploy/pytorch/engine/executor/base_worker.py` L196-200，Tier 2/4：worker 取回模型输出  
一句话：`get_output_async` 是模型执行侧回到 worker 的出口，返回本步输出。

---

**7. 输出合并器把增量片段拼成最终 `EngineOutput`**  
跨过“worker 结果 → 流式输出”的边界：流式生成会产生多个小片段，合并器把同一 `stream_id` 下的 `token_ids` 和 `logprobs` 拼起来，避免用户收到碎片化的半成品。`logprobs` 是模型对候选 token 的对数概率，调试或打分时用。

```python
def pop(self, stream_id, result):
    if not isinstance(result, EngineOutput):
        return result
    output = self._output.pop(stream_id, None)
    if output is None:
        return result
    result.token_ids = output.token_ids or []
```

`lmdeploy/pytorch/engine/mp_engine/base_worker.py` L280-286，Tier 5：输出合并  
一句话：`EngineOutputGather` 把增量输出合并成一次可交付的 `EngineOutput`。

---

**8. 传输层吐出最终片段，HTTP 层再序列化成字节**  
跨过“库内对象 → 传输值/字节”的边界：传输层根据 poll 结果 `yield` 输出，或者在错误时返回内部错误 `EngineOutput`。真正的 JSON/SSE 字节序列化在 HTTP/API 层，不在本批片段里；所以库边界内的最终值是 `EngineOutput`。

```python
def iter_stream_poll_outputs(poll_result: StreamPollResult, method: str):
    """Apply common Ray/ZMQ output and error delivery semantics."""
    if poll_result.has_output:
        yield poll_result.output
    if poll_result.error is not None:
        if method == 'instance_async_stream_infer':
            yield EngineOutput(ResponseType.INTERNAL_ENGINE_ERROR, [])
```

`lmdeploy/pytorch/engine/mp_engine/base_worker.py` L98-104，Tier 5：传输/错误语义  
一句话：库内最后吐出 `EngineOutput` 或错误对象，上层再把它变成用户看到的 JSON/SSE 字节。

---

## 同一代码自然支持的变体请求

1. **普通单卡生成（`dp=1`）**  
   第 4 步改走 `DefaultForwardInputsMaker.get()`（L29-31）：它只 `await self._in_que.get()`，没有 dummy inputs、没有 DP 元数据 all-reduce。第 1-3、6-8 步不变。

2. **数据并行生成（`dp>1`，某个 rank 本地没请求）**  
   第 4 步重点变成 `DPForwardInputsMaker`：先等预处理队列，再通过 `_gather_input_state()`（L123-142）在 attention-TP 组内对齐“有没有真实输入/是否睡眠”；没输入就造 dummy inputs（L177-181）。这样空闲 rank 也参加集合通信，不会让别的 rank 干等。

3. **带外部 KV cache / PD 分离 / prefix cache connector 的请求**  
   第 5 步从空操作变成真正执行：`start_kv_connector_step()` 绑定元数据并 `start_load_kv()`；模型执行后还会走 `start_kv_connector_save()`（L26-34）和 `finish_kv_connector_step()`（L37-47）提交保存、收集完成状态。第 7-8 步的输出路径不变。

4. **PPL / 打分请求，而不是生成请求**  
   第 6 步拿到的不是“下一个 token 流”，而是 `logits`（模型原始打分）。随后 `compute_input_ce_loss()`（`lmdeploy/pytorch/engine/model_agent/scoring.py` L6 起）只保留标量交叉熵损失，不把整张 `[num_tokens, vocab]` logits 搬回 CPU；分块 prefill 时用 `prev_last_logit` 补上跨块边界。最终值是每条序列的 CE loss，不是 `EngineOutput` token 片段。

5. **睡眠/唤醒期间的请求**  
   第 4 步的 `_is_sleeping()`、`_gather_input_state()` 会改变行为：睡眠 rank 不消费陈旧队列，整个 attention-TP 组先对齐睡眠状态，再决定是否走 dummy/sleep 元数据路径。普通请求不会触发这条分支。

---

补充一句启动期路径：`build_executor()` 会在服务启动时选择 `UniExecutor` / `MPExecutor` / `RayExecutor`（`lmdeploy/pytorch/engine/executor/__init__.py`），`WorkerWrapperBase.build_model()` 再调用 `build_model_agent()`（`executor/base_worker.py` L88-100、`model_agent/__init__.py` L14 起）。这些是“开店准备”，不是每一条生成请求都会重跑的步骤。
