# Chapter 4: TurboMind

假设第 3 章那个客服系统上线了，上午十点 200 个并发请求打进来。你的同事看了一眼启动命令，说：“`lmdeploy serve api_server` 默认走的是 `turbomind`，不是 PyTorch。”

于是同一句 `pipe('你好')`，走进了完全不同的一间厨房：这里没有 `nn.Module.forward`，没有 Python 里逐个算子地 `for layer in self.layers`，甚至没有 Python 侧的逐 token 循环。整条前向计算从进入 C++ 的那一刻起，就只在 GPU 上排队、发射、返回。

问题来了：**HuggingFace 上下载的那堆 `.safetensors`，是怎么变成这间厨房里的一批 CUDA kernel 的？**

这一章就沿着这条路走一遍：权重导出 → 引擎创建 → 多卡切分 → 一个实例跑一次推理。第 3 章的 [Engine](03_engine.md) 是 PyTorch 后厨的厨师长，本章的 TurboMind 是它隔壁那间用专用设备的中央厨房。

## 1. 两条后厨流水线，同一个前台

先把分岔口说清楚。原文这里提到 `AsyncEngine.__init__` 里 `backend` 的默认值是 `'turbomind'`，以及 `_build_turbomind` / `_build_pytorch` 两个分支；本次源码片段未包含 `lmdeploy/serve/core/async_engine.py`，因此这部分默认值与分支行号**待核**。不过从 TurboMind 自己这一侧看，入口是清楚的：`TurboMind.__init__` 会先把权重加载器拿到手（`lmdeploy/turbomind/turbomind.py:160`），后面才是导出、建权、建引擎。

换句话说，前台仍然是同一个 `Pipeline` / `AsyncEngine`，但后厨换了一套设备。TurboMind 支持的模型是一份白名单，白名单外的模型会被推去 PyTorch；白名单内的模型，则进入 C++ 的专用流水线。这个“窄支持面换性能”的取舍，第 8 节还会展开。

## 2. 第一步：权重导出

走进 `TurboMind.__init__`，你会看到一段很像“搬家”的代码——先把 `model_comm` 和 `model_loader` 从 `_from_hf` 里拿回来，再在 `empty_init` 为假时执行三步导出：

```python
self.model_comm, model_loader = self._from_hf(...)
self.source_model = model_loader.model
...
if not _engine_config.empty_init:
    with torch.cuda.device(self.devices[0]):
        model_loader.export()
    self._process_weights()
    self._create_engine()
```

三行代码对应三步完全不同的工作：

- `_from_hf`：读 HF config，判断能不能支持，构造 `_tm.EngineConfig`，调用 `_tm.TurboMind.create(model_dir='', engine_config=ec)` 拿到 `model_comm`。注意 `model_dir=''`——这里还**没有**权重，只是先开了一个空的 C++ 上下文。
- `model_loader.export()`（`lmdeploy/turbomind/turbomind.py:169`）：把 HF 的权重张量按 TurboMind 期望的布局重新打包，通过 `model_comm` 灌进显存。这就是“导出”这个词的真正含义。
- `_process_weights()` + `_create_engine()`：每个 GPU 上各跑一遍，把权重预处理成 kernel 友好的形式，然后真正建出可推理的引擎。

为什么导出不能省？因为 TurboMind 的 GEMM kernel 不是“随便给我个矩阵我都能乘”。看 `src/turbomind/kernels/gemm/gemm.h` 里的 `Gemm` 类，它有一个 `GetWeightPlan(const WeightQuery& query)`——权重格式决定执行计划，而执行计划决定数据在显存里怎么排（`src/turbomind/kernels/gemm/gemm.h:51`）。与其在每个 decode step 里重排一次，不如在加载时排好，之后只读不写。

## 3. 一个容易踩坑的细节：为什么建权重要开线程池

`_create_weight` 这个方法只有几行，但它是理解多卡 TurboMind 的钥匙——内层函数先建 context 再建 root：

```python
def _create_weight_func(device_id):
    model_comm.create_context(device_id)
    model_comm.create_root(device_id)
```

外层用 `ThreadPoolExecutor(max_workers=self.gpu_count)` 把所有 device 同时提交进去（`lmdeploy/turbomind/turbomind.py:213`）。注意 docstring 里那句话：所有 rank 必须“concurrently and hit its `h_global->Sync()` barriers together”——即 `create_context` 内部有全局 barrier。

这不是注释里的口头承诺，C++ 侧能直接对上：`TurboMind::Impl::CreateContext` 在建完通信域后调用了 `c.h_global->Sync()`（`src/turbomind/turbomind.cc:301`）。翻译成人话：8 张卡上的 `create_context` 必须**同时**进入，谁先到谁就在 barrier 上等着。如果用 `for device_id in range(8)` 串行调用，第 0 号卡进了 barrier 等第 1 号卡，但第 1 号卡压根还没被调用——死锁。

线程池在这里不是为了“加速”，而是为了“同时”。这也是调用 C++ 多卡 API 时最经典的一类 bug：Python 的 GIL 让你以为串行是安全的，但 barrier 的语义要求并发进入。

`create_root` 没有集合通信，所以它可以紧跟在 `create_context` 后面同步执行，不用再开一层。C++ 侧也把这条顺序写成了硬检查：`CreateRoot` 里有一句 `TM_CHECK(contexts_[index] != nullptr) << "CreateContext(...) must run before CreateRoot"`（`src/turbomind/turbomind.cc:88`）。

## 4. EngineConfig：一张后厨设备清单

`_from_hf` 里最枯燥也最重要的一段，是把 Python 侧的 `TurbomindEngineConfig` 逐字段搬到 C++ 的 `_tm.EngineConfig` 上。先 new 一个空 struct：

```python
ec = _tm.EngineConfig()
ec.data_type = dtype_map[engine_config.dtype]
ec.cache_block_seq_len = engine_config.cache_block_seq_len
ec.quant_policy = engine_config.quant_policy
ec.max_batch_size = engine_config.max_batch_size
ec.max_prefill_token_num = engine_config.max_prefill_token_num
ec.session_len = engine_config.session_len
ec.cache_max_block_count = engine_config.cache_max_entry_count
```

后面还有 `outer_dp_size`、`ep_size`、`communicator` 等字段。它们各自决定了后厨的一件设备：

| 字段 | 决定什么 | 设错的后果 |
|---|---|---|
| `data_type` | 权重和激活的精度 | 只有 bf16 / fp16 两档；C++ 侧会做精度检查 |
| `cache_block_seq_len` | KV cache 一个 block 装多少个 token | 太小则 block 表膨胀，太大则碎片浪费 |
| `quant_policy` | KV cache 是否量化（int8/int4/fp8） | 省显存，但注意力精度下降 |
| `max_batch_size` | 同时最多几个请求进引擎 | 太大会把 KV cache 挤到 session_len 装不下 |
| `max_prefill_token_num` | 一次 prefill 最多吃多少 token | 太大则单次 prefill 打满 SM，decode 被饿死 |
| `cache_max_block_count` | KV cache 最多占空闲显存的**比例** | 必须落在 (0, 1) 区间，否则引擎直接启动失败 |

最后一行值得单说：这个字段名字叫 `cache_max_block_count`，但 C++ 侧拿到它第一件事是把它当比例用，紧跟着两个 `TM_CHECK_GT` / `TM_CHECK_LT`，报错信息里明说“no longer accepts cache_max_block_count as a block count”（`src/turbomind/turbomind.cc:328`）。也就是自由显存 × 这个比例 = 给 object cache 的字节数。

这张清单会跟着 `_tm.TurboMind.create` 一起过 pybind 边界，所以它是扁平的 struct 而不是嵌套 dataclass——C++ 侧要能直接读到每个字段。这是跨语言边界时常见的妥协：可读性让位于序列化的简单。

`empty_init` 是个特殊开关：为 `True` 时，上面第 2 节那段 `export / _process_weights / _create_engine` 全部跳过，引擎先建一个空壳。这条路给 `update_params` 用，它的 docstring 里写着“you need to set empty_init=True when creating the engine”。

## 5. 多 GPU：谁和谁分一组

如果 `tp > 1` 或者 `ep > 1`，`update_parallel_config` 会在建引擎之前先把卡分组。和很多推理框架不一样，TurboMind 把 **attention 的切分**和 **MLP 的切分**分开了。你传一个笼统的 `tp=8`，`derive_parallel_config` 会帮你翻译成一组具体的 `attn_* / mlp_*` 参数。为什么要分开？因为 attention 受 KV head 数限制（GQA 模型里 KV head 可能只有 8 个，tp 超过 8 就只能复制），而 MLP 只受 intermediate_size 限制。

不管怎么拆，最后必须满足一个硬约束（`lmdeploy/turbomind/turbomind.py:100`）：

```python
assert cfg.attn_dp_size * cfg.attn_tp_size * cfg.attn_cp_size * cfg.outer_dp_size == cfg.device_num
```

读法：每张卡要么在某个 attention 组里做 TP，要么在某个 attention 组里做 CP，要么干脆是另一份完整的 DP 副本。`outer_dp_size` 是最外层的副本数。

这条约束在 C++ 侧还会被翻译成另一条等价的形式：`comm_size_ = attn_dp_size * attn_tp_size * attn_cp_size`，然后 `TM_CHECK(mlp_tp_size * ep_size == comm_size_)`（`src/turbomind/turbomind.cc:187`）。也就是说 MLP 侧和 EP 侧的乘积必须恰好铺满同一个通信域。

MoE 模型还要多考虑一层。`ep > 1` 时，单机多卡一般走 `default`（基于 NVLink 的 all-to-all），跨机走 `deepep`（DeepEP 的 RDMA 实现）。而且 `deepep` 只支持 `nccl` 通信器，`cuda-ipc` / `native` 只支持单机——这些都是硬件拓扑的硬约束，不是随便配的。C++ 侧的 `CreateContext` 会把同一套判断再做一遍，两边保持一致。跨机启动时，所有节点要先在 `TCPStore` 上会合，`dist_init_addr` 里的 host:port 就是 rendezvous 点。如果你用过 `torchrun`，这套流程是同一个套路。

## 6. 一个实例，一次推理

引擎建好之后，`create_instance(cuda_stream_id=0)` 会返回一个 `TurboMindInstance`。**注意这里是 1:N 的关系**：一个 `TurboMind` 引擎可以创建多个 instance，每个 instance 绑定一个 CUDA stream，互不阻塞。上层的 `SessionManager` 就是从池子里取 instance 来服务请求的。

数据怎么过语言边界？看这两个函数。去程 `_np_dict_to_tm_dict` 把 numpy 张量写成 `_tm.TensorMap`；回程 `_tm_dict_to_torch_dict` 的核心一行是 `torch.from_dlpack(v)`。DLPack 是张量格式的公共协议，Python 侧的 numpy/torch 张量和 C++ 侧的 `_tm.Tensor` 共享同一块显存，**零拷贝**。如果这里改成 `memcpy`，一个 batch 的 `input_ids` 就要多走一次总线，在大 batch 下不是小数。

进入 C++ 之后，一次推理的动线大致是这样：

```mermaid
sequenceDiagram
    participant U as Caller
    participant T as TurboMind
    participant N as TM Native
    participant E as Engine
    participant G as GPU Kernels

    U->>T: stream inference request
    T->>N: forward request via dlpack tensors
    N->>E: enqueue batch to engine loop
    E->>G: launch gemm and attention kernels
    G-->>E: logits and sampled tokens
    E-->>N: engine output batch
    N-->>T: detokenizable token ids
    T-->>U: streamed response chunks
```

C++ 侧的主角是 `Engine`。构造时它把 `param`、`ObjectAllocator`、`CacheRegistry`、`LanguageModel`、`ctx`、`*gateway_`、device、queue id、phases 这些东西收进去——基本上就是“显存分配器 + KV cache 登记表 + 模型 + 通信上下文 + 请求入口”。紧接着 `engines_[index].Start();` 起引擎循环，析构时 `engine.Join()` 等它退出，运行时指标从 `GetScheduleMetrics()` 拿。

真正跑模型的地方在 `src/turbomind/models/language_model.h`，入口是：

```cpp
void Run(BatchOp op, int phase, TensorMap& env);
```

`op` 是这次要干什么（prefill / decode / 停一个序列……），`phase` 是并行流水线里的阶段，`env` 是张量环境。**整个 forward 就在这一个函数里完成，中途没有任何 Python 回调。** 这就是 TurboMind 和 PyTorch 后端最根本的区别：不是 kernel 写得更快，而是每一步的 Python 开销消失了（`src/turbomind/models/language_model.h:35`）。

## 7. kernel 层：GEMM 和 Attention

往下看一眼 `Gemm` 类。它的公开接口很短：`Run(const ExecPlan& plan, const Arguments& args)`、`Export(std::ostream&)`、`Import(std::istream&)`。`Arguments` 是一大坨指针 + `MatrixLayout`，把 A/U/B/V、各种 desc、workspace、stream 一并传进去。

调优入口在 private 区：`GetExecPlan(const Arguments& args)` 和 `Tune(const Arguments& args)`。`Tune` 是自动调优：针对当前（矩阵形状，权重格式，GPU 型号），试跑多个候选 kernel，选最快的那个存成 `ExecPlan`。类里还有 `Export(std::ostream&)` / `Import(std::istream&)`，说明这个 plan 可以被**缓存到磁盘**——下次启动不用再 tune 一遍，否则冷启动会慢得离谱。

这套缓存闭环在上层是能直接看到的：`TurboMind::Impl::WarmUp` 开头检查环境变量 `TM_GEMM_IMPORT`，有就直接 `linear.Import(ifs)` 然后 return；结尾检查 `TM_GEMM_EXPORT`，有就 `linear.Export(ofs)`。中间那段用 `linear.GetTuningSeq()` 拿候选 batch size 序列、为空就 `gemm::GenerateTuningSequence(...)` 兜底，就是实际“试跑一遍”的地方。

Attention 那一侧，`src/turbomind/kernels/attention/attention.h` 里有一个 `MAX_CTA_S = 64` 常量和模板分发函数 `dispatchAttention`，一个函数搞定 prefill 和 decode 的各种变体。为什么要自己写 Attention 而不是直接调 FlashAttention？因为这里需求比 FlashAttention 多：paged KV cache 的 block 表、KV cache 量化、prefix caching 的 block 复用、GQA 的 KV head 复制。现成的库不会同时满足这四条，硬套的结果是把它们拆到多个 kernel 里，多出好几次显存往返。

## 8. 什么时候 TurboMind 说不

TurboMind 的模型支持面是**窄**的。`_from_hf` 开头就有一句（`lmdeploy/turbomind/turbomind.py:223`）：

```python
assert is_supported(model_path, trust_remote_code=trust_remote_code), (
    f'turbomind does not support {model_path}. '
    'Plz try pytorch engine instead.')
```

这句话的意思是：TurboMind 每支持一个新架构，都要在 C++ 侧写新的 `LanguageModel` 实现、新的权重导出逻辑、新的 kernel 变体。而 PyTorch 那边只要在 `lmdeploy/pytorch/models/module_map.py` 里加一行 `MODULE_MAP` 映射就行——片段里能看到大量 `MODULE_MAP.update(...)`；至于“一百多个架构”的具体计数，**待核**。

所以你会看到两条规律：

1. **新模型先上 PyTorch，稳定后才补 TurboMind。** 如果你的模型在 `is_supported` 里不通过，上层会替你改道。
2. **TurboMind 遇到不支持的能力只 warn 不崩。** 比如投机解码在 TurboMind 上目前不生效，但请求不会失败，只是退化成普通解码。

另外，如果编译时没带 CUDA 工具链，`turbomind.is_available()` 会返回 `False`，`_build_turbomind` 直接抛 `RuntimeError` 并把底层 import 的原始错误挂成 `__cause__`。这个设计比 silent fallback 好：你以为在用 TurboMind 结果是 PyTorch，性能差了一截，那才是真的难查。

顺带一提，C++ 扩展本身对编译器是有门槛的：`CMakeLists.txt:20` 开始检查 CUDA 编译器版本，低于 12.0 会直接 `message(FATAL_ERROR ...)`，说 TurboMind C++20 需要 CUDA 12.0 以上（`CMakeLists.txt:21`）。装错版本的时候，你在 Python 侧看到的就是 `is_available()` 返回 `False`。

## 9. sleep 和 wakeup：把厨房临时腾空

线上服务经常遇到“白天推理、夜里训练”的混部场景，需要把推理模型的显存让出来。TurboMind 在 Python 侧提供了 `sleep(level)` 和对称的 `wakeup(tags)`：用线程池 `e.map` 把每个 GPU 的 `sleep` 同时打出去。`e.map` 同样是“所有卡同时”的意思，理由和第 3 节一样。但本次源码版本中 `Sleep` / `WakeUp` 已禁用或为空操作；`level=1` 卸载权重、丢弃 KV cache、`level=2` 归还 KV cache 显存的语义属于其他版本或历史说明，不能当作当前行为。配合 `empty_init=True` 和 `update_params`，仍可构成“先占位、后灌权重”的生命周期。

⚠️ **待核（与片段冲突）**：本次给出的 `src/turbomind/turbomind.cc` 里，`Impl::Sleep` 的函数体只有一行注释 `// Sleep/wakeup is broken — disabled`（`src/turbomind/turbomind.cc:116`）。也就是说，按这份片段，Python 层的 `model_comm.sleep(...)` 打到的 C++ 实现是空壳。原文按“sleep/wakeup 已生效”叙述，此处保留描述但标注待核——请以你实际编译的那份 `turbomind.cc` 为准。

## 设计取舍

**为什么用 C++/CUDA 而不是把 PyTorch 后端优化到极致？**

在大 batch、长上下文的 decode 阶段，Python 侧每个 token 都有固定开销：拆 batch、组 metadata、逐层调用 `nn.Module`、处理动态形状。7B 模型单 token 的 GPU 计算是毫秒级，Python 开销也是毫秒级——差不多一半时间在空转。C++ 把这一段压成一次函数调用，只留下 kernel launch 的时间。

代价很明确：**表达能力换性能**。PyTorch 后端能支持任何 `transformers` 里有的架构，TurboMind 只能支持 C++ 里手写过的那批。这条线一画，两个后端的维护成本就永久分叉了。

**为什么要有“权重导出”这一步，而不是直接从 HF 权重跑？**

因为 TurboMind 的 GEMM 有 `WeightPlan`。同一份权重，融合 QKV 之后排布和分开排布，kernel 的访存模式完全不同；量化后还有 scale/zero 的排布问题。这些都可以在加载时一次性做完，之后每次 forward 都是纯读取。代价是启动时间变长（尤其带 autotune 时），所以才有 `Export`/`Import` 那套 plan 缓存。

**为什么 attention 和 MLP 可以有不同的切分？**

因为它们的并行瓶颈不一样。Attention 的 KV head 数是硬上限（GQA 模型里常常是 8），超过就得复制，纯浪费带宽。MLP 只受 intermediate_size 限制，可以切得更细。分开配能让 8 卡上的 GQA 模型跑到接近线性的加速比，统一 `tp` 做不到。代价是参数空间从一维变成了六维，新手很容易配出一个 assert 不过的组合（`lmdeploy/turbomind/turbomind.py:100` 就会当场拦下你）。

**负载下什么会先断？**

- `max_batch_size` 调太大 + `session_len` 调太长 → KV cache 不够，引擎在启动时就报错，或者运行时反复 swap，延迟暴涨。
- `max_prefill_token_num` 调太大 → 一次 prefill 吃掉所有 SM，同时进来的 decode 请求全部卡住，P99 延迟爆炸。这是“吞吐杀手”不是“吞吐利器”。
- `cache_max_block_count` 填成整数块数 → C++ 侧直接 `TM_CHECK_LT(cache_ratio, 1.)` 失败（`src/turbomind/turbomind.cc:328`），启动即崩。
- `outer_dp_size > 1` 但没有对应的请求分发策略 → 一半的卡在空转。

## 面试视角

**Q1：TurboMind 和 PyTorch 后端最本质的区别是什么？**

答：不是 kernel 快多少，而是**调度粒度**。PyTorch 后端每个 decode step 都要经过 Python 的 scheduler → batch 组装 → 逐层 `nn.Module` 调用；TurboMind 把这些压进一次 `LanguageModel::Run` 的 C++ 调用，Python 只在请求进出时出现（进出时就是把 numpy/torch 张量按 DLPack 转成 `_tm.TensorMap`）。代价是模型支持面：TurboMind 需要为每个架构手写 C++ 实现，入口是一句 `assert is_supported(...)`；PyTorch 只要在 `MODULE_MAP` 里加一行。常见误区：说“TurboMind 是 C++ 所以快 10 倍”——在小 batch、短序列下差距可能不到 1.5 倍，真正的差距在大 batch 的 decode 吞吐上。

**Q2：权重导出这一步具体在做什么？**

答：三件事。一是布局重排（融合 QKV、转置成 kernel 期望的 major order），二是量化（如果配置了 `quant_policy`，同时生成 scale/zero），三是预处理成 `WeightPlan` 描述的格式，让运行时不再需要重排。整个流程只做一次（`model_loader.export()`），之后每次 forward 都是纯读取。常见误区：以为只是 dtype 转换（fp32 → fp16）。实际上 dtype 只是其中最小的一块，布局才是性能关键。

**Q3：TurboMind 里 TP、DP、EP 是怎么组合的？**

答：分两层。外层是 `outer_dp_size`（完整模型副本数），内层 attention 侧有 `attn_dp × attn_tp × attn_cp`，MLP 侧有 `mlp_dp × mlp_tp`，MoE 层额外有 `ep`。硬约束有两个，分别写在 Python 和 C++：`attn_dp × attn_tp × attn_cp × outer_dp == device_num`（`lmdeploy/turbomind/turbomind.py:100`），以及 `mlp_tp_size × ep_size == comm_size_`（`src/turbomind/turbomind.cc:187`）。分开配的原因是 attention 受 KV head 数限制、MLP 受 intermediate_size 限制，瓶颈不同。常见误区：认为 `tp=8` 就一定是 attention 和 MLP 都切 8 份——`derive_parallel_config` 会自动帮你重新分配。

**Q4：TurboMind 的 KV cache 管理是第 5 章那个 Scheduler 吗？**

答：不是同一层。第 5 章的 Scheduler 是 Python 侧请求调度与 batch 组装的抽象；TurboMind 内部还有自己的一套 C++ 调度器和 block 管理，`GetScheduleMetrics` 暴露的 `active_seqs`、`waiting_seqs`、`cache_usage`、`prefix_cache_hit_rate` 等指标就来自引擎内部。两者一个在“请求怎么排队”，一个在“引擎内部怎么塞进 KV cache 并发射 kernel”，边界不要混。理解这条边界，才能明白为什么 TurboMind 的性能问题常常要先看 `max_batch_size`、`max_prefill_token_num` 和 `cache_max_block_count` 这三个配置，而不是先去改 Python 侧 scheduler。这也解释了为什么同一句 `pipe('你好')` 在 TurboMind 里会走一条更窄、更快、但也更需要提前设计好的路。