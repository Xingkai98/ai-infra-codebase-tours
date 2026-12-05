# Chapter 7: OpsBackend

想象你刚把 Qwen2.5-7B 的 `LlamaAttention` 在 `lmdeploy/pytorch/models/llama.py` 里读了一遍。它朴素得令人吃惊：qkv 投影、RoPE、attention、o 投影，四段。整个 `forward` 没有任何 `if torch.cuda.is_available()`，没有「是不是昇腾」，没有「是不是 INT4」。

但同一份代码可能跑在 H100 上，也可能跑在昇腾 910B 上，也可能是量化模型。**问题来了：`self.attn_fwd(...)` 这一行，究竟飞到哪张卡、哪个 kernel 上去？**

答案藏在 `__init__` 里那两行不起眼的赋值：

```python
self.apply_rotary_pos_emb = ApplyRotaryEmb()
self.attn_fwd = Attention(num_heads, head_dim,
                          num_kv_heads=num_key_value_heads,
                          v_head_size=head_dim)
```

`lmdeploy/pytorch/models/llama.py:38`（行号待核）

它们不是普通的 `nn.Module` 构造。`ApplyRotaryEmb` 和 `Attention` 本身就是工厂：`LlamaAttention` 实例化的那一刻，它们就从当前后端那里领回了一个**已经绑定到本机 kernel 的实现对象**。等 `forward` 跑起来时，`self.attn_fwd(...)` 调用的是 Triton 的 fused attention 还是昇腾上的某个 C++ 实现，早在构造函数里就定了。

模型代码只认「算子接口」，**哪个后端给你实现算子，由 `OpsBackend` 决定**。本章要拆的就是这个「工具箱接口」。

## 1. 从一次 `self.attn_fwd(...)` 往回追

先给一个三段式动线，让你有个心理地图：

```mermaid
sequenceDiagram
    participant M as Model
    participant F as Builder
    participant B as Backend
    participant I as Impl
    participant K as Kernel

    M->>F: construct rotary embedding module
    F->>B: submit build spec
    B->>B: match spec against backend table
    B->>I: instantiate matching implementation
    I->>K: bind Triton or CUDA kernel
    I-->>F: return implementation
    F-->>M: store implementation as member
    M->>I: forward query and rotary table
    I->>K: launch kernel on current stream
    K-->>I: output tensor
    I-->>M: return rotated query
```

三件事，从左到右：

1. **模型层**（`llama.py`）只声明「我要一个 8 头、head_dim 128、支持滑动窗口的 attention」，它并不知道 kernel 长什么样。
2. **工厂**（`Attention`、`ApplyRotaryEmb`、`SiluAndMul` 这些 `nn.Module`）唯一的职责，是把一句人话声明翻译成一份机器能读的 **BuildSpec**，然后交给后端。
3. **后端**（`OpsBackend`）拿 spec 查表，实例化对应实现，把 kernel 绑定上去。

模型代码在整个过程中是**被动**的：它只在最后调用一下 `forward`。这层被动性就是「同一份代码、不同硬件」的全部秘密。

## 2. BuildSpec：写「订单」，而不是「菜」

在 `lmdeploy/pytorch/backends/base.py:13`（行号待核）有这么一行极简的定义：

```python
ImplT = TypeVar('ImplT')

class BuildSpec(Generic[ImplT]):
    """Build request whose type parameter is the result interface."""
```

`BuildSpec` 是家具订单，不是家具本身。你在订单上写清楚尺寸、材质、颜色，但不会写「第 3 号榫头用什么机床打」。`Generic[ImplT]` 里的 `ImplT` 就是收据上写的「您将拿到一张实木餐桌」——它是**结果的接口类型**，保证 `build_op` 返回的东西天生就实现了 `AttentionImpl` 或 `RMSNormImpl`。

具体到 attention，订单长这样（`lmdeploy/pytorch/backends/attention.py`，行号待核）：

```python
@dataclass(frozen=True)
class PagedAttentionBuildSpec(BuildSpec[AttentionImpl[AttentionMetadata]]):
    num_heads: int
    head_dim: int
    scale: float | None
    num_kv_heads: int
    v_head_dim: int
    alibi: bool
    sliding_window: int | tuple[int, int] | None
    logit_softcapping: float
    causal: bool
    use_flash_mla: bool
    mla_index_topk: int | None
    learnable_sink: bool
    block_sparse_size: int
```

两个细节值得停一下：

- `frozen=True`：spec 一构造就不可变。工厂拿到订单之后不能再往里塞私货，后端不会在执行时遇到「这个字段怎么变了」的诡异行为。
- 类型参数 `AttentionImpl[AttentionMetadata]`：订单本身告诉你「你将会收到一个 attention 实现」。泛型让 `build_op` 的返回类型在静态分析时就是具体的，不用满嘴 `cast` 或者 `Any`。

## 3. OpsBackend：后端要回答的全部问题

`lmdeploy/pytorch/backends/base.py:18`（行号待核）的 `OpsBackend` 是一个 `ABC`，定义了后端必须回答的一组问题。它远不止「造算子」：

```python
class OpsBackend(ABC):
    @staticmethod
    @abstractmethod
    def get_name() -> str: ...

    @classmethod
    @abstractmethod
    def build_op(cls, spec: BuildSpec[ImplT], *,
                 enable_deterministic: bool = False) -> ImplT: ...

    @staticmethod
    @abstractmethod
    def get_attention_metadata_cls(): ...
```

顺手把剩下的方法也列一下（同一文件，行号待核）：`get_v4_attention_metadata_cls()`、`get_k_block_shape()`、`get_v_block_shape()`、`get_cache_backend()`、`update_step_context()`、`build_communicator()`、`build_graph_runner()`、`device_count()`、`support_ray()`、`build_moe_forward_dptp()`。

你会发现这个接口很宽，像一个五金店，不是只有一个螺丝刀柜台。为什么？

因为**硬件差异并不只体现在「算子怎么写」**。昇腾的 K/V cache 张量布局可能和 CUDA 不一样（`get_k_block_shape`），attention 元数据字段也未必一样（`get_attention_metadata_cls`），通信原语（`build_communicator`）和 CUDAGraph（`build_graph_runner`）更是八仙过海。如果把「造算子」当成唯一的差异点，其他几处就会被逼进各种 `if device == ...` 的补丁里，越补越脏。把整个「平台能力清单」塞进一个抽象，一次性把这类脏活收口。

一个特别容易被低估的接口是 `get_k_block_shape`。`CacheEngine`（第 6 章）就是拿着后端返回的 block shape 去 `torch.empty` 分配显存的（`lmdeploy/pytorch/engine/cache_engine/engine.py`）。如果形状跟 kernel 在索引时用的形状不一致，kernel 不会报错，它会读到垃圾——这是历史上性能回退最难查的一类 bug。

## 4. CudaOpsBackend.build_op：那串 `isinstance` 背后的设计

把镜头推到最常见的 CUDA 后端，`lmdeploy/pytorch/backends/cuda/op_backend.py:19`（行号待核）：

```python
class CudaOpsBackend(DefaultOpsBackend):
    @staticmethod
    def get_name() -> str:
        return 'cuda'

    @classmethod
    def build_op(cls, spec, *, enable_deterministic=False):
        from ..activation import SiluAndMulBuildSpec
        ...
```

注意 `CudaOpsBackend` 继承的是 `DefaultOpsBackend` 而不是 `OpsBackend`。中间这一层叫「通用回退」——有些算子没有 CUDA 特化版本，直接用参考实现，`super().build_op(spec)` 就是那条退路。

分派本体非常直白，一串 `isinstance`：

```python
if isinstance(spec, SiluAndMulBuildSpec):
    from .activation import TritonSiluAndMulImpl
    return cast(ImplT, TritonSiluAndMulImpl(spec.inplace))

if isinstance(spec, RMSNormBuildSpec):
    from .norm import TritonRMSNormImpl
    return cast(ImplT, TritonRMSNormImpl(spec.hidden_size, spec.eps))
```

`lmdeploy/pytorch/backends/cuda/op_backend.py:44`（行号待核）

如果训练营教过「用字典做工厂」，你可能第一反应是：`isinstance` 链为什么不换成 `{SpecType: builder_fn}` 的注册表？原因有几层：

**第一，懒加载是硬需求。** 每个分支里 `from .activation import ...` 都把具体实现的 import 推迟到真正用到的那一刻。如果环境里没装某个 Triton 版本、或者某个 kernel 在昇腾上根本不存在，它不会阻止进程启动，只在被实例化时才接触。一个全局字典没法这么细粒度地延迟。

**第二，`super().build_op()` 是天然的兜底。** 想加一种 spec，只在 CUDA 上覆盖，其他后端走默认——在继承体系里是一条线的事情。注册表要么得手工维护「父类默认」这一层，要么每次查找都得往上走 MRO。

**第三，代价是常量级、构建期一次性的。** 一个 80 层 Llama、每层 5 个算子、每算子 30 次 `isinstance` 检查——也就是约一万两千次类型判断，几十毫秒级别，相对于 30 秒的模型加载完全被淹没。放在训练或推理**热路径**里做这件事才是错，放在构建期是完全可以接受的成本。

`cast(ImplT, ...)` 是纯类型提示，运行时什么都不做，但让 `build_qkv_proj`、`Attention` 这类工厂的返回类型对 IDE 和 mypy 是透明的。

再看 `enable_deterministic`。它是 `build_op` 的公共参数，后端可以自由决定「这个 spec 支持确定性变体就返回确定性实现，不支持就忽略」。这是把可复现性开关放到**统一入口**上的一次布局——如果每个后端自己加一个 `if deterministic` 分支，迟早会出现某个后端忘了。

## 5. 后端不止选 kernel，它还在改「舞台」

我们用两个「非算子」方法看看后端抽象有多宽。

`get_cache_backend()` 返回 cache 布局和本地原语（第 6 章 `CacheEngine` 里直接调用 `get_backend().get_cache_backend()`，见 `lmdeploy/pytorch/engine/cache_engine/engine.py:236` 附近，行号待核）。同一个 `CacheConfig` 在 CUDA 上被解释成一种 pool 布局，在昇腾上可能是另一种——但 `CacheEngine` 只认接口。

`update_step_context()` 在 `lmdeploy/pytorch/backends/cuda/op_backend.py:395`（行号待核）里做的是「把当前这一步的 batch 结构翻译成一坨 attention kernel 认识的 metadata」——`build_triton_attention_metadata`、`update_meta_flashmla`、`update_meta_flashattn` 都在这个函数里。这就是为什么第 8 章 [AttentionImpl](08_attentionimpl.md) 单开一章：metadata 不是一般算子构造，它和 attention kernel 是**双生**的。`OpsBackend` 只负责把「选哪个 metadata 类、怎么做预计算」这件事从模型代码里挪出去，具体实现交给 attention 那一章。

一个恰当的分层问题是：`OpsBackend` 的边界在哪里？**能进后端的**是平台差异（kernel、缓存布局、metadata、通信器、图捕获）；**不能进后端的**是模型结构、权重加载、调度策略、会话。`LlamaDecoderLayer` 永远属于模型层，`Scheduler` 永远属于引擎层（第 5 章 [Scheduler](05_scheduler.md)）。

## 设计取舍

**取舍一：单一 `build_op` 分发器 vs 每算子一个工厂方法。** 当前是一个巨型 `isinstance` 链，理论复杂度 O(n)。替代方案是注册表或 vLLM 风格的平台类（每个算子一个 `build_xxx`）。选单一入口换来的是：懒加载可以按分支做、`super()` 兜底路径统一、公共参数（如 `enable_deterministic`）只写一次。代价是 `op_backend.py` 会长成一个一千行的分派文件，新人看得头皮发麻——但这是**阅读成本**，不是**运行成本**，而且分派只在构建期发生。

**取舍二：spec 做 `frozen=True`。** 好处是哈希安全、职责清晰、无法事后篡改。代价是给 spec 加字段只能改定义，不能在后端里「顺手塞个私有参数」。这个约束是有意的：一旦允许在半路扩展 spec，`BuildSpec[T]` 的类型承诺就崩了。

**取舍三：后端接口宽而不窄。** 只做「算子工厂」会让 cache 布局、graph runner、通信器各自找地方补丁，补丁散落各处。宽接口把所有平台差异收进一处，代价是新增后端要实现的会很多，一个最低配的「hello 后端」也要填十几二十个方法。缓解办法正是 `DefaultOpsBackend` 提供默认实现，新后端只要覆盖真正的差异点。

**取舍四：进模型层还是进后端层的界线。** 这条线一旦模糊，代价是最高的——例如把 RoPE 的 `cos/sin` 表生成也塞进后端，模型层就会失去量化、切分、共享缓存的能力。这条线的划分原则是：**后端定义「怎么算」，模型定义「算什么」**。

**负载下的行为。** 这里的抽象全部发生在构建期，所以对推理时的吞吐几乎零影响。唯一会露馅的场景是「反复调用 `build_op`」——例如某个 speculative decoding 变体每步动态生成 MTP 模块。如果有人不小心把 `build_op` 放进 decode 循环，那串 `isinstance` 和懒 import 会变成真实开销；写法上通常用 `@lru_cache` 或「在 `__init__` 里一次性建好」来兜。

## 面试视角

**Q1：`OpsBackend.build_op` 为什么用 `isinstance` 链而不是注册表？各自代价是什么？**

答：因为这是个**构建期**分发，不是热路径分发，`isinstance` 的 O(n) 完全可接受；而且每个分支可以独立做懒加载 import，让「没装 flash-attn 的机器启动不失败」成为可能。继承体系还自带一条 `super().build_op()` 的默认回退链。注册表换来 O(1) 查找，但要手工维护父类默认、跨后端懒加载、以及「支持/不支持某 spec」的边界，复杂度转移到了维护成本上。常见踩坑：面试者答「注册表更好」，但没说出「为什么这里的构建期分派不需要 O(1)」。

**Q2：`BuildSpec[T]` 里的 `T` 是什么？为什么 spec 要 `frozen=True`？**

答：`T` 是结果的接口类型，`PagedAttentionBuildSpec` 的 `T` 就是 `AttentionImpl[AttentionMetadata]`。它保证工厂的 `build_op` 返回一个确实实现了 attention 接口的东西，静态类型检查器和 IDE 都能拿到真的类型而不是 `Any`。`frozen` 保证 spec 一旦构造就不可变，避免构建过程中被人塞私货；同时 spec 可哈希，后端拿它做缓存和比较都安全。常见坑：把 `T` 当成「输入」或者当 `Any`。

**Q3：要接入一个新硬件后端，最少要改哪些地方？**

答：最精简路径：① 在 `backends/base.py` 的继承树里新增一个 `XxxOpsBackend`，继承 `DefaultOpsBackend`；② 覆盖 `get_name()`；③ 覆盖 `build_op`，对确实有差异的 spec 返回本机实现，其他的 `super()` 保证默认；④ 覆盖 `get_attention_metadata_cls`、`get_k_block_shape`/`get_v_block_shape`、`get_cache_backend` 这些确实会不同的点；⑤ 在 `get_backend()` 的注册表里加分支（具体机制见 `lmdeploy/pytorch/backends/__init__.py`，行号待核）。一个常见错答是「改模型代码里各个 `nn.Module` 的 `forward`」——那要改的就不是一个文件，是全部模型。

**Q4：`get_k_block_shape` 为什么是后端接口而不是常量？**

答：因为 K/V cache 的物理布局和 attention kernel 的索引方式是绑定的。CUDA 上可能是 `(block_size, num_heads, head_size)`，其他地方可能是 head 维度在前，也可能是为量化额外开一维。`CacheEngine` 拿这个形状去分配显存，attention kernel 拿另外的假设去索引——形状错了不报错，直接读垃圾。把形状定义成后端接口，等于把「分配端」和「消费端」的形状约定写进同一个接口。常见坑：面试者答「因为不同后端有不同的 block_size」——block_size 其实是配置，不是形状，形状是维度的**排列**。

**Q5：`OpsBackend` 为什么包含 `update_step_context`、`get_attention_metadata_cls` 而不只是算子构造？**

答：因为 attention 类算子的性能由 metadata 的形状主导——分页表布局、`cu_seqlens`、FlashMLA 的 split 数、FA3 的 scheduler metadata，这些预计算本身就是 kernel 的一部分，只是跑在 host 上。如果把它们留在模型层，模型代码就要按 backend 分叉。塞进后端的代价是 `OpsBackend` 的接口比单纯「算子工厂」宽很多，新人看着不像「工具店」更像「联合指挥部」。区分点：`OpsBackend` **定义并选择** metadata 类，**真正的构建逻辑**在 [AttentionImpl](08_attentionimpl.md) 那章。

---

到这里，后端的职责边界已经清晰：**它决定哪些 kernel 被绑定，也决定 K/V 长成什么样、attention 元数据由谁计算。** 但它不决定「一次 attention 到底怎么算」——那是 kernel 自己的故事。下一章 [AttentionImpl](08_attentionimpl.md) 会把 `TritonAttentionImpl.forward` 拆开，看分页、量化、滑动窗口、FlashMLA 这些分支是怎么在一行 `self.paged_attention_fwd(...)` 里排队的。