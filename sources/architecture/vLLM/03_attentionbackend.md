# Chapter 3: AttentionBackend

假设你把同一个 Llama-3-8B 部署两次：一次在 H100 上，一次在只有老 A100 的机器上。另外，你还想试试把 KV cache 量化成 FP8，把显存再压一压。

三次部署，`LlamaAttention.forward` 一个字都没改：

```python
qkv, _ = self.qkv_proj(hidden_states)
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
q, k = self.rotary_emb(positions, q, k)
attn_output = self.attn(q, k, v)
```

（`vllm/model_executor/models/llama.py:265`，行号以当前分支为准）

可底层真正跑的 kernel，是三个完全不同的实现。是谁在什么时候，把 `self.attn` 这一行调用"接"到了不同的引擎上？答案就是本章的主角：`AttentionBackend`。

---

## 一、发动机规格书

真实的发动机有柴油、汽油、涡轮增压，接口却都是那几个：进油口、排气口、输出轴。只要这几个口的尺寸对得上，车厂就能换发动机，而不用重新画整台车。

`AttentionBackend` 就是 vLLM 给注意力 kernel 定的这份"接口规格书"。它本身不算任何东西，只规定**一个注意力实现必须回答哪些问题**。

看骨架（`vllm/v1/attention/backend.py:61`）：

```python
class AttentionBackend(ABC):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]

    @staticmethod
    @abstractmethod
    def get_name() -> str:
        raise NotImplementedError
```

三个抽象方法是最核心的（`vllm/v1/attention/backend.py:98`）：

```python
    @staticmethod
    @abstractmethod
    def get_impl_cls() -> type["AttentionImplBase"]:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_builder_cls():
        raise NotImplementedError
```

这三者分工非常清晰：

- `get_name()` 返回一个字符串，比如 `"FLASH_ATTN"`。它出现在日志、指标、以及"当前用了哪个后端"的排查信息里。
- `get_impl_cls()` 返回**干活的类**。这个类的实例持有 `q/k/v` 张量，最终调用 CUDA kernel，把 attention 算出来。
- `get_builder_cls()` 返回**造元数据的类**。注意它不是干活的，它是"排班表印刷厂"——把这一批请求的 block table、slot mapping、序列长度整理成 kernel 认识的格式。

为什么"干活"和"造表"要分成两个类？因为它们的生命周期完全不同：元数据每个 step 都要重建一次（batch 变了），而 impl 实例跟着模型层走，整个进程只建一次。分开之后，`torch.compile` 可以只编译算的那一半，而排班那一半留在 Python 里随便改。

---

## 二、能力矩阵：不是每台发动机都能装每辆车

抽象接口解决了"形状对不上"，但没解决"装不上"。一台 4 缸发动机塞不进重卡，同样，某个 attention kernel 可能只支持 128 的 head size，换个 256 的就崩。

vLLM 的处理方式不是"试一下，崩了再说"，而是**让后端自己提前声明能力边界**。`AttentionBackend` 上有一大排 `supports_*` 类方法，默认值都非常保守：

```python
@staticmethod
def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
    return [MultipleOf(1)]
```

（`vllm/v1/attention/backend.py:77`）

默认是 `MultipleOf(1)`，意思是"block size 只要是 1 的倍数我都行"——也就是没有约束。反过来，如果某个 kernel 要求 block size 必须是 16 的倍数，它就返回 `[MultipleOf(16)]`。这里用"倍数"而不是"枚举"是有讲究的：vLLM 的 block size 是可配置的（16、32、64……），如果写成枚举，每加一种配置就要改后端；写成倍数，一次声明管一辈子。

`supports_block_size` 就据此做取模判断，`get_preferred_block_size` 则在用户没指定时，从支持列表里挑一个最小的合法值。

`FlashAttentionBackend` 的声明长这样（`vllm/v1/attention/backends/flash_attn.py:500`）：

```python
class FlashAttentionBackend(AttentionBackend):
    supports_kv_cache_update_bypass: bool = True
    supported_dtypes = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes = ["auto", "float16", "bfloat16", "fp8", "fp8_e4m3"]
```

对比基类的默认 `["auto", "float16", "bfloat16"]`，多出来的两项 `"fp8"` 和 `"fp8_e4m3"` 就是这台发动机的"额外档位"：它能吃 FP8 量化过的 KV cache。换一个不支持的后端，这份列表里没有 fp8，能力校验就会把它拦下来。

---

## 三、校验：一次问完所有问题

有了能力声明，怎么用？答案是 `validate_configuration`（`vllm/v1/attention/backend.py:285`）。这个函数接收一大串"这辆车长什么样"的参数——head size、dtype、KV cache dtype、block size、是不是 MLA、有没有 attention sink、要不要 sliding window、设备算力行不行——然后**返回一个字符串列表**：

```python
invalid_reasons = []
if not cls.supports_head_size(head_size):
    invalid_reasons.append("head_size not supported")
if not cls.supports_dtype(dtype):
    invalid_reasons.append("dtype not supported")
```

返回列表而不是布尔值，是这里最重要的设计细节，我们会在「设计取舍」里展开。先记住结论：**空列表 = 可以用；非空列表 = 不能用，而且列表里每一条都会进日志**。

有一个方法值得单独看：`supports_combination`。前面那些 `supports_*` 检查的都是**单个维度**——head size 行不行、dtype 行不行。但现实里的坑经常是组合出来的：head size 128 行、fp8 KV cache 也行，可 **128 的 head size 配 fp8** 就不行。`supports_combination` 就是给这种交叉约束留的口子，返回 `None` 表示放行，返回字符串表示拒绝理由。

---

## 四、选择是怎么发生的

把上面的零件串起来，一次后端选择的完整路径大致是这样：

```mermaid
sequenceDiagram
    participant L as LlamaAttention
    participant A as AttentionLayer
    participant S as Selector
    participant B as Backend
    participant W as Worker

    L->>A: 构造注意力层并声明注意力类型
    A->>S: 请求当前平台上可用的候选后端
    S->>B: 询问后端名称与实现类
    S->>B: 传入头维度与数据类型做能力校验
    B-->>S: 返回不能使用的原因列表
    S-->>A: 选中第一个没有拒绝理由的后端
    A->>B: 取得实现类与元数据构造器
    W->>B: 收集后端支持的缓存布局
```

几个值得注意的点：

**候选列表按优先级排列**，选择器从头往后扫，第一个"拒绝理由为空"的就是赢家。这是"先到先得"而不是"打分最高"。好处是完全确定——同样的配置永远选出同一个后端，不会因为机器负载不同导致行为漂移。坏处是优先级表本身成了调优对象，加一个新后端就要想清楚它该排在第几。

**选择发生在启动时，不是每次前向**。一旦选定，整轮服务都用它。这意味着一批请求里如果既有 prefill 又有 decode，甚至有投机解码的草稿 token，都靠**同一个 impl 内部做分支**来应付。

**选择结果会往上冒**。`WorkerBase.get_supported_kv_cache_layouts`（`vllm/v1/worker/worker_base.py:125`）把后端的偏好收集起来：

```python
def get_supported_kv_cache_layouts(self) -> list[str]:
    backends = get_current_attn_backends(self.vllm_config)
    return [layout.name for layout in get_supported_kv_cache_layouts(backends)]
```

然后 `Executor.get_supported_kv_cache_layouts`（`vllm/v1/executor/abstract.py:246`）用 `collective_rpc` 把每个 worker 的答案汇总到主进程，主进程挑一个所有 worker 都接受、且排在最前面的布局，再 `set_kv_cache_layout` 广播回去。

为什么要绕这一大圈？因为 TP=8 的时候，8 个 worker 可能因为显卡型号不同而偏好不同的布局。KV cache 是**物理内存布局**，8 张卡必须用同一种，否则 rank 0 存的块 rank 1 读不出来。这个"先收集、再定夺、后广播"的三段式，是 vLLM 处理跨 rank 配置协商的统一套路。

---

## 五、不只是"因果注意力"

`AttentionType` 是个 `StrEnum`（`vllm/v1/attention/backend.py` 开头）：

```python
class AttentionType(StrEnum):
    DECODER = "decoder"
    ENCODER = "encoder"
    ENCODER_ONLY = "encoder_only"
    ENCODER_DECODER = "encoder_decoder"
```

为什么用字符串枚举而不是 `IntEnum`？注释写得很直白：为了兼容 `torch.compile`。整数枚举在编译图里容易变成"魔数"，字符串更稳定。

基类的 `supports_attn_type` 默认只认 `DECODER`。也就是说，**默认情况下所有后端都只做因果注意力**，想做别的必须显式覆写。这是刻意的保守：多支持一种类型就多一份测试矩阵。

有意思的是 `LlamaAttention` 的用法（`vllm/model_executor/models/llama.py` 的 `LlamaDecoderLayer.__init__`）：如果 HF config 里写了 `is_causal=False`，它就把 `attn_type` 设成 `ENCODER_ONLY`。这就是为什么 LLaMA 架构能被拿来当嵌入模型（比如某些 Nemotron embedding 变体）——同一个模型代码，换一个 `AttentionType`，注意力语义就变了。

---

## 六、所有后端共享的那张排班表

前面说 `get_builder_cls` 返回"排班表印刷厂"。那排班表的原料是什么？是 `CommonAttentionMetadata`：

```python
@dataclass(slots=True)
class CommonAttentionMetadata:
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    num_reqs: int
    block_table_tensor: torch.Tensor
    slot_mapping: torch.Tensor
```

（`vllm/v1/attention/backend.py` 末尾附近）

这几个字段像电影院：

- `num_reqs` 是今天来了几组客人。
- `query_start_loc` 是每组客人坐在第几排到第几排——这是个前缀和数组，长度 `batch+1`。
- `seq_lens` 是每组客人各自的电影已经放了多少分钟（已计算的 token 数）。
- `block_table_tensor` 是座位表：逻辑上的第几块对应物理显存的第几块。
- `slot_mapping` 是"这一批要写入的座位号"，KV cache 写入时按它落座。

之所以叫"Common"，是因为它在**层与后端之间共享**。一个 32 层的模型，每层都有一份自己的 KV cache，但排班表是同一份——层号不同只是换一张座位表基址。每层的 builder 拿这份 Common 数据，加工成自己后端认识的形状。

而 `AttentionMetadata` 本身是个**空类**，一行 `pass`。它纯粹是个类型标记，让 builder 的返回值有个统一的名字。真正的字段全在各后端自己的子类里。

---

## 七、设计取舍

**为什么用 classmethod 而不是"注册表 + 实例"？**

用类方法的好处是：**不用实例化就能过滤**。选择器要在构造模型之前就知道后端能不能用，这时候连 GPU 都没初始化，更不可能建实例。代价是后端不能携带状态——一个 `AttentionBackend` 子类基本就是一堆 `@classmethod`。当某个能力真的依赖运行时信息（比如"这个 kernel 在这个具体 head 数下能不能用"），就只能靠后补的钩子：`get_supported_kernel_block_sizes_for_layers` 接收层名列表，`customize_spec` 允许后端事后修改 KV cache spec。后者在源码注释里被明说成"临时兼容 API"，未来会消失（`vllm/v1/attention/backend.py`，`customize_spec` 的 docstring）。

**为什么 `validate_configuration` 返回 `list[str]` 而不是抛异常或返回 bool？**

想象你在调试："为什么我的模型选了慢后端？"如果返回 bool，你只知道"不行"；如果抛异常，你只知道第一个不行。返回列表，日志里能一次看到**全部**拒绝理由——"head size 不支持 + kv_cache_dtype 不支持 + sliding window 不支持"。调一个大模型时，这一点能省掉好几轮重启。

代价是调用方必须记得检查"列表是否为空"。写成 `if reasons:` 还是 `if len(reasons) > 0:`，甚至忘记检查，编译器都不会管。这是典型的"用类型系统换诊断能力"。

**为什么能力用一堆 `supports_*` 布尔方法，而不是一个能力字典？**

字典更紧凑，但布尔方法在 IDE 里有补全、有类型、能被 `torch.compile` 静态识别，而且子类覆写时不容易打错 key。代价是这个文件里堆了二十多个 `supports_*`——`supports_sink`、`supports_alibi_sqrt`、`supports_mm_prefix`、`supports_per_head_quant_scales`、`supports_rswa`、`supports_hisparse`……每加一个新特性就加一个方法。这是一种**用样板代码换可发现性**的赌注，在 vLLM 这种特性极多的项目里，通常赌对了。

**为什么基类默认值这么宽松？**

`get_supported_kernel_block_sizes` 默认 `MultipleOf(1)`，`supported_kv_cache_dtypes` 默认允许 `"auto"`，`supports_compute_capability` 默认 `True`。宽松的默认值让新后端接入成本极低——写三个抽象方法就能跑起来。但宽松也意味着"看起来支持，实际不支持"的风险，所以必须有 `validate_configuration` 这层兜底，把散落的 `supports_*` 全部串起来检查一遍。**默认宽松 + 集中校验**，是这套设计真正的骨架。

**负载下会怎样？**

最脆的地方是"启动时定死"。如果一批请求里混了 chunked prefill（长 query）和 decode（query 长度 1），同一个 impl 必须在内部走两条完全不同的 kernel 路径。这在 FlashAttention 里体现为 varlen 调用和 decode 调用的分支。如果某个后端没写好这个分支，表现不是崩溃，而是**性能和正确性悄悄退化**——因为 batch 里混排是常态，测试不覆盖到就会漏。

另外，`supports_device_cpu_query_lens_mismatch` 这个方法的默认实现是 `return not cls.is_ssm()`，它防的是：投机解码在设备上裁剪草稿 token 后，GPU 上的 query 长度和 CPU 上的对不上了。绝大多数 attention 后端无所谓，但 SSM（状态空间模型）后端的状态规划是照着 CPU 边界算的，必须主动 opt out。这类"默认可以，特例不行"的方法，正是宽松默认值付出的利息。

---

## 八、面试视角

**Q1：vLLM 为什么要把 attention 后端抽象成类，而不是在模型里写 if/else？**

答题骨架：先说清机制——模型层只调用 `self.attn(q, k, v)`，完全不知道底层是 FlashAttention 还是别的；选择发生在 `AttentionBackend` 的 `validate_configuration` 之后，结果是"选一个 impl 类"。再说收益——新硬件接入只需要新增一个子类并声明 `supports_*`，模型代码零改动；同时能力矩阵让"不支持"在启动时暴露，而不是运行时崩。最后说边界——这套抽象只在注意力这一层，MLP、MoE 的 kernel 选择是另一套机制，不要以为整个前向都被统一了。

常见坑：答成"为了性能"。抽象本身不提速，提速来自具体 kernel；抽象的作用是**让正确的 kernel 被选中**。

**Q2：`get_impl_cls` 和 `get_builder_cls` 为什么要分开？**

答题骨架：`get_impl_cls` 返回干活的类，实例跟模型层同生命周期，全进程只建一次；`get_builder_cls` 返回造元数据的类，每个 scheduling step 都要重建（batch 变了、block table 变了）。分开之后，前者可以进 `torch.compile` 的图，后者留在 Python 里随便改。反过来如果合成一个类，编译边界就糊了。

常见坑：以为 builder 是"工厂模式"。它不是造 impl 的工厂，它造的是 `CommonAttentionMetadata` → 后端专属 `AttentionMetadata` 的转换结果。

**Q3：`validate_configuration` 返回 list 而不是 bool，好处与风险各是什么？**

答题骨架：好处是调试友好——一次报告全部拒绝理由，用户能一次性修完所有配置。风险是调用方契约变松：忘了判空就会选中一个实际不可用的后端。缓解方式是集中校验（所有检查在一个函数里，不会有人漏调某个 `supports_*`）。

常见坑：说"返回 list 是为了支持多个后端"。不对，它描述的是**单个**后端对一组配置的拒绝理由。

**Q4：`MultipleOf(16)` 和枚举 `[16, 32, 64]`，为什么选前者？**

答题骨架：block size 是配置项，枚举的话每加一种取值所有后端都要改；倍数的话一次声明覆盖所有未来取值。`supports_block_size` 用取模判断，`get_preferred_block_size` 在用户没指定时挑最小合法值。边界在于：如果某个 kernel 真的只支持特定的几个值且不构成倍数关系（比如 16 和 24），`MultipleOf` 表达不了，只能退回枚举。

常见坑：以为 `MultipleOf` 是"最小值"。不是，它是整除约束。

**Q5：一个模型在 H100 上能用 FlashAttention，换到别的卡上会怎样？**

答题骨架：选择器遍历候选后端，逐个调 `validate_configuration`，其中 `supports_compute_capability` 会看 `DeviceCapability`。全都拒绝时行为取决于上层——通常报错并打印**所有**后端的拒绝理由列表，这也是返回 list 的最大价值。如果用户显式指定了后端（通过 VllmConfig 里的 `AttentionConfig`），则不走自动挑选，直接用，跑不通就崩。

常见坑：以为会自动降级到某个"通用后端"。vLLM 不会偷偷换成一个慢实现，它要么选一个合法的，要么报错。

---

## 九、下一站

到这里，注意力"用哪台发动机"的问题解决了。但发动机装在车上，车得有人开——谁持有 `AttentionImpl` 实例？谁在 worker 进程里真正把 `q/k/v` 喂进去？谁负责在初始化阶段把 8 张卡上的后端配置对齐？

那是 [WorkerBase](04_workerbase.md) 的活。它站在 `AttentionBackend` 之上，把"选好的后端"和"加载好的权重"、"分好的 KV cache"一起收进每一张卡，然后开始跑第一步前向。第 1 章 [VllmConfig](01_vllmconfig.md) 的开业总单、第 2 章 [BaseModelLoader](02_basemodelloader.md) 搬进来的家具，最终都会在那个类里汇合。