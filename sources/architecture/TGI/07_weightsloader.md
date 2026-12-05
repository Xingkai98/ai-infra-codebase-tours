# Chapter 7: WeightsLoader

模型启动时最朴素的一场灾难是什么？不是 CUDA OOM，也不是显存碎片——是"文件读完了，但装进 GPU 的形状不对"。

先情景代入一下：你有一个 Llama-3-8B 的 Safetensors 仓库，`model.safetensors.index.json` 里几十个分片、几百个 `q_proj.weight`、`gate_proj.weight`、`down_proj.weight`。如果你天真地 `torch.load` 所有文件、然后按层名塞进 `nn.Module`——结果会是：

1. 用 `tensor_parallel=2` 跑，`q_proj` 在两张卡上重复算同样的 head，一半 GPU 白干。
2. 用 GPTQ 量化模型跑，`qweight` 是 int32 打包的 4bit，直接当 float 解出来就是一团噪声。
3. 用 `qkv_proj` 融合权重（Phi-3、Baichuan 常见）跑，按 `q_proj=0:1024` 切一刀，恰好把 Key 的头切到 Query 的卡上，attention 输出完全错乱。

这三个坑对应的其实是同一个问题：**"从盘子上的原始张量"到"能喂进层的本地张量"之间，还有一段路**。第 6 章的 [Model](06_model.md) 是主厨，负责决定这桌菜（这一 batch）怎么下锅；但主厨并不亲自去仓库拣货——他手头有一张清单（`config.json + quantize 配置`），交给仓库拣货员。

这一章讲的就是这位拣货员：`WeightsLoader`。

## 仓库拣货员：三份清单一份货

先给个全景图。拣货员每天要处理三类信息：

- **岗位说明书**（`WeightsLoader` 抽象类，`server/text_generation_server/utils/weights.py:13`（待核））——规定“拣货员必须会哪几种取货方式”。
- **仓库货架**（`Weights` 类，`server/text_generation_server/utils/weights.py:154`（待核））——真正的 Safetensors 索引：哪个张量在哪个文件、怎么按 rank 切片。
- **具体派工单**（`DefaultWeightsLoader` / `GPTQWeightsLoader` / `FP8 loader` 等，见 `server/text_generation_server/utils/quantization.py:141`（待核））——同一次取货，拣货员可能拿原始 fp16、可能拿 int32 打包的 4bit、可能拿 fp8 缩放后的版本。

换句话说：`Weights` 是**怎么切**，`WeightsLoader` 是**怎么读 + 怎么包装**。两者配合才能把正确的张量送到正确的层。

## 岗位说明书：`WeightsLoader` 抽象了什么

打开 `utils/weights.py`，第一个类就是抽象基类。它真正规定的取货动作有五条，其中四条是必须实现的：

```python
class WeightsLoader(ABC):
    @abstractmethod
    def get_weights(self, weights, prefix): ...
    @abstractmethod
    def get_weights_col_packed(self, weights, prefix, block_sizes): ...
    def get_weights_col(self, weights, prefix):
        return weights.get_multi_weights_col([prefix], 0)
    @abstractmethod
    def get_multi_weights_col(self, weights, prefixes, dim): ...
    @abstractmethod
    def get_weights_row(self, weights, prefix): ...
```

（见 `server/text_generation_server/utils/weights.py:24`（待核）起）

这五条动作对应一个 Transformer 里权重出现的五种典型形态，值得逐一对应：

| 方法 | 对应层的形态 | 典型例子 |
|---|---|---|
| `get_weights` | 不做张量并行，只读一次 | LayerNorm 的 `weight` / `bias` |
| `get_weights_col` | 按列（输出维度）切分 | `q_proj`、`o_proj.bias` |
| `get_multi_weights_col` | 多个前缀按列切分后拼接 | `[q_proj, k_proj, v_proj]` 融合成一个 QKV |
| `get_weights_col_packed` | 打包在一起的权重按 block 比例切分 | Phi-3 的 `qkv_proj`、`gate_up_proj` |
| `get_weights_row` | 按行（输入维度）切分 | `down_proj` |

一个细节：`get_weights_col` 是**具体方法**，默认转去调 `get_multi_weights_col`。这样任何实现者只需写好"拼接式列切分"，单前缀的列切分自然就通了——这是抽象类里经典的**模板方法**取舍。

## 拣货员和货架的通信：`Weights` 是真正的 I/O 层

`WeightsLoader` 的每个方法第一个参数都是 `weights: Weights`。这不是装饰——子类必须回头调用 `Weights` 的方法去真正读文件。看 `DefaultWeightsLoader` 最核心的几行：

```python
def get_multi_weights_col(self, weights, prefixes, dim):
    w = [weights.get_sharded(f"{p}.weight", dim=0) for p in prefixes]
    return self.weight_class(torch.cat(w, dim=dim))
```

（见 `server/text_generation_server/utils/weights.py:133`（待核）附近）

它没有自己碰过 `safe_open`，也没算过 `rank`。所有脏活都压在 `Weights.get_sharded` 那一边。

那 `Weights` 的内部长什么样？构造时它会做一次"全仓库巡检"：

```python
routing = {}
for filename in filenames:
    with safe_open(filename, framework="pytorch") as f:
        for k in f.keys():
            routing[k] = filename
```

（`server/text_generation_server/utils/weights.py:164`（待核）附近）

把 `tensor_name → filename` 建成一张字典 `self.routing`。之后 `get_filename(name)` 就变成一次字典查找（见 `server/text_generation_server/utils/weights.py:196`（待核）），命中的文件用 `self._handles` 缓存打开的 `safe_open` 句柄，避免每个张量都重开一遍文件。

这正是 **Safetensors 相比 `torch.load` 的巨大优势**：文件里的 header 全是 JSON，键名可枚举，一个 index 就能把"哪个张量在哪个分片"变成 O(1) 查表，不用把所有 weight 一次性读进内存。大模型动辄几十个分片、几百 GB，没有这个机制你根本加载不起。

## 张量并行：切哪一刀，全看方向

`Weights` 最核心的数学只有两行代码。假设 `world_size = N`、当前 `rank = r`：

- **列并行**（`dim=0`）：按输出通道切，第 r 张卡拿 `[r * size/N, (r+1) * size/N)` 行 → 每卡算出的输出分片直接拼接（或保持分片），不需要 all-reduce。
- **行并行**（`dim=1`）：按输入通道切，每卡只拿 `weight[:, r * size/N : (r+1) * size/N]`，各卡算出的部分和需要 all-reduce 相加。

`get_partial_sharded`（`server/text_generation_server/utils/weights.py:257`（待核））实现了一个宽容版本：它允许最后一块"略小于其它块"，因为 vocab size 往往不能被 N 整除；而 `get_sharded` 加了 `assert size % world_size == 0`，字典式的模式——只要有一点点不能整除，立即报错。

更有意思的是 `get_packed_sharded`。假设 Phi-3 把 QKV 打包进一个张量，形状是 `[q_size + k_size + v_size, hidden]`，如果直接 `get_sharded(dim=0)` 按 N 等分，那把 Q 切到 rank 1、K 切到 rank 0，attention 直接算出垃圾。`get_packed_sharded` 的做法是：

```python
block_sizes = _blocks_to_block_sizes(total_size, blocks)  # [Q, K, V]
for block_size in block_sizes:
    start = rank * (block_size // world_size)
    stop  = (rank + 1) * (block_size // world_size)
    tensors.append(slice_[block_offset + start : block_offset + stop])
torch.cat(tensors, dim=dim)
```

（见 `server/text_generation_server/utils/weights.py:299`（待核）起）

用一句人话总结：**先在 block 内部切，再按 block 顺序拼接**。这样才能让第 r 张卡拿到"Q 的第 r 段 + K 的第 r 段 + V 的第 r 段"，正好对应这一卡负责的那几个 head。

## 打包规则：QKV 和 Gate/Up 的区别

等一下！上面 `_blocks_to_block_sizes` 用到的 `blocks` 参数，就是告诉 `get_packed_sharded` "这个张量是怎么打包的"。

- QKV 打包：`block_sizes = [num_attention_heads, num_key_value_heads, num_key_value_heads]`——注意是 **GQA 的比例**，不是随便三分。Mistral-7B 的 `num_key_value_heads=8, num_attention_heads=32`，所以是 `[32, 8, 8]`。
- Gate/Up 打包：`block_sizes = 2`，按"两块等大"切。
- 通用场景：`block_sizes` 也可以是显式的比例数组 `[2, 1, 1]`，表示 `[2/4, 1/4, 1/4]` 三块。

这一层抽象直接由 `Weights` 暴露成两个便捷方法（`get_weights_col_packed_qkv` 和 `get_weights_col_packed_gate_up`），上层 `TensorParallelColumnLinear.load_qkv` / `load_gate_up` 直接调用即可——无需知道 Safetensors 里是否真的把三块拼在了一起。

→ 下一章 [TensorParallelColumnLinear](08_tensorparallelcolumnlinear.md) 会站在这一层之上，讲"拿到权重之后怎么变成一个能 forward 的层"。

## 为什么需要"多重拣货员"：`get_loader` 工厂

读到这里你会问：`DefaultWeightsLoader` 已经能应付 fp16 了，那 GPTQ、AWQ、FP8、Marlin 这些量化模型的拣货员长什么样？

它们不是"另起炉灶"，而是**同样五个动作，不同实现**。做法很朴素：`get_loader` 是个大 switch：

```python
def get_loader(quantize, model_id, revision):
    if quantize == "compressed-tensors":
        return CompressedTensorsLoader(config)
    if quantize in {"awq", "gptq"}:
        if can_use_gptq_marlin(...):
            return GPTQMarlinWeightsLoader(...)
        else:
            return GPTQWeightsLoader(...)
    elif quantize == "bitsandbytes":
        return DefaultWeightsLoader(BNBWeight)
    elif quantize == "fp8" or quantize is None:
        return HybridFP8UnquantLoader(...)
```

（见 `server/text_generation_server/utils/quantization.py:141`（待核）起）

这里用 `DefaultWeightsLoader` 加一个特殊的 `weight_class`（比如 `BNBWeight`）也很有意思——**"读 + 切"这套规则完全复用，"包装成非线性层"这一步延后**。这跟 `WeightsLoader` 的抽象是正交的：你换了硬件或量化算法，只需要重写 `get_linear`。

一个实战坑：`quantize` 的值其实可以从 `config.json` 里自动判断（`server/text_generation_server/models/__init__.py` 里有段逻辑，检测到 `quant_method=fbgemm_fp8` 就自动把 `quantize` 设为 `"fp8"`），但真正决定加载哪一个 loader 的仍是 `get_loader` 的 if 链——所以生产里推 `quantize=None` 但你却意外拿到 GPTQ loader 的时候，先去看 `config.json` 里有没有 `quantization_config`。

## 一张图看清整个链路

下面这张时序图画的是"层代码请求 `q_proj` 权重"的完整路径。注意这里出现了几个回调，因为 loader 会**反过来**调用 `Weights`：

```mermaid
sequenceDiagram
    participant L as ModelLayer
    participant W as Weights
    participant P as Loader
    participant S as Safetensors

    L->>W: 请求列切分权重
    W->>P: 委托给当前 loader
    P->>W: 请求拼接多前缀列
    W->>S: 打开文件并按 rank 切片
    S-->>W: 返回本 rank 的原始张量
    W-->>P: 返回拼接后的本地张量
    P-->>W: 包装成 Weight 对象
    W-->>L: 交给层使用
```

注意这中间换过一次"方向"：一开始是 Weights 委托给 loader（`W -> P`），然后 loader 反过来要求 Weights 做切片（`P -> W`）——这种双向调用是一种**拉回式委托**。表面看是反转控制，其实是为了让"打包规则 + 量化算法"和"仓库 I/O"解耦：loader 可以是一个纯函数（给定 `Weights` 和 `prefix` 返回张量），`Weights` 也不认识任何量化算法。

## 设计取舍

这套抽象为什么长这样，成本是什么？几条具体取舍：

1. **抽象层数多带来的学习曲线**。理想情况下，加载权重只需要 `weights[name]`。但现实是四种约束叠加：张量并行（`world_size`、`rank`）、打包（`block_sizes`）、量化（`weight_class`）、Safetensors 分片（`routing`）。五方法抽象是一种"至少需要"的边界，少了任何一个就要在别处写魔法。

2. **`get_weights` 和它的兄弟们语义略有不一致**。仔细观察 `DefaultWeightsLoader`：`get_weights` 返回**裸 tensor**（`return weights.get_tensor(...)`），而其它四个方法返回**`Weight` 包装对象**（`return self.weight_class(...)`）。这是一个历史遗留的不一致，调用方要自己区分——但代价是某些 fp8 自动转换的上下文里，`get_weights` 走不到 `weight_class`。生产里 `no_fp8` 上下文（`server/text_generation_server/models/custom_modeling/flash_llama_modeling.py` 里的 `no_fp8` 函数）就是为了绕开这个边界。

3. **`Weights.get_tensor_shard` 是死代码**。`server/text_generation_server/utils/weights.py` 里定义了一个按 rank 切分普通 tensor 的方法，但全仓库几乎没人调它——真正的切分走 `get_sharded`。留着它不影响正确性，但如果有人照着它抄，很容易漏掉 `assert size % world_size == 0` 而踩到静默 bug。

4. **打包参数的运行时检查不充分**。`_blocks_to_block_sizes` 里只有 `assert total_size % total_blocks == 0`，验证的是"能不能整除比例和"；但没有验证"你传的比例和模型的 `num_heads / num_key_value_heads` 是否一致"。传错了就是静默切错——所以 `get_weights_col_packed_qkv` 这类便捷方法实际承担了很多隐性的正确性责任，不要绕过它。

5. **性能代价**：`safe_open` 每次打开文件仍然要解析 JSON header。生产里靠 `self._handles` 缓存句柄，但如果一个模型有 50+ 分片、一个 shard 只存 3 个张量，句柄缓存命中率其实不高。这是 Safetensors 分片指数级增多带来的固有成本。

## 面试视角

**Q1：为什么要拆出 `Weights` 和 `WeightsLoader` 两个概念？合并成一个类不行吗？**

答：核心是关注点分离。`Weights` 负责"文件 I/O + rank 切片 + aliases 解析"——这是与存储格式强绑定、与算法弱绑定的部分；`WeightsLoader` 负责"打包规则 + 量化算法 + 包装成非线性层"——这是与存储格式弱绑定、与算法强绑定的部分。合在一起会出现 8 种 `quantize` × 5 种切分方式 = 40 个分支，无法维护。现代推理框架（vLLM、TensorRT-LLM）全都是同样的双层结构。**典型误区**：认为"封装就是给一个类加更多方法"——真正的边界划分应该跟着"变更频率"走，I/O 很少变，量化算法几周一个新版本。

**Q2：`get_packed_sharded` 里的 `block_sizes` 参数，为什么不能直接传给 `torch.chunk`？**

答：因为 block 之间的切分是独立的，不是按比例首尾相接。以 QKV 为例，`[32, 8, 8]` 表示 Q 占 32 份、K 占 8 份、V 占 8 份。如果按 N=4 直接 `chunk(4)`，第 0 块正好覆盖 Q 的前 1/4（没毛病），但 K 是从 `32/48` 那个位置开始的，会被切碎。`_blocks_to_block_sizes` 先算出每块的绝对长度 `[Q, K, V]`，再在每块**内部**按 rank 切：`slice[block_offset + rank*(Q/N) : block_offset + (rank+1)*(Q/N)]`。**典型误区**：把 `block_sizes` 理解成"比例"并按比例切——它其实是"块的比例"，先算块长再切块。

**Q3：`Weights.get_tensor` 里为什么要保留 int8/int32/int16/fp8 这几种 dtype，不统一转成 `self.dtype`？**

答：因为量化权重就是这么存的。GPTQ 把 int4 打包成 int32，Exl2 用 int16，FP8 是 `torch.float8_e4m3fn`——一旦无脑 `.to(self.dtype)` 就会把整段比特流重新解释成浮点，语义全丢。所以 `get_tensor`、`get_partial_sharded`、`get_packed_sharded` 都维护一份"不要转"的 dtype 白名单。**典型误区**：以为加个白名单很简单——实际上你得考虑 HPU（Habana）的特殊 layout、`float8_e5m2` 和 `e4m3fn` 的取舍，代码里在 `to_dtype=False` 参数上都有踩坑的痕迹。

**Q4：`WeightsLoader.get_weights` 返回裸 tensor，而 `get_weights_row` 返回 `Weight` 对象，为什么两套语义并存？**

答：历史演进。最早所有函数都返回裸 tensor，后来为了支持量化，`get_weights_*` 全部改成返回 `Weight` 包装，`get_weights` 由于经常被 LayerNorm 之类的小层调用，改动面太大被保留下来。代价是 fp8 上下文要手动 `use_loader` 切换到 `HybridFP8UnquantLoader`（见 `no_fp8` 上下文管理器，`server/text_generation_server/models/custom_modeling/flash_llama_modeling.py`）+ 手工调整包装逻辑。**典型误区**：想当然以为 `get_weights` 会做量化——不会，它返回的就是原始张量。

**Q5：如果 `world_size = 8` 且 vocab size 是 32001（不能被 8 整除），加载会崩吗？**

答：`get_sharded` 会崩（`assert size % world_size == 0`）；`get_partial_sharded` 不会，它会算 `block_size = ceil(size/N)`，最后一块偏小。`TensorParallelEmbedding.load` 用的正是后者——因为 vocab size 从来不被保证整除。修复方式是在 `Embedding.forward` 里用 `min_id/max_id` 做越界映射，把越界 id 塞到 null_idx。**典型误区**：认为"不能整除"是个数据问题、需要改词表——实际上几乎所有 Embedding 加载都主动接受"最后一块小一点"。

## 到下一章

拣货员把正确的张量从 Saffetensors 里捞出来了，也按 rank 切好了，但真正的 forward 还得看这堆张量怎么组装成一个能算 attention 的层。这就是下一章 [TensorParallelColumnLinear](08_tensorparallelcolumnlinear.md) 要讲的事：`get_weights_col` 返回的东西怎么变成 `TensorParallelColumnLinear`、`TensorParallelRowLinear`、`TensorParallelEmbedding` 三兄弟——以及为什么 `qkv` 要在列方向并行、`down_proj` 要在行方向并行。你会发现，拣货员今天的所有努力，都是为了下一章那几行 `torch.matmul` 能跑得又对又快。