# Chapter 8: TensorParallelColumnLinear

一张 70B 模型的 MLP 里，`gate_proj` 和 `up_proj` 的权重可能各有几十亿参数。如果每张 GPU 都完整存一份、完整算一遍，那 8 张卡不仅没帮忙，反而像 8 个人围着同一张桌子各搬一遍——力气花得更多，桌子还没挪动。

更具体地问：当隐藏维度是 4096、中间维度是 11008、`tensor_parallel=2` 时，`gate_proj` 这一层到底该怎样切，才能让两张卡各算一半、显存各省一半，而且最后结果还对？

这一章讲的就是 TGI 里负责“把线性层按输出维度切开”的 `TensorParallelColumnLinear`。它和 `RowLinear`、`Embedding` 一起，把一个大矩阵计算分片到多张 GPU。你可以把它想成多人协作搬一张大桌子：每人负责桌子的一部分，最后再合并结果。只是在这一层里，合并动作被刻意留给了下一层。

## 先看它在整个系统里的位置

前几章已经把请求链路铺完了：Rust 侧的 [TextGenerationService](01_textgenerationservice.md) 定义菜单，[Backend](02_backend.md) 负责调度，[Infer](03_infer.md) 做准入和流式拼装，[Queue](04_queue.md) 和 [Batch](05_batch.md) 把请求打包成 batch。到了 Python 侧，[Model](06_model.md) 是主厨，决定这一批 token 怎么下锅；[WeightsLoader](07_weightsloader.md) 是仓库拣货员，把 Safetensors 里的原始张量切成能喂进层的形状。

`TensorParallelColumnLinear` 不在请求链路上，它在模型内部。它不关心 batch id，也不关心 streaming；它只关心一件事：**这一层的权重已经按输出维度切好了，我如何用它做一次局部矩阵乘法。**

定义在 `server/text_generation_server/layers/tensor_parallel.py:118`：

```python
class TensorParallelColumnLinear(SuperLayer):
    @classmethod
    def load(cls, config, prefix, weights, bias):
        weight = weights.get_weights_col(prefix)
        ...
```

注意它继承的是 `SuperLayer`。`SuperLayer.forward` 非常薄，只有一行 `return self.linear.forward(x)`，位置在 `server/text_generation_server/layers/tensor_parallel.py:35`。这意味着 `TensorParallelColumnLinear` 自己**没有**额外的通信逻辑。它不像 `RowLinear` 那样在 forward 里做 `all_reduce`。它只是把一个已经切好的本地线性层包起来。

这就是理解它的第一把钥匙：**切分发生在权重加载阶段，不发生在 forward 阶段。**

## 线性层到底切哪一边

先复习一下线性层的数学形状。忽略 bias，一个线性层做的是：

```text
Y = X @ W
```

其中 `X` 是 `[tokens, hidden]`，`W` 在数学上可以看成 `[hidden, output]`，输出 `Y` 是 `[tokens, output]`。

列切分的意思是：把 `W` 的**输出维度**切成 `tp` 份。每张卡只保留 `[hidden, output/tp]` 这一块权重，于是每张卡算出的 `Y_local` 是 `[tokens, output/tp]`。每张卡都拿到了完整的 `X`，但只产出输出向量的一部分。

这正好对应“多人搬桌子”的类比：桌子有 8 条腿，每个人只负责自己那两条腿；每个人都知道桌子整体长什么样，但不需要把整张桌子都扛起来。

不过 PyTorch 的 `nn.Linear` 把权重存成 `[output, input]`，而不是数学写法里的 `[input, output]`。所以“切输出列”在 PyTorch 张量上表现为**沿 dim 0 切**。这也是为什么代码里叫 `get_weights_col`，但内部实际做的是 `get_multi_weights_col([prefix], 0)`，见 `server/text_generation_server/utils/weights.py:52` 和 `server/text_generation_server/utils/weights.py:57`。

一个普通线性层的加载路径在 `server/text_generation_server/layers/tensor_parallel.py:155`：

```python
weight = weights.get_weights_col(prefix)
if bias:
    bias = weights.get_sharded(f"{prefix}.bias", dim=0)
else:
    bias = None
linear = get_linear(weight, bias)
return cls(linear)
```

三件事：

1. `get_weights_col(prefix)` 让 loader 返回当前 rank 的输出分片。
2. bias 也要沿输出维度切，否则每个 rank 加的是完整 bias，形状对不上。
3. 最后用 `get_linear` 构造一个普通本地线性层，再包进 `TensorParallelColumnLinear`。

所以这一层在 forward 时非常“安静”：没有 `torch.distributed`，没有 `all_reduce`，没有 gather。安静是设计目标，不是遗漏。

## 为什么 QKV 不能直接一刀切

如果只是普通 `q_proj`，沿输出维度切一刀没问题。但很多模型把 Q、K、V 融合成一个 `qkv_proj`，或者把 `gate_proj` 和 `up_proj` 融合成 `gate_up_proj`。这时候权重不是一个均匀矩阵，而是几个块拼在一起的“便当盒”。

假设 `qkv_proj` 的输出维度排列是：

```text
[ Q 区 | K 区 | V 区 ]
```

如果直接对整个张量沿 dim 0 平均切两半，第一张卡可能拿到“Q 的后半段 + K 的前半段”，第二张卡拿到“K 的后半段 + V 的全部”。Attention 的头就被切碎了。

TGI 的处理方式是：**按块切，而不是按整张量切。** 加载 packed QKV 的入口在 `server/text_generation_server/layers/tensor_parallel.py:141`：

```python
weight = weights.get_weights_col_packed_qkv(
    prefix,
    num_heads=num_heads,
    num_key_value_heads=num_key_value_heads,
)
```

`get_weights_col_packed_qkv` 会把 block sizes 传成 `[num_heads, num_key_value_heads, num_key_value_heads]`。底层 `get_packed_sharded` 会先把 Q、K、V 三个区分别切成 `tp` 份，再把当前 rank 的三份拼起来。这样每张卡拿到的是“本地 Q 头 + 本地 K 头 + 本地 V 头”，而不是跨区的碎片。

`load_gate_up` 同理，它在 `server/text_generation_server/layers/tensor_parallel.py:120` 附近，把 gate 和 up 两个块分别切开。可以把它想成切三格便当：不能从中间一刀切，否则一格饭配半格菜；要沿着隔板切，每格都分到均匀的一份。

## `load_multi`：把分开的 Q、K、V 拼成本地 QKV

有些模型没有预融合的 `qkv_proj`，而是分开的 `q_proj`、`k_proj`、`v_proj`。TGI 仍然希望在本地拼成一个 QKV 线性层，减少 kernel 调用。`load_multi` 就是干这个的，位置在 `server/text_generation_server/layers/tensor_parallel.py:173`：

```python
weight = weights.get_multi_weights_col(prefixes, dim=dim)
if bias:
    b = [weights.get_sharded(f"{p}.bias", dim=0) for p in prefixes]
    bias = torch.cat(b, dim=dim)
else:
    bias = None
linear = get_linear(weight, bias)
```

它会分别加载 `q_proj.weight`、`k_proj.weight`、`v_proj.weight` 的本地输出分片，然后沿输出维度拼起来。对 Llama 来说，调用点在 `server/text_generation_server/models/custom_modeling/flash_llama_modeling.py:106`：

```python
base_layer = TensorParallelColumnLinear.load_multi(
    config,
    prefixes=[f"{prefix}.q_proj", f"{prefix}.k_proj", f"{prefix}.v_proj"],
    dim=0,
    weights=weights,
    bias=bias,
)
```

为什么可以拼？因为 Q、K、V 在 attention 里本来就会按头拆分。只要每张卡拿到的是“本地头”的 Q、K、V，拼在一起后做 attention 仍然是正确的。反过来说，如果 `num_heads` 不能被 `tp` 整除，就没法均匀分头；这类检查在 attention 模块里会直接报错，而不是悄悄算错。

## 它在模型里怎么和 RowLinear 配合

单独看 `ColumnLinear` 会觉得它“只算了一半还不合并”，这不会丢结果吗？不会，因为下一层通常是 `TensorParallelRowLinear`。

一个典型的 MLP 是：

```text
hidden -> gate/up 投影 -> 激活与相乘 -> down 投影 -> hidden
```

`gate_proj` 和 `up_proj` 是列并行：每张卡算出本地中间维度的一部分。激活和逐元素相乘也在本地完成。然后 `down_proj` 是行并行：它沿输入维度切权重，每张卡用自己的本地输入算一个部分和，最后 `all_reduce` 把部分和加起来。

对比一下 `RowLinear.forward`，在 `server/text_generation_server/layers/tensor_parallel.py:202` 附近：

```python
out = super().forward(input)
if self.process_group.size() > 1 and reduce:
    torch.distributed.all_reduce(out, group=self.process_group)
return out
```

`RowLinear` 的 forward 里有通信，`ColumnLinear` 没有。这不是谁更高级，而是分工不同：

- `ColumnLinear`：切输出，产出分片，**不需要立刻合并**。
- `RowLinear`：切输入，产出部分和，**必须合并**。

两者交替出现，形成一条“本地计算 → 本地计算 → 一次 all_reduce”的流水线。列并行负责把输出维度摊开，行并行负责把输入维度摊开并在最后收口。Embedding 则按词表切分，LM head 有时需要 gather 才能得到完整 logits。

下面这张图展示一次典型的列并行到行并行过渡：

```mermaid
sequenceDiagram
    participant L as WeightsLoader
    participant C0 as ColumnLinear0
    participant C1 as ColumnLinear1
    participant R0 as RowLinear0
    participant R1 as RowLinear1
    L->>C0: load output slice zero
    L->>C1: load output slice one
    C0->>C0: compute local output
    C1->>C1: compute local output
    C0->>R0: pass local shard zero
    C1->>R1: pass local shard one
    R0->>R1: all reduce after row op
```

注意图中 `ColumnLinear` 没有互相通信。它只是把本地分片交给下一层。真正需要跨卡同步的是后面的 `RowLinear`。

## 一个容易忽略的约束：输出维度必须可切

`TensorParallelColumnLinear` 的简单性来自一个前提：输出维度能被 `tp` 整除。`get_sharded` 在 `server/text_generation_server/utils/weights.py` 里会断言 `size % world_size == 0`。对 QKV 来说，还要求 `num_heads` 和 `num_key_value_heads` 能被 TP 大小整除。

这带来两个工程后果：

1. **TP 大小不是随便设的。** 7B 模型常见 `tp=2`、`tp=4`，但如果某个模型的 head 数很少，或者词表大小不能被整除，就要么换 TP 大小，要么走特殊 fallback。
2. **packed 权重的块大小必须传对。** `load_qkv` 和 `load_gate_up` 看起来只是换了一个 loader 方法，实际上它们把“怎么切”的语义编码进了 block sizes。传错 block sizes，形状可能仍然对，但语义已经错了。

这也是为什么第 7 章的 [WeightsLoader](07_weightsloader.md) 要把 `get_weights_col`、`get_weights_col_packed`、`get_weights_row` 分开：切分不是简单的 `torch.chunk`，它要知道权重的语义结构。

## 设计取舍

`TensorParallelColumnLinear` 的核心取舍是：**把切分逻辑从 layer 的 forward 里挪到权重加载阶段。**

这样做的好处很直接：

- forward 没有通信，延迟低，代码路径短。
- 每个 rank 只保存 `1/tp` 的输出权重，显存按比例下降。
- 本地矩阵乘的 `output` 维度变小，计算量也按比例下降。
- 量化、packed QKV、gate/up 融合都可以在 loader 层统一处理，layer 本身不需要知道量化格式。

代价也很明显：

- **正确性依赖 loader。** 如果 loader 切错块，layer 不会报错，它会安静地算出一个错误结果。QKV 切错头是灾难性的，因为 attention 仍然能跑，只是语义完全错乱。
- **layer 不能单独使用。** 你必须知道下游期望的是“分片输出”还是“完整输出”。如果把 `ColumnLinear` 的输出直接喂给一个期望完整 hidden 的模块，就会 shape 或语义不匹配。
- **TP 度数受结构约束。** head 数、中间维度、词表大小都可能限制 `tp`。这不是实现偷懒，而是 tensor parallelism 本身的边界。
- **收益不是线性的。** 当 `tp` 太大时，每张卡上的矩阵变小，GPU 算力吃不满；同时 `RowLinear` 的 `all_reduce` 次数不变、消息变小，通信开销占比反而上升。列并行省了计算，但省不掉行并行的同步。

替代方案当然有：数据并行让每张卡算不同 batch，流水并行把不同层放到不同卡，专家并行把 MoE 专家分开。TGI 选择列并行 + 行并行的组合，是因为它最适合“单模型、低延迟、在线推理”的场景：同一批 token 需要在层内被切开算，算完立刻继续下一层，不需要跨机器搬运整个 batch。

## 面试视角

**问题 1：`TensorParallelColumnLinear` 为什么 forward 里没有 `all_reduce`？**

答题骨架：列并行切的是输出维度，每张卡只用完整输入算本地输出分片，所以本地结果就是最终输出的一部分，不需要立刻求和。真正需要 `all_reduce` 的是行并行，因为它切的是输入维度，每张卡只算部分和。边界是：列并行的输出必须交给知道“这是分片”的下一层，通常是 `RowLinear`。常见错误是以为“只要并行就必须 all_reduce”，把列并行和行并行的通信模式混为一谈。

**问题 2：packed QKV 为什么不能直接沿 dim 0 平均切？**

答题骨架：packed QKV 的输出维度由 Q、K、V 三个区拼成，直接平均切会把不同区的列混到同一个 rank 上，破坏 attention 头。正确做法是按 block sizes 分别切 Q、K、V，每个区内部再按 TP 分片。代价是 loader 必须知道 `num_heads` 和 `num_key_value_heads`，并且这些数要能被 TP 整除。常见错误是只看形状对不对，不看切出来的列属于哪个语义块。

**问题 3：`ColumnLinear` 和 `RowLinear` 的区别是什么？**

答题骨架：`ColumnLinear` 切输出维度，输入完整，输出分片，forward 不通信；`RowLinear` 切输入维度，输出是部分和，forward 需要 `all_reduce`。两者通常交替使用：先列并行把中间维度摊开，再行并行把结果收口。边界是 bias 的处理不同：列并行 bias 沿输出切，行并行 bias 通常只在 rank 0 加。常见错误是认为两者只是“切的方向不同”，忽略了通信模式和下游布局约束。

**问题 4：如果 `num_heads` 不能被 TP 大小整除会发生什么？**

答题骨架：QKV 无法均匀分头，列并行切出来的本地 Q/K/V 头数不一致，attention 的头映射会错。TGI 在 attention 初始化时会检查并报错，而不是继续算。工程上要么换 TP 大小，要么使用能处理不均匀切分的特殊实现。常见错误是以为“矩阵形状能对上就没事”，但 attention 的正确性依赖头边界，不只是张量维度。

**问题 5：TP 度数越大越好吗？**

答题骨架：TP 越大，单卡权重和计算越小，但每层行并行的 `all_reduce` 次数不变，消息变小后通信开销占比上升；同时本地矩阵变小，GPU 利用率和 kernel 效率可能下降。边界是模型结构：head 数、中间维度、词表大小都限制可用的 TP 大小。常见错误是把“显存能放下”当成唯一指标，忽略吞吐和延迟的折中。

## 收束

`TensorParallelColumnLinear` 是 TGI 张量并行里最“安静”的一块：它不调度请求，不拼流，不做 `all_reduce`。它只负责把已经切好的输出列拿来做本地矩阵乘，然后把分片交给下一层。真正让这套机制成立的是上游 [WeightsLoader](07_weightsloader.md) 对权重语义的理解，以及下游 `RowLinear` 的收口。

八章到这里就收束了：从 Rust 侧的 [TextGenerationService](01_textgenerationservice.md) 菜单，到 [Backend](02_backend.md)、[Infer](03_infer.md)、[Queue](04_queue.md)、[Batch](05_batch.md) 的请求流水线，再到 Python 侧的 [Model](06_model.md)、[WeightsLoader](07_weightsloader.md) 和本章的列并行线性层。如果你继续读源码，下一步可以顺着 `TensorParallelRowLinear` 和 `TensorParallelEmbedding` 把整个 TP 闭环补完——那时你会看到，这张“大桌子”的每一条腿，最终是怎样被多张 GPU 一起搬动的。