# Chapter 5: ForwardMode

## 一个开端问题

想象你的推理服务器上同时挂着两个请求。

请求 A 刚发来一段 4000 token 的长 prompt，模型需要一口气读进去，把整段 prompt 的 KV cache 算出来。

请求 B 已经生成到第 200 个 token，接下来每步只需要让模型看一眼上一步的 hidden state，再吐出一个新 token。

两个请求的计算形状天差地别：A 一个 batch 里可能有几千个 token，需要因果 mask；B 每个 seq 只有一个 token，所有 query 都能看到完整 KV。如果服务器用同一套代码路径去跑两者，要么浪费算力，要么直接算错。

那服务器怎么知道自己手上的这个 batch，到底该走哪条车道？

`ForwardMode` 就是贴在 batch 上的**车道标签**。它像高速公路上的可变情报板——信号一亮，模型立刻知道这一趟是「读长提示」还是「逐 token 生成」，还是「两者混在一起」。下游的 runner、attention backend、CUDA graph planner 都靠这个标签决定怎么分配 buffer、怎么规划 mask、该调哪个 kernel。

读完本章，你会明白三件事：

1. 为什么一个枚举值要分成 `EXTEND` / `DECODE` / `MIXED` / `IDLE` 这么多条「车道」；
2. 投机解码、PD 分离、dLLM 这些新玩法是怎么被塞进同一个枚举的；
3. 一堆 `is_xxx()` 辅助方法为什么比直接 `==` 比较更值钱。

## 枚举里到底有什么

`ForwardMode` 定义在 `python/sglang/srt/model_executor/forward_mode.py:20`，是一个 `IntEnum`：

```python
class ForwardMode(IntEnum):
    EXTEND = auto()
    DECODE = auto()
    MIXED = auto()
    IDLE = auto()
    TARGET_VERIFY = auto()
    DRAFT_EXTEND_V2 = auto()
    PREBUILT = auto()
    DLLM_EXTEND = auto()
```

八个值。粗分可以归成四组：

| 组 | 值 | 一句话 |
|---|---|---|
| 基础车道 | `EXTEND` / `DECODE` | 读长提示 / 逐 token 生成 |
| 合流车道 | `MIXED` | 一个 batch 里两种都有 |
| 空载车道 | `IDLE` | 我没活干，但还留在队伍里 |
| 投机车道 | `TARGET_VERIFY` / `DRAFT_EXTEND_V2` | draft 猜、target 验 |
| 专线 | `PREBUILT` / `DLLM_EXTEND` | PD 分离和 dLLM 特供 |

我们一条一条看。

## 基础两条车道：EXTEND 和 DECODE

`EXTEND` 的注释（`forward_mode.py:23`）写得很清楚：

> Extend a sequence. The KV cache of the beginning part of the sequence is already computed (e.g., system prompt). It is also called "prefill" in common terminology.

注意它没直接叫 `PREFILL`，而是叫 `EXTEND`。为什么？因为 prefill 暗示「第一次把 prompt 读进去」，但实际上 SGLang 每次**一次写入多个 token 的 KV**都是 EXTEND——包括 chunked prefill 的中间块、投机验证的 K 个猜测 token、dLLM 的一个 block。语义上它做的是「往序列尾部补 KV」，不是「从头读 prompt」。这个命名比 `PREFILL` 准确得多。

`DECODE` 是另一条基础车道：每个 seq 只往后推一个 token。它的计算形状最简单——所有 query 都能看到完整的 KV，不需要因果 mask，一个 token 对应一次 KV 写入。

两者的差别会一路传导到下游：

- attention backend 要选不同的 wrapper（ragged vs paged）；
- CUDA graph 要捕获不同形状的图；
- KV allocator 一次要的 slot 数量差了几个数量级。

这就是为什么 batch 必须一路带着这个标签。

## MIXED：合流车道

Chunked prefill 之后，同一个 batch 里会同时包含「长 prompt 的剩余块」和「已经生成到一半的 seq 的下一步」。`MIXED` 表示「这一批两条车道都有车」。

但有意思的是：`EagerRunner.execute` 内部会把 `MIXED` 悄悄改成 `EXTEND` 再跑。文件 `python/sglang/srt/model_executor/runner/eager_runner.py` 的 `execute` 方法里有这么一段逻辑：

```python
mixed_as_extend = (
    mode.is_mixed()
    and not is_mlu()
    and not is_npu()
    and get_cp_strategy() is None
)
```

为什么可以这样改？因为 **DECODE 本质上就是一个 1-token 的 EXTEND**。把 decode 那一条塞进 extend 的 causal mask 里，计算是等价的。所以 eager 路径可以统一按 EXTEND 跑，省掉一条分支。

但 `MIXED` 这个枚举值**不能删**：MLU / NPU 有自己的专用路径，context parallel 需要原始 MIXED 来跳过 zigzag split，attention backend 也需要知道「这批里其实混着 decode」才能规划正确的 metadata。**标签不改，只是执行时把它解释成 EXTEND**——本质是「语义一种，实现多种」。

## IDLE：空载车道

数据并行 attention（DP attention）下，某些 rank 可能分不到任何请求。但它不能直接退出——集合通信还要所有 rank 一起参与。`IDLE` 就是为这种场景准备的：

> No sequence to forward. For data parallel attention, some workers will be IDLE if no sequence are allocated. —— `forward_mode.py:29`

注意 IDLE 不是「跳过」的意思，是「我还在队伍里，但手上是空的」。它仍然要跑 forward——CUDA graph 里 `is_cuda_graph()`（见 `forward_mode.py:83` 附近）会把 `IDLE` 也算进去，因为 idle rank 需要 replay 一个空图来对齐集合通信。

## 投机车道：TARGET_VERIFY 和 DRAFT_EXTEND_V2

投机解码里 draft 模型先猜 K 个 token，target 模型一口气验完。这两个值就对应这个过程：

- `TARGET_VERIFY`：target 模型收到「draft 猜的 K 个 token + 前面已经确认的 KV」，要做一次 K-token 的验证 forward。计算形状和 EXTEND 一样（一个 seq 多个 token），所以 `is_extend()` 会把它算进去。
- `DRAFT_EXTEND_V2`：draft 模型自己的 extend 阶段。名字里带 `V2` 表示是给 EAGLE v2 用的 fixed-shape logits 输出路径——draft 模型每步输出固定形状，日志里才好抓。

本章只需要记住它们「长得像 extend」就够了，具体算法会在后续章节展开。

## 两条专线：PREBUILT 和 DLLM_EXTEND

`PREBUILT` 是 PD 分离的产物。decode worker 收到的批次里，KV cache 已经被 prefill worker 算好、搬过来了——它不需要再跑 prefill，直接从 decode 开始。所以它是 DECODE 的「半成品」变种，`is_prebuilt()` 单独给了一个判断方法。

`DLLM_EXTEND` 是 diffusion LLM 的 extend。dLLM 一次前向要处理一整个 block（比如 32 个 token），形状和 EXTEND 一模一样，但语义上它是「扩散去噪」，跟自回归 prefill 不一样。

这两个都属于「少数派专线」，读者先眼熟名字，后面遇到具体场景再回来看。

## 辅助方法：把标签翻译成语义

如果只有枚举值，调用方会写成 `if mode == ForwardMode.EXTEND or mode == ForwardMode.MIXED ...`，到处都是。于是 `ForwardMode` 自己提供了一组 `is_xxx()` 方法。看最关键的 `is_extend()`（`forward_mode.py:46`）：

```python
def is_extend(self, include_draft_extend_v2: bool = False):
    return (
        self == ForwardMode.EXTEND
        or self == ForwardMode.MIXED
        or (include_draft_extend_v2 and self == ForwardMode.DRAFT_EXTEND_V2)
        or self == ForwardMode.TARGET_VERIFY
        or self == ForwardMode.DLLM_EXTEND
    )
```

注意 `TARGET_VERIFY` 和 `DLLM_EXTEND` 都被算成了 extend！因为它们虽然「业务语义」不同，但**计算形状**和 EXTEND 一样：一个 seq 多个 token、要 causal mask。下游只需要知道「该走 extend 形状的 kernel」，不需要知道你在做投机还是扩散。

反观 `is_decode()` 就只认 `DECODE` 一个值——它是真正的「一步一 token」语义。

这就是辅助方法的价值：**枚举值描述业务阶段，辅助方法描述计算形状**。同一个值在不同调用点可能被归入不同组，辅助方法让这种归类显式、可复用、不遗漏。

其余几个辅助方法规律类似：
- `is_cuda_graph()` 包含 `DECODE / TARGET_VERIFY / IDLE / DLLM_EXTEND`——这四种在 CUDA graph 下都能被捕获。
- `is_prefill()` 直接 alias 到 `is_extend()`（见 `forward_mode.py:43`）。
- `is_decode_or_idle()` 在 attention backend 里被大量使用，因为 decode wrapper 和 idle 复用的是同一套 metadata。

## 谁在读这个标签

整个 forward 链路上，`ForwardMode` 会经过三个关键节点：

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant R as Runner
    participant FM as ForwardMode
    participant AB as AttentionBackend
    participant M as Model

    S->>R: hand over a batch tagged with a mode
    R->>FM: ask what kind of batch this is
    FM-->>R: report the lane
    R->>AB: prepare the right metadata
    AB->>M: run the forward pass
    M-->>R: return logits
```

**第一站：Runner。** `EagerRunner.execute`（见 `eager_runner.py` 的 `execute` 方法，约 `:186` 处）会按 mode 分三路派发：

```python
if mode.is_decode():
    return self._execute_decode(...)
if mode.is_idle():
    return self._execute_idle(...)
if mode.is_extend(include_draft_extend_v2=True):
    return self._execute_extend(...)
raise ValueError(...)
```

`_execute_extend` 里还会再判断 `is_target_verify()` 决定用哪个计时器 category——因为验证和 prefill 的耗时差得很远。

**第二站：AttentionBackend。** `python/sglang/srt/layers/attention/base_attn_backend.py` 里每个 backend 都实现 `init_forward_metadata_out_graph`，第一件事就是读 `forward_batch.forward_mode`。以 `flashinfer_mla_backend.py` 为例，它会根据 `is_decode_or_idle()` / `is_target_verify()` / 其他情况，分别规划 decode / verify / prefill 三种 metadata。mask 模式、indptr 形状、wrapper 选型全在这里定型。

**第三站：Runner 内部的 warmup 和 CUDA graph 捕获。** `is_cuda_graph()` 返回哪些 mode，`_alloc_dummy_decode_buffers` 就为哪些 mode 预分配固定形状的 buffer——这是为什么 `IDLE` 也被列为 CUDA graph 模式，因为它要和 decode 共用同一套 buffer。

## 姊妹枚举：CaptureHiddenMode

同一个文件里还有 `CaptureHiddenMode`（`forward_mode.py:56` 附近），值是 `NULL / LAST / FULL`。它回答的是另一个问题：**这一趟 forward 要不要顺手把 hidden state 留下来？**

- `NULL`：不留，普通推理；
- `LAST`：留最后一个 token 的 hidden state（比如投机解码要传给 draft 模型）；
- `FULL`：留所有 token 的 hidden state（比如训练 / RL）。

它们和 `ForwardMode` 放在一起但并不混用——前者描述「做什么计算」，后者描述「抓不抓激活」。放在同一个文件是因为都是 forward 的元信息，放一起方便查阅。

## 设计取舍

**为什么用 `IntEnum` 而不是字符串或普通常量？**

字符串比较慢，且编译器无法帮忙查拼写；`IntEnum` 用整数比较，O(1) 且能被类型检查覆盖。用 `auto()` 而不是手写数字，是为了不让任何调用方依赖「EXTEND 等于 1」这种实现细节——哪天有人在中间插一个新枚举值，接口不会崩。

**为什么把 `is_xxx()` 放在枚举上，而不是散在调用方？**

这是把「哪些 mode 属于哪个语义组」这个知识**集中化**。但代价也很明显：每加一个新 mode，必须把所有 `is_xxx()` 都审计一遍确认要不要把它加进去。`DRAFT_EXTEND_V2` 之所以要一个 `include_draft_extend_v2` 开关，就是因为它在 prefill 和 draft 的语境下归类不同——这是一个「枚举值需要按调用方重分类」的经典信号。设计上目前是加参数兜着，长期看如果再多两种需要重分类的值，可能得拆成两个枚举。

**为什么 `MIXED` 明明会被 runner 改成 `EXTEND` 还要保留？**

因为 attention backend、context parallel 和 MLU/NPU 路径都需要看到原始语义。`MIXED` 是「调度器的语义」，`EXTEND` 是「执行层的语义」。把这两层强行合并会导致要么调度器失忆、要么执行层写死。代价是偶发的转换 bug——`eager_runner.py` 里那段 `mixed_as_extend` 判断就是踩过坑之后加的绕过逻辑。

**高负载下会怎样？**

如果请求全是长 prefill，`EXTEND` 占绝对多数，`is_extend()` 的 or-chain 会快速短路（第一个分支就命中），几乎零成本。真正会暴露问题的是**极端混合负载**：一个 chunked prefill batch 里 decode 占比极高时，`MIXED` 被当 `EXTEND` 跑会浪费一些 shape 优化——这也是为什么 MLU/NPU 保留了 MIXED 专路，代价是多维护一套分支。

## 面试视角

**Q1：EXTEND 和 DECODE 在计算形状上有什么区别？为什么 attention backend 要区分它们？**

EXTEND 一个 seq 要处理多个 token，需要 causal mask（前面的 token 不能看到后面的），通常用 ragged 或 paged wrapper 加 cumsum 的 indptr；DECODE 每个 seq 只有一个 query，所有 query 平等地看到完整 KV，用 paged wrapper 加固定 indptr 就行。mask 模式、indptr 布局、KV 写入次数完全不同，所以 backend 必须分开规划 metadata。

> 常见错误：以为 EXTEND 只是「token 多一点的 DECODE」，忽略了 causal mask 的有无和 layout 的根本差异。

**Q2：`is_extend()` 为什么把 `TARGET_VERIFY` 和 `DLLM_EXTEND` 也算进去？这里有坑吗？**

因为这三个 mode 的计算形状是一样的：一个 seq 多个 token、要 causal mask，attention backend 和 buffer 分配可以复用同一套 extend 路径。坑在于「业务语义」和「计算形状」被混在同一个方法里——如果有人只想问「这是不是真的 prefill」，就得单独用 `is_prefill()` 或加参数排除。目前 `is_prefill()` 直接 alias 到 `is_extend()`，所以这个语义区分其实是丢失的，需要调用方自己心里有数。

> 常见错误：在需要「真 prefill」的地方误用 `is_extend()`，把投机 verify 也算进去了。

**Q3：为什么 `MIXED` 会被 eager runner 改写成 `EXTEND`？那 MIXED 还有什么存在意义？**

因为 DECODE 本质是一个 1-token 的 EXTEND，把 decode 尾巴塞进 extend 的 causal mask 里计算等价。但 MIXED 作为**原始调度语义**仍然需要保留给 attention backend 和 context parallel 分支看——它们需要知道「这批里真的混着 decode」才能选对 mask 和跳过 zigzag。这是「语义一种、实现多种」的典型分层设计。

> 常见错误：以为可以删掉 MIXED 统一成 EXTEND，忽略了 CP 和 MLU/NPU 的专用路径。

**Q4：`IDLE` 为什么不设计成「跳过」？idle rank 直接退出不行吗？**

不行，因为集合通信要求所有 rank 一起参与。IDLE rank 必须仍然跑一遍 forward——只不过输入序列是空的。它甚至被算进 `is_cuda_graph()`，需要 replay 一个空图来对齐集合通信。设计上把它当成「跑，但空跑」，而不是「不跑」。

> 常见错误：以为 IDLE 等于 early-return，结果在 DP attention 下死锁。

**Q5：加一个新的 `ForwardMode` 值时，需要改哪些地方？**

至少四处：`ForwardMode` 本身、每个 `is_xxx()` 辅助方法（确认归不归入 extend / decode / cuda_graph）、runner 的 dispatch 分支（`execute` 方法）、attention backend 的 metadata 规划。如果加的是需要 `include_draft_extend_v2` 那种可开关归类的值，还得给辅助方法加参数。这就是「中心化枚举」的维护成本。

> 常见错误：只加了枚举值但忘了加 dispatch 分支，运行时直接 `Invalid forward mode` 报错。

## 下一章

知道了一个 batch 是哪种 mode 之后，谁负责按这个 mode 真正把模型跑起来？`EagerRunner` 只是其中一条执行路径，还有 CUDA graph、torch compile 等不同 runner 共享同一套接口。下一章 [BaseRunner](06_baserunner.md) 会讲清楚这条抽象层：为什么 runner 要分成 base / eager / cuda graph 三层，以及它们怎么共享 warmup 和 buffer 分配。