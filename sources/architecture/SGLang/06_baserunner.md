# Chapter 6: BaseRunner

## 一个开场问题：为什么每场比赛前都要有人安排热身？

想象你是一个田径队的教练。队里有短跑选手、长跑选手、跨栏选手，每个人的跑法完全不同。但无论谁上场，比赛前总有一些事是共通的：先热身，确认跑道可用，检查装备，把计时器归零，告诉选手今天用哪条赛道。如果让每个选手自己搞一套热身流程，短跑选手可能忘了拉伸，长跑选手可能把计时器调错，跨栏选手可能把栏架摆歪。最后不是成绩差，就是直接受伤。

推理服务器里的“选手”就是不同的 Runner：`EagerRunner` 用普通 eager 模式跑模型，`BaseCudaGraphRunner` 用 CUDA Graph 跑模型，未来还可能有别的执行器。它们跑法不同，但每次前向之前都要做很多相同的事：准备固定形状的缓冲区、初始化 attention metadata、预热 kernel、选择正确的模型上下文、在合适的时机发布“共享数据读完了”的信号。如果每个 Runner 各自复制一份，代码会迅速变成一锅粥，而且只要有一个 Runner 漏掉某个 workspace 初始化，就会在长跑中途突然崩掉。

`BaseRunner` 就是这位教练。它不负责“具体怎么跑”，但它负责把热身、赛道、装备和公共流程安排好。具体跑法交给 `EagerRunner` 等子类。读完本章，你会明白三件事：

1. `BaseRunner` 到底抽取了哪些“每次前向都躲不掉”的公共流程；
2. `EagerRunner` 作为第一个具体跑法，是怎么在骨架里填肉的；
3. 为什么预热、缓冲区、上下文选择这三件事不能随便放到子类里各写各的。

先定位一下它在整个栈里的位置。第 3 章的 [EngineBase](03_enginebase.md) 是面向客户端和引擎的抽象接口，管的是 `generate`、`flush_cache`、`update_weights_from_tensor` 这些“用户能按的按钮”。第 8 章的 [TpModelWorker](08_tpmodelworker.md) 持有 `ModelRunner`，负责张量并行 worker 的生命周期。`BaseRunner` 更靠里：它活在 `ModelRunner` 内部，负责“给我一个 `ForwardBatch`，我把它变成一次模型前向”的执行策略。你可以把它想成发动机和变速箱之间的那根传动轴：用户看不见，但每次加速都要经过它。

## 它到底装了什么：一份执行器的公共行李

打开 `python/sglang/srt/model_executor/runner/base_runner.py:254`，你会看到 `BaseRunner` 的构造函数非常克制：

```python
class BaseRunner(ABC):
    def __init__(self, model_runner: ModelRunner) -> None:
        self.model_runner = model_runner
        self.device = model_runner.device
        self.device_module = torch.get_device_module(self.device)
```

它先抓住三样东西：`model_runner` 本体、设备字符串、设备模块。`device_module` 是 `torch.cuda` 或对应后端的模块，后面做 stream、event、同步时会用到。接着它从 runtime context 里取并行信息：

```python
self.num_dp_ranks = get_parallel().num_dp_ranks
self.pp_size = get_parallel().pp_size
self.return_hidden_states_mode = (
    CaptureHiddenMode.NULL
    if model_runner.is_draft_worker
    else get_server_return_hidden_states_mode()
)
self.attn_tp_size = get_parallel().attn_tp_size
self.tbo_plugin = TboCudaGraphRunnerPlugin()
```

这几行信息量很大。`num_dp_ranks` 的注释说 elastic-EP scale-up 会扩大已发布配置里的 DP rank 数，所以它不能简单从第 1 章的 [ServerArgs](01_serverargs.md) 里抄一个静态值，而要从运行时上下文读。`pp_size` 决定流水线并行时要不要准备 `PPProxyTensors`。`return_hidden_states_mode` 决定这次前向要不要抓 hidden state：draft worker 一律 `NULL`，普通 worker 则看服务端配置。`attn_tp_size` 是 attention 的 TP 宽度，后面做 MLP sync 的 padding 对齐会用到。最后一个 `tbo_plugin` 是双 batch overlap 的 CUDA Graph 插件，说明这个“公共行李”不仅服务 eager，也服务图执行器。

这里有一个容易忽略的设计点：`BaseRunner` 不自己解析 `ServerArgs`，也不自己算并行度。它信任 runtime context 已经把这些值解析好。这和第 1 章 [ServerArgs](01_serverargs.md) 的“一次性封盘”是同一个思路：配置在启动时定好，执行器只读，不在热路径上反复推导。好处是快，坏处是如果上下文发布错了，执行器会安静地用错值。所以第 1 章才要强调 `resolve_once` 的不可重试语义。

## 上下文选择：先确认今天在哪个主场打球

`BaseRunner` 有一个很短但很关键的方法：

```python
def model_context(self):
    """Select the layout owned by this runner's current model."""
    return get_model().override(
        shared_experts=self.model_runner.model.shared_experts_config
    )
```

`get_model()` 返回的是当前运行时上下文里的模型视图。`override(shared_experts=...)` 的意思是：在这个 runner 的作用域里，把 shared experts 的配置替换成当前模型自己的配置。为什么要这么做？因为一个进程里可能同时存在 target model 和 draft model，它们的 shared experts 布局不一定一样。如果不切换上下文，draft model 可能读到 target model 的专家配置，然后算出完全错误的形状。

`warmup()` 和 `EagerRunner.execute()` 都会用 `with self.model_context():` 把实际工作包起来。你可以把它理解成教练在训练前说“今天用 3 号场地，栏架高度按少年组摆”。场地是共用的，但每个队伍有自己的布局。漏掉这个 `with`，就像短跑选手跑到跨栏场地去了：不一定立刻报错，但成绩一定不对。

## 预热：比赛前把该点的火都点一遍

`BaseRunner.warmup()` 本身只有三行：

```python
def warmup(self) -> None:
    with self.model_context():
        self._warmup()
```

真正的清单在 `_warmup()` 里，位于 `python/sglang/srt/model_executor/runner/base_runner.py:281`。第一件事是幂等门：

```python
mr = self.model_runner
if getattr(mr, "_kernel_warmed_up", False):
    return
mr._kernel_warmed_up = True

if mr.device != "cuda":
    return
```

`_kernel_warmed_up` 是挂在 `ModelRunner` 上的进程内标记。一个 `ModelRunner` 可能被多个 runner 共享，比如 target runner 和 draft runner 都指向同一个底层资源；如果没有这个门，每个 runner 构造时都会把昂贵的预热再跑一遍。非 CUDA 设备直接返回，因为下面的 FlashInfer、DeepGEMM、CUDA Graph 相关工作只对 CUDA 有意义。

门一旦置为 `True`，后面即使预热失败，也不会再重试。这是一个“快速失败”的取舍：预热失败通常意味着环境或配置有根本问题，重试只会把半初始化状态搅得更乱。生产上应该让进程直接退出，而不是继续服务。

接下来是一长串“点火”动作，我把它压缩成一张清单：

- 挂载 FlashInfer 的 managed autotune cache，让后面的 autotune 结果写进一个可被读取的 store；
- 预初始化 FlashInfer allreduce workspace；
- 预初始化 FlashInfer MNNVL all-to-all workspace；
- 预初始化 DCP push-combine 的 workspace；
- 预初始化 PCIe IPC workspace；
- 准备 capture state；
- 调用模型自定义的 `prepare_before_cuda_graph_capture`；
- 调用 `prepare_megakernel`；
- finalize symmetric workspaces；
- 如果模型是 hybrid GDN，预热 GDN prefill kernel；
- 如果该跑 FlashInfer autotune，就跑一次 dummy forward 让 autotuner 选 tactic；
- 如果开了 PP parallel DeepGEMM warmup，再跑一次 PP 专用的 DeepGEMM 预热。

这份清单里最值得讲的是“为什么必须在 CUDA Graph capture 之前”。看 `_pre_initialize_flashinfer_allreduce_workspace` 的注释：这些 workspace 分配会做跨 rank 的 broadcast 和 barrier，不能被抓进 CUDA Graph，否则 capture 时就会死锁。`_pre_initialize_fi_a2a_workspace` 也一样，它要同步 stream、跨 rank 做 barrier，属于“不可捕获”的操作。所以顺序必须是：先把这些会同步、会分配、会跨 rank 的动作做完，再让 graph capture 只记录稳定的 kernel。这就像比赛前先把更衣室、检录处、计时器都准备好，等发令枪一响，跑道上只剩纯粹的跑步动作。

`prepare_megakernel` 和模型自定义的 `prepare_before_cuda_graph_capture` 是留给具体模型/后端的钩子。`BaseRunner` 不知道每个模型需要准备什么，但它知道“必须在 capture 前调用”。这就是骨架的价值：把时机固定下来，把内容留给插件。

预热还会跑一次 dummy forward 做 autotune。`_autotune_buffers()` 由子类提供，`EagerRunner` 返回的是 decode 形状的 dummy buffer。为什么必须用 decode 形状？因为 FlashInfer 的 MoE autotuner 会拿你给的 buffer 去计时候选 tactic，如果 buffer 是 prefill 的巨大形状，它选出来的 tactic 在 decode 时可能不是最优的。这里又一次体现了“公共流程”和“具体跑法”的分工：`BaseRunner` 规定“要 autotune”，`EagerRunner` 决定“用什么形状的假数据”。

## 缓冲区准备：把动态形状塞进固定模具

模型前向最怕形状到处乱飞。今天 batch 是 7，明天是 13，后天是 4096 个 token；如果每个 kernel 都临时分配 buffer，分配器会被打爆，CUDA Graph 也没法 capture。所以 SGLang 的做法是：一次性分配一个“最大模具”，每次前向把真实数据拷进去，再切出本次需要的切片。

`BaseRunner` 文件顶部有一个独立的 helper `_allocate_decode_buffers`，位于 `python/sglang/srt/model_executor/runner/base_runner.py:70` 附近。它分配的字段非常长，我挑几个关键的：

- `input_ids`、`input_embeds`：本步 token 的 id 和 embedding；
- `req_pool_indices`、`seq_lens`、`out_cache_loc`、`positions`：请求池索引、序列长度、KV 写入位置、位置编码；
- `mrope_positions`：多模态旋转位置编码用的三维位置；
- `custom_mask`：自定义 attention mask；
- `next_token_logits_buffer`：`(max_num_token, vocab_size)` 的 fp32 logits 缓冲区；
- `pp_proxy_tensors`：流水线并行时在 stage 之间传递的 hidden states；
- `global_num_tokens_gpu`、`global_num_tokens_for_logprob_gpu`：DP attention 下全局 token 数；
- `ngram_embedding_info`、`rids_int`、`bootstrap_room_ids_int`：ngram embedding 和 KV canary 用的辅助张量。

其中 `next_token_logits_buffer` 特别值得注意。注释说 `(max_num_token, vocab)` 的 fp32 缓冲区在 16k token 时可能超过 10GB。所以如果某次 dummy run 根本不碰 logits（比如 `run_lm_head=False` 的 autotune），调用方可以传 `allocate_logits_buffer=False` 把它省掉。这是一个很现实的取舍：固定 buffer 省了分配时间，但会吃显存；于是给不需要 logits 的路径开一个后门。

`EagerRunner` 在构造时也会建自己的固定 buffer registry。它先算 `num_tokens_per_req`：普通 decode 是 1；投机解码要看 draft token 数；dLLM 要看 block size。然后算 `max_bs`，再算 `max_num_token`，最后调用 `build_eager_registry`。这段逻辑在 `python/sglang/srt/model_executor/runner/eager_runner.py:52` 附近。你可以把它想成教练根据今天可能来的最大队伍，提前摆好相应数量的起跑器。队伍少的时候只用前几个，但起跑器本身是按最大规模摆的。

## 不同 Runner 的骨架：EagerRunner 怎么填肉

`EagerRunner` 是 `BaseRunner` 的第一个具体实现。它的类注释很直白：“No-cuda-graph phase runner; the eager dual of BaseCudaGraphRunner.” 也就是说，它和图执行器是同一套骨架下的两种跑法。

构造流程大概是：先 `super().__init__(model_runner)` 拿到公共行李；然后算最大 batch 和最大 token；构建 eager registry；最后如果 `run_warmup=True`，调用 `self.warmup()`。注意，预热是在 `EagerRunner` 构造末尾触发的，但预热逻辑本身在 `BaseRunner` 里。这就是模板方法模式：父类定义“什么时候热身”，子类决定“热身时用什么形状的假数据”。

`EagerRunner` 有一个非常短的方法，表明了它的身份：

```python
def can_run_graph(self, forward_batch: ForwardBatch) -> bool:
    return False
```

它永远不跑 CUDA Graph。调用方看到 `can_run_graph` 返回 `False`，就知道这个 batch 不能走 graph replay 分支。这个返回值不是“暂时不能”，而是“我是 eager runner，我永远不走图”。这种明确的身份声明比到处 `isinstance` 判断更清晰。

真正的分派在 `execute()`，位于 `python/sglang/srt/model_executor/runner/eager_runner.py:182` 附近。它先看 `ForwardMode`，然后做一件很关键的事：

```python
mixed_as_extend = (
    mode.is_mixed()
    and not is_mlu()
    and not is_npu()
    and get_cp_strategy() is None
)
if mixed_as_extend:
    forward_batch.eager_mixed_as_extend = True
    forward_batch.forward_mode = ForwardMode.EXTEND
    mode = ForwardMode.EXTEND
```

为什么要把 `MIXED` 改写成 `EXTEND`？因为 mixed batch 在形状上就是 extend：它包含多个请求的 prefill 段，以及一些 decode 尾巴；而 decode 尾巴在 eager 下可以看成“1 个 token 的 extend”。走 extend kernel 更简单，不需要为 mixed 单独写一套 eager 路径。但 MLU 和 NPU 有它们专门的 mixed 路径，CP（context parallel）也需要保留 `MIXED` 来跳过 zigzag split，所以不能一刀切。这里能看出 `BaseRunner` 并没有把所有平台差异都抽象掉；它只固定了“先判断模式，再分派”的骨架，平台条件仍然留在子类里。

分派本身很朴素：

```python
if mode.is_decode():
    return self._execute_decode(forward_batch, pp_proxy_tensors)
if mode.is_idle():
    return self._execute_idle(forward_batch, pp_proxy_tensors)
if mode.is_extend(include_draft_extend_v2=True):
    return self._execute_extend(...)
```

`ForwardMode` 的语义在第 5 章 [ForwardMode](05_forwardmode.md) 已经讲过，这里不重复。你只需要记住：`EagerRunner` 是“按车道标签选执行函数”的调度员。

`load_batch()` 是另一个公共动作，位于 `eager_runner.py:158` 附近。它的工作是：如果环境变量 `SGLANG_EAGER_INPUT_NO_COPY` 开了，就直接 `replace(forward_batch)` 返回一个浅拷贝；否则把真实 batch 填进固定 registry，再切出本次形状的 buffer。为什么 eager 也要拷贝？因为后面的模型代码默认拿到的是固定形状的静态 buffer，很多 kernel 会原地写这些 buffer。如果直接传动态 batch，形状一变，之前 capture 或预热的 kernel 就可能不匹配。拷贝是拿时间换稳定。环境变量则给高级用户一个“我知道我在干什么”的逃生门。

`_execute_decode()` 和 `_execute_extend()` 是具体跑法。以 decode 为例，流程是：先 `load_batch` 把数据装进固定 buffer；如果 `needs_forward_metadata_init()`，就先让模型自己的 `prepare_forward_batch` 做准备，再调用 `attn_backend.init_forward_metadata(forward_batch)`；然后构造 `model_runner._pp_kwargs(pp_proxy_tensors)`；最后在 `device_timer_ctx` 和 `forward_context` 里调用 `model_runner.model.forward(...)`。这段代码把第 7 章 [AttentionBackend](07_attentionbackend.md) 要讲的 metadata 初始化时机固定了下来：先模型准备，再 attention backend 准备，最后才 forward。

`_execute_extend()` 更复杂，因为要处理 CP、DCP、target verify 的 metadata 重规划，以及 shared read done 的发布。其中有一句注释很值得读：target verify 即使带着上游设置的 `forward_metadata_ready` 进来，也要重新规划，因为上游的 planning 没有初始化最终的 target hybrid backend，而 eager 没有静态 metadata 可以兜底。这说明 `BaseRunner` 的骨架不是简单的“调用模型”，它还要保证 metadata 的生命周期正确。发布 `maybe_publish_prefill_shared_read_done` 则是告诉调度器的 WAR barrier：“这个 prefill batch 对共享 buffer 的读取已经结束了，你可以安全地写下一批了。” 这个信号如果发早了会读到脏数据，发晚了会拖慢调度。第 8 章 [TpModelWorker](08_tpmodelworker.md) 里 `last_shared_read_runner` 会返回负责最后读取阶段的 runner，和这里是同一套协作关系。

## 一次前向的时序

把上面的流程压缩成一张图，大概是这样：

```mermaid
sequenceDiagram
    participant W as Worker
    participant ER as EagerRunner
    participant BR as BaseRunner
    participant MR as ModelRunner
    participant M as Model
    W->>ER: construct runner
    ER->>BR: initialize shared fields
    ER->>ER: build static input buffers
    ER->>BR: call warmup
    BR->>MR: prepare workspaces and autotune
    MR->>M: run dummy forward
    W->>ER: submit forward batch
    ER->>ER: copy batch into buffers
    ER->>M: call model forward
    M->>M: run attention and layers
```

注意图中没有画 `AttentionBackend`，因为五个参与者已经满了。实际执行时，`ER` 在调用 `M` 之前还会调用 `attn_backend.init_forward_metadata`，这部分留给第 7 章 [AttentionBackend](07_attentionbackend.md) 展开。

## 设计取舍

`BaseRunner` 的设计不是“越抽象越好”，而是在几个具体矛盾里做了选择。

第一，**抽象骨架 vs 平台分支**。`BaseRunner` 抽取了预热、上下文、buffer 准备和模式分派的骨架，但没有把 MLU/NPU/CP 的差异全部抽象掉。`EagerRunner.execute()` 里仍然有 `is_mlu()`、`is_npu()`、`get_cp_strategy()` 的条件分支。为什么不统一？因为不同硬件对 `MIXED` 有专属 kernel，强行统一要么损失性能，要么直接算错。代价是子类会变脏，但换来的是正确性和性能。替代方案是给每个平台写一个 `PlatformEagerRunner`，但那样类会爆炸，而且公共流程又要复制。

第二，**集中预热 vs 组件自注册**。`_warmup()` 现在知道 FlashInfer、GDN、DCP、megakernel、DeepGEMM 等一堆组件。这违反了单一职责，但它保证了一件事：所有 runner 共享同一份“必须在 capture 前做完”的清单。替代方案是让每个组件注册一个 warmup hook，但 hook 的顺序很难保证，而这里的顺序恰恰是关键（先 workspace，再 capture）。代价是 `BaseRunner` 会随着后端增多而变长；缓解办法是像 `prepare_before_cuda_graph_capture` 这样留模型钩子。

第三，**固定 buffer vs 动态分配**。`EagerRunner` 即使不跑 CUDA Graph，也要建固定最大 buffer registry。好处是形状稳定、和 graph runner 共享输入池、kernel 不用反复 re-plan；坏处是显存峰值高，而且每次前向要拷贝。`SGLANG_EAGER_INPUT_NO_COPY` 是一个逃生门，但它要求模型不依赖原地写静态 buffer，属于高级用法。这个取舍在负载高时尤其明显：拷贝会吃带宽，但不拷贝可能让 kernel 形状失配。SGLang 选择默认安全。

第四，**幂等门 vs 可重试**。`_kernel_warmed_up` 先置 `True` 再执行，失败不会重试。这是快速失败策略：预热失败通常意味着环境坏了，继续重试只会留下半初始化状态。代价是如果失败是瞬时的（比如临时 OOM），进程也不会自愈。生产上应该让进程退出并由外层重启，而不是在同一进程里重试。

## 面试视角

**问题 1：`BaseRunner` 和 `EngineBase` 有什么区别？**

答案骨架：`EngineBase` 是面向客户端/引擎的抽象接口，管 `generate`、`flush_cache`、`update_weights_from_tensor` 这些用户可调用的动作；`BaseRunner` 是 `ModelRunner` 内部“执行一次前向”的骨架，管 warmup、上下文选择、固定 buffer、按 `ForwardMode` 分派。两者层级不同，`EngineBase` 在更外层，`BaseRunner` 在更内层。常见错误是把两者混为一谈，说“BaseRunner 就是引擎接口”。

**问题 2：为什么预热必须在 CUDA Graph capture 之前？**

答案骨架：因为预热里的 workspace 分配会做跨 rank broadcast、barrier、stream 同步，这些操作不可被 CUDA Graph 捕获，捕获了会死锁。先预热可以把这些同步动作做完，让 capture 只记录稳定的 kernel。常见错误是回答“为了填满 L2 cache”或“为了让 GPU 升温”，这些都不是主要原因。

**问题 3：`EagerRunner` 不跑 CUDA Graph，为什么还要固定 buffer？**

答案骨架：固定 buffer 让形状稳定，避免每次前向动态分配；同时可以和 graph runner 共享输入池，减少两套执行器之间的形状差异。代价是显存峰值和拷贝开销，所以有 `SGLANG_EAGER_INPUT_NO_COPY` 逃生门。常见错误是说“eager 模式不能用动态 shape”，实际上 eager 可以，只是 SGLang 选择固定形状换稳定。

**问题 4：`MIXED` batch 为什么在 `EagerRunner` 里可以被改写成 `EXTEND`？**

答案骨架：mixed batch 在形状上就是 extend，decode 尾巴可以看成 1-token extend；走 extend kernel 更简单。但 MLU/NPU 有专属 mixed 路径，CP 需要保留 `MIXED` 来跳过 zigzag split，所以改写有条件。常见错误是回答“mixed 总是 decode”，这会把 prefill 部分算错。

**问题 5：`_kernel_warmed_up` 先置 `True` 再执行，有什么风险？**

答案骨架：如果预热中途失败，标记已经是 `True`，后续 runner 不会重试，可能留下半初始化状态。这是快速失败取舍，生产上应让进程退出而不是继续服务。常见错误是说这个标记是线程锁；它不是锁，只是进程内幂等门。

## 下一章

现在你已经看到 `BaseRunner` 如何把“一次前向”拆成热身、上下文、缓冲区和模式分派，也看到 `EagerRunner` 如何在这些骨架上填出 eager 跑法。但还有一块拼图没讲：模型在 forward 时，attention 到底怎么知道该读哪些 KV、该用哪种 mask、该在什么时机初始化 metadata？`EagerRunner` 只是调用 `attn_backend.init_forward_metadata(forward_batch)`，真正的魔法在 backend 里。下一章 [AttentionBackend](07_attentionbackend.md) 会打开这个黑盒，看看不同 attention 后端是如何在 prefill、decode、target verify 之间切换的。