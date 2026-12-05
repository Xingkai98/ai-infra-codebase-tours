# Chapter 8: TpModelWorker

## 一个开端问题

假设你要用 8 张 GPU 跑一个 70B 模型。模型太大，单卡装不下；但用户只看到一个 API，它不关心后面有几张卡、怎么切的。你要想办法让 8 个进程看起来像**一台机器**：每个进程只拿到自己那一份权重，跑自己那一份前向，然后把结果凑起来。

可是“凑起来”这件事每个进程都得知道：什么时候 all-reduce？跟谁 all-reduce？tokenizer 放在哪张卡？采样种子要不要统一？LoRA 是新加的还是旧的？权重怎么在不停机的情况下热更新？如果让 8 个进程各自写一遍，不出一个月就会有人漏掉某个同步点，然后生成结果在某个 rank 上悄悄和别的不一样。

`TpModelWorker` 就是解决这件事的。它像流水线上的**车间班组长**：一个班组长只管自己这台机器和它的工位（一张 GPU、一个 `ModelRunner`、一份 KV 池），班组之间的协作靠班长之间的对讲机（NCCL 组）完成。厂长（调度器）只要冲所有班组长喊一声“开始干活”，剩下的班组内部流程不需要厂长操心。

读完本章，你会明白三件事：

1. `TpModelWorker` 到底比 `ModelRunner` 多了哪些“进程级职责”——随机种子、tokenizer、权重 / LoRA 的同步；
2. 为什么“构造顺序”在它身上比在别的类上更敏感（谁先建、谁后建会决定能否启动）；
3. 权重热更新和 LoRA 加载为什么都在它这里收口，而不是在 `ModelRunner` 里。

## 它到底持有什么

先定位这个类。打开 `python/sglang/srt/managers/tp_worker.py:291`，会看到：

```python
class TpModelWorker(BaseTpWorker):
    """A tensor parallel model worker."""
```

注意它在 `managers/` 目录下，不在 `model_executor/` 下。这不是随手一放——`managers` 是“进程级协调层”，`model_executor` 是“单卡执行层”。`TpModelWorker` 是**一张 GPU 的进程入口**，它内部才持有真正的执行者 `ModelRunner`。

它的构造函数形参可以分成三类：

- **全局输入**：`server_args`、`gpu_id`、`nccl_port`；
- **共享资源注入**：`req_to_token_pool` 和 `token_to_kv_pool_allocator`——草稿 worker 会复用目标 worker 的这两样东西，而不是自己再开一份；
- **角色标记**：`is_draft_worker`、`is_multi_layer_eagle`——同一个类承担“目标模型”和“草稿模型”两种角色。

另外，`model_runner_list` 是一个容易忽略但很关键的字段（`python/sglang/srt/managers/tp_worker.py:327`）：

```python
self.model_runner_list: List[ModelRunner] = []
```

它让一个 `TpModelWorker` 可以持有多个 `ModelRunner`，为 MTP（multi-layer Eagle）或 dLLM 这类“同一进程里放主干 + 草稿层”的场景做准备。

## 构造流程：从参数到“第一个可用的前向”

`TpModelWorker.__init__` 的顺序很讲究。它先把参数存下来，然后进入模型配置、`ModelRunner`、MTP、dLLM 这几段初始化：

```python
self.model_runner_list: List[ModelRunner] = []

self._init_model_config()
self._init_model_runner()

if is_multi_layer_eagle:
    self._init_multi_layer_eagle_model_runners()

self._init_dllm_algorithm()
```

为什么拆成 `_init_model_config` 和 `_init_model_runner` 两个门槛？因为模型结构解析（`config`）可以先完成，让 `ModelRunner` 拿去做参数推导；而权重真正加载到 GPU、通信组真正可用，要等 `ModelRunner` 构造完成。如果有 MTP 或 dLLM，还要在这两条基础之后按顺序追加 `ModelRunner`——`model_runner_list` 就是给这种“一条链上有多个 runner”的场景准备的。阅读 `graph_memory_usage` 之类的属性时，会看到 `self.model_runner_list or [self.model_runner]` 这种写法，意思就是“如果有多个 runner，就把它们的统计合起来；没有就用单 runner 的”。

接着是 tokenizer。这里有一个明确分支（`python/sglang/srt/managers/tp_worker.py:337`）：当 `skip_tokenizer_init` 为真，或当前 worker 是草稿 worker 时，tokenizer 和 processor 都置空。草稿 worker 不加载 tokenizer，原因写在旁边（`python/sglang/srt/managers/tp_worker.py:340`）：草稿模型永远看的是目标 worker 已经 tokenize 好的 `input_ids`，再挂一份纯属浪费 CPU 内存。多模态模型则走 `get_processor`，普通模型走 `get_tokenizer`。

然后是设备与通信组：

```python
self.device = self.model_runner.device
self.pp_group = get_parallel().pp_group
self.world_group = get_parallel().world_group
```

`pp_group` 是流水线并行组，`world_group` 是全局组。TP 通信本身在 `ModelRunner` 的线性层里走 `tp_group`，这里是进程级的组，用于构造阶段的对齐。

最后是随机种子同步。正常路径是在 `world_group` 上做一次 broadcast，然后调用 `set_random_seed` 把种子装进当前进程（`python/sglang/srt/managers/tp_worker.py:399`）。但分支里要特别处理两种情况：`ep_joiner` 是弹性扩容进来的进程，没赶上第一次 broadcast；PP+spec 的草稿 worker 只存在于最后一个 PP stage，其它 stage 根本没这个进程，如果进 world broadcast 会死锁，所以退化成“在 stage 内的 TP 组里同步”。这背后的原则很硬：**所有 TP worker 的采样种子必须一致**，否则第 8 张卡和第 3 张卡可能用不同随机数采出不同 token，整条流水线的输出立刻对不上。

## 前向：`forward_batch_generation` 与 `forward_batch_embedding`

`BaseTpWorker` 定义了两个抽象入口：生成前向和 `model_runner` property。为什么 `model_runner` 是 abstract property 而不是具体字段？因为子类可能是 `TpModelWorker`（持有单 `ModelRunner`），也可能是 spec worker（可能持有多个 `ModelRunner`，需要在 `model_runner_list` 上做切换）。把“怎么拿到当前正在跑的那个 runner”塞进 property，抽象层就不需要知道内部结构。

`forward_batch_generation` 的**具体实现**在本章片段中不完整，待核；但它的契约是清晰的：吃一个 `ForwardBatch`，走 `model_runner.forward(forward_batch)`，返回一个 `GenerationBatchResult`。返回结构里既带 token 也带 logprobs。对比 `forward_batch_embedding`（`python/sglang/srt/managers/tp_worker.py:281`）：

```python
forward_batch = ForwardBatch.init_new(
    batch,
    self.model_runner,
    return_hidden_states_before_norm=False,
)
output = self.model_runner.forward(forward_batch)
return output.logits_output, output.can_run_graph
```

这两个方法的差别，恰好划出了“生成”和“嵌入”两条路径在 GPU 层的分叉：生成路径的 `ForwardMode` 会被标成 `EXTEND` / `DECODE`，由 `BaseRunner` 决定走 eager 还是 CUDA graph；嵌入路径只走一次 `EXTEND`，不采样，直接返回 `logits_output`。

注意 `can_run_graph` 的返回。`forward_batch_embedding` 把“这次前向能不能进 CUDA graph”这个判断也一并带回来，是因为上游调度器需要根据这个决定下一次走 graph 还是走 eager。这个信号的存在提醒我们：`TpModelWorker` 并不是一个只负责“跑完就完事”的壳，它需要把执行细节反向汇报给调度层。

## 一张 TP worker 的“一天”

下面这张时序图把本章出现的活动按顺序串起来（`TpModelWorker` 与它的 peer 之间的交互只是一个简化视图，真实通信发生在 `ModelRunner` 的线性层里）：

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant W as TpModelWorker
    participant R as ModelRunner
    participant P as Peer workers
    S->>W: forward batch
    W->>R: hand batch to runner
    R->>R: run local layers on this GPU slice
    R->>P: all reduce hidden states
    P-->>R: reduced hidden states
    R-->>W: logits and token ids
    W-->>S: generation result
```

这张图想强调的是“边界”：`Scheduler` 只看 `TpModelWorker`；`TpModelWorker` 只看 `ModelRunner`；真正的 peer 通信藏在 `ModelRunner` 的 `tp_group` 里。

## 权重热更新：为什么都收口在 `BaseTpWorker`

`BaseTpWorker` 把三条权重相关的链路都平铺到同一个抽象层上。

第一条是**建组**。`init_weights_update_group` 把训练框架传来的地址、端口、rank offset、world size、组名和 backend 交给 `model_runner.weight_updater`（`python/sglang/srt/managers/tp_worker.py:156`）。这是一次性开销，建好之后后续更新可以复用。

第二条是**远端实例建组 + 发权重**。`init_weights_send_group_for_remote_instance` 和 `send_weights_to_remote_instance` 分别对应“建发送组”和“按组名把权重推过去”；其中发送入口在 `python/sglang/srt/managers/tp_worker.py:190`。建组与发送分开后，训练框架可以在训练开始时建一次组，之后每个 step 只发一次权重，省掉反复建组的开销。

第三条是**取回**。`get_weights_by_name` 走 `weight_exporter`，让上层可以按参数名把某一份权重取回来。

为什么这些操作放在 `TpModelWorker` 而不是 `ModelRunner`？因为**建组需要知道“这一组里有谁”**——`master_address`、`world_size`、`rank_offset` 这些元信息不属于模型执行层，属于“进程级拓扑”。如果放到 `ModelRunner` 里，每换一个训练框架就要改一次执行层的代码；放到 `TpModelWorker`，训练框架只需要发几条 `ReqInput` 到调度器，调度器广播给所有 worker，worker 内部再调 `model_runner.weight_updater`。这是一个很典型的“把拓扑元数据留在协调层、把张量操作留给执行层”的切分。

这里还有一个非常容易被忽略的细节：`deserialize_own_rank`（`python/sglang/srt/managers/tp_worker.py:202`）。它只反序列化当前 rank 的那一份 payload：

```python
return MultiprocessingSerializer.deserialize(
    serialized_named_tensors[
        parallel.tp_size * parallel.pp_rank + parallel.tp_rank
    ]
)
```

这个下标不是性能优化，而是**语义必须**：如果某个 rank 反序列化了别人的 payload，producer 端的 CUDA-IPC 引用计数会失衡，后面一旦某个 tensor 被释放，要么早释放要么泄漏。因此每个 rank 只能碰属于自己的那一份。

## LoRA 加载：三段式

LoRA 的加载路径和权重的“发 / 收”是同一套模式，但多了一步校验。普通入口在 `python/sglang/srt/managers/tp_worker.py:220`：

```python
def load_lora_adapter(self, recv_req: LoadLoRAAdapterReqInput):
    result = self.model_runner.load_lora_adapter(recv_req.to_ref())
    return result
```

如果是从张量加载，会先反序列化当前 rank 的 payload，再把“打平的张量桶”还原成字典。`flattened_bucket` 是训练框架侧常用的高效传输格式，能减少 IPC 头的开销。然后是可选的 checksum 校验（`python/sglang/srt/managers/tp_worker.py:242`）：对期望 checksum 里的每个张量计算 sha256，发现值不一致、缺失或多余就抛 `RuntimeError`。这段校验的意义不是“防御性编程”这么简单，而是因为 LoRA 是**后挂载**的，来源通常是训练框架临时塞过来的张量；一旦某个 rank 收到的字节和一个字节不同，后面每一次前向都会 subtly wrong，而且极难复现。权重加载走的是“从 GPU 直接 IPC”，路径短、出错概率低，所以只靠 CUDA-IPC 的引用计数保护就够了。

校验通过后，再把张量和配置交给 `model_runner.load_lora_adapter_from_tensors`，把 TP 切分留给 `ModelRunner`；切片逻辑在 LoRA 层内部完成，本章不展开。

## 设计取舍

**第一，为什么不把 tokenizer 放进 `ModelRunner`？** 因为 `ModelRunner` 是“每 GPU 一份的执行者”，它的生命周期和 GPU 绑定；tokenizer 是 CPU 侧、跨 rank 共享的请求解析工具。如果放在 `ModelRunner`，8 张卡会各自加载一份 tokenizer，浪费几十 MB 不说，还要担心“用户请求到 rank 0 的 tokenizer 里被 tokenize 完后怎么广播给其它 7 张卡”。现在放在 `TpModelWorker`（而且草稿 worker 直接置空，见 `python/sglang/srt/managers/tp_worker.py:337` 和 `python/sglang/srt/managers/tp_worker.py:340`），路径短、责任也清晰。代价是：如果以后想让所有 rank 都能应付“引擎直连”的场景，得再加一条“tokenizer 副本按需懒加载”的分支；当前请求入口的 tokenizer 究竟由哪一层最终负责，本章片段外，待核。

**第二，为什么 `model_runner_list` 而不是单 `model_runner`？** MTP 或 dLLM 在一个 TP worker 里要放多个模型（主干 + 多个草稿层），每个都有独立的 `ModelRunner`。用 list 把“主干 + 草稿”统一成“同一进程里的一组 runner”，好处是“建组”“权重更新”“LoRA 加载”这类操作天然可以 for-each 循环到每个 runner 上，不需要为 spec 场景另写一套。坏处是所有单 runner 的访问都必须经过 `self.model_runner_list or [self.model_runner]` 这种兜底，读代码时容易漏。

**第三，为什么随机种子一定要在构造期同步？** 因为采样在 batch 维度上共享同一份 `sampling_info`。如果 rank A 和 rank B 用不同的 `torch.Generator` 种子，即使输入 logits 完全一样，采出来的 token id 也可能不同；把种子在启动阶段就对齐，是最便宜也最稳的做法，`set_random_seed` 放在构造尾部（`python/sglang/srt/managers/tp_worker.py:399`）正是这个目的。代价是弹性扩容的进程赶不上第一次 broadcast，所以才需要 `ep_joiner` 分支去复用上一轮已经同步好的种子。

**第四，为什么权重热更新要分“建组”和“发送”两次 RPC？** 建组是一次性开销（NCCL group 初始化），发送是每次更新都要做。分开之后，训练框架可以在训练开始时建一次组，之后每个 step 只发一次 `send_weights_to_remote_instance`，省掉了反复建组的几十毫秒。代价是必须显式销毁 group，否则 group 会泄漏；因此 `BaseTpWorker` 还提供了 `destroy_weights_update_group`。

**第五，负载下的行为**：`forward_batch_generation` 是同步阻塞调用，一个 worker 同时只能跑一个 batch。Scheduler 想并发，只能起多个 `TpModelWorker` 副本，每个副本占满一张卡。Ray 侧的注释也说明每个 actor 管理一张 GPU，并运行 Scheduler + TpModelWorker 栈（`python/sglang/srt/ray/scheduler_actor.py:34`）。这意味着 **TP worker 的数量 = 卡数**，不存在“一个 worker 同时跑多个请求”的并行度。所有并发都靠 batch 内部塞更多请求，而不是靠多个 worker。

## 面试视角

**Q1：`TpModelWorker` 和 `ModelRunner` 的区别是什么？**

答题骨架：`TpModelWorker` 是“一张 GPU 的进程级协调者”，持有 tokenizer、NCCL 组、随机种子同步逻辑、权重热更新和 LoRA 加载入口；`ModelRunner` 是“单卡执行者”，持有权重、KV 池、attention backend、runner。前者管生命周期和跨 rank 协同，后者管单次前向怎么算。常见的错误回答是“它们差不多，只是分层”——其实职责完全不同，`TpModelWorker` 不直接持有权重，`ModelRunner` 不关心 group 怎么建。

**Q2：为什么 draft worker 不加载 tokenizer？**

答题骨架：草稿模型永远看的是目标模型已经 tokenize 好的 `input_ids`，不接触原始 prompt。加载 tokenizer 不但浪费 CPU 内存，还会引入“哪个 tokenizer 是权威的”这种歧义——`tokenizer_path` 始终指向目标模型，草稿 worker 再挂一份只会增加不一致风险。边界是：如果以后想让 draft 独立处理请求，或者让 draft 承担新的输入解析职责，就需要重新设计这条路径；但在当前“目标模型 tokenize、草稿模型消费 token id”的分工下，置空 tokenizer 是正确且更省资源的选择。