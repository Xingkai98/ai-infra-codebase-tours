# Chapter 2: BaseModelLoader

想象你刚租下一间空房子，网上订的家具到了——十几个箱子，一张清单写着“A 箱是客厅沙发，B 箱是卧室床架……”。你不能把整箱东西往门口一倒就完事，得先有房间，再按房间顺序把每件家具搬到位。

vLLM 启动模型时干的事，本质就是这个流程：一边是散落在磁盘或 HuggingFace 仓库里的权重文件，一边是刚被 `create_model` 构造成的一张空骨架。**`BaseModelLoader` 就是这套“按清单搬家”的抽象**。

第1章 [VllmConfig](01_vllmconfig.md) 把开业计划收拢成一张总单；这张单里有一份 `LoadConfig`（记录权重格式、下载目录、是否多线程等），沿着 Executor / Worker 一路传下来，最终在 Worker 初始化时落到一个具体的 `BaseModelLoader` 子类手里。本章就跟着这份 `LoadConfig`，看看权重的搬家过程。

---

## 它到底负责什么

先看 `BaseModelLoader` 的骨架。它继承 `ABC`，把流程切成三层：

```python
class BaseModelLoader(ABC):
    def __init__(self, load_config: LoadConfig):
        self.load_config = load_config

    @abstractmethod
    def download_model(self, model_config: ModelConfig) -> None: ...

    @abstractmethod
    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None: ...
```

（`vllm/model_executor/model_loader/base_loader.py:24`，待核行号）

三个关键点：

1. **只依赖 `LoadConfig` 构造**，所以同一份配置可以在多处一致地创建 loader。
2. **`download_model` 和 `load_weights` 都是 abstract**：不同权重格式对“下载什么”和“怎么读”有完全不同的答案，交给子类决定。
3. **不负责“构建模型骨架”本身**——这是父类 `load_model` 统一处理的事。

这个分工很重要：**骨架的构建对所有格式都一样，只有“权重从哪来、怎么读”不一样**。

基类还提供了两个生命周期钩子 `on_sleep` / `on_wake_up`（`base_loader.py`，待核行号）：前者在 `Worker.sleep` 释放显存前调用，后者在 `Worker.wake_up` 后调用。默认是 no-op，由需要持有外部状态的 loader 覆写。以及 `get_external_weight_memory`，用于外部进程托管权重（比如外部权重服务）时报告显存占用。这两组接口和搬家主流程关系不大，先记住存在即可。

---

## 模板方法：`load_model` 的五个阶段

`load_model` 是所有 loader 共享的主流程，代码在 `vllm/model_executor/model_loader/base_loader.py:120` 附近（待核），拆开看是 5 步。

**阶段 1：挑一个落地的设备**

```python
load_device = (
    device_config.device if load_config.device is None else load_config.device
)
target_device = torch.device(load_device)
```

默认用 `DeviceConfig.device`（比如 `cuda:0`），但 `LoadConfig.device` 可以覆盖。这个开关给了一个实用能力：**在 GPU 上跑，但从 CPU 加载**——模型骨架先建在 CPU，再由 `load_weights` 决定何时搬到目标设备。

**阶段 2：构建空壳**

```python
with set_default_torch_dtype(model_config.dtype):
    with target_device:
        model = self.create_model(vllm_config, model_config, prefix)
```

`set_default_torch_dtype` 把整个 `create_model` 周期里的默认 dtype 锁在 `ModelConfig.dtype` 上，避免每个子层各自猜。`with target_device:` 告诉 PyTorch “接下来 new 出来的参数默认放这”。

此时权重还没有值，只有一层层的 `nn.Module` 空壳，参数形状对、名字对、设备对。

**阶段 3：把权重灌进去**

```python
self.load_weights(model, model_config)
```

一个虚方法，子类实现。`DefaultModelLoader` 从 safetensors / pt 里逐 shard 读、按参数名落位；其他 loader 可能从共享内存（`ShardedStateLoader`）、从 GGUF、从 bitsandbytes 格式读。这是整章最值得展开的部分，下一节细看。

**阶段 4：后处理**

```python
process_weights_after_loading(model, model_config, target_device)
```

很多 kernel 要求的“权重最终格式”不是文件里存的，而是加载完现场算的（反量化、权重重排、量化 scale 拼接等）。这一步把 raw 权重变成 kernel 能直接吃的形状。

在它之前会先 `gc.collect()` + `torch.accelerator.empty_cache()`，把缓存分配器里的碎片退回驱动，避免后处理时的临时分配把显存撑到两倍。

**阶段 5：绑定 loader，返回**

```python
model = model.eval()
bind_model_loader(model, self)
return model
```

`bind_model_loader` 在 `base_loader.py` 底部用 `WeakKeyDictionary`（弱引用字典）记录“这个 model 是哪个 loader 加载的”。为什么用弱引用？因为 model 可能很大，如果 loader 反过来强引用 model 会让它不能及时释放——`_MODEL_LOADERS` 是全局表，`WeakKeyDictionary` 让 model 被回收时条目自动消失。

之后 `get_bound_model_loader(model)` 就能找到对应 loader，用于后续 `reload_model`、`on_sleep` / `on_wake_up`。

---

## 逐格式：DefaultModelLoader 怎么选 iterator

`BaseModelLoader` 只说“我要读权重”，`DefaultModelLoader` 负责在具体格式里挑真正干活的 iterator。

第一步是 `_prepare_weights`（`vllm/model_executor/model_loader/default_loader.py:105` 附近，待核），由 `LoadConfig.load_format` 决定“允许下载哪些文件、用什么解释器读”：

```python
if load_format == "hf":
    allow_patterns = ["*.safetensors", "*.bin"]
elif load_format in ("safetensors", "fastsafetensors", "instanttensor"):
    use_safetensors = True
    allow_patterns = ["*.safetensors"]
elif load_format == "mistral":
    use_safetensors = True
    allow_patterns = ["consolidated*.safetensors"]
```

这段代码的意思是：**先由 `load_format` 推断出“按什么文件名去仓库里捞”**，再把 `allow_patterns` 交给 `download_weights_from_hf`。如果本地已有（`is_local` 为真），就跳过下载直接扫本地目录。

几个容易踩的坑也在这里处理：

- **Mistral 格式和普通 HF 冲突**：`load_format="auto"` 会先探测有没有 `consolidated*.safetensors`，有就按 `mistral` 处理，避免同时拿走两套分片。
- **重复分片**：`filter_duplicate_safetensors_files` 按 `model.safetensors.index.json` 过滤，防止一个模型同时有 `model-00001-of-00002.safetensors` 和 `consolidated.safetensors` 时被念两遍。

第二步是 `_get_weights_iterator`（同文件稍后，待核），根据 `use_safetensors` 再挑真正的 iterator。看 safetensors 这一支：

```python
elif use_safetensors:
    if self.load_config.load_format == "fastsafetensors":
        weights_iterator = fastsafetensors_weights_iterator(...)
    else:
        weights_iterator = safetensors_weights_iterator(...)
```

`np_cache_weights_iterator`（针对 `.bin`）和 `pt_weights_iterator`（针对 `.pt`）在相邻分支里，逻辑结构一样。

`safetensors_weights_iterator` 默认用 mmap 映射文件，一次只把当前 shard 需要的页拉到内存里。所以即使模型有 200GB，进程的 RSS 也只需要一个 shard 的活跃页 + PyTorch 分配器高水位。这就是为什么默认格式推荐 safetensors：**懒加载页换取显存和主机内存峰值可控**。

`fastsafetensors` 是另一个库提供的迭代器，走的是批量 GPU 直接接收路径，牺牲一点通用性换加载吞吐；`multi_thread_safetensors_weights_iterator` 则开 8 个线程并发读不同 shard——本地 NVMe 上有效，远端 NFS 上可能反而相互踩 I/O。

**`load_weights` 最终长什么样？** 大致是：

```python
def load_weights(self, model, model_config):
    weights_to_load = {name for name, _ in model.named_parameters()}
    loaded = model.load_weights(self._get_all_weights(model_config, model))
```

模型侧的 `load_weights` 是每个 model 类自己实现的（比如 `LlamaModel` 里通过 `WeightsMapper` 把 HF 的 `.q_proj/.k_proj/.v_proj` 映射到 vLLM 的 `.qkv_proj`）。这一步才是“摆到正确位置”的核心——**loader 只负责按名字吐 tensor，模型只负责按名字接收**。

---

## 一张图看清整个搬家过程

```mermaid
sequenceDiagram
    participant W as Worker
    participant L as Loader
    participant H as HFRepo
    participant M as Model

    W->>L: 传入 LoadConfig 构造 loader
    W->>L: 调用 load_model
    L->>M: create_model 构建空骨架
    L->>H: 准备文件清单并下载
    H-->>L: 分片文件路径
    L->>M: load_weights 逐个参数落位
    L->>M: 后处理并绑定 loader
    L-->>W: 返回就绪模型
```

参与者全程不超过 5 个，箭头标签是自然语言描述。

---

## 为什么要把 download 和 load 拆开

一个很自然的疑问：既然下载完就马上加载，为什么不合成一步？因为这两件事**生命周期不同**：

1. **下载可以提前**。`vllm download` 子命令走的就是 `download_model`，把模型所有分片先拉到本地缓存。之后启动服务时就无须联网（`HF_HUB_OFFLINE=1` 也不影响）。
2. **加载可以重复**。`sleep(level=2)` 之后显存中的权重被释放，`wake_up` 后需要 `reload_model` 重新灌一遍。这时 `download_model` 不需要再跑，只要 `load_weights` 一遍即可。
3. **下载失败和加载失败的错误信息完全不同**：401 是 token 问题，shape mismatch 是权重和结构对不上，分开能让日志更清楚。

代价是：如果用户既没提前下载、又不想用 HF cache，第一次启动会同时走下载和加载——时间上是两个动作串行。这是可以接受的，因为下载被 `huggingface_hub` 的 cache 层优化过，重复启动不会真的重复下载。

---

## 其他 loader 的家族图谱

只看 `DefaultModelLoader` 会以为“加载就是从 safetensors 读”——其实不是。`LoadConfig.load_format` 有好几种值，分别对应不同 loader：

- `ShardedStateLoader`：读 vLLM 自己的分片格式，用共享内存或零拷贝，适合从另一个 vLLM 进程热迁移权重。
- `BitsAndBytesModelLoader`：直接在 4-bit 量化格式上建模型，加载时反量化。
- `GGUFModelLoader`：GGUF 格式（llama.cpp 生态）。
- `TensorizerLoader`：Tensorizer 流式格式，适合超大模型。
- `RunAIStreamerLoader`：Run:ai Model Streamer，流式读，适合权重放在高延迟存储上。

它们都继承 `BaseModelLoader`，所以共享 `load_model` 的主流程，各自只实现 `download_model` 和 `load_weights`。这就是抽象基类的价值：**新的权重格式只要实现两个方法就能接入整个 vLLM 的启动链**，不用改 Executor / Worker / Engine。

---

## 设计取舍

**为什么用模板方法而不是把 flow 交给每个 loader？**  
如果每个 loader 自己写“先建骨架、再读权重、再后处理”，后处理（`process_weights_after_loading`）和 gc 的时机就对不齐——有些格式加载完要立刻释放中间 tensor，有些不需要。统一在 `load_model` 里做，能保证显存峰值和回收时机一致，对不同格式是可比的。

代价是：**框架强行规定了顺序**，想加一步（比如加载完立刻做一次 CUDA graph warmup）就必须改基类，不能只改某一个 loader。

**为什么用 `WeakKeyDictionary` 记录 loader？**  
因为 loader 和 model 是互相引用的：loader 状态被 sleep/wake_up 需要，model 也需要知道自己的 loader 才能 reload。强引用会让任何一边单独删除时另一边都释放不掉。`WeakKeyDictionary` 让 model 是弱引用键，model 一旦被回收，条目自动消失。

代价是：如果某个 debug 变量长时间持有 model，`weakref.finalize` 只有等所有强引用都消失才触发；这在 debug 场景下会让显存看起来“泄漏”了很久。

**为什么 `download_model` 和 `load_weights` 拆成两个 abstract 方法？**  
见上一节。好处是预下载、可重入加载；坏处是单个 loader 要正确实现两个生命周期，测试成本比合成一个方法略高。

**什么情况会撑爆？**  
`DefaultModelLoader._prepare_weights` 在 `is_local=False` 且没有 index 文件时，会去扫 `**/*.safetensors`（递归 glob）。**对于把 checkpoint 放在网络文件系统上的用户，这一步可能很慢**；更糟的情况是同时匹配到备份文件或无关文件，直接把文件数炸到几万个。正确的做法是用 `model.safetensors.index.json`，或者显式指定 `load_format="safetensors"` 配合 `allow_patterns_overrides`。

---

## 面试视角

**Q1：`BaseModelLoader` 为什么把加载拆成 `create_model` 和 `load_weights` 两步？**

骨架 → 填肉的顺序有两个好处：(a) 结构一旦确定，同一份结构可以对接任意格式的权重，这是支持多种格式的基础；(b) online quantization 可以在这两步之间插入——骨架还是 FP16，加载时逐层量化，量化配置在 `load_weights` 里就能生效，而不是等全部加载完再重建。代价是 create_model 时必须知道模型参数的所有名字和形状（否则 load 时无法核对），有些来自自定义代码的模型需要额外实现 `WeightsMapper` 才能对齐 HF 名字。

常见错误回答：“因为两个函数名不一样”——这只描述现象，没解释为什么是这两层。

**Q2：为什么默认用 safetensors，不用 `.bin`？**

safetensors 有两个结构性优势：(1) header 里带 offset，支持 mmap 懒加载，RSS 只需单个 shard 的活跃页；(2) 不跑 pickle，从不受信任的仓库下载时没有任意代码执行风险。`.bin` 走 `torch.load`，需要 pickle unpickle 整个 shard，显存和主机内存峰值明显更高。

常见错误回答：“safetensors 更快”——快不是根本，根本是 mmap 和免 pickle 带来的两个不同维度的好处。

**Q3：`_prepare_weights` 里的 `load_format="auto"` 是怎么选的？**

先探测模型仓库里有没有 `consolidated*.safetensors`——有就走 `mistral`，否则走 `hf`（先 safetensors 再 bin）。之所以先 mistral，是因为 Mistral 官方发布的 `consolidated` 文件和传统 HF `model-*.safetensors` 是互斥的两套分片，同时选会被读到重复权重。`filter_duplicate_safetensors_files` 就是这里的兜底。

常见错误回答：“auto 就是默认用 safetensors”——不完全对，`auto` 会被 mistral 格式劫持。

**Q4：`bind_model_loader` 为什么用弱引用？**

因为 loader 和 model 互相引用；如果用强引用，任何一方单独失效时另一方都不会被回收。`WeakKeyDictionary` 让 model 作为弱键，一旦模型不再被使用，条目自动消失，loader 也随之可被回收。这保证 reload/sleep/wake_up 等生命周期操作在显存紧张时不会被 loader 拖住。

常见错误回答：“防止内存泄漏”——太笼统，说出来是“防止 loader 和 model 互相引用导致谁也释放不掉”才有分数。

**Q5：如果模型权重被 `sleep(level=2)` 释放，再 `wake_up` 时会重新走 `download_model` 吗？**

不会。`download_model` 是“文件在不在本地”的检查，`sleep` 释放的是 GPU 显存里的权重 tensor，磁盘上的 shard 还在。`wake_up` 调的是 `reload_model`（`base_loader.py`，待核行号），从磁盘重新 `load_weights`。这也解释了为什么 `sleep` 之后立刻 `wake_up` 不需要联网。

常见错误回答：“wake_up 会重新下载”——`sleep` 不会删缓存，只有 `download_model` 对应的下载目录会被反复使用。

---

## 小结与下一章

你现在应该能自己说出这条链：`LoadConfig` 决定格式 → `BaseModelLoader.load_model` 固定五步 → `create_model` 构建骨架 → 子类 `load_weights` 按格式读权重并落位 → `process_weights_after_loading` 把 raw 权重变成 kernel 能吃的形状 → `bind_model_loader` 记下“这个模型是谁加载的”。

但模型结构里最吃性能的部分其实是注意力，它决定了 KV cache 的布局、FlashAttention / varlen 等 kernel 的选择。loader 把权重搬到位之后，`AttentionBackend` 必须回答“在当前硬件上这次推理能用哪种 attention 实现”。这就是下一章 [AttentionBackend](03_attentionbackend.md) 要展开的内容。