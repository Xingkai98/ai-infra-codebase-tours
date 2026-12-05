# 后端 — DeepInfer

_核心端点：`POST /v1/completions`_

DeepInfer 是一个补全后端，其核心端点是 `POST /v1/completions`。代码库快照严重失衡：路由、中间件、处理器、服务和响应各包含 0 个文件，而数据库层包含 34 个文件，因此可见的实现以持久化为中心，而不是传统的六层请求路径。这使得 DeepInfer 看起来像一个由数据库支持的补全服务，其 HTTP 和编排层要么在此快照中缺失，要么被合并到了数据库模块中。
## 流水线

```mermaid
flowchart LR
    Route[Route<br/>0 files<br/>none found] --> Middleware[Middleware<br/>0 files<br/>none found]
    Middleware --> Handler[Handler<br/>0 files<br/>none found]
    Handler --> Service[Service<br/>0 files<br/>none found]
    Service --> Database[Database<br/>34 files<br/>ModelRegistry load_model_cls]
    Database --> Response[Response<br/>0 files<br/>none found]
    Response -.->|on_commit| AsyncWork[No async work found<br/>0 post response jobs]
    classDef empty fill:#f5f5f5,stroke:#bbb,color:#666;
    classDef present fill:#e8f4ff,stroke:#1f6feb,color:#111;
    classDef async fill:#fff4e5,stroke:#d97706,color:#111;
    class Route,Middleware,Handler,Service,Response empty;
    class Database present;
    class AsyncWork async;
```

### 第 1 层 — Route：0 个文件，未找到路由辅助函数
抓取未选中任何路由文件，因此没有可检查的 URL 匹配器或端点注册器。三个最主要的 Route 候选均不存在：URL 匹配、端点注册和方法分发。因此，此快照在这一层看起来不像 Web 请求后端。Shell 技巧：`grep -rn "router\.\(get\|post\)" . 2>/dev/null | wc -l`。

### 第 2 层 — Middleware：0 个文件，未找到共享检查点
接下来是 Middleware，即 Handler 运行前的共享检查点。抓取未选中任何 Middleware 文件，因此这里未体现共享检查。三个最主要的 Middleware 候选均不存在：auth、速率限制和共享请求日志记录。Shell 技巧：`grep -rniE "middleware|auth|rate.?limit" . 2>/dev/null | wc -l`。

### 第 3 层 — Handler：0 个文件，未找到单请求校验器
Handler 会在 Middleware 清除共享检查后添加单请求校验。抓取未选中任何 Handler 文件，因此看不到单请求函数。三个最主要的 Handler 候选均不存在：请求体校验、路径参数检查和单请求编排。Shell 技巧：`grep -rn "def .*handler\|@.*route\|request\.body" . 2>/dev/null | wc -l`。

### 第 4 层 — Service：0 个文件，未找到业务规则
Service 会在 Handler 校验单个请求后添加业务规则。抓取未选中任何 Service 文件，因此看不到结账式规则。三个最主要的 Service 候选均不存在：结账规则、库存检查和定价。Shell 技巧：`grep -rn "class .*Service\|def .*checkout\|def .*business" . 2>/dev/null | wc -l`。

### 第 5 层 — Database：34 个文件，deepseek.py 是突出的模型编排器
抓取将 34 个文件标记为 Database，但它们是模型执行器文件，而不是 SQL 或 ORM 代码。团队选择的是模型运行时，而不是请求数据存储，其中 deepseek.py、attn.py 和 decoder_layer.py 是三个突出项。`ModelRegistry.load_model_cls` 是将架构名称映射到模型类的小型辅助函数。Shell 技巧：`find . -path '*model_executor/models*' -name '*.py' | wc -l`。

### 第 6 层 — Response：0 个文件，未找到响应打包器
接下来是 Response 层，它会在 Database 工作完成后打包结果。抓取未选中任何 Response 文件，因此三个最主要的候选均不存在：序列化、状态包装和负载整形。也没有看到任何异步工作或 `on_commit` 钩子，因此图中虚线箭头指向一个占位符。Shell 技巧：`grep -rn "Response\|JSONResponse\|serialize" . 2>/dev/null | wc -l`。
## 代码

### 第 1 层 — 路由：标准

本次抓取未发现路由文件——该仓库是推理引擎，不是 HTTP 服务，因此没有可读取的 URL 到处理程序的映射表。

### 第 2 层 — 中间件：标准

同样情况——零个中间件文件，因此这里没有需要追踪的请求流水线。

### 第 3 层 — 处理程序：标准

也没有内容可看；进入模型的入口点位于这组文件之外，因此本次抓取中处理程序层为空。

### 第 4 层 — 服务：标准

同样为空——服务层通常承载的“业务逻辑”反而被折叠到第 5 层下的模型运行时中。

### 第 5 层 — 数据库：新颖

在教科书式的 PyTorch 模型文件中，`__init__` 分配真实张量，`forward` 在其上计算——一个类、一个文件，完成。这里，团队将其拆成两遍：一个 **容器** 模块在 `meta` 设备上声明 HF 形状的参数，完全没有 forward；一个独立的 **运行时适配器** 负责 forward，并将权重重新打包成融合布局；随后加载器遍历树并调用 `materialize_hf_parameter`，将每个 meta 占位符替换为真实存储，*同时将加载器元数据保留在张量上*（`.sf`、`.n_experts`、`row_start`）。这些规则明确写在 `v4_modules/__init__.py` 中（四种文件角色：容器、运行时适配器、张量操作、由配置派生的拓扑），因此新文件有唯一明显的归属位置——这个约定是你无法从框架中猜到的东西。

```python
def materialize_hf_parameter(param: nn.Parameter, *, device: str, packed_fp4: bool = False) -> nn.Parameter:
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())

    if packed_fp4:
        assert param.ndim == 2 and param.dtype == torch.float8_e4m3fn
        n_experts = getattr(param, "n_experts", None)
        k, remainder = divmod(param.shape[0], n_experts)
        n = param.shape[1]
        result = nn.Parameter(torch.empty((n_experts, n, k // 2), dtype=torch.int8, device=target), requires_grad=False)
        sf = torch.empty((n_experts, k // sf_pack_granularity, n), dtype=sf_dtype, device=target).mT
    else:
        if not param.is_meta and param.device == target:
            result = param.requires_grad_(False)
        else:
            result = nn.Parameter(torch.empty(param.shape, dtype=param.dtype, device=target), requires_grad=False)
        sf = None
        if hasattr(param, "sf"):
            sf = torch.empty(param.sf.shape, dtype=param.sf.dtype, device="cuda") if getattr(param, "is_engram", False) else ...

    for name, value in param.__dict__.items():
        if name != "sf":
            setattr(result, name, value)  # keep row_start / n_experts / is_engram
    if sf is not None:
        result.sf = sf
    if packed_fp4:
        result.mxfp4 = True
    return result
```

同样的容器与运行时拆分（在 `meta` 上声明 HF 形状，在消费方进行运行时重打包）在 `v4_modules/linear.py`、`v4_modules/mlp.py`、`v4_modules/engram_parameters.py`、`v4_modules/hc_blocks.py` 和 `v4_modules/builder.py` 中反复出现。

### 第 6 层 — 响应：标准

本次抓取没有发现响应序列化文件，因此这一层只需一句话：没什么需要细读的。
## 跟踪

**端点：** `POST /v1/completions`
**操作：** 用户提交一个提示词；引擎对其执行一次 prefill 前向，并采样返回第一个 token。

### 跟踪

开始之前先诚实说明一点：本仓库的抓取结果中，route、middleware、handler、service 和 response 文件为**零**——它只有模型执行器层。因此，前三个层描述的是发生在我们实际拥有的代码*上游*的事情，我会明确说明抓取从何处开始。

```mermaid
flowchart LR
  Route --> Middleware --> Handler --> Service --> Database --> Response
  Response -.-> BalanceUpdate
```

- **第 1 层 — 路由** *解析 `POST /v1/completions`，并将 JSON 转换为调度器请求——不在被抓取的切片中*（服务前端位于 `deepinfer/model_executor/` 之外；当这段代码运行时，你的提示词已经是一个填好 `input_ids` 和 `positions` 的 `InputMetadata` 对象）。

- **第 2 层 — 中间件** *对提示词进行分词，并且对于图像请求运行多模态预处理器，将像素和裁剪元数据打包成张量*（`deepinfer/model_executor/models/deepseek_vl.py:DeepseekVLForCausalLM.multi_modal_mapper`）。这里不扣费，也不持久化任何内容——它纯粹是校验和张量塑形，就像结账控制器在触碰支付 API 之前检查购物车一样。

- **第 3 层 — 处理器** *从现成实现中取出 DFlash 投机解码模块，并把请求交给真正的模型*（`deepinfer/model_executor/models/deepseek.py:DeepseekForCausalLM.forward`）。这是每个请求都会触及的唯一函数，无论它是一个 token 的聊天回复，还是 200k token 的文档——记住这个名字。

- **第 4 层 — 服务** *运行 transformer：嵌入提示词，然后循环全部 61 个解码器层，每一层先做 attention 再做 MoE*（`deepinfer/model_executor/models/deepseek.py:DeepseekModel.forward`，它每层调用 `deepinfer/model_executor/models/decoder_layer.py:DeepseekDecoderLayer.forward`）。每层的工作是 `attn_norm_forward` → `V4Attention` → `ffn_norm_forward` → `DeepseekMoE`。注意，层循环通过引用向前携带一个 `CrossLayerRuntime` 对象——这就是一层如何在不通过返回值的情况下，将共享隐藏状态交给后面的层。

- **第 5 层 — 数据库** *写入 KV 缓存——整个前向过程第一个也是唯一一个持久化副作用*（`deepinfer/model_executor/models/v4_modules/compress.py:Compressor.forward_store_kv_cache` → `fused_norm_rope_hadamard_cast_store_kvcache`，最终落入 `kv_cache.ca_cache`）。SWA 窗口通过 `deepinfer/model_executor/models/v4_modules/attn.py:V4Attention.forward` 中的 `store_kv_cache` 获得自己的写入，而投机解码层在 `deepinfer/model_executor/models/mtp/dflash.py:DFlash.update_main_cache` 中写入自己的缓存。这一层还隐藏着另外两个外部边界：上下文并行的 `userbuffer.cp.all_gather`（一次跨 GPU 网络跳转）和 `EngramRuntime.fetch`（`deepinfer/model_executor/models/v4_modules/engram.py`），后者从其他 rank 收集按哈希分桶的嵌入行。

- **第 6 层 — 响应** *将多路径主干混合回一个隐藏状态，对其进行归一化，并采样 token*（`deepinfer/model_executor/models/v4_modules/attn.py:V4AttentionBase._wv_and_o_proj` 用于最后的 attention 输出；`DeepseekModel.forward` 的尾部应用 `hc_post`/`mhc_pre_apply_mix`，然后应用 `self.output_norm`；接着 `deepinfer/model_executor/models/deepseek.py:DeepseekForCausalLM.sample` 运行 `Sampler` 并返回 `SamplerOutput`）。采样得到的 token ID 就是客户端看到的 200 响应内容。MoE 负载均衡比例作为 `post_func` 附加，并在响应已经在途*之后*才求值——这就是图中的虚线边，而且它故意是尽力而为的。

### 此跟踪揭示了什么

这里没有 HTTP 意义上的提交边界——前向过程持久改变的唯一东西是 KV 缓存，而它在层循环*内部*、逐层地改变它，这一切发生在采样器知道答案是什么之前。200 承诺一个采样得到的 token，但它也意味着“这些 KV 条目现在存在，下一步解码可以依赖它们”，这就是为什么 prefill 中途崩溃会让你留下写了一半的缓存，而不是干净回滚。`SamplerOutput` 之后的一切——负载均衡比例、completion worker 上的 DFlash 草稿——都是尽力而为的，并且可能失败而用户不会察觉。

### 变体 — 图像提示词（视觉模型）
第 2 层代替分词器承担所有繁重工作：`multi_modal_mapper` 打包原始 RGB 字节以及每张图像的裁剪元数据，然后 `DeepseekVLForCausalLM.get_input_embeddings` 在 LLM 层甚至还没开始前运行 ViT。第 3–6 层不变，但第 5 层还会贯穿传递 `images_seq_mask`，以便 MoE gate 和 Engram 跳过图像位置——纯文本请求永远不会触及那条代码路径。

### 变体 — 解码步骤，而非 prefill
这里第 4 层重放捕获的 CUDA 图，而不是逐层执行，因此它是一次单一启动，而不是 61 次宿主侧循环。第 5 层向缓存中每个序列只写入恰好一个 token，而不是整个提示词，并且第 6 层还会在单独的 completion worker 上触发 `DFlash.run_drafts`，这些 worker 将自己的候选提议写入 `MTPInfoPool`——这是 prefill 路径永远不会跨越的跨进程边界。拒绝处理逻辑也在这里：`DFlash.update_main_cache` 故意写入*所有*草稿位置，因为被拒绝的位置会在任何东西读取它们之前被覆盖。

### 变体 — 带有完全缓存前缀的提示词
第 2 层的 `_split_cached_prefix` 将已缓存的图像片段替换为等长占位文本，因此对于服务器已经见过的图像，ViT 永远不会被调用。第 3 层和第 4 层仍然只在新 token 上运行，而第 5 层的 KV 写入在缓存区域上变为空操作——缓存已经保存了它。这是最值得内化的变体：它是“这项工作我们已经做过”会改变究竟哪些层会被启用的唯一地方。

### 变体 — 因长度被拒绝的请求
在第 1 层或第 2 层失败，发生在进入模型之前：不分配任何内容，不向 KV 缓存写入任何内容，也没有什么回滚需要考虑。值得与第 5 层*内部*的失败进行对比——那里的崩溃会留下一个永远不会被任何人采样的序列的 KV 条目，而该块上的下一个请求会乐于读取它们。在调试这条路径时，这种不对称性是最有用的一件事。