# Chapter 7: llm_graph_context

你刚在聊天框里敲下一句话，`llama-server` 把它切成 6 个 token，权重已经在内存里，KV cache 也准备好了。可模型还是不知道“怎么算”：第 0 层先做哪个归一化？Q/K/V 从哪个权重张量取？第 17 层是普通 FFN 还是 MoE？最后 logits 从哪个张量读？

这些问题的答案不能写死在 `llama_context` 里。`llama_context` 管的是运行时状态、KV cache、后端调度；它不应该知道 Llama 有多少层、Qwen 的 MoE 路由长什么样。真正把“模型架构”翻译成“一串 ggml 算子”的，是本章的主角 **`llm_graph_context`**。

你可以把它想成装修前的**施工蓝图**：它不搬砖、不刷墙，只负责在图纸上画清楚“先走水电，再铺地砖，最后装柜子”。真正施工的是后面的后端调度器，也就是第 8 章《[ggml_backend_t](08_ggml_backend_t.md)》要讲的内容。

> 本章行号基于当前仓库快照，可能随重构漂移；函数名和文件名是稳定锚点。

## 7.1 它在流水线上的位置

到第 6 章为止，输入侧已经齐了：第 4 章《[llama_model](04_llama_model.md)》保存了静态权重，第 5 章《[llama_batch](05_llama_batch.md)》把 token 打成了批次，第 6 章《[llama_kv_cache](06_llama_kv_cache.md)》保存了历史 K/V。现在 `llama_context` 拿到一个 ubatch，要回答一个问题：**这一次前向计算，到底要执行哪些算子，它们怎么连？**

入口在模型侧。以 Llama 为例，`build_arch_graph` 只做一件事：把 `llm_graph_params` 交给一个模型专用的 graph 子类。

```cpp
std::unique_ptr<llm_graph_context>
llama_model_llama::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph<false>>(params);
}
```

这段在 `src/models/llama.cpp:94`。`graph<false>` 表示普通解码图，`graph<true>` 表示只取 embedding 的图。它们都继承 `llm_graph_context`，所以 `llama_context` 不需要知道 Llama 的细节，只需要拿到一个“能建图的上下文对象”。

这个设计很像餐厅后厨：前台只把订单交给“做意面的厨师”，不关心他用几号锅。不同菜系有不同厨师，但都要遵守同一套出餐接口。

## 7.2 上下文里装了什么

`llm_graph_context` 不是执行器，它不调用 GPU，也不修改 KV cache。它主要持有五类东西：

- `params`：这一批计算的运行时参数，比如 ubatch、graph 类型、memory context。
- `model` / `hparams` / `cparams`：模型结构、超参数、上下文参数，用来决定“这一层有没有 MoE”“用 RMSNorm 还是 LayerNorm”。
- `ctx0`：一个 `ggml_context`。所有 `ggml_*` 调用都往这里追加节点，像在蓝图上画线，而不是真的拧螺丝。
- `res`：一个 `llm_graph_result`，像最终交付的鞋盒，里面装 `t_logits`、`t_embd`、每层输入 `t_layer_inp` 等结果张量。
- `cb`：一个回调，给张量起名字、打标签，方便调试和后端分配。

模型 graph 的构造函数第一行就能看到它：

```cpp
template <bool embed>
llama_model_llama::graph<embed>::graph(const llm_graph_params & params)
    : llm_graph_context(params) {
```

`src/models/llama.cpp:99`。从这里开始，`this` 就是一个 `llm_graph_context`，后面的 `build_norm`、`build_qkv`、`build_attn` 都是基类提供的“施工工具”。

结果张量在构造过程中被逐步填进去：`res->t_layer_inp[il] = inpL` 记录每层输入（`src/models/llama.cpp:127`），最后 `res->t_embd = cur` 保存最终隐藏状态（`src/models/llama.cpp:220`），`res->t_logits = cur` 保存词表 logits（`src/models/llama.cpp:227`）。`llama_context` 之后只读这些指针，不关心图里中间有多少节点。

## 7.3 先铺输入：embedding、位置、注意力输入

Llama 的图构造从三个输入开始：

```cpp
inpL = build_inp_embd(model.tok_embd);
ggml_tensor * inp_pos = build_inp_pos();
inp_attn_type * inp_attn = build_attn_inp_kv();
```

对应 `src/models/llama.cpp:108`、`:111`、`:119`。

`build_inp_embd` 把 token id 变成 `[n_embd, n_batch]` 的 embedding 矩阵。`build_inp_pos` 准备 RoPE 需要的位置。`build_attn_inp_kv` 创建一个 `llm_graph_input_attn_kv` 对象，里面暂时只有占位张量；真正的 K/V 下标、attention mask，要等 `set_input` 从 ubatch 和 KV cache 里填。

这正是 `llm_graph_context` 的一个重要设计：**图结构**和**输入数据**分开。建图时只画“这里需要一个 mask 张量”，不关心这一批 mask 具体长什么样。这样同一张图在形状不变时可以复用，不必每来一个 token 就重新画一遍。

## 7.4 一层 Transformer：归一化、QKV、RoPE、注意力

进入 `for (int il = 0; il < n_layer; ++il)` 后，每一层都按同样的骨架展开。先做注意力前的归一化：

```cpp
cur = build_norm(inpL, model.layers[il].attn_norm, NULL,
                 LLM_NORM_RMS, il);
```

`src/models/llama.cpp:132`。`build_norm` 会根据 `LLM_NORM_RMS` 选择 RMSNorm，并自动处理可选的 bias 张量。不同模型可能用 LayerNorm、RMSNorm、GroupNorm，但调用方只传一个枚举。

接着算 Q/K/V：

```cpp
auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
        n_embd_head, n_head, n_head_kv, il);
Qcur = build_rope(Qcur, inp_pos, il);
Kcur = build_rope(Kcur, inp_pos, il);
```

`src/models/llama.cpp:140`、`:143`、`:144`。`build_qkv` 会看这一层是分开的 `wq/wk/wv`，还是融合的 `wqkv`；`build_rope` 把位置信息注入 Q/K。随后 `build_attn` 把 Q、K、V 连成完整的注意力子图：QK 点积、mask、softmax、乘 V、输出投影。

```cpp
cur = build_attn(inp_attn,
        model.layers[il].wo, model.layers[il].wo_b,
        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
```

`src/models/llama.cpp:157`。注意这里传的是 `inp_attn` 对象，不是具体 KV 张量。`build_attn` 会从输入对象里取 K/V 视图和 mask，顺便把当前 token 的 K/V 写回 cache。这样 Llama 的图构造函数不用关心 KV cache 是连续还是分页、是普通 cache 还是 SWA cache。

注意力输出和残差输入相加，得到 `ffn_inp`（`src/models/llama.cpp:166`），然后进入前馈网络。

## 7.5 FFN 还是 MoE：同一个残差，两条支路

前馈网络这里有一个非常典型的分叉：

```cpp
if (model.layers[il].ffn_gate_inp == nullptr) {
    cur = build_ffn(cur, up, up_b, gate, gate_b, down, down_b,
                    NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
} else {
    cur = build_moe_ffn(cur, gate_inp, up_exps, gate_exps, down_exps,
                        nullptr, n_expert, n_expert_used, ...);
}
```

精简自 `src/models/llama.cpp:170` 和 `:191`。

`ffn_gate_inp` 是 MoE 的路由器。如果它为空，说明这一层是普通稠密 FFN：先 up/gate 投影，过 SiLU，再乘 down 投影。如果它存在，说明这一层是 MoE：先算 router logits，选 top-k 个专家，再对每个 token 做专家矩阵乘，最后按门控权重加权求和。

两条支路输出形状一样，所以后面都能接同一个残差加法。对 `llm_graph_context` 来说，这就是它存在的意义：**把“不同架构的差异”关在模型子类里，把“共通的图搭建动作”沉到基类里**。新模型接入时，作者只需要写“这一层先 norm，再 qkv，再 attention，再 MoE”，不用重新实现 mask、RoPE、KV 写入这些细节。

## 7.6 收尾：最终归一化和 lm_head

所有层跑完后，图还要做最终归一化：

```cpp
cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
res->t_embd = cur;
cur = build_lora_mm(model.output, cur);
res->t_logits = cur;
```

`src/models/llama.cpp:215`、`:220`、`:224`、`:227`。

如果模板参数 `embed` 为真，图到这里就结束，调用方只拿 `t_embd` 做 embedding。否则还要过 `lm_head`，把隐藏状态投影成词表大小的 logits，写入 `res->t_logits`。后续 sampler 从 `t_logits` 里采样下一个 token。

到这里，`llm_graph_context` 的工作就结束了：它交出一张完整的 ggml 计算图，以及一组结果张量。它没有执行任何矩阵乘，也没有碰 GPU。执行是下一章的事。

```mermaid
sequenceDiagram
    participant C as llama_context
    participant M as llama_model
    participant G as graph builder
    participant H as GGML
    participant B as Backend

    C->>M: Ask for the architecture graph
    M->>G: Construct model specific graph
    G->>H: Create tensors and operators
    G->>G: Connect attention and feed forward blocks
    G-->>M: Return graph result
    M-->>C: Return completed graph
    C->>B: Schedule and execute graph
```

这张图里，`graph builder` 就是 `llm_graph_context` 的子类。它只负责“画图”，不负责“施工”。

## 设计取舍

**为什么用基类 + 模型子类，而不是一个巨型 switch？**  
llama.cpp 支持大量架构，每种的层结构、归一化、MoE 路由、位置编码都不一样。如果把所有架构塞进一个 `build_graph` 函数，代码会变成几千行的 `if (arch == LLM_ARCH_LLAMA) ... else if ...`，新增模型时极易碰坏旧模型。基类 + 子类的做法把共通动作（`build_norm`、`build_attn`、`build_ffn`）抽出来，模型子类只描述“这一层的顺序”。代价是继承层次多，调试时要沿着基类找 helper，初学者容易迷路。

**为什么把输入对象单独拆出来？**  
`llm_graph_input_attn_kv` 这类对象把“图里要用的数据”和“图的结构”解耦。建图时只创建占位张量，`set_input` 时再填 position、KV 下标、mask。好处是图可以复用；坏处是多了一层 `can_reuse` 逻辑，如果输入对象没实现好复用检查，就可能拿到上一批的旧数据。这是典型的“用复杂度换性能”。

**为什么不在图里直接读 ubatch？**  
如果 `build_attn` 直接读 `ubatch`，图就和这一批 token 绑死，下一批必须重建。把数据放进 input 对象后，图只依赖张量形状，不依赖具体 token。这样在 batch 形状不变时，llama.cpp 可以复用整张图，减少建图开销。代价是“图结构”和“数据填充”必须严格同步，否则会出现形状对得上、内容对不上的隐蔽 bug。

**图复用的边界在哪里？**  
只要 batch 大小、KV cache 长度、输出数量、mask 形状有一个变了，图就可能要重建。长上下文推理时，`n_kv` 不断增长，attention mask 的形状跟着变，这是图复用最容易失效的地方。MoE 模型还有 top-k 路由，不同 token 选不同专家，`MUL_MAT_ID` 的索引张量也会影响图的行为。所以“复用”不是无条件的，必须靠输入对象的 `can_reuse` 一项项检查。

**这个设计在高压下会怎样？**  
并发序列多时，ubatch 被切得更碎，attention mask 和 KV 下标更复杂，图节点数上升；MoE 层还会引入额外的路由和 gather 节点。建图本身是 CPU 上的轻量操作，但节点一多，调度器的分配和复用检查就会变成瓶颈。`cb` 回调在调试时很有用，但在生产路径上要避免做重活。整体上，这是一个“用建图复杂度换执行灵活性”的取舍。

## 面试视角

**Q1：`llm_graph_context` 和 `llama_context` 有什么区别？**  
`llama_context` 是运行时大管家，持有 KV cache、输出缓冲、后端调度器，负责真正执行；`llm_graph_context` 是一次建图的上下文，只往 `ggml_context` 里追加算子，最后交出 `llm_graph_result`。它不拥有权重，也不执行计算。常见坑是把 `llm_graph_context` 说成“执行图的东西”，实际上执行发生在后端调度器里。

**Q2：llama.cpp 怎么支持这么多模型架构？**  
每个模型有一个 `build_arch_graph` 工厂，返回模型专用的 `llm_graph_context` 子类；子类只写层与层的连接，共通动作沉到基类的 `build_norm`、`build_qkv`、`build_attn`、`build_ffn` 里。这样新增模型时改的是模型文件，不是 `llama_context`。常见坑是以为所有架构都在一个巨大 switch 里，实际是“工厂 + 继承 + 模板”。

**Q3：为什么注意力输入要单独做成 `llm_graph_input_attn_kv`？**  
因为图结构要稳定，输入数据每批都在变。`build_attn_inp_kv` 只创建占位张量，真正的 KV 下标、mask 在 `set_input` 时填。这样同一张图在形状不变时可以复用。常见坑是以为 `build_attn` 直接读 ubatch；实际上它读的是输入对象，数据填充是后置步骤。

**Q4：MoE 层是怎么接进同一张图的？**  
先看 `ffn_gate_inp` 是否存在：为空走稠密 `build_ffn`，存在走 `build_moe_ffn`。MoE 分支会算 router logits、选 top-k 专家、做专家矩阵乘、按门控权重合并，输出形状和稠密 FFN 一样，所以后面能接同一个残差。常见坑是把 MoE 当成完全独立的模型，忽略它和稠密 FFN 共享同一套残差和归一化骨架。

**Q5：图复用的条件是什么？**  
形状要一致：batch 大小、KV 长度、输出数量、mask 形状都不能变；输入对象的类型和 `can_reuse` 检查也要通过。KV cache 增长、并发序列变化、输出数量变化，都会让旧图失效。常见坑是以为“同一个模型就能复用图”，忽略了每一批的 `n_kv` 和 mask 可能不同。

图已经画好了。下一步，`llama_context` 要把这张图交给后端调度器，决定哪些节点跑在 CPU、哪些跑在 GPU、中间张量放在哪块显存里。这就是第 8 章《[ggml_backend_t](08_ggml_backend_t.md)》要讲的故事。