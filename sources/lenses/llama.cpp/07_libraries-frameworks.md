# 库与框架结构 — llama.cpp

> Lens：`ch13-libraries-frameworks` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：22 个（ui/apps/chat/src/lib/components/app/models/ModelsManager/ModelsManagerModelConfiguration/ModelsManagerModelConfiguration.svelte, ui/apps/chat/src/lib/components/app/models/ModelsManager/ModelsManagerModelConfiguration/ModelsManagerModelConfigurationActions.svelte, ui/apps/chat/src/lib/components/app/models/ModelsManager/ModelsManagerModelConfiguration/ModelsManagerModelConfigurationHeader.svelte, ui/apps/chat/src/lib/components/app/models/ModelsManager/ModelsManagerModelConfiguration/ModelsManagerModelConfigurationInformation.svelte, models/.editorconfig, src/models/kolibri1.cpp, ggml/src/ggml-et/et-kernels/src/mul_mat_Q4_0_matrix_engine.c, ggml/src/ggml-et/et-kernels/src/mul_mat_f16_matrix_engine.c…）

## 1. Map every module into the library's own tiers

## 依赖图：先看 import 边

只看输入文件之间能确认的边：

- `ModelsManagerModelConfiguration.svelte` → `ModelsManagerModelConfigurationActions.svelte`、`...Header.svelte`、`...Information.svelte`
- `ModelsManagerModelConfigurationHeader.svelte` → `ModelsManagerModelConfigurationActions.svelte`；再通过 `#lib/components/app/index.ts` 用到 `ModelAvatar.svelte`、`ModelId.svelte`
- `ModelsManagerModelConfigurationInformation.svelte` → 外部 UI 与 `#lib/components/app/index.ts` 中的小组件；没有指向输入内其他模块的边
- `ChatMessageAssistantModel.svelte` → `ModelBadge.svelte`
- `ModelBadge.svelte` → `ModelId.svelte`
- `ModelId.svelte` → 外部 `@ggml-org/llama-ui/models` 的 `ModelId`，以及未提供的 `TruncatedText`
- `ModelAvatar.svelte` → 未提供的 `ModelOrgAvatar.svelte`
- `DialogDiscoverModels.svelte` → 未提供的 `ModelsDiscover.svelte`
- `DialogModelNotAvailable.svelte` → SvelteKit 的 `$app/navigation`、`$app/state`
- `lowlight-core.ts` → 外部 `lowlight`
- `safe-html-config.ts` → 外部 `dompurify`
- `src/models/kolibri1.cpp` → llama.cpp 核心头 `models.h`，不依赖 UI
- 三个 `mul_mat_*_matrix_engine.c` → `ggml_tensor.h`、`tensor.h`、`platform.h`、`quants.h`、`math_fp.h`、`etsoc/common/utils.h`；彼此没有直接 import

其余输入模块没有指向本输入集合内其他模块的 import 边，只依赖外部包、未提供的 barrel 或平台头文件。

---

## Tier 1 — 用户直接看到并操作的屏幕级模块

这一层是用户点开、关闭、选择、跳转时真正打交道的地方；它们把零散状态收束成一个任务流。

- `ui/apps/chat/src/lib/components/app/models/ModelsManager/ModelsManagerModelConfiguration/ModelsManagerModelConfiguration.svelte`（210 行）是模型配置面板：下载中显示进度，已下载显示信息，底部提供加载、卸载、聊天、删除和取消下载。设计点是删除入口会先检查 `modelsStore.removeBlockedReason()`，所有破坏性操作都走确认弹窗，不在点击时直接执行。

- `ui/apps/chat/src/lib/components/app/chat/ChatMessages/ChatMessage/ChatMessageAssistant/ChatMessageAssistantModel.svelte`（41 行）在助手消息里显示当前模型，或在 router 模式下提供模型选择器。设计点是选择新模型时先 `await modelsStore.status.load(modelId)`，再触发重新生成，避免选择器已经切换、模型却还没加载的竞态。

- `ui/apps/chat/src/lib/components/app/dialogs/DialogDiscoverModels.svelte`（53 行）是 Discover 模型库弹窗，内部挂载 `ModelsDiscover`。设计点是当 Discover 设置被中途关闭时，弹窗自己关闭并清空 `uiStore.discoverModelFocus`，不让一个已禁用的功能继续留在打开状态。

- `ui/apps/chat/src/lib/components/app/dialogs/DialogModelNotAvailable.svelte`（80 行）在请求的模型不存在时提示用户，并列出可选模型。设计点是选中替代模型后修改 URL 查询参数再 `goto`，保留页面其他参数，而不是只在本地状态里换一个名字。

- `ui/apps/chat/src/lib/components/app/chat/ChatForm/ChatFormContextGauge/ContextGaugeLoadModel.svelte`（30 行）是上下文仪表里的加载提示：模型存在但未加载时显示 “Load model”，加载中显示转圈。设计点是它只接收 `modelId`、`isLoading`、`onLoad`，不直接碰 store，便于放在不同表单区域复用。

列出本层：`ls ui/apps/chat/src/lib/components/app/models/ModelsManager/ModelsManagerModelConfiguration/ModelsManagerModelConfiguration.svelte ui/apps/chat/src/lib/components/app/chat/ChatMessages/ChatMessage/ChatMessageAssistant/ChatMessageAssistantModel.svelte ui/apps/chat/src/lib/components/app/chat/ChatForm/ChatFormContextGauge/ContextGaugeLoadModel.svelte ui/apps/chat/src/lib/components/app/dialogs/DialogDiscoverModels.svelte ui/apps/chat/src/lib/components/app/dialogs/DialogModelNotAvailable.svelte`

---

## Tier 2 — 被入口模块反复

## 2. Open each module and find the data structure it bets on

# 源码导览：从模型配置面板到矩阵乘内核

我按“先 UI 调度、再模型结构、最后硬件内核”的顺序走。每张完整卡先讲用户看到的东西，再给一段能代表它做法的代码。

---

## **`ModelsManagerModelConfiguration.svelte`：模型配置面板的总调度**

这是你打开 Models Manager、点某个模型后右侧配置面板背后的文件。面板本身不画每一行；它根据模型当前是下载中、暂停、已加载还是失败，决定显示下载进度、删除按钮、Hub 详情和底部操作栏。真正的动作交给 `modelsStore`，它自己只做状态编排：下载、加载、卸载、取消、删除都通过 store 的方法走。它押注的数据结构是 `modelsStore` 里按模型 id 索引的响应式缓存（`status`、`props.cacheVersion`、`getModelProps`）以及传入的 `ModelOption`。

```ts
// ui/apps/chat/src/lib/components/app/models/ModelsManager/ModelsManagerModelConfiguration/ModelsManagerModelConfiguration.svelte:33-53
// the props cache is a plain Map, so the read has to name its version to stay reactive
let serverProps = $derived.by(() => {
	void modelsStore.props.cacheVersion;

	return modelsStore.props.getModelProps(option.model);
});
let status = $derived(modelsStore.getModelStatus(option.model));
let isLoaded = $derived(modelsStore.isModelRunning(option.model));

// an in-flight download has no configuration: the pane shows its progress and
// the download actions, everything a loaded or downloaded model offers waits
let isDownload = $derived(
	modelsStore.status.isDownloadInProgress(option.model) ||
		modelsStore.status.isDownloadPaused(option.model)
);
let isDownloadPaused = $derived(modelsStore.status.isDownloadPaused(option.model));
let downloadProgress = $derived(downloadProgressFor(option.model));
let downloadPercent = $derived(
	downloadProgress && downloadProgress.totalBytes > 0
		? Math.round((downloadProgress.downloadedBytes / downloadProgress.totalBytes) * 100)
		: null
);
```

这段 `$derived` 是面板所有分支的入口：状态都从 `modelsStore` 按 `option.model` 查出来。**重点看：** 本文件、`ModelsManagerModelConfigurationActions.svelte`、`ModelsManagerModelConfigurationHeader.svelte`。

---

上一张卡停在 UI 状态；这张卡往下走一层，进入模型文件本身。

## **`src/models/kolibri1.cpp`：Kolibri-1 的模型结构与推理图**

这是让 llama.cpp 认识 Kolibri-1 这种模型的文件：它读 GGUF 里的超参数，检查滑窗和共享专家配置是否合法，然后按名字登记每一层权重。真正跑推理时，它再把这些权重拼成一张计算图：每层先做注意力和 QK-norm，再用 MoE 路由选择专家，最后加上共享专家输出。它押注的数据结构是 `hparams`（层数、专家数、FFN 宽度等）、`layers[]` 里的张量句柄，以及 `ggml_tensor *` 组成的图。所谓“张量”就是多维数组，“计算图”就是先描述要算哪些节点，再交给后端去执行。

```cpp
// src/models/kolibri1.cpp:124-157
ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, cur);
ggml_tensor * selection = ggml_add(ctx0, logits, layer.ffn_exp_probs_b);
ggml_tensor * selected = ggml_argsort_top_k(ctx0, selection, n_expert_used);

ggml_tensor * moe_out = build_moe_ffn(cur,
        layer.ffn_gate_inp,
        layer.ffn_up_exps,
        layer.ffn_gate_exps,
        layer.ffn_down_exps,
        nullptr,
        n_expert, n_expert_used,
        LLM_FFN_SILU, hparams.expert_weights_norm, 1.0f,
        (llama_expert_gating_func_type) hparams.expert_gating_func,
        il,
        logits,
        nullptr, selected);

ggml_tensor * shared = build_ffn(cur,
        layer.ffn_up_shexp,   nullptr,
        layer.ffn_gate_shexp, nullptr,
        layer.ffn_down_shexp, nullptr, nullptr,
        LLM_FFN_SILU, LLM_FFN_PAR, il);

cur = ggml_add(ctx0, moe_out, shared);
```

这段循环就是 Kolibri-1 的推理骨架：`selected` 决定哪些专家参与，`moe_out + shared` 合成 FFN 输出。**重点看：** `src/models/kolibri1.cpp`、`models.h`、模型加载器里负责张量命名的部分。

---

模型图只说明“要算什么”；这张卡说明“在 ET-SoC-1 上怎么真的算”。

## **`mul_mat_Q4_0_matrix_engine.c`：把量化权重变成矩阵乘结果的硬件流水线**

这是 ET-SoC-1 上 Q4_0 量化矩阵乘的内核文件：它把 `A × B` 拆成 16×16 的小块，让每个 shire 的 minion 处理不同 tile。一个 hart（硬件线程）先把 Q4_0 权重反量化到 L2 暂存区里的双缓冲面板，另一个 hart 把这些面板喂给 tensor engine 做乘加，再写回 FP32 结果。它押注的数据结构是 `ggml_et_binary_params` 里的维度/stride，以及每个 minion 的 `scp_panel[2]`、`ready_ctr`、`consumed_ctr` 这组生产者-消费者同步状态。双缓冲的意思是：一块正在算，另一块同时准备，避免两边等来等去。

```c
// ggml/src/ggml-et/et-kernels/src/mul_mat_Q4_0_matrix_engine.c:151-177
if (is_hart1) {
    scp_signal(ready_ctr, 0);
    scp_signal(consumed_ctr, 0);
    uint32_t chunk_id = 0;

    for (int64_t tile = (int64_t) shire_id + local_tile_idx * NUM_COMPUTE_SHIRES;
         tile < base_tiles; tile += tiles_stride) {
        // 计算这个 tile 的 src0_batch、mb ...
        for (int64_t kb = kb_start; kb < kb_end; ++kb) {
            int buf = chunk_id & 1;
            if (chunk_id >= 2) {
                scp_wait(consumed_ctr, chunk_id - 1);
            }
            dequant_q4_0_panel(scp_panel[buf], src0_batch, mb, kb, nb1_0);
            FENCE;
            flush_to_l2(scp_panel[buf], BLOCK_K, 64);
            WAIT_CACHEOPS;
            chunk_id++;
            scp_signal(ready_ctr, chunk_id);
        }
    }
}
```

`chunk_id & 1` 选双缓冲，`scp_wait`/`scp_signal` 让生产者和消费者不抢同一块 panel。**重点看：** 本文件；`mul_mat_f16_matrix_engine.c` 和 `mul_mat_f32_matrix_engine.c` 是同一套 `entry_point` 调度的兄弟实现。

---

内核解决“怎么算”；回到聊天界面，这张卡解决“换模型后怎么重新生成一条回答”。

## **`ChatMessageAssistantModel.svelte`：在消息上换模型并重新生成**

这是助手消息上的模型徽章/选择器背后的文件。路由模式下，用户从下拉框选一个新模型；如果它还没加载，组件先 `await modelsStore.status.load(modelId)`，再调用 `onRegenerate(modelName)`，让那条回答用新模型重跑。它押注的数据结构是 `modelsStore.getModelStatus(modelId)` 返回的状态和 `displayedModel` 字符串。非路由模式更简单：只显示一个可复制的模型徽章。

```svelte
<!-- ui/apps/chat/src/lib/components/app/chat/ChatMessages/ChatMessage/ChatMessageAssistant/ChatMessageAssistantModel.svelte:21-40 -->
{#if isRouter}
	<ModelsSelector
		currentModel={displayedModel}
		disabled={isLoading}
		onModelChange={async (modelId: string, modelName: string) => {
			const status = modelsStore.getModelStatus(modelId);

			// the picker's own selection applies before this resolves, so a model
			// that is not loaded yet gets its load request in first
			if (status !== ServerModelStatus.LOADED) {
				await modelsStore.status.load(modelId);
			}

			onRegenerate(modelName);

			return true;
		}}
	/>
{:else}
	<ModelBadge model={displayedModel || undefined} onclick={handleCopyModel} />
{/if}
```

换模型的顺序是：先查状态、必要时加载、最后重生成；非路由模式只显示可复制的徽章。**重点看：** 本文件、`modelsStore.status.load`。

---

## 剩余模块：展示、对话框和小的安全策略

`ModelsManagerModelConfigurationActions/Header/Information` 只是把状态翻成按钮、状态灯和详情行；`ModelAvatar`、`ModelBadge`、`ModelCapabilities`、`ModelContext`、`ModelDraftSubline`、`ModelId`、`ModelLoadControl` 是模型信息的展示件（其中几个会做一次视口触发的 best-effort Hub 查询，但查询结果只影响自己那一小块显示）。`DialogDiscoverModels`、`DialogModelNotAvailable`、`ChatFormContextGaugeLoadModel` 是对话框/空状态胶水，`lowlight-core.ts` 是延迟加载的重新导出，`safe-html-config.ts` 是 DOMPurify 白名单和 `style` 位置清理规则。它们都不拥有上面四张卡之外的跨步骤请求/调用控制流；`mul_mat_f16_matrix_engine.c` 和 `mul_mat_f32_matrix_engine.c` 与 Q4_0 卡共用同一套生产者-消费者调度，所以并到那张卡里讲。`models/.editorconfig` 只是编辑器配置。它们押注的是 props、格式化函数和配置对象，不是调用链。

## 3. Trace one real request through the modules

我选的核心请求是：**一次 token 生成里的一次矩阵乘 `MUL_MAT`**。聊天或补全每生成一个 token，都要在每层反复做矩阵乘；这是 llama.cpp 和 ET 后端最热、最影响延迟的操作。  
下面用 `kolibri1.cpp` 的图构建 + ET 后端的 F16 `MUL_MAT` 内核作为完整可追踪代表；量化模型常用的 Q4_0 路径放在变体里说明。HTTP 入口和采样层不在给定源码里，我不编造行号，入口从 llama.cpp runtime 调 `build_arch_graph` 开始。

---

1. **请求进入模型：runtime 要一张 Kolibri-1 计算图**  
   ```cpp
   std::unique_ptr<llm_graph_context> llama_model_kolibri1::build_arch_graph(const llm_graph_params & params) const {
       return std::make_unique<graph>(params);
   }
   ```
   路径：`src/models/kolibri1.cpp` L172-L174；层级：模型架构入口。  
   解释：llama.cpp 不关心 Kolibri 的层怎么排，只调用这个虚函数拿到模型专属的 graph builder，这是进入模型库的第一道门。

2. **图上下文上线：token 变成 embedding，位置和 KV cache 输入准备好**  
   ```cpp
   ggml_tensor * inpL = build_inp_embd(model.tok_embd);
   ggml_tensor * inp_pos = build_inp_pos();
   auto * inp_attn = build_attn_inp_kv_iswa();
   ggml_tensor * inp_out_ids = build_inp_out_ids();
   ```
   路径：`src/models/kolibri1.cpp` L74-L79；层级：计算图上下文。  
   解释：整数 token id 先查表变成向量；位置编码、KV cache（缓存历史 key/value 的抽屉）和输出行选择也一起挂进图里。

3. **逐层 attention：归一化、QKV、QK-norm、RoPE 依次排进图**  
   ```cpp
   cur = build_norm(inpL, layer.attn_norm, NULL, LLM_NORM_RMS, il);
   auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
   Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
   Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
   Qcur = build_rope(Qcur, inp_pos, il);
   Kcur = build_rope(Kcur, inp_pos, il);
   ```
   路径：`src/models/kolibri1.cpp` L88-L102；层级：层内图。  
   解释：当前隐藏状态被投影成 query/key/value；QK-norm 和 RoPE 是 Kolibri 的 attention 细节，全部只是往图里加节点。

4. **attention 输出回到残差，然后进入 MoE 路由**  
   ```cpp
   cur = build_attn(inp_attn, layer.wo, NULL, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
   cur = build_norm(cur, layer.attn_post_norm, NULL, LLM_NORM_RMS, il);
   ggml_tensor * ffn_inp = ggml_add(ctx0, cur, residual);
   cur = build_norm(ffn_inp, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
   ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, cur);
   ggml_tensor * selection = ggml_add(ctx0, logits, layer.ffn_exp_probs_b);
   ```
   路径：`src/models/kolibri1.cpp` L105-L128；层级：attention → MoE 边界。  
   解释：attention 结果先加回残差，再由 `ffn_gate_inp` 给每个 token 算“该找哪些专家”的分数；这里已经出现矩阵乘节点。

5. **MoE 选专家：top-k 选出专家，`build_moe_ffn` 展开专家矩阵乘**  
   ```cpp
   ggml_tensor * selected = ggml_argsort_top_k(ctx0, selection, n_expert_used);
   ggml_tensor * moe_out = build_moe_ffn(cur,
           layer.ffn_gate_inp, layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps,
           nullptr, n_expert, n_expert_used,
           LLM_FFN_SILU, hparams.expert_weights_norm, 1.0f,
           (llama_expert_gating_func_type) hparams.expert_gating_func, il, logits, nullptr, selected);
   ```
   路径：`src/models/kolibri1.cpp` L131-L145；层级：MoE 图。  
   解释：`top-k` 只让分数最高的几个专家参与计算；`build_moe_ffn` 把这些专家的 up/gate/down 矩阵乘全部展开成 ggml 节点。

6. **共享专家和残差收尾：每层把 MoE 与共享专家合并**  
   ```cpp
   ggml_tensor * shared = build_ffn(cur,
           layer.ffn_up_shexp, nullptr, layer.ffn_gate_shexp, nullptr,
           layer.ffn_down_shexp, nullptr, nullptr,
           LLM_FFN_SILU, LLM_FFN_PAR, il);
   cur = ggml_add(ctx0, moe_out, shared);
   cur = build_norm(cur, layer.ffn_post_norm, NULL, LLM_NORM_RMS, il);
   cur = ggml_add(ctx0, cur, ffn_inp);
   ```
   路径：`src/models/kolibri1.cpp` L148-L160；层级：层输出。  
   解释：Kolibri 每个 token 既走选中的专家，也走共享专家；两者相加、再归一化、再加残差，成为下一层输入。

7. **所有层结束：输出归一化和词表投影生成 logits**  
   ```cpp
   cur = build_norm(inpL, model.output_norm, NULL, LLM_NORM_RMS, -1);
   cb(cur, "result_norm", -1);
   res->t_embd = cur;
   cur = build_lora_mm(model.output, cur);
   cb(cur, "result_output", -1);
   res->t_logits = cur;
   ```
   路径：`src/models/kolibri1.cpp` L163-L169；层级：图输出。  
   解释：最后的隐藏状态乘输出权重，得到每个词表 token 的分数，也就是 logits；图构建到这里结束，结果挂到 `res->t_logits`。

8. **从 ggml 图跨到 ET 后端内核：`entry_point` 接收矩阵乘参数**  
   ```c
   int entry_point(struct ggml_et_binary_params * params, void * env) {
       (void) env;
       uint64_t hart_id  = get_hart_id();
       uint64_t shire_id = get_shire_id();
       if (shire_id >= NUM_COMPUTE_SHIRES) return 0;
       const int is_hart1 = hart_id & 1;
       const int64_t K = params->src0.ne[0];
       const int64_t M = params->src0.ne[1];
       const int64_t N = params->src1.ne[1];
   ```
   路径：`ggml/src/ggml-et/et-kernels/src/mul_mat_f16_matrix_engine.c` L102-L118；层级：后端 kernel 入口。  
   解释：图里的 `ggml_mul_mat` 节点被调度成这个内核；`params` 已经带着权重 `src0`、激活 `src1`、输出 `dst` 的形状和步长，C++ 图世界到此结束。

9. **Hart 1 是生产者：把权重打包成 tensor engine 要的交错面板**  
   ```c
   for (int64_t kb = k_start; kb < k_end; kb += TILE_K) {
       int buf = chunk_id & 1;
       if (chunk_id >= 2) scp_wait(consumed_ctr, chunk_id - 1);
       pack_b_interleaved(scp_bp[buf], src0_batch, mb, kb, nb1_0);
       FENCE;
       flush_to_l2(scp_bp[buf], 16, 64);
       scp_signal(ready_ctr, chunk_id);
   }
   ```
   路径：`ggml/src/ggml-et/et-kernels/src/mul_mat_f16_matrix_engine.c` L208-L223；层级：生产者 hart。  
   解释：`hart` 是硬件线程；hart 1 先把 B 矩阵（这里是权重）重排成 16×32 的 panel，写进 L2 SCP（片上共享暂存区），再用计数器告诉计算 hart“这一块好了”。

10. **Hart 0 是消费者：加载 A、等 B、启动 TensorFMA，再释放缓冲区**  
   ```c
   tensor_load((n_cur < TILE_N), false, A_L1_START, TENSOR_LOAD_PLAIN, 0, ...);
   chunk_id++;
   scp_wait(ready_ctr, chunk_id);
   tensor_load(false, false, B_L1_START, TENSOR_LOAD_PLAIN, 0, (uint64_t) scp_bp[buf], 0, 15, 64, 1);
   tensor_wait(TENSOR_LOAD_WAIT_0);
   tensor_wait(TENSOR_LOAD_WAIT_1);
   tensor_fma((n_cur < TILE_N), 3, n_cur - 1, 15, 0, false, false, false, false, B_L1_START, A_L1_START, TENSOR_FMA_OP_FP16, (kb == k_start));
   tensor_wait(TENSOR_FMA_WAIT);
   scp_signal(consumed_ctr, chunk_id);
   ```
   路径：`ggml/src/ggml-et/et-kernels/src/mul_mat_f16_matrix_engine.c` L276-L301；层级：tensor engine 计算。  
   解释：A 从 DRAM 预取，B 从 L2 SCP 取；tensor engine 做 FMA（乘加，矩阵乘的基本动作），算完把缓冲区还给 hart 1。

11. **结果写回：FP32 tile 进入 `dst`，这是内核离开的最终字节**  
   ```c
   // Store FP32 result tile
   if (k_split == k_splits - 1) {
       tensor_store(0, 0, 3, n_cur - 1,
           (uint64_t) (dst_batch + nb * nb1_d + mb * (int64_t) sizeof(float)), 0,
           (uint64_t) nb1_d);
       tensor_wait(TENSOR_STORE_WAIT);
   }
   ```
   路径：`ggml/src/ggml-et/et-kernels/src/mul_mat_f16_matrix_engine.c` L319-L324；层级：结果回写。  
   解释：最后一个 K 分片的 hart 把 FP32 tile 写进 `dst`；对内核来说，这些就是最终字节。离开库后，采样器把 `t_logits` 变成 token id，再由 HTTP 层写成响应。

---

## 变体请求

1. **Q4_0 量化权重：步骤 8-11 换内核，步骤 9 变成解量化**  
   走 `ggml/src/ggml-et/et-kernels/src/mul_mat_Q4_0_matrix_engine.c`。hart 1 不再只是 `pack_b_interleaved`，而是 `dequant_q4_0_panel`：每个 4-bit nibble 先减 8、乘 block scale `d`，再 scatter 成 FP32 panel。  
   为什么：量化权重占内存少，但 tensor engine 要 FP32 面板，所以生产者多做“解压”，消费者步骤 10 的 FMA 基本不变。

2. **F32 矩阵乘：步骤 9 消失，步骤 10 直接装 A/B**  
   走 `ggml/src/ggml-et/et-kernels/src/mul_mat_f32_matrix_engine.c`。文件开头直接 `if (hart_id & 1) return 0;`，没有 hart 1 打包器；两个 `tensor_load` 直接从 DRAM 装 A 和 B，`TILE_K` 是 16。  
   为什么：F32 不需要重排成 interleaved panel，少了一次 L2 SCP 同步，但权重带宽更大。

3. **K-split 环形归约：步骤 10 后面多一段 reduce，步骤 11 只在最后一个分片 store**  
   当 tile 数小于总 hart 数时，代码会算 `k_splits > 1`；每个 K 分片算完后走 `tensor_reduce_recv` / `tensor_reduce_send`，只有 `k_split == k_splits - 1` 的 hart 写 `dst`。  
   为什么：矩阵太“瘦”时，一个输出 tile 分给多个 hart 沿 K 方向切；最后用片上环把部分和加起来。

4. **partial-N tile：步骤 10 设置 tensor mask，步骤 11 只写 `n_cur` 行**  
   当最后一列不满 `TILE_N` 时，`n_cur < TILE_N`，代码用 `csrw 0x805` 设 mask；store 用 `n_cur - 1` 控制行数。  
   为什么：矩阵维度不一定整除 16；硬件只算有效列，避免把填充值写进输出。

5. **prefill 与 decode：步骤 8 的 `N` 和步骤 10 的 `k_splits` 会变**  
   prefill 一次处理很多 token，`N` 大，N tiles 多，通常不需要 K-split；decode 一次只处理一个 token，`N` 很小，更容易触发 `k_splits > 1`。  
   为什么：同一套内核要同时服务“长 prompt 一次算很多列”和“逐 token 生成只算一列”两种形状。
