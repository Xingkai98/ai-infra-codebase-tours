# 库与框架结构 — SGLang

> Lens：`ch13-libraries-frameworks` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：22 个（python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/__init__.py, python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/cosmos3_simulation/__init__.py, python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/hunyuan3d/__init__.py, python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/hunyuan_image3/__init__.py, python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/joy_echo/__init__.py, python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/kandinsky6/__init__.py, python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/kandinsky6_sr/__init__.py, python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/lingbot_video_moe/__init__.py…）

## 1. Map every module into the library's own tiers

## 模块依赖图

记号：`A -> B` 表示 `A` 导入 `B`；`…` 表示抓取清单外的模块。大多数模型目录的 `__init__.py` 只是把内部 stage 重新导出，真正的 leaf stage 文件没有出现在这次抓取里。

```text
model_specific_stages/__init__.py                  -> （无 import）
cosmos3_simulation/__init__.py                     -> （无 import）
hunyuan3d/__init__.py                              -> hunyuan3d.paint, hunyuan3d.shape
hunyuan_image3/__init__.py                         -> .ar_stage, .decoding
joy_echo/__init__.py                               -> .denoising, .memory, .setup
kandinsky6/__init__.py                             -> .decoding, .denoising, .image_encoding, .latent_preparation
kandinsky6_sr/__init__.py                          -> （无 import）
lingbot_video_moe/__init__.py                      -> .denoising, .image_conditioning, .refiner_stages, .text_encoding
lingbot_world/__init__.py                          -> lazy: .lingbot_world_causal_denoising
llada_image/__init__.py                            -> （无 import）
ltx_2/__init__.py                                  -> .decoding_av, .denoising, .denoising_av, .duration,
                                                       .latent_preparation_av, .text_connector, .upsampling
magi2/__init__.py                                  -> .decoding, .denoising, .encoding, .preparation
minimax_h3/__init__.py                             -> .stages.audio_encoding, .stages.comfyui_step,
                                                       .stages.decoding, .stages.denoising,
                                                       .stages.latent_preparation, .stages.text_encoding,
                                                       .stages.timestep_preparation, .stages.visual_encoding
minimax_h3/stages/__init__.py                      -> （无 import）
nomas/__init__.py                                  -> （无 import）
qwen_image_layered.py                              -> math, typing, numpy, torch,
                                                       diffusers.image_processor,
                                                       diffusers.utils.torch_utils,
                                                       sglang.multimodal_gen.runtime.distributed,
                                                       sglang.multimodal_gen.runtime.managers.forward_context,
                                                       sglang.multimodal_gen.runtime.managers.memory_managers.component_manager,
                                                       sglang.multimodal_gen.runtime.pipelines_core.diffusion_scheduler_utils,
                                                       sglang.multimodal_gen.runtime.pipelines_core.schedule_batch,
                                                       sglang.multimodal_gen.runtime.pipelines_core.stages.base,
                                                       sglang.multimodal_gen.runtime.server_args,
                                                       sglang.multimodal_gen.runtime.utils.logging_utils,
                                                       sglang.multimodal_gen.runtime.utils.precision,
                                                       sglang.multimodal_gen.runtime.utils.vision
sana_wm/__init__.py                                -> .base, .realtime_stage
sensenova_u1/__init__.py                           -> .stages
sensenova_u1/stages/__init__.py                    -> .generation
wan_animate_2/__init__.py                          -> .before_denoising, .denoising, .encoder_adapters
kernels/ops/layernorm/__init__.py                  -> sglang.kernels.registry, sglang.kernels.spec
configs/models/__init__.py                         -> configs.models.base, .dits.base,
                                                       .encoders.base, .vaes.base
```

补充：`minimax_h3/__init__.py` 导入 `.stages.*` 时会先执行 `minimax_h3/stages/__init__.py`；`sensenova_u1/__init__.py` 导入 `.stages` 时会先执行 `sensenova_u1/stages/__init__.py`。

---

## Tier 1 — 公开导入门面：调用方只需要记模型名和 stage 名

这一层是“货架”：用户或 pipeline 代码从这些 `__init__.py` 拿到 stage 类，不必知道内部文件怎么拆。

- `python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/hunyuan3d/__init__.py`（25 行）：把 Hunyuan3D 的 paint 和 shape 两组 stage 汇总成好记的名字。设计点：用绝对包路径导入并显式写 `__all__`，公开 API 边界清楚，但导入这个包会连带加载 paint/shape。
- `.../hunyuan_image3/__init__.py`（6 行）：暴露 HunyuanImage3 的 AR stage 和 decoding stage。设计点：用相对导入，包内文件移动时不用改长路径。
- `.../joy_echo/__init__.py`（24 行）：汇总 JoyEcho 的去噪、记忆库、AV 解码和 setup stage。设计点：连 `PairedAudioVideoMemoryBank` 也作为公开名字导出，希望调用方只依赖包入口。
- `.../kandinsky6/__init__.py`（16 行）：暴露 Kandinsky6 的音频/视频解码、去噪、图像编码、latent 准备 stage。设计点：内部按生命周期拆文件，入口仍给调用方一个扁平 API。
- `.../lingbot_video_moe/__init__.py`（25 行）：暴露 LingBot-Video MoE 的 denoising、image conditioning、refiner、text encoding stage。设计点：显式列出每个 stage，避免 `import *` 把内部辅助名字漏出去。
- `.../lingbot_world/__init__.py`（17 行）：暴露 `LingBotWorldCausalDMDDenoisingStage`。设计点：用模块级 `__getattr__` 做 lazy import，只有真的访问这个 stage 时才导入 `lingbot_world_causal_denoising`。
- `.../ltx_2/__init__.py`（41 行）：汇总 LTX-2 的 AV 解码/去噪、时长、latent 准备、文本连接、上采样等 stage。设计点：文件较长但只做 re-export，依赖方向仍是“调用方 -> 包入口 -> 各生命周期模块”。
- `.../magi2/__init__.py`（30 行）：按 decoding、denoising、encoding、preparation 汇总 Magi2 stage。设计点：文件名与生命周期对齐，`__all__` 防止内部 helper 被当成公开 API。
- `.../minimax_h3/__init__.py`（23 行）：暴露 MiniMax H3 的音频/视觉编码、ComfyUI step、解码、去噪、latent/timestep/text 准备等 stage。设计点：它从嵌套 `stages` 子包导入，公开入口和内部生命周期目录刻意分开。
- `.../sana_wm/__init__.py`（33 行）：暴露 SANA-WM 的基础 stage、realtime stage 和几个辅助函数。设计点：`SanaWMRealtimeStage` 与普通离线 stage 同层导出，实时 WebSocket 路径和离线路径共用同一套 stage 词汇。
- `.../sensenova_u1/__init__.py`（6 行）：只暴露 `SenseNovaU1GenerationStage`。设计点：极薄的顶层入口，把细节压到 `.stages` 子包。
- `.../wan_animate_2/__init__.py`（22 行）：暴露 Wan-Animate-2 的 before-denoising、denoising、output 以及 image encoder/VAE adapter。设计点：adapter 也作为公开名字导出，方便调用方替换编码器/VAE 适配层。
- `python/sglang/multimodal_gen/configs/models/__init__.py`（8 行）：把 `ModelConfig`、`VAEConfig`、`DiTConfig`、`EncoderConfig` 四个配置基类汇总给用户。设计点：配置 API 被压成一个短入口，具体配置放在 `base`/`dits`/`encoders`/`vaes` 子模块里，避免调用方依赖深层路径。

列出本层文件：

```bash
printf '%s\n' \
  python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/{hunyuan3d,hunyuan_image3,joy_echo,kandinsky6,lingbot_video_moe,lingbot_world,ltx_2,magi2,minimax_h3,sana_wm,sensenova_u1,wan_animate_2}/__init__.py \
  python/sglang/multimodal_gen/configs/models/__init__.py
```

---

## Tier 2 — 内部装配与执行层：包边界负责轻量加载，stage 负责真正跑请求

Tier 1 把名字摆到货架上；Tier 2 承接这些名字，提供真正运行 stage 的装配代码和内部包边界。

- `.../model_specific_stages/__init__.py`（1 行）：只有一句 docstring，是模型专用 stage 的总包边界。设计点：故意不 import 子包，这样 `import model_specific_stages` 不会把所有模型重依赖都拉起来。
- `.../cosmos3_simulation/__init__.py`（1 行）：只有 license 注释，是 Cosmos3 模拟相关 stage 的占位包。设计点：空 `__init__` 让后续加 stage 时不用改父包导入。
- `.../kandinsky6_sr/__init__.py`（2 行）：声明这是 SR stage 包，并明确说“具体 stage 要显式导入以保持 config 导入轻量”。设计点：拒绝在 `__init__` 里 eager import，避免配置加载时连带加载重模型。
- `.../llada_image/__init__.py`（1 行）：只有 license，是 LLADA image 的包占位。设计点：当前不暴露 API，边界先留好。
- `.../nomas/__init__.py`（1 行）：同样只是 license 占位包。设计点：空包减少 import 副作用。
- `.../minimax_h3/stages/__init__.py`（2 行）：MiniMax H3 生命周期 stage 的内部目录边界。设计点：父包直接导入具体模块，所以这里不重复 re-export，避免两套 API。
- `.../sensenova_u1/stages/__init__.py`（6 行）：SenseNova-U1 内部 stage 包的汇总，把 `SenseNovaU1GenerationStage` 从 `.generation` 提上来。设计点：多一层 `stages` 包隔离实现，顶层 `sensenova_u1/__init__.py` 只做一次转发。
- `.../qwen_image_layered.py`（290 行，按抓取片段）：实现 `QwenImageLayeredBeforeDenoisingStage`。在 Qwen-Image-Layered 请求进入去噪前，它负责解析图片路径、准备文本/图像 caption、编码 prompt、打包 latent，并和 runtime 的 component manager/forward context 协作。设计点：它把 diffusers 里的一些 helper 复制进 stage 内，并显式用 `ComponentUse`、`set_forward_context` 控制组件 dtype 和前向上下文，让 stage 贴合 sglang 的显存/组件管理，而不是完全依赖 diffusers pipeline。

列出本层文件：

```bash
printf '%s\n' \
  python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/__init__.py \
  python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/cosmos3_simulation/__init__.py \
  python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/kandinsky6_sr/__init__.py \
  python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/llada_image/__init__.py \
  python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/nomas/__init__.py \
  python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/__init__.py \
  python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/sensenova_u1/stages/__init__.py \
  python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/qwen_image_layered.py
```

---

## Tier 3 — 无 I/O 的规格/注册核心：把“有哪些算子、用什么后端”写成清单

Tier 2 真正执行请求；Tier 3 则把执行前的规则和清单独立出来，让运行时按名字查实现，而不是在 import 时加载具体 kernel。

- `python/sglang/kernels/ops/layernorm/__init__.py`（177 行）：把很多 layernorm 相关算子注册到 `register_kernel`，包括 triton、JIT、TLX、CUTE_DSL 等后端，以及 CUDA/HIP/SM 能力要求。对用户的意义是：运行时可以按 `layernorm.*` 的逻辑名字找到对应实现，而不用在业务代码里写死后端。设计点：注册表只存 `target` 字符串和 `KernelSpec`，不在 import 时加载具体 kernel；因此它是无 I/O 的“清单/规则”核心，换后端或做 inventory 都不用改调用方。

列出本层文件：

```bash
ls python/sglang/kernels/ops/layernorm/__init__.py
```

---

## Tier 4 — 外部依赖：不是本库模块，但决定这些代码能跑在什么运行时上

这一层不是本库自己的模块，而是被 stage 和 kernel 代码依赖的外部库。

- `torch`：张量、模型、dtype、`Generator` 等基础运行时；`qwen_image_layered.py` 的编码、latent 打包都靠它。
- `numpy`：数组/图像相关的通用数值依赖，在 `qwen_image_layered.py` 中导入。
- `diffusers`：提供 `VaeImageProcessor`、`randn_tensor` 等扩散模型工具；`qwen_image_layered.py` 借它处理 VAE 图像和随机张量。
- Python 标准库 `math`、`typing`：数学计算和类型标注。

同库但不在抓取清单里的依赖，例如 `sglang.multimodal_gen.runtime.*` 和 `sglang.kernels.registry/spec`，不算外部库；它们是把 Tier 2 接到 sglang 运行时的内部服务。

列出外部依赖引用行：

```bash
grep -E '^(import|from) (math|typing|numpy|torch|diffusers)' \
  python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/qwen_image_layered.py
```

---

## 引擎点名

在抓取快照里，真正“请求来了就干活”的模块是：

1. `qwen_image_layered.py` — `QwenImageLayeredBeforeDenoisingStage` 是唯一完整实现 stage 生命周期的文件：它把 prompt/image 变成 latent，并调用 text encoder、VAE、scheduler。它算 engine，因为它不是简单 re-export，而是包含算法流程、组件使用声明和前向上下文。
2. `kernels/ops/layernorm/__init__.py` — 它不是算 kernel 本身，但它是 layernorm 算子选择的“电话簿/总开关”：运行时通过 op 名字找到 backend、target 和 capability。若把一次 kernel 调用看作请求，这个注册表就是分派引擎。

其他模型目录真正的 engine 在各自 `.paint`、`.shape`、`.denoising` 等 leaf stage 里；这些文件没有出现在本次抓取清单中，所以只能从依赖图看到它们被门面导入。

## 2. Open each module and find the data structure it bets on

## 1. 完整卡：`QwenImageLayeredBeforeDenoisingStage` —— 去噪前把多模态输入压成张量的那道工序

这是 Qwen-Image-Layered 在真正开始去噪前会创建的那道准备阶段。用户给一张参考图和一段提示词后，它负责把图变成图注/视觉条件，把文字送进 `tokenizer` 和 `text_encoder`，得到 `prompt_embeds` 与 `encoder_attention_mask`，并把分层 latent 的尺寸和打包规则定下来。它押注的数据结构是 `QwenImageLayeredBeforeDenoisingStage` 这个 `PipelineStage` 子类：一个长期存活的阶段对象，里面装着 `vae`、`text_encoder`、`tokenizer`、`processor`、`transformer`、`scheduler`，并向外产出后续去噪阶段直接消费的张量 batch。`VAE` 是把像素压成 latent（低维潜变量）的编解码器；`tokenizer` 把文字切成 token；`mask` 告诉后续层哪些 token 有效。

```python
# python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/qwen_image_layered.py:188-205
188         template = self.prompt_template_encode
189         drop_idx = self.prompt_template_encode_start_idx
190         txt = [template.format(e) for e in prompt]
191         txt_tokens = self.tokenizer(
192             txt,
193             padding=True,
194             return_tensors="pt",
195         ).to(device)
196         with set_forward_context(current_timestep=0, attn_metadata=None):
197             encoder_hidden_states = self.text_encoder(
198                 input_ids=txt_tokens.input_ids,
199                 attention_mask=txt_tokens.attention_mask,
200                 output_hidden_states=True,
201             )
202         hidden_states = encoder_hidden_states.hidden_states[-1]
203         split_hidden_states = self._extract_masked_hidden(
204             hidden_states, txt_tokens.attention_mask
205         )
```

这段就是该阶段的主路径：先把提示词套模板并 tokenize，再在 forward context 里调用 text encoder，最后只保留有效 token 的 hidden states 供后续补齐成 batch 张量。重点看 `qwen_image_layered.py` 的 `QwenImageLayeredBeforeDenoisingStage`，以及它依赖的 `stages/base.py`（`PipelineStage` 生命周期）和 `schedule_batch.py`（`Req` 请求批次）。

## 2. 其余模块总卡：包索引、延迟导入与 kernel 注册表，不驱动一次请求

剩下这些文件不持有请求级或调用级控制流。`hunyuan3d`、`hunyuan_image3`、`joy_echo`、`kandinsky6`、`lingbot_video_moe`、`ltx_2`、`magi2`、`minimax_h3`、`sana_wm`、`sensenova_u1`、`wan_animate_2` 等 `__init__.py` 只是把具体 stage 类重新导出，像目录页一样告诉你“这个模型有哪些阶段可 import”；`lingbot_world/__init__.py` 用 `__getattr__` 做延迟导入，仍然只是懒加载出口。`model_specific_stages`、`cosmos3_simulation`、`kandinsky6_sr`、`llada_image`、`minimax_h3/stages`、`nomas` 基本只有 docstring 或 license，没有执行逻辑。`kernels/ops/layernorm/__init__.py` 会在 import 时循环调用 `register_kernel`，但它只是把 `KernelSpec` 登记到 registry，属于内核清单/元数据，不处理用户请求；真正的 kernel 函数在别的模块。`configs/models/__init__.py` 只是把 `ModelConfig`、`VAEConfig`、`DiTConfig`、`EncoderConfig` 暴露成公共类型，也不驱动一次生成调用。

## 3. Trace one real request through the modules

## 先定主线：追踪一次 Qwen-Image-Layered 的 prompt 编码

本次爬取里，能完整闭合到“返回值”的热路径是：

`python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/qwen_image_layered.py`

下面简称 `qwen_image_layered.py`。

一次典型请求是：用户给一句 prompt，pipeline 在去噪前调用 `encode_prompt()`，把自然语言变成下游 denoiser 能吃的 `prompt_embeds` 和 `encoder_attention_mask`。这不是整个图生图库的全部，但它是每次生成都会走的公共段，所以作为主线。

说明：真正的 HTTP/PNG/JPEG bytes 出口在未提供的 server、decoding 模块里；本次切片能验证的最终产物是两个张量。下面不伪造没读到的代码。

---

## 请求跟踪

1. **第一次 import 把“文本编码工位”装进流水线**（`qwen_image_layered.py` L9-L22，tier: 0 模块导入）

   ```python
   from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
   from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
   from sglang.multimodal_gen.runtime.server_args import ServerArgs
   from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
   from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import ComponentUse
   from sglang.multimodal_gen.runtime.utils.precision import align_tensor_to_module_dtype
   ```

   这句话在说：Python 第一次 import 时执行模块顶层，准备好 `PipelineStage`、`Req`、`ServerArgs`、显存组件声明等依赖；此时还没处理请求，但后续请求会复用这个类。

2. **流水线把模型零件装到这一站**（`qwen_image_layered.py` L94-L116，tier: 1 stage 初始化）

   ```python
   class QwenImageLayeredBeforeDenoisingStage(PipelineStage):
       def __init__(self, vae, text_encoder, tokenizer, processor,
                    transformer, scheduler, vae_dtype, text_encoder_dtype):
           super().__init__()
           self.vae = vae.to(dtype=vae_dtype)
           self.text_encoder = text_encoder
           self.vae_scale_factor = 2 ** len(self.vae.temperal_downsample)
   ```

   这句话在说：stage 像装配线上的一个工位，初始化时握住 VAE、文本编码器、分词器、transformer、scheduler，并把 VAE 转成目标数值精度。

3. **请求开始前，先把要用的模型搬上 GPU**（`qwen_image_layered.py` L143-L158，tier: 1 组件管理）

   ```python
   def component_uses(self, server_args, stage_name=None):
       stage_name = self._component_stage_name(stage_name)
       return [
           ComponentUse(stage_name, "text_encoder", target_dtype=self.text_encoder_dtype),
           ComponentUse(stage_name, "vae", target_dtype=self.vae_dtype),
       ]
   ```

   这句话在说：真正跑 stage 前，显存管理器会读这份声明，知道要把 `text_encoder` 和 `vae` 以什么精度准备好；这是请求进入模型计算前的资源边界。

4. **用户的 prompt 进入文本编码入口**（`qwen_image_layered.py` L259-L285，tier: 1 stage API）

   ```python
   def encode_prompt(self, prompt, device=None, num_images_per_prompt=1,
                     prompt_embeds=None, prompt_embeds_mask=None,
                     max_sequence_length=1024):
       prompt = [prompt] if isinstance(prompt, str) else prompt
       if prompt_embeds is None:
           prompt_embeds, prompt_embeds_mask = self._get_qwen_prompt_embeds(prompt, device)
   ```

   这句话在说：入口先把单条字符串统一成 list，方便 batch 处理；如果调用方没有预先给 embedding，就走真正的文本编码。

5. **先决定用哪种数字精度**（`qwen_image_layered.py` L27-L49，tier: 2 精度工具）

   ```python
   def _resolve_text_encoder_dtype(text_encoder, fallback=torch.bfloat16):
       module_dtype = getattr(text_encoder, "dtype", None)
       if isinstance(module_dtype, torch.dtype):
           return module_dtype
       for tensor_source in ("parameters", "buffers"):
           tensors = getattr(text_encoder, tensor_source, None)
           ...
       return fallback
   ```

   这句话在说：`dtype` 是张量里每个数字的存储精度；这里优先跟随文本编码器自己的精度，避免“编码器是 bf16、输入却是 fp32”造成额外搬运或报错。

6. **prompt 套上聊天模板，再切成 token**（`qwen_image_layered.py` L205-L212，tier: 2 tokenizer）

   ```python
   template = self.prompt_template_encode
   drop_idx = self.prompt_template_encode_start_idx
   txt = [template.format(e) for e in prompt]
   txt_tokens = self.tokenizer(
       txt, padding=True, return_tensors="pt"
   ).to(device)
   ```

   这句话在说：tokenizer 是分词器，把文字切成模型能读的“词片编号”；模板会加上 system/user 包装，`drop_idx=34` 表示后面要丢掉这些模板前缀 token。

7. **文本模型把 token 变成带语义的向量**（`qwen_image_layered.py` L213-L219，tier: 2 text encoder）

   ```python
   with set_forward_context(current_timestep=0, attn_metadata=None):
       encoder_hidden_states = self.text_encoder(
           input_ids=txt_tokens.input_ids,
           attention_mask=txt_tokens.attention_mask,
           output_hidden_states=True,
       )
   hidden_states = encoder_hidden_states.hidden_states[-1]
   ```

   这句话在说：这里跨进模型引擎；`set_forward_context` 告诉底层 attention kernel 现在是文本前向，不是扩散去噪的某个时间步；最后一层 hidden state 就是 prompt 的语义向量。

8. **把变长 prompt 拆成“有效词”，并丢掉模板前缀**（`qwen_image_layered.py` L161-L167、L223，tier: 2 张量整理）

   ```python
   def _extract_masked_hidden(self, hidden_states, mask):
       bool_mask = mask.bool()
       valid_lengths = bool_mask.sum(dim=1)
       selected = hidden_states[bool_mask]
       return torch.split(selected, valid_lengths.tolist(), dim=0)
   ...
   split_hidden_states = [e[drop_idx:] for e in split_hidden_states]
   ```

   这句话在说：attention mask 标记哪些 token 是真的、哪些是 padding；这里按真实长度拆开，再切掉模板前缀，只留下用户 prompt 的表示。

9. **把长短不一的向量补成整齐的矩形 batch**（`qwen_image_layered.py` L228-L244，tier: 2 张量整理）

   ```python
   max_seq_len = max([e.size(0) for e in split_hidden_states])
   prompt_embeds = torch.stack([
       torch.cat([u, u.new_zeros(max_seq_len - u.size(0), u.size(1))])
       for u in split_hidden_states
   ])
   encoder_attention_mask = torch.stack([
       torch.cat([u, u.new_zeros(max_seq_len - u.size(0))])
       for u in attn_mask_list
   ])
   return prompt_embeds, encoder_attention_mask
   ```

   这句话在说：GPU 喜欢规整的张量，所以短 prompt 用 0 补齐到 batch 内最长长度；mask 里 1 表示真实 token，0 表示补出来的空位。

10. **超长 prompt 被截断，最终值交给下游去噪器**（`qwen_image_layered.py` L287-L290，tier: 1 stage 出口）

    ```python
    prompt_embeds = prompt_embeds[:, :max_sequence_length]
    prompt_embeds_mask = prompt_embeds_mask[:, :max_sequence_length]
    _, seq_len, _ = prompt_embeds.shape
    ```

    这句话在说：默认最多保留 1024 个 token，超过的语义会被丢掉，避免显存和计算无界增长；本次切片到此结束，出口变量就是下游 denoiser 要的 `prompt_embeds` 和 `prompt_embeds_mask`。

---

## 三个以上变体请求

- **调用方已经提供 `prompt_embeds` 的缓存请求**  
  第 4 步的 `if prompt_embeds is None` 为假，直接跳过第 5-9 步，只保留第 10 步的截断。为什么：上游可能已经编码过，或者要做 prompt weighting，不想重复跑文本模型。

- **batch 里有多条长短不一的 prompt**  
  第 6 步 `padding=True` 先做 token 级补齐；第 8 步按 mask 拆回真实长度；第 9 步再补成矩形 batch。为什么：tokenizer 和 GPU 都需要规整张量，而 mask 负责告诉下游哪些位置是填充。

- **prompt 超过 `max_sequence_length`**  
  第 10 步把 embedding 和 mask 都切到 1024。为什么：模型上下文和显存有上限，超出部分不参与生成；这是“截断”而不是“报错”。

- **图像自动标注 / caption 请求**  
  走 `get_image_caption()` 时，第 7 步从 `text_encoder(...)` 变成 `text_encoder.generate(...)`，第 8-9 步不再需要，返回值是字符串而不是 embedding。为什么：这是自回归生成文本，不是提取文本向量。

- **调用方没有提供 mask**  
  `_seq_lens_from_optional_mask()` 会把缺失 mask 当成全 1，所有 token 都算有效；这会影响第 8 步按长度拆分的边界。为什么：有些上游只关心 embedding，不传 mask，代码用“全有效”做保守默认。

---

## 为什么没选 layernorm 的 kernel 注册作为主线

`python/sglang/kernels/ops/layernorm/__init__.py` 做的是把各种 RMSNorm/LayerNorm kernel 注册进 inventory。它很重要，但它是模型内部的低层零件，不是一次用户请求的端到端路径。真实请求会在第 7 步 `text_encoder` 前向内部间接触发这些 norm kernel；那是另一个层级的故事。`configs/models/__init__.py` 也只是导出配置类，同样不是请求主干。
