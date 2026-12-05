# 数据与 ML Pipeline — vLLM

> Lens：`ch14-ml-pipelines` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：22 个（vllm/model_executor/layers/quantization/kv_cache.py, vllm/model_executor/model_loader/weight_cache/__init__.py, vllm/model_executor/model_loader/weight_cache/artifact_store.py, vllm/model_executor/model_loader/weight_cache/daemon.py, vllm/model_executor/model_loader/weight_cache/ipc_backends/__init__.py, vllm/model_executor/model_loader/weight_cache/ipc_backends/base.py, vllm/model_executor/model_loader/weight_cache/ipc_backends/memfd_storage.py, vllm/model_executor/model_loader/weight_cache/ipc_backends/serial_utils.py…）

## 1. Ask the LLM to map the six stages

> 先定位：这组源码不是 `prompt → token` 的推理主链，而是 vLLM 的**权重缓存/零拷贝加载支线**。产品上的最终输出是生成的 token；但这里代码走到的“最终输出”是 engine 里一个已映射好权重、可被 `forward()` 调用的 `nn.Module`。真正的 encoder/decoder/head 前向不在这些文件里，所以下表全是 `GLUE`，没有 `THE NEURAL NET` 行。

**侧边（不在流程里）**：训练好的 checkpoint（`safetensors` 分片）是这条支线的原料。它被 daemon 读取、后处理、共享；它本身不是模型执行阶段。

`M` = 唯一 tensor storage 数；`K` = 导出后的共享 entry/FD 数，通常 `K ≤ M`，因为 `vmm_ipc` 会把多个 storage 打包进一个 VMM allocation。

| # | Stage | In → Out | Net or glue | What the team picked |
|---|---|---|---|---|
| 1 | 输入加载与指纹 | `safetensors shard bytes → {name: Tensor[shape_i]} + WeightCacheKey` | `GLUE` | 用 safetensors header 内容 hash + 量化/RoPE/并行配置做 `WeightCacheKey`，而不是只按模型路径判断缓存能否复用。 |
| 2 | 权重后处理（preprocessing） | `Tensor[shape_i] + q/k/v/prob_scale: Tensor[()] → Tensor[shape_i] + _k_scale_float: float + _k_scale_cpu: Tensor[()]` | `GLUE` | 在 daemon 里跑 `process_weights_after_loading`，把 fp8 KV-cache scale 等一次性算好；不是每个 engine 启动时再算。 |
| 3 | 收集与清单 | `N names → M unique tensors + aliases: dict[str,str] + kinds: dict[str,"param"|"buffer"]` | `GLUE` | 用 `named_parameters(remove_duplicate=False)` 保留 tied weights 的 alias，而不是把 `lm_head`/`embed_tokens` 这类共享张量静默丢成两份。 |
| 4 | 存储物化与导出 | `M storages → K StorageEntry`（CUDA IPC args / `VmmStorage(fd,size,offset)` / `MemfdStorageEntry(fd,nbytes)`） | `GLUE` | 后端可插拔：`torch_ipc` 走 CUDA IPC，`vmm_ipc` 把多个 storage 打包进 512B 对齐、最大 1GiB 的 VMM allocation 再传 POSIX FD；不是只支持一种共享方式。 |
| 5 | 本地 IPC 传输 | `WeightCacheState(manifest, storages, aliases, attrs, backend, gpu_uuid) → pickle payload + K FDs over AF_UNIX` | `GLUE` | engine 通过同用户私有 Unix socket 发 `get_state`，用 `SCM_RIGHTS` 传 FD，并检查 socket/目录 owner 和权限；不是走 TCP 或把权重整体序列化。 |
| 6 | 重建与建模型 | `K StorageEntry + device_index → M local storages → dict[str, Tensor] → nn.Module` | `GLUE` | engine 端用 `rebuild_cuda_tensor`/`mmap`/import FD 零拷贝重建，再用 `build_model_from_processed_weights` 在 meta device 上建模型；不是先分配再 `load_state_dict` 拷贝。 |

### 六阶段 checklist：有与没有

| Checklist stage | 本切片是否有 | 说明 |
|---|---|---|
| 1. Input loading | 部分有 | 这里的“输入”是 checkpoint 分片，不是用户 prompt/图片/音频。 |
| 2. Preprocessing | 有，但方向不同 | `process_weights_after_loading` 处理的是权重和量化 scale，不是 prompt → token ids。 |
| 3. Encoder | 没有 | 不跑 `forward()`；只构建模型对象。 |
| 4. Decoder / head | 没有 | 同上，logits/head 不在本组文件里。 |
| 5. Tokenizer / label map | 没有 | 本组文件没有 tokenizer 或 label map。 |
| 6. Decoding strategy | 没有 | 没有 greedy/beam search/sampling 循环。 |

旁路还有两类 plumbing：`FlashInferWarmupCache` / `CompileArtifactWarmupCache` 缓存 autotune 表和编译产物；`WeightShardSeed` / `PeerModelLoader` 让第二个副本的 daemon 从第一个副本拉权重，而不是重新读盘。它们都不改变上面的主顺序。

## 2. Open each stage and read the code inside it

**Card 1（输入加载）：`vllm/model_executor/model_loader/weight_cache/ipc_loader.py` 通过 Unix socket 向同机 daemon 要 `get_state`，连接超时 5 秒、状态超时 300 秒，且默认回退磁盘。**  
用户看到的是模型启动，但这一槽真正收的输入是 `WeightCacheKey` 和 Unix socket 路径，输出是包含 `storages`/`manifest["tensors"]` 的 `WeightCacheState`，不是 token 或图片张量。它只接受 CUDA/ROCm、同用户私有 socket、非 EPLB 的本地 daemon；非 CUDA 平台、EPLB、target/draft 角色不符、符号链接或 group/world 可访问目录都会被拒绝（`protocol.py:91-97`、`protocol.py:105-106`、`protocol.py:179-189`）。连接超时是 5 秒、状态超时是 300 秒，daemon 不可用或 fingerprint mismatch 时默认 `fallback=True` 回磁盘加载（`ipc_loader.py:59-61`、`ipc_loader.py:105`、`ipc_loader.py:180-193`）。真正取状态时会发送 `{"cmd":"get_state","cache_key":...}`，校验 GPU UUID 和 backend，然后把 daemon 的 storage records 重建到当前 device（`ipc_loader.py:270-291`）。IPC 帧还有硬上限：单消息 `1<<34` 字节，文件描述符每批 128 个、最多 65536 个（`serial_utils.py:43-44`、`serial_utils.py:96-99`）。

**Card 2（preprocessing）：`vllm/model_executor/layers/quantization/kv_cache.py` 把 checkpoint 里的 KV/Q scale 从 `-1.0` 哨兵值整理成 attention 可直接读的标量。**  
对用户来说，这一层决定 FP8 KV cache 的量化/反量化尺度是否可信，否则输出可能悄悄掉精度。输入是 attention 层上的 `q_scale`/`k_scale`/`v_scale`/`prob_scale`，scale 必须是 `()` 或 `(1,)` 的标量；输出是 `_k_scale_float`、`_v_scale_float`、`_q_scale_float` 以及 CPU 侧 `_k_scale_cpu`/`_v_scale_cpu`，供 `Attention.forward()` 和 AITER fused kernel 使用。`KVCacheScaleParameter` 初始化成 `-1.0` 表示“checkpoint 没给”，`weight_loader` 对 `numel()!=1` 直接报错（`kv_cache.py:21-42`）。若 KV cache 没量化，k/v scale 强制 1.0；per-token-head 动态量化也写 1.0；只有 per-tensor FP8 才走真实 scale，fp8_fnuz 平台还会 `*2`（`kv_cache.py:99-104`、`kv_cache.py:111-133`、`kv_cache.py:135-138`）。`supports_pre_processed_weights=True` 是 weight-cache 管线能把 daemon 中已后处理权重直接映射给 engine 的契约（`kv_cache.py:57`、`kv_cache.py:78-88`）。共享前 `vmm_ipc.py` 还会把 GPU storage 打包成 512 字节对齐、单块默认上限 1 GiB 的 VMM allocation，但那是输运优化，不是模型精度变换（`vmm_ipc.py:154-162`）。

权重 scale 预处理之后，下一步要确认这些权重到底对应哪个 checkpoint、哪个并行分片；于是第 6 槽是 checkpoints。**Card 3（scaffold 第 6 槽：checkpoints）：`vllm/model_executor/model_loader/weight_cache/protocol.py` 和 `weight_cache/utils.py` 用 checkpoint 的 safetensors header 与并行布局生成 `WeightCacheKey`，不是只拿模型路径当缓存名。**  
用户重启 engine 时，系统必须确认 daemon 缓存的权重和当前要加载的模型、量化配置、TP/PP/DP 分片完全一致，否则会加载错分片。输入是模型目录里的 `*.safetensors` header（8 字节长度 + JSON，含 tensor 名/dtype/shape/offset）以及 `ModelConfig`/`ParallelConfig`/`CacheConfig`/`KernelConfig` 等配置，输出是一个 `WeightCacheKey` 指纹，用来向 daemon 请求对应 shard（`protocol.py:292-313`、`utils.py:117-160`）。`hash_checkpoint` 只哈希 safetensors header、不读权重字节，所以同一份权重放在不同目录也能产生相同 key；本地 safetensors 找不到时返回 `None` 回退到路径（`protocol.py:292-301`、`protocol.py:304-313`）。缓存键在 `process_weights_after_loading` 之前构建，因为后处理可能改写 `hf_config.quantization_config`；这就是 daemon 和 loader 必须共享同一个 `build_weight_cache_key` 的原因（`utils.py:123-129`、`ipc_loader.py:236-239`）。权重字节本身仍从 checkpoint/daemon 的 storage 来，`IpcModelLoader` 只重建 manifest 中的 tensor，不跑 `load_weights`（`ipc_loader.py:168-171`、`ipc_loader.py:221-229`）。

最后，如果 checkpoint 指纹不匹配或 daemon 不在线，系统需要一套可靠性策略决定等待、回退还是采用远端 seed；第 7 槽就是这套 fallback/seed 层。**Card 4（scaffold 第 7 槽：decoding strategy / 可靠性层）：`weight_cache/ipc_loader.py` 默认 `fallback=True`，daemon 不可用或指纹不匹配就退回磁盘加载，而不是让服务起不来。**  
这一层对用户的效果是“缓存是加速器，不是单点故障”：能零拷贝映射就用共享权重，不能就继续用磁盘加载，最多等 `state_timeout_s=300.0` 秒（`ipc_loader.py:59-61`、`ipc_loader.py:105`、`ipc_loader.py:180-193`）。输入是 daemon 返回的 `ok`/`mismatch`/`miss`/`error` 状态和 payload，输出是可直接构建的 `WeightCacheState` 或一次磁盘 fallback；`mismatch` 抛 `CacheConfigMismatchError`，`error` 抛 `WeightCacheUnavailableError`（`ipc_loader.py:274-282`）。D2D seed 也是 best-effort：`SeedTransport.adopt` 捕获 fetch/validate/install 失败只记 warning 并走本地路径（`transport.py:135-164`）；远程 listener 必须先有 shared token，未认证请求 10 秒 deadline（`transport.py:104-105`、`transport.py:45-50`）。warmup cache 也有硬阈值：compile bundle 上限 8 GiB，FlashInfer autotune 只在有 flashinfer 且 device capability 90 时跑（`warmup_cache/common.py:12`、`warmup_cache/flashinfer_autotune.py:73-77`）。这些不是 beam search 或温度采样；这个 pipeline 没有生成解码策略，只有加载/缓存失败时的可靠性决策。

**未建卡：encoder、decoder/head、tokenizer/label map。**  
这些源码只覆盖权重加载、KV-cache quant scale 后处理和 daemon 共享，不包含 tokenization、模型 forward、生成循环或 label map；`kv_cache.py` 只声明 attention 的 scale，不实现 `Attention.forward()`。因此第 3、4、5 槽在这个 pipeline 中不存在，不能硬套成“编码器/解码器”。

## 3. Trace one clip through the code

这份源码里没有音频、图像或用户 prompt；它处理的是**模型加载/权重缓存**这条 ML 基础设施管线。我选最常见的代表输入：一次 `get_state` 模型加载请求。它一开始只是一个小请求，随后在 socket 上变成原始字节帧，最后变成调用方拿到的 `nn.Module` 模型；用户真正发 prompt 要等模型装好之后。

| # | Step | 阶段 | What runs | Where |
|---|---|---|---|---|
| 1 | 引擎请求加载模型 | `input` | `IpcModelLoader.load_model(...)` 收到 `VllmConfig` 和 `ModelConfig`；这是“要装哪一版、哪个 rank 的模型”的控制面请求，不是用户输入。 | `vllm/model_executor/model_loader/weight_cache/ipc_loader.py:174` |
| 2 | 生成权重缓存取件码 | `preprocess` | `build_weight_cache_key(...)` 把 TP/PP/DP rank、量化配置等压成一个 `WeightCacheKey`；可以理解为“这个 GPU rank 该取哪一箱权重”的取件码。结果是 `1` 个 dataclass 值。 | `vllm/model_executor/model_loader/weight_cache/utils.py:117`，最终调用在 `:142` |
| 3 | 把请求写成 socket 字节 | `input` | `send_msg(conn, {"cmd": "get_state", "cache_key": cache_key})` 调 `encode_message`，用 pickle 把 dict + dataclass 变成 `payload: bytes`，再加 8 字节长度头；这里出现真正的 raw bytes。 | `.../ipc_loader.py:272`；`.../serial_utils.py:158` 和 `:102` |
| 4 | daemon 回包被读成结构 | `checkpoints` | `recv_msg(conn)` 先读长度、再反序列化，得到 `response` dict；里面有 `storages`（共享存储句柄清单）、`manifest`（张量名/形状/偏移）、`aliases`、`attrs`。 | `.../ipc_loader.py:273`；`.../serial_utils.py:167` |
| 5 | 按句柄重建本地存储 | `checkpoints` | `rebuild_entries(response["storages"], device_index)` 对每个 `StorageEntry` 调 `rebuild`，返回 `list[StorageRecord]`；CUDA 路径用 `rebuild_cuda_tensor` 把 IPC handle 变成当前进程可用的 storage。结果是 `N` 个 storage 记录。 | `.../ipc_loader.py:291`；`.../ipc_backends/base.py:39`；`.../ipc_backends/torch_ipc.py:37` |
| 6 | 切出每个张量的字节窗口 | `checkpoints` | `_rebuild_storages` 用 `record_bytes(record, storage["nbytes"])` 从大 storage 里切出 `(nbytes,)` 的 `uint8` 视图，再交给 `rebuild_tensors` 还原成 `dict[str, Tensor]`；张量形状回到模型参数/缓冲区形状。 | `.../ipc_loader.py:221`；`.../ipc_backends/base.py:33` |
| 7 | 把张量装回模型 | `decoder/head` | `_build_model` 调 `build_model_from_processed_weights(...)`，用 `tensors`、`manifest`、`aliases`、`attrs` 在 meta device 上装配 `nn.Module`；名字、形状、共享关系都恢复。 | `.../ipc_loader.py:202` 和 `:210` |
| 8 | 调用方拿到可服务模型 | `decoder/head` | `load_model` 返回 `model`，日志按 `len(state.manifest["tensors"])` 报告映射了多少张量；引擎后续用这个模型服务用户请求。 | `.../ipc_loader.py:194` 和 `:200` |

这段追踪说明，ML 推理系统并不是“用户输入一路喂进一个大函数”；至少在这段权重缓存管线里，控制面和数据面是分开的：先用很小的 `WeightCacheKey` 和 manifest 确认“要哪一箱权重”，再通过 IPC 句柄引用大块显存，避免把权重复制一遍。对产品来说，这意味着引擎重启或扩容时少读磁盘、少拷贝权重，启动更快；代价是协议、权限、版本指纹和生命周期管理都变成关键 plumbing。
