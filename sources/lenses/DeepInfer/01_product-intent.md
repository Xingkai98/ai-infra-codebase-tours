# 产品意图 — DeepInfer

_从代码反推的产品故事。_


## 卖点

> 它就是为 ChatGPT 提供服务的那款软件，但这个开源版本只是一个仅支持单一特定模型 DeepSeek-V4.1 的批处理运行器：你给它一个问题文件和一簇显卡，它就会写出原始答案文件，而不是驱动一个具备请求路由和共享答案缓存的实时聊天服务。

## 痛点

> 截止日期前的凌晨两点，一位生物学研究生只需要为她的论文拿到一个确切的数字——一个新 AI 模型在一场 198 道题的理科考试中得分如何——于是她把每道题逐一粘贴到聊天窗口里，把每个答案复制到电子表格的一列中，直到日出时分才发现有十一条回复在句子中途被截断，她的统计也错了。她真正的竞争对手不是另一个工具：而是 Ctrl-C、Ctrl-V，以及早饭前必须重做的十二行。

## 它的定位

### 它放弃了什么

- 它放弃了通用服务器用来吸引大量用户的广泛模型库。
- 它放弃了一条命令即可安装的方式，因为 README 要求精确的编译器、Python、CUDA 或 CANN，以及源码构建。
- 它放弃了完整的在线服务栈，因为 KV 缓存、分离和负载均衡明确不在包含范围内。
- 它放弃了跨多种加速器品牌的轻松可移植性，因为它只支持 NVIDIA SM100 和 Ascend 950。
- 它放弃了大型插件与贡献者生态的安全性，因为代码是针对 DeepSeek 自己的模型调优的。

### 它换来了什么

- 它获得了针对 DeepSeek-V4.1-Flash 调优的内核与调度，而不是必须适用于所有模型的通用路径。
- 它获得了来自 DeepSeek 自身服务的生产特性，例如 MTP 推测、EPLB、批次不变推理、确定性采样和结构化输出。
- 它获得了一个小型、开放的 Apache-2.0 代码库，团队可以阅读、分叉，并针对自己的硬件进行编译。
- 它获得了在同一个项目中同时运行于 NVIDIA SM100 和华为 Ascend 950 的能力。
- 它获得了清晰的离线评估脚本，并带有 AIME、GPQA 和 HLE 的 Pass@1 参考数值。

### 为什么现有厂商无法照搬这一点

vLLM 和 SGLang 通过成为几乎任何模型在几乎任何芯片上运行的默认选择而成长，因此把某一个 DeepSeek 检查点作为主要产品，会让它们的大多数用户和贡献者流失。TensorRT-LLM 通过销售跨许多模型的 NVIDIA 专属编译性能而成长，因此它无法在不削弱这一承诺的情况下增加 Ascend 支持或发布单一模型的 Apache 栈。它们可以把 DeepSeek 内核作为一个选项加入，但不能放弃其广泛的模型库、简单安装和完整服务器，否则就会蚕食为其提供资金的采用引擎。

```mermaid
flowchart LR
  A["Many models"] --> B["Wide adoption"]
  B --> C["Cannot specialize"]
  C --> D["One model focus"]
```

### 横向对比

**维度**

- **模型广度**：无需自己修改代码即可运行多少种不同的模型家族。
- **芯片支持**：无需编写自己的硬件后端即可在哪些加速器品牌上运行。
- **完整服务器**：是否提供完整多用户服务所需的一切，而不仅仅是离线批处理推理。
- **安装工作量**：从一条命令到自定义源码构建，获得可用安装需要多少工作。

| 产品 | 模型广度 | 芯片支持 | 完整服务器 | 安装工作量 |
| --- | --- | --- | --- | --- |
| **DeepInfer** | **一个模型**。README 仅列出 DeepSeek-V4.1-Flash 为支持模型，因此其他模型家族需要改动代码。 | **两个品牌**。构建通过 DEEPINFER_ACCELERATOR 设置支持 NVIDIA SM100 GPU 和华为 Ascend 950 NPU。 | **否**。README 说明完整服务仍需要 KV 缓存系统、prefill 与 decode 分离以及负载均衡，而这些均未包含。 | **源码构建**。你必须安装 GCC 13、Python 3.12、CUDA 13 或 CANN 9.2，然后运行 build.sh，离线推理才能工作。 |
| **vLLM** | **许多模型**。vLLM 被设计为通用模型服务器，其模型注册表覆盖许多架构，而不是一个固定检查点。 | **许多品牌**。vLLM 具有面向 NVIDIA、AMD 和其他加速器的后端，因此用户不会被锁定在两个品牌上。 | **是**。vLLM 提供一个兼容 OpenAI 的服务器，带有分页注意力和连续批处理，用于多用户服务。 | **Pip 安装**。大多数用户通过 pip 安装 vLLM 并启动服务器，无需编译自定义扩展。 |
| **SGLang** | **许多模型**。SGLang 支持广泛的语言和多模态模型，而不是一个 DeepSeek 检查点。 | **许多品牌**。SGLang 记录了 NVIDIA 之外的后端，包括 AMD，因此它不绑定于单一芯片品牌。 | **是**。SGLang 包含一个服务运行时，带有自己的调度器和兼容 OpenAI 的 API，用于在线流量。 | **Pip 安装**。SGLang 通常通过 pip 或 Docker 安装，并作为服务器启动，无需构建自定义 C++ 扩展。 |
| **TensorRT-LLM** | **许多模型**。TensorRT-LLM 支持许多模型家族，但每个模型在服务前都会被构建进一个编译后的引擎。 | **仅 NVIDIA**。TensorRT-LLM 围绕 NVIDIA TensorRT 和 CUDA 构建，因此无法在 Ascend 或其他加速器品牌上运行。 | **部分**。TensorRT-LLM 提供优化的引擎执行和 Triton 后端，但完整服务仍需要周边服务组件。 | **引擎编译**。你通常先安装软件包，然后针对你的确切模型和 GPU 转换并构建 TensorRT 引擎。 |
| **Hugging Face TGI** | **许多模型**。TGI 是一个通用文本生成服务器，支持许多 Hugging Face 模型架构。 | **许多品牌**。TGI 提供面向 NVIDIA、AMD、Intel 和其他加速器的后端，而不是单一供应商。 | **是**。TGI 包含 HTTP 服务器、连续批处理和 token 流式传输，用于在线推理。 | **Docker**。TGI 通常从预构建的 Docker 镜像或已安装的软件包启动，而不是自定义源码构建。 |
## 隐藏在代码中

### 未宣传的视觉-语言推理
_deepinfer/model_executor/models/deepseek_vl.py, deepinfer/model_executor/models/vision_encoder/vl_aligner.py, deepinfer/multimodal_tokens.py, eval/hle/bench.py 图像路径_

引擎已经为图像条件推理而构建，尽管 README 只列出了 DeepSeek-V4.1-Flash，且没有多模态功能。这是在押注视觉推理会成为一等评估和服务工作负载，而不是附属品。

### 固定共享内存多模态池
_deepinfer/shared_memory.py SharedTorchMemoryPool; envs.DEEPINFER_USE_MULTIMODAL_POOL, DEEPINFER_MULTIMODAL_POOL_SIZE_GB_

他们构建了自定义的固定共享内存分配器，而不是为图像张量依赖通用的 torch 多进程处理。这是在押注 CPU 预处理和 GPU 推理将充分解耦，以至于跨进程零拷贝很重要。

### Engram n-gram 记忆嵌入
_deepinfer/model_executor/model_metadata_utils.py engram_cfg; v4_modules/engram.py EngramRuntime, CompressedTokenizer, NgramHashMapping_

Engram 表和分词器压缩已接入模型，但未出现在功能列表中。它预示着未来的记忆/检索或压缩令牌架构，而不仅仅是更快的解码。

### 运行时性能分析 HTTP 服务器
_requirements-dev.txt fastapi/uvicorn; deepinfer/engine/profile_server.py; envs.DEEPINFER_PROFILE_HTTP_ENABLE, DEEPINFER_PROFILE_HTTP_PORT_BASE_

随附了一个用于运行时内省的性能分析 HTTP 服务器，而不是产品 API。它押注于生产性能调试是持续且远程的，而不是一次性的本地基准测试。

### 触发器绑定的语法解码
_deepinfer/sampling_params.py so_args trigger_token_ids/bound_token_id; envs.DEEPINFER_XGRAMMAR_*_

语法约束只能在触发序列之后启用，并绑定到一个 token id。这是隐藏在结构化输出标志背后的智能体/工具调用管道，而不仅仅是 JSON 模式。

### CUDA 图事件性能分析器
_deepinfer/timer.py CUDAGraphTimer; csrc/graph_timer; envs.DEEPINFER_DECODE_PERF_CACHE_DIR/TTL_SEC_

他们用乒乓事件对捕获的 CUDA 图内部内核进行插桩。这是在押注图重放是默认的服务路径，且不能为此牺牲每个内核的可见性。

### Top-k logprob 不确定性输出
_deepinfer/sampling_params.py top_logprobs; deepinfer/sequence.py SampledInfo.sum_smaller_probs; envs.DEEPINFER_COMPUTE_SUM_SMALLER_PROBS_

采样器可以返回 top-k 和聚合尾部概率，从而支持置信度和不确定性评分。它指向基于模型不确定性做出的验证和路由决策，而不仅仅是文本。
## 有意缺失

### 无在线服务 API
_README 说明“开源版本提供离线推理”；只有 examples/offline_inference.py，没有 api_server/routes；fastapi 仅出现在 profile_server 中_

使该版本保持为引擎而非服务，因此 DeepSeek 避免负责认证、配额和 HTTP 兼容性。风险：每个采用者都必须先构建服务层，基准数字才能成为产品。

### 无认证或多租户
_无用户/租户/认证中间件或服务 API 密钥配置；EVAL_JUDGE_API_KEY/DEEPSEEK_API_KEY 仅用于评估裁判_

假定使用受信任的内部集群和单一工作负载所有者，从而避免多租户隔离工作。风险：没有独立网关时，无法安全地将引擎暴露给外部客户。

### 无 LoRA 适配器支持
_ModelRegistry._MODELS 只映射 DeepseekV41ForCausalLM；ModelConfig load_format 仅支持 auto/dummy；无 adapter/LoRA 模块_

针对一个 DeepSeek 检查点系列优化每个内核，而不是承担适配器分发开销。风险：微调过或客户特定的模型需要单独构建，限制了平台采用。

### 无分离式 prefill/decode
_README 明确列出 VE/Prefill/Decode 分离不在包含范围内；envs 中没有分离配置或传输服务_

交付计算引擎，同时将集群编排留给 DeepSeek 的内部平台。风险：捆绑分离功能的竞争对手为运维人员提供了更短的生产路径。

### 无 DP 副本负载均衡器
_README 列出跨数据并行副本的负载均衡不在包含范围内；ParallelConfig 计算 rank，但没有 router/balancer_

避免在开源版本中负责有状态路由器和故障处理。风险：用户必须构建或购买 DP 感知网关才能使用多副本服务。

### 无指标仪表盘
_仅 profile_server.py 用于运行时性能分析；requirements 中没有 prometheus_client/metrics 端点/仪表盘_

将可观测性保持为内部性能分析关注点，而不是产品界面。风险：运维人员缺少现成的 SLO 仪表盘，必须集成自己的指标栈。