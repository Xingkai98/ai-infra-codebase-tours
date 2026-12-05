# sglang

_Lens: beginner-tutorial_

这个代码库是 SGLang 的模型推理与服务运行时，涵盖启动参数、OpenAI/HTTP 入口、张量并行执行、注意力后端、KV 缓存与权重加载。它把外部请求转换为内部批处理，再在多 GPU/多进程环境中高效完成预填充、解码与采样。

## Architecture

```mermaid
flowchart TD
    A0["ServerArgs"]
    A1["ModelRegistry"]
    A2["EngineBase"]
    A3["OpenAIServingBase"]
    A4["ForwardMode"]
    A5["BaseRunner"]
    A6["AttentionBackend"]
    A7["TpModelWorker"]
    A8["RadixCache"]
    A9["BaseTokenToKVPoolAllocator"]
    A0 -- "配置并初始化" --> A7
    A1 -- "提供模型实现类" --> A7
    A2 -- "调度生成与权重更新" --> A7
    A3 -- "转换并分派请求" --> A2
    A7 -- "通过模型运行器驱动前向" --> A5
    A5 -- "按阶段分派执行" --> A4
    A5 -- "初始化并调用注意力后端" --> A6
    A7 -- "持有并使用 KV 槽位分配器" --> A9
    A2 -- "刷新和释放缓存" --> A8
    A8 -- "分配和释放 KV 槽位" --> A9
```

## Chapters

- [ServerArgs](01_serverargs.md)
- [ModelRegistry](02_modelregistry.md)
- [EngineBase](03_enginebase.md)
- [OpenAIServingBase](04_openaiservingbase.md)
- [ForwardMode](05_forwardmode.md)
- [BaseRunner](06_baserunner.md)
- [AttentionBackend](07_attentionbackend.md)
- [TpModelWorker](08_tpmodelworker.md)
- [RadixCache](09_radixcache.md)
- [BaseTokenToKVPoolAllocator](10_basetokentokvpoolallocator.md)

## 源码地图（本次实际读取）

- python/sglang/srt/server_args.py — 定义服务启动参数与运行时配置。
- python/sglang/srt/entrypoints/EngineBase.py — 引擎抽象基类，定义统一生成接口。
- python/sglang/srt/entrypoints/http_server_engine.py — HTTP 引擎接口封装（待核）。
- python/sglang/srt/entrypoints/openai/serving_base.py — OpenAI 服务基类，封装通用处理流程。
- python/sglang/srt/entrypoints/openai/serving_completions.py — 实现 OpenAI 文本补全接口。
- python/sglang/srt/managers/tp_worker.py — 张量并行模型 worker 执行封装。
- python/sglang/srt/model_executor/forward_mode.py — 定义前向模式枚举与判断逻辑。
- python/sglang/srt/model_executor/runner/base_runner.py — 模型运行器抽象基类。
- python/sglang/srt/model_executor/runner/eager_runner.py — Eager 模式模型运行器。
- python/sglang/srt/models/registry.py — 模型架构与实现类注册表。
- python/sglang/srt/models/llama.py — LLaMA 模型结构实现。
- python/sglang/srt/layers/attention/base_attn_backend.py — 注意力后端抽象基类。
- python/sglang/srt/layers/attention/flashinfer_mla_backend.py — FlashInfer MLA 注意力后端。
- python/sglang/srt/layers/sampler.py — 根据 logits 进行 token 采样。
- python/sglang/srt/mem_cache/radix_cache.py — 基数树前缀缓存实现。
- python/sglang/srt/mem_cache/allocator/base.py — 内存分配器抽象基类。
- python/sglang/srt/mem_cache/allocator/token.py — Token 级内存分配器。
- python/sglang/srt/model_loader/auto_loader.py — 自动选择并加载模型权重。

## 如何继续读这个仓库

- 先按上面的章节顺序读，每章末尾的「面试视角」用来自测。
- 遇到 `path:line` 就打开对应源码，对照教材里的数据流。
- 用 `rg '<symbol>'` 追一个符号的调用链，比从头读目录更快。
- 想深入某个子系统时，从 index 的架构图挑节点，再回到该章。
