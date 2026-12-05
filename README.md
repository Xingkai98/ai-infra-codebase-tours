# AI Infra 推理框架源码巡览

> 10 个推理框架的源码教材：**87 章架构巡览 + 100 篇多维解读**，共 198 个静态页面。

**在线浏览：<https://Xingkai98.github.io/ai-infra-codebase-tours/>**

## 覆盖框架

| 框架 | 架构章 | 多维 lens | 上游源码 |
|---|---:|---:|---|
| vLLM | 10 | 10 | [vllm-project/vllm](https://github.com/vllm-project/vllm) @ `d9c1672` |
| SGLang | 10 | 10 | [sgl-project/sglang](https://github.com/sgl-project/sglang) @ `0d311f2` |
| TensorRT-LLM | 10 | 10 | [NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) @ `20046a0b` |
| TGI | 8 | 10 | [huggingface/text-generation-inference](https://github.com/huggingface/text-generation-inference) @ `b4adbf2` |
| llama.cpp | 8 | 11 | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) @ `786da85` |
| Ollama | 8 | 11 | [ollama/ollama](https://github.com/ollama/ollama) @ `d227b7e` |
| LMDeploy | 8 | 10 | [InternLM/lmdeploy](https://github.com/InternLM/lmdeploy) @ `3d6f0bb` |
| Triton-Server | 8 | 10 | [triton-inference-server/server](https://github.com/triton-inference-server/server) @ `5e29eea` |
| DeepInfer | 8 | 10 | [deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer) @ `a679bb8` |
| PyTorch | 9 | 8 | [pytorch/pytorch](https://github.com/pytorch/pytorch) @ `7bc2572` |

## 站点结构

- `docs/`：构建好的 HTML 站点，GitHub Pages 从这里发布。
- `sources/architecture/<框架>/`：架构巡览 Markdown（`README.md` + `index.md` + 章节）。
- `sources/lenses/<框架>/`：多维解读 Markdown（产品意图、Git 历史、接口、后端、异步等）。

每个框架的 HTML 目录页底部有「多维解读」入口；总览页是 `docs/index.html`。

## 多维解读包含什么

产品意图、Git 历史、接口、后端、异步队列/任务/事件、库与框架结构、数据/ML Pipeline、基础设施、测试与 Trace、目录结构；前端只覆盖 Ollama / llama.cpp。

## 怎么生成的

本项目使用 **[Crack Any Codebase with AI](https://github.com/zachary62/Crack-Any-Codebase-with-AI)** 的方法、工作流与 skill 生成：

- **架构巡览**：ch03 的 codebase-tour / `CODEBASE-TOUR.md` skill，每仓 8–10 章。
- **产品意图、Git 历史、接口、后端**：ch05 / ch06 / ch08 / ch10 的 deterministic workflow。
- **异步、库结构、ML pipeline、基础设施、测试、目录结构、前端**：ch11–ch17 的 prompts，由通用 runner 按 lens 选文件、填 `{codebase}` 后调用。
- **模型**：`deepseek-flash`（全部生成与翻译）。
- **仓库快照**：2026-11-29；每篇 `README.md` / 源码表记录了对应 commit。

生成后做了中文化、章节完整性校验、HTML/Obsidian 链接校验；架构巡览另做过一轮独立正确性审阅与实质修复（审阅/修复记录不随站点发布）。

## 说明与局限

- **TensorRT-LLM 的 Git 历史**基于最近 3,000 个 commit（2026-08–2026-11）；完整 11,718 个 commit 解析时 OOM，文档内有显式说明，不代表项目全史。
- **PyTorch 的 Git 历史**基于窗口化浅历史（完整历史过大，解析会 OOM）；具体窗口范围写在对应文档顶部。
- **PyTorch 是库/框架而非 Web 后端**：ch08 interfaces（路由菜单）和 ch10 backend（六层 Web 后端）不适用，未生成；接口/架构由 ch13 库结构与 ch03 架构巡览覆盖。
- **schema**：推理框架没有数据库 schema，跳过。
- **ch09 architecture**：与已有 ch03 架构巡览重复，跳过。
- **ch18 ship**：需要具体 bug/ticket，不是仓库级 lens，跳过。
- **前端**：只覆盖有 app/ui 的 Ollama 和 llama.cpp。
- 内容由 AI 生成，可能存在错误；代码引用以对应 commit 为准，关键结论请对照源码。

## 本地预览

```bash
python3 -m http.server 8000 -d docs
# open http://localhost:8000/
```

## 致谢

- [Crack Any Codebase with AI](https://github.com/zachary62/Crack-Any-Codebase-with-AI)：方法论、workflow、prompts 与 skill。
- 上游仓库：[vLLM](https://github.com/vllm-project/vllm)、[SGLang](https://github.com/sgl-project/sglang)、[TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)、[TGI](https://github.com/huggingface/text-generation-inference)、[llama.cpp](https://github.com/ggml-org/llama.cpp)、[Ollama](https://github.com/ollama/ollama)、[LMDeploy](https://github.com/InternLM/lmdeploy)、[Triton Server](https://github.com/triton-inference-server/server)、[DeepInfer](https://github.com/deepseek-ai/DeepInfer)、[PyTorch](https://github.com/pytorch/pytorch)。

本站内容由 AI 生成，供学习参考；上游代码与文档版权归各自项目。
