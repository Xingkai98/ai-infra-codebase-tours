# 后端 — TGI

_核心端点：`POST /v1/chat/completions`_

text-generation-inference 是一个 LLM 推理服务器，暴露一个兼容 OpenAI 的 `POST /v1/chat/completions` 端点，而分析显示其后端并未按传统的分层 Web 服务来组织。Route、middleware、handler、service 和 response 各自都有 0 个已分类文件，而 database 层有 176 个。这种不均衡的文件分布是此代码库请求处理布局的决定性架构事实。
## 流水线

```mermaid
flowchart LR
  R[Route<br/>0 files<br/>helper not captured]
  M[Middleware<br/>0 files<br/>helper not captured]
  H[Handler<br/>0 files<br/>helper not captured]
  S[Service<br/>0 files<br/>helper not captured]
  D[Database<br/>176 files<br/>get model with lora adapters]
  P[Response<br/>0 files<br/>helper not captured]
  A[Async work after response<br/>not captured]

  R --> M --> H --> S --> D --> P
  D -.->|on_commit| A
```

### 第 1 层 — 路由：捕获到 0 个路由文件，缺少 URL 绑定最为突出
本次快照的爬取没有选中任何路由文件，因此没有可检查的路由器注册或 URL 到函数的绑定。三个最大的路由条目都缺失：没有路由文件、没有路径匹配器，也没有端点注册。对新开发者而言，这意味着这条可见流水线开始得比通常的前门更靠后。Shell 技巧：`grep -rnE "(router|app)\.(get|post|put|delete)" . | wc -l`。

### 第 2 层 — 中间件：捕获到 0 个中间件文件，缺少认证守卫最为突出
中间件会在任何 handler 运行之前加入共享的守门步骤，但本次爬取捕获到 0 个中间件文件。三个最大的中间件条目都缺失：没有认证检查、没有限流钩子，也没有共享请求守卫。这意味着新开发者不应指望这个快照能解释登录或限流行为。Shell 技巧：`grep -rnE "(auth|rate.?limit|middleware)" . | wc -l`。

### 第 3 层 — 处理器：捕获到 0 个处理器文件，缺少请求校验器最为突出
处理器会加入按请求进行的校验以及对业务逻辑的调用，但爬取结果显示 0 个处理器文件。三个最大的处理器条目都缺失：没有请求解析器、没有输入校验器，也没有端点函数。可见代码反而直接跳到深层模型和测试文件。Shell 技巧：`grep -rnE "(def .*handler|@.*route|validate)" . | wc -l`。

### 第 4 层 — 服务：捕获到 0 个服务文件，缺少业务规则最为突出
服务层会加入决定请求是否被允许的业务规则，但这个快照有 0 个服务文件。三个最大的服务条目都缺失：没有编排函数、没有策略规则，也没有事务边界。这使得数据库这一桶成为捕获到的流水线中唯一有内容的停靠点。Shell 技巧：`grep -rnE "(class .*Service|def .*service|business)" . | wc -l`。

### 第 5 层 — 数据库：捕获到 176 个数据库文件，models/__init__.py 是最突出的模型调度器
数据库会加入持久化和模型加载机制，而在这里它是唯一有内容的层，共有 176 个文件。爬取中可见的文件大多是模型定义和集成测试，而不是 SQL 或 ORM 访问，因此在此快照中将这个桶视为模型加载机制。三个最大的可见条目是 models/__init__.py 中的模型调度器、很长的 BLOOM 建模文件，以及 DeepSeek V3 建模文件。该调度器的 get_model_with_lora_adapters 辅助函数用适配器支持封装了模型加载，使其成为所示最接近的共享入口点。Shell 技巧：`find . -type f \( -name '*.py' -o -name '*.sql' \) | grep -Ei 'model|database|db' | wc -l`。

### 第 6 层 — 响应：捕获到 0 个响应文件，缺少结果打包最为突出
响应层会加入打包，将结果转换为调用方看到的内容，但本次爬取有 0 个响应文件。三个最大的响应条目都缺失：没有序列化器、没有状态码映射，也没有错误封装。唯一可见的具体输出形态是集成测试中断言的 chat-completions JSON，而不是响应层。Shell 技巧：`grep -rnE "(jsonify|serializer|Response\(|status_code)" . | wc -l`。
## 代码

### 第 1 层 — 路由：标准
没有爬取到路由文件，因此这里没有团队特定的包装器；遵循框架的正常路由即可，无需仔细阅读。

### 第 2 层 — 中间件：标准
接下来，中间件是标准的：没有爬取到中间件文件，因此没有需要了解的特殊请求管道。

### 第 3 层 — 处理器：标准
接下来，处理器是标准的：没有爬取到处理器文件，因此假定就是通常的轻量请求处理器，然后继续。

### 第 4 层 — 服务：标准
接下来，服务是标准的：没有爬取到服务文件，因此这里没有需要检查的自定义编排层。

### 第 5 层 — 数据库：特殊
接下来，数据库卡片是特殊的那一个：框架的实际情况是，这根本不是数据库层——它是团队用于在 Gaudi HPUs 上进行文本生成的自定义模型执行层。在导入时，`models/__init__.py` 会将 Hugging Face 的 `model_type` 映射到手写的 `Flash*ForCausalLM` 类；在请求时，每个模型的 `forward` 会接收 `kv_cache`、`slots`、`seqlen` 和 `hpu_attention_meta`，然后使用 `kv_cache.store(...)` 存储 K/V 状态。预填充会经过 `attention(...)`，解码会经过 `paged_attention(...)`，并且当 Gaudi 惰性模式开启时，层循环会调用 `htorch.core.mark_step()`。甚至这里的“数据库”测试文件也是一个使用固定种子向 `/v1/chat/completions` 发送请求的集成测试，而不是 SQL fixture。

```python
        kv_cache.store(
            key=key,
            value=value,
            slots=slots,
            kv_scales=self.kv_scales,
        )

        # Prefill
        if cu_seqlen_prefill is not None:
            attn_output = attention(
                query=query,
                key=key,
                value=value,
                kv_cache=kv_cache,
                kv_scales=self.kv_scales,
                seqlen=seqlen,
                softmax_scale=self.softmax_scale,
            )
        # Decode
        else:
            attn_output = paged_attention(
                query,
                kv_cache,
                self.kv_head_mapping,
                self.softmax_scale,
                seqlen,
                kv_scales=self.kv_scales,
                hpu_attention_meta=hpu_attention_meta,
            )
```

你会在 `flash_gemma_modeling.py`、`flash_gemma2_modeling.py`、`flash_deepseek_v2_modeling.py`、`flash_dbrx_modeling.py` 和 `flash_gptj_modeling.py` 中看到相同的 `kv_cache.store(...)` 以及预填充/解码注意力拆分。

### 第 6 层 — 响应：标准
最后，响应是标准的：没有爬取到响应文件，因此没有需要了解的自定义序列化器或 JSON 封装。
## 追踪

**端点：** `POST /v1/chat/completions`  
**操作：** 一个 API 客户端向 TinyLlama 提交一个 system + user 聊天，并等待一个非流式助手回复。

### 追踪
```mermaid
flowchart LR
    Route --> Middleware --> Handler --> Service --> Database --> Response
```

- **第 1 层 — 路由** *匹配 OpenAI 兼容的聊天路径*：测试将请求发送到 `/v1/chat/completions`；TGI 的 Axum 路由器将该路径映射到 chat-completions 处理器。（`integration-tests/models/test_continue_final_message.py:20`；本次抓取中未出现路由文件）
- **第 2 层 — 中间件** *在请求周围传递共享的 HTTP 管道*：客户端标头被附加，请求被转发到路由器处理器；这个本地测试请求没有可供执行的单独认证检查。（`integration-tests/models/test_continue_final_message.py:32`；本次抓取中未出现中间件文件）
- **第 3 层 — 处理器** *解析并校验聊天负载*：它读取 `model: "tgi"`、两条消息、`max_tokens: 30`、`stream: false` 和 `seed: 1337`，然后将该 JSON 转换为生成请求。（`integration-tests/models/test_continue_final_message.py:22`；本次抓取中未出现处理器文件）
- **第 4 层 — 服务** *进行分词、批处理并调用推理后端 — 第一个进程边界*：TGI 的推理客户端为 TinyLlama 渲染聊天模板，对提示进行分词，并通过 gRPC 将请求发送到 `text_generation_server`。（`integration-tests/models/test_continue_final_message.py:20`；本次抓取中未出现服务文件）
- **第 5 层 — 数据库** *运行模型前向传播并写入 KV 缓存 — 第一次可变状态写入*：对于 `model_type == "llama"`，后端选择带有 `FlashLlamaForCausalLM` 的 `FlashCausalLM`；每个解码步骤将键和值存储在加速器内存中的分页 KV 缓存中，并采样下一个 token。此路径上没有持久化 SQL 行或外部支付调用。（`backends/gaudi/server/text_generation_server/models/__init__.py:626`）
- **第 6 层 — 响应** *将生成的文本序列化为 OpenAI JSON*：路由器将生成的 token 打包进 `choices[0].message.content` 并返回 200；测试解析该 JSON 并断言精确字符串。（`integration-tests/models/test_continue_final_message.py:35`）

### 这条追踪揭示了什么
这个端点不是 CRUD 结账流程：HTTP 路由器和模型后端是分离的部分，而真正的“提交”是加速器 KV 缓存写入加上生成 token 的循环。200 表示模型生成了所请求的补全，路由器将其序列化；没有可重试的持久化订单行、支付扣款或收据电子邮件。本次抓取中的“数据库”层是推理引擎，而不是 SQL 数据库。

### 变体 — 流式客户端
客户端使用 `stream: true` 发送相同的聊天请求。第 1–5 层仍然进行校验、批处理和生成，但第 6 层切换为服务器发送事件，并在完整答案完成之前返回流式 200；KV 缓存写入仍然逐 token 发生。这会测试响应层和客户端的流解析器。

### 变体 — 助手续写
客户端发送一条末尾的助手消息（“the elephant, but have you heard about”），并要求模型继续该不完整的轮次。第 3 层和第 4 层会以不同方式亮起，因为处理器必须在聊天模板中保留助手轮次，服务必须生成续写而不是全新回复；第 5 层运行相同的 TinyLlama 前向传播。（`integration-tests/models/test_continue_final_message.py:46`）

### 变体 — 被拒绝的请求
客户端发送格式错误的角色，或请求超过服务器限制的 `max_tokens`。第 2–3 层会在服务将批次排入队列之前以 4xx 拒绝它，因此第 4–6 层永远不会运行，KV 缓存或模型状态也不会改变。这是最便宜的失败路径，因为它在进程边界之前停止。

### 变体 — 不同的模型系列
客户端请求 Qwen2-VL 或 Gemma3 模型而不是 TinyLlama。第 1–4 层仍然解析并批处理相同的 OpenAI JSON，但第 5 层通过 `get_model` 的不同分支进行分派，并加载不同的模型类，可能带有视觉张量。这表明模型分派分支才是后端真正的“数据库”选择。