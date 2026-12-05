# 测试与 Trace — TGI

> Lens：`ch16-tests-traces` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（integration-tests/conftest.py, integration-tests/pytest.ini, load_tests/benchmarks.py, server/tests/conftest.py, backends/neuron/tests/conftest.py, backends/neuron/tests/fixtures/model.py, backends/neuron/tests/pytest.ini, clients/python/tests/conftest.py…）

## 1. Identify the runner, lifecycle, and fixtures

{
  "runner": "pytest — 主测试运行器，负责发现并执行 server/tests、clients/python/tests、backends/neuron/tests、integration-tests 下的测试；fixture/marker/plugin 机制把同步、异步、Docker 集成和快照测试统一起来，load_tests 另用 k6 跑压测脚本。",
  "test_data": "pytest fixtures 构造模型配置、默认 protobuf 请求参数、模型名/URL 和 Docker 服务句柄；测试正文多用内联 prompt，期望值用 Syrupy JSON 快照保存。",
  "browser_driver": "无 — 这是后端/API 测试套件，不驱动浏览器。",
  "network_stubbing": "无专门网络桩 — integration-tests 刻意通过 Docker 启动真实 TGI 服务并做健康检查，clients/python/tests 直接面向 Hugging Face 推理 API；因此没有 nock、requests-mock 一类假网络层。",
  "container_driver": "docker（Docker SDK for Python） — 集成测试需要真实容器来验证 TGI 的启动、健康检查、日志和推理行为。",
  "async_support": "pytest-asyncio — 在 pytest.ini 里设 asyncio_mode = auto，让异步测试和异步健康检查无需逐个加装饰器。",
  "assertion_helpers": "Syrupy + ResponseComparator — 用 JSON 快照断言 TGI 响应，并用自定义序列化/匹配逻辑容忍浮点误差和 token 顺序差异。",
  "load_test_runner": "k6 — load_tests/*.js 直接对 /v1/chat/completions 发压，Python 辅助脚本准备 ShareGPT、OpenOrca、GovReport 等数据集。",
  "lifecycle": [
    "pytest 启动并读取 pytest.ini：integration-tests 启用 --snapshot-warn-unused、asyncio_mode=auto，backends/neuron/tests 启用 asyncio_mode=auto。",
    "加载各级 conftest.py：integration-tests 注册 fixtures.neuron.service、fixtures.neuron.export_models、fixtures.gaudi.service 插件，server/tests 设置环境变量，backends/neuron/tests 加载 fixtures.model。",
    "解析命令行选项并注册 marker：--release、--neuron、--gaudi、--gaudi-all-models；pytest_collection_modifyitems 按 marker 给不匹配的测试加 skip。",
    "收集测试并解析 fixture 依赖；session/module/function 作用域的 fixture 进入准备阶段。",
    "执行共享准备：例如 neuron_model_config 导出或下载模型、container_log 准备错误日志、docker_launcher 启动 TGI 容器并轮询 health。",
    "运行测试函数：异步测试由 pytest-asyncio 驱动；测试调用 TGI/HTTP 客户端并断言结果，Syrupy 的 ResponseComparator 比较 JSON 快照。",
    "执行 fixture teardown：函数级 fixture 在当前测试后收尾，module/session 级在对应作用域结束时停止/删除 Docker 容器、临时镜像和 TemporaryDirectory；失败时输出服务日志，未用快照发 warning。",
    "pytest 打印最终 pass/fail 报告、跳过原因和 warning 汇总。"
  ],
  "shared_setup": "integration-tests/conftest.py 提供全局 autouse 的 container_log、插件注册、marker 过滤和 ResponseComparator；integration-tests/pytest.ini 配 asyncio 与快照选项；server/tests/conftest.py 提供 default_pb_parameters/default_pb_stop_parameters；backends/neuron/tests/conftest.py + fixtures/model.py 提供 neuron_model_config/neuron_model_path；clients/python/tests/conftest.py 提供模型名、URL 和 hf_headers；integration-tests/fixtures/*/service.py 提供 Docker 启动、健康检查和并发请求 fixture。"
}

## 2. Map what's tested, and what isn't

从这批文件看，团队最怕坏掉的是端到端推理 API：TGI 服务能否启动、普通/Neuron/Gaudi 后端的生成结果是否稳定、OpenAI 兼容流式 chat chunk 是否一致。注意：本次抓取只看到 `conftest`、fixture、Docker launcher 和负载/benchmark 脚本，没有实际 `test_*.py` 测试函数；下面 `count` 是“本次可见用例数”，不是仓库真实测试规模。

```json
{
  "pairs": [
    {
      "source": "clients/python",
      "test": "clients/python/tests",
      "count": 0,
      "tier": "COOL"
    },
    {
      "source": "server",
      "test": "server/tests",
      "count": 0,
      "tier": "COOL"
    },
    {
      "source": "backends/neuron",
      "test": "backends/neuron/tests",
      "count": 0,
      "tier": "COOL"
    }
  ],
  "unpaired": [
    {
      "folder": "integration-tests",
      "tests": "端到端 API/推理测试脚手架：用 Docker 启动 TGI（含 Neuron/Gaudi），通过 text_generation 与 OpenAI 兼容客户端检查生成、流式 chat chunk 和响应快照；本次抓取只看到 fixture，没有实际 test 函数，无法按用例计数。"
    },
    {
      "folder": "load_tests",
      "tests": "k6 负载测试与数据集/benchmark 准备脚本，关注吞吐、每 token 延迟和长 prompt；不是 pytest 单元测试，本次抓取中没有可计数测试函数。"
    }
  ],
  "untested": [
    "benchmark"
  ]
}
```

## 3. Read one real test by its arrange-act-assert shape

```json
[
  {
    "idiom": "plugin",
    "location": "integration-tests/conftest.py:1",
    "code": "pytest_plugins = [\n    \"fixtures.neuron.service\",\n    \"fixtures.neuron.export_models\",\n    \"fixtures.gaudi.service\",\n]",
    "orientation": "把三个 fixture 模块注册为 pytest 插件，让 integration-tests 下的测试不用重复 import 就能拿到 neuron/gaudi 的启动器和模型导出 fixture；它安排的是测试环境装配。"
  },
  {
    "idiom": "shared-setup",
    "location": "server/tests/conftest.py:9",
    "code": "@pytest.fixture\ndef default_pb_parameters():\n    return generate_pb2.NextTokenChooserParameters(\n        temperature=1.0,\n        repetition_penalty=1.0,\n        top_k=0,\n        top_p=1.0,\n        typical_p=1.0,\n        do_sample=False,\n    )",
    "orientation": "与插件层不同，这里进入单个用例的公共准备：用 fixture 生成默认的 NextTokenChooserParameters protobuf 对象，服务端单测直接消费它，省掉每个用例重复写 temperature/top_p 的样板。"
  },
  {
    "idiom": "factory",
    "location": "backends/neuron/tests/fixtures/model.py:58",
    "code": "def export_model(model_id, export_kwargs, neuron_model_path):\n    export_command = [\n        \"optimum-cli\",\n        \"export\",\n        \"neuron\",\n        \"-m\",\n        model_id,\n        \"--task\",\n        \"text-generation\",\n    ]\n    for kwarg, value in export_kwargs.items():\n        export_command.append(f\"--{kwarg}\")\n        export_command.append(str(value))\n    export_command.append(neuron_model_path)\n    logger.info(f\"Exporting {model_id} with {export_kwargs}\")\n    try:\n        subprocess.run(export_command, check=True)\n    except subprocess.CalledProcessError as e:\n        raise ValueError(f\"Failed to export model: {e}\")",
    "orientation": "再往下是测试数据本身：接收模型 id 和导出参数，拼出 optimum-cli export neuron 命令并执行，最后交给测试一个临时目录里的 Neuron 模型路径；它把“准备一个可测模型”封装成工厂。"
  },
  {
    "idiom": "integration",
    "location": "integration-tests/fixtures/gaudi/service.py:85",
    "code": "    async def health(self, timeout: int = 60):\n        assert timeout > 0\n        start_time = time.time()\n        logger.info(f\"Starting health check with timeout of {timeout}s\")\n\n        for attempt in range(timeout):\n            if not self._inner_health():\n                logger.error(\"Launcher crashed during health check\")\n                raise RuntimeError(\"Launcher crashed\")\n\n            try:\n                await self.client.text_generation(\"test\", max_new_tokens=1)\n                elapsed = time.time() - start_time\n                logger.info(f\"Health check passed after {elapsed:.1f}s\")\n                return\n            except (ClientConnectorError, ClientOSError, ServerDisconnectedError) as e:\n                if attempt == timeout - 1:\n                    logger.error(f\"Health check failed after {timeout}s: {str(e)}\")\n                    raise RuntimeError(f\"Health check failed: {str(e)}\")\n                if attempt % 10 == 0 and attempt != 0:  # Only log every 10th attempt\n                    logger.debug(\n                        f\"Connection attempt {attempt}/{timeout} failed: {str(e)}\"\n                    )\n                time.sleep(1)\n            except Exception as e:\n                logger.error(f\"Unexpected error during health check: {str(e)}\")\n                # Get full traceback for debugging\n                import traceback\n\n                logger.error(f\"Full traceback:\\n{traceback.format_exc()}\")\n                raise",
    "orientation": "模型准备好后，容器集成测试先要等真实服务可用：轮询容器状态，再调用 text_generation 发一个 token 的请求，超时或崩溃就抛错；这把“服务真的起来了”变成可等待的前置断言。"
  },
  {
    "idiom": "end-to-end",
    "location": "load_tests/common.js:67",
    "code": "export default function run() {\n    const headers = { 'Content-Type': 'application/json' };\n    const query = shareGPT[scenario.iterationInTest % shareGPT.length];\n    const payload = JSON.stringify(generate_payload(query, max_new_tokens));\n    const res = http.post(`http://${host}/v1/chat/completions`, payload, {\n        headers,\n    });\n    if (res.status >= 400 && res.status < 500) {\n        return;\n    }\n\n\n    check(res, {\n        'Post status is 200': (res) => res.status === 200,\n    });\n    const duration = res.timings.duration;\n\n    if (res.status === 200) {\n        const body = res.json();\n        const completion_tokens = body.usage.completion_tokens;\n        const latency_ms_per_token = duration / completion_tokens;\n        timePerToken.add(latency_ms_per_token);\n        const prompt_tokens = body.usage.prompt_tokens;\n        input_tokens.add(prompt_tokens);\n        new_tokens.add(completion_tokens);\n        tokens.add(completion_tokens + prompt_tokens);\n    }\n}",
    "orientation": "最后是端到端负载测试：用 k6 向本地 TGI 的 /v1/chat/completions 发真实聊天请求，检查 HTTP 200，并从 usage 里记录 token 与延迟指标；它像用户一样驱动整个生成链路。"
  }
]
```
