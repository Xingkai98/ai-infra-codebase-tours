# 测试与 Trace — LMDeploy

> Lens：`ch16-tests-traces` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（autotest/conftest.py, autotest/pytest.ini, autotest/benchmark/test_apiserver_performance.py, autotest/benchmark/test_longtext_performance.py, autotest/benchmark/test_mllm_apiserver_performance.py, autotest/benchmark/test_prefixcache_performance.py, autotest/benchmark/test_throughput_performance.py, autotest/utils/benchmark_utils.py…）

## 1. Identify the runner, lifecycle, and fixtures

```json
{
  "runner": "pytest —— 一套 runner 同时收集 `tests/` 单测和 `autotest/` 集成/benchmark；`autotest/pytest.ini` 统一文件、类、函数命名规则，也兼容标准库 `unittest.TestCase`。",
  "test_data": "pytest fixtures + `pytest.mark.parametrize` + YAML 用例文件；`autotest/utils/pytest_layout_utils.py` 按并行布局批量生成 `pytest.param`，`autotest/chat_prompt_case.yml` / `prompt_case.yml` 提供提示词数据，单测则多用 inline literal 和局部 fixture。",
  "browser_driver": "无 —— 这不是浏览器 E2E 套件；端到端覆盖走真实 OpenAI/RESTful 服务或本地 HTTP server，不启 Playwright/Selenium。",
  "network_stubbing": "`unittest.mock.patch`（标准库）和 pytest `monkeypatch`；单测用它隔离 OTel/外部调用，OTLP 测试另用本地 `http.server` 收包，benchmark 集成测试则故意连真实服务。",
  "assertion_helpers": "Python `assert`、`unittest` 断言和 `torch.testing.assert_close`；工具调用/推理测试把通用断言集中在 `autotest/utils/tool_reasoning_definitions.py`。",
  "parallel_runner": "pytest-xdist —— 测试函数里的 `worker_id` 来自它，用来给并发 worker 分配端口或 GPU 前缀。",
  "rerun": "pytest-rerunfailures —— `autotest/pytest.ini` 默认 `reruns = 2`、`reruns_delay = 1`，并用 `@pytest.mark.flaky(reruns=0)` 对不适合重跑的 benchmark 关掉重试。",
  "ordering": "pytest-order —— `@pytest.mark.order(8/9)` 固定工具调用/推理接口测试的相对顺序。",
  "reporting": "Allure pytest —— `allure.attach.file` 把 benchmark 日志挂到报告，便于失败时回看命令行输出。",
  "lifecycle": [
    "启动：pytest 读取 `autotest/pytest.ini` 和各级 `conftest.py`。",
    "配置：`autotest/conftest.py::pytest_configure` 注册 layout 标记和 `distributed` 标记。",
    "收集：`pytest.mark.parametrize` 调用 `build_*_params` / `get_func_config_list`，把 YAML 和配置展开成一条条带 mark 和 id 的用例。",
    "会话级 setup：`config` 读取 YAML 并设置 `DEVICE`；`cli_case_config` 读提示词；分布式用例按需启动 `shared_ray_manager` 或 `shared_proxy_manager`。",
    "类/函数级 setup：`common_case_config` autouse 读公共提示词；工具/推理测试的 `_setup_logging` 建日志与客户端；Ascend 硬件目录的 `ascend_runtime` 初始化 NPU。",
    "执行：注入 fixture 和 `run_config`，测试启动 API server、子进程 benchmark 或调用解析器/kernel，执行断言。",
    "清理：`finally` 中 `terminate_restful_api`、`manager.cleanup`；`release_cuda_graph_cycles` 做 `gc.collect()`；会话结束再由 manager 做最终清理。",
    "报告：pytest 汇总 pass/fail；Allure 附加日志；失败用例按 flaky 配置最多重跑 2 次，benchmark 常显式禁用重跑。"
  ],
  "shared_setup": "`autotest/conftest.py` 是全局共享入口：`config`、`cli_case_config`、autouse 的 `common_case_config`，以及 session 级的 `shared_ray_manager` / `shared_proxy_manager`；`autotest/pytest.ini` 负责发现规则和默认重跑。单测侧由各级 `conftest.py` 追加局部 fixture，例如 `tests/test_lmdeploy/conftest.py` 的 `hf_media_template`、`tests/pytorch/engine/conftest.py` 的 `release_cuda_graph_cycles`、`tests/pytorch/ascend/conftest.py` 的硬件测试开关。"
}
```

## 2. Map what's tested, and what isn't

```json
{
  "pairs": [
    {
      "source": "lmdeploy/serve/observability",
      "test": "tests/observability",
      "count": 8,
      "tier": "COOL"
    },
    {
      "source": "lmdeploy/pytorch/kernels",
      "test": "tests/pytorch/kernel",
      "count": 4,
      "tier": "COOL"
    },
    {
      "source": "lmdeploy/pytorch/spec_decode",
      "test": "tests/pytorch/spec_decode",
      "count": 62,
      "tier": "COOL"
    }
  ],
  "unpaired": [
    {
      "folder": "autotest/benchmark",
      "tests": "端到端性能与基准：API server、长文本、MLLM、prefix cache、吞吐量；跨 serving/engine/models，不对应单一源码目录；可见 test 函数 10 个"
    },
    {
      "folder": "autotest/utils",
      "tests": "基准命令与并行 layout 标记辅助函数，不是测试用例"
    },
    {
      "folder": "tests/test_lmdeploy",
      "tests": "仅提供 HFChatTemplate 的共享 conftest fixture；片段中无 test 函数"
    }
  ],
  "untested": [
    "lmdeploy/pytorch/paging",
    "lmdeploy/pytorch/engine",
    "lmdeploy/pytorch/backends/ascend",
    "lmdeploy/serve/parsers/reasoning_parser",
    "lmdeploy/serve/parsers/tool_parser"
  ]
}
```

## 3. Read one real test by its arrange-act-assert shape

下面用 6 个真实片段，覆盖这套 pytest 套件里新读者最该认出的写法：单元测试、集成测试、端到端性能测试、测试数据工厂、共享 fixture、conftest 插件钩子。

## 1. 单元测试：先验证一个策略类的最小行为

```json
{
  "idiom": "unit test",
  "location": "tests/pytorch/spec_decode/test_cudagraph_strategy.py:6",
  "code": "def test_arspec_cudagraph_uses_single_token_graph_for_all_methods():\n    strategy = ARSpecCudagraphStrategy(num_spec_tokens=4, method='qwen3_5_mtp')\n\n    assert strategy.get_max_tokens(batch_size=8, origin_batch_size=8, num_tokens=8) == 8",
  "orientation": "这条用例保护的是：换不同投机解码方法时，CUDA Graph（把一串 GPU 调用录成可重放的图）的最大 token 预算不会被意外改错，用户侧表现为推理吞吐和显存行为稳定。它先构造一个策略对象，再直接调用 get_max_tokens 并断言返回值是 8。"
}
```

从单点函数切到跨组件链路时，验证重点从返回值变成真实 SDK、ASGI 中间件和隐私数据流。

## 2. 集成测试：真实 SDK + ASGI 中间件

```json
{
  "idiom": "integration test（真实 SDK + ASGI 中间件）",
  "location": "tests/observability/test_otlp_trace.py:117",
  "code": "    def test_first_correlation_header_wins(self):\n        for first, expected in [(b'req_gateway_first', 'req_gateway_first'), (b'bad', None)]:\n            with self.subTest(first=first):\n                self.exporter.clear()\n                self.request([(b'X-Request-ID', first), (b'x-request-id', b'req_gateway_later'),\n                              (b'x-session-id', b'session.first'), (b'X-Session-ID', b'session.later')], count=0)\n                root, = self.exporter.get_finished_spans()\n                self.assertEqual(root.attributes.get('request.id'), expected)\n                self.assertEqual(root.attributes['session.id'], 'session.first')",
  "orientation": "这条用例保护的是：网关重复传 correlation header 时，用户请求仍能关联到正确会话，日志里的 request/session 标识不会串。它用真实 OpenTelemetry SDK 和 ASGI 中间件（请求进出应用时经过的一层代码）跑一次请求，再断言第一组 header 获胜且 session 取第一个值。"
}
```

再往上走一层，用例不再自己拼 ASGI app，而是让整套 RESTful 服务启动后接受真实压测客户端访问。

## 3. 端到端性能测试：启动整套 RESTful 服务再压测

```json
{
  "idiom": "end-to-end RESTful performance test",
  "location": "autotest/benchmark/test_apiserver_performance.py:80",
  "code": "@pytest.mark.parametrize('run_config', _APISERVER_PARAMS)\ndef test_apiserver_performance(config, run_config, worker_id):\n    result, msg = restful_test(config, run_config, worker_id=worker_id)\n    assert result, msg",
  "orientation": "这条用例保护的是：用户通过 OpenAI 兼容 REST API 访问模型时，整套服务能启动、跑压测并产出结果。它用 parametrize（pytest 的表格驱动参数化）注入不同模型、后端和并行布局配置，调用 restful_test 启动服务并跑基准，最后断言成功或打印失败消息。"
}
```

跑这些服务级用例之前，先看它们共用的测试数据怎么造：一个可覆盖默认值的配置工厂。

## 4. 测试数据工厂：用默认值造配置，再按需覆盖

```json
{
  "idiom": "test-data factory",
  "location": "tests/pytorch/spec_decode/test_dflash_utils.py:34",
  "code": "def _draft_config(**kwargs):\n    values = dict(\n        architectures=['DFlashDraftModel'],\n        bos_token_id=1,\n        eos_token_id=2,\n        hidden_size=128,\n        model_type='qwen3',\n        num_attention_heads=4,\n        num_hidden_layers=4,\n        num_target_layers=16,\n        num_key_value_heads=2,\n        vocab_size=32000,\n        dflash_config=dict(\n            block_size=4,\n            mask_token_id=32001,\n            target_layer_ids=[1, 5, 9, 13],\n        ),\n        layer_types=['full_attention'] * 4,\n        use_sliding_window=False,\n    )\n    values.update(kwargs)\n    return SimpleNamespace(**values)",
  "orientation": "这条 helper 保护的是：DFlash 配置测试不必下载真实模型权重，也能反复造出结构完整的 draft 模型配置。它用默认字典造一个 SimpleNamespace，并允许调用方用 kwargs 覆盖字段，后续测试就能只改自己关心的值。"
}
```

工厂造出单个对象后，fixture 再把多个对象串成可复用的调度器环境。

## 5. 共享准备：fixture 组合出可注入的 Scheduler

```json
{
  "idiom": "shared-setup fixture",
  "location": "tests/pytorch/paging/test_block_trie/conftest.py:52",
  "code": "@pytest.fixture\ndef scheduler(cache_config, scheduler_config, seq_meta):\n    return Scheduler(scheduler_config=scheduler_config,\n                     cache_config=cache_config,\n                     seq_meta=seq_meta)",
  "orientation": "这条 fixture 保护的是：分页调度器的测试共享同一套缓存、调度和序列元数据配置，避免每个用例重复拼装。fixture 是 pytest 的共享准备函数，它把三个更小的 fixture 组合成一个可直接注入测试函数的 Scheduler 对象。"
}
```

最后，连测试收集阶段也有插件钩子，决定哪些硬件用例默认不进入普通单元测试。

## 6. 插件钩子：在 conftest 里注册自定义标记

```json
{
  "idiom": "pytest plugin hook",
  "location": "autotest/conftest.py:13",
  "code": "def pytest_configure(config):\n    for name in sorted(all_layout_mark_names()):\n        config.addinivalue_line(\n            'markers',\n            f'{name}: autotest parallel layout ({name})',\n        )\n    config.addinivalue_line(\n        'markers',\n        'distributed: multi-node runner (ray or proxy), not single-machine layout',\n    )",
  "orientation": "这条钩子保护的是：测试作者写 @pytest.mark.tp2、@pytest.mark.distributed 时，pytest 不会把标记当成未知拼写错误。它在收集测试前把动态布局标记和多机标记注册进 pytest 配置，让按标记筛选和报警告都可靠。"
}
```
