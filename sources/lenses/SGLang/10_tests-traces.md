# 测试与 Trace — SGLang

> Lens：`ch16-tests-traces` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（python/sglang/test/server_fixtures/pcg_spec_fixture.py, python/sglang/test/server_fixtures/spec_eagle_fixture.py, scripts/ci_monitor/fixtures/xpu_diffusion_pytest_job.txt, sgl-router/tests/fixtures/tokenizer_parity/deepseek-v3p2/special_token_heavy.json, sgl-router/tests/fixtures/tokenizer_parity/gpt-oss-20b/special_token_heavy.json, sgl-router/tests/fixtures/tokenizer_parity/qwen3-30b/special_token_heavy.json, test/registered/kernels/benchmark/kvcache/bench_hisparse_spec.py, test/registered/kernels/benchmark/speculative/bench_draft_sampling.py…）

## 1. Identify the runner, lifecycle, and fixtures

```json
{
  "runner": "pytest 为主跑器，兼容 unittest 测试类，并叠加 SGLang 自研的 `marker` 基准参数化；这样既能在 `test/`、`python/sglang/test/`、`sgl-router/tests/`、`benchmark/.../tests/` 下统一收集，也允许 `python -m unittest discover` 直接跑 CPU/单元测试。",
  "test_data": "没有单一中央工厂，而是按测试类型分层构造：服务型测试用 `python/sglang/test/server_fixtures/*.py` 里的类属性（`model`、`server_args`、`spec_steps` 等）生成 server 配置；tokenizer 对齐用 `sgl-router/tests/fixtures/tokenizer_parity/*/special_token_heavy.json` 这类 JSON golden；benchmark/agentic 测试用内联张量、临时目录和本地假服务器；临时 git 仓库由各目录 `conftest.py` 的 `repo` fixture 造。",
  "network_stubbing": "多数集成测试不 stub：它们通过 `requests` 打真实启动的 SGLang HTTP 服务，手动服务测试在无 `/health` 时直接 skip；离线协议测试在 `benchmark/agentic-rollout/tests/test_simulate.py` 用 `aiohttp.web` 起本地假服务，伪造 `/server_info`、`/generate`、`/metrics` 等，避免访问外部模型服务。",
  "assertion_helpers": "普通测试混用 pytest 的 `assert` 和 unittest 的 `self.assert*`；kernel/数值对齐用 `torch.testing.assert_close`；性能用例由 `sglang.kernels.jit.benchmark.marker`（`parametrize`、`benchmark`、`do_bench`、`skip`）组织并做门禁。",
  "ci_parallel_runner": "CI 入口用 `sglang.test.ci.ci_register.register_cuda_ci` / `register_amd_ci` 给每个测试登记 `stage`、`runner_config`、预计耗时，由 CI 分派到 CUDA/AMD runner；失败项会按 JUnit XML 重试，示例日志显示最多 7 次 attempt，并输出 pytest tail summary。",
  "lifecycle": [
    "pytest 读取 `test/pytest.ini` 的 warning filter，并加载各级 `conftest.py`",
    "收集 `test_*.py`、unittest 测试类以及 `@marker.parametrize`/`@marker.benchmark` 生成的参数化用例",
    "执行 autouse fixture，例如 `python/sglang/kernels/aot/tests/conftest.py` 保存并稍后恢复 torch 默认 device/dtype",
    "执行模块/类级前置：`require_running_server` 检查手动服务，或 `setUpClass` 合并 env override 后通过 `popen_launch_server` 启动 SGLang 服务并等待健康",
    "运行单个测试：构造输入/假服务，发 HTTP 请求或跑 kernel，使用 `assert`、`self.assert*`、`torch.testing.assert_close` 验证",
    "执行类/模块级后置：`tearDownClass` 调 `terminate_and_kill_process_tree` 杀掉服务，本地假服务和临时目录被清理，autouse fixture 恢复 torch 默认值",
    "报告：pytest 打印 short test summary 并生成 JUnit XML；CI 包装器按失败项重跑并打印 Attempt 表与失败原因"
  ],
  "shared_setup": "`python/sglang/test/server_fixtures/` 里的 `PCGSpecBase`、`SpecEagleServerBase`、`Eagle3Base`、`EagleLlama2Base` 是服务型测试的共享基类：子类只改类属性，基类统一在 `setUpClass` 启动服务、在 `tearDownClass` 杀进程；底层启动/终止/默认 URL 常量来自 `python/sglang/test/test_utils.py`。此外 `python/sglang/kernels/aot/tests/conftest.py` 提供 autouse 的 torch 默认值重置，各局部 `conftest.py` 提供 `repo` 临时 git 仓库 fixture。"
}
```

## 2. Map what's tested, and what isn't

```json
{
  "pairs": [
    {
      "source": "benchmark/agentic-rollout",
      "test": "benchmark/agentic-rollout/tests",
      "count": 17,
      "tier": "COOL"
    },
    {
      "source": "python/sglang/kernels/ops/kvcache",
      "test": "test/registered/kernels/benchmark/kvcache",
      "count": 28,
      "tier": "COOL"
    },
    {
      "source": "python/sglang/kernels/ops/speculative",
      "test": "test/registered/kernels/benchmark/speculative",
      "count": 192,
      "tier": "WARM"
    },
    {
      "source": "python/sglang/srt/speculative",
      "test": "test/manual",
      "count": 3,
      "tier": "COOL"
    },
    {
      "source": "sgl-router/src",
      "test": "sgl-router/tests",
      "count": 3,
      "tier": "COOL"
    },
    {
      "source": ".agents/skills/mechanical-refactor-verify/scripts",
      "test": ".agents/skills/mechanical-refactor-verify/scripts/tests",
      "count": 0,
      "tier": "COOL"
    },
    {
      "source": "python/sglang/kernels/aot",
      "test": "python/sglang/kernels/aot/tests",
      "count": 0,
      "tier": "COOL"
    }
  ],
  "unpaired": [
    {
      "folder": "python/sglang/test/server_fixtures",
      "tests": "PCG + speculative decoding 与 EAGLE/EAGLE3 服务器 fixture；当前抓取内容只有 fixture，没有独立测试函数。"
    },
    {
      "folder": "scripts/ci_monitor/fixtures",
      "tests": "CI monitor 的 XPU diffusion pytest job 日志 fixture；用于日志解析/展示，不是测试代码。"
    },
    {
      "folder": "benchmark/bench_adaptive_speculative.py",
      "tests": "独立 benchmark 脚本，比较 adaptive speculative decoding 与 static baseline 的吞吐、延迟、接受长度；不是单元测试。"
    }
  ],
  "untested": [
    "python/sglang/benchmark/datasets",
    "scripts/lint",
    "scripts/ci_monitor"
  ]
}
```

## 3. Read one real test by its arrange-act-assert shape

```json
[
  {
    "idiom": "model spec",
    "location": "benchmark/agentic-rollout/tests/test_explore.py:27",
    "code": "    def test_occupancy_includes_evictable_and_matches_labels(self):\n        samples = metric_values(\"\"\"\nsglang:kv_used_tokens{rank=\"0\"} 20\nsglang:kv_evictable_tokens{rank=\"0\"} 30\nsglang:max_total_num_tokens{rank=\"0\"} 100\nsglang:hicache_host_used_tokens{rank=\"0\"} 80\nsglang:hicache_host_total_tokens{rank=\"0\"} 200\n\"\"\")\n        names = (\"kv_used_tokens\", \"kv_evictable_tokens\", \"max_total_num_tokens\")\n        self.assertEqual(occupancy(samples, names), [20, 30, 100, 50])\n        self.assertEqual(\n            occupancy(\n                samples, (\"hicache_host_used_tokens\", \"hicache_host_total_tokens\")\n            ),\n            [80, 200, 40],\n        )\n        samples.update(metric_values('sglang:kv_used_tokens{rank=\"1\"} 1'))\n        self.assertEqual(occupancy(samples, names), [None] * 4)",
    "orientation": "先看最小的纯函数测试：它把一段 Prometheus 指标文本交给缓存指标解析器，再断言占用率把可驱逐 token 算进去，并且在标签不齐时返回空结果；不需要 GPU 或网络。"
  },
  {
    "idiom": "factory",
    "location": "benchmark/agentic-rollout/tests/test_explore.py:14",
    "code": "def counters(device=0, host=0, storage=0, uncached=0, rank=\"0\"):\n    return metric_values(\n        \"\\n\".join(\n            f'sglang:prefill_effective_tokens_total{{mode=\"{mode}\",dp_rank=\"{rank}\"}} {value}'\n            for mode, value in zip(\n                (\"device_hit\", \"host_hit\", \"storage_hit\", \"input\"),\n                (device, host, storage, uncached),\n            )\n        )\n    )",
    "orientation": "从纯函数上移到测试数据工厂：`counters()` 用参数拼出 Prometheus 文本，让多个指标测试复用同一套 device/host/storage/uncached 计数，避免每个测试手写重复字符串。"
  },
  {
    "idiom": "request spec",
    "location": "test/manual/test_kda_spec_integration.py:34",
    "code": "def test_prefix_caching_still_works():\n    resp1 = requests.post(\n        f\"{BASE_URL}/generate\",\n        json={\n            \"text\": SHARED_PREFIX + \"What is 1+1?\",\n            \"sampling_params\": {\"max_new_tokens\": 32, \"temperature\": 0.0},\n        },\n    )\n    time.sleep(0.5)\n    resp2 = requests.post(\n        f\"{BASE_URL}/generate\",\n        json={\n            \"text\": SHARED_PREFIX + \"What is 3+3?\",\n            \"sampling_params\": {\"max_new_tokens\": 32, \"temperature\": 0.0},\n        },\n    )\n    assert resp1.status_code == 200\n    assert resp2.status_code == 200\n    cached = resp2.json().get(\"meta_info\", {}).get(\"cached_tokens\", 0)\n    print(f\"Cached tokens: {cached}\")\n    assert cached > 0, \"Prefix caching should work\"",
    "orientation": "与前面的本地数据不同，这里切到真实 HTTP 服务：先发一个带长共享前缀的请求，再发同前缀的不同问题，最后断言两次请求成功且第二次读到了缓存 token。"
  },
  {
    "idiom": "shared-setup",
    "location": "test/manual/test_kda_spec_integration.py:11",
    "code": "@pytest.fixture(scope=\"module\", autouse=True)\ndef require_running_server():\n    # Runs against a KDA spec-decoding server launched by hand at BASE_URL.\n    try:\n        requests.get(f\"{BASE_URL}/health\", timeout=5)\n    except requests.exceptions.ConnectionError:\n        pytest.skip(f\"no sglang server running at {BASE_URL}\")",
    "orientation": "再从写请求切到运行环境准备：这个 module 级 fixture 在测试前探活本地服务器，没启动就跳过，避免每个请求测试重复判断。"
  },
  {
    "idiom": "system spec",
    "location": "python/sglang/test/server_fixtures/pcg_spec_fixture.py:59",
    "code": "    def test_gsm8k(self):\n        eval_kwargs = dict(\n            base_url=self.base_url,\n            model=self.model,\n            eval_name=\"gsm8k\",\n            max_tokens=self.max_tokens,\n            num_examples=200,\n            num_threads=200,\n        )\n        if self.thinking_mode:\n            eval_kwargs[\"thinking_mode\"] = self.thinking_mode\n        args = SimpleNamespace(**eval_kwargs)\n        metrics = run_eval(args)\n        print(metrics)\n        self.assertGreater(metrics[\"score\"], self.accuracy_threshold)\n\n        server_info = requests.get(self.base_url + \"/server_info\").json()\n        avg_spec_accept_length = server_info[\"internal_states\"][0][\n            \"avg_spec_accept_length\"\n        ]\n        print(f\"{avg_spec_accept_length=}\")\n        self.assertGreater(avg_spec_accept_length, self.speedup_threshold)",
    "orientation": "最后把范围扩大到完整系统：先由 `setUpClass` 启动服务器，再跑 gsm8k 评测并读取 `/server_info`，同时断言准确率超过阈值、投机解码接受长度超过阈值。"
  }
]
```
