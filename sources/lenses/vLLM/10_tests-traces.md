# 测试与 Trace — vLLM

> Lens：`ch16-tests-traces` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（tests/v1/e2e/spec_decode/conftest.py, tests/conftest.py, .buildkite/lm-eval-harness/conftest.py, .buildkite/test_areas/benchmarks.yaml, .buildkite/test_areas/spec_decode.yaml, benchmarks/attention_benchmarks/batch_spec.py, tests/benchmarks/__init__.py, tests/benchmarks/test_audio_dataset.py…）

## 1. Identify the runner, lifecycle, and fixtures

{
  "runner": "pytest — 用 fixture、marker、参数化和 conftest.py 统一组织单元测试、端到端测试和 CLI 测试；Buildkite 直接执行 pytest -v -s，并按测试组自动分片。",
  "test_data": "pytest fixture 加测试内小工厂/内联字面量 — 共享 tokenizer、JSON schema、随机参数和媒体样本；每个测试只拼自己需要的 dict、JSONL、WAV/PNG 或参数对象，减少对真实模型和外部数据的依赖。",
  "network_stubbing": "aiohttp.test_utils.TestServer、自定义 _FakeSession/_FakeResponse、monkeypatch、unittest.mock — 用本地 SSE/HTTP 服务或脚本化流替代真实 vLLM/OpenAI 服务；HuggingFace 下载等外部调用用 patch/MagicMock 拦住。",
  "cli_runner": "subprocess — CLI 端到端测试直接执行 vllm bench、vllm serve 等命令，检查退出码、stdout/stderr 和 JSON 输出。",
  "assertions": "pytest.raises/pytest.approx、numpy.testing、torch.testing — 覆盖异常、浮点误差、数组和张量比较。",
  "ci_sharding": "Buildkite automatic_shard 加 pytest 命令 — 在 CI 层按测试组和文件依赖分片运行，不用 pytest-xdist 承担并行调度。",
  "lifecycle": [
    "CI 按 .buildkite/test_areas/*.yaml 选择测试组，进入 tests/ 或子目录执行 pytest -v -s ...；pytest 收集 test_*.py 和各级 conftest.py。",
    "启动阶段加载 tests/conftest.py：安装 tblib 的 pickling_support，按 cgroup CPU quota 设置 OMP_NUM_THREADS，避免 torch 线程池超配。",
    "建立 session 级资源：release_dynamo_tracked_fakes 等 session autouse fixture；测试文件内 session 级 fixture（如 hf_tokenizer）按需获取。",
    "每个测试前执行 autouse fixture：init_test_http_connection 重置全局 HTTP client；cleanup_fixture 判断是否做全局清理；局部 fixture 构造 sampling_config、model_name、dist_init、workspace_init、sample_json_schema 等。",
    "测试体运行：可直接调用函数，也可用 aiohttp TestServer/伪造 session 测请求函数，或用 subprocess 调 vllm bench CLI。",
    "测试后 teardown：yield fixture 的清理逻辑执行，如 reset_torch_dynamo、cleanup_dist_env_and_memory、reset_workspace_manager、删除临时文件；异常继续抛给 pytest。",
    "pytest 汇总通过/失败并打印报告；CI 再按 Buildkite 步骤收集日志和分片结果。"
  ],
  "shared_setup": {
    "tests/conftest.py": "全局 autouse fixtures：init_test_http_connection、cleanup_fixture；全局资源/数据 fixture：dist_init、default_vllm_config、workspace_init、narrow_dummy_fp8_weights、sample_json_schema、release_dynamo_tracked_fakes；模块导入前处理 tblib pickling 和 OMP_NUM_THREADS。",
    "tests/v1/e2e/spec_decode/conftest.py": "sampling_config、model_name，以及 autouse reset_torch_dynamo，每个 spec decode e2e 测试后重置 torch dynamo。",
    ".buildkite/lm-eval-harness/conftest.py": "pytest_addoption 增加 --config-list-file/--tp-size；pytest_generate_tests 按配置文件动态参数化 config_filename。",
    "tests/benchmarks/*.py": "局部 session fixture（如 hf_tokenizer）、pytestmark = pytest.mark.skip_global_cleanup、_write_jsonl/_args_for_* 等小工厂，按测试文件自建数据。"
  }
}

## 2. Map what's tested, and what isn't

```json
{
  "pairs": [
    {
      "source": "vllm/benchmarks",
      "test": "tests/benchmarks",
      "count": 113,
      "tier": "WARM"
    }
  ],
  "unpaired": [
    {
      "folder": "tests/v1/e2e/spec_decode",
      "tests": "本次抓取只见 conftest.py 提供 sampling_config、model_name 和 torch._dynamo.reset 夹具；可见 test 函数为 0，真实 e2e 用例未出现在输入中。"
    },
    {
      "folder": ".buildkite/lm-eval-harness",
      "tests": "仅 conftest.py 为 LM eval harness 注册 --config-list-file、--tp-size 并按配置列表参数化，不是业务单测。"
    },
    {
      "folder": ".buildkite/test_areas",
      "tests": "CI YAML 编排 benchmarks、spec_decode 等作业的设备、超时和依赖，不是 pytest 测试代码本身。"
    }
  ],
  "untested": [
    "benchmarks/attention_benchmarks"
  ]
}
```

## 3. Read one real test by its arrange-act-assert shape

```json
[
  {
    "idiom": "unit",
    "location": "tests/benchmarks/test_sampling_params.py:128",
    "code": "    def test_zero_range_ratio_gives_constant_lengths(self):\n        rng = np.random.default_rng(7)\n        input_lens, output_lens, _ = get_sampling_params(\n            rng, 20, 0.0, 128, 64, self._tok()\n        )\n        assert np.all(input_lens == 128)\n        assert np.all(output_lens == 64)",
    "orientation": "准备固定随机种子和假 tokenizer，调用 get_sampling_params 生成 20 个请求的长度；断言 range_ratio 为 0 时输入和输出长度都保持常量。"
  },
  {
    "idiom": "integration",
    "location": "tests/benchmarks/test_responses_request_func.py:173",
    "code": "def test_request_payload_is_accepted_by_the_server_schema():\n    \"\"\"Every field sent must be a real ResponsesRequest field.\n\n    This is what makes the backend safe to list in OPENAI_COMPATIBLE_BACKENDS:\n    the flags that membership enables have to reach the model, and the server\n    drops unknown fields without complaining.\n    \"\"\"\n    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest\n\n    sampling = {\n        \"temperature\": 0.7,\n        \"top_p\": 0.9,\n        \"top_k\": 20,\n        \"min_p\": 0.05,\n        \"frequency_penalty\": 0.2,\n        \"presence_penalty\": 0.1,\n        \"repetition_penalty\": 1.05,\n    }\n    seen: dict = {}\n    output = run(\n        [PREAMBLE, text_delta(\"hi\"), usage_event(5, 1)],\n        seen=seen,\n        extra_body=sampling,\n        ignore_eos=True,\n        model_name=\"served-alias\",\n        request_id=\"bench-7\",\n        extra_headers={\"x-team\": \"perf\"},\n    )\n\n    assert output.success\n    # --served-model-name wins over --model, as on the other backends.\n    assert seen[\"payload\"][\"model\"] == \"served-alias\"\n    # The route is behind validate_json_request, which 415s a missing type.\n    assert seen[\"headers\"][\"Content-Type\"] == \"application/json\"\n    assert seen[\"headers\"][\"x-request-id\"] == \"bench-7\"\n    assert seen[\"headers\"][\"x-team\"] == \"perf\"\n    assert seen[\"payload\"] == {\n        \"model\": \"served-alias\",\n        \"input\": \"Why is the sky blue?\",\n        \"max_output_tokens\": 16,\n        \"stream\": True,\n        \"store\": False,\n        \"ignore_eos\": True,\n        **sampling,\n    }\n    assert set(seen[\"payload\"]) <= set(ResponsesRequest.model_fields)\n    ResponsesRequest.model_validate(seen[\"payload\"])",
    "orientation": "换到真实请求层：本地启动 SSE 测试服务器，让 bench 的 Responses 请求函数发送带采样参数、服务别名和自定义 header 的请求；服务器捕获 payload，测试断言响应成功、header 正确，并且 payload 字段全部能通过 ResponsesRequest 校验。"
  },
  {
    "idiom": "e2e",
    "location": "tests/benchmarks/test_bench_startup.py:27",
    "code": "@pytest.mark.benchmark\ndef test_bench_startup_serves_matching_completion_after_restart(tmp_path):\n    port = get_open_port()\n    output = tmp_path / \"startup.json\"\n    cmd = [\n        \"vllm\",\n        \"bench\",\n        \"startup\",\n        \"--serve-cmd\",\n        f\"vllm serve facebook/opt-125m --enforce-eager --port {port}\",\n        \"--num-iters-cold\",\n        \"1\",\n        \"--num-iters-warmup\",\n        \"0\",\n        \"--num-iters-warm\",\n        \"1\",\n        \"--output-json\",\n        str(output),\n    ]\n    subprocess.run(cmd, check=True, timeout=900)\n    results = json.loads(output.read_text())\n    for phase in (\"cold\", \"warm\"):\n        assert results[f\"{phase}_verified_starts\"] == 1\n        (ready,) = results[f\"{phase}_ready_times\"]\n        (first_token,) = results[f\"{phase}_first_token_times\"]\n        assert 0 < ready < first_token\n    with pytest.raises(ConnectionRefusedError):\n        socket.create_connection((\"127.0.0.1\", port), timeout=1).close()",
    "orientation": "再上一层驱动整个 CLI：用子进程运行 vllm bench startup，让它启动并重启一个 vllm serve 的 OPT 模型服务；测试读取冷/热两阶段 JSON，断言启动验证次数、ready 早于首 token，并确认进程结束后端口已关闭。"
  },
  {
    "idiom": "factory",
    "location": "tests/benchmarks/test_custom_dataset_chat_template_kwargs.py:55",
    "code": "@pytest.mark.benchmark\ndef test_chat_template_kwargs_forwarded(tmp_path: Path) -> None:\n    \"\"\"--chat-template-kwargs must reach the client-side apply_chat_template.\"\"\"\n    jsonl = tmp_path / \"data.jsonl\"\n    _write_one(jsonl)\n\n    tok = _RecordingTokenizer()\n    get_samples(_args(str(jsonl), {\"thinking\": True}), tok)\n\n    assert tok.captured_kwargs == {\"thinking\": True}",
    "orientation": "换到测试数据构造：用 _write_one 写一行 JSONL 假数据，用 _args 组装命令行参数，把 chat_template_kwargs 传进 get_samples；断言 tokenizer 的 apply_chat_template 收到思考参数。"
  },
  {
    "idiom": "shared-setup",
    "location": "tests/benchmarks/test_plot_filters.py:56",
    "code": "    @pytest.mark.parametrize(\n        \"target,expected_count\",\n        [\n            (\"5.0\", 1),\n            (\"10.0\", 1),\n            (\"1.0\", 1),\n        ],\n    )\n    def test_equal_to_numeric(self, target, expected_count):\n        \"\"\"Test PlotEqualTo with numeric values.\"\"\"\n        filter_obj = PlotEqualTo(\"request_rate\", target)\n        result = filter_obj.apply(self.df_numeric)\n        assert len(result) == expected_count",
    "orientation": "最后看共享初始化：setup_method 预先建好三个 DataFrame；该测试只用数值表，对 request_rate 做等值过滤，断言匹配行数。"
  }
]
```
