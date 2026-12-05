# 测试与 Trace — Triton Server

> Lens：`ch16-tests-traces` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（qa/L0_cmdline_trace/test.sh, qa/L0_trace/opentelemetry_unittest.py, qa/L0_trace/test.sh, qa/L0_trace/trace_endpoint_test.py, python/openai/tests/conftest.py, src/tracer.cc, src/tracer.h, python/openai/requirements-test.txt…）

## 1. Identify the runner, lifecycle, and fixtures

```json
{
  "runner": "Bash 的 `qa/L0_*/test.sh` 是顶层运行器（runner）：每个 `L0_*` 目录就是一个真实场景，脚本负责启动 `tritonserver`、调用客户端、汇总结果。Python 用例再由 `unittest` 或 `pytest` 执行；`python/openai/tests` 明确使用 `pytest 8.1.1`、`pytest-asyncio 0.23.8`，并用 `fastapi.testclient.TestClient` 测 FastAPI。选 Bash 是因为这套测试本质是部署级集成测试，直接复用启动服务、curl/gRPC 脚本最贴近真实运行方式。",
  "test_data": "没有统一的数据工厂；`qa/L0_*/test.sh` 用 `cp` 从 `/data/inferenceserver/${REPO_VERSION}/qa_model_repository` 复制模型，再用 `sed` 改写 `config.pbtxt` 和模型目录来造场景数据；Python 测试用 `numpy` 数组和 `tritonclient` 的 `InferInput` 在用例内就地构造输入。",
  "network_stubbing": "无——这是端到端集成测试，测试自己启动本地 `tritonserver`（`qa/common/util.sh` 的 `run_server`）或 `OpenAIServer`/FastAPI `TestClient`，然后用真实 HTTP/gRPC 调本地服务，不伪造外部网络。",
  "assertion_helpers": "Bash 侧用 `RET` 标记、`assert_curl_success`/`assert_curl_failure`、`assert_server_startup_failed` 和日志 `grep`；Python 侧用 `unittest.TestCase`、`np.testing.assert_*`，并继承 `qa/common/test_util.py` 的 `TestResultCollector`；部分共享内存测试用 `shm_util.ShmLeakDetector`。",
  "lifecycle": [
    "读取环境变量（如 `NVIDIA_TRITON_SERVER_VERSION`、`CUDA_VISIBLE_DEVICES`）和命令行版本参数",
    "`source ../common/util.sh`，清理旧日志、模型目录和测试产物",
    "复制/改写模型仓库与 `config.pbtxt`，准备本次场景的模型和输入数据",
    "`run_server` 启动本地 `tritonserver`；若 `SERVER_PID` 为 0，则打印服务日志并失败退出",
    "运行客户端：`python3` 的 `unittest`/`pytest` 用例，或 `tritonclient`、`curl`、C++ client 发 HTTP/gRPC 请求",
    "做断言：检查返回码、服务日志、`trace_summary.py` 汇总、curl 响应、推理统计指标、共享内存泄漏等",
    "`kill $SERVER_PID` 并 `wait`，关闭 `setUp`/fixture 启动的子进程，汇总 `RET`",
    "打印 `Test Passed` 或 `Test FAILED`，用 `exit $RET` 输出最终报告/退出码"
  ],
  "shared_setup": "`qa/common/util.sh` 提供 `run_server`、`kill_server` 等，几乎每个 `qa/L0_*/test.sh` 都会 source 它；`qa/common/test_util.py` 提供 `TestResultCollector` 供 Python 测试继承；`python/openai/tests/conftest.py` 提供 pytest 的共享夹具（fixtures）：`tool_call_parser`、`backend`、`model`、`model_repository`、`tokenizer_model`、`server`、`fastapi_client_class_scope` 等，并用 `pytest_collection_modifyitems` 把 openai 测试排在 FastAPI 测试前，避免 GPU 内存冲突。"
}
```

## 2. Map what's tested, and what isn't

```json
{
  "pairs": [
    {
      "source": "src/tracer",
      "test": "qa/L0_cmdline_trace",
      "count": 8,
      "tier": "COOL"
    },
    {
      "source": "src/tracer",
      "test": "qa/L0_trace",
      "count": 8,
      "tier": "COOL"
    }
  ],
  "unpaired": [
    {
      "folder": "qa/L0_additional_dependency_dirs",
      "tests": "Windows 上 TensorRT 模型依赖目录的解析和优先级，共 11 个场景"
    },
    {
      "folder": "qa/L0_async_work_queue",
      "tests": "异步工作队列的 C++ 单元测试，1 个可执行测试"
    },
    {
      "folder": "qa/L0_backend_bls",
      "tests": "BLS（模型内部调用模型）示例后端的端到端冒烟测试，1 个客户端用例"
    },
    {
      "folder": "qa/L0_backend_config",
      "tests": "后端配置解析、默认 default-max-batch-size、ONNX Runtime 批处理开关和配置不被覆盖，约 12 个场景"
    },
    {
      "folder": "qa/L0_backend_fastertransformer",
      "tests": "FasterTransformer T5 模型单请求推理冒烟测试，1 个请求用例"
    },
    {
      "folder": "qa/L0_backend_identity",
      "tests": "identity 后端的回显正确性：多种 dtype/形状、动态批处理、统计和 Prometheus 指标，约 10 个场景"
    },
    {
      "folder": "qa/L0_backend_onnxruntime",
      "tests": "ONNX Runtime 后端的 BF16 推理与 io_pooling（输入输出池化）行为，覆盖 CPU/GPU、开/关/默认配置和无内存池回退；可见 8 个 test 方法"
    },
    {
      "folder": "qa/L0_backend_output_detail",
      "tests": "后端输出细节的 C++ 单元测试，1 个可执行测试"
    },
    {
      "folder": "qa/L0_backend_python",
      "tests": "Python 后端的共享内存泄漏、GPU/DLPack 张量错误、异步推理、非正常退出、多文件模型和环境变量传播；可见 5 个 test 方法，shell 还覆盖多个模型场景"
    },
    {
      "folder": "qa/L0_backend_release",
      "tests": "动态批处理和序列批处理调度器在延迟释放后端时仍能正确完成请求，4 个场景"
    },
    {
      "folder": "qa/L0_backend_tutorial",
      "tests": "minimal/recommended 后端教程示例的输出与批处理日志，2 个示例"
    },
    {
      "folder": "python/openai/tests",
      "tests": "OpenAI 兼容服务的 pytest 夹具和环境选择（vLLM/TensorRT-LLM、模型库、tokenizer）；抓取内容只有 conftest，没有可计数用例"
    }
  ],
  "untested": []
}
```

## 3. Read one real test by its arrange-act-assert shape

```json
{
  "idioms": [
    {
      "idiom": "unit",
      "location": "qa/L0_async_work_queue/test.sh:30",
      "code": "set +e\n$ASYNC_WORK_QUEUE_TEST >>$TEST_LOG 2>&1\nif [ $? -ne 0 ]; then\n    echo -e \"\\n***\\n*** Test Failed\\n***\"\n    RET=1\nfi\nset -e\n\nif [ $RET -eq 0 ]; then\n    echo -e \"\\n***\\n*** Test Passed\\n***\"\nelse\n    cat $TEST_LOG\n    echo -e \"\\n***\\n*** Test FAILED\\n***\"\nfi\n\nexit $RET",
      "orientation": "这是 C++ 单元测试的 shell 包装：把单元测试二进制的输出写进日志，只看退出码决定成功失败。它安排日志与返回码，执行 async_work_queue_test，断言进程返回 0。"
    },
    {
      "idiom": "integration",
      "location": "qa/L0_trace/trace_endpoint_test.py:75",
      "code": "def test_http_get_settings(self):\n    # Model trace settings will be the same as global trace settings since\n    # no update has been made.\n    initial_settings = {\n        \"trace_file\": \"global_unittest.log\",\n        \"trace_level\": [\"TIMESTAMPS\"],\n        \"trace_rate\": \"1\",\n        \"trace_count\": \"-1\",\n        \"log_frequency\": \"0\",\n        \"trace_mode\": \"triton\",\n    }\n    triton_client = httpclient.InferenceServerClient(\"localhost:8000\")\n    self.assertEqual(\n        initial_settings,\n        triton_client.get_trace_settings(model_name=\"simple\"),\n        \"Unexpected initial model trace settings\",\n    )\n    self.assertEqual(\n        initial_settings,\n        triton_client.get_trace_settings(),\n        \"Unexpected initial global settings\",\n    )\n    try:\n        triton_client.get_trace_settings(model_name=\"does-not-exist\")\n    except Exception as ex:\n        self.assertIn(\n            \"Request for unknown model : does-not-exist\",\n            ex.message(),\n        )",
      "orientation": "直接通过 HTTP 客户端访问真实 Triton 的 trace 设置 API，先读取初始全局和模型设置，再请求不存在的模型并断言错误信息。它验证 API 合约，而不是内部函数。"
    },
    {
      "idiom": "end-to-end",
      "location": "qa/L0_backend_bls/test.sh:72",
      "code": "# Run the server with all the required models.\nrun_server\nif [ \"$SERVER_PID\" == \"0\" ]; then\n    echo -e \"\\n***\\n*** Failed to start $SERVER\\n***\"\n    cat $SERVER_LOG\n    exit 1\nfi\n\nset +e\nbackend/examples/clients/bls_client >> $CLIENT_LOG 2>&1\nif [ $? -ne 0 ]; then\n    echo \"Failed: Client test had a non-zero return code.\"\n    RET=1\nfi\n\ngrep \"PASS\" $CLIENT_LOG\nif [ $? -ne 0 ]; then\n    echo -e \"\\n***\\n*** bls_test.py FAILED. \\n***\"\n    cat $CLIENT_LOG\n    cat $SERVER_LOG\n    RET=1\nfi\nset -e\n\nkill $SERVER_PID\nwait $SERVER_PID",
      "orientation": "构建并启动带 BLS 后端的 Triton 服务，运行真实客户端请求模型，grep 客户端日志里的 PASS，最后关闭服务。它从服务启动到客户端输出走完整链路。"
    },
    {
      "idiom": "factory",
      "location": "qa/L0_trace/opentelemetry_unittest.py:52",
      "code": "def prepare_data(client, is_binary=True):\n    inputs = []\n    dim = 16\n    input_data = np.arange(dim, dtype=np.int32)\n    inputs.append(client.InferInput(\"INPUT0\", [1, dim], \"INT32\"))\n    inputs.append(client.InferInput(\"INPUT1\", [1, dim], \"INT32\"))\n\n    # Initialize the data\n    input_data = np.expand_dims(input_data, axis=0)\n\n    if is_binary:\n        inputs[0].set_data_from_numpy(input_data)\n        inputs[1].set_data_from_numpy(input_data)\n    else:\n        inputs[0].set_data_from_numpy(input_data, binary_data=is_binary)\n        inputs[1].set_data_from_numpy(input_data, binary_data=is_binary)\n\n    return inputs",
      "orientation": "prepare_data 是测试数据工厂：按固定 16 维 int32 数组创建两个 Triton 输入对象，并可选择 binary 模式。多个测试复用同一份输入构造逻辑。"
    },
    {
      "idiom": "shared-setup",
      "location": "qa/L0_backend_onnxruntime/io_pooling_test.py:58",
      "code": "    def setUp(self):\n        self.client_ = grpcclient.InferenceServerClient(\"localhost:8001\")\n        self.rs_ = np.random.RandomState(0)",
      "orientation": "setUp 在每组测试前创建 gRPC 客户端和固定随机数生成器，让后续测试共享同一套初始对象，避免重复样板代码。"
    },
    {
      "idiom": "plugin",
      "location": "qa/L0_backend_python/test_infer_shm_leak.py:55",
      "code": "    def test_shm_leak(self):\n        self._shm_leak_detector = shm_util.ShmLeakDetector()\n        model_name = os.environ.get(\"MODEL_NAME\", \"default_model\")\n\n        try:\n            with self._shm_leak_detector.Probe() as shm_probe:\n                self._run_unittest(model_name)\n        except AssertionError as e:\n            if \"Known shared memory leak of 480 bytes detected\" in str(e):\n                pytest.exit(str(e), returncode=ALLOWED_FAILURE_EXIT_CODE)\n            else:\n                raise e",
      "orientation": "这是 Python backend 插件的测试：用 gRPC 调用模型，让模型内部跑测试，并用 ShmLeakDetector 检查共享内存是否泄漏；已知 480 字节泄漏被显式标记为允许失败。"
    }
  ]
}
```
