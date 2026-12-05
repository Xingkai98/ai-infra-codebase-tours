# 测试与 Trace — PyTorch

> Lens：`ch16-tests-traces` · 模型 `deepseek-flash` · 2026-12-06
> 选读文件：24 个（benchmarks/fastrnns/conftest.py, pytest.ini, test/conftest.py, test/pytest_shard_custom.py, test/test_compile_benchmark_util.py, test/test_dynamic_spec_make_fx.py, test/test_functional_autograd_benchmark.py, test/test_gpu_trace.py…）

## 1. Identify the runner, lifecycle, and fixtures

```json
{
  "runner": "pytest 负责发现和调度测试；大量用例写成 `unittest.TestCase`，`run_tests()` 支持单文件直跑。选它是为了接入 PyTorch 已有的 device/dtype/op 参数化、CI 分片和 JUnit 报告插件。",
  "test_data": "张量和算子用例由 `torch.testing._internal` 生成：`@ops`、`@dtypes`、`@dtypesIfCPU`、`instantiate_device_type_tests`、`make_tensor`、`spectral_funcs`；简单模型和输入多数直接内联构造。FastRNN benchmark 则通过 fixture 构建模型。",
  "fixtures": "`benchmarks/fastrnns/test_bench.py` 的 `modeldef` fixture（`scope='class'`）用 `net_name` 构建 RNN；`benchmarks/fastrnns/conftest.py` 的 `pytest_generate_tests` 参数化 `net_name`。主 `test/` 树更常用 `unittest.TestCase.setUp` / `tearDown`。",
  "assertion_helpers": "PyTorch `TestCase` 提供 `assertEqual`、`assertExpectedInline`、`assertRaisesRegex`，数值比较常用 `torch.testing.assert_close`；`pytest.ini` 设置 `--assert=plain`，避免 pytest 断言重写在 CI 导入差异下出问题。",
  "mocking": "`unittest.mock` 用来替换 import、subprocess、GPU trace 回调等外部副作用；这里不是网络拦截。",
  "sharding": "自定义 `PytestShardPlugin` 在 `test/pytest_shard_custom.py`，按 nodeid 的 sha256 分片；CI 通过 `--shard-id` / `--num-shards` 拆并行任务。",
  "reporting": "`test/conftest.py` 的 `LogXMLReruns` 输出带 rerun 信息的 JUnit XML（`--junit-xml-reruns`）；终端用 `pytest.ini` 的 `-rEfX` 汇总错误、失败和预期失败。",
  "lifecycle": [
    "读取 `pytest.ini`：设置 `testpaths=test`、`addopts`、markers、`xfail_strict` 等。",
    "pytest 启动并加载 `test/conftest.py`：`parse_cmd_line_args()` 和 `pytest_configure()` 注册 JUnit rerun、stepcurrent、shard、nodeid、硬件分类、serial 报告、multigpu 过滤等插件。",
    "收集 `test/` 下的测试：`unittest.TestCase` 类、`instantiate_device_type_tests`、`@ops` / `@dtypes` 生成设备、dtype、算子变体；benchmark 子树用 `pytest_generate_tests` 参数化 `net_name`。",
    "对收集结果过滤或分片：`pytest_collection_modifyitems` 处理 `--hw-classification`、`--nodeid-file`、`-m serial` / `-m multigpu`，并由 `PytestShardPlugin` 分配给当前 shard。",
    "建立测试上下文：pytest fixture（如 `modeldef`）和 `unittest.TestCase.setUp` 创建模型、mock、设备状态。",
    "执行测试方法和断言。",
    "清理现场：`unittest.TestCase.tearDown` 或 fixture finalizer 释放资源；serial 报告插件记录数量。",
    "输出报告：JUnit XML（含 rerun 信息）和终端 pass/fail 汇总。"
  ],
  "shared_setup": "`test/conftest.py` — 全局 pytest 插件、CLI 选项、收集过滤和 JUnit rerun 配置；多数用例还继承 `torch.testing._internal.common_utils.TestCase` 并用 `instantiate_device_type_tests` 生成设备变体。`benchmarks/fastrnns/conftest.py` 与 `benchmarks/fastrnns/test_bench.py` 为 benchmark 子树提供 `net_name` 参数化和 `modeldef` fixture。"
}
```

## 2. Map what's tested, and what isn't

按爬取内容统计：`def test_*` 和 C++ `TEST(...)` 各算 1 个测试；pytest 参数化未展开；被截断文件只计可见部分。

```json
{
  "pairs": [
    {
      "source": "torch/utils/benchmark/utils",
      "test": "test/test_compile_benchmark_util.py",
      "count": 1,
      "tier": "COOL"
    },
    {
      "source": "torch/fx/experimental",
      "test": "test/test_dynamic_spec_make_fx.py",
      "count": 13,
      "tier": "COOL"
    },
    {
      "source": "benchmarks/functional_autograd_benchmark",
      "test": "test/test_functional_autograd_benchmark.py",
      "count": 2,
      "tier": "COOL"
    },
    {
      "source": "torch/cuda + torch/xpu",
      "test": "test/test_gpu_trace.py",
      "count": 13,
      "tier": "COOL"
    },
    {
      "source": "torch/utils (_inspect.py)",
      "test": "test/test_inspect_utils.py",
      "count": 11,
      "tier": "COOL"
    },
    {
      "source": "torch/fft",
      "test": "test/test_spectral_ops.py",
      "count": 6,
      "tier": "COOL"
    },
    {
      "source": "torch/utils/ThroughputBenchmark",
      "test": "test/test_throughput_benchmark.py",
      "count": 3,
      "tier": "COOL"
    },
    {
      "source": ".github/scripts/pytest_caching_utils.py",
      "test": ".github/scripts/test_pytest_caching_utils.py",
      "count": 4,
      "tier": "COOL"
    },
    {
      "source": "benchmarks/dynamo",
      "test": "benchmarks/dynamo/test.py",
      "count": 7,
      "tier": "COOL"
    },
    {
      "source": "benchmarks/fastrnns",
      "test": "benchmarks/fastrnns/test.py + benchmarks/fastrnns/test_bench.py",
      "count": 4,
      "tier": "COOL"
    },
    {
      "source": "torch/csrc/jit/runtime/static",
      "test": "benchmarks/static_runtime",
      "count": 15,
      "tier": "COOL"
    }
  ],
  "unpaired": [
    {
      "folder": "benchmarks/operator_benchmark",
      "tests": "算子 benchmark harness：导入大量 pt/*_test.py 基准，测量算子性能，不对应单一 source 文件夹。"
    },
    {
      "folder": "benchmarks/sparse",
      "tests": "shell benchmark：在 USE_MKL=1/0 下对比 sparse SpMM/SpMV 性能，不对应单一 source 文件夹。"
    },
    {
      "folder": "test 基础设施（test/conftest.py、test/pytest_shard_custom.py、pytest.ini）",
      "tests": "pytest 分片、rerun XML、硬件分类过滤和测试选择等测试运行器基础设施，不是产品行为。"
    }
  ],
  "untested": []
}
```

## 3. Read one real test by its arrange-act-assert shape

```json
[
  {
    "idiom": "unit test",
    "location": "test/test_inspect_utils.py:37",
    "code": "    def test_positional_or_keyword_and_defaults(self):\n        def f(a, b=1, c=2):\n            pass\n\n        sig = inspect.signature(f)\n        self._assert_fast_bind_matches_sig_bind(sig, (10,), {\"c\": 3})\n        self._assert_fast_bind_matches_sig_bind(sig, (10, 20), {})\n        self._assert_fast_bind_matches_sig_bind(sig, (), {\"a\": 1})",
    "orientation": "先构造一个带默认值的普通函数并取出它的签名，再用三组不同参数分别调用 `_fast_bind`，最后通过共享断言助手确认它和 Python 自带的 `Signature.bind` 结果一致。"
  },
  {
    "idiom": "integration test",
    "location": "test/test_gpu_trace.py:34",
    "code": "    def test_event_creation_callback(self, device):\n        self.gpu_trace.register_callback_for_event_creation(self.mock)\n\n        event = torch.get_device_module(device).Event()\n        event.record()\n        self.mock.assert_called_once_with(event._as_parameter_.value)",
    "orientation": "先把一个 mock（替身对象）注册成 GPU 事件创建回调，再真的创建一个设备事件并记录它，最后断言回调收到的是该事件的底层句柄。"
  },
  {
    "idiom": "end-to-end test",
    "location": "test/test_functional_autograd_benchmark.py:63",
    "code": "    def test_fast_tasks(self, device):\n        fast_tasks = [\n            \"resnet18\",\n            \"ppl_simple_reg\",\n            \"ppl_robust_reg\",\n            \"wav2letter\",\n            \"transformer\",\n            \"multiheadattn\",\n        ]\n\n        benchmark_device = torch.device(device)\n        gpu = -1 if benchmark_device.type == \"cpu\" else benchmark_device.index or 0\n        for task in fast_tasks:\n            self._test_runner(task, gpu)",
    "orientation": "先列出几个快速基准模型，再按当前设备决定 GPU 编号，然后逐个调用 `_test_runner` 启动外部基准脚本并检查它成功退出且写出了结果文件。"
  },
  {
    "idiom": "test-data factory",
    "location": "benchmarks/fastrnns/conftest.py:6",
    "code": "default_rnns = [\"cudnn\", \"aten\", \"py\"]\ndefault_cnns = [\"resnet18\", \"resnet50\"]\nall_nets = default_rnns + default_cnns\n\n\ndef pytest_generate_tests(metafunc):\n    if metafunc.cls.__name__ == \"TestBenchNetwork\":\n        metafunc.parametrize(\"net_name\", all_nets, scope=\"class\")",
    "orientation": "先把 RNN 和 CNN 名称合并成测试数据集合，再在 pytest 收集测试时只给 `TestBenchNetwork` 按类参数化 `net_name`；这样同一组测试会自动跑遍每个网络名。"
  },
  {
    "idiom": "shared-setup",
    "location": "test/test_dynamic_spec_make_fx.py:70",
    "code": "    def setUp(self):\n        super().setUp()\n        _reset_uid_counter()\n\n    def test_no_params_spec_short_circuits(self):\n        def f(x):\n            return x + 1\n\n        gm = make_fx(\n            f,\n            tracing_mode=\"fake\",\n            dynamic_shapes=ShapesSpec(),\n        )(torch.randn(4, 5))\n\n        # No ShapeVars declared -> dims remain static.\n        shape = _first_tensor_placeholder_shape(gm)\n        self.assertEqual(int(shape[0]), 4)\n        self.assertEqual(int(shape[1]), 5)",
    "orientation": "`setUp` 在每个测试前重置全局 `IntVar` uid 计数器，避免测试互相污染；测试本身用空 `ShapesSpec()` 追踪一个函数，最后断言没有声明动态维度时形状保持静态。"
  },
  {
    "idiom": "module test",
    "location": ".github/scripts/test_pytest_caching_utils.py:7",
    "code": "    def test_merged_lastfailed_content_with_overlap(self) -> None:\n        last_failed_source = {\n            \"tools/tests/test_foo.py::test_num1\": True,\n            \"tools/tests/test_foo.py::test_num2\": True,\n            \"tools/tests/test_bar.py::test_num1\": True,\n        }\n        last_failed_dest = {\n            \"tools/tests/test_foo.py::test_num1\": True,\n            \"tools/tests/test_car.py::test_num1\": True,\n            \"tools/tests/test_car.py::test_num2\": True,\n        }\n        last_failed_merged = {\n            \"tools/tests/test_foo.py::test_num1\": True,\n            \"tools/tests/test_foo.py::test_num2\": True,\n            \"tools/tests/test_bar.py::test_num1\": True,\n            \"tools/tests/test_car.py::test_num1\": True,\n            \"tools/tests/test_car.py::test_num2\": True,\n        }\n\n        merged = _merged_lastfailed_content(last_failed_source, last_failed_dest)\n        self.assertEqual(merged, last_failed_merged)",
    "orientation": "先准备两份有重叠项的 `lastfailed` 字典，再调用缓存合并函数，最后断言重叠项只保留一份、两份里的其他失败项都进入合并结果。"
  }
]
```
