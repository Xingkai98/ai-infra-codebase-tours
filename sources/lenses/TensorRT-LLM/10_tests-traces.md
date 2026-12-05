# 测试与 Trace — TensorRT-LLM

> Lens：`ch16-tests-traces` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（.claude/skills/trtllm-test-specialist/references/benchmark_config_template.yaml, .claude/skills/trtllm-test-specialist/scripts/generate_benchmark_config.py, tests/microbenchmarks/attention_perf/conftest.py, tests/microbenchmarks/bench_moe/conftest.py, tests/microbenchmarks/bench_moe/specs.py, tests/microbenchmarks/bench_moe/test_v4_trace_discrete.py, tests/microbenchmarks/bench_moe/v4_trace_cases.json, tests/conftest.py…）

## 1. Identify the runner, lifecycle, and fixtures

```json
{
  "runner": "pytest 负责发现并运行 tests/ 下的 Python 测试，C++ 微基准用 Google Benchmark（<benchmark/benchmark.h>、::benchmark::Fixture）；测试分布在 tests/、agent-flow/tests/ 和 cpp/micro_benchmarks/。pytest 的 conftest、marker、fixture 能把跨目录共享逻辑集中起来，Google Benchmark 则适合 C++ 内核级计时。",
  "test_data": "pytest fixture 加内联字面量/JSON/dataclass：agent-flow/tests/conftest.py 的 tmp_git_repo fixture 造临时 git 仓库；tests/microbenchmarks/bench_moe/specs.py 用 dataclass 和 BUILT_IN_MODELS 造 MoE 配置；test_v4_trace_discrete.py 的 _build_traced_moe 从 trace JSON 造单 GPU 替代模块。",
  "assertions": "Python 侧主要用 pytest 原生 assert，配合 pytest.skip/pytest.fail 和 torch.testing.assert_close 做 GPU 数值比较；C++ 侧用 TLLM_CHECK/TLLM_CHECK_WITH_INFO 做前置条件检查。",
  "parallel_and_ci": "分布式和性能测试依赖 mpi4py/MPIPoolExecutor、torch.distributed/torchrun、CUPTI 与 CUDA Graph；Jenkins 用 jenkins/scripts/collect_pytest.py 做带超时重试的 pytest 收集，用 pytest_timeout_evidence.py 保留超时证据。",
  "lifecycle": [
    "pytest 启动并加载 tests/conftest.py：把 tests/ 加入 sys.path，显式挂载 session_reuse_hooks 和 session_prefetcher_hooks。",
    "收集阶段：microbenchmark 子目录 conftest 注册 discrete/continuous marker 并补充额外 import path，例如 attention_perf/conftest.py、bench_moe/conftest.py。",
    "会话级 setup：session reuse/prefetch 的 pytest_configure 初始化；CI 侧可先通过 collect_pytest.py 跑 --collect-only 并按超时重试。",
    "每个测试 setup：pytest_runtest_setup 调用 reuse/prefetch 的 setup；需要时实例化 fixture，例如 tmp_git_repo 或 module 级 autouse 的 _cupti_before_any_cuda_context。",
    "运行测试体：构造张量、模型、临时仓库或 benchmark 输入，执行断言；GPU 微基准可能用 CUPTI、CUDA Graph、MPI 计时。",
    "teardown 与报告：pytest_runtest_teardown 调用 reuse teardown，失败时 pytest_runtest_logreport 触发池清理，logfinish/sessionfinish 收尾并输出 pass/fail 报告。"
  ],
  "shared_setup": "tests/conftest.py —— 对 tests/ 下未自带 rootdir 的目录统一接入 session_reuse_hooks 和 session_prefetcher_hooks；tests/microbenchmarks/attention_perf/conftest.py 与 bench_moe/conftest.py 注册 marker；agent-flow/tests/conftest.py 清理 git 环境变量并提供 tmp_git_repo fixture。"
}
```

## 2. Map what's tested, and what isn't

## 先说这份套件在怕什么

读完这批文件，最直接的感受是：**这个仓库的"测试"绝大多数是性能基准（benchmark），不是通过/失败的检查。**

打个比方：一般测试套件像体检——量血压、验血，超范围就报警；这里的套件像秒表——只记录"跑完这一步用了几微秒"，然后把数字存成 JSON 给人看。真正会 `fail` 的东西很少，而且集中在"某个后端被悄悄换成了慢的实现"这类结构性退化上（`test_v4_trace_discrete.py` 里说得很直白：*"is the same implementation still being selected"*，而不是"how fast is it"）。

对使用者的含义是：**功能正确性的护栏比性能护栏薄。** 一个 kernel 算错数，很多时候只有人肉打开 benchmark 的参考比对才会发现；但一个 kernel 被 fallback 到通用实现，会立刻被 launch-count 断言抓住。

另一个信号：CI 里决定"跑哪些测试"的那段代码(`jenkins/scripts/collect_pytest.py`、`pytest_timeout_evidence.py`)本身**没有任何测试**——管测试的东西没人测。

## 配对结果

```json
{
  "pairs": [
    {
      "source": "tensorrt_llm/_torch/moe",
      "test": "tests/microbenchmarks/bench_moe",
      "count": 1,
      "tier": "COOL"
    },
    {
      "source": "cpp/tensorrt_llm/kernels/moe",
      "test": "cpp/micro_benchmarks",
      "count": 0,
      "tier": "COOL"
    },
    {
      "source": "agent-flow",
      "test": "agent-flow/tests",
      "count": 0,
      "tier": "COOL"
    }
  ],
  "unpaired": [
    {
      "folder": "tests/microbenchmarks",
      "tests": "跨模块的性能秒表集合，没有一一对应的源码目录：all_reduce.py（集合通信）、bench_moe_comm.py（MoE dispatch/combine）、bench_block_causal_attention.py（视觉生成 KV cache 注意力）、bench_fp4_mla_decode.py（FP4 MLA 解码）、bench_wan_vae.py（VAE 编解码）、dsv4_block_table_perf.py 与 kimi_k3_attn_res_add_rmsnorm.py（自定义算子 vs torch 参考）、minimax_all_reduce.py、minimax_m3_index_decode_score.py、beam_search_lrm_perf.py。多数是 __main__ 脚本，pytest 收集不到，也不进 CI 门禁"
    },
    {
      "folder": "tests/microbenchmarks/attention_perf",
      "tests": "只有 conftest.py 给 discrete/continuous 两个 marker 注册名字；真正跑基准的用例体不在这批爬取内容里"
    },
    {
      "folder": "tests/ (root conftest)",
      "tests": "不测产品代码，只把 session 复用（复用已启动的 MPI 进程池）和 session 预取（提前拉下一批依赖）两个插件挂到所有 tests/ 子目录上"
    },
    {
      "folder": "jenkins/scripts",
      "tests": "测试基础设施而非被测对象：collect_pytest.py 带超时和重试地跑 pytest --collect-only 并保存每次尝试的日志，pytest_timeout_evidence.py 从日志里解析结构化超时证据、只保留仍未跑完的用例记录。这是"管测试的脚本"，本身没有测试"
    },
    {
      "folder": ".claude/skills/trtllm-test-specialist",
      "tests": "不是测试，是给人/agent 用的基准配置生成器：benchmark_config_template.yaml 是 SLURM + 聚集/分离式推理的配置模板，generate_benchmark_config.py 从模板或已有配置生成 YAML。属于工具链"
    }
  ],
  "untested": [
    "tensorrt_llm/_torch/moe/fused_moe/communication —— 只在 bench_moe_comm.py 里被计时，该脚本自述"仅基准通信 kernel"，没有比对 dispatch/combine 的输出数值",
    "tensorrt_llm/_torch/attention/backends/fmha/beam_shared_prefix —— beam_search_lrm_perf.py 只报 prompts_per_s 和 iteration 计数，没有正确性断言；库开/关两个 arm 的答案是否一致无人检查",
    "tensorrt_llm/_torch/distributed 的 MiniMaxAllReduceRMS 路径 —— minimax_all_reduce.py 只测时延；同目录 all_reduce.py 对普通 allreduce 有 assert_close，但 MiniMax 的 forward_qk 没有",
    "tensorrt_llm/_torch/visual_gen/modules/vae/parallel_vae_interface —— 多卡切分包装只在 bench_wan_vae.py 的 torchrun 路径里被用到，精度比对是对整个 VAE 做的，没有单独验证切分后的等价性",
    "jenkins/scripts（作为被测对象）—— collect_pytest.py 的重试/清理逻辑、pytest_timeout_evidence.py 的 JSON 解析与去重逻辑，没有任何单元测试覆盖"
  ]
}
```

## 两点必须说清楚的前提

1. **count 是"爬到的条数",不是全量。** `test_v4_trace_discrete.py` 和 `mixtureOfExpertsBackendBenchmarkFixture.h` 都在文件中途被截断；前者可见的只有 `test_v4_moe_backend_honored` 一个用例，后者的 `BENCHMARK(...)` 注册宏一行都没露出来，所以记 0。`agent-flow/tests` 同样——conftest 的 docstring 明确提到真正的用例在 `tests/test_git_worktree.py`，那个文件没进这批爬取。

2. **所有可见配对都是 COOL，不是因为它们不重要，而是因为它们不是 pytest 用例。** 如果换成"每微秒被盯几次"来排 tier，`bench_moe` 和 `cpp/micro_benchmarks` 会是全仓最热的地方——MoE 的 grouped GEMM 占一次 decode 迭代 GPU 时间的 32%+17%（见 `v4_trace_cases.json` 的 `share_of_iteration`），团队显然最怕这里变慢。这个信息用测试条数是量不出来的，也正是"用 count 当恐惧代理"这个启发式在本仓库会失灵的地方。

## 3. Read one real test by its arrange-act-assert shape

```json
[
  {
    "idiom": "unit（自定义算子对拍）",
    "location": "tests/microbenchmarks/dsv4_block_table_perf.py:224",
    "code": "def _run_case(\n    name: str, reference_fn: Callable, custom_fn: Callable, fn_args: tuple, args: argparse.Namespace\n) -> None:\n    reference_fn = _maybe_compile(reference_fn, args.reference)\n    reference_output = fn_args[-1]\n    custom_output = args.inputs[\"custom_output\"]\n    custom_args = (*fn_args[:-1], custom_output)\n\n    reference_fn(*fn_args)\n    custom_fn(*custom_args)\n    torch.cuda.synchronize()\n    if not torch.equal(custom_output, reference_output):\n        mismatch = (custom_output != reference_output).nonzero()\n        first = mismatch[0].tolist() if mismatch.numel() > 0 else []\n        raise AssertionError(f\"{name}: custom output differs from reference at {first}\")\n\n    reference_ms = _time_cuda(reference_fn, fn_args, args.warmup, args.iters)\n    custom_ms = _time_cuda(custom_fn, custom_args, args.warmup, args.iters)\n    print(\n        f\"{name}: reference={reference_ms:.4f} ms  custom={custom_ms:.4f} ms  \"\n        f\"speedup={reference_ms / custom_ms:.3f}x\"\n    )",
    "orientation": "先准备参考实现和自定义算子实现，让它们分别写入 reference_output 和 custom_output；各跑一次后，用 torch.equal 断言自定义输出与参考输出完全一致，再计时比较。"
  },
  {
    "idiom": "factory（CaseInputs 数据工厂）",
    "location": "tests/microbenchmarks/kimi_k3_attn_res_add_rmsnorm.py:55",
    "code": "def _make_inputs(num_candidates: int) -> CaseInputs:\n    device = torch.device(\"cuda\")\n    shape = (1, 1, HIDDEN_SIZE)\n    prefix_sum = torch.empty(shape, dtype=torch.bfloat16, device=device).uniform_(-0.05, 0.05)\n    attention_output = torch.empty(shape, dtype=torch.bfloat16, device=device).uniform_(-0.05, 0.05)\n    block_residual = torch.empty(\n        (num_candidates - 1, *shape),\n        dtype=torch.bfloat16,\n        device=device,\n    ).uniform_(-0.05, 0.05)\n    res_weight = torch.empty(HIDDEN_SIZE, dtype=torch.bfloat16, device=device).uniform_(-0.02, 0.02)\n    score_rms_weight = torch.empty(HIDDEN_SIZE, dtype=torch.bfloat16, device=device).uniform_(\n        0.98, 1.02\n    )\n    output_rms_weight = torch.empty(HIDDEN_SIZE, dtype=torch.bfloat16, device=device).uniform_(\n        0.98, 1.02\n    )\n    return CaseInputs(\n        prefix_sum=prefix_sum,\n        attention_output=attention_output,\n        block_residual=block_residual,\n        res_weight=res_weight,\n        score_rms_weight=score_rms_weight,\n        output_rms_weight=output_rms_weight,\n    )",
    "orientation": "用固定设备、形状和均匀分布造出 CaseInputs（prefix、attention output、残差权重等），让每个 benchmark case 拿到同一套可复现输入；它只负责造数据，断言在 _benchmark_case 里。"
  },
  {
    "idiom": "shared-setup（module 级 fixture）",
    "location": "tests/microbenchmarks/bench_moe/test_v4_trace_discrete.py:221",
    "code": "@pytest.fixture(scope=\"module\", autouse=True)\ndef _cupti_before_any_cuda_context():\n    \"\"\"Register CUPTI before the first test builds anything on the GPU.\n\n    cupti.py:117 needs exactly 2*iters CUDA_EVENT records and returns None\n    otherwise, which collapses the whole breakdown to empty lists. Its own\n    diagnostic names the cause: \"Most likely CUPTI was registered after CUDA\n    context creation.\" That is what happened on build #44 -- the backend test\n    runs first, builds a module on cuda, and by the time a later test called\n    _try_init_cupti the context already existed, so both kernel-level tests saw\n    0 kernels. Doing it here, once, before any test body, keeps the ordering\n    right no matter which tests get selected.\n    \"\"\"\n    if not torch.cuda.is_available():\n        yield None\n        return\n    from .timing.cupti import _try_init_cupti\n\n    yield _try_init_cupti()",
    "orientation": "模块级 autouse fixture 在任何测试碰 GPU 前先注册 CUPTI；如果 CUDA 不可用就 yield None，否则 yield _try_init_cupti()。这保证后面的 kernel 捕获不会因为 CUDA context 先创建而失效。"
  },
  {
    "idiom": "system spec（manifest 校验）",
    "location": "tests/microbenchmarks/bench_moe/test_v4_trace_discrete.py:130",
    "code": "def _manifest() -> dict:\n    if not _MANIFEST_PATH.exists():\n        pytest.skip(\n            f\"{_MANIFEST_PATH.name} absent; run tools/gen_module_cases.py \"\n            \"against a layer-wise artifact directory to generate it\"\n        )\n    m = json.loads(_MANIFEST_PATH.read_text(encoding=\"utf-8\"))\n    dims = m.get(\"derived_dims\")\n    if not dims or not dims.get(\"consistent\"):\n        pytest.skip(\n            \"manifest carries no self-consistent hidden/intermediate pair \"\n            f\"({dims}); the traced shapes are not the gate-up/down pair this \"\n            \"file assumes, so building a module from them would guard the wrong \"\n            \"thing. Regenerate, or extend gen_module_cases.py for this layout.\"\n        )\n    if not m.get(\"experts_per_rank\"):\n        pytest.skip(\"manifest has no grouped GEMM, so no experts-per-rank to mirror\")\n    return m",
    "orientation": "读取自动生成的 v4_trace_cases.json，先检查 derived_dims.consistent 和 experts_per_rank；缺文件或形状不自洽就 pytest.skip，避免拿错误 case 去守护。"
  },
  {
    "idiom": "model spec（ModelSpec 组装）",
    "location": "tests/microbenchmarks/bench_moe/test_v4_trace_discrete.py:185",
    "code": "    model = ModelSpec(\n        name=\"custom\",\n        num_experts=m[\"experts_per_rank\"],\n        top_k=ref.top_k,\n        hidden_size=d[\"hidden_size\"],\n        intermediate_size=d[\"intermediate_size\"],\n        quant_algo=\"FP8_BLOCK_SCALES\",  # the trace shows fp8_e4m3 in -> bf16 out\n        routing_method=ref.routing_method,\n    )",
    "orientation": "从 trace 里拿 experts_per_rank 和 hidden/intermediate 尺寸，从 checked-in 的 deepseek_v4_flash 借 top_k/routing，拼成一个自定义 ModelSpec；后面用它构建真实 MoE 模块。"
  },
  {
    "idiom": "plugin（conftest 钩子分发）",
    "location": "tests/conftest.py:29",
    "code": "def pytest_configure(config):\n    _reuse.pytest_configure(config)\n    _prefetch.pytest_configure(config)\n\n\ndef pytest_runtest_setup(item):\n    _reuse.pytest_runtest_setup(item)\n    _prefetch.pytest_runtest_setup(item)\n\n\ndef pytest_runtest_teardown(item):\n    _reuse.pytest_runtest_teardown(item)\n\n\ndef pytest_runtest_logreport(report):\n    # Reuse's failure fence (drain pools after a failed test); previously not\n    # wired in the fallback dirs at all.\n    _reuse.pytest_runtest_logreport(report)\n\n\ndef pytest_runtest_logfinish(nodeid, location):\n    _reuse.pytest_runtest_logfinish(nodeid, location)\n\n\ndef pytest_sessionfinish(session, exitstatus):\n    _reuse.pytest_sessionfinish(session, exitstatus)\n    _prefetch.pytest_sessionfinish(session, exitstatus)",
    "orientation": "在根 tests/conftest.py 里把 session-reuse 和 prefetch 两个 pytest 插件的手动分发到 configure/setup/teardown/logreport/sessionfinish 钩子，让没有自己 conftest 的 tests 子树也自动复用 MPI session。"
  }
]
```
