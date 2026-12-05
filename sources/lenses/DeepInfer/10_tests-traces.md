# 测试与 Trace — DeepInfer

> Lens：`ch16-tests-traces` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（tests/conftest.py, deepinfer/model_executor/layers/tilelang_ops/conftest.py, deepinfer/testing.py, tests/__init__.py, tests/test_cuda_sync_guards.py, tests/distributed/test_expert_shuffle.py, tests/distributed/test_shm_broadcast.py, tests/engine/test_flops_estimator.py…）

## 1. Identify the runner, lifecycle, and fixtures

```json
{
  "runner": "pytest — 用 fixture、参数化、marker 和 conftest/插件体系统一跑单元、分布式与 GPU/NPU 回归，发现和扩展成本低",
  "test_data": "pytest fixture 加测试内小工厂/内联字面量（如 `_processor`、`_md`、`sequence_kwargs`、`Case` dataclass），按测试只造必要字段，避免加载真实权重",
  "assertion_helpers": "`deepinfer/testing.py` 的 `cal_diff`/`assert_close` 做张量数值对比；普通断言和 `pytest.raises` 处理结构与异常",
  "parallel_runner": "`pytest-xdist`（由 `PYTEST_XDIST_WORKER` 和 `tile_kernels...xdist_failfast` 插件配合）把 GPU 用例分发到 worker，并在 tilelang_ops 的 conftest 导入时先绑定可见 GPU",
  "process_isolation": "`tests/models/_runner.py` 的 `run_model_test` 用 spawn 子进程和独立进程组跑多卡回归，超时后杀进程组；分布式单测还用 `torch.multiprocessing.spawn`/`multiprocessing.Process` 起本地多进程",
  "plugins": "tilelang_ops/conftest.py 注册 `tile_kernels.testing.pytest.benchmark/gpu_mem/random/tilelang_warning/xdist_failfast`，为 kernel 测试补 CLI 选项、marker、基准与显存检查",
  "lifecycle": [
    "pytest 启动并读取配置，加载 root `tests/conftest.py`，注册 autouse fixture `_clean_env`",
    "进入 `tilelang_ops/` 子树时导入其 `conftest.py`：按 `PYTEST_XDIST_WORKER` 绑定 GPU，设置 `TK_*` 环境默认值，注册 `tile_kernels` 插件",
    "收集测试：pytest 默认按 `test_*.py` 发现；tilelang_ops 通过 `pytest_collect_file` 额外收集顶层含 `def test_` 的 `*.py`",
    "每个测试先执行 fixture setup：autouse `_clean_env` 快照 `os.environ`，再依次准备局部 fixture 和参数化数据",
    "运行测试体；模型/分布式回归可能由 `run_model_test` 或 `torch.multiprocessing.spawn` 拉起子进程，`pytest_runtest_call` 包装器在非 NVIDIA 后端遇到未实现 kernel 时跳过",
    "fixture teardown：局部 fixture 清理，最后 `_clean_env` 恢复环境变量并调用 `deepinfer.environ.rearm_all()` 重新挂载 env 描述符",
    "pytest 输出 pass/fail/skip 报告并设置退出码"
  ],
  "shared_setup": "tests/conftest.py 的 autouse `_clean_env` 是所有测试共享的隔离层：每个测试前快照 `os.environ`，测试后恢复并 rearm；`deepinfer/model_executor/layers/tilelang_ops/conftest.py` 是子树共享设置，负责 GPU 绑定、`TK_*` 环境变量和 tile_kernels 插件"
}
```

## 2. Map what's tested, and what isn't

```json
{
  "pairs": [
    {"source": "deepinfer/utils", "test": "tests", "count": 7, "tier": "COOL"},
    {"source": "deepinfer/_C/engine", "test": "tests/engine", "count": 30, "tier": "COOL"},
    {"source": "deepinfer/ve", "test": "tests/ve", "count": 13, "tier": "COOL"},
    {"source": "deepinfer/worker", "test": "tests/worker", "count": 19, "tier": "COOL"}
  ],
  "unpaired": [
    {"folder": "tests/distributed", "tests": "5 个 pytest 用例：共享内存广播，以及专家 shuffle；后者跨到 eplb、并行状态和 worker 初始化，不是单一源码目录。"},
    {"folder": "tests/models", "tests": "38 个 pytest 用例：模型级端到端回归（离线 PPL、KL、batch invariance、sampler KS、VE batch invariance）加上 EPLB policy 单测；跨多个源码目录。"}
  ],
  "untested": [
    "deepinfer/model_executor/layers/tilelang_ops"
  ]
}
```

## 3. Read one real test by its arrange-act-assert shape

下面按 `idiom / location / code / orientation` 四个字段给出。读这些测试时，可以先抓一个共同形状：**arrange（准备）→ act（执行）→ assert（断言）**。

---

- **idiom**: unit
- **location**: `tests/engine/test_sequence.py:115`
- **code**:
```python
def test_encode_compressed_maps_in_range() -> None:
    out = encode_compressed(np.asarray([0, 3, 1], dtype=np.int32), LOOKUP_TABLE, -1)
    assert out.dtype == np.int32
    np.testing.assert_array_equal(out, np.asarray([10, 40, 20], dtype=np.int32))
```
- **orientation**: 用户输入的 token id 经过压缩查表后，必须按表映射且保持 `int32`。这个测试安排一张小查表，调用 `encode_compressed` 把 `[0, 3, 1]` 变成 `[10, 40, 20]`，再断言类型和数组内容。

---

从单个纯函数换到“测试数据怎么造”：这里用一个本地工厂函数替真实处理器瘦身。

- **idiom**: factory
- **location**: `tests/engine/test_mm_overwrite_prompt.py:40`
- **code**:
```python
def test_overwrite_expands_placeholders_and_builds_segments() -> None:
    processor = _processor({(10, 20): 3, (30, 40): 2})
    token_ids = np.array([1, IMAGE_TOKEN_ID, 2, IMAGE_TOKEN_ID, 3], dtype=np.int32)
    multi_modal_data = {"image_sizes": [(10, 20), (30, 40)], "image_bytes": [b"image-0", b"image-1"]}

    result = processor.overwrite_prompt(token_ids, multi_modal_data)

    assert result is not token_ids  # always copied; never mutates the caller's data in place
    assert token_ids.tolist() == [1, IMAGE_TOKEN_ID, 2, IMAGE_TOKEN_ID, 3]
    assert result.dtype == np.int32
    assert result.tolist() == [1, IMAGE_TOKEN, IMAGE_PAD_TOKEN, IMAGE_PAD_TOKEN, 2, IMAGE_TOKEN, IMAGE_PAD_TOKEN, 3]
    # the raw image keys have moved into segment_input
    assert "image_sizes" not in multi_modal_data and "image_bytes" not in multi_modal_data
    segment_input = multi_modal_data["segment_input"]
    assert segment_input.meta["image_spans"] == [(1, 3), (5, 2)]
    assert _seg_spec(segment_input.segments) == [
        ("TextLengthInput", 1),
        ("ImageInput", 10, 20, False),
        ("TextLengthInput", 1),
        ("ImageInput", 30, 40, False),
        ("TextLengthInput", 1),
    ]
    image_segments = [segment for segment in segment_input.segments if isinstance(segment, ImageInput)]
    assert [segment.binary for segment in image_segments] == [b"image-0", b"image-1"]
```
- **orientation**: 多模态用户发来带图片占位符的 prompt 时，系统要把占位符展开成图片 token 和 pad token，同时把原始图片数据搬进 segments。测试先用 `_processor(...)` 这个数据工厂造一个只带查表函数的处理器，再调用 `overwrite_prompt`，最后断言返回值是新数组、原数组没被改、token 展开顺序和 segment 结构都对。

---

再造数据之后，很多测试还要共享同一套替身环境：`fixture` 就是 pytest 自动准备好并传进测试的“测试夹具”。

- **idiom**: shared-setup
- **location**: `tests/test_cuda_sync_guards.py:25`
- **code**:
```python
def test_single_thread_nesting(fake_mode: dict[str, str]) -> None:
    assert fake_mode["mode"] == "default"
    with forbid_cuda_sync():
        assert fake_mode["mode"] == "error"
        with allow_cuda_sync():  # inner allow overrides outer forbid
            assert fake_mode["mode"] == "default"
            with forbid_cuda_sync():  # a further inner forbid overrides it back
                assert fake_mode["mode"] == "error"
            assert fake_mode["mode"] == "default"
        assert fake_mode["mode"] == "error"
    assert fake_mode["mode"] == "default"
```
- **orientation**: 调试开关是全局状态，嵌套的 allow/forbid 不能泄漏。测试通过 `fake_mode` fixture 把 CUDA 同步模式替换成一个普通 dict（避免真初始化 CUDA），然后一层层进入 forbid/allow/forbid，断言每一层的模式和最外层恢复默认。

---

从进程内的替身环境再往外走，这个测试碰真实的多进程共享内存和进程组。

- **idiom**: integration
- **location**: `tests/distributed/test_shm_broadcast.py:143`
- **code**:
```python
def test_shm_broadcast() -> None:
    """Correctness of MessageQueue shared-memory broadcast of a ~400MB random array across 4 processes (gloo)."""
    distributed_run(worker_fn, 4)
```
- **orientation**: 共享内存广播要让多个进程像传纸条一样收到同一批数据，不能丢也不能串。这个测试不 mock，直接起 4 个进程、跑真实 `gloo`（一种进程间通信后端）进程组和 `MessageQueue`，用约 400MB 随机数组做广播并比较每个接收结果。

---

最后把整个应用当成黑盒：不 import 内部函数，而是跑真实命令行脚本。

- **idiom**: end-to-end
- **location**: `tests/models/test_offline_inference.py:163`
- **code**:
```python
def test_offline_inference() -> None:
    _run_offline_inference(DEFAULT_MODEL_NAME, 0, check_structured_output=True)
```
- **orientation**: 用户跑离线推理脚本时，最终输出的 decode PPL（困惑度）必须和已审阅的 golden（基准值）对齐，否则说明模型或并行配置回归。测试把 `examples/offline_inference.py` 当黑盒子进程来跑，解析每个 DP rank 的 PPL，再逐样本和 JSON golden 比较。

---

如果新读者发现目录里没有 `test_*.py` 也能被收集，答案在插件接线：`conftest.py` 把外部 pytest 插件挂进来。

- **idiom**: plugin
- **location**: `deepinfer/model_executor/layers/tilelang_ops/conftest.py:65`
- **code**:
```python
pytest_plugins = [
    "tile_kernels.testing.pytest.benchmark",
    "tile_kernels.testing.pytest.gpu_mem",
    "tile_kernels.testing.pytest.random",
    "tile_kernels.testing.pytest.tilelang_warning",
    "tile_kernels.testing.pytest.xdist_failfast",
]
```
- **orientation**: 新读者可能会问：为什么这个目录没有 `test_*.py` 也能被 pytest 收集，benchmark/GPU 内存标记又从哪来。这个 `conftest.py` 在插件层把 `tile_kernels` 的 pytest 插件挂进来，统一提供 CLI 选项、marker（给测试打标签）和 fixture；它不是业务断言，而是测试入口的接线。
