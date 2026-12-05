# 测试与 Trace — llama.cpp

> Lens：`ch16-tests-traces` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（tests/test-speculative-rejection-sampling.cpp, scripts/snapdragon/qdc/tests/conftest.py, tools/server/tests/conftest.py, tools/server/tests/fixtures/mcp_burst_server.py, tools/server/tests/fixtures/mcp_crash_server.py, tools/server/tests/fixtures/mcp_echo_server.py, tools/server/tests/fixtures/mcp_grandchild_server.py, tools/server/tests/fixtures/mcp_malformed_server.py…）

## 1. Identify the runner, lifecycle, and fixtures

```json
{
  "runner": [
    "C++：CMake/CTest 执行 tests/test-speculative-rejection-sampling.cpp 这类带 main() 的独立测试二进制；团队选它是因为零第三方单测依赖，失败用 LOG_ERR 和非零退出码表达。",
    "Python 服务端：pytest 发现并运行 tools/server/tests/unit，pytest.ini 用 heavy、slow、serial 标记区分重模型/慢/串行用例；选 pytest 是因为 fixture、参数化和 marker 足够覆盖本地服务器集成测试。",
    "Python 端侧：pytest 运行 scripts/snapdragon/qdc/tests，conftest.py 用 session 级 Appium driver 连接设备；选 Appium 是为了在真机/模拟器上复现 QDC 场景。",
    "UI 组件故事：Storybook 承载 ui/apps/chat/tests/stories 下的 stories；选 Storybook 是为了在浏览器里按组件状态逐个预览和验证交互。"
  ],
  "test_data": [
    "C++：测试函数内联构造 common_params、sampling 参数和随机草稿分布 q；parse_n_trials_arg 只负责 --n-trials，没有通用工厂。",
    "服务端：SpecCase dataclass + CASES/PROMPTS 常量定义模型、阈值和提示词；test_speculative.py 用 ServerPreset.stories15m_moe() 与 create_server() 工厂重置全局 server。",
    "UI：fixtures.ts 里的 createMessage、createUploadedFile、seedStores、installFakeServer、openScreenConversation 等工厂/播种函数构建消息、附件、MCP 状态和假服务器。",
    "MCP 外部进程：tools/server/tests/fixtures/mcp_*.py 是可控的 stdio JSON-RPC 假服务，用来复现 burst、crash、malformed、slow、grandchild 等边界。"
  ],
  "browser_driver": "scripts/snapdragon/qdc/tests/conftest.py 用 Appium 的 webdriver.Remote 连接 http://127.0.0.1:4723/wd/hub，驱动真机/模拟器跑 QDC 用例；服务端和 C++ 测试不使用浏览器驱动。",
  "network_stubbing": [
    "UI 故事用 installFakeServer 替换 window.fetch，拦截 /v1/chat/completions、/props、/v1/models，并用 ReadableStream 模拟 SSE 流。",
    "服务端测试不 mock HTTP：启动真实本地 llama-server，用 ServerProcess.make_request 访问接口；模型通过 download_file 从 Hugging Face 下载。MCP 测试用 mcp_*.py 假子进程替代外部 MCP 服务。"
  ],
  "anything_else": [
    "pytest-xdist 并行：tools/server/tests/conftest.py 读取 workerinput，为每个 worker 分配不同 PORT，避免端口冲突。",
    "filelock：load_server_presets 用 FileLock 串行化跨 worker 的模型下载/预设加载，防止并发写坏缓存。",
    "pytest markers：pytest.ini 定义 heavy、slow、serial；heavy 用例需要大模型和 GPU，可按 marker 筛选。",
    "断言方式：C++ 手动记录 ok/LOG_ERR 并返回非零；pytest 用普通 assert；UI 故事靠 fixture 播种和替身让故事自己断言或展示。",
    "QDC 报告：pytest_sessionfinish 读取 results.xml 并调用 write_qdc_log 写入设备日志。"
  ],
  "lifecycle": {
    "ctest_cpp": [
      "CTest 发现并启动 test-speculative-rejection-sampling 可执行文件",
      "main() 解析 --n-trials，common_init() 初始化公共参数",
      "common_params_parse() 解析模型参数，llama_backend_init() 初始化后端",
      "test_speculative_rejection_sampling() 加载目标模型、处理 prompt、采样并跑 n_trials 次拒绝采样",
      "逐 token 比较经验分布与目标分布，失败打印 LOG_ERR 并返回 1",
      "llama_backend_free() 清理，进程退出码交给 CTest 汇总"
    ],
    "pytest_server": [
      "pytest 读取 pytest.ini 和 conftest.py",
      "session 级 configure_worker_port 为当前 xdist worker 设置 PORT",
      "session 级 load_server_presets 在 FileLock 下调用 ServerPreset.load_all()",
      "每个测试前由测试自己的 fixture/工厂准备 ServerPreset 或 ServerProcess",
      "测试启动本地 llama-server，发 HTTP 请求并 assert 响应/指标",
      "after-each stop_server_after_each_test 停止 server_instances 中的所有服务",
      "session 结束打印 pytest 汇总；heavy/slow 可按 marker 筛选"
    ],
    "pytest_qdc": [
      "pytest 读取 scripts/snapdragon/qdc/tests/conftest.py",
      "session 级 autouse driver fixture 创建 Appium webdriver.Remote",
      "测试在真机/模拟器上执行 QDC 用例",
      "pytest_sessionfinish 读取 results.xml 并写 QDC 日志",
      "pytest 打印最终结果"
    ],
    "storybook_ui": [
      "Storybook 加载 ui/apps/chat/tests/stories 下的故事",
      "故事 beforeEach 调用 seedStores/seedNewChat 等播种全局 store",
      "需要网络的故事调用 installFakeServer 替换 window.fetch，必要时用 openScreenConversation 导入 IndexedDB 会话",
      "故事渲染组件并执行交互/可视化检查",
      "beforeEach 返回的 restore 回滚 store、fetch 和 IndexedDB 测试数据"
    ]
  },
  "shared_setup": [
    "tools/server/tests/conftest.py：所有服务端 pytest 继承 configure_worker_port（按 xdist worker 分配端口）、stop_server_after_each_test（每个测试后停 server）、load_server_presets（session 级 FileLock 下加载预设）。",
    "scripts/snapdragon/qdc/tests/conftest.py：session 级 autouse driver 为所有 QDC 测试创建同一个 Appium 会话；pytest_sessionfinish 统一写 results.xml。",
    "ui/apps/chat/tests/stories/chat/form/fixtures.ts：seedStores 统一覆盖 server/models/settings/conversations/tools/MCP 等 store，并返回 restore 供 beforeEach 清理。",
    "ui/apps/chat/tests/stories/chat/screen/chat-screen.fixtures.ts：installFakeServer 提供聊天流式响应；seedNewChat/openScreenConversation 把单模型服务器状态和 IndexedDB 会话准备好。"
  ]
}
```

## 2. Map what's tested, and what isn't

```json
{
  "pairs": [
    {
      "source": "tools/server",
      "test": "tools/server/tests/unit",
      "count": 16,
      "tier": "COOL"
    }
  ],
  "unpaired": [
    {
      "folder": "tests",
      "tests": "保护用户拿到的生成结果：验证 speculative rejection sampling 在任意 draft 分布下仍保持 target 分布；这是 1 个根级 C++ 测试，对应 common/sampling.cpp 的采样逻辑，不绑定单一源码目录。"
    },
    {
      "folder": "scripts/snapdragon/qdc/tests",
      "tests": "保护端侧真机测试的可重复性：本批只有 Appium driver 和 results.xml 上传等 conftest 夹具，0 个实际用例。"
    },
    {
      "folder": "tools/server/tests/fixtures",
      "tests": "保护 MCP 客户端在真实故障下不把用户卡死：假服务器覆盖正常回声、崩溃、超时、畸形 JSON、通知与响应同包、孙进程占住管道等场景；是 helper，0 个独立用例。"
    },
    {
      "folder": "ui/apps/chat/tests/stories",
      "tests": "保护聊天界面的可见状态：构造表单、消息、屏幕、MCP、语音、Markdown 表格、Mermaid 图和假 Hugging Face 账户等 Storybook 夹具；本批 0 个可执行断言。"
    },
    {
      "folder": "ui/apps/chat/demo/fixtures",
      "tests": "保护演示/回放体验：生成确定性的合成对话 trace；这是 demo 数据，不是测试目录，本批 0 个断言。"
    }
  ],
  "untested": [
    "scripts/snapdragon/qdc"
  ]
}
```

## 3. Read one real test by its arrange-act-assert shape

```json
[
  {
    "idiom": "system spec",
    "location": "tools/server/tests/unit/test_spec_methods.py:188",
    "code": "@pytest.mark.heavy\n@pytest.mark.slow\n@pytest.mark.parametrize(\"case\", selected_cases(), ids=lambda c: c.name)\ndef test_spec_method(case: SpecCase):\n    server = make_server(case)\n    try:\n        server.start(timeout_seconds=1800)\n        outputs = generate(server)\n        m = spec_metrics(server)\n    finally:\n        server.stop()\n\n    accept_rate = m[\"accepted_tokens\"] / m[\"draft_tokens\"] if m[\"draft_tokens\"] else 0.0\n    accept_len = 1.0 + m[\"accepted_tokens\"] / m[\"drafts\"] if m[\"drafts\"] else 1.0\n    print(\n        f\"SPEC_RESULT {case.name}: drafted={m['draft_tokens']:.0f} accepted={m['accepted_tokens']:.0f} \"\n        f\"steps={m['drafts']:.0f} accept_rate={accept_rate:.4f} accept_len={accept_len:.4f}\"\n    )\n\n    assert all(outputs), f\"{case.name}: at least one request returned no tokens\"\n    assert m[\"draft_tokens\"] > 0, f\"{case.name}: no tokens were drafted\"\n    assert m[\"drafts\"] > 0, f\"{case.name}: no speculative verification steps ran\"\n    assert (\n        accept_rate >= case.min_accept_rate\n    ), f\"{case.name}: accept rate {accept_rate:.3f} < {case.min_accept_rate}\"\n    assert (\n        accept_len >= case.min_accept_len\n    ), f\"{case.name}: accept length {accept_len:.3f} < {case.min_accept_len}\"",
    "orientation": "先看系统级：这个测试为每种投机解码方法启动真实 server、下载真实模型并请求 /completion，再读 /metrics 的累计计数，断言接受率与接受长度不低于阈值。"
  },
  {
    "idiom": "request spec",
    "location": "tools/server/tests/unit/test_speculative.py:26",
    "code": "def test_with_and_without_draft():\n    global server\n    request = {\n        \"prompt\": \"I believe the meaning of life is\",\n        \"temperature\": 0.2,\n        \"top_k\": 5,\n        \"seed\": 4242,\n        \"n_predict\": 16,\n        \"return_tokens\": True,\n    }\n\n    server.model_draft = None  # disable draft model\n    server.spec_type = None\n    server.start()\n    res = server.make_request(\"POST\", \"/completion\", data=request)\n    assert res.status_code == 200\n    tokens_no_draft = res.body[\"tokens\"]\n    server.stop()\n\n    # create new server with draft model\n    create_server()\n    server.start()\n    res = server.make_request(\"POST\", \"/completion\", data=request)\n    assert res.status_code == 200\n    assert res.body[\"timings\"][\"draft_n\"] > 0\n    tokens_draft = res.body[\"tokens\"]\n\n    assert tokens_no_draft == tokens_draft\n\n    server.stop()\n    create_server()\n    assert server.spec_draft_n_max is not None\n    server.spec_synth_rates = [0.0] * server.spec_draft_n_max\n    server.start()\n    res = server.make_request(\"POST\", \"/completion\", data=request)\n\n    assert res.status_code == 200\n    assert res.body[\"timings\"][\"draft_n\"] > 0\n    assert res.body[\"timings\"][\"draft_n_accepted\"] == 0\n    assert res.body[\"tokens\"] == tokens_no_draft",
    "orientation": "换到请求层：先用没有 draft model 的 server 取一组 token，再用带 draft model 的 server 请求同一 prompt，断言两者 token 完全一致；最后把合成接受率设为 0，确认没有接受 draft token 时输出仍不变。"
  },
  {
    "idiom": "shared-setup",
    "location": "tools/server/tests/unit/test_speculative.py:22",
    "code": "@pytest.fixture(autouse=True)\ndef fixture_create_server():\n    return create_server()",
    "orientation": "再看共享 setup：这个 autouse fixture 在每个测试前自动调用 create_server()，把全局 server 重置成带 draft model 的标准配置，避免上一个测试留下的状态影响下一个测试。"
  },
  {
    "idiom": "factory",
    "location": "tools/server/tests/unit/test_spec_methods.py:111",
    "code": "def make_server(case: SpecCase) -> ServerProcess:\n    server = ServerProcess()\n    server.model_hf_repo = None\n    server.model_hf_file = None\n    server.model_file = model_path(case.target)\n    server.n_ctx = 1024\n    server.n_slots = 1\n    server.n_gpu_layer = int(os.environ.get(\"N_GPU_LAYERS\", 99))\n    server.fa = \"on\"\n    server.temperature = 0.0\n    server.server_metrics = True\n    server.spec_type = case.spec_type\n    server.spec_draft_n_gpu_layer = server.n_gpu_layer\n    if case.draft:\n        server.model_draft = model_path(case.draft)\n    if case.n_max:\n        server.spec_draft_n_max = case.n_max\n    return server",
    "orientation": "这里把范围再缩小到数据工厂：make_server 把一个 SpecCase 数据对象翻译成可启动的 ServerProcess，负责下载目标模型、可选下载 draft 模型，并设置上下文、GPU 层数、投机方法和 metrics 开关。"
  },
  {
    "idiom": "standalone harness",
    "location": "tests/test-speculative-rejection-sampling.cpp:198",
    "code": "int main(int argc, char ** argv) {\n    std::setlocale(LC_NUMERIC, \"C\");\n\n    common_params params;\n    params.n_ctx = 256;\n\n    common_init();\n\n    auto parsed = parse_n_trials_arg(argc, argv, 5000);\n    if (!parsed) {\n        return 1;\n    }\n    const int fargc = (int) parsed->argv.size() - 1;\n\n    if (!common_params_parse(fargc, parsed->argv.data(), params, LLAMA_EXAMPLE_COMMON)) {\n        return 1;\n    }\n\n    LOG(\"Using target model '%s'\\n\", params.model.path.c_str());\n\n    llama_backend_init();\n\n    const int result = test_speculative_rejection_sampling(params, parsed->n_trials);\n    if (result == 0) {\n        LOG(\"\\nAll tests passed.\\n\");\n    } else {\n        LOG(\"\\nSome tests failed.\\n\");\n    }\n\n    llama_backend_free();\n    return result;\n}",
    "orientation": "最后看 C++ 独立入口：main 解析 --n-trials、初始化 llama 后端、调用统计测试函数，并用返回码告诉 CI 通过还是失败；真正的分布断言在 test_speculative_rejection_sampling 里完成。"
  }
]
```
