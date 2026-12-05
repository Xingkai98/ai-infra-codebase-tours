# 测试与 Trace — Ollama

> Lens：`ch16-tests-traces` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（mlxrunner/speculate_batch_test.go, mlxrunner/speculate_depth_test.go, mlxrunner/speculate_probe_test.go, mlxrunner/tokenizer/tokenizer_benchmark_test.go, mlxrunner/tokenizer/tokenizer_reference_benchmark_test.go, app/ui/app/vitest.config.ts, app/ui/app/vitest.shims.d.ts, anthropic/anthropic_test.go…）

## 1. Identify the runner, lifecycle, and fixtures

```json
{
  "runner": "后端与 CLI/API 用 Go 标准 testing（go test）；前端用 Vitest。Go 测试与源码同目录（例如 anthropic/anthropic_test.go、api/client_test.go、cmd/*_test.go、mlxrunner/*_test.go），不是集中式 tests/ 树；UI 测试配置在 app/ui/app/vitest.config.ts。选 Go 内置框架是为了零额外依赖并和 go test/benchmark 一体；选 Vitest 是为了复用 Vite 配置和 alias。",
  "test_data": "小用例用表驱动内联字面量；复杂对象用 helper 工厂/构造器（如 newTestTokenizer、mtpTestRunner、probeTestRunner、newMTPTestCaches、ccRequest、testPropsMap、newCloudSuggestServer），tokenizer benchmark 还读取 testdata/mini_llama.json。这样小例子直观，复杂 fixture 可复用。",
  "browser_driver": "Vitest browser mode + @vitest/browser/providers/playwright，指定 chromium、headless；只匹配 src/**/*.browser.test.tsx，并由 vitest.shims.d.ts 引入 Playwright provider 类型。用于需要真实浏览器行为的 UI 测试。",
  "network_stubbing": "Go 侧用 net/http/httptest 起本地 mock server，配合自定义 roundTripFunc 和 OLLAMA_HOST 环境变量（如 cmd/cloud_suggest_test.go、cmd/decide_test.go、api/client_test.go），避免测试打到真实服务；前端片段里未看到网络 stub 库。",
  "assertions": "以标准 testing 的 t.Fatalf/t.Errorf 和 slices.Equal 为主；部分包用 google/go-cmp 的 cmp.Diff 做结构化 diff，用 stretchr/testify 的 require/assert 做更简洁的断言。",
  "lifecycle": [
    "go test 发现 *_test.go 并编译测试包",
    "运行 TestXxx；表驱动用例通过 t.Run 起子测试",
    "测试体或 helper 构建 fixture（tokenizer、cache、httptest server、mock client 等）",
    "执行被测代码并用 t.Fatal/require/assert/cmp.Diff 断言",
    "通过 defer 或 t.Cleanup 释放 cache、sampler、mock server 等资源",
    "输出 PASS/FAIL 与 benchmark 的 allocs/bytes 报告",
    "前端：Vitest 读取 app/ui/app/vitest.config.ts，合并 Vite 配置和 alias；非 browser 模式跑 node 环境，browser 模式启动 Playwright Chromium 执行 src/**/*.browser.test.tsx，再输出报告"
  ],
  "shared_setup": "未发现所有测试共用的单一 setup 文件；共享 setup 主要在各包 *_test.go 的 helper 与包装器里：mlxrunner 用 mlxtest.Run（来自 mlx/mlxtest）统一进入 MLX 测试上下文，cmd 包用 setCmdTestHome、stubCloudSuggest、captureOutput 等 helper，API 测试用 roundTripFunc/testIntPtr 等；前端共享配置集中在 app/ui/app/vitest.config.ts。"
}
```

## 2. Map what's tested, and what isn't

```json
{
  "pairs": [
    {
      "source": "cmd",
      "test": "cmd",
      "count": 53,
      "tier": "COOL"
    },
    {
      "source": "api",
      "test": "api",
      "count": 23,
      "tier": "COOL"
    },
    {
      "source": "mlxrunner",
      "test": "mlxrunner",
      "count": 21,
      "tier": "COOL"
    },
    {
      "source": "anthropic",
      "test": "anthropic",
      "count": 19,
      "tier": "COOL"
    },
    {
      "source": "mlxrunner/tokenizer",
      "test": "mlxrunner/tokenizer",
      "count": 6,
      "tier": "COOL"
    }
  ],
  "unpaired": [
    {
      "folder": "app/ui/app",
      "tests": "Vitest 配置定义 UI 测试入口：node 环境跑普通测试，browser mode 用 Playwright/Chromium 跑 *.browser.test.tsx；抓取内容里只有测试入口配置，没有具体测试用例。"
    }
  ],
  "untested": []
}
```

## 3. Read one real test by its arrange-act-assert shape

[
  {
    "idiom": "unit/table-driven",
    "location": "anthropic/anthropic_test.go:64",
    "code": "func TestUsageCacheReadJSON(t *testing.T) {\n\ttests := []struct {\n\t\tname  string\n\t\tcount *int\n\t\twant  string\n\t}{\n\t\t{name: \"unreported\", want: `{\"input_tokens\":10,\"output_tokens\":2}`},\n\t\t{name: \"zero\", count: testIntPtr(0), want: `{\"input_tokens\":10,\"cache_read_input_tokens\":0,\"output_tokens\":2}`},\n\t\t{name: \"positive\", count: testIntPtr(4), want: `{\"input_tokens\":6,\"cache_read_input_tokens\":4,\"output_tokens\":2}`},\n\t}\n\n\tfor _, tt := range tests {\n\t\tt.Run(tt.name, func(t *testing.T) {\n\t\t\tdata, err := json.Marshal(UsageFromMetrics(api.Metrics{\n\t\t\t\tPromptEvalCount:       10,\n\t\t\t\tPromptEvalCachedCount: tt.count,\n\t\t\t\tEvalCount:             2,\n\t\t\t}))\n\t\t\tif err != nil {\n\t\t\t\tt.Fatal(err)\n\t\t\t}\n\t\t\tif got := string(data); got != tt.want {\n\t\t\t\tt.Errorf(\"json = %s, want %s\", got, tt.want)\n\t\t\t}\n\t\t})\n\t}\n}",
    "orientation": "这张表把“未上报、零、正数”三种缓存读取情况放进同一张表，逐项序列化成 JSON；它断言输出字段的出现与省略完全符合客户端约定。"
  },
  {
    "idiom": "custom MLX harness",
    "location": "mlxrunner/speculate_batch_test.go:72",
    "code": "func TestAcceptDraftBatchRejectsMismatchedLengths(t *testing.T) {\n\tmlxtest.Run(t, func(t *mlxtest.T) {\n\t\tm := &schedulingModel{}\n\t\tr := &Runner{Model: m}\n\t\trounds := make([]draftRound, 2)\n\t\tpositions := []int{0, 0}\n\t\tfor i := range rounds {\n\t\t\tcs := m.NewCaches()\n\t\t\tdefer cs[0].Free()\n\t\t\trounds[i] = draftRound{\n\t\t\t\ts: &speculationSession{spec: &speculation{r: r, slotID: i, targets: cs}}, position: &positions[i],\n\t\t\t\tcurrent:    sample.Result{Token: mlx.FromValues([]int32{1}, 1)},\n\t\t\t\tcandidates: &draftCandidates{tokens: mlx.Zeros(mlx.DTypeInt32, 1, i+1)},\n\t\t\t}\n\t\t}\n\t\tfor i, out := range r.acceptDrafts(rounds) {\n\t\t\tif out.err == nil || positions[i] != 0 || rounds[i].s.spec.targets[0].Offset() != 0 {\n\t\t\t\tt.Fatalf(\"row %d: error %v position %d\", i, out.err, positions[i])\n\t\t\t}\n\t\t}\n\t\tif len(m.batches) != 0 {\n\t\t\tt.Fatalf(\"incompatible rows reached forward: %v\", m.batches)\n\t\t}\n\t})\n}",
    "orientation": "它先构造两行草稿验证任务，再让 acceptDrafts 处理长度不一致的输入；断言每行都报错、位置和缓存偏移不变，而且不兼容的行不会进入模型前向计算。"
  },
  {
    "idiom": "HTTP integration",
    "location": "cmd/speech_test.go:78",
    "code": "func TestSynthesize(t *testing.T) {\n\tsrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {\n\t\tvar req struct{ Input, Voice string }\n\t\tif r.URL.Path != \"/v1/audio/speech\" || json.NewDecoder(r.Body).Decode(&req) != nil || req.Input == \"\" || req.Voice != \"Toby\" {\n\t\t\tw.WriteHeader(http.StatusBadRequest)\n\t\t\tw.Write([]byte(`{\"error\":{\"message\":\"input is required\"}}`))\n\t\t\treturn\n\t\t}\n\t\twav := make([]byte, 48)\n\t\tbinary.LittleEndian.PutUint32(wav[4:], 0xffffffff)\n\t\tbinary.LittleEndian.PutUint32(wav[40:], 0xffffffff)\n\t\tcopy(wav[44:], []byte{1, 0, 2, 0})\n\t\tw.Write(wav)\n\t}))\n\tdefer srv.Close()\n\tt.Setenv(\"OLLAMA_HOST\", srv.URL)\n\n\twav, err := synthesize(t.Context(), \"phonon\", \"Toby\", \"hello\")\n\tif err != nil || binary.LittleEndian.Uint32(wav[4:]) != 40 || binary.LittleEndian.Uint32(wav[40:]) != 4 {\n\t\tt.Fatalf(\"WAV lengths not recorded: %x, %v\", wav, err)\n\t}\n\tif _, err := synthesize(t.Context(), \"phonon\", \"Toby\", \"\"); err == nil || err.Error() != \"input is required\" {\n\t\tt.Fatalf(\"server error lost: %v\", err)\n\t}\n}",
    "orientation": "测试启动一个本地 HTTP 服务器模拟语音接口，把 OLLAMA_HOST 指向它后调用 synthesize；既断言成功时 WAV 长度字段被修正，也断言服务端错误原样传回。"
  },
  {
    "idiom": "CLI end-to-end",
    "location": "cmd/cloud_suggest_test.go:219",
    "code": "func TestPullHandler_CloudSuggestionAccepted(t *testing.T) {\n\tserver := newCloudSuggestServer(t)\n\tprompts := stubCloudSuggest(t, true, func(string) (bool, error) { return true, nil })\n\n\tif err := PullHandler(newPullTestCmd(t), []string{\"some-model\"}); err != nil {\n\t\tt.Fatalf(\"PullHandler returned error: %v\", err)\n\t}\n\n\tif want := []string{\"some-model\", \"some-model:cloud\"}; !slices.Equal(server.pullModels, want) {\n\t\tt.Fatalf(\"pulled models = %v, want %v\", server.pullModels, want)\n\t}\n\tif len(*prompts) != 1 || !strings.Contains((*prompts)[0], `\"some-model:cloud\"`) {\n\t\tt.Fatalf(\"prompts = %v, want one prompt mentioning some-model:cloud\", *prompts)\n\t}\n}",
    "orientation": "它用假服务器和可替换的确认函数跑 PullHandler，模拟用户同意拉取云端替身模型；断言命令会先拉原模型、再拉 :cloud 模型，并只弹一次确认。"
  },
  {
    "idiom": "factory",
    "location": "anthropic/deferred_tools_test.go:21",
    "code": "func ccRequest(t *testing.T, tools, messages string) MessagesRequest {\n\tt.Helper()\n\tvar req MessagesRequest\n\tbody := `{\"model\":\"glm-5.3:cloud\",\"max_tokens\":1024,\"stream\":true,\"tools\":[` + tools + `],\"messages\":[` + messages + `]}`\n\tif err := json.Unmarshal([]byte(body), &req); err != nil {\n\t\tt.Fatalf(\"unmarshal request: %v\", err)\n\t}\n\treturn req\n}",
    "orientation": "这个 helper 把散落的 tools/messages JSON 片段拼成完整的 MessagesRequest；它让每个测试只写自己关心的请求片段，而不重复完整请求外壳。"
  },
  {
    "idiom": "shared-setup",
    "location": "cmd/cloud_suggest_test.go:62",
    "code": "func stubCloudSuggest(t *testing.T, interactive bool, confirm func(prompt string) (bool, error)) *[]string {\n\tt.Helper()\n\n\toldTTY, oldConfirm := isInteractiveTerminal, confirmCloudSuggestion\n\tt.Cleanup(func() {\n\t\tisInteractiveTerminal, confirmCloudSuggestion = oldTTY, oldConfirm\n\t})\n\n\tisInteractiveTerminal = func() bool { return interactive }\n\n\tprompts := &[]string{}\n\tconfirmCloudSuggestion = func(prompt string) (bool, error) {\n\t\t*prompts = append(*prompts, prompt)\n\t\tif confirm == nil {\n\t\t\tt.Errorf(\"unexpected cloud suggestion prompt: %q\", prompt)\n\t\t\treturn false, nil\n\t\t}\n\t\treturn confirm(prompt)\n\t}\n\treturn prompts\n}",
    "orientation": "这个 setup helper 在测试期间替换两个全局钩子，并用 t.Cleanup 保证恢复；它返回收集到的提示语，让测试可以检查交互行为而不碰真实终端。"
  },
  {
    "idiom": "benchmark",
    "location": "mlxrunner/tokenizer/tokenizer_benchmark_test.go:183",
    "code": "func BenchmarkTokenizerEncodeSentencePiece(b *testing.B) {\n\ttok := benchmarkLoadFromBytes(b, []byte(benchmarkSentencePieceJSON))\n\ttext := strings.Repeat(\"hello world\\n\", 64)\n\n\tb.ReportAllocs()\n\tb.SetBytes(int64(len(text)))\n\tb.ResetTimer()\n\n\tfor range b.N {\n\t\tbenchmarkSinkIDs = tok.Encode(text, false)\n\t}\n}",
    "orientation": "基准测试加载 SentencePiece 词表，对同一段文本反复 Encode，并报告分配次数和吞吐；它用 b.N 让 Go 的基准框架自动决定循环次数。"
  }
]
