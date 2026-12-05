# 库与框架结构 — Ollama

> Lens：`ch13-libraries-frameworks` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：22 个（mlxrunner/model/score.go, types/model/config.go, app/ui/app/src/lib/claudeDesktopModelStatus.ts, app/ui/app/src/lib/config.ts, app/ui/app/src/lib/desktopModels.test.ts, app/ui/app/src/lib/desktopModels.ts, mlxrunner/model/autotrustdecision/config.go, mlxrunner/model/autotrustdecision/config_test.go…）

## 1. Map every module into the library's own tiers

> 生成失败：No text block in response (thinking-only response)


## 2. Open each module and find the data structure it bets on

下面按“先看请求主控制流，再把支撑模块收进最后一张卡”的顺序走。

---

## **`mlxrunner/model/autotrustdecision/score.go`：AutoTrust 决策请求的入口**

这是 AutoTrust 决策模型回答“是/否、0–5 分、选择题”时背后的调度文件；用户看到的一次决策，实际上会被拆成最多 64 行问题，每行分别准备 token 和候选 verbalizer。它押注的数据结构是 `model.PreparedRequest` 加上 head 里的 `VerbalizerIDs`/`Bias`：前者是交给 backbone 的 token 行，后者是最后读分时要加偏置的候选 token。`Score` 先检查行数和上下文，再逐行调用 `prepareRow`，把准备好的行交给 `ScoreForward`，并在回调里用 `finishScore` 只取最后一个 hidden position 的候选 logits。它还把缓存命中数和输入 token 数累计回 `llm.ScoreResponse`。

```go
// mlxrunner/model/autotrustdecision/score.go:142-166
142 func (m *Model) Score(ctx context.Context, input llm.ScoreRequest, forward model.ScoreForward) (llm.ScoreResponse, error) {
143 	var result llm.ScoreResponse
144 	cached := 0
145 	result.CachedTokens = &cached
146 	badRequest := func(err error) (llm.ScoreResponse, error) {
147 		return result, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: err.Error()}
148 	}
149 	if len(input.Rows) < 1 || len(input.Rows) > 64 || input.MaxTokens < 1 || input.MaxTokens > m.MaxContextLength() {
150 		return badRequest(fmt.Errorf("invalid AutoTrust decision question count or context limit"))
151 	}
152 	for i, row := range input.Rows {
153 		if err := ctx.Err(); err != nil {
154 			return result, err
155 		}
156 		prepared, segments, ids, bias, err := m.prepareRow(input, row.Question)
157 		if err != nil {
158 			return badRequest(fmt.Errorf("question %d: %w", i, err))
159 		}
160 		if len(prepared.Tokens) > input.MaxTokens {
161 			return badRequest(fmt.Errorf("question %d needs %d tokens; limit is %d", i, len(prepared.Tokens), input.MaxTokens))
162 		}
163 		restored, err := forward(ctx, prepared, segments, func(hidden *mlx.Array) error {
164 			result.Logits = append(result.Logits, m.finishScore(hidden, len(prepared.Tokens), ids, bias, row.Question.Type))
165 			return nil
166 		})
```

这一小段就是主循环：准备一行、forward、在回调里读分；重点看 `mlxrunner/model/autotrustdecision/score.go` 和 `mlxrunner/model/autotrustdecision/config.go`。

---

## **`mlxrunner/model/clef/score.go`：一个 schema 当成一整行来评分**

上一张卡按单问题逐行读 AutoTrust；这张卡换到 Clef，新的职责是把一个 schema 当成一整行，因为联合 head 会让 schema 里的多个字段/问题互相影响。用户看到一次结构化评分返回多个字段时，入口是 `Model.Score`；它押注的数据结构是 `ScorePlan`，其中 `Tokens`、`prepared`、`segments`、`questions` 一起描述“这一整行 schema”。`PrepareScore` 在 CPU 上先拼 token 并编码 schema，`forward` 只跑一次 backbone，`FinishScore` 再调用 `m.Head.forward` 得到每个问题的 logits。最后 `Score` 检查返回数量是否和输入 schema 的字段数一致。

```go
// mlxrunner/model/clef/score.go:81-101
81 func (m *Model) Score(ctx context.Context, input llm.ScoreRequest, forward model.ScoreForward) (llm.ScoreResponse, error) {
82 	var result llm.ScoreResponse
83 	cached := 0
84 	result.CachedTokens = &cached
85 	plan, err := m.PrepareScore(ctx, input)
86 	if err != nil {
87 		return result, err
88 	}
89 	cached, err = forward(ctx, plan.prepared, plan.segments, func(hidden *mlx.Array) error {
90 		result.Logits = m.FinishScore(plan, hidden)
91 		return nil
92 	})
93 	if err != nil {
94 		return result, err
95 	}
96 	if len(result.Logits) != len(input.Fields) {
97 		return result, fmt.Errorf("Clef returned an incomplete schema")
98 	}
99 	result.InputTokens = len(plan.Tokens)
100 	return result, ctx.Err()
101 }
```

这一小段就是 Clef 的完整调用链：`PrepareScore`、一次 `forward`、`FinishScore`；重点看 `mlxrunner/model/clef/score.go` 和 `mlxrunner/model/score.go`。

---

## **`mlxrunner/model/d1/score.go`：把 state 和多个问题打包成一行**

Clef 把 schema 当一整行；d1 的新职责是把 state 和最多 `SetSize` 个问题打包成一行，并用局部注意力遮罩让每个问题只读 state 和自己。用户看到 d1 的 System One 决策请求时，背后是 `Model.Score`；它押注的数据结构是 `row`：`stateLen` 标记 state 到哪结束，`group` 给每个 token 标问题编号，`slots` 记录每个问题答案落在哪。`Score` 解析 native questions、渲染 body/suffix，按 set 循环建 row，再 `forward` 到 `answerRow` 里 gather 答案位置。`answerRow` 一次性取出所有答案槽位的 logits，再按问题类型返回 `noul`、`choice` 或 `score` 的 JSON。

```go
// mlxrunner/model/d1/score.go:77-96
77 	answers := make([]json.RawMessage, len(qs))
78 	setSize := m.config.SetSize
79 	for start := 0; start < len(qs); start += setSize {
80 		if err := ctx.Err(); err != nil {
81 			return result, err
82 		}
83 		end := min(start+setSize, len(qs))
84 		r, err := m.buildRow(body, segments, qs, suffixes, slots, start, end)
85 		if err != nil {
86 			return result, badRequest("%v", err)
87 		}
88 		if len(r.prepared.Tokens) > input.MaxTokens {
89 			return result, badRequest("decision input needs %d tokens; the context limit is %d", len(r.prepared.Tokens), input.MaxTokens)
90 		}
91 		result.InputTokens += len(r.prepared.Tokens)
92 		var rowAnswers []json.RawMessage
93 		_, err = forward(ctx, r.prepared, r.segments, func(hidden *mlx.Array) error {
94 			rowAnswers, err = m.answerRow(r, qs, slots, hidden)
95 			return err
96 		})
```

这一小段就是 d1 的批量循环：按 set 切问题、建 row、forward、在回调里 `answerRow`；重点看 `mlxrunner/model/d1/score.go` 和 `mlxrunner/model/score.go`。

---

## **`mlxrunner/model/d3/score.go`：固定 decision prompt，只读最后一个 token**

d1 把多问题塞进一行；d3 反过来，每个问题单独渲染成 publisher 固定的 decision prompt，只读最后一个 token 的 readout。用户看到 d3 的选择题/决策结果时，入口是 `Model.Score`；它押注的数据结构是固定的 `systemPrompt` 加上 `model.PreparedRequest`，而 `config.Codes` 决定每个选项用哪个 code。`scorePrompt` 用 `renderers.RenderWithRenderer` 拼出 chat prompt，`prepareRow` 再把图片拆成 image segments。`Score` 逐行 forward，并在 `scoreLogits` 里只取最后位置、除以温度、截取前 `optionCount` 个分数。

```go
// mlxrunner/model/d3/score.go:94-116
94 	for i, row := range input.Rows {
95 		if err := ctx.Err(); err != nil {
96 			return result, err
97 		}
98 		prepared, segments, err := m.prepareRow(input, row.Question)
99 		if err != nil {
100 			return badRequest(fmt.Errorf("question %d: %w", i, err))
101 		}
102 		if err := ctx.Err(); err != nil {
103 			return result, err
104 		}
105 		if len(prepared.Tokens) > input.MaxTokens {
106 			return badRequest(fmt.Errorf("question %d needs %d tokens; limit is %d", i, len(prepared.Tokens), input.MaxTokens))
107 		}
108 		_, err = forward(ctx, prepared, segments, func(hidden *mlx.Array) error {
109 			result.Logits = append(result.Logits, m.scoreLogits(hidden, len(prepared.Tokens)-1, len(row.Question.Options)))
110 			return nil
111 		})
112 		if err != nil {
113 			return result, err
114 		}
115 		result.InputTokens += len(prepared.Tokens)
116 	}
```

这一小段就是 d3 的逐行决策循环：渲染 prompt、forward、读最后 token；重点看 `mlxrunner/model/d3/score.go` 和 `mlxrunner/model/score.go`。

---

## **`mlxrunner/model/kev/score.go`：用控制 token 围出字段，再按 pointer 读分**

d3 用固定 chat prompt 和最后 token；Kev 的新职责是用控制 token 围出 state、instructions 和每个 option，并在每个 option 的结束分隔符位置打 pointer。用户看到 Kev 的 `noul`、`choice`、`score` 结果时，入口是 `Model.Score`；它押注的数据结构是 `ScoreRow`，其中 `Tokens` 是整行 token，`Pointers` 是每个选项结束位置，`StateTokens` 是可复用的 state 前缀长度。`PrepareScore` 先把用户可能伪造的 control token 替换掉，再逐行拼 marker 和选项。`FinishScore` 用 `TakeAxis` 取出 pointer 位置的 hidden，再用 query 和 options 做 pointer readout；`Score` 只负责逐行 forward 和累计 token。

```go
// mlxrunner/model/kev/score.go:92-112
92 func (m *Model) Score(ctx context.Context, input llm.ScoreRequest, forward model.ScoreForward) (llm.ScoreResponse, error) {
93 	var result llm.ScoreResponse
94 	cached := 0
95 	result.CachedTokens = &cached
96 	rows, err := m.PrepareScore(ctx, input)
97 	if err != nil {
98 		return result, err
99 	}
100 	for _, row := range rows {
101 		restored, err := forward(ctx, &model.PreparedRequest{Tokens: row.Tokens, ScorePrefix: row.StateTokens}, nil, func(hidden *mlx.Array) error {
102 			result.Logits = append(result.Logits, m.FinishScore(row, hidden))
103 			return nil
104 		})
105 		cached += restored
106 		if err != nil {
107 			return result, err
108 		}
109 		result.InputTokens += len(row.Tokens)
110 	}
111 	return result, ctx.Err()
112 }
```

这一小段就是 Kev 的控制流：先 `PrepareScore` 生成 `ScoreRow`，再逐行 forward 并用 `FinishScore` 读 pointer；重点看 `mlxrunner/model/kev/score.go` 和 `mlxrunner/model/score.go`。

---

## **`mlxrunner/model/laya/score.go`：双向编码器不能复用因果前缀**

Kev 是因果/指针读分；Laya 换成了 ModernBERT 风格的双向编码器，新的职责是承认“改一个选项会改整行 hidden”，所以不能复用因果前缀缓存。用户看到 Laya 的决策结果时，入口是 `Model.Score`；它押注的数据结构是 `ScoreRow`，其中 `Tokens` 是完整双向输入，`Markers` 是每个 option 前 `[MASK]` 的位置，`Type` 标记问题类型。`sequence` 会检查 option 数量和 token 预算，并把过长的 state 从开头截断到上下文内。`Score` 对每行都完整 forward，`FinishScore` 只取 marker 位置的 hidden，除以按问题类型和选项数选出的温度。

```go
// mlxrunner/model/laya/score.go:142-169
142 func (m *Model) Score(ctx context.Context, input llm.ScoreRequest, forward model.ScoreForward) (llm.ScoreResponse, error) {
143 	var result llm.ScoreResponse
144 	// Bidirectional attention makes every hidden position depend on the suffix.
145 	// Causal prefix state cannot be reused across these rows or requests.
146 	cached := 0
147 	result.CachedTokens = &cached
148 	if err := ctx.Err(); err != nil {
149 		return result, err
150 	}
151 	rows, err := m.PrepareScore(ctx, input)
152 	if err != nil {
153 		return result, err
154 	}
155 	for _, row := range rows {
156 		if err := ctx.Err(); err != nil {
157 			return result, err
158 		}
159 		_, err := forward(ctx, &model.PreparedRequest{Tokens: row.Tokens, Layout: row.Type}, nil, func(hidden *mlx.Array) error {
160 			result.Logits = append(result.Logits, m.FinishScore(row, hidden))
161 			return nil
162 		})
163 		if err != nil {
164 			return result, err
165 		}
166 		result.InputTokens += len(row.Tokens)
167 	}
168 	return result, ctx.Err()
169 }
```

这一小段就是 Laya 的主循环：每行完整 forward、不读缓存、按 marker 读分；重点看 `mlxrunner/model/laya/score.go` 和 `mlxrunner/model/laya/config.go`。

---

## **`app/ui/app/src/lib/desktopModels.ts`：桌面模型清单的共享缓存**

前面都是 MLX 模型评分；这张卡切到前端库存缓存，新的职责是让同一个集成/账号的桌面模型清单共享 pending 和最近结果，并在动作后取消和删除旧缓存。用户看到桌面端模型选择器时，背后是 `desktopModels`；它押注的数据结构是 React Query 的 key `["desktopModels", ...key]` 和全局 `queryClient`。`desktopModels` 用 `fetchQuery` 调 loader 并把手上的 `AbortSignal` 传下去，`cachedDesktopModels`/`cacheDesktopModels` 直接读写信封，`invalidateDesktopModels` 则按 integration 前缀 `cancelQueries` 再 `removeQueries`。测试文件确认了两件事：同账号共享 pending/最近结果，动作失效后不会恢复旧库存。

```ts
// app/ui/app/src/lib/desktopModels.ts:11-35
11 export function desktopModels<T>(
12   key: readonly unknown[],
13   load: (signal: AbortSignal) => Promise<T>,
14 ): Promise<T> {
15   return queryClient.fetchQuery({
16     queryKey: ["desktopModels", ...key],
17     queryFn: ({ signal }) => load(signal),
18   });
19 }
20
21 export function cachedDesktopModels<T>(key: readonly unknown[]): T | undefined {
22   return queryClient.getQueryData<T>(["desktopModels", ...key]);
23 }
24
25 export function cacheDesktopModels<T>(key: readonly unknown[], models: T) {
26   queryClient.setQueryData(["desktopModels", ...key], models);
27 }
28
29 export async function invalidateDesktopModels(integration?: string) {
30   const queryKey = integration
31     ? ["desktopModels", integration]
32     : ["desktopModels"];
33   await queryClient.cancelQueries({ queryKey });
34   queryClient.removeQueries({ queryKey });
35 }
```

这一小段就是库存缓存的全部入口：fetch、读缓存、写缓存、失效；重点看 `app/ui/app/src/lib/desktopModels.ts` 和 `app/ui/app/src/lib/desktopModels.test.ts`。

---

## **剩余模块：类型、配置、测试和纯映射**

剩下的模块不掌握请求或调用的主控制流，它们是“配件”：`mlxrunner/model/score.go` 只声明 `Scorer`/`ScoreForward` 接口；`types/model/config.go` 只描述模型配置和 `AddCapabilities`；`autotrustdecision/config.go`、`inkling2/config.go`、`laya/config.go`、`lfm3/lfm3audio/config.go` 负责解析/校验配置和生成纯数据结构（例如 `inkling2` 的 `executionPlan` 只是算 decoder 访问计划，不决定一次 Score 何时 forward）；`claudeDesktopModelStatus.ts` 是状态到文案的纯映射，`config.ts` 是 URL 常量；各 `*_test.go` 验证行为但不接生产调用链。它们会被上面的控制流模块读取或用于测试，但不会自己接管“准备请求 → forward → 读分”的流程。

## 3. Trace one real request through the modules

## 选中的请求

我选 **AutoTrust Decision 的一条纯文本 `choice` 评分请求**：一个 `state`、一个问题、三个选项，无图片。  
原因是它最接近这类库每天要服务的核心工作：把“状态 + 问题 + 选项”准备成一次 backbone 前向，再用 readout head 读出候选答案的分数。

入口不是 HTTP handler，而是 runner 调用的 `model.Scorer` 接口；给定源码的终点是 `llm.ScoreResponse` 值。HTTP/JSON 字节编码在 runner/API 层，未包含在这些文件里。

---

**1. runner 通过 `Scorer` 接口把请求交给模型**

```go
type ScoreForward func(context.Context, *PreparedRequest, []Segment, func(*mlx.Array) error) (int, error)

type Scorer interface {
	Score(context.Context, llm.ScoreRequest, ScoreForward) (llm.ScoreResponse, error)
}
```

`mlxrunner/model/score.go` L13-L19 · 模块/层级：`model` 契约层，runner → scorer  
一句话解释：runner 拥有前向执行、缓存和准入；模型只负责准备输入与读取结果，`ScoreForward` 就是 runner 交给模型的“帮我跑一次 backbone”的回调。

---

跨过接口边界，请求进入具体模型实现。**2. 请求进入 AutoTrust 实现，先建立响应壳和错误出口**

```go
func (m *Model) Score(ctx context.Context, input llm.ScoreRequest, forward model.ScoreForward) (llm.ScoreResponse, error) {
	var result llm.ScoreResponse
	cached := 0
	result.CachedTokens = &cached
	badRequest := func(err error) (llm.ScoreResponse, error) {
		return result, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: err.Error()}
	}
```

`mlxrunner/model/autotrustdecision/score.go` L142-L148 · 模块/层级：具体 scorer 入口层  
一句话解释：这里把响应对象、缓存 token 计数和 400 错误包装先准备好，后面所有失败都从这里统一返回。

---

跨过实现入口，输入先被快速校验。**3. 请求先被检查，坏输入在碰 MLX/GPU 前返回 400**

```go
if len(input.Rows) < 1 || len(input.Rows) > 64 || input.MaxTokens < 1 || input.MaxTokens > m.MaxContextLength() {
	return badRequest(fmt.Errorf("invalid AutoTrust decision question count or context limit"))
}
for i, row := range input.Rows {
	if err := ctx.Err(); err != nil {
		return result, err
	}
```

`mlxrunner/model/autotrustdecision/score.go` L149-L154 · 模块/层级：校验与行循环层  
一句话解释：最多 64 个问题、上下文不能超过模型上限；取消信号也会在每行开始前被检查。

---

跨过校验边界，问题开始被拼成模型训练时认识的文本格式。**4. 问题被拼成发布方固定的裸提示词**

```go
prefix := fmt.Sprintf("[kind] %s\n[state] ", q.Type)
if len(input.Images) > 0 {
	prefix += strings.Repeat(imageMarker, len(input.Images))
}
prefix += input.State + "\n[question] "
full := prefix + q.Instructions + "\n[options]\n" + strings.Join(options, "\n") + "\n[decision]:"
```

`mlxrunner/model/autotrustdecision/score.go` L91-L96 · 模块/层级：prompt 模板层  
一句话解释：`choice` 分支在 L76-L87 把选项变成 `A) ...`、`B) ...`，并选出对应 verbalizer token ID 和 bias；这里把 state、问题、选项拼成最终字符串。

---

跨过文本到 token 的边界，字符串变成模型真正读的 token ID。**5. 文本被 tokenizer 编码，并准备成 `PreparedRequest`**

```go
tok := m.Tokenizer()
if len(input.Images) == 0 {
	prepared, err := m.PrepareMedia([]model.Segment{{Tokens: tok.Encode(full, false)}})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	want := tok.Encode(prefix, false)
	for prepared.ScorePrefix < len(want) && prepared.ScorePrefix < len(prepared.Tokens) && want[prepared.ScorePrefix] == prepared.Tokens[prepared.ScorePrefix] {
		prepared.ScorePrefix++
	}
```

`mlxrunner/model/autotrustdecision/score.go` L105-L113 · 模块/层级：tokenizer / 请求准备层  
一句话解释：纯文本路径只产生一个 text segment；`ScorePrefix` 标记可以复用的因果前缀边界，方便 runner 命中 KV cache。

---

跨过模型准备到执行引擎的边界，模型不再自己跑 backbone。**6. runner 接管前向执行，模型只交出 readout 回调**

```go
restored, err := forward(ctx, prepared, segments, func(hidden *mlx.Array) error {
	result.Logits = append(result.Logits, m.finishScore(hidden, len(prepared.Tokens), ids, bias, row.Question.Type))
	return nil
})
cached += restored
if err != nil {
	return result, err
}
```

`mlxrunner/model/autotrustdecision/score.go` L163-L169 · 模块/层级：runner / MLX 执行边界  
一句话解释：`forward` 由 runner 实现，负责调度 backbone、复用缓存并把隐藏状态 `hidden` 交给回调；模型不拥有 GPU 线程和缓存生命周期。

---

跨过 backbone 到输出头的边界，隐藏状态变成候选答案分数。**7. readout 只取最后一行隐藏状态，投影到候选 token 并加 bias**

```go
last := hidden.Slice(mlx.Slice(), mlx.Slice(n-1, n), mlx.Slice())
selected := m.Model.UnembedCandidates(last, mlx.FromValues(ids, len(ids)))
logits := mlx.DivScalar(mlx.Add(selected, mlx.FromValues(bias, len(bias))), m.temperature[kind])
mlx.Eval(logits)
return logits.Floats()
```

`mlxrunner/model/autotrustdecision/score.go` L134-L139 · 模块/层级：模型 readout head 层  
一句话解释：只取最后一个 token 的隐藏行，映射到候选答案 token，加上每个选项的 bias，除以 temperature，再 `Eval` 并拷回 CPU float 数组；这就是最终分数值。

---

跨过模型到调用方的边界，结果被装回响应对象。**8. 响应值返回 runner；真正的 JSON 字节在下一层生成**

```go
cached += restored
if err != nil {
	return result, err
}
result.InputTokens += len(prepared.Tokens)
}
return result, ctx.Err()
```

`mlxrunner/model/autotrustdecision/score.go` L167-L174 · 模块/层级：响应组装层  
一句话解释：每个问题的 logits 被追加到 `result.Logits`，输入 token 和缓存命中 token 被累计；最终返回 `llm.ScoreResponse`。给定源码到“值”为止，API 层再把它编码成 HTTP/JSON 字节。

---

## 变体请求

1. **带图片的 `choice` 请求**
   - Step 4 的 prompt 会在 state 前插入多个 `imageMarker`，见 L91-L94。
   - Step 5 不再走纯文本分支，而是走 L117-L131：把输入拆成 `text / image / text` 多个 segment。
   - Step 6 的 `forward` 收到的 `segments` 含图片，runner 需要先跑视觉编码并展开 image token。
   - 因为多模态 token 展开会改变前缀边界，这条路径不设置纯文本的 `ScorePrefix`。

2. **`score` 或 `noul` 问题**
   - Step 4 的 `switch q.Type` 走不同分支：`noul` 必须正好 2 个选项，`score` 必须正好 6 个等级，见 L62-L75。
   - Step 7 仍然读最后隐藏行，但 `ids` 和 `bias` 改成对应 verbalizer 切片。
   - 如果选项数不对，会在 Step 4 直接返回 400，不会进入 Step 6 的前向执行。

3. **缓存前缀命中**
   - Step 5 计算 `ScorePrefix`，Step 6 的 `forward` 返回 `restored` 命中数量。
   - Step 8 把 `restored` 累加到 `CachedTokens`。
   - runner 可以跳过已缓存前缀的 backbone 计算，但 readout 仍然要在最后一个隐藏行上执行。

4. **换成另一个 scorer 后端，例如 Laya 或 D1**
   - Laya 是双向编码器，Step 5 之后不会复用因果前缀，`CachedTokens` 保持 0；Step 7 读的是每个 option marker 位置，而不是最后一行。
   - D1 会把最多 `SetSize` 个问题打包进同一行，Step 3 的行循环和 Step 7 的 readout 都按“行内多问题”布局处理。
   - Clef 把完整 schema 当成一个 backbone row，Step 7 的 joint head 一次读多个字段。
   - 共同骨架仍是 Step 1/2/6/8：runner 调 `Score`，模型准备输入，runner 跑前向，模型/runner 把结果装回 `llm.ScoreResponse`。
