# Chapter 2: Client

你在终端里敲下：

```
ollama run llama3
```

屏幕上开始一个字一个字地冒出回答。可是，**是谁把这句话送到服务器？又是谁把 token 一个接一个带回来？**

`ollama` CLI 并不自己加载模型，服务器也不会主动去读你的终端。两边中间必须有一个跑腿的人：它知道服务器地址，知道 REST API 的路径，知道请求体要 JSON 序列化，还知道响应不是一次性返回，而是一行一行流回来的。这个跑腿的人就是 `api.Client`。

你可以把它想成快递员：客户把包裹交给它，它按协议填单、送到服务器；服务器如果有回执或分批包裹，它再按顺序带回来，交给等待的人。这一章就拆开这个快递员，看它如何封装 `Generate`、`Chat`、`Pull`、`Create` 这些方法。服务器地址从哪里来，第 1 章的 [envconfig](01_envconfig.md) 已经讲清楚；这里只关心：**拿到地址之后，Client 怎么把一次 HTTP 调用做稳、做薄、做成可复用的形状。**

---

## 2.1 Client 只有两个字段

先看 `api/client.go` 里 `Client` 的定义：

```go
type Client struct {
	base *url.URL
	http *http.Client
}
```

就这两个字段（`api/client.go:38`）。`base` 是服务器根地址，`http` 是真正发请求的 HTTP 客户端。没有连接池管理，没有重试队列，没有中间件栈。它像一个只带地址簿和一辆车的快递员，不负责仓储，也不负责生产包裹。

创建方式有两种。最常用的是 `ClientFromEnvironment`：

```go
func ClientFromEnvironment() (*Client, error) {
	return &Client{
		base: envconfig.Host(),
		http: http.DefaultClient,
	}, nil
}
```

关键在 `envconfig.Host()`（`api/client.go:74`）。它把 `OLLAMA_HOST` 解析成 `*url.URL`，默认是 `http://127.0.0.1:11434`。所以 CLI、测试、第三方 Go 程序只要调用这一个函数，就能和服务端对同一个地址达成一致。第 1 章已经解释过环境变量如何集中管理，这里不再重复。

另一个入口是 `NewClient(base *url.URL, http *http.Client)`（`api/client.go:81`）。它允许你传入自定义地址和自定义 `http.Client`，测试里常用它来指向 `httptest.Server`，或者注入带超时、代理、TLS 配置的客户端。

注意这里的选择：`ClientFromEnvironment` 直接用 `http.DefaultClient`。这意味着默认没有总超时，调用方必须靠 `context.Context` 控制生命周期。这个取舍后面会展开。

---

## 2.2 非流式请求：`do` 像寄一封挂号信

不是所有接口都需要流式返回。`List`、`Show`、`Delete`、`Version` 这类请求，服务器处理完一次性回一个 JSON 就够了。Client 用 `do` 处理它们（`api/client.go:96`）。

把 `do` 的关键动作抽出来，大概是：

```go
data, err = json.Marshal(reqData)
requestURL := c.base.JoinPath(path)
request, err := http.NewRequestWithContext(ctx, method, requestURL.String(), reqBody)
request.Header.Set("Content-Type", "application/json")
respObj, err := c.http.Do(request)
respBody, err := io.ReadAll(respObj.Body)
err = checkError(respObj, respBody)
err = json.Unmarshal(respBody, respData)
```

对应到源码里的几个位置：

- 请求体先 `json.Marshal`，再包成 `io.Reader`（`api/client.go:101`）；
- 用 `c.base.JoinPath(path)` 拼出完整 URL（`api/client.go:116`）；
- 用 `http.NewRequestWithContext` 把 `context.Context` 绑到请求上（`api/client.go:132`）；
- 设置 `Content-Type`、`Accept`、`User-Agent` 三个头（`api/client.go:137`）；
- 真正发送是 `c.http.Do`（`api/client.go:145`）；
- 读完整个 body 后先 `checkError`，再反序列化（`api/client.go:156`）。

这像寄挂号信：填单、贴邮票、投递、等回执。回执如果写着“查无此人”，你不能继续拆包裹，所以 `checkError` 必须在 `json.Unmarshal` 之前。

`checkError` 在 `api/client.go:43`。它的规则很直接：

1. 状态码小于 400，视为成功；
2. 401 单独处理，返回 `AuthorizationError`，因为云端模型可能需要登录链接；
3. 其他大于等于 400 的响应，尽量把 body 解析成 `StatusError`；
4. 如果 body 不是合法 JSON，就把整个 body 当成错误消息。

这带来一个很实用的边界：服务器返回 HTML 错误页时，客户端不会只报一句“解析失败”，而是把 HTML 原文带回来，方便排查反向代理或网关问题。

---

## 2.3 流式请求：`stream` 像一路带回多个包裹

`Generate`、`Chat`、`Pull`、`Push`、`Create` 都不能等服务器全部干完再返回。生成模型时，token 是一个一个产生的；拉取模型时，进度是一段一段更新的。如果客户端用 `io.ReadAll`，用户会盯着空屏幕等到天荒地老。

所以 Client 有第二条路径：`stream`（`api/client.go:170`）。

它和 `do` 最大的区别在响应头：`Accept` 被设置成 `application/x-ndjson`（`api/client.go:203`）。NDJSON 就是“一行一个 JSON 对象”。服务器每产生一个事件，就写一行 JSON、换行、刷出去；客户端按行读，每读一行就回调一次。

核心循环可以压缩成：

```go
scanner := bufio.NewScanner(response.Body)
scanBuf := make([]byte, 0, maxBufferSize)
scanner.Buffer(scanBuf, maxBufferSize)
for scanner.Scan() {
	if err := fn(scanner.Bytes()); err != nil {
		return err
	}
}
```

这几行在 `api/client.go:217` 到 `api/client.go:257`。`maxBufferSize` 是 8 MB（`api/client.go:168`），通过 `scanner.Buffer` 放宽了 `bufio.Scanner` 默认 64 KB 的行长度限制。为什么需要 8 MB？因为有些响应行可能包含较大的 JSON，比如带图片、日志或长工具调用参数。但 8 MB 也是硬边界：单行超过它，扫描器会报错，`stream` 会把错误返回给调用方。

`stream` 对错误的处理和 `do` 类似，但多了一层“流式错误对象”：

```go
var errorResponse struct {
	Error     string `json:"error,omitempty"`
	SigninURL string `json:"signin_url,omitempty"`
}
```

它先把每一行尝试解析成这个结构（`api/client.go:222`）。如果状态码是 401，就返回 `AuthorizationError` 并带上 `SigninURL`（`api/client.go:239`）；如果状态码大于等于 400，就返回 `StatusError`；如果 JSON 里带 `error` 字段，就直接返回这个错误；只有都通过，才调用业务回调 `fn(bts)`。

这里有一个很重要的行为：**回调返回错误时，`stream` 会立刻停止读取并把这个错误向上返回**（`api/client.go:257`）。这给了调用方“中途取消”的能力。比如 CLI 里用户按 Ctrl+C，或者进度条回调发现磁盘满了，就可以返回错误，让整个拉取停止。

用快递 analogy 说：`do` 是等所有包裹到齐再签收；`stream` 是快递员每到一个包裹就敲门，你可以选择继续收，也可以说“别送了，退回去”。

下面用一张时序图看一次流式生成：

```mermaid
sequenceDiagram
    participant C as CLI
    participant L as Client
    participant H as HTTP
    participant S as Server
    C->>L: Ask to run a model
    L->>L: Build request body and URL
    L->>H: Send POST to generate endpoint
    H->>S: Deliver HTTP request
    S-->>H: Return line delimited JSON stream
    H-->>L: Read one line at a time
    L->>L: Decode one JSON chunk
    L-->>C: Invoke progress callback
```

这张图里，Client 不生产 token，也不理解模型；它只负责把 HTTP 流拆成一行一行 JSON，再翻译成 Go 的 `GenerateResponse` 或 `ChatResponse`，交给上层。

---

## 2.4 业务方法只是路由表

理解了 `do` 和 `stream`，再看 `Generate`、`Chat`、`Pull`、`Create` 就会非常轻松：它们几乎都只是“路由表 + 解码器”。

以 `Chat` 为例：

```go
func (c *Client) Chat(ctx context.Context, req *ChatRequest, fn ChatResponseFunc) error {
	return c.stream(ctx, http.MethodPost, "/api/chat", req, func(bts []byte) error {
		var resp ChatResponse
		if err := json.Unmarshal(bts, &resp); err != nil {
			return err
		}
		return fn(resp)
	})
}
```

这段在 `api/client.go:293`。它只做三件事：

1. 告诉 `stream`：用 POST，打到 `/api/chat`；
2. 把请求体 `req` 交给 `stream` 序列化；
3. 每一行响应先反序列化成 `ChatResponse`，再交给调用方的 `fn`。

`Generate` 在 `api/client.go:275`，路径是 `/api/generate`，解码成 `GenerateResponse`。`Pull` 在 `api/client.go:310`，路径是 `/api/pull`，解码成 `ProgressResponse`。`Create` 在 `api/client.go:341`，路径是 `/api/create`，同样解码成 `ProgressResponse`。`Push` 在 `api/client.go:326` 附近，也是同一套模式。

所以整个 Client 的分层非常清楚：

| 层 | 职责 | 代码位置 |
|---|---|---|
| 业务方法 | 选 HTTP 方法、选路径、选响应类型 | `api/client.go:275`、`api/client.go:293`、`api/client.go:310`、`api/client.go:341` |
| `do` | 一次性请求，读完整 body，反序列化 | `api/client.go:96` |
| `stream` | 流式请求，按行扫描，逐条回调 | `api/client.go:170` |
| `checkError` | 把 HTTP 状态码翻译成 Go 错误 | `api/client.go:43` |

这就像快递公司的面单系统：不同业务填不同地址、不同包裹类型，但运输、签收、退件流程是共用的。新增一个接口时，你通常只需要加一个很薄的方法，把路径和响应类型写清楚。

---

## 2.5 认证、取消与错误：快递员的签字和退件单

Client 还处理了两件容易被忽略、但在生产环境很关键的事：认证和取消。

认证逻辑在 `do` 和 `stream` 里各有一份。触发条件是：

```go
if envconfig.UseAuth() || c.base.Hostname() == "ollama.com" {
```

对应 `api/client.go:119` 和 `api/client.go:184`。如果启用了 `OLLAMA_AUTH`，或者目标主机是 `ollama.com`，Client 会生成一个带时间戳的 challenge，调用 `auth.Sign` 签名，把 token 放进 `Authorization` 头，同时把 `ts` 放进查询参数。

这不是普通的用户名密码登录，而是“请求级签名”：方法、路径、时间戳都参与签名。好处是每个请求都能独立校验，不依赖会话状态；代价是代理或网关如果重写了路径，签名可能对不上。这是边界，不是 bug。

取消则完全依赖 `context.Context`。`http.NewRequestWithContext` 在 `api/client.go:132` 和 `api/client.go:198` 把 context 绑到请求上；`c.http.Do(request)` 在 context 取消时会返回错误。对于 `Pull` 这种可能跑几分钟甚至几小时的请求，调用方必须传一个可取消的 context，否则只能等网络自己断。

错误处理方面，Client 的模型很薄：

- 401 返回 `AuthorizationError`，云端场景可以拿 `SigninURL` 让用户登录；
- 其他 4xx/5xx 返回 `StatusError`，里面带状态码和服务器消息；
- 流式响应中如果 JSON 带 `error` 字段，直接返回该错误；
- 回调返回的错误原样向上传播。

这套模型的好处是简单、可预测；坏处是服务器无法返回结构化的错误码，客户端只能比较字符串或状态码。对于 Ollama 这种“CLI 和本地服务器强绑定”的场景，这个取舍是合理的；如果要做多租户 SaaS，通常需要更丰富的错误契约。

---

## 设计取舍

**第一，手写薄客户端，而不是生成式 SDK。**  
`api.Client` 没有用 OpenAPI 生成器，也没有为每个端点建独立 transport。它只有 `do` 和 `stream` 两个原语，业务方法都是手写的小函数。这样做的好处是代码短、依赖少、调试直接；代价是新增端点时要手动保持路径和类型同步，容易出现“服务器加了字段，客户端没加”的漂移。对于 Ollama 这种 API 面相对稳定、客户端和服务端同仓库发布的项目，手写更划算。

**第二，流式协议选 NDJSON，而不是 WebSocket 或 SSE。**  
NDJSON 就是一行一个 JSON，普通 HTTP 响应就能承载，代理、负载均衡、curl 都容易处理。代价是它只能服务器单向推送，不能像 WebSocket 那样双向通信；而且依赖行边界，单行过大就会撞上 8 MB 的扫描上限（`api/client.go:168`）。对于 token 流和拉取进度，单向已经足够，所以这个选择很务实。

**第三，`http.DefaultClient` 不设总超时，把控制权交给 context。**  
这避免了“拉取大模型时被 30 秒超时误杀”的问题，但也意味着调用方如果忘了传 context，请求可能永久挂起。`do` 和 `stream` 都把 context 一路传进 `http.NewRequestWithContext`，这是正确的边界：库不替调用方决定生命周期，调用方必须自己负责取消。

**第四，回调是同步的，天然形成背压。**  
`stream` 在 `fn(bts)` 返回之前不会继续读下一行（`api/client.go:257`）。如果回调很慢，TCP 接收窗口会逐渐填满，服务器写入也会变慢。这是一种简单的背压机制，不需要额外队列；但如果回调里做阻塞 I/O，整个流就会被拖住。高并发场景下，调用方应该让回调尽快返回，把重活丢到自己的队列里。

**第五，错误模型只有两层：`StatusError` 和 `AuthorizationError`。**  
这让客户端很小，但也牺牲了机器可读的错误分类。上层如果想区分“模型不存在”“磁盘已满”“权限不足”，只能看状态码和字符串。对于本地 CLI 足够；对于平台化产品，这是需要扩展的地方。

---

## 面试视角

**问题一：为什么 Client 要分成 `do` 和 `stream` 两条路径？**

答题骨架：`do` 适合一次性 JSON 响应，先 `io.ReadAll` 再统一反序列化；`stream` 适合 NDJSON，用 `bufio.Scanner` 按行读、逐条回调。两条路径共享 URL 拼接、认证、错误检查，但响应消费方式不同。边界是：`stream` 有 8 MB 单行上限，且回调阻塞会形成背压；`do` 不能用于 token 流。常见错误回答是“`stream` 只是把 `do` 的 body 分块读”，忽略了 NDJSON 的行边界和逐条解码语义。

**问题二：`stream` 为什么先解析 `errorResponse`，而不是直接解析业务响应？**

答题骨架：流式响应可能在任意一行返回错误，尤其在 401 或 5xx 时，body 不是业务 JSON。先解析 `{error, signin_url}` 可以统一处理错误、登录跳转和状态码。只有没有错误时才调用业务回调。边界是：如果业务响应本身也带 `error` 字段，会被当成错误；这是协议约定，不是通用解析器。常见坑是直接 `json.Unmarshal` 成 `ChatResponse`，结果错误行被解析成空结构，用户只看到“没有输出”。

**问题三：为什么每个业务方法都重复写 `json.Unmarshal`，不抽一个泛型函数？**

答题骨架：Go 的泛型可以抽，但当前写法把“路径、HTTP 方法、响应类型”放在同一个地方，可读性强，新增端点时改动局部。重复的代码只有几行，抽象反而会增加类型参数和回调签名的复杂度。边界是：端点非常多、响应类型高度相似时，泛型或代码生成更划算。常见错误回答是“重复代码一定坏”，忽略了这个项目更看重薄和直观。

**问题四：Client 没有重试和超时，调用方要注意什么？**

答题骨架：`ClientFromEnvironment` 使用 `http.DefaultClient`（`api/client.go:74`），没有总超时；取消和截止时间完全靠传入的 `context.Context`。调用方应该为长请求设置合理的 deadline，为可取消操作传入可取消 context。边界是：`Pull` 这类长任务不能设太短的超时；重试需要调用方自己判断错误是否可重试。常见坑是直接用 `context.Background()`，导致网络挂起时永久阻塞。

**问题五：如果新增一个 `/api/foo` 端点，应该改哪里？**

答题骨架：在 `api/client.go` 加一个薄方法，选择 `do` 或 `stream`，写清 HTTP 方法、路径和响应类型；如果是流式，定义回调类型并解码每一行。请求和响应结构体放在 `api/types.go`。边界是：如果端点需要特殊认证或非 JSON body，可能要绕过现有原语。常见错误是直接在业务层手写 `http.NewRequest`，绕开统一的错误处理和认证逻辑。

---

现在你已经知道，Client 像一个快递员：它不生产包裹，也不理解包裹里装的是什么，但它知道地址、协议、签字和退件规则。`Generate` 和 `Chat` 把模型的 token 一车一车带回来，`Pull` 和 `Create` 把进度一单一单交给你。

可快递员送去的 `ChatRequest` 里到底装了什么？为什么 `Messages` 可以是多轮对话，`Tools` 又怎样影响模型输出？下一章我们拆开这个包裹，进入 [ChatRequest](03_chatrequest.md)。