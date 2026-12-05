# Chapter 1: envconfig

假设你在一台笔记本上敲下两条命令：

```
ollama serve
ollama run llama3
```

前者是服务器，要监听端口、准备 GPU、加载模型；后者是 CLI，只负责把消息丢过去再打印 token。两个进程工作目录不同、shell 环境不同，可它们必须对同样几个问题给出**一致的答案**：

- 服务应该监听哪个地址？客户端应该连哪个地址？
- 模型文件放在哪个目录？
- 一个模型在内存里最多待多久，然后被卸载？

如果每个子系统都自己去读 `OLLAMA_HOST`，字符串格式稍微一歪就会出现「客户端连 `http://0.0.0.0:11434` 连不上，服务器却觉得自己在这个地址上监听」的经典事故。所以 Ollama 做了一件很朴素的事：**把所有环境变量集中到一个包里，并在这里定下格式、默认值和优先级**。

这个包就是 `envconfig`。它像家里的总控面板——你不需要在不同的房间各拉一根电线，只要去面板上看一眼、或者动手改一个开关。

---

## 1.1 一切从 `Var` 开始

整个包最底层是 `envconfig/config.go` 里的 `Var`：

```go
func Var(key string) string {
	return strings.Trim(strings.TrimSpace(os.Getenv(key)), "\"'")
}
```

它只做两件事：

1. 用 `TrimSpace` 去掉首尾空白；
2. 用 `Trim(..., "\"'")` 去掉首尾的引号和单引号。

这两步看起来可有可无，但解决了一个常见的用户踩坑场景：`OLLAMA_HOST="127.0.0.1:11434"`（在 shell 里引号被保留到环境变量里），如果不剥掉引号，下一层解析 URL 时就会得到一个 host 名里带引号的怪 URL。`Var` 把这些「外壳」统统剥掉，让后续所有函数只需要面对裸值。

顺带一个 quirk：`strings.Trim` 会**从两端反复**剥，所以 `OLLAMA_HOST='"'"'foo'"'"'` 也会变成 `foo`。这不是设计目标，只是 `Trim` 天然行为，正常用户不会这么写，但值得记住。

---

## 1.2 `Host()`：四步把一段字符串变成 `*url.URL`

环境变量只是字符串，而 HTTP 客户端、Gin 服务器、CORS 中间件真正需要的是 `scheme://host:port` 的结构。把字符串「拼装」成 URL 是 `Host()` 的工作。它大致分四步。

**第一步，切 scheme。** `envconfig/config.go:26`：

```go
scheme, hostport, ok := strings.Cut(s, "://")
```

如果用户写了 `http://` 或 `https://`，`ok` 为真；否则 `ok` 为假，落到默认值。

**第二步，没有 scheme 的情况。** `envconfig/config.go:28-32`：

```go
case !ok:
	scheme, hostport = "http", s
	if s == "ollama.com" {
		scheme, hostport = "https", "ollama.com:443"
	}
```

这里有一个非常值得注意的**特例**：如果 `OLLAMA_HOST` 直接是 `ollama.com`，就自动补全为 `https://ollama.com:443`。原因是 Ollama 的云端模型流量要走 TLS，用户不该为了连云端手写 `https://`。这个小小的 if 是「本地默认 HTTP，云端默认 HTTPS」的开关。

**第三步，确定默认端口。** `envconfig/config.go:33-36`：

```go
case scheme == "http":
	defaultPort = "80"
case scheme == "https":
	defaultPort = "443"
```

用户在 URL 里显式写了 scheme，就意味着他想用那个 scheme 的标准端口（除非他后面再写端口）。

**第四步，切 host 和 port，并兜底。** `envconfig/config.go:39-52`：

```go
hostport, path, _ := strings.Cut(hostport, "/")
host, port, err := net.SplitHostPort(hostport)
if err != nil {
	host, port = "127.0.0.1", defaultPort
	...
}
if n, err := strconv.ParseInt(port, 10, 32); err != nil || n > 65535 || n < 0 {
	slog.Warn("invalid port, using default", ...)
	port = defaultPort
}
```

我特别喜欢这一段的两处「静默容错」：

- `net.SplitHostPort` 失败时先设默认值，但随后若 `hostport` 是合法 IP 或非空字符串，则保留该 host；仅空 `hostport` 使用 `127.0.0.1`；
- 端口如果不是合法的 0–65535 整数，也回退到默认端口，只是打一行 `slog.Warn`。

换句话说，**环境变量写错了，服务还是能启动**，只是用默认值。这是一个刻意的选择，稍后的「设计取舍」会讨论它的代价。

最后返回 `&url.URL{Scheme, Host: net.JoinHostPort(host, port), Path: path}`，见 `envconfig/config.go:55-59`。

顺便说一句，`Host()` 还有个兄弟 `ConnectableHost()`：它把 `0.0.0.0`、`::` 这类**绑定地址**替换成 `127.0.0.1` / `::1`，因为 Windows 上用 `0.0.0.0` 发起连接会直接失败。这种「服务端能绑、客户端连不了」的细节，正是集中配置层存在的意义——把差异藏在一个函数里，调用者不需要知道。

---

## 1.3 两个最常用的门面函数

`Host()` 解决「连哪里」。接下来两个函数解决「模型放哪里」和「多久卸载」。

### `Models()`

`envconfig/config.go:113` 起的几行：

```go
func Models() string {
	if s := Var("OLLAMA_MODELS"); s != "" {
		return s
	}
	home, err := os.UserHomeDir()
	if err != nil {
		panic(err)
	}
	return filepath.Join(home, ".ollama", "models")
}
```

逻辑简单到不需要解释：优先读环境变量；读不到就拼 `$HOME/.ollama/models`。`os.UserHomeDir` 失败时直接 `panic`——因为「没有 home 目录」对一个桌面服务来说已经是不可恢复的环境错误，早失败比启动到一半才发现更友好。

### `KeepAlive()`

`envconfig/config.go:129` 起的函数更有意思：

```go
keepAlive = 5 * time.Minute
if s := Var("OLLAMA_KEEP_ALIVE"); s != "" {
	if d, err := time.ParseDuration(s); err == nil {
		keepAlive = d
	} else if n, err := strconv.ParseInt(s, 10, 64); err == nil {
		keepAlive = time.Duration(n) * time.Second
	}
}
if keepAlive < 0 {
	return time.Duration(math.MaxInt64)
}
```

三个行为点：

1. **默认 5 分钟**；
2. **两种输入格式**：`5m`、`300s` 走 `time.ParseDuration`，`300` 走「按秒解析」的兜底；
3. **负数 = 无限**：`time.Duration(math.MaxInt64)` 大约 292 年，等价于「永不卸载」。

第 3 点是所有超时类设置里都会出现的「哨兵值」套路。下游调度器只关心「有没有过期定时器」，不需要为负数开一个分支——负数在 `KeepAlive()` 出口就已经被翻译成「极长」。

---

## 1.4 `~/.ollama/server.json`：文件也能当配置源

到目前为止，`envconfig` 只看环境变量。但有一个设置例外：**是否禁用云端功能**。它既可以从环境变量 `OLLAMA_NO_CLOUD` 设置，也可以从一个 JSON 文件 `~/.ollama/server.json` 里读取。

对应代码在 `envconfig/config.go` 里：

```go
type serverConfigData struct {
	DisableOllamaCloud bool `json:"disable_ollama_cloud,omitempty"`
}
```

读取逻辑是懒加载 + 缓存：

```go
func loadServerConfig() {
	serverCfgMu.RLock()
	if serverCfgLoaded {
		serverCfgMu.RUnlock()
		return
	}
	serverCfgMu.RUnlock()

	// ... 读文件、解析 ...
	serverCfgMu.Lock()
	defer serverCfgMu.Unlock()
	if serverCfgLoaded {
		return
	}
	serverCfg = cfg
	serverCfgLoaded = true
}
```

这是教科书式的**双检锁**：先用读锁快速判断「是否加载过」，没有才真正读文件；读文件这件事可能耗时且会 IO，所以放在锁外；最后再用写锁复核一次，避免两个 goroutine 同时进来时重复提交。`cachedServerConfig()` 再包一个读锁，让「已加载」的常规路径只是一个原子读。

对外暴露的 `NoCloud()` 决定「云功能是否禁用」，**环境变量优先于文件**：

```go
func NoCloud() bool {
	if NoCloudEnv() {
		return true
	}
	loadServerConfig()
	return cachedServerConfig().DisableOllamaCloud
}
```

再旁边还有一个 `NoCloudSource()`，返回 `"none"`、`"env"`、`"config"`、`"both"` 之一。它存在的目的是让日志里能说清楚「这次禁用是环境变量触发的，还是配置文件触发的」——这在排障时非常值钱。

> 具体行号我无法百分百确定（文件较长，此处为**待核**），但函数名 `loadServerConfig`、`cachedServerConfig`、`ReloadServerConfig`、`NoCloud`、`NoCloudSource` 与行为描述是准确对应的。可以全局搜索这些名字快速定位。

---

## 1.5 类型化封装：为什么是函数，而不是常量

读到这里你可能会问：为什么 `NumParallel`、`MaxRunners`、`FlashAttention` 这些设置不定义为 `const` 或 `var`，而是定义为**返回函数**？

```go
func Bool(k string) func() bool { ... }
func Uint(key string, defaultValue uint) func() uint { ... }

var (
	NumParallel = Uint("OLLAMA_NUM_PARALLEL", 0)
	MaxRunners  = Uint("OLLAMA_MAX_LOADED_MODELS", 0)
	FlashAttention = BoolWithDefault("OLLAMA_FLASH_ATTENTION")
)
```

调用方写出来是这样的（`server/sched.go:InitScheduler`）：

```go
maxQueue := envconfig.MaxQueue()
```

注意 `MaxQueue()` 多了对括号——这是一个函数调用，意味着**每次用都重新读环境变量并重新解析**。

这个设计有三层收益：

1. **顺序无关**：包初始化时拿到的值可能和用户最终的设置不一致，函数形式把这个决定推迟到「真正需要的那一刻」。
2. **可测试性**：测试里 `t.Setenv("OLLAMA_NUM_PARALLEL", "4")` 之后直接调用 `NumParallel()` 就能拿到 4，不需要「重置整个包」。
3. **性能无所谓**：`os.Getenv` 本质是 map 查找，`strconv.ParseUint` 也极快；相对于一次模型加载（几百 MB 到几 GB），这里多点解析根本不可测量。

代价也很清楚：**你没法一眼看到「当前值」**。想知道 `MaxRunners()` 现在是多少，必须真的调用一次。所以代码里没有「`envconfig.NumParallel` 字段」，只有 `envconfig.NumParallel()`，读者必须建立这个新习惯。

同一个模式在 `BoolWithDefault` 里还有一个隐藏行为值得点出：

```go
if s := Var(k); s != "" {
	b, err := strconv.ParseBool(s)
	if err != nil {
		return true
	}
	return b
}
```

如果环境变量**有值但无法解析**，它返回 `true`，不是 `defaultValue`。也就是说 `OLLAMA_FLASH_ATTENTION=garbage` 会被当成「开启闪存注意力」。这是一个「宁可开、不要静默关」的保守选择，但如果你习惯「非法值 = 默认值」的框架，可能会踩坑。

---

## 1.6 谁在消费 envconfig

`envconfig` 之所以被称为「总控面板」，是因为**几乎每个子系统都问它问题**。几个可以直接从代码里看到的消费者：

- `api/client.go:ClientFromEnvironment()` 里只有一句 `base: envconfig.Host()`。CLI 之所以能把请求发到正确的 URL，就是这一步。
- `cmd/cmd.go:isLocalhost()` 调用 `envconfig.Host()`，判断当前配置是否指向本机——`ollama create` 的 safetensors 导入是否走远端就靠它分流。
- `server/sched.go:InitScheduler()` 用 `envconfig.MaxQueue()` 决定请求队列容量。
- `server/sched.go:load()` 用 `envconfig.NumParallel()` 和 `envconfig.KeepAlive()` 决定并行数和卸载窗口。
- `llm/server.go:NewLlamaServer()` 用 `envconfig.KvCacheType()` 选择 KV cache 的量化类型。
- `discover/runner.go` 用 `envconfig.LLMLibrary()`、`envconfig.CudaVisibleDevices()` 等决定跑哪个后端、看到哪些 GPU。

这些调用方里的每一个都可以独立读环境变量，但一旦这样做，就会出现「客户端看到的 host」和「服务器绑定的 host」不是同一个来源的问题。集中到 `envconfig` 之后，所有子系统面对的都是**同一个函数名**，行为差异被压到了这一层。

顺带一个额外能力：`AsMap()` 与 `Values()` 会把当前所有配置整理成一张表，`ollama serve` 启动时打印的「配置一览」就来自这里。它也是给 `OLLAMA_DEBUG` 之外的一种「自检」手段——出问题时先跑一次，看看 envconfig 自己认为的值是什么，排障成本立刻减半。

---

## 1.7 一次典型启动的时序

下面这张图把「谁在什么时候问谁」串起来。看图之前先给结论：**一次请求路径上，环境变量会被读两次——一次是 CLI 决定连哪里，一次是 Server 决定模型留多久**。

```mermaid
sequenceDiagram
    participant U as User
    participant CLI as CLI
    participant EC as envconfig
    participant API as API Client
    participant S as Server

    U->>CLI: run ollama with model
    CLI->>EC: ask for configured host
    EC-->>CLI: return scheme and address
    CLI->>API: create client for that host
    API->>S: send chat request
    S->>EC: ask keep alive duration
    EC-->>S: return unload timeout
    S-->>API: stream response
    API-->>CLI: forward chunks
    CLI-->>U: print tokens
```

请注意 `envconfig` 是**双端共用**的：它既服务客户端（`api` 包），也服务服务端（`server` 包）。这样的设计没有「配置中心」，但有「配置入口」，所有子系统都从这个入口拿到值。

---

## 1.8 设计取舍

**取舍一：函数读取 vs 一次性快照。**
另一种实现是包初始化时把所有环境变量读成结构体字段（`Config{ NumParallel int; KeepAlive time.Duration; ... }`）。这样每处访问都只是读字段，性能更好、代码更直观。Ollama 选择了函数形式，因为它带来**可测试性**和**顺序无关性**——你可以随时 `t.Setenv` 后调用一次，看新值；不用担心初始化顺序。代价是「当前值」不是一等公民，调试时得真的调用。对于 `OLLAMA_DEBUG=1` 这类「进程生命周期内不该变」的设置，这种代价几乎不可见。

**取舍二：只支持环境变量 + 一个 JSON 文件，不做 schema 演进。**
大多数现代服务会做 `config.toml` 或 `config.yaml` + 环境变量 + CLI 参数的优先级链。Ollama 只用环境变量和 `~/.ollama/server.json`，而且后者只有一个字段 `disable_ollama_cloud`。好处是**没有版本化的 config schema、没有「旧版本遇到新字段就崩」的问题**；坏处是没有集中文档和类型校验，字段格式在代码里「隐式定义」。这是典型的「先简单后补」路线，短期内会看到，但当字段数量再翻一倍时，建议引入 schema 校验（或至少一个 `--check-config` 子命令）。目前语义上唯一有「优先级」的地方就是 `NoCloud()` 的 `env > file`。

**取舍三：非法端口/非法布尔值不抛错，只 `slog.Warn`。**
`Host()` 在端口越界时回退到默认端口；`BoolWithDefault` 在解析失败时返回 `true`。好处是**任何用户误配置都不会让服务起不来**；坏处是「用户以为设了，其实没生效」的隐形坑。这类问题在本地开发中很少被注意，但在生产环境（尤其是 systemd unit 里传错一个变量）排查成本很高。判断标准是：这个设置是否**关键路径不可中断**。`OLLAMA_HOST` 是关键路径，所以沉默兜底；如果将来加一个「删除前必须确认」的变量，可能就需要严格解析了。

**取舍四：负数 `KeepAlive` 编码成 `MaxInt64` 而不是 `-1` 语义。**
下游代码只要判断「有没有定时器 / 有没有过期」即可，不需要区分「用户设 -1」「用户设一个巨大数」两种意图。这个「归一化」让调度器更简单，但丢失了「用户到底设了什么」的信号。如果将来日志需要精确报告用户设置，就得在 `KeepAlive()` 出口附带一个来源信息——那反而会破坏函数的简洁返回签名。这是一个「抽象泄漏」的经典边界：**最简洁的接口往往也是最不透明的接口**。

**取舍五：`server.json` 懒加载 + 缓存，只有在 `ReloadServerConfig()` 时才刷新。**
好处是无文件监听、无热重载复杂度；坏处是**用户改了文件不重启就不生效**。因为 `disable_ollama_cloud` 很少改动，这个设计合理。但它是一个容易被忽略的坑：如果有人在 issue 里说「我改了 `server.json` 但没生效」，答案几乎肯定是「重启 server」。

**负载下的风险点：** `Host()`、`Models()`、`KeepAlive()` 都是纯读操作，本身不会成为瓶颈。真正的风险在 `ReloadServerConfig()` 上——它是唯一会写全局状态的地方。如果 `NoCloud()` 被高频调用（比如每个请求路径上都有），而某个后台任务恰好触发 `ReloadServerConfig()`，理论上会有一瞬间的缓存抖动。`RWMutex` 保证了正确性但会引入争用；考虑到云禁用标志本身的调用频率极低，这一点可以接受，但不要为了「一致性」而把 `Reload` 变成每个请求都调一次。

---

## 1.9 面试视角

**Q1：`envconfig` 为什么不把环境变量读成常量，而用 `Bool("X")` 返回 `func() bool`？**

机制：函数形式把「读取+解析」推迟到调用点，避免包初始化顺序问题，也让测试可以 `t.Setenv` 之后立刻拿到新值。数字取舍：`os.Getenv` 是 map 查找，微秒级；相对一次模型加载可以忽略。边界：如果某个设置被高频调用（比如每个 token 都查一次 `envconfig.Foo()`），就应改成「进程启动时快照一次」而不是逐次读；目前 `envconfig` 里的调用点都发生在启动或调度层面，不在热路径。

常见错误答案：「闭包是为了性能优化」——恰恰相反，闭包每次都读。真正的理由是正确性和可测试性。

**Q2：`NoCloud()` 为什么需要双检锁？去掉第二次检查会怎样？**

机制：第一次用读锁快速判断「是否加载过」；没加载才去读文件（慢 IO）；最后再用写锁复核一次，只有真正提交者会把 `serverCfgLoaded` 置为 `true`。去掉第二次检查的后果：两个 goroutine 同时读到 `false`，各自读文件、各自提交，文件在两次读取之间变化时出现**最后写者赢**的覆盖——虽然 `NoCloud` 这种场景不会真的出现差异，但复用到其他会变的配置就会出错。代价：写锁持有时间很短，因为 IO 在锁外做了，所以争用很小。

常见错误答案：「双检锁是 Java 特有的，Go 里不需要」——Go 里同样需要（除非你能证明读侧永远在初始化之后）。重点不是语言，而是「懒加载 + 可见性保证」。

**Q3：`KeepAlive()` 为什么把负数映射到 `MaxInt64` 而不是返回错误或 `-1`？**

机制：调度器需要的是「一个可以用来起 `time.AfterFunc` 的时长」，不是「用户意图编码」。`MaxInt64` 纳秒约等于 292 年，实际上「永不过期」，于是下游只有一种代码路径：设置定时器 / 不设置定时器。代价：如果将来想让日志区分「用户设了 `-1`」和「用户设了 `1000000000000000000`」，这个出口会丢掉信息，需要在返回结构里加 source 字段。边界：任何「哨兵值」设计都意味着下次加新语义时可能需要返回结构体而不是基础类型。

常见错误答案：「`-1` 不行是因为 `time.AfterFunc` 不接受负数」——错，`time.AfterFunc(-1, fn)` 会立即触发。真正的问题不是能不能传，而是负数在比较时对下游不友好。

**Q4：`OLLAMA_HOST=0.0.0.0:11434` 时，CLI 为什么可能连不上？**

机制：`0.0.0.0` 是**绑定**地址（监听所有网卡），但它不是一个**可连接**的目的地址；`ConnectableHost()` 把 `0.0.0.0` 映射为 `127.0.0.1`、`::` 映射为 `::1`，因为 Windows 上直接用 `0.0.0.0` 发起 `connect()` 会失败。数字上：这只是把两个字面量做替换，不涉及 DNS 解析。边界：这种映射只在「本机连接」场景下成立；如果用户故意想通过 `0.0.0.0` 访问远程机器上的服务，这个替换会让 CLI 走到错误的地址——所以 `isLocalhost()` 那类判断在 `cmd` 层也做了兜底。

常见错误答案：「`0.0.0.0` 等价于 `localhost`」——只在监听语义上成立，不是所有操作系统都这么认为，Go 在 Windows 上的行为尤其不同。

**Q5：新增一个既能用环境变量、又能用 `server.json` 文件设置的字段，你会怎么改？**

机制：在 `serverConfigData` 加字段并打 `json` tag；新增一个读取函数（或复用 `NoCloud` 的模式）依次检查环境变量、文件、默认值；如果要展示来源，就仿照 `NoCloudSource` 返回来源字符串。数字取舍：这会引入「两个来源」判断，需要考虑「env 存在但值为空字符串」的边界——`Var` 返回空字符串时，应该视为「未设置」还是「显式清空」？Ollama 的现有写法一律当作未设置（比如 `if s := Var(...); s != ""`）。边界：文件和 env 同时存在时，需要明确定义优先级并写进文档；否则用户永远搞不清为什么「我改了配置文件没效果」。

常见错误答案：「直接加到 `AsMap()` 里就完事」——`AsMap()` 只是展示，真正的读取逻辑必须显式写一遍，否则字段永远拿不到值。

---

## 1.10 下一章

看到这里，你已经理解了 `envconfig` 的定位：**它是所有子系统共同提问的那张面板，而不是一个被反复读入的结构体**。我们用 `Host()` 解释了「连哪里」，用 `Models()` 解释了「放哪里」，用 `KeepAlive()` 解释了「留多久」，又用 `~/.ollama/server.json` 展示了「环境变量之外的一个出口」。

那么问题来了：**谁最先用这张面板？** 在上面的时序图里，是 CLI 先问 `envconfig` 拿到 URL，然后把这个 URL 交给一个 HTTP 客户端，由它负责跟服务器握手。这个客户端就是下一章的主角——它把一次 `ollama run` 变成了一条 `POST /api/chat` 请求。如果你想知道它怎么构造请求、怎么处理流式响应、怎么在 401 时引导你去登录，请继续阅读 [Client](02_client.md)。