# Chapter 4: gguf.Model

你下载了一个 40 GB 的模型，它躺在磁盘上是五个文件：

```
sha256-3a1f...-00001-of-00005.gguf
sha256-3a1f...-00002-of-00005.gguf
...
```

现在调度器要回答三个问题，才能决定这次请求能不能跑：

- 这个模型有多少参数、什么架构？
- 它的训练上下文长度是多少？用户请求 32k，会不会超？
- 需要多少 VRAM？

注意：**这三个问题都不需要读那 40 GB 的权重**。权重是书的正文，而这三个问题只需要书的目录和索引——第几章讲什么、总共多少页、索引里某个词出现在哪几页。

`gguf.Model` 就是 Ollama 对「这本书的目录和索引」的抽象。它把 GGUF 文件的元数据（key-value）和张量信息（tensor info）读出来，聚合成一个逻辑模型；多个分片文件在它眼里是一本书的多个分册，而不是五本独立的书。

> 本章引用采用 `path:line` 形式，行号与文末所附源码片段一致；片段未覆盖的 `File`/`Open`/`readArrayData`/`TensorReader` 细节保留原意并标注「待核」。

---

## 4.1 先看 GGUF 文件里到底有什么

GGUF 文件是**顺序**排布的，从头到尾分四段：

```
[ magic "GGUF" ][ version ][ tensor 数量 ][ key-value 数量 ]
[ key-value 表 ]        ← 元数据：架构、层数、上下文长度、tokenizer 词表……
[ tensor info 表 ]      ← 每个张量的名字、维度、类型、相对偏移
[ 对齐填充 ]
[ tensor data ]         ← 真正的权重，占 99% 的体积
```

关键点：**前两段（目录）在文件开头，最后一段（正文）在文件末尾**。所以你可以只读文件头几 MB 就拿到全部结构信息，然后关掉文件走人。

`File` 是对单个 GGUF 文件的「只读目录」句柄；它内部的 `lazy` 字段、`Open` 入口以及按 `maxArraySize` 跳过数组的具体实现不在本章所附片段中，相关行号与细节「待核」。本章真正要展开的是 `fs/gguf/model.go`：它把多个 `File` 的目录信息聚合成一个逻辑模型。

`Model` 小得让人意外（`fs/gguf/model.go:14`）：

```go
type Model struct {
	files    []string
	fileSize uint64
	kv       *Metadata
	tensors  Tensors
}
```

四个字段，每个都对应一个「索引」维度：

- `files`：这本书由哪几个分册组成，主文件在第一个；
- `fileSize`：所有分册的字节数总和，用来估磁盘、内存或传输成本；
- `kv`：合并后的 key-value 目录；
- `tensors`：合并后的张量索引，外加总字节数。

入口是 `ReadModel`（`fs/gguf/model.go:24`）：

```go
func ReadModel(path string, maxArraySize int, shards ...string) (*Model, error) {
	paths := make([]string, 1, len(shards)+1)
	paths[0] = path
	paths = append(paths, shards...)
	// ... 逐个读
}
```

第一个参数是主文件，`shards` 是其余分片。**顺序很重要**，因为主文件决定了「这本书的元数据以谁为准」。

---

## 4.2 maxArraySize：为什么要「假装没看见」一个大数组

GGUF 的 key-value 里有几个**巨大**的数组：`tokenizer.ggml.tokens`（十几万个字符串）、`tokenizer.ggml.merges`（几十万个字符串）。它们是给 tokenizer 用的，加起来可能有几十 MB。

但对「这个模型能不能跑」这个问题，它们毫无用处。

所以读取层提供了 `maxArraySize`：数组太大时，跳过内容，但记住长度，让文件指针正确前移，后续解析不受影响。具体的 `readArrayData`/`readArrayString` 跳过逻辑不在本章所附片段中，相关实现「待核」。

从调用方看，这个参数不是全局常量，而是由场景决定的：

| 调用方 | maxArraySize | 为什么 |
|---|---:|---|
| `server/model.go`（create 时读 blob） | `1` | 只要 `general.*` 标量和参数计数，越省越好；调用点见 `server/model.go:80` |
| `llm.LoadModel`（调度加载） | `1024` | 需要少量小数组（如 per-layer 配置），不需要词表；调用点见 `server/sched.go:570` |
| `gguf.Open`（公开 API） | `-1` | 全都要，调用方自己负责；该入口不在所附片段中，行号「待核」 |

**代价是什么？** 跳过之后你就真的拿不到那个数组了，只有长度。如果某个上层逻辑后来发现需要词表，它必须重新打开文件、用更大的 `maxArraySize` 再读一遍。这是用「可能重复读」换「每次都少读几十 MB」。

---

## 4.3 `Model`：四个字段，一个逻辑模型

真正的聚合发生在 `fs/gguf/model.go`。`ReadModel` 对每个路径逐个读取元数据（`fs/gguf/model.go:37`），并通过 `os.Stat` 累积文件大小。它没有缓存：每次进来都会重新打开分片、重新读元数据头和 `stat` 文件。这也是后面「负载下的表现」要讨论的成本来源。

循环体里的第一个分支是主文件：

```go
if i == 0 {
	kvCopy := *metadata
	kvCopy.values = maps.Clone(metadata.values)
	kv = &kvCopy
	architecture = metadata.Architecture()
	fileType = metadata.FileType()
}
```

第 0 个文件：把它整个 key-value 表**克隆**一份作为基准。为什么要 `maps.Clone`（`fs/gguf/model.go:51`）？因为 `metadata` 来自 `ReadFileMetadata`，它可能被别处持有或复用；如果直接在上面写 `general.parameter_count`（后面确实要写），就会污染别人的数据。这是「值语义防御」——花一次浅拷贝，换掉一整类隐蔽 bug。

第 1 到 N 个文件：**不合并 key-value**，只做两件事——校验一致性，累积计数。这样做的好处是规则简单：主片决定元数据，分片只负责证明「我们确实属于同一本书」。

---

## 4.4 分片聚合的三道校验

`ReadModel` 对每个分片做严格检查。这三段代码值得逐行看，因为如果它们缺失，模型加载失败通常会表现为「跑到一半崩溃」或「输出乱码」，极难排查。

**第一道：架构必须一致。**

在 `fs/gguf/model.go:56`：

```go
if arch := metadata.Architecture(); architecture != "unknown" && arch != "unknown" && arch != architecture {
	return nil, fmt.Errorf("%w GGUF shard %q architecture %q does not match %q",
		ErrUnsupported, path, arch, architecture)
}
```

注意 `!= "unknown"` 这个条件：有些工具生成的 GGUF 不写 `general.architecture`，这时候不能误判成「不一致」。只有**两边都明确知道**且不相等时才报错。

**第二道：量化类型必须一致。**

同样的形状，在 `fs/gguf/model.go:59` 检查 `FileType()`。一个 `q4_K_M` 的主文件和 `q8_0` 的分片混在一起，加载器会因为张量类型对不上而崩溃——但那是在分配了几十 GB 之后。

**第三道：张量名不能重复。**

在 `fs/gguf/model.go:70`：

```go
for _, tensor := range metadata.tensors {
	if _, ok := tensorNames[tensor.Name]; ok {
		return nil, fmt.Errorf("%w GGUF contains duplicate tensor %q", ErrUnsupported, tensor.Name)
	}
	tensorNames[tensor.Name] = struct{}{}
```

用一个跨分片的 `map[string]struct{}` 记录所有见过的张量名。这挡住的是最经典的用户错误：**同一片被传了两次**（比如 shard 列表里把 `00001-of-00005` 写了两次，而漏了 `00002`）。没有这道检查，加载器会看到「同名张量两份」，然后要么后者覆盖前者（悄悄算错），要么在 GPU 上分配两倍显存。

除了这三道，还有一组**溢出检查**，看起来啰嗦但必要。文件大小累加、参数计数累加、张量字节数累加之前都要检查是否越过 `math.MaxUint64`。为什么？因为这些数字后来会被拿去**算显存**。如果 `parameterCount` 因溢出变成一个很小的数，调度器会兴奋地说「这个 40B 模型只要 2 GB 显存」，然后 `llama-server` 在 CUDA 里 OOM。宁可在读元数据时报错，也不要让错误数字流进调度器。

所有这些问题共用同一个 sentinel：`ErrUnsupported`。上层可以用 `errors.Is(err, gguf.ErrUnsupported)` 统一判断「这个文件我读不了」；create 路径也有自己的错误分类，具体转换点不在本片段中，「待核」。

---

## 4.5 聚合后必须改写的那一行

循环结束后只有两行收尾代码，但它是整个函数最微妙的地方（`fs/gguf/model.go:86`）：

```go
kv.parameterCount = parameterCount
kv.values["general.parameter_count"] = Value{value: parameterCount}
```

为什么非改不可？因为**每个分片文件里都写着自己的 `general.parameter_count`，那是它自己那部分**。主文件说「我有 8B 参数」，五个分片加起来其实是 40B。如果不改写，上层拿到的永远是第一册的页数，而不是全书的页数。

这行代码也解释了为什么前面要 `maps.Clone`——不 clone 就是在别人的 map 上动手。

`Tensors` 的构造同理：

```go
return &Model{
	files:    paths,
	fileSize: fileSize,
	kv:       kv,
	tensors:  Tensors{items: tensors, size: tensorBytes},
}, nil
```

`tensorBytes` 是循环里逐张量累加出来的：先取 `tensor.NumBytes()`，溢出检查后累加。**这个数字是调度器的输入**，不是事后从文件大小推的——因为文件大小包含了对齐填充和 key-value 表，而 `tensorBytes` 才是真正的权重字节数。

`fileSize` 也有独立用途。比如 split 模型物化时，优先使用 `Model.FileSize()`，拿不到再退回 `os.Stat`。这部分调用在完整源码中存在，具体行号不在本章所附片段中，「待核」。

---

## 4.6 谁在用它，怎么用

先看调度器这一侧。`server/sched.go:570` 在决定要不要加载模型之前，先把元数据捞出来：

```go
f, loadErr = llm.LoadModel(req.model.ModelPath, 1024, req.model.ModelShardPaths...)
if loadErr != nil {
	req.errCh <- loadErr
	return false
}
```

拿到 `f *gguf.Model` 之后，马上用两样东西：纠偏后的上下文长度和显存预估。`PredictServerVRAM` 需要 `f` 里的张量字节数，才能算出「这个模型在这些 GPU 上要占多少显存」。也就是说：**`gguf.Model` 存在的意义，是让调度器在承诺分配显存之前，就能拿到足够多的确定性答案。**

再看真正的加载路径，`llm/server.go:111` 有一个很典型的「用元数据纠偏」：

```go
trainCtx := f.KV().ContextLength()
if opts.NumCtx > int(trainCtx) && trainCtx > 0 {
	slog.Warn("requested context size too large for model", "num_ctx", opts.NumCtx, "n_ctx_train", trainCtx)
	opts.NumCtx = int(trainCtx)
}
```

用户请求 `num_ctx=131072`，但模型的 `n_ctx_train` 只有 32768。不是报错拒绝，而是**静默截断到训练长度并打一条 warn**。判断依据就是 `f.KV().ContextLength()`（`llm/server.go:111`）——一个纯粹的元数据查询，不需要碰任何权重。

同样的规则也会提前在调度阶段用一次，因为显存预估要基于纠偏后的 `num_ctx`。**同一个元数据被两处消费**——这正是把元数据抽象成对象的好处：不需要两套解析逻辑。

下面这张图串起一次完整的加载决策：

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant L as Loader
    participant R as ReadModel
    participant F as Shard File
    S->>L: Ask for model metadata
    L->>R: ReadModel with primary path and shards
    loop Each shard
        R->>F: Read header and key value table
        F-->>R: Metadata plus tensor index
    end
    R->>R: Validate architecture and merge counts
    R-->>L: Aggregated metadata only
    L-->>S: Model handle
    S->>S: Clamp context to training length
```

请注意最后一步之前的所有箭头：**没有一个箭头触碰 tensor data**。

---

## 4.7 `Tensors`：按前缀算账

`Tensors` 是一个只读视图，只有两个主要方法。`Items` 按前缀筛选张量；实现里如果没有传前缀，就返回全部；否则只按第一个前缀匹配，并把命中的张量逐个 clone。为什么不支持多个前缀？因为 `Items` 的典型用途是诊断和展示，简单可预期比「一次匹配很多模式」更重要。

`Size` 按前缀累加字节数（`fs/gguf/model.go:150`）：

```go
func (t Tensors) Size(prefixes ...string) uint64
```

为什么是**前缀**而不是精确名字？因为张量命名有规律。一个 Transformer 的注意力层张量大概长这样：

```
blk.0.attn_q.weight
blk.0.attn_k.weight
blk.0.attn_v.weight
blk.0.ffn_gate.weight
...
blk.31.attn_q.weight
```

想知道「注意力部分占多少字节」，就传 `blk.*.attn_` 之类的前缀。想知道「MoE 专家总共多大」，就传对应的前缀。**不需要遍历全部张量名再自己 grep**。

两个方法有一个重要的不对称：

- `Items()` 会逐个 clone 张量信息，把每个张量的 `Shape` 切片也复制一份——调用方拿到的是一份可以随便改的独立数据；
- `Size()` 不复制任何东西，只是累加 `tensor.NumBytes()`（`fs/gguf/model.go:150`）。

所以热路径（显存预估）用 `Size`，冷路径（诊断、展示、逐层分析）用 `Items`。这是一个非常朴素的取舍：**防御性拷贝按需提供，不在高频路径上白花分配。**

`Model` 自己的访问器也遵循同样的原则：`Files()` 返回克隆后的文件列表，但 `KV()` 和 `Tensors()` 直接返回内部指针或值。所有访问器都有 nil 检查，`nil` 的 `*Model` 返回零值而不是 panic——这让「模型还没加载时打印元数据」这类调试代码不用到处写 `if m != nil`。

---

## 4.8 `Model` 有意不提供的东西

回头看 `Model` 的方法列表：`Files`、`FileSize`、`KV`、`Tensors`。**没有 `TensorReader`。**

`File` 侧可能提供按张量读取数据的能力，但 `Model` 不暴露它。为什么？因为**张量的 `Offset` 是相对于各自文件的数据区起点的**。聚合之后，`blk.17.ffn_down.weight` 到底在第 3 片的哪个字节？`Tensors` 里只剩一个 `TensorInfo`，没有「它来自哪个文件」的信息。`File` 侧如何计算绝对偏移、如何做完整性校验，本章所附片段未包含，相关实现「待核」。

这是刻意的边界：`gguf.Model` 是**元数据层**，不是**读取层**。真正要读权重的是 `llama-server` 子进程，它拿到的是文件路径列表，自己按 GGUF 规范打开分片。Go 侧不需要重复实现一遍分片寻址。分片物化与别名目录的处理在 `llm/model_split.go` 中有独立逻辑，但那属于启动准备，不属于 `gguf.Model` 的元数据职责。

---

## 设计取舍

**为什么不在 `ReadModel` 里就把张量数据加载进来？**

因为调用它的两个场景都不需要数据。调度器要的是「多少字节」，加载器要的是「上下文多长」，create 路径要的是「参数多少」。如果要加载数据，一个 40 GB 模型的首次请求会多花几十秒在磁盘 IO 上，而结果只用来填三个整数。反过来，代价是：任何真正要读权重的场景都必须自己再走一遍分片寻址逻辑，这份逻辑在 Go 侧和 `llama-server` 侧各有一份。`llama-server` 侧实现细节「待核」。

**为什么元数据只用第一个分片，而不是逐字段合并？**

GGUF 分片的约定就是「每片都带一份完整的 `general.*` 元数据，但只有主片的 `tokenizer.*` 是权威的」。`ReadModel` 只把第 0 个文件的 key-value 克隆为基准（`fs/gguf/model.go:51`），后续分片只校验架构（`fs/gguf/model.go:56`）和量化类型（`fs/gguf/model.go:59`）。逐字段合并需要一个「哪个 key 该信谁」的规则表，规则表本身会成为维护负担和 bug 来源。取主片、只校验架构与量化类型一致，是**用严格换简单**：不一致就报错，让用户重新下载，而不是猜。

代价是：如果某个工具生成的分片主片缺了某些可选字段，聚合后的 `Model` 就拿不到这些字段。此时应把它当作生成器的问题，而不是让聚合器承担「猜字段」的职责。

**为什么用 `lazy` 而不是「打开时全扫一遍」？**

因为一次完整的 key-value 扫描意味着要读完那几十 MB 的 tokenizer 数组。`lazy` 与 `maxArraySize` 的具体实现不在本章所附片段中，「待核」；但从调用方可以确认：create 路径用 `maxArraySize=1`（`server/model.go:80`）在毫秒级完成元数据提取，调度加载用 `1024`（`server/sched.go:570`）。代价是**错误延迟暴露**：打开成功不代表文件没问题，真正的解析错误可能等到访问 `KeyValues()` 或 `TensorInfos()` 时才浮现。只调用打开接口而不消费内容，你永远不知道这个文件是不是坏的。

**负载下的表现如何？**

`ReadModel` 没有缓存。每次调度器尝试加载模型，都会重新读全部分片的元数据（`fs/gguf/model.go:37`）。对于一个 5 分片的模型，这是 5 次打开文件、读头几 MB。在单模型、低频加载的场景下完全无所谓；但在「多个模型反复换入换出」的压力测试里，这部分开销会稳定地出现在每个 load 尝试上。张量索引表的扫描量约为 `张量数 × 每条记录大小`（该估算「待核」），1000 个张量并不大——真正的成本在打开文件和读 key-value 表头，不在数据量。

---

## 面试视角

**Q1：为什么 GGUF 把元数据和张量数据分成两段，`gguf.Model` 只读前一段？**

答：因为「这个模型是什么」和「这个模型的权重是什么」是两个不同频率的问题。前者每次加载都要问，答案只有几 KB；后者只有推理时才需要，答案是几十 GB。把两者放在文件的不同位置，就能用一次顺序读拿到结构、用 mmap 或分块读拿到权重。`ReadModel` 的入口在 `fs/gguf/model.go:24`，调度器通过 `LoadModel` 调用它（`server/sched.go:570`），拿到的只是元数据；加载器后来读 `ContextLength()`（`llm/server.go:111`），同样不碰权重。边界是：任何需要读权重按字节寻址的场景，必须回到单个 `File`，因为聚合后的 `TensorInfo` 不再携带「来自哪个分片」的信息。

*常见误区*：说「因为元数据小所以放在前面」。大小不是原因，**访问频率和时序**才是——如果元数据也很大（比如词表几十 MB），仍然会放在前面，只是要用 `maxArraySize` 跳过。

**Q2：分片 GGUF 聚合时要做哪些一致性校验？漏掉一个会怎样？**

答：三道：架构名一致（`fs/gguf/model.go:56`）、量化类型一致（`fs/gguf/model.go:59`）、张量名不重复（`fs/gguf/model.go:70`）。另外还有一组溢出检查，防止累加后的参数计数或字节数回绕成小数字。漏掉架构校验，加载器会在启动 `llama-server` 后用错的计算图配置；漏掉量化类型校验，会在分配了几十 GB 显存之后才因为张量类型不匹配崩溃；漏掉张量名去重，同一分片被传两次时会出现「同名张量两份」，要么静默覆盖算错，要么双倍分配显存。所有错误都用 `ErrUnsupported` 包装，让上层能统一识别。

*常见误区*：只提「检查文件是否存在 / 大小是否对」。这些是文件层的事，`ReadModel` 关心的是**跨文件的语义一致性**。

**Q3：`maxArraySize` 这个参数解决什么问题？代价是什么？**

答：GGUF 的 key-value 里有几个几十 MB 的数组（tokenizer 词表、merge 规则），对「模型能不能跑」这个问题毫无用处。读取层在数组长度超过 `maxArraySize` 时不读内容、只记长度，然后文件指针照样前移；具体跳过实现不在本章片段中，「待核」。这样 create 路径可以用 `maxArraySize=1` 在毫秒级完成元数据提取（`server/model.go:80`），调度加载用 `1024`（`server/sched.go:570`）。代价是：被跳过的数组之后就拿不到了，上层如果后来发现需要，必须重新打开文件再读一遍——用「可能重复读」换「每次都少读几十 MB」。

*常见误区*：以为这是「流式解析」或「懒加载」。懒加载和主动丢弃是两件事，`maxArraySize` 解决的是「明知道不需要的大数组不要读」。

**Q4：`Tensors.Items()` 和 `Tensors.Size()` 为什么一个有防御性拷贝、一个没有？**

答：`Items()` 返回 `[]TensorInfo`，每个 `TensorInfo` 里有一个 `Shape []uint64` 切片。如果不 clone，调用方改一下 shape 就污染了 `Model` 的内部状态——而这个 `Model` 可能正被调度器共享。所以 `Items()` 在追加命中项时会 clone 张量信息，连 `Shape` 也复制。`Size()` 只返回一个 `uint64`（`fs/gguf/model.go:150`），没有任何共享的可变状态，所以不需要拷贝。热路径（显存预估）走 `Size`，冷路径（诊断展示）走 `Items`，这样高频调用不产生额外分配。这是一个典型的「按需为安全性付费」的取舍。

*常见误区*：说「Go 里切片是引用类型所以要拷贝」。真正的原因是**跨边界共享可变状态**，而不是语言特性——如果 `Shape` 是定长数组，这个问题就不存在了。

**Q5：如果聚合后的 `Model` 需要读某个张量的原始字节，应该怎么办？**

答：不应该让 `gguf.Model` 承担这个职责。`Model` 是元数据层，聚合后的 `TensorInfo` 没有携带「来自哪个分片」的信息；片段中的 `Model` 访问器也只暴露文件列表、文件大小、KV 和 Tensors。需要读权重时，应回到单个 `File` 或交给真正加载权重的子进程，由它按分片路径和 GGUF 规范自行寻址。这样边界清晰：元数据层回答「是什么、多大、上下文多长」，读取层回答「字节在哪里、怎么读」。至于 `File` 侧具体的 `TensorReader`/偏移校验实现，本章所附片段未包含，「待核」。

这也正是 `gguf.Model` 作为元数据层的边界：它把能提前回答的问题答完，把必须读权重的问题留给真正的加载器。