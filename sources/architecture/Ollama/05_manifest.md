# Chapter 5: manifest

你拉下一个模型，打开模型目录，看到的不是 `llama3.gguf`，而是一排名字像乱码的文件：

```
sha256-3a1f... 
sha256-9c02...
sha256-e71b...
```

现在问题来了：**哪个文件是权重？哪个是配置？哪个是模板？如果两个模型共用了同一段权重，删除其中一个时，怎么知道另一个不会坏？**

这就是 `manifest` 要解决的问题。你可以把它想成一个仓库：blob 是货架上一只只按内容编号的箱子，manifest 是贴在模型名后面的装箱单。装箱单不存货物本身，只记录“这个模型由哪几个箱子组成、每个箱子的编号是什么、先开哪个后开哪个”。模型引用解析，就是拿着模型名找到装箱单，再按装箱单去货架上取箱子。

这一章不重复 [envconfig](01_envconfig.md) 里模型目录从哪里来，也不重复 [gguf.Model](04_gguf_model.md) 里 GGUF 元数据怎么读。这里只关心中间那层：**名字如何变成一组摘要，摘要如何变成磁盘上的 blob，以及创建、删除、拉取时这张装箱单如何保持可信。**

---

## 5.1 为什么不能直接按模型名存文件

最朴素的方案是：

```
models/llama3/model.gguf
models/qwen/config.json
```

简单，直观，但很快会撞墙。

第一，**共享**。很多模型来自同一个基座，模板、参数、许可证甚至部分层可能完全相同。如果每个模型目录都复制一份，磁盘会被重复内容撑爆。

第二，**完整性**。下载到一半断网，文件看起来在，内容却坏了。按模型名存文件，你很难仅凭文件名判断“这份权重是不是完整的”。

第三，**并发**。两个进程同时拉同一个模型，或者一个模型被两个标签引用，按名字写文件就会出现“谁覆盖谁”的问题。

Ollama 的选择是内容寻址：**先对内容做 SHA256，得到摘要，再用摘要当文件名。** 内容一样，摘要就一样；摘要一样，磁盘上只存一份。manifest 则负责把人类可读的模型名映射到一组摘要。

这就像图书馆不按“张三借的书”上架，而按 ISBN 上架；借阅记录再告诉管理员，张三这次借的是哪几个 ISBN。

---

## 5.2 一个 blob 如何获得名字

`manifest.NewLayer` 是入口之一。它读入一段字节，计算摘要，并在需要时把内容写进 blob store。下面这段来自创建模型时的本地 blob 写入路径：

```go
layer, err := manifest.NewLayer(reader, "")
if err != nil {
    return "", err
}
if layer.Digest != digest {
    return "", fmt.Errorf("%s changed during create: expected digest %s, got %s", path, digest, layer.Digest)
}
```

见 `cmd/cmd.go:356（待核）`。这里有两个关键点：

1. `NewLayer` 返回的 `Layer` 至少带着 `Digest` 和 `MediaType`；
2. 调用方可以拿“预期摘要”和“实际摘要”对比。如果文件在读取过程中被改过，摘要就对不上，创建失败。

拿到摘要之后，真正的磁盘路径由 `manifest.BlobsPath` 决定。下载逻辑里先检查本地是否已有这个 blob：

```go
fp, err := manifest.BlobsPath(opts.digest)
if err != nil {
    return false, err
}
fi, err := os.Stat(fp)
```

见 `server/download.go:342（待核）`。`BlobsPath` 不只是拼字符串，它还会校验摘要格式。格式不对，直接返回错误，而不是生成一个奇怪路径去读写磁盘。

所以 blob 的“名字”不是模型名，而是：

```
sha256:<64 位十六进制>
```

落到磁盘上通常变成类似 `sha256-<hex>` 的文件。这个文件一旦写入就不再修改；要换内容，就产生一个新摘要、新文件。

这种设计带来三个直接好处：

- **去重**：相同层只存一份；
- **校验**：读完可以重新哈希，和摘要对比；
- **缓存友好**：CDN、本地缓存、并发下载都可以按摘要判断“我是否已经有了”。

代价是：你不能再靠“移到模型目录”来删除一个模型。删除必须经过 manifest，否则可能删掉别人还在用的 blob。

---

## 5.3 装箱单里到底写了什么

manifest 本身是一小段 JSON。概念上长这样：

```json
{
  "config": { "digest": "sha256:...", "mediaType": "..." },
  "layers": [
    { "digest": "sha256:...", "mediaType": "application/vnd.ollama.image.model" }
  ]
}
```

不要把它当成“模型文件列表”那么简单。它至少表达了三层关系：

1. **config 层**：模型的配置 blob，里面有模型格式、家族、参数量、上下文长度、能力等；
2. **layers 层**：权重、projector、template、params、license、draft 等实际内容层；
3. **mediaType**：告诉读取方“这个 blob 应该按什么语义解释”。

`server/model.go` 的 `parseFromModel` 就是按这个顺序工作的。它先拿到 manifest：

```go
m, err := manifest.ParseNamedManifest(name)
if err != nil { ... }
if m.Config.Digest == "" {
    return nil, config, fmt.Errorf("model %s is missing its config", name.DisplayShortest())
}
configFile, err := m.Config.Open()
```

见 `server/model.go:29（待核）`。注意 `m.Config.Open()`：config 不是直接塞在 manifest JSON 里的一个大对象，而是一个可以被打开的 blob。manifest 只保存它的摘要。

接着遍历 `m.Layers`。对权重、projector、adapter、draft 这类层，代码会通过 `manifest.BlobsPath` 找到 blob 路径，再交给 `gguf.ReadFileMetadata` 读取元数据：

```go
blobpath, err := manifest.BlobsPath(layer.Digest)
if err != nil { ... }
metadata, err := gguf.ReadFileMetadata(blobpath, 1)
```

见 `server/model.go:48（待核）`。这一步只读 GGUF 的目录和索引，不读 40 GB 权重；具体怎么读，已经在 [gguf.Model](04_gguf_model.md) 里讲过。

还有一个容易忽略的细节：`manifest.NewLayerFromLayer` 可以基于已有摘要新建一个 layer 引用，而不复制 blob。创建模型时如果 `FROM` 一个已有模型，很多层只是“换一张装箱单继续引用”，不是把箱子搬一遍。这就是共享层能省磁盘的原因。

---

## 5.4 从模型名到 blob：一次解析的完整路径

假设客户端发来一个请求，模型名是 `llama3`。服务器需要回答：

- 这个名字对应哪个 manifest？
- manifest 里的 config 是哪个 blob？
- 权重层有哪些？
- 如果这是一个 manifest list，应该选哪个 runner 变体？

大致顺序如下：

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    participant M as Manifest
    participant B as BlobStore
    participant G as GGUF

    C->>S: Request model by name
    S->>M: Parse name and load manifest
    M-->>S: Return config digest and layer digests
    S->>B: Check config blob exists
    B-->>S: Return config blob path
    S->>B: Open model weight blob
    B-->>S: Return file handle
    S->>G: Read metadata from weight blob
    G-->>S: Return architecture and context length
    S-->>C: Start generation with resolved model
```

这张图里有五个角色，但真正关键的是 `Manifest` 和 `BlobStore` 的分工：**manifest 负责“有哪些”，blob store 负责“在哪里、内容对不对”。**

模型名本身也需要解析。`model.ParseName` 会把 `registry/namespace/model:tag` 这样的引用拆开；`manifest.ParseNamedManifest` 再根据名字找到对应 manifest 文件。如果本地没有，`parseFromModel` 会触发一次拉取：

```go
case errors.Is(err, os.ErrNotExist):
    if err := PullModel(ctx, name.String(), "", &registryOptions{}, fn); err != nil {
        return nil, config, err
    }
    m, err = manifest.ParseNamedManifest(name)
```

见 `server/model.go:35（待核）`。所以“模型不存在”不是简单报错，而是可能先下载、再重新解析。

如果这个名字指向的是一个 **manifest list**，事情会多一层。manifest list 不直接放权重，而是列出多个子 manifest，比如不同 runner 或不同平台的变体。请求里的 `Runner` 字段就是用来选变体的；相关请求结构在 [ChatRequest](03_chatrequest.md) 里已经出现过。调度器里还会用 `manifest.IsTopRunnerPreference` 判断当前选择是不是默认偏好，见 `server/sched.go` 的 `loadedModelsForName` 一带（行号待核）。

---

## 5.5 创建、删除与垃圾回收

创建模型时，客户端先把文件变成 blob，再让服务器写 manifest。`server/create.go` 的 `CreateHandler` 在开始时会先记下旧 manifest 引用到的 blob 摘要：

```go
oldManifestDigests, _ := manifest.ReferencedBlobDigestsForName(name)
```

见 `server/create.go:94（待核）`。创建成功后，如果环境变量没有禁用 prune，就调用 `manifest.RemoveUnreferencedBlobs` 清理旧摘要中不再被任何 manifest 引用的 blob。

这就是典型的 **mark-and-sweep**：

1. 收集当前所有 manifest 引用到的摘要；
2. 和候选旧摘要比较；
3. 只删除既不在新引用里、也不被其他 manifest 引用的 blob。

为什么不直接删除旧模型目录？因为 blob 是共享的。A 模型和 B 模型可能引用同一个 template blob；删除 A 的时候如果直接删目录，B 就坏了。

删除还有一个边界：**刚写入但 manifest 还没写完的 blob**。如果 prune 太激进，可能把另一个进程正在创建的 blob 删掉。`server/images.go` 里有一个 `layerPruneGracePeriod = time.Hour`，见 `server/images.go:29（待核）`：太新的 blob 先不参与普通清理，等它有机会被 manifest 引用。这个宽限期不是完美方案，但它承认了“manifest 写入和 blob 写入不是同一个原子事务”。

另外，`OLLAMA_NOPRUNE` 可以关闭启动时的 prune，这个开关在 [envconfig](01_envconfig.md) 里定义。它适合调试和离线环境，但代价是孤儿 blob 会越积越多。

---

## 设计取舍

**为什么用内容寻址，而不是按模型名存文件？**

按模型名存文件实现简单，删除也直观，但无法自然去重，也无法仅凭文件名验证完整性。内容寻址把“身份”绑定到内容：摘要就是校验和，也是缓存键，也是共享单位。代价是每次读取都要先经过 manifest 这层间接寻址，删除也要做引用计数或 mark-and-sweep，不能简单 `rm -rf`。

**为什么 manifest 不把 config 直接内联？**

内联 config 会让 manifest 变大，也会让 config 无法作为独立 blob 被共享和缓存。把 config 也当成一个 layer，可以复用同一套摘要、下载、校验逻辑。代价是读取模型时要多打开一个 blob，多一次 JSON 解码。

**为什么需要 grace period？**

因为 blob 写入和 manifest 写入不是同一个事务。创建过程中可能先写 blob，再写 manifest；如果 prune 恰好在这中间运行，就可能误删。grace period 用时间换安全，代价是孤儿 blob 会多活一段时间。高并发创建时，这个窗口尤其重要；如果磁盘很紧张，管理员可能更愿意承担风险，用 `OLLAMA_NOPRUNE` 或更激进的清理策略。

**manifest list 带来的额外成本是什么？**

manifest list 让一个模型名可以指向多个 runner 变体，解析时多一层间接寻址，调度器也要判断当前 runner 选择是否匹配。好处是同一个名字可以适配不同平台或运行后端；代价是“模型是否存在”不再是一个布尔问题，而是“这个名字下有没有一个可用的子 manifest”。

---

## 面试视角

**Q1：为什么 blob 按摘要命名，而不是按模型名命名？**

回答骨架：摘要由内容计算而来，所以内容相同只存一份，天然去重；摘要还能当校验和，下载后可以重新哈希验证；并发下载也可以按摘要合并。按模型名命名则无法表达共享，也无法防止“同名不同内容”的覆盖。边界是删除和垃圾回收更复杂，必须通过 manifest 判断引用关系。常见错误是说“摘要命名只是为了好看”或“删除模型就是删目录”。

**Q2：manifest、config、layer 三者的关系是什么？**

回答骨架：manifest 是装箱单，记录 config 摘要和一组 layer 摘要；config 本身也是一个 blob，里面放模型配置；layer 是权重、template、params 等内容层。读取时先解析 manifest，再打开 config blob，最后按 layer 摘要找 blob 路径。边界是 manifest 不直接存权重，也不解析 GGUF 元数据；那是 [gguf.Model](04_gguf_model.md) 的工作。常见错误是把 config 说成 manifest 的一个字段而不是独立 blob。

**Q3：删除一个模型时，为什么不能直接删除它引用的所有 blob？**

回答骨架：blob 可能被多个模型共享，比如相同 template 或相同基座层；直接删会破坏其他模型。正确做法是收集旧 manifest 的引用摘要，写入新 manifest 后再做 mark-and-sweep，只删除不再被任何 manifest 引用的 blob。还要考虑刚写入但 manifest 未完成的 blob，所以需要 grace period 或类似保护。常见错误是忽略共享层，或者认为引用计数只能靠数据库。

**Q4：模型引用解析的完整流程是什么？**

回答骨架：先解析模型名，得到 registry、namespace、model、tag；再用 `ParseNamedManifest` 找 manifest 文件。找不到就触发拉取，拉取完成后再解析。拿到 manifest 后读取 config blob 和 layer 摘要，按 `BlobsPath` 找 blob，需要时读取 GGUF 元数据。如果是 manifest list，还要根据 `Runner` 选择子 manifest。常见错误是跳过 manifest 直接拼 blob 路径，或者把 manifest list 当成普通 manifest。

**Q5：并发拉取同一个模型时，manifest 层如何避免重复下载和误删？**

回答骨架：下载层通常按摘要合并，同一个 digest 只启动一个下载任务，其他等待者共享进度；写入时先写临时文件，完成后再重命名，避免半成品被当成完整 blob。manifest 写入完成前，prune 不能随意删除新 blob，所以需要 grace period 或引用保护。边界是跨进程、跨机器的并发仍然要靠摘要和原子重命名保证一致性。常见错误是认为“加一把全局锁”就能解决所有并发问题。

---

manifest 到这里只完成了“找到箱子、打开箱子”的部分。它告诉你 config blob 在哪里、权重层有哪些，但 config 里的 `model_family`、`context_length`、能力列表如何变成运行时真正使用的模型对象？那是下一章 [Model](06_model.md) 要拆开的东西。