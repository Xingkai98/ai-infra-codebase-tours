# Chapter 1: ServerArgs

## 一个开端问题

想象你要在一家餐厅开张前把所有的事都定下来：今天炒什么菜？几个厨师？用哪几个灶台？每桌多少位子？开在哪个门牌号？洗手间怎么走？——这些事如果在开工后再改，轻则手忙脚乱，重则直接起火。所以餐厅会有一份**总配置单**：所有决定在开业前一次性拍板、逐项校验、盖章生效，之后不再改动。

`ServerArgs` 就是 SGLang 推理服务器的这张总配置单。它汇总“模型路径、并行度、端口、显存策略、采样后端、语法后端、LoRA 配置”等几十个维度的字段，在启动前**一次性解析并校验**。解析完就“封盘”，进程里所有下游组件（模型加载器、TP worker、attention backend、KV cache 分配器）都从这里取数，而不是自己去读环境变量或者互相传参。

读完本章，你会明白三件事：

1. `ServerArgs` 为什么不是“构造完就完事”的简单 dataclass；
2. `resolve_once` 的一次性语义解决的是什么并发/多进程问题；
3. 为什么服务器要保留“废弃 flag 报错”和“密钥脱敏”这两种反常规机制。

## 它到底装了什么

看文件头一行就能看出它的野心：

```python
# python/sglang/srt/server_args.py:14
"""Server argument construction, resolution, CLI registration, and network ports."""
```

翻译过来是“服务器参数的构建、解析、CLI 注册和网络端口”，一句话把职责全包了。但字段本身并不都塞在这一个类里 —— SGLang 把它们分门别类放进了 `arg_groups/fields/` 下的命名空间：`Model`、`Parallel`、`Memory`、`Mm`、`Lora`、`Spec`、`Schedule`、`Serving`、`Observability`、`Disagg`、`Exec*` 等。`ServerArgs` 只是把这些命名空间的字段**汇总**到一起，形成唯一的入口。

这样分的好处是：

- 加新 flag 时，按主题放进对应文件，不修改 `server_args.py` 主类；
- CLI 注册、序列化、废弃检测都通过反射（`record_fields`）自动完成，不用手写几十个 `parser.add_argument`。

`add_cli_args` 是唯一需要手工注册的地方，但它的主体只有一行：

```python
# python/sglang/srt/server_args.py:377
add_cli_args_from_dataclass(parser, ServerArgs)
```

之后才补上动态 choice、废弃 flag 别名等零散项。这条“反射注册 + 少量手写”的设计，把 SGLang 从 vLLM 那种手工维护 `argparse` 的老路里解放了出来。

## 构造 ≠ 解析：两个阶段的分离

初学者最容易踩的坑是：`ServerArgs(**kwargs)` 之后，字段好像已经“齐了”，为什么还要调用 `resolve_once()`？

因为字段里有很多**互相依赖**的项：

- 你只给了 `--tp-size 4`，但 `attn_tp_size`、`num_dp_ranks` 需要推出来；
- 你给了 `--enable-dp-attention`（旧 flag），需要换成 `--attn-dp-size`；
- 你给了 `--quantization fp8` 但模型不支持，需要在加载权重前就报错，而不是跑到一半炸。

`__post_init__` 明确地告诉我们“构造阶段什么都不做”：

```python
# python/sglang/srt/server_args.py:263
def __post_init__(self):
    """Leave construction unresolved; launchers and publishers call ``resolve_once``."""
```

真正的解析发生在 launcher 层。以 `Runtime` 为例，它先在 `__init__` 里构造 `ServerArgs`，随后立刻调用 `resolve_once()`：

```python
# python/sglang/lang/backend/runtime_endpoint.py:405
self.server_args.resolve_once()
```

原章节提到的 `HttpServerEngineAdapter` 与 `http_server_engine.py` 的细节不在本次片段中，相关说法「待核」；本次片段能核实的是 `Runtime` 这条路径。它把解析放在父进程、把服务器交给独立进程启动：

```python
# python/sglang/lang/backend/runtime_endpoint.py:413
ctx = multiprocessing.get_context("spawn")
```

注意这里是 `spawn`，不是原章节所说的 `fork`。`spawn` 出来的子进程会拿到一份 `ServerArgs` 的副本，解析结果和 bookkeeping 需要跟着一起过进程边界，所以 `resolve_once` 的“已完成标记”必须在父进程先置位，子进程看到标记后直接跳过。原章节关于“fork 后 CUDA 上下文错乱”的解释在方向上是在讲父进程先探测、子进程少做事，但具体 fork 表述应以片段中的 `spawn` 路径为准。这个设计的关键不是某个进程 API 的名字，而是：**探测类、校验类、派生类工作先做一次，再把结果交给下游。**

派生逻辑本身可以看 `runtime_context` 里的一个小函数，它把 TP、attention-DP、attention-CP 三者的宽度关系固定下来：

```python
# python/sglang/srt/runtime_context.py:73
def derive_attn_tp_size(*, tp_size: int, attn_cp_size: int, attn_dp_size: int) -> int:
    """Return the attention-TP width: what is left of the TP group after the
    attention-DP and attention-CP dimensions."""
    return tp_size // attn_dp_size // attn_cp_size
```

这也是为什么不能把“解析”塞进构造：构造阶段只负责记录用户输入，解析阶段才把输入变成可执行配置。

## 一次性语义：`resolve_once` 为什么叫 once

看 `resolve_once` 的开头几行就明白了：

```python
# python/sglang/srt/server_args.py:272
if getattr(self, "_resolution_finished", False):
    return
if getattr(self, "_resolution_failed", False):
    raise RuntimeError(
        "resolution already failed on this ServerArgs; ..."
    )
```

- `_resolution_finished` 为真时直接返回，这是为了 pickling 到子进程后不重复跑。
- `_resolution_failed` 为真时**直接抛错**，拒绝重试。

第二点非常反直觉：一般我们会想“失败了就修一修再来一次”。但代码注释里说得很清楚 —— resolution handlers **对它们自己写下的结果不幂等**。也就是说，如果第一阶段写了一半就失败，字段里已经混进了“半成品结果”；第二次跑时，这些半成品会被当成“用户输入”重新处理，产生更诡异的结果。与其这样 corrupt 状态，不如要求用户重建一个全新的 `ServerArgs`。

这就是一种“花小钱避免大坑”的设计：用一次 `RuntimeError` 换掉一整类难调试的状态污染。解析成功的标志在 `resolve_once` 末尾被无条件置位：

```python
# python/sglang/srt/server_args.py:325
self._resolution_finished = True
```

注意它放在 `finally` 之后，独立于异常路径 —— 只有真正走完整个流程才能标 finished。

## 解析之后：`resolved_dict` 与 `launch_command`

解析完的字段并不是“字段名 → 值”那么简单，嵌套的 Struct/dataclass 需要压平，`enable_dp_attention` 这种已经从字段里移除、但外部客户端还在读的兼容字段需要补上：

```python
# python/sglang/srt/server_args.py:354
resolved["enable_dp_attention"] = resolving_view(self).attn_dp_size > 1
```

这一行值得多看一眼：`enable_dp_attention` 已经不是一个真正的字段了，但为了让老的 `/server_info` 客户端还能读到它，这里**人工合成**一个值。判断条件是 `attn_dp_size > 1`，而不是 `attn_dp_enabled` —— 原因写在 `resolved_dict` 的 docstring 里，elastic scale-joiner 路径下，宽度为 1 时 `attn_dp_enabled` 是 true，会误导客户端。

另一个常被忽视的属性是 `launch_command`：

```python
# python/sglang/srt/server_args.py:327
@property
def launch_command(self) -> str | None:
    """Original CLI arguments or Engine call, with secrets redacted."""
    return getattr(self, "_launch_command", None)
```

这是给运维看的：出问题时贴出启动命令比贴出整个 `ServerArgs` 更直观。但它**必须脱敏** —— `WATERMARK_SECRET_FIELD_NAMES` 和 `SERVER_ARGS_SECRET_FIELD_NAMES` 里的字段（比如 watermark 密钥、API key）在 `__repr__` 里一律被过滤掉。这一点在 `debug_print`、日志、`/server_info` 端点都需要保持一致，否则一个不小心就会把密钥打到日志里。`python/sglang/srt/server_args.py:332` 处的 `__repr__` 正是这个约定的落点。

## 废弃 flag 的“温柔一刀”

任何一个长期维护的项目都会遇到“某个 flag 应该退休了”的场景。SGLang 的处理方式很有特色：不直接删掉，而是**保留注册，但一旦被使用就报错并提示替代品**：

```python
# python/sglang/srt/server_args.py:227
REMOVED_FLAGS = {
    "--disable-cuda-graph": "use --disable-decode-cuda-graph "
    "--disable-prefill-cuda-graph",
    "--enable-dp-attention": "use --attn-dp-size <N> instead of "
    "--dp-size <N> --enable-dp-attention",
    ...
}
```

配套的 `reject_removed_kwargs` 会在构造阶段拦截，报错信息里直接给出替代方案：

```python
# python/sglang/srt/server_args.py:244
def reject_removed_kwargs(server_args_class: type, kwargs: dict) -> None:
    for key in kwargs:
        flag = "--" + key.replace("_", "-")
        if flag in REMOVED_FLAGS and key not in server_args_class.__struct_fields__:
            raise TypeError(f"{key} was removed in SGLang 1.0; {REMOVED_FLAGS[flag]}.")
```

这样做的好处是：从 SGLang 0.x 升级到 1.0 时，所有过时脚本都会**立刻停下**，而不是静默忽略 flag、跑到一半才炸。初学者可能觉得“你就兼容一下不行吗”，但一个跑了一半才发现“我传的 flag 完全没生效”的 bug，比启动时报错痛苦十倍。

## 一次启动里的调用链

把上面这些串起来，一次典型的 `Runtime` 启动大致是这样：

```mermaid
sequenceDiagram
    participant U as User
    participant R as Runtime
    participant SA as ServerArgs
    participant P as ResolutionPipeline
    participant S as ChildServer

    U->>R: pass args / kwargs
    R->>SA: construct ServerArgs
    R->>SA: resolve_once()
    SA->>P: run_resolution_pipeline
    P-->>SA: derived + validated fields
    SA-->>R: _resolution_finished = True
    R->>S: spawn launch_server(child copy)
    S->>SA: resolve_once sees finished flag
    S-->>S: skip pipeline and start serving
```

顺序的关键是：解析在父进程完成，`spawn` 出子进程后子进程看到 `_resolution_finished` 直接返回。`Runtime` 在启动后还会轮询 `/health_generate`，而 `RuntimeEndpoint` 负责通过 `/get_model_info`、`/server_info`、`/generate` 等 HTTP 接口与服务器交互。这一层不是 `ServerArgs` 本身，但它是验证“配置已封盘、服务器已按配置起来”的外部视角。

## 设计取舍

1. **字段集中 vs 文件分散**。SGLang 选择把字段定义拆到 `arg_groups/fields/` 下十几个文件里，只用反射汇总。代价是“我想知道 `--tp-size` 到底在哪”要跳文件；好处是新增 flag 不会让 `server_args.py` 膨胀到两千行。这和 vLLM 的 `EngineArgs` 走的是相反路线，没有绝对优劣。

2. **`resolve_once` 的“不可重试”**。允许重试会提高容错，但要求所有 handler 都写成“幂等” —— 这本身又是一项巨大的隐性契约。SGLang 选择“要求外部重建”，把契约留给用户，代价是一次失败的解析必须换一个新的 `ServerArgs`。

3. **父进程解析、子进程跳过**。代价是父进程必须承担所有“探测类”工作（GPU 型号、MPS 可用性等），启动时长都压在父进程。收益是子进程拿到的是已解析、已校验的配置，避免多进程路径里重复跑非幂等的解析逻辑。

4. **`REMOVED_FLAGS` 温柔报错**。代价是每次大版本都要维护一张映射表，且老 flag 会留下“幽灵占位”（虽然能报错但不在字段里）。收益是升级路径可发现，运维不会静默踩雷。

5. **密钥脱敏**。`__repr__`、`launch_command`、`/server_info` 都过滤 secret 字段。代价是任何新增“看起来像密钥”的字段都要手动加进 `WATERMARK_SECRET_FIELD_NAMES` 或 `SERVER_ARGS_SECRET_FIELD_NAMES`，漏一个就可能泄密。这是典型的“靠约定不靠编译器”风险点。

## 面试视角

**Q1：为什么 `ServerArgs` 要区分“构造”和“解析”两个阶段？**

答题骨架：构造阶段只做字段赋初值，`__post_init__` 故意空着；解析阶段由 `resolve_once` 驱动，负责推导并行宽度、校验模型与后端组合、处理旧 flag 兼容等。这样用户输入和系统决策分离，下游读到的不是“半成品参数”，而是一份经过校验的配置；同时解析只做一次，避免在多进程或重复启动路径中产生非幂等写入。

**Q2：`resolve_once` 为什么失败后不允许重试？**

答题骨架：解析 handler 并不保证对“自己写过一半的输出”幂等。失败时记录上已经留下了部分派生值，第二次解析会把这些部分派生值误当成用户输入，导致状态污染。与其让错误越滚越大，不如要求调用方用修正后的参数重新构造一个全新的 `ServerArgs`，把“不可重试”变成显式契约。

**Q3：为什么要保留 `REMOVED_FLAGS`，而不是直接删掉旧参数？**

答题骨架：直接删掉会让旧脚本在 argparse 层报一个泛化错误，用户不知道迁到哪里；保留注册并在命中时抛出带替代方案的 `TypeError`，可以把升级路径变成可发现的错误信息。代价是维护映射表，收益是避免“flag 被静默忽略、服务跑到一半才异常”的运维事故。

一句话：`ServerArgs` 把输入、解析、封印和发布拆开，让启动路径的复杂度可控，而不是把所有魔法藏进一个 dataclass 里。