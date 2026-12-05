# Chapter 2: ModelRegistry

## 一个开端问题

假设你从 Hugging Face 下载了一个新模型。打开它的 `config.json`，会看到一行：

```json
"architectures": ["Qwen2ForCausalLM"]
```

这就是模型的**型号**。可 SGLang 的仓库里有几百个模型文件：`llama.py`、`qwen2.py`、`deepseek_v2.py`、`gemma.py`……启动服务器时，程序怎么知道该 `import` 哪一个文件、该 `new` 哪一个类？

它不能靠猜，也不能靠 `if model_name == "qwen"` 这种字符串拼接——那样每加一个模型就要改一次启动代码，早晚出事。

于是 SGLang 维护了一本**零件目录**。你说"我要 `Qwen2ForCausalLM`"，目录翻一页，回你："喏，装配图纸在 `sglang/srt/models/qwen2.py`，零件类是 `Qwen2ForCausalLM`。" 这本目录就是 `ModelRegistry`。

读完本章，你会明白三件事：

1. 一本"目录"到底存的是什么（答案是：一个 `dict`，键是架构名）；
2. 模型文件是怎么"自己报名"进目录的（`EntryClass` 这个约定）；
3. 为什么查表要先查缓存、再扫全包，以及为什么最后一定有一个 `TransformersForCausalLM` 兜底。

## 目录里到底存了什么

`ModelRegistry` 本质上是一个带方法的字典。看它的定义：

```python
# python/sglang/srt/models/registry.py:19
@dataclass
class _ModelRegistry:
    # Keyed by model_arch
    models: Dict[str, Union[Type[nn.Module], str]] = field(default_factory=dict)
    _default_models_loaded: bool = True
```

一句话：`models["Qwen2ForCausalLM"] = Qwen2ForCausalLM`。键是 `config.json` 里那个字符串，值是 Python 类对象。

那 `Union[..., str]` 里的 `str` 是干什么的？在它抄过来的上游 vLLM 实现里，`str` 表示"模块路径字符串"，用于延迟 import。但在 SGLang 这份代码里，`register` 和 `import_model_classes` 只写入类对象，`_try_load_model_cls` 也只是原样返回（`python/sglang/srt/models/registry.py:68`）。所以这个 `str` 分支目前更像保留的接口余量。「待核」：是否有外部插件走 `str` 路径。

类上还挂着一个 `_default_models_loaded`，初值是 `True`。这看起来反直觉——刚创建时难道"已经加载完了"？往下看你会明白这是为了**把默认扫描推迟到第一次真正需要的时候**。

## 模型文件如何"报名"

目录不会自己去读每个 `.py` 文件的源码来猜类名。它用的是约定：**每个模型文件在末尾写一行 `EntryClass`**。

想象一个展会。主办方不用一个个询问"你是做什么的"，而是要求每个展商在门口挂一块牌子。主办方只要挨个走一圈，把牌子抄进名录就行。

`EntryClass` 就是那块牌子。登记逻辑在这里：

```python
# python/sglang/srt/models/registry.py:134
if hasattr(module, "EntryClass"):
    entry = module.EntryClass
    if isinstance(entry, list):  # To support multiple model classes in one module
        for tmp in entry:
            ...
            model_arch_name_to_cls[tmp.__name__] = tmp
```

注意两个细节：

- **值是类的 `__name__`**，不是文件名。`qwen2.py` 里写的 `EntryClass = Qwen2ForCausalLM`，登记进去的键就是 `"Qwen2ForCausalLM"`——正好对上 `config.json` 的 `architectures` 字段。这就是两边能对上的全部秘密。
- **允许 `list`**。有些文件一个文件装好几个架构（比如 base + instruct 变体，或者多模态的各个子模型），就用列表一次挂多块牌子。

`python/sglang/srt/models/llama.py` 就是这个约定的典型：文件里定义了 `LlamaMLP`、`LlamaAttention`、`LlamaDecoderLayer` 等等，但只有最外层那个 `LlamaForCausalLM` 被挂上 `EntryClass`。「待核」具体行号在文件末尾。

## 扫描：把整个包走一遍

现在看扫描函数。它做的事就是"挨个展位抄牌子"：

```python
# python/sglang/srt/models/registry.py:121
for _, name, ispkg in pkgutil.iter_modules(package.__path__, package_name + "."):
    if not ispkg:
        if name.split(".")[-1] in envs.SGLANG_DISABLED_MODEL_ARCHS.get():
            logger.debug(f"Skip loading {name} due to SGLANG_DISABLED_MODEL_ARCHS")
            continue
```

`pkgutil.iter_modules` 把 `sglang.srt.models` 目录下的每个子模块列出来。三条分支值得记住：

1. **跳过子包**（`if not ispkg`）。子目录不扫，只扫平铺的 `.py` 文件。
2. **尊重禁用名单**。`SGLANG_DISABLED_MODEL_ARCHS` 环境变量里的模块名直接跳过。这在被某个模型的 import 副作用坑过（比如某个依赖在你机器上装不上）时非常有用——你可以只关掉它，而不必删代码。
3. **import 失败不致命**：

```python
# python/sglang/srt/models/registry.py:127
try:
    module = importlib.import_module(name)
except Exception as e:
    if strict:
        raise
    logger.warning(f"Ignore import error when loading {name}: {e}")
    continue
```

默认 `strict=False`：某个模型文件 import 报错（缺个可选依赖、某个算子不支持你的 GPU），只打一条 warning 然后跳过。代价是你看不到那个模型，收益是**你不会因为一个用不上的模型而整个服务器起不来**。插件注册时传 `strict=True` 就会让错误直接抛出。

最后一行是**重名断言**（`registry.py:140` 和 `:145`）：两个模块登记同一个架构名，直接 `assert` 失败。宁可在启动时炸，也不能让目录里悄悄存两份不同的图纸。

整个函数加了 `@lru_cache()`（`registry.py:117`）。因为扫描一次要 import 几百个模块，几秒钟起步；同一个进程里第二次问就直接返回内存里的字典。

## 查表：先走捷径，再兜底

真正被调用的是 `resolve_model_cls`。它返回 **`(类, 匹配到的架构名)`** 二元组——注意第二个返回值，它告诉调用方"我最后用的是哪个架构"，因为输入可能是一个架构列表。

第一段是**快速路径**：

```python
# python/sglang/srt/models/registry.py:97
if architectures:
    first_arch = (
        architectures if isinstance(architectures, str) else architectures[0]
    )
    model_cls = self.models.get(first_arch)
    if model_cls is not None:
        return model_cls, first_arch
```

先看字典里有没有。如果有，直接返回，**完全不触发全包扫描**。这正是 `SGLANG_EXTERNAL_MODEL_PACKAGE` 能加速启动的原因——见最后一节。

如果没命中，才走完整流程（`registry.py:106`）：加载默认模型 → 规范化架构列表 → 逐个尝试 → 都不行就报错。

"规范化"这一步最值得看：

```python
# python/sglang/srt/models/registry.py:84
normalized_arch = list(
    filter(lambda model: model in self.models, architectures)
)
if len(normalized_arch) != len(architectures):
    normalized_arch.append("TransformersForCausalLM")
```

翻译：把输入列表里"目录认识的"挑出来；**只要有一个不认识，就在末尾补一个 `TransformersForCausalLM`**。

为什么？因为 `config.json` 的 `architectures` 经常写着 SGLang 还没原生实现的类名（新发布的模型尤其如此）。这时候不该直接拒服务，而应该退到通用实现——用 HuggingFace Transformers 的模型跑起来，慢一点，但能跑。这是"最坏情况仍然可用"的兜底，而不是"最坏情况直接报错"。

都试完了还是失败，`_raise_for_unsupported` 会区分两种错（`registry.py:57`）：

- 输入里**有**支持的架构，但解析失败 → "failed to be inspected"，意思是代码在，但扫描时 import 出错了，让你去看日志；
- 输入里**一个都没有** → "not supported for now"，并把全部支持的架构名单打出来。

两种错误对应两种完全不同的排查方向：前者查依赖和环境，后者查你写错了没有。这个区分很贴心。

## 一次完整的解析流程

```mermaid
sequenceDiagram
    participant C as ModelConfig
    participant R as ModelRegistry
    participant S as PackageScanner
    participant M as ModelModule

    C->>R: Resolve class for architecture name
    R->>R: Look up in cached dictionary
    alt Architecture already registered
        R-->>C: Return class and matched name
    else Not in cache
        R->>S: Scan default model package
        S->>M: Import each model file
        M-->>S: Expose entry class name
        S-->>R: Return name to class map
        R->>R: Filter list and append fallback
        R-->>C: Return class and matched name
    end
```

图里那个 `alt` 分支就是本章的核心：**热路径只查字典，冷路径才扫包**。

## 冷启动的账：延迟加载与外部包

文件最后三行是整个模块的装配代码：

```python
# python/sglang/srt/models/registry.py:153
ModelRegistry = _ModelRegistry()
if external_pkg := envs.SGLANG_EXTERNAL_MODEL_PACKAGE.get():
    # Defer default model imports to speed up startup when using external models.
    ModelRegistry._default_models_loaded = False
    ModelRegistry.models.update(import_model_classes(external_pkg))
else:
    ModelRegistry.register("sglang.srt.models")
```

分两种情况：

**没有外部包**：直接 `register("sglang.srt.models")`——把内置模型全扫一遍，启动时一次性付清账。

**设了 `SGLANG_EXTERNAL_MODEL_PACKAGE`**：只扫你指定的那个包，并且把 `_default_models_loaded` 手动设成 `False`。这是个很微妙的手法——**故意把状态改成"未加载"**，这样将来如果外部包里查不到，`_load_default_models()`（`registry.py:25`）才会去扫内置模型。

```python
# python/sglang/srt/models/registry.py:29
self.models = import_model_classes("sglang.srt.models") | self.models
```

注意合并顺序：内置模型在**前**，外部包在**后**。`dict | dict` 右边覆盖左边，所以**外部包同名时赢**。这符合直觉：你显式指定了外部实现，就应该用你的。

这个设计让"只用一个外部模型做私有部署"的场景启动时间从"import 几百个模块"降到"import 一个包"。代价是第一次遇到一个内置架构时会突然卡一下——这就是懒加载的经典账本。

## 设计取舍

**为什么用 Python 类名做键，而不是维护一张手写映射表？**

手写表最直观，但每加一个模型就要改一次中心文件，几万个模型时它会变成 merge conflict 的热点。用 `EntryClass` 约定 + 目录扫描，是把"注册"这件事**下放到每个模型文件自己身上**——加模型 = 加文件，不动中心代码。代价是：扫描必须 import 所有模块（启动开销），且"某个模型的实现类叫什么"这件事只能靠约定而不是编译器保证——写错 `EntryClass` 名字不会报错，只会在运行时静默匹配不上。

**为什么吞掉 import 异常？**

因为这是一个"广度优先"的注册表：它要支持所有模型，而每个模型的依赖面不同（有的要 flashinfer，有的要特定 CUDA 版本，有的要 trust_remote_code）。任何单点失败都不该让整个服务起不来。代价是**错误被推迟**：你只有在真正请求那个模型时才会发现它不可用，而那时的报错信息（"not supported for now"）不会告诉你"其实是 import 失败了"。`_raise_for_unsupported` 里那个 "failed to be inspected" 分支就是为缓解这个问题加的。

**`lru_cache` 意味着什么？**

`import_model_classes` 用 `lru_cache` 缓存，键是包名。这意味着**同一个 Python 进程里，模型目录是不可变的**。想热加载一个新模型文件？不行，得重启进程。这对推理服务器通常是合理的（模型集合在启动时就定了），但如果你的场景是"动态加载用户上传的模型"，就要绕开这个缓存——这也正是外部包机制存在的意义：提前指定，而不是运行时发现。

**负载下的边界**：`resolve_model_cls` 只在启动时（构建 `ModelConfig` 时）被调用，不在请求路径上。所以字典查询的性能无关紧要，真正的成本全在冷启动的那次全包扫描上。这也是为什么快速路径（`registry.py:97`）要写在那——它省的不是查询时间，而是**整个包扫描的时间**。

## 面试视角

**Q1：一个推理引擎怎么从 `config.json` 找到对应的模型实现？**

骨架：读 `architectures` 字段拿到架构名列表 → 在注册表里按类名查 → 命中就返回类对象 → 未命中则扫描模型包（遍历模块、import、读 `EntryClass` 约定）→ 仍失败则退到通用 Transformers 实现 → 全失败才报错。数字上要说清楚：热路径是一次字典查询，冷路径是 O(模块数) 次 import。边界：模型目录在同一进程内不可变（`lru_cache`），热加载需要重启或走外部包机制。

常见错答："遍历所有模型文件，用 `if 架构名 in 文件名` 匹配。" —— 架构名和文件名根本不对应（`qwen2.py` 里可能同时有 base 和 MoE 两个架构），而且这样做必须 import 所有模块才能知道类在哪，反而更慢。

**Q2：为什么允许 import 失败而只打 warning？**

骨架：注册表是广度优先的，要覆盖所有模型；每个模型的依赖面不同（可选 kernel 库、特定硬件、第三方代码）；单点失败不该击穿整个服务启动。所以默认 `strict=False` 吞异常，插件注册时可传 `strict=True` 强制抛出。代价是错误延迟暴露，需要用"failed to be inspected"和"not supported"两种错误信息来区分排查方向。边界：如果被跳过的恰好是你唯一要用的模型，你会得到一条看起来毫不相关的"不支持"错误。

常见错答："因为 import 慢，所以跳过。" —— 完全无关。吞的是**异常**，不是耗时；慢的模块照样会被导入。

**Q3：`TransformersForCausalLM` 兜底是好事还是坏事？**

骨架：它是可用性兜底——新模型发布时 SGLang 还没写原生实现，用 HF 实现至少能跑。但它是**性能悬崖**：没有 CUDA graph、没有 radix cache 优化、没有分页 KV，吞吐可能差一个数量级。所以它必须放在列表**最后**（`registry.py:90`），只有前面的原生实现全都没命中时才启用。边界：如果用户的 `architectures` 写了个拼写错误，也会静默落到这个兜底上，然后抱怨"为什么这么慢"——所以日志里要能看出最终匹配的是哪个架构（这就是 `resolve_model_cls` 返回二元组的原因）。

常见错答："兜底就是万能的，有它就不用写原生实现了。" —— 混淆了"能跑"和"能服务"。

**Q4：外部包（`SGLANG_EXTERNAL_MODEL_PACKAGE`）那个 `_default_models_loaded = False` 是在干什么？**

骨架：正常路径下 `register()` 会先 `_load_default_models()` 再合并外部包；但外部包模式下希望**根本不要 import 内置的几百个模块**，所以构造完注册表后把标志位**手动改回 False**，伪装成"还没加载"。这样如果外部包里查不到某个架构，`_load_default_models()` 才懒洋洋地去扫内置包。合并时用 `|`，外部包在右侧所以同名时覆盖内置实现。边界：第一次落到内置架构时会有一次明显的延迟尖峰。

常见错答："这是为了让外部包优先。" —— 优先级是靠 `dict | dict` 的覆盖顺序实现的，跟这个标志位无关。标志位只管**要不要现在扫内置包**。

**Q5：如果两个模型文件登记了同一个架构名会怎样？**

骨架：`import_model_classes` 里有 `assert`（`registry.py:140`、`:145`），会立刻失败。`register(overwrite=False)` 遇到已存在的架构也抛 `ValueError`（`registry.py:41`），只有显式 `overwrite=True` 才允许覆盖。这是刻意的 fail-fast：宁可启动失败，也不能让目录里同时存在两份图纸——否则你永远不知道线上跑的是哪一份。边界：不同进程可能加载不同版本的包，这个断言只在单进程内有效，跨进程一致性得靠部署层保证。

常见错答："后注册的会覆盖先注册的。" —— 只有在 `overwrite=True` 时才是；默认是报错。

---

现在你知道了：`ServerArgs` 里有 `model_path`（见 [ServerArgs](01_serverargs.md)），`ModelConfig` 读出了 `architectures`，`ModelRegistry` 把它翻译成一个具体的 `nn.Module` 子类。图纸拿到了，零件类也拿到了——但谁来把这个类实例化、加载权重、接上 HTTP 接口？

目录只负责"告诉你用哪个类"，不负责"把它装起来"。下一章 [EngineBase](03_enginebase.md) 会展示这层统一接口：生成、权重更新、显存释放，都从同一个抽象门口进出。