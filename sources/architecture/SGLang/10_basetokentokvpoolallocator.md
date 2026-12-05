# Chapter 10: BaseTokenToKVPoolAllocator

## 一个开端问题：谁记得哪个车位空着

想象一座巨大的地下停车场，有一万个车位。每来一辆车，管理员要给它一个空位；车走了，管理员要把位子收回来；车位快满时，管理员得告诉门口"别再放进来了"，同时通知保洁把长期没人认领的车挪走。

推理服务器里的 KV cache 就是这样一座停车场。模型每读一个 token，就要把它的 K/V 写进显存里的一个**槽位**（slot）。一个 4000 token 的 prompt 要 4000 个槽位；一个正在逐 token 生成的请求，每步再要 1 个。一个 7B 模型在 A100 上，这个停车场也就几十万个车位。

如果没人管，会出三种事故：

1. **两位车停同一个位子**——两个请求拿到同一个 slot，后写的 KV 覆盖先写的，生成结果变成乱码或者别人的内容；
2. **车位泄漏**——请求结束了但槽位没还，跑几个小时后 `available_size` 归零，服务假死；
3. **容量误判**——调度器以为还有空间，放进来一个需要 8000 槽位的请求，`alloc` 返回空，整个 batch 卡住。

`BaseTokenToKVPoolAllocator` 就是这位管理员。它不负责"车位长什么样"（那是 `KVCache` 的事），它只负责三件事：**按需分配、按 id 回收、报告还剩多少**。

读完本章，你会明白三件事：

1. 为什么这个管理员的抽象基类有上千行，却只留了三个抽象方法；
2. `TokenToKVPoolAllocator` 这个"最朴素的实现"为什么用两个数组而不是一个；
3. 调度器到底是怎么"问"它要空间的——以及为什么答案可能是"看起来够但其实不够"。

---

## 一、它到底规定了哪几个动作

先看这个抽象基类的头部。它继承自 `abc.ABC`，位置在 `python/sglang/srt/mem_cache/allocator/base.py:34`：

```python
class BaseTokenToKVPoolAllocator(abc.ABC):
    supports_fused_decode_write = False
    pools_share_memory = False
    hands_out_virtual_ids = False
```

这三行不是普通常量，而是**能力开关**。`hands_out_virtual_ids = False` 的意思是"我发出去的 id 就是显存里的行号"；改成 `True` 的池子（统一池）发出去的是虚拟 id，得再翻译一次才能落到物理行。上层代码不去 `isinstance` 判断"你是哪种池子"，只读这个开关——这跟第 7 章 [AttentionBackend](07_attentionbackend.md) 里"不同电器插同一个国标插座"是同一个思路。

真正的**契约**只有三个抽象方法，在文件末尾附近（`allocator/base.py`，行号待核）：

```python
@abc.abstractmethod
def clear(self): ...
@abc.abstractmethod
def alloc(self, need_size: int): ...
@abc.abstractmethod
def free(self, free_index: torch.Tensor): ...
```

翻译成人话：

- `clear()`：把停车场推倒重建，所有车位重新变空；
- `alloc(need_size)`：给我 `need_size` 个连号或不连号的空位，**没那么多就返回 `None`**；
- `free(free_index)`：这些 id 的车位我不要了。

注意 `alloc` 的失败方式是**返回 `None`，不是抛异常**。这一点后面「设计取舍」会专门讲——它是整个热路径的关键约定。

除了这三个，基类还塞了一大堆有默认实现的方法。它们分两类：

- **内存搬运类**：`get_cpu_copy` / `load_cpu_copy`（把 KV 拷到 CPU 再拷回来）、`translate_kv_indices_for_transfer`（PD 分离时把 id 翻译成传输引擎认识的地址）。基类里这些直接 `raise NotImplementedError()`，因为静态池和统一池的搬运方式完全不同。
- **容量协商类**：`available_size`、`check_decode_capacity`、`evict_to_free_tokens`、`max_new_tokens_for_memory`、`prealloc_fits`……这一大坨是给调度器用的，本章第五节展开。

还有两个方法值得单独说，因为它们是"这个抽象不只是个接口"的证据：

```python
def alloc_extend(self, *args, **kwargs):
    raise NotImplementedError("alloc_extend is only for paged allocator")
```

`alloc_extend` / `alloc_decode` 是**分页分配器**才有的批量分配接口（一次给一整个 prefill batch 分配），基类默认报错。也就是说：这个基类同时托着"一次一个 token 的朴素池"和"一次一整页的分页池"，接口上共存，实现上互不干扰。

---

## 二、TokenToKVPoolAllocator：最朴素的那一版

`TokenToKVPoolAllocator` 在 `python/sglang/srt/mem_cache/allocator/token.py:28`，只有 70 行左右。它是"一个 token 一个车位"的直球实现，没有任何分页、虚拟 id、窗口池的花活。

### 初始化：从 1 开始的一根数组

```python
def __init__(self, size, dtype, device, kvcache, need_sort):
    super().__init__(size, 1, dtype, device, kvcache, need_sort)
    self.clear()
```

注意第三个参数是**字面量 `1`**（`token.py:39`）——这就是 `page_size`。这个类是"页大小恒为 1"的专用实现。第 9 章的 [RadixCache](09_radixcache.md) 会读走这个值当作自己的 `logical_page_size`，所以这里的 `1` 会一路影响到前缀缓存的对齐粒度。

`clear()` 干的事非常朴素（`token.py:42`）：

```python
def clear(self):
    # The padded slot 0 is used for writing dummy outputs from padded tokens.
    self.free_pages = torch.arange(
        1, self.size + 1, dtype=torch.int64, device=self.device
    )
    self.free_group = None
    self.release_pages = torch.empty((0,), dtype=torch.int64, device=self.device)
```

`arange(1, size + 1)` 意味着：**车位号从 1 开始，0 号永远不分配**。注释解释了原因——batch 里被 padding 的假 token 也需要一个"写进去扔掉"的位置，0 号就是那个垃圾桶。如果 0 号也能被正经请求用上，某个 padding token 的输出就会踩掉真实 KV。

这一步把"空闲"表示成一根**升序的 int64 数组**。这一点很重要：后面所有操作都是数组切片和拼接，不是链表、不是位图、不是堆。

### 分配：切片就是分配

```python
def alloc(self, need_size: int):
    if self.need_sort and need_size > len(self.free_pages):
        self.merge_and_sort_free()

    if need_size > len(self.free_pages):
        return None

    select_index = self.free_pages[:need_size]
    self.free_pages = self.free_pages[need_size:]
    return select_index
```

（`token.py:54`）

整个分配逻辑就三句：不够就先整理、还是不够就返回 `None`、够就切前 `need_size` 个走。

这里藏着一个容易看漏的细节：**第一个 `if` 里的判断只检查 `free_pages`，不检查 `release_pages`**。也就是说，`free_pages` 不够但 `release_pages` 里还有货时，会先触发一次 `merge_and_sort_free()` 把两个数组合并排序，再继续判断。这个方法的实现在基类里（`allocator/base.py`，行号待核）：

```python
def merge_and_sort_free(self):
    if len(self.release_pages) > 0:
        self.free_pages = torch.cat((self.free_pages, self.release_pages))
        self.free_pages, _ = torch.sort(self.free_pages)
        self.release_pages = torch.empty(...)
```

排序是 O(n log n)。在一个 decode step 上有几十万个元素时，这可不是免费操作——所以它被设计成"能躲就躲"。

### 释放：为什么有两个数组

现在看 `free`（`token.py:65`）：

```python
def free(self, free_index: torch.Tensor):
    if free_index.numel() == 0:
        return
    if self.free_group is None:
        if self.need_sort:
            self.release_pages = torch.cat((self.release_pages, free_index))
        else:
            self.free_pages = torch.cat((self.free_pages, free_index))
    else:
        self.free_group.append(self._copy_for_free_group(free_index))
```

关键在于中间那个分支：当 `need_sort=True` 时，归还的 id 不直接进 `free_pages`，而是进 `release_pages`。

为什么要拆成两个？因为 `free_pages` 必须是**升序的**，才能用 `[:need_size]` 这种零成本的切片来分配。而刚归还的 id 是乱序的，直接 `cat` 上去会破坏有序性。于是设计上分两步走：

- **快路径**：新还的先进 `release_pages`（一个乱序的、只增不减的"待归位"堆）；
- **慢路径**：只有当 `free_pages` 不足以满足本次 `alloc` 时，才做一次 `cat + sort`，把 `release_pages` 消化掉。

这就像图书馆还书：读者把书扔进还书箱（`release_pages`），管理员不是每来一本就跑一趟书架，而是等到有人要借书、架上找不到时，才把还书箱整箱搬回去排序上架。

代价是：`available_size()` 报出的"空闲总数"是 `len(free_pages) + len(release_pages)`，这可能**大于** `len(free_pages)`。所以"总量够"不等于"`alloc` 立刻能成功"——只是 `alloc` 自己会兜底去做那次 merge。这个不对称是刻意保留的，后面还会提到。

### `available_size` 被覆写只为一个乘法

基类的版本是（`allocator/base.py`，行号待核）：

```python
def available_size(self):
    return (len(self.free_pages) + len(self.release_pages)) * self.page_size
```

而 `TokenToKVPoolAllocator` 把它覆写成（`token.py:50`）：

```python
def available_size(self):
    # To avoid minor "len(free_pages) * 1" overhead
    return len(self.free_pages) + len(self.release_pages)
```

注释直白得可爱：**为了省掉一次乘以 1**。这不是给初学者看的注释，而是给未来的自己看的——它告诉你这个方法在一个 decode step 里会被调用多少次。当 `page_size` 恒为 1，乘法就是纯浪费。

### `free_group`：把零碎的归还攒成一次

最后一块：`free_group`。基类里有两个方法（`allocator/base.py`，行号待核）：

```python
def free_group_begin(self):
    assert self.free_group is None, "free groups cannot be nested"
    self.free_group = []

def free_group_end(self):
    pending, self.free_group = self.free_group, None
    if pending:
        self.free(torch.cat(pending))
```

用法是：`free_group_begin()` → 中间调无数次 `free()` → `free_group_end()`。

中间那些 `free()` 不会各自做一次 `torch.cat`，而是把 tensor 塞进列表；结束时一次性 `cat` 再 `free`。因为 `torch.cat` 每次都要新分配一块显存并拷贝，N 次小 `cat` 是 O(N²) 的搬运量，而一次大 `cat` 是 O(N)。

注意 `free()` 里进组时调用的是 `self._copy_for_free_group(free_index)`，它内部是 `free_index.clone()`。为什么不能直接存引用？因为调用方常常传的是一个**更大的 buffer 的切片**，稍后那个 buffer 会被原地改写；不 clone 的话，你攒了半天，攒到的是一堆被覆盖过的数字。

---

## 三、基类上那些"我没实现"的能力开关

`BaseTokenToKVPoolAllocator` 上有几个类属性，专门用来告诉上层"我能干什么、不能干什么"。它们都不在 `TokenToKVPoolAllocator` 里被改成 `True`，所以对本章的主角来说全是 `False`：

| 开关 | `True` 的含义 | 谁会用 |
|---|---|---|
| `supports_fused_decode_write` | `alloc_decode` 能顺手把 `req_to_token` 一起写了，省一次 kernel launch | 分页池 |
| `pools_share_memory` | 所有子池从同一块显存切，前缀缓存可以把一次分配的整体需求当一份回收 | 统一池 |
| `hands_out_virtual_ids` | 发出去的 id 是虚拟号，要经映射表才落到物理行 | 统一池 |
| `supports_reuse_guard` | 释放的页可以等 in-flight 的 KV 写完再给 PD 复用 | PD 分离 |

这些开关的存在，让调度器、前缀缓存、PD 传输层都能写"一句代码通吃所有池型"，不用在每个角落写 `if isinstance(allocator, XxxAllocator)`。第 8 章的 [TpModelWorker](08_tpmodelworker.md) 里，`get_memory_pool()` 直接返回 `(req_to_token_pool, token_to_kv_pool_allocator)` 这对组合，不做任何类型判断；第 7 章的 [AttentionBackend](07_attentionbackend.md) 里，`resolve_window_kv_pool` 会调 `allocator.get_kvcache()` 反查池子，也不关心是哪种实现。抽象就是在这两个地方兑现价值的。

顺带一句：`get_kvcache()` 在基类里只有一行 `return self._kvcache`，`_kvcache` 在 `__init__` 里就被存下了（`allocator/base.py:79`）。这就是"管理员手里拿着停车场的地契"。

---

## 四、一次完整的分配合影

把上面的零件串起来，一次典型的 decode step 长这样：

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant A as Allocator
    participant R as RadixCache
    participant P as KVPool
    S->>A: ask how many slots are free
    A-->>S: report available size
    S->>R: evict unused prefix nodes
    R->>A: free the evicted slots
    S->>A: allocate slots for this batch
    A-->>S: return slot ids
    S->>P: write KV into those slots
```

四个角色对应四章的内容：`Scheduler` 的决策依赖第 9 章 [RadixCache](09_radixcache.md) 的 `lock_ref`（哪些节点可以淘汰），`Allocator` 是本章，`KVPool` 的写入地址由第 7 章 [AttentionBackend](07_attentionbackend.md) 的元数据决定。

注意第二步和第三步之间那个微妙处：**调度器问了 `available_size`，但拿到答案后仍然可能 evict**。因为 `available_size` 只是"现在有多少"，而调度器要判断的是"这次 batch 的 `num_tokens` 够不够"。这个判断被收进了基类的一个方法里（`allocator/base.py`，行号待核）：

```python
def check_decode_capacity(self, *, num_tokens, tree_cache,
                          requests=None, spec_algorithm=None) -> bool:
    self.evict_to_free_tokens(tree_cache, num_tokens)
    return self.available_size() >= num_tokens
```

先 `evict_to_free_tokens`（让前缀缓存把没锁的节点还回来），再比较。调度器的 retract 循环收敛到的是**同一个判断**——所以这里说"不够"，上层就一定会收缩 batch，而不是等到 `alloc` 真返回 `None` 才手忙脚乱。这种"判断和重试用同一个谓词"的设计，是避免"检查时够、分配时不够"竞态的标准手法。

---

## 五、`alloc` 返回 `None` 意味着什么（以及不意味着什么）

这是初学者最容易踩的坑，值得单独一节。

`alloc` 返回 `None` 表达的是**"按当前这个池子此刻的状态，给不出这么多"**。它**不**表达"系统完蛋了"。所以在调度器眼里，`None` 是一个**正常的控制流信号**，含义是"这个请求先撤回（retract），把 KV 挪走，稍后再来"。

与之对照，`get_cpu_copy` 在基类里是 `raise NotImplementedError()`——那才是"这个池子根本支持不了这个操作"的硬错误。

区分这两种失败方式，是理解整个 `mem_cache` 层的前提：**容量不足是常态，能力缺失是 bug**。

---

## 设计取舍

**1. 基类厚、抽象方法少。** 只有 `clear` / `alloc` / `free` 三个抽象方法，其余几十个方法都有默认实现。这样新写一个池型（比如未来的某种分层池）只要实现三个方法就能跑起来，剩下的容量钩子按需覆写。代价是基类文件长到上千行，初学者打开会以为走错了门——里面大部分是"分页池才用得上"的钩子，对本章这个朴素实现全是死代码。另一种选择是把容量钩子拆成独立的 Mixin 或独立服务，但那会让调度器在调用点需要组合多个对象，得不偿失。

**2. `alloc` 用 `None` 而不是异常。** 异常在 Python 里开销不低，而 `alloc` 在 decode 热路径上每步都要调。更重要的是语义：容量不足是可预期、可恢复的，调度器本来就有一条 retract 分支在等这个信号。代价是**调用方必须记得判 `None`**，漏判就会在下游 `torch.index_select` 处炸出一堆莫名其妙的形状错误。这是典型的"性能换防御性"的选择。

**3. 两个数组 + 延迟排序。** 收益是快路径上 `alloc` 只是一次切片，O(1)。代价是 `available_size()` 的语义变成"总量"而非"立即可用量"——这在追查线上问题时非常坑：日志里明明显示还剩 5 万槽位，`alloc` 却先做了一次排序才成功。设计上用"`alloc` 自己触发 merge"来兜住这个不一致，但这要求每个新的分配器实现都记得在 `alloc` 里做同样的兜底。

**4. `page_size = 1` 的专用实现。** `TokenToKVPoolAllocator` 完全可以直接用基类的通用逻辑，但它硬编码了 `1`、覆写了 `available_size` 去省一次乘法、把 `free_page_ids` 直接转成 `free`。这些都是针对"最热路径"的。代价是代码重复（`available_size` 有两份），以及"改基类忘了改子类"的风险。

**5. 压力下会发生什么。** 高并发 decode 时，每秒可能发生数千次 `alloc` / `free`。真正的瓶颈不是切片，而是 `torch.cat` 的显存分配——这就是 `free_group` 存在的唯一理由。如果不分组，每次 `free` 做一次 `cat`，几万个 token 的一步会产生成几万次小分配，显存碎片和 allocator 锁竞争会直接把吞吐打下来。另一个压力点是 `release_pages` 无限增长：如果一个负载里 `free` 远多于 `alloc`（比如大批请求同时结束），`release_pages` 会堆到很大，下一次 merge 的排序会是一次长停顿。`merge_and_sort_free` 没有做分批，就是一次性吃完。

---

## 面试视角

**Q1：为什么 `alloc` 失败返回 `None` 而不是抛异常？如果让你改，你会怎么改？**

要点：机制上，容量不足是调度器预期的常态，retract 分支就在等这个信号，异常反而需要 `try/except` 包裹热路径。数字上，decode 每步都要调一次 `alloc`，Python 异常构造 + 栈展开的开销远高于一次 `return None`。边界：如果调用方漏判 `None`，错误会延迟到下游 kernel 才爆，堆栈完全指不到真正的现场。更好但不一定值得的做法是返回一个明确的 `Result` 类型或加断言，代价是每次调用多一层对象。

> 常见错误答案：「抛异常更规范，因为失败就该报错。」——忽略了这是热路径上的**控制流**，不是错误路径。

**Q2：`free_pages` 和 `release_pages` 为什么要分开？**

要点：`free_pages` 必须保持升序，才能用 `[:need_size]` 做零成本切片分配；新归还的 id 是乱序的，直接 `cat` 上去就破坏了有序性。所以先攒进 `release_pages`，只在 `free_pages` 不够时才 `cat + sort` 合并。边界：`available_size()` 会把两者都算进去，所以"总量够"不等于"立刻能分配"——这个不一致要靠 `alloc` 内部的兜底 merge 来消化。

> 常见错误答案：「因为 release_pages 是免费的、free_pages 是已分配的。」——把命名理解反了，两者都是空闲，区别只在**排没排序**。

**Q3：`free_group_begin` / `free_group_end` 解决什么问题？**

要点：解决 N 次小规模 `torch.cat` 的 O(N²) 搬运，以及由此产生的显存碎片。分组期间 `free` 只是把 tensor 塞进列表，结束时一次 `cat` 一次 `free`。边界：进组时必须 `clone`，因为调用方常传的是某个大 buffer 的切片，之后会被原地改写；不 clone 会把脏数据攒进来。另外基类里有 `assert self.free_group is None`，说明**不允许嵌套**。

> 常见错误答案：「省的是 Python 循环的 overhead。」——省的是显存分配和拷贝，循环本来就没几次。

**Q4：这个基类为什么不做成纯接口，而要带这么多默认实现？**

要点：默认实现让新池型只需实现三个抽象方法即可跑起来，容量钩子按需覆写，降低扩展成本。同时开关用类属性（`hands_out_virtual_ids` 等）而不是 `isinstance`，让调度器、前缀缓存、PD 传输层都能写类型无关的代码。边界：代价是基类膨胀、大量对朴素实现来说是死代码的钩子堆在一起，新人容易误以为都要实现。如果拆成 Mixin，调用点就得组合多个对象，调度器代码会变复杂。

> 常见错误答案：「为了代码复用。」——太笼统。真正值钱的是"类型无关的调用点"。

**Q5：如果一个请求释放了槽位，但 KV 还没写完就分给了另一个请求，会发生什么？**

要点：会用错数据——新请求读到旧请求的半截 KV，生成内容串味。这类问题靠 `alloc`/`free` 本身防不住，需要额外的时序保证：`supports_reuse_guard` 这个开关就是为「释放的页要等 in-flight 写入完成才能给 PD 复用」而存在的，基类给出了默认的 `free_group` 和 `release_pages` 机制，但没有内建的完成屏障。边界：单机普通推理里，`free` 与 `alloc` 都在调度循环的同一线程里按序发生，天然安全；PD 分离和 CUDA graph 场景下时序被打散，才需要显式的 guard。

> 常见错误答案：「不会发生，`free` 之后 id 一定在池子里等着。」——忽略了异步写入和在途 kernel。

---

## 合上书之后

十章走下来，你手里已经有一张完整的图：第 1 章的 [ServerArgs](01_serverargs.md) 一次性封盘所有配置；第 2 章的 [ModelRegistry](02_modelregistry.md) 按架构名找到模型类；第 3 章的 [EngineBase](03_enginebase.md) 规定客户端能按哪几个按钮；第 4 章的 [OpenAIServingBase](04_openaiservingbase.md) 把 HTTP 表单翻译成内部请求；第 5 章的 [ForwardMode](05_forwardmode.md) 给每个 batch 贴车道标签；第 6 章的 [BaseRunner](06_baserunner.md) 负责每次前向前的公共热身；第 7 章的 [AttentionBackend](07_attentionbackend.md) 统一注意力元数据的契约；第 8 章的 [TpModelWorker](08_tpmodelworker.md) 把多卡拼成一台机器；第 9 章的 [RadixCache](09_radixcache.md) 让相同前缀只算一遍；而本章的这位车位管理员，负责把前面所有组件算出来的 KV，安放到显存里那些具体的格子上。

它们串起来是一条完整的链路：**配置 → 模型 → 请求 → 前向 → KV 落位**。

下一站不必是新的章节。合上教程，去 `python/sglang/srt/mem_cache/allocator/` 里翻一翻分页池和统一池的实现，你会发现自己能一眼认出哪些方法是"基类给的默认钩子"、哪些是"这个池子才有的花活"——那一刻，这套代码就从"别人的仓库"变成了"你读过的系统"。