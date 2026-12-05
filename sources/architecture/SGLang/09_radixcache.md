# Chapter 9: RadixCache

## 一个开端问题：同一句系统提示，被算了一千遍

想象你是一家大公司的前台。每天早上九点，门口排起一千人的长队。每个人手上都拿着一封封面完全相同的推荐信——抬头是「尊敬的招聘主管」，第一段是「我们公司成立于 1990 年，致力于……」。真正不同的，只有信封背后那两三行私人申请理由。

如果你真的老老实实把每一封推荐信从头读到尾，就会把同样的开头读上一千遍。显然，你会先把封面统一翻一遍，只精读每人两三行的私人部分。

现代聊天服务就是这样：用户 A 的对话是 `[2000 字系统提示][你好]`，用户 B 的是 `[2000 字系统提示][再见]`。两段 prompt 的**整串**哈希不同，但前 2000 个 token 一模一样。如果 KV cache 只按「整串」缓存，那两个人之间一个字节都共享不了。

我们需要的是一种能按「前缀」共享缓存的数据结构。它的名字听起来很学术：**基数树**（radix tree）——前缀树（trie）的压缩版。SGLang 把它包装成了 `python/sglang/srt/mem_cache/radix_cache.py` 里的 `RadixCache`。

像图书馆的共享书架：相同开头的内容只存一份，新读者可直接复用，旧书按规则清理。读完本章，你会明白三件事：

1. `RadixCache` 为什么用树而不是哈希表来管理 KV 缓存；
2. `match_prefix` 每次请求都跑一遍，它凭什么不慢；
3. `lock_ref` 这个引用计数为什么是淘汰和活跃请求之间的护栏。

## 它到底存了什么：三个对象

`RadixCache` 的核心是三个类：

- `RadixKey`：一段 token 序列，是「按前缀匹配」的最小单位；
- `TreeNode`：树上的一个节点，持有一段 key、一段 KV slot 下标、和引用计数；
- `RadixCache(BasePrefixCache)`：树本身，对外提供 match、insert、evict。

`RadixKey` 并不是真的装了一个 Python `list`，而是 `array("q")`——C 层面的 int64 数组，比 `List[int]` 省内存也快得多（`python/sglang/srt/mem_cache/radix_cache.py:63` 附近的 `__slots__` 声明）。更关键的是，`RadixKey.__getitem__` 切出来的新片段**共享同一块底层存储**，不复制。对于长 prompt 来说这一点很重要：如果每次匹配都切一份新的 list，光拷贝就能把延迟吃掉一大半。

`TreeNode` 是树的一个节点。几个关键字段：

```python
self.children = defaultdict(TreeNode)
self.parent: TreeNode = None
self.key: RadixKey = None
self.value: Optional[torch.Tensor] = None
self.lock_ref = 0
self.last_access_time = time.monotonic()
self.hit_count = 0
```

（见 `python/sglang/srt/mem_cache/radix_cache.py:253` 附近）

- `value`：这段 key 对应的 KV cache **slot 下标**（`torch.Tensor`，一串 int64）；
- `children`：下一个 token 段的分叉，用 dict 按 token 段索引；
- `lock_ref`：多少个活跃请求正在用这段缓存；
- `last_access_time` / `hit_count`：分别是 LRU 和 LFU 淘汰依据。

`RadixCache` 初始化时会建一个 root：

```python
self.root_node = TreeNode(priority=-sys.maxsize)
self.root_node.key = RadixKey(token_ids=array("q"), extra_key=None)
self.root_node.value = []
self.root_node.lock_ref = 1
```

（`python/sglang/srt/mem_cache/radix_cache.py:311` 附近，`reset()` 里）

root 的 `lock_ref = 1` 和 `priority = -sys.maxsize` 是两件很刻意的事：前者保证 root 永远不会被淘汰，后者保证即便 root 混进了「可淘汰集合」，它也排在最后、最后才被考虑。

## match_prefix：最长匹配怎么找

用户来了。`RadixCache` 要回答的问题是：**这段新 prompt 的前缀，树里已经存在多长？**

答案由 `match_prefix` 给出（`radix_cache.py` 里同名方法）：

```python
def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
    """Find the longest cached prefix of ``key`` in the radix tree."""
```

入参 `MatchPrefixParams` 里带一个 `RadixKey`，里面是 token id 序列。算法本身很朴素：从 root 出发，用当前节点「接下来这一段的 key」去 children dict 里找，找到就顺着往下，边走边累计匹配长度；找不到下一个匹配就停。最后返回 `MatchResult`——里面有 `device_prefix_len`（实际匹配上、并且 KV 已经在 GPU 上的前缀长度），以及 `last_device_node` `best_match_node` 等引用。

逐 token 走一遍，会不会有点慢？这里有个容易忽略的小技巧。如果单看「比较两段 token 有多长相同」，`RadixKey.match_at`（`python/sglang/srt/mem_cache/radix_cache.py:189` 附近）不是按 token 一一比对的，而是做了「指数搜索 + 二分」：

```python
matched_tokens = n
lo = 0
step = 1
while lo < n:
    hi = lo + step if lo + step < n else n
    if t0[lo:hi] != t1[offset + lo : offset + hi]:
        while hi - lo > 1:
            mid = (lo + hi) // 2
            ...
```

先用翻倍窗口（1、2、4、8……）找到第一处不一致的大致范围，再在这个范围里二分找精确位置。每一次比较都是 C 层的 slice 对比，没有 Python 循环。对于共享 2000 个 token 的长前缀，这段比较几乎就是几个 slice 加法——这正是「每次请求都跑一遍 match_prefix」不会成为瓶颈的原因。

另外，如果两边的 `extra_key` 或 `cache_salt` 不一致，`_check_compatible` 会直接抛错。这两个命名空间是刻意设计用来隔离的（LoRA 适配器、采样 salt 等），不允许跨命名空间「误命中」。

## 插入：匹配完，新算的 KV 怎么挂上去

匹配完之后，如果 `device_prefix_len < len(prompt)`，说明还有一段后缀没算过。`RadixCache` 提供 `insert`，把这部分新 KV slot 下标挂到树上。

`insert` 的流程大致是：

1. 从 `match_prefix` 返回的最后一个节点出发；
2. 用 `params.key` 的后缀作为新节点的 `key`；
3. 调用 `token_to_kv_pool_allocator` 分配 KV slot 下标（这是第 10 章 [BaseTokenToKVPoolAllocator](10_basetokentokvpoolallocator.md) 的事）；
4. 建一个 `TreeNode`，塞进 parent 的 `children`，`value` 是分配到的下标，`lock_ref` 从 0 开始；
5. 若这个新节点恰好和被淘汰区域重合，就把二者合并，保证树不断裂。

一个请求通常就这样完成一次「匹配 + 插入」。下一个请求如果共享相同前缀，`match_prefix` 就能撞上这个新节点，把对应长度的 KV slot 直接拿去用，跳过重新计算。

## 淘汰与 lock_ref：活跃请求的护栏

现在问题来了。GPU 显存有限，树不可能无限长，总得清理。这就是 `EvictParams` 和 `evict` 的事。

淘汰有两个约束：

1. **活跃请求正在用的节点不能动。**用户 A 正在解码，你把他 prompt 的 KV 从显存里删掉，下一次 attention 就会读到一堆垃圾。
2. **淘汰要按策略来。**是 LRU（最近最少使用）？还是 LFU（最少命中）？

这就是 `lock_ref` 的用途。**每个被活跃请求引用的节点，`lock_ref` 加 1**；请求结束、释放 KV 时，`lock_ref` 减 1。只有 `lock_ref == 0` 的节点，才可能进入「可淘汰」集合。

`RadixCache` 里维护了一个 `evictable_leaves` 集合。只有**叶子节点**（没有 children）且 `lock_ref == 0`，才真正可被回收。为什么必须从叶子开始？因为树是共享的：如果你把中间一段 KV 删了，它所有后代的 `value` 都会变成悬空指针。从叶子开始，保证删掉的永远是「这条路径的末端」，没有后代依赖它。删掉一个叶子之后，它的 parent 可能变成新叶子，于是又被推进 `evictable_leaves`——这就是「从叶往根连锁清理」的入口。

策略方面，`RadixCache.__init__` 里根据 `eviction_policy` 字段挑选具体算法：

```python
self.eviction_strategy = get_eviction_strategy(
    "lru" if self.disable else self.eviction_policy,
    None if self.disable else params.eviction_policy_config,
)
```

（`python/sglang/srt/mem_cache/radix_cache.py:322` 附近，`get_eviction_strategy` 的 import 在 `radix_cache.py:50` 附近 待核）

LRU 用 `last_access_time` 排序，LFU 用 `hit_count` 排序。因为 `TreeNode` 定义了 `__lt__` 按 `last_access_time` 比较，把 `evictable_leaves` 塞进一个 heap，就是一个现成的优先队列。

## 一次请求的旅程

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant C as RadixCache
    participant T as TreeNode
    participant A as Allocator
    S->>C: Match prefix for prompt tokens
    C->>T: Walk from root by child key
    T-->>C: Longest matching node
    C-->>S: Match result with prefix length
    S->>C: Insert new suffix tokens
    C->>A: Allocate KV slots for new nodes
    A-->>C: Allocated indices
    C->>T: Attach new child with value
    T-->>C: Insert result
    C-->>S: Insert complete
```

这张图也把本章和下一章的关系画进去了：`RadixCache` 只负责「哪段 token 缓存了、哪段没缓存、谁还在用」，真正**分配显存 slot**的是 allocator（第 10 章）。这也是为什么 `RadixCache` 的构造函数里需要拿到 `token_to_kv_pool_allocator`。

## 一些角落：哈希与事件

`TreeNode` 上还有两个不太显眼的字段：`hash_value` 和 `event_hash_value`。前者是这段 token 序列按 **page** 切出来的哈希列表，用于外部 KV events（缓存被淘汰、命中时向外部系统发事件，`KVCacheEventRecorder` 在 `RadixCache.__init__` 里建）；后者专门给「命名空间感知」的事件用。之所以不直接用 token id 当哈希键，是因为 token id 数组太长，做事件 payload 不合适。

另外，`RadixCache` 支持 `disable`：整棵树退化为一个「不缓存、不匹配」的空壳，所有 KV 请求都走 allocator 现分。这在调试、以及某些对确定性有强要求的场景下有用。

## 设计取舍

为什么是基数树而不是哈希表？取舍点很清楚：

- **哈希表**：O(1) 查整串，但只能共享**完全相同**的 prompt，无法共享前缀。命中率低。
- **基数树**：一次匹配 O(前缀长度 / page_size)，支持任意长度的前缀共享。命中率高。但每个节点多几个指针（`children`、`parent`、`lock_ref`、时间戳），内存有额外开销。
- **朴素列表扫描**：O(N) 匹配所有缓存条目，N 是缓存条目数，服务一多就崩。不可行。

第二个取舍是**按 page 对齐匹配**。匹配结果会被向下取整到 `page_size` 的倍数（`RadixKey.match_at` 最后对 `page_size` 做一次取整）。为什么？因为 allocator 是分页分配的，你不能只共享「2.5 页」——那半页的 KV slot 还是得重算重写。对齐会让 `device_prefix_len` 偶尔比理论值短一点，但换来的是「共享的就是真正能共享的」。

第三个取舍是**淘汰按叶子的连锁反应**。从叶子淘汰，保证删掉的是路径末端，没有后代依赖。代价是：如果一个叶子被大量请求共享（比如系统提示节点），它会被多个请求的 `lock_ref` 顶着，短期很难淘汰，内存压力会被挤到中段节点上。这也是 SGLang 允许切换 `--radix-eviction-policy`（LRU / LFU）的原因——不同分布下最优策略不一样。

最后是**并发安全**。`RadixCache` 本身不是线程安全的。它假定调用方（通常是 scheduler）串行地调用 `match_prefix`、`insert`、`evict`。这是刻意的：给 KV cache 的锁要跨调度器、跨 TP worker 加，成本比「每次调度重排一遍」高得多。

## 面试视角

**Q1：RadixCache 为什么用基数树而不是哈希表？**

答：哈希表只能按整串匹配，相同前缀但不同后缀的两条 prompt 无法共享；基数树按前缀分叉，恰好对应 KV cache「前缀可复用」的物理特性，命中率显著更高。代价是每次匹配要走一遍树，不过 `RadixKey.match_at` 里用「指数搜索 + 二分」把长前缀的比较压到接近常数时间（`python/sglang/srt/mem_cache/radix_cache.py:189` 附近 待核）。边界：如果用户 prompt 随机性极强、前缀几乎不重合，树的命中率优势就会消失，反而是哈希表更简单。

**Q2：`lock_ref` 是什么？为什么淘汰必须从叶子开始？**

答：`lock_ref` 是引用计数，表示多少个活跃请求正在读这段 KV。`lock_ref > 0` 的节点不能被淘汰，否则活跃请求的 attention 会读到垃圾数据。淘汰从叶子开始，是因为树上任意一个节点被回收，它全部后代节点的 `value` 都会变成悬空指针；叶子没有后代，可以安全回收。回收叶子后 parent 可能变成新叶子，因此会触发连锁再回收。常见错误：一次性把 `evictable_leaves` 全删掉，却没检查「父节点是否变成新叶子」，导致本可以回收的中间节点一直占着内存。

**Q3：为什么匹配结果要按 `page_size` 对齐？**

答：allocator 是分页分配 KV slot 的，「共享半页」在物理上做不到——那半页的 KV 你仍然需要重新写入，对齐恰好可以避免「看似共享、实则需要补写」的浪费。对齐会让返回的 `device_prefix_len` 略小于真实共享量，但语义清晰。常见错误：把 page_size 当成纯粹的性能参数，看不到它其实是「分配器粒度」。

**Q4：`extra_key` 和 `cache_salt` 有什么区别？**

答：两者都用于命名空间隔离，但隔离的范围不一样。`extra_key` 主要隔离模型语义层面的缓存（例如 LoRA 适配器：同一适配器可以共享，不同适配器之间不能）；`cache_salt` 隔离的是采样/用户层面的随机性（例如用户要求加一个随机 salt，防止不同用户间的 KV 被意外复用）。判断时看 `_check_compatible`：任何不一致都会让 `match` 直接抛错，而不会静默返回一个长度错误的匹配。

**Q5：LRU 和 LFU 淘汰策略，什么时候选哪个？**

答：LRU 适合「最近访问过就会再访问」的场景，例如对话的多轮上下文；LFU 适合「少数系统提示被大量请求共享」的场景，例如所有请求都带同一段 2000 字系统提示，该段无论访问时间都应当保留。SGLang 在 `RadixCache.__init__` 里通过 `get_eviction_strategy` 做选择（`python/sglang/srt/mem_cache/radix_cache.py:322` 附近 待核）。常见错误：认为 LRU 一定优于 LFU——在「系统提示主导」的负载下，LRU 会因为「每次请求都刷新了系统提示的时间戳」而把一些真正冷门的共享段落反复进出，「看起来在缓存、实际没有」。

## 下一章：从「该不该淘汰」到「到底怎么分配」

到现在为止，`RadixCache` 一直把「取 KV slot 下标」这件事**转包**给 allocator——它自己只对着 `token_to_kv_pool_allocator` 说「给我几个 slot」。那么 allocator 到底怎么知道哪些 slot 是空的？分页和非分页的分配器有什么不同？paged allocator 里 `free_pages` 和 `release_pages` 这两个队列是干什么的？`need_sort` 为什么要区分？这些就是下一章 [BaseTokenToKVPoolAllocator](10_basetokentokvpoolallocator.md) 要回答的问题。