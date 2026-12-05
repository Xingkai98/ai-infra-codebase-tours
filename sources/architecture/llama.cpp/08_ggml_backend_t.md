# Chapter 8: ggml_backend_t

你在一台带 M3 芯片的 MacBook 上跑一个 8B 模型。CPU 有 8 个核，GPU 也有自己的核。一个 36 层的 Transformer，每层有几十条算子——矩阵乘、RMSNorm、RoPE、KV cache 写入、softmax。终端的 `llama-server` 告诉你每秒能生成 30 个 token。

问题来了：这 36 层里，到底哪几条算子跑在 GPU 上？哪几条留给 CPU？如果某个算子 GPU 后端没实现，谁负责兜底？GPU 算到一半的结果，怎么搬到 CPU 上继续算？

答案就是本章的主角 **`ggml_backend_t`**。它不是一个“设备”对象，而更像一位**工人**：有手艺（能执行哪些算子）、有工作台（自己的线程池或 CUDA stream）、有自己的仓库（buffer type）。一张计算图（第 7 章《[llm_graph_context](07_llm_graph_context.md)》画好的蓝图）会被拆成若干段工作，分派给这几位工人；交接时，物料（中间张量）要从一个人的仓库搬到另一个人的仓库。

> 本章行号基于当前仓库快照，可能随重构漂移；函数名和文件名是稳定锚点。下面引用均来自给定源码片段。

## 8.1 先把三个名词分清楚：reg、dev、backend

新手第一次翻开 `ggml/include/ggml-backend.h` 会被三个 typedef 撞一脸：`ggml_backend_t` 在 `ggml/include/ggml-backend.h:27`，`ggml_backend_reg_t` 在 `ggml/include/ggml-backend.h:29`，`ggml_backend_dev_t` 在 `ggml/include/ggml-backend.h:30`。

它们只差一个词，但职责完全不同。用盖工厂来打比方：

- **`ggml_backend_reg_t`**：**厂牌**。代表一个后端插件，比如“CPU 厂”、“CUDA 厂”、“Metal 厂”。它的作用是**登记设备**——一个 CUDA 厂可能登记 2、4、8 张显卡。`llama_backend_init()` 在 `src/llama.cpp:122`，其中会检查 `ggml_backend_reg_count()` 并在需要时调用 `ggml_backend_load_all()`，见 `src/llama.cpp:132` 和 `src/llama.cpp:133`。
- **`ggml_backend_dev_t`**：**机器**。厂牌下的一台具体设备，带属性：名字、描述、总显存、空闲显存、是 GPU 还是 iGPU 还是纯 CPU。设备属性结构在 `ggml/include/ggml-backend.h:169` 开始定义；设备类型枚举在 `ggml/include/ggml-backend.h:139`。你只读它的“名牌”，不让它干活。
- **`ggml_backend_t`**：**工人**。真正会执行 `ggml_cgraph` 的执行流。同一个机器上你能雇多个工人（多个 CUDA stream、多个 CPU 线程池），这就是为什么它是“stream”而不是“device”。（“多个 CUDA stream”的具体实现待核。）

判断标准很简单：**你只能把 `ggml_cgraph` 塞给 `ggml_backend_t`**。执行图的公开入口是 `ggml_backend_graph_compute`，声明在 `ggml/include/ggml-backend.h:109`；`dev`/`reg` 还承担设备初始化、buffer type 提供和查询等职责，不能说“只能查属性/设备清单”。

一个旁证是 `llama_supports_gpu_offload()`：它在 `src/llama.cpp:102`，只通过 `ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)` 等设备查询回答“有没有 GPU”，见 `src/llama.cpp:106`，并不需要先创建 backend。

## 8.2 后端的本质：一张函数表

看 CPU 后端的实现（`ggml/src/ggml-cpu/ggml-cpu.cpp`），你会发现它几乎全是函数指针。接口表定义在 `ggml/src/ggml-cpu/ggml-cpu.cpp:193`：

```c
static const struct ggml_backend_i ggml_backend_cpu_i = {
    /* .get_name                = */ ggml_backend_cpu_get_name,
    /* .free                    = */ ggml_backend_cpu_free,
    /* .graph_plan_create       = */ ggml_backend_cpu_graph_plan_create,
    /* .graph_compute           = */ ggml_backend_cpu_graph_compute,
    /* ... （其余字段，例如 set_tensor_async、event_record 等） */
};
```

`ggml_backend_i`（interface）就是一份**工作说明书**：会不会异步传张量、怎么执行图、怎么起事件。CPU 后端把 `set_tensor_async` 填成 `NULL`，见 `ggml/src/ggml-cpu/ggml-cpu.cpp:196`——因为它就是内存本身，数据本来就在这儿，不需要“上传”。CUDA / Metal 后端则会把这些槽位填满（具体实现待核）。

真正被 `ggml_backend_t` 指向的那个 `struct ggml_backend` 在 `ggml_backend_cpu_init` 里被构造出来，初始化入口在 `ggml/src/ggml-cpu/ggml-cpu.cpp:217`，简化后长这样：

```cpp
ggml_backend_t cpu_backend = new ggml_backend {
    /* .guid    = */ ggml_backend_cpu_guid(),
    /* .iface   = */ ggml_backend_cpu_i,
    /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
    /* .context = */ ctx,
};
```

这段构造在 `ggml/src/ggml-cpu/ggml-cpu.cpp:234`。四个字段各司其职：`guid` 是身份指纹（想判断“这是不是 CPU 后端”，比较 guid，不必字符串比较；`ggml_backend_is_cpu` 在 `ggml/src/ggml-cpu/ggml-cpu.cpp:249` 就是用 `ggml_guid_matches`），`iface` 是上面那张函数表，`device` 回指自己所属的机器，`context` 存放后端私有的运行时状态。

对 CPU 来说，`context` 就是这么一个结构（`ggml/src/ggml-cpu/ggml-cpu.cpp:99`）：

```cpp
struct ggml_backend_cpu_context {
    int                 n_threads;
    ggml_threadpool_t   threadpool;
    uint8_t *           work_data;
    size_t              work_size;
    ggml_abort_callback abort_callback;
    bool                use_ref;
};
```

`n_threads` 决定开多少线程，`work_data` 是算子临时用的 scratch 缓冲区（第一次算的时候按需扩容，之后复用），`abort_callback` 让你能中途取消。**看，一个 backend 就是“一张函数表 + 一份私有状态”**。谁都可以实现：新加一个 NPU 后端，只要填满这张表、提供设备、注册到 registry，`llama.cpp` 立即就能用它。

## 8.3 CPU 后端长什么样：从初始化到执行图

CPU 后端的 `graph_compute` 是所有后端里最“素”的，函数在 `ggml/src/ggml-cpu/ggml-cpu.cpp:170`：

```cpp
struct ggml_cplan cplan = ggml_graph_plan(cgraph, cpu_ctx->n_threads, cpu_ctx->threadpool);
if (cpu_ctx->work_size < cplan.work_size) { /* 扩容 work_data */ }
cplan.work_data = (uint8_t *) cpu_ctx->work_data;
return ggml_graph_compute(cgraph, &cplan);
```

三段：**规划**（按当前线程数生成执行计划，算出需要多少 scratch，见 `ggml/src/ggml-cpu/ggml-cpu.cpp:173`）、**扩容**（scratch 不够就 realloc，见 `ggml/src/ggml-cpu/ggml-cpu.cpp:175`）、**执行**（把 `work_data` 挂到 `cplan` 后调用 `ggml_graph_compute`，见 `ggml/src/ggml-cpu/ggml-cpu.cpp:184` 和 `ggml/src/ggml-cpu/ggml-cpu.cpp:190`）。GPU 后端的 `graph_compute` 长得完全不一样——它会遍历节点、录一段 command buffer / CUDA graph、提交，然后 `synchronize` 或等 event（具体实现待核）。但**对外接口一模一样**：吃一个 `ggml_cgraph`，吐一个 `ggml_status`。

这就是后端抽象的全部价值：`ggml_backend_graph_compute(backend, cgraph)` 这一行调用，在 CPU 上是 8 个线程做矩阵乘，在 CUDA 上是 launch 一堆 kernel，在 Metal 上是 Encoder → Commit。调用方不需要知道区别。

## 8.4 内存也归后端管：buffer type 和 buffer

一个后端不仅要会算，还要会**分配内存**——而且是“符合自己口味”的内存。GPU 的计算 kernel 只认显存，你不能给它一块 `malloc` 出来的内存。

所以每个 `ggml_backend_t` 都绑定一个**默认 buffer type**，通过 `ggml_backend_get_default_buffer_type()` 取到，声明在 `ggml/include/ggml-backend.h:84`。分配 buffer 的入口是 `ggml_backend_alloc_buffer()`，声明在 `ggml/include/ggml-backend.h:85`；按 buffer type 分配则是 `ggml_backend_buft_alloc_buffer()`，声明在 `ggml/include/ggml-backend.h:38`。

- CPU 后端：主机内存（`ggml_backend_cpu_buffer_type()`）。
- Metal 后端：`MTL0`（shared）或 `MTL0_Private`（private），按下标区分不同 GPU。（具体实现待核。）
- CUDA 后端：device memory。（具体实现待核。）

**buffer type** 是分配策略，**buffer** 是具体的分配。前者回答“这块内存多大对齐、`is_host`、`get_alloc_size`”，后者是真实的地址和 size。`ggml/src/ggml-alloc.c` 里的 `ggml_tallocr`（tensor allocator）就是用 buffer type 提供的信息把模型中每个张量摆进 buffer 里的：`ggml_tallocr_new` 在 `ggml/src/ggml-alloc.c:59`，分配单个张量在 `ggml/src/ggml-alloc.c:74`，而真正的 buffer 创建最终会走到 `ggml_backend_buft_alloc_buffer`，例如 `ggml/src/ggml-alloc.c:430`。

回到第 2 章《[llama_model_loader](02_llama_model_loader.md)》：加载器问“这个权重放哪台机器”，答案是问这个后端要一个 `buft`，然后用 `ggml_backend_buft_alloc_buffer` 开一块。这就是为什么加载阶段必须先知道模型要用哪些后端——**在后端确定之前，连“内存从哪来”都答不上来**。

有时一个后端会自带多种 buffer type。Metal 就是 shared + private 两套；CUDA 有默认的显存，加上 pinned host memory。（这些后端细节待核。）llama.cpp 的 `llama_model_loader` 里那张 `ctx_map`（按 buft 分桶的 `ggml_context` 表）就是为了承载这种多样性——**同一个张量集合，可以分散在不同的 buffer type 里**。这种按 buft 建 context 的模式在 LoRA 适配器代码里也能看到：`src/llama-adapter.cpp:41` 建 `ctx_map`，最终在 `src/llama-adapter.cpp:84` 用 `ggml_backend_alloc_ctx_tensors_from_buft` 分配。

## 8.5 调度器：把一张图切给多个后端

到现在为止我们只谈“一个后端”。真实的 llama.cpp 往往是 2~4 个后端并行：2 张 GPU 各自分担一半层，CPU 兜底做 KV cache 之外的杂活。谁来拆分这张图？

答案是 **`ggml_backend_sched_t`**（backend scheduler）。头文件注释在 `ggml/include/ggml-backend.h:285` 说明它负责多后端协同、compute buffer 分配、张量到后端的指派以及后端间复制。它的工作流程大致是：

1. 收下一张 `ggml_cgraph`。
2. 遍历每个节点，问每个后端 `ggml_backend_supports_op(backend, node)`，声明在 `ggml/include/ggml-backend.h:113`：
   - 输入张量已经部署在某个后端的 buffer 里 → 优先给这个后端。
   - 只有某个后端支持这个算子 → 给它。
   - 多个后端都能算 → 按注册顺序或 offload 策略选一个。
   （调度器内部 tie-break 细节待核。）
3. 相邻同后端的节点合成一段；跨后端的边界自动插入 `ggml_backend_tensor_copy_async`，声明在 `ggml/include/ggml-backend.h:121`。
4. 一次性把每段工作排到对应后端，最后 `ggml_backend_sched_synchronize` 汇总，声明在 `ggml/include/ggml-backend.h:382`。

创建调度器的签名在 `ggml/include/ggml-backend.h:355`，预留最坏情况图的接口 `ggml_backend_sched_reserve` 在 `ggml/include/ggml-backend.h:360`，计算入口 `ggml_backend_sched_graph_compute` 在 `ggml/include/ggml-backend.h:380`。头文件示例也展示了 `ggml_backend_sched_new`、`ggml_backend_sched_reserve`、`ggml_backend_sched_graph_compute` 的典型用法，见 `ggml/include/ggml-backend.h:297`、`ggml/include/ggml-backend.h:306`、`ggml/include/ggml-backend.h:311`。

```mermaid
sequenceDiagram
    participant U as Context
    participant S as Scheduler
    participant G as GPU Backend
    participant C as CPU Backend

    U->>S: Submit a batch graph
    S->>S: Walk nodes and assign each to a backend
    S->>G: Upload missing input tensors
    S->>G: Run matrix multiply
    G-->>S: Hidden state tensor
    S->>C: Copy hidden state to CPU
    S->>C: Run final logits
    C-->>U: Return result
```

注意两个细节：

**第一，`supports_op` 和 `offload_op` 是两回事。** `supports_op` 回答“能不能”，声明在 `ggml/include/ggml-backend.h:113`；`offload_op` 回答“值不值”，声明在 `ggml/include/ggml-backend.h:115`。一个小算子（比如一个 1×1 的 scale）GPU 也能算，但为了它搬一次显存比在 CPU 上直接算还慢，`offload_op` 就会把它留给 CPU。这是一个**性能开关**，不是正确性开关。

**第二，`ggml_backend_event_t` 让复制可以异步。** 当 GPU 还在算第 20 层时，CUDA 侧可以先录制一个 event；CPU 等 event 一到就直接读结果。llama.cpp 的 `llama_context` 在 header 里存了 `ev_layer_inp_written / ev_layer_inp_read` 这一对 event，见 `src/llama-context.h:472` 附近，用来做跨上下文的 hidden state 接力——和第 6 章《[llama_kv_cache](06_llama_kv_cache.md)》里的流水线是同一个思路。

**第三，调度器是很“死板”的：一次 reserve，多次复用。** 它假设你知道最坏情况的图有多大，然后一次性分配好所有后端上的 compute buffer。所以 `llama_context` 里有个 `sched_need_reserve` 标志，见 `src/llama-context.h:408`——一旦模型、batch 大小、attention 类型变了，必须重新 reserve。

## 8.6 在 llama.cpp 里，后端是怎么被接起来的

回顾一下 `llama_context` 的构造顺序（`src/llama-context.h`）：

1. `llama_prepare_model_devices`（`src/llama.cpp:158`）根据 `params.devices` 或自动探测，把 `model->devices` 填好——可能是 `[GPU0, GPU1, CPU]`，也可能是用 `ggml_backend_meta_device(...)` 包起来的“张量并行”虚拟设备。源码里创建 Meta device 的分支可见 `src/llama.cpp:176` 附近。
2. 对每个 device 调 `ggml_backend_dev_init(dev, nullptr)`，拿到一个 `ggml_backend_t`，推进 `backends` 向量；这段循环在 `src/llama-context.cpp:478` 和 `src/llama-context.cpp:479`。CPU 后端单独存一份到 `backend_cpu`，因为它是兜底，必须一直在；成员定义在 `src/llama-context.h:434`，初始化在 `src/llama-context.cpp:515`，随后也被加入 `backends`，见 `src/llama-context.cpp:519`。
3. 把每个后端的 `buft` 取出来，组成 `backend_buft`；再组成 `backend_ptrs`——**`backend_ptrs`/`backend_buft` 传给 `ggml_backend_sched_new`；`backend_buf_exp_size` 用于其他 reserve/分配路径**。成员定义分别在 `src/llama-context.h:449`、`src/llama-context.h:450`、`src/llama-context.h:451`；构造时清空这三个向量的位置在 `src/llama-context.cpp:565`、`src/llama-context.cpp:566`、`src/llama-context.cpp:567`。调度器创建接口签名在 `ggml/include/ggml-backend.h:355`。
4. 建调度器，调 `sched_reserve`，用一张最坏情况的图把显存布局一次性定下来。`sched_reserve` 成员声明在 `src/llama-context.h:59`，底层 reserve 接口在 `ggml/include/ggml-backend.h:360`。
5. 每次 `graph_compute` 就把 `process_ubatch` 里构建的图（第 7 章产物）交给调度器。`process_ubatch` 声明在 `src/llama-context.h:157`，调度器计算入口在 `ggml/include/ggml-backend.h:380`。

有一个只有 llama.cpp 才需要的钩子值得单独提：`sched_copy_experts`，声明在 `src/llama-context.h:316`，注释说明它是 `ggml_backend_sched` 的 copy callback，只复制 `MUL_MAT_ID` 实际用到的专家并更新 MoE cache。MoE 模型的 `MUL_MAT_ID` 会动态挑选专家，调度器默认会把**整个专家权重**从 CPU 搬到 GPU——太贵了。这个 callback 只搬 `ids` 里实际用到的那些 expert 行（“把一次几十 MB 的复制压到几百 KB”这一具体数量级待核）。**这就是“调度器 + 后端”架构里唯一需要定制的地方：理解你的图，然后告诉调度器“这个节点请用这种方式搬”**。相关回调设置接口也在 `ggml/include/ggml-backend.h:393` 和 `ggml/include/ggml-backend.h:396`。

至此，8 章的流水线完全闭合：

- 第 1 章《[gguf_context](01_gguf_context.md)》：拆箱单。
- 第 2 章《[llama_model_loader](02_llama_model_loader.md)》：仓库管理员。
- 第 3 章《[llama_vocab](03_llama_vocab.md)》：翻译官。
- 第 4 章《[llama_model](04_llama_model.md)》：装好的大脑。
- 第 5 章《[llama_batch](05_llama_batch.md)》：原料篮。
- 第 6 章《[llama_kv_cache](06_llama_kv_cache.md)》：短期记忆。
- 第 7 章《[llm_graph_context](07_llm_graph_context.md)》：施工蓝图。
- 第 8 章《[ggml_backend_t](08_ggml_backend_t.md)》：施工队。

从磁盘上 4 GB 的字节，到一个 token 一个 token 吐出来——每一层都有它专属的抽象。

## 设计取舍

**第一，为什么分三级（reg / dev / backend），而不是一个对象打天下？** 如果只有 “backend”，那么“列举所有 GPU 供用户选择”和“创建计算流”就粘在一起了——你在终端里 `--list-devices` 时不想真的分配一块显存，也不需要 CUDA context。三级拆开让**查询**（reg → dev）和**执行**（dev → backend）互不干扰。头文件里 `ggml_backend_dev_t` 和 `ggml_backend_t` 分开定义，见 `ggml/include/ggml-backend.h:30` 与 `ggml/include/ggml-backend.h:27`；设备枚举和 backend 初始化也各有入口。代价是插件作者要多写两个结构体；对使用方，多一层 `ggml_backend_dev_t → ggml_backend_t` 的间接。这也解释了为什么 `llama_supports_gpu_offload` 只需要列 dev 就能回答——**不创建 backend 也能判断有没有 GPU**，见 `src/llama.cpp:102`。

**第二，为什么 interface 是 C 函数指针表，不是 C++ 虚类？** 三个原因：ABI 稳定（跨编译器发行 .so/.dll 不会因为 vtable 布局崩掉）、**能动态加载**（`ggml_backend_load` 从 .so 里加载 registry，声明在 `ggml/include/ggml-backend.h:274`；`ggml_backend_load_all` 在 `ggml/include/ggml-backend.h:278`）、**跨语言可绑**（Python / Rust binding 可以直接 bind 这张表）。代价是每次算子派发多一次间接跳转；但每个 `ggml_cgraph` 节点动辄几十微秒到毫秒级，函数指针那几纳秒无关紧要。**真正有影响的是那些“一百万个微小算子”的图**——这就是为什么小算子会通过 `offload_op` 被留在 CPU 上，避免跨后端复制的开销，接口见 `ggml/include/ggml-backend.h:115`。

**第三，为什么每个后端有独立的 buffer type，而不是共用一个统一堆？** 统一堆听起来美好，但 GPU 显存和 CPU 内存的物理位置、对齐要求、是否 host-visible 完全不同。分类型让**模型加载阶段就能规划**：哪块权重放哪个 buft、显存够不够、`no_alloc` 模式下只模拟不分配地算一遍峰值。buffer type 的分配和查询接口集中在 `ggml/include/ggml-backend.h:37` 到 `ggml/include/ggml-backend.h:45`，`ggml_tallocr` 的初始化在 `ggml/src/ggml-alloc.c:59`。代价是张量跨 buft 复制时必须显式 `ggml_backend_tensor_copy`，不能“顺手”改指针。**如果 buft 的 `device` 和当前后端不一致，`supports_buft` 会直接拒绝**——相关接口见 `ggml/include/ggml-backend.h:114`；这也是很多“张量莫名在 CPU 上” bug 的根源。

**第四，为什么 `supports_op` 和 `offload_op` 分离？** 如果合成一个，就会犯“能算 = 划算”的错。Metal 能算 `SOFT_MAX_BACK`，但如果 KV cache 已经在 GPU 上，为了一个反向传播去跨后端反而得不偿失（具体后端支持矩阵待核）。分离后，“性能开关”可以独立调优，测试也更容易（`supports_op` 只关心正确性）。两个接口分别在 `ggml/include/ggml-backend.h:113` 和 `ggml/include/ggml-backend.h:115`。

**第五，调度器为什么是“先 reserve 再复用”？** 因为 LLM 的计算图形状在 token 级别上是可预测的——最大 batch 大小、最大序列长度都已知。一次性 reserve 所有后端 compute buffer，可以避免每步都 malloc。`llama_context` 里的 `sched_reserve` 声明在 `src/llama-context.h:59`，`sched_need_reserve` 在 `src/llama-context.h:408`。代价是**动态形状**（比如灵活动态的 attention mask）会让 reserve 失效，必须 `sched_need_reserve = true` 再走一遍。**负载下最脆弱的地方就在这里**：一个不同 shape 的请求混进同一个 scheduler，会触发整条流水线重新 reserve，然后一串 op 重新分配显存——这就是为什么生产部署上往往按上下文长度把请求路由到不同的 `llama_context` 实例（生产路由策略待核）。

## 面试视角

**Q1：`ggml_backend_t`、`ggml_backend_dev_t`、`ggml_backend_reg_t` 三者是什么关系？能互换使用吗？**

机制：reg 是插件/工厂，负责登记设备；dev 是设备，回答“你叫什么、有多少内存、是不是 GPU”；backend 是从 dev 出来的执行流，持有一个 interface 表 + 私有 context。三者定义分别在 `ggml/include/ggml-backend.h:29`、`ggml/include/ggml-backend.h:30`、`ggml/include/ggml-backend.h:27`。三者不能互换：调用 `ggml_backend_graph_compute` 只接受 backend，声明在 `ggml/include/ggml-backend.h:109`；`ggml_backend_dev_get_props` 只接受 dev，声明在 `ggml/include/ggml-backend.h:192`。边界：`ggml_backend_load_all()` 必须先跑，否则 dev 列表为空；`llama_backend_init` 里的处理见 `src/llama.cpp:132` 和 `src/llama.cpp:133`。

常见错误：以为一个 dev 只能有一个 backend——**错**。同一个 GPU 可以开多个 backend（比如双 stream 并行推理），只要你的线程安全边界管得住。（多 stream 具体实现待核。）

**Q2：调度器如何决定把某个算子放在哪个后端？**

机制：遍历 `ggml_cgraph` 节点，先看输入张量已在哪个 buffer，优先跟随那个后端；否则遍历所有 `backend_ptrs` 问 `supports_op`；再叠加 `offload_op` 过滤；剩下的按注册顺序或主 GPU 选择。头文件说明其选择依据包括“支持该操作的后端”和“预分配张量所在位置”，见 `ggml/include/ggml-backend.h:285` 附近的注释；`supports_op` 与 `offload_op` 的公开接口分别在 `ggml/include/ggml-backend.h:113` 和 `ggml/include/ggml-backend.h:115`。边界：**如果所有后端都不支持这个算子，调度器会直接报错**——这就是为什么新模型架构需要新算子时要等 CUDA/Metal 后端跟进（具体报错路径待核）。

常见错误：以为 `supports_op == true` 就一定选它——`offload_op` 会拦。

**Q3：为什么 `ggml_backend_t` 不是 `ggml_backend_dev_t`（为什么要有“流”这层）？**

机制：一个设备能承载多条独立的执行流（CUDA stream、CPU 线程池），每条都有自己的 scratch buffer、自己的同步。LLM 推理里常见“prefill 一遍 + decode 一遍”流水线，或者多请求共享同一设备，此时需要多条流。边界：每条 backend 有独立的 `work_data`，显存占用翻倍；如果显存不够开两条流，就得退回一条。CPU 后端的 `work_data` 与 `work_size` 在 `ggml/src/ggml-cpu/ggml-cpu.cpp:99` 的 context 结构里，`graph_compute` 里按需扩容的逻辑在 `ggml/src/ggml-cpu/ggml-cpu.cpp:175`。

常见错误：把 backend 直接当 device 用，多个线程共享一个 backend——**CPU backend 的 `work_data` 不是线程安全的**，并发写会互相踩。

**Q4：跨后端复制张量的开销从哪来，怎么评估？**

机制：`ggml_backend_tensor_copy_async(src_backend, dst_backend, src, dst)` 走的是“源后端 D2H + 目的端 H2D”，或者直接点对点（如果是同一 registry 内的设备）。接口声明在 `ggml/include/ggml-backend.h:121`，注释说明“若 async 不支持则自动回退同步复制”。开销 = 张量字节数 / 有效带宽，加上两端同步的往返。边界：对一个 8B 模型的 hidden state（`[4096]` 个 float，16 KB）复制一次几微秒；但如果换成一个 expert 权重（几百 MB），就是毫秒级的事——所以聪明人会把这个复制降到只搬真正用到的行。`sched_copy_experts` 的注释说明它只复制 `MUL_MAT_ID` 用到的专家，见 `src/llama-context.h:316`。

常见错误：用 `ggml_backend_tensor_copy` 在 CPU 与 GPU 之间同步复制，然后在主线程里等——**应该用 async + event**，让 CPU 去干别的。异步复制接口在 `ggml/include/ggml-backend.h:121`，事件接口在 `ggml/include/ggml-backend.h:129` 到 `ggml/include/ggml-backend.h:133`。

**Q5：如果模型一部分在 GPU 一部分在 CPU，性能拐点在哪？**

机制：定义“复制比” $r = \frac{\text{跨后端字节数}}{\text{总计算字节数}}$。当 $r$ 很低（大部分时间在 GPU 上算）时，性能接近纯 GPU；当 $r$ 高（每层都要搬权重）时，PCIe 带宽成为瓶颈，性能可能比纯 CPU 还差。边界：经验值——**跨后端复制超过 30% 的权重，通常就划不来了**（该经验阈值待核）。这也是为什么 `-ngl` 参数按“层”而不是按“张量”分配：整层的权重放在同一后端，避免层内的乒乓复制。

常见错误：只看 `n_gpu_layers` 的数值，不看实际分配到哪儿——**MoE 模型里每层专家张量可能占大半**，`n_gpu_layers` 相同，ramp 完全不一样。

## 8.9 结语：从 4GB 文件到一次前向

你敲下 `llama-server -m model.gguf` 到模型开口说话，这中间跨过了 8 个抽象层：

- **gguf_context** 读装箱单；
- **llama_model_loader** 搬家具；
- **llama_vocab** 把文字变 token；
- **llama_model** 固定结构；
- **llama_batch** 打包输入；
- **llama_kv_cache** 记住历史；
- **llm_graph_context** 画蓝图；
- **ggml_backend_t** 让蓝图变成计算。

每一层都不复杂，但合起来很难。`ggml_backend_t` 是最后一块拼图——它证明了一件事：**把“在哪算”和“怎么算”分开，硬件就能被更好地利用**。这台 Mac 上大部分时间 GPU 在算，遇到不支持的小算子退回 CPU，跨设备复制降到最少——这套工程细节，正是 llama.cpp 能在从树莓派到 8 卡 H100 上跑起来的原因。

如果你想继续往下走，两个方向可以挖：一是 **ggml 本身的 kernel 实现**（`ggml/src/ggml-cpu`、`ggml-cuda`），看一个 `MUL_MAT` 怎么从量化权重里解压并做 SIMD；二是 **调度策略的调参**（`src/llama-context.h` 里的 `sched_params`，定义在 `src/llama-context.h:300`），看 `max_nodes`、`parallel`、`op_offload` 怎么在不同硬件上权衡。无论哪条路，你今天建立的这套“数据—模型—图—后端”的心智模型，都是起点。