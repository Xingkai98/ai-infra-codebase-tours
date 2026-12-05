# Chapter 3: SharedMemoryManager

假设你写了一个图像分类客户端，一张 4K 图片大约 24MB。每发一次推理请求，HTTP body 里装 24MB，Triton 的 HTTP 前端把它读进用户态缓冲区，再通过 `TRITONSERVER_InferenceRequestAppendInputData` 告诉 core「数据在这」，core 为了喂给 GPU 又把它拷到 pinned memory，再拷到显存。一次请求，24MB 被搬了三遍。GPU 算完，输出还要反向搬回来。

有没有可能让客户端和 Triton 事先约定一块内存，双方都能直接读写？客户端把图片放进去，Triton 直接从那块内存读，响应也写回同一块内存，全程零拷贝。

这就是 `SharedMemoryManager` 干的事。像快递柜：双方约定好格口号，快递员把包裹放进 N 号格，收件人凭 N 号格取件，不必每次见面交接。格口号就是 region name，格子就是那块共享内存。

本章沿着「注册 → 查找 → 使用 → 注销」四条路径，把 `SharedMemoryManager` 拆开。行号基于本仓库当前快照，版本升级后可能有几行漂移。

## 它在启动流程里的位置

回顾 [TRITONSERVER_Server](01_tritonserver_server.md) 里 `src/main.cc` 的骨架。在 `TRITONSERVER_ServerNew` 之后、`StartEndpoints` 之前，有一行不起眼但很关键的代码：

```cpp
// Manager for shared memory blocks.
auto shm_manager = std::make_shared<triton::server::SharedMemoryManager>(
    g_triton_params.allow_client_shm_);
```

（`src/main.cc:536` 附近）

`allow_client_shm_` 来自命令行 `--allow-client-shm`。默认关闭——`src/common.h` 里的 `kClientShmDisabledErrorStr` 写得很直白：「Client shared memory is disabled. Start the server with `--allow-client-shm=true` to enable.」

然后 `StartEndpoints(server, trace_manager, shm_manager)` 把这个 `shared_ptr` 传给 HTTP、gRPC、SageMaker、Vertex AI 各个 service。第 [HTTPServer](05_httpserver.md) 章会看到每个 `HTTPAPIServer::Create` 的第三个参数就是它。这个指针的生命周期必须覆盖所有 frontend 的所有在途请求，所以用 `shared_ptr` 而不是栈对象或裸指针。

main 结束时，`~SharedMemoryManager()` 会调用 `UnregisterAll(TRITONSERVER_MEMORY_CPU)` 和 `UnregisterAll(TRITONSERVER_MEMORY_GPU)`，把所有映射拆掉。

## 登记表：SharedMemoryInfo

打开 `src/shared_memory_manager.h:66`（约），核心结构体长这样：

```cpp
struct SharedMemoryInfo {
  std::string name_;
  std::string shm_key_;
  size_t offset_;
  size_t byte_size_;
  void* mapped_addr_;
  TRITONSERVER_MemoryType kind_;
  int64_t device_id_;
  bool awaiting_unregister_;
};
```

逐字段解释：

- `name_`：逻辑名，客户端后续用这个名字引用 region。注册表的主键。
- `shm_key_`：POSIX 共享内存对象名（比如 `/my_shm`），只有 CPU region 才有。GPU region 走 CUDA IPC，不经过文件系统。
- `offset_` 和 `byte_size_`：在共享内存对象内的窗口。一个大的 shm 文件可以被切成多个 region，各自登记。
- `mapped_addr_`：mmap 或 cudaIpcOpenMemHandle 返回的进程内虚拟地址。这是真正要交给 core 的指针。
- `kind_`：`TRITONSERVER_MEMORY_CPU`、`CPU_PINNED` 或 `GPU`。
- `device_id_`：GPU 编号，CPU region 恒为 0。
- `awaiting_unregister_`：标记「有人想删，但还有人在用」，后面引用计数那一节会展开。

GPU 版本 `CUDASharedMemoryInfo` 在 `src/shared_memory_manager.h:91`（约）继承它，多存一个 `cudaIpcMemHandle_t cuda_ipc_handle_`——这个 handle 是给 backend 用的，让 backend 能直接打开客户端的 GPU 内存。

整个 manager 的存储就是一个带互斥锁的 `std::map`：

```cpp
using SharedMemoryStateMap =
    std::map<std::string, std::shared_ptr<SharedMemoryInfo>>;
SharedMemoryStateMap shared_memory_map_;
std::mutex mu_;
```

## 注册：从 POSIX 名字到进程内地址

`RegisterSystemSharedMemory(name, shm_key, offset, byte_size)` 是 CPU region 的入口。它做四件事。

第一步，校验 key 前缀。`src/common.h` 里定义了 `kTritonSharedMemoryRegionPrefix = "triton_python_backend_shm_region_"`，这是 Triton 内部给 Python backend 预留的命名空间，客户端不许占用，否则可能覆盖内部 region。

第二步，加锁、查重：

```cpp
std::lock_guard<std::mutex> lock{mu_};
if (shared_memory_map_.find(name) != shared_memory_map_.end()) {
  return TRITONSERVER_ErrorNew(
      TRITONSERVER_ERROR_ALREADY_EXISTS,
      std::string("shared memory region '" + name + "' already in manager")
          .c_str());
}
```

（`src/shared_memory_manager.cc:373` 附近）

第三步，打开文件、校验大小、映射：

```cpp
RETURN_IF_ERR(OpenSharedMemoryRegion(shm_key, &shm_fd));
RETURN_IF_ERR(
    CheckSharedMemoryRegionSize(name, shm_key, shm_fd, offset, byte_size));
TRITONSERVER_Error* err_mmap =
    MapSharedMemory(shm_fd, offset, byte_size, &mapped_addr);
TRITONSERVER_Error* err_close = CloseSharedMemoryRegion(shm_fd);
```

`OpenSharedMemoryRegion` 用 `shm_open(shm_key.c_str(), O_RDWR, S_IRUSR | S_IWUSR)`。`CheckSharedMemoryRegionSize` 用 `fstat` 拿文件真实大小，检查 `offset + byte_size <= shm_region_size`，防止客户端谎报。`MapSharedMemory` 用 `mmap(NULL, byte_size, PROT_WRITE | PROT_READ, MAP_SHARED, shm_fd, offset)`。

这里有个容易忽略的细节：**mmap 之后立刻 close fd**。映射已经建立，文件描述符不再需要，早关早释放。很多手写 shm 代码会忘记这一步，导致 fd 泄漏。

第四步，插入 map。注意传入的 `shm_fd` 是已经 close 过的值，只是留档，后续不会再用。这是代码里的一点信息冗余，不影响正确性。

GPU 版本 `RegisterCUDASharedMemory(name, cuda_shm_handle, byte_size, device_id)` 流程类似，但用 `cudaIpcOpenMemHandle` 打开客户端传来的 `cudaIpcMemHandle_t`，得到 `mapped_addr`；再用 `GetCudaSharedMemoryRegionSize`（底层通过 `cuMemGetAddressRange`）验证 `byte_size` 没越界。它存的 `shm_key_` 为空，`offset_` 为 0，因为没有文件系统概念。

## 查找：GetMemoryInfo

这是最热的路径。HTTP 和 gRPC 每解析一个带 `shared_memory` 字段的输入或输出，都会调一次。

函数签名在 `src/shared_memory_manager.h:145`（约）：

```cpp
TRITONSERVER_Error* GetMemoryInfo(
    const std::string& name, size_t offset, size_t byte_size,
    void** shm_mapped_addr, TRITONSERVER_MemoryType* memory_type,
    int64_t* device_id, std::shared_ptr<const SharedMemoryInfo>* shm_info);
```

四道校验，顺序很重要：

1. **查表**：找不到返回 `TRITONSERVER_ERROR_NOT_FOUND`。
2. **offset 越界**：`offset >= shm_region_size` 返回 `INVALID_ARG`。
3. **整数溢出**：`byte_size > SIZE_MAX - offset` 返回 `INVALID_ARG`。这一步必须在 `offset + byte_size` 之前做，否则加法回绕会让越界检查失效。
4. **总和越界**：`offset + byte_size > shm_region_size` 返回 `INVALID_ARG`。

通过后返回两样东西：

```cpp
if (shm_info != nullptr) {
  *shm_info = std::static_pointer_cast<const SharedMemoryInfo>(it->second);
}
*shm_mapped_addr = (void*)((uint8_t*)it->second->mapped_addr_ + offset);
```

（`src/shared_memory_manager.cc:500` 附近）

注意 `mapped_addr_` 是 region 起点的映射地址，`+ offset` 才是客户端要的那个窗口起点。客户端注册时传了 offset，请求时又传了一次 offset，两次都相对于 shm 文件起点。

`shm_info` 是一个 `shared_ptr<const SharedMemoryInfo>`，调用者持有它会增加引用计数。这就是整个生命周期保护的支点。

## 引用计数与「延迟注销」

这是最容易出 bug 的地方。

设想：客户端发了一个推理请求，用 region `A`。请求在 GPU 上跑 500ms。与此同时客户端调 `unregister(A)`。如果立刻 `munmap`，GPU 还在读这块内存，进程直接 segfault。

解决方案是三层配合：

**第一层**，`GetMemoryInfo` 返回 `shared_ptr<const SharedMemoryInfo>`，调用方把每个用到的 region 的 shared_ptr 存起来。HTTP 侧在 `src/http_server.h:230` 附近的 `InferRequestClass` 里：

```cpp
std::vector<std::shared_ptr<const SharedMemoryManager::SharedMemoryInfo>>
    shm_regions_info_;
```

每个使用 shm 的输入或输出，调完 `GetMemoryInfo` 后 `AddShmRegionInfo` 塞进这个 vector。

**第二层**，`Unregister` 不直接 `munmap`。它从 `shared_memory_map_` 里 erase，让新请求找不到它，同时把 `awaiting_unregister_` 设为 true。如果还有 shared_ptr 在外面，实际内存不释放。

**第三层**，请求结束、`InferRequestClass` 析构时，vector 清空，引用计数归零。`~InferRequestClass` 里有一段补偿逻辑：

```cpp
while (!shm_regions_info_.empty()) {
  auto shm_name = shm_regions_info_.back()->name_;
  auto shm_memory_type = shm_regions_info_.back()->kind_;
  auto awaiting_unregister =
      shm_regions_info_.back()->awaiting_unregister_;
  shm_regions_info_.pop_back();
  if (awaiting_unregister) {
    auto err = shm_manager_->Unregister(shm_name, shm_memory_type);
    ...
  }
}
```

（`src/http_server.h:245` 附近）

含义是：如果这个 region 在请求进行中被标记了 unregister，那么请求结束时再调一次 `Unregister`。此时引用计数已经降到只此一个（或零），这次可以真正 `munmap`。

`awaiting_unregister_` 这个 flag 加 shared_ptr 的组合，是一个简化的 RCU 思路。头文件和实现里都有 `TODO (DLIS-7620): avoid explicit flag and use smart pointers` 的注释，说明作者也认为可以做得更干净。

## 一次推理请求的完整路径

把上面的碎片拼起来，看 mermaid 图：

```mermaid
sequenceDiagram
    participant C as Client
    participant F as HTTP Frontend
    participant S as SharedMemoryManager
    participant T as Triton Core
    participant B as Backend
    C->>F: Register region with a name and size
    F->>S: Register system shared memory
    S->>S: Open mmap close fd and record info
    S-->>F: Region registered
    C->>F: Infer request referencing region name
    F->>S: Get memory info for name and offset
    S-->>F: Return mapped address and memory type
    F->>T: Submit request with shared buffer pointer
    T->>B: Run model reading from shared buffer
    B-->>T: Write output into shared buffer
    T-->>C: Response with data already in region
```

对 GPU region，`GetMemoryInfo` 之后还要多一步 `GetCUDAHandle` 拿 `cudaIpcMemHandle_t`，然后 `TRITONSERVER_BufferAttributesSetCudaIpcHandle` 把 handle 传给 core。这样 backend 能直接打开客户端的显存，不需要经过 CPU 中转。

## 错误处理清单

代码里散落着几类典型错误，值得背下来：

| 场景 | 错误码 | 出处 |
|---|---|---|
| 未开 `--allow-client-shm` | `UNSUPPORTED` 或 `UNAVAILABLE` | `src/common.h:55` 的 `kClientShmDisabledErrorStr` |
| 没有 shm_manager（in-process Python） | `UNAVAILABLE` | `src/common.h:60` 的 `kSharedMemoryManagerUnavailableErrorStr` |
| 重名注册 | `ALREADY_EXISTS` | `src/shared_memory_manager.cc:375` 附近 |
| 名字不存在 | `NOT_FOUND` | `GetMemoryInfo`、`Unregister` |
| offset 或 byte_size 越界 | `INVALID_ARG` | `GetMemoryInfo` |
| 整数溢出 | `INVALID_ARG` | `GetMemoryInfo`，错误信息带 `SIZE_MAX` |
| Windows 平台 | `UNSUPPORTED` | `src/shared_memory_manager.cc` 前半段全是 Windows stub |

「没有 shm_manager」这条值得单说。in-process Python frontend 是通过 `tritonfrontend` 包在 Python 进程里起 HTTP/gRPC 服务，没有 C++ 的 `main.cc`，所以 `shm_manager` 传的是 `nullptr`。gRPC 的 `InferGRPCToInput` 里专门有判断：

```cpp
if (shm_manager == nullptr) {
  return TRITONSERVER_ErrorNew(
      TRITONSERVER_ERROR_UNAVAILABLE,
      kSharedMemoryManagerUnavailableErrorStr);
}
```

（`src/grpc/infer_handler.cc:425` 附近）

这也是为什么 [TRITONSERVER_ServerOptions](02_tritonserver_serveroptions.md) 里那些开关在 in-process 模式下有不同表现——整个 C++ 前端的生命周期管理被绕过了。

## 设计取舍

**为什么用 `std::map` 而不是 `unordered_map`？** `GetStatus` 遍历时输出顺序稳定，便于人读和测试。代价是 O(log n) vs O(1)，但一个进程里活跃 region 通常个位数到几十，log n 可以忽略。真正的成本在全局 `mu_` 上，不在容器的选择。

**为什么用 `shared_ptr` 做引用计数，而不是显式 refcount？** RAII 不容易漏，异常路径自动清理。代价是 `awaiting_unregister_` 这个补丁 flag 和复杂的析构路径，以及 `use_count()` 这种弱语义的间接判断。DLIS-7620 的 TODO 就是想把这块做干净。

**为什么全局锁？** 正确性优先。`mu_` 保护整个 map 和每个 `SharedMemoryInfo` 的字段。高并发下这是潜在瓶颈，但每次 `GetMemoryInfo` 只做 map 查找和几次整数比较，临界区极短。真正的风险是 `Unregister` 里的 `munmap` 如果放锁内，会阻塞所有查找；当前实现把 munmap 延迟到引用计数归零，已经规避了这一点。

**为什么 Windows 不支持？** POSIX `shm_open` 和 Windows 命名共享内存语义不同，CUDA IPC 在两边的行为也有差异，维护成本高于收益。代码里直接整段 stub 返回 `UNSUPPORTED`。

**安全边界在哪？** 共享内存是进程间契约，Triton 只验证「offset + byte_size 不越界」，不验证客户端是否真的把正确数据放进了那块内存。越界检查是防崩溃，不是防恶意。一个恶意客户端完全可以注册一块 region 然后在推理进行中改写数据——共享内存的隔离性依赖操作系统，不依赖这个 manager。

**它省掉了什么，又没省掉什么？** 省掉的是 HTTP body 的序列化/反序列化和一次用户态拷贝；没省掉的是注册时的 `mmap` 系统调用，以及查找时的锁。对 GPU 路径，还省掉了一次 H2D 拷贝，但前提是 backend 支持 `cudaIpcMemHandle`。

## 面试视角

**Q1：SharedMemoryManager 如何保证 unregister 时不会出现 use-after-free？**

答案骨架：`GetMemoryInfo` 返回 `shared_ptr<const SharedMemoryInfo>`，请求侧持有它；`Unregister` 从 map erase 并标记 `awaiting_unregister_`，但不立即 `munmap`；最后一个 shared_ptr 析构时才真正释放。HTTP 侧的 `~InferRequestClass` 会检查 flag 并补一次 `Unregister`。边界：如果客户端绕过 manager 直接 `munmap` 自己的 shm，Triton 无法防护。

常见错误答案：只说「加锁」。锁保护的是 map 结构，不保护已经映射出去的内存的读写生命周期。真正的机制是引用计数。

**Q2：为什么 `GetMemoryInfo` 要先检查 `byte_size > SIZE_MAX - offset`，再检查 `offset + byte_size`？**

答案骨架：防止 size_t 无符号溢出导致越界检查失效。如果先算 `offset + byte_size`，攻击者传 `offset = SIZE_MAX - 1`、`byte_size = 100`，和会回绕成一个小值，轻松通过 `<= region_size` 的检查。先做减法判断是标准的防溢出套路。

常见错误答案：「编译器会处理溢出」——无符号溢出在 C++ 里是定义良好的回绕，不是 UB，编译器不会帮你拦。

**Q3：system shared memory 和 CUDA shared memory 的注册流程有什么本质差异？**

答案骨架：system 走 POSIX 文件接口——`shm_open`、`fstat` 校验大小、`mmap` 建立映射、`close` 释放 fd；CUDA 走 IPC handle——`cudaIpcOpenMemHandle` 打开客户端传来的 `cudaIpcMemHandle_t`，再用 `cuMemGetAddressRange` 验证大小。前者共享物理页，后者共享 GPU 虚拟地址映射。GPU 路径还多存一个 handle 给 backend 用。

常见错误答案：以为 CUDA 也要 `mmap`。CUDA IPC 是驱动层的地址映射，不经过文件系统。

**Q4：为什么 SharedMemoryManager 用 `shared_ptr` 在 main 和各 frontend 之间共享？**

答案骨架：它的生命周期必须覆盖所有 frontend 的所有在途请求，而 frontend 的启动点和 main 的局部作用域不同；异步请求可能在 main 的栈变量销毁后还在跑。`shared_ptr` 让「最后一个持有者负责析构」这件事自动化。析构时 `UnregisterAll` 清理所有映射。引用计数的原子操作顺带保证线程安全，但那是副产物，主要目的是生命周期。

常见错误答案：「因为线程安全」——`shared_ptr` 的引用计数原子性确实线程安全，但这里解决的是生命周期问题，不是数据竞争。

**Q5：如果要支持一种新的内存类型（比如 RDMA 注册内存），需要改哪些地方？**

答案骨架：加 `RegisterXXX` 方法、扩展 `SharedMemoryInfo` 或加子类、在 `GetMemoryInfo` 里根据 `kind_` 分支、在 HTTP/gRPC 的请求解析里加新字段、在 core 侧让 `TRITONSERVER_MemoryType` 认识新类型。代价是每个前端都要改，这正是当前「注册」和「查找」分离的设计价值——前端只依赖 `GetMemoryInfo` 的统一接口。

常见错误答案：只改 `SharedMemoryManager`，忘了 frontend 的解析层和 core 的 memory type 枚举。

## 下一章

现在你知道输入输出怎么绕过拷贝了。但一次推理除了数据，还有个同样重要的问题：时间到底花在哪？排队多久、kernel 跑多久、拷贝多久、哪个请求拖慢了整体 P99？下一个抽象 `TraceManager` 就是干这个的——它像给每个请求贴一张带时间戳的快递单，记录它经过的每一个驿站。翻到 [TraceManager](04_tracemanager.md) 看看它是怎么把这些时间戳串起来的。