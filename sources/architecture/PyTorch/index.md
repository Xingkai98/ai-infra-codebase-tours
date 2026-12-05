# pytorch

_Lens: beginner-tutorial_

PyTorch 是一个以 Tensor 为核心的深度学习框架，通过 Dispatcher 和 DispatchKeySet 把算子分派到 CPU、GPU 等后端内核，并围绕 Module、Optimizer、Engine 和 DataLoader 组织训练流程。它同时包含 Python 前端与 C++/CUDA 原生实现，并支持 TorchDynamo/TorchInductor 等编译优化路径。

## Architecture

```mermaid
flowchart TD
    A0["Tensor"]
    A1["DispatchKeySet"]
    A2["Dispatcher"]
    A3["DispatchStub"]
    A4["Module"]
    A5["Dataset"]
    A6["DataLoader"]
    A7["Engine"]
    A8["Optimizer"]
    A0 -- "携带并标识分派路径" --> A1
    A0 -- "通过其执行算子" --> A2
    A2 -- "依据其选择内核" --> A1
    A2 -- "使用其选择最快内核实现" --> A3
    A4 -- "管理参数并组织前向计算" --> A0
    A5 -- "提供样本张量" --> A0
    A6 -- "按批次加载样本" --> A5
    A0 -- "记录计算图供反向传播" --> A7
    A7 -- "沿计算图累积梯度" --> A0
    A7 -- "提供梯度供参数更新" --> A8
    A8 -- "根据梯度更新参数" --> A0
```

## Chapters

- [Tensor](01_tensor.md)
- [DispatchKeySet](02_dispatchkeyset.md)
- [Dispatcher](03_dispatcher.md)
- [DispatchStub](04_dispatchstub.md)
- [Module](05_module.md)
- [Dataset](06_dataset.md)
- [DataLoader](07_dataloader.md)
- [Engine](08_engine.md)
- [Optimizer](09_optimizer.md)

## 源码地图（本次实际读取）

- CMakeLists.txt — 顶层 CMake 构建配置入口。
- pyproject.toml — Python 项目元数据与构建配置。
- aten/CMakeLists.txt — ATen 子项目的 CMake 构建配置。
- aten/src/ATen/core/Tensor.h — 定义 ATen 张量核心类接口。
- aten/src/ATen/core/dispatch/Dispatcher.h — 声明算子调度器核心接口。
- aten/src/ATen/native/DispatchStub.h — 提供原生算子分发桩模板。
- aten/src/ATen/native/Activation.cpp — 实现激活函数相关原生算子。
- c10/core/DispatchKeySet.h — 定义调度键集合类型与操作。
- torch/autograd/__init__.py — 暴露自动求导公共 API。
- torch/csrc/autograd/engine.h — 声明自动求导引擎核心类。
- torch/nn/modules/__init__.py — 导出神经网络模块实现。
- torch/nn/modules/conv.py — 实现卷积相关网络模块。
- torch/optim/optimizer.py — 定义优化器基类与通用逻辑。
- torch/optim/adam.py — 实现 Adam 优化器。
- torch/_dynamo/__init__.py — 提供 Dynamo 编译入口与 API。
- torch/_inductor/__init__.py — 提供 Inductor 编译入口与 API。
- torch/distributed/__init__.py — 暴露分布式训练公共 API。
- torch/utils/data/__init__.py — 导出数据加载相关组件。

## 如何继续读这个仓库

- 先按上面的章节顺序读，每章末尾的「面试视角」用来自测。
- 遇到 `path:line` 就打开对应源码，对照教材里的数据流。
- 用 `rg '<symbol>'` 追一个符号的调用链，比从头读目录更快。
- 想深入某个子系统时，从 index 的架构图挑节点，再回到该章。
