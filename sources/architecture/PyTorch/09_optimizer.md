# Chapter 9: Optimizer

## 从一次 `optimizer.step()` 说起

您已经按照这个顺序做了一百万次了：

```python
loss.backward()       # ← 第 8 章：梯度落到 .grad
optimizer.step()      # ← 这一行
optimizer.zero_grad() # ← 清空梯度
```

第 8 章 [Engine](08_engine.md) 解释了中间那一行：梯度如何从 `loss` 一路倒推回每个参数的 `.grad`。现在我们要看的是紧挨着的 `step()`。

盯着这一行，有两个很具体的问题：

1. `optimizer` 在创建时只拿到了 `model.parameters()`。它凭什么知道每个参数该被更新成什么值？
2. Adam 声称自己维护了“一阶矩”和“二阶矩”。这些状态存在哪里？为什么第二次调用 `step()` 时还能记得上一次的值？

先垫一句：**Optimizer 像教练。它不关心动作是怎么做出来的（那是 [Engine](08_engine.md) 的事），只负责看每个运动员交回来的“反馈”（`.grad`），按自己的训练方法调整下一次的动作参数。**

## 三张表：参数、组配置、状态

`Optimizer.__init__`（位于 `torch/optim/optimizer.py`）在做的事情可以概括成三张表：

1. **参数 → 组**：每个参数属于哪个 `param_group`；
2. **组 → 配置**：`lr`、`betas`、`weight_decay` 等超参数；
3. **参数 → 状态**：Adam 这类算法需要，比如 `exp_avg`（一阶矩）和 `exp_avg_sq`（二阶矩）。

前两张表由 `add_param_group` 维护。第三张表则在第一次看到某个参数的梯度时才懒初始化——这正是 `torch/optim/adam.py:35` 中 `Adam._init_group` 的核心逻辑。

懒初始化很关键。如果模型有 100 个参数，但只有 80 个真正参与本次前向（比如某些 embedding 在 batch 里没出现），那么只有这 80 个参数会得到 `exp_avg` 和 `exp_avg_sq`，剩下的 20 个不会白白分配显存。

## 参数组：一个优化器服务多支队伍

最简单的用法是：

```python
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
```

但内部 `self.param_groups` 其实是一个列表，每一项长这样：

```python
{
    'params': [tensor1, tensor2, ...],
    'lr': 1e-3,
    'betas': (0.9, 0.999),
    'eps': 1e-8,
    ...
}
```

它相当于说：“这一批参数共享这一套超参数。” 于是迁移学习里就有了这种写法：

```python
opt = torch.optim.SGD([
    {'params': model.backbone.parameters(), 'lr': 1e-4},
    {'params': model.head.parameters(), 'lr': 1e-2},
], momentum=0.9)
```

骨干网络学习率低，新加的分类头学习率高。`step()` 只需要遍历每个组，按组内的配置更新组内的参数。

## `_RequiredParameter` 这个哨兵

`torch/optim/optimizer.py:49` 定义了一个几乎空的类：

```python
class _RequiredParameter:
    def __repr__(self) -> str:
        return "<required parameter>"

required = _RequiredParameter()  # torch/optim/optimizer.py:56
```

它不存数据，只做一件事：区分“用户没传这个参数”和“用户显式传了 `None`”。因为 `None` 本身可能是合法值（例如 `weight_decay=None` 表示关闭权重衰减），所以需要一个独立的哨兵对象来标记“必填但缺失”。这是一个常见的小技巧，后面很多 `add_param_group` 的默认值都以它作为占位。

## `step()` 的骨架

打开 `torch/optim/adam.py`，`Adam.step()` 去掉细节后长这样：

```python
for group in self.param_groups:
    params_with_grad, grads = [], []
    exp_avgs, exp_avg_sqs, state_steps = [], [], []
    self._init_group(group, params_with_grad, grads,
                     exp_avgs, exp_avg_sqs, state_steps)
    adam(params_with_grad, grads, exp_avgs, exp_avg_sqs, ...)
```

三步：

1. **收集**：遍历 `group['params']`，只挑出 `p.grad is not None` 的；顺便把状态张量从 `self.state[p]` 里取出来，如果还没有就创建。
2. **更新**：把这三列列表交给算法函数 `adam(...)`，由它算出新的参数值并原地写回。
3. **回收**：`step()` 本身不改 `param_groups` 的成员关系；参数和状态都是原地更新。

`_init_group` 里有一个小细节值得注意：第一次创建 `step` 计数器时，如果 `capturable` 和 `fused` 都为 `False`，它会写到 CPU 上——因为每次 step 都在 GPU 上启动一个 kernel 只为了更新一个标量不划算，放在 CPU 上由 Python 读出来再参与计算更省。

## 一个具体例子：Adam 的四张量

以 Adam 为例，`_init_group` 为每个参与训练的参数准备这些状态：

- `exp_avg`：梯度的指数移动平均（一阶矩）
- `exp_avg_sq`：梯度平方的指数移动平均（二阶矩）
- `step`：步数，用于偏差修正
- 如果 `amsgrad=True`，还有 `max_exp_avg_sq`

更新公式就是 Adam 论文里那几行：

```
m_t   = β1 * m_{t-1} + (1 - β1) * g_t
v_t   = β2 * v_{t-1} + (1 - β2) * g_t^2
m_hat = m_t / (1 - β1^t)
v_hat = v_t / (1 - β2^t)
θ_t   = θ_{t-1} - lr * m_hat / (sqrt(v_hat) + eps)
```

其中 `g_t` 就是 `p.grad`。`_single_tensor_adam` 会按张量逐个实现这一套；`foreach` 版本把整组张量打包成列表调用融合 kernel；`fused` 版本再进一步把整个 update 压进一个 CUDA kernel。

## step 前后的全局钩子

`Optimizer` 类还维护两个全局字典，位于 `torch/optim/optimizer.py:44`：

```python
_global_optimizer_pre_hooks = OrderedDict()
_global_optimizer_post_hooks = OrderedDict()
```

它们允许所有优化器共享一些横切逻辑：学习率调度器需要在 `step()` 之前/之后读取或修改 `lr`，profiler 需要记录每一步的耗时，参数健康检查需要扫一遍 NaN。`step()` 的入口会先跑 pre-hook，出口再跑 post-hook。因为是全局的，所以您不会在每个优化器实例里看到这份钩子表。

## differentiable 的开关

`torch/optim/optimizer.py:59` 定义了 `_use_grad_for_differentiable` 装饰器，它把整个 `step` 函数包起来：

```python
def _use_grad_for_differentiable(func):
    def _use_grad(*args, **kwargs):
        self = cast(Optimizer, args[0])
        prev_grad = torch.is_grad_enabled()
        try:
            torch.set_grad_enabled(self.defaults['differentiable'])
            ret = func(*args, **kwargs)
        finally:
            torch.set_grad_enabled(prev_grad)
        return ret
    return _use_grad
```

它做了一件事：在进入 `step()` 前，把全局 grad mode 切换到 `self.defaults['differentiable']`。默认 `False`，所以 `step()` 在 `no_grad` 下运行，不会在参数更新上构建计算图。如果用户显式 `differentiable=True`（例如要做超参数梯度），则保留梯度。

## 一次完整的 step 旅程

把上面这些拼起来，一次 `optimizer.step()` 的数据流是：

```mermaid
sequenceDiagram
    participant U as User
    participant O as Optimizer
    participant G as ParamGroup
    participant P as Param
    participant S as State
    U->>O: call step
    O->>G: iterate param groups
    G->>P: iterate params with gradient
    P->>S: load per param state
    S->>P: return exp_avg and exp_avg_sq
    P->>O: read grad tensor
    O->>P: write updated data in place
```

注意最后一步：参数的 `.data` 是被**原地**修改的。这也是为什么优化器管理的是 `Parameter` 对象而不是复制品——因为所有引用同一个 `Parameter` 的地方（比如 [Module](05_module.md) 的 `_parameters`、您手里的 `model.fc1.weight`、checkpoint 加载时用的 key）必须看到同一份数据。

## 设计取舍

**参数组 vs 单一配置。** 如果每个优化器只能接受一组 `(params, lr)`，那么迁移学习里“骨干网络用 1e-4、分类头用 1e-2”就得自己写两层循环，或者开两个优化器。参数组是“在一个优化器内部做多配置”的折中：牺牲一点类型安全（每个组是 `dict`，字段靠约定），换来组级配置的灵活组合。

**状态挂在参数上 vs 优化器上。** `self.state[p]` 用 `Parameter` 对象作 key。这意味着同一批参数不能同时被两个优化器管理——如果真这么做，两个优化器会各自懒初始化一套 `exp_avg`/`exp_avg_sq`，互相覆盖。PyTorch 没有在 `step()` 里加互斥检查，这是“文档不推荐、代码不阻止”的典型取舍。

**全局钩子 vs 实例钩子。** `_global_optimizer_pre_hooks` 是进程级的。如果同时跑两个训练循环，一个循环注册的 profiler 钩子会对另一个循环也生效。PyTorch 接受这个代价，因为它假设“一个进程通常只有一个主训练循环”。如果需要实例级钩子，应使用 `Optimizer.register_step_pre_hook` / `register_step_post_hook`。

**foreach/fused 的开销。** 默认策略下，Adam 在 CUDA 上会优先尝试 `foreach`（把多个张量的更新打包成一批 kernel），以减少 launch 次数。代价是峰值显存会比 for-loop 版本多出约“sizeof(params)”的中间张量。`fused` 更进一步，但它只支持浮点张量，且与 `differentiable=True` 互斥（`torch/optim/adam.py` 里显式抛异常）。

**`_RequiredParameter` 哨兵。** 用哨兵对象而不是 `None`，是因为 `None` 本身可能是合法值。代价是类型注解里必须允许 `_RequiredParameter` 和真实类型共存，稍微难看一点——但它换来了“必填参数缺失时立刻报错”这一行为。

## 面试视角

**Q1：`optimizer.step()` 到底做了什么？**

答案骨架：先遍历 `param_groups`，在每个组里用 `_init_group` 挑出有梯度的参数，并懒初始化每个参数的状态张量（比如 Adam 的 `exp_avg`/`exp_avg_sq`/`step`），然后把“参数、梯度、状态、超参数”四组列表喂给算法函数（如 `adam(...)`），算法函数原地更新参数值和状态值。

陷阱：不要把“计算梯度”混进来——那是 `loss.backward()` 的工作，`step()` 只消费梯度，不产生梯度。

**Q2：为什么 Adam 需要 `exp_avg` 和 `exp_avg_sq`，而 SGD 不需要？**

答案骨架：SGD 的更新量只依赖当前梯度，所以没有额外状态；Adam 是自适应优化器，它用一阶矩（梯度的 EMA）和二阶矩（梯度平方的 EMA）分别平滑方向和缩放步长，这两个 EMA 必须跨 step 保留，所以每个参数都要挂三到四个张量。SGD 也可以有 momentum，那也会引入状态，但 SGD 的核心更新不需要二阶矩。

陷阱：把“Adam 需要状态”等同于“Adam 支持 momentum”是常见误解——SGD 也支持 momentum，但本质区别是 Adam 需要二阶矩。

**Q3：`param_groups` 的设计解决了什么问题？**

答案骨架：它把“一组参数使用同一套超参数”变成可组合的单元，允许一个优化器同时管理多个学习率、多个 weight_decay 的组，典型场景是迁移学习、分层学习率、冻结部分层。如果不这么做，用户要么写多个优化器，要么自己遍历参数做条件判断。

陷阱：`param_groups` 的每个组是一个 dict，字段名没有 schema 校验，拼错 `lr` 会静默失败（或者走旧字段兼容路径），这是“灵活换来的代价”。

**Q4：`step()` 的全局 pre/post hook 什么时候用？**

答案骨架：全局钩子适合跨实例的横切逻辑：学习率调度器读取 `lr`、profiler 记录每步耗时、参数健康检查扫 NaN。如果逻辑只针对某个优化器实例，用实例级钩子更合适。全局钩子对进程里所有优化器生效，所以不要在里做重活，也别指望只影响一个优化器。

陷阱：在全局钩子里修改参数并期望“只影响一个训练循环”——实际会污染所有优化器。

**Q5：`foreach=True` 或 `fused=True` 什么时候会失败？**

答案骨架：`foreach` 要求所有参数类型一致、设备一致；`fused` 还额外要求参数是浮点张量，且与 `differentiable=True` 互斥。构造时抛 `ValueError`，或者 `step()` 时回退到 for-loop。在 CUDA 上 `foreach` 通常比 for-loop 快，但它多分配与参数等大的中间张量，显存吃紧时反而会 OOM。

陷阱：以为“打开 fused 一定更快”——它只支持特定 dtype 组合，且第一次 kernel 编译有开销。

## 收尾

到这里，您已经沿着一个训练循环走完了一圈：从 [Tensor](01_tensor.md) 的数据结构，到 [DispatchKeySet](02_dispatchkeyset.md) 的分发标签，到 [Dispatcher](03_dispatcher.md) 的总机、[DispatchStub](04_dispatchstub.md) 的后厨、[Module](05_module.md) 的积木、[Dataset](06_dataset.md) 的相册、[DataLoader](07_dataloader.md) 的传菜员、[Engine](08_engine.md) 的回头路，最后到这一章的教练。

但您可能已经注意到，`optimizer.step()` 里做得非常“单机”：它把参数更新限制在单个进程里。如果模型大到一张卡放不下，参数需要分片到多张卡，那每一步的梯度怎么跨卡同步？更新又怎么保证一致？这些问题是下一层世界——分布式训练——的入口。当您准备好时，可以从 [Tensor](01_tensor.md) 重新出发，把这一圈再走一遍。