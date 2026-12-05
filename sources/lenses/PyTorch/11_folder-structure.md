# 目录结构与分层 — PyTorch

> Lens：`ch17-folder-structure` · 模型 `deepseek-flash` · 2026-12-06
> 选读文件：15 个（cmake/Modules/README.md, cmake/Modules_CUDA_fix/README.md, cmake/bolt_profiles/README.md, tools/setup_helpers/__init__.py, android/pytorch_android/src/main/cpp/cmake_macros.h, cmake/Modules_CUDA_fix/upstream/README.md, torch/ao/quantization/backend_config/README.md, torch/ao/quantization/backend_config/__init__.py…）

## 1. Read the root: Deduce the layout pattern

{
  "folders": [
    {"name": ".agents", "role": "OTHER", "desc": "给 AI 编码助手使用的技能说明和操作手册。"},
    {"name": ".ci", "role": "BUILD", "desc": "持续集成脚本、Docker 镜像配方和各类构建流水线。"},
    {"name": ".claude", "role": "OTHER", "desc": "Claude 编码助手的钩子和可复用技能配置。"},
    {"name": ".ctags.d", "role": "CFG", "desc": "ctags 代码索引工具的配置片段。"},
    {"name": ".devcontainer", "role": "CFG", "desc": "开发容器的环境定义和启动脚本。"},
    {"name": ".github", "role": "CFG", "desc": "GitHub 的 issue 模板、actions、workflows 和仓库自动化配置。"},
    {"name": ".spin", "role": "CFG", "desc": "Spin 构建或开发工具的配置文件。"},
    {"name": ".vscode", "role": "CFG", "desc": "VS Code 编辑器的项目级设置。"},
    {"name": "android", "role": "OTHER", "desc": "Android 平台的 Gradle 工程、Java 封装和移动端示例代码。"},
    {"name": "aten", "role": "MODEL", "desc": "ATen 张量库的核心 C++ 实现和算子定义。"},
    {"name": "benchmarks", "role": "TEST", "desc": "性能基准、微基准和实验性测量脚本。"},
    {"name": "binaries", "role": "OTHER", "desc": "可执行程序和示例工具的源码入口。"},
    {"name": "c10", "role": "MODEL", "desc": "PyTorch 的底层 C++ 核心抽象、工具和跨平台基础库。"},
    {"name": "caffe2", "role": "MODEL", "desc": "遗留的 Caffe2 运行时、序列化和算子代码。"},
    {"name": "cmake", "role": "BUILD", "desc": "CMake 构建模块、依赖查找规则和打包配置。"},
    {"name": "docs", "role": "DOCS", "desc": "用户文档、教程、API 参考和文档站点的源文件。"}
  ],
  "pattern": "LAYER",
  "reasoning": "顶层文件夹按技术职责和子系统划分，例如核心库、构建、文档、基准和平台封装，而不是按产品功能命名。",
  "first_file": "README.md"
}

## 2. Open each folder: Contract or junk drawer?

下面按“先心脏、再构建配置、再开发工具、最后平台适配”走；仓库根目录的文件是总入口，不单独算文件夹卡片。

**torch/ — 心脏：用户直接 import 的那个包。**
- Purpose: 装着 PyTorch 的 Python 门面与高级功能；示例里的 `ao/quantization/backend_config` 把不同量化后端的规则写成配置，而不是散落的 `if/else`。
- Contract: 这是 Python 包/安装契约，不只是名字。`__init__.py` 让子目录可导入；`pyproject.toml` 的 `install-dir = "torch"` 和 CMake 安装规则要求 C++ 库落到 `torch/lib`、头文件落到 `torch/include`，否则 `import torch` 或扩展加载会出问题。
- Open first: `torch/ao/quantization/backend_config/README.md`。它用 fbgemm 示例解释“后端支持什么 dtype、怎么融合、怎么换参考模块”，新人从目录名猜不到量化后端是一张可配置的能力表。

离开用户直接 import 的 Python 包，下一站看把这些 C++/CUDA 代码真正装配起来的构建配置。

**cmake/ — 构建的配线间。**
- Purpose: 放自定义 CMake 模块、环境变量转发、CUDA 兼容补丁和 BOLT 优化配置；它决定找哪个库、开哪个加速后端、用什么编译/链接选项。
- Contract: 一半是工具契约，一半是团队约定。`Find<Package>.cmake` 是 CMake 的模块命名约定，根 `CMakeLists.txt` 通过 `include(cmake/...)` 明确引用；`cmake/` 这个目录名本身不会自动生效，得靠 `CMAKE_MODULE_PATH` 或显式 include。`bolt_profiles` 则是 `USE_LLVM_BOLT=ON` 时被构建读取的数据。
- Open first: `cmake/EnvVarForwarding.cmake`。根 `CMakeLists.txt` 说它是环境变量的参考表；先看它，就知道 `USE_CUDA`、`MAX_JOBS` 这类开关从哪来、哪些会变成 CMake cache 变量。

构建配置告诉你“怎么编”，接下来看开发者手动调用、把源码变成可编辑产物的脚本。

**tools/ — 开发者的工具箱。**
- Purpose: 放构建辅助、代码生成、nightly 安装、libtorch 构建、版本/依赖元数据等脚本；它不是运行时库，而是让开发和发布流程少踩坑的工具。
- Contract: 多数是团队标签，不是自动发现。脚本被 `CMakeLists.txt`、`pyproject.toml`、`Makefile` 或人显式调用；只有 `tools/setup_helpers/__init__.py` 这类文件让子目录成为 Python 包，遵守 Python 导入规则。`tools/metadata` 被 `pyproject.toml` 的动态元数据 provider 明确指向。
- Open first: `tools/setup_helpers/generate_code.py`。根 `CMakeLists.txt` 说它生成 autograd 和 Python 绑定源码；先看它能明白为什么 PyTorch 构建前要先“生成代码”，而不是直接编译。

通用构建和开发脚本之后，最后看一个具体平台：怎么把同一套 C++ 核心接到 Android 应用里。

**android/ — 手机端的适配层。**
- Purpose: 放 Android 绑定、JNI 和原生构建胶水；示例里的 `cmake_macros.h` 是编译期开关（如 `TRACE_ENABLED`）的落点，不是手机 UI 代码。
- Contract: 部分遵循 Android/Gradle 的工程约定：`src/main/cpp` 是 Android 模块放原生源码的常规位置，Gradle 的 externalNativeBuild 会按这个布局找 CMake 工程；`android/` 这个顶层名字是团队标签。`cmake_macros.h` 由 CMake 配置生成/填充，内容决定编译开关。
- Open first: `android/pytorch_android/src/main/cpp/cmake_macros.h`。它只有几行，却能看出这个目录的关键：平台构建会先注入宏，`#undef TRACE_ENABLED` 表示追踪默认关闭；新人从 `android/` 这个名字猜不到真正的入口是 C++ 编译配置。

## 3. Trace one ticket across every layer it touches

## 选的 ticket

**为 fbgemm 量化后端加入 dtype / 量化范围约束，并在 FX graph mode quantization 的 prepare 阶段生效。**  
用户或后端作者可以声明“这个 pattern 只支持 `quint8` 的 0..255、`qint8` 的 -128..127、scale 不能低于某个值”等限制；如果 QConfig 不满足，prepare 就跳过该 pattern，而不是继续插入 observer 后产出错误模型。

## 文件顺序：入口 → 处理 → 业务逻辑 → 数据 → 文档 → 测试

1. `torch/ao/quantization/backend_config/__init__.py` — **入口/公开 API**：导出 `DTypeConfig`、`DTypeWithConstraints`，让后端作者从稳定命名空间导入约束类型。
2. `torch/ao/quantization/backend_config/backend_config.py` — **API/数据模型**：定义 `DTypeWithConstraints` 的 quant/scale 上下界字段、校验逻辑和比较辅助函数。
3. `torch/ao/quantization/fx/prepare.py` — **业务逻辑**：匹配 pattern 时读取 QConfig 的 observer 参数，与 `DTypeConfig` 约束比较，不满足就跳过该 pattern。
4. `torch/ao/quantization/backend_config/fbgemm.py` — **后端数据**：在 fbgemm 对应 pattern 的 `DTypeConfig` 里填入 dtype、`quant_min`/`quant_max` 和 scale 下界。
5. `torch/ao/quantization/backend_config/README.md` — **文档/输出**：说明约束 API、匹配规则和“跳过而非报错”的行为。
6. `test/quantization/core/test_backend_config.py` — **单元测试**：验证约束对象构造、边界校验和 dtype 匹配。
7. `test/quantization/fx/test_quantize_fx.py` — **集成测试**：验证 in-range QConfig 正常量化、out-of-range QConfig 被跳过。

补充：`torch/ao/quantization/fx/convert.py` 和 `torch/ao/quantization/observer.py` 在本次 ticket 中只读复用——是否量化已经在 prepare 阶段决定，convert 继续使用现有 BackendConfig 映射即可。
