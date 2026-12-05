# 基础设施与部署 — DeepInfer

> Lens：`ch15-infrastructure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（build.sh, scripts/build.sh, scripts/build_vendor.sh, Makefile, deepinfer/environ.py, doc/inference_deployment_qa.md, scripts/format_csrc.sh, scripts/gen_stub.sh…）

## 1. Ask the LLM to map the five files, read two ways

一句话：这个仓库不是一套 `docker compose up` 就能上线的服务，而是一台需要自己编译、自己接生产外围系统的推理引擎。仓库把“怎么把 DeepInfer 装起来、用哪些环境变量调它”写得很清楚；但“怎么把某个应用发布到生产集群”基本没有。`README.md` 也明确说，完整推理服务所需的 KV cache、VE/Prefill/Decode 拆分、负载均衡不包含在本发布里。

## 两种读法

### (A) 跑平台自身的配置与构建代码

这侧是“怎么把 DeepInfer 这台机器装起来”：

- `build.sh`：总入口。必须设 `DEEPINFER_ACCELERATOR=nvidia|ascend`，安装对应 `requirements-*.txt`，NVIDIA 下额外把 NCCL 固定到 `2.32.3`，然后编 vendored 依赖和 DeepInfer 本体。
- `scripts/build.sh`：真正编译 Python 扩展，把 `.so` 链到 `deepinfer/_so/<platform>/`，再 `compileall`。
- `scripts/build_vendor.sh`：初始化 git submodule，编译 4 个 vendored 包：`DeepSelect`、`FlashMLA`、`DeepEP`、`DeepGEMM`，产出 wheel 后本地安装。
- `setup.py`：定义 `deepinfer._C` C++ 扩展，按平台选 `CUDAExtension` 或 `NpuExtension`。
- `Makefile`：7 个便捷目标：`build-nvidia`、`build-ascend`、`vendor-nvidia`、`vendor-ascend`、`clean`、`stubgen`、`format`。它是人工入口，不是 CI。
- `requirements.txt` / `requirements-dev.txt` / `requirements-nvidia.txt` / `requirements-ascend.txt`：运行时、开发、NVIDIA、Ascend 依赖分层。
- `pyproject.toml`：Python 3.12、setuptools 构建后端、pytest marker、ruff 配置。
- `deepinfer/environ.py`：运行时配置的“注册表”，集中声明 59 个 `DEEPINFER_*` 环境变量，第一次访问时解析并缓存。
- `scripts/format_csrc.sh`、`scripts/gen_stub.sh`、`CONTRIBUTING.md`：开发卫生和类型 stub，不是部署。
- `doc/inference_deployment_qa.md`：描述生产架构，比如 E/P/D + 存储、EP/DP 规模、3FS、EPLB；但它只是文档，不是可执行编排。

### (B) 平台跑起来后“部署应用”的代码

这侧要泼冷水：**没有生产应用部署链路。**  
没有 Compose、Kubernetes、Procfile、systemd、Terraform、Ansible、发布脚本。`eval/*/run.sh` 只是评测，不是上线。

最接近 B 的是运行时构件，不是部署编排：

- `deepinfer/model_executor/models/v4_modules/builder.py`：`V41Builder` 按 HF 配置组装 V4.1 模型、MoE block、MTP/DFlash head。它是“平台运行时怎么建模型”，不是“怎么发布服务”。
- `deepinfer/structure_output/so_matcher_builder.py`：`SOMatcherBuilder` 用线程池异步编译 XGrammar matcher，属于请求时运行时逻辑。
- `eval/aime/run.sh`、`eval/gpqa/run.sh`、`eval/hle/run.sh`：3 个评测脚本，调用 `eval/run_eval.py` 和 `eval/score.py`，不是生产部署。

## 五问映射

| # | 问题 | 回答文件 | 最显眼的计数 / 结论 | 阅读 |
|---|---|---|---|---|
| 1 | 运行哪些服务/进程？ | `README.md`、`doc/inference_deployment_qa.md`；无 Compose/K8s/Procfile/systemd | 文档描述 4 类逻辑角色：VE / Prefill / Decode / Storage；可执行服务清单 **0**；离线入口 1 个；评测脚本 3 个 | (A) 只是运行说明，不是服务编排 |
| 2 | 镜像/构建？ | `build.sh`、`scripts/build.sh`、`scripts/build_vendor.sh`、`setup.py`、`Makefile`、`requirements-*.txt`、`pyproject.toml` | 2 个加速器平台；4 个 vendored 包；1 个 C++ 扩展 `deepinfer._C`；3 个 requirements 层级；Dockerfile **0** | (A) 构建的是 Python 环境 + `.so` + wheel，不是容器镜像 |
| 3 | CI？ | 无 CI 文件；`Makefile`、`CONTRIBUTING.md` 是手动替代 | CI workflow **0**；Make 目标 7 个；测试命令 3 组：`ci`、`ci_npu`、全量 pytest | (A) 缺失意味着自动构建/测试/发布无法从仓库确认，只能手工或外部 CI |
| 4 | 部署/发布？ | 无 deploy 脚本、Terraform、Ansible；`eval/*/run.sh` 只是评测 | 生产部署脚本 **0**；评测脚本 3 个 | (B) 缺；仓库没有“把应用发到生产”的执行器 |
| 5 | 配置与密钥？ | `deepinfer/environ.py`、`requirements-*.txt`、`README.md`、`eval/*/run.sh` 注释、`.gitignore` | 集中运行时环境变量 **59** 个；仓库内 secret 文件 **0**；评测 judge 相关 env 名 3 个：`EVAL_JUDGE_BASE_URL`、`EVAL_JUDGE_API_KEY`、`EVAL_JUDGE_MODEL` | (A) 配置在代码定义的环境变量表里，密钥靠外部注入 |

## 缺失清单及含义

- **无 Compose / K8s / systemd**：这不是托管服务；要上线得自己写编排。
- **无 Dockerfile**：没有现成容器镜像；要么自己写 Dockerfile，要么直接在 Python 3.12 虚拟环境里按 `build.sh` 编译。
- **无 CI 配置**：不能从仓库确认自动构建、自动测试、自动发布；`Makefile` 和 `CONTRIBUTING.md` 只是人工入口。
- **无生产 deploy 脚本**：没有发布链路；`eval/*/run.sh` 是跑 benchmark 和评分，不是部署。
- **无 secrets manager、无 `.env` 提交**：`.gitignore` 忽略 `.env`，评测 judge 的 API key 只作为外部环境变量使用。

## 两个读者真正关心的问题

**配置在哪？**  
不在一个 `.env` 或 YAML 里。构建期配置是 shell 环境变量，核心是 `DEEPINFER_ACCELERATOR=nvidia|ascend`；运行期配置集中在 `deepinfer/environ.py`，实际值从进程环境读取。依赖版本在 `requirements-*.txt`；模型路径在 `README.md` 里用 `DEEPINFER_HF_MODEL_DIR` 说明。密钥不落库，评测时由外部环境提供。

**部署逻辑在哪跑？**  
仓库内没有“部署执行器”。构建逻辑在 `build.sh` / `scripts/build.sh` / `scripts/build_vendor.sh`，由你在自己的 shell 或外部 CI 里执行；运行入口是 `README.md` 里的 `python examples/offline_inference.py`，评测入口是 3 个 `eval/*/run.sh`。生产发布、集群编排、KV cache 系统、E/P/D 拆分和负载均衡，都需要仓库外的系统补上。

## 2. Open each of the five files, in boot order

**1（当前运行什么）：`README.md` 显示 0 个服务定义、1 条离线推理入口。** 对使用者来说，这个仓库现在交付的是可编译、可离线跑的推理框架，而不是一套能直接上线的微服务；输入里也没有 Compose、k8s 或 Procfile。`README.md:65-72` 给出的运行入口只有 `python examples/offline_inference.py`，而 `README.md:38-42` 明确说完整服务还需要 KV cache、VE/Prefill/Decode 拆解和 DP 负载均衡，这些不在本仓库里。构建产物本身是 `deepinfer._C` 原生扩展，`setup.py:41-42` 和 `setup.py:59-60` 分别定义了 Ascend 与 NVIDIA 两种编译目标。由此判断：团队开源了推理引擎能力，但把在线服务的调度、缓存和部署面留在了仓库外。

**2（镜像/构建）：`build.sh` 用 1 个 `DEEPINFER_ACCELERATOR` 分流 2 个平台、串起 3 段构建。** 构建问题由 `build.sh` 接管：它要求 `DEEPINFER_ACCELERATOR` 只能是 `nvidia` 或 `ascend`（`build.sh:5-11`），再安装对应的 `requirements-${DEEPINFER_ACCELERATOR}.txt`（`build.sh:14`）。NVIDIA 路径额外把 `nvidia-nccl-cu13` 钉到 `2.32.3`（`build.sh:16-18`），随后调用 `scripts/build_vendor.sh` 和 `scripts/build.sh build`（`build.sh:22-25`）。`scripts/build_vendor.sh` 每个平台编译 4 个随仓库源码一起构建的算子包（`scripts/build_vendor.sh:10-16`），`scripts/build.sh` 用 `python setup.py build` 生成 `.so` 并链接到 `deepinfer/_so`（`scripts/build.sh:18-28`）。`setup.py` 最终在 `NpuExtension` 与 `CUDAExtension` 之间二选一（`setup.py:38-70`），所以这里没有 Dockerfile，构建脚本本身就是“镜像配方”。

**3（构建并发布）：`Makefile` 有 7 个本地目标，0 个 CI/publish 配置。** 构建问题之后是发布问题：`Makefile` 只是本地开发快捷方式，不是 CI 流水线。它列了 7 个 `.PHONY` 目标（`Makefile:1`），其中 `build-nvidia`、`build-ascend`、`vendor-nvidia`、`vendor-ascend` 都只是调用前面的脚本（`Makefile:3-21`），`clean`、`stubgen`、`format` 也不 push 镜像或发 PyPI（`Makefile:23-34`）。输入里没有 `.github/workflows`、`.gitlab-ci.yml`、registry 登录或版本 tag 逻辑；`pyproject.toml:9-11` 只有 `name = "deepinfer"` 和 `version = "0.1.0"` 的包元数据。这个缺口意味着发布大概率在仓库外的人工流程或内部 CI 完成，开源仓库本身不保证“构建即可发布”。

**4（部署时跑什么）：`eval/aime/run.sh` 只有 2 步离线评测，0 个发布/回滚动作。** 部署问题由 `eval/aime/run.sh` 这类脚本部分回答：它们是评测作业，不是上线脚本。`eval/aime/run.sh:8-14` 用 `MODEL`、`EP`、`N_SAMPLE`、`REASONING_EFFORT` 组织一次评测，`eval/aime/run.sh:18-21` 跑 `eval/run_eval.py`，`eval/aime/run.sh:24-27` 再跑 `eval/score.py`；`eval/gpqa/run.sh` 和 `eval/hle/run.sh` 是同构的。这里没有滚动升级、健康检查、回滚或 Terraform/Ansible，也看不到“把新版本推到哪里”的动作。结合 `README.md:38-42` 的未开源组件清单，可以推断：生产部署由外部基础设施接管，本仓库只负责构建推理引擎和跑离线验证。

**5（配置与密钥）：`deepinfer/environ.py` 集中了 59 个 `DEEPINFER_*` 环境变量，0 个密钥管理器。** 配置问题由 `deepinfer/environ.py` 接管：它把运行期开关集中成环境变量，而不是散落在代码里。`envs` 类里定义了 59 个 `DEEPINFER_*` 变量（`deepinfer/environ.py:104-220`），包括平台选择 `DEEPINFER_ACCELERATOR`（`deepinfer/environ.py:108`）、通信 `DEEPINFER_NCCL_NUM_SMS` 与 `DEEPINFER_GLOO_TIMEOUT`（`deepinfer/environ.py:116-118`）、投机解码 `DEEPINFER_USE_NEXTN_DECODE`（`deepinfer/environ.py:137`）和批不变性 `DEEPINFER_BATCH_INVARIANT`（`deepinfer/environ.py:207`）。取值通过 `os.getenv(self.name)` 在首次访问时解析并缓存（`deepinfer/environ.py:57-63`），还提供 `rearm()`/`rearm_all()` 重新加载（`deepinfer/environ.py:223-231`），说明团队希望同一份二进制靠 env 调优和复现。这里没有 `.env` 加载器或 secrets manager；评测脚本只在注释里要求外部提供 `EVAL_JUDGE_API_KEY` 等变量（`eval/aime/run.sh:24`），所以密钥管理是仓库外的责任。

## 3. Trace one git push through eight deploy stages

先说明边界：给出的文件里没有 `Dockerfile`、Compose、CI workflow、K8s manifest 或真正的 deploy 脚本。因此这个仓库没有可从 `git push` 追到线上流量的生产部署；下面选 README 里最常见的 NVIDIA 源码构建作为“代表性部署”，它实际是原地替换运行时。

- **Hop 1（触发与平台预检）**: 用户/运维先决定“现在换掉正在跑的推理运行时”，但入口不是 webhook，而是仓库根目录的手工命令。`export DEEPINFER_ACCELERATOR=nvidia` 后执行 `./build.sh`（`README.md:61-62`），脚本随即用 `case "${DEEPINFER_ACCELERATOR:-}"` 只放行 `nvidia|ascend`，否则 `exit 1`（`build.sh:5`），touches deploy/config。

- **Hop 2（安装运行时依赖）**: 上一跳只确认平台合法；这一跳新增的职责是把 Python 依赖钉到可编译、可跑的版本，避免用户拿到一个缺 `torch` 或 `flash-attn` 的半成品。`pip install -r "requirements-${DEEPINFER_ACCELERATOR}.txt"`（`build.sh:14`）在 NVIDIA 下会解析到 `torch==2.13.0+cu132`（`requirements-nvidia.txt:3`）和 `flash-attn-4==4.0.0b34`（`requirements-nvidia.txt:5`），touches config。

- **Hop 3（固定 NCCL 版本）**: 依赖装好后，这一跳新增的职责是锁住多卡集合通信库，避免 NCCL 行为漂移让同一份代码在多卡机器上表现不一致。`pip install --no-deps --force-reinstall nvidia-nccl-cu13==2.32.3`（`build.sh:18`），touches config。

- **Hop 4（拉取 vendored kernel 源码）**: 现在进入“代码到二进制”的构建链；这一跳把可复现的 kernel 源码拉齐。`bash ./scripts/build_vendor.sh`（`build.sh:22`）先执行 `git -C "${REPO_ROOT}" submodule update --init`（`scripts/build_vendor.sh:28`），touches image。

- **Hop 5（编译 vendored operator wheels）**: 源码到位后，这一跳新增的职责是把 `DeepSelect`、`FlashMLA`、`DeepEP`、`DeepGEMM` 编成可安装的 wheel，而不是让运行时临时编译。`env "${envs[@]}" python setup.py bdist_wheel --dist-dir "${WHEEL_DIR}"`（`scripts/build_vendor.sh:48`），touches image。

- **Hop 6（安装 vendored operator wheels）**: 编译产物需要进入当前 Python 环境，这一跳新增的职责是让后续 DeepInfer 扩展链接/导入到这些 kernel。`python -m pip install --no-deps --no-index --find-links "${WHEEL_DIR}" "${INSTALL[@]}"`（`scripts/build_vendor.sh:53`），touches image。

- **Hop 7（编译 DeepInfer C++/CUDA 扩展）**: 轮到框架自己的桥接层；这一跳把 Python 包和 GPU kernel 连起来，用户最终调用的 `deepinfer._C` 在这里生成。`python setup.py build --build-base "$BUILD_BASE"`（`scripts/build.sh:18`），扩展由 `CUDAExtension(name="deepinfer._C", ...)`（`setup.py:59`）定义，并通过 `ext_modules=[deepinfer_extension]` 注册（`setup.py:89`），touches image。

- **Hop 8（链接新 `.so` 并刷新字节码）**: 最后一跳新增的职责是让 Python import 指向新编译的 `.so`；这是本仓库里最接近“切流”的动作。`ln -fs ... "$SO_DST/"` 覆盖 `deepinfer/_so/<platform>` 下的符号链接（`scripts/build.sh:25`），随后 `python -m compileall deepinfer -j "$MAX_JOBS" -q` 刷新字节码（`scripts/build.sh:29`），touches deploy。旧进程不会被停止，只有下一次启动新进程时才会 import 新链接；旧 `.so` 文件本身也没有被清理。

这条 trace 暴露的是：DeepInfer 仓库交付的是“本地构建脚本”，不是“生产部署系统”。它把依赖、vendored kernel、C++/CUDA 扩展和符号链接串成可重复的源码构建，但没有镜像、注册表、健康检查、流量切换或旧进程回收；第 8 跳只是下一次进程启动时的原地替换。若要做到真正的“新版本 live、旧版本 retired”，必须外接 CI/CD 和编排层，而那部分不在爬到的仓库里。
