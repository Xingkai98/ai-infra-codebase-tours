# 基础设施与部署 — llama.cpp

> Lens：`ch15-infrastructure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（.github/workflows/build-openvino.yml, .github/workflows/ci-self-hosted-openvino.yml, .github/workflows/build-3rd-party.yml, .github/workflows/build-and-test-snapdragon.yml, .github/workflows/build-android.yml, .github/workflows/build-apple-daily.yml, .github/workflows/build-apple.yml, .github/workflows/build-cache.yml…）

## 1. Ask the LLM to map the five files, read two ways

输入实际包含 **24 个 GitHub Actions workflow 文件**，不是 5 个。先说结论：这是 `llama.cpp` 这类 C++ 推理引擎/CLI 的 CI 仓库，不是带 `docker-compose.yml` 或 Kubernetes 的线上服务仓库。因此：

- **(A) 运行平台本身的配置**：GitHub Actions 的 workflow、runner 标签、CI 容器、`env`、`secrets` 引用。
- **(B) 平台运行来“部署应用”的代码**：workflow 的 `run:` 里的 CMake / ctest / 容器命令；但它们只构建、测试、上传产物，**没有生产部署**。

| # | 问题 | 回答文件 | 最显眼计数 | Reading |
|---|---|---|---|---|
| 1 | 什么在跑？ | 无 `docker-compose.yml` / k8s / `Procfile` / systemd；最接近的是 `.github/workflows/*.yml` | 0 个常驻 service；24 个 workflow；约 42 个 job 定义；12 个 job 指定 `container:` | **(A)** 只有 CI 任务，不是线上服务 |
| 2 | 镜像 / 构建？ | `.github/workflows/*.yml` 的 `run:`；提供的文件里无 `Dockerfile` | 多后端 CMake 构建：CPU、CUDA、HIP、MUSA、SYCL、Vulkan、OpenCL、OpenVINO、Android、Apple、WASI/WASM 等；CI 借用 `nvidia/cuda:12.6.2-devel-ubuntu24.04`、`rocm/dev-ubuntu-22.04:6.3.4` 等外部镜像 | **(B)** 构建/测试命令，产出二进制和测试结果 |
| 3 | CI？ | `.github/workflows/*.yml` | 24 个 workflow；覆盖 20 多种平台/后端组合；`build-cann.yml` 没有 active job | **(A)** CI 平台配置；其中 `run:` 是 **(B)** 构建命令 |
| 4 | 部署？ | 无 | 0 个 deploy script / Terraform / Ansible / release job；只有 4 个 `actions/upload-artifact` 步骤 | **(B) 缺失**：只上传构建产物，不部署生产 |
| 5 | 配置与密钥？ | `.github/workflows/*.yml` 的 `env:` / `secrets.*` / `permissions:` | 常见 5 个 env：`GGML_NLOOP`、`GGML_N_THREADS`、`LLAMA_ARG_LOG_COLORS`、`LLAMA_ARG_LOG_PREFIX`、`LLAMA_ARG_LOG_TIMESTAMPS`；secrets 引用：`HF_TOKEN_CI`、`HF_TOKEN_CACHE_OUTPUT`、`QDC_API_KEY`、`github.token` | **(A)** CI 平台配置；无 `.env` 或 secrets manager 文件 |

**缺失说明**

- 没有 Compose / k8s / `Procfile` / systemd，说明这个仓库不负责跑常驻服务；它是被构建和测试的库/工具。
- 没有 `Dockerfile`，说明它不定义自己的运行时镜像；CI 直接用外部镜像做构建环境。
- 没有 deploy / Terraform / Ansible / release 发布逻辑，说明这些 workflow 只到“构建、测试、上传产物”；正式发版如果在别处，不在这批文件里。
- 没有 `.env`，密钥只在 `${{ secrets.* }}` 中出现，真实值在 GitHub 仓库或组织设置里。

**配置在哪里？**  
在 `.github/workflows/*.yml`。顶层看 `on`、`env`、`permissions`、`concurrency`；每个 job 看 `runs-on`、`container`、`strategy.matrix`、`steps`。密钥只写引用，不写明文。

**部署逻辑在哪里跑？**  
这批文件里没有部署逻辑。构建/测试逻辑跑在 GitHub-hosted runner（如 `ubuntu-26.04`、`windows-2025`、`macos-latest`）或 self-hosted runner（如 `[self-hosted, Linux, Intel, OpenVINO]`、`[self-hosted, Linux, gb10]`）上，部分 job 在 `container:` 指定的镜像内执行。Android、Snapdragon、Apple xcframework 等会通过 `actions/upload-artifact` 上传产物，但没有生产部署或发布步骤。

## 2. Open each of the five files, in boot order

**1（运行什么）：`.github/workflows/build-and-test-snapdragon.yml` 定义 3 个 job，构建并远程测试 Snapdragon 产物。**
仓库里没有 `docker-compose.yml`、k8s manifest 或 `Procfile` 那种常驻服务定义，最接近“现在跑什么”的是一组 GitHub Actions job。三个 job 是 `android-ndk-snapdragon`、`linux-iot-snapdragon` 和 `test-snapdragon-qdc`，分别做 Android 构建、Linux IoT 构建，以及 Qualcomm 设备云测试（L35、L69、L103）。测试矩阵只有 `SM8850`、`QCS9075M` 两个设备，说明团队把“能在真实终端侧跑”当成 CI 的验收线（L111）。这告诉读者：这是 llama.cpp/ggml 的多后端基础设施仓库，不是常驻 Web 服务。

**2（镜像/构建）：`.github/workflows/build-cuda-ubuntu.yml` 用 3 个容器镜像分别编译 CUDA、HIP、MUSA 产物。**
第二个问题从“跑哪些 job”转到“每个二进制在哪个镜像里编出来”：这个工作流不是 Dockerfile，而是把构建环境直接钉在容器镜像里。`cuda` job 用 `nvidia/cuda:12.6.2-devel-ubuntu24.04`，`hip` job 用 `rocm/dev-ubuntu-22.04:6.3.4`，`musa` job 用 `registry.mthreads.com/.../musa_sdk:5.2.0-devel-ubuntu22.04-s5000`（L45、L101、L152）。实际构建命令是 CMake，例如 CUDA 分支用 `-DGGML_CUDA=ON` 并执行 `cmake --build build`（L77-L85）。这体现团队用“供应商镜像 + CMake 开关”隔离不同 GPU 后端，而不是维护很多 Dockerfile。

**3（构建与发布）：`.github/workflows/build-android.yml` 有 3 个 job，并把 1 个 Android CPU 产物上传成 artifact。**
编译成功之后要问“谁能拿到产物”：这里 CI 负责构建和上传 artifact，但没有看到 registry push 或 release 发布。三个 job 是 `default`、`ndk`、`arm64`（L39、L66、L104）；其中 `ndk` job 在 `ghcr.io/snapdragon-toolchain/arm64-android:v0.3` 容器里用 CMake 构建并安装到 `pkg-adb/llama.cpp`（L69、L93-L95）。上传名是 `llama-cpp-android-arm64-cpu`，路径是 `pkg-adb/llama.cpp`（L97-L102）。这说明当前仓库的“发布”还停留在 CI artifact 层，适合测试和下游客端取用，不是生产部署发布。

**4（部署时跑什么）：没有 deploy 文件；最接近的是 `test-snapdragon-qdc` 远程测试，不是部署。**
artifact 上传之后本来该有“怎么上线/回滚”，但材料里没有 `deploy.sh`、Terraform、Ansible 或 release 发布 job。唯一像“对真实环境执行”的是 QDC job：它 `needs` 两个构建 job，然后下载 artifact，再用 `scripts/snapdragon/qdc/run_qdc_jobs.py` 在 `SM8850`/`QCS9075M` 上跑测试（L103-L105、L153）。它需要 `QDC_API_KEY` secret 才会执行（L146-L151）。所以这个仓库不负责生产部署；部署和回滚逻辑要么在别的仓库，要么就是人工/外部流程。

**5（靠什么粘合）：`ci-self-hosted-openvino.yml` 用 1 个 secret 和 6 个 env 项控制 CI。**
最后，这些 job 靠什么拿到版本、日志开关和外部 token？答案是 GitHub Actions 的 `env:` 和 `secrets`，不是 `.env` 文件或 secrets manager。`ci-self-hosted-openvino.yml` 顶部有 `HF_TOKEN: ${{ secrets.HF_TOKEN_CI }}`，再加 `GGML_NLOOP`、`GGML_N_THREADS`、`LLAMA_ARG_LOG_*` 等 5 个环境变量（L41-L48）。OpenVINO 版本则被硬编码在 job env 里：`OPENVINO_VERSION_MAJOR` 和 `OPENVINO_VERSION_FULL`（`build-openvino.yml` L51-L54）；Snapdragon 测试用 `QDC_API_KEY`（`build-and-test-snapdragon.yml` L146-L148）。这告诉读者团队用 CI 变量保证可重复构建，用 secret 接外部模型缓存和设备云，配置边界清楚但散在各工作流里。

## 3. Trace one git push through eight deploy stages

先说明：给出的文件全是 `.github/workflows/build-*.yml`，没有生产部署脚本、Compose、Dockerfile 或 registry push 步骤；因此不存在真正的“新版本接流量、旧实例停止”链路。下面选最接近发布的一次交付作为代表：`CI (android)` 的 NDK job 把 Android arm64 产物上传为 GitHub Actions Artifact。

- **Hop 1（触发 CI）**：用户还看不到新版本；这次推送只决定“是否开始交付”。`on.push.branches: [master]` 且 `paths` 命中 `.github/workflows/build-android.yml` 等文件时，GitHub 创建 `CI (android)` workflow run（`.github/workflows/build-android.yml:5-15`），touches CI。`concurrency.cancel-in-progress: true` 会取消被新推送取代的旧 run（`:27-29`），但这不是下线线上旧版本。

- **Hop 2（分配 runner 与容器）**：上一跳只排队，这一跳把工作交给干净执行环境；对用户而言编译尚未开始，但可复现环境已确定。`ndk` job 调度到 `ubuntu-26.04`，并用 `container.image: ghcr.io/snapdragon-toolchain/arm64-android:v0.3` 启动容器（`.github/workflows/build-android.yml:66-69`），touches what-runs/image。

- **Hop 3（取源码）**：环境就绪后，职责变成把要发布的代码放进工作区；用户仍看不到产物。`actions/checkout@v6` 拉取仓库，配置 `fetch-depth: 0`、`lfs: false`（`.github/workflows/build-android.yml:79-83`），touches config/CI。

- **Hop 4（装编译依赖）**：源码到位后，这一跳补齐容器内缺少的编译工具；对最终产物可用性而言，它保证后续命令不会因环境缺包失败。`apt-get update && apt-get install -y build-essential`（`.github/workflows/build-android.yml:85-88`），touches what-runs/config。

- **Hop 5（CMake 配置）**：依赖装好后，职责从“准备机器”转为“确定 Android 构建参数”；产品层面开始决定产物针对哪种 ABI 和 CPU 能力。`cmake -D ANDROID_ABI=arm64-v8a -D ANDROID_PLATFORM=android-31 -D CMAKE_TOOLCHAIN_FILE=${ANDROID_NDK_ROOT}/build/cmake/android.toolchain.cmake -G Ninja ... -B build`（`.github/workflows/build-android.yml:90-93`），touches config。

- **Hop 6（编译）**：配置完成后，这一跳真正把 C/C++ 源码变成可运行二进制；这是用户最终下载内容的核心。`cmake --build build`（`.github/workflows/build-android.yml:90-94`），touches what-runs。

- **Hop 7（安装/打包到 prefix）**：编译成功后，职责转为把 `build` 目录里的产物整理成可交付目录；用户拿到的是干净包，而不是中间文件。`cmake --install build --prefix pkg-adb/llama.cpp`（`.github/workflows/build-android.yml:95`），touches deploy。

- **Hop 8（上传 artifact，发布完成；旧版未由本代码退休）**：打包完成后，这一跳把新版本放到 GitHub Actions Artifact 供下游下载；对产品而言，“新版本可用”等价于该 run 的 artifact 可获取。`actions/upload-artifact@v6`，`name: llama-cpp-android-arm64-cpu`，`path: pkg-adb/llama.cpp`（`.github/workflows/build-android.yml:97-102`），touches deploy。代码里没有 registry push、健康检查或旧 artifact 删除；旧版本只会在 GitHub 保留期到期后由平台清理，不是这次 deploy 主动“退休”。

这段追踪暴露的是：该仓库把 CI 当成交付边界，产物通过 GitHub Actions Artifact 交给下游，而不是通过镜像仓库和编排系统发布到服务器。所谓“新版本上线”实际是某次 workflow run 的 artifact 可下载，“旧版本退休”依赖平台保留策略而非 deploy 代码。若要真正生产部署，还缺少 registry、部署脚本、健康检查、流量切换和旧实例停止这些环节。
