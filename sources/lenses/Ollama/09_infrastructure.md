# 基础设施与部署 — Ollama

> Lens：`ch15-infrastructure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（scripts/build_docker.sh, scripts/build_darwin.sh, scripts/build_linux.sh, scripts/env.sh, scripts/push_docker.sh, .github/scripts/prepare_mlx_darwin.sh, .github/workflows/latest.yaml, .github/workflows/release.yaml…）

## 1. Ask the LLM to map the five files, read two ways

# Ollama 基础设施地图：五问，两读

先说结论：这个仓库的“部署”不是把服务推到云上，而是把 **Ollama 平台本身**做成二进制和容器镜像，发到 GitHub Release / Docker Hub，用户自己下载运行。所以读法 **(A) 平台自身** 很完整；读法 **(B) 平台替用户部署 app** 是空的。

> 输入里的 `Dockerfile` 和 `release.yaml` 末尾被截断，下面的计数按可见内容算。

| # | 问题 | 回答文件 | 最显著计数 | 读法 |
|---|---|---|---|---|
| 1 | 什么在跑？ | `Dockerfile`（最终镜像阶段）、`scripts/build_docker.sh` | 0 个 Compose/k8s 服务；1 个镜像仓库 `ollama/ollama`；7 种后端变体（`cpu`、`cuda_v12`、`cuda_v13`、`rocm_v7_2`、`vulkan`、`cuda_jetpack6`、`mlx`）× 2 个架构 | **(A)** 平台自身 |
| 2 | 镜像/构建？ | `Dockerfile`；`scripts/build_docker.sh`、`build_linux.sh`、`build_darwin.sh`、`push_docker.sh`；`CMakeLists.txt`、`CMakePresets.json` | 约 32 个 `FROM` 阶段；4 个构建/推送脚本；2 个 CMake configure preset | **(A)** 平台自身 |
| 3 | CI？ | `.github/workflows/` 下 7 个 workflow；`.github/scripts/prepare_mlx_darwin.sh` | 7 个 workflow + 1 个 helper；release 可见 2 个构建 job（darwin、windows）；Windows 7 个 preset；Linux payload 9 个组合 | **(A)** 平台自身 |
| 4 | 部署？ | `scripts/push_docker.sh`；`.github/workflows/latest.yaml`、`release.yaml`、`test-install.yaml` | 0 个 Terraform/Ansible/k8s/deploy.sh；1 个 push 脚本；1 个 latest 标记 job；4 类发布制品（`.tgz`、`.tar.zst`、`.zip`、`.dmg`） | **(A)** 平台自身 |
| 5 | 配置与密钥？ | `scripts/env.sh`；workflow 的 `env:`；GitHub `release` environment；`.dockerignore` | 6 个核心环境变量；13 个透传 build args；8 个 secret/var 引用；1 个受保护 environment；10 条 dockerignore | **(A)** 平台自身 |
| — | 平台替用户部署 app？ | 无 | 0 个部署编排文件 | **(B)** 为空 |

## 关键缺席，以及它意味着什么

- **没有 Compose / k8s / systemd / Procfile**：这不是“一台服务器上跑几个服务”的仓库。交付单位是单二进制或单容器，用户在自己的机器上运行，仓库不负责多服务编排。
- **没有 Terraform / Ansible / Helm / deploy.sh**：没有“把新版本推到生产服务器”的步骤。这里的“部署”等于**发布制品**：上传 GitHub Release、推 Docker 镜像。
- **(B) 为空**：没有平台替用户创建服务器、配置网络、部署应用的代码。Ollama 是用户自托管的软件，发布流程只负责把平台本身做出来。
- 输入里还混进了 `cmd/decide.go`、`create/qwen35_decision.go`、`decision/autotrust_decision_test.go` 等 Go 文件。它们是产品运行时和测试（CLI 的决策模型、模型导入量化策略），**不是基础设施**。如果一定要把“模型”当作被部署的 app，`create/` 是导入/量化逻辑，`cmd/decide.go` 是运行模型的 CLI；但它们不创建服务器、不配置网络、不发布版本，所以不占 (B) 的部署格。

## 配置住哪？

- **构建时配置中心是 `scripts/env.sh`**。它被各个 `build*.sh` source，统一设置：
  - `VERSION`：从 `git describe` 生成；
  - `GOFLAGS`：把版本号和 `server.mode=release` 编进 Go 二进制；
  - `PLATFORM`：默认 `linux/arm64,linux/amd64`；
  - `DOCKER_ORG`、`FINAL_IMAGE_REPO`；
  - `OLLAMA_COMMON_BUILD_ARGS`：转发 13 个可选 build args，例如 `CUDA12VERSION`、`ROCMVERSION`、`VULKANVERSION`、`APT_MIRROR`、`OLLAMA_MLX_BUILD_JOBS`。
- **CI 时配置在 workflow 的 `env:` 和 matrix 里**：例如 `CGO_CFLAGS`、`CGO_CXXFLAGS`、`GOFLAGS`、`VERSION`，以及 Windows 的 7 个 preset。
- **密钥不在仓库里**，在 GitHub 的 `release` environment 中注入：`DOCKER_USER`、`DOCKER_ACCESS_TOKEN`、`APPLE_IDENTITY`、`APPLE_ID`、`APPLE_PASSWORD`、`APPLE_TEAM_ID`、`MACOS_SIGNING_KEY`、`MACOS_SIGNING_KEY_PASSWORD`，共 8 个 secret/var 引用。
- `.dockerignore` 排除 10 项，包括 `.env`、`dist`、`build`、`.cache`、`app`、`macapp`，避免把本地状态和密钥打进镜像。
- `.golangci.yaml` 启用 16 个 linter、2 个 formatter；这是代码质量门禁，不是部署配置。

## 部署逻辑在哪跑？

**不在服务器上，在 GitHub Actions 的 runner 上；产物去 GitHub Release 和 Docker Hub。**

```text
tag v* ──> release.yaml ──> GitHub Actions runners
                          ├─ macOS: build_darwin.sh ──> .dmg / .zip / .tgz
                          ├─ Linux: Dockerfile targets ──> .tar.zst
                          └─ Windows: CUDA / ROCm / Vulkan / MLX presets ──> payloads
                                      │
                                      └─> GitHub Release

push_docker.sh / latest.yaml ──> Docker Hub
                                 ollama/ollama:VERSION
                                 ollama/ollama:latest
```

几个具体入口：

- `release.yaml` 在 push `v*` tag 时触发；`setup-environment` 先算出 `VERSION` 和 `GOFLAGS`，然后 `darwin-build` 在 macOS runner 上跑 `build_darwin.sh`，做签名、公证、打包；Windows job 按 7 个 preset 安装 CUDA/ROCm/Vulkan 并构建 payload。
- `scripts/push_docker.sh` 负责把 `ollama/ollama` 和版本 tag 推到 Docker Hub。
- `latest.yaml` 在 GitHub Release 发布后运行，调用 `scripts/tag_latest.sh` 把版本镜像提升为 `latest`。`tag_latest.sh` 未在输入中，但入口很清楚。
- `test-install.yaml` 在 PR 改到 `scripts/install.sh` 时，在 Ubuntu 和 macOS 上跑一遍安装脚本，确认 `ollama --version` 能出来。这是最接近“部署到用户机器”的检查，但它是**用户主动安装**，不是服务端部署。`scripts/install.sh` 也未在输入中，只看到它的测试入口。

## 一句话地图

```text
(A) 平台自身
  Dockerfile ──> build_*.sh ──> GitHub Actions ──> GitHub Release / Docker Hub
  配置：scripts/env.sh + workflow env + release environment secrets

(B) 平台替用户部署 app
  （空）
```

如果要继续挖，优先看两个被引用但未提供的脚本：`scripts/tag_latest.sh`（发布提升）和 `scripts/install.sh`（用户安装）。它们分别对应“发布之后怎么变成 latest”和“用户怎么把平台装到自己机器上”。

## 2. Open each of the five files, in boot order

**1（What runs）：没有 `docker-compose.yml` / k8s / `Procfile`；`Dockerfile` 只组装 1 个 `/bin/ollama` 和 5 类原生 payload。**  
这不是一个多服务 web 仓库。`Dockerfile` 的 `publish-go` 阶段把 Go 主程序放到 `/bin/ollama`，后面的 assembly 阶段把 `llama-server` 的 CPU、CUDA 12、CUDA 13、Vulkan、MLX payload 放进 `/lib/ollama`（`Dockerfile:256-258`，`Dockerfile:264-286`）。但最终 `FROM ${TARGETARCH}-a` 在截断处结束，看不到 `CMD` 或 `ENTRYPOINT`；因此这些文件能证明“产物是什么”，不能证明“容器启动命令是什么”。缺少 Compose/k8s 说明部署编排不在仓库里，用户拿镜像或安装包自行运行。

**2（Image/build）：`Dockerfile` 加 3 个构建脚本覆盖 2 个架构和至少 6 种加速后端。**  
`Dockerfile` 是多阶段构建：先按 `amd64`/`arm64` 建 base，再分别准备 `cpu-deps`、`cuda-12-deps`、`cuda-13-deps`、`rocm-7-deps`、`vulkan-deps`、`jetpack-6`、`mlx` 等阶段（`Dockerfile:5-9`，`Dockerfile:45-75`，`Dockerfile:84-156`，`Dockerfile:162-227`）。`scripts/build_docker.sh` 通过 `docker buildx build --platform=${PLATFORM}` 构建多架构镜像，并在 amd64 上额外传 `--build-arg FLAVOR=rocm` 生成 ROCm 变体（`scripts/build_docker.sh:18-34`）。`scripts/build_linux.sh` 用 `--target archive` 导出 Linux 包并压成 `tar.zst`，还检查 2 GiB 的 GitHub release 资产上限（`scripts/build_linux.sh:37-43`）；`scripts/build_darwin.sh` 则把 amd64/arm64 合成 universal binary 并打包/签名（`scripts/build_darwin.sh:28`，`scripts/build_darwin.sh:118-126`）。这些命名说明团队把“同一产品支持多种 GPU/OS”当成核心工程工作，而不是只维护一个通用镜像。

**3（Build/publish）：`.github/workflows/release.yaml` 由 `v*` tag 触发，可见 3 个 job；`latest.yaml` 负责 latest 标签。**  
发布是 tag 驱动的：`release.yaml` 在 push `v*` 时启动，`setup-environment` 计算 `GOFLAGS`、`VERSION` 和由 `LLAMA_CPP_VERSION`、`MLX_VERSION`、`MLX_C_VERSION` 组成的 `vendorsha`（`.github/workflows/release.yaml:3-6`，`.github/workflows/release.yaml:13-27`）。`darwin-build` 用 Apple 签名/公证 secrets 和 Xcode 构建，`windows-depends` 用 matrix 覆盖 CUDA 12/13、ROCm、Vulkan、MLX 等预设（`.github/workflows/release.yaml:29-43`，`.github/workflows/release.yaml:76-140` 可见矩阵开头）。`latest.yaml` 在 GitHub release 发布后登录 Docker Hub，把已发布版本重打成 latest（`.github/workflows/latest.yaml:3-5`，`.github/workflows/latest.yaml:13-24`）；`scripts/push_docker.sh` 则直接推 `ollama/ollama` 和 `ollama/ollama:$VERSION`（`scripts/push_docker.sh:5-14`）。这说明发布不是手工点按钮，而是 CI 多平台矩阵加签名流程。

**4（Deploy）：没有 deploy/terraform/k8s；最接近“部署”的是 `scripts/push_docker.sh` 推 2 个镜像 tag。**  
`push_docker.sh` 是实际发货动作：它用 `docker build --push --platform=linux/arm64,linux/amd64` 构建多架构镜像，并打上 `ollama/ollama` 和 `ollama/ollama:$VERSION` 两个 tag（`scripts/push_docker.sh:5-14`）。`scripts/build_docker.sh` 用 `PUSH=1` 把 `--load` 切换成 `--push`，说明本地构建和发布共用同一条构建路径（`scripts/build_docker.sh:7-16`）。`latest.yaml` 在 release 后调用 `scripts/tag_latest.sh`，但仓库没有环境级 deploy job、回滚脚本或 Terraform/Ansible；这暗示“部署”被留给用户安装或运行容器，仓库只负责产出并发布制品。

**5（Glue/config）：`scripts/env.sh` 集中 1 个版本来源、2 个默认平台和 13 个可转发 build arg；密钥放在 GitHub environment。**  
`env.sh` 用 `git describe` 生成 `VERSION`，把版本和 `server.mode=release` 写进 `GOFLAGS`，并默认 `PLATFORM=linux/arm64,linux/amd64`、`DOCKER_ORG=ollama`、`FINAL_IMAGE_REPO=ollama/ollama`（`scripts/env.sh:3-9`）。它循环转发 13 个 build arg，例如 `CUDA12VERSION`、`CUDA13VERSION`、`ROCMVERSION`、`VULKANVERSION`、`APT_MIRROR`，还支持用 `OLLAMA_MLX_SOURCE` / `OLLAMA_MLX_C_SOURCE` 覆盖本地 MLX 源码（`scripts/env.sh:18-42`）。密钥不在 `.env` 里：`.dockerignore` 直接排除 `.env`，CI 用 `vars.DOCKER_USER` / `secrets.DOCKER_ACCESS_TOKEN` 登录 Docker Hub，用 Apple signing secrets 做 macOS 公证（`.dockerignore:7`，`.github/workflows/latest.yaml:14-17`，`.github/workflows/release.yaml:34-41`）。这告诉读者：构建配置集中化，发布凭据交给 GitHub release environment 管理。

## 3. Trace one git push through eight deploy stages

我选最常见的 Docker Hub 镜像发布路径：手动执行 `scripts/push_docker.sh`。这个 repo 还有 tag/release workflow，但给定文件里 `scripts/push_docker.sh` 是唯一完整展示“构建并推送 `ollama/ollama`（即 `latest`）和版本 tag”的部署路径；下面按这条路径走。

- **Hop 1（发起部署）**：运维执行发布命令后，新版本才开始进入发布通道；这一步是手动部署触发，不是自动 Git push。`VERSION=0.x.y ./scripts/push_docker.sh`（`scripts/push_docker.sh:1-5`），touches deploy。
- **Hop 2（固定版本和编译参数）**：这一跳把人为给的版本号写进 Go 链接参数，负责让镜像里的二进制知道自己的版本和 release 模式。`export VERSION=${VERSION:-0.0.0}`、`GOFLAGS="...-X=github.com/ollama/ollama/version.Version=$VERSION..."`（`scripts/push_docker.sh:5-6`），touches config。
- **Hop 3（启动多架构镜像构建）**：这一跳把源码、构建参数和目标平台交给 Docker，负责启动 `linux/amd64` 与 `linux/arm64` 两个架构的镜像构建并直接推送。`docker build --push --platform=linux/arm64,linux/amd64 --build-arg=GOFLAGS -f Dockerfile -t ollama/ollama -t ollama/ollama:$VERSION .`（`scripts/push_docker.sh:8-14`），touches image。
- **Hop 4（准备各架构编译环境）**：这一跳准备每个 CPU 架构的基础镜像和工具链，负责让同一份源码能在 `arm64` 和 `amd64` 上编出原生二进制。`FROM base-${TARGETARCH} AS base` 后安装 CMake/Ninja（`Dockerfile:28-38`），touches image。
- **Hop 5（编译 Ollama 主程序）**：这一跳真正编译 Ollama 的 Go 主程序，负责产出容器里最终要执行的 `ollama` 二进制。`go build -trimpath -buildmode=pie -o /bin/ollama .`（`Dockerfile:233-249`），touches image。
- **Hop 6（编译推理后端原生库）**：这一跳编译 CPU/CUDA/ROCm/Vulkan/MLX 等推理后端，负责让模型在不同硬件上能跑起来。`cmake -S llama/server --preset ... && cmake --build ... --component llama-server --strip`（`Dockerfile:84-156`，MLX 另见 `Dockerfile:189-224`），touches what-runs。
- **Hop 7（组装最终镜像文件系统）**：这一跳把主程序和各后端库装进同一个镜像文件系统，负责把“零件”组装成最终可运行镜像。`FROM --platform=linux/amd64 scratch AS amd64`、`FROM --platform=linux/arm64 scratch AS arm64` 并 `COPY --from=... /lib/ollama /lib/ollama/`（`Dockerfile:264-286`），touches image。
- **Hop 8（推送并切换 latest）**：这一跳把构建结果推到镜像仓库并移动 `latest` 标签，负责让新版本对用户可见、旧 `latest` 退役。`docker build --push ... -t ollama/ollama -t ollama/ollama:$VERSION .` 中不带版本号的 `ollama/ollama` 默认就是 `ollama/ollama:latest`（`scripts/push_docker.sh:8-14`），touches deploy。

这条 trace 的核心是“构建产物分层 + 浮动标签切流”：Dockerfile 把 Go 主程序、原生后端和最终文件系统拆成多个 stage，`docker build --push` 一次性完成编译和推送。真正的用户可见切换发生在 `ollama/ollama` 这个 `latest` 别名指向新 digest 的瞬间；旧版本镜像还在仓库里，但不再被 `latest` 引用。这个设计让版本 tag 可回滚、`latest` 可发布，但发布命令同时承担构建和部署两个责任，失败时要在 registry 侧检查半成品。
