# 基础设施与部署 — PyTorch

> Lens：`ch15-infrastructure` · 模型 `deepseek-flash` · 2026-12-06
> 选读文件：24 个（.ci/docker/build.sh, .ci/pytorch/docker-build-test.sh, .github/workflows/docker-builds-experimental.yml, .github/workflows/docker-builds.yml, .ci/docker/almalinux/build.sh, .ci/docker/manywheel/build.sh, .ci/docker/manywheel/s390_scripts/build.sh, .ci/docker/manywheel/s390_scripts/build_utils.sh…）

## 1. Ask the LLM to map the five files, read two ways

先给结论：这批文件不是“部署一个 Web 应用”的仓库，而是 **PyTorch 的 CI / 构建基础设施**。  
(A) 侧有完整的 GitHub Actions + Docker 镜像构建/发布链；(B) 侧没有应用部署代码，最接近的是“构建 PyTorch 二进制包 / 第三方包并上传制品”的脚本。

| # | 问题 | 文件 | 最显眼的数量 | 读数 |
|---|---|---|---|---|
| 1 | 什么在跑？ | `.github/workflows/docker-builds.yml`；`.github/workflows/docker-builds-experimental.yml` | 2 个 workflow；主 matrix 有 39 个镜像组合（33 个 x86 + 6 个 arm64），实验 workflow 有 1 个 riscv64 交叉镜像 | **(A) 跑平台本身**：没有常驻服务，跑的是 CI jobs 和 remote BuildKit |
| 2 | 镜像 / 构建？ | `.ci/docker/build.sh` | 1 个镜像构建分发脚本；6 类 Dockerfile 路径：`ubuntu`、`ubuntu-rocm`、`ubuntu-xpu`、`linter-cuda`、`linter`、`ubuntu-cross-riscv`；多个硬编码镜像 tag 分支 | **(A) 构建平台自己的 CI 镜像**；不是部署应用 |
| 3 | CI？ | `.github/workflows/docker-builds.yml`；`.github/scripts/generate_ci_workflows.py` + `.github/templates/*.j2` | 2 个手写 Docker workflow；1 个生成器从 3 个 Jinja 模板生成 6 个 binary workflow | **(A) 平台自身的构建/检查/发布流水线** |
| 4 | 部署？ | 没有应用部署文件；最接近的是 `.github/workflows/docker-builds.yml` 推 ECR/GHCR，和 `.github/scripts/upload_aws_ossci.sh` 上传 S3 | 2 个镜像仓库：ECR、GHCR；1 个 S3 上传脚本，默认 `dry-run` | **(A) 发布 CI 镜像/制品；B 为空**，因为没有应用服务要滚动发布 |
| 5 | 配置 & 密钥？ | `.github/workflows/docker-builds.yml` 的 `env:` / `secrets:` / `permissions:`；`.github/scripts/s390x-ci/self-hosted-builder/helpers/app_token.sh` | 4 个 registry/AWS 环境变量；OIDC role；`GHCR_PAT` / `GITHUB_TOKEN`；GitHub App 的 `APP_ID` / `INSTALL_ID` / `APP_PRIVATE_KEY` | **(A) 平台配置与认证** |

## 两个真正要回答的问题

### 1. 配置在哪？

主要在：

- `.github/workflows/*.yml`：GitHub Actions 的入口配置。
- `.github/templates/*.j2` + `.github/scripts/generate_ci_workflows.py`：二进制构建 workflow 是模板生成的。
- `.ci/docker/build.sh` 的 `case` 分支：镜像名本身就编码了很多配置，例如 `cuda13.2`、`py3.12`、`gcc11`、`rocm`、`xpu`、`aarch64`。
- 构建脚本里的环境变量：如 `BUILD_ENVIRONMENT`、`DESIRED_CUDA`、`PACKAGE_TYPE`、`DOCKER_IMAGE`。

密钥不在 `.env` 里，而在 GitHub Actions 的 `secrets`、`docker-build` environment、AWS OIDC role，以及 GitHub App token 脚本里。

### 2. 部署逻辑在哪跑？

在 GitHub Actions runner 上编排，真正构建在 **remote BuildKit** 上：

- `.ci/docker/build.sh` 调 `docker buildx build`。
- 带 `REMOTE_BUILDKIT` / `WITH_PUSH` 时直接 `--push` 到 ECR。
- 再用 `docker buildx imagetools create` 镜像到 GHCR。
- 二进制包由 `.github/scripts/upload_aws_ossci.sh` 上传 S3。

没有 Kubernetes、Terraform、Ansible、Compose、Procfile、systemd 这些应用部署执行层。

## 两读法归纳

### (A) 跑平台本身的配置

- 控制面：`.github/workflows/docker-builds.yml`、`.github/workflows/docker-builds-experimental.yml`
- 镜像工厂：`.ci/docker/build.sh`、`.ci/docker/almalinux/build.sh`、`.ci/docker/manywheel/build.sh`
- 远程构建重试：`.github/scripts/build_with_remote_buildkit.sh`
- 认证：`.github/scripts/s390x-ci/self-hosted-builder/helpers/app_token.sh`、`gh_token_generator.sh`、`gh_cat_token.sh`
- 配置生成：`.github/scripts/generate_ci_workflows.py` + `.github/templates/linux_binary_build_workflow.yml.j2`

### (B) 平台跑的东西

严格说，**B 侧为空**：没有“部署一个应用”的代码。  
最接近的是构建产物：

- `.ci/pytorch/build.sh`：构建 PyTorch 二进制。
- `.ci/pytorch/binary_windows_build.sh`、`.ci/pytorch/macos-build.sh`、`.ci/pytorch/win-build.sh`：各平台构建入口。
- `.ci/flash-attention/build.sh`、`.ci/magma/build_magma.sh`：构建第三方 wheel / conda 包。
- `.ci/docker/manywheel/s390_scripts/build.sh` + `build_utils.sh`：在镜像构建过程中编译 Python、OpenSSL、curl、patchelf、auditwheel。

这些是“构建/发布制品”，不是“启动线上服务”。

## 缺失项说明

没有 `docker-compose.yml`、Kubernetes manifests、`Procfile`、systemd unit、Terraform、Ansible、`.env`。  
这说明该仓库不负责运行线上服务；这里的“部署”更准确地说是**发布 CI 镜像和 PyTorch 构建产物**。

注意：输入里只有调用 Dockerfile 的 `build.sh`，没有 Dockerfile 正文；所以能看清构建入口和产物，但不能逐层审查镜像内容。

## 2. Open each of the five files, in boot order

下面按“启动/构建/发布/上传/环境”五段来读；这个仓库不是常驻 Web 服务，所以部分问题用 CI/制品发布术语回答。

**1（What runs）：没有 Compose/k8s/Procfile；真正“跑起来”的是 `.github/workflows/docker-builds.yml` 里的 39 个镜像构建作业。**
给出的文件里没有长期运行的服务定义，所以这个仓库更像“镜像工厂”的流水线，而不是一个上线后一直跑着的网站。`docker-builds.yml` 在 push 到 `main`/`release/*`、`ciflow/docker/*` 标签、手动触发和每周三 `1 3 * * 3` 时运行（`.github/workflows/docker-builds.yml:4`、`:16`）；`check-ci` 先做门禁，随后 `docker-build` 用 33 个基础镜像名加 6 个 ARM64 include 条目展开矩阵（`:34`、`:38`、`:54`、`:91`）。它说明团队维护的是大量 PyTorch CI 镜像组合，覆盖 CUDA、ROCm、XPU、linter、TPU 等，而不是一个通用应用镜像。没有 Compose/k8s 的缺席也意味着：这里没有生产服务的滚动发布/回滚，只有 CI 构建产物。

**2（Image/build）：`.ci/docker/build.sh` 用 35 个命名 case 分支把镜像名翻译成 Dockerfile 和版本变量。**
下一张卡转到“每个镜像到底怎么构建”的问题，这个文件负责选 Dockerfile 和 build-arg 的原材料。它先从镜像名解析 Ubuntu 版本，默认 `DOCKERFILE="${OS}/Dockerfile"`，遇到 rocm/xpu/linter/riscv 时改指到 `ubuntu-rocm/Dockerfile`、`ubuntu-xpu/Dockerfile`、`linter/Dockerfile` 等（`.ci/docker/build.sh:70`、`:72`、`:77`、`:83`）。例如 `pytorch-linux-jammy-cuda12.6-cudnn9-py3.11-gcc11` 会设置 `CUDA_VERSION=12.6.3`、`ANACONDA_PYTHON_VERSION=3.11`、`GCC_VERSION=11`（`:96`），而 `pytorch-linux-noble-rocm-preview-py3.11` 会从 `rocm-preview.txt` 读取 ROCm 版本并打开 `MORI`（`:224`）。这说明团队把“硬件/OS/Python/编译器组合”当成一等配置，靠显式 case 而不是隐式约定来保持可审计。

**3（What builds and publishes）：`.github/workflows/docker-builds.yml` 负责把镜像发到 2 个 registry：ECR 与 GHCR。**
上一张卡讲的是“怎么构建”，这张卡讲“构建完怎么发布”：工作流在 `env` 里固定 `ECR_REGISTRY=308535385114.dkr.ecr.us-east-1.amazonaws.com`、`ECR_REPOSITORY=pytorch/ci-image`、`GHCR_REPOSITORY=ghcr.io/pytorch/ci-image`（`.github/workflows/docker-builds.yml:24`、`:25`、`:26`）。登录 ECR 用 OIDC 角色 `arn:aws:iam::308535385114:role/arc`，登录 GHCR 用 `secrets.GHCR_PAT` 或 `secrets.GITHUB_TOKEN`（`:122`、`:125`、`:133`、`:142`）。`Build and push to ECR` 调用 `./build.sh`，`Mirror image to GHCR` 再用 `docker buildx imagetools create` 做服务端跨 registry 复制（`:199`、`:211`）。标签来自 `git rev-parse HEAD:.ci/docker`，并且已有镜像会被跳过，避免 cron 或回滚时悄悄覆盖正在用的镜像（`:163`、`:176`）；这说明团队把可复现性看得比“总是重建最新包”更重。

**4（What runs on a deploy）：仓库没有应用部署/回滚脚本；最接近发布的是 `.github/scripts/upload_aws_ossci.sh`，它默认 dry-run，只有 `DRY_RUN=disabled` 才真的写 S3。**
上一张卡是“镜像发 registry”，这张卡转到“二进制包怎么出货”，也就是发布制品的最后一步。脚本默认 `TARGET_OS=linux`、`UPLOAD_BUCKET=s3://ossci-${TARGET_OS}`、`PKG_DIR=/tmp/workspace/artifacts`，并且只找 `*.tar.bz2`（`.github/scripts/upload_aws_ossci.sh:8`、`:9`、`:13`、`:17`）。安全阀在 `DRY_RUN=${DRY_RUN:-enabled}`：默认命令是 `aws s3 cp --dryrun`，只有显式 `disabled` 才切成真上传（`:21`、`:23`、`:25`）。真正上传时用 `--acl public-read` 和 `--recursive` 把匹配文件推到桶里（`:41`）；没有部署脚本这件事说明“上线”在这里是发布不可变包，不是重启服务器，回滚也更像重发上一个包/镜像。

**5（What glues it together）：`.ci/pytorch/binary_populate_env.sh` 生成 1 个 `/tmp/env` 环境文件，把包版本、Triton 约束和并行度注入二进制构建。**
最后一张卡转向“配置怎么粘住构建”：它不部署服务，而是给后续 Docker 容器准备环境变量。文件默认写 `envfile=${BINARY_ENV_FILE:-/tmp/env}`，用 `tagged_version()` 在 git tag 上把 `PIP_UPLOAD_FOLDER` 从 `nightly/` 切到 `test/`（`.ci/pytorch/binary_populate_env.sh:19`、`:51`、`:63`、`:65`）。它把 `PACKAGE_TYPE`、`DESIRED_CUDA`、`PYTORCH_BUILD_VERSION`、`PYTORCH_EXTRA_INSTALL_REQUIREMENTS` 等写进 heredoc（`:185`、`:207`、`:210`）；遇到 `rocmpreview` 还会把 `.ci/docker/ci_commit_pins/rocm-preview.txt` 的 pin 塞进版本号和依赖（`:77`）。构建并行度也在这里限流，例如 `MAX_JOBS` 和 `FLASH_ATTENTION_MAX_JOBS`（`:244`）；secrets 不在这个文件里，工作流通过 `secrets.GHCR_PAT`、`secrets.GITHUB_TOKEN` 和 OIDC 角色注入（`.github/workflows/docker-builds.yml:133`、`:142`），这样配置文件本身可以安全地留在仓库里。

## 3. Trace one git push through eight deploy stages

我选这个 repo 里最常见的一条发布路径：向 `main` 推送改动 `.ci/docker/**`，触发 `docker-builds`，构建并发布 CI 容器镜像到 ECR/GHCR。它不是把 Web 应用上线，而是把“CI 运行环境”当成制品发布；后续 CI 作业按浮动 tag 拉取新镜像，旧 digest 不再被这个 tag 指向，就相当于退休。下面按实际代码走成 8 个 hop。

- **Hop 1（触发推送）**：对下游 CI 来说，只有 `.ci/docker/**` 的改动才应该重建运行环境；这个 hop 就是判断这次 push 是否值得叫醒流水线。`on.push.branches: [main, release/*]` 且 `paths: .ci/docker/**`（`.github/workflows/docker-builds.yml:6-13`，touches `CI`）。

- **Hop 2（CI 门禁）**：触发器只负责叫醒流水线；这个 hop 的新责任是决定这次推送是否允许进入真正的构建。`check-ci` 调用 `./.github/workflows/_check-ci.yml`，而 `docker-build` 通过 `needs: check-ci` 等它放行（`.github/workflows/docker-builds.yml:34-39`，touches `CI`）。

- **Hop 3（选镜像并登录仓库）**：门禁放行后，这个 hop 的新责任是把这次发布绑定到具体镜像并拿到仓库凭证。矩阵里选一个代表镜像 `pytorch-linux-jammy-cuda13.2-cudnn9-py3-gcc11`，用 `pytorch/pytorch/.github/actions/ecr-login@main` 登录 ECR，并用 `docker/login-action` 登录 GHCR（`.github/workflows/docker-builds.yml:56,122-133`，touches `CI`）。

- **Hop 4（注册远程 BuildKit）**：拿到凭证后，这个 hop 的新责任是把构建从 GitHub runner 本机搬到远程构建池。执行 `docker buildx create --name remote-buildkit --driver remote --use "${{ matrix.buildkit_addr }}"`，其中 amd64 地址是 `tcp://buildkitd-amd64.buildkit:1234`（`.github/workflows/docker-builds.yml:145-156`，touches `CI`）。

- **Hop 5（计算内容寻址 tag）**：构建池就绪后，这个 hop 的新责任是给产物一个可复现的身份。执行 `DOCKER_TAG=$(git rev-parse HEAD:.ci/docker)`，再拼出 `ECR_REGISTRY/pytorch/ci-image:<镜像名>-<.ci/docker 树哈希>`（`.github/workflows/docker-builds.yml:158-166`，touches `image`）。这里的哈希就是 `.ci/docker` 目录内容的指纹：配置变了，tag 就变。

- **Hop 6（检查镜像是否已存在）**：身份确定后，这个 hop 的新责任是在发布前检查这个身份是否已经存在，避免覆盖正在被使用的镜像。执行 `docker buildx imagetools inspect "${DOCKER_IMAGE}"`；存在则写 `exists=true` 并跳过构建，只有明确的 `not found` / `manifest unknown` 才继续（`.github/workflows/docker-builds.yml:176-197`，touches `deploy`）。如果 tag 已存在，这次不会产生新版本；我们跟踪的是“不存在、需要发布”的那次。

- **Hop 7（构建并推送到 ECR）**：确认需要发布后，这个 hop 的新责任是真正生产镜像并推进到 ECR。工作目录 `.ci/docker` 下执行 `./build.sh "${{ matrix.docker-image-name }}" -t "${DOCKER_IMAGE}"`，并设置 `REMOTE_BUILDKIT=1`、`CI=1`（`.github/workflows/docker-builds.yml:199-209`，touches `image`）。脚本按镜像名选 `Dockerfile`，例如 `DOCKERFILE="${OS}/Dockerfile"`（`.ci/docker/build.sh:70`），并在远程 BuildKit 下把输出切成 `output_flag="--push --provenance=false"`（`.ci/docker/build.sh:427`），直接把新镜像推到 ECR。

- **Hop 8（镜像提升到 GHCR 并移动浮动 tag）**：镜像进入 ECR 后，这个 hop 的新责任是把新版本提升为下游默认拉取的版本，并让旧 digest 退出浮动标签。执行 `docker buildx imagetools create`，为 GHCR 打上内容寻址 tag `ghcr.io/pytorch/ci-image:<镜像名>-<哈希>`；在 branch push 时额外打上浮动 tag `ghcr.io/pytorch/ci-image:<镜像名>`（`.github/workflows/docker-builds.yml:211-226`，touches `deploy`）。从这一刻起，后续 CI 作业拉取浮动 tag 会拿到新 digest；旧 digest 不再被这个浮动 tag 指向，等于“退休”，但通常不会被立即删除，而是留给 registry 生命周期或 GC 清理。

**这条 trace 揭示了什么**：它把“部署”实现成了镜像仓库里的指针切换，而不是服务器重启：内容寻址 tag 保证同一份 `.ci/docker` 配置得到同一个不可变身份，浮动 tag 才是下游实际消费的“当前版本”。远程 BuildKit 把构建能力从 runner 解耦出来，发布前的存在性检查又让重跑和 cron 不会悄悄覆盖正在被使用的镜像。旧版本不是被删除，而是被新 digest 从浮动 tag 上替换下来，这也是容器制品发布里很典型的“先共存、再退出引用”的模式。
