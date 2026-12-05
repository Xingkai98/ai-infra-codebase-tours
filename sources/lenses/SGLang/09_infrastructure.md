# 基础设施与部署 — SGLang

> Lens：`ch15-infrastructure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（.github/workflows/_docker-build-and-publish.yml, .github/workflows/release-docker-ci.yml, .github/workflows/_docker-cleanup-nightly.yml, .github/workflows/_pr-test-rust-ext-build.yml, .github/workflows/_pr-test-sgl-kernel-build.yml, .github/workflows/_pr-test-sgl-router-build.yml, .github/workflows/_sgl-router-docker.yml, .github/workflows/amd-ci-job-monitor.yml…）

## 1. Ask the LLM to map the five files, read two ways

## 一页纸：SGLang 的“部署”到底是什么

**一句话**：这个仓库没有“部署一个常驻服务”的传统基础设施——没有 Compose、没有 k8s、没有 systemd。它的“生产环境”是 GitHub Actions 上由 **24 个 workflow 组成的镜像工厂**，产物是一批推到 Docker Hub 的镜像、wheel 和二进制。

把两读想成一家工厂：

- **(A) 控制室** —— 谁在几点按哪个按钮：workflow YAML、secrets、cron 表、runner 标签。
- **(B) 生产线** —— 按钮按下后真正把源码变成可运行镜像的配方：Dockerfile、`build.sh`、安装脚本。

---

### 映射表

| # | 问题 | 回答它的文件 | 最显著计数 | 属于哪一侧 |
|---|---|---|---|---|
| 1 | 什么在跑？ | **缺失**：输入里没有 `docker-compose.yml`、k8s manifest、`Procfile`、systemd unit | **0 个常驻服务**；执行者是 ~8 类自托管 runner 标签（`x64-docker-build-node`、`arm-docker-build-node`、`amd-docker-scale`、`1-gpu-h100`、`8-gpu-h200`…）+ 3 个 GitHub 托管镜像 | (A) 平台自身 |
| 2 | 镜像 / 构建？ | `docker/Dockerfile`、`docker/ci.Dockerfile`、`docker/rocm.Dockerfile`、`docker/rocm-gfx1151.Dockerfile`、`docker/sgl-router.Dockerfile`（只被引用，正文未在输入中）；`python/sglang/kernels/aot/build.sh`、`sgl-router/scripts/build.sh` | **5 个 Dockerfile + 2 个构建脚本**，另有 1 个由 `patch-docker-dev.yml` 用 heredoc 现写的临时 Dockerfile | (B) 生产线 |
| 3 | CI？ | `.github/workflows/` 目录 | **24 个 workflow**，其中 7 个是 `workflow_call` 可复用件；发布到 **6 个 Docker Hub 仓库**（`lmsysorg/sglang`、`sglang-staging`、`sglang-ci`、`sglang-rocm`、`sgl-router`、`rocm/sgl-dev`） | (A) 平台自身 |
| 4 | 部署？ | `_docker-build-and-publish.yml`、`release-docker-amd-rocm10.yml`、`patch-docker-dev.yml` | **0 个 deploy 脚本 / Terraform / Ansible**；“部署”= 打 tag 推 Docker Hub，由 cron + `workflow_dispatch` 触发（约 11 条定时表） | (A) 平台自身 |
| 5 | 配置与密钥？ | workflow 顶层的 `env:` / `inputs:` 块 + GitHub Actions secrets；钉版本文件 `docker/mega-release-ref.txt` | **~10 个具名 secret**；**0 个 `.env`**；0 个 Vault/Consul | (A) 平台自身 |

---

### (A) 运行平台本身的配置：24 个 workflow 分四簇

- **造镜像并推送**：`_docker-build-and-publish.yml`（sglang 多架构，CUDA 13.0.3，amd64/arm64 各建一次再合并 manifest）、`release-docker-ci.yml`（`docker/ci.Dockerfile` → `lmsysorg/sglang-ci`，blackwell 默认 arm64、hopper 默认 amd64）、`_sgl-router-docker.yml` + `nightly-sgl-router-docker.yml`、`release-docker-amd-rocm10.yml`、`release-docker-amd-gfx1151-nightly.yml`、`release-docker-amd-miles-rocm10-nightly.yml`。
- **给已发布的镜像打补丁**：`patch-docker-dev.yml` —— 全仓库唯一像“deploy script”的东西。它读出基础镜像内嵌的 commit，把指定 PR 或最新 main 合进去、生成二进制 patch，再用内联 Dockerfile `git apply` 后**覆盖 push 同名 tag**。生产热修走的就是这条。
- **PR 里预编译一次，分发给几十个测试 stage**：`_pr-test-sgl-kernel-build.yml`、`_pr-test-rust-ext-build.yml`、`_pr-test-sgl-router-build.yml`。逻辑都是“content-hash 缓存 → 命中就发 artifact，未命中才真编译”。
- **看门狗与报告**：`amd-ci-job-monitor.yml`、`ci-auto-bisect.yml`（失败自动二分找坏 commit）、`ci-coverage-overview.yml`、`ci-failure-monitor.yml` / `ci-failure-monitor-diffusion-npu.yml`、`ci-lark-notify.yml`、`mlu-ci-reliability-report.yml`、`ci-model-inventory.yml`、`ci-permissions-check.yml`、`ci-scripts-test.yml`、两个 `diffusion-ci-gt-gen*` 基准图生成。

### (B) 平台运行来生成产物的代码

- **5 个 Dockerfile** 各自对应一个可发布镜像：主镜像、CI job 容器、ROCm、gfx1151、router。
- **构建脚本**：`python/sglang/kernels/aot/build.sh`（sgl-kernel wheel）、`sgl-router/scripts/build.sh`（router 二进制）、`scripts/ci/utils/install_rust_protoc.sh`、`scripts/ci/cuda/ci_install_dependency.sh`、`scripts/ci/npu/npu_ci_install_dependency.sh`。
- **一个例外值得记住**：`release-docker-amd-miles-rocm10-nightly.yml` 的“代码”根本不在本仓库——它 checkout `radixark/miles`，再跑那边的 `docker/build.py`。跨仓库的构建链，排查时要跳出去看。

> **本次输入的盲点**：一个 Dockerfile 正文都没抓到，只有对它们的引用；`_pr-test-rust-ext-build.yml` 和 `diffusion-ci-gt-gen.yml` 两个文件在结尾处被截断。所以 (B) 侧目前只能“知道有哪些生产线”，看不到“生产线内部怎么接线”。

---

### 两个必答问题

**配置在哪？**
不在 `.env`，也不在配置中心。它散在 `.github/workflows/*.yml` 的 `env:` 和每个可复用 workflow 的 `inputs:` 里（例如 `CUDA_VERSION=13.0.3`、`CU_VERSION=cu130`、`BUILD_TYPE=all`）；密钥全在 GitHub Actions secrets（`DOCKERHUB_USERNAME` / `DOCKERHUB_TOKEN`、`DOCKERHUB_AMD_*`、`GH_PAT_FOR_NIGHTLY_CI_DATA`、`ANTHROPIC_API_KEY`、`LARK_WEBHOOK`、`HF_TOKEN`、`SGLANG_DIFFUSION_CI_HF_TOKEN`）。少数算“真配置文件”的：`docker/mega-release-ref.txt`（把 Mega 依赖钉死到 40 位 commit）、`scripts/ci/runner_configs.yml`、`scripts/ci/stage_models_overrides.json`、`.github/CI_PERMISSIONS.json`。

**部署逻辑在哪跑？**
在 GitHub Actions 的 runner 上，用 `docker buildx build ... --push` 直接推 Docker Hub——**没有独立的部署服务器，没有 GitOps controller**。重活落在自托管 runner（`x64-docker-build-node`、`arm-docker-build-node`、`amd-docker-scale`、`1-gpu-h100`…），`ubuntu-latest` 只负责编排和合并 manifest。触发方式只有两种：cron（夜里批量重建 nightly 镜像）+ 手动 `workflow_dispatch`。换句话说：**“发版”不是某人 ssh 上去跑脚本，而是到点自动推 tag。**

---

### 缺了什么，意味着什么

| 缺失 | 含义 |
|---|---|
| 无 Compose / k8s / Terraform / Ansible / systemd | 这个仓库不负责“把服务跑起来”，只负责“把可运行的东西造出来”。真正跑 SGLang 的编排在用户侧。 |
| 无 `.env` / secret manager 配置 | 所有凭据只能由 GitHub 注入；离开这套 Actions 流水线就复制不出来。 |
| 无独立 deploy 脚本（除 `patch-docker-dev.yml` 这个热修特例） | 回滚 = 重指旧 tag 或重跑一次 patch，没有“部署版本号”这样的显式账本。 |

## 2. Open each of the five files, in boot order

**1（什么在运行）：没有 Compose、k8s 清单或 Procfile；输入里没有“长期运行的服务”定义。**
能看到的“运行”是 GitHub Actions 的定时/手动作业，例如 `release-docker-ci.yml:36-38` 每天 03:00 UTC 构建 CI 镜像，`nightly-sgl-router-docker.yml:3-5` 每天 02:00 UTC 构建 router 镜像。这个缺席说明仓库是“造镜像和跑测试”的基础设施仓库，真实生产拓扑（端口、副本数、健康检查）不在这些文件里。

**2（镜像/构建）：CI 调用 5 个 Dockerfile 路径，但 Dockerfile 正文不在输入里。**
这 5 个路径是 `docker/Dockerfile`、`docker/ci.Dockerfile`、`docker/sgl-router.Dockerfile`、`docker/rocm.Dockerfile` 和 `docker/rocm-gfx1151.Dockerfile`。例如 `_docker-build-and-publish.yml:164-178` 用 `docker/Dockerfile` 的 `framework_final` 目标构建 CUDA 13 的 `linux/amd64` 镜像，`release-docker-ci.yml:145-156` 用 `docker/ci.Dockerfile` 构建 CI 作业容器，`_sgl-router-docker.yml:64-67` 用 `docker/sgl-router.Dockerfile` 构建 router。AMD 线还在 `release-docker-amd-rocm10.yml:107-108` 和 `release-docker-amd-gfx1151-nightly.yml:67-73` 引用 ROCm Dockerfile。因为 Dockerfile 内容缺失，读者只能知道构建入口和 build args，无法判断基础镜像、系统包、entrypoint 或镜像体积。

**3（谁构建并发布）：24 个 GitHub Actions 文件，发布入口分成 4 类。**
`release-docker-ci.yml:200-206` 生成 `blackwell` 滚动标签和 `nightly-blackwell-<date>-<sha>`；`_sgl-router-docker.yml:112-125` 把 amd64/arm64 两个 digest（镜像指纹）合成一个 multi-arch manifest（多架构清单）；`release-docker-amd-rocm10.yml:107-135` 推 `rocm/sgl-dev` 再转推到 `lmsysorg/sglang-rocm`。`_docker-cleanup-nightly.yml:13-17` 默认每个前缀只保留最近 14 个 nightly 标签。这说明团队不是发一个通用镜像，而是按硬件/组件拆成多条发布线。

**4（部署动作）：没有生产部署脚本；这里的“部署”是构建并推送 Docker 镜像标签。**
`release-docker-amd-rocm10.yml:29-30` 每天 09:00 UTC 跑，`:107-119` 用 `docker/rocm.Dockerfile` 构建并推 `rocm/sgl-dev:<version>-<rocm_tag>-<date>`，`:131-135` 再打标签推到 `lmsysorg/sglang-rocm`。`patch-docker-dev.yml:151-175` 是另一种发布动作：把选定的 PR 补丁打进基础镜像，再 `--push` 到 `lmsysorg/sglang:<output_tag>`。输入里没有回滚 workflow；只有 `_docker-cleanup-nightly.yml:66-74` 会删除超过保留数的旧标签，所以回滚更像手动重新指向旧 tag。

**5（胶水层）：配置和密钥集中在 GitHub Actions 的 secrets（加密凭据）与 env，而不是 `.env` 文件。**
`_docker-build-and-publish.yml:149-153` 用 `DOCKERHUB_USERNAME`/`DOCKERHUB_TOKEN` 登录 Docker Hub；`release-docker-amd-rocm10.yml:82-86` 用 `DOCKERHUB_AMD_USERNAME`/`DOCKERHUB_AMD_TOKEN`；`release-docker-ci.yml:74-78` 把 `CU_VERSION` 默认成 `cu130`、`CUDA_VERSION` 默认成 `13.0.3`，并区分 `blackwell`/`hopper`。`release-docker-amd-rocm10.yml:44` 用 `environment: prod` 把发布环境挂到 GitHub 的受保护环境上。这说明团队把凭据放在仓库 secret 里，把硬件/版本差异写成 workflow env；代价是配置分散在多个 workflow 中，改一个默认值要跨文件搜索。

## 3. Trace one git push through eight deploy stages

先说明范围：这个仓库没有 `kubectl rollout`、systemd 或“停旧容器”的脚本；它的部署产物是 Docker Hub 镜像，消费者是外部 runner。下面追 `release-docker-ci.yml` 的夜间 Blackwell CI 镜像发布：一次 push 到 main 后，下一次 `0 3 * * *` 定时任务会构建当时 main 的 HEAD，发布 `lmsysorg/sglang-ci:blackwell` 和 `nightly-blackwell-<date>-<sha8>`，再清理旧 nightly tag。这是本仓最常见、且带“旧版本退休”的路径。

- **Hop 1（定时触发器醒来）**：对使用 CI 镜像的 runner 来说，发布不靠某个人记得点按钮，而是 main 有新提交后的下一次定时唤醒。`on.schedule.cron: "0 3 * * *"` 把发布排到每天 03:00 UTC（`release-docker-ci.yml:36-38`）；`concurrency.group` 用 `release-docker-ci-blackwell-nightly` 让滚动发布排队而不是互相取消（`release-docker-ci.yml:40-44`）。touches `CI`。

- **Hop 2（解析并锁定发布配置）**：触发器只负责叫醒流水线；这一步的新职责是把“用哪套 CUDA、哪个 GPU family、哪些架构”固定成下游可直接消费的矩阵。对 runner 来说，这意味着不会因为默认值漂移而拉到错误镜像。`CU_VERSION="${CU_VERSION:-cu130}"`、`CUDA_VERSION="${CUDA_VERSION:-13.0.3}"`，blackwell 分支设 `IS_BLACKWELL=1 DEFAULT_ARCHES=arm64`，并校验 rolling tag 只能来自 `refs/heads/main`（`release-docker-ci.yml:65-109`）。touches `config`。

- **Hop 3（准备构建机并登录仓库）**：配置定好后，新的职责是准备一台干净、已登录的构建机；没有这步，镜像既无法构建也无法推送。`actions/checkout@v4` 取代码（`release-docker-ci.yml:120-121`），`docker buildx prune ...` 清磁盘（`release-docker-ci.yml:123-127`），`docker/setup-buildx-action@v3` 启构建器（`release-docker-ci.yml:129-130`），`docker/login-action@v2` 登录 Docker Hub（`release-docker-ci.yml:132-136`）。touches `what-runs`。

- **Hop 4（按架构构建并推送 digest）**：构建机就绪后，新的职责是把源码和 Dockerfile 真正变成镜像层；先只推“按 digest 寻址”的单架构镜像，不打人类可读 tag，这样后续合并时不会互相覆盖。夜间默认 `DEFAULT_ARCHES=arm64`，所以实际跑 `--platform linux/arm64`；命令是 `docker buildx build --platform linux/${matrix.arch} --output type=image,name=${IMAGE_REPO},push-by-digest=true,name-canonical=true,push=true -f docker/ci.Dockerfile --build-arg CUDA_VERSION=... --build-arg CU_VERSION=... --build-arg IS_BLACKWELL=...`（`release-docker-ci.yml:145-156`），随后从 `metadata-ci.json` 读 `containerimage.digest`（`release-docker-ci.yml:158`）。touches `image`。

- **Hop 5（把 digest 交给下游 job）**：镜像字节已经在 registry，但发布流程还需要把“去哪个 digest 取镜像”可靠地交给下一个 job；这一步的新职责是跨 job 传递 digest，而不是传递可能被覆盖的 tag。`actions/upload-artifact@v4` 上传 `digest-${matrix.arch}`（`release-docker-ci.yml:164-169`）。touches `CI`。

- **Hop 6（下载 digest 并准备 manifest）**：digest 到手后，新的职责是把单架构 digest 汇总成可发布的多架构 manifest；先重新收集材料并登录，才能写入 tag。`actions/download-artifact@v4` 用 `pattern: digest-*` 拉回文件（`release-docker-ci.yml:175-180`），`docker/setup-buildx-action@v3` 再启构建器（`release-docker-ci.yml:182-183`），`docker/login-action@v2` 重新登录 Docker Hub（`release-docker-ci.yml:185-189`）。touches `image`。

- **Hop 7（发布滚动 tag 和夜间 tag，新版本开始被拉取）**：manifest 材料齐了，新的职责是给它人类可读、可拉取的 tag；从这一刻起，外部 runner 下一次 `docker pull lmsysorg/sglang-ci:blackwell` 就会拿到新 digest。`docker buildx imagetools create "${TAGS[@]}" "${SOURCES[@]}"` 同时写 `blackwell` 和 `nightly-blackwell-$(date +%Y%m%d)-${GITHUB_SHA:0:8}`（`release-docker-ci.yml:196-207`）。touches `deploy`。

- **Hop 8（删除超龄 nightly tag，旧版本退休）**：新 tag 已经能被拉取，最后的职责是给旧 nightly tag 设保留上限并退休超龄版本；旧版本失去稳定名称，新 job 不会再拉到它。`cleanup-nightly` 调用时传入 `tag_prefixes: '["nightly-blackwell", "nightly-hopper"]'`（`release-docker-ci.yml:209-216`），`keep_count` 默认 14（`_docker-cleanup-nightly.yml:13-17`）；清理 job 调 `https://hub.docker.com/v2/repositories/${IMAGE_REPO}/tags/?page_size=100` 列 tag（`_docker-cleanup-nightly.yml:55-56`），再对超出保留数的 tag 发 `curl -X DELETE ... /tags/$tag/`（`_docker-cleanup-nightly.yml:70-74`）。touches `deploy`。

这条链把发布拆成两段：构建 job 只产出不可变的 digest，发布 job 再把 digest 组合成可变 tag；这样多架构/多 runner 不会在推 tag 时互相踩踏。旧版本退休不是删容器，而是控制 tag 的可发现性——rolling tag 覆盖、旧 nightly tag 按保留数删除，镜像 blob 仍留在 registry 等垃圾回收。它也暴露了这个仓库的边界：没有应用健康检查、流量切换或容器停止脚本，部署的“最后一公里”由外部 runner/消费者拉取新 tag 完成。
