# 基础设施与部署 — vLLM

> Lens：`ch15-infrastructure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（.github/workflows/scripts/build.sh, .github/workflows/scripts/env.sh, docker/build_vllm_ppc64le.sh, .buildkite/scripts/ci-clean-log.sh, .buildkite/scripts/ci-fetch-log.sh, .buildkite/scripts/docker-build-metadata-args.sh, .buildkite/scripts/run-rust-frontend-cargo-ci.sh, .buildkite/scripts/trigger-ci-build.sh…）

## 1. Ask the LLM to map the five files, read two ways

## 结论先行

这份材料不是“把 vLLM 部署到线上”的 Compose/K8s 清单，而是一个以 **GitHub Actions + Buildkite** 为中心的 CI/构建/测试基础设施切片：它让 CI 平台跑起来、产出 Python wheel 和容器镜像、验证 recipes，并把部分部署动作转交给外部仓库/平台。

> 范围提醒：输入里没有 Compose、k8s manifest、Procfile、systemd unit，也没有 Dockerfile 正文；脚本里引用了 `docker/Dockerfile.ppc64le`、`docker/Dockerfile.s390x`，但内容未出现。`docker/build_vllm_ppc64le.sh` 和 `run-cpu-test-s390x.sh` 在输入末尾也有截断。以下判断只基于可见文件。

**两种读法：**

- **(A) 平台自身怎么跑**：GitHub Actions / Buildkite 的触发、审批、通知、日志、OTel、硬件测试。  
- **(B) 平台替应用做什么部署动作**：构建 wheel、构建 ppc64le 依赖、生成镜像 tag/provenance、触发 recipes 站点发布。这里有 B，但很薄；**没有 vLLM 的生产部署清单**。

## 五问地图

| # | 问题 | 回答文件（代表） | 最显眼计数 | Reading |
|---|---|---|---|---|
| 1 | 什么在跑？ | `.github/workflows/*.yml` 的 `runs-on`；`.buildkite/scripts/hardware_ci/run-amd-test.sh`；`run-cpu-distributed-smoke-test.sh`；`run-cpu-test-ppc64le.sh`；`run-cpu-test-s390x.sh`；`run-cpu-compatibility-test.sh` | 2 套 CI：GitHub Actions、Buildkite；5 个硬件测试脚本；AMD 测试在 K8s pod 里跑，CPU smoke 启动 `vllm serve` + `vllm bench serve`；**0 个** Compose/k8s manifest/Procfile/systemd | **(A)** 平台自身如何跑 CI/测试，不是用户生产服务 |
| 2 | 镜像 / 构建？ | `.github/workflows/scripts/build.sh`；`docker/build_vllm_ppc64le.sh`；`.buildkite/scripts/docker-build-metadata-args.sh`；脚本引用 `docker/Dockerfile.ppc64le`、`docker/Dockerfile.s390x` | 1 个 wheel 构建入口；1 个 ppc64le 构建脚本；1 个镜像 tag/provenance helper；`TORCH_CUDA_ARCH_LIST` 列出 7 个架构 | **(B)** 产出可运行 artifact，CI 调用它 |
| 3 | CI？ | `.github/workflows/` 下 9 个 YAML；`.buildkite/scripts/` 下 12 个脚本 | 9 个 GitHub Actions workflow + 12 个 Buildkite 脚本；覆盖 `/ci` 授权、审批通知、recipes 校验、Rust CI、硬件测试、日志清理/抓取、OTel；约 7 类触发事件 | **(A)** 平台自身运行逻辑 |
| 4 | Deploy？ | `.github/workflows/recipes-preview.yml`；`.buildkite/scripts/docker-build-metadata-args.sh`；`trigger-ci-build.sh` 只触发 CI，不算部署 | 1 个 recipes 外部 dispatch；1 个镜像发布元数据 helper；**0 个** vLLM 生产部署 manifest（Helm/kubectl/Terraform/Ansible） | **(B) 部分**：recipes 可发布；vLLM 生产发布在这份切片里缺失 |
| 5 | 配置和密钥？ | `.github/workflows/*.yml` 的 `permissions` / `secrets` / `vars` / `environment`；Buildkite env 和 agent meta-data；`requirements/*.txt`、`rust-toolchain.toml`、`rust/deny.toml` | 5 个具名 GitHub secret/var（3 secret + 2 vars）+ `secrets: inherit`；Buildkite 侧多个 env/meta；版本 pin 分散在 requirements 和 Rust 配置 | **(A) 为主，含 (B) 的 recipes 发布密钥** |

具名 GitHub 配置项是：`BUILDKITE_API_TOKEN`、`CI_BRANCH_UPDATE_TOKEN`、`RECIPES_APP_PRIVATE_KEY`、`CI_TRUSTED_USERS`、`RECIPES_APP_ID`。

## 配置在哪？

主要不在 `.env`，而在三层：

1. **GitHub Actions YAML**：`.github/workflows/*.yml` 里的 `on`、`permissions`、`if`、`environment`，以及 `secrets.*` / `vars.*` 引用。真正密钥值在 GitHub Secrets/Variables 里，不在仓库文件中。
2. **Buildkite 运行时环境**：流水线/模板注入的 `VLLM_TEST_COMMANDS`、`VLLM_CI_EXPECTED_GPU_COUNT`、`ROCM_CI_REPO` 等；agent meta-data 如 `release-version`；`trigger-ci-build.sh` 里的 `RUN_ALL=1`、`NIGHTLY=1`、可选 `TORCH_NIGHTLY=1`。
3. **版本与依赖 pin**：`requirements/cpu.txt`、`requirements/common.txt`、`requirements/cuda.txt`、`rust-toolchain.toml`、`rust/deny.toml`。

这份材料里没有 `.env` 文件、Vault/Terraform 式 secrets 管理；密钥主要通过 GitHub Actions secrets/vars 和 Buildkite 配置传入。

## 部署逻辑在哪跑？

**在 CI runner 里跑，不在应用服务器里跑。**

- GitHub Actions job 跑在 `[self-hosted, linux, x64, vllm-runners]` 或 `ubuntu-latest`。
- Buildkite 脚本跑在 Buildkite agent / K8s pod / 容器里，负责 AMD、CPU、ppc64le、s390x 等硬件测试。
- vLLM 的 artifact 构建由 `build.sh` 和 `docker/build_vllm_ppc64le.sh` 完成；镜像 tag/provenance 由 `docker-build-metadata-args.sh` 生成。
- recipes 站点的发布逻辑在 `recipes-preview.yml`：它只负责向外部 `vllm-project/recipes` dispatch 事件，真正的 preview/sync 由外部仓库和 Vercel 完成。
- **vLLM 本体的生产部署没有在这份切片里出现**。这意味着上线步骤可能在未给出的发布流水线/外部系统中，不能把这套 CI 当成完整生产部署清单。

## 2. Open each of the five files, in boot order

**1（What runs）：`.buildkite/scripts/hardware_ci/run-cpu-distributed-smoke-test.sh` 只声明 2 个分布式冒烟场景，不是生产服务清单。** 对用户来说，这张卡说明 vLLM 至少要能作为 HTTP 服务启动并被压测，而不是先看一份 Compose/k8s 拓扑。脚本用 `vllm serve meta-llama/Llama-3.2-3B-Instruct` 拉起服务，用 `vllm bench serve` 发 20 个随机请求，并以 `-tp=2 -pp=2` 和 `-tp=2 -dp=2` 覆盖张量并行、流水线并行与数据并行组合（L12、L18、L32–L36）。仓库没有给出 Compose、k8s manifest 或 Procfile，因此这里的“运行图”是 CI 冒烟测试，线上部署拓扑不在本仓库的这批文件里。

**2（Image/build）：`.github/workflows/scripts/build.sh` 产出 1 个 Python wheel，并锁定 7 个 CUDA 架构。** 上一张卡看进程如何被拉起；这张卡转向可安装制品如何构建。这里构建的是可安装的 Python 包：脚本用 `python_executable=python$1` 选解释器，用 `MAX_JOBS=1` 限制并行编译避免 OOM，再用 `TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6 8.9 9.0 10.0 12.0"` 指定目标 GPU 架构，最后执行 `setup.py bdist_wheel --dist-dir=dist`（L4、L18、L23、L28）。它先安装 `requirements/build/cuda.txt` 和 `requirements/cuda.txt`（L15），说明这是 CUDA wheel 构建链；Dockerfile 正文不在这次爬取内容中，所以镜像层构建细节在这里是缺口。

**3（What builds and publishes）：`.buildkite/scripts/docker-build-metadata-args.sh` 生成 4 个 provenance build-arg 和 1 个 staging tag，是发布镜像的 CI 元数据出口。** 制品构建完，下一张卡关注发布镜像如何获得可追踪的标签，以及 CI 把构建交给谁。它默认把公开镜像名设为 `vllm/vllm-openai`，把暂存仓库设为 `public.ecr.aws/q9t5s3a7/vllm-release-repo`，再根据 `NIGHTLY` 选择 `nightly-${tag_commit}` 或 `v${release_version}` 形式的 tag（L10–L11、L27–L40）。脚本会发出 `VLLM_BUILD_COMMIT`、`VLLM_BUILD_PIPELINE`、`VLLM_BUILD_URL`、`VLLM_IMAGE_TAG` 四个 `--build-arg`，并打印 `--tag`（L50–L55），但真正 push 镜像不在这个文件里，因此它只负责“发布前元数据”，不负责“发布动作”。

**4（What runs on a deploy）：`.github/workflows/recipes-preview.yml` 把 4 类 PR 生命周期事件转成 2 种外部 dispatch，驱动 Vercel 预览。** 标签定好后，下一张卡关心真正触发环境更新的是哪条链路；这里它落在 recipes 的外部预览部署上。当 `recipes/**` 下的 PR 被 `opened`、`synchronize`、`reopened`、`closed` 时，工作流用 GitHub App token 操作 `vllm-project/recipes`，并通过 `gh api .../dispatches` 发送 `preview-pr` 或 `recipes-updated`（L18–L25、L39–L45、L63–L69）。这说明 vLLM 本身没有在给定文件里提供生产部署脚本；它只把菜谱文档的预览/发布交给外部仓库和 Vercel，模型服务的真实上线由下游或另仓负责。

**5（What glues it together）：`.github/workflows/_reusable-run-ci-command.yml` 需要 2 个显式 secret，并把 `/ci`、`/amd-ci` 评论接到 Buildkite。** 最后，构建、发布和预览都要靠权限与密钥把它们串起来，这张卡看 secrets 和多个环境变量。工作流把 `BUILDKITE_API_TOKEN` 和 `CI_BRANCH_UPDATE_TOKEN` 声明为必需 secret（L5–L9），只接受以 `/ci` 或 `/amd-ci` 开头的 PR 评论（L22–L23），再把 `CI_TRUSTED_USERS`、`BUILDKITE_PIPELINE=ci`、`BUILDKITE_AMD_PIPELINE=amd-ci` 和 GitHub 自带的 `GH_TOKEN` 注入运行环境（L38–L44）。这告诉读者团队把“谁可以触发 CI”和“CI 如何代表用户操作 Buildkite/GitHub”当作安全边界来设计。

## 3. Trace one git push through eight deploy stages

我选最常见的那条发布路径：推送到 `main`/nightly 后，Buildkite 构建并发布 `vllm/vllm-openai` Docker 镜像；ppc64le、AMD 专用镜像是验证分支，不作为主 trace。需要说明：爬到的文件里没有生产 Kubernetes/Compose 的 Deployment 清单，所以“live”在这里指“新镜像 tag 已可被下游拉取”，真正的滚动替换由下游编排器完成。

- **Hop 1（push 触发 CI）**：用户最终拿到的新版本必须能对应到某次提交，所以先把 git push 变成一次可追踪的 CI build。Buildkite 收到 push webhook 后创建 build；仓库里同一动作的可审计入口是 `bk build create --pipeline ci --commit <sha> --branch <branch> --env RUN_ALL=1 --env NIGHTLY=1`（`.buildkite/scripts/trigger-ci-build.sh:183`、`.buildkite/scripts/trigger-ci-build.sh:196`），touches CI。

- **Hop 2（准备构建环境）**：排队只是开始，这一跳把空 runner 变成可编译机器的责任接过来。CI setup 先跑 `sudo apt-get update && sudo apt-get install -y --no-install-recommends build-essential ... cmake ...`（`.github/workflows/scripts/env.sh:9`），并删除 `$AGENT_TOOLSDIRECTORY`、`/usr/share/dotnet` 等缓存垃圾（`.github/workflows/scripts/env.sh:69`），touches CI/config。

- **Hop 3（构建 Python wheel）**：用户最终安装的是 wheel，这一跳把源码变成可安装的 Python 产物。脚本先安装 CUDA/build 依赖 `python$1 -m pip install -r requirements/build/cuda.txt -r requirements/cuda.txt`（`.github/workflows/scripts/build.sh:15`），跑仓库检查 `bash tools/check_repo.sh`（`.github/workflows/scripts/build.sh:25`），最后执行 `$python_executable setup.py bdist_wheel --dist-dir=dist`（`.github/workflows/scripts/build.sh:28`），touches what-runs/artifact。

- **Hop 4（解析镜像身份）**：wheel 只说明“代码是什么”，这一跳负责回答“这次发布叫什么、旧版本如何区分”。helper 计算 nightly 公开 tag `image_tag="${image_name}:nightly-${tag_commit}"`（`.buildkite/scripts/docker-build-metadata-args.sh:29`），以及 staging 坐标 `staging_image_ref="${staging_repo}:${tag_commit}-$(uname -m)${variant_suffix}"`（`.buildkite/scripts/docker-build-metadata-args.sh:25`），并输出 `--build-arg VLLM_IMAGE_TAG` 和 `--tag`（`.buildkite/scripts/docker-build-metadata-args.sh:54`），touches image/config。

- **Hop 5（构建容器镜像）**：用户真正拉取的是镜像而不是源码，这一跳把 wheel、CUDA 运行时和启动入口封成一个可运行镜像。流水线把上一步 helper 输出的 provenance 参数拼进镜像构建：`VLLM_BUILD_COMMIT`、`VLLM_BUILD_PIPELINE`、`VLLM_BUILD_URL`、`VLLM_IMAGE_TAG`，并给 staging ref 打 `--tag`（`.buildkite/scripts/docker-build-metadata-args.sh:50`），touches image。

- **Hop 6（推送暂存镜像）**：镜像构建成功还不等于可发布，这一跳把镜像推到一个可被后续审批/提升读取的暂存仓库。目标仓库默认是 `public.ecr.aws/q9t5s3a7/vllm-release-repo`（`.buildkite/scripts/docker-build-metadata-args.sh:11`），具体 ref 是 `<commit>-<arch>` 形式的 `staging_image_ref`（`.buildkite/scripts/docker-build-metadata-args.sh:25`），touches image。

- **Hop 7（发布前验证/健康门禁）**：暂存镜像可能能构建但不能跑，这一跳负责在公开 tag 前证明它能启动和跑测试。AMD 路径会先做导入预检 `python3 -P -c "import vllm, torch, transformers, ray"`（`.buildkite/scripts/hardware_ci/run-amd-test.sh:192`），再校验 GPU 数量 `assert torch.version.hip and torch.cuda.is_available() and n == $gpus`（`.buildkite/scripts/hardware_ci/run-amd-test.sh:200`），最后在超时保护下执行测试命令 `timeout ... bash -o pipefail -c "$commands"`（`.buildkite/scripts/hardware_ci/run-amd-test.sh:222`），touches CI。

- **Hop 8（公开 tag 切换，交棒给编排器）**：验证通过后，用户侧看到的是公开 tag 指向新镜像 digest；旧容器是否退役由下游编排器滚动替换，不在这些爬取文件里。发布器按 `VLLM_IMAGE_TAG` 指向的 `vllm/vllm-openai:nightly-${tag_commit}` 或 `vllm/vllm-openai:v${release_version}` 切换公开版本（`.buildkite/scripts/docker-build-metadata-args.sh:29`、`.buildkite/scripts/docker-build-metadata-args.sh:39`），注释也明确最终 digest 只有 push 后才知道（`.buildkite/scripts/docker-build-metadata-args.sh:53`），touches deploy。

这条 trace 揭示了典型的“先构建一次、按不可变 commit/tag 逐级验证、最后用 digest 提升”的发布架构：源码、wheel、staging 镜像、公开镜像被拆成不同责任，任何一步失败都不会污染用户可见版本。它也暴露了仓库边界：vLLM 基础设施代码负责把镜像发布到 registry，真正的流量切换和旧容器回收属于下游编排系统。
