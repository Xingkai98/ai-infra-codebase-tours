# 基础设施与部署 — TensorRT-LLM

> Lens：`ch15-infrastructure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（.github/workflows/blossom-ci.yml, .github/workflows/request-nvskills-ci.yml, docker/common/install_ci.sh, docker/common/install_cmake.sh, docker/common/sh_env_wrapper.sh, agent-flow/agent_flow/workflows/trtllm_modeling_v2/infra/compute/scripts/incremental_build.sh, .devcontainer/docker-compose.override-example.yml, .devcontainer/docker-compose.yml…）

## 1. Ask the LLM to map the five files, read two ways

先给结论：这个 repo 不是“自带生产部署”的 Web 服务，而是 TensorRT-LLM 的构建、CI、镜像发布基础设施。  
**A 读法**是让 GitHub Actions、Jenkins、开发容器这套平台自己跑起来；**B 读法**是平台拿来构建、测试、推送 TensorRT-LLM 镜像的代码。真正的线上编排不在 repo 里。

| # | 问题 | 文件（答案） | 最显眼数量 | 读法 |
|---|---|---|---|---|
| 1 | What runs? | `.devcontainer/docker-compose.yml`（本地开发）；`.github/workflows/*.yml`（CI jobs）；`jenkins/BuildDockerImage.groovy`（Jenkins pod） | 1 个 dev 服务 `tensorrt_llm-dev`；15 个 GitHub workflow；Jenkins build pod 2 个容器（`docker` + `jnlp`） | **(A)** 运行平台本身 |
| 2 | Image / build? | `docker/Makefile` 主入口；`docker/common/install_cmake.sh`、`sh_env_wrapper.sh`、`detect_rootless.sh`；`agent-flow/.../incremental_build.sh` | 20+ 个 make target；CMake 4.0.3；多阶段 `Dockerfile.multi` 的 devel/tritondevel/tritonrelease/wheel/release；增量脚本 1 套（锁 + spool + inode refresh） | **(B)** 平台造镜像 |
| 3 | CI? | `.github/workflows/blossom-ci.yml` 核心；`jenkins/BuildDockerImage.groovy`；`docker/common/install_ci.sh` | 15 个 workflow；1 个自托管标签 `blossom`；1 个 Jenkins 构建 pipeline；CI 镜像装 6 个 ssh/rsync 包 | **(A)** CI 编排（构建产物时跨到 B） |
| 4 | Deploy? | `docker/Makefile` 的 `%_push`；`jenkins/BuildDockerImage.groovy` | 2 类 registry：Artifactory staging、NGC staging/release；0 个 K8s Deployment/Helm/Terraform/Ansible | **(B)** 发布应用镜像 |
| 5 | Config & secrets? | `.github/workflows/*.yml`；`jenkins/BuildDockerImage.groovy`；`docker/Makefile` | 12 个显式 GitHub secret + 3 个 repo variable；1 个 K8s imagePullSecret `trtllm-artifactory`；2 个 BuildKit secret `github_clone_token`、`artifactory_netrc` | **(A)** CI 密钥 + **(B)** 构建密钥 |

**缺什么，以及意味着什么**

- **缺生产部署配置**：这批文件里没有 `kubectl apply`、Helm chart、Terraform、Ansible、Argo CD、systemd unit。含义是：镜像推到 staging 后，线上发布由外部 NGC/K8s 平台接手；这个 repo 只保证“造得出来、测得过、推得上去”。
- **没有 committed `.env`**：devcontainer 用本地环境变量 `${DEV_CONTAINER_IMAGE}`、`${SOURCE_DIR}`、`${LOCAL_HF_HOME}`；CI 用平台 secret/vars。  
- `docker-compose.override-example.yml` 只是示例，默认不挂数据卷。

**配置在哪？**

大部分不在 repo 的 `.env` 里，而在平台设置里：

- GitHub Actions 的 secrets/vars 在仓库设置里，例如 `BLOSSOM_KEY`、`NVSKILLS_CI_DISPATCH_TOKEN`、`TRTLLM_AGENT_SHARED_TOKEN`、`ARTIFACTORY_TOKEN`、`GOGGLES_*`。
- Jenkins 用凭据库，例如 `default-llm-repo`、`LLM_ARTIFACTS_CREDENTIALS_ID`。
- Kubernetes 用 `trtllm-artifactory` 这个 imagePullSecret 拉私有镜像。
- 构建 token 走 BuildKit secret（构建时临时注入，不写进 `docker history`）。
- `docker/Makefile` 里是一堆可覆盖的默认值，如 `BASE_IMAGE`、`NGC_STAGING_REPO`、`PUSH_TO_STAGING`。

**部署逻辑在哪跑？**

- **CI 触发**在 GitHub Actions：`ubuntu-latest` 是 GitHub 托管 runner，`blossom` 是自托管 runner，`linux-amd64-cpu4` 是专用/自托管 runner。
- **镜像构建/推送**由 Jenkins 在 Kubernetes 上动态起 pod：cloud `kubernetes-cpu`、namespace `sw-tensorrt`、node selector `nvidia.com/node_type: builder`；build 容器是 privileged Docker-in-Docker（在容器里再跑 Docker 来构建镜像）。
- 具体执行落在 `docker/Makefile` 的 `%_build` / `%_push`。生产环境的滚动更新、回滚不在这个 repo 里。

## 2. Open each of the five files, in boot order

**1（What runs）：`.devcontainer/docker-compose.yml` 只定义 1 个开发容器服务。**
对第一次进 repo 的人来说，最该先知道的是“本地到底起什么”；在给出的静态清单里，唯一像“运行清单”的是 Compose（把容器服务写进 YAML 的启动清单）开发容器，不是生产服务。服务名是 `tensorrt_llm-dev`（L3），镜像从 `${DEV_CONTAINER_IMAGE}` 来（L4），并预留所有 NVIDIA GPU（L16-L22）；源码和 HF 缓存分别挂到 `/workspaces/tensorrt_llm` 和 `/huggingface`（L24-L26），`CCACHE_DIR` 指向 repo 内缓存（L28-L30）。最后用 `sleep 1000` 让容器常驻（L33），说明这是开发环境而非部署单元。

**2（Image/build）：`docker/Makefile` 用 5 个 stage 组织镜像构建。**
对第一次构建的人来说，最关心的是“一条命令能不能复现镜像”；上一张卡说的是开发时跑什么，这张卡换成“代码怎样变成镜像”，入口是 `docker/Makefile`。它从 `Dockerfile.multi` 里读 `BASE_IMAGE`（L2），用 `STAGE` 选择 `devel`、`tritondevel`、`tritonrelease`、`wheel`、`release` 五个构建阶段（L201-L210），并最终执行 `docker buildx build ... --file Dockerfile.multi`（L107-L134）。实际 Dockerfile 没有出现在抓取结果里，所以只能确认构建入口和阶段名，不能确认每一层装了哪些依赖；`IMAGE_WITH_TAG`（L36）和 `--tag`（L135）说明镜像名和 tag 是构建时的关键参数。

**3（What builds and publishes）：`jenkins/BuildDockerImage.groovy` 定义 2 个镜像名。**
对使用镜像的人来说，关键是它最后会出现在哪个仓库；这张卡的新问题是“谁把构建结果送出去”，答案是 Jenkins（CI，自动构建和发布用的服务器）而不是 GitHub Actions。文件里 `IMAGE_NAME` 指向 Artifactory（内部制品仓库）的 `tensorrt-llm-staging`（L23），`NGC_IMAGE_NAME` 再给它加 `/ngc` 命名空间（L24），拉取镜像用 `ARTIFACTORY_IMAGE_PULL_SECRET`（L26）；`LLM_ARTIFACTS_PRIMARY` 只允许 `aws` 或 `urm`（L47），发布凭据由 `LLM_ARTIFACTS_CREDENTIALS_ID` 提供（L57）。这说明团队把“构建产物”和“镜像发布”分开管理，`IMAGE_NAME` 和 `NGC_IMAGE_NAME` 分别对应普通 staging 和 NGC 命名空间；GitHub Actions 的 `blossom-ci.yml` 只是 `/bot run` 的人工入口（L37-L53）。

**4（What runs on a deploy）：没有 deploy script；最接近的是 `docker/Makefile` 的 2 种 push 模式。**
对要上线的人来说，最关心的是“新版本怎么推、旧版本怎么退”；这张卡问“部署时跑什么”，但这个 repo 没有 Terraform、Ansible、K8s Deployment 或 `deploy.sh`，所以它不负责把容器启动到服务器上。最接近的是 `%_push`：`PUSH_TO_STAGING=0` 时直接 `docker push`（L141-L145），`PUSH_TO_STAGING=1` 时先用 `rewrite_tag` 把 `/tensorrt-llm:` 改成 `/tensorrt-llm-staging:` 再推（L91-L93、L146-L151）。这暗示发布方式是“推镜像 tag”，不是“跑服务”；回滚也只能靠重新推旧 tag，文件里没有自动回滚逻辑。

**5（What glues it together）：`docker/Makefile` 用 2 个 BuildKit secret 管凭据。**
对维护构建的人来说，最怕 token 泄漏；最后一张卡看“配置和密钥怎么粘住构建”，`docker/Makefile` 把敏感信息从普通 build arg 里拿出去。`GITHUB_CLONE_TOKEN` 用于 GitHub clone（L54-L58），`ARTIFACTORY_NETRC` 用于 Artifactory 认证（L59-L64），而 `GITHUB_MIRROR` 用来换下载源（L53）。前两个分别变成 `--secret id=github_clone_token` 和 `--secret id=artifactory_netrc`（L70-L71），并在 `docker buildx build` 时传入（L109-L110）。注释明确说 build-arg 的值会留在 `docker history` 里，所以团队选择 BuildKit secret（构建时临时注入、不写进镜像历史的密钥）；这说明团队把构建可复现和凭据安全当成基础设施的一部分。

## 3. Trace one git push through eight deploy stages

这个仓库没有常驻的 Web 服务，它最典型的"部署"是**把一次提交变成用户能 `docker pull` 的镜像**。下面走的是最常用的一条路径（PR 评论触发 → Jenkins 构建 → 暂存仓库 → 提升到 NGC 正式仓库），八跳从触发一直走到"新版本可拉取、旧镜像失去名字"。

- **Hop 1（触发：一条 PR 评论）**：对一个想改代码的人来说，这条评论是他启动整条发布链路的唯一入口。维护者在 PR 下评论 `/bot run --ok-to-test-commit <40 位 sha>`，GitHub 的 `issue_comment` 事件（"有人新建了评论"）唤醒 `Blossom-CI` workflow：`on: issue_comment: types: [created]`（`.github/workflows/blossom-ci.yml:40-42`），触及 **CI**。

- **Hop 2（鉴权：这句话算不算数）**：上一跳只知道"有人说了句话"，这一跳才有新职责——判断这个人有没有资格占用构建集群。`Authorization` job 跑在自托管 runner `blossom` 上，`if:` 先匹配命令前缀（`/bot run`、`/bot skip --comment`、`/bot reuse-pipeline`、`/bot kill`），再用 `contains(fromJson('["2ez4bz", ...]'), github.actor)` 比对评论者白名单（`.github/workflows/blossom-ci.yml:53-60`）；通过后 step `Check if comment is issued by authorized person` 执行 `blossom-ci`，带 `OPERATION: 'AUTH'` 和 `REPO_KEY_DATA: ${{ secrets.BLOSSOM_KEY }}`，把解析出的 `repo` / `ref` / `args1..3` 作为 job output `args` 传给下游（`.github/workflows/blossom-ci.yml:56-57`），触及 **CI**。

- **Hop 3（交接：从 GitHub 换到 Jenkins）**：从这里开始事情离开 GitHub，进入真正有机器的那一侧；这一跳的职责是把一段 JSON 翻译成构建集群里的一张工单。`Vulnerability-scan` job 用 `fromJson(needs.Authorization.outputs.args).repo` 和 `.ref` 检出代码，然后 step `Run blossom action` 调用 `NVIDIA/blossom-action@main`，把 `args1` / `args2` / `args3` 原样传下去；紧随其后的 `Job-trigger`（`name: Start ci job`）启动真正的 Jenkins 任务（`.github/workflows/blossom-ci.yml`，jobs `Vulnerability-scan` 与 `Job-trigger`），触及 **deploy**（调度）。

- **Hop 4（准备构建机：一个用完就扔的 Pod）**：构建需要一个能随便折腾、坏了就丢的地方，所以这一跳向 Kubernetes（集群调度系统）申请一台一次性机器。`createKubernetesPodConfig("build", arch)` 在 `sw-tensorrt` namespace 里拼出 Pod：`nodeSelector` 要求 `nvidia.com/node_type: builder`，业务容器是特权模式的 docker-in-docker 镜像 `artifactory.nvidia.com/sw-tensorrt-llm-docker-local/tensorrt-llm:202608172149_docker_dind_mtu_helper`，`command: ['/usr/local/bin/dind-mtu']`、`args: ['start']`，并把 PVC `sw-tensorrt-pvc` 挂到 `/mnt/sw-tensorrt-pvc` 充当 ccache（编译缓存，让重复编译不必从头开始）（`jenkins/BuildDockerImage.groovy:160-230`），触及 **what-runs**。

- **Hop 5（构建镜像：把 commit 变成可运行的东西）**：机器有了，这一跳才真正把代码变成镜像。`docker/Makefile` 的 `%_build` 先 `docker pull $(BASE_IMAGE):$(BASE_TAG)`（`docker/Makefile:96-98`），再跑 `docker buildx build --pull --load --file Dockerfile.multi --target $(STAGE) --build-arg GIT_COMMIT=$(git rev-parse HEAD) --secret id=github_clone_token,env=GITHUB_CLONE_TOKEN --tag $(IMAGE_WITH_TAG)`（`docker/Makefile:100-132`、secret 定义在 `:70-71`）：commit id 被烤进镜像所以产物可追溯，`--target` 决定只构建到 `devel` / `wheel` / `release` 哪一层，凭据走 BuildKit secret（构建期临时挂载，不会留在 `docker history` 里）。镜像内部装环境的三个脚本是：`install_ci.sh` 读 `/etc/os-release` 的 `ID=` 决定用 apt 还是 dnf（`docker/common/install_ci.sh:20-47`），`install_cmake.sh` 从 `$GITHUB_MIRROR` 或 github.com 取 `cmake-4.0.3-linux-$(uname -m)` 解到 `/usr/local` 并把 `export PATH=/usr/local/cmake/bin:$PATH` 追加到 `${ENV}`（`docker/common/install_cmake.sh:12-29`），`sh_env_wrapper.sh` 在 source 基础镜像的 shinit 时临时关掉 `set -x` 再恢复（`docker/common/sh_env_wrapper.sh:20-40`），触及 **image**。

- **Hop 6（推暂存仓库：产物先离开构建节点）**：镜像躺在构建机上没人能用，这一跳把它搬到别的机器读得到的地方。`%_push` 在 `if [ $(PUSH_TO_STAGING) = 1 ]` 分支里先改名再推——`rewrite_tag` 就是 `sed "s/\/tensorrt-llm:/\/tensorrt-llm-staging:/g"`——然后 `docker push $(call rewrite_tag)`，这样一次普通构建**不会覆盖**正式名字下的镜像（`docker/Makefile:137-148`、`:91-94`），落点是 `artifactory.nvidia.com/sw-tensorrt-llm-docker-local/tensorrt-llm-staging`（`jenkins/BuildDockerImage.groovy:23`），触及 **image**（发布）。

- **Hop 7（提升到 NGC：同一批比特换个名字再发一遍）**：暂存仓库里的东西用户还拉不到，这一跳的职责是改仓库、改 tag，而不是重新编译。`ngc-devel_%` 打开多架构构建 `DOCKER_BUILD_OPTS = --pull --builder=multi-builder --platform linux/arm64,linux/amd64`，目标仓库 `IMAGE_NAME = $(NGC_STAGING_REPO)`（即 `nvcr.io/nvstaging/tensorrt-llm`），`IMAGE_TAG = $(TRT_LLM_VERSION)`，而 `ngc-devel_push` 只把 `DOCKER_BUILD_ARGS` 补成 `--push`（`docker/Makefile:241-247`、`:73`）；`ngc-release_%` 再拿 `DEVEL_IMAGE = $(NGC_STAGING_REPO)/devel:$(TRT_LLM_VERSION)` 当作 `release` 阶段的底座——正式镜像**基于暂存镜像的 tag** 构建，源头只有一份（`docker/Makefile:252-255`），最终去向由 `NGC_REPO ?= nvcr.io/nvidia/tensorrt-llm` 和 `NGC_AUTO_REPO`（按 `NGC_USE_STAGING` 在暂存/正式间切换，默认 `0` 即正式）决定（`docker/Makefile:74-76`），触及 **config**。

- **Hop 8（新版本上线，旧镜像退场）**：对用户来说最后一步只是 `docker pull nvcr.io/nvidia/tensorrt-llm:<TRT_LLM_VERSION>` 拿到一个新 digest（镜像摘要，唯一标识一份不可变内容）；对旧版本来说则是"失去名字"——没有 tag 指向它，registry 回收前它一直躺在那里，全程没有任何"停容器"的动作（`docker/Makefile:74-76`、`:241-244`）。同一轮 CI 还会把测试结果写回 commit status `blossom-ci`（`.github/workflows/l0-test.yml` 的 `Upload-Test` job 内 `Update commit status` 步骤），作为"这个版本可以算好的"的外部标记，触及 **deploy**。

这条 trace 里没有任何一步在"停掉旧版本"——因为部署单位是不可变的镜像摘要，"下线"退化成"把一个 tag 移走"，所以回滚只是重新指向旧 digest，代价极低，但也就没有健康检查那样的安全网。真正复杂的地方是信任被切成了三段：GitHub Actions 只做鉴权和排队，Jenkins + K8s 才握有构建权限，两个 registry 负责发布；跨边界流动的只有一小段 JSON（`args`）和 tag 名，镜像本身直到第 6 跳才第一次离开构建节点。`PUSH_TO_STAGING=1` 的改名逻辑说明作者刻意把"构建"和"发布"拆成两次写操作，代价是一次构建可能在推送成功后、提升前失败，留下一个没人引用的暂存镜像。
