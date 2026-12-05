# 基础设施与部署 — LMDeploy

> Lens：`ch15-infrastructure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（docker/build.sh, .github/workflows/docker.yml, .github/workflows/docker_dev.yml, .github/workflows/docker_nightly.yml, .github/workflows/test_docker.yml, builder/manywheel/build_all_lmdeploy_builders.sh, builder/manywheel/build_lmdeploy_builder.sh, lmdeploy/monitoring/docker-compose.yaml…）

## 1. Ask the LLM to map the five files, read two ways

## 先给定位

这个仓库是 **LMDeploy 推理服务/工具链仓库**，不是“给别人部署应用”的部署平台。  
所以它的基础设施地图明显偏向 **(A) 跑平台自己的配置**：构建、测试、发镜像、发包。  
**(B) 平台跑起来部署一个 app 的代码** 很薄，只有一份示例 `k8s/deployment.yaml`。

**最短回答：**

- **配置在哪？**  
  主要在 `.github/workflows/*.yml`（触发条件、矩阵、镜像 tag、secrets）、`docker/install.sh` 与 `docker/prepare_3rdparty_wheel.sh`（镜像内依赖/编译）、`builder/manywheel/*.sh`（builder 镜像参数）、`lmdeploy/monitoring/docker-compose.yaml`（监控栈）、`k8s/deployment.yaml`（示例 app 工作负载）。密钥不在仓库里，走 GitHub Secrets 和 k8s env 占位符。
- **部署逻辑在哪跑？**  
  构建/测试/发布在 **GitHub Actions** 里跑；镜像推到 Docker Hub，Python 包推到 PyPI，nightly 还会同步到内部 registry。  
  **真正的生产部署逻辑不在仓库里**：没有 deploy job、Terraform、Ansible、Helm；`k8s/deployment.yaml` 需要人或外部 CD 手动 `kubectl apply`。

## 五问地图

| # | 问题 | 代表文件 | 最鲜明计数 | 读法 |
|---|---|---|---|---|
| 1 | 跑什么服务/进程 | `lmdeploy/monitoring/docker-compose.yaml` | 2 个服务：`prometheus`、`grafana`；host 网络 | **(A)** 平台自带的可选监控栈 |
| 1 | 跑什么 app 工作负载 | `k8s/deployment.yaml` | 1 个 Deployment、1 副本、1 容器、1 GPU；端口 `23333`；2 个 volume | **(B)** 示例 app 工作负载，不是平台自己执行 |
| 2 | 镜像/构建 | `docker/build.sh`、`docker/install.sh`、`docker/prepare_3rdparty_wheel.sh`、`builder/manywheel/build_lmdeploy_builder.sh`；CI 引用 `docker/Dockerfile*` | 1 个 Python wheel 构建；1 个运行时安装脚本；约 7 类第三方 wheel/deb；builder tag 如 `manylinux_2_28-cuda12.8`；至少 5 个 Dockerfile 路径被引用但内容未提供 | **(A)** 平台镜像/包构建；产出的 `openmmlab/lmdeploy:*` 被 k8s 示例拿去跑 |
| 3 | CI | `.github/workflows/*.yml` | 15 个 workflow；`test_docker.yml` 有 10 个 job 实例（8 矩阵 + Ascend + Jetson）；`pypi.yml` 有 11 个 job 实例 | **(A)** 平台自身的 CI |
| 4 | 发布/部署 | `.github/workflows/docker.yml`、`docker_dev.yml`、`docker_nightly.yml`、`pypi.yml` | 3 个 Docker 发布 workflow + 1 个 PyPI 发布 + 1 个内部 registry 同步；0 个生产 deploy job / Terraform / Ansible / Helm | **(A)** 制品发布；不是生产部署 |
| 4 | 应用部署入口 | `k8s/deployment.yaml` | 1 个手写 manifest；无 Helm chart、无控制器、无自动 rollout | **(B)** 需要人/外部 CD 手动 apply |
| 5 | 配置与密钥 | workflow `env`/`inputs`、`k8s/deployment.yaml`、compose volumes | 约 10 个自定义 GitHub Secrets（Docker Hub、内部 registry、PyPI、飞书）；`vars.OFFLINE_REQUIREMENTS`；k8s 里 `HUGGING_FACE_HUB_TOKEN` 是占位符；没有 `.env` 文件 | **(A)** CI 密钥在 GitHub；**(B)** app 环境变量在 manifest |

## 两读法拆开看

### (A) 跑平台自己的配置

这是仓库里最重的一侧：

- **镜像构建与发布**：`docker.yml`、`docker_dev.yml`、`docker_nightly.yml`
- **镜像测试**：`test_docker.yml`
- **Python 包发布**：`pypi.yml`
- **原生扩展构建**：`linux_x64_gpu.yml`
- **长期测试/评测**：`api_eval.yml`、`benchmark.yml`、`daily_ete_test*.yml`、`mllm_api_eval.yml`、`pr_ete_test.yml`
- **代码质量与仓库维护**：`lint.yml`、`stale.yml`、`.github/scripts/check_lmdeploy.py`
- **可选监控栈**：`lmdeploy/monitoring/docker-compose.yaml`
- **构建脚本**：`docker/build.sh`、`docker/install.sh`、`docker/prepare_3rdparty_wheel.sh`、`builder/manywheel/*.sh`

一句话：它主要是在“造 LMDeploy 这个产品”，不是在“给用户部署 app”。

### (B) 平台跑起来部署 app 的代码

只有一处明显入口：

- `k8s/deployment.yaml`

它干的事很简单：用 `openmmlab/lmdeploy:latest` 镜像跑：

```text
lmdeploy serve api_server internlm/internlm2-chat-7b --server-port 23333
```

然后给 1 张 GPU、16 CPU、64Gi 内存，挂 Hugging Face 缓存和 `/dev/shm`，配 readiness/liveness probe。

但注意：**这个文件不是 LMDeploy 平台执行的部署代码**。它是一份示例 Kubernetes 清单，需要人或外部 CD 系统去 `kubectl apply`。仓库里没有控制器、没有 Helm、没有自动 rollout。

`lmdeploy/intern_decision_encoding.py` 是业务推理代码，不是基础设施，不纳入 A/B 表。

## 缺什么，意味着什么

- **没有 Dockerfile 内容**：工作流引用了 `docker/Dockerfile`、`Dockerfile_dev`、`Dockerfile_ascend_a3`、`Dockerfile.jetson` 等，但这次抓取里没有文件正文。意味着镜像基础层、CUDA 版本、安全更新策略无法从现有材料完整判断，需要补读 Dockerfile。
- **没有生产部署脚本**：没有 `deploy.sh`、`deploy.yml`、Terraform、Ansible、Helm。意味着“推镜像/发包”不等于“上线”；上线是手动或外部系统完成的。
- **没有 `.env` 或 secrets manager 配置**：密钥走 GitHub Secrets、内部 registry 凭据、k8s 环境变量占位符。意味着仓库本身不保存明文密钥，这是好事，但也说明部署配置不完整可复现。
- **没有主 app 的 Compose/Procfile/systemd**：`docker-compose.yaml` 只管监控，不管 LMDeploy 主服务。主服务示例走 k8s manifest。
- **(B) 侧没有“部署平台”代码**：LMDeploy 是推理运行时，不是替用户做部署编排的 PaaS。

## 2. Open each of the five files, in boot order

**1（当前运行）：`k8s/deployment.yaml` 定义 1 个 1 副本的模型服务；`lmdeploy/monitoring/docker-compose.yaml` 另有 2 个监控服务。**  
从清单看，实际要跑的是 GPU 推理服务：Deployment 叫 `internlm2-chat-7b`，`replicas: 1`（L8），容器镜像 `openmmlab/lmdeploy:latest`（L20），启动命令是 `lmdeploy serve api_server internlm/internlm2-chat-7b --server-port 23333`（L25），并申请 1 张 `nvidia.com/gpu`（L37）。监控不在 k8s 里，`lmdeploy/monitoring/docker-compose.yaml` 用 `prometheus` 和 `grafana` 两个服务做指标采集与看板（L4、L14），且用 `network_mode: host` 直接占宿主网络（L7、L17）。这说明团队把“模型服务”和“监控栈”分开管理，服务定义还靠 hostPath 把宿主机 Hugging Face 缓存挂进容器（L59-L67），更像单机/手工运维的推理部署，而不是自带完整平台编排的微服务集群。

**2（镜像/构建）：`docker/install.sh` 组装镜像并强制 4 个预编译 wheel；`docker/build.sh` 负责 1 个 lmdeploy wheel。**  
镜像怎么造出来，是这张卡要回答的新问题；抓取清单里没有 Dockerfile 正文，但脚本已经把安装顺序写死。`docker/install.sh` 先按 `CUDA_VERSION_SHORT` 选 `cuda-minimal-build-12-6/12-8/13-0`（L47-L52），再用 `PYTORCH_CUDA_VERSION` 从 PyTorch 官方索引装 `torch`/`torchvision`（L72-L77），最后强制检查 `deep_ep`、`deep_gemm`、`flash_attn_3`、`lmdeploy_router` 四个 wheel 必须存在（L88-L94），并用 Python 断言校验 torch CUDA 与 NCCL 版本匹配（L122-L154）。`docker/build.sh` 只做一件事：按 CUDA 大版本装 `nvidia-nccl-cu13` 或 `nvidia-nccl-cu12`（L5-L9），然后 `python3 -m build` 产出 lmdeploy wheel（L11）。`docker/prepare_3rdparty_wheel.sh` 则从 GitHub 源码构建 DeepEP、DeepGEMM、FlashMLA、fast_hadamard_transform、flash_attn_3、router wheel 和 GDRCopy deb，说明这是高度 CUDA 相关的产品，团队最怕的是二进制兼容性和构建环境漂移，而不是普通 Python 包安装。

**3（构建与发布）：`.github/workflows/docker.yml` 发 3 种镜像变体；`.github/workflows/pypi.yml` 发 10 个 wheel 构建。**  
镜像造好后由谁搬到 registry，是这张卡的新问题。`.github/workflows/docker.yml` 用 `matrix` 同时构建 `cu130` 和 `cu128` 两个 CUDA 变体（L41-L46），把镜像发到 `openmmlab/lmdeploy:latest-${tag_suffix}`（L50-L51），构建命令直接引用 `docker/Dockerfile` 并执行 `docker push`（L94-L95），另有一个 `publish_ascend_docker_image` job 构建 `openmmlab/lmdeploy:ascend` 的 ARM64 镜像（L111、L157-L158）。发布链还包括 `docker_nightly.yml` 的 `nightly-cu12.8`/`nightly-test-cu12.8`（L20-L21）和 `docker_dev.yml` 的 `dev-cu12.8`，以及 `pypi.yml` 在 Linux/Windows 各 5 个 Python 版本上构建 wheel 后 `twine upload`（L16、L64、L117）。这说明团队提供的不止一个镜像，而是 CUDA 版本、Ascend、nightly、dev、PyPI 多通道发布；CI 是真正的发布入口，且用 `environment: 'prod'` 和 Docker Hub/PyPI secrets 控制上线权限。

**4（部署执行）：没有 deploy 脚本；只有 `k8s/deployment.yaml` 这 1 份静态清单。**  
发布之后由谁把新版本真正推到运行环境，是这张卡的新问题；答案基本是空白。仓库里没有 `deploy.sh`、Helm chart、Argo CD/Flux、Terraform 或 `kubectl apply` 步骤；`docker.yml` 到 `docker push` 就结束了（L94-L95、L157-L158），`k8s/deployment.yaml` 只是静态清单，镜像还写死为 `openmmlab/lmdeploy:latest`（L20）。这意味着从“镜像已发布”到“线上 pod 更新”之间靠人工或仓库外系统完成，没有版本提升、健康检查后的回滚，也没有按环境分层的部署参数；对读者来说，这个 repo 更像构建与测试仓库，不是完整 CD 仓库。

**5（配置与密钥）：`k8s/deployment.yaml` 注入 1 个模型 token；CI 至少依赖 3 类 GitHub secrets。**  
运行和发布都绕不开配置与密钥，这是最后一张卡。`k8s/deployment.yaml` 只暴露一个模型下载变量 `HUGGING_FACE_HUB_TOKEN`，而且值是 `"{{HUGGING_FACE_HUB_TOKEN}}"` 占位符（L26-L28），说明真实 token 在 apply 前由外部替换。CI 里则直接读 GitHub secrets：Docker Hub 用 `DOCKERHUB_USERNAME`/`DOCKERHUB_TOKEN`（`docker.yml` L83-L84），PyPI 用 `pypi_password`（`pypi.yml` L117），nightly 内网同步用 `INNER_DOCKER_REGISTRY`、`CLUSTER_DOCKERHUB_USERNAME`、`CLUSTER_DOCKERHUB_TOKEN`（`docker_nightly.yml` L90-L91、L96）。没有 `.env` 文件、没有 Vault/Secrets Manager 的引用；配置主要靠环境变量和 CI secret 注入，简单直接，但也意味着密钥轮换和审计依赖 GitHub 与集群操作流程。

## 3. Trace one git push through eight deploy stages

我选这个仓库最常走的部署路径：向 `main` 推送非文档/非测试代码后，触发 `publish-docker`，构建并发布 CUDA Docker 镜像。需要先说明一个关键事实：仓库里的 `k8s/deployment.yaml` 只声明了生产期望状态，**没有**在 CI 里自动执行 `kubectl apply` / rollout 的脚本；所以最后一跳是消费侧行为，不是 CI 自动完成的，这也是这条流水线最值得注意的断点。

- **Hop 1（触发推送）**：一次普通的 `git push` 先决定“有没有新版本需要发布”。`on.push.branches: main` 和 `on.push.tags: v*.*.*` 让 GitHub 接收推送 webhook，路径过滤放行 `"**"` 但排除 `docs/**`、`tests/**`、`k8s/**` 等（`.github/workflows/docker.yml:3-21`），触及 `CI`。

- **Hop 2（启动受保护构建并检出代码）**：现在 CI 要把这次提交变成一次可重复的生产构建，并拿到与这次推送对应的代码。工作流进入 `publish_docker_image` 的矩阵任务，`environment: 'prod'` 让它走生产环境保护/密钥，`actions/checkout@v4` 按 `repo_ref` 拉代码（`.github/workflows/docker.yml:36-56`），触及 `CI`。

- **Hop 3（准备 runner 并登录镜像仓库）**：构建要能跑起来，先得有足够磁盘、CUDA 编译所需交换区和 Docker Hub 凭据。流程执行 `free-disk-space`、`sudo swapon /swapfile-lmdeploy-build`、`docker info`，然后用 `docker/login-action@v2` 登录 Docker Hub（`.github/workflows/docker.yml:57-87`），触及 `CI` 和 `config`。

- **Hop 4（并行构建 CUDA 镜像）**：对用户来说，这一步决定最终能不能拿到可运行的 GPU 镜像；CI 现在按 CUDA 版本把代码烤成两个镜像。矩阵展开为 `cu130 -> cu13.0` 和 `cu128 -> cu12.8`，执行 `docker build . -f docker/Dockerfile -t ${TAG} --build-arg CUDA_VERSION=${CUDA_BUILD_TARGET}`，其中 `TAG` 是 `openmmlab/lmdeploy:latest-${tag_suffix}`（`.github/workflows/docker.yml:41-51,94-97`），触及 `image`。

- **Hop 5（推送版本化镜像标签）**：构建产物要离开 runner，进入所有部署环境都能拉取的镜像仓库。两个矩阵任务分别执行 `docker push $TAG`，即推送 `openmmlab/lmdeploy:latest-cu13.0` 和 `openmmlab/lmdeploy:latest-cu12.8`（`.github/workflows/docker.yml:98`），触及 `image`。

- **Hop 6（提升 `latest` 指针并处理发布标签）**：真正让默认部署入口切到新版本的是标签提升，而不是单次 push。只有 `endsWith(env.TAG, 'latest-cu12.8')` 时，才执行 `docker tag $TAG openmmlab/lmdeploy:latest` 并 `docker push openmmlab/lmdeploy:latest`；如果是 `v*.*.*` tag push，还会额外推 `RELEASE_TAG`（`.github/workflows/docker.yml:99-112`），触及 `image` 和 `deploy`。

- **Hop 7（Kubernetes 拉取新镜像并启动新 Pod）**：现在进入消费侧，集群要把镜像变成真正提供推理服务的进程。`k8s/deployment.yaml` 声明 `image: openmmlab/lmdeploy:latest`，容器启动命令是 `lmdeploy serve api_server internlm/internlm2-chat-7b --server-port 23333`（`k8s/deployment.yaml:20,25`），触及 `deploy`。但 Docker Hub 推送不会自动触发 Kubernetes 滚动更新；必须有外部 rollout、`kubectl apply` 或 Pod 重建，仓库本身没有这段自动化。

- **Hop 8（健康检查通过，旧 Pod 退休）**：新版本不能立刻接流量，必须先证明自己能响应端口。`readinessProbe` 用 `tcpSocket: port main`，`initialDelaySeconds: 400`；`livenessProbe` 的 `initialDelaySeconds` 是 `900`（`k8s/deployment.yaml:42-57`），触及 `deploy` 和 `config`。新 Pod 通过 readiness 后，Deployment 才会终止旧 Pod；如果外部没有显式触发 rollout，所谓“新版本 live”只会在下次 Pod 重建时偶然发生。

这段 trace 揭示的核心架构问题是：CI 把“构建并发布镜像”做得很完整，但生产部署的最后一公里没有放进仓库，`openmmlab/lmdeploy:latest` 这个可变标签又把“发布镜像”和“切换线上版本”解耦了。结果是一次成功的 GitHub Actions 只证明镜像已进仓库，不证明生产已经滚动到新版本；真正要可靠上线，还需要显式的 rollout 触发、版本固定和回滚策略。
