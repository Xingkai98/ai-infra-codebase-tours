# 基础设施与部署 — Triton Server

> Lens：`ch15-infrastructure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（.github/workflows/request-nvskills-ci.yml, deploy/gke-marketplace-app/server-deployer/build_and_push.sh, .github/workflows/codeql.yml, .github/workflows/pre-commit.yml, deploy/k8s-onprem/Chart.yaml, deploy/k8s-onprem/README.md, deploy/k8s-onprem/dashboard.json, deploy/k8s-onprem/values.yaml…）

## 1. Ask the LLM to map the five files, read two ways

> 一句话：这个仓库的主线是 **Triton Inference Server 的容器启动、CI 质量门禁、以及给用户用的 Helm/GKE 部署包**。它不是“一个 Web 服务 + docker-compose”的结构；输入里没有 Compose，也没有自动 CD 的 workflow。

| # | 清单问题 | 回答文件 | 最显著计数 | 读法 |
|---|---|---|---|---|
| 1 | What runs? 平台自身容器 | `docker/cpu_only/nvidia_entrypoint.sh` + `docker/entrypoint.d/*` | 1 个入口 + 4 个片段（2 个空）；按字母序执行；无参数进 `bash`，有参数 `exec "$@"`；`AIP_MODE` 非空时前置 `tritonserver` | **(A)** 跑平台自身镜像 |
| 2 | What runs? 用户集群里的 app | `deploy/k8s-onprem/Chart.yaml`/`values.yaml`；`deploy/oci/Chart.yaml`/`values.yaml` | onprem：1 个 Triton + 2 个 Helm 依赖（Traefik、Prometheus Adapter）；OCI：1 个 replica + `LoadBalancer` + OCI 对象存储 | **(B)** 平台给用户部署的 app |
| 3 | Image / build? | `deploy/gke-marketplace-app/server-deployer/build_and_push.sh` | 拉 1 个 NGC 镜像；Triton 打/推 3 个 tag；build 1 个 deployer 镜像，推 2 个 tag | **(B)** GKE Marketplace 部署包构建 |
| 4 | CI? | `.github/workflows/request-nvskills-ci.yml`、`codeql.yml`、`pre-commit.yml` | 3 个 workflow / 3 个 job；CodeQL 1 种语言 `python`；pre-commit 只检查 PR 改动文件；request 委托 `NVIDIA/skills` 的 reusable workflow | **(A)** 仓库自身质量门禁 |
| 5 | 测试 / QA? | `qa/L0_client_build_variants/test.sh`、`qa/L0_dyna_implicit_state/test.sh`、`qa/L0_implicit_state/test.sh`、`qa/L0_model_namespacing/test.sh`、`qa/L2_build_presets/test.sh` | 5 个 QA 脚本；覆盖 client 构建变体、隐式状态、模型命名空间、build presets | **(A)** 平台自身测试 |
| 6 | Deploy? | `deploy/k8s-onprem/README.md`、`deploy/oci/README.md`、`deploy/gke-marketplace-app/server-deployer/build_and_push.sh` | 2 套 Helm 安装路径；1 个 GKE build/push 脚本；0 个 CD workflow | **(B)** 部署用户 app；但执行是手动 Helm / 手动推镜像 |
| 7 | Config & secrets? | `deploy/k8s-onprem/values.yaml`、`deploy/oci/values.yaml`、`.github/workflows/request-nvskills-ci.yml` | onprem：3 个 tag、2 个暴露端口、autoscaling 1-3；OCI：1 个 replica、3 个 secret 字段；CI：1 个 secret + 2 个 vars | **(A)+(B)**：CI secret 属 A；Helm values 属 B |
| 8 | 监控看板（补充） | `deploy/k8s-onprem/dashboard.json`、`deploy/oci/dashboard.json` | 2 个 Grafana dashboard；指标来自 Prometheus 的 `nv_inference_*` | **(B)** 随 app 交付的监控 |
| 9 | 压测/样例（非部署主链） | `deploy/gke-marketplace-app/benchmark/perf-analyzer-script/perf_query.sh`、`deploy/gke-marketplace-app/client-sample/perf_analyzer_grpc.sh` | 2 个脚本；分别走 HTTP 和 gRPC | 不属于 A/B 部署主链，属于部署后验证/样例 |

**缺什么，以及意味着什么：**
- 没有 Compose / systemd：主要运行方式是 Kubernetes + Helm，不是单机多服务。
- 输入里没有 Dockerfile：镜像构建细节看不到；`build_and_push.sh` 只显示 pull/tag/push 和 `docker build ... deployer .`。
- 没有 CD workflow：README 写的是手动 `helm install`，镜像推送靠脚本；没有自动发布、回滚或晋升流程。
- 没有 secrets manager：OCI 凭据只是 `values.yaml` 占位，CI secret 放在 GitHub。

## 配置住哪里？

- **仓库自身 CI**：`.github/workflows/*.yml`；密钥/变量在 GitHub repo secrets/vars，例如 `NVSKILLS_CI_DISPATCH_TOKEN`、`NVSKILLS_SIGNATURE_PUSH_ACTOR`、`NVSKILLS_SIGNATURE_COMMIT_TITLE`。
- **容器启动**：`docker/entrypoint.d/*` 读环境变量 `NVIDIA_CPU_ONLY`、`TRITON_SERVER_CPU_ONLY`、`AIP_MODE`。
- **用户部署**：`deploy/k8s-onprem/values.yaml` 和 `deploy/oci/values.yaml`；OCI 的 `secret.region/id/key` 是占位，真实值必须由用户覆盖。

## 部署逻辑在哪里跑？

- **CI**：在 GitHub Actions 的 `ubuntu-latest` 上跑。
- **容器入口**：在 Triton 镜像内跑。
- **Helm 部署**：在用户 K8s 集群里跑，例如 `helm install example ./deploy/k8s-onprem` 或 OCI 目录下的 `helm install example .`。
- **GKE Marketplace 镜像构建/推送**：在 `build_and_push.sh` 里用 `gcloud` + `docker` 跑，推到 `gcr.io/<project>/tritonserver`；真正的生产 CD 不在输入里，说明是手动或外部流水线。

## 2. Open each of the five files, in boot order

**1（What runs）：`deploy/k8s-onprem/Chart.yaml` 声明了 2 个运行时依赖，`values.yaml` 把 Triton 推理服务跑在 Kubernetes 上。**
用户最终拿到的是一个可扩缩的模型推理 HTTP/gRPC 端点，而不是单个容器；Triton 是模型推理服务，客户端通过 HTTP/gRPC 让模型做预测。`Chart.yaml` 的 chart 名是 `triton-inference-server`（L27），依赖 `traefik` 做负载均衡（L30-L34）和 `prometheus-adapter` 做自动扩缩（L35-L39）；`values.yaml` 里 `tags.autoscaling`/`tags.loadBalancing` 默认都是 `true`（L27-L30），镜像为 `nvcr.io/nvidia/tritonserver:26.11-py3`（L32-L37），并暴露 `triton-http`/`triton-grpc`（L43-L54）。这说明团队把 Triton 当作需要负载均衡和自动扩缩的在线服务来交付；输入中没有 Compose 或原始 Deployment YAML，运行时入口被 Helm（Kubernetes 的包管理器）包起来了。

**2（Image/build）：`deploy/gke-marketplace-app/server-deployer/build_and_push.sh` 用 5 次 push 发布 2 类镜像。**
接下来看镜像来源：脚本不编译 Triton 本体，而是拉取 NGC 预构建镜像 `nvcr.io/nvidia/tritonserver:26.11-py3`（L34），再按 `REGISTRY`、`APP_NAME=tritonserver`、`MAJOR_VERSION=2.67`、`MINOR_VERSION=2.75.0`、`NGC_VERSION=26.11-py3`（L28-L32）重打成 3 个 Triton 标签并推送（L36-L42）。然后它从当前目录 `docker build` 出 `deployer` 镜像（L44），再推 2 个 deployer 标签（L46-L49）。这告诉读者产品主体来自 NVIDIA NGC，repo 只负责转发标签和构建很小的 deployer；输入里没有 Dockerfile，所以 deployer 的构建细节在当前抓取范围内不可见。

**3（CI）：`.github/workflows/` 抓取到 3 条 GitHub Actions，但都不负责发布镜像。**
CI 要解决的是“改动能不能合入、安不安全”，不是“怎么上线”。`request-nvskills-ci.yml` 监听 PR、`/nvskills-ci` 评论和特定签名 push（L3-L19），然后复用 `NVIDIA/skills` 的 `team-request.yml`（L24-L26）；`codeql.yml` 在 PR 上扫描 `python`（L29-L44）并上传安全结果（L89-L92）；`pre-commit.yml` 固定 Python `3.12`（L42-L45），只对本次 diff 文件跑 `pre-commit`（L54-L58）。这显示团队把外部技能校验、CodeQL 和格式门禁放在合并前；发布动作仍然回到手动 `build_and_push.sh`，CI 没有自动 release/rollback 步骤。

**4（Deploy）：`deploy/k8s-onprem/README.md` 的 Quickstart 把部署收敛成 1 条 `helm install`，没有自动部署脚本。**
对使用者来说，发新版本靠人执行命令，而不是点一个流水线按钮。README 的 Quickstart 直接写 `helm install example ./deploy/k8s-onprem`（L77），之后用 `kubectl get pods` 检查状态；`build_and_push.sh` 只 build/push 镜像（L44-L49），不调用 Helm 或 Kubernetes。输入中也没有 Terraform/Ansible 或 webhook handler，所以 repo 缺少自动回滚；这暗示回滚依赖 Helm/Kubernetes 的默认机制和值班人的操作经验。

**5（Glue）：`deploy/oci/values.yaml` 暴露 3 个 secret 占位符，容器入口再用 2 个环境变量切模式。**
配置和秘密是最后一层胶水：`deploy/oci/values.yaml` 设置镜像 `nvcr.io/nvidia/tritonserver:26.11-py3`（L30）、S3 模型仓库路径（L32）以及 `secret.region`/`secret.id`/`secret.key` 三个占位符（L38-L41）；它是明文 YAML，抓取范围内没有 Vault/Sealed Secrets 之类的秘密管理器，真实 OCI key 要由部署者另外注入。容器侧 `nvidia_entrypoint.sh` 按文件名字母顺序加载并执行 `entrypoint.d` 下的脚本（L35-L40），`50-gpu-driver-check2.sh` 读 `NVIDIA_CPU_ONLY` 并写 `TRITON_SERVER_CPU_ONLY`（L4-L5），`99-check-run-aip-mode.sh` 读 `AIP_MODE` 决定是否把 `tritonserver` 命令前置（L8）。此外 GitHub Actions 用 `secrets.NVSKILLS_CI_DISPATCH_TOKEN`（`request-nvskills-ci.yml` L25-L26），说明秘密至少分在 GitHub secrets 和 Helm values 两处，repo 把最终注入责任留给环境。

## 3. Trace one git push through eight deploy stages

我选 `deploy/k8s-onprem` 的 Helm 部署作为代表性路径：仓库里还有 OCI chart 和 GKE 镜像发布脚本，但这份 Helm 文档最完整；`deploy/gke-marketplace-app/server-deployer/build_and_push.sh` 只负责把镜像推到 registry，不包含流量切换，所以不作为完整上线 trace。

- **Hop 1（git push/PR 触发 CI 门禁）**：用户的改动先进入检查队列，而不是直接进生产；GitHub 收到 `pull_request` 事件后启动静态检查，NVSkills workflow 还会响应 `issue_comment`、`pull_request` 和带条件的 `push`。`on: pull_request`（`.github/workflows/pre-commit.yml:27-28`），以及 `on: issue_comment / pull_request / push`（`.github/workflows/request-nvskills-ci.yml:3-8`），涉及：CI。

- **Hop 2（pre-commit 检查改动文件）**：CI 的第一项实际工作不是部署，而是确认改动符合仓库规范；它只检查本次 PR 修改过的文件，避免全仓库扫描。`git diff --name-only -z --diff-filter=d HEAD^1 HEAD | xargs ... pre-commit run --show-diff-on-failure --color=always --files`（`.github/workflows/pre-commit.yml:52-56`），涉及：CI。

- **Hop 3（CodeQL 做 Python 安全扫描）**：格式检查通过后，流水线还要回答“这次改动有没有引入安全问题”；CodeQL 会初始化、构建并分析 Python 代码。`github/codeql-action/analyze@v2`（`.github/workflows/codeql.yml:84`），涉及：CI。

- **Hop 4（NVSkills 外部验证请求）**：安全扫描之外，仓库把更专门的验证委托给外部可复用 workflow；只有 PR、`/nvskills-ci` 评论，或满足签名条件的 bot push 才会派发。`uses: NVIDIA/skills/.github/workflows/team-request.yml@main`（`.github/workflows/request-nvskills-ci.yml:24`），触发条件在 `.github/workflows/request-nvskills-ci.yml:12-19`，涉及：CI。

- **Hop 5（人工触发 Helm 发布）**：所有门禁通过、改动合并后，用户还看不到新版本，因为这个仓库没有 push-to-deploy；发布者要进入 chart 目录并执行 Helm 安装/发布命令。`cd <directory containing Chart.yaml>` 后运行 `helm install example .`（`deploy/k8s-onprem/README.md:197-198`），涉及：deploy。README 写的是首次 `install`；已有 release 的重复发布对应 Helm `upgrade`，但仓库没有把它写成 CI 脚本。

- **Hop 6（Helm 解析 chart 依赖）**：Helm 在把声明式配置变成集群资源前，先拉齐依赖组件；这个 chart 会带出 Traefik 做负载均衡、prometheus-adapter 做自定义指标扩缩容。`dependencies: traefik "~10.6.2"` 和 `prometheus-adapter "~3.0.0"`（`deploy/k8s-onprem/Chart.yaml:32-42`），涉及：config、deploy。

- **Hop 7（拉取镜像并启动 Triton 容器）**：依赖就绪后，真正承载推理请求的进程才会出现；Kubernetes 按 values 里的镜像名拉取容器，并把服务器参数传给 Triton。`imageName: nvcr.io/nvidia/tritonserver:26.11-py3`（`deploy/k8s-onprem/values.yaml:33`）、`pullPolicy: IfNotPresent`（`:34`）、`serverArgs: '--model-repository=/models'`（`:40-41`），涉及：image、what-runs。

- **Hop 8（readiness 通过、切流量、旧 Pod 退休）**：新 Pod 只有通过启动/就绪检查才会进入 Service endpoints；随后 Traefik 把新流量路由到它，Kubernetes Deployment 的默认滚动更新会在新 Pod 就绪后终止旧 Pod/ReplicaSet。`kubectl get pods` 并看到 `1/1 Running`（`deploy/k8s-onprem/README.md:205-207`），readiness/startup probe 说明在 `deploy/k8s-onprem/README.md:257-263`，Traefik 依赖与端口见 `deploy/k8s-onprem/Chart.yaml:33-37` 和 `deploy/k8s-onprem/values.yaml:43-54`，扩缩容配置见 `deploy/k8s-onprem/values.yaml:56-66`，涉及：deploy。仓库没有自定义 rollout 代码，因此“旧 Pod 退休”由 Helm 渲染出的 Kubernetes Deployment 默认行为完成，而不是由某个 deploy 脚本显式调用。

这条 trace 揭示了关键架构事实：这个仓库的 push 路径主要负责 CI 门禁，不负责生产发布；真正上线靠人工 Helm 命令，rollout 和旧 Pod 退休交给 Kubernetes 默认行为，仓库里没有可审计的一体化 deploy job。另一个旁路 `deploy/gke-marketplace-app/server-deployer/build_and_push.sh` 只把镜像推到 registry，而且会用 `2.67`、`2.75.0` 这类可变 tag 覆盖推送，并不等于服务已经切流量。因此发布可复现性和回滚能力主要依赖 Helm release 记录、镜像 tag 纪律和操作者流程，而不是 CI 里的单一部署阶段。
