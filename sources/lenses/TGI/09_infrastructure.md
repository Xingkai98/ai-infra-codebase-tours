# 基础设施与部署 — TGI

> Lens：`ch15-infrastructure` · 模型 `deepseek-flash` · 2026-11-29
> 选读文件：24 个（.github/workflows/ci_build.yaml, .github/workflows/build.yaml, .github/workflows/build_documentation.yaml, .github/workflows/build_pr_documentation.yaml, .github/workflows/nix_build.yaml, .github/workflows/autodocs.yaml, .github/workflows/client-tests.yaml, .github/workflows/codeql.yml…）

## 1. Ask the LLM to map the five files, read two ways

一句话：这个仓库不是“把业务 App 部署到集群”的仓库，它把 **TGI 推理平台**打成容器；CI 负责构建/测试/推送镜像，容器启动时由 entrypoint 读环境变量并调用 `text-generation-launcher` 拉起模型服务。生产集群的 rollout 清单不在这个仓库里。

### 一页地图

| # | 问题 | 文件 | 最显眼的计数 | 读法 |
|---|---|---|---|---|
| 1 | 什么在跑？ | `Dockerfile` 的最终 `ENTRYPOINT`、`tgi-entrypoint.sh`、`sagemaker-entrypoint.sh` | 0 个 Compose/k8s/Procfile/systemd；2 个入口脚本；最终启动 `text-generation-launcher` | (A) 平台容器运行时；`sagemaker-entrypoint.sh` 偏 (B) 启动模型服务 |
| 2 | 镜像/构建？ | `Dockerfile`、`.dockerignore`、`Makefile`、`.github/workflows/nix_build.yaml`、`launcher/build.rs` | `Dockerfile` 有 16 个 `FROM` 阶段；最终镜像装 3 个 Rust 二进制 + Python server；Nix 也能构建镜像 | (A) 平台自身如何变成可运行镜像 |
| 3 | CI？ | `.github/workflows/*.yaml`、`Makefile` | 16 个 workflow；`ci_build.yaml` 用 7 个硬件矩阵；覆盖构建、测试、文档、安全、Nix、load test | (A) 平台自身的自动化 |
| 4 | Deploy？ | `ci_build.yaml` -> `build.yaml`、`nix_build.yaml`、两个 entrypoint 脚本 | 0 个 Terraform/Ansible/k8s 部署脚本；镜像推送到内部 registry、`ghcr.io`、`docker.io`；启动部署逻辑在 entrypoint | (A) 发布镜像；真正的模型启动在 (B) |
| 5 | Config & secrets？ | workflows 的 `env`/`secrets`/`vars`、`sagemaker-entrypoint.sh`、`Dockerfile` 的 `ENV` | 5 个 SageMaker 环境变量；多个 Actions secrets；0 个 `.env` | (A) CI/平台密钥 + (B) 运行时模型配置 |

### 缺什么，意味着什么

- **没有 Compose/k8s/Procfile/systemd**：仓库不负责“生产集群里怎么常驻、扩缩容、滚动发布”，只交付一个容器镜像。  
- **没有 Terraform/Ansible/生产 deploy job**：仓库的“部署”到推送镜像为止；真正 rollout 由外部平台、人工流程或其他仓库负责。  
- **没有 `.env` 或提交进仓库的密钥**：配置靠 CI secrets 和容器环境变量。`secrets` 是 GitHub Actions 里的密钥存储，不是文件。

### 两个必答问题

**配置在哪？**

- CI/构建配置在 `.github/workflows/*.yaml`：`env`、`with`、`secrets`、`vars.AWS_S3BUCKET_GITHUB_BUILDX_CACHE`，以及 Docker build args，如 `GIT_SHA`、`DOCKER_LABEL`、`PLATFORM`、`build_type`。`build.yaml` 里的 matrix 选择不同 `Dockerfile`、runner、设备、缓存卷。  
- 运行时配置在容器环境变量里：`sagemaker-entrypoint.sh` 读取 `HF_MODEL_ID`、`HF_MODEL_REVISION`、`SM_NUM_GPUS`、`HF_MODEL_QUANTIZE`、`HF_MODEL_TRUST_REMOTE_CODE`，转成 `MODEL_ID`、`REVISION`、`NUM_SHARD`、`QUANTIZE`、`TRUST_REMOTE_CODE`；`tgi-entrypoint.sh` 激活 venv 后执行 `text-generation-launcher $@`；`Dockerfile` 里还有 `HF_HOME`、`HF_HUB_ENABLE_HF_TRANSFER`、`PORT` 等 `ENV`。  
- secrets 在 GitHub Actions secrets：`REGISTRY_USERNAME`、`REGISTRY_PASSWORD`、`DOCKERHUB_USERNAME`、`DOCKERHUB_PASSWORD`、`AWS_ROLE_GITHUB_BUILDX_CACHE`、`HF_TOKEN`、`S3_AWS_ACCESS_KEY_ID` 等，不在仓库文件里。

**部署逻辑在哪跑？**

- **构建/发布阶段**：GitHub Actions。`ci_build.yaml` 触发可复用的 `build.yaml`，用 `docker/build-push-action` 构建并推送镜像；`nix_build.yaml` 用 Nix 构建 Docker image，再用 `skopeo` 推到内部 registry。  
- **运行/模型部署阶段**：容器启动时。最终镜像 `ENTRYPOINT ["/tgi-entrypoint.sh"]`；SageMaker 变体用 `./entrypoint.sh`；脚本调用 `text-generation-launcher`，由 launcher/router/server 真正启动推理服务。这里 **(B) 不是空的**：entrypoint + launcher 就是平台运行时用来“部署一个模型服务实例”的逻辑；但它不是为用户 provisioning 云资源。  
- **生产集群 rollout**：不在本仓库。缺 k8s/Terraform/Ansible/deploy script，说明这个仓库只负责平台镜像和运行时入口，不负责生产集群编排。

## 2. Open each of the five files, in boot order

## 基础设施简报

**1（当前运行的是什么）：没有 Compose/K8s 清单；`Dockerfile` 最终镜像里跑的是 `text-generation-launcher`，由 2 个 entrypoint 脚本启动。**
这个仓库不是一个用 Compose 编排多服务的普通 Web 应用，而是把推理服务打成一个容器镜像。`tgi-entrypoint.sh` 先激活 `/usr/src/.venv`，再 `exec text-generation-launcher $@`（L5-L6）；SageMaker 场景由 `sagemaker-entrypoint.sh` 要求 `HF_MODEL_ID` 并最终执行 `text-generation-launcher --port 8080`（L3-L25）。`Dockerfile` 的最终阶段复制 `tgi-entrypoint.sh` 并设为 `ENTRYPOINT`（L243-L249），说明产品交付物是一个可配置的 LLM 推理容器，而不是固定服务拓扑。

**2（镜像/构建）：`Dockerfile` 用 16 个 `FROM` 阶段拼出最终镜像。**
入口确定后，下一个问题是它被装进什么镜像；`Dockerfile` 是多阶段构建（multi-stage build），先编译 Rust，再编译 CUDA/PyTorch 内核，最后只把运行所需文件放进 `base`。最终镜像包含 `text-generation-router`、`text-generation-launcher` 和 `text-generation-benchmark`（L227-L231），并基于 CUDA 12.4、PyTorch 2.7、Python 3.11 的 `pytorch-install` 环境（L47-L52、L144）。`.dockerignore` 还排除了 `target`、`Dockerfile*` 等开发文件，说明团队把构建可复现性和镜像体积当成基础设施的一部分。

**3（构建并发布）：`.github/workflows/ci_build.yaml` 用 7 个硬件矩阵调用 `build.yaml`。**
镜像能构建之后，下一层问题是 CI（持续集成）如何自动构建并发布。矩阵固定为 `cuda`、`cuda-trtllm`、`rocm`、`intel-xpu`、`intel-cpu`、`neuron`、`gaudi` 七种目标（L42），再由 `build.yaml` 映射到不同 Dockerfile 和 runner（L55-L136）。发布时会登录内部 registry、GHCR 和 Docker Hub（L159-L178），用 buildx 推送 `linux/amd64` 镜像并按 semver/`latest`/`sha` 打标签（L205-L236）。PR 推送到 `docker.io/huggingface/text-generation-inference-ci`，非 PR 推送到 `ghcr.io/huggingface/text-generation-inference`（L241-L244），说明团队把多硬件镜像发布当作核心交付流程。

**4（部署时运行什么）：仓库里没有部署脚本，0 个 rollout/Terraform/Ansible 文件；`sagemaker-entrypoint.sh` 是唯一部署适配层。**
镜像发布之后，真正 rollout 到运行环境这一步是否在仓库里？至少在提供的文件中，仓库停在“产出镜像”这一步，没有 `deploy.sh`、K8s manifest 或 Terraform/Ansible 执行入口。最接近部署适配的是 `sagemaker-entrypoint.sh`：它要求 `HF_MODEL_ID`，把 SageMaker 环境变量转换成 launcher 参数，然后启动 `text-generation-launcher --port 8080`（L3-L25）。这暗示实际部署、扩缩容和密钥注入由外部平台负责，仓库只承诺容器入口和 SageMaker 兼容性。

**5（胶水层/配置与密钥）：`sagemaker-entrypoint.sh` 做 5 个环境变量映射，CI 侧靠 GitHub Actions secrets。**
最后，把构建、发布和运行串起来的是配置与密钥，而不是业务代码。运行时 `Dockerfile` 设置 `HF_HOME=/data`、`HF_HUB_ENABLE_HF_TRANSFER=1`、`PORT=80`（L147-L149）；`sagemaker-entrypoint.sh` 把 `HF_MODEL_ID`→`MODEL_ID`、`HF_MODEL_REVISION`→`REVISION`、`SM_NUM_GPUS`→`NUM_SHARD`、`HF_MODEL_QUANTIZE`→`QUANTIZE`、`HF_MODEL_TRUST_REMOTE_CODE`→`TRUST_REMOTE_CODE`（L3-L25）。CI 侧使用 `REGISTRY_USERNAME`、`REGISTRY_PASSWORD`、`DOCKERHUB_USERNAME`、`DOCKERHUB_PASSWORD`、`AWS_ROLE_GITHUB_BUILDX_CACHE` 等 secrets（`build.yaml` L159-L186、L229-L231）。仓库里没有 `.env` 文件或 secrets manager 配置，说明团队采用“环境变量 + 平台托管密钥”的方式，部署环境必须负责注入这些值。

## 3. Trace one git push through eight deploy stages

我选最常见路径：`main` 分支 push 后构建并发布 CUDA 版 TGI 镜像（矩阵项 `cuda`）。仓库还有 Nix 镜像、PR 文档、tag semver 发布等路径；这里选 `main` + CUDA，因为它最接近日常发布。给定文件没有 K8s/Compose 或滚动发布脚本，所以本 trace 的“上线”定义为 registry 中可部署镜像 tag 生效；旧容器是否停止在仓库外完成。

- **Hop 1（push 触发 CI）**：一次合并/推送落到 `main` 后，GitHub Actions 的 `push` 触发器启动 CI。`on.push.branches: ['main']` 和 `tags: ['v*']`（`.github/workflows/ci_build.yaml:3-8`），touches CI。

- **Hop 2（展开硬件矩阵）**：CI 不继续在单个 job 里构建，而是把一次提交拆成多条硬件构建线。`strategy.matrix.hardware: ["cuda", "cuda-trtllm", "rocm", "intel-xpu", "intel-cpu", "neuron", "gaudi"]` 逐项调用 `uses: ./.github/workflows/build.yaml`（`.github/workflows/ci_build.yaml:41-43`），touches CI / what-runs。

- **Hop 3（选择变体构建配方）**：矩阵项进入可复用 workflow 后，首先要决定这个硬件变体用哪个 Dockerfile、runner 和运行时参数。`case ${{ inputs.hardware }} in` 中 `cuda` 分支执行 `export dockerfile="Dockerfile"`、`export runs_on="aws-g6-12xl-plus-priv-cache"`，随后 `echo "DOCKERFILE=${dockerfile}" >> $GITHUB_ENV` 等写入环境变量（`.github/workflows/build.yaml:58-68,144-153`），touches config。

- **Hop 4（准备构建环境与推送凭据）**：确定构建配方后，CI 先建立能安全构建和推送镜像的环境，而不是马上编译。`docker/setup-buildx-action@v3` 初始化 Buildx，`docker/login-action@v3` 登录 `registry.internal.huggingface.tech`、`ghcr.io`、`docker.io`，并用 `aws-actions/configure-aws-credentials` 获取 S3 构建缓存凭据（`.github/workflows/build.yaml:154-186`），touches deploy。

- **Hop 5（计算镜像 tag）**：真正构建前，CI 先给产物算出下游可识别的镜像坐标。`docker/metadata-action@v4.3.0` 为 `registry.internal.huggingface.tech/api-inference/community/text-generation-inference` 和 `ghcr.io/huggingface/text-generation-inference` 生成 `semver`、`major.minor`、`sha-${{ env.GITHUB_SHA_SHORT }}`，并在默认分支上启用 `type=raw,value=latest...`（`.github/workflows/build.yaml:198-212`），touches image / config。

- **Hop 6（构建 Rust 二进制）**：有了 tag 后，BuildKit 开始执行 Dockerfile 的 Rust 构建阶段，把 router、launcher、benchmark 等 Rust 二进制编出来。`cargo chef cook --profile release-opt --recipe-path recipe.json` 先缓存依赖，随后 `cargo build --profile release-opt --frozen` 产出二进制（`Dockerfile:30,43`），touches image。

- **Hop 7（构建 Python/CUDA kernel 并组装最终镜像）**：Rust 产物准备完后，镜像构建转入 Python 环境、CUDA kernel 和最终运行镜像组装。`uv sync --frozen ...` 安装 server 依赖，`COPY --from=builder /usr/src/target/release-opt/text-generation-router /usr/local/bin/text-generation-router` 等把二进制放进最终镜像，最后 `ENTRYPOINT ["/tgi-entrypoint.sh"]` 定义启动入口（`Dockerfile:180-188,227-231,245-249`），touches image。

- **Hop 8（推送镜像并切换可部署 tag）**：最后，构建好的镜像层被推送到 registry，`latest`/`sha-*` 指针切到新版本，这是仓库内可见的“上线”边界。`docker/build-push-action@v4` 使用 `file: ${{ env.DOCKERFILE }}`、`push: true`、`tags: ${{ steps.meta.outputs.tags || steps.meta-pr.outputs.tags }}` 推送镜像（`.github/workflows/build.yaml:213-236`），并由 metadata 的 `latest` tag 让旧 `latest` 不再指向旧 digest（`.github/workflows/build.yaml:208-212`）；随后 `Final` step 输出 `docker_image=ghcr.io/huggingface/text-generation-inference:sha-...` 供下游测试或部署使用（`.github/workflows/build.yaml:237-250`），touches deploy / image。

这条 trace 揭示了该仓库的部署边界主要停在“CI 构建并发布镜像”：真正的运行时替换、健康检查和旧容器停止不在这些基础设施文件里。`latest` 是可变 tag，新推送会让它指向新镜像，但旧镜像 digest 仍留在 registry 中，因此“旧版本退役”更多是下游编排系统的责任，而不是本仓库 CI 能保证的行为。
