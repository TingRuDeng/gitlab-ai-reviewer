[English](README.md) | 简体中文

# GitLab AI Reviewer

GitLab AI Reviewer 是面向 GitLab Merge Request 的独立、基于证据核验（Evidence-Verified）的 AI 代码审查服务。它接收经过签名的 Merge Request webhook，将任务写入持久 SQLite 队列，使用明确配置的模型协议审查当前合并请求，并把结构化门禁状态写回幂等的 GitLab Discussion。

## 核心能力

- **两阶段只读取证，降低幻觉风险。** 默认 `hybrid` 模式先执行单轮无工具 Diff 初审，仅将置信度不低于 `0.6` 的候选送入 Stage 2 只读 Agent 复核；`agent` 模式直接进入同一取证循环。`list_files`、`search_code` 与 `read_file` 绑定到 MR 精确的项目及 base/head SHA；`read_file` 按精确 SHA 读取不可变仓库文件，服务从不克隆仓库，也不执行命令、Shell 或写入操作。
- **Fail-closed 门禁与幂等 GitLab Discussion 状态机。** Webhook 在入队前校验请求体大小、Standard Webhooks 签名、时间窗口、事件类型、项目 allowlist 和目标分支 allowlist。Worker 与审查协调器在模型调用前及每次远端写入前复核当前 MR SHA 与目标分支 allowlist。同一 SHA 下的人工 resolve 会作为 override 保留。覆盖旧终态报告前，服务会将其归档到唯一一条历史 Note，使用幂等标记并限制条目数与字符数；归档失败时保留原正文。GitLab 不提供远端 CAS，因此写入后的复核用于发现竞态，后续状态由 reconciliation 收敛。
- **发送模型前的物理行号守恒 Secret 脱敏与提示词注入标签清洗。** `redaction.py` 中 3,000+ 行标准库引擎在保留物理行号不变的前提下，对 Diff 和源码中的高置信度 Secret 脱敏并清洗提示词控制/注入标签。敏感、生成、压缩或超预算文件会被跳过，报告显式披露覆盖缺口、未审文件、截断和未核实候选。
- **持久队列、崩溃恢复、巡检补偿、调用预算与多渠道故障轮换。** SQLite WAL 持久保存 delivery，按相同 MR/SHA 去重，发放并续租租约，执行有界重试并在进程重启后恢复。周期性的 open-MR 巡检会把 allowlist 内仍打开的 MR 补入队列。MR/SHA 级模型调用账本（`AI_REVIEW_MAX_REVIEW_MODEL_CALLS`，默认 `24`）跨 webhook、巡检、重试和进程恢复持续累计。模型协议支持 `responses_sse` 与 `claude_messages`；可选 `AI_REVIEW_MODEL_CHANNELS` 按优先级选择渠道，并在故障时执行有界冷却轮换（上限 `900` 秒，并遵守更长的 `Retry-After`），不削弱校验或协议边界。

## 架构

```mermaid
flowchart LR
    GL["GitLab MR webhook"] --> GW["Standard Webhooks 签名适配层（原生 GitLab Webhook 必需）"]
    GW --> WH["Webhook service<br/>POST /webhooks/gitlab"]
    WH --> Q[("SQLite WAL queue")]
    REC["Open-MR reconciler"] --> Q
    Q --> W["Worker and review coordinator"]
    W --> API["GitLab API<br/>MR snapshot, diffs, repository files"]
    API --> RED["Secret redaction<br/>and tag cleanup"]
    RED --> MOD["Model channels<br/>responses_sse / claude_messages"]
    W --> DISC["GitLab Discussions<br/>pending, result, history"]
    W --> STATUS["Heartbeat and consumption status"]
    STATUS --> HEALTH["GET /healthz"]
```

Webhook 与 worker 是共享 SQLite 数据库卷的独立进程。Worker 还会写入进程 heartbeat 与版本化消费状态文件，供 `/healthz` 判断服务健康。

## Docker Compose 快速启动

前置条件：支持 BuildKit 的 Docker、Docker Compose、具备 `api` scope 且拥有足够权限（通常 `Developer` 或以上）以读取仓库/MR 数据并写回 MR Discussion/Note 的 GitLab Project Access Token 或专用审查账号 Token、模型 endpoint 与 API key，以及以 `whsec_<base64>` 表示的 32 字节 webhook 签名密钥。

原生 GitLab Webhook 只发送 `X-Gitlab-Token`，不发送 Standard Webhooks 头。接入本服务前，必须在服务前部署一个轻量 Standard Webhooks 签名适配层或网关。该适配层的最小转换契约为：① 校验来自 GitLab 的 `X-Gitlab-Token`；② 原样保留原始请求体字节，不得重新序列化 JSON；③ 生成不含 `.` 的 `Webhook-Id` 与当前 Unix 秒级 `Webhook-Timestamp`；④ 使用共享 32 字节密钥（`whsec_<base64>`）计算 `v1,<base64(HMAC-SHA256("{id}.{timestamp}.{raw_body}"))>` 写入 `Webhook-Signature`，并透传 `X-Gitlab-Event` 转发至 `POST /webhooks/gitlab`。

1. 构建运行镜像：

```bash
docker build --target runtime --tag gitlab-ai-reviewer:local .
```

2. 从样例准备运行配置：

```bash
cp config/webhook.env.example config/webhook.env
cp config/worker.env.example config/worker.env
```

编辑两个文件，将所有 `REPLACE_WITH_*` 占位符和 `*.example.test` endpoint 替换为真实值；同时按目标仓库的实际保护分支修改 `AI_REVIEW_ALLOWED_TARGET_BRANCHES`（如 `["main"]` 或 `["dev","main"]`），不要在生产中保留 `123` 或 `REPLACE_WITH_GITLAB_PROJECT_ID` 等占位值。真实凭据不得提交到 Git；`config/*.env` 已被忽略。GitLab Token 必须是具备 `api` scope 且拥有足够角色权限（通常 `Developer` 或以上）的 Project Access Token 或专用审查账号 Token，以读取仓库/MR 数据并写回 MR Discussion/Note。`AI_REVIEW_GITLAB_REVIEWER_USER_ID` 须填写该 Project Access Token 对应 bot 用户的数字 ID：可在 GitLab 用户资料页查看，或使用该 Token（示例占位符：`REPLACE_WITH_GITLAB_TOKEN`）调用 `GET https://<your-gitlab-host>/api/v4/user`，取返回的 `id` 字段。原生 GitLab Webhook 只发送 `X-Gitlab-Token`，启动服务前还必须按前置条件与下文 Webhook 契约部署并配置 Standard Webhooks 签名适配层/网关。需要时可生成签名 Token：

```bash
python3 -c 'import base64, os; print("whsec_" + base64.b64encode(os.urandom(32)).decode())'
```

3. 启动 webhook 与 worker：

```bash
docker compose -f compose.example.yml up -d
```

4. 检查健康状态：

```bash
curl -fsS http://127.0.0.1:8080/healthz
```

Compose 将 webhook 绑定到 `127.0.0.1:8080`，并把 SQLite 数据持久化到挂载于 `/var/lib/gitlab-ai-reviewer` 的 `reviewer-data` 卷。健康时 `GET /healthz` 返回 `200` 及服务、worker 和队列状态；数据库或 worker 消费状态不可用、无效、过期或仍在启动时返回 `503` 与 fail-closed 原因。健康探针环境需要设置 `AI_REVIEW_PROCESS_ROLE` 为 `webhook` 或 `worker`，Compose 会为各服务设置该变量。`GET /healthz` 端点无鉴权，会返回队列深度、最老排队等待时间与 Worker 健康状态；仅应暴露给 `127.0.0.1`、内网负载均衡器或受控监控网络，切勿直接暴露到公网。

## Webhook 与签名契约

入口为 `POST /webhooks/gitlab`。

服务要求请求携带 `X-Gitlab-Event: Merge Request Hook` 及 Standard Webhooks HMAC-SHA256 签名头：

- `Webhook-Id`：非空 delivery 标识，不能包含 `.`。
- `Webhook-Timestamp`：Unix 秒级整数时间戳，须位于 `AI_REVIEW_TIMESTAMP_TOLERANCE_SECONDS` 窗口内（默认 `300`，范围 `30..900`）。
- `Webhook-Signature`：`v1,<base64_hmac_sha256>`。请求头可按空白分隔提供多个候选签名，只要任一候选匹配配置的 Token 即通过。
- 签名原文为 `{webhook_id}.{webhook_timestamp}.{raw_body}`，三段用字面点号连接，`raw_body` 是未经修改的原始请求体字节。
- `AI_REVIEW_WEBHOOK_SIGNING_TOKENS` 是 JSON 数组，每个 Token 以 `whsec_` 开头，其 Base64 内容解码后必须恰好为 32 字节。服务使用该密钥对签名原文计算 HMAC-SHA256，并以常量时间比较 `v1,<Base64 摘要>`。

签名适配层或转发网关的签名计算示例：

```python
import base64
import hashlib
import hmac

webhook_id = "delivery-123"
webhook_timestamp = "1700000000"
raw_body = b'{"object_kind":"merge_request"}'
key = base64.b64decode("REPLACE_WITH_BASE64_32_BYTE_KEY")
message = f"{webhook_id}.{webhook_timestamp}.".encode() + raw_body
signature = "v1," + base64.b64encode(hmac.new(key, message, hashlib.sha256).digest()).decode()
```

服务先校验签名与时间戳，再处理事件。签名有效但不是 `Merge Request Hook` 的事件返回 `{"status":"ignored"}`。请求体超过 `AI_REVIEW_MAX_BODY_BYTES` 返回 `413`，签名错误或时间戳过期返回 `401`，JSON 或事件 schema 非法返回 `422`，项目不在 allowlist 返回 `403`，SQLite 队列暂时锁冲突返回 `503` 与 `Retry-After: 5`。MR 未打开、为 draft、action 不在 `open`/`reopen`/`update` 内，或目标分支不在 `AI_REVIEW_ALLOWED_TARGET_BRANCHES` 内时返回 `{"status":"ignored"}`。接受的 delivery 返回 `202` 与 `queued` 或 `duplicate`。

原生 GitLab Webhook 只发送 `X-Gitlab-Token`，不发送 Standard Webhooks 头，本服务不直接校验 `X-Gitlab-Token`。必须在服务前部署轻量 Standard Webhooks 签名适配层或网关。其最小转换契约为：校验来自 GitLab 的 `X-Gitlab-Token`；原样保留原始请求体字节，不得重新序列化 JSON；生成不含 `.` 的 `Webhook-Id` 与当前 Unix 秒级 `Webhook-Timestamp`；使用共享 32 字节密钥（`whsec_<base64>`）计算 `v1,<base64(HMAC-SHA256("{id}.{timestamp}.{raw_body}"))>` 写入 `Webhook-Signature`；透传 `X-Gitlab-Event` 与标准签名头并转发至 `POST /webhooks/gitlab`。

## 核心环境变量速查表

| 环境变量 | 默认值 / 要求 | 用途 |
| --- | --- | --- |
| `AI_REVIEW_WEBHOOK_SIGNING_TOKENS` | 必需 JSON 数组 | 一个或多个 `whsec_` Token，Base64 载荷必须为 32 字节。 |
| `AI_REVIEW_ALLOWED_PROJECTS` | 必需 JSON 整数数组 | Webhook 与 worker 接受的 GitLab 项目 ID。 |
| `AI_REVIEW_ALLOWED_TARGET_BRANCHES` | `["dev","main"]` | 非空 JSON 数组，限定允许的目标分支。 |
| `AI_REVIEW_DATABASE_PATH` | `/var/lib/gitlab-ai-reviewer/reviewer.db` | 共享 SQLite WAL 数据库路径。 |
| `AI_REVIEW_HOST` / `AI_REVIEW_PORT` | `0.0.0.0` / `8080` | Webhook 监听地址与端口。 |
| `AI_REVIEW_TIMESTAMP_TOLERANCE_SECONDS` | `300` | Webhook 允许时钟偏差，范围 `30..900`。 |
| `AI_REVIEW_MAX_BODY_BYTES` | `1000000` | Webhook 请求体大小上限。 |
| `AI_REVIEW_GITLAB_BASE_URL` | 必需 HTTPS URL | GitLab 实例根地址。 |
| `AI_REVIEW_GITLAB_PROJECT_TOKEN` | 必需 Secret | Worker 使用的 GitLab API Token；需要 `api` scope 及足够角色权限以读取仓库/MR 数据并写回 MR Discussion/Note。 |
| `AI_REVIEW_GITLAB_REVIEWER_USER_ID` | 必需正整数 | 该 Token 对应 bot 用户的数字 ID，可从 GitLab 用户资料页或 `GET https://<your-gitlab-host>/api/v4/user` 获取。 |
| `AI_REVIEW_OPENAI_BASE_URL` | 未启用多渠道时必需 | 模型 API 根地址；默认要求 HTTPS，只有显式启用不安全 HTTP 例外时允许 HTTP。 |
| `AI_REVIEW_OPENAI_API_KEY` | 未启用多渠道时必需 | 单渠道模型 API key。 |
| `AI_REVIEW_OPENAI_MODEL` | 未启用多渠道时必需 | 单渠道模型名称。 |
| `AI_REVIEW_OPENAI_API_MODE` | `responses_sse` | 流式协议，仅支持 `responses_sse` 或 `claude_messages`。 |
| `AI_REVIEW_OPENAI_REASONING_EFFORT` | 未设置 | 可选 `low`、`medium`、`high`、`xhigh` 或 `max`。 |
| `AI_REVIEW_OPENAI_MAX_OUTPUT_TOKENS` | 未设置 | `responses_sse` 可选；`claude_messages` 必须为正整数。 |
| `AI_REVIEW_MODEL_CHANNELS` | 未设置 | 可选有序 JSON 渠道列表，字段为 `id`、`base_url`、`api_key_env`、`model`、`api_mode`、`reasoning_effort`、`max_output_tokens`。渠道 ID 与 key 环境变量名必须唯一，每个 key 从独立环境变量读取，渠道 URL 只接受 HTTPS。 |
| `AI_REVIEW_REVIEW_MODE` | `hybrid` | `hybrid` 或 `agent`。 |
| `AI_REVIEW_MAX_REVIEW_MODEL_CALLS` | `24` | 每个 MR/SHA 的持久模型调用预算。 |
| `AI_REVIEW_MAX_CONTEXT_CHARS` | `300000` | 每批只读源码字符预算，范围 `1000..1000000`。 |
| `AI_REVIEW_MAX_FILES` | `200` | 单次审查最多文件数。 |
| `AI_REVIEW_MAX_REVIEW_BATCHES` | `4` | 单个 MR 最多串行审查批次数。 |
| `AI_REVIEW_AGENT_EXECUTION_TIMEOUT_SECONDS` | `1800` | 每次领取后的执行时限，不含排队等待。 |
| `AI_REVIEW_WORKER_CONCURRENCY` | `1` | Worker 并发度，仅允许 `1` 或 `2`；同一 MR 始终串行。 |
| `AI_REVIEW_QUEUE_LEASE_SECONDS` | `300` | SQLite delivery 租约时长。 |
| `AI_REVIEW_QUEUE_POLL_SECONDS` | `2` | Worker 轮询间隔。 |
| `AI_REVIEW_MAX_ATTEMPTS` | `3` | 有界重试次数上限。 |
| `AI_REVIEW_RETRY_DELAY_SECONDS` | `30` | 基础重试延迟。 |
| `AI_REVIEW_RECONCILIATION_INTERVAL_SECONDS` | `300` | Open-MR 巡检间隔。 |
| `AI_REVIEW_WORKER_HEARTBEAT_PATH` | 数据库同目录的 `worker.heartbeat` | Worker 进程 heartbeat 文件；Compose 使用 `/run/gitlab-ai-reviewer/worker.heartbeat`。 |
| `AI_REVIEW_WORKER_HEARTBEAT_MAX_AGE_SECONDS` | `180` | Heartbeat 最大有效时长。 |
| `AI_REVIEW_WORKER_CONSUMPTION_STATUS_PATH` | 未设置 | 可选共享 JSON 状态文件，供 `/healthz` 判断健康；Compose 使用 `/var/lib/gitlab-ai-reviewer/worker-consumption.json`。 |
| `AI_REVIEW_WORKER_CONSUMPTION_MAX_AGE_SECONDS` | `180` | 消费状态最大有效时长。 |
| `AI_REVIEW_PROCESS_ROLE` | 按服务设置 | 健康探针角色：`webhook` 或 `worker`。 |

完整样例配置见 `config/webhook.env.example` 与 `config/worker.env.example`，样例只包含占位符。

## 本地开发与测试验证

项目要求 Python 3.12 及以上；运行镜像使用 Python 3.13。安装锁定依赖并运行本地检查：

```bash
uv sync --frozen --all-groups --no-editable
python3 -m py_compile scripts/validate_docs.py
python3 scripts/validate_docs.py . --profile generic
uv run --frozen --no-sync ruff check .
uv run --frozen --no-sync ruff format --check .
uv run --frozen --no-sync mypy src
uv run --frozen --no-sync pytest
git diff --check
docker build --target runtime --tag gitlab-ai-reviewer:local .
```

安装后的命令提供三个子命令：

```bash
gitlab-ai-reviewer serve
gitlab-ai-reviewer worker
gitlab-ai-reviewer once
```

`once` 最多处理一条已排队 delivery。GitHub Actions 会执行同样的文档校验，构建 `Dockerfile` 的 `test` 阶段，在 `--network none` 且挂载 tmpfs `/tmp` 的容器中运行 Ruff、mypy 与 pytest，最后构建并清理 `runtime` 镜像。

## 许可

Apache License 2.0，详见 [LICENSE](LICENSE)。

Copyright 2026 TingRuDeng
