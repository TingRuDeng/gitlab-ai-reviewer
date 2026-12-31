---
ai_summary:
  purpose: "GitLab AI Reviewer 的项目规则、GitLab/模型信任边界与验证入口。"
  read_when:
    - "修改 webhook、队列、GitLab Discussion、模型调用或差异过滤前。"
    - "修改配置、容器、CI 或跨仓审查契约前。"
  source_of_truth:
    - "docs/README.md"
    - "docs/AI_CONTEXT.md"
    - "pyproject.toml"
    - "src/ai_reviewer"
    - "tests"
    - "Dockerfile"
    - ".github/workflows/ci.yml"
  verify_with:
    - "python3 scripts/validate_docs.py . --profile generic"
    - "uv run --frozen --no-sync mypy src"
    - "uv run --frozen --no-sync pytest"
    - "git diff --check"
  stale_when:
    - "默认 Git 工作流、webhook、队列、GitLab、模型协议、配置或审查状态契约变化。"
    - "Python、依赖、测试、容器、CI 或运行环境定位变化。"
---

# GitLab AI Reviewer 项目规则

## Purpose

本仓库是独立的 GitLab Merge Request 自动审查服务。它接收经过签名和范围校验的 webhook，将任务写入持久队列，获取当前 MR diff，调用明确配置的模型协议，并把结构化状态写回 GitLab Discussion。实际合并权限和发布决策仍由 GitLab 策略与人工负责人掌握。

## Source of truth

- Python 与依赖：`pyproject.toml`、`uv.lock`。
- 配置 schema：`src/ai_reviewer/config.py`；可提交样例仅在 `config/*.env.example`，真实 Token、API key 和运行环境文件不是文档事实源。
- webhook 与签名：`src/ai_reviewer/app.py`、`src/ai_reviewer/signing.py`、`src/ai_reviewer/events.py`。
- 队列、租约与恢复：`src/ai_reviewer/queue.py`、`src/ai_reviewer/worker.py`、`src/ai_reviewer/reconcile.py`。
- GitLab、diff、Secret 脱敏、模型与审查状态：`src/ai_reviewer/gitlab.py`、`src/ai_reviewer/diffing.py`、`src/ai_reviewer/redaction.py`、`src/ai_reviewer/model.py`、`src/ai_reviewer/review.py`、`src/ai_reviewer/rendering.py`。
- 运行装配和命令：`src/ai_reviewer/runtime.py`、`src/ai_reviewer/cli.py`、`src/ai_reviewer/__main__.py`。
- 自动化证据：`tests/`、`Dockerfile`、`.github/workflows/ci.yml`；运行样例：`compose.example.yml`。

## Key facts

- webhook 在入队前校验签名、时间窗口、请求体大小、项目 allowlist 和目标分支 allowlist；worker 和 review coordinator 仍会重复校验范围。
- SQLite 队列负责去重、租约、续租、重试和进程恢复。不要用内存队列或无界重试替代持久状态。
- 审查在模型调用前和写回前核对当前 MR SHA 与目标分支；旧事件或审查期间发生的 SHA/范围变化不能写成当前结果。
- diff 会跳过敏感、生成、压缩或超预算内容，并在发送模型前做 Secret 脱敏。被跳过或截断的覆盖范围必须在结果中明确披露。批次按目录亲和做确定性稳定排序，同模块实现、辅助文件与对应测试相邻且实现先于测试，文档与执行记录保持在代码之后；触发 `max_files`、`max_review_batches` 或输入截断时自动切换为生产代码优先排序，避免前序模块测试挤掉后序模块业务代码。
- `max_review_batches > 1` 时，review coordinator 按脱敏后的完整 hunk/差分行构造确定性批次，受批次数与同一 `(project_id, iid, head_sha)` 全局模型调用上限约束；默认模型调用预算为 24 次，显式配置优先。调用次数在 SQLite `review_budgets` 中以活动 delivery 租约原子预留并跨 webhook、reconciliation、重试和进程恢复保留，成功批次可按 `head_sha + plan_hash + review contract` 从 checkpoint 恢复，失败、未执行和 Finding 展示截断都必须显式进入 coverage/错误门禁。`hybrid` 先执行单轮无工具 Diff 初审，仅对置信度不低于 0.6 的候选进入只读 Agent 复核；空候选批次只消耗初审调用，初审和复核共享同一批次证据、文件额度与全局调用账本，中断或失败批次只保存已耗计数和进度，重试重新执行该批初审并在剩余轮次内继续复核。每个文件先通过单 chunk 超限校验并保留连续 chunks，普通文件整文件归入同一 segment，只有单文件自身超过 `max_total_chars` 才拆成多个连续 segment；所有文件按 segment 序号轮转排序后按整 segment 顺序装箱，普通文件不会因批次边界被劈散，超大文件后续 segment 不会独占全部前批。单个候选明确 `incomplete` 只隔离该候选（不发布、记录安全元数据、其 Diff 文件至少 partial），但存在未核实候选时仍强制 `error`；完整源码行内 `[REDACTED...]` 标记（含 PEM/LONG LINE）按缺证 fail-closed；成功 checkpoint 可附可选 `semantic_incomplete` 元数据并严格校验恢复。源码字符预算由 `AI_REVIEW_MAX_CONTEXT_CHARS` 配置（默认 300000，范围 1000..1000000）；`read_file` 对同批同文件已交付行区间按新增行去重计费，完全重复或重叠切片不重复扣费，跨切片累计扣费精确等于单次全文带行号长度，超限不修改已交付区间与证据记录。`complete_file` 仅描述单次 `start_line=1..EOF` 读取；`complete_read_paths` 由同 `(sha, path)` 源码记录区间并集判定，一致 `total_lines` 下合并后覆盖 `[1, total_lines]` 或 0 行空文件带 `start_line=0/end_line=0/complete_file=true` 记录即完成覆盖，存在行号缺口不完成。`read_file` 超出本批剩余源码额度时，仅在仍有剩余字符时按原 `tool_use_id` 返回安全缩窗提示；零剩余额度直接终止，超限不扣字符，只有成功交付的源码才登记 `read_paths`。`list_files` 目录须从第 1 页起连续翻完，未完成目录分页仍是硬门禁；同一 SHA 已有源码读取时目录未读组仅按 `evidence=partial` 披露，完整目录中与当前候选无关的条目无需强行读取；零源码读取（`locator_calls > 0` 且无 `read_paths`）不得发布 Finding 或提交最终 `keep`/`exclude`，终态以 `source_less_locator` 门禁失败关闭，程序隔离进 `incomplete` 的候选不计入已提交 `keep`/`exclude`，全部候选最终均为 `incomplete` 时允许交付候选级未核实结果。实现缺失声明在 `keep` 时要求 interval helper 判定 `context_check` 覆盖候选文件 `1..total_lines`（单次全文或连续/重叠切片均可）；`implementation` 的 `exclude` 不要求 `context_check` 或完整覆盖，只要求引用同候选文件所在侧 SHA 的真实 `source:` 反证（可跨文件）；`migration` 的 `keep`/`exclude` 均保持 head/base 两侧完整递归目录扫描与候选文件及变更迁移文件完整覆盖。`hybrid` 语义复核第 1–5 轮缺失核查失败回传纠偏反馈（第 5 轮明确下一轮禁止调用工具并须补齐 `context_checks` 或标为 `incomplete` 后输出纯 JSON），第 6 轮及末轮格式重试第 7 轮无工具终态的单候选缺失核查失败不中断整批，而是记录安全诊断并将该候选隔离为 `CandidateIncomplete`，同批其他已核实候选照常交付，终态仍因未核实候选为 `error`；批次级目录分页、预算、非法引用与零源码读取门禁仍整批失败关闭，`agent` 模式维持原整批失败边界。
- 审查模式仅支持 `hybrid`（默认）与 `agent`；模型协议仅支持 `responses_sse`（默认）与 `claude_messages`。有效配置传入 `diff`、`chat_completions` 或未知值时在配置加载、`ReviewCoordinator` 构造和 `OpenAIReviewer` 构造处直接报错拒绝，不做静默映射或回退。未配置 `AI_REVIEW_MODEL_CHANNELS` 时保持单渠道；显式多渠道同样只接受两种流式协议，且各自使用独立 key 环境变量。每次新阶段选择固定按列表顺序从第 1 项起取首个不在冷却且本阶段尚未尝试的渠道；主渠道故障进入冷却期间临时切到备渠道，冷却到期后下一个新 MR/新阶段自动优先重试主渠道，不做后台计费探测；进行中的多轮 Stage 2/Agent 会话绑定已接手渠道直至本阶段结束。同一渠道连续失败时冷却有界递增（上限 900 秒，遵守更长 `Retry-After`），成功调用后清零；每次请求仍预留原 MR/SHA 调用预算，不降低校验或隐瞒失败。原生 Claude 模式必须显式配置正整数输出 token 上限。checkpoint 契约版本为 `review-contract-v34`，取证策略版本为 `repository-evidence-v10`（末轮首次纯 JSON 交卷失败时，允许在同一 `stage` 追加 1 次无工具格式重试并额外消耗 1 次模型预算；`semantic_verification_failed`、`invalid_semantic_model_schema`、`invalid_evidence_reference`、`invalid_context_check` 与 `context_check_reference` 共享该阶段唯一 1 次无工具格式/信封/引用重试，纠偏只回传候选匹配的 `diff:` ID 与安全分类计数诊断，不回传全局 `source:` 清单；`context_check` 与候选裁决关系违规允许在阶段内单次纠偏，不扩展既有轮次上限）；单轮实际最多执行 4 个只读工具，模型解析硬上限为 16；超出前 4 个的工具按原调用顺序和原 `tool_use_id` 返回仅含安全字段的 `agent_tool_budget` `tool_result`，不执行、不计数也不消耗证据预算，本轮全部工具 ID 视为已见；零工具、超硬上限、重复 ID 与未知工具名失败关闭；`dev -> main` 发布额度仅用于 `hybrid`，`agent` 使用普通额度。模型调用按当前批次 `included_paths` 后缀白名单映射 `python`/`frontend`/`go_shell` 精简检查清单，经可信 `model_call_context` 注入 `hybrid` 初审（含 `format_retry`/`location_retry`）与 `agent` 初审（含多轮续轮），`semantic` 阶段和纯文档批次不追加；日志只记录白名单 profile 名称，不写入路径或规则正文。多批次审查摘要做跨批句子级去重并收敛为最多 3 段、总计 800 字符。
- GitLab Discussion 是带 SHA 和状态标记的幂等写回载体；同一 SHA 的人工 resolve 是需要保留的 override，不能被自动审查静默覆盖。`begin_review` 和最终写回都会在远端 POST/PUT 后再次核对租约与 MR SHA；GitLab 没有远端 CAS，检查之后仍发生的竞态由 reconciliation 收敛，不能宣称写入原子化。
- GitLab endpoint 必须使用 HTTPS。模型 endpoint 默认也要求 HTTPS；任何显式的不安全 HTTP opt-in 都只是受控环境例外，不得扩大为 GitLab 或生产默认值，依赖前须重新核对 `src/ai_reviewer/config.py` 和环境授权。
- 第三方依赖锁定在官方 PyPI 来源的 `uv.lock`；`Dockerfile` 基础镜像固定 digest，构建阶段支持可选 `UV_DEFAULT_INDEX`、`UV_IMAGE_REGISTRY` 与 `PYTHON_IMAGE_REGISTRY` build-arg，`runtime` 阶段不携带包索引配置。
- 默认主分支为 `main`；GitHub Actions `.github/workflows/ci.yml` 在 `main` Push 与 `pull_request` 时运行文档校验、Docker `test` 阶段隔离测试和 `runtime` 镜像构建，不执行部署。

## Git workflow

- 默认主分支为 `main`。新任务先检查工作树与当前分支；没有归属不明的本地改动时，从最新 `main` 创建功能分支。
- 已存在且仍用于当前任务的功能分支继续使用；不自动 stash、reset、rebase 或覆盖其他任务改动。
- 项目级验证通过并获得远程写授权后，只提交当前任务文件；不自动推送、合并或发布。
- 不覆盖归属不明的本地改动；状态或归属不清的分支必须保留。
- 发布、镜像推送、依赖升级或 CI 变更必须获得单独授权，并重新核对当前工作流与目标远端。

## How to verify

Quick:

```bash
python3 -m py_compile scripts/validate_docs.py
python3 scripts/validate_docs.py . --profile generic
uv run --frozen --no-sync ruff check .
uv run --frozen --no-sync ruff format --check .
uv run --frozen --no-sync mypy src
uv run --frozen --no-sync pytest
git diff --check
```

Full:

```bash
docker build --target runtime --tag gitlab-ai-reviewer:local .
```

Quick 中的项目命令要求已存在与 `uv.lock` 匹配的环境，不得为文档任务自动安装依赖。Full 中的容器构建可能写入本地镜像缓存；只有任务范围允许时执行。真实 GitLab、模型 endpoint、webhook、SQLite 持久卷和凭据必须单独验证。

## Stale when

- `pyproject.toml`、`uv.lock`、Dockerfile、compose 样例或 CI 变化。
- 默认主分支、GitHub Actions 工作流或发布流程变化。
- webhook 签名、allowlist、队列 schema/租约、重试或 reconciliation 变化。
- GitLab API、diff 预算/脱敏、模型协议/超时或 Discussion 状态机变化。
- 配置字段、Secret 边界、CLI 命令或跨仓审查范围变化。

## Task routing

- HTTP webhook、签名、事件解析和入队：`src/ai_reviewer/app.py`、`signing.py`、`events.py`。
- SQLite schema、去重、租约、重试和恢复：`queue.py`、`worker.py`、`reconcile.py`。
- GitLab MR/diff/Discussion API：`gitlab.py`。
- diff 过滤、预算、分批与新增/删除行定位：`diffing.py`；Secret 脱敏：`redaction.py`。
- 模型 transport、协议、流式响应和结构化输出：`model.py`；多渠道配置与冷却：`config.py`、`channels.py`；可轮换故障的安全分类：`model_errors.py`。
- Agent 和 hybrid Stage 2 的固定 MR/SHA 只读取证、参数/分页/文件预算、完整源码脱敏和证据元数据：`evidence.py`；有界循环与独立复核仍由 `review.py` 编排。
- SHA/范围复核与编排、Finding 校验：`review.py`；报告渲染与安全 Markdown：`rendering.py`。
- 配置、依赖装配和 CLI：`config.py`、`runtime.py`、`cli.py`。
- 容器与 CI：`Dockerfile`、`compose.example.yml`、`.github/workflows/ci.yml`。
- 被审仓库的业务正确性仍归对应业务仓库；本仓只拥有审查服务及其 GitLab/模型契约。

## Do not

- 不读取、回显、提交或写入真实 webhook signing token、GitLab project token、模型 API key、环境文件或 SQLite 生产数据。
- 不记录完整 webhook body、diff、模型 prompt、SSE frame、模型原始响应或可能包含源码与 Secret 的异常正文。
- 不跳过签名、时间窗口、大小限制、allowlist、当前 SHA 或目标分支复核，也不让旧任务覆盖新提交结果。
- 不把模型输出直接视为可信 Markdown、GitLab quick action、文件路径或 added-line 位置；保持 schema、位置和渲染校验。
- 不进行未显式配置的模型/协议回退，不以轮换绕过 JSON、位置或语义校验，不无界扩大 diff/响应预算、降低超时保护，或把失败伪装成通过。
- 不未经授权推送、发布、写入真实 GitLab Discussion、调用真实计费模型或修改 CI/依赖。
