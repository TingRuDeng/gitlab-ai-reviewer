---
ai_summary:
  purpose: "GitLab AI Reviewer authority、事实来源和验证入口索引。"
  read_when:
    - "选择项目规则、架构、验证或源码入口时。"
    - "判断文档中的协议、测试或 CI 结论是否仍然有效时。"
  source_of_truth:
    - "AGENTS.md"
    - "docs/AI_CONTEXT.md"
    - "pyproject.toml"
    - "uv.lock"
    - "src/ai_reviewer"
    - "tests"
    - ".github/workflows/ci.yml"
  verify_with:
    - "python3 scripts/validate_docs.py . --profile generic"
    - "git diff --check"
  stale_when:
    - "authority、Markdown 分类、源码、测试或 CI 入口变化。"
---

# GitLab AI Reviewer 文档索引

## Purpose

本索引区分当前 portable authority 与可执行事实来源。源码、配置 schema、锁文件、测试和 CI 是可执行事实；历史变更追溯与一次性审查结论以 Git 历史为准，不构成当前 authority、必做清单或完成门禁。

## Source of truth

- [`../AGENTS.md`](../AGENTS.md)：项目规则、安全边界、命令和仓库所有权。
- [`AI_CONTEXT.md`](AI_CONTEXT.md)：服务组件、数据流、风险区和常用阅读路径。
- [`../pyproject.toml`](../pyproject.toml)、[`../uv.lock`](../uv.lock)：Python、官方 PyPI 依赖与工具配置。
- [`../src/ai_reviewer/`](../src/ai_reviewer)、[`../tests/`](../tests)：当前实现和自动化行为证据。
- [`../Dockerfile`](../Dockerfile)、[`../.github/workflows/ci.yml`](../.github/workflows/ci.yml)：容器验证与 GitHub Actions 门禁。
- [`../README.md`](../README.md)、[`../README.zh-CN.md`](../README.zh-CN.md)、[`../LICENSE`](../LICENSE)：开源使用文档与 Apache-2.0 许可。

## Key facts

- 配置样例只描述字段和 placeholder；真实环境值、模型 endpoint 与 GitLab 设置必须实时核验。
- 默认主分支为 `main`；GitHub Actions `.github/workflows/ci.yml` 在 `main` Push 与 `pull_request` 时运行文档校验、Docker `test` 阶段隔离测试和 `runtime` 镜像构建，不执行部署。
- 第三方依赖锁定在官方 PyPI 来源的 `uv.lock`；`Dockerfile` 保持基础镜像 digest，构建阶段支持可选 `UV_DEFAULT_INDEX`、`UV_IMAGE_REGISTRY` 与 `PYTHON_IMAGE_REGISTRY` build-arg，`runtime` 阶段不携带包索引配置。完整运行边界见 [`AI_CONTEXT.md`](AI_CONTEXT.md)。

## How to verify

Quick:

```bash
python3 -m py_compile scripts/validate_docs.py
python3 scripts/validate_docs.py . --profile generic
git diff --check
```

Full:

```bash
docker build --target runtime --tag gitlab-ai-reviewer:local .
```

## Authority docs

- [`../AGENTS.md`](../AGENTS.md)：规则与文档路由入口；实现细节保持在本索引和 AI Context。
- [`AI_CONTEXT.md`](AI_CONTEXT.md)：当前架构、模块、数据流和验证地图。
- [`README.md`](README.md)：本 authority index。

## Stale when

- 仓库新增、删除、移动 Markdown，或现有文档职责改变。
- 源码、配置 schema、测试、CI、默认主分支或项目级 authority 变化。
- 历史变更追溯不再以 Git 历史为准，或新增正式设计、运维、验证文档。
