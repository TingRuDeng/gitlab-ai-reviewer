# 基础镜像默认走官方 registry；CI 可通过 build-arg 覆盖 registry，tag 与 digest 保持单一事实源。
ARG UV_IMAGE_REGISTRY=ghcr.io
ARG PYTHON_IMAGE_REGISTRY=docker.io

FROM ${UV_IMAGE_REGISTRY}/astral-sh/uv:0.12.1@sha256:cf4eedcaa81655197f625739489effcbe71b61ceb1506f332c3facae5deceded AS uv

FROM ${PYTHON_IMAGE_REGISTRY}/library/python:3.13-slim-bookworm@sha256:00faa2debb87529f9f0764e9491d8ba400a3678976616c3bd7cb193745ac20d1 AS base

ARG UV_DEFAULT_INDEX

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

COPY --from=uv /uv /bin/uv
COPY pyproject.toml uv.lock ./
# 第三方依赖层只随清单变化，源码更新复用下载与安装结果。
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked,id=reviewer-uv \
    uv sync --frozen --no-dev --no-install-project

FROM base AS test-dependencies
ARG UV_DEFAULT_INDEX
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked,id=reviewer-uv \
    uv sync --frozen --all-groups --no-install-project

FROM base AS application
ARG UV_DEFAULT_INDEX
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked,id=reviewer-uv \
    uv sync --frozen --no-dev --no-editable

FROM test-dependencies AS test
ARG UV_DEFAULT_INDEX
COPY src ./src

COPY Dockerfile .dockerignore .gitignore LICENSE README.md README.zh-CN.md ./
COPY .github ./.github
COPY compose.example.yml ./
COPY AGENTS.md ./
COPY docs ./docs
COPY scripts ./scripts
COPY tests ./tests
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked,id=reviewer-uv \
    --mount=type=tmpfs,target=/tmp \
    uv sync --frozen --all-groups --no-editable \
    && python scripts/validate_docs.py . --profile generic \
    && python -m py_compile scripts/validate_docs.py \
    && uv run --frozen --no-sync ruff check . \
    && uv run --frozen --no-sync ruff format --check . \
    && uv run --frozen --no-sync mypy src \
    && uv run --frozen --no-sync pytest \
    && touch /test-passed

FROM ${PYTHON_IMAGE_REGISTRY}/library/python:3.13-slim-bookworm@sha256:00faa2debb87529f9f0764e9491d8ba400a3678976616c3bd7cb193745ac20d1 AS runtime

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AI_REVIEW_DATABASE_PATH=/var/lib/gitlab-ai-reviewer/reviewer.db

RUN groupadd --gid 10001 reviewer \
    && useradd --uid 10001 --gid reviewer --home-dir /nonexistent --shell /usr/sbin/nologin reviewer \
    && install -d -o reviewer -g reviewer -m 0750 /var/lib/gitlab-ai-reviewer /run/gitlab-ai-reviewer

WORKDIR /app
COPY --from=test /test-passed /test-passed
COPY --from=application --chown=reviewer:reviewer /app/.venv /app/.venv

RUN python -c "import ai_reviewer" \
    && rm /test-passed

USER 10001:10001

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -m ai_reviewer.health

ENTRYPOINT ["python", "-m", "ai_reviewer"]
CMD ["serve"]
