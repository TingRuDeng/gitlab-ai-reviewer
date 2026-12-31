from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def test_runtime_image_uses_non_editable_install_and_depends_on_test_stage() -> None:
    dockerfile = (REPOSITORY_ROOT / "Dockerfile").read_text()
    dockerignore = (REPOSITORY_ROOT / ".dockerignore").read_text()

    assert "uv sync --frozen --no-dev --no-editable" in dockerfile
    assert "COPY --from=test /test-passed /test-passed" in dockerfile
    assert 'python -c "import ai_reviewer"' in dockerfile
    assert (
        "COPY Dockerfile .dockerignore .gitignore LICENSE README.md README.zh-CN.md ./"
        in dockerfile
    )
    assert "COPY .github ./.github" in dockerfile
    assert "COPY compose.example.yml ./" in dockerfile
    assert "COPY AGENTS.md ./" in dockerfile
    assert "COPY docs ./docs" in dockerfile
    assert "COPY scripts ./scripts" in dockerfile
    assert "COPY tests ./tests" in dockerfile
    assert "COPY tasks" not in dockerfile
    assert "tasks/" not in dockerignore
    assert ".gitlab" not in dockerfile
    assert ".gitlab" not in dockerignore
    assert "python scripts/validate_docs.py . --profile generic" in dockerfile


def test_dockerfile_supports_optional_uv_default_index_only_during_build() -> None:
    dockerfile = (REPOSITORY_ROOT / "Dockerfile").read_text()

    def stage_body(stage: str) -> str:
        marker = f" AS {stage}\n"
        start = dockerfile.index(marker) + len(marker)
        end = dockerfile.find("\nFROM ", start)
        return dockerfile[start:] if end == -1 else dockerfile[start:end]

    assert "ARG UV_DEFAULT_INDEX=" not in dockerfile
    for stage in ("base", "test-dependencies", "application", "test"):
        assert "ARG UV_DEFAULT_INDEX" in stage_body(stage).splitlines()
    assert "UV_DEFAULT_INDEX" not in stage_body("runtime")


def test_ci_runs_docs_checks_tests_and_runtime_build_with_minimal_permissions() -> None:
    workflow = (REPOSITORY_ROOT / ".github/workflows/ci.yml").read_text()

    assert "push:" in workflow
    assert "branches: [main]" in workflow
    assert "pull_request:" in workflow
    assert "permissions:\n  contents: read" in workflow
    assert "concurrency:" in workflow
    assert "cancel-in-progress: true" in workflow
    assert "timeout-minutes: 30" in workflow
    assert "runs-on: ubuntu-latest" in workflow
    assert "python3 -m py_compile scripts/validate_docs.py" in workflow
    assert "python3 scripts/validate_docs.py . --profile generic" in workflow
    checkout_line = next(
        line for line in workflow.splitlines() if "uses: actions/checkout@" in line
    )
    checkout_ref = checkout_line.split("uses: actions/checkout@", 1)[1].split()[0]
    assert len(checkout_ref) == 40
    assert all(character in "0123456789abcdef" for character in checkout_ref)
    assert checkout_line.rstrip().endswith("# v4")
    assert "fetch-depth: 0" in workflow
    assert "persist-credentials: false" in workflow
    assert "git diff --check" in workflow
    assert "github.event.pull_request.base.sha" in workflow
    assert "github.event.before" in workflow
    assert "EVENT_NAME: ${{ github.event_name }}" in workflow
    assert "PR_BASE_SHA: ${{ github.event.pull_request.base.sha }}" in workflow
    assert "BEFORE_SHA: ${{ github.event.before }}" in workflow
    assert "HEAD_SHA: ${{ github.sha }}" in workflow
    assert "0000000000000000000000000000000000000000" in workflow
    assert "4b825dc642cb6eb9a060e54bf8d69288fbee4904" in workflow
    assert 'git cat-file -e "${BEFORE_SHA}^{commit}"' in workflow
    assert "docker build --target test" in workflow
    assert "--network none" in workflow
    assert "--tmpfs /tmp:rw,nosuid,nodev,size=512m" in workflow
    assert "ruff check ." in workflow
    assert "ruff format --check ." in workflow
    assert "pytest" in workflow
    assert "docker build --target runtime" in workflow
    assert "docker image rm -f gitlab-ai-reviewer:test gitlab-ai-reviewer:local" in workflow


def test_test_stage_and_local_mounts_protect_tmp() -> None:
    dockerfile = (REPOSITORY_ROOT / "Dockerfile").read_text()

    assert "--mount=type=tmpfs,target=/tmp" in dockerfile


def test_dockerfile_and_workflow_enforce_mypy_typecheck() -> None:
    dockerfile = (REPOSITORY_ROOT / "Dockerfile").read_text()
    workflow = (REPOSITORY_ROOT / ".github/workflows/ci.yml").read_text()

    assert "uv run --frozen --no-sync mypy src" in dockerfile
    assert "uv run --frozen --no-sync mypy src" in workflow


def test_runtime_secret_files_are_excluded_from_git_and_build_context() -> None:
    gitignore = (REPOSITORY_ROOT / ".gitignore").read_text()
    dockerignore = (REPOSITORY_ROOT / ".dockerignore").read_text()

    assert "/config/*.env" in gitignore
    assert "config/*.env" in dockerignore
    assert ".github" not in dockerignore
    assert "README" not in dockerignore
    assert "LICENSE" not in dockerignore


def test_worker_container_healthcheck_requires_process_heartbeat() -> None:
    dockerfile = (REPOSITORY_ROOT / "Dockerfile").read_text()
    compose = (REPOSITORY_ROOT / "compose.example.yml").read_text()

    assert "CMD python -m ai_reviewer.health" in dockerfile
    assert "AI_REVIEW_PROCESS_ROLE: worker" in compose
    assert "AI_REVIEW_WORKER_HEARTBEAT_PATH" in compose
    assert "AI_REVIEW_WORKER_HEARTBEAT_MAX_AGE_SECONDS" in compose
    assert "AI_REVIEW_WORKER_HEARTBEAT_PATH: /run/gitlab-ai-reviewer/worker.heartbeat" in compose
    assert (
        compose.count(
            "AI_REVIEW_WORKER_CONSUMPTION_STATUS_PATH: "
            "/var/lib/gitlab-ai-reviewer/worker-consumption.json"
        )
        == 2
    )
    assert compose.count('AI_REVIEW_WORKER_CONSUMPTION_MAX_AGE_SECONDS: "180"') == 2
    assert compose.count('AI_REVIEW_WORKER_QUEUE_UNAVAILABLE_GRACE_SECONDS: "60"') == 2
    assert "/run/gitlab-ai-reviewer:size=1m,uid=10001,gid=10001,mode=0750" in compose
    assert '["CMD", "python", "-m", "ai_reviewer.health"]' in compose


def test_runtime_paths_and_compose_use_public_defaults() -> None:
    dockerfile = (REPOSITORY_ROOT / "Dockerfile").read_text()
    compose = (REPOSITORY_ROOT / "compose.example.yml").read_text()

    assert "AI_REVIEW_DATABASE_PATH=/var/lib/gitlab-ai-reviewer/reviewer.db" in dockerfile
    assert (
        "install -d -o reviewer -g reviewer -m 0750 "
        "/var/lib/gitlab-ai-reviewer /run/gitlab-ai-reviewer"
    ) in dockerfile
    assert compose.count("image: gitlab-ai-reviewer:local") == 2
    assert "reviewer-data:/var/lib/gitlab-ai-reviewer" in compose


def test_compose_container_hardening_contract_is_present() -> None:
    compose = (REPOSITORY_ROOT / "compose.example.yml").read_text()

    assert compose.count("read_only: true") == 2
    assert compose.count("cap_drop:\n      - ALL") == 2
    assert compose.count("no-new-privileges:true") == 2
    assert '"127.0.0.1:8080:8080"' in compose
    assert "docker.sock" not in compose


def _compose_service_block(compose: str, service: str) -> str:
    lines = compose.splitlines()
    start = lines.index(f"  {service}:") + 1
    block: list[str] = []
    for line in lines[start:]:
        if not line.startswith("    "):
            break
        block.append(line)
    return "\n".join(block)


def test_compose_services_configure_json_file_log_rotation() -> None:
    compose = (REPOSITORY_ROOT / "compose.example.yml").read_text()
    logging_block = (
        "    logging:\n"
        "      driver: json-file\n"
        "      options:\n"
        '        max-size: "10m"\n'
        '        max-file: "5"'
    )

    for service in ("webhook", "worker"):
        assert logging_block in _compose_service_block(compose, service)


def test_dockerfile_registry_arguments_preserve_digest_pins() -> None:
    dockerfile = (REPOSITORY_ROOT / "Dockerfile").read_text()

    assert "ARG UV_IMAGE_REGISTRY=ghcr.io" in dockerfile
    assert "ARG PYTHON_IMAGE_REGISTRY=docker.io" in dockerfile
    assert (
        "FROM ${UV_IMAGE_REGISTRY}/astral-sh/uv:0.12.1@sha256:"
        "cf4eedcaa81655197f625739489effcbe71b61ceb1506f332c3facae5deceded AS uv" in dockerfile
    )
    python_image = (
        "FROM ${PYTHON_IMAGE_REGISTRY}/library/python:3.13-slim-bookworm@sha256:"
        "00faa2debb87529f9f0764e9491d8ba400a3678976616c3bd7cb193745ac20d1"
    )
    assert dockerfile.count(f"{python_image} AS ") == 2
    assert dockerfile.count("@sha256:") == 3
    assert dockerfile.index("ARG UV_IMAGE_REGISTRY") < dockerfile.index("FROM ")
