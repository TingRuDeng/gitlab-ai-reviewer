import base64
import hashlib
import importlib
import json
import logging

import httpx
import pytest

from ai_reviewer import diffing
from ai_reviewer.gitlab import GitLabClient, GitLabCoverageError, RepositoryPage

HEAD = "a" * 40
BASE = "b" * 40


def file_payload(path="src/service.py", sha=HEAD, content=b"def ready():\n    return True\n"):
    return {
        "file_path": path,
        "ref": sha,
        "commit_id": sha,
        "blob_id": "c" * 40,
        "encoding": "base64",
        "size": len(content),
        "content_sha256": hashlib.sha256(content).hexdigest(),
        "content": base64.b64encode(content).decode(),
    }


def client_for(http):
    return GitLabClient(
        base_url="https://git.test",
        token="fixture-token",
        reviewer_user_id=42,
        http_client=http,
    )


async def read_repository(client, path="src/service.py", sha=HEAD):
    method = getattr(client, "get_repository_file", None)
    assert callable(method), "缺少固定 SHA 的只读源码接口"
    return await method(7, path, sha)


async def test_repository_file_is_sha_pinned_and_path_encoded():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=file_payload("src/a b.py", BASE))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result = await read_repository(client_for(http), "src/a b.py", BASE)
    assert result.path == "src/a b.py"
    assert result.sha == BASE
    assert result.text == "def ready():\n    return True\n"
    assert seen[0].url.raw_path.split(b"?")[0].endswith(b"src%2Fa%20b.py")
    assert seen[0].url.params["ref"] == BASE
    assert seen[0].method == "GET"


@pytest.mark.parametrize(
    "mutation",
    [
        {"commit_id": BASE},
        {"ref": "dev"},
        {"file_path": "other.py"},
        {"size": True},
        {"size": 999},
        {"content_sha256": "0" * 64},
        {"encoding": "plain"},
        {"content": "not base64!"},
    ],
)
async def test_repository_file_rejects_ambiguous_or_corrupt_content(mutation):
    def handler(request):
        return httpx.Response(200, json=file_payload() | mutation)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(GitLabCoverageError):
            await read_repository(client_for(http))


@pytest.mark.parametrize(
    "path", ["../secret.py", "/outside/a", "src/../a", "src\\a", ".env", "a%2fb", "dist/app.js"]
)
async def test_repository_file_blocks_unsafe_or_excluded_paths_before_http(path):
    def handler(request):
        pytest.fail("不应向 GitLab 请求被拒绝的路径")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(GitLabCoverageError):
            await read_repository(client_for(http), path)


@pytest.mark.parametrize("status", [401, 403, 429, 500])
async def test_repository_file_failures_are_not_missing_files(status):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(status))
    ) as http:
        with pytest.raises(httpx.HTTPStatusError):
            await read_repository(client_for(http))


async def test_repository_file_missing_is_explicit():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(404))
    ) as http:
        assert await read_repository(client_for(http)) is None


@pytest.mark.parametrize(
    "content", [b"a\x00b", b"\xff", b"x" * (1024 * 1024 + 1)], ids=["nul", "utf8", "large"]
)
async def test_repository_file_rejects_binary_or_oversized_content(content):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=file_payload(content=content))
        )
    ) as http:
        with pytest.raises(GitLabCoverageError):
            await read_repository(client_for(http))


def test_complete_source_redaction_precedes_line_slicing():
    redact = getattr(diffing, "redact_source", None)
    assert callable(redact), "源码取证需要保留行号的完整文件脱敏"
    source = 'token = """\nfixture-private-value\n"""\nmkdir -p "${TEST_DIR}/bin"\n'
    text = redact("check.sh", source)
    assert len(text.splitlines()) == len(source.splitlines())
    assert "fixture-private-value" not in text.splitlines()[1]
    assert 'mkdir -p "${TEST_DIR}/bin"' in text


async def test_repository_tree_and_search_are_paged_pinned_and_locator_only():
    seen = []

    def handler(request):
        seen.append(request)
        if request.url.path.endswith("/tree"):
            return httpx.Response(
                200,
                headers={"X-Next-Page": "2"},
                json=[
                    {"path": "src/service.py", "type": "blob", "mode": "100644", "id": "c" * 40},
                    {"path": ".env", "type": "blob", "mode": "100644", "id": "d" * 40},
                ],
            )
        return httpx.Response(
            200,
            headers={"X-Next-Page": ""},
            json=[
                {
                    "path": "src/service.py",
                    "ref": BASE,
                    "project_id": 7,
                    "startline": 1,
                    "data": "DO-NOT-RETURN-SEARCH-SNIPPET",
                },
            ],
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = client_for(http)
        list_method = getattr(client, "list_repository_files", None)
        search_method = getattr(client, "search_repository_code", None)
        assert callable(list_method) and callable(search_method), "缺少安全的分页定位接口"
        tree = await list_method(7, "", BASE, page=1)
        search = await search_method(7, "ready", BASE, page=1)
    assert tree.next_page == 2
    assert [item["path"] for item in tree.items] == ["src/service.py"]
    assert search.next_page is None
    assert "DO-NOT-RETURN" not in json.dumps(search.items)
    assert all(r.url.params["ref"] == BASE for r in seen)
    assert all(r.url.params["per_page"] == "100" for r in seen)


async def test_recursive_directory_locator_has_stable_id_and_complete_page_metadata():
    pages = {
        1: httpx.Response(
            200,
            headers={"X-Next-Page": "2"},
            json=[{"path": "apps/users/migrations/0001.py", "type": "blob", "mode": "100644"}],
        ),
        2: httpx.Response(
            200,
            headers={"X-Next-Page": ""},
            json=[{"path": "apps/users/migrations/0002.py", "type": "blob", "mode": "100644"}],
        ),
    }

    async def handler(request):
        page = int(request.url.params["page"])
        return pages[page]

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        from ai_reviewer.evidence import RepositoryEvidence

        batch = RepositoryEvidence(client_for(http), 7, HEAD, BASE).new_batch()
        first = await batch.execute(
            "list_files",
            {"side": "head", "path": "apps/users/migrations", "page": 1, "recursive": True},
        )
        second = await batch.execute(
            "list_files",
            {"side": "head", "path": "apps/users/migrations", "page": 2, "recursive": True},
        )

    assert first["locator_id"] == second["locator_id"]
    assert first["truncated"] is True and second["truncated"] is False
    record = batch.metadata()[first["locator_id"]]
    assert record["kind"] == "directory"
    assert record["complete"] is True
    assert record["recursive"] is True
    assert record["paths"] == [
        "apps/users/migrations/0001.py",
        "apps/users/migrations/0002.py",
    ]


async def test_evidence_read_tracks_provenance_and_reuses_redacted_source():
    module_spec = importlib.util.find_spec("ai_reviewer.evidence")
    assert module_spec is not None, "缺少任务隔离的证据上下文"
    evidence = importlib.import_module("ai_reviewer.evidence")
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=file_payload())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        context = evidence.RepositoryEvidence(client_for(http), 7, HEAD, BASE)
        batch = context.new_batch()
        result = await batch.execute(
            "read_file",
            {
                "side": "head",
                "path": "src/service.py",
                "start_line": 1,
                "end_line": 2,
            },
        )
        second = context.new_batch()
        again = await second.execute(
            "read_file",
            {
                "side": "head",
                "path": "src/service.py",
                "start_line": 1,
                "end_line": 2,
            },
        )
    assert len(calls) == 1
    assert result["evidence_id"] == again["evidence_id"]
    assert result["sha"] == HEAD
    assert result["start_line"] == 1 and result["end_line"] == 2
    assert result["truncated"] is False
    assert result["complete_file"] is True
    assert result["evidence_id"] in batch.metadata()
    assert "return True" in result["content"]
    assert "return True" not in json.dumps(batch.metadata())


async def test_evidence_read_preserves_blank_credentials_and_masks_nonempty_values():
    from ai_reviewer.evidence import RepositoryEvidence

    path = "tests/infrastructure-sync.test.mjs"
    source = (
        "const update = { access_key_id: '', access_key_secret: '   ' }\n"
        "const create = { access_key_id: '', access_key_secret: '' }\n"
        "const active = { access_key_id: 'AK', access_key_secret: 'SK' }\n"
        "const unset = { access_key_id: null, access_key_secret: false }\n"
        "const provided = { access_key_id: config.key, access_key_secret: keySecret }\n"
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=file_payload(path, content=source.encode()))
        )
    ) as http:
        batch = RepositoryEvidence(client_for(http), 7, HEAD, BASE).new_batch()
        result = await batch.execute(
            "read_file", {"side": "head", "path": path, "start_line": 1, "end_line": 5}
        )
    lines = [line.split(": ", 1)[1] for line in result["content"].splitlines()]
    assert lines[:2] == source.splitlines()[:2]
    assert lines[3:] == source.splitlines()[3:]
    assert "access_key_id: 'AK'" not in result["content"]
    assert "access_key_secret: 'SK'" not in result["content"]
    assert result["sha"] == HEAD and result["complete_file"] is True
    assert result["end_line"] == result["total_lines"] == 5


async def test_partial_source_excerpt_is_not_a_complete_file_check():
    from ai_reviewer.evidence import RepositoryEvidence

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=file_payload()))
    ) as http:
        batch = RepositoryEvidence(client_for(http), 7, HEAD, BASE).new_batch()
        result = await batch.execute(
            "read_file",
            {"side": "head", "path": "src/service.py", "start_line": 2, "end_line": 2},
        )

    assert result["truncated"] is True
    assert result["complete_file"] is False
    assert batch.completion_checkpoint()["complete_read_paths"] == []


@pytest.mark.parametrize(
    "arguments",
    [
        {"side": "dev"},
        {"project_id": 99},
        {"ref": HEAD},
        {"url": "https://evil.test"},
        {"start_line": "1"},
        {"start_line": True},
        {"end_line": 0},
    ],
)
async def test_tool_arguments_cannot_override_scope(arguments):
    from ai_reviewer.evidence import EvidenceError, RepositoryEvidence

    batch = RepositoryEvidence(None, 7, HEAD, BASE).new_batch()
    with pytest.raises(EvidenceError, match="agent_invalid_tool_arguments"):
        await batch.execute(
            "read_file",
            {
                "side": "head",
                "path": "a.py",
                "start_line": 1,
                "end_line": 2,
                **arguments,
            },
        )


@pytest.mark.parametrize(
    ("name", "arguments", "expected_code", "expected_reason"),
    [
        (
            "read_file",
            {"side": "head", "path": "a" * 501, "start_line": 1, "end_line": 1},
            "evidence_path_denied",
            "unsafe_syntax",
        ),
        (
            "search_code",
            {"side": "head", "query": "q" * 201, "page": 1},
            "agent_invalid_tool_arguments",
            None,
        ),
    ],
)
async def test_oversized_tool_arguments_still_rejected_on_execution(
    name, arguments, expected_code, expected_reason
):
    from ai_reviewer.evidence import EvidenceError, RepositoryEvidence

    batch = RepositoryEvidence(None, 7, HEAD, BASE).new_batch()
    with pytest.raises(EvidenceError) as captured:
        await batch.execute(name, arguments)
    assert captured.value.error_code == expected_code
    if expected_reason is None:
        assert captured.value.evidence_diagnostics == {}
    else:
        assert captured.value.evidence_diagnostics == {"reason": expected_reason}


async def test_evidence_range_and_file_budget_are_explicit():
    from ai_reviewer.evidence import EvidenceError, RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryFile

    class Files:
        async def get_repository_file(self, project_id, path, sha):
            return RepositoryFile(path, sha, "value = 1\n")

    context = RepositoryEvidence(Files(), 7, HEAD, BASE)
    batch = context.new_batch()
    with pytest.raises(EvidenceError, match="evidence_invalid_range"):
        await batch.execute(
            "read_file",
            {
                "side": "head",
                "path": "a.py",
                "start_line": 99,
                "end_line": 100,
            },
        )
    for i in range(99):
        await context.read(HEAD, f"file{i}.py")
    with pytest.raises(EvidenceError, match="evidence_file_budget"):
        await context.read(BASE, "a.py")


async def test_evidence_source_budget_is_shared_by_batch_stages_not_other_batches():
    from ai_reviewer.evidence import EvidenceError, RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryFile

    class Files:
        async def get_repository_file(self, project_id, path, sha):
            return RepositoryFile(path, sha, "value = 1\n" * 1000)

    context = RepositoryEvidence(Files(), 7, HEAD, BASE, max_context_chars=30_000)
    batch = context.new_batch()
    per_file_chars = len("\n".join(f"{line}: value = 1" for line in range(1, 1001)))
    for index in range(2):
        await batch.execute(
            "read_file",
            {
                "side": "head",
                "path": f"file{index}.py",
                "start_line": 1,
                "end_line": 1000,
            },
        )
    with pytest.raises(EvidenceError, match="evidence_context_budget"):
        await batch.execute(
            "read_file",
            {"side": "head", "path": "file2.py", "start_line": 1, "end_line": 1000},
        )
    assert batch.chars == per_file_chars * 2
    assert (
        await context.new_batch().execute(
            "read_file",
            {"side": "head", "path": "file0.py", "start_line": 1, "end_line": 1000},
        )
    )["status"] == "ok"


@pytest.mark.parametrize(
    "source",
    [
        "@@ -1 +1 @@\n+literal\n\\ No newline at end of file",
        'api_key = """\r\nfixture-secret\r\n"""\r\nnormal\r\n',
        "-----BEGIN PRIVATE KEY-----\nfixture-secret\n-----END PRIVATE KEY-----\nsafe\n",
    ],
)
def test_source_redaction_preserves_line_positions(source):
    result = diffing.redact_source("a.py", source)
    assert len(result.splitlines()) == len(source.splitlines())
    assert "fixture-secret" not in result


async def test_search_terms_and_paths_do_not_enter_transport_logs(caplog):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=[]))
    ) as http:
        with caplog.at_level(logging.DEBUG):
            await client_for(http).search_repository_code(7, "private-search-term", HEAD)
    assert "private-search-term" not in caplog.text


@pytest.mark.parametrize(
    "mutation",
    [
        {"ref": "dev"},
        {"project_id": 9},
        {"startline": True},
        {"path": "../other.py"},
    ],
)
async def test_search_scope_mismatch_is_not_empty_result(mutation):
    payload = [{"path": "a.py", "ref": HEAD, "project_id": 7, "startline": 1, **mutation}]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    ) as http:
        with pytest.raises(GitLabCoverageError):
            await client_for(http).search_repository_code(7, "ready", HEAD)


async def test_paginated_locator_is_explicit_until_all_pages_fetched():
    from ai_reviewer.evidence import RepositoryEvidence

    def handle(request):
        page = int(request.url.params["page"])
        return httpx.Response(200, headers={"X-Next-Page": "2" if page == 1 else ""}, json=[])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        batch = RepositoryEvidence(client_for(http), 7, HEAD, BASE).new_batch()
        first = await batch.execute("list_files", {"side": "base", "path": "", "page": 1})
        assert first["truncated"] is True and batch.pending_pages
        second = await batch.execute("list_files", {"side": "base", "path": "", "page": 2})
        assert second["truncated"] is False and not batch.pending_pages


async def test_empty_file_is_real_evidence_and_missing_base_is_not_default_branch():
    from ai_reviewer.evidence import EvidenceError, RepositoryEvidence

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, json=file_payload(path="src/service.py", content=b"")
            )
        )
    ) as http:
        repo = RepositoryEvidence(client_for(http), 7, HEAD, None)
        batch = repo.new_batch()
        args = {"side": "head", "path": "src/service.py", "start_line": 1, "end_line": 5}
        value = await batch.execute("read_file", args)
        assert value["status"] == "ok" and value["total_lines"] == 0
        repo.locator_paths.add((HEAD, "src/service.py"))
        assert repo.incomplete_reasons() == []
        assert batch.blocking_reasons() == []
        with pytest.raises(EvidenceError, match="evidence_base_unavailable"):
            await batch.execute("read_file", {**args, "side": "base"})


@pytest.mark.parametrize(
    ("reads", "missing", "expected"),
    [
        ((), set(), ["search_unread"]),
        ((("head", "unrelated.js"),), set(), ["search_unread"]),
        ((("base", "service.js"),), set(), ["search_unread"]),
        ((("head", "service.js"),), {(HEAD, "service.js")}, ["search_unread"]),
        ((("head", "service.js"),), set(), []),
        ((("head", "service.test.js"),), set(), []),
    ],
    ids=["no-read", "unrelated", "other-sha", "not-found", "hit", "incidental-test"],
)
async def test_search_obligation_needs_one_same_sha_hit_read(reads, missing, expected):
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryFile, RepositoryPage

    class Files:
        async def search_repository_code(self, project, query, sha, *, page):
            return RepositoryPage(
                (
                    {"path": "service.js", "type": "blob"},
                    {"path": "service.test.js", "type": "blob"},
                ),
                None,
            )

        async def get_repository_file(self, project, path, sha):
            if (sha, path) in missing:
                return None
            return RepositoryFile(path, sha, "fixture content\n")

    batch = RepositoryEvidence(Files(), 7, HEAD, BASE).new_batch()
    await batch.execute("search_code", {"side": "head", "query": "ready", "page": 1})
    for side, path in reads:
        await batch.execute(
            "read_file",
            {
                "side": side,
                "path": path,
                "start_line": 1,
                "end_line": 1,
            },
        )
    assert batch.blocking_reasons() == expected


async def test_blocking_reasons_can_exclude_search_without_weakening_other_gates():
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryFile, RepositoryPage

    class Files:
        async def search_repository_code(self, project, query, sha, *, page):
            return RepositoryPage(({"path": "src/search.ts", "type": "blob"},), None)

        async def list_repository_files(self, project, path, sha, *, page, recursive=False):
            return RepositoryPage(
                (
                    {"path": "src/implementation.ts", "type": "blob"},
                    {"path": "tests/implementation.test.ts", "type": "blob"},
                ),
                2,
            )

        async def get_repository_file(self, project, path, sha):
            return RepositoryFile(path, sha, "fixture content\n")

    batch = RepositoryEvidence(Files(), 7, HEAD, BASE).new_batch()
    await batch.execute("search_code", {"side": "head", "query": "ready", "page": 1})
    await batch.execute("list_files", {"side": "head", "path": "src", "page": 1})

    assert batch.blocking_reasons() == [
        "implementation_unread",
        "locator_pages_incomplete",
        "search_unread",
        "tests_unread",
    ]
    assert batch.blocking_reasons(include_search=False) == [
        "implementation_unread",
        "locator_pages_incomplete",
        "tests_unread",
    ]
    assert all(
        group["kind"] != "search" for group in batch.blocking_unread_groups(include_search=False)
    )


async def test_repository_search_unread_survives_checkpoint_restore_with_other_reads():
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryFile, RepositoryPage

    class Files:
        async def search_repository_code(self, project, query, sha, *, page):
            return RepositoryPage(
                (
                    {"path": "src/search_one.ts", "type": "blob"},
                    {"path": "src/search_two.ts", "type": "blob"},
                ),
                None,
            )

        async def list_repository_files(self, project, path, sha, *, page, recursive=False):
            return RepositoryPage(({"path": "src/other.ts", "type": "blob"},), None)

        async def get_repository_file(self, project, path, sha):
            return RepositoryFile(path, sha, "fixture content\n")

    repository = RepositoryEvidence(Files(), 7, HEAD, BASE)
    batch = repository.new_batch()
    await batch.execute("search_code", {"side": "head", "query": "ready", "page": 1})
    await batch.execute("list_files", {"side": "head", "path": "src", "page": 1})
    await batch.execute(
        "read_file",
        {"side": "head", "path": "src/other.ts", "start_line": 1, "end_line": 1},
    )

    repository.record_batch_search_disclosure(batch)
    assert "search_unread" in repository.incomplete_reasons()

    checkpoint = batch.completion_checkpoint()
    restored_repository = RepositoryEvidence(Files(), 7, HEAD, BASE)
    restored = restored_repository.new_batch()
    restored.read_paths = set(batch.read_paths)
    restored_repository.read_paths = set(batch.read_paths)
    restored.restore_completion(checkpoint, mirror=True)
    restored_repository.record_batch_search_disclosure(restored)

    assert "search_unread" in restored_repository.incomplete_reasons()


async def test_repository_search_unread_is_recorded_per_batch_without_cross_masking():
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryFile, RepositoryPage

    class Files:
        async def search_repository_code(self, project, query, sha, *, page):
            return RepositoryPage(({"path": f"src/{query}.ts", "type": "blob"},), None)

        async def get_repository_file(self, project, path, sha):
            return RepositoryFile(path, sha, "fixture content\n")

    repository = RepositoryEvidence(Files(), 7, HEAD, BASE)
    first = repository.new_batch()
    await first.execute("search_code", {"side": "head", "query": "unread", "page": 1})
    await first.execute(
        "read_file",
        {"side": "head", "path": "src/other.ts", "start_line": 1, "end_line": 1},
    )
    assert first.has_unread_search() is True
    repository.record_batch_search_disclosure(first)

    second = repository.new_batch()
    await second.execute("search_code", {"side": "head", "query": "read", "page": 1})
    await second.execute(
        "read_file",
        {"side": "head", "path": "src/read.ts", "start_line": 1, "end_line": 1},
    )
    assert second.has_unread_search() is False
    repository.record_batch_search_disclosure(second)

    assert repository.has_unread_search is True
    assert "search_unread" in repository.incomplete_reasons()


async def test_directory_test_group_is_disclosed_after_same_sha_read():
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryFile, RepositoryPage

    class Files:
        async def search_repository_code(self, project, query, sha, *, page):
            return RepositoryPage(({"path": "service.js", "type": "blob"},), None)

        async def list_repository_files(self, project, path, sha, *, page, recursive=False):
            return RepositoryPage(
                (
                    {"path": "service.js", "type": "blob"},
                    {"path": "tests/service.test.js", "type": "blob"},
                ),
                None,
            )

        async def get_repository_file(self, project, path, sha):
            return RepositoryFile(path, sha, "fixture content\n")

    repo = RepositoryEvidence(Files(), 7, HEAD, BASE)
    batch = repo.new_batch()
    await batch.execute("search_code", {"side": "head", "query": "ready", "page": 1})
    await batch.execute("list_files", {"side": "head", "path": "", "page": 1})
    await batch.execute(
        "read_file", {"side": "head", "path": "service.js", "start_line": 1, "end_line": 1}
    )
    assert batch.blocking_unread_groups() == []
    assert batch.blocking_reasons() == []
    assert repo.incomplete_reasons() == ["tests_unread"]
    assert batch.has_incomplete_directories() is False
    await batch.execute(
        "read_file",
        {"side": "head", "path": "tests/service.test.js", "start_line": 1, "end_line": 1},
    )
    assert batch.blocking_reasons() == []
    assert repo.incomplete_reasons() == []


async def test_complete_directory_unread_is_disclosure_when_same_sha_source_read():
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryFile, RepositoryPage

    implementations = tuple(f"src/impl_{index}.py" for index in range(22))

    class Files:
        async def list_repository_files(self, project, path, sha, *, page, recursive=False):
            return RepositoryPage(
                tuple({"path": item, "type": "blob"} for item in implementations),
                None,
            )

        async def get_repository_file(self, project, path, sha):
            return RepositoryFile(path, sha, "fixture content\n")

    repo = RepositoryEvidence(Files(), 7, HEAD, BASE)
    batch = repo.new_batch()
    await batch.execute("list_files", {"side": "head", "path": "src", "page": 1})
    await batch.execute(
        "read_file",
        {"side": "head", "path": "src/other.py", "start_line": 1, "end_line": 1},
    )

    assert "implementation_unread" not in batch.blocking_reasons()
    assert batch.blocking_unread_groups() == []
    assert "implementation_unread" in repo.incomplete_reasons()
    assert batch.has_incomplete_directories() is False


async def test_complete_directory_zero_source_reads_remains_hard_blocking():
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryPage

    implementations = tuple(f"src/impl_{index}.py" for index in range(22))

    class Files:
        async def list_repository_files(self, project, path, sha, *, page, recursive=False):
            return RepositoryPage(
                tuple({"path": item, "type": "blob"} for item in implementations),
                None,
            )

    repo = RepositoryEvidence(Files(), 7, HEAD, BASE)
    batch = repo.new_batch()
    await batch.execute("list_files", {"side": "head", "path": "src", "page": 1})

    assert batch.blocking_reasons() == ["implementation_unread"]
    assert batch.blocking_unread_groups() == [
        {
            "side": "head",
            "kind": "implementation",
            "paths": sorted(implementations),
        }
    ]
    assert "implementation_unread" in repo.incomplete_reasons()


async def test_head_directory_unread_not_masked_by_base_source_read():
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryFile, RepositoryPage

    class Files:
        async def list_repository_files(self, project, path, sha, *, page, recursive=False):
            return RepositoryPage(({"path": "src/head_only.py", "type": "blob"},), None)

        async def get_repository_file(self, project, path, sha):
            return RepositoryFile(path, sha, "fixture content\n")

    repo = RepositoryEvidence(Files(), 7, HEAD, BASE)
    batch = repo.new_batch()
    await batch.execute("list_files", {"side": "head", "path": "src", "page": 1})
    await batch.execute(
        "read_file",
        {"side": "base", "path": "src/base_only.py", "start_line": 1, "end_line": 1},
    )

    assert batch.blocking_reasons() == ["implementation_unread"]
    assert batch.blocking_unread_groups() == [
        {"side": "head", "kind": "implementation", "paths": ["src/head_only.py"]}
    ]
    assert "implementation_unread" in repo.incomplete_reasons()


async def test_directory_pending_page_blocks_after_unrelated_source_read():
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryFile, RepositoryPage

    class Files:
        async def list_repository_files(self, project, path, sha, *, page, recursive=False):
            return RepositoryPage(
                ({"path": "src/impl.py", "type": "blob"},),
                2 if page == 1 else None,
            )

        async def get_repository_file(self, project, path, sha):
            return RepositoryFile(path, sha, "fixture content\n")

    batch = RepositoryEvidence(Files(), 7, HEAD, BASE).new_batch()
    await batch.execute("list_files", {"side": "head", "path": "src", "page": 1})
    await batch.execute(
        "read_file",
        {"side": "head", "path": "src/other.py", "start_line": 1, "end_line": 1},
    )

    assert batch.blocking_reasons() == ["locator_pages_incomplete"]
    assert batch.has_incomplete_directories() is True
    assert batch.blocking_pending_directory_pages() == [
        {"side": "head", "path": "src", "recursive": False, "page": 2}
    ]


async def test_search_pending_page_is_disclosed_but_not_blocking():
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryFile, RepositoryPage

    class Files:
        async def search_repository_code(self, project, query, sha, *, page):
            return RepositoryPage(({"path": "service.js", "type": "blob"},), 2)

        async def get_repository_file(self, project, path, sha):
            return RepositoryFile(path, sha, "fixture content\n")

    repository = RepositoryEvidence(Files(), 7, HEAD, BASE)
    batch = repository.new_batch()
    await batch.execute("search_code", {"side": "head", "query": "ready", "page": 1})
    await batch.execute(
        "read_file", {"side": "head", "path": "service.js", "start_line": 1, "end_line": 1}
    )
    assert batch.blocking_pending_directory_pages() == []
    assert batch.directory_pending_pages == {}
    assert batch.blocking_reasons() == []
    # 全量披露仍保留搜索续页，供报告 evidence=partial。
    assert repository.incomplete_reasons() == ["locator_pages_incomplete"]
    assert repository.pending_pages


async def test_directory_pending_page_is_hard_blocking_until_consumed():
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryPage

    class Files:
        async def list_repository_files(self, project, path, sha, *, page, recursive=False):
            return RepositoryPage((), 2 if page == 1 else None)

    batch = RepositoryEvidence(Files(), 7, HEAD, BASE).new_batch()
    await batch.execute("list_files", {"side": "head", "path": "apps/users/migrations", "page": 1})
    assert batch.blocking_pending_directory_pages() == [
        {
            "side": "head",
            "path": "apps/users/migrations",
            "recursive": False,
            "page": 2,
        }
    ]
    assert batch.blocking_reasons() == ["locator_pages_incomplete"]
    await batch.execute("list_files", {"side": "head", "path": "apps/users/migrations", "page": 2})
    assert batch.blocking_pending_directory_pages() == []
    assert batch.blocking_reasons() == []


async def test_restored_directory_last_page_cannot_claim_complete():
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryPage

    class Files:
        async def list_repository_files(self, project, path, sha, *, page, recursive=False):
            return RepositoryPage((), 2 if page == 1 else None)

    repository = RepositoryEvidence(Files(), 7, HEAD, BASE)
    original = repository.new_batch()
    await original.execute("list_files", {"side": "head", "path": "src", "page": 1})
    recovered = repository.new_batch()
    recovered.restore_completion(original.completion_checkpoint())

    second = await recovered.execute("list_files", {"side": "head", "path": "src", "page": 2})

    record = recovered.metadata()[second["locator_id"]]
    assert record["complete"] is False
    assert record["truncated"] is True
    assert second["truncated"] is True
    # 非连续末页不消费欠页，并引导从第 1 页连续补齐。
    assert recovered.has_incomplete_directories() is True
    assert recovered.directory_pending_pages
    assert recovered.blocking_pending_directory_pages() == [
        {"side": "head", "path": "src", "recursive": False, "page": 1}
    ]
    assert recovered.blocking_reasons() == ["locator_pages_incomplete"]

    await recovered.execute("list_files", {"side": "head", "path": "src", "page": 1})
    await recovered.execute("list_files", {"side": "head", "path": "src", "page": 2})
    assert recovered.has_incomplete_directories() is False
    assert recovered.blocking_pending_directory_pages() == []


async def test_resumed_complete_directory_replay_of_last_page_stays_incomplete():
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryPage

    class Files:
        async def list_repository_files(self, project, path, sha, *, page, recursive=False):
            return RepositoryPage((), 2 if page == 1 else None)

    repository = RepositoryEvidence(Files(), 7, HEAD, BASE)
    original = repository.new_batch()
    await original.execute("list_files", {"side": "head", "path": "src", "page": 1})
    await original.execute("list_files", {"side": "head", "path": "src", "page": 2})
    assert original.has_incomplete_directories() is False
    checkpoint = original.completion_checkpoint()
    assert checkpoint["pending_pages"] == []
    assert len(checkpoint["seen_pages"]) == 2

    recovered = repository.new_batch()
    recovered.restore_completion(checkpoint)
    replay = await recovered.execute("list_files", {"side": "head", "path": "src", "page": 2})

    record = recovered.metadata()[replay["locator_id"]]
    assert record["complete"] is False
    assert recovered.has_incomplete_directories() is True
    assert recovered.blocking_pending_directory_pages() == [
        {"side": "head", "path": "src", "recursive": False, "page": 1}
    ]

    await recovered.execute("list_files", {"side": "head", "path": "src", "page": 1})
    await recovered.execute("list_files", {"side": "head", "path": "src", "page": 2})
    assert recovered.has_incomplete_directories() is False


async def _directory_checkpoint():
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryPage

    class Files:
        async def list_repository_files(self, project, path, sha, *, page, recursive=False):
            return RepositoryPage((), 2 if page == 1 else None)

    batch = RepositoryEvidence(Files(), 7, HEAD, BASE).new_batch()
    await batch.execute("list_files", {"side": "head", "path": "src", "page": 1})
    return batch.completion_checkpoint()


async def test_completion_checkpoint_rejects_legacy_and_inconsistent_shapes():
    from ai_reviewer.evidence import EvidenceError, RepositoryEvidence

    repository = RepositoryEvidence(None, 7, HEAD, BASE)
    valid = repository.new_batch().completion_checkpoint()
    assert set(valid) == {
        "locator_calls",
        "locator_paths",
        "locator_test_paths",
        "pending_pages",
        "seen_pages",
        "complete_read_paths",
        "search_locator_paths",
        "directory_locator_paths",
        "directory_pending_pages",
    }
    legacy = {key: value for key, value in valid.items() if key != "search_locator_paths"}
    extra = {**valid, "legacy_field": []}
    inconsistent = {
        **valid,
        "locator_paths": [[HEAD, "service.js"]],
        "directory_locator_paths": [[HEAD, "other.js"]],
    }
    for value in (legacy, extra, inconsistent):
        with pytest.raises(EvidenceError, match="invalid_agent_checkpoint"):
            repository.new_batch().restore_completion(value)


async def test_completion_checkpoint_rejects_invalid_directory_pending_pages():
    from ai_reviewer.evidence import EvidenceError, RepositoryEvidence

    checkpoint = await _directory_checkpoint()
    entries = checkpoint["directory_pending_pages"]
    assert entries
    entry = entries[0]
    repository = RepositoryEvidence(None, 7, HEAD, BASE)

    def changed(index, value):
        mutated = [list(item) for item in entries]
        mutated[0][index] = value
        return {**checkpoint, "directory_pending_pages": mutated}

    bad_values = [
        {**checkpoint, "directory_pending_pages": [*entries, list(entry)]},
        changed(0, "f" * 64),
        changed(2, "c" * 40),
        changed(3, ".env"),
        changed(1, 0),
        changed(1, True),
        changed(4, "yes"),
        {**checkpoint, "pending_pages": []},
    ]
    for value in bad_values:
        with pytest.raises(EvidenceError, match="invalid_agent_checkpoint"):
            repository.new_batch().restore_completion(value)


@pytest.mark.parametrize("items", [(), ({"path": "src/tests", "type": "tree"},)])
async def test_empty_locator_and_directory_do_not_require_source_read(items):
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryPage

    class Files:
        async def list_repository_files(self, project, path, sha, *, page):
            return RepositoryPage(items, None)

    repo = RepositoryEvidence(Files(), 7, HEAD, BASE)
    batch = repo.new_batch()
    await batch.execute("list_files", {"side": "head", "path": "", "page": 1})
    assert batch.blocking_reasons() == []
    assert repo.incomplete_reasons() == []


async def test_search_page_progress_does_not_clear_directory_pending_page():
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryPage

    class Files:
        async def search_repository_code(self, project, query, sha, *, page):
            return RepositoryPage((), 2 if page == 1 else None)

        async def list_repository_files(self, project, path, sha, *, page, recursive=False):
            return RepositoryPage((), 2 if page == 1 else None)

    batch = RepositoryEvidence(Files(), 7, HEAD, BASE).new_batch()
    await batch.execute("list_files", {"side": "head", "path": "src", "page": 1})
    assert batch.blocking_pending_directory_pages()

    await batch.execute("search_code", {"side": "head", "query": "ready", "page": 1})
    await batch.execute("search_code", {"side": "head", "query": "ready", "page": 2})

    assert batch.blocking_pending_directory_pages() == [
        {"side": "head", "path": "src", "recursive": False, "page": 2}
    ]
    assert batch.blocking_reasons() == ["locator_pages_incomplete"]


async def test_completion_checkpoint_restores_pending_pages_and_requires_fresh_reads():
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import RepositoryFile, RepositoryPage

    class Files:
        async def search_repository_code(self, project, query, sha, *, page):
            return RepositoryPage(({"path": "service.js", "line": 1},), 2 if page == 1 else None)

        async def get_repository_file(self, project, path, sha):
            return RepositoryFile(path, sha, "fixture content\n")

    repo = RepositoryEvidence(Files(), 7, HEAD, BASE)
    original = repo.new_batch()
    await original.execute("search_code", {"side": "head", "query": "ready", "page": 1})
    await original.execute(
        "read_file", {"side": "head", "path": "service.js", "start_line": 1, "end_line": 1}
    )
    recovered = repo.new_batch()
    recovered.restore_completion(original.completion_checkpoint())
    assert recovered.pending_pages
    assert recovered.blocking_reasons() == ["search_unread"]
    await recovered.execute("search_code", {"side": "head", "query": "ready", "page": 2})
    await recovered.execute(
        "read_file", {"side": "head", "path": "service.js", "start_line": 1, "end_line": 1}
    )
    assert not recovered.pending_pages
    assert recovered.blocking_reasons() == []


def _validation_error_for_many_fields():
    from pydantic import BaseModel, ValidationError

    class ManyArguments(BaseModel):
        side: str
        path: str
        page: int
        recursive: bool
        query: str
        start_line: int
        end_line: int
        first_extra: int
        second_extra: int
        third_extra: int

    try:
        ManyArguments.model_validate({})
    except ValidationError as error:
        return error
    raise AssertionError("expected a validation error")


async def test_tool_schema_issues_are_field_level_and_never_echo_values():
    from ai_reviewer.evidence import EvidenceError, RepositoryEvidence

    batch = RepositoryEvidence(None, 7, HEAD, BASE).new_batch()

    with pytest.raises(EvidenceError) as missing:
        await batch.execute("read_file", {"side": "head", "path": "a.py", "start_line": 1})
    assert missing.value.schema_issues == ("missing:end_line",)

    with pytest.raises(EvidenceError) as extra:
        await batch.execute(
            "read_file",
            {
                "side": "head",
                "path": "a.py",
                "start_line": 1,
                "end_line": 2,
                "project_id": 99,
            },
        )
    assert extra.value.schema_issues == ("extra_forbidden:project_id",)

    with pytest.raises(EvidenceError) as strict_type:
        await batch.execute(
            "read_file",
            {"side": "head", "path": "a.py", "start_line": "1", "end_line": 2},
        )
    assert strict_type.value.schema_issues == ("int_type:start_line",)

    with pytest.raises(EvidenceError) as range_error:
        await batch.execute(
            "read_file",
            {"side": "head", "path": "a.py", "start_line": 1, "end_line": 0},
        )
    assert range_error.value.schema_issues == ("greater_than_equal:end_line",)

    with pytest.raises(EvidenceError) as reverse:
        await batch.execute(
            "read_file",
            {"side": "head", "path": "a.py", "start_line": 3, "end_line": 2},
        )
    assert reverse.value.schema_issues == ("invalid_range:end_line",)


async def test_tool_schema_issues_collapse_unknown_and_malicious_keys():
    from ai_reviewer.evidence import EvidenceError, RepositoryEvidence

    batch = RepositoryEvidence(None, 7, HEAD, BASE).new_batch()
    private_value = "private-value"
    private_path = "private/module.py"
    private_query = "private-search-term"
    with pytest.raises(EvidenceError) as long_key:
        await batch.execute(
            "read_file",
            {
                "side": "head",
                "path": private_path,
                "start_line": 1,
                "end_line": 2,
                "x" * 40: private_value,
            },
        )
    assert long_key.value.schema_issues == ("extra_forbidden:extra",)

    with pytest.raises(EvidenceError) as malicious:
        await batch.execute(
            "search_code",
            {
                "side": "head",
                "query": private_query,
                "page": 0,
                "https://evil.test/" + private_value: private_value,
                "bad\nkey": private_value,
            },
        )
    assert malicious.value.schema_issues == (
        "greater_than_equal:page",
        "extra_forbidden:extra",
    )
    rendered = " ".join(malicious.value.schema_issues)
    for secret in (private_value, private_path, private_query, "evil.test", "\n"):
        assert secret not in rendered


def test_tool_schema_issue_limits_preserve_order_and_dedupe():
    from ai_reviewer.evidence import _tool_schema_issue_codes

    codes = _tool_schema_issue_codes(_validation_error_for_many_fields(), limit=8)

    assert len(codes) == 8
    assert codes == (
        "missing:side",
        "missing:path",
        "missing:page",
        "missing:recursive",
        "missing:query",
        "missing:start_line",
        "missing:end_line",
        "missing:first_extra",
    )


async def test_context_budget_failure_does_not_consume_or_register_source():
    import ai_reviewer.evidence as evidence_module

    source = "".join(f"line-{index}\n" for index in range(1, 201))

    def handler(request):
        del request
        return httpx.Response(200, json=file_payload(content=source.encode()))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        repository = evidence_module.RepositoryEvidence(
            client_for(http), 7, HEAD, BASE, max_context_chars=10
        )
        batch = repository.new_batch()
        with pytest.raises(evidence_module.EvidenceError) as captured:
            await batch.execute(
                "read_file",
                {"side": "head", "path": "src/service.py", "start_line": 1, "end_line": 200},
            )
        error = captured.value
        assert error.error_code == "evidence_context_budget"
        assert error.evidence_diagnostics == {
            "remaining_chars": 10,
            "requested_chars": len("\n".join(f"{index}: line-{index}" for index in range(1, 201))),
            "file_total_lines": 200,
        }
        assert batch.chars == 0
        assert batch.delivered_ranges == {}
        assert batch.records == {}
        assert batch.read_paths == set()
        assert batch.complete_read_paths == set()
        assert repository.read_paths == set()
        assert (HEAD, "src/service.py") in repository.requested

        # 同文件缩窗重读命中缓存，交付后才登记已读；分片按新增行计费。
        repository.max_context_chars = 1_000
        narrowed = await batch.execute(
            "read_file",
            {"side": "head", "path": "src/service.py", "start_line": 1, "end_line": 2},
        )
    assert narrowed["status"] == "ok"
    assert narrowed["complete_file"] is False
    assert batch.delivered_ranges == {(HEAD, "src/service.py"): [(1, 2)]}
    assert batch.read_paths == {(HEAD, "src/service.py")}
    assert repository.read_paths == {(HEAD, "src/service.py")}
    assert batch.complete_read_paths == set()


def test_direct_consume_over_budget_reports_remaining_and_requested():
    import ai_reviewer.evidence as evidence_module

    batch = evidence_module.RepositoryEvidence(None, 7, HEAD, BASE).new_batch()
    batch.consume(5)
    with pytest.raises(evidence_module.EvidenceError) as captured:
        batch.consume(evidence_module.MAX_CONTEXT_CHARS)
    assert captured.value.error_code == "evidence_context_budget"
    assert captured.value.evidence_diagnostics == {
        "remaining_chars": evidence_module.MAX_CONTEXT_CHARS - 5,
        "requested_chars": evidence_module.MAX_CONTEXT_CHARS,
    }
    assert batch.chars == 5


@pytest.mark.parametrize(
    "slices",
    [
        ((1, 5), (6, 10)),
        ((1, 7), (5, 10)),
        ((6, 10), (1, 5)),
    ],
)
async def test_contiguous_or_overlapping_slices_form_complete_file(slices):
    from ai_reviewer.evidence import RepositoryEvidence

    source = "".join(f"line-{index}\n" for index in range(1, 11))
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=file_payload(content=source.encode()))
        )
    ) as http:
        repository = RepositoryEvidence(client_for(http), 7, HEAD, BASE)
        batch = repository.new_batch()
        results = [
            await batch.execute(
                "read_file",
                {
                    "side": "head",
                    "path": "src/service.py",
                    "start_line": start,
                    "end_line": end,
                },
            )
            for start, end in slices
        ]

    assert all(result["complete_file"] is False for result in results)
    assert batch.complete_read_paths == {(HEAD, "src/service.py")}
    assert batch.read_paths == {(HEAD, "src/service.py")}


async def test_slices_with_line_gap_do_not_form_complete_file():
    from ai_reviewer.evidence import RepositoryEvidence

    source = "".join(f"line-{index}\n" for index in range(1, 11))
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=file_payload(content=source.encode()))
        )
    ) as http:
        repository = RepositoryEvidence(client_for(http), 7, HEAD, BASE)
        batch = repository.new_batch()
        for start, end in ((1, 4), (6, 10)):
            await batch.execute(
                "read_file",
                {
                    "side": "head",
                    "path": "src/service.py",
                    "start_line": start,
                    "end_line": end,
                },
            )

    assert batch.delivered_ranges == {(HEAD, "src/service.py"): [(1, 4), (6, 10)]}
    assert batch.complete_read_paths == set()


def test_complete_source_paths_rejects_zero_start_nonempty_record():
    from ai_reviewer.evidence import complete_source_paths

    def record(start_line, end_line, total_lines):
        return {
            "source:service": {
                "status": "ok",
                "sha": HEAD,
                "path": "src/service.py",
                "start_line": start_line,
                "end_line": end_line,
                "total_lines": total_lines,
                "complete_file": True,
                "truncated": False,
            }
        }

    assert complete_source_paths(record(0, 3, 3)) == set()
    assert complete_source_paths(record(0, 0, 0)) == {(HEAD, "src/service.py")}


async def test_empty_file_read_forms_complete_coverage():
    from ai_reviewer.evidence import RepositoryEvidence

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=file_payload(path="src/empty.py", content=b""))
        )
    ) as http:
        repository = RepositoryEvidence(client_for(http), 7, HEAD, BASE)
        batch = repository.new_batch()
        result = await batch.execute(
            "read_file",
            {"side": "head", "path": "src/empty.py", "start_line": 1, "end_line": 1},
        )

    assert result["start_line"] == 0
    assert result["end_line"] == 0
    assert result["total_lines"] == 0
    assert result["complete_file"] is True
    assert batch.chars == 0
    assert batch.complete_read_paths == {(HEAD, "src/empty.py")}


async def test_overlapping_slices_charge_only_new_lines_and_honor_custom_budget():
    from ai_reviewer.evidence import EvidenceError, RepositoryEvidence

    source = "".join(f"line-{index}\n" for index in range(1, 11))
    full_text = "\n".join(f"{index}: line-{index}" for index in range(1, 11))
    first_text = "\n".join(f"{index}: line-{index}" for index in range(1, 6))

    def handler(request):
        path = "src/other.py" if "other.py" in str(request.url) else "src/service.py"
        return httpx.Response(200, json=file_payload(path=path, content=source.encode()))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        repository = RepositoryEvidence(
            client_for(http), 7, HEAD, BASE, max_context_chars=len(full_text)
        )
        batch = repository.new_batch()
        await batch.execute(
            "read_file",
            {"side": "head", "path": "src/service.py", "start_line": 1, "end_line": 5},
        )
        assert batch.chars == len(first_text)
        await batch.execute(
            "read_file",
            {"side": "head", "path": "src/service.py", "start_line": 1, "end_line": 5},
        )
        assert batch.chars == len(first_text)
        await batch.execute(
            "read_file",
            {"side": "head", "path": "src/service.py", "start_line": 4, "end_line": 8},
        )
        await batch.execute(
            "read_file",
            {"side": "head", "path": "src/service.py", "start_line": 6, "end_line": 10},
        )
        assert batch.chars == len(full_text)
        assert batch.delivered_ranges == {(HEAD, "src/service.py"): [(1, 10)]}
        assert batch.complete_read_paths == {(HEAD, "src/service.py")}
        with pytest.raises(EvidenceError) as captured:
            await batch.execute(
                "read_file",
                {"side": "head", "path": "src/other.py", "start_line": 1, "end_line": 1},
            )
    assert captured.value.evidence_diagnostics["remaining_chars"] == 0


async def test_failed_slice_does_not_mutate_delivered_ranges_or_complete_paths():
    from ai_reviewer.evidence import EvidenceError, RepositoryEvidence

    source = "".join(f"line-{index}\n" for index in range(1, 11))
    first_text = "\n".join(f"{index}: line-{index}" for index in range(1, 4))
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=file_payload(content=source.encode()))
        )
    ) as http:
        repository = RepositoryEvidence(
            client_for(http), 7, HEAD, BASE, max_context_chars=len(first_text) + 5
        )
        batch = repository.new_batch()
        await batch.execute(
            "read_file",
            {"side": "head", "path": "src/service.py", "start_line": 1, "end_line": 3},
        )
        before_records = dict(batch.records)
        with pytest.raises(EvidenceError, match="evidence_context_budget"):
            await batch.execute(
                "read_file",
                {"side": "head", "path": "src/service.py", "start_line": 4, "end_line": 10},
            )

    assert batch.delivered_ranges == {(HEAD, "src/service.py"): [(1, 3)]}
    assert batch.records == before_records
    assert batch.complete_read_paths == set()
    assert batch.chars == len(first_text)


class _NoHttpEvidenceGitLab:
    """路径被同步拒绝时不得访问远端。"""

    def __init__(self):
        self.calls = []

    async def get_repository_file(self, *args, **kwargs):
        self.calls.append(("file", args, kwargs))
        raise AssertionError("路径校验不应发出 GitLab 请求")

    async def list_repository_files(self, *args, **kwargs):
        self.calls.append(("list", args, kwargs))
        raise AssertionError("路径校验不应发出 GitLab 请求")

    async def search_repository_code(self, *args, **kwargs):
        self.calls.append(("search", args, kwargs))
        raise AssertionError("路径校验不应发出 GitLab 请求")


def _assert_no_path_echo(error, path):
    rendered = " ".join(
        (
            str(error),
            repr(error),
            repr(error.schema_issues),
            repr(error.evidence_diagnostics),
        )
    )
    assert path not in rendered


@pytest.mark.parametrize(
    ("path", "directory", "expected"),
    [
        ("", True, None),
        ("", False, "unsafe_syntax"),
        ("src", True, None),
        ("src/app.py", False, None),
        ("src/", True, "trailing_slash"),
        (".", True, "dot_segment"),
        ("./", True, "dot_segment"),
        ("./src", True, "dot_segment"),
        ("./src/", True, "dot_segment"),
        ("./src/app.py", False, "dot_segment"),
        ("/src", True, "leading_slash"),
        ("//src", True, "leading_slash"),
        ("../src", True, "parent_traversal"),
        ("./../src", True, "parent_traversal"),
        ("a/../b", False, "parent_traversal"),
        ("a/./b", True, "dot_segment"),
        ("a//b", True, "empty_segment"),
        ("././src", True, "dot_segment"),
        ("src/%2e%2e", True, "unsafe_syntax"),
        ("src\\a", True, "unsafe_syntax"),
        ("a:b", True, "unsafe_syntax"),
        ("a\x00b", True, "unsafe_syntax"),
        ("\ud800", True, "unsafe_syntax"),
        ("src/app.py/", False, "trailing_slash"),
        ("secrets", True, "sensitive_path"),
        (".env", False, "sensitive_path"),
        ("dist", True, "ignored_path"),
        ("a.min.js", False, "ignored_path"),
        ("a.map", False, "ignored_path"),
        ("x" * 501, True, "unsafe_syntax"),
    ],
)
def test_context_path_denial_reason_is_fixed_enum(path, directory, expected):
    reason = diffing.context_path_denial_reason(path, directory=directory)

    assert reason == expected
    assert diffing.is_context_path_allowed(path, directory=directory) is (expected is None)
    if reason is not None:
        if path:
            assert path not in reason
        assert diffing.context_path_denial_reason(path, directory=directory) == reason


@pytest.mark.parametrize(
    ("path", "directory", "expected"),
    [
        ("src/", True, ("trailing_slash", "src")),
        (".", True, ("dot_segment", "")),
        ("./", True, ("dot_segment", "")),
        ("./src", True, ("dot_segment", "src")),
        ("./src/", True, ("dot_segment", "src")),
        ("./src/app.py", False, ("dot_segment", "src/app.py")),
        ("./.env", True, ("dot_segment", ".env")),
        ("secrets/", True, ("trailing_slash", "secrets")),
        ("a/./b", True, None),
        ("././src", True, None),
        ("src//", True, None),
        ("/src", True, None),
        ("../src", True, None),
        ("src/%2e%2e", True, None),
        ("src/app.py/", False, None),
        ("./", False, None),
        ("src", True, None),
        (".", False, None),
    ],
)
def test_recoverable_context_path_issue_only_accepts_unambiguous_forms(path, directory, expected):
    assert diffing.recoverable_context_path_issue(path, directory=directory) == expected


@pytest.mark.parametrize(
    ("tool", "path", "extra", "reason"),
    [
        ("list_files", "src/", {"page": 1}, "trailing_slash"),
        ("list_files", ".", {"page": 1}, "dot_segment"),
        ("list_files", "./", {"page": 1}, "dot_segment"),
        ("list_files", "./src", {"page": 1}, "dot_segment"),
        ("list_files", "./src/", {"page": 1}, "dot_segment"),
        ("read_file", "./src/app.py", {"start_line": 1, "end_line": 2}, "dot_segment"),
    ],
)
async def test_recoverable_path_errors_are_retryable_without_remote_or_budget(
    tool, path, extra, reason
):
    from ai_reviewer.evidence import EvidenceError, RepositoryEvidence

    gitlab = _NoHttpEvidenceGitLab()
    repository = RepositoryEvidence(gitlab, 7, HEAD, BASE)
    batch = repository.new_batch()

    with pytest.raises(EvidenceError) as captured:
        await batch.execute(tool, {"side": "head", "path": path, **extra})

    error = captured.value
    assert error.error_code == "agent_invalid_tool_arguments"
    assert error.schema_issues == (f"invalid_path:{reason}",)
    assert error.evidence_diagnostics == {"reason": reason}
    _assert_no_path_echo(error, path)
    assert gitlab.calls == []
    assert batch.chars == 0
    assert batch.records == {}
    assert repository.requested == set()
    assert repository.read_paths == set()
    assert repository.locator_paths == set()


@pytest.mark.parametrize(
    ("tool", "path", "extra", "expected_reason"),
    [
        ("list_files", "/src", {"page": 1}, "leading_slash"),
        ("list_files", "../src", {"page": 1}, "parent_traversal"),
        ("list_files", "a/./b", {"page": 1}, "dot_segment"),
        ("list_files", "a//b", {"page": 1}, "empty_segment"),
        ("list_files", "././src", {"page": 1}, "dot_segment"),
        ("list_files", "src/%2e%2e", {"page": 1}, "unsafe_syntax"),
        ("list_files", "src\\a", {"page": 1}, "unsafe_syntax"),
        ("list_files", "a:b", {"page": 1}, "unsafe_syntax"),
        ("list_files", "a\x00b", {"page": 1}, "unsafe_syntax"),
        ("list_files", "\ud800", {"page": 1}, "unsafe_syntax"),
        ("list_files", "secrets", {"page": 1}, "sensitive_path"),
        ("list_files", "secrets/", {"page": 1}, "sensitive_path"),
        ("list_files", "./secrets", {"page": 1}, "sensitive_path"),
        ("list_files", ".env", {"page": 1}, "sensitive_path"),
        ("list_files", "./.env", {"page": 1}, "sensitive_path"),
        ("list_files", "dist", {"page": 1}, "ignored_path"),
        ("list_files", "dist/", {"page": 1}, "ignored_path"),
        ("list_files", "./node_modules/", {"page": 1}, "ignored_path"),
        ("read_file", "src/app.py/", {"start_line": 1, "end_line": 2}, "trailing_slash"),
        ("read_file", "./.env", {"start_line": 1, "end_line": 2}, "sensitive_path"),
        ("read_file", "./dist/app.py", {"start_line": 1, "end_line": 2}, "ignored_path"),
        ("read_file", "excluded.py", {"start_line": 1, "end_line": 2}, "excluded_path"),
        ("read_file", "./excluded.py", {"start_line": 1, "end_line": 2}, "excluded_path"),
        ("read_file", "generated.py", {"start_line": 1, "end_line": 2}, "excluded_path"),
        ("read_file", "./generated.py", {"start_line": 1, "end_line": 2}, "excluded_path"),
    ],
)
async def test_policy_and_format_path_denials_hard_fail_with_fixed_reason(
    tool, path, extra, expected_reason
):
    from ai_reviewer.evidence import EvidenceError, RepositoryEvidence

    gitlab = _NoHttpEvidenceGitLab()
    repository = RepositoryEvidence(
        gitlab, 7, HEAD, BASE, excluded_paths=frozenset({"excluded.py", "generated.py"})
    )
    batch = repository.new_batch()

    with pytest.raises(EvidenceError) as captured:
        await batch.execute(tool, {"side": "head", "path": path, **extra})

    error = captured.value
    assert error.error_code == "evidence_path_denied"
    assert error.evidence_diagnostics == {"reason": expected_reason}
    assert error.schema_issues == ()
    _assert_no_path_echo(error, path)
    assert gitlab.calls == []
    assert batch.chars == 0
    assert batch.records == {}
    assert repository.requested == set()
    assert repository.read_paths == set()
    assert repository.locator_paths == set()


def test_evidence_tool_descriptions_require_canonical_repository_paths():
    from ai_reviewer.evidence import evidence_tools

    descriptions = {tool["name"]: tool["description"] for tool in evidence_tools()}
    for name in ("list_files", "read_file"):
        assert "规范的仓库相对路径" in descriptions[name]
    assert "根目录传" in descriptions["list_files"]
    assert "不要用" in descriptions["list_files"]
    assert "不要带前导" in descriptions["read_file"]


class _RecordingListEvidenceGitLab(_NoHttpEvidenceGitLab):
    async def list_repository_files(self, *args, **kwargs):
        self.calls.append(("list", args, kwargs))
        return RepositoryPage((), None)


@pytest.mark.parametrize(
    ("tool", "arguments", "expected_reason"),
    [
        ("list_files", {"side": "head", "path": ".env", "page": 0}, "sensitive_path"),
        ("list_files", {"side": "head", "path": "secrets/", "page": 0}, "sensitive_path"),
        ("list_files", {"side": "head", "path": "./secrets", "page": 0}, "sensitive_path"),
        ("list_files", {"side": "head", "path": "dist/", "page": 0}, "ignored_path"),
        ("list_files", {"side": "head", "path": "gen/api.pb.go", "page": 0}, "excluded_path"),
        (
            "read_file",
            {"side": "head", "path": "../etc/passwd", "start_line": 0, "end_line": 10},
            "parent_traversal",
        ),
        (
            "read_file",
            {"side": "head", "path": ".env", "start_line": 0, "end_line": 10},
            "sensitive_path",
        ),
        (
            "read_file",
            {"side": "head", "path": "./gen/api.pb.go", "start_line": 0, "end_line": 10},
            "excluded_path",
        ),
    ],
)
async def test_policy_path_denial_wins_over_combined_argument_errors(
    tool, arguments, expected_reason
):
    from ai_reviewer.evidence import EvidenceError, RepositoryEvidence

    gitlab = _NoHttpEvidenceGitLab()
    repository = RepositoryEvidence(
        gitlab, 7, HEAD, BASE, excluded_paths=frozenset({"gen/api.pb.go"})
    )
    batch = repository.new_batch()

    with pytest.raises(EvidenceError) as captured:
        await batch.execute(tool, arguments)

    error = captured.value
    assert error.error_code == "evidence_path_denied"
    assert error.evidence_diagnostics == {"reason": expected_reason}
    assert error.schema_issues == ()
    _assert_no_path_echo(error, arguments["path"])
    assert gitlab.calls == []
    assert batch.chars == 0
    assert batch.records == {}
    assert repository.requested == set()
    assert repository.read_paths == set()
    assert repository.locator_paths == set()


@pytest.mark.parametrize(
    ("tool", "arguments", "expected_issue"),
    [
        ("list_files", {"side": "head", "path": "src/", "page": 0}, "greater_than_equal:page"),
        (
            "read_file",
            {"side": "head", "path": "", "start_line": 1, "end_line": 10},
            "string_too_short:path",
        ),
        (
            "read_file",
            {"side": "head", "path": "./src/app.py", "start_line": 0, "end_line": 10},
            "greater_than_equal:start_line",
        ),
    ],
)
async def test_combined_argument_errors_keep_recoverable_schema_issues(
    tool, arguments, expected_issue
):
    from ai_reviewer.evidence import EvidenceError, RepositoryEvidence

    gitlab = _NoHttpEvidenceGitLab()
    batch = RepositoryEvidence(gitlab, 7, HEAD, BASE).new_batch()

    with pytest.raises(EvidenceError) as captured:
        await batch.execute(tool, arguments)

    error = captured.value
    assert error.error_code == "agent_invalid_tool_arguments"
    assert error.schema_issues == (expected_issue,)
    assert error.evidence_diagnostics == {}
    assert gitlab.calls == []
    assert batch.chars == 0


async def test_list_files_excluded_path_variants_hard_fail_but_parent_is_allowed():
    from ai_reviewer.evidence import EvidenceError, RepositoryEvidence

    excluded = frozenset({"gen/api.pb.go"})
    for path in ("gen/api.pb.go", "./gen/api.pb.go", "gen/api.pb.go/", "./gen/api.pb.go/"):
        gitlab = _NoHttpEvidenceGitLab()
        repository = RepositoryEvidence(gitlab, 7, HEAD, BASE, excluded_paths=excluded)
        with pytest.raises(EvidenceError) as captured:
            await repository.new_batch().execute(
                "list_files", {"side": "head", "path": path, "page": 1}
            )
        assert captured.value.error_code == "evidence_path_denied"
        assert captured.value.evidence_diagnostics == {"reason": "excluded_path"}
        assert gitlab.calls == []

    gitlab = _RecordingListEvidenceGitLab()
    repository = RepositoryEvidence(gitlab, 7, HEAD, BASE, excluded_paths=excluded)
    result = await repository.new_batch().execute(
        "list_files", {"side": "head", "path": "gen", "page": 1}
    )
    assert result["status"] == "locator_only"
    assert len(gitlab.calls) == 1


class _MissingFileEvidenceGitLab(_NoHttpEvidenceGitLab):
    async def get_repository_file(self, *args, **kwargs):
        self.calls.append(("file", args, kwargs))
        return None

    async def search_repository_code(self, *args, **kwargs):
        self.calls.append(("search", args, kwargs))
        return RepositoryPage(({"path": "src/service.py", "line": 3},), None)


async def test_not_found_read_and_search_locator_never_issue_evidence_ids():
    from ai_reviewer.evidence import RepositoryEvidence

    gitlab = _MissingFileEvidenceGitLab()
    batch = RepositoryEvidence(gitlab, 7, HEAD, BASE).new_batch()

    missing = await batch.execute(
        "read_file",
        {"side": "head", "path": "src/missing.py", "start_line": 1, "end_line": 2},
    )
    located = await batch.execute("search_code", {"side": "head", "query": "ready", "page": 1})

    # 未命中和纯定位结果都不能被模型当作可引用证据。
    assert missing["status"] == "not_found"
    assert "evidence_id" not in missing
    assert located["status"] == "locator_only"
    assert "evidence_id" not in located
    assert "locator_id" not in located
    assert batch.metadata() == {}
