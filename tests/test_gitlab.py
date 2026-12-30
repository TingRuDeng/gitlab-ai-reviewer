import asyncio
import gzip
import json
import re

import httpx
import pytest

from ai_reviewer.diffing import (
    DiffFile,
    DiffLimits,
    build_review_plan,
    is_binary_asset_diff_file,
)
from ai_reviewer.gitlab import (
    GitLabClient,
    GitLabCoverageError,
    GitLabResponseTooLargeError,
    MergeRequestSnapshot,
    OpenMergeRequest,
)


def reviewer_test_transport(handler):
    """Model the ordinary Notes API without coupling Discussion tests to it."""
    history_notes: list[dict[str, object]] = []

    def route(request: httpx.Request) -> httpx.Response:
        if re.fullmatch(r"/api/v4/projects/[0-9]+/merge_requests/[0-9]+/notes", request.url.path):
            if request.method == "GET":
                page = int(request.url.params.get("page", "1"))
                per_page = int(request.url.params.get("per_page", "100"))
                start = (page - 1) * per_page
                items = history_notes[start : start + per_page]
                next_page = str(page + 1) if start + per_page < len(history_notes) else ""
                return httpx.Response(
                    200,
                    headers={"X-Next-Page": next_page},
                    json=items,
                )
            if request.method == "POST":
                body = json.loads(request.content)["body"]
                note = {"id": len(history_notes) + 1, "body": body, "author": {"id": 42}}
                history_notes.append(note)
                return httpx.Response(201, json=note)
        return handler(request)

    return httpx.MockTransport(route)


@pytest.mark.parametrize(
    "base_url",
    [
        "https://user:password@git.example.test",
        "https://git.example.test?token=secret",
        "https://git.example.test/#fragment",
        "https://git.example.test:invalid",
    ],
)
@pytest.mark.asyncio
async def test_gitlab_client_rejects_ambiguous_or_credential_bearing_base_urls(
    base_url: str,
) -> None:
    async with httpx.AsyncClient() as http_client:
        with pytest.raises(ValueError, match="must use HTTPS"):
            GitLabClient(
                base_url=base_url,
                token="token-value",
                reviewer_user_id=42,
                http_client=http_client,
            )


def diff_payload(
    path: str,
    *,
    diff: str,
    old_path: str | None = None,
    collapsed: bool = False,
    too_large: bool = False,
    generated: bool = False,
    new_file: bool = False,
    deleted_file: bool = False,
    renamed_file: bool = False,
    a_mode: str | None = "100644",
    b_mode: str | None = "100644",
) -> dict[str, object]:
    return {
        "old_path": path if old_path is None else old_path,
        "new_path": path,
        "a_mode": a_mode,
        "b_mode": b_mode,
        "diff": diff,
        "collapsed": collapsed,
        "too_large": too_large,
        "new_file": new_file,
        "renamed_file": renamed_file,
        "deleted_file": deleted_file,
        "generated_file": generated,
    }


def review_discussion_payload(
    *,
    body: str,
    resolved: bool = False,
    resolved_by_id: int | None = None,
) -> dict[str, object]:
    return {
        "id": "discussion-1",
        "individual_note": False,
        "notes": [
            {
                "id": 11,
                "body": body,
                "author": {"id": 42},
                "resolvable": True,
                "resolved": resolved,
                "resolved_by": None if resolved_by_id is None else {"id": resolved_by_id},
            }
        ],
    }


def merge_request_metadata(
    *,
    sha: str = "a" * 40,
    state: str = "opened",
    draft: bool = False,
    target_branch: str = "dev",
    base_sha: str | None = None,
) -> httpx.Response:
    payload: dict[str, object] = {
        "sha": sha,
        "state": state,
        "draft": draft,
        "target_branch": target_branch,
    }
    if base_sha is not None:
        payload["diff_refs"] = {"base_sha": base_sha}
    return httpx.Response(
        200,
        json=payload,
    )


@pytest.mark.asyncio
async def test_get_merge_request_returns_current_trust_metadata() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "sha": "a" * 40,
                "state": "opened",
                "draft": False,
                "target_branch": "dev",
                "diff_refs": {"base_sha": "b" * 40},
                "source_branch": "feature",
            },
        )

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        result = await client.get_merge_request(project_id=7, mr_iid=3)

    assert result == MergeRequestSnapshot(
        sha="a" * 40,
        state="opened",
        draft=False,
        target_branch="dev",
        base_sha="b" * 40,
        source_branch="feature",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("diff_refs", [None, {}, {"base_sha": "invalid"}])
async def test_get_merge_request_treats_missing_or_invalid_base_sha_as_unavailable(
    diff_refs: object,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        payload = {
            "sha": "a" * 40,
            "state": "opened",
            "draft": False,
            "target_branch": "dev",
        }
        if diff_refs is not None:
            payload["diff_refs"] = diff_refs
        return httpx.Response(200, json=payload)

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        result = await client.get_merge_request(project_id=7, mr_iid=3)

    assert result.base_sha is None


@pytest.mark.asyncio
async def test_gitlab_requests_disable_response_compression() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return merge_request_metadata()

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        await client.get_merge_request(project_id=7, mr_iid=3)

    assert len(requests) == 1
    assert requests[0].headers["Accept-Encoding"] == "identity"


@pytest.mark.asyncio
async def test_gitlab_response_content_length_is_bounded_before_json_parsing() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Length": "11"},
            content=b'{"too":"big"}',
        )

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
            max_response_bytes=10,
        )

        with pytest.raises(GitLabResponseTooLargeError, match="byte limit"):
            await client.get_merge_request(project_id=7, mr_iid=3)


@pytest.mark.asyncio
async def test_gitlab_chunked_response_is_bounded_without_content_length() -> None:
    class ChunkedBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"x" * 7
            yield b"y" * 7

        async def aclose(self) -> None:
            return None

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ChunkedBody())

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
            max_response_bytes=10,
        )

        with pytest.raises(GitLabResponseTooLargeError, match="byte limit"):
            await client.get_merge_request(project_id=7, mr_iid=3)


@pytest.mark.asyncio
async def test_gitlab_decodes_forced_gzip_response_without_double_decompression() -> None:
    payload = {
        "sha": "a" * 40,
        "state": "opened",
        "draft": False,
        "target_branch": "dev",
    }
    body = json.dumps(payload).encode()
    compressed = gzip.compress(body)

    def handler(request: httpx.Request) -> httpx.Response:
        # An intermediary can force compression even though the client asks
        # for identity.  The declared length describes the compressed payload,
        # not the decoded bytes the bound applies to.
        return httpx.Response(
            200,
            headers={
                "Content-Encoding": "gzip",
                "Content-Length": str(len(compressed) + 7),
            },
            content=compressed,
        )

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
            max_response_bytes=len(body) + 1,
        )

        snapshot = await client.get_merge_request(project_id=7, mr_iid=3)

    assert snapshot.sha == "a" * 40
    assert snapshot.target_branch == "dev"


@pytest.mark.asyncio
async def test_gitlab_bounds_decompressed_gzip_response_bytes() -> None:
    payload = {
        "sha": "a" * 40,
        "state": "opened",
        "draft": False,
        "target_branch": "dev",
        "description": "x" * 8_000,
    }
    body = json.dumps(payload).encode()
    compressed = gzip.compress(body)
    assert len(compressed) < len(body)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={
                "Content-Encoding": "gzip",
                "Content-Length": str(len(compressed)),
            },
            content=compressed,
        )

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
            max_response_bytes=len(body) - 1,
        )

        with pytest.raises(GitLabResponseTooLargeError, match="byte limit"):
            await client.get_merge_request(project_id=7, mr_iid=3)


@pytest.mark.asyncio
async def test_gitlab_paginated_diff_bytes_are_bounded_across_pages() -> None:
    first_page = [diff_payload("src/one.py", diff="+one")]
    second_page = [diff_payload("src/two.py", diff="+two")]
    first_size = len(httpx.Response(200, json=first_page).content)
    second_size = len(httpx.Response(200, json=second_page).content)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.params.get("page") == "1":
            return httpx.Response(200, headers={"X-Next-Page": "2"}, json=first_page)
        return httpx.Response(200, headers={"X-Next-Page": ""}, json=second_page)

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
            max_response_bytes=max(first_size, second_size),
            max_diff_bytes=first_size + second_size - 1,
        )

        with pytest.raises(GitLabCoverageError, match="diff byte limit"):
            await client.get_diffs(project_id=7, mr_iid=3)

    assert [request.url.params.get("page") for request in requests] == ["1", "2"]


@pytest.mark.asyncio
async def test_get_diffs_uses_fixed_api_base_and_follows_pagination() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        page = request.url.params.get("page")
        if page == "1":
            return httpx.Response(
                200,
                headers={"X-Next-Page": "2"},
                json=[
                    {
                        "new_path": "src/a.py",
                        "diff": "@@ -1 +1 @@\n-old\n+new",
                        "generated_file": False,
                        "too_large": False,
                    }
                ],
            )
        return httpx.Response(
            200,
            headers={"X-Next-Page": ""},
            json=[
                {
                    "new_path": "src/generated.py",
                    "diff": "+generated",
                    "generated_file": True,
                    "too_large": False,
                }
            ],
        )

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )
        diffs = await client.get_diffs(project_id=7, mr_iid=3)

    assert [diff.path for diff in diffs] == ["src/a.py", "src/generated.py"]
    assert diffs[1].generated is True
    assert [request.url.path for request in requests] == [
        "/api/v4/projects/7/merge_requests/3/diffs",
        "/api/v4/projects/7/merge_requests/3/diffs",
    ]
    assert [request.url.params["page"] for request in requests] == ["1", "2"]
    assert all(request.headers["PRIVATE-TOKEN"] == "token-value" for request in requests)


@pytest.mark.asyncio
async def test_get_diffs_maps_file_lifecycle_metadata() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            headers={"X-Next-Page": ""},
            json=[
                diff_payload(
                    "new/name.txt",
                    old_path="old/name.txt",
                    diff="",
                    renamed_file=True,
                )
            ],
        )

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        diffs = await client.get_diffs(project_id=7, mr_iid=3)

    assert diffs == [
        DiffFile(
            path="new/name.txt",
            old_path="old/name.txt",
            diff="",
            renamed_file=True,
            a_mode="100644",
            b_mode="100644",
        )
    ]


@pytest.mark.asyncio
async def test_get_diffs_passes_through_gitlab_file_modes() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            headers={"X-Next-Page": ""},
            json=[
                diff_payload(
                    "assets/new.png",
                    diff="Binary files /dev/null and b/assets/new.png differ\n",
                    a_mode="0",
                    b_mode="100644",
                    new_file=True,
                ),
                diff_payload(
                    "assets/link.png",
                    diff="",
                    a_mode="120000",
                    b_mode="120000",
                ),
                diff_payload("assets/missing.png", diff="", a_mode=None, b_mode=None),
            ],
        )

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        diffs = await client.get_diffs(project_id=7, mr_iid=3)

    assert [(diff.a_mode, diff.b_mode) for diff in diffs] == [
        ("0", "100644"),
        ("120000", "120000"),
        (None, None),
    ]


@pytest.mark.asyncio
async def test_get_diffs_missing_or_non_string_modes_stay_non_text_diff() -> None:
    missing_a_mode = diff_payload("assets/missing-a.png", diff="", a_mode=None, b_mode="100644")
    missing_a_mode.pop("a_mode")
    payloads = [
        missing_a_mode,
        diff_payload("assets/non-string.png", diff="", a_mode=100644, b_mode="100644"),  # type: ignore[arg-type]
        diff_payload("assets/missing-b.png", diff="", a_mode="100644", b_mode=None),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, headers={"X-Next-Page": ""}, json=payloads)

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        diffs = await client.get_diffs(project_id=7, mr_iid=3)

    assert [(diff.a_mode, diff.b_mode) for diff in diffs] == [
        (None, "100644"),
        (None, "100644"),
        ("100644", None),
    ]
    limits = DiffLimits(max_files=10, max_chars_per_file=1_000, max_total_chars=5_000)
    for diff in diffs:
        assert is_binary_asset_diff_file(diff) is False
        assert build_review_plan([diff], limits).skipped == ((diff.path, "non_text_diff"),)


@pytest.mark.asyncio
async def test_get_diffs_renamed_binary_asset_with_invalid_old_path_stays_non_text() -> None:
    missing_old_path = diff_payload("assets/missing-old.png", diff="", renamed_file=True)
    missing_old_path.pop("old_path")
    payloads = [
        missing_old_path,
        diff_payload("assets/non-string-old.png", old_path=123, diff="", renamed_file=True),  # type: ignore[arg-type]
        diff_payload("assets/empty-old.png", old_path="", diff="", renamed_file=True),
        diff_payload(
            "assets/same-old.png",
            old_path="assets/same-old.png",
            diff="",
            renamed_file=True,
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, headers={"X-Next-Page": ""}, json=payloads)

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        diffs = await client.get_diffs(project_id=7, mr_iid=3)

    limits = DiffLimits(max_files=10, max_chars_per_file=1_000, max_total_chars=5_000)
    for diff in diffs:
        assert is_binary_asset_diff_file(diff) is False
        assert build_review_plan([diff], limits).skipped == ((diff.path, "non_text_diff"),)


@pytest.mark.asyncio
async def test_get_file_size_uses_encoded_path_and_exact_ref() -> None:
    requests: list[httpx.Request] = []
    path = "docs/a file#name.txt"
    ref = "a" * 40

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, headers={"X-Gitlab-Size": "0"})

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        result = await client.get_file_size(project_id=7, path=path, ref=ref)

    assert result == 0
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "HEAD"
    raw_path = request.url.raw_path.split(b"?", 1)[0]
    assert raw_path == b"/api/v4/projects/7/repository/files/docs%2Fa%20file%23name.txt"
    assert request.url.params["ref"] == ref


@pytest.mark.asyncio
@pytest.mark.parametrize("size_header", [None, "", "invalid", "-1", "1.5"])
async def test_get_file_size_returns_none_for_missing_or_invalid_size(
    size_header: str | None,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        headers = {} if size_header is None else {"X-Gitlab-Size": size_header}
        return httpx.Response(200, headers=headers)

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        result = await client.get_file_size(project_id=7, path="empty.txt", ref="a" * 40)

    assert result is None


@pytest.mark.asyncio
async def test_get_file_size_does_not_request_or_log_sensitive_path(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sensitive_path = "private/token-secret.txt"
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="private-token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        with caplog.at_level("DEBUG"):
            result = await client.get_file_size(
                project_id=7,
                path=sensitive_path,
                ref="a" * 40,
            )

    assert result is None
    assert requests == []
    assert sensitive_path not in caplog.text
    assert "token-secret" not in caplog.text
    assert "private-token-value" not in caplog.text


@pytest.mark.asyncio
async def test_get_file_size_http_failure_returns_none() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        result = await client.get_file_size(
            project_id=7,
            path="ordinary.txt",
            ref="a" * 40,
        )

    assert result is None


@pytest.mark.asyncio
async def test_get_diffs_recovers_collapsed_file_with_raw_diff() -> None:
    requests: list[httpx.Request] = []
    raw_diff = "@@ -1 +1,2 @@\n old\n+new"

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/diffs"):
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[
                    diff_payload(
                        "scripts/test-deploy.sh",
                        diff="",
                        collapsed=True,
                    )
                ],
            )
        return httpx.Response(
            200,
            json={
                "overflow": False,
                "changes": [diff_payload("scripts/test-deploy.sh", diff=raw_diff)],
            },
        )

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        diffs = await client.get_diffs(project_id=7, mr_iid=3)

    assert diffs == [
        DiffFile(
            path="scripts/test-deploy.sh",
            diff=raw_diff,
            generated=False,
            too_large=False,
            old_path="scripts/test-deploy.sh",
            a_mode="100644",
            b_mode="100644",
        )
    ]
    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", "/api/v4/projects/7/merge_requests/3/diffs"),
        ("GET", "/api/v4/projects/7/merge_requests/3/changes"),
    ]
    assert requests[1].url.params["access_raw_diffs"] == "true"


@pytest.mark.asyncio
async def test_get_diffs_keeps_true_too_large_file_skipped_without_raw_request() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"X-Next-Page": ""},
            json=[diff_payload("src/huge.py", diff="", collapsed=True, too_large=True)],
        )

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        diffs = await client.get_diffs(project_id=7, mr_iid=3)

    assert diffs == [
        DiffFile(
            path="src/huge.py",
            diff="",
            too_large=True,
            old_path="src/huge.py",
            a_mode="100644",
            b_mode="100644",
        )
    ]
    assert [request.url.path for request in requests] == [
        "/api/v4/projects/7/merge_requests/3/diffs"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_payload", "error_type", "message"),
    [
        (
            {"overflow": True, "changes": []},
            GitLabCoverageError,
            "raw diff coverage is incomplete",
        ),
        (
            {"overflow": False, "changes": []},
            GitLabCoverageError,
            "collapsed diff is missing",
        ),
        (
            {
                "overflow": False,
                "changes": [diff_payload("src/collapsed.py", diff="", collapsed=True)],
            },
            GitLabCoverageError,
            "collapsed diff is missing",
        ),
        (
            {"overflow": False, "changes": "invalid"},
            ValueError,
            "invalid raw MR diffs",
        ),
    ],
)
async def test_get_diffs_fails_closed_when_raw_diff_is_incomplete(
    raw_payload: object,
    error_type: type[Exception],
    message: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/diffs"):
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[diff_payload("src/collapsed.py", diff="", collapsed=True)],
            )
        return httpx.Response(200, json=raw_payload)

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        with pytest.raises(error_type, match=message):
            await client.get_diffs(project_id=7, mr_iid=3)


@pytest.mark.asyncio
async def test_diff_page_cap_fails_closed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"X-Next-Page": "2"}, json=[])

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
            max_diff_pages=1,
        )

        with pytest.raises(GitLabCoverageError, match="diff page limit"):
            await client.get_diffs(project_id=7, mr_iid=3)


@pytest.mark.asyncio
async def test_non_increasing_diff_pagination_fails_closed() -> None:
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(200, headers={"X-Next-Page": "1"}, json=[])

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        with pytest.raises(ValueError, match="pagination"):
            await client.get_diffs(project_id=7, mr_iid=3)

    assert request_count == 1


def pagination_page_items(operation: str, count: int) -> list:
    if operation == "get_diffs":
        return [diff_payload(f"src/file{i}.py", diff=f"+line{i}") for i in range(count)]
    if operation == "list_open_merge_requests":
        return [
            {
                "iid": i + 1,
                "sha": f"{i + 1:040x}",
                "state": "opened",
                "draft": False,
                "target_branch": "dev",
            }
            for i in range(count)
        ]
    return [{"id": f"individual-{i}", "individual_note": True} for i in range(count)]


def pagination_second_page_items(operation: str) -> list:
    if operation == "get_diffs":
        return [diff_payload("src/final.py", diff="+final")]
    if operation == "list_open_merge_requests":
        return [
            {
                "iid": 999,
                "sha": "f" * 40,
                "state": "opened",
                "draft": False,
                "target_branch": "dev",
            }
        ]
    return [review_discussion_payload(body="<!-- gitlab-ai-reviewer:v1 -->\n")]


async def run_paginated_operation(client: GitLabClient, operation: str):
    if operation == "get_diffs":
        return await client.get_diffs(project_id=7, mr_iid=3)
    if operation == "list_open_merge_requests":
        return await client.list_open_merge_requests(project_id=7)
    return await client._find_review_discussion(7, 3)


@pytest.mark.parametrize(
    "operation",
    ["get_diffs", "list_open_merge_requests", "find_review_discussion"],
)
@pytest.mark.asyncio
async def test_full_page_without_next_header_continues_pagination(operation: str) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.params.get("page") == "1":
            return httpx.Response(200, json=pagination_page_items(operation, 100))
        return httpx.Response(
            200,
            headers={"X-Next-Page": ""},
            json=pagination_second_page_items(operation),
        )

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )
        result = await run_paginated_operation(client, operation)

    assert [request.url.params["page"] for request in requests] == ["1", "2"]
    if operation == "get_diffs":
        assert len(result) == 101
        assert result[-1].path == "src/final.py"
    elif operation == "list_open_merge_requests":
        assert len(result) == 101
        assert result[-1].iid == 999
    else:
        assert result is not None
        assert result.discussion_id == "discussion-1"


@pytest.mark.parametrize(
    "operation",
    ["get_diffs", "list_open_merge_requests", "find_review_discussion"],
)
@pytest.mark.asyncio
async def test_page_over_100_fails_closed(operation: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=pagination_page_items(operation, 101))

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        with pytest.raises(ValueError, match="pagination"):
            await run_paginated_operation(client, operation)


@pytest.mark.parametrize(
    "operation",
    ["get_diffs", "list_open_merge_requests", "find_review_discussion"],
)
@pytest.mark.asyncio
async def test_skipped_next_page_fails_closed(operation: str) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.params.get("page") == "1":
            return httpx.Response(
                200,
                headers={"X-Next-Page": "3"},
                json=pagination_page_items(operation, 1),
            )
        return httpx.Response(200, headers={"X-Next-Page": ""}, json=[])

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        with pytest.raises(ValueError, match="pagination"):
            await run_paginated_operation(client, operation)

    assert [request.url.params["page"] for request in requests] == ["1"]


@pytest.mark.asyncio
async def test_list_open_merge_requests_uses_bounded_pagination() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        page = request.url.params["page"]
        if page == "1":
            return httpx.Response(
                200,
                headers={"X-Next-Page": "2"},
                json=[
                    {
                        "iid": 3,
                        "sha": "a" * 40,
                        "state": "opened",
                        "draft": False,
                        "target_branch": "dev",
                    }
                ],
            )
        return httpx.Response(
            200,
            headers={"X-Next-Page": ""},
            json=[
                {
                    "iid": 4,
                    "sha": "b" * 40,
                    "state": "opened",
                    "draft": True,
                    "target_branch": "main",
                }
            ],
        )

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        result = await client.list_open_merge_requests(project_id=7)

    assert result == [
        OpenMergeRequest(iid=3, sha="a" * 40, draft=False, target_branch="dev"),
        OpenMergeRequest(iid=4, sha="b" * 40, draft=True, target_branch="main"),
    ]
    assert [request.url.params["page"] for request in requests] == ["1", "2"]
    assert all(request.url.params["state"] == "opened" for request in requests)
    assert all(request.url.params["scope"] == "all" for request in requests)
    assert all(request.url.params["order_by"] == "created_at" for request in requests)
    assert all(request.url.params["sort"] == "asc" for request in requests)


@pytest.mark.asyncio
async def test_open_merge_request_page_cap_is_independent_from_discussion_cap() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, headers={"X-Next-Page": "2"}, json=[])

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
            max_merge_request_pages=1,
            max_note_pages=20,
        )

        with pytest.raises(GitLabCoverageError, match="merge request page limit"):
            await client.list_open_merge_requests(project_id=7)

    assert len(requests) == 1


@pytest.mark.parametrize(
    ("body_status", "body_sha", "resolved", "resolved_by_id", "expected"),
    [
        (None, None, False, None, True),
        ("conditional", "b", True, 99, True),
        ("pending", "a", True, 99, False),
        ("error", "a", True, 99, False),
        ("pending", "a", False, None, True),
        ("error", "a", False, None, False),
        ("passed", "a", False, None, False),
        ("passed", "a", True, 42, False),
        ("conditional", "a", False, None, False),
        ("conditional", "a", True, 42, True),
        ("failed", "a", False, None, False),
        ("failed", "a", True, 42, True),
    ],
)
@pytest.mark.asyncio
async def test_review_gate_reconciliation_respects_current_sha_human_decisions(
    body_status: str | None,
    body_sha: str | None,
    resolved: bool,
    resolved_by_id: int | None,
    expected: bool,
) -> None:
    discussions = []
    if body_status is not None and body_sha is not None:
        body = (
            "<!-- gitlab-ai-reviewer:v1 -->\n"
            f"<!-- gitlab-ai-review-result:v1 status={body_status} -->\n"
            "<!-- gitlab-ai-review sha:" + body_sha * 40 + " -->"
        )
        discussions = [
            review_discussion_payload(
                body=body,
                resolved=resolved,
                resolved_by_id=resolved_by_id,
            )
        ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"X-Next-Page": ""}, json=discussions)

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        result = await client.review_gate_needs_reconciliation(7, 3, "a" * 40)

    assert result is expected


@pytest.mark.asyncio
async def test_semantic_incomplete_error_gate_remains_error_until_human_resolution() -> None:
    body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=error findings=0 coverage=partial "
        "reason=semantic_incomplete -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    outcomes = []
    for resolved in (False, True):
        discussions = [
            review_discussion_payload(
                body=body,
                resolved=resolved,
                resolved_by_id=42 if resolved else None,
            )
        ]

        def handler(request: httpx.Request, discussions=discussions) -> httpx.Response:
            del request
            return httpx.Response(200, headers={"X-Next-Page": ""}, json=discussions)

        async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
            client = GitLabClient(
                base_url="https://git.example.test",
                token="token-value",
                reviewer_user_id=42,
                http_client=http_client,
            )
            outcomes.append(await client.review_gate_needs_reconciliation(7, 3, "a" * 40))

    assert outcomes == [False, True]


@pytest.mark.asyncio
async def test_begin_review_creates_one_pending_resolvable_discussion() -> None:
    requests: list[httpx.Request] = []
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return httpx.Response(
                200,
                json={
                    "sha": "a" * 40,
                    "state": "opened",
                    "draft": False,
                    "target_branch": "dev",
                },
            )
        if request.method == "GET":
            return httpx.Response(200, headers={"X-Next-Page": ""}, json=[])
        return httpx.Response(201, json=review_discussion_payload(body=pending_body))

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        should_review = await client.begin_review(7, 3, "a" * 40, pending_body)

    assert should_review is True
    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("POST", "/api/v4/projects/7/merge_requests/3/discussions"),
        ("GET", "/api/v4/projects/7/merge_requests/3"),
    ]
    assert json.loads(requests[3].content) == {"body": pending_body}


@pytest.mark.asyncio
async def test_begin_review_rechecks_sha_after_creation_write() -> None:
    requests: list[httpx.Request] = []
    metadata_calls = 0
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal metadata_calls
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            metadata_calls += 1
            return merge_request_metadata(sha="a" * 40 if metadata_calls <= 2 else "b" * 40)
        if request.method == "GET":
            return httpx.Response(200, headers={"X-Next-Page": ""}, json=[])
        return httpx.Response(201, json=review_discussion_payload(body=pending_body))

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        should_review = await client.begin_review(7, 3, "a" * 40, pending_body)

    assert should_review is False
    assert [(request.method, request.url.path) for request in requests][-2:] == [
        ("POST", "/api/v4/projects/7/merge_requests/3/discussions"),
        ("GET", "/api/v4/projects/7/merge_requests/3"),
    ]


@pytest.mark.asyncio
async def test_begin_review_rechecks_lease_after_creation_write() -> None:
    requests: list[httpx.Request] = []
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    guard_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return merge_request_metadata()
        if request.method == "GET":
            return httpx.Response(200, headers={"X-Next-Page": ""}, json=[])
        return httpx.Response(201, json=review_discussion_payload(body=pending_body))

    def lease_guard() -> None:
        nonlocal guard_calls
        guard_calls += 1
        if guard_calls >= 2:
            raise RuntimeError("lease lost")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        with pytest.raises(RuntimeError, match="lease lost"):
            await client.begin_review(
                7,
                3,
                "a" * 40,
                pending_body,
                lease_guard=lease_guard,
            )

    assert [request.method for request in requests].count("POST") == 1


@pytest.mark.asyncio
async def test_begin_review_rechecks_sha_after_existing_body_write() -> None:
    requests: list[httpx.Request] = []
    metadata_calls = 0
    old_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=conditional -->\n"
        "<!-- gitlab-ai-review sha:" + "b" * 40 + " -->"
    )
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal metadata_calls
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            metadata_calls += 1
            return merge_request_metadata(sha="a" * 40 if metadata_calls <= 4 else "b" * 40)
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[review_discussion_payload(body=old_body)],
            )
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        should_review = await client.begin_review(7, 3, "a" * 40, pending_body)

    assert should_review is False
    assert [(request.method, request.url.path) for request in requests][-2:] == [
        (
            "PUT",
            "/api/v4/projects/7/merge_requests/3/discussions/discussion-1/notes/11",
        ),
        ("GET", "/api/v4/projects/7/merge_requests/3"),
    ]


@pytest.mark.asyncio
async def test_begin_review_checks_the_lease_immediately_before_creation() -> None:
    requests: list[httpx.Request] = []
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return merge_request_metadata()
        return httpx.Response(200, headers={"X-Next-Page": ""}, json=[])

    def lost_lease() -> None:
        raise RuntimeError("lease lost")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        with pytest.raises(RuntimeError, match="lease lost"):
            await client.begin_review(
                7,
                3,
                "a" * 40,
                pending_body,
                lease_guard=lost_lease,
            )

    assert all(request.method == "GET" for request in requests)


@pytest.mark.asyncio
async def test_begin_review_reopens_the_same_discussion_for_a_new_sha() -> None:
    requests: list[httpx.Request] = []
    old_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=conditional -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "b" * 40 + " -->"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return httpx.Response(
                200,
                json={
                    "sha": "b" * 40,
                    "state": "opened",
                    "draft": False,
                    "target_branch": "dev",
                },
            )
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[review_discussion_payload(body=old_body, resolved=True, resolved_by_id=99)],
            )
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        should_review = await client.begin_review(7, 3, "b" * 40, pending_body)

    assert should_review is True
    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("PUT", "/api/v4/projects/7/merge_requests/3/discussions/discussion-1"),
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        (
            "PUT",
            "/api/v4/projects/7/merge_requests/3/discussions/discussion-1/notes/11",
        ),
        ("GET", "/api/v4/projects/7/merge_requests/3"),
    ]
    assert json.loads(requests[5].content) == {"resolved": False}
    assert json.loads(requests[8].content) == {"body": pending_body}


@pytest.mark.asyncio
async def test_begin_review_refuses_stale_event_before_mutating_current_discussion() -> None:
    requests: list[httpx.Request] = []
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return merge_request_metadata(sha="b" * 40)
        raise AssertionError("stale begin_review must not read or write a Discussion")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        should_review = await client.begin_review(7, 3, "a" * 40, pending_body)

    assert should_review is False
    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", "/api/v4/projects/7/merge_requests/3")
    ]


@pytest.mark.asyncio
async def test_same_sha_human_resolution_is_not_reopened_or_reviewed_again() -> None:
    requests: list[httpx.Request] = []
    body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=failed -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return merge_request_metadata()
        return httpx.Response(
            200,
            headers={"X-Next-Page": ""},
            json=[review_discussion_payload(body=body, resolved=True, resolved_by_id=99)],
        )

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        should_review = await client.begin_review(7, 3, "a" * 40, body)

    assert should_review is False
    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
    ]


@pytest.mark.parametrize("status", ["passed", "conditional", "failed", "error"])
@pytest.mark.asyncio
async def test_publish_result_preserves_same_sha_human_resolution(status: str) -> None:
    requests: list[httpx.Request] = []
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    result_body = pending_body.replace("status=pending", f"status={status}")

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return httpx.Response(
                200,
                json={
                    "sha": "a" * 40,
                    "state": "opened",
                    "draft": False,
                    "target_branch": "dev",
                },
            )
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[
                    review_discussion_payload(
                        body=pending_body,
                        resolved=True,
                        resolved_by_id=99,
                    )
                ],
            )
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        await client.publish_review(7, 3, "a" * 40, status, result_body)

    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
        (
            "PUT",
            "/api/v4/projects/7/merge_requests/3/discussions/discussion-1/notes/11",
        ),
        ("GET", "/api/v4/projects/7/merge_requests/3"),
    ]


@pytest.mark.asyncio
async def test_publish_checks_the_lease_immediately_before_the_body_write() -> None:
    requests: list[httpx.Request] = []
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    result_body = pending_body.replace("status=pending", "status=conditional")

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return merge_request_metadata()
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[review_discussion_payload(body=pending_body)],
            )
        raise AssertionError("a lost lease must fence the body write")

    def lost_lease() -> None:
        raise RuntimeError("lease lost")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        with pytest.raises(RuntimeError, match="lease lost"):
            await client.publish_review(
                7,
                3,
                "a" * 40,
                "conditional",
                result_body,
                lease_guard=lost_lease,
            )

    assert all(request.method == "GET" for request in requests)


@pytest.mark.parametrize("status", ["conditional", "failed", "error"])
@pytest.mark.asyncio
async def test_publish_nonpassing_result_keeps_the_discussion_unresolved(status: str) -> None:
    requests: list[httpx.Request] = []
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    result_body = pending_body.replace("status=pending", f"status={status}")

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return httpx.Response(
                200,
                json={
                    "sha": "a" * 40,
                    "state": "opened",
                    "draft": False,
                    "target_branch": "dev",
                },
            )
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[review_discussion_payload(body=pending_body)],
            )
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        await client.publish_review(7, 3, "a" * 40, status, result_body)

    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
        (
            "PUT",
            "/api/v4/projects/7/merge_requests/3/discussions/discussion-1/notes/11",
        ),
        ("GET", "/api/v4/projects/7/merge_requests/3"),
    ]


@pytest.mark.asyncio
async def test_publish_passed_resolves_the_reviewer_discussion() -> None:
    requests: list[httpx.Request] = []
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    passed_body = pending_body.replace("status=pending", "status=passed")
    discussion = review_discussion_payload(body=pending_body)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return httpx.Response(
                200,
                json={
                    "sha": "a" * 40,
                    "state": "opened",
                    "draft": False,
                    "target_branch": "dev",
                },
            )
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[discussion],
            )
        if request.url.path.endswith("/notes/11"):
            discussion["notes"][0]["body"] = json.loads(request.content)["body"]
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        await client.publish_review(7, 3, "a" * 40, "passed", passed_body)

    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
        (
            "PUT",
            "/api/v4/projects/7/merge_requests/3/discussions/discussion-1/notes/11",
        ),
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
        ("PUT", "/api/v4/projects/7/merge_requests/3/discussions/discussion-1"),
        ("GET", "/api/v4/projects/7/merge_requests/3"),
    ]
    assert json.loads(requests[6].content) == {"resolved": True}


@pytest.mark.asyncio
async def test_publish_preserves_human_resolution_seen_before_resolution_write() -> None:
    requests: list[httpx.Request] = []
    discussion_reads = 0
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    passed_body = pending_body.replace("status=pending", "status=passed")
    discussion = review_discussion_payload(body=pending_body)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal discussion_reads
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return httpx.Response(
                200,
                json={
                    "sha": "a" * 40,
                    "state": "opened",
                    "draft": False,
                    "target_branch": "dev",
                },
            )
        if request.method == "GET":
            discussion_reads += 1
            if discussion_reads == 2:
                discussion["notes"][0]["resolved"] = True
                discussion["notes"][0]["resolved_by"] = {"id": 99}
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[discussion],
            )
        if request.url.path.endswith("/notes/11"):
            discussion["notes"][0]["body"] = json.loads(request.content)["body"]
            return httpx.Response(200, json={})
        if request.method == "PUT" and request.url.path.endswith("/discussions/discussion-1"):
            raise AssertionError("human resolution must not be overwritten")
        raise AssertionError(f"unexpected request: {request.method} {request.url.path}")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        published = await client.publish_review(7, 3, "a" * 40, "passed", passed_body)

    assert published is False
    assert discussion["notes"][0]["body"] == pending_body
    assert discussion["notes"][0]["resolved_by"] == {"id": 99}


@pytest.mark.asyncio
async def test_publish_aborts_resolution_when_a_human_replaces_the_body() -> None:
    requests: list[httpx.Request] = []
    discussion_reads = 0
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    passed_body = pending_body.replace("status=pending", "status=passed")
    human_body = passed_body + "\nHuman note"
    discussion = review_discussion_payload(body=pending_body)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal discussion_reads
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return httpx.Response(
                200,
                json={
                    "sha": "a" * 40,
                    "state": "opened",
                    "draft": False,
                    "target_branch": "dev",
                },
            )
        if request.method == "GET":
            discussion_reads += 1
            if discussion_reads == 2:
                discussion["notes"][0]["body"] = human_body
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[discussion],
            )
        if request.url.path.endswith("/notes/11"):
            discussion["notes"][0]["body"] = json.loads(request.content)["body"]
            return httpx.Response(200, json={})
        if request.method == "PUT" and request.url.path.endswith("/discussions/discussion-1"):
            raise AssertionError("resolution must not follow a human body edit")
        raise AssertionError(f"unexpected request: {request.method} {request.url.path}")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        published = await client.publish_review(7, 3, "a" * 40, "passed", passed_body)

    assert published is False
    assert discussion["notes"][0]["body"] == human_body


@pytest.mark.asyncio
async def test_publish_restores_body_when_sha_changes_after_body_write() -> None:
    requests: list[httpx.Request] = []
    snapshots = iter(["a" * 40, "b" * 40, "b" * 40])
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    result_body = pending_body.replace("status=pending", "status=conditional")
    discussion = review_discussion_payload(body=pending_body)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return httpx.Response(
                200,
                json={
                    "sha": next(snapshots),
                    "state": "opened",
                    "draft": False,
                    "target_branch": "dev",
                },
            )
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[discussion],
            )
        if request.url.path.endswith("/notes/11"):
            discussion["notes"][0]["body"] = json.loads(request.content)["body"]
            return httpx.Response(200, json={})
        raise AssertionError(f"unexpected request: {request.method} {request.url.path}")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        published = await client.publish_review(7, 3, "a" * 40, "conditional", result_body)

    assert published is False
    assert discussion["notes"][0]["body"] == pending_body
    assert [request.method for request in requests] == [
        "GET",
        "GET",
        "GET",
        "PUT",
        "GET",
        "GET",
        "PUT",
    ]


@pytest.mark.asyncio
async def test_publish_restores_body_when_cancelled_after_the_body_write() -> None:
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    result_body = pending_body.replace("status=pending", "status=conditional")
    discussion = review_discussion_payload(body=pending_body)
    body_writes = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal body_writes
        if request.url.path.endswith("/merge_requests/3"):
            return merge_request_metadata()
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[discussion],
            )
        if request.url.path.endswith("/notes/11"):
            body_writes += 1
            discussion["notes"][0]["body"] = json.loads(request.content)["body"]
            if body_writes == 1:
                raise asyncio.CancelledError
            return httpx.Response(200, json={})
        raise AssertionError(f"unexpected request: {request.method} {request.url.path}")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        with pytest.raises(asyncio.CancelledError):
            await client.publish_review(7, 3, "a" * 40, "conditional", result_body)

    assert body_writes == 2
    assert discussion["notes"][0]["body"] == pending_body


@pytest.mark.asyncio
async def test_publish_does_not_write_gate_after_lease_is_lost_before_body_write() -> None:
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    result_body = pending_body.replace("status=pending", "status=conditional")
    discussion = review_discussion_payload(body=pending_body)
    note_writes = 0
    guard_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal note_writes
        if request.url.path.endswith("/merge_requests/3"):
            return merge_request_metadata()
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[discussion],
            )
        if request.url.path.endswith("/notes/11"):
            note_writes += 1
            discussion["notes"][0]["body"] = json.loads(request.content)["body"]
            return httpx.Response(200, json={})
        raise AssertionError(f"unexpected request: {request.method} {request.url.path}")

    def lease_guard() -> None:
        nonlocal guard_calls
        guard_calls += 1
        if guard_calls >= 1:
            raise RuntimeError("lease lost")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        with pytest.raises(RuntimeError, match="lease lost"):
            await client.publish_review(
                7,
                3,
                "a" * 40,
                "conditional",
                result_body,
                lease_guard=lease_guard,
            )

    assert note_writes == 0
    assert discussion["notes"][0]["body"] == pending_body


@pytest.mark.asyncio
async def test_publish_restores_body_and_resolution_when_sha_changes_after_resolution() -> None:
    requests: list[httpx.Request] = []
    snapshots = iter(["a" * 40, "a" * 40, "b" * 40])
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    passed_body = pending_body.replace("status=pending", "status=passed")
    discussion = review_discussion_payload(body=pending_body)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return httpx.Response(
                200,
                json={
                    "sha": next(snapshots),
                    "state": "opened",
                    "draft": False,
                    "target_branch": "dev",
                },
            )
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[discussion],
            )
        if request.url.path.endswith("/notes/11"):
            discussion["notes"][0]["body"] = json.loads(request.content)["body"]
            return httpx.Response(200, json={})
        if request.method == "PUT" and request.url.path.endswith("/discussions/discussion-1"):
            discussion["notes"][0]["resolved"] = json.loads(request.content)["resolved"]
            discussion["notes"][0]["resolved_by"] = {"id": 42}
            return httpx.Response(200, json={})
        raise AssertionError(f"unexpected request: {request.method} {request.url.path}")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        published = await client.publish_review(7, 3, "a" * 40, "passed", passed_body)

    assert published is False
    assert discussion["notes"][0]["body"] == pending_body
    assert discussion["notes"][0]["resolved"] is False
    assert [request.method for request in requests] == [
        "GET",
        "GET",
        "GET",
        "PUT",
        "GET",
        "GET",
        "PUT",
        "GET",
        "GET",
        "PUT",
        "GET",
        "PUT",
    ]


@pytest.mark.asyncio
async def test_publish_refuses_to_write_when_merge_request_sha_is_stale() -> None:
    requests: list[httpx.Request] = []
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    passed_body = pending_body.replace("status=pending", "status=passed")

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return httpx.Response(
                200,
                json={
                    "sha": "b" * 40,
                    "state": "opened",
                    "draft": False,
                    "target_branch": "dev",
                },
            )
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[review_discussion_payload(body=pending_body)],
            )
        raise AssertionError("stale review must not write a Discussion")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        published = await client.publish_review(7, 3, "a" * 40, "passed", passed_body)

    assert published is False
    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", "/api/v4/projects/7/merge_requests/3")
    ]


@pytest.mark.parametrize(
    ("state", "draft", "target_branch"),
    [
        ("closed", False, "dev"),
        ("opened", True, "dev"),
        ("opened", False, "feature/untrusted"),
    ],
)
@pytest.mark.asyncio
async def test_publish_refuses_to_write_when_mr_scope_is_not_current(
    state: str,
    draft: bool,
    target_branch: str,
) -> None:
    requests: list[httpx.Request] = []
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    result_body = pending_body.replace("status=pending", "status=passed")

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return httpx.Response(
                200,
                json={
                    "sha": "a" * 40,
                    "state": state,
                    "draft": draft,
                    "target_branch": target_branch,
                },
            )
        raise AssertionError("out-of-scope MR must not write a Discussion")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
            allowed_target_branches=frozenset({"dev", "main"}),
        )

        published = await client.publish_review(7, 3, "a" * 40, "passed", result_body)

    assert published is False
    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", "/api/v4/projects/7/merge_requests/3")
    ]


@pytest.mark.asyncio
async def test_publish_compensates_when_mr_scope_changes_without_sha_change() -> None:
    requests: list[httpx.Request] = []
    metadata_reads = 0
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    passed_body = pending_body.replace("status=pending", "status=passed")
    discussion = review_discussion_payload(body=pending_body)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal metadata_reads
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            metadata_reads += 1
            return httpx.Response(
                200,
                json={
                    "sha": "a" * 40,
                    "state": "opened" if metadata_reads <= 1 else "closed",
                    "draft": False,
                    "target_branch": "dev",
                },
            )
        if request.method == "GET":
            return httpx.Response(200, headers={"X-Next-Page": ""}, json=[discussion])
        if request.url.path.endswith("/notes/11"):
            discussion["notes"][0]["body"] = json.loads(request.content)["body"]
            return httpx.Response(200, json={})
        raise AssertionError(f"unexpected request: {request.method} {request.url.path}")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
            allowed_target_branches=frozenset({"dev", "main"}),
        )

        published = await client.publish_review(7, 3, "a" * 40, "passed", passed_body)

    assert published is False
    assert discussion["notes"][0]["body"] == pending_body
    assert [request.method for request in requests] == [
        "GET",
        "GET",
        "GET",
        "PUT",
        "GET",
        "GET",
        "PUT",
    ]


@pytest.mark.asyncio
async def test_publish_restores_body_when_resolution_write_fails() -> None:
    requests: list[httpx.Request] = []
    resolution_failed = False
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    passed_body = pending_body.replace("status=pending", "status=passed")
    discussion = review_discussion_payload(body=pending_body)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal resolution_failed
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return httpx.Response(
                200,
                json={
                    "sha": "a" * 40,
                    "state": "opened",
                    "draft": False,
                    "target_branch": "dev",
                },
            )
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[discussion],
            )
        if request.url.path.endswith("/notes/11"):
            discussion["notes"][0]["body"] = json.loads(request.content)["body"]
            return httpx.Response(200, json={})
        if request.method == "PUT" and request.url.path.endswith("/discussions/discussion-1"):
            if not resolution_failed:
                resolution_failed = True
                discussion["notes"][0]["resolved"] = True
                discussion["notes"][0]["resolved_by"] = {"id": 42}
                return httpx.Response(500, json={"message": "resolve failed"})
            body = json.loads(request.content)
            discussion["notes"][0]["resolved"] = body["resolved"]
            discussion["notes"][0]["resolved_by"] = None
            return httpx.Response(200, json={})
        return httpx.Response(500, json={"message": "resolve failed"})

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        with pytest.raises(httpx.HTTPStatusError):
            await client.publish_review(7, 3, "a" * 40, "passed", passed_body)

    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
        (
            "PUT",
            "/api/v4/projects/7/merge_requests/3/discussions/discussion-1/notes/11",
        ),
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
        ("PUT", "/api/v4/projects/7/merge_requests/3/discussions/discussion-1"),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
        (
            "PUT",
            "/api/v4/projects/7/merge_requests/3/discussions/discussion-1/notes/11",
        ),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
        ("PUT", "/api/v4/projects/7/merge_requests/3/discussions/discussion-1"),
    ]
    assert json.loads(requests[3].content) == {"body": passed_body}
    assert json.loads(requests[8].content) == {"body": pending_body}
    assert json.loads(requests[10].content) == {"resolved": False}


@pytest.mark.asyncio
async def test_publish_compensates_when_resolution_preparation_is_unsafe() -> None:
    requests: list[httpx.Request] = []
    discussion_reads = 0
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    passed_body = pending_body.replace("status=pending", "status=passed")
    discussion = review_discussion_payload(body=pending_body)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal discussion_reads
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return merge_request_metadata()
        if request.method == "GET":
            discussion_reads += 1
            if discussion_reads == 3:
                # A transient empty page after the body write makes the
                # resolution decision unsafe.  Compensation must still
                # restore the original pending body before retrying later.
                return httpx.Response(200, headers={"X-Next-Page": ""}, json=[])
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[discussion],
            )
        if request.url.path.endswith("/notes/11"):
            discussion["notes"][0]["body"] = json.loads(request.content)["body"]
            return httpx.Response(200, json={})
        raise AssertionError(f"unexpected request: {request.method} {request.url.path}")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        published = await client.publish_review(7, 3, "a" * 40, "passed", passed_body)

    assert published is False
    assert discussion["notes"][0]["body"] == pending_body
    assert [request.method for request in requests] == [
        "GET",
        "GET",
        "GET",
        "PUT",
        "GET",
        "GET",
        "GET",
        "PUT",
    ]
    assert json.loads(requests[-1].content) == {"body": pending_body}


@pytest.mark.asyncio
async def test_publish_compensation_does_not_overwrite_a_human_discussion_edit() -> None:
    requests: list[httpx.Request] = []
    discussion_reads = 0
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    passed_body = pending_body.replace("status=pending", "status=passed")
    human_body = passed_body + "\nHuman decision: keep this note."
    discussion = review_discussion_payload(body=pending_body)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal discussion_reads
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return httpx.Response(
                200,
                json={
                    "sha": "a" * 40,
                    "state": "opened",
                    "draft": False,
                    "target_branch": "dev",
                },
            )
        if request.method == "GET":
            discussion_reads += 1
            if discussion_reads == 3:
                # A human edits and resolves the note while compensation is
                # deciding whether the bot's previous writes are still safe.
                discussion["notes"][0]["body"] = human_body
                discussion["notes"][0]["resolved"] = True
                discussion["notes"][0]["resolved_by"] = {"id": 99}
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[discussion],
            )
        if request.url.path.endswith("/notes/11"):
            discussion["notes"][0]["body"] = json.loads(request.content)["body"]
            return httpx.Response(200, json={})
        if request.method == "PUT" and request.url.path.endswith("/discussions/discussion-1"):
            discussion["notes"][0]["resolved"] = True
            discussion["notes"][0]["resolved_by"] = {"id": 42}
            return httpx.Response(500, json={"message": "resolve failed"})
        raise AssertionError(f"unexpected request: {request.method} {request.url.path}")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        published = await client.publish_review(7, 3, "a" * 40, "passed", passed_body)

    note_puts = [request for request in requests if request.url.path.endswith("/notes/11")]
    resolution_puts = [
        request
        for request in requests
        if request.method == "PUT" and request.url.path.endswith("/discussions/discussion-1")
    ]
    assert published is False
    assert len(note_puts) == 1
    assert len(resolution_puts) == 0
    assert discussion["notes"][0]["body"] == human_body
    assert discussion["notes"][0]["resolved_by"] == {"id": 99}


@pytest.mark.asyncio
async def test_publish_compensation_does_not_overwrite_a_human_only_resolve() -> None:
    requests: list[httpx.Request] = []
    discussion_reads = 0
    metadata_reads = 0
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    result_body = pending_body.replace("status=pending", "status=conditional")
    discussion = review_discussion_payload(body=pending_body)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal discussion_reads, metadata_reads
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            metadata_reads += 1
            return merge_request_metadata(sha="a" * 40 if metadata_reads <= 1 else "b" * 40)
        if request.method == "GET":
            discussion_reads += 1
            if discussion_reads == 3:
                # The human only resolves the note; its body is unchanged.
                discussion["notes"][0]["resolved"] = True
                discussion["notes"][0]["resolved_by"] = {"id": 99}
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[discussion],
            )
        if request.url.path.endswith("/notes/11"):
            discussion["notes"][0]["body"] = json.loads(request.content)["body"]
            return httpx.Response(200, json={})
        raise AssertionError(f"unexpected request: {request.method} {request.url.path}")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        published = await client.publish_review(7, 3, "a" * 40, "conditional", result_body)

    assert published is False
    assert discussion["notes"][0]["body"] == result_body
    assert discussion["notes"][0]["resolved_by"] == {"id": 99}
    assert not any(
        request.method == "PUT"
        and request.url.path.endswith("/notes/11")
        and json.loads(request.content) == {"body": pending_body}
        for request in requests
    )


@pytest.mark.asyncio
async def test_publish_reconciles_unknown_discussion_body_write_outcome() -> None:
    requests: list[httpx.Request] = []
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    result_body = pending_body.replace("status=pending", "status=conditional")
    discussion = review_discussion_payload(body=pending_body)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return httpx.Response(
                200,
                json={
                    "sha": "a" * 40,
                    "state": "opened",
                    "draft": False,
                    "target_branch": "dev",
                },
            )
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[discussion],
            )
        if request.url.path.endswith("/notes/11"):
            discussion["notes"][0]["body"] = json.loads(request.content)["body"]
            raise httpx.ReadTimeout("write outcome unknown", request=request)
        raise AssertionError(f"unexpected request: {request.method} {request.url.path}")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        published = await client.publish_review(7, 3, "a" * 40, "conditional", result_body)

    assert published is True
    assert [request.method for request in requests] == [
        "GET",
        "GET",
        "GET",
        "PUT",
        "GET",
        "GET",
    ]
    assert discussion["notes"][0]["body"] == result_body


@pytest.mark.asyncio
async def test_publish_reconciles_unknown_discussion_resolution_outcome() -> None:
    requests: list[httpx.Request] = []
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    passed_body = pending_body.replace("status=pending", "status=passed")
    discussion = review_discussion_payload(body=pending_body)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return httpx.Response(
                200,
                json={
                    "sha": "a" * 40,
                    "state": "opened",
                    "draft": False,
                    "target_branch": "dev",
                },
            )
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[discussion],
            )
        if request.url.path.endswith("/notes/11"):
            discussion["notes"][0]["body"] = json.loads(request.content)["body"]
            return httpx.Response(200, json={})
        if request.method == "PUT" and request.url.path.endswith("/discussions/discussion-1"):
            discussion["notes"][0]["resolved"] = True
            discussion["notes"][0]["resolved_by"] = {"id": 42}
            raise httpx.ReadTimeout("resolution outcome unknown", request=request)
        raise AssertionError(f"unexpected request: {request.method} {request.url.path}")

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        published = await client.publish_review(7, 3, "a" * 40, "passed", passed_body)

    assert published is True
    assert discussion["notes"][0]["resolved"] is True
    assert [request.method for request in requests] == [
        "GET",
        "GET",
        "GET",
        "PUT",
        "GET",
        "GET",
        "PUT",
        "GET",
        "GET",
    ]


@pytest.mark.asyncio
async def test_same_sha_unresolved_passed_result_preserves_the_open_gate() -> None:
    requests: list[httpx.Request] = []
    passed_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=passed -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    pending_body = passed_body.replace("status=passed", "status=pending")

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return merge_request_metadata()
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[review_discussion_payload(body=passed_body)],
            )
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        should_review = await client.begin_review(7, 3, "a" * 40, pending_body)

    assert should_review is False
    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
    ]


@pytest.mark.parametrize(
    ("status", "should_review"),
    [("conditional", False), ("failed", False), ("pending", True), ("error", True)],
)
@pytest.mark.asyncio
async def test_same_sha_nonhuman_resolution_is_reopened_for_nonpassed_status(
    status: str,
    should_review: bool,
) -> None:
    requests: list[httpx.Request] = []
    body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        f"<!-- gitlab-ai-review-result:v1 status={status} -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    pending_body = body.replace(f"status={status}", "status=pending")

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return merge_request_metadata()
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[review_discussion_payload(body=body, resolved=True, resolved_by_id=42)],
            )
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        result = await client.begin_review(7, 3, "a" * 40, pending_body)

    assert result is should_review
    expected_requests = [
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("GET", "/api/v4/projects/7/merge_requests/3/discussions"),
        ("GET", "/api/v4/projects/7/merge_requests/3"),
        ("PUT", "/api/v4/projects/7/merge_requests/3/discussions/discussion-1"),
    ]
    expected_requests.append(("GET", "/api/v4/projects/7/merge_requests/3"))
    if status == "error":
        expected_requests.append(("GET", "/api/v4/projects/7/merge_requests/3"))
        expected_requests.append(("GET", "/api/v4/projects/7/merge_requests/3"))
        expected_requests.append(("GET", "/api/v4/projects/7/merge_requests/3"))
        expected_requests.append(
            (
                "PUT",
                "/api/v4/projects/7/merge_requests/3/discussions/discussion-1/notes/11",
            )
        )
        expected_requests.append(("GET", "/api/v4/projects/7/merge_requests/3"))
    assert [(request.method, request.url.path) for request in requests] == expected_requests
    assert json.loads(requests[3].content) == {"resolved": False}
    if status == "error":
        assert json.loads(requests[8].content) == {"body": pending_body}


@pytest.mark.asyncio
async def test_unknown_discussion_post_result_is_reconciled_before_any_retry() -> None:
    requests: list[httpx.Request] = []
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    discussion: dict[str, object] | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal discussion
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return merge_request_metadata()
        if request.method == "POST":
            discussion = review_discussion_payload(body=pending_body)
            raise httpx.ReadTimeout("result unknown", request=request)
        return httpx.Response(
            200,
            headers={"X-Next-Page": ""},
            json=[] if discussion is None else [discussion],
        )

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        should_review = await client.begin_review(7, 3, "a" * 40, pending_body)

    assert should_review is True
    assert [request.method for request in requests] == [
        "GET",
        "GET",
        "GET",
        "POST",
        "GET",
        "GET",
    ]


@pytest.mark.asyncio
async def test_multiple_reviewer_discussions_fail_closed_without_writing() -> None:
    requests: list[httpx.Request] = []
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    first = review_discussion_payload(body=pending_body)
    second = review_discussion_payload(body=pending_body)
    second["id"] = "discussion-2"

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/merge_requests/3"):
            return merge_request_metadata()
        return httpx.Response(200, headers={"X-Next-Page": ""}, json=[first, second])

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        with pytest.raises(RuntimeError, match="multiple reviewer discussions"):
            await client.begin_review(7, 3, "a" * 40, pending_body)

    assert [request.method for request in requests] == ["GET", "GET"]


@pytest.mark.asyncio
async def test_concurrent_begins_use_a_single_reviewer_discussion() -> None:
    requests: list[httpx.Request] = []
    pending_body = (
        "<!-- gitlab-ai-reviewer:v1 -->\n"
        "<!-- gitlab-ai-review-result:v1 status=pending -->\n"
        "<!-- gitlab-ai-review sha:" + "a" * 40 + " -->"
    )
    discussion: dict[str, object] | None = None

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal discussion
        requests.append(request)
        await asyncio.sleep(0)
        if request.url.path.endswith("/merge_requests/3"):
            return merge_request_metadata()
        if request.method == "GET":
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[] if discussion is None else [discussion],
            )
        body = json.loads(request.content)["body"]
        if request.method == "POST":
            discussion = review_discussion_payload(body=body)
            return httpx.Response(201, json=discussion)
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=reviewer_test_transport(handler)) as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

        await asyncio.gather(
            client.begin_review(7, 3, "a" * 40, pending_body),
            client.begin_review(7, 3, "a" * 40, pending_body),
        )

    assert [request.method for request in requests].count("POST") == 1
    assert [request.method for request in requests].count("PUT") == 0


@pytest.mark.asyncio
async def test_note_lock_serializes_concurrent_access_and_is_reclaimed() -> None:
    async with httpx.AsyncClient() as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )
        order: list[str] = []
        locks: list[asyncio.Lock] = []
        active = 0
        max_active = 0
        first_entered = asyncio.Event()
        release_first = asyncio.Event()

        async def use_lock(name: str) -> None:
            nonlocal active, max_active
            async with client._acquire_note_lock(7, 3):
                locks.append(client._note_locks[(7, 3)])
                active += 1
                max_active = max(max_active, active)
                order.append(f"{name}:enter")
                if name == "first":
                    first_entered.set()
                    await release_first.wait()
                active -= 1
                order.append(f"{name}:exit")

        first = asyncio.create_task(use_lock("first"))
        await first_entered.wait()
        second = asyncio.create_task(use_lock("second"))
        await asyncio.sleep(0)

        assert order == ["first:enter"]
        assert list(client._note_locks) == [(7, 3)]
        assert client._note_lock_waiters == {(7, 3): 2}

        release_first.set()
        await asyncio.gather(first, second)

    assert order == ["first:enter", "first:exit", "second:enter", "second:exit"]
    assert max_active == 1
    assert len(locks) == 2
    assert locks[0] is locks[1]
    assert client._note_locks == {}
    assert client._note_lock_waiters == {}


@pytest.mark.asyncio
async def test_note_lock_reclaims_after_waiting_coroutine_is_cancelled() -> None:
    async with httpx.AsyncClient() as http_client:
        client = GitLabClient(
            base_url="https://git.example.test",
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )
        entered = asyncio.Event()
        release = asyncio.Event()

        async def holder() -> None:
            async with client._acquire_note_lock(7, 3):
                entered.set()
                await release.wait()

        async def waiter() -> None:
            async with client._acquire_note_lock(7, 3):
                pass

        holding = asyncio.create_task(holder())
        await entered.wait()
        waiting = asyncio.create_task(waiter())
        await asyncio.sleep(0)

        assert client._note_lock_waiters == {(7, 3): 2}

        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting

        assert client._note_lock_waiters == {(7, 3): 1}
        assert list(client._note_locks) == [(7, 3)]

        release.set()
        await holding

    assert client._note_locks == {}
    assert client._note_lock_waiters == {}
