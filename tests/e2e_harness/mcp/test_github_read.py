import hashlib
from typing import Final

import pytest
from github_read import GitHub, parse_github_file
from mcp.types import CallToolResult
from mcp_native_read import ToolRequest

COMMIT: Final = "a" * 40
URI: Final = f"repo://sandbox/demo/sha/{COMMIT}/contents/docs/sample.txt"
TEXT: Final = "café\n"
CASE: Final = GitHub(
    owner="sandbox",
    repo="demo",
    path="docs/sample.txt",
    commit=COMMIT,
    sha256=hashlib.sha256(b"caf\xc3\xa9\n").hexdigest(),
)
SUMMARY: Final = {"type": "text", "text": "successfully downloaded text file (SHA: " + "b" * 40 + ")"}


def embedded(uri: str = URI, text: str = TEXT) -> dict[str, object]:
    return {"type": "resource", "resource": {"uri": uri, "text": text, "mimeType": "text/plain"}}


def test_request_pins_commit_without_expected_digest() -> None:
    assert CASE.file_request() == ToolRequest(
        "get_file_contents",
        {"owner": "sandbox", "repo": "demo", "path": "docs/sample.txt", "sha": COMMIT},
        optional=frozenset(("sha", "path")),
        strict_result=True,
    )


@pytest.mark.parametrize("commit", ["main", "a" * 39, "g" * 40, "a" * 41])
def test_rejects_unpinned_revision(commit: str) -> None:
    with pytest.raises(ValueError, match="commit"):
        GitHub(owner="sandbox", repo="demo", path="sample.txt", commit=commit, sha256=CASE.sha256)


@pytest.mark.parametrize("structured", [None, {"content": [SUMMARY, embedded()]}])
def test_digest_includes_utf8_and_final_newline(structured: dict[str, object] | None) -> None:
    result: Final = CallToolResult.model_validate({"content": [SUMMARY, embedded()], "structuredContent": structured})
    file: Final = parse_github_file(result)
    assert file.uri == CASE.uri == URI
    assert file.sha256 == CASE.sha256


@pytest.mark.parametrize("part", ["sandbox", "demo", COMMIT, "sample.txt"])
def test_wrong_locator_with_correct_content(part: str) -> None:
    uri: Final = URI.replace(part, "other")
    file: Final = parse_github_file(CallToolResult.model_validate({"content": [SUMMARY, embedded(uri)]}))
    assert file.sha256 == CASE.sha256
    assert file.uri == uri != CASE.uri


def test_default_branch_bytes_at_correct_locator() -> None:
    result: Final = CallToolResult.model_validate({"content": [SUMMARY, embedded(text="default\n")]})
    file: Final = parse_github_file(result)
    assert file.uri == CASE.uri
    assert file.sha256 == hashlib.sha256(b"default\n").hexdigest() != CASE.sha256


@pytest.mark.parametrize(
    "payload,reason",
    [
        ({"content": []}, "expected one"),
        ({"content": [SUMMARY, embedded()], "isError": True}, "expected one"),
        ({"content": [{"type": "text", "text": "directory"}]}, "expected one"),
        ({"content": [SUMMARY, embedded(), embedded()]}, "expected one"),
        ({"content": [{"type": "text", "text": "truncated"}, embedded()]}, "invalid download"),
        ({"content": [SUMMARY, {"type": "resource_link", "uri": URI, "name": "sample"}]}, "embedded text"),
        ({"content": [SUMMARY, embedded(text="café")]}, "incomplete"),
        ({"content": [SUMMARY, embedded(text="")]}, "incomplete"),
        (
            {"content": [SUMMARY, embedded()], "structuredContent": {"content": [SUMMARY, embedded(text="other\n")]}},
            "conflicting",
        ),
    ],
)
def test_rejects_invalid_file(payload: dict[str, object], reason: str) -> None:
    result: Final = CallToolResult.model_validate(payload)
    with pytest.raises(ValueError, match=reason):
        parse_github_file(result)


@pytest.mark.parametrize("level", ["result", "summary", "block", "resource"])
def test_truncation_metadata_overrides_matching_bytes(level: str) -> None:
    def metadata(name: str) -> dict[str, object]:
        return {"_meta": {"truncated": True}} if name == level else {}

    resource: Final = {"uri": URI, "text": TEXT, **metadata("resource")}
    block: Final = {"type": "resource", "resource": resource, **metadata("block")}
    summary: Final = {**SUMMARY, **metadata("summary")}
    payload: Final = {"content": [summary, block], **metadata("result")}
    result: Final = CallToolResult.model_validate(payload)
    with pytest.raises(ValueError, match="truncated"):
        parse_github_file(result)


def test_pending_input_is_not_a_completed_read() -> None:
    result: Final = CallToolResult.model_validate({"content": [SUMMARY, embedded()], "resultType": "input_required"})
    with pytest.raises(ValueError, match="expected one"):
        parse_github_file(result)


@pytest.mark.parametrize("extra", [{"blob": "other"}, {"truncated": True}])
def test_rejects_ambiguous_resource_before_sdk_drops_fields(extra: dict[str, object]) -> None:
    from mcp_native_read import validate_tool_result

    resource: Final = {"uri": URI, "text": TEXT, **extra}
    block: Final = {"type": "resource", "resource": resource}
    with pytest.raises(ValueError, match="Extra inputs"):
        validate_tool_result({"content": [SUMMARY, block]})
