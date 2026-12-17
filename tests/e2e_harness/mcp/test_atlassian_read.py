import json
import os
import time
from io import StringIO
from typing import Final

import pytest
from atlassian_read import Atlassian, Issue, RovoCatalog, parse_atlassian_issue
from dotenv import load_dotenv
from mcp.types import CallToolResult, TextContent
from mcp_native_read import ToolRequest
from pydantic import ValidationError
from run_atlassian_pagination import member_environment

CLOUD_ID: Final = "01234567-89ab-cdef-0123-456789abcdef"
OTHER_CLOUD_ID: Final = "fedcba98-7654-3210-fedc-ba9876543210"
ISSUE_KEY: Final = "QA-42"
MARKER: Final = "jira-summary-stub"


def api_self(cloud_id: str, issue_id: str = "10001") -> str:
    return f"https://api.atlassian.com/ex/jira/{cloud_id}/rest/api/3/issue/{issue_id}"


def issue_body(*, key: str = ISSUE_KEY, summary: str = MARKER, self_url: str = api_self(CLOUD_ID)) -> object:
    return {"key": key, "fields": {"summary": summary}, "self": self_url}


def response(body: object, *, is_error: bool = False) -> CallToolResult:
    return CallToolResult(is_error=is_error, content=[TextContent(type="text", text=json.dumps(body))])


def test_request_sends_cloud_and_issue_without_marker() -> None:
    assert Atlassian(CLOUD_ID, ISSUE_KEY, MARKER).issue_request() == ToolRequest(
        "getJiraIssue", {"cloudId": CLOUD_ID, "issueIdOrKey": ISSUE_KEY}, strict_result=True
    )


def test_paginated_read_uses_the_independent_rovo_catalog_only_for_discovery() -> None:
    fixture: Final = Atlassian(CLOUD_ID, ISSUE_KEY, MARKER)
    catalog: Final = RovoCatalog(captured_at=time.monotonic(), pages=(("guide",), ("getJiraIssue",), ("other",)))
    assert fixture.paginated_issue_request("jira", catalog.model_dump_json()) == ToolRequest(
        "getJiraIssue",
        {"cloudId": CLOUD_ID, "issueIdOrKey": ISSUE_KEY},
        strict_result=True,
        later_page_catalog=frozenset(("jira-guide", "jira-getJiraIssue", "jira-other")),
    )


def test_member_gets_a_fresh_catalog_without_upstream_credentials_or_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    pages: Final = (("guide",), ("getJiraIssue", "other"))
    finished: Final = time.monotonic()
    env: Final = member_environment(
        {"ATLASSIAN_QA": "upstream-stub", "E2E_MCP_ATLASSIAN_KEY": "member-stub", "PYTEST_ADDOPTS": "--reruns 2"},
        pages,
    )
    catalog: Final = RovoCatalog.model_validate_json(env["E2E_MCP_ATLASSIAN_TOOL_PAGES"])
    assert finished <= catalog.captured_at <= time.monotonic()
    assert catalog.pages == pages
    assert env["PYTEST_ADDOPTS"] == ""
    assert env["E2E_MCP_ATLASSIAN_KEY"] == "member-stub"
    assert env["PYTHON_DOTENV_DISABLED"] == "1"
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.setenv("ATLASSIAN_QA", env["ATLASSIAN_QA"])
    load_dotenv(stream=StringIO("ATLASSIAN_QA=dotenv-stub"), override=False)
    assert os.environ["ATLASSIAN_QA"] == ""


@pytest.mark.parametrize(
    "pages,reason",
    [
        ("not json", "Invalid JSON"),
        ('["guide", "getJiraIssue"]', "pages"),
        ("[]", "later-page"),
        ('[["guide", "getJiraIssue"]]', "later-page"),
        ('[["getJiraIssue"], ["guide"]]', "later-page"),
        ('[[], ["getJiraIssue"]]', "later-page"),
        ('[["guide"], ["search"]]', "later-page"),
        ('[["guide"], ["guide", "getJiraIssue"]]', "distinct"),
        ('[["guide"], ["", "getJiraIssue"]]', "nonempty"),
        ('[["guide"], [" ", "getJiraIssue"]]', "nonempty"),
    ],
)
def test_rejects_invalid_or_unpaginated_rovo_reference(pages: str, reason: str) -> None:
    reference: Final = f'{{"captured_at": {time.monotonic()}, "pages": {pages}}}'
    with pytest.raises(ValueError, match=reason):
        Atlassian(CLOUD_ID, ISSUE_KEY, MARKER).paginated_issue_request("jira", reference)


@pytest.mark.parametrize("offset", [-61, 120])
def test_rejects_stale_or_future_rovo_reference(offset: int) -> None:
    catalog: Final = RovoCatalog(captured_at=time.monotonic() + offset, pages=(("guide",), ("getJiraIssue",)))
    with pytest.raises(ValueError, match="fresh catalog"):
        Atlassian(CLOUD_ID, ISSUE_KEY, MARKER).paginated_issue_request("jira", catalog.model_dump_json())


def test_rejects_a_marker_present_in_the_request() -> None:
    with pytest.raises(ValueError, match="independent of the request"):
        Atlassian(CLOUD_ID, ISSUE_KEY, ISSUE_KEY)


@pytest.mark.parametrize(
    "cloud_id",
    [
        pytest.param("https://jira-sandbox.atlassian.net", id="site-url"),
        pytest.param(CLOUD_ID.upper(), id="uppercase"),
        pytest.param(f"{CLOUD_ID}/", id="trailing-slash"),
    ],
)
def test_rejects_anything_but_a_lowercase_cloud_id(cloud_id: str) -> None:
    with pytest.raises(ValueError, match="expected a lowercase Atlassian cloud ID"):
        Atlassian(cloud_id, ISSUE_KEY, MARKER)


def test_reads_key_summary_and_cloud_id_from_the_api_self_url() -> None:
    issue: Final = parse_atlassian_issue(response(issue_body()))
    assert issue == Issue(ISSUE_KEY, MARKER, CLOUD_ID)
    assert issue.is_from(CLOUD_ID)


def test_reads_the_numeric_id_and_rejects_a_different_issue_in_the_self_url() -> None:
    body: Final = {"key": ISSUE_KEY, "fields": {"summary": MARKER}, "self": api_self(CLOUD_ID)}
    assert parse_atlassian_issue(response({**body, "id": "10001"})) == Issue(ISSUE_KEY, MARKER, CLOUD_ID, "10001")
    with pytest.raises(ValueError, match="invalid Jira issue URL"):
        parse_atlassian_issue(response({**body, "id": "10002"}))
    with pytest.raises(ValidationError):
        parse_atlassian_issue(response({**body, "id": ISSUE_KEY, "self": api_self(CLOUD_ID, ISSUE_KEY)}))


def test_self_url_from_another_cloud_is_not_from_the_requested_cloud() -> None:
    issue: Final = parse_atlassian_issue(response(issue_body(self_url=api_self(OTHER_CLOUD_ID))))
    assert issue == Issue(ISSUE_KEY, MARKER, OTHER_CLOUD_ID)
    assert not issue.is_from(CLOUD_ID)


def test_preserves_the_actual_issue_key_even_when_summary_matches() -> None:
    issue: Final = parse_atlassian_issue(response(issue_body(key="QA-43")))
    assert issue == Issue("QA-43", MARKER, CLOUD_ID)


def test_marker_in_description_does_not_replace_summary() -> None:
    body: Final = {
        "key": ISSUE_KEY,
        "fields": {"summary": "other-summary", "description": MARKER},
        "self": api_self(CLOUD_ID),
    }
    assert parse_atlassian_issue(response(body)) == Issue(ISSUE_KEY, "other-summary", CLOUD_ID)


def test_rejects_tool_error_even_when_key_and_summary_match() -> None:
    with pytest.raises(ValueError, match="expected one completed Jira text result"):
        parse_atlassian_issue(response(issue_body(), is_error=True))


@pytest.mark.parametrize(
    "text,reason",
    [
        pytest.param("not json", "Expecting value", id="malformed-json"),
        pytest.param(json.dumps({"cloudId": CLOUD_ID, "issueIdOrKey": ISSUE_KEY}), "Field required", id="echoed-input"),
        pytest.param(
            json.dumps({"key": ISSUE_KEY, "fields": {"description": MARKER}, "self": api_self(CLOUD_ID)}),
            "Field required",
            id="missing-summary",
        ),
        pytest.param(
            json.dumps({"key": ISSUE_KEY, "fields": {"summary": MARKER}}), "Field required", id="missing-self"
        ),
        pytest.param(
            json.dumps(issue_body(self_url="https://jira-sandbox.atlassian.net/rest/api/3/issue/10001")),
            "invalid Jira issue URL",
            id="site-hosted-self",
        ),
        pytest.param(
            json.dumps(
                issue_body(self_url=f"https://api.atlassian.com.example.invalid/ex/jira/{CLOUD_ID}/rest/api/3/issue/1")
            ),
            "invalid Jira issue URL",
            id="lookalike-host",
        ),
        pytest.param(
            json.dumps(issue_body(self_url=f"https://api.atlassian.com/ex/jira/{CLOUD_ID}/rest/api/3/search")),
            "invalid Jira issue URL",
            id="wrong-api-path",
        ),
        pytest.param(
            f'{{"key":"QA-43","key":"{ISSUE_KEY}","fields":{{"summary":"{MARKER}"}},"self":"{api_self(CLOUD_ID)}"}}',
            "duplicate Jira field",
            id="duplicate-key",
        ),
    ],
)
def test_rejects_malformed_or_echoed_response(text: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        parse_atlassian_issue(CallToolResult(content=[TextContent(type="text", text=text)]))
