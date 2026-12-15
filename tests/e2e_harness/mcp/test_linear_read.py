import json
from typing import Final

import pytest
from linear_read import Linear, parse_linear_issue
from mcp.types import CallToolResult, TextContent
from mcp_native_read import Connection, ToolRequest

CASE: Final = Linear(Connection("https://example.invalid", "linear", "test-key"), "issue", "seed")
ISSUE: Final = {"id": "issue", "description": "seed"}


def text(value: str) -> TextContent:
    return TextContent(type="text", text=value)


def test_request_sends_only_the_issue_id() -> None:
    assert CASE.issue_request() == ToolRequest("get_issue", {"id": "issue"})


@pytest.mark.parametrize("structured", [None, ISSUE])
def test_reads_issue_fields(structured: dict[str, str] | None) -> None:
    result: Final = CallToolResult(content=[text(json.dumps(ISSUE))], structured_content=structured)
    issue: Final = parse_linear_issue(result)
    assert (issue.id, issue.description) == (CASE.issue_id, CASE.marker)


@pytest.mark.parametrize(
    "actual",
    [
        {"id": "other", "description": "seed"},
        {"id": "issue", "title": "seed", "description": "other"},
    ],
)
def test_preserves_wrong_locator_or_content(actual: dict[str, str]) -> None:
    issue: Final = parse_linear_issue(CallToolResult(content=[text(json.dumps(actual))]))
    assert (issue.id, issue.description) == (actual["id"], actual["description"])
    assert (issue.id, issue.description) != (CASE.issue_id, CASE.marker)


@pytest.mark.parametrize(
    "result,reason",
    [
        (CallToolResult(is_error=True, content=[text(json.dumps(ISSUE))]), "expected one"),
        (CallToolResult(content=[]), "expected one"),
        (CallToolResult(content=[text("error: seed")]), "Expecting value"),
        (
            CallToolResult(
                content=[text('{"id":"other","id":"issue","description":"seed"}')], structured_content=ISSUE
            ),
            "duplicate field",
        ),
        (
            CallToolResult(content=[text('{"id":"issue","description":"other","description":"seed"}')]),
            "duplicate field",
        ),
        (CallToolResult(content=[text('{"id":"issue"}')]), "Field required"),
        (CallToolResult(content=[text(json.dumps(ISSUE)), text("error")]), "expected one"),
        (
            CallToolResult(
                content=[text(json.dumps(ISSUE))], structured_content={"id": "other", "description": "seed"}
            ),
            "conflicting Linear",
        ),
    ],
)
def test_rejects_malformed_or_conflicting_response(result: CallToolResult, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        parse_linear_issue(result)
