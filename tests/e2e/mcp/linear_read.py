from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from mcp_native_read import Connection, ToolRequest
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from mcp.types import CallToolResult


@dataclass(frozen=True, slots=True, repr=False)
class Linear:
    connection: Connection
    issue_id: str
    marker: str

    def issue_request(self) -> ToolRequest:
        return ToolRequest("get_issue", {"id": self.issue_id})


class Issue(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    id: str = Field(min_length=1, repr=False)
    description: str = Field(min_length=1, repr=False)


class _StructuredIssue(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)
    structured_content: Issue | None


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields: Final = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate field")
    return fields


def parse_linear_issue(result: CallToolResult) -> Issue:
    from mcp.types import TextContent

    if result.is_error or len(result.content) != 1 or not isinstance(result.content[0], TextContent):
        raise ValueError("expected one successful Linear text result")
    issue: Final = Issue.model_validate(json.loads(result.content[0].text, object_pairs_hook=_unique_fields))
    structured: Final = _StructuredIssue.model_validate(result).structured_content
    if structured is not None and structured != issue:
        raise ValueError("conflicting Linear issue fields")
    return issue
