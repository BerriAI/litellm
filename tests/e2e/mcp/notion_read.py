from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from mcp_native_read import ToolRequest
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from mcp.types import CallToolResult

_PAGE_ID: Final = r"(?:[0-9a-f]{32}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})"
_PAGE_URL: Final = re.compile(rf"https?://(?:www\.)?notion\.so/(?P<id>{_PAGE_ID})")


@dataclass(frozen=True, slots=True, repr=False)
class Notion:
    page_id: str
    marker: str

    def __post_init__(self) -> None:
        if not re.fullmatch(_PAGE_ID, self.page_id):
            raise ValueError("invalid Notion page ID")
        if not self.marker.strip() or self.marker.splitlines() != [self.marker]:
            raise ValueError("expected a single Notion paragraph")

    def page_request(self) -> ToolRequest:
        return ToolRequest("notion-fetch", {"id": self.page_id}, strict_result=True)


@dataclass(frozen=True, slots=True, repr=False)
class Page:
    id: str
    paragraph: str


class _FetchedPage(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    url: str = Field(repr=False)
    text: str = Field(repr=False)


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields: Final = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate Notion field")
    return fields


def parse_notion_page(result: CallToolResult) -> Page:
    from mcp.types import TextContent

    structured: Final[object] = result.model_dump(include={"structured_content"}).get("structured_content")
    if (
        result.is_error
        or result.result_type != "complete"
        or len(result.content) != 1
        or not isinstance(result.content[0], TextContent)
        or structured is not None
    ):
        raise ValueError("expected one completed Notion text result")
    page: Final = _FetchedPage.model_validate(json.loads(result.content[0].text, object_pairs_hook=_unique_fields))
    identity: Final = _PAGE_URL.fullmatch(page.url)
    if identity is None:
        raise ValueError("invalid Notion page URL")
    lines: Final = page.text.split("\n")
    opening: Final = f'<page url="{page.url}">'
    if len(lines) < 6 or lines[1] != opening or lines[-4] != "<content>" or lines[-2:] != ["</content>", "</page>"]:
        raise ValueError("invalid Notion page body")
    if any(line in ("<content>", "</content>", opening, "</page>") for line in lines[2:-4]):
        raise ValueError("ambiguous Notion page body")
    paragraph: Final = lines[-3]
    if not paragraph.strip() or paragraph.startswith(("#", "<", "[")):
        raise ValueError("expected a Notion body paragraph")
    return Page(identity["id"].replace("-", ""), paragraph)
