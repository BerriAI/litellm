import json
from typing import Final

import pytest
from mcp.types import CallToolResult, TextContent
from mcp_native_read import ToolRequest
from notion_read import Notion, Page, parse_notion_page

PAGE_ID: Final = "a" * 32
OTHER_PAGE_ID: Final = "b" * 32
HYPHENATED_ID: Final = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
MARKER: Final = "notion-paragraph-stub"
OTHER_PARAGRAPH: Final = "notion-other-paragraph"


def response(
    *,
    page_id: str = PAGE_ID,
    paragraph: str = MARKER,
    title: str = "notion-title",
    metadata: str = "",
    is_error: bool = False,
) -> CallToolResult:
    url: Final = f"http://www.notion.so/{page_id}"
    body: Final = f'Here is the fetched page:\n<page url="{url}">\n<title>{title}</title>\n{metadata}\n<content>\n{paragraph}\n</content>\n</page>'
    return CallToolResult(
        is_error=is_error,
        content=[TextContent(type="text", text=json.dumps({"title": title, "url": url, "text": body}))],
    )


@pytest.mark.parametrize("page_id", [PAGE_ID, HYPHENATED_ID])
def test_request_sends_page_id_without_marker(page_id: str) -> None:
    assert Notion(page_id, MARKER).page_request() == ToolRequest("notion-fetch", {"id": page_id}, strict_result=True)


@pytest.mark.parametrize("page_id", [PAGE_ID, HYPHENATED_ID])
def test_reads_page_identity_and_body_paragraph(page_id: str) -> None:
    assert parse_notion_page(response(page_id=page_id)) == Page(PAGE_ID, MARKER)


def test_preserves_wrong_page_identity_even_with_matching_body() -> None:
    assert parse_notion_page(response(page_id=OTHER_PAGE_ID)) == Page(OTHER_PAGE_ID, MARKER)


@pytest.mark.parametrize(
    "title,metadata",
    [
        pytest.param(MARKER, "", id="title"),
        pytest.param("notion-title", f'<properties>{{"label":"{MARKER}"}}</properties>', id="metadata"),
        pytest.param("notion-title", f'<parent url="https://example.invalid/{MARKER}"/>', id="url"),
    ],
)
def test_marker_outside_body_does_not_replace_paragraph(title: str, metadata: str) -> None:
    assert parse_notion_page(response(title=title, metadata=metadata, paragraph=OTHER_PARAGRAPH)) == Page(
        PAGE_ID, OTHER_PARAGRAPH
    )


def test_preserves_wrong_body_at_right_page() -> None:
    assert parse_notion_page(response(paragraph=OTHER_PARAGRAPH)) == Page(PAGE_ID, OTHER_PARAGRAPH)


@pytest.mark.parametrize("paragraph", [f"# {MARKER}", f"[link](https://example.invalid/{MARKER})"])
def test_rejects_body_heading_or_link_in_place_of_paragraph(paragraph: str) -> None:
    with pytest.raises(ValueError, match="expected a Notion body paragraph"):
        parse_notion_page(response(paragraph=paragraph))


def test_rejects_tool_error_even_when_page_and_paragraph_match() -> None:
    with pytest.raises(ValueError, match="expected one completed"):
        parse_notion_page(response(is_error=True))


@pytest.mark.parametrize(
    "text,reason",
    [
        (json.dumps({"id": PAGE_ID}), "Field required"),
        ("not json", "Expecting value"),
        (json.dumps({"url": "https://notion.so.example.invalid/page", "text": MARKER}), "invalid Notion page URL"),
        (json.dumps({"url": f"https://www.notion.so/{PAGE_ID}", "text": MARKER}), "invalid Notion page body"),
    ],
    ids=["echoed-input", "malformed-json", "wrong-origin", "missing-body-envelope"],
)
def test_rejects_malformed_or_echoed_response(text: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        parse_notion_page(CallToolResult(content=[TextContent(type="text", text=text)]))
