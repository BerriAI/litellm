import asyncio
from collections.abc import Iterator
from typing import Final

import pytest
from mcp.types import ListToolsResult, PaginatedRequestParams, Tool
from mcp_native_read import DiscoveryError, discover, unique_name


@pytest.mark.parametrize("names", [("a-read",), ("b-read", "a-read-more", "a-read")])
def test_exact_export(names: tuple[str, ...]) -> None:
    assert unique_name("a-read", iter(names)) == "a-read"


@pytest.mark.parametrize("names", [(), ("b-read", "a-read-more")])
def test_missing_export(names: tuple[str, ...]) -> None:
    with pytest.raises(DiscoveryError, match="missing tool"):
        unique_name("a-read", names)


def test_rejects_a_second_exact_name() -> None:
    with pytest.raises(DiscoveryError, match="ambiguous tool"):
        unique_name("a-read", iter(("a-read", "b-read", "a-read")))


def test_incomplete_listing() -> None:
    def names() -> Iterator[str]:
        yield "a-read"
        raise TimeoutError("second page")

    with pytest.raises(TimeoutError, match="second page"):
        unique_name("a-read", names())


class Pages:
    def __init__(self, pages: Iterator[ListToolsResult]) -> None:
        self.pages = pages

    async def list_tools(self, *, params: PaginatedRequestParams | None = None) -> ListToolsResult:
        return next(self.pages)


def page(cursor: str | None, required: tuple[str, ...] = ("id",), kind: str = "string") -> ListToolsResult:
    return ListToolsResult(
        next_cursor=cursor,
        tools=[
            Tool(
                name="a-read",
                input_schema={
                    "type": "object",
                    "properties": {"id": {"type": kind}, "optional": {"type": "boolean"}},
                    "required": list(required),
                },
            )
        ],
    )


@pytest.mark.parametrize("cursor", ["", "repeat"])
def test_invalid_cursor_after_match(cursor: str) -> None:
    with pytest.raises(DiscoveryError, match="invalid cursor"):
        asyncio.run(discover(Pages(iter([page("repeat"), page(cursor)])), "a-read", {"id": "issue"}))


@pytest.mark.parametrize("required,kind", [(("other",), "string"), (("id", "extra"), "string"), (("id",), "integer")])
def test_argument_drift(required: tuple[str, ...], kind: str) -> None:
    with pytest.raises(DiscoveryError, match="changed"):
        asyncio.run(discover(Pages(iter([page(None, required, kind)])), "a-read", {"id": "issue"}))


def test_last_allowed_page_must_be_terminal() -> None:
    prefix: Final = tuple(ListToolsResult(tools=[], next_cursor=str(index)) for index in range(31))
    assert asyncio.run(discover(Pages(iter((*prefix, page(None)))), "a-read", {"id": "issue"})) == "a-read"
    with pytest.raises(DiscoveryError, match="incomplete listing"):
        asyncio.run(discover(Pages(iter((*prefix, page("another")))), "a-read", {"id": "issue"}))
