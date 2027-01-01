"""Ask an MCP provider a question directly and through the gateway, and say whether the gateway changed the answer.

A test lists `ProviderSource`s. A hosted `Provider` is its own source and a local fake is another, so swapping one for
the other changes a line in that list and nothing else.
"""

from __future__ import annotations

import asyncio
import json
from builtins import ExceptionGroup
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import AbstractContextManager, AsyncExitStack, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Protocol
from urllib.parse import urljoin

from e2e_http import NetworkError, RawResponse, forward
from e2e_metadata import step
from mcp_native_read import Connection, DiscoveryError, ToolRequest, open_session
from pydantic import BaseModel, ConfigDict, Field, JsonValue, RootModel, TypeAdapter

if TYPE_CHECKING:
    from mcp import ClientSession

Answer = dict[str, JsonValue]
Ask = Callable[[], Answer]

SLACK_URL: Final = "https://mcp.slack.com/mcp"
DEADLINE_SECONDS: Final = 60.0
_CLIENT: Final[Mapping[str, str]] = {"User-Agent": "mcp-client"}
_SIGN_IN_DOCUMENT: Final = "/.well-known/oauth-protected-resource"
_TRY_LATER: Final = frozenset((408, 429))
_INITIALIZE: Final = json.dumps(
    {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "mcp-client", "version": "1"},
        },
    }
).encode()


class ProviderUnavailable(Exception):
    """The provider is down, slow or turning callers away for now."""


class ProviderSetupError(Exception):
    """The question cannot be asked as written: an expired credential, a moved address, a tool that is gone."""


@dataclass(frozen=True, slots=True)
class Provider:
    name: str
    url: str
    question: ToolRequest
    credential: str | None = field(default=None, repr=False)

    @property
    def headers(self) -> dict[str, str]:
        return {} if self.credential is None else {"Authorization": f"Bearer {self.credential}"}

    @contextmanager
    def open(self) -> Generator[Provider]:
        yield self


class ProviderSource(Protocol):
    @property
    def name(self) -> str: ...

    def open(self) -> AbstractContextManager[Provider]: ...


MICROSOFT_LEARN: Final = Provider(
    "Microsoft Learn",
    "https://learn.microsoft.com/api/mcp",
    ToolRequest("microsoft_docs_search", {"query": "azure storage blob tiers"}),
)
AWS_KNOWLEDGE: Final = Provider(
    "AWS Knowledge", "https://knowledge-mcp.global.api.aws", ToolRequest("aws___list_regions", {})
)
DEEPWIKI: Final = Provider(
    "DeepWiki",
    "https://mcp.deepwiki.com/mcp",
    ToolRequest("read_wiki_structure", {"repoName": "octocat/Hello-World"}),
)


@dataclass(frozen=True, slots=True)
class Equal:
    recovered_from: str | None = None


@dataclass(frozen=True, slots=True)
class Different:
    detail: str


@dataclass(frozen=True, slots=True)
class NotCompared:
    reason: str


Verdict = Equal | Different | NotCompared


def compare(ask_direct: Ask, ask_gateway: Ask) -> Verdict:
    """Only a second finding of the same kind counts. A `ProviderSetupError` from the direct side propagates."""
    return _compare(ask_direct, ask_gateway, ())


def _compare(ask_direct: Ask, ask_gateway: Ask, earlier: tuple[Verdict, ...]) -> Verdict:
    verdict: Final = _attempt(ask_direct, ask_gateway)
    if isinstance(verdict, Equal):
        return Equal(next((found.detail for found in earlier if isinstance(found, Different)), None))
    if any(type(found) is type(verdict) for found in earlier):
        return verdict
    return _compare(ask_direct, ask_gateway, (*earlier, verdict))


def _attempt(ask_direct: Ask, ask_gateway: Ask) -> Verdict:
    try:
        before: Final = ask_direct()
        through: Final = _through(ask_gateway)
        after: Final = ask_direct()
    except ProviderUnavailable as outage:
        return NotCompared(str(outage))
    if before != after:
        return NotCompared(f"its own answers disagree: {', '.join(_changes(before, after))}")
    if isinstance(through, Different):
        return through
    changes: Final = ", ".join(_changes(before, through))
    return Different(changes) if changes else Equal()


def _through(ask_gateway: Ask) -> Answer | Different:
    try:
        return ask_gateway()
    except Exception as failure:  # noqa: BLE001 - whatever breaks on this side is the gateway's
        return Different(f"the gateway failed: {failure}")


def _changes(expected: JsonValue, actual: JsonValue, path: str = "") -> Iterator[str]:
    """Where two answers part, without their values: a read can hold somebody's messages."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(expected.keys() | actual.keys()):
            here = f"{path}.{key}".removeprefix(".")
            if key not in actual:
                yield f"{here} missing"
            elif key not in expected:
                yield f"{here} added"
            else:
                yield from _changes(expected[key], actual[key], here)
    elif type(expected) is not type(actual) or expected != actual:
        yield f"{path} changed"


class _ToolPage(BaseModel):
    model_config = ConfigDict(frozen=True)
    tools: tuple[dict[str, JsonValue], ...]
    next_cursor: str | None = Field(default=None, alias="nextCursor")


@step("Ask {provider.name} directly")
def read_directly(provider: Provider, *, deadline: float = DEADLINE_SECONDS) -> Answer:
    return _read(provider.url, provider.headers, provider.question, "", deadline)


@step("Ask the same question through the gateway")
def read_through(gateway: Connection, question: ToolRequest, *, deadline: float = DEADLINE_SECONDS) -> Answer:
    headers: Final = {"Authorization": f"Bearer {gateway.key}", "x-mcp-servers": gateway.alias}
    return _read(gateway.base_url.rstrip("/") + "/mcp", headers, question, f"{gateway.alias}-", deadline)


def _read(url: str, headers: Mapping[str, str], question: ToolRequest, prefix: str, deadline: float) -> Answer:
    refusals: Final[list[int]] = []
    try:
        answer: Final = asyncio.run(_list_and_call(url, headers, question, prefix, deadline, refusals.append))
    except Exception as failure:
        raise _fault(failure, refusals) from failure
    result: Final = answer["result"]
    if isinstance(result, dict) and result.get("isError") is True:
        raise ProviderUnavailable(f"{question.name} answered with an error: {json.dumps(result.get('content'))[:300]}")
    return answer


async def _list_and_call(
    url: str,
    headers: Mapping[str, str],
    question: ToolRequest,
    prefix: str,
    deadline: float,
    on_refusal: Callable[[int], None],
) -> Answer:
    """The protocol reads a missing `isError` as false, so a server may leave out what the gateway spells out."""
    from mcp.types import CallToolRequest, CallToolRequestParams

    async with asyncio.timeout(deadline), AsyncExitStack() as stack:
        session: Final = await open_session(
            stack, url, {**_CLIENT, **headers}, require_complete=False, on_post_error=on_refusal
        )
        tools: Final = await _tools(session, prefix)
        if question.name not in tools:
            raise DiscoveryError(f"no tool named {question.name}, only {', '.join(sorted(tools)) or 'none'}")
        params: Final = CallToolRequestParams(name=prefix + question.name, arguments=dict(question.arguments))
        result: Final = await session.send_request(CallToolRequest(params=params), RootModel[dict[str, JsonValue]])
        return {"tools": tools, "result": {"isError": False, **result.root}}


async def _pages(session: ClientSession, cursor: str | None = None) -> tuple[dict[str, JsonValue], ...]:
    """Every tool as the wire carried it. The client's own models drop the fields they do not know."""
    from mcp.types import ListToolsRequest, PaginatedRequestParams

    request: Final = ListToolsRequest(params=PaginatedRequestParams(cursor=cursor))
    page: Final = await session.send_request(request, _ToolPage)
    return page.tools if page.next_cursor is None else (*page.tools, *await _pages(session, page.next_cursor))


async def _tools(session: ClientSession, prefix: str) -> dict[str, JsonValue]:
    listed: Final = await _pages(session)
    if bare := [name for name in (str(tool["name"]) for tool in listed) if not name.startswith(prefix)]:
        raise DiscoveryError(f"listed without the server's prefix: {', '.join(bare)}")
    tools: Final[dict[str, JsonValue]] = {
        str(tool["name"]).removeprefix(prefix): {key: value for key, value in tool.items() if key != "name"}
        for tool in listed
    }
    if len(tools) != len(listed):
        raise DiscoveryError("two tools share a name")
    return tools


def _fault(failure: Exception, refusals: list[int]) -> ProviderUnavailable | ProviderSetupError:
    from httpx2 import TransportError

    lost: Final = ExceptionGroup("", [failure]).subgroup((TimeoutError, TransportError)) is not None
    detail: Final = f"{', '.join(f'HTTP {status}' for status in refusals)} {_first_leaf(failure)!r}".strip()
    if any(_is_final(status) for status in refusals) or not (refusals or lost):
        return ProviderSetupError(detail)
    return ProviderUnavailable(detail)


def _is_final(status: int) -> bool:
    return status < 500 and status not in _TRY_LATER


def _first_leaf(failure: Exception) -> Exception:
    if not isinstance(failure, ExceptionGroup):
        return failure
    return _first_leaf(failure.exceptions[0])  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # isinstance forgets what the group holds


@step("Ask {url} without a token")
def refused_directly(url: str) -> Answer:
    return _refusal(url, urljoin(url, _SIGN_IN_DOCUMENT), {})


@step("Ask through the gateway without the provider's token")
def refused_through(gateway: Connection) -> Answer:
    base: Final = gateway.base_url.rstrip("/")
    return _refusal(
        f"{base}/mcp/{gateway.alias}",
        f"{base}{_SIGN_IN_DOCUMENT}/mcp/{gateway.alias}",
        {"x-litellm-api-key": gateway.key},
    )


def _refusal(url: str, sign_in_url: str, headers: Mapping[str, str]) -> Answer:
    """What a client without the provider's credential has to sign in with."""
    sent: Final = {**_CLIENT, "Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    refused: Final = _expect(401, forward("POST", url, headers={**sent, **headers}, body=_INITIALIZE))
    document: Final = _expect(200, forward("GET", sign_in_url, headers=dict(_CLIENT), body=None))
    return {
        "challenge": refused.headers.get("www-authenticate"),
        "sign_in": TypeAdapter(dict[str, JsonValue]).validate_json(document.body),
    }


def _expect(status: int, reply: RawResponse | NetworkError) -> RawResponse:
    if isinstance(reply, NetworkError):
        raise ProviderUnavailable(reply.message)
    if reply.status_code == status:
        return reply
    detail: Final = f"HTTP {reply.status_code} where {status} was expected"
    raise ProviderSetupError(detail) if _is_final(reply.status_code) else ProviderUnavailable(detail)
