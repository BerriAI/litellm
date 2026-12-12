"""Apply the proxy's x-litellm-* and llm_provider-* header settings to all HTTP responses, including streams."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Final

from pydantic import ConfigDict, StringConstraints, TypeAdapter
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from typing_extensions import TypeAliasType

from litellm._logging import verbose_proxy_logger
from litellm.secret_managers.main import str_to_bool

IncludeHeaders = TypeAliasType("IncludeHeaders", bool | Sequence[str])

_LITELLM_PREFIX: Final = "x-litellm-"
_LLM_PROVIDER_PREFIX: Final = "llm_provider-"
_HEADER_NAME_TAIL: Final = r"[!#$%&'*+.^_`|~0-9A-Za-z-]+$"
_PROVIDER_RETRY_HINTS: Final = ("llm_provider-retry-after", "llm_provider-retry-after-ms")


def _keep_list(setting: str, prefix: str) -> TypeAdapter[tuple[str, ...]]:
    return TypeAdapter(
        tuple[Annotated[str, StringConstraints(pattern=f"(?i)^{prefix}{_HEADER_NAME_TAIL}")], ...],
        config=ConfigDict(title=setting),
    )


HEADER_KEEP_LISTS: Final = MappingProxyType(
    {
        "include_litellm_headers": _keep_list("include_litellm_headers", _LITELLM_PREFIX),
        "include_llm_provider_headers": _keep_list("include_llm_provider_headers", _LLM_PROVIDER_PREFIX),
    }
)


def include_headers_setting(setting: str, value: object) -> IncludeHeaders:
    match value:
        case None:
            return True
        case bool():
            return value
        case str() if (flag := str_to_bool(value)) is not None:
            return flag
        case list() | tuple():
            return HEADER_KEEP_LISTS[setting].validate_python(value)
        case _:
            verbose_proxy_logger.warning(
                "litellm_settings.%s is not true, false, or a list of header names, so every header is kept", setting
            )
            return True


@dataclass(frozen=True, slots=True)
class _PrefixFilter:
    prefix: bytes
    kept: frozenset[bytes]

    def drops(self, lowered_name: bytes) -> bool:
        return lowered_name.startswith(self.prefix) and lowered_name not in self.kept


def _prefix_filter(prefix: str, include: IncludeHeaders, always_kept: tuple[str, ...] = ()) -> _PrefixFilter | None:
    match include:
        case False:
            return _PrefixFilter(prefix.encode(), frozenset())
        case tuple() | list():
            return _PrefixFilter(prefix.encode(), frozenset(name.lower().encode() for name in (*include, *always_kept)))
        case _:
            return None


def response_header_filters(
    include_litellm_headers: IncludeHeaders, include_llm_provider_headers: IncludeHeaders
) -> tuple[_PrefixFilter, ...]:
    candidates: Final = (
        _prefix_filter(_LITELLM_PREFIX, include_litellm_headers),
        _prefix_filter(_LLM_PROVIDER_PREFIX, include_llm_provider_headers, _PROVIDER_RETRY_HINTS),
    )
    return tuple(candidate for candidate in candidates if candidate is not None)


def kept_headers(
    raw_headers: Iterable[tuple[bytes, bytes]], filters: tuple[_PrefixFilter, ...]
) -> Sequence[tuple[bytes, bytes]]:
    return [
        (name, value)
        for name, value in raw_headers
        if not any(header_filter.drops(name.lower()) for header_filter in filters)
    ]


class LiteLLMResponseHeadersMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        include_litellm_headers: Callable[[], IncludeHeaders],
        include_llm_provider_headers: Callable[[], IncludeHeaders],
    ) -> None:
        self.app = app
        self.include_litellm_headers = include_litellm_headers
        self.include_llm_provider_headers = include_llm_provider_headers

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_response(message: Message) -> None:
            if message["type"] != "http.response.start":
                await send(message)
                return
            filters: Final = response_header_filters(
                self.include_litellm_headers(), self.include_llm_provider_headers()
            )
            if not filters:
                await send(message)
                return
            await send({**message, "headers": kept_headers(Headers(scope=message).raw, filters)})

        await self.app(scope, receive, send_response)
