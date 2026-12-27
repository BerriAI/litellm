import functools
from collections.abc import AsyncIterator, Callable, Mapping
from types import MappingProxyType
from typing import Final, TypeAlias

import httpcore2 as httpcore
import httpx2 as httpx

from litellm.llms.custom_httpx.first_output_deadline import ReleasedAfter, shut_down_network_stream

_EventHooks: TypeAlias = Mapping[str, list[Callable[..., object]]]

_FORBIDDEN: Final = 403
_ERROR_TYPE_HEADER: Final = "x-amzn-errortype"
_INVALID_SIGNATURE: Final = "InvalidSignatureException"
_SERVICES_THAT_KEEP_REJECTING: Final = frozenset({"sagemaker", "polly"})
_NO_EVENT_HOOKS: Final[_EventHooks] = MappingProxyType({})


def _header(headers: Mapping[str, str], name: str) -> str:
    return next((value for key, value in headers.items() if key.lower() == name), "")


def _signing_service(request_headers: Mapping[str, str]) -> str | None:
    scope: Final = _header(request_headers, "authorization").partition("Credential=")[2].partition(",")[0].split("/")
    return scope[3] if len(scope) == 5 else None


def rejected_signature_sticks(
    status_code: int, response_headers: Mapping[str, str], request_headers: Mapping[str, str]
) -> bool:
    return (
        status_code == _FORBIDDEN
        and _header(response_headers, _ERROR_TYPE_HEADER).startswith(_INVALID_SIGNATURE)
        and _signing_service(request_headers) in _SERVICES_THAT_KEEP_REJECTING
    )


def _rejected_on_http11(response: httpx.Response) -> bool:
    return rejected_signature_sticks(
        response.status_code, response.headers, response.request.headers
    ) and response.http_version.startswith("HTTP/1.")


class _AsyncReleasedAfter(httpx.AsyncByteStream):
    __slots__ = ("_inner", "_release")

    def __init__(self, inner: httpx.AsyncByteStream, release: Callable[[], None]) -> None:
        self._inner: Final = inner
        self._release: Final = release

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._inner:
            yield chunk

    async def aclose(self) -> None:
        self._release()
        await self._inner.aclose()


def _drop_connection_after_rejected_signature(response: httpx.Response) -> None:
    if not _rejected_on_http11(response):
        return
    network_stream: Final[object] = response.extensions.get("network_stream")
    stream: Final = response.stream
    if isinstance(network_stream, httpcore.NetworkStream) and isinstance(stream, httpx.SyncByteStream):
        shut_down: Final = functools.partial(shut_down_network_stream, network_stream)
        response.stream = ReleasedAfter(stream, shut_down)  # rebind-ok: shut the socket before pooling


async def _adrop_connection_after_rejected_signature(response: httpx.Response) -> None:
    if not _rejected_on_http11(response):
        return
    network_stream: Final[object] = response.extensions.get("network_stream")
    stream: Final = response.stream
    if isinstance(network_stream, httpcore.AsyncNetworkStream) and isinstance(stream, httpx.AsyncByteStream):
        shut_down: Final = functools.partial(shut_down_network_stream, network_stream)
        response.stream = _AsyncReleasedAfter(stream, shut_down)  # rebind-ok: shut the socket before pooling


def _with_response_hook_first(event_hooks: _EventHooks | None, hook: Callable[[httpx.Response], object]) -> _EventHooks:
    hooks: Final = _NO_EVENT_HOOKS if event_hooks is None else event_hooks
    return MappingProxyType({**hooks, "response": [hook, *hooks.get("response", ())]})


def dropping_signature_rejected_connections(event_hooks: _EventHooks | None) -> _EventHooks:
    return _with_response_hook_first(event_hooks, _drop_connection_after_rejected_signature)


def adropping_signature_rejected_connections(event_hooks: _EventHooks | None) -> _EventHooks:
    return _with_response_hook_first(event_hooks, _adrop_connection_after_rejected_signature)
