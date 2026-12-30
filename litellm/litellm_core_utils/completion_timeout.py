"""Completion HTTP timeout resolution (kept out of ``main.py`` to limit import cycles)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import partial
from types import MappingProxyType
from typing import Final

import httpx
from openai import Timeout as SDKTimeout
from typing_extensions import assert_never

from litellm.constants import COMPLETION_HTTP_FALLBACK_SECONDS, DEFAULT_A2A_AGENT_TIMEOUT
from litellm.types.utils import LlmProviders


class StreamKind(Enum):
    NOT_STREAMED = "not_streamed"
    LIVE = "live"
    FAKED = "faked"


@dataclass(frozen=True, slots=True)
class RequestDeadlineSource:
    deadline: object
    set_by_request: bool


def request_set_applied_deadline(
    sources: Sequence[RequestDeadlineSource], applied: float | httpx.Timeout
) -> bool | None:
    """Whether the request set the deadline the call applied, or None when no source is that deadline.

    An unset deadline stands for the configured fallback, so it is matched only when no set one is.
    """
    matching: Final = tuple(source for source in sources if _is_limit(source.deadline, applied))
    candidates: Final = matching or tuple(source for source in sources if source.deadline is None)
    return all(source.set_by_request for source in candidates) if candidates else None


def _is_limit(deadline: object, applied: float | httpx.Timeout) -> bool:
    return deadline is not None and comparable_deadline(deadline) == applied


def comparable_deadline(deadline: object) -> object:
    try:
        return CompletionTimeout.as_limit(deadline)
    except (TypeError, ValueError):
        return deadline


def same_deadline(first: object, second: object) -> bool:
    return comparable_deadline(first) == comparable_deadline(second)


class CompletionTimeout:
    """Resolves HTTP timeout for ``completion()`` from model vs global settings."""

    @staticmethod
    def normalize(timeout: httpx.Timeout | SDKTimeout) -> httpx.Timeout:
        if isinstance(timeout, httpx.Timeout):  # pyright: ignore[reportUnnecessaryIsInstance]  # SDK 2 aliases both classes.
            return timeout
        return httpx.Timeout(connect=timeout.connect, read=timeout.read, write=timeout.write, pool=timeout.pool)

    @staticmethod
    def _fallback_when_no_explicit_timeout(
        global_timeout: float | str | None,
        custom_llm_provider: str,
    ) -> float:
        """
        Used when ``model_timeout`` and kwargs timeouts are all unset.

        ``global_timeout`` is the explicitly-configured ``litellm.request_timeout``
        (numeric / string) or ``None`` when it was never set. Any explicit value
        (including ``6000``) is honored. ``None`` falls back to
        :data:`~litellm.constants.DEFAULT_A2A_AGENT_TIMEOUT` for an A2A agent, the same
        default the native A2A route uses, and to
        :data:`~litellm.constants.COMPLETION_HTTP_FALLBACK_SECONDS` for every other provider.
        """
        if global_timeout is not None:
            return float(global_timeout)
        if custom_llm_provider == LlmProviders.A2A.value:
            return DEFAULT_A2A_AGENT_TIMEOUT
        return COMPLETION_HTTP_FALLBACK_SECONDS

    @staticmethod
    def _longer_limit(first: float | None, second: float | None) -> float | None:
        return None if first is None or second is None else max(first, second)

    @staticmethod
    def _shorter_limit(first: float | None, second: float | None) -> float | None:
        return min((limit for limit in (first, second) if limit is not None), default=None)

    @staticmethod
    def _longer(first: float | httpx.Timeout, second: float | httpx.Timeout) -> float | httpx.Timeout:
        if not isinstance(first, httpx.Timeout) and not isinstance(second, httpx.Timeout):
            return max(first, second)
        first_limits: Final = httpx.Timeout(first)
        second_limits: Final = httpx.Timeout(second)
        longer: Final = CompletionTimeout._longer_limit
        return httpx.Timeout(
            connect=longer(first_limits.connect, second_limits.connect),
            read=longer(first_limits.read, second_limits.read),
            write=longer(first_limits.write, second_limits.write),
            pool=longer(first_limits.pool, second_limits.pool),
        )

    @staticmethod
    def for_stream(
        stream_kind: StreamKind, request_timeout: float | httpx.Timeout, stream_timeout: float | httpx.Timeout | None
    ) -> float | httpx.Timeout:
        """
        ``stream_timeout`` bounds each read of a live stream, so it replaces the request timeout there. A fake
        stream is one non-streaming request whose first byte arrives when generation ends, so it takes the longer
        of each limit and never fails sooner than the same call would with either one alone.
        """
        if stream_timeout is None:
            return request_timeout
        match stream_kind:
            case StreamKind.NOT_STREAMED:
                return request_timeout
            case StreamKind.LIVE:
                return stream_timeout
            case StreamKind.FAKED:
                return CompletionTimeout._longer(request_timeout, stream_timeout)
            case _:
                assert_never(stream_kind)

    @staticmethod
    def as_limit(timeout: object) -> float | httpx.Timeout:
        if isinstance(timeout, (httpx.Timeout, SDKTimeout)):
            return CompletionTimeout.normalize(timeout)
        if isinstance(timeout, (float, int, str)):
            return float(timeout)
        raise TypeError(f"timeout must be a number or an httpx.Timeout, got {type(timeout).__name__}")

    @staticmethod
    def stream_request_kwargs(non_stream_timeout: object, stream_timeout: object) -> Mapping[str, object]:
        if stream_timeout is None:
            return MappingProxyType({"timeout": non_stream_timeout})
        return MappingProxyType(
            {
                "timeout": None
                if non_stream_timeout is None
                else CompletionTimeout.for_stream(
                    StreamKind.FAKED,
                    CompletionTimeout.as_limit(non_stream_timeout),
                    CompletionTimeout.as_limit(stream_timeout),
                ),
                "stream_timeout": stream_timeout,
            }
        )

    @staticmethod
    def _coerce(
        timeout: object, custom_llm_provider: str, supports_httpx_timeout: Callable[[str], bool]
    ) -> float | httpx.Timeout:
        limit: Final = CompletionTimeout.as_limit(timeout)
        if not isinstance(limit, httpx.Timeout) or supports_httpx_timeout(custom_llm_provider):
            return limit
        return float(limit.read) if limit.read is not None else COMPLETION_HTTP_FALLBACK_SECONDS

    @staticmethod
    def resolve(
        model_timeout: float | str | httpx.Timeout | SDKTimeout | None,
        kwargs: Mapping[str, object],
        custom_llm_provider: str,
        *,
        global_timeout: float | str | None,
        supports_httpx_timeout: Callable[[str], bool],
        stream_kind: StreamKind,
        transport: bool = False,
    ) -> float | httpx.Timeout:
        """
        Request timeout resolution order (first non-None wins):

        1. ``model_timeout`` (call argument / merged ``litellm_params``)
        2. ``kwargs["timeout"]``
        3. ``kwargs["request_timeout"]``
        4. ``global_timeout`` (the explicitly-configured ``litellm.request_timeout``),
           or, when nothing was configured, ``DEFAULT_A2A_AGENT_TIMEOUT`` for an A2A agent and 600
           for every other provider.

        A stream then applies ``kwargs["stream_timeout"]`` per :meth:`for_stream`.
        Coerce :class:`httpx.Timeout` when the provider does not support it.

        ``transport`` asks for the limits the HTTP client gets. They differ only where an A2A agent's own default
        applies: it lets the agent stay silent between reads for longer, while connecting, writing, and waiting
        for a pooled connection keep the limits every other provider gets.
        """
        resolve_with: Final = partial(
            CompletionTimeout._resolve,
            model_timeout,
            kwargs,
            custom_llm_provider,
            supports_httpx_timeout=supports_httpx_timeout,
            stream_kind=stream_kind,
        )
        fallback: Final = CompletionTimeout._fallback_when_no_explicit_timeout
        timeout: Final = resolve_with(fallback=fallback(global_timeout, custom_llm_provider))
        any_provider_timeout: Final = resolve_with(fallback=fallback(global_timeout, ""))
        if not transport or timeout == any_provider_timeout:
            return timeout
        agent_limits: Final = httpx.Timeout(timeout)
        limits: Final = httpx.Timeout(any_provider_timeout)
        shorter: Final = CompletionTimeout._shorter_limit
        return httpx.Timeout(
            connect=shorter(agent_limits.connect, limits.connect),
            read=agent_limits.read,
            write=shorter(agent_limits.write, limits.write),
            pool=shorter(agent_limits.pool, limits.pool),
        )

    @staticmethod
    def _resolve(
        model_timeout: float | str | httpx.Timeout | SDKTimeout | None,
        kwargs: Mapping[str, object],
        custom_llm_provider: str,
        *,
        fallback: float,
        supports_httpx_timeout: Callable[[str], bool],
        stream_kind: StreamKind,
    ) -> float | httpx.Timeout:
        coerce: Final = partial(
            CompletionTimeout._coerce,
            custom_llm_provider=custom_llm_provider,
            supports_httpx_timeout=supports_httpx_timeout,
        )
        non_stream_candidates: Final = (model_timeout, kwargs.get("timeout"), kwargs.get("request_timeout"))
        explicit: Final = next((candidate for candidate in non_stream_candidates if candidate is not None), None)
        request_timeout: Final = coerce(explicit if explicit is not None else fallback)
        stream_timeout: Final = None if stream_kind is StreamKind.NOT_STREAMED else kwargs.get("stream_timeout")
        return CompletionTimeout.for_stream(
            stream_kind, request_timeout, None if stream_timeout is None else coerce(stream_timeout)
        )
