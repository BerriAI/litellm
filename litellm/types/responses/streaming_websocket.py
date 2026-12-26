from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, TypeAlias, runtime_checkable

from litellm.types.guardrails import PresidioPerRequestConfig

if TYPE_CHECKING:
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

ResponsesWsQuotaRefund: TypeAlias = Callable[[], Awaitable[None]]


class ResponsesWsFrameQuotaSettlement(Protocol):
    async def __call__(self, input_tokens: int, output_tokens: int) -> None: ...


@dataclass(frozen=True, slots=True)
class ResponsesWsTurnHistory:
    uncached_tokens: int = 0
    tokens_with_cached: int = 0


@dataclass(frozen=True, slots=True)
class ResponsesWsTurnTokenReservation:
    metadata: Mapping[str, object]
    refund: ResponsesWsQuotaRefund


@runtime_checkable
class ResponsesWsTurnTokenReserver(Protocol):
    async def reserve_token_limits_for_turn(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        requested_model: str | None,
        turn: Mapping[str, object],
        history: ResponsesWsTurnHistory,
    ) -> ResponsesWsTurnTokenReservation | None: ...


@runtime_checkable
class ResponsesClientWebSocket(Protocol):
    """Client-facing websocket surface used by the Responses API websocket handlers."""

    async def send_text(self, data: str) -> None: ...

    async def receive_text(self) -> str: ...


class ResponsesBackendWebSocket(Protocol):
    """Upstream provider websocket surface used when proxying a native Responses API socket."""

    async def recv(self, decode: bool = ...) -> str | bytes: ...

    async def send(self, message: str) -> None: ...

    async def close(self) -> None: ...


class PresidioGuardrailCallback(Protocol):
    """
    Duck-typed PII guardrail surface consumed by the Responses API websocket handlers.

    Declared structurally so the SDK does not import from the proxy guardrail package.
    """

    def get_presidio_settings_from_request_data(self, data: dict[str, object]) -> PresidioPerRequestConfig | None: ...

    async def check_pii(
        self,
        text: str,
        output_parse_pii: bool,
        presidio_config: PresidioPerRequestConfig | None,
        request_data: dict[str, object],
        exclude_restored_values: bool = False,
    ) -> str: ...


def _unshaped_turn(
    turn: Mapping[str, object], _connection_timing: Sequence[Mapping[str, object]]
) -> Mapping[str, object]:
    return turn


@dataclass(frozen=True, slots=True)
class ResponsesWebSocketRequestDefaults:
    """Deployment-level request parameters merged into every ``response.create`` frame relayed over a native websocket."""

    fill_missing: Mapping[str, object]
    overrides: Mapping[str, object]
    shape_turn: Callable[[Mapping[str, object], Sequence[Mapping[str, object]]], Mapping[str, object]] = field(
        default=_unshaped_turn
    )

    def merged_into(
        self, request: Mapping[str, object], connection_timing: Sequence[Mapping[str, object]] = ()
    ) -> dict[str, object]:
        return dict(self.shape_turn({**self.fill_missing, **request, **self.overrides}, connection_timing))
