from types import TracebackType
from typing import Final
from unittest.mock import AsyncMock, patch

import pytest

from litellm.realtime_api import main as realtime_main

_KEY: Final = "boson-unit-test"


class _Logging:
    def update_from_kwargs(self, **kwargs: object) -> None:
        return None

    def pre_call(self, **kwargs: object) -> None:
        return None


class _RefusedConnect:
    def __init__(self) -> None:
        self.url: str | None = None
        self.headers: object = None

    def __call__(self, url: str, **kwargs: object) -> "_RefusedConnect":
        self.url = url
        self.headers = kwargs.get("additional_headers")
        return self

    async def __aenter__(self) -> None:
        raise ConnectionRefusedError("the test only inspects the handshake")

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


def _client_websocket(*headers: tuple[bytes, bytes]) -> AsyncMock:
    websocket: Final = AsyncMock()
    websocket.scope = {"headers": list(headers)}
    return websocket


@pytest.mark.asyncio
async def test_realtime_session_connects_to_boson_with_the_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BOSON_API_KEY", _KEY)
    monkeypatch.delenv("BOSON_API_BASE", raising=False)
    connect: Final = _RefusedConnect()

    with patch("websockets.connect", connect):
        await realtime_main._arealtime.__wrapped__(
            model="boson/higgs-realtime-1.5",
            websocket=_client_websocket(),
            litellm_logging_obj=_Logging(),
        )

    assert connect.url == "wss://api.boson.ai/v1/realtime?model=higgs-realtime-1.5"
    assert connect.headers == {"Authorization": f"Bearer {_KEY}"}


@pytest.mark.asyncio
async def test_realtime_session_does_not_forward_the_openai_beta_header(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BOSON_API_KEY", _KEY)
    connect: Final = _RefusedConnect()

    with patch("websockets.connect", connect):
        await realtime_main._arealtime.__wrapped__(
            model="boson/higgs-realtime",
            websocket=_client_websocket((b"openai-beta", b"realtime=v1")),
            litellm_logging_obj=_Logging(),
        )

    assert connect.headers == {"Authorization": f"Bearer {_KEY}"}


@pytest.mark.asyncio
async def test_realtime_session_uses_the_caller_api_base_and_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("BOSON_API_KEY", raising=False)
    connect: Final = _RefusedConnect()

    with patch("websockets.connect", connect):
        await realtime_main._arealtime.__wrapped__(
            model="boson/higgs-realtime-1.5",
            websocket=_client_websocket(),
            litellm_logging_obj=_Logging(),
            api_base="https://boson-gateway.example",
            api_key="caller-key",
        )

    assert connect.url == "wss://boson-gateway.example/v1/realtime?model=higgs-realtime-1.5"
    assert connect.headers == {"Authorization": "Bearer caller-key"}
