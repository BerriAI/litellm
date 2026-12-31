"""Behavior pins for ``proxy_server.py`` moderations routes.

Pins (PR2):
    - POST /v1/moderations
    - POST /moderations
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Callable, Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.exceptions import ServiceUnavailableError
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.utils import ProxyLogging
from litellm.types.guardrails import GuardrailEventHooks

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

from .conftest import normalize  # type: ignore[import-not-found]

HAPPY_RESPONSE = {
    "id": "modr-test",
    "model": "text-moderation-stable",
    "results": [
        {
            "flagged": False,
            "categories": {"violence": False},
            "category_scores": {"violence": 0.01},
        }
    ],
}


@pytest.fixture
def patched_moderation(monkeypatch):
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        MagicMock(
            pre_call_hook=AsyncMock(side_effect=lambda **kw: kw["data"]),
            during_call_hook=AsyncMock(side_effect=lambda **kw: kw["data"]),
            post_call_failure_hook=AsyncMock(),
            update_request_status=AsyncMock(),
        ),
    )

    async def _add_data(data, **kwargs):
        return data

    monkeypatch.setattr(proxy_server, "add_litellm_data_to_request", _add_data)

    async def _fake_llm_call():
        return dict(HAPPY_RESPONSE)

    async def _fake_route_request(*args, **kwargs):
        return _fake_llm_call()

    monkeypatch.setattr(proxy_server, "route_request", _fake_route_request)
    yield


@pytest.fixture
def moderation_pipeline_raises(monkeypatch):
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        MagicMock(
            pre_call_hook=AsyncMock(side_effect=lambda **kw: kw["data"]),
            during_call_hook=AsyncMock(side_effect=lambda **kw: kw["data"]),
            post_call_failure_hook=AsyncMock(),
            update_request_status=AsyncMock(),
        ),
    )

    async def _add_data(data, **kwargs):
        return data

    monkeypatch.setattr(proxy_server, "add_litellm_data_to_request", _add_data)

    async def _raise(*args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(proxy_server, "route_request", _raise)
    yield


@pytest.mark.parametrize("path", ["/v1/moderations", "/moderations"])
def test_moderation_happy_path(client, auth_as, patched_moderation, path):
    """Pins ``POST /v1/moderations`` and ``POST /moderations`` (happy)."""
    payload = {"model": "text-moderation-stable", "input": "Sample text"}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "id": "<VOLATILE>",
        "model": "text-moderation-stable",
        "results": [
            {
                "flagged": False,
                "categories": {"violence": False},
                "category_scores": {"violence": 0.01},
            }
        ],
    }


@pytest.mark.parametrize("path", ["/v1/moderations", "/moderations"])
def test_moderation_error(client, auth_as, moderation_pipeline_raises, path):
    """Pins ``POST /v1/moderations`` and ``POST /moderations`` (error)."""
    payload = {"model": "text-moderation-stable", "input": "Sample text"}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 500
    assert len(response.content) > 0


def test_a_provider_rejection_logs_the_moderation_call_type(
    client: TestClient,
    auth_as: Callable[..., contextlib.AbstractContextManager[object]],
    failed_spend_row: Callable[[], tuple[str, str]],
) -> None:
    with auth_as():
        response: Final = client.post("/v1/moderations", json={"model": "omni-moderation", "input": ["one", "two"]})
    assert response.status_code == 400, response.text
    assert failed_spend_row() == ("failure", "amoderation")


class _RejectsBeforeTheCall(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> None:
        rejection: Final = ServiceUnavailableError(message="budget reached", llm_provider="", model="")
        rejection.headers = {"Retry-After": "17", "X-Check": "kept", "Set-Cookie": "session=1", "Content-Length": "1"}
        raise rejection


def test_moderation_keeps_the_safe_headers_of_a_litellm_error_a_callback_raised(
    client: TestClient,
    auth_as: Callable[..., contextlib.AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=MagicMock()))
    monkeypatch.setattr(litellm, "callbacks", [_RejectsBeforeTheCall()])
    with auth_as():
        response: Final = client.post("/v1/moderations", json={"model": "omni-moderation", "input": "hi"})
    assert response.status_code == 503, response.text
    relayed: Final = {name: response.headers.get(name) for name in ("retry-after", "x-check", "set-cookie")}
    assert relayed == {"retry-after": "17", "x-check": "kept", "set-cookie": None}, response.headers
    assert response.headers["content-length"] == str(len(response.content))


class _BlocksADuringCallWord(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="during-block-word", default_on=True, event_hook=GuardrailEventHooks.during_call)

    async def async_moderation_hook(  # pyright: ignore[reportIncompatibleMethodOverride]  # test double takes only what it reads
        self, data: Mapping[str, object], **_: object
    ) -> None:
        if "zebracorn" in str(data.get("input")):
            raise HTTPException(status_code=400, detail={"error": "during-block-word blocked the request"})


@pytest.mark.parametrize(("text", "status_code"), (("a zebracorn sighting", 400), ("a zebra sighting", 200)))
def test_a_during_call_guardrail_decides_whether_a_moderation_is_answered(
    client: TestClient,
    auth_as: Callable[..., contextlib.AbstractContextManager[object]],
    patched_moderation: None,
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    status_code: int,
) -> None:
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=MagicMock()))
    monkeypatch.setattr(litellm, "callbacks", [_BlocksADuringCallWord()])
    try:
        with auth_as():
            response: Final = client.post("/v1/moderations", json={"model": "omni-moderation", "input": text})
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert response.status_code == status_code, response.text
    assert status_code == 200 or "during-block-word blocked the request" in response.text
