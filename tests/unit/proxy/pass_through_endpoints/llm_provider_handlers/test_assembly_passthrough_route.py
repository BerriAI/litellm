import asyncio
import json
from collections.abc import Mapping
from datetime import datetime
from typing import Final, cast

import httpx
import pytest
import respx
from fastapi import Request, Response
from starlette.types import Message

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import assemblyai_proxy_route
from litellm.types.router import DeploymentTypedDict
from litellm.types.utils import StandardLoggingPayload

_KEY: Final = "synthetic-assemblyai-key"
_UPSTREAM: Final = "https://api.assemblyai.com/v2/transcript"
_EU_UPSTREAM: Final = "https://api.eu.assemblyai.com/v2/transcript"
_AUDIO_URL: Final = "https://assembly.ai/wildfires.mp3"


def _is_transcript_log(payload: StandardLoggingPayload, transcript_id: str) -> bool:
    response: Final = payload["response"]
    return isinstance(response, dict) and response.get("id") == transcript_id


class _SuccessRecorder(CustomLogger):
    def __init__(self, transcript_id: str, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__()
        self.transcript_id: Final = transcript_id
        self.loop: Final = loop
        self.logged: Final = asyncio.Event()
        self.payloads: tuple[StandardLoggingPayload, ...] = ()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        payload: Final = cast(StandardLoggingPayload, kwargs["standard_logging_object"])
        self.payloads = (*self.payloads, payload)
        if _is_transcript_log(payload, self.transcript_id):
            self.loop.call_soon_threadsafe(self.logged.set)


def _request(method: str, path: str, body: bytes = b"", root_path: str = "", host: str = "testserver") -> Request:
    scope: Final = {
        "type": "http",
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": root_path,
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"host", host.encode())],
        "client": ("127.0.0.1", 51234),
        "server": ("proxy.local", 4000),
        "state": {},
    }

    async def receive() -> Message:
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(scope, receive)


def _install_recorder(monkeypatch: pytest.MonkeyPatch, transcript_id: str) -> _SuccessRecorder:
    recorder: Final = _SuccessRecorder(transcript_id, asyncio.get_running_loop())
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", _KEY)
    monkeypatch.setattr(litellm, "_async_success_callback", [recorder])
    monkeypatch.setattr(litellm, "success_callback", [])
    return recorder


async def _wait_for_success_log(recorder: _SuccessRecorder) -> StandardLoggingPayload:
    await asyncio.wait_for(recorder.logged.wait(), 30)
    logged: Final = tuple(
        payload for payload in recorder.payloads if _is_transcript_log(payload, recorder.transcript_id)
    )
    assert len(logged) == 1, f"AssemblyAI success log for {recorder.transcript_id} emitted {len(logged)} times"
    return logged[0]


@pytest.mark.asyncio
async def test_assemblyai_transcribe_create_poll_delete(
    respx_mock: respx.MockRouter, httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder: Final = _install_recorder(monkeypatch, "tr_1")
    create_route: Final = respx_mock.post(_UPSTREAM).mock(
        return_value=httpx.Response(200, json={"id": "tr_1", "status": "queued", "audio_url": _AUDIO_URL})
    )
    poll_route: Final = respx_mock.get(f"{_UPSTREAM}/tr_1").mock(
        return_value=httpx.Response(200, json={"id": "tr_1", "status": "completed", "text": "fires near town"})
    )
    delete_route: Final = respx_mock.delete(f"{_UPSTREAM}/tr_1").mock(
        return_value=httpx.Response(200, json={"id": "tr_1", "status": "deleted"})
    )
    admin: Final = UserAPIKeyAuth(api_key="sk-master", user_role=LitellmUserRoles.PROXY_ADMIN)
    create_body: Final = {"audio_url": _AUDIO_URL, "speech_models": ["universal-2"]}

    create: Final = await assemblyai_proxy_route(
        endpoint="v2/transcript",
        request=_request("POST", "/assemblyai/v2/transcript", json.dumps(create_body).encode()),
        fastapi_response=Response(),
        user_api_key_dict=admin,
    )
    await _wait_for_success_log(recorder)
    poll: Final = await assemblyai_proxy_route(
        endpoint="v2/transcript/tr_1",
        request=_request("GET", "/assemblyai/v2/transcript/tr_1"),
        fastapi_response=Response(),
        user_api_key_dict=admin,
    )
    delete: Final = await assemblyai_proxy_route(
        endpoint="v2/transcript/tr_1",
        request=_request("DELETE", "/assemblyai/v2/transcript/tr_1"),
        fastapi_response=Response(),
        user_api_key_dict=admin,
    )

    assert isinstance(create, Response) and isinstance(poll, Response) and isinstance(delete, Response)
    assert create.status_code == 200
    assert json.loads(create.body)["id"] == "tr_1"
    assert poll.status_code == 200
    assert json.loads(poll.body)["status"] == "completed"
    assert delete.status_code == 200
    assert json.loads(delete.body)["status"] == "deleted"
    assert create_route.call_count == 1
    assert json.loads(create_route.calls[0].request.content) == create_body
    assert delete_route.call_count == 1
    client_poll: Final = poll_route.calls[-1].request
    assert client_poll.headers["authorization"] == _KEY
    assert create_route.calls[0].request.headers["authorization"] == _KEY
    assert delete_route.calls[0].request.headers["authorization"] == _KEY


@pytest.mark.asyncio
async def test_assemblyai_transcribe_with_non_admin_key_logs_key_identity(
    respx_mock: respx.MockRouter, httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder: Final = _install_recorder(monkeypatch, "tr_9")
    create_route: Final = respx_mock.post(_UPSTREAM).mock(
        return_value=httpx.Response(200, json={"id": "tr_9", "status": "queued", "audio_url": _AUDIO_URL})
    )
    respx_mock.get(f"{_UPSTREAM}/tr_9").mock(
        return_value=httpx.Response(200, json={"id": "tr_9", "status": "completed", "text": "fires near town"})
    )
    non_admin: Final = UserAPIKeyAuth(
        api_key="hashed-non-admin-key",
        token="hashed-non-admin-key",
        user_id="non-admin-user",
        team_id="non-admin-team",
        user_role=LitellmUserRoles.INTERNAL_USER,
    )

    response: Final = await assemblyai_proxy_route(
        endpoint="v2/transcript",
        request=_request("POST", "/assemblyai/v2/transcript", json.dumps({"audio_url": _AUDIO_URL}).encode()),
        fastapi_response=Response(),
        user_api_key_dict=non_admin,
    )
    logged: Final = await _wait_for_success_log(recorder)

    assert isinstance(response, Response)
    assert response.status_code == 200, response.body
    assert create_route.call_count == 1
    assert create_route.calls[0].request.headers["authorization"] == _KEY
    assert logged["metadata"]["user_api_key_hash"] == "hashed-non-admin-key"
    assert logged["metadata"]["user_api_key_user_id"] == "non-admin-user"
    assert logged["metadata"]["user_api_key_team_id"] == "non-admin-team"
    assert logged["custom_llm_provider"] == "assemblyai"


@pytest.mark.parametrize("root_path", ["", "/litellm"])
@pytest.mark.asyncio
async def test_assemblyai_eu_route_creates_and_logs_the_transcript_on_the_eu_host(
    respx_mock: respx.MockRouter, httpx_transport: None, monkeypatch: pytest.MonkeyPatch, root_path: str
) -> None:
    recorder: Final = _install_recorder(monkeypatch, "tr_eu")
    create_route: Final = respx_mock.post(_EU_UPSTREAM).mock(
        return_value=httpx.Response(200, json={"id": "tr_eu", "status": "queued", "audio_url": _AUDIO_URL})
    )
    poll_route: Final = respx_mock.get(f"{_EU_UPSTREAM}/tr_eu").mock(
        return_value=httpx.Response(200, json={"id": "tr_eu", "status": "completed", "text": "fires near town"})
    )

    response: Final = await assemblyai_proxy_route(
        endpoint="v2/transcript",
        request=_request(
            "POST",
            f"{root_path}/eu.assemblyai/v2/transcript",
            json.dumps({"audio_url": _AUDIO_URL}).encode(),
            root_path,
        ),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-master", user_role=LitellmUserRoles.PROXY_ADMIN),
    )
    logged: Final = await _wait_for_success_log(recorder)

    assert isinstance(response, Response)
    assert response.status_code == 200, response.body
    assert create_route.call_count == 1
    assert poll_route.call_count == 1
    logged_response: Final = logged["response"]
    assert isinstance(logged_response, dict)
    assert logged_response["status"] == "completed"


def _regional_deployment(region: str, api_base: str) -> DeploymentTypedDict:
    return {
        "model_name": f"assemblyai-{region}",
        "litellm_params": {
            "model": "assemblyai/best",
            "api_key": f"{region}-key",
            "api_base": api_base,
            "use_in_pass_through": True,
        },
    }


@pytest.mark.parametrize(
    ("host", "prefix", "endpoint", "upstream_host", "expected_key"),
    [
        ("testserver", "/assemblyai/", "v2/transcript/eu.assemblyai", "https://api.assemblyai.com", "us-key"),
        ("testserver", "/eu.assemblyai/", "v2/transcript/tr_1", "https://api.eu.assemblyai.com", "eu-key"),
        ("eu.assemblyai.com", "/assemblyai/", "v2/transcript/tr_1", "https://api.eu.assemblyai.com", "eu-key"),
    ],
)
@pytest.mark.asyncio
async def test_assemblyai_route_sends_each_region_its_own_credentials(
    respx_mock: respx.MockRouter,
    httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
    host: str,
    prefix: str,
    endpoint: str,
    upstream_host: str,
    expected_key: str,
) -> None:
    router: Final = litellm.Router(
        model_list=[
            _regional_deployment("us", "https://api.assemblyai.com"),
            _regional_deployment("eu", "https://api.eu.assemblyai.com"),
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    upstream_route: Final = respx_mock.get(f"{upstream_host}/{endpoint}").mock(
        return_value=httpx.Response(200, json={"id": "tr_1"})
    )

    response: Final = await assemblyai_proxy_route(
        endpoint=endpoint,
        request=_request("GET", f"{prefix}{endpoint}", host=host),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-master", user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    assert isinstance(response, Response)
    assert response.status_code == 200, response.body
    assert upstream_route.call_count == 1
    assert upstream_route.calls[0].request.headers["authorization"] == expected_key
