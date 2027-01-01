import asyncio
import base64
import json
from collections.abc import AsyncIterator, Iterator, Mapping
from datetime import datetime, timezone
from queue import SimpleQueue
from typing import Final
from uuid import uuid4

import httpx
import pytest
import responses
import respx
from fastapi import Request, Response
from fastapi.testclient import TestClient

import litellm
from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.vertex_ai.interactions_passthrough.id_codec import InteractionIdCodec
from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.hooks.parallel_request_limiter_v3 import ParallelRequestLimiterHook
from litellm.proxy.hooks.parallel_request_limiter_v3_native import native_parallel_request_limiter
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
    _encode_interaction_response,
    _resolve_interactions_input_routing,
    passthrough_endpoint_router,
)
from litellm.proxy.utils import InternalUsageCache
from litellm.types.passthrough_endpoints.pass_through_endpoints import LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY
from litellm.types.utils import CredentialItem

_MODEL: Final = "gemini-omni-1.2-flash"
_SHORT: Final = "/vertex_ai/v1beta1/interactions"
_FULL: Final = "/vertex-ai/v1beta1/projects/placeholder/locations/global/interactions"
_UPSTREAM: Final = "https://aiplatform.googleapis.com/v1beta1/projects/origin/locations/global/interactions"
_RAW: Final = "video-abc"
_TOKEN: Final = uuid4().hex


@pytest.fixture
def proxy(monkeypatch: pytest.MonkeyPatch, httpx_transport: None) -> Iterator[TestClient]:
    monkeypatch.setenv("LITELLM_SALT_KEY", uuid4().hex)
    monkeypatch.setattr(proxy_server, "master_key", None)
    monkeypatch.setitem(proxy_server.general_settings, "vertex_interactions_passthrough_auto_routing", True)
    monkeypatch.setattr(passthrough_endpoint_router, "deployment_key_to_vertex_credentials", {})
    monkeypatch.setattr(passthrough_endpoint_router, "default_vertex_config", None)
    credentials: Final = json.dumps(
        {"type": "authorized_user", "client_id": "example", "client_secret": uuid4().hex, "refresh_token": uuid4().hex}
    )
    origin: Final = {"vertex_project": "origin", "vertex_location": "global", "vertex_credentials": credentials}
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(credential_name="named", credential_info={}, credential_values=origin),
            CredentialItem(
                credential_name="rotating",
                credential_info={},
                credential_values={**origin, "vertex_project": "renew", "vertex_credentials": '{"type":"disabled"}'},
            ),
        ],
    )
    params: Final = {"model": f"vertex_ai/{_MODEL}", "use_in_pass_through": True}
    revoked: Final = {**params, **origin, "vertex_credentials": '{"type":"disabled"}'}
    router: Final = litellm.Router(
        model_list=[
            {"model_name": _MODEL, "litellm_params": {**params, **origin}},
            {
                "model_name": "poll-paused",
                "model_info": {"blocked": True},
                "litellm_params": {**revoked, "vertex_project": "paused"},
            },
            {"model_name": "poll-paused", "litellm_params": {**params, **origin, "vertex_project": "paused"}},
            {
                "model_name": "poll-cooling",
                "model_info": {"id": "cold-poll"},
                "litellm_params": {**revoked, "vertex_project": "cooling"},
            },
            {
                "model_name": "poll-cooling",
                "model_info": {"id": "second-poll"},
                "litellm_params": {**params, **origin, "vertex_project": "cooling"},
            },
            {"model_name": "cooling", "model_info": {"id": "cold"}, "litellm_params": {**params, **origin}},
            {"model_name": "paused", "model_info": {"blocked": True}, "litellm_params": {**params, **origin}},
            {"model_name": "paused", "litellm_params": {**params, **origin, "vertex_project": "other"}},
            {
                "model_name": "mixed",
                "litellm_params": {"model": f"gemini/{_MODEL}", "use_in_pass_through": True, "weight": 1},
            },
            {"model_name": "mixed", "litellm_params": {**params, **origin, "weight": 0}},
            {"model_name": "named-model", "litellm_params": {**params, "litellm_credential_name": "named"}},
            {"model_name": "rotating", "litellm_params": {**params, "litellm_credential_name": "rotating"}},
            {
                "model_name": "owned",
                "model_info": {"team_id": "owner"},
                "litellm_params": {**params, **origin, "vertex_project": "private"},
            },
            {
                "model_name": "other",
                "litellm_params": {**params, **origin, "vertex_project": "other", "vertex_location": "us-central1"},
            },
            {
                "model_name": "shared",
                "litellm_params": {
                    **params,
                    **origin,
                    "model": "vertex_ai/gemini-3.5-flash-lite",
                    "vertex_project": "other",
                    "vertex_location": "us-central1",
                },
            },
            {"model_name": "shared", "litellm_params": {**params, **origin}},
        ]
    )
    router.health().cooldowns.add_deployment_to_cooldown("cold-poll", ValueError("busy"), 429, 600)
    router.health().cooldowns.add_deployment_to_cooldown("cold", ValueError("busy"), 429, 600)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    client: Final = TestClient(proxy_server.app)
    try:
        with responses.RequestsMock(assert_all_requests_are_fired=False) as oauth:
            oauth.post(
                "https://oauth2.googleapis.com/token",
                json={"access_token": _TOKEN, "expires_in": 3600, "token_type": "Bearer"},
            )
            yield client
    finally:
        client.close()
        router.retire()


def _create(proxy: TestClient, upstream: respx.MockRouter, path: str = _SHORT, model: str = _MODEL) -> str:
    route: Final = upstream.post(_UPSTREAM).respond(
        json={"id": _RAW, "status": "completed"}, headers={"x-goog-request-id": "trace"}
    )
    body: Final = {"model": model, "input": "a red balloon"}
    result: Final = proxy.post(path, json=body)
    assert result.status_code == 200, result.text
    assert result.headers["x-goog-request-id"] == "trace"
    assert int(result.headers["content-length"]) == len(result.content)
    assert route.calls.last.request.headers["authorization"] == " ".join(("Bearer", _TOKEN))
    assert json.loads(route.calls.last.request.content) == {"model": _MODEL, "input": "a red balloon"}
    opaque: Final = result.json()["id"]
    assert opaque and opaque != _RAW
    return opaque


@pytest.mark.parametrize("path", [_SHORT, _FULL])
@pytest.mark.parametrize("model", [_MODEL, "named-model"])
def test_create_and_poll_use_the_deployment_credentials(
    proxy: TestClient, respx_mock: respx.MockRouter, path: str, model: str
) -> None:
    opaque: Final = _create(proxy, respx_mock, path, model)
    upstream: Final = respx_mock.get(f"{_UPSTREAM}/{_RAW}").respond(json={"id": _RAW, "status": "completed"})
    result: Final = proxy.get(f"{path}/{opaque}")
    assert result.status_code == 200, result.text
    assert result.json() == {"id": opaque, "status": "completed"}
    assert upstream.calls.last.request.headers["authorization"] == " ".join(("Bearer", _TOKEN))


@pytest.mark.parametrize("path", [_SHORT, _FULL.replace("placeholder", "origin")])
def test_custom_body_routes_by_the_inner_model_and_preserves_query_params(
    proxy: TestClient, respx_mock: respx.MockRouter, path: str
) -> None:
    upstream: Final = respx_mock.post(_UPSTREAM, params={"alt": "json"}).respond(json={"id": _RAW})
    body: Final = {"model": "named-model", "input": "a red balloon"}
    result: Final = proxy.post(path, json={"custom_body": body, "query_params": {"alt": "json"}})
    assert result.status_code == 200, result.text
    assert json.loads(upstream.calls.last.request.content) == {"model": _MODEL, "input": "a red balloon"}
    assert result.json()["id"] != _RAW


class _BudgetRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.groups: Final[SimpleQueue[object]] = SimpleQueue()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        params: Final = as_str_mapping(kwargs.get("litellm_params")) or {}
        metadata: Final = as_str_mapping(params.get("metadata")) or {}
        self.groups.put(metadata.get("model_group"))


@pytest.mark.parametrize("wrapped", [False, True])
def test_alias_is_charged_to_the_requested_group(
    proxy: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, wrapped: bool
) -> None:
    recorder: Final = _BudgetRecorder()
    monkeypatch.setattr(litellm, "_async_success_callback", [recorder])
    monkeypatch.setattr(litellm, "success_callback", [])
    upstream: Final = respx_mock.post(_UPSTREAM).respond(json={"id": _RAW, "status": "completed"})
    body: Final = {"model": "named-model", "input": "a red balloon"}
    result: Final = proxy.post(_SHORT, json={"custom_body": body} if wrapped else body)
    assert result.status_code == 200, result.text
    assert json.loads(upstream.calls.last.request.content)["model"] == _MODEL
    assert recorder.groups.get(timeout=5) == "named-model"


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("limit", ["model_rpm_limit", "model_tpm_limit"])
def test_alias_limit_applies_before_translating_the_vertex_model(
    proxy: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, wrapped: bool, limit: str
) -> None:
    async def authenticate(request: Request, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key=api_key, models=["named-model"], metadata={limit: {"named-model": 1}})

    limiter: Final = ParallelRequestLimiterHook(
        internal_usage_cache=InternalUsageCache(DualCache()),
        time_provider=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    monkeypatch.setitem(proxy_server.proxy_logging_obj.proxy_hook_mapping, "parallel_request_limiter", limiter)
    monkeypatch.setattr(litellm, "callbacks", [native_parallel_request_limiter(limiter)])
    monkeypatch.setattr(proxy_server, "master_key", uuid4().hex)
    monkeypatch.setattr(proxy_server, "user_custom_auth", authenticate)
    upstream: Final = respx_mock.post(_UPSTREAM).respond(json={"id": _RAW, "status": "completed"})
    headers: Final = {"x-litellm-api-key": uuid4().hex}
    config: Final = {} if wrapped else {"generation_config": {"temperature": 0.2, "max_output_tokens": 128}}
    body: Final = {"model": "named-model", "input": "a red balloon", **config}
    first: Final = proxy.post(_SHORT, json={"custom_body": body} if wrapped else body, headers=headers)
    second: Final = proxy.post(_SHORT, json=body if wrapped else {"custom_body": body}, headers=headers)
    assert first.status_code == 200, first.text
    assert second.status_code == 429, second.text
    assert upstream.call_count == 1
    forwarded: Final = json.loads(upstream.calls.last.request.content)
    expected: Final = (
        {"generation_config": {**config.get("generation_config", {}), "max_output_tokens": 1}}
        if limit == "model_tpm_limit"
        else config
    )
    assert forwarded == {"model": _MODEL, "input": "a red balloon", **expected}


class _ChangeModel(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: object, data: Mapping[str, object], call_type: str
    ) -> dict[str, object]:
        return {**data, "model": "unrelated"}


@pytest.mark.parametrize(
    ("allowed", "change_model", "expected"),
    [
        (("named-model",), False, 200),
        ((_MODEL,), False, 403),
        (("named-model",), True, 403),
        (("named-model", "unrelated"), True, 200),
    ],
)
@pytest.mark.parametrize("wrapped", [False, True])
def test_customer_access_uses_the_requested_group_and_rechecks_hook_changes(
    proxy: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    allowed: tuple[str, ...],
    change_model: bool,
    expected: int,
    wrapped: bool,
) -> None:
    async def authenticate(request: Request, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key=api_key, models=["named-model", "unrelated"]).with_customer_model_scopes(
            (allowed,)
        )

    monkeypatch.setattr(proxy_server, "master_key", uuid4().hex)
    monkeypatch.setattr(proxy_server, "user_custom_auth", authenticate)
    if change_model:
        monkeypatch.setattr(litellm, "callbacks", [_ChangeModel()])
    upstream: Final = respx_mock.post(_UPSTREAM).respond(json={"id": _RAW})
    body: Final = {"model": "named-model", "input": "hello"}
    response: Final = proxy.post(
        _SHORT, json={"custom_body": body} if wrapped else body, headers={"x-litellm-api-key": uuid4().hex}
    )
    assert response.status_code == expected, response.text
    if expected == 200:
        assert json.loads(upstream.calls.last.request.content)["model"] == ("unrelated" if change_model else _MODEL)
    else:
        assert not upstream.called


def test_poll_uses_rotated_credentials_for_the_same_project(proxy: TestClient, respx_mock: respx.MockRouter) -> None:
    credentials: Final = CredentialAccessor.get_credential_values("named")
    renewed: Final = CredentialItem(
        credential_name="rotating", credential_info={}, credential_values={**credentials, "vertex_project": "renew"}
    )
    CredentialAccessor.upsert_credentials([renewed])
    collection: Final = _UPSTREAM.replace("/origin/", "/renew/")
    respx_mock.post(collection).respond(json={"id": _RAW})
    create: Final = proxy.post(_SHORT, json={"model": "rotating", "input": "new"})
    assert create.status_code == 200, create.text
    upstream: Final = respx_mock.get(f"{collection}/{_RAW}").respond(json={"id": _RAW})
    poll: Final = proxy.get(f"{_SHORT}/{create.json()['id']}")
    assert poll.status_code == 200, poll.text
    assert poll.json() == create.json()
    assert upstream.calls.last.request.headers["authorization"] == " ".join(("Bearer", _TOKEN))


def test_location_only_default_keeps_caller_credentials_and_signed_origin(
    proxy: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    key: Final = uuid4().hex
    monkeypatch.setattr(proxy_server, "master_key", key)
    passthrough_endpoint_router.set_default_vertex_config({"vertex_location": "us-central1"})
    caller: Final = " ".join(("Bearer", uuid4().hex))
    headers: Final = {"x-litellm-api-key": key, "Authorization": caller}
    path: Final = _FULL.replace("placeholder", "caller")
    upstream: Final = respx_mock.get(f"{_UPSTREAM.replace('/origin/', '/caller/')}/{_RAW}").respond(json={"id": _RAW})
    initial: Final = proxy.get(f"{path}/{_RAW}", headers=headers)
    assert initial.status_code == 200, initial.text
    poll: Final = proxy.get(f"{_SHORT}/{initial.json()['id']}", headers=headers)
    assert poll.status_code == 200, poll.text
    assert poll.json() == initial.json()
    assert upstream.call_count == 2
    assert upstream.calls.last.request.headers["authorization"] == caller
    assert "x-litellm-api-key" not in upstream.calls.last.request.headers


@pytest.mark.parametrize("team_id", ["owner", "another", None])
def test_interaction_credentials_follow_the_authenticated_team(
    proxy: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, team_id: str | None
) -> None:
    async def authenticate(request: Request, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key=api_key, team_id=team_id, models=["owned"])

    secret: Final = uuid4().hex
    monkeypatch.setenv("LITELLM_SALT_KEY", secret)
    monkeypatch.setattr(proxy_server, "master_key", uuid4().hex)
    monkeypatch.setattr(proxy_server, "user_custom_auth", authenticate)
    headers: Final = {"x-litellm-api-key": uuid4().hex}
    collection: Final = _UPSTREAM.replace("/origin/", "/private/")
    create: Final = respx_mock.post(collection).respond(json={"id": _RAW})
    item: Final = respx_mock.get(f"{collection}/{_RAW}").respond(json={"id": _RAW})
    opaque: Final = InteractionIdCodec(secret.encode()).encode("private", "global", _RAW)
    body: Final = {"model": "owned", "input": "hello"}
    first: Final = proxy.post(_SHORT, json=body, headers=headers)
    follow: Final = proxy.post(_SHORT, json={**body, "previous_interaction_id": opaque}, headers=headers)
    poll: Final = proxy.get(f"{_SHORT}/{opaque}", headers=headers)
    if team_id == "owner":
        for response in (first, follow, poll):
            assert response.status_code == 200, response.text
            assert response.json()["id"] == opaque
        assert json.loads(create.calls.last.request.content) == {
            **body,
            "model": _MODEL,
            "previous_interaction_id": _RAW,
        }
        assert item.calls.last.request.headers["authorization"] == " ".join(("Bearer", _TOKEN))
    else:
        assert all(response.status_code == 401 for response in (first, follow, poll))
        assert not respx_mock.calls


@pytest.mark.parametrize(("method", "suffix"), [("POST", "/cancel"), ("POST", ":cancel"), ("DELETE", "")])
def test_item_actions_forward_the_provider_id_and_preserve_the_suffix(
    proxy: TestClient, respx_mock: respx.MockRouter, method: str, suffix: str
) -> None:
    opaque: Final = _create(proxy, respx_mock)
    upstream: Final = respx_mock.request(method, f"{_UPSTREAM}/{_RAW}{suffix}").respond(json={"id": _RAW})
    result: Final = proxy.request(method, f"{_FULL}/{opaque}{suffix}")
    assert result.status_code == 200, result.text
    assert upstream.called
    assert result.json() == {"id": opaque}


@pytest.mark.parametrize("wrapped", [False, True])
def test_continuation_uses_the_previous_project_even_when_the_model_resolves_elsewhere(
    proxy: TestClient, respx_mock: respx.MockRouter, wrapped: bool
) -> None:
    opaque: Final = _create(proxy, respx_mock)
    upstream: Final = respx_mock.post(_UPSTREAM).respond(json={"id": "next"})
    body: Final = {"model": "other", "input": "continue", "previous_interaction_id": opaque}
    result: Final = proxy.post(_FULL, json={"custom_body": body} if wrapped else body)
    assert result.status_code == 200, result.text
    assert json.loads(upstream.calls.last.request.content) == {
        "model": _MODEL,
        "input": "continue",
        "previous_interaction_id": _RAW,
    }
    assert result.json()["id"] not in ("next", opaque)
    respx_mock.get(f"{_UPSTREAM}/next").respond(json={"id": "next", "previous_interaction_id": _RAW})
    current: Final = proxy.get(f"{_SHORT}/{result.json()['id']}")
    assert current.status_code == 200, current.text
    previous: Final = current.json()["previous_interaction_id"]
    assert previous == opaque
    respx_mock.get(f"{_UPSTREAM}/{_RAW}").respond(json={"id": _RAW})
    original: Final = proxy.get(f"{_SHORT}/{previous}")
    assert original.status_code == 200, original.text
    assert original.json()["id"] == opaque


@pytest.mark.parametrize("wrapped", [False, True])
def test_native_continuation_keeps_the_explicit_project_and_location(
    proxy: TestClient, respx_mock: respx.MockRouter, wrapped: bool
) -> None:
    upstream: Final = respx_mock.post(_UPSTREAM).respond(json={"id": "next"})
    body: Final = {"model": "other", "input": "continue", "previous_interaction_id": _RAW}
    result: Final = proxy.post(_FULL.replace("placeholder", "origin"), json={"custom_body": body} if wrapped else body)
    assert result.status_code == 200, result.text
    assert json.loads(upstream.calls.last.request.content) == {
        "model": _MODEL,
        "input": "continue",
        "previous_interaction_id": _RAW,
    }
    respx_mock.get(f"{_UPSTREAM}/next").respond(json={"id": "next"})
    assert proxy.get(f"{_SHORT}/{result.json()['id']}").json() == result.json()


def test_native_continuation_without_an_explicit_project_still_routes_by_model(
    proxy: TestClient, respx_mock: respx.MockRouter
) -> None:
    upstream: Final = respx_mock.post(_UPSTREAM).respond(json={"id": "next"})
    result: Final = proxy.post(_SHORT, json={"model": "named-model", "previous_interaction_id": _RAW})
    assert result.status_code == 200, result.text
    assert json.loads(upstream.calls.last.request.content) == {"model": _MODEL, "previous_interaction_id": _RAW}


@pytest.mark.parametrize("signed", [True, False])
def test_shared_alias_uses_the_model_at_the_original_project(
    proxy: TestClient, respx_mock: respx.MockRouter, signed: bool
) -> None:
    previous: Final = _create(proxy, respx_mock) if signed else _RAW
    path: Final = _FULL if signed else _FULL.replace("placeholder", "origin")
    upstream: Final = respx_mock.post(_UPSTREAM).respond(json={"id": "next"})
    result: Final = proxy.post(path, json={"model": "shared", "previous_interaction_id": previous})
    assert result.status_code == 200, result.text
    assert json.loads(upstream.calls.last.request.content) == {"model": _MODEL, "previous_interaction_id": _RAW}


def test_custom_body_rejects_a_tampered_previous_id_before_forwarding(
    proxy: TestClient, respx_mock: respx.MockRouter
) -> None:
    opaque: Final = _create(proxy, respx_mock)
    respx_mock.reset()
    body: Final = {"model": _MODEL, "previous_interaction_id": opaque + "x"}
    result: Final = proxy.post(_FULL.replace("placeholder", "origin"), json={"custom_body": body})
    assert result.status_code == 400, result.text
    assert not respx_mock.calls


@pytest.mark.parametrize("previous", [True, False])
def test_unsigned_routing_id_is_rejected_before_forwarding(
    proxy: TestClient, respx_mock: respx.MockRouter, previous: bool
) -> None:
    unsigned: Final = (
        base64.urlsafe_b64encode(b"litellm_proxy:vertex_interaction;project,origin;location,global;raw_id,video-abc")
        .decode()
        .rstrip("=")
    )
    result: Final = (
        proxy.post(_SHORT, json={"previous_interaction_id": unsigned})
        if previous
        else proxy.get(f"{_SHORT}/{unsigned}")
    )
    assert result.status_code == 400, result.text
    assert not respx_mock.calls


@pytest.mark.parametrize("previous", [True, False])
def test_changed_signature_is_rejected_for_items_and_continuations(
    proxy: TestClient, respx_mock: respx.MockRouter, previous: bool
) -> None:
    opaque: Final = _create(proxy, respx_mock)
    changed: Final = opaque[:-1] + ("A" if opaque[-1] != "A" else "B")
    respx_mock.reset()
    result: Final = (
        proxy.post(_SHORT, json={"model": _MODEL, "previous_interaction_id": changed})
        if previous
        else proxy.post(f"{_SHORT}/{changed}/cancel")
    )
    assert result.status_code == 400, result.text
    assert not respx_mock.calls


def test_cannot_issue_unsigned_ids_without_a_proxy_secret(
    proxy: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("LITELLM_SALT_KEY")
    result: Final = proxy.post(_SHORT, json={"model": _MODEL})
    assert result.status_code == 503, result.text
    assert not respx_mock.calls


@pytest.mark.parametrize("enabled", [False, "false", None])
def test_disabled_routing_preserves_the_url_and_raw_id_without_a_signing_key(
    proxy: TestClient, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, enabled: str | bool | None
) -> None:
    monkeypatch.delenv("LITELLM_SALT_KEY")
    monkeypatch.setitem(proxy_server.general_settings, "vertex_interactions_passthrough_auto_routing", enabled)
    respx_mock.post(_UPSTREAM).respond(json={"id": _RAW})
    result: Final = proxy.post(_FULL.replace("placeholder", "origin"), json={"model": "other"})
    assert result.status_code == 200, result.text
    assert result.json() == {"id": _RAW}


def test_raw_id_and_unknown_model_still_use_the_url(proxy: TestClient, respx_mock: respx.MockRouter) -> None:
    path: Final = _FULL.replace("placeholder", "origin")
    body: Final = {"model": "unknown", "previous_interaction_id": "raw"}
    upstream: Final = respx_mock.post(_UPSTREAM).respond(json={"id": _RAW})
    result: Final = proxy.post(path, json=body)
    assert result.status_code == 200, result.text
    assert json.loads(upstream.calls.last.request.content) == body
    respx_mock.get(f"{_UPSTREAM}/{_RAW}").respond(json={"id": _RAW})
    assert proxy.get(f"{path}/{_RAW}").json() == result.json()


def test_origin_cannot_fall_back_to_a_different_default_project(
    proxy: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    opaque: Final = _create(proxy, respx_mock)
    other: Final = passthrough_endpoint_router.get_vertex_credentials("other", "us-central1")
    assert other is not None
    monkeypatch.setattr(passthrough_endpoint_router, "default_vertex_config", other)
    monkeypatch.setattr(passthrough_endpoint_router, "deployment_key_to_vertex_credentials", {})
    monkeypatch.setattr(proxy_server, "llm_router", None)
    respx_mock.reset()
    result: Final = proxy.get(f"{_SHORT}/{opaque}")
    assert result.status_code == 400, result.text
    assert not respx_mock.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b"not-json", b"[]"])
async def test_unreadable_or_non_object_create_does_not_override_the_request(body: bytes) -> None:
    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": body, "more_body": False}

    request: Final = Request({"type": "http", "method": "POST"}, receive)
    route: Final = await _resolve_interactions_input_routing(
        _FULL, request, "placeholder", "global", None, "call", InteractionIdCodec(uuid4().bytes)
    )
    assert (route.endpoint, route.project, route.location) == (_FULL, "placeholder", "global")
    assert not hasattr(request.state, LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY)
    assert await request.body() == body


@pytest.mark.parametrize("body", [b"data: done\n\n", b"[]", b'{"status":"cancelled"}'])
def test_responses_without_an_interaction_id_pass_through_unchanged(body: bytes) -> None:
    response: Final = Response(content=body)
    assert _encode_interaction_response(response, InteractionIdCodec(uuid4().bytes), "origin", "global") is response


def test_streaming_create_forwards_the_event_stream_without_rewriting_ids(
    proxy: TestClient, respx_mock: respx.MockRouter
) -> None:
    events: Final = b'data: {"id":"video-abc"}\n\ndata: [DONE]\n\n'
    upstream: Final = respx_mock.post(_UPSTREAM).respond(content=events, headers={"content-type": "text/event-stream"})
    result: Final = proxy.post(_SHORT, json={"model": _MODEL, "stream": True})
    assert result.status_code == 200, result.text
    assert json.loads(upstream.calls.last.request.content)["stream"] is True
    assert result.content == events


@pytest.mark.asyncio
@pytest.mark.parametrize("continuation", [False, True])
@pytest.mark.parametrize(
    ("group", "model", "requested"),
    [("stream-group", f"vertex_ai/{_MODEL}", "alias"), ("vertex_ai/*", "vertex_ai/*", f"vertex_ai/{_MODEL}")],
)
async def test_streaming_interaction_keeps_its_deployment_busy_until_the_stream_ends(
    proxy: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    continuation: bool,
    group: str,
    model: str,
    requested: str,
) -> None:
    deployments: Final = ("first", "second")
    router: Final = litellm.Router(
        routing_strategy="least-busy",
        model_group_alias={"alias": group},
        model_list=[
            {
                "model_name": group,
                "model_info": {"id": deployment},
                "litellm_params": {
                    "model": model,
                    "litellm_credential_name": "named",
                    "use_in_pass_through": True,
                },
            }
            for deployment in deployments
        ],
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "_async_success_callback", list(litellm.callbacks))
    secret: Final = uuid4().hex
    monkeypatch.setenv("LITELLM_SALT_KEY", secret)
    previous: Final = InteractionIdCodec(secret.encode()).encode("origin", "global", _RAW)
    opened: Final = asyncio.Event()
    release: Final = asyncio.Event()
    during_second: Final[set[str]] = set()

    async def stream(first: bool) -> AsyncIterator[bytes]:
        yield b'data: {"id":"first-event"}\n\n'
        if first:
            opened.set()
            await release.wait()
        else:
            during_second.update(active())
        yield b"data: [DONE]\n\n"

    def active() -> set[str]:
        return {d for d in deployments if router.health().store.get_cache(f"{group}_request_count:{d}")}

    respx_mock.post(_UPSTREAM).mock(
        side_effect=[
            httpx.Response(200, content=stream(first), headers={"content-type": "text/event-stream"})
            for first in (True, False)
        ]
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://test"
        ) as client:
            body: Final = {"model": requested, "stream": True}
            first: Final = {**body, "previous_interaction_id": previous} if continuation else body
            request: Final = asyncio.create_task(client.post(_SHORT, json=first))
            try:
                await asyncio.wait_for(opened.wait(), timeout=5)
                busy: Final = active()
                assert len(busy) == 1
                second: Final = await client.post(_SHORT, json=body)
                assert second.status_code == 200
                assert during_second == set(deployments)
                await GLOBAL_LOGGING_WORKER.flush()
                assert active() == busy
            finally:
                release.set()
                response: Final = await request
            assert response.status_code == 200
            assert response.content.endswith(b"data: [DONE]\n\n")
            await GLOBAL_LOGGING_WORKER.flush()
            assert not active()
    finally:
        router.retire()


def test_same_model_continuation_stays_at_origin_after_the_named_credential_changes(
    proxy: TestClient, respx_mock: respx.MockRouter
) -> None:
    opaque: Final = _create(proxy, respx_mock, model="named-model")
    credentials: Final = CredentialAccessor.get_credential_values("named")
    changed: Final = CredentialItem(
        credential_name="named",
        credential_info={},
        credential_values={**credentials, "vertex_project": "moved", "vertex_location": "us-central1"},
    )
    CredentialAccessor.upsert_credentials([changed])
    regional: Final = (
        "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/moved/locations/us-central1/interactions"
    )
    create: Final = respx_mock.post(regional).respond(json={"id": "new-id"})
    fresh: Final = proxy.post(_SHORT, json={"model": "named-model", "input": "new"})
    assert fresh.status_code == 200, fresh.text
    assert json.loads(create.calls.last.request.content) == {"model": _MODEL, "input": "new"}
    assert create.calls.last.request.headers["authorization"] == " ".join(("Bearer", _TOKEN))
    respx_mock.get(f"{regional}/new-id").respond(json={"id": "new-id"})
    poll: Final = proxy.get(f"{_SHORT}/{fresh.json()['id']}")
    assert poll.status_code == 200, poll.text
    assert poll.json() == fresh.json()

    result: Final = proxy.post(_SHORT, json={"model": "named-model", "previous_interaction_id": opaque})
    assert result.status_code == 200, result.text
    request: Final = respx_mock.calls.last.request
    assert request.url == _UPSTREAM
    assert json.loads(request.content) == {"model": _MODEL, "previous_interaction_id": _RAW}


@pytest.mark.parametrize(("model", "continued"), [("cooling", False), ("cooling", True), ("paused", True)])
def test_unavailable_vertex_deployment_is_not_forwarded(
    proxy: TestClient, respx_mock: respx.MockRouter, model: str, continued: bool
) -> None:
    previous: Final = {"previous_interaction_id": _create(proxy, respx_mock)} if continued else {}
    respx_mock.reset()
    respx_mock.post(_UPSTREAM).respond(json={"id": "next"})
    result: Final = proxy.post(_SHORT, json={"model": model, **previous})
    assert result.status_code == 429, result.text
    if model == "cooling":
        assert 0 < int(result.headers["retry-after"]) <= 600
    assert not respx_mock.calls


def test_mixed_group_selects_only_vertex(proxy: TestClient, respx_mock: respx.MockRouter) -> None:
    _create(proxy, respx_mock, model="mixed")


@pytest.mark.parametrize("project", ["paused", "cooling"])
def test_poll_skips_unavailable_credentials_at_the_same_origin(
    proxy: TestClient, respx_mock: respx.MockRouter, project: str
) -> None:
    collection: Final = _UPSTREAM.replace("/origin/", f"/{project}/")
    respx_mock.post(collection).respond(json={"id": _RAW})
    create: Final = proxy.post(_SHORT, json={"model": f"poll-{project}", "input": "new"})
    assert create.status_code == 200, create.text
    upstream: Final = respx_mock.get(f"{collection}/{_RAW}").respond(json={"id": _RAW})
    poll: Final = proxy.get(f"{_SHORT}/{create.json()['id']}")
    assert poll.status_code == 200, poll.text
    assert poll.json() == create.json()
    assert upstream.calls.last.request.headers["authorization"] == " ".join(("Bearer", _TOKEN))


@pytest.mark.parametrize(("method", "suffix"), [("GET", ""), ("POST", "/cancel"), ("POST", ":cancel"), ("DELETE", "")])
@pytest.mark.parametrize(("project", "location"), [(None, None), ("different", "global"), ("cooling", "us-central1")])
def test_item_cooldown_preserves_retry_and_caller_credentials(
    project: str | None,
    location: str | None,
    proxy: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    suffix: str,
) -> None:
    collection: Final = _UPSTREAM.replace("/origin/", "/cooling/")
    respx_mock.post(collection).respond(json={"id": _RAW})
    created: Final = proxy.post(_SHORT, json={"model": "poll-cooling", "input": "new"})
    assert created.status_code == 200, created.text
    router: Final = proxy_server.llm_router
    assert router is not None
    router.health().cooldowns.add_deployment_to_cooldown("second-poll", ValueError("busy"), 429, 120)
    key: Final = uuid4().hex
    monkeypatch.setattr(proxy_server, "master_key", key)
    path: Final = f"{_SHORT}/{created.json()['id']}{suffix}"
    upstream: Final = respx_mock.request(method, f"{collection}/{_RAW}{suffix}").respond(json={"id": _RAW})
    if project:
        passthrough_endpoint_router.set_default_vertex_config({"vertex_project": project, "vertex_location": location})
    denied: Final = proxy.request(method, path, headers={"Authorization": "Bearer " + key})
    assert denied.status_code == 429, denied.text
    assert 0 < int(denied.headers["retry-after"]) <= 120
    assert not upstream.called
    caller: Final = "Bearer " + uuid4().hex
    result: Final = proxy.request(method, path, headers={"x-litellm-api-key": key, "Authorization": caller})
    assert result.status_code == 200, result.text
    assert upstream.calls.last.request.headers["authorization"] == caller
