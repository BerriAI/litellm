from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Mapping
from typing import Final
from urllib.parse import urlsplit

import httpx
import openai
import pytest
from integration._support.client import Gateway, Scenario
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.shares_worker_state

_MODEL: Final = "gpt-5"
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_UPLOAD_ROUTES: Final = ("/v1/files", "/openai/v1/files")
_UNMANAGED_DETAIL: Final = (
    "Forbidden. This response id was not issued by this proxy, so the proxy cannot tell who owns it. "
    "To let keys address responses this proxy did not issue, set "
    "general_settings::allow_unmanaged_response_ids to True in the config.yaml file."
)
_OTHER_USER_DETAIL: Final = (
    "Forbidden. The response id is not associated with the user, who this key belongs to. To disable this "
    "security feature, set general_settings::disable_responses_id_security to True in the config.yaml file."
)
_ID_LOCATIONS: Final = (
    pytest.param(lambda response_id: {"previous_response_id": response_id}, id="previous_response_id"),
    pytest.param(
        lambda response_id: {"prompt_cache_options": {"comparison_response_id": response_id}},
        id="comparison_response_id",
    ),
)


def _response(identity: str) -> bytes:
    return json.dumps(
        {
            "id": identity,
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": _MODEL,
            "output": [],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
        }
    ).encode()


def _uploaded_file() -> bytes:
    return json.dumps(
        {
            "id": f"file-{uuid.uuid4().hex}",
            "object": "file",
            "bytes": 128,
            "created_at": 1700000000,
            "filename": "batch.jsonl",
            "purpose": "batch",
            "status": "processed",
        }
    ).encode()


def _provider(raw_response_id: str) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        path: Final = urlsplit(request.target).path
        if path == "/v1/models":
            return Reply(
                body=json.dumps(
                    {"object": "list", "data": [{"id": _MODEL, "object": "model", "created": 1, "owned_by": "openai"}]}
                ).encode()
            )
        if (request.method, path) == ("POST", "/v1/files"):
            return Reply(body=_uploaded_file())
        assert (request.method, path) == ("POST", "/v1/responses"), request.target
        return Reply(body=_response(raw_response_id))

    return respond


def _uploads(wire: Wire) -> tuple[Request, ...]:
    return tuple(
        request for request in wire.drain() if (request.method, urlsplit(request.target).path) == ("POST", "/v1/files")
    )


def _batch_file(model: str, located: Mapping[str, JsonValue], url: str = "/v1/responses") -> bytes:
    lines: Final = (
        {"custom_id": "plain", "method": "POST", "url": url, "body": {"model": model, "input": "hi"}},
        {
            "custom_id": "follow-up",
            "method": "POST",
            "url": url,
            "body": {"model": model, "input": "What did I tell you earlier?", **located},
        },
    )
    return b"\n".join(json.dumps(line).encode() for line in lines) + b"\n"


def _upload(gateway: Gateway, route: str, key: str, model: str, content: bytes) -> httpx.Response:
    return gateway.request_multipart(
        route,
        {"purpose": "batch", "model": model},
        {"file": ("batch.jsonl", content, "application/jsonl")},
        key=key,
    )


def _assert_refused(response: httpx.Response, detail: str) -> None:
    assert response.status_code == 403, response.text
    message: Final = _JSON_OBJECT.validate_python(response.json()["error"])["message"]
    assert isinstance(message, str), response.text
    assert "line 2" in message, response.text
    assert detail in message, response.text
    assert "The file was not forwarded to the provider." in message, response.text


def _member_key(scenario: Scenario, team: str, model: str) -> str:
    return scenario.key(team_id=team, user_id=scenario.member(team), models=[model])


def _issued_response_id(gateway: Gateway, key: str, model: str) -> str:
    with openai.OpenAI(base_url=f"{gateway.client.base_url}/v1", api_key=key, max_retries=0) as client:
        return client.responses.create(model=model, input="Remember the word PAPAYA.").id


@pytest.mark.parametrize("route", _UPLOAD_ROUTES)
@pytest.mark.parametrize("located", _ID_LOCATIONS)
def test_regression_batch_line_naming_an_unissued_response_id_never_reaches_the_provider(
    gateway: Gateway, route: str, located: Callable[[str], Mapping[str, JsonValue]]
) -> None:
    with wire_server(_provider("resp_unused")) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(api_base=f"{wire.url}/v1")
        key: Final = _member_key(scenario, scenario.team(models=[model]), model)

        refused: Final = _upload(
            gateway, route, key, model, _batch_file(model, located(f"resp_unissued_{uuid.uuid4().hex}"))
        )

        _assert_refused(refused, _UNMANAGED_DETAIL)
        assert _uploads(wire) == (), "A batch file naming an unissued response id reached the provider"


@pytest.mark.parametrize("route", _UPLOAD_ROUTES)
def test_regression_batch_line_naming_another_users_response_id_never_reaches_the_provider(
    gateway: Gateway, route: str
) -> None:
    with wire_server(_provider(f"resp_owner_{uuid.uuid4().hex}")) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(api_base=f"{wire.url}/v1")
        team: Final = scenario.team(models=[model])
        owners_id: Final = _issued_response_id(gateway, _member_key(scenario, team, model), model)
        stranger_key: Final = _member_key(scenario, team, model)
        wire.drain()

        refused: Final = _upload(
            gateway, route, stranger_key, model, _batch_file(model, {"previous_response_id": owners_id})
        )

        _assert_refused(refused, _OTHER_USER_DETAIL)
        assert _uploads(wire) == (), "A batch file naming another user's response id reached the provider"


@pytest.mark.parametrize("route", _UPLOAD_ROUTES)
def test_batch_line_naming_the_callers_own_response_id_is_uploaded_unchanged(gateway: Gateway, route: str) -> None:
    with wire_server(_provider(f"resp_owner_{uuid.uuid4().hex}")) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(api_base=f"{wire.url}/v1")
        key: Final = _member_key(scenario, scenario.team(models=[model]), model)
        own_id: Final = _issued_response_id(gateway, key, model)
        wire.drain()
        content: Final = _batch_file(model, {"previous_response_id": own_id})

        uploaded: Final = _upload(gateway, route, key, model, content)

        assert uploaded.status_code == 200, uploaded.text
        forwarded: Final = _uploads(wire)
        assert len(forwarded) == 1, forwarded
        assert own_id.encode() in forwarded[0].body


@pytest.mark.parametrize(
    ("url", "located"),
    (
        pytest.param("/v1/chat/completions", {"previous_response_id": "resp_unissued_chat"}, id="chat-line"),
        pytest.param("/v1/responses", {"extra_body": {"previous_response_id": "resp_unissued_x"}}, id="extra_body"),
    ),
)
def test_batch_line_naming_an_id_its_provider_never_reads_is_uploaded(
    gateway: Gateway, url: str, located: Mapping[str, JsonValue]
) -> None:
    with wire_server(_provider("resp_unused")) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(api_base=f"{wire.url}/v1")
        key: Final = _member_key(scenario, scenario.team(models=[model]), model)

        uploaded: Final = _upload(gateway, "/v1/files", key, model, _batch_file(model, located, url))

        assert uploaded.status_code == 200, uploaded.text
        assert len(_uploads(wire)) == 1
