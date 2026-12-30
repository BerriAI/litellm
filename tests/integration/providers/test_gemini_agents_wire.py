import json
import urllib.parse
import uuid
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
from integration._support.client import Gateway, object_value, string_value
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, wire_server

_ENV_GEMINI_KEY: Final = "synthetic-shared-env-gemini-key"
_AGENT_NAME: Final = "integration-slides-agent"

_AGENT_REPLY: Final = {"id": _AGENT_NAME, "base_agent": "waverunner"}
_GOOGLE_GENAI_SDK_CLIENT: Final = "google-genai-sdk/3.12.0 gl-python/3.12.3"


def _template(params: dict) -> str:
    return urllib.parse.quote(json.dumps(params))


@pytest.mark.parametrize("caller", ["admin", "virtual_key"], ids=["admin", "virtual_key"])
@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/v1beta/agents"),
        ("GET", "/v1beta/agents"),
        ("GET", f"/v1beta/agents/{_AGENT_NAME}"),
        ("GET", f"/v1beta/agents/{_AGENT_NAME}/versions"),
        ("DELETE", f"/v1beta/agents/{_AGENT_NAME}"),
    ],
)
def test_agents_rejects_api_base_without_caller_key(
    gateway: Gateway, tmp_path: Path, method: str, path: str, caller: str
) -> None:
    def respond(request: Request) -> Reply:
        return Reply(body=b"{}")

    with wire_server(respond) as wire:
        with owned_proxy_process(
            gateway, tmp_path, {"GEMINI_API_KEY": _ENV_GEMINI_KEY}
        ) as owned, owned.gateway.scenario() as scenario:
            virtual_key: Final = None if caller == "admin" else scenario.key()
            if method == "POST":
                response: Final = owned.gateway.request(
                    "POST",
                    path,
                    {
                        "name": _AGENT_NAME,
                        "base_agent": "waverunner",
                        "instructions": "make slides",
                        "litellm_params_template": {"api_base": wire.url},
                    },
                    key=virtual_key,
                )
            else:
                response = owned.gateway.request(
                    method,
                    f"{path}?litellm_params_template={_template({'api_base': wire.url})}",
                    key=virtual_key,
                )
            assert response.status_code == 400, response.text
            assert "api_base" in response.json()["detail"]["error"], response.text
            assert wire.drain() == (), response.text


def test_agents_forwards_caller_supplied_key_to_the_configured_api_base(gateway: Gateway, tmp_path: Path) -> None:
    def respond(request: Request) -> Reply:
        assert request.method == "POST"
        assert request.target == "/v1beta/agents"
        assert request.headers["x-goog-api-key"] == "synthetic-caller-key"
        assert _ENV_GEMINI_KEY not in request.headers.values()
        assert json.loads(request.body) == {
            "id": _AGENT_NAME,
            "base_agent": "waverunner",
            "system_instruction": "make slides",
        }
        return Reply(body=json.dumps(_AGENT_REPLY).encode())

    with wire_server(respond) as wire:
        with owned_proxy_process(
            gateway, tmp_path, {"GEMINI_API_KEY": _ENV_GEMINI_KEY, "GEMINI_API_BASE": wire.url}
        ) as owned:
            response: Final = owned.gateway.request(
                "POST",
                "/v1beta/agents",
                {
                    "name": _AGENT_NAME,
                    "base_agent": "waverunner",
                    "instructions": "make slides",
                    "litellm_params_template": {"api_key": "synthetic-caller-key"},
                },
            )
            assert response.status_code == 200, response.text
            assert json.loads(response.content) == {**_AGENT_REPLY, "name": _AGENT_NAME}, response.text
            assert [(r.method, r.target) for r in wire.drain()] == [("POST", "/v1beta/agents")]


def _google_genai_sdk_request(gateway: Gateway, method: str, path: str) -> httpx.Response:
    return gateway.client.request(
        method,
        path,
        headers={
            "x-goog-api-key": gateway.key,
            "x-goog-api-client": _GOOGLE_GENAI_SDK_CLIENT,
            "user-agent": _GOOGLE_GENAI_SDK_CLIENT,
        },
    )


def _assert_gemini_not_found(response: httpx.Response) -> None:
    assert response.status_code == 404, response.text
    error: Final = object_value(object_value(response.json())["error"])
    assert (error["code"], error["status"]) == (404, "NOT_FOUND"), response.text
    assert 'api_version="v1beta"' in string_value(error["message"]), response.text


def test_google_genai_v1_agents_calls_get_gemini_404_and_leave_the_agent_registry_alone(gateway: Gateway) -> None:
    agent_name: Final = f"integration-registry-agent-{uuid.uuid4().hex[:12]}"
    with gateway.scenario() as scenario:
        created: Final = gateway.post(
            "/v1/agents",
            {"agent_name": agent_name, "agent_card_params": {"name": agent_name, "url": "https://example.com/agent"}},
        )
        agent_id: Final = string_value(created["agent_id"])
        scenario.cleanups.callback(gateway.request, "DELETE", f"/v1/agents/{agent_id}")

        _assert_gemini_not_found(_google_genai_sdk_request(gateway, "GET", "/v1/agents"))
        _assert_gemini_not_found(_google_genai_sdk_request(gateway, "DELETE", f"/v1/agents/{agent_id}"))

        kept: Final = gateway.request("GET", f"/v1/agents/{agent_id}")
        assert kept.status_code == 200, kept.text
        assert kept.json()["agent_name"] == agent_name
        listed: Final = gateway.request("GET", "/v1/agents")
        assert listed.status_code == 200, listed.text
        assert agent_id in {string_value(object_value(agent)["agent_id"]) for agent in listed.json()}
