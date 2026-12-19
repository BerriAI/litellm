"""A caller with no role gets exactly the answer they got before roles existed. The table was recorded without roles."""

from typing import Final

import pytest
from integration._support.client import Gateway, Scenario
from integration._support.roles import person, unique

ADDRESS: Final = "https://mcp.example.invalid/mcp"
CALLERS: Final = (
    "internal_user",
    "internal_user_viewer",
    "proxy_admin_viewer",
    "team_key",
    "key_without_user",
    "route_limited_key",
    "management_key",
    "no_key",
)
ANSWERS: Final = {
    "GET /audit": "401 401 200 401 401 403 403 401",
    "POST /guardrails": "401 401 403 401 401 403 403 401",
    "POST /guardrails/apply_guardrail": "401 401 403 401 401 403 403 401",
    "GET /guardrails/submissions": "200 200 200 200 200 403 403 401",
    "GET /guardrails/submissions/{guardrail_submission}": "403 403 200 403 403 403 403 401",
    "POST /guardrails/submissions/{guardrail_submission}/approve": "401 401 403 401 401 403 403 401",
    "POST /guardrails/submissions/{guardrail_submission}/reject": "401 401 403 401 401 403 403 401",
    "POST /guardrails/test_custom_code": "401 401 403 401 401 403 403 401",
    "DELETE /guardrails/{guardrail}": "401 401 403 401 401 403 403 401",
    "GET /guardrails/{guardrail}": "401 401 200 401 401 403 403 401",
    "PATCH /guardrails/{guardrail}": "401 401 403 401 401 403 403 401",
    "PUT /guardrails/{guardrail}": "401 401 403 401 401 403 403 401",
    "GET /guardrails/{guardrail}/info": "401 401 200 401 401 403 403 401",
    "POST /mcp-rest/test/connection": "403 403 403 403 403 403 403 401",
    "POST /mcp-rest/test/tools/list": "403 403 403 403 403 403 403 401",
    "GET /v1/mcp/server": "200 200 200 200 200 200 200 401",
    "POST /v1/mcp/server": "403 403 403 403 403 403 403 401",
    "PUT /v1/mcp/server": "403 403 403 403 403 403 403 401",
    "GET /v1/mcp/server/health": "200 200 200 200 200 200 200 401",
    "POST /v1/mcp/server/import": "403 403 403 403 403 403 403 401",
    "GET /v1/mcp/server/submissions": "403 403 200 403 403 403 403 401",
    "GET /v1/mcp/server/{granted}": "200 200 200 200 200 200 200 401",
    "DELETE /v1/mcp/server/{other}": "403 403 403 403 403 403 403 401",
    "GET /v1/mcp/server/{other}": "403 403 200 403 403 403 403 401",
    "PUT /v1/mcp/server/{submission}/approve": "403 403 403 403 403 403 403 401",
    "PUT /v1/mcp/server/{submission}/reject": "403 403 403 403 403 403 403 401",
    "GET /v1/mcp/toolset": "200 200 200 200 200 403 403 401",
    "POST /v1/mcp/toolset": "403 403 403 403 403 403 403 401",
    "PUT /v1/mcp/toolset": "403 403 403 403 403 403 403 401",
    "DELETE /v1/mcp/toolset/{toolset}": "403 403 403 403 403 403 403 401",
    "GET /v1/mcp/toolset/{toolset}": "403 403 200 403 403 403 403 401",
    "GET /v2/guardrails/list": "200 401 200 401 401 403 403 401",
}
CONTENT_FILTER: Final = {"guardrail": "litellm_content_filter", "mode": "pre_call"}


def _made(scenario: Scenario, path: str, body: dict[str, object], identity: str, key: str | None = None) -> str:
    response: Final = scenario.gateway.request("POST", path, body, key=key)
    assert response.status_code in (200, 201), response.text
    return response.json()[identity]


def _keys(scenario: Scenario, team_id: str, granted: str) -> dict[str, str | None]:
    grant: Final = {"object_permission": {"mcp_servers": [granted]}}
    owner: Final = scenario.user(user_role="internal_user")
    server_routes: Final = ["/v1/mcp/server", "/v1/mcp/server/*"]
    return {
        **{
            role: person(scenario, user_role=role, **grant).key
            for role in ("internal_user", "internal_user_viewer", "proxy_admin_viewer")
        },
        "team_key": scenario.key(team_id=team_id, **grant),
        "key_without_user": scenario.key(**grant),
        "route_limited_key": scenario.key(user_id=owner, allowed_routes=server_routes, **grant),
        "management_key": scenario.key(user_id=owner, allowed_routes=["management_routes", "info_routes"], **grant),
        "no_key": None,
    }


def _bodies(names: dict[str, str]) -> dict[str, dict[str, object]]:
    server: Final = {"server_name": unique("srv"), "transport": "http", "url": ADDRESS}
    guardrail: Final = {"guardrail": {"guardrail_name": unique("guard"), "litellm_params": CONTENT_FILTER}}
    return {
        "PUT /v1/mcp/server": {"server_id": names["granted"], "rpm": 3},
        "POST /v1/mcp/server": server,
        "POST /v1/mcp/server/import": {"mcpServers": {unique("srv"): {"url": ADDRESS}}},
        "POST /mcp-rest/test/connection": server,
        "POST /mcp-rest/test/tools/list": server,
        "PUT /v1/mcp/server/{submission}/reject": {},
        "POST /v1/mcp/toolset": {"toolset_name": unique("set"), "tools": []},
        "PUT /v1/mcp/toolset": {"toolset_id": names["toolset"], "description": "changed"},
        "POST /guardrails": guardrail,
        "PUT /guardrails/{guardrail}": guardrail,
        "PATCH /guardrails/{guardrail}": {"litellm_params": {"default_on": False}},
        "POST /guardrails/apply_guardrail": {"guardrail_name": names["guardrail_name"], "text": "hello"},
        "POST /guardrails/test_custom_code": {
            "custom_code": "def apply_guardrail(inputs, request_data, input_type):\n    return allow()",
            "test_input": {"texts": ["hello"]},
            "input_type": "request",
        },
    }


def _status(
    gateway: Gateway, route: str, key: str | None, names: dict[str, str], body: dict[str, object] | None
) -> int:
    method, path = route.format(**names).split(" ")
    if key is None:
        return gateway.client.request(method, path, json=body).status_code
    return gateway.request(method, path, body, key=key).status_code


@pytest.mark.timeout(300)
def test_a_caller_without_a_role_gets_the_same_answer_as_before(scenario: Scenario) -> None:
    server: Final = {"transport": "http", "url": ADDRESS}
    granted, other = (
        _made(scenario, "/v1/mcp/server", {**server, "server_name": unique("srv")}, "server_id") for _ in range(2)
    )
    team_id: Final = scenario.team(object_permission={"mcp_servers": [granted]})
    member: Final = scenario.key(user_id=scenario.member(team_id), team_id=team_id)
    guardrail_name: Final = unique("guard")
    remote: Final = {"guardrail": "generic_guardrail_api", "mode": "pre_call", "api_base": "https://1.1.1.1/check"}
    names: Final = {
        "granted": granted,
        "other": other,
        "guardrail_name": guardrail_name,
        "toolset": _made(scenario, "/v1/mcp/toolset", {"toolset_name": unique("set"), "tools": []}, "toolset_id"),
        "guardrail": _made(
            scenario,
            "/guardrails",
            {"guardrail": {"guardrail_name": guardrail_name, "litellm_params": CONTENT_FILTER}},
            "guardrail_id",
        ),
        "submission": _made(
            scenario, "/v1/mcp/server/register", {**server, "server_name": unique("srv")}, "server_id", member
        ),
        "guardrail_submission": _made(
            scenario,
            "/guardrails/register",
            {"guardrail_name": unique("guard"), "litellm_params": remote},
            "guardrail_id",
            member,
        ),
    }
    for path in ("/v1/mcp/server/{granted}", "/v1/mcp/server/{other}", "/v1/mcp/server/{submission}"):
        scenario.cleanups.callback(scenario.gateway.request, "DELETE", path.format(**names))
    for path in ("/v1/mcp/toolset/{toolset}", "/guardrails/{guardrail}", "/guardrails/{guardrail_submission}"):
        scenario.cleanups.callback(scenario.gateway.request, "DELETE", path.format(**names))

    keys: Final = _keys(scenario, team_id, granted)
    bodies: Final = _bodies(names)
    answers: Final = {
        route: " ".join(str(_status(scenario.gateway, route, keys[who], names, bodies.get(route))) for who in CALLERS)
        for route in ANSWERS
    }
    assert answers == ANSWERS
