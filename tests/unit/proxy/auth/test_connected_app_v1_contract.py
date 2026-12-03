import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import ValidationError

_CONTRACT_PATH = Path(__file__).resolve().parents[4] / "litellm" / "proxy" / "auth" / "connected_app_v1.schema.json"
_CONTRACT = json.loads(_CONTRACT_PATH.read_text(encoding="utf-8"))


def _validator(definition: str) -> Draft202012Validator:
    return Draft202012Validator(
        {
            "$schema": _CONTRACT["$schema"],
            "$defs": _CONTRACT["$defs"],
            "$ref": f"#/$defs/{definition}",
        },
        format_checker=FormatChecker(),
    )


def test_connected_capability_has_exact_data_plane_authority():
    Draft202012Validator.check_schema(_CONTRACT)
    routes = _CONTRACT["$defs"]["Capability"]["properties"]["resource_routes"]["const"]
    assert tuple((route["method"], route["path"], route["scope"], route.get("rpc_method")) for route in routes) == (
        ("GET", "/connected_apps/me", "identity:read", None),
        ("GET", "/v1/models", "models:read", None),
        ("POST", "/v1/chat/completions", "models:invoke", None),
        ("POST", "/v1/responses", "models:invoke", None),
        ("POST", "/v1/responses/compact", "models:invoke", None),
        ("GET", "/mcp-rest/tools/list", "mcp:read", None),
        ("POST", "/mcp-rest/tools/call", "mcp:invoke", None),
        ("GET", "/skill-hub/skills", "skills:read", None),
        ("GET", "/skill-hub/skills/{name}", "skills:read", None),
        ("GET", "/skill-hub/skills/{name}/archive", "skills:read", None),
        ("GET", "/v1/agents", "agents:read", None),
        ("GET", "/a2a/{agent_id}/.well-known/agent-card.json", "agents:read", None),
        ("GET", "/a2a/{agent_id}/.well-known/agent.json", "agents:read", None),
        ("POST", "/a2a/{agent_id}", "agents:invoke", "message/send"),
        ("POST", "/a2a/{agent_id}/message/send", "agents:invoke", "message/send"),
        ("POST", "/v1/a2a/{agent_id}/message/send", "agents:invoke", "message/send"),
    )
    assert _CONTRACT["x-feature-flag"] == {"key": "general_settings.enable_connected_apps", "default": False}


def test_agent_listing_has_native_array_envelope_and_only_projected_fields():
    agent = {
        "agent_id": "weather",
        "name": "Weather",
        "description": None,
        "card_url": "/a2a/weather/.well-known/agent-card.json",
        "capabilities": {"streaming": False, "pushNotifications": False, "stateTransitionHistory": False},
        "skills": [],
    }
    agents = _validator("AgentListResponse")
    agents.validate([agent])
    assert not agents.is_valid({"agents": [agent]})
    assert not agents.is_valid([{**agent, "litellm_params": {}}])


def test_connected_mcp_list_omits_backend_metadata_and_skills_keep_native_envelope():
    server = {"server_id": "weather", "server_name": "Weather", "alias": None}
    tool = {
        "name": "forecast",
        "inputSchema": {"type": "object"},
        "outputSchema": {"type": "object"},
        "mcp_info": server,
    }
    reply = {"tools": [tool], "error": None, "message": "Successfully retrieved tools"}
    tools = _validator("MCPToolListResponse")
    tools.validate(reply)
    assert not tools.is_valid({**reply, "tools": [{key: value for key, value in tool.items() if key != "inputSchema"}]})
    assert not tools.is_valid({**reply, "tools": [{**tool, "mcp_info": {**server, "url": "https://backend.test"}}]})
    _validator("MCPCallResponse").validate({"content": [{"type": "text", "text": "Rain"}], "isError": False})
    _validator("SkillHubList").validate({"skills": [], "count": 0, "next_offset": None, "tags": []})
    assert _CONTRACT["$defs"]["SkillHubArchive"]["contentMediaType"] == "application/zip"


def test_a2a_send_uses_a_matching_id_with_result_or_safe_execution_error():
    envelope = {"jsonrpc": "2.0", "id": "weather-request"}
    response = _validator("A2ASendResponse")
    result = {"kind": "message", "parts": [{"kind": "text", "text": "Rain"}]}
    error = {"code": -32603, "message": "Agent execution failed"}
    response.validate({**envelope, "result": result})
    response.validate({**envelope, "error": error})
    assert not response.is_valid({**envelope, "error": {**error, "data": {"backend": "provider"}}})
    assert not response.is_valid({**envelope, "result": result, "error": error})


def test_client_assertion_uses_the_issuer_while_dpop_binds_the_endpoint():
    assert _CONTRACT["x-client-assertion"] == {
        "endpoints": ["verify", "token", "revoke"],
        "sole_audience": "issuer",
        "audience_forms": ["string", "singleton_array"],
        "recommended_typ": "client-authentication+jwt",
        "typ_required": False,
        "dpop_htu": "endpoint",
        "replay_namespace": "client_id",
    }


def test_nonce_retry_requires_an_unforgeable_pre_dispatch_resource_marker():
    assert _CONTRACT["x-nonce-retry"] == {
        "max_retries": 1,
        "error": "use_dpop_nonce",
        "nonce_header": "DPoP-Nonce",
        "resource": {
            "admission_header": {"name": "x-litellm-connected-app-admission", "value": "denied"},
            "challenge_header": {"name": "WWW-Authenticate", "scheme": "DPoP"},
            "strip_downstream_headers": ["x-litellm-connected-app-admission", "DPoP-Nonce"],
            "strip_downstream_www_authenticate_schemes": ["DPoP"],
            "fresh_credentials": ["proof"],
        },
        "client_authenticated_protocol": {
            "endpoints": ["verify", "token", "revoke"],
            "http_status": 400,
            "fresh_credentials": ["proof", "assertion"],
        },
    }


@pytest.mark.parametrize(
    ("context_kind", "team_id", "team_incarnation_id", "valid"),
    [
        ("team", "team-blue", "8b755588-1a68-4501-92c0-009e84e57aab", True),
        ("personal", None, None, True),
        ("team", "team-blue", None, False),
        ("personal", "team-blue", "8b755588-1a68-4501-92c0-009e84e57aab", False),
    ],
)
def test_identity_schema_distinguishes_pinned_team_from_personal(context_kind, team_id, team_incarnation_id, valid):
    identity = {
        "issuer": "https://gateway.example/proxy",
        "gateway_instance_id": "92651868-7c53-408d-ba63-c108466b00f3",
        "sub": "e89d67f9-153d-444b-9b60-909315359bd0",
        "grant_id": "878efda6-004c-49a3-81a6-4871d1af9997",
        "context_kind": context_kind,
        "team_id": team_id,
        "team_incarnation_id": team_incarnation_id,
        "grant_expires_at": "2026-03-01T14:20:00Z",
    }
    assert _validator("IdentityResponse").is_valid(identity) is valid


def test_token_schema_rejects_swapping_the_access_and_refresh_namespaces():
    access = "llmca_at_" + "A" * 43
    refresh = "llmca_rt_" + "A" * 43
    response = {
        "token_type": "DPoP",
        "access_token": access,
        "expires_in": 600,
        "refresh_token": refresh,
        "scope": "identity:read models:invoke",
        "grant_expires_at": "2026-03-01T14:20:00Z",
    }
    validator = _validator("TokenResponse")
    validator.validate(response)
    with pytest.raises(ValidationError, match="does not match"):
        validator.validate({**response, "access_token": refresh, "refresh_token": access})
