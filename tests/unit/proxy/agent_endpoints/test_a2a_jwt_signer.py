"""Offline unit and HTTP-boundary tests for A2A gateway-signed end-user JWT identity."""

import base64
import json
import time
from collections.abc import Iterator, Mapping
from typing import Final

import httpx
import jwt
import pytest
import respx
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

import litellm
import litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer as signer_mod
from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth, hash_token
from litellm.proxy.agent_endpoints import a2a_endpoints
from litellm.proxy.agent_endpoints import agent_registry as agent_registry_mod
from litellm.proxy.agent_endpoints.a2a_jwt_signer import (
    A2AEndUserJWTConfig,
    extract_a2a_end_user_token,
    is_a2a_jwt_signing_active_for_agent,
    parse_a2a_end_user_jwt_config,
    resolve_a2a_jwt_injection,
    resolve_a2a_jwt_signer,
    validate_agent_registration_end_user_jwt,
)
from litellm.proxy.agent_endpoints.a2a_routing import route_a2a_agent_request
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import MCPJWTSigner
from litellm.proxy.mcp_server import discoverable_endpoints
from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
from litellm.proxy.policy_engine.policy_registry import get_policy_registry
from litellm.types.agents import AgentResponse
from litellm.types.guardrails import Mode

_FIXED_NOW: Final = int(time.time())
_IDP_ISSUER: Final = "https://idp.a2a-unit.example.com"
_IDP_AUDIENCE: Final = "litellm-gateway"
_GATEWAY_ISSUER: Final = "https://gateway.a2a-unit.example.com"
_LOANS_URL: Final = "https://loans-agent.internal.example.com/a2a"
_PAYMENTS_URL: Final = "https://payments-agent.internal.example.com/a2a"


@pytest.fixture(autouse=True)
def _isolated_a2a_jwt_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(signer_mod.time, "time", lambda: float(_FIXED_NOW))
    signer_mod._jwks_cache.clear()
    get_policy_registry().clear()
    get_attachment_registry().clear()
    yield
    signer_mod._jwks_cache.clear()
    get_policy_registry().clear()
    get_attachment_registry().clear()


def _rsa_jwk(pub_key: rsa.RSAPublicKey, kid: str) -> Mapping[str, str]:
    nums: Final = pub_key.public_numbers()
    n_len: Final = (nums.n.bit_length() + 7) // 8
    e_len: Final = (nums.e.bit_length() + 7) // 8
    return {
        "kty": "RSA",
        "alg": "RS256",
        "use": "sig",
        "kid": kid,
        "n": base64.urlsafe_b64encode(nums.n.to_bytes(n_len, "big")).rstrip(b"=").decode("ascii"),
        "e": base64.urlsafe_b64encode(nums.e.to_bytes(e_len, "big")).rstrip(b"=").decode("ascii"),
    }


def _public_key_from_jwks_entry(jwk: Mapping[str, str]) -> rsa.RSAPublicKey:
    n_raw: Final = jwk["n"]
    e_raw: Final = jwk["e"]
    n_val: Final = int.from_bytes(base64.urlsafe_b64decode(n_raw + ("=" * (-len(n_raw) % 4))), "big")
    e_val: Final = int.from_bytes(base64.urlsafe_b64decode(e_raw + ("=" * (-len(e_raw) % 4))), "big")
    return rsa.RSAPublicNumbers(e=e_val, n=n_val).public_key()


def _mock_idp_oidc(respx_mock: respx.MockRouter, idp_key: rsa.RSAPrivateKey, kid: str = "idp-key-1") -> None:
    respx_mock.get(f"{_IDP_ISSUER}/.well-known/openid-configuration").respond(
        json={"jwks_uri": f"{_IDP_ISSUER}/jwks.json"}
    )
    respx_mock.get(f"{_IDP_ISSUER}/jwks.json").respond(json={"keys": [dict(_rsa_jwk(idp_key.public_key(), kid))]})


def _mint_idp_user_jwt(
    idp_key: rsa.RSAPrivateKey,
    *,
    sub: str = "user-123",
    kid: str = "idp-key-1",
    ttl: int = 3600,
) -> str:
    return jwt.encode(
        {
            "iss": _IDP_ISSUER,
            "aud": _IDP_AUDIENCE,
            "sub": sub,
            "groups": ["borrowers"],
            "iat": _FIXED_NOW,
            "exp": _FIXED_NOW + ttl,
        },
        idp_key,
        algorithm="RS256",
        headers={"kid": kid},
    )


def _make_pre_a2a_signer(
    *,
    name: str = "a2a-end-user-signer",
    default_on: bool = True,
    target_header: str | None = None,
    token_header: str | None = None,
) -> MCPJWTSigner:
    signer: Final = MCPJWTSigner(
        guardrail_name=name,
        event_hook="pre_a2a_call",
        default_on=default_on,
        issuer=_GATEWAY_ISSUER,
        ttl_seconds=300,
        access_token_discovery_uri=f"{_IDP_ISSUER}/.well-known/openid-configuration",
        verify_issuer=_IDP_ISSUER,
        verify_audience=_IDP_AUDIENCE,
        optional_claims=["groups"],
        a2a_target_header=target_header,
        end_user_token_header=token_header,
    )
    litellm.logging_callback_manager.add_litellm_callback(signer)
    return signer


def _agent_card_payload(name: str, url: str) -> Mapping[str, object]:
    return {
        "protocolVersion": "0.3",
        "name": name,
        "description": f"{name} service",
        "url": url,
        "version": "1.0.0",
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
        "capabilities": {"streaming": True},
        "skills": [],
    }


def _mock_upstream_a2a_agent(
    respx_mock: respx.MockRouter,
    *,
    name: str,
    agent_url: str,
    reply_text: str = "loan-ok",
) -> respx.Route:
    base_origin: Final = agent_url.rsplit("/", 1)[0]
    for card_url in (
        f"{agent_url}/.well-known/agent-card.json",
        f"{agent_url}/.well-known/agent.json",
        f"{base_origin}/.well-known/agent-card.json",
        f"{base_origin}/.well-known/agent.json",
    ):
        respx_mock.get(card_url).respond(json=dict(_agent_card_payload(name, agent_url)))

    def _reply(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content.decode("utf-8"))
        req_id: Final = body.get("id", "1")
        method: Final = body.get("method", "")
        result_msg: Final = {
            "kind": "message",
            "messageId": f"msg-{name}",
            "role": "agent",
            "parts": [{"kind": "text", "text": reply_text}],
        }
        accept: Final = request.headers.get("accept", "")
        if "text/event-stream" in accept or method in ("message/stream", "SendStreamingMessage", "tasks/resubscribe"):
            sse_line: Final = f"data: {json.dumps({'jsonrpc': '2.0', 'id': req_id, 'result': result_msg})}\n\n"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_line)
        if method == "tasks/get":
            task_result: Final = {
                "kind": "task",
                "id": "task-1",
                "contextId": "ctx-1",
                "status": {"state": "completed", "message": result_msg},
            }
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": req_id, "result": task_result})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": req_id, "result": result_msg})

    return respx_mock.post(agent_url).mock(side_effect=_reply)


def _build_proxy_app(
    monkeypatch: pytest.MonkeyPatch,
    agents: tuple[AgentResponse, ...],
    caller_holder: list[UserAPIKeyAuth],  # mutable-ok: test switches authenticated caller between Hop 1 and Hop 2
) -> TestClient:
    registry: Final = AgentRegistry()
    for agent in agents:
        registry.register_agent(agent)
    monkeypatch.setattr(agent_registry_mod, "global_agent_registry", registry)
    monkeypatch.setattr(litellm, "public_agent_groups", [agent.agent_id for agent in agents])
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})

    app: Final = FastAPI()
    app.include_router(a2a_endpoints.router)
    app.include_router(discoverable_endpoints.router)
    app.dependency_overrides[user_api_key_auth] = lambda: caller_holder[0]
    return TestClient(app)


def test_a2a_end_user_jwt_config_validation_and_immutability() -> None:
    parsed: Final = parse_a2a_end_user_jwt_config(
        {
            "end_user_jwt": {
                "enabled": True,
                "guardrail_name": "a2a-signer",
                "header_name": "X-Custom-End-User-Assertion",
                "audience": "https://loans.internal",
                "ttl_seconds": 180,
                "end_user_token_header": "x-caller-id-token",
            }
        }
    )
    assert parsed is not None
    assert parsed.header_name == "X-Custom-End-User-Assertion"
    assert parsed.audience == "https://loans.internal"
    assert parsed.ttl_seconds == 180
    assert parse_a2a_end_user_jwt_config(None) is None
    assert parse_a2a_end_user_jwt_config({}) is None

    with pytest.raises(ValidationError):
        parsed.enabled = False  # pyright: ignore[reportAttributeAccessIssue]  # verifies frozen model rejects writes

    invalid_payloads: Final[tuple[Mapping[str, object], ...]] = (
        {"unexpected_key": True},
        {"ttl_seconds": 0},
        {"ttl_seconds": -10},
        {"header_name": "x-jwt\r\nEvil: 1"},
        {"header_name": "x jwt"},
        {"header_name": "X-LiteLLM-User-Id"},
        {"header_name": "Host"},
        {"header_name": "Content-Type"},
        {"header_name": "Transfer-Encoding"},
        {"end_user_token_header": "X-LiteLLM-Team-Id"},
        {"end_user_token_header": "Connection"},
        {"audience": "   "},
        {"guardrail_name": ""},
    )
    for bad_cfg in invalid_payloads:
        with pytest.raises((ValidationError, ValueError)):
            A2AEndUserJWTConfig.model_validate(bad_cfg)


@pytest.mark.asyncio
async def test_resolve_a2a_jwt_signer_admin_only_selection_and_fail_closed_misconfig(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_agent: Final = AgentResponse(
        agent_id="loans-id",
        agent_name="loans_agent",
        agent_card_params=dict(_agent_card_payload("loans_agent", _LOANS_URL)),
        litellm_params={},
    )
    opt_out_agent: Final = base_agent.model_copy(update={"litellm_params": {"end_user_jwt": {"enabled": False}}})
    explicit_enable_agent: Final = base_agent.model_copy(update={"litellm_params": {"end_user_jwt": {"enabled": True}}})

    with pytest.raises(HTTPException) as missing_signer_exc:
        await resolve_a2a_jwt_signer(
            agent=explicit_enable_agent,
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            agent_jwt_config=parse_a2a_end_user_jwt_config(explicit_enable_agent.litellm_params),
        )
    assert missing_signer_exc.value.status_code == 500

    default_on_signer: Final = _make_pre_a2a_signer(name="global-a2a-signer", default_on=True)
    selected_global: Final = await resolve_a2a_jwt_signer(
        agent=base_agent,
        user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
        agent_jwt_config=None,
    )
    assert selected_global is default_on_signer

    selected_opt_out: Final = await resolve_a2a_jwt_signer(
        agent=opt_out_agent,
        user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
        agent_jwt_config=parse_a2a_end_user_jwt_config(opt_out_agent.litellm_params),
    )
    assert selected_opt_out is None

    with pytest.raises(HTTPException) as unknown_name_exc:
        await resolve_a2a_jwt_signer(
            agent=base_agent,
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            agent_jwt_config=A2AEndUserJWTConfig(enabled=True, guardrail_name="does-not-exist"),
        )
    assert unknown_name_exc.value.status_code == 500

    monkeypatch.setattr(litellm, "callbacks", [])

    opt_in_signer: Final = _make_pre_a2a_signer(name="opt-in-a2a-signer", default_on=False)
    assert (
        await resolve_a2a_jwt_signer(
            agent=base_agent,
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            agent_jwt_config=None,
        )
        is None
    )

    agent_with_guardrail: Final = base_agent.model_copy(
        update={"litellm_params": {"guardrails": ["opt-in-a2a-signer"]}}
    )
    assert (
        await resolve_a2a_jwt_signer(
            agent=agent_with_guardrail,
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            agent_jwt_config=None,
        )
        is opt_in_signer
    )

    assert (
        await resolve_a2a_jwt_signer(
            agent=explicit_enable_agent,
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            agent_jwt_config=parse_a2a_end_user_jwt_config(explicit_enable_agent.litellm_params),
        )
        is opt_in_signer
    )

    monkeypatch.setattr(proxy_server, "premium_user", True)
    assert (
        await resolve_a2a_jwt_signer(
            agent=agent_with_guardrail,
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a", metadata={"guardrails": ["other-content-guard"]}),
            agent_jwt_config=None,
        )
        is opt_in_signer
    )
    assert (
        await resolve_a2a_jwt_signer(
            agent=base_agent,
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a", metadata={"guardrails": ["opt-in-a2a-signer"]}),
            agent_jwt_config=None,
        )
        is opt_in_signer
    )

    get_policy_registry().load_policies({"sign-a2a": {"guardrails": {"add": ["opt-in-a2a-signer"]}}})
    get_attachment_registry().load_attachments([{"policy": "sign-a2a", "models": ["a2a_agent/loans_agent"]}])
    assert (
        await resolve_a2a_jwt_signer(
            agent=base_agent,
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            agent_jwt_config=None,
        )
        is opt_in_signer
    )


def test_extract_a2a_end_user_token_priority_and_proxy_key_filtering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signer: Final = _make_pre_a2a_signer()
    gateway_jwt: Final = signer._sign_jwt(
        {
            "iss": _GATEWAY_ISSUER,
            "aud": "loans_agent",
            "sub": "user-123",
            "act": {"sub": "team-a"},
            "iat": _FIXED_NOW,
            "exp": _FIXED_NOW + 300,
        }
    )
    external_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    external_jwt: Final = _mint_idp_user_jwt(external_key)

    virtual_key: Final = "-".join(("sk", "virtual", "caller", "token"))
    configured_master: Final = "-".join(("custom", "master", "secret"))
    monkeypatch.setattr(proxy_server, "master_key", configured_master)
    caller_auth: Final = UserAPIKeyAuth(api_key=hash_token(virtual_key), team_id="team-a")

    assert (
        extract_a2a_end_user_token(
            raw_headers={"End-User-Token": f"Bearer {external_jwt}"},
            user_api_key_dict=caller_auth,
            end_user_token_header="end-user-token",
            target_header="x-end-user-jwt",
            gateway_issuer=_GATEWAY_ISSUER,
        )
        == external_jwt
    )
    assert (
        extract_a2a_end_user_token(
            raw_headers={"X-Custom-User-Token": external_jwt},
            user_api_key_dict=caller_auth,
            end_user_token_header="x-custom-user-token",
            target_header="x-end-user-jwt",
            gateway_issuer=_GATEWAY_ISSUER,
        )
        == external_jwt
    )
    assert (
        extract_a2a_end_user_token(
            raw_headers={"x-end-user-jwt": gateway_jwt, "Authorization": f"Bearer {virtual_key}"},
            user_api_key_dict=caller_auth,
            end_user_token_header="end-user-token",
            target_header="x-end-user-jwt",
            gateway_issuer=_GATEWAY_ISSUER,
        )
        == gateway_jwt
    )
    assert (
        extract_a2a_end_user_token(
            raw_headers={"x-end-user-jwt": external_jwt, "Authorization": f"Bearer {virtual_key}"},
            user_api_key_dict=caller_auth,
            end_user_token_header="end-user-token",
            target_header="x-end-user-jwt",
            gateway_issuer=_GATEWAY_ISSUER,
        )
        is None
    )
    assert (
        extract_a2a_end_user_token(
            raw_headers={"x-litellm-api-key": virtual_key, "Authorization": f"Bearer {external_jwt}"},
            user_api_key_dict=caller_auth,
            end_user_token_header="end-user-token",
            target_header="x-end-user-jwt",
            gateway_issuer=_GATEWAY_ISSUER,
        )
        == external_jwt
    )
    assert (
        extract_a2a_end_user_token(
            raw_headers={"Authorization": f"Bearer {virtual_key}"},
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            end_user_token_header="end-user-token",
            target_header="x-end-user-jwt",
            gateway_issuer=_GATEWAY_ISSUER,
        )
        is None
    )
    assert (
        extract_a2a_end_user_token(
            raw_headers={"Authorization": f"Bearer {configured_master}"},
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            end_user_token_header="end-user-token",
            target_header="x-end-user-jwt",
            gateway_issuer=_GATEWAY_ISSUER,
        )
        is None
    )


def test_invoke_agent_a2a_e2e_signing_static_headers_spoofing_and_streaming_401(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    idp_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _mock_idp_oidc(respx_mock, idp_key)
    _make_pre_a2a_signer(name="a2a-end-user-signer", default_on=True)

    backend_api_key: Final = "-".join(("internal", "backend", "bearer"))
    loans_agent: Final = AgentResponse(
        agent_id="loans-uuid",
        agent_name="loans_agent",
        agent_card_params=dict(_agent_card_payload("loans_agent", _LOANS_URL)),
        static_headers={"X-Internal-Api-Key": "loans-static-credential"},
        extra_headers=["x-end-user-jwt", "end-user-token", "X-Client-Correlation"],
        litellm_params={"api_key": backend_api_key},
    )
    loans_route: Final = _mock_upstream_a2a_agent(respx_mock, name="loans_agent", agent_url=_LOANS_URL)

    virtual_key: Final = "-".join(("sk", "sup", "key"))
    caller_holder: Final = [UserAPIKeyAuth(api_key=hash_token(virtual_key), user_id="sup-u", team_id="supervisor-team")]
    client: Final = _build_proxy_app(monkeypatch, (loans_agent,), caller_holder)

    jsonrpc_send_v03: Final = {
        "jsonrpc": "2.0",
        "id": "req-send-1",
        "method": "message/send",
        "params": {
            "guardrails": [],
            "message": {
                "messageId": "m-1",
                "role": "user",
                "parts": [{"kind": "text", "text": "Check loan status"}],
            },
        },
    }
    jsonrpc_stream_v10: Final = {
        "jsonrpc": "2.0",
        "id": "req-stream-1",
        "method": "SendStreamingMessage",
        "params": {
            "message": {
                "messageId": "m-2",
                "role": "ROLE_USER",
                "parts": [{"text": "Stream loan status"}],
            },
        },
    }

    missing_send: Final = client.post(
        "/a2a/loans_agent",
        json=jsonrpc_send_v03,
        headers={"Authorization": f"Bearer {virtual_key}"},
    )
    assert missing_send.status_code == 401
    assert missing_send.json()["error"]["code"] == -32000
    assert loans_route.call_count == 0

    missing_stream: Final = client.post(
        "/a2a/loans_agent/message/stream",
        json=jsonrpc_stream_v10,
        headers={"Authorization": f"Bearer {virtual_key}"},
    )
    assert missing_stream.status_code == 401
    assert loans_route.call_count == 0

    missing_resubscribe: Final = client.post(
        "/a2a/loans_agent",
        json={"jsonrpc": "2.0", "id": "req-sub-1", "method": "SubscribeToTask", "params": {"id": "task-1"}},
        headers={"Authorization": f"Bearer {virtual_key}"},
    )
    assert missing_resubscribe.status_code == 401
    assert loans_route.call_count == 0

    valid_user_jwt: Final = _mint_idp_user_jwt(idp_key, sub="user-123")
    spoof_headers: Final = {
        "Authorization": f"Bearer {virtual_key}",
        "end-user-token": valid_user_jwt,
        "x-end-user-jwt": "forged.header.token",
        "x-a2a-loans_agent-x-end-user-jwt": "forged.prefixed.token",
        "x-a2a-loans-uuid-x-end-user-jwt": "forged.uuid.token",
        "X-Client-Correlation": "corr-99",
    }

    jwks_resp: Final = client.get("/.well-known/jwks.json")
    assert jwks_resp.status_code == 200
    gateway_pub_key: Final = _public_key_from_jwks_entry(jwks_resp.json()["keys"][0])

    task_ok: Final = client.post(
        "/a2a/loans_agent",
        json={"jsonrpc": "2.0", "id": "req-task-1", "method": "tasks/get", "params": {"id": "task-1"}},
        headers=spoof_headers,
    )
    assert task_ok.status_code == 200, task_ok.text
    assert loans_route.call_count == 1
    sent_req: Final = loans_route.calls.last.request
    assert sent_req.headers["X-Internal-Api-Key"] == "loans-static-credential"
    assert sent_req.headers["Authorization"] == f"Bearer {backend_api_key}"
    assert sent_req.headers["X-Client-Correlation"] == "corr-99"
    assert "end-user-token" not in sent_req.headers
    assert sent_req.headers.get_list("x-end-user-jwt") == [sent_req.headers["x-end-user-jwt"]]
    delivered_jwt: Final = sent_req.headers["x-end-user-jwt"]
    assert "forged" not in delivered_jwt

    decoded_claims: Final = jwt.decode(
        delivered_jwt,
        gateway_pub_key,
        algorithms=["RS256"],
        audience="loans_agent",
        issuer=_GATEWAY_ISSUER,
        options={"verify_exp": False, "verify_nbf": False},
    )
    assert decoded_claims["sub"] == "user-123"
    assert decoded_claims["act"] == {"sub": "supervisor-team"}
    assert decoded_claims["groups"] == ["borrowers"]

    resubscribe_ok: Final = client.post(
        "/a2a/loans_agent",
        json={"jsonrpc": "2.0", "id": "req-sub-2", "method": "tasks/resubscribe", "params": {"id": "task-1"}},
        headers=spoof_headers,
    )
    assert resubscribe_ok.status_code == 200
    assert "loan-ok" in resubscribe_ok.text
    assert loans_route.calls.last.request.headers["x-end-user-jwt"] != "forged.header.token"

    from litellm.a2a_protocol.main import A2A_SDK_AVAILABLE

    if A2A_SDK_AVAILABLE:
        send_ok: Final = client.post("/a2a/loans_agent", json=jsonrpc_send_v03, headers=spoof_headers)
        assert send_ok.status_code == 200, send_ok.text
        assert "forged" not in loans_route.calls.last.request.headers["x-end-user-jwt"]

        stream_ok: Final = client.post(
            "/a2a/loans_agent/message/stream",
            json=jsonrpc_stream_v10,
            headers=spoof_headers,
        )
        assert stream_ok.status_code == 200, stream_ok.text
        assert "loan-ok" in stream_ok.text
        assert "forged" not in loans_route.calls.last.request.headers["x-end-user-jwt"]


def test_invoke_agent_a2a_custom_header_audience_override_and_header_collision_guards(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    idp_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _mock_idp_oidc(respx_mock, idp_key)
    _make_pre_a2a_signer(name="a2a-end-user-signer", default_on=False)

    custom_agent: Final = AgentResponse(
        agent_id="custom-loans-id",
        agent_name="custom_loans",
        agent_card_params=dict(_agent_card_payload("custom_loans", _LOANS_URL)),
        static_headers={"X-Internal-Api-Key": "static-secret"},
        litellm_params={
            "end_user_jwt": {
                "enabled": True,
                "guardrail_name": "a2a-end-user-signer",
                "header_name": "X-Custom-End-User-Assertion",
                "audience": "https://loans.internal",
                "ttl_seconds": 120,
            }
        },
    )
    colliding_static_agent: Final = AgentResponse(
        agent_id="colliding-static-id",
        agent_name="colliding_static",
        agent_card_params=dict(_agent_card_payload("colliding_static", _PAYMENTS_URL)),
        static_headers={"X-Internal-Api-Key": "static-secret"},
        litellm_params={
            "end_user_jwt": {
                "enabled": True,
                "header_name": "X-Internal-Api-Key",
            }
        },
    )
    colliding_backend_agent: Final = AgentResponse(
        agent_id="colliding-backend-id",
        agent_name="colliding_backend",
        agent_card_params=dict(_agent_card_payload("colliding_backend", _PAYMENTS_URL)),
        litellm_params={
            "api_key": "-".join(("backend", "hop", "token")),
            "end_user_jwt": {
                "enabled": True,
                "header_name": "Authorization",
            },
        },
    )

    loans_route: Final = _mock_upstream_a2a_agent(respx_mock, name="custom_loans", agent_url=_LOANS_URL)
    payments_route: Final = _mock_upstream_a2a_agent(respx_mock, name="colliding", agent_url=_PAYMENTS_URL)

    virtual_key: Final = "-".join(("sk", "custom", "key"))
    caller_holder: Final = [UserAPIKeyAuth(api_key=hash_token(virtual_key), team_id="supervisor-team")]
    client: Final = _build_proxy_app(
        monkeypatch,
        (custom_agent, colliding_static_agent, colliding_backend_agent),
        caller_holder,
    )

    user_jwt: Final = _mint_idp_user_jwt(idp_key, sub="user-custom")
    req_body: Final = {"jsonrpc": "2.0", "id": "1", "method": "tasks/get", "params": {"id": "task-1"}}
    headers: Final = {"Authorization": f"Bearer {virtual_key}", "end-user-token": user_jwt}

    ok_resp: Final = client.post("/a2a/custom_loans", json=req_body, headers=headers)
    assert ok_resp.status_code == 200, ok_resp.text
    sent_headers: Final = loans_route.calls.last.request.headers
    assert sent_headers["X-Internal-Api-Key"] == "static-secret"
    assertion_jwt: Final = sent_headers["X-Custom-End-User-Assertion"]

    gateway_pub: Final = _public_key_from_jwks_entry(client.get("/.well-known/jwks.json").json()["keys"][0])
    decoded: Final = jwt.decode(
        assertion_jwt,
        gateway_pub,
        algorithms=["RS256"],
        audience="https://loans.internal",
        issuer=_GATEWAY_ISSUER,
        options={"verify_exp": False, "verify_nbf": False},
    )
    assert decoded["sub"] == "user-custom"
    assert decoded["exp"] == _FIXED_NOW + 120

    static_collision_resp: Final = client.post("/a2a/colliding_static", json=req_body, headers=headers)
    assert static_collision_resp.status_code == 500
    assert payments_route.call_count == 0

    backend_collision_resp: Final = client.post("/a2a/colliding_backend", json=req_body, headers=headers)
    assert backend_collision_resp.status_code == 500
    assert payments_route.call_count == 0


def test_invoke_agent_a2a_multi_hop_loans_to_payments_chain_and_agent_binding(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    idp_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _mock_idp_oidc(respx_mock, idp_key)
    _make_pre_a2a_signer(name="a2a-end-user-signer", default_on=True)

    loans_agent: Final = AgentResponse(
        agent_id="loans-uuid",
        agent_name="loans_agent",
        agent_card_params=dict(_agent_card_payload("loans_agent", _LOANS_URL)),
        static_headers={"X-Internal-Api-Key": "loans-key"},
        litellm_params={},
    )
    payments_agent: Final = AgentResponse(
        agent_id="payments-uuid",
        agent_name="payments_agent",
        agent_card_params=dict(_agent_card_payload("payments_agent", _PAYMENTS_URL)),
        static_headers={"X-Internal-Api-Key": "payments-key"},
        litellm_params={},
    )
    loans_route: Final = _mock_upstream_a2a_agent(respx_mock, name="loans_agent", agent_url=_LOANS_URL)
    payments_route: Final = _mock_upstream_a2a_agent(respx_mock, name="payments_agent", agent_url=_PAYMENTS_URL)

    sup_key: Final = "-".join(("sk", "sup", "hop1"))
    loans_key: Final = "-".join(("sk", "loans", "hop2"))
    caller_holder: Final = [UserAPIKeyAuth(api_key=hash_token(sup_key), team_id="supervisor-team")]
    client: Final = _build_proxy_app(monkeypatch, (loans_agent, payments_agent), caller_holder)

    req_body: Final = {"jsonrpc": "2.0", "id": "hop-req", "method": "tasks/get", "params": {"id": "task-1"}}
    hop1_resp: Final = client.post(
        "/a2a/loans_agent",
        json=req_body,
        headers={
            "Authorization": f"Bearer {sup_key}",
            "end-user-token": _mint_idp_user_jwt(idp_key, sub="user-123"),
        },
    )
    assert hop1_resp.status_code == 200, hop1_resp.text
    hop1_jwt: Final = loans_route.calls.last.request.headers["x-end-user-jwt"]

    caller_holder[0] = UserAPIKeyAuth(
        api_key=hash_token(loans_key),
        team_id="loans-team",
        agent_id="loans-uuid",
    )

    self_call_resp: Final = client.post(
        "/a2a/loans_agent",
        json=req_body,
        headers={"Authorization": f"Bearer {loans_key}", "x-end-user-jwt": hop1_jwt},
    )
    assert self_call_resp.status_code == 401

    hop2_resp: Final = client.post(
        "/a2a/payments_agent",
        json=req_body,
        headers={"Authorization": f"Bearer {loans_key}", "x-end-user-jwt": hop1_jwt},
    )
    assert hop2_resp.status_code == 200, hop2_resp.text
    assert payments_route.call_count == 1
    hop2_req: Final = payments_route.calls.last.request
    assert hop2_req.headers["X-Internal-Api-Key"] == "payments-key"
    hop2_jwt: Final = hop2_req.headers["x-end-user-jwt"]

    gateway_pub: Final = _public_key_from_jwks_entry(client.get("/.well-known/jwks.json").json()["keys"][0])
    hop2_claims: Final = jwt.decode(
        hop2_jwt,
        gateway_pub,
        algorithms=["RS256"],
        audience="payments_agent",
        issuer=_GATEWAY_ISSUER,
        options={"verify_exp": False, "verify_nbf": False},
    )
    assert hop2_claims["sub"] == "user-123"
    assert hop2_claims["aud"] == "payments_agent"
    assert hop2_claims["act"] == {"sub": "loans-team", "act": {"sub": "supervisor-team"}}
    assert hop2_claims["groups"] == ["borrowers"]


@pytest.mark.asyncio
async def test_resolve_a2a_jwt_injection_returns_none_when_no_signer_applies() -> None:
    agent: Final = AgentResponse(
        agent_id="plain-id",
        agent_name="plain_agent",
        agent_card_params=dict(_agent_card_payload("plain_agent", _LOANS_URL)),
        litellm_params={},
    )

    async def _no_agent(_agent_id: str) -> AgentResponse | None:
        return None

    result: Final = await resolve_a2a_jwt_injection(
        agent=agent,
        user_api_key_dict=UserAPIKeyAuth(team_id="team-plain"),
        raw_headers={},
        static_headers={"X-Static": "1"},
        lookup_agent=_no_agent,
    )
    assert result is None


@pytest.mark.asyncio
@pytest.mark.parametrize("end_user_jwt", [{"enabled": True}, {"ttl_seconds": 0}], ids=["enabled", "malformed"])
async def test_agent_requiring_end_user_jwt_stays_blocked_on_chat_route_without_a_live_signer(
    monkeypatch: pytest.MonkeyPatch, end_user_jwt: Mapping[str, object]
) -> None:
    agent: Final = AgentResponse(
        agent_id="loans-id",
        agent_name="loans_agent",
        agent_card_params=dict(_agent_card_payload("loans_agent", _LOANS_URL)),
        litellm_params={"end_user_jwt": dict(end_user_jwt)},
    )
    registry: Final = AgentRegistry()
    registry.register_agent(agent)
    monkeypatch.setattr(agent_registry_mod, "global_agent_registry", registry)

    assert await is_a2a_jwt_signing_active_for_agent(agent=agent, user_api_key_dict=None, request_data={})
    with pytest.raises(HTTPException) as rejected:
        await route_a2a_agent_request(
            data={"model": "a2a/loans_agent", "messages": [{"role": "user", "content": "ping"}]},
            route_type="acompletion",
        )
    assert rejected.value.status_code == 400
    assert "/a2a/loans_agent" in str(rejected.value.detail)


@pytest.mark.asyncio
async def test_resolve_a2a_jwt_injection_hides_mcp_audience_collision_behind_generic_error() -> None:
    _make_pre_a2a_signer()
    agent: Final = AgentResponse(
        agent_id="mcp-id",
        agent_name="mcp",
        agent_card_params=dict(_agent_card_payload("mcp", _LOANS_URL)),
        litellm_params={},
    )

    async def _no_agent(_agent_id: str) -> AgentResponse | None:
        return None

    with pytest.raises(HTTPException) as rejected:
        await resolve_a2a_jwt_injection(
            agent=agent,
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            raw_headers={},
            static_headers=None,
            lookup_agent=_no_agent,
        )
    assert rejected.value.status_code == 500
    assert "misconfigured" in str(rejected.value.detail)
    assert "target_audience" not in str(rejected.value.detail)


@pytest.mark.asyncio
async def test_plain_user_key_cannot_replay_gateway_token_minted_for_another_agent() -> None:
    signer: Final = _make_pre_a2a_signer()
    loans_token: Final = signer._sign_jwt(
        {
            "iss": _GATEWAY_ISSUER,
            "aud": "loans_agent",
            "sub": "user-123",
            "act": {"sub": "team-a"},
            "iat": _FIXED_NOW,
            "nbf": _FIXED_NOW,
            "exp": _FIXED_NOW + 300,
        },
        typ=signer_mod.A2A_JWT_TYP,
    )
    payments_agent: Final = AgentResponse(
        agent_id="payments-id",
        agent_name="payments_agent",
        agent_card_params=dict(_agent_card_payload("payments_agent", _PAYMENTS_URL)),
        litellm_params={},
    )

    async def _no_agent(_agent_id: str) -> AgentResponse | None:
        return None

    with pytest.raises(HTTPException) as exc_info:
        await resolve_a2a_jwt_injection(
            agent=payments_agent,
            user_api_key_dict=UserAPIKeyAuth(team_id="team-b"),
            raw_headers={"x-end-user-jwt": loans_token},
            static_headers=None,
            lookup_agent=_no_agent,
        )
    assert exc_info.value.status_code == 401


def test_redact_credential_headers_masks_a2a_signer_headers_including_custom_names() -> None:
    from litellm.proxy.litellm_pre_call_utils import redact_credential_headers

    _make_pre_a2a_signer(target_header="x-custom-signed-jwt", token_header="x-custom-user-token")
    headers: Final = {
        "end-user-token": "user-token-value",
        "X-End-User-JWT": "signed-jwt-value",
        "X-Custom-Signed-JWT": "custom-signed-value",
        "x-custom-user-token": "custom-user-value",
        "x-request-context": "kept",
    }

    redacted: Final = redact_credential_headers(headers)

    assert redacted == {
        "end-user-token": "***REDACTED***",
        "X-End-User-JWT": "***REDACTED***",
        "X-Custom-Signed-JWT": "***REDACTED***",
        "x-custom-user-token": "***REDACTED***",
        "x-request-context": "kept",
    }


def test_redact_credential_headers_masks_default_a2a_headers_without_any_signer() -> None:
    from litellm.proxy.litellm_pre_call_utils import redact_credential_headers

    redacted: Final = redact_credential_headers({"end-user-token": "a", "x-end-user-jwt": "b"})

    assert set(redacted.values()) == {"***REDACTED***"}


@pytest.mark.asyncio
async def test_caller_tags_header_cannot_select_a_tag_gated_signer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "premium_user", True)
    tag_gated: Final = MCPJWTSigner(
        guardrail_name="tag-gated-signer",
        event_hook=Mode(tags={"sign-a2a": "pre_a2a_call"}),
        default_on=False,
        issuer=_GATEWAY_ISSUER,
    )
    litellm.logging_callback_manager.add_litellm_callback(tag_gated)
    agent: Final = AgentResponse(
        agent_id="loans-id",
        agent_name="loans_agent",
        agent_card_params=dict(_agent_card_payload("loans_agent", _LOANS_URL)),
        litellm_params={},
    )

    async def _no_agent(_agent_id: str) -> AgentResponse | None:
        return None

    from_header: Final = await resolve_a2a_jwt_injection(
        agent=agent,
        user_api_key_dict=UserAPIKeyAuth(team_id="team-a", metadata={"guardrails": ["tag-gated-signer"]}),
        raw_headers={"x-litellm-tags": "sign-a2a"},
        static_headers=None,
        lookup_agent=_no_agent,
    )
    from_admin_key_tags: Final = await resolve_a2a_jwt_signer(
        agent=agent,
        user_api_key_dict=UserAPIKeyAuth(
            team_id="team-a", metadata={"guardrails": ["tag-gated-signer"], "tags": ["sign-a2a"]}
        ),
        agent_jwt_config=None,
    )

    assert from_header is None
    assert from_admin_key_tags is tag_gated


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "litellm_params",
    [
        {"end_user_jwt": {"enabled": True}},
        {"end_user_jwt": {"guardrail_name": "internal-guardrail-name"}},
        {"end_user_jwt": {"audience": 5, "unexpected_field": "x"}},
    ],
)
async def test_a2a_signer_misconfiguration_returns_generic_500_without_internal_details(
    litellm_params: Mapping[str, object],
) -> None:
    agent: Final = AgentResponse(
        agent_id="loans-id",
        agent_name="loans_agent",
        agent_card_params=dict(_agent_card_payload("loans_agent", _LOANS_URL)),
        litellm_params=dict(litellm_params),
    )

    async def _no_agent(_agent_id: str) -> AgentResponse | None:
        return None

    with pytest.raises(HTTPException) as rejected:
        await resolve_a2a_jwt_injection(
            agent=agent,
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            raw_headers={},
            static_headers=None,
            lookup_agent=_no_agent,
        )

    assert rejected.value.status_code == 500
    detail: Final = str(rejected.value.detail)
    for leaked in ("internal-guardrail-name", "pre_a2a_call", "mcp_jwt_signer", "validation error", "unexpected_field"):
        assert leaked not in detail


def _custom_provider_agent(litellm_params: Mapping[str, object]) -> AgentResponse:
    return AgentResponse(
        agent_id="bridge-id",
        agent_name="bridge_agent",
        agent_card_params=dict(_agent_card_payload("bridge_agent", _LOANS_URL)),
        litellm_params={"custom_llm_provider": "langgraph", **litellm_params},
    )


@pytest.mark.parametrize(
    "end_user_jwt",
    [{}, {"enabled": True}, {"audience": "api://bridge"}],
)
def test_registration_rejects_end_user_jwt_on_custom_llm_provider_agent(end_user_jwt: Mapping[str, object]) -> None:
    with pytest.raises(HTTPException) as rejected:
        validate_agent_registration_end_user_jwt(
            litellm_params={"custom_llm_provider": "langgraph", "end_user_jwt": dict(end_user_jwt)},
            static_headers=None,
        )

    assert rejected.value.status_code == 400
    assert "custom_llm_provider" in str(rejected.value.detail)


def test_registration_allows_disabled_end_user_jwt_on_custom_llm_provider_agent() -> None:
    result: Final = validate_agent_registration_end_user_jwt(
        litellm_params={"custom_llm_provider": "langgraph", "end_user_jwt": {"enabled": False}},
        static_headers=None,
    )
    assert result is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "litellm_params",
    [{}, {"end_user_jwt": {"enabled": True}}],
    ids=["default-on-guardrail", "explicit-end-user-jwt"],
)
async def test_invoke_rejects_custom_llm_provider_agent_before_verifying_caller_token(
    litellm_params: Mapping[str, object],
) -> None:
    _make_pre_a2a_signer()

    async def _no_agent(_agent_id: str) -> AgentResponse | None:
        return None

    with pytest.raises(HTTPException) as rejected:
        await resolve_a2a_jwt_injection(
            agent=_custom_provider_agent(litellm_params),
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            raw_headers={"authorization": "Bearer not-a-verifiable-token"},
            static_headers=None,
            lookup_agent=_no_agent,
        )

    assert rejected.value.status_code == 400
    assert "custom_llm_provider" in str(rejected.value.detail)


@pytest.mark.asyncio
async def test_custom_llm_provider_agent_without_signer_is_not_rejected() -> None:
    async def _no_agent(_agent_id: str) -> AgentResponse | None:
        return None

    result: Final = await resolve_a2a_jwt_injection(
        agent=_custom_provider_agent({}),
        user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
        raw_headers={},
        static_headers=None,
        lookup_agent=_no_agent,
    )
    assert result is None


@pytest.mark.asyncio
async def test_signing_active_check_skips_guardrail_selection_when_no_a2a_signer_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.agent_endpoints import a2a_jwt_signer as signer_module

    selection_calls: Final[list[str]] = []  # mutable-ok: records whether selection ran

    async def _spy_selection(candidates: object, *, agent: AgentResponse, user_api_key_dict: UserAPIKeyAuth) -> None:
        selection_calls.append("called")

    monkeypatch.setattr(signer_module, "_select_matching_a2a_signer", _spy_selection)

    active: Final = await is_a2a_jwt_signing_active_for_agent(
        agent=_custom_provider_agent({}),
        user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
        request_data={},
    )

    assert active is False
    assert selection_calls == []
