import asyncio
import base64
import contextlib
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Final
from uuid import uuid4

import httpx
import pytest
import responses
import respx

import litellm
from litellm import Router
from litellm.integrations.dotprompt.dotprompt_manager import DotpromptManager
from litellm.types.router import Deployment, LiteLLM_Params
from litellm.litellm_core_utils import litellm_logging
from litellm.types.decisions import NoulAnswer

_WS_A: Final = "https://workspace-a.cloud.databricks.com"
_WS_B: Final = "https://workspace-b.cloud.databricks.com"
_BASE_A: Final = f"{_WS_A}/serving-endpoints"
_BASE_B: Final = f"{_WS_B}/serving-endpoints"

_TOKEN_URL_A: Final = f"{_WS_A}/oidc/v1/token"
_TOKEN_URL_B: Final = f"{_WS_B}/oidc/v1/token"

_CHAT_URL_A: Final = f"{_BASE_A}/chat/completions"
_CHAT_URL_B: Final = f"{_BASE_B}/chat/completions"

_EMBED_URL_A: Final = f"{_BASE_A}/embeddings"
_EMBED_URL_B: Final = f"{_BASE_B}/embeddings"

_AGENT_URL_A: Final = f"{_BASE_A}/my-agent/invocations"
_AGENT_URL_B: Final = f"{_BASE_B}/my-agent/invocations"

_DECISIONS_URL_A: Final = f"{_WS_A}/api/2.0/ai-functions/ai-decide"
_DECISIONS_URL_B: Final = f"{_WS_B}/api/2.0/ai-functions/ai-decide"

_CHAT_RESPONSE_A: Final = {
    "id": "chat-a",
    "object": "chat.completion",
    "created": 1234567890,
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "from workspace a"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
}
_CHAT_RESPONSE_B: Final = {
    "id": "chat-b",
    "object": "chat.completion",
    "created": 1234567890,
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "from workspace b"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
}

_EMBED_RESPONSE_A: Final = {
    "object": "list",
    "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
    "model": "bge-large-en",
    "usage": {"prompt_tokens": 3, "total_tokens": 3},
}
_EMBED_RESPONSE_B: Final = {
    "object": "list",
    "data": [{"object": "embedding", "embedding": [0.3, 0.4], "index": 0}],
    "model": "bge-large-en",
    "usage": {"prompt_tokens": 3, "total_tokens": 3},
}

_AGENT_RESPONSE_A: Final = {
    "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "agent from a"}]}]
}
_AGENT_RESPONSE_B: Final = {
    "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "agent from b"}]}]
}

_DECISIONS_RESPONSE: Final = {"response": {"answers": {"is_defect": {"type": "noul", "noul": 0.95}}}}


def _decode_basic_auth(auth_header: str) -> tuple[str, str]:
    assert auth_header.startswith("Basic ")
    encoded: Final = auth_header.split(" ", 1)[1]
    decoded: Final = base64.b64decode(encoded).decode("utf-8")
    client_id, client_secret = decoded.split(":", 1)
    return client_id, client_secret


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABRICKS_CLIENT_ID", raising=False)
    monkeypatch.delenv("DATABRICKS_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("DATABRICKS_API_KEY", raising=False)
    monkeypatch.delenv("DATABRICKS_TOKEN", raising=False)
    monkeypatch.delenv("DATABRICKS_API_BASE", raising=False)
    monkeypatch.delenv("DATABRICKS_HOST", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


@responses.activate
@pytest.mark.asyncio
async def test_multi_deployment_router_chat_completions(respx_mock: respx.MockRouter) -> None:
    token_resp_a: Final = responses.post(_TOKEN_URL_A, json={"access_token": "token-chat-a", "expires_in": 3600})
    token_resp_b: Final = responses.post(_TOKEN_URL_B, json={"access_token": "token-chat-b", "expires_in": 3600})

    route_a: Final = respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    route_b: Final = respx_mock.post(_CHAT_URL_B).respond(json=_CHAT_RESPONSE_B)

    router: Final = Router(
        model_list=[
            {
                "model_name": "workspace-a/chat",
                "litellm_params": {
                    "model": "databricks/dbrx-instruct",
                    "api_base": _BASE_A,
                    "databricks_client_id": "client-a-id",
                    "databricks_client_secret": "client-a-secret",
                },
            },
            {
                "model_name": "workspace-b/chat",
                "litellm_params": {
                    "model": "databricks/dbrx-instruct",
                    "api_base": _BASE_B,
                    "databricks_client_id": "client-b-id",
                    "databricks_client_secret": "client-b-secret",
                },
            },
        ]
    )

    resp_a: Final = await router.acompletion(
        model="workspace-a/chat",
        messages=[{"role": "user", "content": "hi a"}],
    )
    assert resp_a.choices[0].message.content == "from workspace a"
    assert token_resp_a.call_count == 1
    assert _decode_basic_auth(token_resp_a.calls[0].request.headers["Authorization"]) == (
        "client-a-id",
        "client-a-secret",
    )
    assert route_a.calls.last.request.headers["Authorization"] == "Bearer token-chat-a"
    assert b"client-a-secret" not in route_a.calls.last.request.content

    resp_b: Final = await router.acompletion(
        model="workspace-b/chat",
        messages=[{"role": "user", "content": "hi b"}],
    )
    assert resp_b.choices[0].message.content == "from workspace b"
    assert token_resp_b.call_count == 1
    assert _decode_basic_auth(token_resp_b.calls[0].request.headers["Authorization"]) == (
        "client-b-id",
        "client-b-secret",
    )
    assert route_b.calls.last.request.headers["Authorization"] == "Bearer token-chat-b"


@responses.activate
@pytest.mark.asyncio
async def test_multi_deployment_router_embeddings(respx_mock: respx.MockRouter) -> None:
    token_resp_a: Final = responses.post(_TOKEN_URL_A, json={"access_token": "token-emb-a", "expires_in": 3600})
    token_resp_b: Final = responses.post(_TOKEN_URL_B, json={"access_token": "token-emb-b", "expires_in": 3600})

    route_a: Final = respx_mock.post(_EMBED_URL_A).respond(json=_EMBED_RESPONSE_A)
    route_b: Final = respx_mock.post(_EMBED_URL_B).respond(json=_EMBED_RESPONSE_B)

    router: Final = Router(
        model_list=[
            {
                "model_name": "workspace-a/embed",
                "litellm_params": {
                    "model": "databricks/bge-large-en",
                    "api_base": _BASE_A,
                    "databricks_client_id": "client-emb-a",
                    "databricks_client_secret": "secret-emb-a",
                },
            },
            {
                "model_name": "workspace-b/embed",
                "litellm_params": {
                    "model": "databricks/bge-large-en",
                    "api_base": _BASE_B,
                    "databricks_client_id": "client-emb-b",
                    "databricks_client_secret": "secret-emb-b",
                },
            },
        ]
    )

    emb_a: Final = await router.aembedding(model="workspace-a/embed", input=["text a"])
    assert emb_a.data[0]["embedding"] == [0.1, 0.2]
    assert token_resp_a.call_count == 1
    assert _decode_basic_auth(token_resp_a.calls[0].request.headers["Authorization"]) == (
        "client-emb-a",
        "secret-emb-a",
    )
    assert route_a.calls.last.request.headers["Authorization"] == "Bearer token-emb-a"
    assert b"secret-emb-a" not in route_a.calls.last.request.content

    emb_b: Final = await router.aembedding(model="workspace-b/embed", input=["text b"])
    assert emb_b.data[0]["embedding"] == [0.3, 0.4]
    assert token_resp_b.call_count == 1
    assert _decode_basic_auth(token_resp_b.calls[0].request.headers["Authorization"]) == (
        "client-emb-b",
        "secret-emb-b",
    )
    assert route_b.calls.last.request.headers["Authorization"] == "Bearer token-emb-b"


@responses.activate
@pytest.mark.asyncio
async def test_multi_deployment_router_agents_cached_tokens(respx_mock: respx.MockRouter) -> None:
    token_resp_a: Final = responses.post(_TOKEN_URL_A, json={"access_token": "token-agent-a", "expires_in": 3600})
    token_resp_b: Final = responses.post(_TOKEN_URL_B, json={"access_token": "token-agent-b", "expires_in": 3600})

    route_a: Final = respx_mock.post(_AGENT_URL_A).respond(json=_AGENT_RESPONSE_A)
    route_b: Final = respx_mock.post(_AGENT_URL_B).respond(json=_AGENT_RESPONSE_B)

    cid_a: Final = f"agent-client-a-{uuid4().hex}"
    cid_b: Final = f"agent-client-b-{uuid4().hex}"

    router: Final = Router(
        model_list=[
            {
                "model_name": "workspace-a/agent",
                "litellm_params": {
                    "model": "databricks_agent/my-agent",
                    "api_base": _BASE_A,
                    "databricks_client_id": cid_a,
                    "databricks_client_secret": "secret-agent-a",
                },
            },
            {
                "model_name": "workspace-b/agent",
                "litellm_params": {
                    "model": "databricks_agent/my-agent",
                    "api_base": _BASE_B,
                    "databricks_client_id": cid_b,
                    "databricks_client_secret": "secret-agent-b",
                },
            },
        ]
    )

    resp_a1: Final = await router.acompletion(
        model="workspace-a/agent", messages=[{"role": "user", "content": "ping 1"}]
    )
    assert resp_a1.choices[0].message.content == "agent from a"
    assert token_resp_a.call_count == 1

    resp_a2: Final = await router.acompletion(
        model="workspace-a/agent", messages=[{"role": "user", "content": "ping 2"}]
    )
    assert resp_a2.choices[0].message.content == "agent from a"
    assert token_resp_a.call_count == 1

    resp_b1: Final = await router.acompletion(
        model="workspace-b/agent", messages=[{"role": "user", "content": "ping 3"}]
    )
    assert resp_b1.choices[0].message.content == "agent from b"
    assert token_resp_b.call_count == 1

    resp_b2: Final = await router.acompletion(
        model="workspace-b/agent", messages=[{"role": "user", "content": "ping 4"}]
    )
    assert resp_b2.choices[0].message.content == "agent from b"
    assert token_resp_b.call_count == 1

    assert route_a.calls[0].request.headers["Authorization"] == "Bearer token-agent-a"
    assert route_a.calls[1].request.headers["Authorization"] == "Bearer token-agent-a"
    assert route_b.calls[0].request.headers["Authorization"] == "Bearer token-agent-b"
    assert route_b.calls[1].request.headers["Authorization"] == "Bearer token-agent-b"


@responses.activate
@pytest.mark.asyncio
async def test_multi_deployment_router_decisions_apis(respx_mock: respx.MockRouter) -> None:
    token_resp_a: Final = responses.post(_TOKEN_URL_A, json={"access_token": "token-dec-a", "expires_in": 3600})
    token_resp_b: Final = responses.post(_TOKEN_URL_B, json={"access_token": "token-dec-b", "expires_in": 3600})

    route_a: Final = respx_mock.post(_DECISIONS_URL_A).respond(json=_DECISIONS_RESPONSE)
    route_b: Final = respx_mock.post(_DECISIONS_URL_B).respond(json=_DECISIONS_RESPONSE)

    cid_a: Final = f"dec-client-a-{uuid4().hex}"
    cid_b: Final = f"dec-client-b-{uuid4().hex}"

    router: Final = Router(
        model_list=[
            {
                "model_name": "workspace-a/decider",
                "litellm_params": {
                    "model": "databricks/ai_decide",
                    "api_base": _BASE_A,
                    "databricks_client_id": cid_a,
                    "databricks_client_secret": "secret-dec-a",
                },
            },
            {
                "model_name": "workspace-b/decider",
                "litellm_params": {
                    "model": "databricks/ai_decide",
                    "api_base": _BASE_B,
                    "databricks_client_id": cid_b,
                    "databricks_client_secret": "secret-dec-b",
                },
            },
        ]
    )

    res_a: Final = await router.asystemone(
        model="workspace-a/decider",
        state="review",
        questions={"is_defect": {"type": "noul", "instructions": "defect?"}},
    )
    assert res_a.answers["is_defect"] == NoulAnswer(type="noul", noul=0.95)
    assert token_resp_a.call_count == 1
    assert route_a.calls.last.request.headers["Authorization"] == "Bearer token-dec-a"

    res_b: Final = await router.adecisions(
        model="workspace-b/decider",
        input="review",
        questions=[{"type": "predicate", "name": "is_defect", "instructions": "defect?"}],
    )
    assert res_b.answers is not None
    assert route_b.calls.last.request.headers["Authorization"] == "Bearer token-dec-b"
    assert token_resp_b.call_count == 1


@responses.activate
@pytest.mark.asyncio
async def test_multi_deployment_router_static_api_key_precedence(respx_mock: respx.MockRouter) -> None:
    token_resp_a: Final = responses.post(_TOKEN_URL_A, json={"access_token": "token-a", "expires_in": 3600})
    token_resp_b: Final = responses.post(_TOKEN_URL_B, json={"access_token": "token-b", "expires_in": 3600})

    route_a: Final = respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    route_b: Final = respx_mock.post(_CHAT_URL_B).respond(json=_CHAT_RESPONSE_B)

    router: Final = Router(
        model_list=[
            {
                "model_name": "deployment-oauth",
                "litellm_params": {
                    "model": "databricks/dbrx-instruct",
                    "api_base": _BASE_A,
                    "databricks_client_id": "oauth-client-id",
                    "databricks_client_secret": "oauth-client-secret",
                },
            },
            {
                "model_name": "deployment-static-key",
                "litellm_params": {
                    "model": "databricks/dbrx-instruct",
                    "api_base": _BASE_B,
                    "api_key": "static-pat-key-b",
                    "databricks_client_id": "ignored-client-id",
                    "databricks_client_secret": "ignored-client-secret",
                },
            },
        ]
    )

    await router.acompletion(model="deployment-oauth", messages=[{"role": "user", "content": "hello a"}])
    assert token_resp_a.call_count == 1
    assert route_a.calls.last.request.headers["Authorization"] == "Bearer token-a"

    await router.acompletion(model="deployment-static-key", messages=[{"role": "user", "content": "hello b"}])
    assert token_resp_b.call_count == 0
    assert route_b.calls.last.request.headers["Authorization"] == "Bearer static-pat-key-b"


@responses.activate
@pytest.mark.asyncio
async def test_multi_deployment_router_credential_rotation(respx_mock: respx.MockRouter) -> None:
    token_resp: Final = responses.post(
        _TOKEN_URL_A,
        json={"access_token": "token-rotated", "expires_in": 3600},
    )
    respx_mock.post(_AGENT_URL_A).respond(json=_AGENT_RESPONSE_A)

    cid: Final = f"rot-client-{uuid4().hex}"

    router: Final = Router(
        model_list=[
            {
                "model_name": "agent-rot",
                "litellm_params": {
                    "model": "databricks_agent/my-agent",
                    "api_base": _BASE_A,
                    "databricks_client_id": cid,
                    "databricks_client_secret": "secret-v1",
                },
            }
        ]
    )
    await router.acompletion(model="agent-rot", messages=[{"role": "user", "content": "v1"}])
    assert token_resp.call_count == 1
    assert _decode_basic_auth(token_resp.calls[0].request.headers["Authorization"]) == (cid, "secret-v1")

    await router.acompletion(model="agent-rot", messages=[{"role": "user", "content": "v1 again"}])
    assert token_resp.call_count == 1

    router_rotated: Final = Router(
        model_list=[
            {
                "model_name": "agent-rot",
                "litellm_params": {
                    "model": "databricks_agent/my-agent",
                    "api_base": _BASE_A,
                    "databricks_client_id": cid,
                    "databricks_client_secret": "secret-v2-rotated",
                },
            }
        ]
    )
    await router_rotated.acompletion(model="agent-rot", messages=[{"role": "user", "content": "v2"}])
    assert token_resp.call_count == 2
    assert _decode_basic_auth(token_resp.calls[1].request.headers["Authorization"]) == (cid, "secret-v2-rotated")


@responses.activate
@pytest.mark.asyncio
async def test_multi_deployment_router_incomplete_credentials_isolated_failure(
    respx_mock: respx.MockRouter,
) -> None:
    token_resp_a: Final = responses.post(_TOKEN_URL_A, json={"access_token": "token-a", "expires_in": 3600})
    respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)

    router: Final = Router(
        model_list=[
            {
                "model_name": "valid-deployment",
                "litellm_params": {
                    "model": "databricks/dbrx-instruct",
                    "api_base": _BASE_A,
                    "databricks_client_id": "valid-id",
                    "databricks_client_secret": "valid-secret",
                },
            },
            {
                "model_name": "broken-deployment",
                "litellm_params": {
                    "model": "databricks/dbrx-instruct",
                    "api_base": _BASE_B,
                    "databricks_client_id": "lone-id-without-secret",
                },
            },
        ]
    )

    resp: Final = await router.acompletion(model="valid-deployment", messages=[{"role": "user", "content": "hi"}])
    assert resp.choices[0].message.content == "from workspace a"
    assert token_resp_a.call_count == 1

    with pytest.raises(litellm.BadRequestError, match="Incomplete Databricks OAuth credentials"):
        await router.acompletion(model="broken-deployment", messages=[{"role": "user", "content": "hi"}])

    resp2: Final = await router.acompletion(model="valid-deployment", messages=[{"role": "user", "content": "hi"}])
    assert resp2.choices[0].message.content == "from workspace a"


@responses.activate
@pytest.mark.asyncio
async def test_multi_deployment_router_os_environ_resolution(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("ENV_CLIENT_ID_A", "dyn-client-id-a")
    monkeypatch.setenv("ENV_CLIENT_SECRET_A", "dyn-secret-a")

    token_resp: Final = responses.post(_TOKEN_URL_A, json={"access_token": "dyn-token-a", "expires_in": 3600})
    route_a: Final = respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)

    router: Final = Router(
        model_list=[
            {
                "model_name": "dyn-model",
                "litellm_params": {
                    "model": "databricks/dbrx-instruct",
                    "api_base": _BASE_A,
                    "databricks_client_id": "os.environ/ENV_CLIENT_ID_A",
                    "databricks_client_secret": "os.environ/ENV_CLIENT_SECRET_A",
                },
            }
        ]
    )

    resp: Final = await router.acompletion(model="dyn-model", messages=[{"role": "user", "content": "hi"}])
    assert resp.choices[0].message.content == "from workspace a"
    assert token_resp.call_count == 1
    assert _decode_basic_auth(token_resp.calls[0].request.headers["Authorization"]) == (
        "dyn-client-id-a",
        "dyn-secret-a",
    )
    assert route_a.calls.last.request.headers["Authorization"] == "Bearer dyn-token-a"


@responses.activate
@pytest.mark.asyncio
async def test_multi_deployment_router_deployment_oauth_overrides_ambient_global_api_key(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("DATABRICKS_API_KEY", "ambient-global-pat-leak")

    token_resp: Final = responses.post(_TOKEN_URL_A, json={"access_token": "token-dep-oauth", "expires_in": 3600})
    route_a: Final = respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)

    router: Final = Router(
        model_list=[
            {
                "model_name": "oauth-model",
                "litellm_params": {
                    "model": "databricks/dbrx-instruct",
                    "api_base": _BASE_A,
                    "databricks_client_id": "dep-client-id",
                    "databricks_client_secret": "dep-client-secret",
                },
            }
        ]
    )

    resp: Final = await router.acompletion(model="oauth-model", messages=[{"role": "user", "content": "hi"}])
    assert resp.choices[0].message.content == "from workspace a"
    assert token_resp.call_count == 1
    assert route_a.calls.last.request.headers["Authorization"] == "Bearer token-dep-oauth"


def _token_endpoint_accepting(accepted: tuple[str, str]) -> None:
    def answer(request: object) -> tuple[int, dict[str, str], str]:
        sent: Final = _decode_basic_auth(getattr(request, "headers")["Authorization"])
        if sent == accepted:
            return 200, {}, '{"access_token": "token-a", "expires_in": 3600}'
        return 401, {}, '{"error": "invalid_client"}'

    responses.add_callback(responses.POST, _TOKEN_URL_A, callback=answer)


def _oauth_router(litellm_params: dict[str, str]) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "oauth-model",
                "litellm_params": {"model": "databricks/dbrx-instruct", "api_base": _BASE_A, **litellm_params},
            }
        ]
    )


@responses.activate
@pytest.mark.asyncio
async def test_router_default_azure_pair_never_reaches_databricks(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "global-id")
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "global-secret")
    _token_endpoint_accepting(("global-id", "global-secret"))
    chat: Final = respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = Router(
        model_list=[
            {"model_name": "oauth-model", "litellm_params": {"model": "databricks/dbrx-instruct", "api_base": _BASE_A}}
        ],
        default_litellm_params={"client_id": "azure-app-id", "client_secret": "azure-app-secret"},
    )

    response: Final = await router.acompletion(model="oauth-model", messages=[{"role": "user", "content": "hi"}])

    assert response.choices[0].message.content == "from workspace a"
    assert b"azure-app-secret" not in chat.calls.last.request.content


@responses.activate
@pytest.mark.asyncio
@pytest.mark.parametrize("configured_in", ["deployment", "environment"])
async def test_caller_oauth_pair_rejection_leaves_the_shared_deployment_routable(
    configured_in: str, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    if configured_in == "environment":
        monkeypatch.setenv("DATABRICKS_CLIENT_ID", "configured-id")
        monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "configured-secret")
    _token_endpoint_accepting(("configured-id", "configured-secret"))
    respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = _oauth_router(
        {"databricks_client_id": "configured-id", "databricks_client_secret": "configured-secret"}
        if configured_in == "deployment"
        else {}
    )

    with pytest.raises(litellm.AuthenticationError):
        await router.acompletion(
            model="oauth-model",
            messages=[{"role": "user", "content": "hi"}],
            databricks_client_id="caller-id",
            databricks_client_secret="caller-secret",
        )

    response: Final = await router.acompletion(model="oauth-model", messages=[{"role": "user", "content": "hi"}])

    assert response.choices[0].message.content == "from workspace a"


@responses.activate
@pytest.mark.asyncio
async def test_caller_oauth_pair_inference_401_leaves_the_shared_deployment_routable(
    respx_mock: respx.MockRouter,
) -> None:
    tokens: Final = {("configured-id", "configured-secret"): "token-a", ("caller-id", "caller-secret"): "token-caller"}

    def mint(request: object) -> tuple[int, dict[str, str], str]:
        token: Final = tokens[_decode_basic_auth(getattr(request, "headers")["Authorization"])]
        return 200, {}, f'{{"access_token": "{token}", "expires_in": 3600}}'

    def serve(request: httpx.Request) -> httpx.Response:
        if request.headers["Authorization"] == "Bearer token-caller":
            return httpx.Response(401, json={"error_code": "CALLER_REJECTED", "message": "caller rejected"})
        return httpx.Response(200, json=_CHAT_RESPONSE_A)

    responses.add_callback(responses.POST, _TOKEN_URL_A, callback=mint)
    respx_mock.post(_CHAT_URL_A).mock(side_effect=serve)
    router: Final = _oauth_router(
        {"databricks_client_id": "configured-id", "databricks_client_secret": "configured-secret"}
    )

    with pytest.raises(litellm.AuthenticationError):
        await router.acompletion(
            model="oauth-model",
            messages=[{"role": "user", "content": "hi"}],
            databricks_client_id="caller-id",
            databricks_client_secret="caller-secret",
            num_retries=0,
        )

    response: Final = await router.acompletion(model="oauth-model", messages=[{"role": "user", "content": "hi"}])

    assert response.choices[0].message.content == "from workspace a"


_CALLER_BASE: Final = "https://caller.example/serving-endpoints"
_CALLER_TOKEN_URL: Final = "https://caller.example/oidc/v1/token"
_CONFIGURED_PAIR: Final = MappingProxyType(
    {"databricks_client_id": "configured-id", "databricks_client_secret": "configured-secret"}
)


@responses.activate
@pytest.mark.asyncio
@pytest.mark.parametrize("configured_in", ["deployment", "router_defaults"])
async def test_caller_api_base_never_receives_the_configured_oauth_pair(
    configured_in: str, respx_mock: respx.MockRouter
) -> None:
    caller_token: Final = responses.post(_CALLER_TOKEN_URL, json={"access_token": "caller-token", "expires_in": 3600})
    respx_mock.post(f"{_CALLER_BASE}/chat/completions").respond(json=_CHAT_RESPONSE_A)
    router: Final = Router(
        model_list=[
            {
                "model_name": "oauth-model",
                "litellm_params": {
                    "model": "databricks/dbrx-instruct",
                    "api_base": _BASE_A,
                    **(_CONFIGURED_PAIR if configured_in == "deployment" else {}),
                },
            }
        ],
        default_litellm_params=dict(_CONFIGURED_PAIR) if configured_in == "router_defaults" else None,
    )

    with pytest.raises(litellm.APIConnectionError):
        await router.acompletion(
            model="oauth-model",
            messages=[{"role": "user", "content": "hi"}],
            api_base=_CALLER_BASE,
            num_retries=0,
        )

    assert caller_token.call_count == 0


@responses.activate
@pytest.mark.asyncio
async def test_caller_api_base_with_its_own_oauth_pair_mints_there(respx_mock: respx.MockRouter) -> None:
    caller_token: Final = responses.post(_CALLER_TOKEN_URL, json={"access_token": "caller-token", "expires_in": 3600})
    chat: Final = respx_mock.post(f"{_CALLER_BASE}/chat/completions").respond(json=_CHAT_RESPONSE_A)
    router: Final = _oauth_router(dict(_CONFIGURED_PAIR))

    response: Final = await router.acompletion(
        model="oauth-model",
        messages=[{"role": "user", "content": "hi"}],
        api_base=_CALLER_BASE,
        databricks_client_id="caller-id",
        databricks_client_secret="caller-secret",
    )

    assert response.choices[0].message.content == "from workspace a"
    assert _decode_basic_auth(caller_token.calls[0].request.headers["Authorization"]) == ("caller-id", "caller-secret")
    assert chat.calls.last.request.headers["Authorization"] == "Bearer caller-token"


@responses.activate
@pytest.mark.asyncio
async def test_caller_pair_replaces_a_configured_api_key(respx_mock: respx.MockRouter) -> None:
    _token_endpoint_accepting(("caller-id", "caller-secret"))
    chat: Final = respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = _oauth_router({"api_key": "deployment-pat"})

    response: Final = await router.acompletion(
        model="oauth-model",
        messages=[{"role": "user", "content": "hi"}],
        databricks_client_id="caller-id",
        databricks_client_secret="caller-secret",
    )

    assert response.choices[0].message.content == "from workspace a"
    assert chat.calls.last.request.headers["Authorization"] == "Bearer token-a"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("router_defaults", "caller_provider"),
    [({}, {"custom_llm_provider": "openai"}), ({"custom_llm_provider": "openai"}, {})],
    ids=["caller_provider", "router_default_provider"],
)
async def test_caller_pair_keeps_the_configured_api_key_when_the_call_switches_the_provider(
    router_defaults: dict[str, str],
    caller_provider: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "proxy-env-openai-key")
    chat: Final = respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = Router(
        model_list=[
            {
                "model_name": "oauth-model",
                "litellm_params": {
                    "model": "databricks/dbrx-instruct",
                    "api_base": _BASE_A,
                    "api_key": "deployment-pat",
                },
            }
        ],
        default_litellm_params=router_defaults,
    )

    _ = await router.acompletion(
        model="oauth-model",
        messages=[{"role": "user", "content": "hi"}],
        databricks_client_id="caller-id",
        databricks_client_secret="caller-secret",
        **caller_provider,
    )

    assert chat.calls.last.request.headers["Authorization"] == "Bearer deployment-pat"


@responses.activate
@pytest.mark.asyncio
@pytest.mark.parametrize("configured", ["api_key", "pair"])
async def test_caller_half_pair_never_mixes_with_configured_credentials(
    configured: str, respx_mock: respx.MockRouter
) -> None:
    _token_endpoint_accepting(("caller-id", "configured-secret"))
    chat: Final = respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = _oauth_router({"api_key": "deployment-pat"} if configured == "api_key" else dict(_CONFIGURED_PAIR))

    with pytest.raises(litellm.BadRequestError, match="missing databricks_client_secret"):
        await router.acompletion(
            model="oauth-model",
            messages=[{"role": "user", "content": "hi"}],
            databricks_client_id="caller-id",
            num_retries=0,
        )

    assert len(responses.calls) == 0
    assert not chat.called


def _stored_credential(monkeypatch: pytest.MonkeyPatch, values: dict[str, str]) -> None:
    from litellm.models.credentials import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [CredentialItem(credential_name="dbx-stored", credential_values=values, credential_info={})],
    )


@responses.activate
@pytest.mark.asyncio
async def test_caller_api_base_never_receives_a_stored_oauth_pair(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _stored_credential(monkeypatch, dict(_CONFIGURED_PAIR))
    caller_token: Final = responses.post(_CALLER_TOKEN_URL, json={"access_token": "caller-token", "expires_in": 3600})
    respx_mock.post(f"{_CALLER_BASE}/chat/completions").respond(json=_CHAT_RESPONSE_A)
    router: Final = _oauth_router({"litellm_credential_name": "dbx-stored"})

    with pytest.raises(litellm.APIConnectionError):
        await router.acompletion(
            model="oauth-model",
            messages=[{"role": "user", "content": "hi"}],
            api_base=_CALLER_BASE,
            num_retries=0,
        )

    assert caller_token.call_count == 0


@responses.activate
@pytest.mark.asyncio
async def test_caller_pair_replaces_a_stored_api_key_and_keeps_its_endpoint(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _stored_credential(monkeypatch, {"api_key": "stored-pat", "api_base": _BASE_A})
    _token_endpoint_accepting(("caller-id", "caller-secret"))
    chat: Final = respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = Router(
        model_list=[
            {
                "model_name": "oauth-model",
                "litellm_params": {"model": "databricks/dbrx-instruct", "litellm_credential_name": "dbx-stored"},
            }
        ]
    )

    response: Final = await router.acompletion(
        model="oauth-model",
        messages=[{"role": "user", "content": "hi"}],
        databricks_client_id="caller-id",
        databricks_client_secret="caller-secret",
    )

    assert response.choices[0].message.content == "from workspace a"
    assert chat.calls.last.request.headers["Authorization"] == "Bearer token-a"


@responses.activate
@pytest.mark.asyncio
async def test_caller_pair_is_never_replaced_by_a_stored_pair_beside_a_stored_api_key(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _stored_credential(monkeypatch, {"api_key": "stored-pat", **_CONFIGURED_PAIR})
    _token_endpoint_accepting(("configured-id", "configured-secret"))
    chat: Final = respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = _oauth_router({"litellm_credential_name": "dbx-stored"})

    with pytest.raises(litellm.AuthenticationError):
        await router.acompletion(
            model="oauth-model",
            messages=[{"role": "user", "content": "hi"}],
            databricks_client_id="caller-id",
            databricks_client_secret="caller-secret",
            num_retries=0,
        )

    assert _decode_basic_auth(responses.calls[0].request.headers["Authorization"]) == ("caller-id", "caller-secret")
    assert not chat.called


@responses.activate
@pytest.mark.asyncio
async def test_caller_half_pair_never_mixes_with_a_stored_pair(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _stored_credential(monkeypatch, dict(_CONFIGURED_PAIR))
    _token_endpoint_accepting(("caller-id", "configured-secret"))
    chat: Final = respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = _oauth_router({"litellm_credential_name": "dbx-stored"})

    with pytest.raises(litellm.BadRequestError, match="missing databricks_client_secret"):
        await router.acompletion(
            model="oauth-model",
            messages=[{"role": "user", "content": "hi"}],
            databricks_client_id="caller-id",
            num_retries=0,
        )

    assert len(responses.calls) == 0
    assert not chat.called


@responses.activate
@pytest.mark.asyncio
@pytest.mark.parametrize("blank", ["", None])
async def test_blank_caller_pair_keeps_the_configured_pair(blank: str | None, respx_mock: respx.MockRouter) -> None:
    _token_endpoint_accepting(("configured-id", "configured-secret"))
    respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = _oauth_router(dict(_CONFIGURED_PAIR))

    response: Final = await router.acompletion(
        model="oauth-model",
        messages=[{"role": "user", "content": "hi"}],
        databricks_client_id=blank,
        databricks_client_secret=blank,
    )

    assert response.choices[0].message.content == "from workspace a"


@responses.activate
@pytest.mark.asyncio
async def test_caller_pair_sharing_the_router_default_client_id_is_used_whole(respx_mock: respx.MockRouter) -> None:
    _token_endpoint_accepting(("configured-id", "caller-secret"))
    chat: Final = respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = Router(
        model_list=[
            {"model_name": "oauth-model", "litellm_params": {"model": "databricks/dbrx-instruct", "api_base": _BASE_A}}
        ],
        default_litellm_params=dict(_CONFIGURED_PAIR),
    )

    response: Final = await router.acompletion(
        model="oauth-model",
        messages=[{"role": "user", "content": "hi"}],
        databricks_client_id="configured-id",
        databricks_client_secret="caller-secret",
    )

    assert response.choices[0].message.content == "from workspace a"
    assert chat.calls.last.request.headers["Authorization"] == "Bearer token-a"


def _pat_deployment() -> dict[str, object]:
    return {
        "model_name": "pat-model",
        "litellm_params": {"model": "databricks/dbrx-instruct", "api_base": _BASE_A, "api_key": "deployment-pat"},
    }


def _proxy_logging_obj() -> litellm_logging.Logging:
    return litellm_logging.Logging(
        model="prompt-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id=str(uuid4()),
        function_id="prompt-call",
    )


def _prompt_router(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prompt_params: dict[str, object],
    template_model: str | None = None,
    **router_kwargs: object,
) -> Router:
    model_line: Final = f"model: {template_model}\n" if template_model else ""
    _ = (tmp_path / "brief.prompt").write_text(
        f"---\n{model_line}input:\n  schema:\n    question: string\n---\nUser: {{{{question}}}}\n"
    )
    monkeypatch.setattr(litellm, "global_prompt_directory", str(tmp_path))
    monkeypatch.setattr(litellm_logging, "_in_memory_loggers", [])
    return Router(
        model_list=[
            _pat_deployment(),
            {"model_name": "prompt-model", "litellm_params": {"prompt_id": "brief", **prompt_params}},
        ],
        **router_kwargs,  # pyright: ignore[reportArgumentType]  # Router's keyword arguments, as each test sets them
    )


@responses.activate
def test_router_chat_completions_keep_the_deployment_api_key_over_a_router_default_pair(
    respx_mock: respx.MockRouter,
) -> None:
    chat: Final = respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = Router(model_list=[_pat_deployment()], default_litellm_params=dict(_CONFIGURED_PAIR))

    router_chat: Final = router.chat  # pyright: ignore[reportAttributeAccessIssue]  # served by Router.__getattr__
    response: Final = router_chat.completions.create(
        model="pat-model", messages=[{"role": "user", "content": "hi"}]
    )

    assert response.choices[0].message.content == "from workspace a"
    assert chat.calls.last.request.headers["Authorization"] == "Bearer deployment-pat"


@responses.activate
def test_router_chat_completions_never_mix_a_caller_half_pair_with_the_router_default_pair(
    respx_mock: respx.MockRouter,
) -> None:
    _token_endpoint_accepting(("configured-id", "configured-secret"))
    respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = Router(
        model_list=[
            {"model_name": "oauth-model", "litellm_params": {"model": "databricks/dbrx-instruct", "api_base": _BASE_A}}
        ],
        default_litellm_params=dict(_CONFIGURED_PAIR),
    )

    with pytest.raises(litellm.BadRequestError):
        router.chat.completions.create(  # pyright: ignore[reportAttributeAccessIssue]  # served by Router.__getattr__
            model="oauth-model",
            messages=[{"role": "user", "content": "hi"}],
            databricks_client_id="caller-id",
            num_retries=0,
        )


@responses.activate
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt_params", "router_kwargs"),
    [
        ({"model": "dotprompt/pat-model"}, {"default_litellm_params": dict(_CONFIGURED_PAIR)}),
        ({"model": "dotprompt/pat-model", **_CONFIGURED_PAIR}, {}),
    ],
    ids=["router_default_pair", "prompt_deployment_pair"],
)
async def test_prompt_deployment_target_keeps_its_api_key_over_a_configured_pair(
    prompt_params: dict[str, object],
    router_kwargs: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    chat: Final = respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = _prompt_router(tmp_path, monkeypatch, prompt_params, **router_kwargs)

    response: Final = await router.acompletion(
        model="prompt-model",
        messages=[{"role": "user", "content": "hi"}],
        prompt_variables={"question": "hi"},
        litellm_logging_obj=_proxy_logging_obj(),
    )

    assert response.choices[0].message.content == "from workspace a"
    assert chat.calls.last.request.headers["Authorization"] == "Bearer deployment-pat"


@responses.activate
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt_params", "router_kwargs", "request_kwargs"),
    [
        ({"model": "dotprompt/pat-model"}, {"default_litellm_params": dict(_CONFIGURED_PAIR)}, {}),
        (
            {"model": "dotprompt/pat-model"},
            {"default_litellm_params": dict(_CONFIGURED_PAIR)},
            {"databricks_client_id": "caller-id"},
        ),
        (
            {"model": "dotprompt/pat-model"},
            {"default_litellm_params": dict(_CONFIGURED_PAIR)},
            {"databricks_client_secret": "caller-secret"},
        ),
        ({"model": "dotprompt/pat-model", **_CONFIGURED_PAIR}, {}, {}),
        ({"model": "dotprompt/databricks/dbrx-instruct", "api_base": _BASE_A, **_CONFIGURED_PAIR}, {}, {}),
    ],
    ids=[
        "routed_target_with_router_default_pair",
        "routed_target_with_a_caller_client_id_alone",
        "routed_target_with_a_caller_client_secret_alone",
        "routed_target_with_prompt_deployment_pair",
        "direct_call_with_prompt_deployment_pair",
    ],
)
async def test_prompt_deployment_never_sends_a_configured_pair_to_a_caller_api_base(
    prompt_params: dict[str, object],
    router_kwargs: dict[str, object],
    request_kwargs: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    caller_token: Final = responses.post(_CALLER_TOKEN_URL, json={"access_token": "caller-token", "expires_in": 3600})
    respx_mock.post(f"{_CALLER_BASE}/chat/completions").respond(json=_CHAT_RESPONSE_A)
    router: Final = _prompt_router(tmp_path, monkeypatch, prompt_params, **router_kwargs)

    with contextlib.suppress(litellm.APIConnectionError, litellm.BadRequestError):
        await router.acompletion(
            model="prompt-model",
            messages=[{"role": "user", "content": "hi"}],
            prompt_variables={"question": "hi"},
            litellm_logging_obj=_proxy_logging_obj(),
            api_base=_CALLER_BASE,
            num_retries=0,
            **request_kwargs,
        )

    assert caller_token.call_count == 0


@responses.activate
@pytest.mark.asyncio
async def test_prompt_deployment_direct_call_keeps_its_pair_at_a_router_default_api_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _token_endpoint_accepting(("configured-id", "configured-secret"))
    chat: Final = respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = _prompt_router(
        tmp_path,
        monkeypatch,
        {"model": "dotprompt/databricks/dbrx-instruct", **_CONFIGURED_PAIR},
        default_litellm_params={"api_base": _BASE_A},
    )

    response: Final = await router.acompletion(
        model="prompt-model",
        messages=[{"role": "user", "content": "hi"}],
        prompt_variables={"question": "hi"},
        litellm_logging_obj=_proxy_logging_obj(),
    )

    assert response.choices[0].message.content == "from workspace a"
    assert chat.calls.last.request.headers["Authorization"] == "Bearer token-a"


@responses.activate
@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["oauth-model", "prompt-model"])
async def test_router_defaults_never_supply_the_databricks_pair(
    model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    token: Final = responses.post(_TOKEN_URL_A, json={"access_token": "token-a", "expires_in": 3600})
    respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = _prompt_router(
        tmp_path,
        monkeypatch,
        {"model": "dotprompt/databricks/dbrx-instruct", "api_base": _BASE_A},
        default_litellm_params=dict(_CONFIGURED_PAIR),
    )
    router.add_deployment(  # pyright: ignore[reportAttributeAccessIssue]  # served by Router.__getattr__
        Deployment(
            model_name="oauth-model",
            litellm_params=LiteLLM_Params(model="databricks/dbrx-instruct", api_base=_BASE_A),
        )
    )

    with pytest.raises(litellm.APIConnectionError):
        await router.acompletion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            prompt_variables={"question": "hi"},
            litellm_logging_obj=_proxy_logging_obj(),
            num_retries=0,
        )

    assert token.call_count == 0


@responses.activate
def test_router_chat_completions_use_a_caller_pair_over_a_router_default_api_key(
    respx_mock: respx.MockRouter,
) -> None:
    _token_endpoint_accepting(("caller-id", "caller-secret"))
    chat: Final = respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = Router(
        model_list=[
            {"model_name": "oauth-model", "litellm_params": {"model": "databricks/dbrx-instruct", "api_base": _BASE_A}}
        ],
        default_litellm_params={"api_key": "router-default-pat"},
    )

    router_chat: Final = router.chat  # pyright: ignore[reportAttributeAccessIssue]  # served by Router.__getattr__
    response: Final = router_chat.completions.create(
        model="oauth-model",
        messages=[{"role": "user", "content": "hi"}],
        databricks_client_id="caller-id",
        databricks_client_secret="caller-secret",
    )

    assert response.choices[0].message.content == "from workspace a"
    assert chat.calls.last.request.headers["Authorization"] == "Bearer token-a"


@responses.activate
@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["chat", "multi_deployment_group", "text_completion", "sync_completion"])
@pytest.mark.parametrize(
    ("named_model", "template_model"),
    [
        ("dotprompt/databricks/dbrx-instruct", None),
        ("dotprompt/openai/gpt-4o-mini", "databricks/dbrx-instruct"),
        ("openai/gpt-4o-mini", "databricks/dbrx-instruct"),
    ],
    ids=["named_databricks_model", "template_databricks_model", "prompt_id_on_another_provider"],
)
@pytest.mark.parametrize(
    "request_kwargs",
    [{"api_base": _CALLER_BASE}, {"databricks_client_id": "caller-id"}],
    ids=["caller_api_base", "caller_client_id_alone"],
)
async def test_prompt_deployment_outside_the_prompt_hop_never_sends_its_pair_where_the_caller_chose(
    entry: str,
    named_model: str,
    template_model: str | None,
    request_kwargs: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    caller_token: Final = responses.post(_CALLER_TOKEN_URL, json={"access_token": "caller-token", "expires_in": 3600})
    workspace_token: Final = responses.post(_TOKEN_URL_A, json={"access_token": "token-a", "expires_in": 3600})
    for base in (_CALLER_BASE, _BASE_A):
        respx_mock.post(f"{base}/chat/completions").respond(json=_CHAT_RESPONSE_A)
        respx_mock.post(f"{base}/completions").respond(json=_CHAT_RESPONSE_A)
    prompt_deployment: Final = {
        "model_name": "prompt-model",
        "litellm_params": {"model": named_model, "prompt_id": "brief", "api_base": _BASE_A, **_CONFIGURED_PAIR},
    }
    router: Final = _prompt_router(
        tmp_path, monkeypatch, dict(prompt_deployment["litellm_params"]), template_model=template_model
    )
    monkeypatch.setattr(litellm, "callbacks", [DotpromptManager(prompt_directory=str(tmp_path))])
    if entry == "multi_deployment_group":
        router.add_deployment(  # pyright: ignore[reportAttributeAccessIssue]  # served by Router.__getattr__
            Deployment.model_validate(prompt_deployment)
        )
    request: Final = {"model": "prompt-model", "prompt_variables": {"question": "hi"}, **request_kwargs}

    with contextlib.suppress(litellm.APIConnectionError, litellm.BadRequestError):
        if entry == "text_completion":
            await router.atext_completion(prompt="hi", num_retries=0, **request)
        elif entry == "sync_completion":
            await asyncio.to_thread(
                router.completion, messages=[{"role": "user", "content": "hi"}], num_retries=0, **request
            )
        else:
            await router.acompletion(
                messages=[{"role": "user", "content": "hi"}],
                litellm_logging_obj=_proxy_logging_obj(),
                num_retries=0,
                **request,
            )

    assert caller_token.call_count == 0
    assert ("caller-id", "configured-secret") not in [
        _decode_basic_auth(call.request.headers["Authorization"]) for call in workspace_token.calls
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["chat", "text_completion", "sync_completion"])
@pytest.mark.parametrize(
    ("named_model", "template_model"),
    [
        ("dotprompt/openai/gpt-4o-mini", None),
        ("dotprompt/databricks/dbrx-instruct", "openai/gpt-4o-mini"),
        ("openai/databricks/dbrx-instruct", None),
    ],
    ids=["openai_prompt", "databricks_named_prompt_rendering_openai", "openai_model_id_naming_databricks"],
)
async def test_caller_pair_never_strips_the_key_of_a_prompt_that_renders_to_another_provider(
    entry: str,
    named_model: str,
    template_model: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    openai_reply: Final = {**_CHAT_RESPONSE_A, "model": "gpt-4o-mini"}
    chat: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").respond(json=openai_reply)
    completions: Final = respx_mock.post("https://api.openai.com/v1/completions").respond(
        json={
            **openai_reply,
            "object": "text_completion",
            "choices": [{"index": 0, "text": "ok", "finish_reason": "stop"}],
        }
    )
    router: Final = _prompt_router(
        tmp_path, monkeypatch, {"model": named_model, "api_key": "deployment-openai-key"}, template_model=template_model
    )
    monkeypatch.setattr(litellm, "callbacks", [DotpromptManager(prompt_directory=str(tmp_path))])
    request: Final = {
        "model": "prompt-model",
        "prompt_variables": {"question": "hi"},
        "databricks_client_id": "caller-id",
        "databricks_client_secret": "caller-secret",
        "num_retries": 0,
    }

    with contextlib.suppress(litellm.APIConnectionError, litellm.BadRequestError):
        if entry == "text_completion":
            await router.atext_completion(prompt="hi", **request)
        elif entry == "sync_completion":
            await asyncio.to_thread(router.completion, messages=[{"role": "user", "content": "hi"}], **request)
        else:
            await router.acompletion(
                messages=[{"role": "user", "content": "hi"}], litellm_logging_obj=_proxy_logging_obj(), **request
            )

    sent: Final = [call.request.headers["Authorization"] for call in (*chat.calls, *completions.calls)]
    assert sent == ["Bearer deployment-openai-key"]


@responses.activate
@pytest.mark.asyncio
async def test_configured_oauth_pair_rejection_cools_down_the_deployment(respx_mock: respx.MockRouter) -> None:
    _token_endpoint_accepting(("configured-id", "rotated-secret"))
    respx_mock.post(_CHAT_URL_A).respond(json=_CHAT_RESPONSE_A)
    router: Final = _oauth_router(
        {"databricks_client_id": "configured-id", "databricks_client_secret": "revoked-secret"}
    )

    with pytest.raises(litellm.AuthenticationError):
        await router.acompletion(model="oauth-model", messages=[{"role": "user", "content": "hi"}])

    with pytest.raises(litellm.RouterRateLimitError) as excinfo:
        await router.acompletion(model="oauth-model", messages=[{"role": "user", "content": "hi"}])

    assert excinfo.value.all_deployments_in_cooldown is True
