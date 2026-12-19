import json
from collections.abc import Iterator, Mapping
from typing import Final

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

import litellm
from litellm.types.utils import CredentialItem, admin_api_key_secret_reference
from tests.test_litellm_rust.messages.data import MESSAGES, MESSAGES_RESPONSE, call
from tests.test_litellm_rust.support.recording_server import RecordingServer, ResponseSpec, recording_service
from tests.test_litellm_rust.support.routing import assert_served_natively

pytestmark = pytest.mark.requires_rust_extension

CAPABILITY_MODEL: Final = "claude-test-runtime-capabilities"
CLAMP_MODEL: Final = "claude-test-max-tokens-clamp"


def sent(server: RecordingServer) -> tuple[dict[str, object], dict[str, str]]:
    assert_served_natively(server)
    request: Final = server.requests[0]
    assert isinstance(request.body, dict)
    return request.body, request.headers


def capabilities(monkeypatch: pytest.MonkeyPatch, *, sampling: bool) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        CAPABILITY_MODEL,
        {"litellm_provider": "anthropic", "mode": "chat", "supports_sampling_params": sampling},
    )


@pytest.mark.parametrize(
    ("model", "sent_id"),
    [
        pytest.param("anthropic/claude-sonnet-5", "functions.Bash:0", id="claude-name"),
        pytest.param("anthropic/kimi-k2", "functions.Bash:0", id="other-model"),
    ],
)
@pytest.mark.asyncio
async def test_replayed_tool_ids_are_kept_for_any_model_name_on_a_custom_base(
    server: RecordingServer, model: str, sent_id: str
) -> None:
    history: Final = [
        {"role": "user", "content": "run it"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": ""},
                {
                    "type": "tool_use",
                    "id": "functions.Bash:0",
                    "name": "Bash",
                    "input": {},
                    "provider_specific_fields": {"x": 1},
                },
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "functions.Bash:0", "content": "ok"}]},
    ]

    await call(server, model=model, messages=history)

    body, _ = sent(server)
    assert body["messages"] == [
        {"role": "user", "content": "run it"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": sent_id, "name": "Bash", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": sent_id, "content": "ok"}]},
    ]


@pytest.mark.asyncio
async def test_a_success_body_that_is_not_a_message_passes_through(server: RecordingServer) -> None:
    overloaded: Final = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    server.default_response = ResponseSpec(body=overloaded)

    response: Final = await call(server)

    assert_served_natively(server, response)
    assert isinstance(response, dict)
    assert {name: value for name, value in response.items() if name != "_hidden_params"} == {
        **overloaded,
        "stop_sequence": None,
    }


@pytest.mark.asyncio
async def test_provider_specific_headers_scoped_to_anthropic_reach_the_wire(server: RecordingServer) -> None:
    await call(
        server,
        provider_specific_header=[
            {"custom_llm_provider": "anthropic, azure_ai", "extra_headers": {"x-scoped": "yes"}},
            {"custom_llm_provider": "openai", "extra_headers": {"x-other": "no"}},
        ],
    )

    _, headers = sent(server)
    assert headers["x-scoped"] == "yes"
    assert "x-other" not in headers


@pytest.mark.asyncio
async def test_scoped_headers_override_extra_headers_which_override_forwarded_headers(server: RecordingServer) -> None:
    await call(
        server,
        headers={"x-priority": "forwarded", "x-forwarded-only": "kept"},
        extra_headers={"x-priority": "extra", "x-extra-only": "kept"},
        provider_specific_header={"custom_llm_provider": "anthropic", "extra_headers": {"x-priority": "scoped"}},
    )

    _, headers = sent(server)
    assert {name: headers.get(name) for name in ("x-priority", "x-forwarded-only", "x-extra-only")} == {
        "x-priority": "scoped",
        "x-forwarded-only": "kept",
        "x-extra-only": "kept",
    }


@pytest.mark.asyncio
async def test_model_capabilities_are_read_from_model_cost_at_call_time(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.expected_requests = 2
    model: Final = f"anthropic/{CAPABILITY_MODEL}"

    capabilities(monkeypatch, sampling=True)
    await call(server, model=model, temperature=0.2, drop_params=True)
    capabilities(monkeypatch, sampling=False)
    await call(server, model=model, temperature=0.2, drop_params=True)

    assert_served_natively(server, count=2)
    first, second = (request.body for request in server.requests)
    assert isinstance(first, dict)
    assert first["temperature"] == 0.2
    assert second == {name: value for name, value in first.items() if name != "temperature"}


@pytest.mark.asyncio
async def test_global_drop_params_drops_unsupported_params(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    capabilities(monkeypatch, sampling=False)
    monkeypatch.setattr(litellm, "drop_params", True)

    await call(server, model=f"anthropic/{CAPABILITY_MODEL}", top_k=5)

    body, _ = sent(server)
    assert "top_k" not in body


@pytest.mark.asyncio
async def test_unsupported_params_are_rejected_before_io_without_drop_params(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    capabilities(monkeypatch, sampling=False)
    monkeypatch.setattr(litellm, "drop_params", False)
    server.expected_requests = 0

    with pytest.raises(litellm.BadRequestError, match="top_k"):
        await call(server, model=f"anthropic/{CAPABILITY_MODEL}", top_k=5)

    assert server.requests == []


@pytest.mark.asyncio
async def test_optional_positional_body_parameters_reach_the_wire(server: RecordingServer) -> None:
    metadata: Final = {"user_id": "caller"}
    args: Final = (16, list(MESSAGES), "anthropic/claude-test", metadata, None, False, "Be brief", 0.25)

    response: Final = await litellm.anthropic_messages(*args, api_key="test-key", api_base=server.base_url)

    assert isinstance(response, dict)
    assert response["id"] == MESSAGES_RESPONSE["id"]
    body, _ = sent(server)
    assert (body["metadata"], body["system"], body["temperature"]) == (args[3], args[6], args[7])


@pytest.mark.asyncio
async def test_modify_params_clamps_a_positional_max_tokens_like_its_keyword_twin(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.expected_requests = 2
    monkeypatch.setattr(litellm, "modify_params", True)
    monkeypatch.setitem(
        litellm.model_cost,
        CLAMP_MODEL,
        {"litellm_provider": "anthropic", "mode": "chat", "max_input_tokens": 200_000, "max_output_tokens": 1_000},
    )
    model: Final = f"anthropic/{CLAMP_MODEL}"

    await litellm.anthropic_messages(
        max_tokens=500_000, messages=list(MESSAGES), model=model, api_key="test-key", api_base=server.base_url
    )
    await litellm.anthropic_messages(500_000, list(MESSAGES), model, api_key="test-key", api_base=server.base_url)

    assert_served_natively(server, count=2)
    bodies: Final = [request.body for request in server.requests]
    assert [body["max_tokens"] for body in bodies if isinstance(body, dict)] == [1_000, 1_000]


@pytest.mark.asyncio
async def test_the_secret_behind_an_admin_oidc_env_api_key_reaches_the_provider(
    server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_SA_TOKEN", "env-token")
    reference: Final = admin_api_key_secret_reference(
        {"api_key": "oidc/env/ANTHROPIC_SA_TOKEN", "api_base": server.base_url}
    )["api_key"]

    await call(server, api_key=reference)

    _, headers = sent(server)
    assert headers["x-api-key"] == "env-token"


EFFORT_ONLY_SYSTEM_TURN: Final = {"role": "system", "content": [], "output_config": {"effort": "low"}}


@pytest.mark.parametrize(
    ("in_cost_map", "model_info", "sent_system"),
    [
        pytest.param(True, None, [EFFORT_ONLY_SYSTEM_TURN], id="cost_map_decides_without_a_deployment_flag"),
        pytest.param(True, {"supports_per_turn_effort": False}, [], id="deployment_turns_it_off"),
        pytest.param(False, {"supports_per_turn_effort": True}, [EFFORT_ONLY_SYSTEM_TURN], id="deployment_turns_it_on"),
    ],
)
@pytest.mark.asyncio
async def test_a_deployment_model_info_decides_whether_message_output_config_is_sent(
    in_cost_map: bool,
    model_info: dict[str, object] | None,
    sent_system: list[dict[str, object]],
    server: RecordingServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        CAPABILITY_MODEL,
        {
            "litellm_provider": "anthropic",
            "mode": "chat",
            "supports_mid_conversation_system": True,
            "supports_per_turn_effort": in_cost_map,
        },
    )
    turns: Final = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]

    await call(
        server,
        model=f"anthropic/{CAPABILITY_MODEL}",
        messages=[*turns, dict(EFFORT_ONLY_SYSTEM_TURN), {"role": "user", "content": "continue"}],
        extra_headers={"anthropic-beta": "per-turn-control-2026-07-01"},
        drop_params=True,
        model_info=model_info,
    )

    body, _ = sent(server)
    assert body["messages"] == [*turns, *sent_system, {"role": "user", "content": "continue"}]


@pytest.fixture
def vertex_service_account() -> Iterator[str]:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    with recording_service() as google_token_endpoint:
        google_token_endpoint.default_response = ResponseSpec(
            {"access_token": "region-access-token", "expires_in": 3600, "token_type": "Bearer"}
        )
        google_token_endpoint.expected_requests = None
        yield json.dumps(
            {
                "type": "service_account",
                "project_id": "region-project",
                "private_key_id": "region-key",
                "private_key": private_key.decode(),
                "client_email": "region@region-project.iam.gserviceaccount.com",
                "client_id": "region-client",
                "token_uri": f"{google_token_endpoint.base_url}/token",
            }
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_params", "request_params"),
    [
        ({"vertex_location": "eu"}, {}),
        ({"vertex_location": "eu"}, {"vertex_location": "us-east5"}),
        ({"litellm_credential_name": "vertex-eu"}, {}),
        ({"vertex_ai_location": "eu"}, {"vertex_location": "us-east5"}),
    ],
    ids=["deployment-region", "client-region", "credential-region", "alias-region"],
)
async def test_a_drop_listed_deployment_region_is_the_region_the_messages_route_calls(
    server: RecordingServer,
    vertex_service_account: str,
    monkeypatch: pytest.MonkeyPatch,
    deployment_params: Mapping[str, str],
    request_params: Mapping[str, str],
) -> None:
    monkeypatch.delenv("VERTEXAI_LOCATION", raising=False)
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [CredentialItem(credential_name="vertex-eu", credential_info={}, credential_values={"vertex_location": "eu"})],
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "claude-eu",
                "litellm_params": {
                    "model": "vertex_ai/claude-haiku-5-5",
                    "vertex_project": "region-project",
                    "vertex_credentials": vertex_service_account,
                    "api_base": server.base_url,
                    "additional_drop_params": ["vertex_location", "vertex_ai_location"],
                    **deployment_params,
                },
            }
        ],
        num_retries=0,
    )

    await router.aanthropic_messages(
        model="claude-eu", messages=[{"role": "user", "content": "Say hi"}], max_tokens=20, **request_params
    )

    assert_served_natively(server)
    assert "/locations/eu/" in server.requests[0].path
