import asyncio
from collections.abc import Mapping
from datetime import datetime
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.types.utils import CredentialItem

_OWN_KEY: Final = "<DEPLOYMENT_KEY>"
_MESSAGES: Final = [{"role": "user", "content": "Say ok"}]


def _router(name: str, litellm_params: Mapping[str, object]) -> Router:
    return Router(model_list=[{"model_name": name, "litellm_params": {"model": "*", **litellm_params}}])


def _hosts_sent(secret: str) -> frozenset[str]:
    return frozenset(
        call.request.url.host
        for call in respx.calls
        if secret in str(call.request.url) or any(secret in value for value in call.request.headers.values())
    )


def _answer_unauthorized() -> None:
    respx.route().mock(return_value=httpx.Response(401, json={"error": {"message": "unauthorized"}}))


@respx.mock
@pytest.mark.parametrize(
    ("name", "litellm_params", "requested", "resolved_provider"),
    [
        ("openai/*", {"api_key": _OWN_KEY}, "openai/anthropic/claude-haiku-5-5", "anthropic"),
        ("openai/*", {"api_key": _OWN_KEY}, "openai/claude-haiku-5-5", "anthropic"),
        ("openai/*", {"extra_headers": {"Authorization": f"Bearer {_OWN_KEY}"}}, "openai/claude-haiku-5-5", "anthropic"),
        ("team-gateway/*", {"api_key": _OWN_KEY}, "team-gateway/gpt-5.4-mini", "openai"),
        ("*", {"api_key": _OWN_KEY}, "claude-haiku-5-5", "anthropic"),
        ("github_copilot/*", {"api_key": _OWN_KEY}, "github_copilot/gpt-5.4-mini", "openai"),
        ("ragflow/*", {"api_key": _OWN_KEY}, "ragflow/gpt-5.4-mini", "openai"),
    ],
    ids=[
        "nested-provider",
        "inferred-provider",
        "auth-header",
        "name-names-no-provider",
        "bare-catch-all",
        "named-provider-that-signs-in",
        "named-provider-that-cannot-take-the-name",
    ],
)
def test_bare_catch_all_refuses_to_send_its_own_credentials_to_a_provider_it_does_not_target(
    name: str, litellm_params: Mapping[str, object], requested: str, resolved_provider: str
) -> None:
    _answer_unauthorized()

    with pytest.raises(litellm.BadRequestError) as refused:
        _router(name, litellm_params).completion(model=requested, messages=_MESSAGES, num_retries=0)

    assert _hosts_sent(_OWN_KEY) == frozenset()
    assert resolved_provider in str(refused.value)
    assert "custom_llm_provider" in str(refused.value)


@respx.mock
@pytest.mark.parametrize(
    ("name", "litellm_params", "requested", "host"),
    [
        ("openai/*", {"api_key": _OWN_KEY}, "openai/gpt-5.4-mini", "api.openai.com"),
        ("cohere/*", {"api_key": _OWN_KEY}, "cohere/command-a-03-2025", "api.cohere.com"),
        (
            "team-claude/*",
            {"api_key": _OWN_KEY, "custom_llm_provider": "anthropic"},
            "team-claude/claude-haiku-5-5",
            "api.anthropic.com",
        ),
        (
            "gw/*",
            {"api_key": _OWN_KEY, "api_base": "http://gateway.test/v1"},
            "gw/anthropic/claude-haiku-5-5",
            "gateway.test",
        ),
    ],
    ids=["targeted-provider", "provider-alias", "pinned", "own-api-base"],
)
def test_bare_catch_all_sends_its_own_credentials_to_the_provider_it_targets(
    name: str, litellm_params: Mapping[str, object], requested: str, host: str
) -> None:
    _answer_unauthorized()

    with pytest.raises(litellm.AuthenticationError):
        _router(name, litellm_params).completion(model=requested, messages=_MESSAGES, num_retries=0)

    assert _hosts_sent(_OWN_KEY) == frozenset({host})


@respx.mock
def test_bare_catch_all_leaves_a_name_no_provider_claims_to_the_usual_missing_provider_error() -> None:
    _answer_unauthorized()

    with pytest.raises(litellm.BadRequestError) as refused:
        _router("openai/*", {"api_key": _OWN_KEY}).completion(
            model="openai/no-provider-claims-this-name", messages=_MESSAGES, num_retries=0
        )

    assert _hosts_sent(_OWN_KEY) == frozenset()
    assert "LLM Provider NOT provided" in str(refused.value)


@respx.mock
def test_a_request_that_names_another_provider_cannot_take_a_bare_catch_alls_key_there() -> None:
    _answer_unauthorized()

    with pytest.raises(litellm.BadRequestError):
        _router("openai/*", {"api_key": _OWN_KEY}).completion(
            model="openai/gpt-5.4-mini", messages=_MESSAGES, custom_llm_provider="anthropic", num_retries=0
        )

    assert _hosts_sent(_OWN_KEY) == frozenset()


@respx.mock
def test_a_caller_sending_its_own_key_reaches_the_provider_with_that_key_alone() -> None:
    _answer_unauthorized()

    with pytest.raises(litellm.AuthenticationError):
        _router("openai/*", {"api_key": _OWN_KEY}).completion(
            model="openai/claude-haiku-5-5", messages=_MESSAGES, api_key="<CALLER_KEY>", num_retries=0
        )

    assert _hosts_sent("<CALLER_KEY>") == frozenset({"api.anthropic.com"})
    assert _hosts_sent(_OWN_KEY) == frozenset()


@respx.mock
def test_a_bare_catch_all_whose_named_credential_holds_a_gateway_url_sends_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="team-gateway-credential",
                credential_info={},
                credential_values={"api_key": _OWN_KEY, "api_base": "http://gateway.test/v1"},
            )
        ],
    )
    _answer_unauthorized()

    with pytest.raises(litellm.AuthenticationError):
        _router("gateway/*", {"litellm_credential_name": "team-gateway-credential"}).completion(
            model="gateway/gpt-5.4-mini", messages=_MESSAGES, num_retries=0
        )

    assert _hosts_sent(_OWN_KEY) == frozenset({"gateway.test"})


@respx.mock
def test_bare_catch_all_without_its_own_key_sends_each_provider_its_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "<ENV_ANTHROPIC_KEY>")
    _answer_unauthorized()

    with pytest.raises(litellm.AuthenticationError):
        _router("*", {}).completion(model="claude-haiku-5-5", messages=_MESSAGES, num_retries=0)

    assert _hosts_sent("<ENV_ANTHROPIC_KEY>") == frozenset({"api.anthropic.com"})


@respx.mock
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint", "request_fields"),
    [
        ("acompletion", {"model": "openai/anthropic/claude-haiku-5-5", "messages": _MESSAGES}),
        ("aresponses", {"model": "openai/anthropic/claude-haiku-5-5", "input": "Say ok"}),
        ("aembedding", {"model": "openai/cohere/embed-english-v3.0", "input": ["Say ok"]}),
    ],
)
async def test_every_routed_endpoint_refuses_a_bare_catch_all_credential_for_another_provider(
    monkeypatch: pytest.MonkeyPatch, endpoint: str, request_fields: Mapping[str, object]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _answer_unauthorized()
    router: Final = _router("openai/*", {"api_key": _OWN_KEY})

    with pytest.raises(litellm.BadRequestError):
        await getattr(router, endpoint)(**request_fields, num_retries=0)

    assert _hosts_sent(_OWN_KEY) == frozenset()


@respx.mock
@pytest.mark.asyncio
async def test_a_file_upload_fans_out_to_no_bare_catch_all_that_would_send_its_key_to_another_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx.route().mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "file-uploaded",
                "object": "file",
                "bytes": 8,
                "created_at": 1,
                "filename": "batch.jsonl",
                "purpose": "batch",
                "status": "processed",
            },
        )
    )
    router: Final = Router(
        model_list=[
            {"model_name": "openai/*", "litellm_params": {"model": "openai/*", "api_key": "<PICKED_KEY>", "weight": 1}},
            {"model_name": "openai/*", "litellm_params": {"model": "*", "api_key": _OWN_KEY, "weight": 0}},
        ]
    )

    await router.acreate_file(
        model="openai/anthropic/claude-haiku-5-5", file=("batch.jsonl", b'{"a": 1}\n'), purpose="batch"
    )

    assert _hosts_sent("<PICKED_KEY>") == frozenset({"api.openai.com"})
    assert _hosts_sent(_OWN_KEY) == frozenset()


@respx.mock
def test_a_group_sharing_a_name_with_a_refusing_bare_catch_all_serves_every_request_from_the_other_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "<ENV_ANTHROPIC_KEY>")
    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg-served",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )
    )
    router: Final = Router(
        model_list=[
            {"model_name": "team/*", "litellm_params": {"model": "*", "api_key": _OWN_KEY}},
            {"model_name": "team/*", "litellm_params": {"model": "*"}},
        ]
    )

    replies: Final = [
        router.completion(model="team/claude-haiku-5-5", messages=_MESSAGES).choices[0].message.content
        for _ in range(6)
    ]

    assert replies == ["ok"] * 6
    assert _hosts_sent(_OWN_KEY) == frozenset()
    assert _hosts_sent("<ENV_ANTHROPIC_KEY>") == frozenset({"api.anthropic.com"})


@respx.mock
def test_a_provider_outage_behind_a_refusing_bare_catch_all_reaches_the_caller_as_the_outage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "<ENV_ANTHROPIC_KEY>")
    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(500, json={"type": "error", "error": {"type": "api_error", "message": "down"}})
    )
    router: Final = Router(
        model_list=[
            {"model_name": "team/*", "litellm_params": {"model": "*", "order": 1}},
            {"model_name": "team/*", "litellm_params": {"model": "*", "api_key": _OWN_KEY, "order": 2}},
        ],
        num_retries=2,
    )

    with pytest.raises(litellm.InternalServerError):
        router.completion(model="team/claude-haiku-5-5", messages=_MESSAGES)

    assert _hosts_sent(_OWN_KEY) == frozenset()


class _FailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: list[BaseException] = []  # mutable-ok: the callback appends each failure it receives

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.failures.append(kwargs["exception"])


@respx.mock
@pytest.mark.asyncio
async def test_a_refused_request_reaches_the_failure_callbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    recorder: Final = _FailureRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    _answer_unauthorized()

    logging_obj, request = litellm.utils.function_setup(
        original_function="acompletion",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model="openai/anthropic/claude-haiku-5-5",
        messages=_MESSAGES,
        litellm_call_id="refused-for-its-credential-scope",
    )

    with pytest.raises(litellm.BadRequestError):
        await _router("openai/*", {"api_key": _OWN_KEY}).acompletion(
            **request, litellm_logging_obj=logging_obj, num_retries=0
        )
    for _ in range(50):
        if recorder.failures:
            break
        await asyncio.sleep(0.01)

    assert [type(failure).__name__ for failure in recorder.failures] == ["CredentialScopeError"]


@respx.mock
@pytest.mark.asyncio
async def test_a_batch_lookup_asks_no_bare_catch_all_whose_key_belongs_to_another_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _answer_unauthorized()

    with pytest.raises(Exception, match="No healthy deployments found"):  # noqa: B017  # the batch fan-out raises a bare Exception when no deployment may be asked
        await _router("openai/*", {"api_key": _OWN_KEY}).aretrieve_batch(
            model="openai/anthropic/claude-haiku-5-5", batch_id="batch_abc"
        )

    assert _hosts_sent(_OWN_KEY) == frozenset()
