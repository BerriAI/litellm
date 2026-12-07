import json
from collections.abc import Iterator, Mapping
from typing import Final

import httpx
import pytest

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.exceptions import GuardrailRaisedException
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.tensorust import guardrail_class_registry, guardrail_initializer_registry
from litellm.proxy.guardrails.guardrail_hooks.tensorust.tensorust import DEFAULT_TENSORUST_API_BASE, TensorustGuardrail
from litellm.proxy.utils import ProxyLogging
from litellm.types.guardrails import SupportedGuardrailIntegrations
from litellm.types.utils import Choices, GenericGuardrailAPIInputs, Message, ModelResponse

DENIAL: Final = "synthetic grounding denial"
BLOCKED: Final = {"action": "BLOCKED", "blocked_reason": DENIAL}
ALLOWED: Final = {"action": "NONE"}
CONTEXT: Final = "Context: the store opens at 9 and closes at 17."
QUESTION: Final = "When does the store close?"


class _Tensorust:
    def __init__(self, verdict: Mapping[str, str]) -> None:
        self.verdict: Final = verdict
        self.sent: tuple[Mapping[str, object], ...] = ()
        self.requests: tuple[httpx.Request, ...] = ()

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.sent = (*self.sent, json.loads(request.content))
        self.requests = (*self.requests, request)
        return httpx.Response(200, json=dict(self.verdict))


def _guardrail(vendor: _Tensorust, hook: str, api_base: str | None = "http://tensorust.invalid") -> TensorustGuardrail:
    return TensorustGuardrail(
        api_base=api_base,
        api_key="unit-test-key",
        guardrail_name="tensorust-grounding",
        event_hook=hook,
        default_on=True,
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(vendor.respond)),
    )


@pytest.fixture
def registered(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Tensorust]:
    hook, verdict = request.param
    vendor: Final = _Tensorust(verdict)
    monkeypatch.setattr(litellm, "callbacks", [_guardrail(vendor, hook)])
    yield vendor


def _chat_request() -> dict[str, object]:
    return {
        "model": "gpt-4o-mini",
        "messages": [{"role": "system", "content": CONTEXT}, {"role": "user", "content": QUESTION}],
        "metadata": {},
    }


def _answer(text: str) -> ModelResponse:
    return ModelResponse(choices=[Choices(index=0, message=Message(role="assistant", content=text))])


def test_tensorust_is_registered_under_its_integration_name():
    name: Final = SupportedGuardrailIntegrations.TENSORUST.value
    assert guardrail_initializer_registry[name] is not None
    assert guardrail_class_registry[name].get_config_model().ui_friendly_name() == "Tensorust"


@pytest.mark.asyncio
@pytest.mark.parametrize("registered", [("post_call", ALLOWED)], indirect=True)
async def test_post_call_check_sends_the_answer_with_the_prompt_it_answered(registered: _Tensorust) -> None:
    await ProxyLogging(user_api_key_cache=DualCache()).post_call_success_hook(
        data=_chat_request(), user_api_key_dict=UserAPIKeyAuth(), response=_answer("It closes at 17.")
    )

    assert [(sent["input_type"], sent["texts"]) for sent in registered.sent] == [("response", ["It closes at 17."])]
    assert [(m["role"], m["content"]) for m in registered.sent[0]["structured_messages"]] == [
        ("system", CONTEXT),
        ("user", QUESTION),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("registered", [("post_call", BLOCKED)], indirect=True)
async def test_post_call_hook_blocks_an_ungrounded_answer(registered: _Tensorust) -> None:
    with pytest.raises(GuardrailRaisedException, match=DENIAL):
        await ProxyLogging(user_api_key_cache=DualCache()).post_call_success_hook(
            data=_chat_request(), user_api_key_dict=UserAPIKeyAuth(), response=_answer("It closes at 22.")
        )

    assert len(registered.sent) == 1


@pytest.mark.asyncio
async def test_response_check_without_a_prompt_still_sends_the_answer() -> None:
    vendor: Final = _Tensorust(ALLOWED)

    await _guardrail(vendor, "post_call").apply_guardrail(
        inputs=GenericGuardrailAPIInputs(texts=["an answer"]),
        request_data={},
        input_type="response",
        logging_obj=None,
    )

    assert [(sent["texts"], sent.get("structured_messages")) for sent in vendor.sent] == [(["an answer"], None)]


@pytest.mark.asyncio
async def test_request_check_is_left_as_litellm_built_it() -> None:
    vendor: Final = _Tensorust(ALLOWED)
    only_user: Final = [{"role": "user", "content": QUESTION}]

    await _guardrail(vendor, "pre_call").apply_guardrail(
        inputs=GenericGuardrailAPIInputs(texts=[QUESTION], structured_messages=only_user),
        request_data=_chat_request(),
        input_type="request",
        logging_obj=None,
    )

    assert [m["content"] for m in vendor.sent[0]["structured_messages"]] == [QUESTION]


@pytest.mark.asyncio
async def test_defaults_to_the_hosted_api_and_the_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TENSORUST_API_BASE", raising=False)
    monkeypatch.setenv("TENSORUST_API_KEY", "env-test-key")
    vendor: Final = _Tensorust(ALLOWED)
    guardrail: Final = TensorustGuardrail(
        guardrail_name="tensorust-grounding",
        event_hook="post_call",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(vendor.respond)),
    )

    await guardrail.apply_guardrail(
        inputs=GenericGuardrailAPIInputs(texts=["an answer"]), request_data={}, input_type="response", logging_obj=None
    )

    sent: Final = vendor.requests[0]
    assert str(sent.url) == f"{DEFAULT_TENSORUST_API_BASE}/beta/litellm_basic_guardrail_api"
    assert sent.headers["x-api-key"] == "env-test-key"
