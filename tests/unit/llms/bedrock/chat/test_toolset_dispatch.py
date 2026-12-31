import asyncio
import json
from collections.abc import Iterator, Mapping
from typing import Final
from urllib.parse import quote

import httpx
import pytest
import respx

import litellm

REGION: Final = "us-east-1"
ACCOUNT: Final = "123456789012"
RUNTIME_HOST: Final = f"bedrock-runtime.{REGION}.amazonaws.com"
NOVA_PROFILE_ARN: Final = f"arn:aws:bedrock:{REGION}:{ACCOUNT}:application-inference-profile/n0vam1cr0001"
CLAUDE_PROFILE_ARN: Final = f"arn:aws:bedrock:{REGION}:{ACCOUNT}:application-inference-profile/s0nn3t55p001"
UNREADABLE_PROFILE_ARN: Final = f"arn:aws:bedrock:{REGION}:{ACCOUNT}:application-inference-profile/d3n13dp0001"
PROFILE_MODELS: Final = {NOVA_PROFILE_ARN: "amazon.nova-micro-v1:0", CLAUDE_PROFILE_ARN: "anthropic.claude-sonnet-5-5"}
STATIC_KEYS: Final = {"aws_access_key_id": "TESTACCESSKEYID", "aws_secret_access_key": "test-secret-access-key"}
COMPUTER_TOOLSET: Final = {"type": "computer_toolset_20260801"}
WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
CONVERSE_ANSWER: Final = {
    "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
    "metrics": {"latencyMs": 1},
}


def _control_plane(request: httpx.Request) -> httpx.Response:
    path: Final = request.url.raw_path.decode().partition("?")[0]
    model_id: Final = next(
        (model for arn, model in PROFILE_MODELS.items() if path == f"/inference-profiles/{quote(arn, safe='')}"), None
    )
    if model_id is None:
        return httpx.Response(403, json={"message": "not authorized to perform: bedrock:GetInferenceProfile"})
    model_arn: Final = f"arn:aws:bedrock:{REGION}::foundation-model/{model_id}"
    return httpx.Response(200, json={"models": [{"modelArn": model_arn}]})


@pytest.fixture
def router(monkeypatch: pytest.MonkeyPatch) -> Iterator[respx.MockRouter]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    with respx.mock(assert_all_called=False) as mocked:
        mocked.get(host__regex=r"^bedrock\.").mock(side_effect=_control_plane)
        yield mocked


def _runtime(router: respx.MockRouter) -> respx.Route:
    return router.post(host=RUNTIME_HOST).mock(return_value=httpx.Response(200, json=CONVERSE_ANSWER))


def _send(profile_arn: str, *, asynchronous: bool, route: str = "bedrock/converse/", **params: object) -> object:
    request: Final[Mapping[str, object]] = {
        "model": f"{route}{profile_arn}",
        "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
        "tools": [COMPUTER_TOOLSET, WEATHER_TOOL],
        "aws_region_name": REGION,
        **STATIC_KEYS,
        **params,
    }
    if asynchronous:
        return asyncio.run(litellm.acompletion(**request))
    return litellm.completion(**request)


def _sent_body(runtime: respx.Route) -> Mapping[str, object]:
    (call,) = runtime.calls
    return json.loads(call.request.content)


ASYNCHRONOUS: Final = pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])


@ASYNCHRONOUS
def test_claude_toolset_to_a_profile_fronting_another_model_answers_400_naming_it(
    router: respx.MockRouter, asynchronous: bool
) -> None:
    runtime: Final = _runtime(router)

    with pytest.raises(litellm.BadRequestError, match="computer_toolset_20260801"):
        _send(NOVA_PROFILE_ARN, asynchronous=asynchronous)

    assert runtime.call_count == 0


@ASYNCHRONOUS
@pytest.mark.parametrize(
    "route", ["bedrock/converse/", f"bedrock/converse/{REGION}/", "bedrock/"], ids=["converse", "region-path", "plain"]
)
def test_claude_toolset_to_a_profile_fronting_another_model_is_dropped_under_drop_params(
    router: respx.MockRouter, asynchronous: bool, route: str
) -> None:
    runtime: Final = _runtime(router)

    _send(NOVA_PROFILE_ARN, asynchronous=asynchronous, route=route, drop_params=True)

    body: Final = _sent_body(runtime)
    assert "tools" not in body.get("additionalModelRequestFields", {})
    assert [tool["toolSpec"]["name"] for tool in body["toolConfig"]["tools"]] == ["get_weather"]


@ASYNCHRONOUS
def test_tool_choice_naming_a_dropped_toolset_member_is_dropped_with_the_toolset(
    router: respx.MockRouter, asynchronous: bool
) -> None:
    runtime: Final = _runtime(router)

    _send(
        NOVA_PROFILE_ARN,
        asynchronous=asynchronous,
        drop_params=True,
        tool_choice={"type": "function", "function": {"name": "screenshot"}},
    )

    body: Final = _sent_body(runtime)
    assert "toolChoice" not in body["toolConfig"]
    assert [tool["toolSpec"]["name"] for tool in body["toolConfig"]["tools"]] == ["get_weather"]


@ASYNCHRONOUS
@pytest.mark.parametrize(
    "profile_arn", [CLAUDE_PROFILE_ARN, UNREADABLE_PROFILE_ARN], ids=["fronts-claude", "lookup-denied"]
)
def test_claude_toolset_reaches_a_profile_fronting_claude_or_one_litellm_cannot_look_up(
    router: respx.MockRouter, asynchronous: bool, profile_arn: str
) -> None:
    runtime: Final = _runtime(router)

    _send(profile_arn, asynchronous=asynchronous, drop_params=True)

    assert _sent_body(runtime)["additionalModelRequestFields"]["tools"] == [COMPUTER_TOOLSET]


SONNET_4_5: Final = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
OLDER_CLAUDE_REFUSAL: Final = {
    "message": "The model returned the following errors: 'claude-sonnet-4-5-20250929' does not support tool types: "
    "computer_toolset_20260801"
}
NOVA_REFUSAL: Final = {
    "message": "The model returned the following errors: Malformed input request: #: extraneous key [tools] is not "
    "permitted, please reformat your input and try again."
}
OPUS_4_1_REFUSAL: Final = {
    "message": "tools.0: Input tag 'computer_toolset_20260801' found using 'type' does not match any of the expected tags"
}
GROK_REFUSAL: Final = {
    "message": "The additional field tools conflicts with an existing field. Remove tools and try again."
}
BAD_TOOLSET_CONFIG: Final = {
    "message": "tools.1.computer_toolset_20260801.configs.screenshot.enabled: Input should be a valid boolean"
}
UNRELATED_REFUSAL: Final = {
    "message": "The toolConfig field must be defined when using toolUse and toolResult content blocks."
}


def _refusing_once(router: respx.MockRouter, refusal: Mapping[str, object]) -> respx.Route:
    return router.post(host=RUNTIME_HOST).mock(
        side_effect=[httpx.Response(400, json=refusal), httpx.Response(200, json=CONVERSE_ANSWER)]
    )


@ASYNCHRONOUS
@pytest.mark.parametrize(
    ("model", "refusal"),
    [
        (SONNET_4_5, OLDER_CLAUDE_REFUSAL),
        (SONNET_4_5, OPUS_4_1_REFUSAL),
        (UNREADABLE_PROFILE_ARN, NOVA_REFUSAL),
        (UNREADABLE_PROFILE_ARN, GROK_REFUSAL),
    ],
    ids=["older-claude", "unknown-toolset-tag", "extraneous-tools-field", "conflicting-tools-field"],
)
def test_toolset_bedrock_refuses_is_dropped_and_sent_again_under_drop_params(
    router: respx.MockRouter, asynchronous: bool, model: str, refusal: Mapping[str, object]
) -> None:
    runtime: Final = _refusing_once(router, refusal)

    _send(model, asynchronous=asynchronous, drop_params=True)

    first, retry = (json.loads(call.request.content) for call in runtime.calls)
    assert first["additionalModelRequestFields"]["tools"] == [COMPUTER_TOOLSET]
    assert "tools" not in retry.get("additionalModelRequestFields", {})
    assert [tool["toolSpec"]["name"] for tool in retry["toolConfig"]["tools"]] == ["get_weather"]


@ASYNCHRONOUS
@pytest.mark.parametrize(
    ("refusal", "params"),
    [
        (OLDER_CLAUDE_REFUSAL, {}),
        (UNRELATED_REFUSAL, {"drop_params": True}),
        (BAD_TOOLSET_CONFIG, {"drop_params": True}),
    ],
    ids=["without-drop-params", "refusal-not-about-the-toolset", "bad-config-on-a-model-that-takes-the-toolset"],
)
def test_bedrock_refusal_is_answered_as_is_without_drop_params_or_when_it_is_not_about_the_toolset(
    router: respx.MockRouter, asynchronous: bool, refusal: Mapping[str, object], params: Mapping[str, object]
) -> None:
    runtime: Final = _refusing_once(router, refusal)

    with pytest.raises(litellm.BadRequestError, match=str(refusal["message"])[:40]):
        _send(SONNET_4_5, asynchronous=asynchronous, **params)

    assert runtime.call_count == 1


def test_resend_rebuilds_the_params_the_refused_attempt_used_up(router: respx.MockRouter) -> None:
    gateway: Final = router.post(host="converse-gateway.example").mock(
        side_effect=[
            httpx.Response(400, json=OLDER_CLAUDE_REFUSAL),
            httpx.Response(
                200,
                json={
                    **CONVERSE_ANSWER,
                    "output": {
                        "message": {
                            "role": "assistant",
                            "content": [
                                {"toolUse": {"toolUseId": "t1", "name": "json_tool_call", "input": {"city": "Paris"}}}
                            ],
                        }
                    },
                    "stopReason": "tool_use",
                },
            ),
        ]
    )

    response: Final = litellm.completion(
        model=f"bedrock/converse_like/{SONNET_4_5}",
        api_base="https://converse-gateway.example/model",
        api_key="gateway-key",
        messages=[{"role": "user", "content": "Which city is the capital of France?"}],
        tools=[COMPUTER_TOOLSET],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "city",
                "schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        },
        drop_params=True,
    )

    assert gateway.call_count == 2
    assert json.loads(response.choices[0].message.content) == {"city": "Paris"}
    assert not response.choices[0].message.tool_calls
