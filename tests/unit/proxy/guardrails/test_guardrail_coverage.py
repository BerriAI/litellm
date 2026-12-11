"""
Regression tests for guardrail-coverage gaps.

Each test confirms that a previously-bypassable input shape now triggers
inspection by the relevant guardrail hook:

- VERIA-11: multimodal list-format ``content`` is inspected (no longer
  silently skipped because of an ``isinstance(content, str)`` check).
- fniVO9-F: Responses-API ``data["input"]`` is inspected (no longer
  silently skipped because the hook only looked at ``data["messages"]``).
- yVS0wMDO: Aim's post-call hook inspects every choice when ``n>1``,
  not just ``choices[0]``.
"""

from types import SimpleNamespace
from typing import Any, Dict, Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from httpx import Request, Response

import litellm
from litellm import DualCache
from litellm.constants import DEFAULT_OPENAI_MODERATIONS_MODEL
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.utils import CallTypesLiteral, Choices, Message, ModelResponse


@pytest.fixture
def user_api_key():
    return UserAPIKeyAuth(api_key="hashed", user_id="u", key_alias=None)


# ── Aim ───────────────────────────────────────────────────────────────────────


def _aim_no_action_response() -> Response:
    return Response(
        status_code=200,
        json={"required_action": None},
        request=Request("POST", "https://api.aim.security/fw/v1/analyze"),
    )


@pytest.mark.asyncio
async def test_aim_inspects_multimodal_list_content(user_api_key, monkeypatch):
    monkeypatch.setenv("AIM_API_KEY", "hs-aim-key")
    from litellm.proxy.guardrails.guardrail_hooks.aim.aim import AimGuardrail

    guard = AimGuardrail()
    sent_payload: Dict[str, Any] = {}

    async def capture(url, headers, json, **_kwargs):
        sent_payload.update(json)
        return _aim_no_action_response()

    with patch.object(guard.async_handler, "post", side_effect=capture):
        await guard.async_pre_call_hook(
            user_api_key_dict=user_api_key,
            cache=DualCache(),
            data={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "secret payload"},
                            {"type": "image_url", "image_url": {"url": "..."}},
                        ],
                    }
                ]
            },
            call_type="acompletion",
        )

    # The multimodal text part must be visible to Aim.
    assert sent_payload["messages"] == [{"role": "user", "content": "secret payload"}]


@pytest.mark.asyncio
async def test_aim_inspects_responses_api_input(user_api_key, monkeypatch):
    monkeypatch.setenv("AIM_API_KEY", "hs-aim-key")
    from litellm.proxy.guardrails.guardrail_hooks.aim.aim import AimGuardrail

    guard = AimGuardrail()
    sent_payload: Dict[str, Any] = {}

    async def capture(url, headers, json, **_kwargs):
        sent_payload.update(json)
        return _aim_no_action_response()

    with patch.object(guard.async_handler, "post", side_effect=capture):
        await guard.async_pre_call_hook(
            user_api_key_dict=user_api_key,
            cache=DualCache(),
            data={"input": "responses-api content"},
            call_type="acompletion",
        )

    assert sent_payload["messages"] == [{"role": "user", "content": "responses-api content"}]


@pytest.mark.asyncio
async def test_aim_post_call_inspects_all_choices(user_api_key, monkeypatch):
    """yVS0wMDO: ``n>1`` no longer bypasses Aim by hiding violations in
    ``choices[1+]``."""
    monkeypatch.setenv("AIM_API_KEY", "hs-aim-key")
    from litellm.proxy.guardrails.guardrail_hooks.aim.aim import AimGuardrail

    guard = AimGuardrail()
    inspected_outputs = []

    async def capture(request_data, output, hook, key_alias):
        inspected_outputs.append(output)
        return {"redacted_output": output}

    response = ModelResponse(
        choices=[
            Choices(index=0, message=Message(role="assistant", content="first")),
            Choices(index=1, message=Message(role="assistant", content="second")),
            Choices(index=2, message=Message(role="assistant", content="third")),
        ]
    )

    with patch.object(guard, "call_aim_guardrail_on_output", side_effect=capture):
        await guard.async_post_call_success_hook(
            data={"messages": [{"role": "user", "content": "hi"}]},
            user_api_key_dict=user_api_key,
            response=response,
        )

    # ``asyncio.gather`` is used for parallelism, so order of inspection is
    # not guaranteed.
    assert sorted(inspected_outputs) == ["first", "second", "third"]


# ── Lakera v2 ─────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_lakera_v2_inspects_responses_api_input(user_api_key, monkeypatch):
    monkeypatch.setenv("LAKERA_API_KEY", "lk-test")
    from litellm.proxy.guardrails.guardrail_hooks.lakera_ai_v2 import (
        LakeraAIGuardrail,
    )

    guard = LakeraAIGuardrail(api_key="lk-test", on_flagged="monitor")

    seen_messages = []

    async def fake_call_v2_guard(messages, request_data, event_type):
        seen_messages.append(messages)
        return {"flagged": False}, {}

    with patch.object(guard, "call_v2_guard", side_effect=fake_call_v2_guard):
        await guard.async_pre_call_hook(
            user_api_key_dict=user_api_key,
            cache=DualCache(),
            data={"input": "responses-api content"},
            call_type="responses",
        )

    assert seen_messages == [({"role": "user", "content": "responses-api content"},)]


@pytest.mark.asyncio
async def test_lakera_v2_responses_api_input_redacted_writeback(user_api_key, monkeypatch):
    """Greptile P1: when input arrives via Responses-API ``data["input"]``
    (string) and Lakera flags PII, the redacted content must be written
    back to ``data["input"]`` — the Responses-API backend reads from
    ``input``, so writing only to ``messages`` would let unredacted PII
    reach the LLM."""
    monkeypatch.setenv("LAKERA_API_KEY", "lk-test")
    from litellm.proxy.guardrails.guardrail_hooks.lakera_ai_v2 import (
        LakeraAIGuardrail,
    )

    guard = LakeraAIGuardrail(api_key="lk-test", on_flagged="mask")

    async def fake_call_v2_guard(messages, request_data, event_type):
        return ({"flagged": True, "payload": []}, {"EMAIL": 1})

    def fake_mask(messages, lakera_response, masked_entity_count):
        return [{"role": "user", "content": "[REDACTED EMAIL]"}]

    with (
        patch.object(guard, "call_v2_guard", side_effect=fake_call_v2_guard),
        patch.object(guard, "_is_only_pii_violation", return_value=True),
        patch.object(guard, "_mask_pii_in_messages", side_effect=fake_mask),
    ):
        data = {"input": "user@example.com leaked"}
        await guard.async_pre_call_hook(
            user_api_key_dict=user_api_key,
            cache=DualCache(),
            data=data,
            call_type="responses",
        )

    assert data["input"] == "[REDACTED EMAIL]"


@pytest.mark.asyncio
async def test_aim_responses_api_input_anonymize_writeback(user_api_key, monkeypatch):
    """Greptile P1: Aim's anonymize action must redact ``data["input"]``
    for Responses-API requests, not just ``data["messages"]``."""
    monkeypatch.setenv("AIM_API_KEY", "hs-aim-key")
    from litellm.proxy.guardrails.guardrail_hooks.aim.aim import AimGuardrail

    guard = AimGuardrail()

    aim_response_body = {
        "required_action": {"action_type": "anonymize_action"},
        "redacted_chat": {"all_redacted_messages": [{"role": "user", "content": "[REDACTED] anonymised"}]},
    }

    async def capture(url, headers, json, **_kwargs):
        return Response(
            status_code=200,
            json=aim_response_body,
            request=Request("POST", "https://api.aim.security/fw/v1/analyze"),
        )

    with patch.object(guard.async_handler, "post", side_effect=capture):
        data = {"input": "user@example.com leaked"}
        await guard.async_pre_call_hook(
            user_api_key_dict=user_api_key,
            cache=DualCache(),
            data=data,
            call_type="responses",
        )

    assert data["input"] == "[REDACTED] anonymised"


@pytest.mark.asyncio
async def test_lakera_v2_multimodal_pii_degrades_to_block(user_api_key, monkeypatch):
    """Mask-in-place uses Lakera offsets and cannot preserve image/audio
    parts of multimodal input. When PII is detected on a multimodal
    request, the hook must raise the block exception instead of silently
    flattening ``data["messages"]`` to text-only."""
    monkeypatch.setenv("LAKERA_API_KEY", "lk-test")
    from fastapi import HTTPException

    from litellm.proxy.guardrails.guardrail_hooks.lakera_ai_v2 import (
        LakeraAIGuardrail,
    )

    guard = LakeraAIGuardrail(api_key="lk-test", on_flagged="mask")

    async def fake_call_v2_guard(messages, request_data, event_type):
        return (
            {
                "flagged": True,
                "payload": [{"detector_type": "pii/email", "start": 0, "end": 5}],
            },
            {"EMAIL": 1},
        )

    with (
        patch.object(guard, "call_v2_guard", side_effect=fake_call_v2_guard),
        patch.object(guard, "_is_only_pii_violation", return_value=True),
        patch.object(
            guard,
            "_get_http_exception_for_blocked_guardrail",
            return_value=HTTPException(status_code=400, detail="blocked"),
        ),
    ):
        with pytest.raises(HTTPException):
            await guard.async_pre_call_hook(
                user_api_key_dict=user_api_key,
                cache=DualCache(),
                data={
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "leak"},
                                {"type": "image_url", "image_url": {"url": "..."}},
                            ],
                        }
                    ]
                },
                call_type="acompletion",
            )


@pytest.mark.asyncio
async def test_lakera_v2_inspects_multimodal_list_content(user_api_key, monkeypatch):
    monkeypatch.setenv("LAKERA_API_KEY", "lk-test")
    from litellm.proxy.guardrails.guardrail_hooks.lakera_ai_v2 import (
        LakeraAIGuardrail,
    )

    guard = LakeraAIGuardrail(api_key="lk-test", on_flagged="monitor")
    seen_messages = []

    async def fake_call_v2_guard(messages, request_data, event_type):
        seen_messages.append(messages)
        return {"flagged": False}, {}

    with patch.object(guard, "call_v2_guard", side_effect=fake_call_v2_guard):
        await guard.async_pre_call_hook(
            user_api_key_dict=user_api_key,
            cache=DualCache(),
            data={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "AKIAEXAMPLE"},
                            {"type": "image_url", "image_url": {"url": "..."}},
                        ],
                    }
                ]
            },
            call_type="acompletion",
        )

    assert seen_messages == [({"role": "user", "content": "AKIAEXAMPLE"},)]


# ── Lasso ─────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_lasso_multimodal_falls_back_to_classify(user_api_key, monkeypatch):
    """Lasso's classifix (mask) endpoint returns text that overwrites
    ``data["messages"]``. For multimodal input that would silently strip
    image parts — the hook must use the classify endpoint instead and
    leave the original payload intact."""
    monkeypatch.setenv("LASSO_API_KEY", "ls-test")
    from litellm.proxy.guardrails.guardrail_hooks.lasso.lasso import LassoGuardrail

    guard = LassoGuardrail(lasso_api_key="ls-test", mask=True)

    masking_called = False
    classify_called = False

    async def fake_masking(data, cache, message_type, messages):
        nonlocal masking_called
        masking_called = True
        return data

    async def fake_classification(data, cache, message_type, messages):
        nonlocal classify_called
        classify_called = True
        return data

    with (
        patch.object(guard, "_handle_masking", side_effect=fake_masking),
        patch.object(guard, "_handle_classification", side_effect=fake_classification),
    ):
        await guard._run_lasso_guardrail(
            data={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "hello"},
                            {"type": "image_url", "image_url": {"url": "..."}},
                        ],
                    }
                ]
            },
            cache=DualCache(),
            message_type="PROMPT",
        )

    assert classify_called is True
    assert masking_called is False


@pytest.mark.asyncio
async def test_lasso_inspects_responses_api_input(user_api_key, monkeypatch):
    monkeypatch.setenv("LASSO_API_KEY", "ls-test")
    from litellm.proxy.guardrails.guardrail_hooks.lasso.lasso import LassoGuardrail

    guard = LassoGuardrail(lasso_api_key="ls-test")

    seen_messages = []

    async def fake_handle_classification(data, cache, message_type, messages):
        seen_messages.append(messages)
        return data

    with patch.object(guard, "_handle_classification", side_effect=fake_handle_classification):
        await guard._run_lasso_guardrail(
            data={"input": "responses-api content"},
            cache=DualCache(),
            message_type="PROMPT",
        )

    assert seen_messages == [[{"role": "user", "content": "responses-api content"}]]


@pytest.mark.asyncio
async def test_lasso_masking_writes_back_responses_api_input(user_api_key, monkeypatch):
    """Krrish blocker: Lasso classifix masking must update ``data["input"]``
    for Responses-API requests, not only ``data["messages"]``."""
    monkeypatch.setenv("LASSO_API_KEY", "ls-test")
    from litellm.proxy.guardrails.guardrail_hooks.lasso.lasso import LassoGuardrail

    guard = LassoGuardrail(lasso_api_key="ls-test", mask=True)
    lasso_response = {
        "violations_detected": True,
        "deputies": {"pii": True},
        "findings": {"pii": [{"action": "AUTO_MASKING"}]},
        "messages": [{"role": "user", "content": "[REDACTED]"}],
    }

    async def fake_call_lasso_api(headers, payload, api_url=None):
        return lasso_response

    data = {"input": "user@example.com leaked"}

    with patch.object(guard, "_call_lasso_api", side_effect=fake_call_lasso_api):
        await guard._run_lasso_guardrail(
            data=data,
            cache=DualCache(),
            message_type="PROMPT",
        )

    assert data["input"] == "[REDACTED]"


# ── Banned Keywords ───────────────────────────────────────────────────────────


def test_banned_keywords_blocks_multimodal_content(monkeypatch):
    """VERIA-11: a banned word hidden in a multimodal text part is now caught.

    Uses ``acompletion`` — the value the proxy ingress actually passes
    for ``/v1/chat/completions``. Asserting against the literal sync
    ``"completion"`` would pass even if the hook's call-type gate were
    misaligned with the runtime, so the test wouldn't catch regressions.
    """
    monkeypatch.setattr("litellm.banned_keywords_list", ["forbidden"], raising=False)
    from litellm.enterprise.enterprise_hooks.banned_keywords import ENTERPRISE_BannedKeywords
    from fastapi import HTTPException

    guard = ENTERPRISE_BannedKeywords()

    async def _run():
        await guard.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed", user_id="u"),
            cache=DualCache(),
            data={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "forbidden word here"},
                            {"type": "image_url", "image_url": {"url": "..."}},
                        ],
                    }
                ]
            },
            call_type="acompletion",
        )

    import asyncio

    with pytest.raises(HTTPException) as exc:
        asyncio.run(_run())
    assert "forbidden" in str(exc.value.detail).lower()


def test_banned_keywords_blocks_responses_api_input(monkeypatch):
    monkeypatch.setattr("litellm.banned_keywords_list", ["forbidden"], raising=False)
    from litellm.enterprise.enterprise_hooks.banned_keywords import ENTERPRISE_BannedKeywords
    from fastapi import HTTPException

    guard = ENTERPRISE_BannedKeywords()

    async def _run():
        await guard.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed", user_id="u"),
            cache=DualCache(),
            data={"input": "this contains forbidden content"},
            call_type="aresponses",
        )

    import asyncio

    with pytest.raises(HTTPException):
        asyncio.run(_run())


@pytest.mark.parametrize("call_type", ["completion", "acompletion", "aresponses"])
def test_banned_keywords_fires_on_text_content_call_types(monkeypatch, call_type):
    """Locks the call-type gate to the runtime ``route_type`` values the
    proxy actually emits — pinning a regression where the hook had
    ``call_type == "completion"`` and silently no-op'd both
    ``acompletion`` (chat completions) and ``aresponses`` (Responses API).
    """
    monkeypatch.setattr("litellm.banned_keywords_list", ["forbidden"], raising=False)
    from litellm.enterprise.enterprise_hooks.banned_keywords import ENTERPRISE_BannedKeywords
    from fastapi import HTTPException

    guard = ENTERPRISE_BannedKeywords()

    import asyncio

    with pytest.raises(HTTPException):
        asyncio.run(
            guard.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="hashed", user_id="u"),
                cache=DualCache(),
                data={
                    "messages": [{"role": "user", "content": "forbidden text"}],
                    "input": "forbidden text",
                },
                call_type=call_type,
            )
        )


def test_banned_keywords_skips_non_text_call_types(monkeypatch):
    """Embedding / moderation / audio paths don't carry chat text and
    aren't in the text-guardrail scope. They must not trigger the hook
    even when the request body otherwise looks like a chat payload.
    """
    monkeypatch.setattr("litellm.banned_keywords_list", ["forbidden"], raising=False)
    from litellm.enterprise.enterprise_hooks.banned_keywords import ENTERPRISE_BannedKeywords

    guard = ENTERPRISE_BannedKeywords()

    import asyncio

    for call_type in ("aembedding", "amoderation", "aspeech", "atranscription"):
        # Should return without raising, even though the data carries the banned word.
        asyncio.run(
            guard.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="hashed", user_id="u"),
                cache=DualCache(),
                data={"input": "forbidden text"},
                call_type=call_type,
            )
        )


@pytest.mark.asyncio
async def test_banned_keywords_post_call_checks_all_choices(monkeypatch, user_api_key):
    """Krrish blocker: ``n>1`` responses must not bypass post-call checks by
    placing the banned text in ``choices[1+]``."""
    monkeypatch.setattr("litellm.banned_keywords_list", ["forbidden"], raising=False)
    from litellm.enterprise.enterprise_hooks.banned_keywords import ENTERPRISE_BannedKeywords
    from fastapi import HTTPException

    guard = ENTERPRISE_BannedKeywords()
    response = ModelResponse(
        choices=[
            Choices(index=0, message=Message(role="assistant", content="clean")),
            Choices(index=1, message=Message(role="assistant", content="forbidden")),
        ]
    )

    with pytest.raises(HTTPException) as exc:
        await guard.async_post_call_success_hook(
            data={},
            user_api_key_dict=user_api_key,
            response=response,
        )

    assert "forbidden" in str(exc.value.detail).lower()


# ── Azure Content Safety ──────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type, data",
    [
        (
            "acompletion",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "scan me"},
                            {"type": "image_url", "image_url": {"url": "..."}},
                        ],
                    }
                ]
            },
        ),
        ("aresponses", {"input": "scan me"}),
    ],
)
async def test_azure_content_safety_pre_call_fires_on_runtime_call_types(user_api_key, call_type, data):
    """The proxy ingress passes ``route_type`` straight through as
    ``call_type`` — ``acompletion`` for chat completions and
    ``aresponses`` for the Responses API. The hook must inspect text
    fragments under both, not only the literal ``"completion"`` string
    used by some SDK callers."""
    from litellm.proxy.hooks.azure_content_safety import PROXY_AzureContentSafety

    guard = PROXY_AzureContentSafety.__new__(PROXY_AzureContentSafety)
    seen = []

    async def fake_test_violation(content, source=None):
        seen.append((content, source))

    guard.test_violation = fake_test_violation
    await guard.async_pre_call_hook(
        user_api_key_dict=user_api_key,
        cache=DualCache(),
        data=data,
        call_type=call_type,
    )
    assert ("scan me", "input") in seen


@pytest.mark.asyncio
async def test_azure_content_safety_post_call_checks_all_choices(user_api_key):
    """Krrish blocker: ``n>1`` responses must not bypass Azure Content Safety
    by placing the unsafe text in ``choices[1+]``."""
    from fastapi import HTTPException
    from litellm.proxy.hooks.azure_content_safety import PROXY_AzureContentSafety

    guard = PROXY_AzureContentSafety.__new__(PROXY_AzureContentSafety)
    seen_outputs = []

    async def fake_test_violation(content, source=None):
        seen_outputs.append((content, source))
        if "unsafe" in content:
            raise HTTPException(status_code=400, detail={"error": "unsafe"})

    guard.test_violation = fake_test_violation
    response = ModelResponse(
        choices=[
            Choices(index=0, message=Message(role="assistant", content="clean")),
            Choices(index=1, message=Message(role="assistant", content="unsafe")),
            Choices(index=2, message=Message(role="assistant", content="later")),
        ]
    )

    with pytest.raises(HTTPException):
        await guard.async_post_call_success_hook(
            data={},
            user_api_key_dict=user_api_key,
            response=response,
        )

    assert seen_outputs == [("clean", "output"), ("unsafe", "output")]


# ── Secret Detection ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_secret_detection_redacts_multimodal_text_parts(user_api_key):
    from litellm_enterprise.enterprise_callbacks.secret_detection import (
        _ENTERPRISE_SecretDetection,
    )

    guard = _ENTERPRISE_SecretDetection()
    data = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "AKIAIOSFODNN7EXAMPLE is the key",
                    },
                    {"type": "image_url", "image_url": {"url": "..."}},
                ],
            }
        ]
    }

    await guard.async_pre_call_hook(
        user_api_key_dict=user_api_key,
        cache=DualCache(),
        data=data,
        call_type="completion",
    )

    parts = data["messages"][0]["content"]
    assert "AKIAIOSFODNN7EXAMPLE" not in parts[0]["text"]
    assert "[REDACTED]" in parts[0]["text"]
    # Non-text part is preserved untouched.
    assert parts[1] == {"type": "image_url", "image_url": {"url": "..."}}


@pytest.mark.asyncio
async def test_secret_detection_redacts_responses_api_input(user_api_key):
    from litellm_enterprise.enterprise_callbacks.secret_detection import (
        _ENTERPRISE_SecretDetection,
    )

    guard = _ENTERPRISE_SecretDetection()
    data = {"input": "leak: AKIAIOSFODNN7EXAMPLE"}

    await guard.async_pre_call_hook(
        user_api_key_dict=user_api_key,
        cache=DualCache(),
        data=data,
        call_type="moderation",
    )

    assert "AKIAIOSFODNN7EXAMPLE" not in data["input"]
    assert "[REDACTED]" in data["input"]


# ── OpenAI Moderation ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_openai_moderation_inspects_multimodal_content(monkeypatch, user_api_key):
    """The aggregated text passed to ``llm_router.amoderation`` must include
    list-format text parts and Responses-API input — without this, multimodal
    content silently passed moderation."""
    from litellm.enterprise.enterprise_hooks.openai_moderation import (
        ENTERPRISE_OpenAI_Moderation,
    )

    guard = ENTERPRISE_OpenAI_Moderation()

    seen_inputs = []

    class FakeModeration:
        results = [type("R", (), {"flagged": False})()]

    async def fake_amoderation(model, input):
        seen_inputs.append(input)
        return FakeModeration()

    fake_router = MagicMock()
    fake_router.amoderation = AsyncMock(side_effect=fake_amoderation)

    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", fake_router, raising=False)

    await guard.async_moderation_hook(
        data={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "alpha "},
                        {"type": "image_url", "image_url": {"url": "..."}},
                        {"type": "text", "text": "beta"},
                    ],
                }
            ]
        },
        user_api_key_dict=user_api_key,
        call_type="acompletion",
    )

    assert seen_inputs == ["alpha beta"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured_after_init", "expected_model"),
    [("omni-moderation-2024-09-26", "omni-moderation-2024-09-26"), (None, DEFAULT_OPENAI_MODERATIONS_MODEL)],
)
async def test_openai_moderation_reads_model_name_at_call_time(
    monkeypatch, user_api_key, configured_after_init, expected_model
):
    """``litellm_settings`` applies ``callbacks`` and ``openai_moderations_model_name`` in YAML
    order, so the hook must resolve the model when it runs, not when it is constructed."""
    from litellm.enterprise.enterprise_hooks.openai_moderation import (
        ENTERPRISE_OpenAI_Moderation,
    )

    monkeypatch.setattr(litellm, "openai_moderations_model_name", None)
    guard = ENTERPRISE_OpenAI_Moderation()
    monkeypatch.setattr(litellm, "openai_moderations_model_name", configured_after_init)

    class FakeModeration:
        results = [type("R", (), {"flagged": False})()]

    fake_router = MagicMock()
    fake_router.amoderation = AsyncMock(return_value=FakeModeration())
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", fake_router, raising=False)

    await guard.async_moderation_hook(
        data={"messages": [{"role": "user", "content": "hello"}]},
        user_api_key_dict=user_api_key,
        call_type="acompletion",
    )

    fake_router.amoderation.assert_awaited_once_with(model=expected_model, input="hello")


@pytest.mark.asyncio
async def test_openai_moderation_error_raising(monkeypatch, respx_mock):
    from litellm.enterprise.enterprise_hooks.openai_moderation import (
        ENTERPRISE_OpenAI_Moderation,
    )
    from litellm.proxy.utils import hash_token

    monkeypatch.setattr(litellm, "openai_moderations_model_name", "omni-moderation-latest")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    openai_mod: Final = ENTERPRISE_OpenAI_Moderation()
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=hash_token("sk-98765"))

    llm_router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "omni-moderation-latest",
                "litellm_params": {
                    "model": "omni-moderation-latest",
                    "api_key": "fake-key",
                },
            }
        ]
    )

    moderation_route: Final = respx_mock.post("https://api.openai.com/v1/moderations").respond(
        200,
        json={
            "id": "modr-123",
            "model": "omni-moderation-latest",
            "results": [
                {
                    "flagged": True,
                    "categories": {"harassment": True},
                    "category_scores": {"harassment": 0.97},
                }
            ],
        },
    )

    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(proxy_server, "llm_router", llm_router)

    with pytest.raises(Exception, match="Violated content safety policy") as exc_info:
        await openai_mod.async_moderation_hook(
            data={
                "messages": [
                    {
                        "role": "user",
                        "content": "fuck off you're the worst",
                    }
                ]
            },
            user_api_key_dict=user_api_key_dict,
            call_type="completion",
        )
    assert "Violated content safety policy" in str(exc_info.value)
    assert moderation_route.call_count == 1


# ── Google Text Moderation ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_google_text_moderation_inspects_multimodal_content(user_api_key):
    """The text passed to Google's moderation client must include list-format
    text parts."""
    from litellm.enterprise.enterprise_hooks.google_text_moderation import (
        ENTERPRISE_GoogleTextModeration,
    )

    guard = ENTERPRISE_GoogleTextModeration.__new__(ENTERPRISE_GoogleTextModeration)
    seen_documents = []

    def fake_language_document(content, type_):
        seen_documents.append(content)
        return MagicMock()

    fake_response = MagicMock()
    fake_response.moderation_categories = []

    guard.language_document = fake_language_document
    guard.moderate_text_request = MagicMock(return_value=MagicMock())
    guard.document_type = MagicMock()
    guard.client = MagicMock()
    guard.client.moderate_text = MagicMock(return_value=fake_response)

    await guard.async_moderation_hook(
        data={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hello "},
                        {"type": "image_url", "image_url": {"url": "..."}},
                        {"type": "text", "text": "world"},
                    ],
                }
            ]
        },
        user_api_key_dict=user_api_key,
        call_type="acompletion",
    )

    assert seen_documents == ["hello world"]


class _FinanceFlaggingLanguageClient:
    def __init__(self) -> None:
        self.moderated_texts: Final[list[str]] = []  # mutable-ok: records what reached Google

    def moderate_text(self, request: SimpleNamespace) -> SimpleNamespace:
        self.moderated_texts.append(request.document.content)
        return SimpleNamespace(moderation_categories=[SimpleNamespace(name="Finance", confidence=0.885)])


def _google_text_moderation_flagging_finance():
    from litellm.enterprise.enterprise_hooks.google_text_moderation import (
        ENTERPRISE_GoogleTextModeration,
    )

    guard: Final = ENTERPRISE_GoogleTextModeration.__new__(ENTERPRISE_GoogleTextModeration)
    guard.client = _FinanceFlaggingLanguageClient()
    guard.language_document = lambda content, type_: SimpleNamespace(content=content)
    guard.moderate_text_request = lambda document: SimpleNamespace(document=document)
    guard.document_type = "PLAIN_TEXT"
    guard.finance_confidence_threshold = 0.8
    return guard


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "data"),
    [
        ("aembedding", {"model": "text-embedding-ada-002", "input": "stocks"}),
        ("embedding", {"model": "text-embedding-ada-002", "input": ["stocks", "mortgage"]}),
        ("allm_passthrough_route", {"model": "gigachat-embeddings", "endpoint": "embeddings", "input": ["stocks"]}),
    ],
)
async def test_google_text_moderation_leaves_embedding_input_unmoderated(
    user_api_key: UserAPIKeyAuth, call_type: CallTypesLiteral, data: dict[str, object]
):
    guard: Final = _google_text_moderation_flagging_finance()

    await guard.async_moderation_hook(data=data, user_api_key_dict=user_api_key, call_type=call_type)

    assert guard.client.moderated_texts == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "data"),
    [
        ("acompletion", {"model": "gpt-4o", "messages": [{"role": "user", "content": "stocks"}]}),
        ("anthropic_messages", {"model": "claude", "messages": [{"role": "user", "content": "stocks"}]}),
        ("aresponses", {"model": "gpt-4o", "input": "stocks"}),
        (
            "allm_passthrough_route",
            {"model": "gigachat", "endpoint": "chat/completions", "messages": [{"role": "user", "content": "stocks"}]},
        ),
        (
            "allm_passthrough_route",
            {
                "model": "gigachat",
                "endpoint": "chat/completions#embeddings",
                "messages": [{"role": "user", "content": "stocks"}],
            },
        ),
    ],
)
async def test_google_text_moderation_still_blocks_conversations(
    user_api_key: UserAPIKeyAuth, call_type: CallTypesLiteral, data: dict[str, object]
):
    guard: Final = _google_text_moderation_flagging_finance()

    with pytest.raises(HTTPException) as exc_info:
        await guard.async_moderation_hook(data=data, user_api_key_dict=user_api_key, call_type=call_type)

    assert exc_info.value.status_code == 400
    assert guard.client.moderated_texts == ["stocks"]


async def _text_hooks_inspected(
    call_type: str,
    monkeypatch: pytest.MonkeyPatch,
    data: dict[str, object] | None = None,
    *,
    skip_system_message_in_guardrail: bool | None = None,
    skip_tool_message_in_guardrail: bool | None = None,
) -> tuple[bool, bool]:
    from litellm.enterprise.enterprise_hooks.banned_keywords import ENTERPRISE_BannedKeywords
    from litellm.proxy.hooks.azure_content_safety import PROXY_AzureContentSafety

    monkeypatch.setattr("litellm.banned_keywords_list", ["forbidden"], raising=False)
    payload: Final = (
        dict(data)
        if data is not None
        else {"messages": [{"role": "user", "content": [{"type": "text", "text": "forbidden"}]}]}
    )
    banned_hook: Final = ENTERPRISE_BannedKeywords(
        skip_system_message_in_guardrail=skip_system_message_in_guardrail,
        skip_tool_message_in_guardrail=skip_tool_message_in_guardrail,
    )
    try:
        await banned_hook.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed", user_id="u"),
            cache=DualCache(),
            data=payload,
            call_type=call_type,
        )
    except HTTPException:
        keyword_refused: Final = True
    else:
        keyword_refused: Final = False
    azure: Final = PROXY_AzureContentSafety.__new__(PROXY_AzureContentSafety)
    azure.skip_system_message_in_guardrail = skip_system_message_in_guardrail
    azure.skip_tool_message_in_guardrail = skip_tool_message_in_guardrail
    azure.test_violation = AsyncMock()
    await azure.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed", user_id="u"),
        cache=DualCache(),
        data=payload,
        call_type=call_type,
    )
    return keyword_refused, azure.test_violation.await_count > 0


def test_redundant_text_guardrail_scan_scope_knob_has_no_effect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.guardrails._content_utils import is_text_content_call_type, iter_message_text

    assert not hasattr(litellm, "text_guardrail_scan_scope")
    monkeypatch.setattr(litellm, "text_guardrail_scan_scope", "messages", raising=False)
    assert is_text_content_call_type("anthropic_messages") is True
    assert is_text_content_call_type("responses") is True
    assert list(
        iter_message_text({"messages": [{"role": "user", "content": "hello"}]}, call_type="anthropic_messages")
    ) == ["hello"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "inspected"),
    [
        ("completion", True),
        ("acompletion", True),
        ("aresponses", True),
        ("responses", True),
        ("acompact_responses", True),
        ("compact_responses", True),
        ("anthropic_messages", True),
        ("aembedding", False),
        ("embedding", False),
    ],
)
async def test_text_guardrails_inspect_user_text_on_covered_routes(
    monkeypatch: pytest.MonkeyPatch, call_type: str, inspected: bool
) -> None:
    assert await _text_hooks_inspected(call_type, monkeypatch) == (inspected, inspected)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "payload"),
    [
        ("anthropic_messages", {"system": "forbidden", "messages": [{"role": "user", "content": "hello"}]}),
        ("aresponses", {"instructions": "forbidden", "input": "hello"}),
        ("responses", {"instructions": "forbidden", "input": "hello"}),
        ("acompact_responses", {"instructions": "forbidden", "input": "hello"}),
        (
            "anthropic_messages",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "forbidden"}],
                    }
                ]
            },
        ),
        (
            "anthropic_messages",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": [{"type": "text", "text": "forbidden"}],
                            }
                        ],
                    }
                ]
            },
        ),
    ],
)
async def test_text_guardrails_keep_top_level_system_instructions_and_tool_results_outside_default(
    monkeypatch: pytest.MonkeyPatch,
    call_type: str,
    payload: dict[str, object],
) -> None:
    from litellm.proxy.guardrails._content_utils import iter_message_text

    assert list(iter_message_text(payload, call_type=call_type)) != ["forbidden"]
    keyword_refused, _ = await _text_hooks_inspected(call_type, monkeypatch, data=payload)
    assert keyword_refused is False


def test_iter_message_text_opt_in_system_instructions_and_tool_results_respect_skip_flags() -> None:
    from litellm.proxy.guardrails._content_utils import iter_message_text

    anthropic_payload: Final[dict[str, object]] = {
        "system": "top-level-sys",
        "messages": [
            {"role": "system", "content": "in-sequence-sys"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "user-msg"},
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "tool-res-str"},
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_2",
                        "content": [{"type": "text", "text": "tool-res-list"}],
                    },
                ],
            },
        ],
    }
    responses_payload: Final[dict[str, object]] = {"instructions": "dev-instructions", "input": "user-input"}

    assert list(iter_message_text(anthropic_payload, call_type="anthropic_messages")) == [
        "in-sequence-sys",
        "user-msg",
    ]
    assert list(
        iter_message_text(
            anthropic_payload,
            call_type="anthropic_messages",
            include_top_level_system=True,
            include_tool_results=True,
        )
    ) == ["top-level-sys", "in-sequence-sys", "user-msg", "tool-res-str", "tool-res-list"]
    assert list(
        iter_message_text(
            anthropic_payload,
            call_type="anthropic_messages",
            include_top_level_system=True,
            include_tool_results=True,
            skip_system_message=True,
            skip_tool_message=True,
        )
    ) == ["in-sequence-sys", "user-msg"]

    assert list(iter_message_text(responses_payload, call_type="responses")) == ["user-input"]
    assert list(iter_message_text(responses_payload, call_type="responses", include_top_level_system=True)) == [
        "dev-instructions",
        "user-input",
    ]
    assert list(
        iter_message_text(
            responses_payload,
            call_type="responses",
            include_top_level_system=True,
            skip_system_message=True,
        )
    ) == ["user-input"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("global_skip", "per_guardrail_skip", "expected_inspected"),
    [
        (False, None, True),
        (True, None, False),
        (False, True, False),
        (True, False, True),
    ],
)
async def test_native_text_hooks_honor_skip_system_and_tool_precedence(
    monkeypatch: pytest.MonkeyPatch,
    global_skip: bool,
    per_guardrail_skip: bool | None,
    expected_inspected: bool,
) -> None:
    monkeypatch.setattr(litellm, "skip_system_message_in_guardrail", global_skip, raising=False)
    monkeypatch.setattr(litellm, "skip_tool_message_in_guardrail", global_skip, raising=False)

    system_result: Final = await _text_hooks_inspected(
        "acompletion",
        monkeypatch,
        data={"messages": [{"role": "system", "content": "forbidden"}]},
        skip_system_message_in_guardrail=per_guardrail_skip,
    )
    tool_result: Final = await _text_hooks_inspected(
        "acompletion",
        monkeypatch,
        data={"messages": [{"role": "tool", "content": "forbidden"}]},
        skip_tool_message_in_guardrail=per_guardrail_skip,
    )
    responses_tool_result: Final = await _text_hooks_inspected(
        "responses",
        monkeypatch,
        data={"input": [{"type": "function_call_output", "call_id": "c1", "output": "forbidden"}]},
        skip_tool_message_in_guardrail=per_guardrail_skip,
    )

    assert system_result == (expected_inspected, expected_inspected)
    assert tool_result == (expected_inspected, expected_inspected)
    assert responses_tool_result == (expected_inspected, expected_inspected)


@pytest.mark.asyncio
async def test_anthropic_in_sequence_system_stays_inspected_when_skip_system_is_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "skip_system_message_in_guardrail", True, raising=False)

    result: Final = await _text_hooks_inspected(
        "anthropic_messages",
        monkeypatch,
        data={
            "system": "trusted-app-prompt",
            "messages": [{"role": "system", "content": "forbidden"}],
        },
        skip_system_message_in_guardrail=True,
    )

    assert result == (True, True)


@pytest.mark.parametrize(
    ("global_skip", "per_guardrail_skip", "expect_rewritten"),
    [
        (False, None, True),
        (True, None, False),
        (False, True, False),
        (True, False, True),
    ],
)
def test_walk_user_text_honors_skip_system_and_tool_precedence_and_anthropic_distinction(
    monkeypatch: pytest.MonkeyPatch,
    global_skip: bool,
    per_guardrail_skip: bool | None,
    expect_rewritten: bool,
) -> None:
    from types import SimpleNamespace

    from litellm.proxy.guardrails._content_utils import walk_user_text

    monkeypatch.setattr(litellm, "skip_system_message_in_guardrail", global_skip, raising=False)
    monkeypatch.setattr(litellm, "skip_tool_message_in_guardrail", global_skip, raising=False)
    guard: Final = SimpleNamespace(
        skip_system_message_in_guardrail=per_guardrail_skip,
        skip_tool_message_in_guardrail=per_guardrail_skip,
    )

    anthropic_data: Final[dict[str, object]] = {
        "system": "secret",
        "messages": [
            {"role": "system", "content": "secret"},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "secret"}]},
        ],
    }
    walk_user_text(
        anthropic_data,
        lambda text: text.replace("secret", "[MASKED]"),
        guardrail=guard,
        call_type="anthropic_messages",
    )
    expected_value: Final = "[MASKED]" if expect_rewritten else "secret"
    assert anthropic_data == {
        "system": expected_value,
        "messages": [
            {"role": "system", "content": "[MASKED]"},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": expected_value}]},
        ],
    }

    responses_data: Final[dict[str, object]] = {
        "instructions": "secret",
        "input": [
            {"role": "system", "content": "secret"},
            {"type": "function_call_output", "call_id": "c1", "output": "secret"},
            {"role": "user", "content": "secret"},
        ],
    }
    walk_user_text(
        responses_data,
        lambda text: text.replace("secret", "[MASKED]"),
        guardrail=guard,
        call_type="responses",
    )
    assert responses_data == {
        "instructions": expected_value,
        "input": [
            {"role": "system", "content": expected_value},
            {"type": "function_call_output", "call_id": "c1", "output": expected_value},
            {"role": "user", "content": "[MASKED]"},
        ],
    }

    scoped_out_data: Final[dict[str, object]] = {
        "system": "secret",
        "instructions": "secret",
        "messages": [
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "secret"}]},
        ],
    }
    walk_user_text(
        scoped_out_data,
        lambda text: text.replace("secret", "[MASKED]"),
        include_top_level_system=False,
        include_tool_results=False,
    )
    assert scoped_out_data == {
        "system": "secret",
        "instructions": "secret",
        "messages": [
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "secret"}]},
        ],
    }


@pytest.mark.asyncio
async def test_unified_guardrails_honor_skip_flags_and_anthropic_distinction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.llms.anthropic.chat.guardrail_translation.handler import AnthropicMessagesHandler
    from litellm.llms.openai.responses.guardrail_translation.handler import OpenAIResponsesHandler
    from litellm.types.utils import GenericGuardrailAPIInputs

    class _RecordingGuardrail(CustomGuardrail):
        def __init__(
            self,
            *,
            skip_system_message_in_guardrail: bool | None = None,
            skip_tool_message_in_guardrail: bool | None = None,
        ) -> None:
            super().__init__(guardrail_name="rec")
            self.skip_system_message_in_guardrail = skip_system_message_in_guardrail
            self.skip_tool_message_in_guardrail = skip_tool_message_in_guardrail
            self.seen_texts: list[str] = []  # mutable-ok: test recorder

        async def apply_guardrail(
            self,
            inputs: GenericGuardrailAPIInputs,
            request_data: dict,
            input_type: str,
            logging_obj: object = None,
        ) -> GenericGuardrailAPIInputs:
            self.seen_texts.extend(inputs.get("texts") or [])
            return inputs

    monkeypatch.setattr(litellm, "skip_system_message_in_guardrail", True, raising=False)
    monkeypatch.setattr(litellm, "skip_tool_message_in_guardrail", True, raising=False)

    skip_guard: Final = _RecordingGuardrail()
    await AnthropicMessagesHandler().process_input_messages(
        data={
            "model": "claude-haiku-4-5",
            "system": "trusted-top-level",
            "messages": [
                {"role": "system", "content": "untrusted-midturn"},
                {"role": "user", "content": "hello-user"},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "tool-out"}]},
            ],
        },
        guardrail_to_apply=skip_guard,
    )
    assert "trusted-top-level" not in skip_guard.seen_texts
    assert "tool-out" not in skip_guard.seen_texts
    assert "untrusted-midturn" in skip_guard.seen_texts
    assert "hello-user" in skip_guard.seen_texts

    override_guard: Final = _RecordingGuardrail(
        skip_system_message_in_guardrail=False,
        skip_tool_message_in_guardrail=False,
    )
    await OpenAIResponsesHandler().process_input_messages(
        data={
            "model": "gpt-4o",
            "instructions": "dev-instructions",
            "input": [
                {"role": "user", "content": "hello-responses"},
                {"type": "function_call_output", "call_id": "c1", "output": "fn-output"},
            ],
        },
        guardrail_to_apply=override_guard,
    )
    assert "dev-instructions" in override_guard.seen_texts
    assert "hello-responses" in override_guard.seen_texts
    assert "fn-output" in override_guard.seen_texts


@pytest.mark.asyncio
async def test_azure_content_safety_chunks_oversized_text_and_checks_subsequent_user_input() -> None:
    from types import SimpleNamespace

    from litellm.proxy.guardrails.guardrail_hooks.azure.base import AZURE_CONTENT_SAFETY_MAX_TEXT_LENGTH
    from litellm.proxy.hooks.azure_content_safety import _PROXY_AzureContentSafety

    class _FakeAzureHttpError(Exception):
        pass

    class _FakeTextCategory:
        HATE = "HATE"
        SELF_HARM = "SELF_HARM"
        SEXUAL = "SEXUAL"
        VIOLENCE = "VIOLENCE"

        def __iter__(self):
            return iter((self.HATE, self.SELF_HARM, self.SEXUAL, self.VIOLENCE))

    seen_texts: Final[list[str]] = []

    class _FakeClient:
        async def analyze_text(self, request: SimpleNamespace) -> SimpleNamespace:
            if len(request.text) > AZURE_CONTENT_SAFETY_MAX_TEXT_LENGTH:
                raise _FakeAzureHttpError("text exceeds 10000 characters")
            seen_texts.append(request.text)
            severity = 6 if "forbidden" in request.text else 0
            return SimpleNamespace(categories_analysis=[SimpleNamespace(category="HATE", severity=severity)])

    azure: Final = _PROXY_AzureContentSafety.__new__(_PROXY_AzureContentSafety)
    azure.text_category = _FakeTextCategory()
    azure.analyze_text_options = lambda text, output_type: SimpleNamespace(text=text, output_type=output_type)
    azure.analyze_text_output_type = SimpleNamespace(EIGHT_SEVERITY_LEVELS="EIGHT_SEVERITY_LEVELS")
    azure.azure_http_error = _FakeAzureHttpError
    azure.thresholds = {"HATE": 4, "SELF_HARM": 4, "SEXUAL": 4, "VIOLENCE": 4}
    azure.client = _FakeClient()

    long_prompt: Final = "a" * (AZURE_CONTENT_SAFETY_MAX_TEXT_LENGTH + 2000)
    with pytest.raises(HTTPException) as exc_info:
        await azure.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
            cache=DualCache(),
            data={"input": [long_prompt, "forbidden user prompt"]},
            call_type="responses",
        )

    assert exc_info.value.status_code == 400
    assert all(len(chunk) <= AZURE_CONTENT_SAFETY_MAX_TEXT_LENGTH for chunk in seen_texts)
    assert "".join(seen_texts[:2]) == long_prompt
    assert seen_texts[2] == "forbidden user prompt"


def test_build_inspection_messages_does_not_flatten_native_tool_result_blocks() -> None:
    from litellm.proxy.guardrails._content_utils import build_inspection_messages, iter_message_text

    tool_result_block: Final = {"type": "tool_result", "tool_use_id": "toolu_1", "content": "Alice Smith"}
    data: Final[dict[str, object]] = {"messages": [{"role": "user", "content": [tool_result_block]}]}

    assert list(iter_message_text(data)) == []
    assert list(iter_message_text(data, include_tool_results=True)) == ["Alice Smith"]
    assert build_inspection_messages(data) == []
