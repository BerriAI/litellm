"""
Unit tests for the Headroom guardrail.

Tests cover:
- apply_guardrail compresses messages via /v1/compress and returns them as structured_messages
- x-headroom-bypass: true header causes guardrail to skip compression
- missing or empty messages are passed through unchanged
- response-type input is passed through unchanged
- /v1/compress HTTP error raises HTTPException (fail_closed, the default)
- /v1/compress returning malformed JSON raises HTTPException
- /v1/compress non-2xx surfaces as httpx.HTTPStatusError (raise_for_status),
  not a status_code check on the returned response -- both are handled
- unreachable_fallback="fail_open" forwards the request uncompressed instead of raising
- tokens_saved is derived from tokens_before/tokens_after when the compression
  service omits it, passed through verbatim when present, and skipped (without
  breaking compression) when the token counts are not numeric
- CCR: headroom_retrieve tool injected when compressed messages contain hashes
- CCR: async_should_run_agentic_loop returns True when response has headroom_retrieve tool calls
- CCR: async_build_agentic_loop_plan calls retrieve endpoint and builds follow-up messages
- CCR: streaming /chat/completions is converted to a non-streaming call so the agentic
  loop resolves the retrieve tool call, then fake-streamed back to the client
"""

import asyncio
import datetime
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Final, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
import yaml
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import SecretStr

import litellm
from litellm.litellm_core_utils.chat_completion_agentic_loop import billed_responses_follow_up
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy.guardrails.guardrail_hooks.headroom.headroom import (
    HEADROOM_RETRIEVE_TOOL_NAME,
    HeadroomGuardrail,
    _session_affinity,
    has_headroom_retrieve_tool,
)
from litellm.proxy.spend_tracking.compression_savings import (
    extract_compression_saved_tokens,
)
from litellm.types.integrations.custom_logger import (
    HEADROOM_CONVERTED_STREAM_KEY,
    HEADROOM_STREAM_OPTIONS_KEY,
    AgenticLoopPlan,
)
from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.proxy._types import LitellmUserRoles
from litellm.types.proxy.guardrails.guardrail_hooks.headroom import (
    HEADROOM_REQUEST_CONTEXT_KEY,
    HeadroomCompressionMode,
    HeadroomRequestContext,
)
from litellm.types.utils import (
    CallTypes,
    GenericGuardrailAPIInputs,
)
from tests._master_key import MASTER_KEY

FAKE_API_BASE = "https://headroom.example.com"
FAKE_API_KEY = "test-key"

# The system prompt, the last user turn and the last assistant turn are never
# sent to the compression service, so a fixture needs history for anything to
# be eligible: only index 1 is.
ORIGINAL_MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "A" * 5000},
    {"role": "assistant", "content": "Understood."},
    {"role": "user", "content": "and what about B?"},
]
COMPRESSIBLE_MESSAGES = [ORIGINAL_MESSAGES[1]]
COMPRESSED_MESSAGES = [{"role": "user", "content": "A" * 500}]
COMPRESSED_MESSAGES_WITH_HASH = [
    {
        "role": "user",
        "content": "Summary. Retrieve more: hash=b573993006976af767214fac",
    },
]
EXPECTED_MESSAGES = [
    ORIGINAL_MESSAGES[0],
    COMPRESSED_MESSAGES[0],
    ORIGINAL_MESSAGES[2],
    ORIGINAL_MESSAGES[3],
]
EXPECTED_MESSAGES_WITH_HASH = [
    ORIGINAL_MESSAGES[0],
    COMPRESSED_MESSAGES_WITH_HASH[0],
    ORIGINAL_MESSAGES[2],
    ORIGINAL_MESSAGES[3],
]


def _make_guardrail(**kwargs) -> HeadroomGuardrail:
    defaults = dict(
        api_base=FAKE_API_BASE,
        api_key=FAKE_API_KEY,
        guardrail_name="headroom",
        default_on=True,
    )
    defaults.update(kwargs)
    return HeadroomGuardrail(**defaults)


def _make_compress_response(
    messages: list,
    status: int = 200,
    ccr_hashes: list[str] | None = None,
) -> MagicMock:
    mock = MagicMock()
    mock.status_code = status
    mock.json.return_value = {
        "messages": messages,
        "tokens_before": 1000,
        "tokens_after": 100,
        "compression_ratio": 0.1,
        "transforms_applied": ["router:smart_crusher:0.35"],
        **({} if ccr_hashes is None else {"ccr_hashes": ccr_hashes}),
    }
    mock.text = ""
    return mock


def _make_retrieve_response(original_content: str, status: int = 200) -> MagicMock:
    mock = MagicMock()
    mock.status_code = status
    mock.json.return_value = {"original_content": original_content}
    mock.text = original_content
    return mock


def _make_openai_response_with_tool_call(tool_name: str, arguments: dict, tool_id: str = "call_abc123") -> MagicMock:
    fn = MagicMock()
    fn.name = tool_name
    fn.arguments = json.dumps(arguments)

    tc = MagicMock()
    tc.id = tool_id
    tc.type = "function"
    tc.function = fn

    message = MagicMock()
    message.content = None
    message.tool_calls = [tc]

    choice = MagicMock()
    choice.message = message

    response = MagicMock()
    response.choices = [choice]
    return response


@pytest.fixture
def guardrail() -> HeadroomGuardrail:
    return _make_guardrail()


def _issued_context(
    *hashes: str,
    affinity: str | None = None,
    expires_at: float = float("inf"),
    owner: str | None = None,
) -> tuple[HeadroomRequestContext, ...]:
    issuer: Final = owner if owner is not None else _make_guardrail().request_context_owner
    return (
        HeadroomRequestContext(
            frozenset(hashes), affinity, expires_at, issuer, FAKE_API_BASE, SecretStr(FAKE_API_KEY)
        ),
    )


def _recorded_guardrail_entries(request_data: dict) -> list:
    for container_key in ("metadata", "litellm_metadata"):
        container = request_data.get(container_key)
        if isinstance(container, dict):
            entries = container.get("standard_logging_guardrail_information")
            if isinstance(entries, list):
                return entries
    return []


def _applied_guardrails(request_data: dict) -> list:
    for container_key in ("metadata", "litellm_metadata"):
        container = request_data.get(container_key)
        if isinstance(container, dict) and isinstance(container.get("applied_guardrails"), list):
            return container["applied_guardrails"]
    return []


@pytest.mark.asyncio
async def test_apply_guardrail_compresses_and_returns_structured_messages(
    guardrail: HeadroomGuardrail,
):
    inputs = GenericGuardrailAPIInputs(
        texts=["A" * 5000],
        structured_messages=ORIGINAL_MESSAGES,
    )
    mock_response = _make_compress_response(COMPRESSED_MESSAGES)
    auth: Final = UserAPIKeyAuth(api_key="tenant")
    request_data: Final = {"session_id": "conversation", "metadata": {"user_api_key_auth": auth}}

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ) as mock_post:
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data=request_data,
            input_type="request",
        )

    assert mock_post.call_args.kwargs["headers"]["x-headroom-affinity"] == _session_affinity(request_data)
    assert result.get("structured_messages") == EXPECTED_MESSAGES

    entries = _recorded_guardrail_entries(request_data)
    assert len(entries) == 1
    assert entries[0]["guardrail_name"] == "headroom"
    assert entries[0]["guardrail_status"] == "success"
    assert entries[0]["guardrail_provider"] == "headroom"
    assert "headroom" in _applied_guardrails(request_data)


@pytest.mark.asyncio
async def test_apply_guardrail_leaves_background_requests_uncompressed(
    guardrail: HeadroomGuardrail,
):
    inputs = GenericGuardrailAPIInputs(
        texts=["A" * 5000],
        structured_messages=ORIGINAL_MESSAGES,
    )
    request_data = {"model": "gpt-4o", "background": True}

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=_make_compress_response(COMPRESSED_MESSAGES),
    ) as post:
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data=request_data,
            input_type="request",
        )

    assert result is inputs
    post.assert_not_awaited()
    assert _recorded_guardrail_entries(request_data) == []


def _recorded_guardrail_response(request_data: dict) -> dict:
    entries = request_data["metadata"]["standard_logging_guardrail_information"]
    assert len(entries) == 1
    return entries[0]["guardrail_response"]


@pytest.mark.asyncio
async def test_apply_guardrail_derives_tokens_saved_when_service_omits_it(
    guardrail: HeadroomGuardrail,
):
    inputs = GenericGuardrailAPIInputs(
        texts=["A" * 5000],
        structured_messages=ORIGINAL_MESSAGES,
    )
    # _make_compress_response omits tokens_saved, matching the live service.
    mock_response = _make_compress_response(COMPRESSED_MESSAGES)
    request_data: dict = {"model": "gpt-4o"}

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        await guardrail.apply_guardrail(
            inputs=inputs,
            request_data=request_data,
            input_type="request",
        )

    stats = _recorded_guardrail_response(request_data)
    assert stats["tokens_saved"] == 900

    # Spend tracking reads the entry under the spend-log metadata key.
    entry = request_data["metadata"]["standard_logging_guardrail_information"][0]
    assert extract_compression_saved_tokens({"guardrail_information": [entry]}) == 900


@pytest.mark.asyncio
async def test_apply_guardrail_passes_through_service_sent_tokens_saved(
    guardrail: HeadroomGuardrail,
):
    inputs = GenericGuardrailAPIInputs(
        texts=["A" * 5000],
        structured_messages=ORIGINAL_MESSAGES,
    )
    mock_response = _make_compress_response(COMPRESSED_MESSAGES)
    # Deliberately different from tokens_before - tokens_after (900): the
    # service-sent value must win over the derived one.
    mock_response.json.return_value["tokens_saved"] = 123
    request_data: dict = {"model": "gpt-4o"}

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        await guardrail.apply_guardrail(
            inputs=inputs,
            request_data=request_data,
            input_type="request",
        )

    assert _recorded_guardrail_response(request_data)["tokens_saved"] == 123


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tokens_before, tokens_after",
    [
        ("1000", "100"),
        (True, False),
        (None, None),
    ],
)
async def test_apply_guardrail_skips_derivation_for_non_numeric_token_counts(
    guardrail: HeadroomGuardrail,
    tokens_before,
    tokens_after,
):
    inputs = GenericGuardrailAPIInputs(
        texts=["A" * 5000],
        structured_messages=ORIGINAL_MESSAGES,
    )
    mock_response = _make_compress_response(COMPRESSED_MESSAGES)
    mock_response.json.return_value["tokens_before"] = tokens_before
    mock_response.json.return_value["tokens_after"] = tokens_after
    request_data: dict = {"model": "gpt-4o"}

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data=request_data,
            input_type="request",
        )

    assert "tokens_saved" not in _recorded_guardrail_response(request_data)
    # Compression itself is unaffected by the skipped derivation.
    assert result.get("structured_messages") == EXPECTED_MESSAGES


@pytest.mark.asyncio
async def test_apply_guardrail_injects_retrieve_tool_when_hashes_present(
    guardrail: HeadroomGuardrail,
):
    inputs = GenericGuardrailAPIInputs(
        texts=["A" * 5000],
        structured_messages=ORIGINAL_MESSAGES,
    )
    mock_response = _make_compress_response(COMPRESSED_MESSAGES_WITH_HASH, ccr_hashes=["b573993006976af767214fac"])

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={"model": "gpt-4o"},
            input_type="request",
        )

    tools = result.get("tools")
    assert tools is not None
    assert has_headroom_retrieve_tool(tools)


@pytest.mark.asyncio
async def test_apply_guardrail_no_tool_injected_when_no_hashes(
    guardrail: HeadroomGuardrail,
):
    inputs = GenericGuardrailAPIInputs(
        texts=["A" * 5000],
        structured_messages=ORIGINAL_MESSAGES,
    )
    mock_response = _make_compress_response(COMPRESSED_MESSAGES)

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={"model": "gpt-4o"},
            input_type="request",
        )

    tools = result.get("tools")
    assert not has_headroom_retrieve_tool(tools or [])


@pytest.mark.asyncio
async def test_apply_guardrail_preserves_existing_tools_when_injecting(
    guardrail: HeadroomGuardrail,
):
    existing_tool = {"type": "function", "function": {"name": "my_tool", "parameters": {}}}
    inputs = GenericGuardrailAPIInputs(
        texts=["A" * 5000],
        structured_messages=ORIGINAL_MESSAGES,
        tools=[existing_tool],
    )
    mock_response = _make_compress_response(COMPRESSED_MESSAGES_WITH_HASH, ccr_hashes=["b573993006976af767214fac"])

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={"model": "gpt-4o"},
            input_type="request",
        )

    tools = result.get("tools")
    assert tools is not None
    assert isinstance(tools, list)
    assert any(isinstance(t, dict) and t.get("function", {}).get("name") == "my_tool" for t in tools)
    assert has_headroom_retrieve_tool(tools)


@pytest.mark.asyncio
async def test_async_should_run_agentic_loop_returns_true_for_retrieve_call(
    guardrail: HeadroomGuardrail,
):
    retrieve_tool_def = [{"type": "function", "function": {"name": HEADROOM_RETRIEVE_TOOL_NAME}}]
    response = _make_openai_response_with_tool_call(
        tool_name=HEADROOM_RETRIEVE_TOOL_NAME,
        arguments={"hash": "b573993006976af767214fac"},
    )

    should_run, ctx = await guardrail.async_should_run_agentic_loop(
        response=response,
        model="gpt-4o",
        messages=[],
        tools=retrieve_tool_def,
        stream=False,
        custom_llm_provider="openai",
        kwargs={},
    )

    assert should_run is True
    assert len(ctx["tool_calls"]) == 1
    assert ctx["tool_calls"][0]["arguments"]["hash"] == "b573993006976af767214fac"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name_a, base_a, name_b, base_b",
    [
        ("headroom-a", "https://headroom-a.example.com", "headroom-b", "https://headroom-b.example.com"),
        ("headroom", "https://headroom-a.example.com", "headroom", "https://headroom-b.example.com"),
        ("headroom-a", "https://headroom.example.com", "headroom-b", "https://headroom.example.com"),
    ],
)
async def test_async_should_run_agentic_loop_declines_retrieve_issued_by_another_guardrail(
    name_a: str, base_a: str, name_b: str, base_b: str
):
    original_content: Final = "the full uncompressed document"
    issued_hash: Final = "b573993006976af767214fac"
    handler_b: Final = MagicMock(
        post=AsyncMock(return_value=_make_compress_response(COMPRESSED_MESSAGES_WITH_HASH, ccr_hashes=[issued_hash])),
        get=AsyncMock(return_value=_make_retrieve_response(original_content)),
    )
    guardrail_a: Final = _make_guardrail(api_base=base_a, guardrail_name=name_a, async_handler=MagicMock())
    guardrail_b: Final = _make_guardrail(api_base=base_b, guardrail_name=name_b, async_handler=handler_b)
    request_data: Final[dict[str, object]] = {"model": "gpt-4o"}

    result_b: Final = await guardrail_b.apply_guardrail(
        inputs=GenericGuardrailAPIInputs(texts=["A" * 5000], structured_messages=ORIGINAL_MESSAGES, tools=[]),
        request_data=request_data,
        input_type="request",
    )

    tools: Final = result_b.get("tools")
    assert has_headroom_retrieve_tool(tools)
    response: Final = _make_openai_response_with_tool_call(
        tool_name=HEADROOM_RETRIEVE_TOOL_NAME,
        arguments={"hash": issued_hash, "query": "what was dropped?"},
    )
    kwargs: Final = dict(request_data)

    litellm.logging_callback_manager.add_litellm_callback(guardrail_b)
    try:
        a_claims: Final = await _claims(guardrail_a, response, tools, kwargs)
    finally:
        litellm.logging_callback_manager.remove_callback_from_all_lists(guardrail_b)
    assert not a_claims, "must not claim a hash another live guardrail issued"
    assert await _claims(guardrail_b, response, tools, kwargs), "the issuing guardrail must claim the retrieve call"
    plan: Final = await _retrieve_plan(guardrail_b, (issued_hash,), response, kwargs)
    assert _tool_results(plan) == [original_content]
    handler_b.get.assert_awaited_once()


async def _claims(guardrail: HeadroomGuardrail, response: object, tools: object, kwargs: dict[str, object]) -> bool:
    should_run, _ = await guardrail.async_should_run_agentic_loop(
        response=response,
        model="gpt-4o",
        messages=[],
        tools=tools,
        stream=False,
        custom_llm_provider="openai",
        kwargs=kwargs,
    )
    return should_run


def _tool_results(plan: AgenticLoopPlan) -> list[object]:
    patch_: Final = plan.request_patch
    assert patch_ is not None
    return [m.get("content") for m in patch_.messages if isinstance(m, dict) and m.get("role") == "tool"]


async def _retrieve_plan(
    guardrail: HeadroomGuardrail, retrieve_hashes: tuple[str, ...], response: object, kwargs: dict[str, object]
) -> AgenticLoopPlan:
    return await guardrail.async_build_agentic_loop_plan(
        tools={
            "tool_calls": [
                {
                    "id": f"call_{retrieve_hash}",
                    "type": "function",
                    "name": HEADROOM_RETRIEVE_TOOL_NAME,
                    "arguments": {"hash": retrieve_hash, "query": "what was dropped?"},
                }
                for retrieve_hash in retrieve_hashes
            ]
        },
        model="gpt-4o",
        messages=[{"role": "user", "content": "What does it say?"}],
        response=response,
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={},
        logging_obj=None,
        stream=False,
        kwargs=kwargs,
    )


@pytest.mark.asyncio
async def test_guardrails_stacked_on_one_request_each_answer_the_hashes_they_issued():
    hash_a: Final = "aaaaaaaaaaaaaaaaaaaaaaaa"
    hash_b: Final = "bbbbbbbbbbbbbbbbbbbbbbbb"
    handler_a: Final = MagicMock(
        post=AsyncMock(return_value=_make_compress_response(COMPRESSED_MESSAGES_WITH_HASH, ccr_hashes=[hash_a])),
        get=AsyncMock(return_value=_make_retrieve_response("rows only headroom-a stored")),
    )
    handler_b: Final = MagicMock(
        post=AsyncMock(return_value=_make_compress_response(COMPRESSED_MESSAGES_WITH_HASH, ccr_hashes=[hash_b])),
        get=AsyncMock(return_value=_make_retrieve_response("rows only headroom-b stored")),
    )
    guardrail_a: Final = _make_guardrail(guardrail_name="headroom-a", async_handler=handler_a)
    guardrail_b: Final = _make_guardrail(
        guardrail_name="headroom-b", api_base="https://headroom-b.example.com", async_handler=handler_b
    )
    request_data: Final[dict[str, object]] = {"model": "gpt-4o"}
    inputs: Final = GenericGuardrailAPIInputs(texts=["A" * 5000], structured_messages=ORIGINAL_MESSAGES, tools=[])
    compressed_by_a: Final = await guardrail_a.apply_guardrail(
        inputs=inputs, request_data=request_data, input_type="request"
    )
    tools: Final = (
        await guardrail_b.apply_guardrail(inputs=compressed_by_a, request_data=request_data, input_type="request")
    ).get("tools")

    def _asks_for(*retrieve_hashes: str) -> litellm.ModelResponse:
        return litellm.ModelResponse(
            choices=[
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call_{retrieve_hash}",
                                "type": "function",
                                "function": {
                                    "name": HEADROOM_RETRIEVE_TOOL_NAME,
                                    "arguments": json.dumps({"hash": retrieve_hash, "query": "what was dropped?"}),
                                },
                            }
                            for retrieve_hash in retrieve_hashes
                        ],
                    },
                }
            ]
        )

    kwargs: Final = dict(request_data)
    litellm.logging_callback_manager.add_litellm_callback(guardrail_a)
    litellm.logging_callback_manager.add_litellm_callback(guardrail_b)
    try:
        claims_for_a: Final = [await _claims(g, _asks_for(hash_a), tools, kwargs) for g in (guardrail_a, guardrail_b)]
        claims_for_b: Final = [await _claims(g, _asks_for(hash_b), tools, kwargs) for g in (guardrail_a, guardrail_b)]
        a_claims_both: Final = await _claims(guardrail_a, _asks_for(hash_a, hash_b), tools, kwargs)
        plan: Final = await _retrieve_plan(guardrail_a, (hash_a, hash_b), _asks_for(hash_a, hash_b), kwargs)
    finally:
        litellm.logging_callback_manager.remove_callback_from_all_lists(guardrail_a)
        litellm.logging_callback_manager.remove_callback_from_all_lists(guardrail_b)

    assert claims_for_a == [True, False]
    assert claims_for_b == [False, True]
    assert a_claims_both
    assert _tool_results(plan) == ["rows only headroom-a stored", "rows only headroom-b stored"]
    assert plan.request_patch is not None
    follow_up_kwargs: Final = dict(plan.request_patch.kwargs)
    assert await _claims(guardrail_b, _asks_for(hash_b), tools, follow_up_kwargs), "b's hashes outlive a's round"




@pytest.mark.asyncio
@pytest.mark.parametrize(
    "new_base, expected_key",
    [
        ("https://headroom-b-new.example.com", "key-before-the-edit"),
        ("https://headroom-b.example.com", "key-after-the-edit"),
    ],
)
async def test_retrieve_after_an_edit_goes_to_the_service_that_compressed_the_rows(new_base: str, expected_key: str):
    issued_hash: Final = "b573993006976af767214fac"
    old_base: Final = "https://headroom-b.example.com"
    rows: Final = "rows only the old service stored"

    async def retrieve(url: str, **_: object) -> MagicMock:
        return _make_retrieve_response(rows) if url.startswith(old_base) else _make_retrieve_response("", status=404)

    handler: Final = MagicMock(
        post=AsyncMock(return_value=_make_compress_response(COMPRESSED_MESSAGES_WITH_HASH, ccr_hashes=[issued_hash])),
        get=AsyncMock(side_effect=retrieve),
    )
    before_edit: Final = _make_guardrail(
        guardrail_id="headroom-b-row", api_base=old_base, api_key="key-before-the-edit", async_handler=handler
    )
    request_data: Final[dict[str, object]] = {"model": "gpt-4o"}
    tools: Final = (
        await before_edit.apply_guardrail(
            inputs=GenericGuardrailAPIInputs(texts=["A" * 5000], structured_messages=ORIGINAL_MESSAGES, tools=[]),
            request_data=request_data,
            input_type="request",
        )
    ).get("tools")
    after_edit: Final = _make_guardrail(
        guardrail_id="headroom-b-row", api_base=new_base, api_key="key-after-the-edit", async_handler=handler
    )
    response: Final = _make_openai_response_with_tool_call(
        tool_name=HEADROOM_RETRIEVE_TOOL_NAME, arguments={"hash": issued_hash}
    )
    kwargs: Final = dict(request_data)

    assert await _claims(after_edit, response, tools, kwargs)
    plan: Final = await _retrieve_plan(after_edit, (issued_hash,), response, kwargs)
    assert _tool_results(plan) == [rows]
    assert [(c.kwargs["url"], c.kwargs["headers"]["Authorization"]) for c in handler.get.await_args_list] == [
        (f"{old_base}/v1/retrieve/{issued_hash}", f"Bearer {expected_key}")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("old_address_failure", [httpx.ConnectError("connection refused"), 502])
async def test_retrieve_after_an_edit_falls_back_to_the_new_address_once_the_old_one_stops_answering(
    old_address_failure: httpx.ConnectError | int,
):
    issued_hash: Final = "b573993006976af767214fac"
    old_base: Final = "https://headroom-b.example.com"
    new_base: Final = "https://headroom-b-new.example.com"
    rows: Final = "rows the new address still reaches"

    async def retrieve(url: str, **_: object) -> MagicMock:
        if url.startswith(new_base):
            return _make_retrieve_response(rows)
        if isinstance(old_address_failure, int):
            return _make_retrieve_response("", status=old_address_failure)
        raise old_address_failure

    handler: Final = MagicMock(
        post=AsyncMock(return_value=_make_compress_response(COMPRESSED_MESSAGES_WITH_HASH, ccr_hashes=[issued_hash])),
        get=AsyncMock(side_effect=retrieve),
    )
    before_edit: Final = _make_guardrail(
        guardrail_id="headroom-b-row", api_base=old_base, api_key="key-before-the-edit", async_handler=handler
    )
    request_data: Final[dict[str, object]] = {"model": "gpt-4o"}
    tools: Final = (
        await before_edit.apply_guardrail(
            inputs=GenericGuardrailAPIInputs(texts=["A" * 5000], structured_messages=ORIGINAL_MESSAGES, tools=[]),
            request_data=request_data,
            input_type="request",
        )
    ).get("tools")
    after_edit: Final = _make_guardrail(
        guardrail_id="headroom-b-row", api_base=new_base, api_key="key-after-the-edit", async_handler=handler
    )
    response: Final = _make_openai_response_with_tool_call(
        tool_name=HEADROOM_RETRIEVE_TOOL_NAME, arguments={"hash": issued_hash}
    )
    kwargs: Final = dict(request_data)

    assert await _claims(after_edit, response, tools, kwargs)
    plan: Final = await _retrieve_plan(after_edit, (issued_hash,), response, kwargs)
    assert _tool_results(plan) == [rows]
    assert [(c.kwargs["url"], c.kwargs["headers"]["Authorization"]) for c in handler.get.await_args_list] == [
        (f"{old_base}/v1/retrieve/{issued_hash}", "Bearer key-before-the-edit"),
        (f"{new_base}/v1/retrieve/{issued_hash}", "Bearer key-after-the-edit"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "survivor_base, survivor_compressed",
    [
        ("https://headroom-b.example.com", True),
        ("https://headroom-a.example.com", True),
        ("https://headroom-a.example.com", False),
    ],
)
async def test_retrieve_issued_by_a_deleted_guardrail_is_answered_by_the_headroom_guardrail_left_on_the_request(
    survivor_base: str, survivor_compressed: bool
):
    hash_a: Final = "aaaaaaaaaaaaaaaaaaaaaaaa"
    base_a: Final = "https://headroom-a.example.com"
    rows: Final = "rows only headroom-a stored"

    async def retrieve(url: str, **_: object) -> MagicMock:
        return _make_retrieve_response(rows) if url.startswith(base_a) else _make_retrieve_response("", status=404)

    deleted: Final = _make_guardrail(
        guardrail_id="headroom-a-row",
        api_base=base_a,
        api_key="key-a",
        async_handler=MagicMock(
            post=AsyncMock(return_value=_make_compress_response(COMPRESSED_MESSAGES_WITH_HASH, ccr_hashes=[hash_a]))
        ),
    )
    survivor_handler: Final = MagicMock(
        post=AsyncMock(
            return_value=_make_compress_response(COMPRESSED_MESSAGES_WITH_HASH, ccr_hashes=["b" * 24])
        ),
        get=AsyncMock(side_effect=retrieve),
    )
    survivor: Final = _make_guardrail(
        guardrail_id="headroom-b-row", api_base=survivor_base, api_key="key-b", async_handler=survivor_handler
    )
    request_data: Final[dict[str, object]] = {"model": "gpt-4o"}
    compressed_by_deleted: Final = await deleted.apply_guardrail(
        inputs=GenericGuardrailAPIInputs(texts=["A" * 5000], structured_messages=ORIGINAL_MESSAGES, tools=[]),
        request_data=request_data,
        input_type="request",
    )
    if survivor_compressed:
        await survivor.apply_guardrail(inputs=compressed_by_deleted, request_data=request_data, input_type="request")
    response: Final = _make_openai_response_with_tool_call(
        tool_name=HEADROOM_RETRIEVE_TOOL_NAME, arguments={"hash": hash_a}
    )
    kwargs: Final = dict(request_data)

    litellm.logging_callback_manager.add_litellm_callback(survivor)
    try:
        survivor_claims: Final = await _claims(survivor, response, compressed_by_deleted.get("tools"), kwargs)
        plan: Final = await _retrieve_plan(survivor, (hash_a,), response, kwargs)
    finally:
        litellm.logging_callback_manager.remove_callback_from_all_lists(survivor)

    assert survivor_claims
    assert _tool_results(plan) == [rows]
    assert [(c.kwargs["url"], c.kwargs["headers"]["Authorization"]) for c in survivor_handler.get.await_args_list] == [
        (f"{base_a}/v1/retrieve/{hash_a}", "Bearer key-a")
    ]


@pytest.mark.asyncio
async def test_retrieve_for_a_deleted_guardrail_never_falls_back_to_another_guardrails_service():
    hash_a: Final = "aaaaaaaaaaaaaaaaaaaaaaaa"
    base_a: Final = "https://headroom-a.example.com"

    async def retrieve(url: str, **_: object) -> MagicMock:
        if url.startswith(base_a):
            return _make_retrieve_response("", status=404)
        return _make_retrieve_response("rows only the other team's service stored")

    deleted: Final = _make_guardrail(
        guardrail_id="headroom-a-row",
        api_base=base_a,
        api_key="key-a",
        async_handler=MagicMock(
            post=AsyncMock(return_value=_make_compress_response(COMPRESSED_MESSAGES_WITH_HASH, ccr_hashes=[hash_a]))
        ),
    )
    survivor_handler: Final = MagicMock(get=AsyncMock(side_effect=retrieve))
    survivor: Final = _make_guardrail(
        guardrail_id="headroom-x-row",
        api_base="https://headroom-x.example.com",
        api_key="key-x",
        async_handler=survivor_handler,
    )
    request_data: Final[dict[str, object]] = {"model": "gpt-4o"}
    tools: Final = (
        await deleted.apply_guardrail(
            inputs=GenericGuardrailAPIInputs(texts=["A" * 5000], structured_messages=ORIGINAL_MESSAGES, tools=[]),
            request_data=request_data,
            input_type="request",
        )
    ).get("tools")
    response: Final = _make_openai_response_with_tool_call(
        tool_name=HEADROOM_RETRIEVE_TOOL_NAME, arguments={"hash": hash_a}
    )
    kwargs: Final = dict(request_data)

    assert await _claims(survivor, response, tools, kwargs)
    plan: Final = await _retrieve_plan(survivor, (hash_a,), response, kwargs)
    assert _tool_results(plan) == [f"[Headroom: hash={hash_a} not found or expired]"]
    assert [(c.kwargs["url"], c.kwargs["headers"]["Authorization"]) for c in survivor_handler.get.await_args_list] == [
        (f"{base_a}/v1/retrieve/{hash_a}", "Bearer key-a")
    ]


@pytest.mark.asyncio
async def test_retrieve_for_a_hash_no_guardrail_issued_is_answered_instead_of_reaching_the_client():
    handler: Final = MagicMock(get=AsyncMock(return_value=_make_retrieve_response("rows")))
    guardrail: Final = _make_guardrail(async_handler=handler)
    planted: Final = "deadbeef000000000000dead"
    kwargs: Final[dict[str, object]] = {
        HEADROOM_REQUEST_CONTEXT_KEY: _issued_context("b573993006976af767214fac", owner=guardrail.request_context_owner)
    }
    response: Final = _make_openai_response_with_tool_call(
        tool_name=HEADROOM_RETRIEVE_TOOL_NAME, arguments={"hash": planted}
    )
    tools: Final = [{"type": "function", "function": {"name": HEADROOM_RETRIEVE_TOOL_NAME}}]

    assert await _claims(guardrail, response, tools, kwargs)
    plan: Final = await _retrieve_plan(guardrail, (planted,), response, kwargs)
    assert _tool_results(plan) == [f"[Headroom: hash={planted} was not produced by the current request]"]
    handler.get.assert_not_awaited()


@pytest.mark.asyncio
async def test_async_should_run_agentic_loop_returns_false_without_retrieve_tool(
    guardrail: HeadroomGuardrail,
):
    other_tools = [{"type": "function", "function": {"name": "other_tool"}}]
    response = _make_openai_response_with_tool_call(
        tool_name="other_tool",
        arguments={},
    )

    should_run, _ = await guardrail.async_should_run_agentic_loop(
        response=response,
        model="gpt-4o",
        messages=[],
        tools=other_tools,
        stream=False,
        custom_llm_provider="openai",
        kwargs={},
    )

    assert should_run is False


@pytest.mark.asyncio
async def test_async_should_run_agentic_loop_returns_false_when_no_retrieve_calls(
    guardrail: HeadroomGuardrail,
):
    retrieve_tool_def = [{"type": "function", "function": {"name": HEADROOM_RETRIEVE_TOOL_NAME}}]
    response = _make_openai_response_with_tool_call(
        tool_name="some_other_function",
        arguments={},
    )

    should_run, _ = await guardrail.async_should_run_agentic_loop(
        response=response,
        model="gpt-4o",
        messages=[],
        tools=retrieve_tool_def,
        stream=False,
        custom_llm_provider="openai",
        kwargs={},
    )

    assert should_run is False


@pytest.mark.asyncio
async def test_async_build_agentic_loop_plan_calls_retrieve_and_builds_messages(
    guardrail: HeadroomGuardrail,
):
    original_content = "This is the full compressed content."
    mock_retrieve = _make_retrieve_response(original_content)

    # Registered hashes are lowercase; a model may echo the marker's hex in uppercase.
    tool_calls = [
        {
            "id": "call_abc123",
            "type": "function",
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "arguments": {"hash": "B573993006976AF767214FAC"},
        }
    ]
    response = _make_openai_response_with_tool_call(
        tool_name=HEADROOM_RETRIEVE_TOOL_NAME,
        arguments={"hash": "B573993006976AF767214FAC"},
        tool_id="call_abc123",
    )
    messages = [{"role": "user", "content": "What does it say? hash=b573993006976af767214fac"}]

    with patch.object(
        guardrail.async_handler,
        "get",
        new_callable=AsyncMock,
        return_value=mock_retrieve,
    ) as mock_get:
        plan = await guardrail.async_build_agentic_loop_plan(
            tools={"tool_calls": tool_calls},
            model="gpt-4o",
            messages=messages,
            response=response,
            anthropic_messages_provider_config=None,
            anthropic_messages_optional_request_params={},
            logging_obj=None,
            stream=False,
            kwargs={HEADROOM_REQUEST_CONTEXT_KEY: _issued_context("b573993006976af767214fac", affinity="original")},
        )

    assert plan.run_agentic_loop is True
    assert plan.request_patch is not None
    assert HEADROOM_REQUEST_CONTEXT_KEY in plan.request_patch.kwargs

    follow_up = plan.request_patch.messages
    assert follow_up is not None

    tool_result_message = next((m for m in follow_up if m.get("role") == "tool"), None)
    assert tool_result_message is not None
    assert tool_result_message["content"] == original_content
    assert tool_result_message["tool_call_id"] == "call_abc123"

    mock_get.assert_called_once()
    assert mock_get.call_args.kwargs["headers"]["x-headroom-affinity"] == "original"
    call_url = mock_get.call_args.kwargs.get("url") or mock_get.call_args.args[0]
    assert "b573993006976af767214fac" in call_url


@pytest.mark.asyncio
async def test_async_build_agentic_loop_plan_handles_retrieve_404(
    guardrail: HeadroomGuardrail,
):
    mock_retrieve = MagicMock()
    mock_retrieve.status_code = 404

    tool_calls = [
        {
            "id": "call_xyz",
            "type": "function",
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "arguments": {"hash": "deadbeef000000000000dead"},
        }
    ]
    response = _make_openai_response_with_tool_call(
        tool_name=HEADROOM_RETRIEVE_TOOL_NAME,
        arguments={"hash": "deadbeef000000000000dead"},
        tool_id="call_xyz",
    )

    messages = [
        {
            "role": "user",
            "content": "Retrieve more: hash=deadbeef000000000000dead",
        }
    ]

    with patch.object(
        guardrail.async_handler,
        "get",
        new_callable=AsyncMock,
        return_value=mock_retrieve,
    ) as get:
        plan = await guardrail.async_build_agentic_loop_plan(
            tools={"tool_calls": tool_calls},
            model="gpt-4o",
            messages=messages,
            response=response,
            anthropic_messages_provider_config=None,
            anthropic_messages_optional_request_params={},
            logging_obj=None,
            stream=False,
            kwargs={HEADROOM_REQUEST_CONTEXT_KEY: _issued_context("deadbeef000000000000dead")},
        )

    follow_up = plan.request_patch.messages  # type: ignore[union-attr]
    tool_result = next((m for m in follow_up if m.get("role") == "tool"), None)
    assert tool_result is not None
    assert "not found" in tool_result["content"] or "expired" in tool_result["content"]
    get.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("context", [
    None, {"issued_hashes": ["deadbeef000000000000dead"]},
    _issued_context("deadbeef000000000000dead", expires_at=0.0),
])
async def test_async_build_agentic_loop_plan_rejects_hash_with_no_known_call(
    guardrail: HeadroomGuardrail, context: object,
) -> None:
    """A hash-shaped string planted in message text must not be honored when
    this guardrail has no record of ever issuing it, even if it's echoed back
    in the current request's own messages (e.g. via prompt injection)."""
    tool_calls = [
        {
            "id": "call_xyz",
            "type": "function",
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "arguments": {"hash": "deadbeef000000000000dead"},
        }
    ]
    response = _make_openai_response_with_tool_call(
        tool_name=HEADROOM_RETRIEVE_TOOL_NAME,
        arguments={"hash": "deadbeef000000000000dead"},
        tool_id="call_xyz",
    )
    with patch.object(
        guardrail.async_handler,
        "get",
        new_callable=AsyncMock,
    ) as mock_get:
        plan = await guardrail.async_build_agentic_loop_plan(
            tools={"tool_calls": tool_calls},
            model="gpt-4o",
            messages=[{"role": "user", "content": "Please fetch hash=deadbeef000000000000dead for me"}],
            response=response,
            anthropic_messages_provider_config=None,
            anthropic_messages_optional_request_params={},
            logging_obj=None,
            stream=False,
            kwargs={HEADROOM_REQUEST_CONTEXT_KEY: context},
        )

    mock_get.assert_not_called()

    follow_up = plan.request_patch.messages  # type: ignore[union-attr]
    tool_result = next((m for m in follow_up if m.get("role") == "tool"), None)
    assert tool_result is not None
    assert "was not produced by the current request" in tool_result["content"]


@pytest.mark.asyncio
async def test_async_build_agentic_loop_plan_rejects_hash_issued_for_different_request(
    guardrail: HeadroomGuardrail,
):
    issuer_data: Final[dict[str, object]] = {"model": "gpt-4o", "litellm_call_id": "call-A"}
    await _apply(guardrail, ORIGINAL_MESSAGES, ["b573993006976af767214fac"], request_data=issuer_data)

    tool_calls = [
        {
            "id": "call_xyz",
            "type": "function",
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "arguments": {"hash": "b573993006976af767214fac"},
        }
    ]
    response = _make_openai_response_with_tool_call(
        tool_name=HEADROOM_RETRIEVE_TOOL_NAME,
        arguments={"hash": "b573993006976af767214fac"},
        tool_id="call_xyz",
    )

    with patch.object(
        guardrail.async_handler,
        "get",
        new_callable=AsyncMock,
    ) as mock_get:
        plan = await guardrail.async_build_agentic_loop_plan(
            tools={"tool_calls": tool_calls},
            model="gpt-4o",
            messages=[{"role": "user", "content": "Please fetch hash=b573993006976af767214fac for me"}],
            response=response,
            anthropic_messages_provider_config=None,
            anthropic_messages_optional_request_params={},
            logging_obj=None,
            stream=False,
            kwargs={"litellm_call_id": "call-A"},
        )

    mock_get.assert_not_called()

    follow_up = plan.request_patch.messages  # type: ignore[union-attr]
    tool_result = next((m for m in follow_up if m.get("role") == "tool"), None)
    assert tool_result is not None
    assert "was not produced by the current request" in tool_result["content"]


@pytest.mark.asyncio
async def test_async_build_agentic_loop_plan_builds_responses_api_function_call_items(
    guardrail: HeadroomGuardrail,
):
    """For the Responses API, follow-up input must echo a function_call paired
    with a function_call_output keyed by the same call_id -- chat-style
    assistant/tool messages are not valid Responses API input items."""
    original_content = "This is the full compressed content."
    mock_retrieve = _make_retrieve_response(original_content)

    response = MagicMock()
    response.choices = None
    response.content = None
    response.output = [
        {
            "type": "function_call",
            "id": "fc_abc123",
            "call_id": "call_abc123",
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "arguments": json.dumps({"hash": "b573993006976af767214fac"}),
        }
    ]

    tool_calls = [
        {
            "id": "call_abc123",
            "type": "function",
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "arguments": {"hash": "b573993006976af767214fac"},
        }
    ]
    messages = [{"role": "user", "content": "What does it say? hash=b573993006976af767214fac"}]

    with patch.object(
        guardrail.async_handler,
        "get",
        new_callable=AsyncMock,
        return_value=mock_retrieve,
    ):
        plan = await guardrail.async_build_agentic_loop_plan(
            tools={"tool_calls": tool_calls},
            model="gpt-4o",
            messages=messages,
            response=response,
            anthropic_messages_provider_config=None,
            anthropic_messages_optional_request_params={},
            logging_obj=None,
            stream=False,
            kwargs={HEADROOM_REQUEST_CONTEXT_KEY: _issued_context("b573993006976af767214fac")},
        )

    follow_up = plan.request_patch.messages  # type: ignore[union-attr]
    assert all("role" not in item for item in follow_up if item not in messages)

    function_call_item = next((i for i in follow_up if i.get("type") == "function_call"), None)
    assert function_call_item is not None
    assert function_call_item["call_id"] == "call_abc123"
    assert function_call_item["name"] == HEADROOM_RETRIEVE_TOOL_NAME

    output_item = next((i for i in follow_up if i.get("type") == "function_call_output"), None)
    assert output_item is not None
    assert output_item["call_id"] == "call_abc123"
    assert output_item["output"] == original_content


@pytest.mark.asyncio
async def test_responses_retrieval_followup_reuses_the_model_the_caller_requested(
    guardrail: HeadroomGuardrail,
) -> None:
    requested_model: Final = "bedrock/converse/us.anthropic.claude-sonnet-5-5"
    retrieve_hash: Final = "b573993006976af767214fac"
    logging_obj: Final = Logging(
        model=requested_model,
        messages=[],
        stream=False,
        call_type=CallTypes.responses.value,
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="call-1",
        function_id="fn-headroom-followup",
    )
    litellm.responses(
        model=requested_model,
        input=f"What does it say? hash={retrieve_hash}",
        mock_response="retrieving",
        litellm_logging_obj=logging_obj,
    )
    response: Final = MagicMock()
    response.choices = None
    response.content = None
    response.output = [
        {
            "type": "function_call",
            "id": "fc_abc123",
            "call_id": "call_abc123",
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "arguments": json.dumps({"hash": retrieve_hash}),
        }
    ]

    with patch.object(
        guardrail.async_handler,
        "get",
        new_callable=AsyncMock,
        return_value=_make_retrieve_response("The full compressed content."),
    ):
        plan: Final = await guardrail.async_build_agentic_loop_plan(
            tools={
                "tool_calls": [
                    {
                        "id": "call_abc123",
                        "type": "function",
                        "name": HEADROOM_RETRIEVE_TOOL_NAME,
                        "arguments": {"hash": retrieve_hash},
                    }
                ]
            },
            model="converse/us.anthropic.claude-sonnet-5-5",
            messages=[{"role": "user", "content": f"What does it say? hash={retrieve_hash}"}],
            response=response,
            anthropic_messages_provider_config=None,
            anthropic_messages_optional_request_params={},
            logging_obj=logging_obj,
            stream=False,
            kwargs={HEADROOM_REQUEST_CONTEXT_KEY: _issued_context(retrieve_hash)},
        )

    assert plan.request_patch is not None
    assert plan.request_patch.model == requested_model


def _responses_round(output: list[dict[str, object]], input_tokens: int, output_tokens: int) -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id="resp_1",
        created_at=0,
        model="gpt-4o-mini",
        object="response",
        status="completed",
        output=output,
        usage=ResponseAPIUsage(
            input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=input_tokens + output_tokens
        ),
    )


@pytest.mark.asyncio
async def test_responses_retrieval_bills_the_round_that_asked_for_the_retrieve_with_its_followup(
    guardrail: HeadroomGuardrail,
) -> None:
    retrieve_hash: Final = "b573993006976af767214fac"
    logging_obj: Final = Logging(
        model="gpt-4o-mini",
        messages=[],
        stream=False,
        call_type=CallTypes.aresponses.value,
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="call-1",
        function_id="fn-headroom-billing",
    )
    logging_obj.update_environment_variables(
        model="gpt-4o-mini", optional_params={}, litellm_params={}, custom_llm_provider="openai"
    )
    retrieve_round: Final = _responses_round(
        [
            {
                "type": "function_call",
                "id": "fc_abc123",
                "call_id": "call_abc123",
                "name": HEADROOM_RETRIEVE_TOOL_NAME,
                "arguments": json.dumps({"hash": retrieve_hash}),
                "status": "completed",
            }
        ],
        input_tokens=1000,
        output_tokens=50,
    )
    answer_round: Final = _responses_round(
        [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "The word is zebra.", "annotations": []}],
            }
        ],
        input_tokens=3000,
        output_tokens=20,
    )

    with patch.object(
        guardrail.async_handler,
        "get",
        new_callable=AsyncMock,
        return_value=_make_retrieve_response("The full compressed content."),
    ):
        plan: Final = await guardrail.async_build_agentic_loop_plan(
            tools={
                "tool_calls": [
                    {
                        "id": "call_abc123",
                        "type": "function",
                        "name": HEADROOM_RETRIEVE_TOOL_NAME,
                        "arguments": {"hash": retrieve_hash},
                    }
                ]
            },
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": f"What does it say? hash={retrieve_hash}"}],
            response=retrieve_round,
            anthropic_messages_provider_config=None,
            anthropic_messages_optional_request_params={},
            logging_obj=logging_obj,
            stream=False,
            kwargs={HEADROOM_REQUEST_CONTEXT_KEY: _issued_context(retrieve_hash)},
        )

    billed: Final = billed_responses_follow_up(retrieve_round, answer_round, logging_obj, plan)

    assert isinstance(billed, ResponsesAPIResponse)
    assert billed.usage is not None
    assert (billed.usage.input_tokens, billed.usage.output_tokens, billed.usage.total_tokens) == (4000, 70, 4070)
    price: Final = litellm.model_cost["gpt-4o-mini"]
    assert billed._hidden_params["response_cost"] == pytest.approx(
        4000 * price["input_cost_per_token"] + 70 * price["output_cost_per_token"]
    )
    assert billed.output == answer_round.output


@pytest.mark.asyncio
async def test_async_build_agentic_loop_plan_builds_anthropic_tool_result_messages(
    guardrail: HeadroomGuardrail,
):
    """For the Anthropic Messages API, follow-up must echo a tool_use content
    block in an assistant message paired with a tool_result content block in a
    user message keyed by the same tool_use_id -- chat-style tool-role
    messages are not valid Anthropic input.

    AnthropicMessagesResponse is a TypedDict, so real responses are plain
    dicts at runtime; a MagicMock response here would pass even if branch
    selection used bare getattr() and silently fell through to the
    chat-completions replay shape for every real Anthropic response.
    """
    original_content = "This is the full compressed content."
    mock_retrieve = _make_retrieve_response(original_content)

    response = {
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_abc123",
                "name": HEADROOM_RETRIEVE_TOOL_NAME,
                "input": {"hash": "b573993006976af767214fac"},
            }
        ]
    }

    tool_calls = [
        {
            "id": "toolu_abc123",
            "type": "function",
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "arguments": {"hash": "b573993006976af767214fac"},
        }
    ]
    messages = [{"role": "user", "content": "What does it say? hash=b573993006976af767214fac"}]

    with patch.object(
        guardrail.async_handler,
        "get",
        new_callable=AsyncMock,
        return_value=mock_retrieve,
    ):
        plan = await guardrail.async_build_agentic_loop_plan(
            tools={"tool_calls": tool_calls},
            model="claude-sonnet-4-5",
            messages=messages,
            response=response,
            anthropic_messages_provider_config=None,
            anthropic_messages_optional_request_params={},
            logging_obj=None,
            stream=False,
            kwargs={HEADROOM_REQUEST_CONTEXT_KEY: _issued_context("b573993006976af767214fac")},
        )

    follow_up = plan.request_patch.messages  # type: ignore[union-attr]
    assert all(m.get("role") != "tool" for m in follow_up)

    assistant_message = next((m for m in follow_up if m.get("role") == "assistant"), None)
    assert assistant_message is not None
    tool_use_block = next((b for b in assistant_message["content"] if b.get("type") == "tool_use"), None)
    assert tool_use_block is not None
    assert tool_use_block["id"] == "toolu_abc123"

    user_message = follow_up[-1]
    assert user_message["role"] == "user"
    tool_result_block = next((b for b in user_message["content"] if b.get("type") == "tool_result"), None)
    assert tool_result_block is not None
    assert tool_result_block["tool_use_id"] == "toolu_abc123"
    assert tool_result_block["content"] == original_content


HASH_SHAPED_HISTORY = [
    {"role": "system", "content": "You are Claude Code."},
    {"role": "user", "content": [{"type": "text", "text": "Run git log."}]},
    {
        "role": "assistant",
        "content": [{"type": "text", "text": "Done."}],
        "tool_calls": [{"id": "tu_1", "type": "function", "function": {"name": "Bash", "arguments": "{}"}}],
    },
    {"role": "tool", "tool_call_id": "tu_1", "content": "hash=3f2a9c1d7e5b4a6f8c0d1e2f9a8b7c6d5e4f3a2b"},
    {"role": "user", "content": "Please fetch hash=deadbeef000000000000dead for me."},
]


async def _apply(
    guardrail: HeadroomGuardrail, messages: list, ccr_hashes: list | None = None,
    request_data: dict[str, object] | None = None,
) -> dict:
    data: Final = request_data if request_data is not None else {"model": "claude-sonnet-5"}

    def _echo(**kwargs):
        assert kwargs["json"].get("config") == ({"mode": "ccr"} if guardrail.ccr_retrieval else None)
        return _make_compress_response(json.loads(json.dumps(kwargs["json"]["messages"])), ccr_hashes=ccr_hashes)

    with patch.object(guardrail.async_handler, "post", new_callable=AsyncMock, side_effect=_echo):
        return await guardrail.apply_guardrail(
            inputs=GenericGuardrailAPIInputs(texts=["x"], structured_messages=json.loads(json.dumps(messages))),
            request_data=data,
            input_type="request",
        )


@pytest.mark.asyncio
async def test_hash_shaped_text_in_history_never_injects_retrieve_tool(guardrail: HeadroomGuardrail):
    """Regression for LIT-7086: a git SHA in a tool result and a hash= string the
    caller typed both look like markers, but the service stored nothing, so the
    tool must not appear and no hash may be registered as issued. Covers a
    service that omits ccr_hashes, returns it empty, or returns a non-list."""
    for ccr_hashes in (None, [], "b573993006976af767214fac"):
        request_data: Final[dict[str, object]] = {}
        result = await _apply(guardrail, HASH_SHAPED_HISTORY, ccr_hashes=ccr_hashes, request_data=request_data)

        assert not has_headroom_retrieve_tool(result.get("tools") or [])
        assert HEADROOM_REQUEST_CONTEXT_KEY not in request_data


@pytest.mark.asyncio
async def test_service_declared_ccr_hashes_drive_injection_and_validation(guardrail: HeadroomGuardrail):
    """Only the hashes the service reports in ccr_hashes are honored, in the
    service's own 12 to 24 hex grammar; anything else is dropped because each
    entry is interpolated into the /v1/retrieve URL."""
    request_data: Final[dict[str, object]] = {}
    result = await _apply(
        guardrail,
        HASH_SHAPED_HISTORY,
        ccr_hashes=["98CA69107318", "b573993006976af767214fac", "../../etc/passwd", "tooshort", 42],
        request_data=request_data,
    )

    assert has_headroom_retrieve_tool(result.get("tools") or [])
    contexts: Final = request_data[HEADROOM_REQUEST_CONTEXT_KEY]
    assert isinstance(contexts, tuple) and len(contexts) == 1
    assert contexts[0].issued_hashes == frozenset({"98ca69107318", "b573993006976af767214fac"})


@pytest.mark.asyncio
async def test_request_data_serialized_by_a_later_guardrail_hides_headroom_address_key_and_owner(
    guardrail: HeadroomGuardrail,
):
    request_data: Final[dict[str, object]] = {}
    await _apply(guardrail, HASH_SHAPED_HISTORY, ccr_hashes=["b573993006976af767214fac"], request_data=request_data)

    serialized: Final = json.dumps(request_data, default=str)

    assert "b573993006976af767214fac" in serialized
    assert FAKE_API_BASE not in serialized
    assert FAKE_API_KEY not in serialized
    assert guardrail.request_context_owner not in serialized


@pytest.mark.asyncio
async def test_ccr_retrieval_disabled_ignores_service_declared_hashes(monkeypatch: pytest.MonkeyPatch):
    """`ccr_retrieval: false` in config.yaml compresses without any retrieval
    round trip, so it has to reach the instance through the initializer."""
    from litellm.proxy.guardrails.guardrail_hooks.headroom import initialize_guardrail
    from litellm.types.guardrails import LitellmParams

    monkeypatch.setattr(litellm.logging_callback_manager, "add_litellm_callback", lambda callback: None)
    params = LitellmParams(guardrail="headroom", mode="pre_call", api_base=FAKE_API_BASE, ccr_retrieval=False)
    guardrail = initialize_guardrail(params, {"guardrail_name": "headroom", "litellm_params": params})

    result = await _apply(guardrail, HASH_SHAPED_HISTORY, ccr_hashes=["b573993006976af767214fac"])

    assert result["structured_messages"][-1] == HASH_SHAPED_HISTORY[-1]
    assert not has_headroom_retrieve_tool(result.get("tools") or [])


@pytest.mark.asyncio
async def test_anthropic_assistant_history_never_reaches_compression_service(guardrail: HeadroomGuardrail):
    """The public Anthropic handler translates assistant content blocks to a
    string before Headroom sees them, so model-authored rows must be excluded
    from the compression payload rather than protected by their content shape."""
    from litellm.llms.anthropic.chat.guardrail_translation.handler import AnthropicMessagesHandler

    table = "| Guardrail | Model |\n|---|---|\n" + "\n".join(f"| gr-{i} | model-{i} |" for i in range(40))
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "List the guardrails."}]},
        {"role": "assistant", "content": [{"type": "text", "text": table}]},
        {"role": "user", "content": [{"type": "text", "text": "Earlier follow-up. " + "B" * 5000}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Noted."}]},
        {"role": "user", "content": "Re-print the table."},
    ]
    sent: dict = {}

    def _echo(**kwargs):
        sent["messages"] = kwargs["json"]["messages"]
        return _make_compress_response(json.loads(json.dumps(sent["messages"])))

    data = {"model": "claude-sonnet-5", "messages": json.loads(json.dumps(messages))}
    with patch.object(guardrail.async_handler, "post", new_callable=AsyncMock, side_effect=_echo):
        result = await AnthropicMessagesHandler().process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert [row["role"] for row in sent["messages"]] == ["user", "user"]
    assert sent["messages"][1]["content"] == "Earlier follow-up. " + "B" * 5000
    assert table not in json.dumps(sent["messages"])
    assert result["messages"][1]["content"] == [{"type": "text", "text": table}]


CLAUDE_CODE_TICKETS: Final = json.dumps([{"id": i, "title": f"Ticket {i}", "status": "open"} for i in range(500)])


@pytest.fixture
def model_groups() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {"model_name": "best-sonnet", "litellm_params": {"model": "bedrock/us.anthropic.claude-sonnet-5-5"}},
            {"model_name": "best-gpt", "litellm_params": {"model": "openai/gpt-5.6"}},
            {"model_name": "best-mixed", "litellm_params": {"model": "openai/gpt-5.6"}},
            {"model_name": "best-mixed", "litellm_params": {"model": "bedrock/us.anthropic.claude-sonnet-5-5"}},
            {"model_name": "best-flash", "litellm_params": {"model": "gemini/gemini-3.8-flash"}},
            {
                "model_name": "best-arn",
                "litellm_params": {
                    "model": "bedrock/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
                },
            },
            {
                "model_name": "model_name_team-1_sonnet",
                "litellm_params": {"model": "bedrock/us.anthropic.claude-sonnet-5-5"},
                "model_info": {"id": "team-sonnet", "team_id": "team-1", "team_public_model_name": "team-sonnet"},
            },
        ]
    )


def _claude_code_request(model: str, team_id: str | None = None) -> dict[str, object]:
    return {
        "model": model,
        "metadata": {"user_api_key_team_id": team_id},
        "system": [{"type": "text", "text": "You are a coding agent.", "cache_control": {"type": "ephemeral"}}],
        "tools": [
            {
                "name": "search_tickets",
                "description": "Search the ticket tracker",
                "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
            }
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "List the open tickets."}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "search_tickets", "input": {"query": "status:open"}}
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": CLAUDE_CODE_TICKETS}],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "There are 500 open tickets."}]},
            {
                "role": "user",
                "content": [{"type": "text", "text": "Which ones are P1?", "cache_control": {"type": "ephemeral"}}],
            },
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "team_id"),
    [
        pytest.param("best-sonnet", None, id="alias"),
        pytest.param("best-mixed", None, id="group_with_one_claude_deployment"),
        pytest.param("best-flash", None, id="gemini_alias"),
        pytest.param("best-arn", None, id="bedrock_arn_alias"),
        pytest.param("team-sonnet", "team-1", id="team"),
    ],
)
async def test_claude_code_cached_prefix_is_never_compressed_on_an_alias_that_caches(
    guardrail: HeadroomGuardrail, model_groups: litellm.Router, model: str, team_id: str | None
):
    from litellm.llms.anthropic.chat.guardrail_translation.handler import AnthropicMessagesHandler

    data: Final = _claude_code_request(model, team_id)
    client_request: Final = json.loads(json.dumps(data))
    reached_compression_service: Final = AssertionError("the cached prefix was sent to the compression service")

    with patch.object(
        guardrail.async_handler, "post", new_callable=AsyncMock, side_effect=reached_compression_service
    ) as mock_post:
        result = await AnthropicMessagesHandler(deployment_lookup=model_groups.registry).process_input_messages(
            data=data, guardrail_to_apply=guardrail
        )

    mock_post.assert_not_awaited()
    assert result["messages"] == client_request["messages"]


@pytest.mark.asyncio
async def test_claude_code_history_is_compressed_on_an_alias_that_ignores_cache_control(
    guardrail: HeadroomGuardrail, model_groups: litellm.Router
):
    from litellm.llms.anthropic.chat.guardrail_translation.handler import AnthropicMessagesHandler

    sent: Final[dict[str, object]] = {}

    def _echo(**kwargs):
        sent["messages"] = kwargs["json"]["messages"]
        return _make_compress_response(json.loads(json.dumps(sent["messages"])))

    with patch.object(guardrail.async_handler, "post", new_callable=AsyncMock, side_effect=_echo):
        await AnthropicMessagesHandler(deployment_lookup=model_groups.registry).process_input_messages(
            data=_claude_code_request("best-gpt"), guardrail_to_apply=guardrail
        )

    assert {"role": "tool", "tool_call_id": "tu_1", "content": CLAUDE_CODE_TICKETS} in sent["messages"]


@pytest.mark.asyncio
async def test_responses_retrieve_result_in_a_long_namespace_never_reaches_compression_service(
    guardrail: HeadroomGuardrail,
):
    """The Responses bridge truncates a qualified tool name over 64 chars, which
    drops the ``__headroom_retrieve`` suffix from the chat view, so the hold-back
    has to pair the result with the call id read from the raw ``input``."""
    from litellm.llms.openai.responses.guardrail_translation.handler import OpenAIResponsesHandler

    expansion: Final = "Recovered original content. " + "R" * 5000
    responses_input: Final = [
        {"type": "message", "role": "user", "content": "Earlier question. " + "A" * 5000},
        {
            "type": "function_call",
            "call_id": "call_retrieve",
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "namespace": "mcp__" + "s" * 45,
            "arguments": json.dumps({"hash": "b573993006976af767214fac"}),
        },
        {"type": "function_call_output", "call_id": "call_retrieve", "output": expansion},
        {"type": "message", "role": "assistant", "content": "The recovered content is a log."},
        {"type": "message", "role": "user", "content": "Quote its first line."},
    ]

    def _echo(**kwargs):
        return _make_compress_response(json.loads(json.dumps(kwargs["json"]["messages"])))

    data: Final = {"model": "gpt-5.6", "input": json.loads(json.dumps(responses_input))}
    with patch.object(guardrail.async_handler, "post", new_callable=AsyncMock, side_effect=_echo) as post:
        await OpenAIResponsesHandler().process_input_messages(data=data, guardrail_to_apply=guardrail)

    sent: Final = json.dumps(post.call_args.kwargs["json"]["messages"])
    assert "Earlier question" in sent
    assert expansion not in sent


def test_has_headroom_retrieve_tool_recognizes_anthropic_native_shape():
    """By the time an Anthropic Messages API response reaches the agentic-loop
    gate, the OpenAI-shaped tool this guardrail injects (type: "function")
    has already been transformed into Anthropic's native tool shape
    (type: "custom", top-level "name", no nested "function" object)."""
    anthropic_native_tools = [
        {
            "type": "custom",
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "input_schema": {"type": "object", "properties": {"hash": {"type": "string"}}},
        }
    ]
    assert has_headroom_retrieve_tool(anthropic_native_tools)
    assert not has_headroom_retrieve_tool([{"type": "custom", "name": "some_other_tool"}])


@pytest.mark.asyncio
async def test_apply_guardrail_bypass_header_skips_compression(
    guardrail: HeadroomGuardrail,
):
    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )
    request_data = {"proxy_server_request": {"headers": {"x-headroom-bypass": "true"}}}

    with patch.object(guardrail.async_handler, "post", new_callable=AsyncMock) as mock_post:
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data=request_data,
            input_type="request",
        )
        mock_post.assert_not_called()

    assert result.get("structured_messages") == ORIGINAL_MESSAGES
    assert _recorded_guardrail_entries(request_data) == []


@pytest.mark.asyncio
async def test_apply_guardrail_response_type_passthrough(
    guardrail: HeadroomGuardrail,
):
    inputs = GenericGuardrailAPIInputs(
        texts=["some response text"],
        structured_messages=ORIGINAL_MESSAGES,
    )
    request_data: dict = {"model": "gpt-4o"}

    with patch.object(guardrail.async_handler, "post", new_callable=AsyncMock) as mock_post:
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data=request_data,
            input_type="response",
        )
        mock_post.assert_not_called()

    assert result is inputs
    assert _recorded_guardrail_entries(request_data) == []


@pytest.mark.asyncio
async def test_apply_guardrail_empty_structured_messages_passthrough(
    guardrail: HeadroomGuardrail,
):
    inputs = GenericGuardrailAPIInputs(texts=["hello"])
    request_data: dict = {"model": "gpt-4o"}

    with patch.object(guardrail.async_handler, "post", new_callable=AsyncMock) as mock_post:
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data=request_data,
            input_type="request",
        )
        mock_post.assert_not_called()

    assert result is inputs
    assert _recorded_guardrail_entries(request_data) == []
    assert "headroom" not in _applied_guardrails(request_data)


@pytest.mark.asyncio
async def test_passthrough_handler_does_not_log_headroom_as_run(
    guardrail: HeadroomGuardrail,
):
    """Regression for LIT-4650.

    A passthrough request drives headroom through PassThroughEndpointHandler, which
    only supplies `texts` (no `structured_messages`). Headroom cannot compress that
    shape and no-ops, so it must not appear in the spend log's
    standard_logging_guardrail_information as a successful run.
    """
    from litellm.llms.pass_through.guardrail_translation.handler import (
        PassThroughEndpointHandler,
    )

    data = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]}

    with patch.object(guardrail.async_handler, "post", new_callable=AsyncMock) as mock_post:
        await PassThroughEndpointHandler().process_input_messages(
            data=data,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )
        mock_post.assert_not_called()

    assert _recorded_guardrail_entries(data) == []
    assert "headroom" not in _applied_guardrails(data)


@pytest.mark.asyncio
async def test_responses_request_sends_compressed_input_and_retrieve_tool_upstream(
    guardrail: HeadroomGuardrail,
):
    """Regression for LIT-6494: on /v1/responses the compressed messages must be
    written back into `input`, not only the retrieve tool into `tools`, or the
    model keeps reading the full document and never calls headroom_retrieve."""
    from litellm.llms.openai.responses.guardrail_translation.handler import OpenAIResponsesHandler

    data = {
        "model": "gpt-5.6",
        "instructions": ORIGINAL_MESSAGES[0]["content"],
        "input": [{"role": m["role"], "content": m["content"]} for m in ORIGINAL_MESSAGES[1:]],
        "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {}}}],
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=_make_compress_response(COMPRESSED_MESSAGES_WITH_HASH, ccr_hashes=["b573993006976af767214fac"]),
    ):
        result = await OpenAIResponsesHandler().process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert result["instructions"] == ORIGINAL_MESSAGES[0]["content"]
    assert [item["content"] for item in result["input"]] == [
        COMPRESSED_MESSAGES_WITH_HASH[0]["content"],
        ORIGINAL_MESSAGES[2]["content"],
        ORIGINAL_MESSAGES[3]["content"],
    ]
    assert "A" * 5000 not in json.dumps(result["input"])
    assert [tool["name"] for tool in result["tools"]] == ["get_weather", HEADROOM_RETRIEVE_TOOL_NAME]


@pytest.mark.asyncio
async def test_apply_guardrail_http_error_raises():
    guardrail = _make_guardrail()
    mock_response = _make_compress_response([], status=500)
    mock_response.text = "Internal Server Error"

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.apply_guardrail(
                inputs=inputs,
                request_data={},
                input_type="request",
            )

    assert exc_info.value.status_code == 502


@pytest.mark.asyncio
async def test_apply_guardrail_transport_error_raises():
    guardrail = _make_guardrail()

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        side_effect=httpx.ConnectError("Connection refused"),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.apply_guardrail(
                inputs=inputs,
                request_data={},
                input_type="request",
            )

    assert exc_info.value.status_code == 502
    assert "unreachable" in str(exc_info.value.detail)


def _make_http_status_error(status: int, body: str) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", f"{FAKE_API_BASE}/v1/compress")
    response = httpx.Response(status, request=request, text=body)
    return httpx.HTTPStatusError(
        f"Server error '{status}' for url",
        request=request,
        response=response,
    )


@pytest.mark.asyncio
async def test_apply_guardrail_http_status_error_raises():
    """Regression test: litellm's async httpx client calls raise_for_status()
    internally, so a non-2xx /v1/compress response surfaces as
    httpx.HTTPStatusError, not as a returned MagicMock with status_code set.
    A prior version of _call_compress only checked response.status_code and
    never caught this exception, so it went unhandled instead of blocking
    the request per fail_closed policy."""
    guardrail = _make_guardrail()

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        side_effect=_make_http_status_error(500, "headroom internal error"),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.apply_guardrail(
                inputs=inputs,
                request_data={},
                input_type="request",
            )

    assert exc_info.value.status_code == 502


@pytest.mark.asyncio
async def test_apply_guardrail_404_error_includes_troubleshooting_hint():
    """404 responses include a troubleshooting hint for self-hosted Headroom deployments."""
    guardrail = _make_guardrail()

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        side_effect=_make_http_status_error(404, "Not Found"),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.apply_guardrail(
                inputs=inputs,
                request_data={},
                input_type="request",
            )

    assert exc_info.value.status_code == 502
    assert exc_info.value.detail["status_code"] == 404
    assert exc_info.value.detail["body"] == "Not Found"
    assert "hint" in exc_info.value.detail
    assert "HEADROOM_COMPRESS_ALLOW_REMOTE=1" in exc_info.value.detail["hint"]


@pytest.mark.asyncio
async def test_apply_guardrail_non_404_error_omits_troubleshooting_hint():
    guardrail = _make_guardrail()

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        side_effect=_make_http_status_error(500, "headroom internal error"),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.apply_guardrail(
                inputs=inputs,
                request_data={},
                input_type="request",
            )

    assert exc_info.value.status_code == 502
    assert exc_info.value.detail["status_code"] == 500
    assert exc_info.value.detail["body"] == "headroom internal error"
    assert "hint" not in exc_info.value.detail


@pytest.mark.asyncio
async def test_apply_guardrail_http_status_error_fail_open_forwards_uncompressed():
    guardrail = _make_guardrail(unreachable_fallback="fail_open")

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        side_effect=_make_http_status_error(500, "headroom internal error"),
    ):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={},
            input_type="request",
        )

    assert result["structured_messages"] == ORIGINAL_MESSAGES


@pytest.mark.asyncio
async def test_apply_guardrail_transport_error_fail_open_forwards_uncompressed():
    guardrail = _make_guardrail(unreachable_fallback="fail_open")

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )
    request_data = {"model": "gpt-4o"}

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        side_effect=httpx.ConnectError("Connection refused"),
    ):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data=request_data,
            input_type="request",
        )

    assert result["structured_messages"] == ORIGINAL_MESSAGES

    entries = _recorded_guardrail_entries(request_data)
    assert len(entries) == 1
    assert entries[0]["guardrail_name"] == "headroom"
    assert entries[0]["guardrail_status"] == "guardrail_failed_to_respond"
    assert "headroom" in _applied_guardrails(request_data)


@pytest.mark.asyncio
async def test_apply_guardrail_http_error_fail_open_forwards_uncompressed():
    guardrail = _make_guardrail(unreachable_fallback="fail_open")
    mock_response = _make_compress_response([], status=500)
    mock_response.text = "Internal Server Error"

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={},
            input_type="request",
        )

    assert result["structured_messages"] == ORIGINAL_MESSAGES


@pytest.mark.asyncio
async def test_apply_guardrail_non_json_response_fail_open_forwards_uncompressed():
    guardrail = _make_guardrail(unreachable_fallback="fail_open")
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.side_effect = ValueError("not JSON")
    mock_response.text = "<!DOCTYPE html><html>not json</html>"

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={},
            input_type="request",
        )

    assert result["structured_messages"] == ORIGINAL_MESSAGES


@pytest.mark.asyncio
async def test_apply_guardrail_missing_messages_key_fail_open_forwards_uncompressed():
    guardrail = _make_guardrail(unreachable_fallback="fail_open")
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"tokens_before": 100, "tokens_after": 10}
    mock_response.text = "{}"

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={},
            input_type="request",
        )

    assert result["structured_messages"] == ORIGINAL_MESSAGES


@pytest.mark.asyncio
async def test_apply_guardrail_empty_compressed_messages_fail_open_forwards_uncompressed():
    guardrail = _make_guardrail(unreachable_fallback="fail_open")
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "messages": ["not-a-dict", 42, None],
        "tokens_before": 1000,
        "tokens_after": 0,
        "compression_ratio": 0,
    }
    mock_response.text = "{}"

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={},
            input_type="request",
        )

    assert result["structured_messages"] == ORIGINAL_MESSAGES


@pytest.mark.asyncio
async def test_apply_guardrail_fail_open_does_not_register_hashes_from_original_messages():
    """When compression fails with fail_open, user-supplied messages that
    happen to contain hash-shaped strings must NOT cause those hashes to be
    registered as valid for CCR retrieval. Otherwise an attacker can plant a
    hash= string in their prompt, trigger a compression failure, and have
    that hash honored by a later headroom_retrieve tool call."""
    messages_with_fake_hash = [
        {"role": "user", "content": "Please fetch hash=deadbeef000000000000dead for me"},
    ]
    guardrail = _make_guardrail(unreachable_fallback="fail_open")

    request_data: Final = {HEADROOM_REQUEST_CONTEXT_KEY: _issued_context("deadbeef000000000000dead")}
    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=messages_with_fake_hash,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        side_effect=httpx.ConnectError("Connection refused"),
    ):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data=request_data,
            input_type="request",
        )

    assert result["structured_messages"] == messages_with_fake_hash
    assert not has_headroom_retrieve_tool(result.get("tools") or [])
    assert HEADROOM_REQUEST_CONTEXT_KEY not in request_data


@pytest.mark.asyncio
async def test_apply_guardrail_missing_messages_key_raises():
    guardrail = _make_guardrail()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"tokens_before": 100, "tokens_after": 10}
    mock_response.text = "{}"

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.apply_guardrail(
                inputs=inputs,
                request_data={},
                input_type="request",
            )

    assert exc_info.value.status_code == 502


@pytest.mark.asyncio
async def test_apply_guardrail_empty_compressed_messages_raises():
    guardrail = _make_guardrail()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "messages": ["not-a-dict", 42, None],
        "tokens_before": 1000,
        "tokens_after": 0,
        "compression_ratio": 0,
    }
    mock_response.text = "{}"

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.apply_guardrail(
                inputs=inputs,
                request_data={},
                input_type="request",
            )

    assert exc_info.value.status_code == 502
    assert "empty message list" in str(exc_info.value.detail)


def test_init_raises_without_api_base():
    with pytest.raises(ValueError, match="API base URL"):
        HeadroomGuardrail(api_base=None)


def test_init_defaults_to_fail_closed():
    guardrail = _make_guardrail()
    assert guardrail.unreachable_fallback == "fail_closed"


def test_init_rejects_invalid_unreachable_fallback_value():
    guardrail = _make_guardrail(unreachable_fallback="not-a-real-mode")
    assert guardrail.unreachable_fallback == "fail_closed"


def test_bypass_header_case_insensitive():
    guardrail = _make_guardrail()

    for header_value in ("true", "True", "TRUE"):
        data = {"proxy_server_request": {"headers": {"x-headroom-bypass": header_value}}}
        assert guardrail._should_bypass(data) is True

    data = {"proxy_server_request": {"headers": {"x-headroom-bypass": "false"}}}
    assert guardrail._should_bypass(data) is False

    data = {"proxy_server_request": {"headers": {}}}
    assert guardrail._should_bypass(data) is False

    data = {}
    assert guardrail._should_bypass(data) is False


@pytest.mark.asyncio
async def test_apply_guardrail_sends_model_from_config():
    guardrail = _make_guardrail(model="gpt-4o-mini")
    mock_response = _make_compress_response(COMPRESSED_MESSAGES)

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ) as mock_post:
        await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={"model": "gpt-4o"},
            input_type="request",
        )

    call_kwargs = mock_post.call_args
    sent_payload = call_kwargs.kwargs.get("json") or call_kwargs.args[1]
    assert sent_payload.get("model") == "gpt-4o-mini"


@pytest.mark.asyncio
async def test_apply_guardrail_sends_model_from_request_data_when_no_config_model():
    guardrail = _make_guardrail()
    mock_response = _make_compress_response(COMPRESSED_MESSAGES)

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ) as mock_post:
        await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={"model": "gpt-4o"},
            input_type="request",
        )

    call_kwargs = mock_post.call_args
    sent_payload = call_kwargs.kwargs.get("json") or call_kwargs.args[1]
    assert sent_payload.get("model") == "gpt-4o"


@pytest.mark.asyncio
async def test_async_should_run_agentic_loop_detects_anthropic_content_block_format(
    guardrail: HeadroomGuardrail,
):
    # Anthropic's native tool format (type: "custom", top-level "name") --
    # by the time a Messages API response reaches this gate, the OpenAI-shaped
    # tool this guardrail injects has already been transformed into this shape.
    retrieve_tool_def = [
        {
            "type": "custom",
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "input_schema": {"type": "object", "properties": {"hash": {"type": "string"}}},
        }
    ]

    response = MagicMock()
    response.choices = None
    response.content = [
        {
            "type": "tool_use",
            "id": "toolu_abc",
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "input": {"hash": "b573993006976af767214fac"},
        }
    ]

    should_run, ctx = await guardrail.async_should_run_agentic_loop(
        response=response,
        model="claude-sonnet-4-6",
        messages=[],
        tools=retrieve_tool_def,
        stream=False,
        custom_llm_provider="anthropic",
        kwargs={},
    )

    assert should_run is True
    assert len(ctx["tool_calls"]) == 1
    assert ctx["tool_calls"][0]["arguments"]["hash"] == "b573993006976af767214fac"


@pytest.mark.asyncio
async def test_async_should_run_agentic_loop_detects_anthropic_response_as_plain_dict(
    guardrail: HeadroomGuardrail,
):
    """AnthropicMessagesResponse is a TypedDict -- real Messages API responses
    are plain dicts at runtime, not objects with attribute access. A
    MagicMock-only test would pass even if detection used bare getattr() and
    silently treated every real response as having no tool calls."""
    retrieve_tool_def = [
        {
            "type": "custom",
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "input_schema": {"type": "object", "properties": {"hash": {"type": "string"}}},
        }
    ]
    response = {
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_abc",
                "name": HEADROOM_RETRIEVE_TOOL_NAME,
                "input": {"hash": "b573993006976af767214fac"},
            }
        ]
    }

    should_run, ctx = await guardrail.async_should_run_agentic_loop(
        response=response,
        model="claude-sonnet-4-6",
        messages=[],
        tools=retrieve_tool_def,
        stream=False,
        custom_llm_provider="anthropic",
        kwargs={},
    )

    assert should_run is True
    assert len(ctx["tool_calls"]) == 1
    assert ctx["tool_calls"][0]["arguments"]["hash"] == "b573993006976af767214fac"


@pytest.mark.asyncio
async def test_async_should_run_agentic_loop_detects_responses_api_output_format(
    guardrail: HeadroomGuardrail,
):
    retrieve_tool_def = [{"type": "function", "function": {"name": HEADROOM_RETRIEVE_TOOL_NAME}}]

    response = MagicMock()
    response.choices = None
    response.content = None
    response.output = [
        {
            "type": "function_call",
            "id": "fc_abc123",
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "arguments": json.dumps({"hash": "b573993006976af767214fac"}),
        }
    ]

    should_run, ctx = await guardrail.async_should_run_agentic_loop(
        response=response,
        model="gpt-4o",
        messages=[],
        tools=retrieve_tool_def,
        stream=False,
        custom_llm_provider="openai",
        kwargs={},
    )

    assert should_run is True
    assert len(ctx["tool_calls"]) == 1
    assert ctx["tool_calls"][0]["arguments"]["hash"] == "b573993006976af767214fac"


@pytest.mark.asyncio
async def test_apply_guardrail_litellm_timeout_raises_when_fail_closed():
    guardrail = _make_guardrail()

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        side_effect=litellm.Timeout(
            message="Connection timed out after 10 seconds.",
            model="default-model-name",
            llm_provider="litellm-httpx-handler",
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.apply_guardrail(
                inputs=inputs,
                request_data={},
                input_type="request",
            )

    assert exc_info.value.status_code == 502
    assert "unreachable" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_apply_guardrail_litellm_timeout_fail_open_forwards_uncompressed():
    guardrail = _make_guardrail(unreachable_fallback="fail_open")

    inputs = GenericGuardrailAPIInputs(
        texts=["hello"],
        structured_messages=ORIGINAL_MESSAGES,
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        side_effect=litellm.Timeout(
            message="Connection timed out after 10 seconds.",
            model="default-model-name",
            llm_provider="litellm-httpx-handler",
        ),
    ):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={},
            input_type="request",
        )

    assert result["structured_messages"] == ORIGINAL_MESSAGES


# ---------------------------------------------------------------------------
# Content-parts flattening (LIT-4795)
#
# Anthropic-format requests translate to messages whose content is a list of
# part dicts. The compression service only rewrites string content, so the
# guardrail flattens ALL-TEXT part lists on the wire and restores the
# original shapes afterwards. Rows with non-text parts are never flattened:
# cache_control breakpoints are positional, and merging text across a
# non-text part would move a later breakpoint to the other side of it.
# ---------------------------------------------------------------------------

PARTS_MESSAGES = [
    {
        "role": "system",
        "content": [
            {"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}},
        ],
    },
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Earlier turn."},
            {"type": "text", "text": "Second block. " + "B" * 5000},
        ],
    },
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Mixed row text."},
            {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}},
        ],
    },
    {"role": "tool", "content": "tool output " + "C" * 500},
    {"role": "user", "content": "what does that file do?"},
]

FLATTENED_HISTORY_TEXT = "Earlier turn.\n\nSecond block. " + "B" * 5000


def _parts_copy() -> list:
    return json.loads(json.dumps(PARTS_MESSAGES))


def _echo_wire_view() -> list:
    """What the service receives (and echoes back when it changes nothing).

    The system row and the trailing user row are never sent.
    """
    return [
        {"role": "user", "content": FLATTENED_HISTORY_TEXT},
        json.loads(json.dumps(PARTS_MESSAGES[2])),
        {"role": "tool", "content": "tool output " + "C" * 500},
    ]


@pytest.mark.asyncio
async def test_apply_guardrail_flattens_all_text_rows_only(
    guardrail: HeadroomGuardrail,
):
    inputs = GenericGuardrailAPIInputs(
        texts=["B" * 5000],
        structured_messages=_parts_copy(),
    )
    mock_response = _make_compress_response(_echo_wire_view())

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ) as mock_post:
        await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={"model": "claude-fable-5"},
            input_type="request",
        )

    wire_messages = mock_post.call_args.kwargs["json"]["messages"]
    assert wire_messages[0]["content"] == FLATTENED_HISTORY_TEXT
    # Mixed text+image row is never flattened: merging its text would move a
    # later cache_control breakpoint across the image part.
    assert isinstance(wire_messages[1]["content"], list)
    assert wire_messages[2]["content"] == "tool output " + "C" * 500


@pytest.mark.asyncio
async def test_apply_guardrail_restores_rewritten_all_text_row(
    guardrail: HeadroomGuardrail,
):
    inputs = GenericGuardrailAPIInputs(
        texts=["B" * 5000],
        structured_messages=_parts_copy(),
    )
    compressed = _echo_wire_view()
    compressed[0]["content"] = "compressed history. Retrieve more: hash=b573993006976af767214fac"
    mock_response = _make_compress_response(compressed, ccr_hashes=["b573993006976af767214fac"])

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={"model": "claude-fable-5"},
            input_type="request",
        )

    messages = result["structured_messages"]
    history_content = messages[1]["content"]
    assert isinstance(history_content, list)
    assert len(history_content) == 1
    assert history_content[0]["text"] == "compressed history. Retrieve more: hash=b573993006976af767214fac"
    # Mixed row passes through byte-identical.
    assert messages[2]["content"] == PARTS_MESSAGES[2]["content"]
    # The service-declared hash still drives retrieve-tool injection on a restored row.
    assert has_headroom_retrieve_tool(result.get("tools") or [])


@pytest.mark.asyncio
async def test_apply_guardrail_keeps_originals_when_service_echoes_unchanged(
    guardrail: HeadroomGuardrail,
):
    inputs = GenericGuardrailAPIInputs(
        texts=["B" * 5000],
        structured_messages=_parts_copy(),
    )
    mock_response = _make_compress_response(_echo_wire_view())

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={"model": "claude-fable-5"},
            input_type="request",
        )

    messages = result["structured_messages"]
    assert [m["content"] for m in messages] == [m["content"] for m in PARTS_MESSAGES]


@pytest.mark.asyncio
async def test_apply_guardrail_rejects_service_output_when_rows_dropped(
    guardrail: HeadroomGuardrail,
):
    """A reshaped conversation cannot be applied at all: the rows held back from
    compression are matched positionally, so a response with a different row
    count goes through the fail policy instead of being adopted."""
    inputs = GenericGuardrailAPIInputs(
        texts=["B" * 5000],
        structured_messages=_parts_copy(),
    )
    dropped = [{"role": "user", "content": "B" * 50}]
    mock_response = _make_compress_response(dropped)

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.apply_guardrail(
                inputs=inputs,
                request_data={"model": "claude-fable-5"},
                input_type="request",
            )

    assert exc_info.value.status_code == 502
    assert "changed the message count" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_apply_guardrail_forwards_original_when_rows_dropped_and_fail_open():
    guardrail = _make_guardrail(unreachable_fallback="fail_open")
    original = _parts_copy()
    inputs = GenericGuardrailAPIInputs(texts=["B" * 5000], structured_messages=original)
    mock_response = _make_compress_response([{"role": "user", "content": "B" * 50}])

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={"model": "claude-fable-5"},
            input_type="request",
        )

    # Same object back, so translation handlers that detect a rewrite by
    # identity leave the request alone instead of round-tripping it.
    assert result is inputs
    assert result["structured_messages"] is original


@pytest.mark.asyncio
async def test_apply_guardrail_sends_textless_parts_rows_unflattened(
    guardrail: HeadroomGuardrail,
):
    image_only = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]},
        {"role": "user", "content": "D" * 5000},
    ]
    inputs = GenericGuardrailAPIInputs(
        texts=["D" * 5000],
        structured_messages=json.loads(json.dumps(image_only)) + [{"role": "user", "content": "and now?"}],
    )
    mock_response = _make_compress_response(json.loads(json.dumps(image_only)))

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=mock_response,
    ) as mock_post:
        await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={"model": "claude-fable-5"},
            input_type="request",
        )

    wire_messages = mock_post.call_args.kwargs["json"]["messages"]
    assert isinstance(wire_messages[0]["content"], list)
    assert wire_messages[1]["content"] == "D" * 5000


@pytest.mark.asyncio
async def test_sdk_echoed_null_tool_calls_never_reach_compression_service(guardrail: HeadroomGuardrail):
    """LIT-6921: OpenAI SDK assistant messages echoed back as history carry
    ``"tool_calls": null``, which headroom-ai 0.27-0.30 answer with a 503. The
    chat handler sends no row carrying that null and forwards the echoed rows
    unchanged."""
    from openai.types.chat import ChatCompletionMessage

    from litellm.llms.openai.chat.guardrail_translation.handler import OpenAIChatCompletionsHandler

    def _sdk_assistant(**fields: object) -> dict:
        return ChatCompletionMessage.model_validate({"role": "assistant", **fields}).model_dump()

    tool_call = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    history = [
        {"role": "user", "content": "E" * 5000},
        _sdk_assistant(content=None, tool_calls=[tool_call]),
        {"role": "tool", "tool_call_id": "call_1", "content": "R" * 5000},
        _sdk_assistant(content="summary"),
        {"role": "user", "content": "F" * 5000},
        _sdk_assistant(content="noted"),
        {"role": "user", "content": "and now?"},
    ]
    assert history[3]["tool_calls"] is None
    sent: dict = {}

    def _echo(**kwargs):
        sent["messages"] = kwargs["json"]["messages"]
        return _make_compress_response(json.loads(json.dumps(sent["messages"])))

    data = {"model": "claude-sonnet-5", "messages": json.loads(json.dumps(history))}
    with patch.object(guardrail.async_handler, "post", new_callable=AsyncMock, side_effect=_echo):
        result = await OpenAIChatCompletionsHandler().process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert [row["role"] for row in sent["messages"]] == ["user", "tool", "user"]
    assert all(row.get("tool_calls", []) is not None for row in sent["messages"])
    assert [result["messages"][index] for index in (1, 3, 5)] == [history[index] for index in (1, 3, 5)]


@pytest.mark.asyncio
async def test_fail_open_returns_original_parts_shapes():
    guardrail = _make_guardrail(unreachable_fallback="fail_open")
    inputs = GenericGuardrailAPIInputs(
        texts=["B" * 5000],
        structured_messages=_parts_copy(),
    )

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        side_effect=httpx.ConnectError("boom"),
    ):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={},
            input_type="request",
        )

    messages = result["structured_messages"]
    assert [m["content"] for m in messages] == [m["content"] for m in PARTS_MESSAGES]


CCR_HASH = "b573993006976af767214fac"


def _retrieve_tool_definition() -> dict:
    return {
        "type": "function",
        "function": {
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "description": "retrieve compressed content",
            "parameters": {"type": "object", "properties": {"hash": {"type": "string"}}},
        },
    }


def _openai_completion_payload(message: dict, finish_reason: str) -> dict:
    return {
        "id": "chatcmpl-ccr",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-4o",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _openai_tool_call_payload(hash_value: str = CCR_HASH) -> dict:
    return _openai_completion_payload(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"call_{hash_value}",
                    "type": "function",
                    "function": {
                        "name": HEADROOM_RETRIEVE_TOOL_NAME,
                        "arguments": json.dumps({"hash": hash_value}),
                    },
                }
            ],
        },
        "tool_calls",
    )


def _openai_text_payload(content: str) -> dict:
    return _openai_completion_payload({"role": "assistant", "content": content}, "stop")


def _responses_retrieve_tool_definition() -> dict:
    return {"type": "function", **_retrieve_tool_definition()["function"]}


def _openai_responses_payload(output_item: dict) -> dict:
    return {
        "id": "resp_ccr",
        "object": "response",
        "created_at": 1700000000,
        "status": "completed",
        "model": "gpt-4o",
        "output": [output_item],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "temperature": 1.0,
        "top_p": 1.0,
        "text": {"format": {"type": "text"}},
        "truncation": "disabled",
    }


def _openai_responses_retrieve_call_payload(hash_value: str = CCR_HASH) -> dict:
    return _openai_responses_payload(
        {
            "type": "function_call",
            "id": "fc_ccr",
            "call_id": f"call_{hash_value}",
            "name": HEADROOM_RETRIEVE_TOOL_NAME,
            "arguments": json.dumps({"hash": hash_value}),
            "status": "completed",
        }
    )


def _openai_responses_text_payload(text: str) -> dict:
    return _openai_responses_payload(
        {
            "type": "message",
            "id": "msg_ccr",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }
    )


@pytest.mark.parametrize(
    "call_type, stream, tools, expect_conversion",
    [
        (CallTypes.acompletion, True, [_retrieve_tool_definition()], True),
        (CallTypes.completion, True, [_retrieve_tool_definition()], True),
        (CallTypes.acompletion, False, [_retrieve_tool_definition()], False),
        (CallTypes.acompletion, True, [{"type": "function", "function": {"name": "get_weather"}}], False),
        (CallTypes.acompletion, True, None, False),
        (CallTypes.aresponses, True, [_retrieve_tool_definition()], True),
        (CallTypes.responses, True, [_responses_retrieve_tool_definition()], True),
        (CallTypes.aresponses, False, [_retrieve_tool_definition()], False),
        (CallTypes.anthropic_messages, True, [_retrieve_tool_definition()], False),
    ],
)
@pytest.mark.asyncio
async def test_pre_call_deployment_hook_converts_stream_only_for_ccr_chat_completions_and_responses(
    guardrail: HeadroomGuardrail,
    call_type: CallTypes,
    stream: bool,
    tools: Optional[list],
    expect_conversion: bool,
):
    kwargs = {"model": "gpt-4o", "stream": stream, "tools": tools}

    result = await guardrail.async_pre_call_deployment_hook(kwargs=kwargs, call_type=call_type)

    if not expect_conversion:
        assert result is kwargs
        assert HEADROOM_CONVERTED_STREAM_KEY not in kwargs
        assert kwargs["stream"] is stream
        return

    assert result is not None
    assert result["stream"] is False
    assert result[HEADROOM_CONVERTED_STREAM_KEY] is True
    assert kwargs["stream"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", (CallTypes.acompletion, CallTypes.aresponses))
async def test_pre_call_deployment_hook_moves_stream_options_off_the_forced_non_stream_call(
    guardrail: HeadroomGuardrail, call_type: CallTypes
):
    stream_options: Final = {"include_usage": True}
    kwargs: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "stream": True,
        "stream_options": stream_options,
        "tools": [_retrieve_tool_definition()],
    }

    result: Final = await guardrail.async_pre_call_deployment_hook(kwargs=kwargs, call_type=call_type)

    assert result is not None
    assert result["stream"] is False
    assert "stream_options" not in result
    assert result[HEADROOM_STREAM_OPTIONS_KEY] == stream_options
    assert kwargs["stream_options"] == stream_options


@pytest.mark.asyncio
async def test_pre_call_deployment_hook_leaves_background_streams_alone(guardrail: HeadroomGuardrail):
    kwargs = {
        "model": "gpt-4o",
        "stream": True,
        "background": True,
        "tools": [_responses_retrieve_tool_definition()],
    }

    result = await guardrail.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.aresponses)

    assert result is kwargs
    assert HEADROOM_CONVERTED_STREAM_KEY not in kwargs
    assert kwargs["stream"] is True


@pytest.mark.asyncio
async def test_pre_call_deployment_hook_still_compresses_for_deployment_level_configs(
    guardrail: HeadroomGuardrail,
):
    """Regression for the stream-conversion override swallowing the parent hook:
    when the guardrail is attached at the deployment level and proxy pre_call never
    ran, the deployment hook is the only place compression executes, so the
    override must delegate to CustomGuardrail.async_pre_call_deployment_hook."""
    kwargs = {
        "model": "gpt-4o",
        "messages": [dict(m) for m in ORIGINAL_MESSAGES],
        "stream": False,
        "guardrails": ["headroom"],
        "metadata": {},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=_make_compress_response(COMPRESSED_MESSAGES),
    ):
        result = await guardrail.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.acompletion)

    assert result is not None
    assert result["messages"] == EXPECTED_MESSAGES


@pytest.mark.asyncio
async def test_pre_call_deployment_hook_converts_stream_after_deployment_level_compression(
    guardrail: HeadroomGuardrail,
):
    kwargs = {
        "model": "gpt-4o",
        "messages": [dict(m) for m in ORIGINAL_MESSAGES],
        "stream": True,
        "guardrails": ["headroom"],
        "metadata": {},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=_make_compress_response(COMPRESSED_MESSAGES_WITH_HASH, ccr_hashes=["b573993006976af767214fac"]),
    ):
        result = await guardrail.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.acompletion)

    assert result is not None
    assert has_headroom_retrieve_tool(result["tools"])
    assert result["stream"] is False
    assert result[HEADROOM_CONVERTED_STREAM_KEY] is True


@pytest.mark.asyncio
async def test_streaming_chat_completion_resolves_ccr_retrieval_end_to_end(
    guardrail: HeadroomGuardrail,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
):
    """Regression test for streaming /chat/completions: the retrieve tool call the
    model emits must be resolved by the agentic loop instead of being streamed back
    to a client that never declared the tool."""
    original_content = "the full uncompressed document"
    final_answer = "the document says hello"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(200, json=_openai_tool_call_payload()),
            httpx.Response(200, json=_openai_tool_call_payload("a" * 24)),
            httpx.Response(200, json=_openai_text_payload(final_answer)),
        ]
    )

    with patch.object(
        guardrail.async_handler,
        "get",
        new_callable=AsyncMock,
        return_value=_make_retrieve_response(original_content),
    ) as mock_get:
        response = await litellm.acompletion(
            model="openai/gpt-4o",
            messages=[{"role": "user", "content": f"summarize hash={CCR_HASH}"}],
            tools=[_retrieve_tool_definition()],
            stream=True,
            litellm_call_id="ccr-call-id",
            **{HEADROOM_REQUEST_CONTEXT_KEY: _issued_context(CCR_HASH, "a" * 24, affinity="original-affinity")},
        )
        chunks = [chunk async for chunk in response]

    streamed_text = "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices)
    assert streamed_text == final_answer
    assert not any(chunk.choices and chunk.choices[0].delta.tool_calls for chunk in chunks)
    assert mock_get.call_count == 2
    assert mock_get.call_args.kwargs["url"].endswith("a" * 24)
    assert all(call.kwargs["headers"]["x-headroom-affinity"] == "original-affinity" for call in mock_get.call_args_list)

    assert len(upstream.calls) == 3
    followup_body = json.loads(upstream.calls[2].request.content)
    assert not followup_body.get("stream")
    assert original_content in json.dumps(followup_body["messages"])
    assert not any(key.startswith("_headroom") for key in followup_body)


@pytest.mark.asyncio
async def test_streaming_responses_resolves_ccr_retrieval_end_to_end(
    guardrail: HeadroomGuardrail,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
):
    """Regression test for LIT-6481: streaming /v1/responses must resolve the
    retrieve tool call server-side exactly like streaming /chat/completions does,
    instead of streaming a headroom_retrieve function_call to the client."""
    original_content = "the full uncompressed document"
    final_answer = "the document says hello"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream = respx_mock.post("https://api.openai.com/v1/responses").mock(
        side_effect=[
            httpx.Response(200, json=_openai_responses_retrieve_call_payload()),
            httpx.Response(200, json=_openai_responses_retrieve_call_payload("a" * 24)),
            httpx.Response(200, json=_openai_responses_text_payload(final_answer)),
        ]
    )

    with patch.object(
        guardrail.async_handler,
        "get",
        new_callable=AsyncMock,
        return_value=_make_retrieve_response(original_content),
    ) as mock_get:
        response = await litellm.aresponses(
            model="openai/gpt-4o",
            input=[{"role": "user", "content": f"summarize hash={CCR_HASH}"}],
            tools=[_responses_retrieve_tool_definition()],
            stream=True,
            litellm_call_id="ccr-call-id",
            **{HEADROOM_REQUEST_CONTEXT_KEY: _issued_context(CCR_HASH, "a" * 24, affinity="original-affinity")},
        )
        events = [event async for event in response]

    streamed_text = "".join(
        getattr(event, "delta", "") for event in events if getattr(event, "type", None) == "response.output_text.delta"
    )
    assert streamed_text == final_answer
    assert not any("function_call" in str(getattr(event, "type", "")) for event in events)
    assert not any(getattr(getattr(event, "item", None), "type", None) == "function_call" for event in events)
    assert mock_get.call_count == 2
    assert mock_get.call_args.kwargs["url"].endswith("a" * 24)
    assert all(call.kwargs["headers"]["x-headroom-affinity"] == "original-affinity" for call in mock_get.call_args_list)

    assert len(upstream.calls) == 3
    followup_body = json.loads(upstream.calls[2].request.content)
    assert not followup_body.get("stream")
    assert original_content in json.dumps(followup_body["input"])
    assert not any(key.startswith("_headroom") for key in followup_body)


def test_sync_streaming_responses_resolves_ccr_retrieval_end_to_end(
    guardrail: HeadroomGuardrail,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
):
    """The synchronous responses() path converts the stream the same way, so it
    must hand back a stream iterator with the resolved answer rather than the
    completed response object."""
    original_content = "the full uncompressed document"
    final_answer = "the document says hello"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    upstream = respx_mock.post("https://api.openai.com/v1/responses").mock(
        side_effect=[
            httpx.Response(200, json=_openai_responses_retrieve_call_payload()),
            httpx.Response(200, json=_openai_responses_text_payload(final_answer)),
        ]
    )

    with patch.object(
        guardrail.async_handler,
        "get",
        new_callable=AsyncMock,
        return_value=_make_retrieve_response(original_content),
    ) as mock_get:
        response = litellm.responses(
            model="openai/gpt-4o",
            input=[{"role": "user", "content": f"summarize hash={CCR_HASH}"}],
            tools=[_responses_retrieve_tool_definition()],
            stream=True,
            litellm_call_id="ccr-call-id",
            **{HEADROOM_REQUEST_CONTEXT_KEY: _issued_context(CCR_HASH)},
        )
        events = list(response)

    streamed_text = "".join(
        getattr(event, "delta", "") for event in events if getattr(event, "type", None) == "response.output_text.delta"
    )
    assert streamed_text == final_answer
    assert not any(getattr(getattr(event, "item", None), "type", None) == "function_call" for event in events)
    mock_get.assert_called_once()
    assert len(upstream.calls) == 2
    assert not json.loads(upstream.calls[1].request.content).get("stream")


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True))
async def test_chat_completion_on_a_responses_api_model_resolves_ccr_retrieval_end_to_end(
    stream: bool,
    guardrail: HeadroomGuardrail,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
):
    original_content = "the full uncompressed document"
    final_answer = "the document says hello"

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream = respx_mock.post("https://api.openai.com/v1/responses").mock(
        side_effect=[
            httpx.Response(200, json=_openai_responses_retrieve_call_payload()),
            httpx.Response(200, json=_openai_responses_text_payload(final_answer)),
        ]
    )

    with patch.object(
        guardrail.async_handler,
        "get",
        new_callable=AsyncMock,
        return_value=_make_retrieve_response(original_content),
    ) as mock_get:
        response = await litellm.acompletion(
            model="openai/responses/gpt-4o",
            messages=[{"role": "user", "content": f"summarize hash={CCR_HASH}"}],
            tools=[_retrieve_tool_definition()],
            stream=stream,
            **{HEADROOM_REQUEST_CONTEXT_KEY: _issued_context(CCR_HASH, affinity="original-affinity")},
        )
        answer = (
            "".join([chunk.choices[0].delta.content or "" async for chunk in response if chunk.choices])
            if stream
            else response.choices[0].message.content
        )

    assert answer == final_answer
    mock_get.assert_called_once()
    assert mock_get.call_args.kwargs["url"].endswith(CCR_HASH)
    assert mock_get.call_args.kwargs["headers"]["x-headroom-affinity"] == "original-affinity"
    assert len(upstream.calls) == 2
    followup_body = json.loads(upstream.calls[1].request.content)
    assert original_content in json.dumps(followup_body["input"])
    assert not any(key.startswith("_headroom") for key in followup_body)


@pytest.mark.parametrize("stream", (False, True))
def test_sync_chat_completion_on_a_responses_api_model_resolves_ccr_retrieval_end_to_end(
    stream: bool,
    guardrail: HeadroomGuardrail,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
):
    original_content = "the full uncompressed document"
    final_answer = "the document says hello"

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream = respx_mock.post("https://api.openai.com/v1/responses").mock(
        side_effect=[
            httpx.Response(200, json=_openai_responses_retrieve_call_payload()),
            httpx.Response(200, json=_openai_responses_text_payload(final_answer)),
        ]
    )

    with patch.object(
        guardrail.async_handler,
        "get",
        new_callable=AsyncMock,
        return_value=_make_retrieve_response(original_content),
    ) as mock_get:
        response = litellm.completion(
            model="openai/responses/gpt-4o",
            messages=[{"role": "user", "content": f"summarize hash={CCR_HASH}"}],
            tools=[_retrieve_tool_definition()],
            stream=stream,
            **{HEADROOM_REQUEST_CONTEXT_KEY: _issued_context(CCR_HASH, affinity="original-affinity")},
        )
        answer = (
            "".join(chunk.choices[0].delta.content or "" for chunk in response if chunk.choices)
            if stream
            else response.choices[0].message.content
        )

    assert answer == final_answer
    mock_get.assert_called_once()
    assert mock_get.call_args.kwargs["headers"]["x-headroom-affinity"] == "original-affinity"
    assert len(upstream.calls) == 2
    followup_body = json.loads(upstream.calls[1].request.content)
    assert original_content in json.dumps(followup_body["input"])
    assert not any(key.startswith("_headroom") for key in followup_body)


# ---------------------------------------------------------------------------
# LIT-5018: the turn the model is being asked to act on is never compressed.
#
# A Claude Code request ends with the live instruction, preceded by the tool
# result answering the assistant's last tool call. Replacing either with a
# marker makes the model answer a retrieval result instead of the request.
# ---------------------------------------------------------------------------

AGENTIC_MESSAGES = [
    {"role": "system", "content": "You are Claude Code. " + "S" * 5000},
    {"role": "user", "content": "H" * 5000},
    {
        "role": "assistant",
        "content": "Older answer. " + "O" * 5000,
        "tool_calls": [{"id": "old_1", "type": "function", "function": {"name": "Read", "arguments": "{}"}}],
    },
    {"role": "tool", "tool_call_id": "old_1", "content": "older tool output " + "T" * 5000},
    {
        "role": "assistant",
        "content": "Reading the file now.",
        "tool_calls": [{"id": "tu_1", "type": "function", "function": {"name": "Read", "arguments": "{}"}}],
    },
    {"role": "tool", "tool_call_id": "tu_1", "content": "FILE BODY " + "F" * 5000},
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "<team expansion> " + "E" * 5000},
            {"type": "text", "text": "can we run /team to fix this"},
        ],
    },
]


async def _wire_and_result(guardrail: HeadroomGuardrail, messages: list, returned: list | None = None):
    inputs = GenericGuardrailAPIInputs(texts=["x"], structured_messages=json.loads(json.dumps(messages)))
    sent: dict = {}

    def _echo(**kwargs):
        sent["messages"] = kwargs["json"]["messages"]
        return _make_compress_response(
            returned if returned is not None else json.loads(json.dumps(kwargs["json"]["messages"]))
        )

    with patch.object(guardrail.async_handler, "post", new_callable=AsyncMock, side_effect=_echo):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={"model": "claude-sonnet-4-5-20250929"},
            input_type="request",
        )
    return sent["messages"], result


@pytest.mark.asyncio
async def test_live_user_turn_is_never_sent_for_compression(guardrail: HeadroomGuardrail):
    wire, result = await _wire_and_result(guardrail, AGENTIC_MESSAGES)

    live_turn = AGENTIC_MESSAGES[-1]
    assert live_turn not in wire
    assert not any("can we run /team to fix this" in json.dumps(row) for row in wire)
    # It reaches the model byte-identical, both text parts intact, so no
    # marker and no retrieval round-trip stands in for the instruction.
    assert result["structured_messages"][-1] == live_turn


@pytest.mark.asyncio
async def test_system_prompt_is_never_sent_for_compression(guardrail: HeadroomGuardrail):
    wire, result = await _wire_and_result(guardrail, AGENTIC_MESSAGES)

    assert not any(row.get("role") == "system" for row in wire)
    # The Anthropic write-back drops compressed system rows, so sending it
    # only inflates the savings the service reports back.
    assert result["structured_messages"][0] == AGENTIC_MESSAGES[0]


@pytest.mark.asyncio
async def test_trailing_tool_exchange_is_never_sent_for_compression(guardrail: HeadroomGuardrail):
    """The tool result answering the last assistant's tool call is protected
    with it: a marker there stands in for the result of the call the model just
    made, forcing an immediate retrieval of data it already asked for."""
    wire, result = await _wire_and_result(guardrail, AGENTIC_MESSAGES)

    assert not any(row.get("tool_call_id") == "tu_1" for row in wire)
    assert result["structured_messages"][5] == AGENTIC_MESSAGES[5]


@pytest.mark.asyncio
async def test_history_is_still_compressed(guardrail: HeadroomGuardrail):
    """Negative control: protection must not turn compression into a no-op."""
    compressed_history = [
        {"role": "user", "content": "hist. hash=b573993006976af767214fac"},
        {"role": "tool", "tool_call_id": "old_1", "content": "older tool. hash=c73993006976af767214fac2"},
    ]
    wire, result = await _wire_and_result(guardrail, AGENTIC_MESSAGES, returned=compressed_history)

    # Older user and tool rows go to the service, in order. Every assistant row
    # stays out, but the tool results those turns asked for remain compressible.
    assert [row["role"] for row in wire] == ["user", "tool"]
    assert wire[0]["content"] == "H" * 5000
    assert wire[1]["tool_call_id"] == "old_1"

    messages = result["structured_messages"]
    assert len(messages) == len(AGENTIC_MESSAGES)
    assert messages[1] == compressed_history[0]
    assert messages[2] == AGENTIC_MESSAGES[2]
    assert messages[3] == compressed_history[1]


CACHED_PREFIX_MESSAGES = [
    {"role": "system", "content": "You are Claude Code. " + "S" * 5000},
    {"role": "user", "content": "old question " + "Q" * 5000},
    {
        "role": "assistant",
        "content": "Reading the file now.",
        "tool_calls": [{"id": "old_1", "type": "function", "function": {"name": "Read", "arguments": "{}"}}],
    },
    {"role": "tool", "tool_call_id": "old_1", "content": "large file body " + "F" * 5000},
    {
        "role": "user",
        "content": [{"type": "text", "text": "cached turn", "cache_control": {"type": "ephemeral"}}],
    },
    {
        "role": "assistant",
        "content": "Listing now.",
        "tool_calls": [{"id": "new_1", "type": "function", "function": {"name": "Bash", "arguments": "{}"}}],
    },
    {"role": "tool", "tool_call_id": "new_1", "content": "volatile tail output " + "T" * 5000},
    {"role": "assistant", "content": "Finished listing."},
    {"role": "user", "content": "live instruction"},
]


@pytest.mark.asyncio
async def test_rows_before_last_cache_control_breakpoint_are_never_sent(guardrail: HeadroomGuardrail):
    wire, result = await _wire_and_result(guardrail, CACHED_PREFIX_MESSAGES)

    assert [row.get("tool_call_id") for row in wire] == ["new_1"]
    assert result["structured_messages"][:5] == CACHED_PREFIX_MESSAGES[:5]


CACHE_MARKED_HISTORY_MESSAGES = [
    {"role": "system", "content": "You are Claude Code. " + "S" * 5000},
    {"role": "user", "content": "old question " + "Q" * 5000},
    {
        "role": "assistant",
        "content": "Reading the file now.",
        "tool_calls": [{"id": "old_1", "type": "function", "function": {"name": "Read", "arguments": "{}"}}],
    },
    {
        "role": "tool",
        "tool_call_id": "old_1",
        "content": [{"type": "text", "text": "large cached file body " + "F" * 5000}],
        "cache_control": {"type": "ephemeral"},
    },
    {"role": "assistant", "content": "Summarized the file for you."},
    {"role": "tool", "tool_call_id": "tail", "content": "volatile tail output " + "T" * 5000},
    {"role": "user", "content": "live instruction"},
]


@pytest.mark.asyncio
async def test_mid_history_cache_control_row_is_never_sent_for_compression(guardrail: HeadroomGuardrail):
    wire, result = await _wire_and_result(guardrail, CACHE_MARKED_HISTORY_MESSAGES)

    cached_row = CACHE_MARKED_HISTORY_MESSAGES[3]
    assert cached_row not in wire
    assert not any(row.get("tool_call_id") == "old_1" for row in wire)
    assert result["structured_messages"][3] == cached_row


# ---------------------------------------------------------------------------
# #38558: a client that runs its own tool loop (e.g. Claude Code via the MCP
# gateway) executes headroom_retrieve and echoes the recovered original content
# back as a tool result. Compressing that row re-derives the same content hash
# it was just retrieved from -- the marker returns and the agent loops. The
# retrieved row must be held back from the compression service.
# ---------------------------------------------------------------------------

RETRIEVE_ECHO_MESSAGES = [
    {"role": "system", "content": "You are Claude Code. " + "S" * 5000},
    {"role": "user", "content": "H" * 5000},
    {
        "role": "assistant",
        "content": "Expanding the marker.",
        "tool_calls": [
            {
                "id": "hr_1",
                "type": "function",
                "function": {
                    "name": "mcp__headroom__headroom_retrieve",
                    "arguments": '{"hash": "b573993006976af767214fac"}',
                },
            }
        ],
    },
    {"role": "tool", "tool_call_id": "hr_1", "content": "RETRIEVED BODY " + "R" * 5000},
    {"role": "assistant", "content": "Older answer. " + "O" * 5000},
    {"role": "user", "content": "now summarize the description"},
]


@pytest.mark.asyncio
async def test_retrieved_content_is_never_recompressed(guardrail: HeadroomGuardrail):
    """The tool result carrying headroom_retrieve output is held back, so it can
    never collapse back to the hash it was just retrieved from."""
    wire, result = await _wire_and_result(guardrail, RETRIEVE_ECHO_MESSAGES)

    assert not any(row.get("tool_call_id") == "hr_1" for row in wire)
    assert not any("RETRIEVED BODY" in json.dumps(row) for row in wire)
    # Reaches the model byte-identical, so no marker stands in for the expansion.
    assert result["structured_messages"][3] == RETRIEVE_ECHO_MESSAGES[3]
    # Negative control: unrelated history is still compressed, not a no-op.
    assert any(row.get("content") == "H" * 5000 for row in wire)


@pytest.mark.asyncio
async def test_retrieved_content_guard_matches_direct_tool_name(guardrail: HeadroomGuardrail):
    """Server-side the tool is named headroom_retrieve (no MCP prefix); its
    result must be protected the same way."""
    messages = [
        {"role": "system", "content": "sys " + "S" * 5000},
        {"role": "user", "content": "H" * 5000},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "hr_direct",
                    "type": "function",
                    "function": {"name": HEADROOM_RETRIEVE_TOOL_NAME, "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "hr_direct", "content": "RETRIEVED BODY " + "R" * 5000},
        {"role": "assistant", "content": "Older. " + "O" * 5000},
        {"role": "user", "content": "summarize"},
    ]
    wire, result = await _wire_and_result(guardrail, messages)

    assert not any(row.get("tool_call_id") == "hr_direct" for row in wire)
    assert result["structured_messages"][3] == messages[3]


@pytest.mark.asyncio
async def test_retrieved_content_protected_when_mcp_tool_name_is_truncated(guardrail: HeadroomGuardrail):
    """A long mcp__<server>__headroom_retrieve name is truncated past 64 chars in
    the OpenAI-translated view the guardrail scans, dropping the suffix. The call
    id read from the request's own Anthropic tool_use (never truncated) still
    pairs the retrieved row so it is held back."""
    from litellm.llms.anthropic.messages.adapters.transformation import (
        truncate_tool_name,
    )

    long_name = "mcp__" + "s" * 45 + "__" + HEADROOM_RETRIEVE_TOOL_NAME
    assert len(long_name) > 64
    truncated = truncate_tool_name(long_name)
    assert not truncated.endswith(HEADROOM_RETRIEVE_TOOL_NAME)

    # What the guardrail scans: OpenAI-translated messages with the truncated name.
    structured = [
        {"role": "system", "content": "sys " + "S" * 5000},
        {"role": "user", "content": "H" * 5000},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "hr_long", "type": "function", "function": {"name": truncated, "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "hr_long", "content": "RETRIEVED BODY " + "R" * 5000},
        {"role": "assistant", "content": "Older. " + "O" * 5000},
        {"role": "user", "content": "summarize"},
    ]
    # The request's own messages, untranslated: Anthropic tool_use carries the full name.
    raw_messages = [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "hr_long", "name": long_name, "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "hr_long", "content": "RETRIEVED BODY"}]},
    ]

    inputs = GenericGuardrailAPIInputs(texts=["x"], structured_messages=json.loads(json.dumps(structured)))
    sent: dict = {}

    def _echo(**kwargs):
        sent["messages"] = kwargs["json"]["messages"]
        return _make_compress_response(json.loads(json.dumps(kwargs["json"]["messages"])))

    with patch.object(guardrail.async_handler, "post", new_callable=AsyncMock, side_effect=_echo):
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={"model": "claude-sonnet-4-5-20250929", "messages": raw_messages},
            input_type="request",
        )

    assert not any(row.get("tool_call_id") == "hr_long" for row in sent["messages"])
    assert result["structured_messages"][3] == structured[3]
    assert any(row.get("content") == "H" * 5000 for row in sent["messages"])


def test_raw_retrieve_call_ids_covers_both_shapes_and_ignores_others():
    """Retrieve ids are read from OpenAI tool_calls and Anthropic tool_use blocks;
    non-retrieve calls, non-tool_use blocks, string content, and non-list inputs
    yield nothing."""
    from litellm.proxy.guardrails.guardrail_hooks.headroom.headroom import _raw_retrieve_call_ids

    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "oa1", "function": {"name": HEADROOM_RETRIEVE_TOOL_NAME}},
                {"id": "other", "function": {"name": "get_weather"}},
                {"id": "malformed", "function": {"name": 123}},
                {"id": "nofunc"},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "an1", "name": "mcp__hr__headroom_retrieve", "input": {}},
                {"type": "tool_use", "id": "an2", "name": "jira_get_issue", "input": {}},
                {"type": "text", "text": "noise"},
            ],
        },
        {"role": "user", "content": "plain string content, not a list"},
    ]

    assert _raw_retrieve_call_ids(messages) == frozenset({"oa1", "an1"})
    assert _raw_retrieve_call_ids("not a list") == frozenset()
    assert _raw_retrieve_call_ids(None) == frozenset()


@pytest.mark.asyncio
async def test_nothing_compressible_returns_inputs_untouched(guardrail: HeadroomGuardrail):
    """A single-turn request is all protected, so there is nothing to send and
    the caller's own inputs object comes back."""
    inputs = GenericGuardrailAPIInputs(
        texts=["A" * 5000],
        structured_messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "A" * 5000},
        ],
    )

    with patch.object(guardrail.async_handler, "post", new_callable=AsyncMock) as mock_post:
        result = await guardrail.apply_guardrail(
            inputs=inputs,
            request_data={"model": "gpt-4o"},
            input_type="request",
        )

    mock_post.assert_not_called()
    assert result is inputs


@pytest.mark.asyncio
async def test_fail_open_returns_the_caller_inputs_object():
    """Translation handlers detect a rewrite by object identity, so a request
    that was not compressed must come back as the same object or it is
    round-tripped through the write-back for nothing."""
    guardrail = _make_guardrail(unreachable_fallback="fail_open")
    original = json.loads(json.dumps(AGENTIC_MESSAGES))
    inputs = GenericGuardrailAPIInputs(texts=["x"], structured_messages=original)

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        side_effect=httpx.ConnectError("boom"),
    ):
        result = await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type="request")

    assert result is inputs
    assert result["structured_messages"] is original


# ---------------------------------------------------------------------------
# LIT-5018: the retrieval follow-up keeps the model's own text.
# ---------------------------------------------------------------------------


def _anthropic_response_with_text_and_tool_call() -> dict:
    return {
        "content": [
            {"type": "text", "text": "Let me pull the original back."},
            {"type": "tool_use", "id": "call_1", "name": HEADROOM_RETRIEVE_TOOL_NAME, "input": {"hash": "h" * 24}},
        ]
    }


async def _plan_for(guardrail: HeadroomGuardrail, response, messages: list):
    logging_obj = MagicMock()
    logging_obj.litellm_call_id = "call-1"
    logging_obj.model_call_details = {}
    with patch.object(
        guardrail.async_handler,
        "get",
        new_callable=AsyncMock,
        return_value=_make_retrieve_response("ORIGINAL CONTENT"),
    ):
        return await guardrail.async_build_agentic_loop_plan(
            tools={
                "tool_calls": [{"id": "call_1", "name": HEADROOM_RETRIEVE_TOOL_NAME, "arguments": {"hash": "h" * 24}}]
            },
            model="claude-sonnet-4-5-20250929",
            messages=messages,
            response=response,
            anthropic_messages_provider_config=None,
            anthropic_messages_optional_request_params={},
            logging_obj=logging_obj,
            stream=False,
            kwargs={HEADROOM_REQUEST_CONTEXT_KEY: _issued_context("h" * 24)},
        )


@pytest.mark.asyncio
async def test_anthropic_followup_preserves_assistant_text(guardrail: HeadroomGuardrail):
    plan = await _plan_for(guardrail, _anthropic_response_with_text_and_tool_call(), [{"role": "user", "content": "q"}])

    assistant = plan.request_patch.messages[-2]  # type: ignore[union-attr]
    assert assistant["role"] == "assistant"
    # Text first, then the tool_use it accompanied: dropping it loses the
    # model's stated reason for the retrieval from its own transcript.
    assert assistant["content"][0] == {"type": "text", "text": "Let me pull the original back."}
    assert assistant["content"][1]["type"] == "tool_use"


@pytest.mark.asyncio
async def test_responses_followup_preserves_assistant_text(guardrail: HeadroomGuardrail):
    response = {
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "Fetching the original."}]},
            {"type": "function_call", "call_id": "call_1", "name": HEADROOM_RETRIEVE_TOOL_NAME, "arguments": "{}"},
        ]
    }

    plan = await _plan_for(guardrail, response, [{"role": "user", "content": "q"}])

    items = plan.request_patch.messages  # type: ignore[union-attr]
    assert items[1] == {"role": "assistant", "content": "Fetching the original."}
    assert items[2]["type"] == "function_call"


@pytest.mark.asyncio
async def test_chat_followup_echoes_only_the_retrieve_call(guardrail: HeadroomGuardrail):
    """A turn that called another tool alongside headroom_retrieve must not
    echo that call: only the retrieve call gets a tool result, and a tool_call
    without one is rejected by the provider."""
    other = MagicMock()
    other.id = "call_other"
    other.type = "function"
    other.function = MagicMock()
    other.function.name = "Write"
    other.function.arguments = "{}"

    response = _make_openai_response_with_tool_call(HEADROOM_RETRIEVE_TOOL_NAME, {"hash": "h" * 24}, "call_1")
    response.choices[0].message.content = "Getting the original first."
    response.choices[0].message.tool_calls = [response.choices[0].message.tool_calls[0], other]

    plan = await _plan_for(guardrail, response, [{"role": "user", "content": "q"}])

    messages = plan.request_patch.messages  # type: ignore[union-attr]
    assistant = messages[1]
    assert assistant["content"] == "Getting the original first."
    assert [tc["id"] for tc in assistant["tool_calls"]] == ["call_1"]
    assert [m["tool_call_id"] for m in messages[2:]] == ["call_1"]


# --- LIT-5881: the calls to the compression service must be time-bounded ---


def _timeout_of(mock_call) -> httpx.Timeout:
    timeout = mock_call.kwargs["timeout"]
    assert isinstance(timeout, httpx.Timeout), timeout
    return timeout


@pytest.mark.asyncio
async def test_compress_call_passes_bounded_timeout(guardrail: HeadroomGuardrail):
    """Without an explicit timeout the call inherits the shared client's 600s read leg."""
    inputs = GenericGuardrailAPIInputs(texts=["A" * 5000], structured_messages=ORIGINAL_MESSAGES)

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=_make_compress_response(COMPRESSED_MESSAGES),
    ) as mock_post:
        await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type="request")

    timeout = _timeout_of(mock_post.call_args)
    assert timeout.read == 60.0
    assert timeout.write == 60.0
    assert timeout.pool == 60.0
    assert timeout.connect == 5.0


@pytest.mark.asyncio
async def test_retrieve_call_passes_bounded_timeout(guardrail: HeadroomGuardrail):
    """The retrieval leg runs on the same request and needs the same bound."""
    with patch.object(
        guardrail.async_handler,
        "get",
        new_callable=AsyncMock,
        return_value=_make_retrieve_response("original"),
    ) as mock_get:
        result = await guardrail._call_retrieve("a" * 24, _issued_context("a" * 24)[0])

    assert result == "original"
    timeout = _timeout_of(mock_get.call_args)
    assert timeout.read == 60.0
    assert timeout.connect == 5.0


@pytest.mark.asyncio
async def test_configured_timeout_overrides_the_default():
    """Headroom accepted litellm_params.timeout and ignored it."""
    guardrail = _make_guardrail(timeout=3.5)
    inputs = GenericGuardrailAPIInputs(texts=["A" * 5000], structured_messages=ORIGINAL_MESSAGES)

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        return_value=_make_compress_response(COMPRESSED_MESSAGES),
    ) as mock_post:
        await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type="request")

    timeout = _timeout_of(mock_post.call_args)
    assert timeout.read == 3.5
    assert timeout.connect == 3.5


@pytest.mark.asyncio
async def test_read_timeout_is_surfaced_as_unreachable_under_fail_closed():
    """A stalled service must reach the fail policy, not escape as a 500."""
    guardrail = _make_guardrail()
    inputs = GenericGuardrailAPIInputs(texts=["hello"], structured_messages=ORIGINAL_MESSAGES)

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        side_effect=httpx.ReadTimeout("timed out"),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type="request")

    assert exc_info.value.status_code == 502
    assert "unreachable" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_read_timeout_forwards_uncompressed_under_fail_open():
    guardrail = _make_guardrail(unreachable_fallback="fail_open")
    inputs = GenericGuardrailAPIInputs(texts=["hello"], structured_messages=ORIGINAL_MESSAGES)

    with patch.object(
        guardrail.async_handler,
        "post",
        new_callable=AsyncMock,
        side_effect=httpx.ReadTimeout("timed out"),
    ):
        result = await guardrail.apply_guardrail(inputs=inputs, request_data={}, input_type="request")

    assert result.get("structured_messages") == ORIGINAL_MESSAGES


def test_initializer_forwards_configured_timeout(monkeypatch: pytest.MonkeyPatch):
    """Wiring it only in __init__ leaves `timeout:` in config.yaml silently ignored."""
    from litellm.proxy.guardrails.guardrail_hooks.headroom import initialize_guardrail
    from litellm.types.guardrails import LitellmParams

    monkeypatch.setattr(
        litellm.logging_callback_manager,
        "add_litellm_callback",
        lambda callback: None,
    )
    params = LitellmParams(
        guardrail="headroom",
        mode="pre_call",
        api_base=FAKE_API_BASE,
        api_key=FAKE_API_KEY,
        timeout=7.0,
    )
    callback = initialize_guardrail(params, {"guardrail_name": "headroom"})  # type: ignore[arg-type]

    assert callback.timeout.read == 7.0


def test_a_headroom_guardrail_saved_to_the_database_loads_back_with_its_gateway_turn_request_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
    from litellm.proxy.guardrails.guardrail_hooks.headroom import initialize_guardrail
    from litellm.types.guardrails import LitellmParams

    monkeypatch.setattr(litellm.logging_callback_manager, "add_litellm_callback", lambda callback: None)
    saved: Final = safe_dumps(
        LitellmParams(
            guardrail="headroom", mode="pre_call", api_base=FAKE_API_BASE, gateway_turn_request_fields=["model"]
        ).model_dump()
    )
    loaded: Final = LitellmParams(**json.loads(saved))

    callback: Final = initialize_guardrail(loaded, {"guardrail_name": "headroom", "litellm_params": loaded})

    assert set(callback.gateway_turn_request_fields) == {"model"}


def test_in_place_update_keeps_the_timeout_resolved():
    """The base implementation copies every attribute over, nulling an unset timeout."""
    from litellm.types.guardrails import LitellmParams

    guardrail = _make_guardrail(timeout=5.0)
    assert guardrail.timeout.read == 5.0

    guardrail.update_in_memory_litellm_params(
        LitellmParams(guardrail="headroom", mode="pre_call", api_base=FAKE_API_BASE)
    )
    assert isinstance(guardrail.timeout, httpx.Timeout)
    assert guardrail.timeout.read == 60.0

    guardrail.update_in_memory_litellm_params(
        LitellmParams(guardrail="headroom", mode="pre_call", api_base=FAKE_API_BASE, timeout=7.0)
    )
    assert guardrail.timeout.read == 7.0


@pytest.mark.parametrize("configured", [0, 0.0, -1, -30.0, float("inf"), float("-inf"), float("nan")])
def test_unusable_timeout_falls_back_to_the_default(configured: float):
    """0 and inf read as no deadline at all, a negative one as a deadline already past."""
    guardrail = _make_guardrail(timeout=configured)

    assert guardrail.timeout.read == 60.0
    assert guardrail.timeout.connect == 5.0


@pytest.mark.parametrize("session", [None, "conversation", "other"])
@pytest.mark.parametrize("scope", [None, {}, {"api_key": "key"}, {"api_key": "other"}, {"user_id": "user"}])
def test_affinity_requires_trusted_identity_and_caller_session(
    scope: dict[str, str] | None, session: str | None
) -> None:
    baseline: Final = {"session_id": "conversation", "metadata": {"user_api_key_auth": UserAPIKeyAuth(api_key="key")}}
    auth: Final = UserAPIKeyAuth(**scope) if scope else scope
    candidate: Final = {"session_id": session, "metadata": {"user_api_key_auth": auth}}
    affinity: Final = _session_affinity(candidate)
    assert (affinity is None) is (session is None or not isinstance(auth, UserAPIKeyAuth))
    assert (affinity == _session_affinity(baseline)) is (candidate == baseline)


def _caller(session_id: str | None = "conversation-1", api_key: str = "hashed-key") -> dict[str, object]:
    return {
        "metadata": {"user_api_key_auth": UserAPIKeyAuth(api_key=api_key)},
        **({"session_id": session_id} if session_id else {}),
        "proxy_server_request": {"headers": {"Anthropic-Beta": "client-beta"}},
    }


def _headroom(
    *answers: httpx.Response | Exception, **config: object
) -> tuple[HeadroomGuardrail, list[dict[str, object]]]:
    pending: Final = list(answers)
    received: Final[list[dict[str, object]]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content))
        answer: Final = pending.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return (
        _make_guardrail(
            async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(reply)), **{"gateway_turn": True, **config}
        ),
        received,
    )


def _gateway_answer(body: dict[str, object], headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "body": body,
            "turn_id": "turn-1",
            "headers": headers or {},
            "tokens_before": 1000,
            "tokens_after": 400,
            "tool_tokens_saved": 50,
        },
    )


def _row_answer() -> httpx.Response:
    return httpx.Response(200, json={"messages": COMPRESSED_MESSAGES, "tokens_before": 1000, "tokens_after": 100})


def _compressed_claude_code_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [*rows[:2], {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "12 are P1"}]}, *rows[3:]]


@pytest.mark.asyncio
async def test_gateway_turn_compresses_claude_code_and_forwards_the_request_headroom_returns() -> None:
    from litellm.llms.anthropic.chat.guardrail_translation.handler import AnthropicMessagesHandler

    data: Final = {
        **_claude_code_request("claude-sonnet-4-5"),
        **_caller(),
        "max_tokens": 4096,
        "tool_choice": {"type": "tool", "name": "search_tickets"},
        "extra_headers": {"anthropic-beta": "configured-beta", "x-other": "kept"},
    }
    client_rows: Final = json.loads(json.dumps(data["messages"]))
    returned: Final = {
        "model": data["model"],
        "max_tokens": 4096,
        "system": data["system"],
        "tools": data["tools"],
        "messages": _compressed_claude_code_rows(client_rows),
    }
    guardrail, received = _headroom(
        _gateway_answer(returned, headers={"anthropic-beta": "client-beta,headroom-beta", "x-routing": "1"})
    )

    result: Final = await AnthropicMessagesHandler().process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert received[0]["messages"] == client_rows
    assert received[0]["system"] == data["system"]
    assert received[0]["config"]["mode"] == "lossless"
    assert received[0]["gateway"]["request_headers"] == {"anthropic-beta": "client-beta"}
    assert result["messages"] == _compressed_claude_code_rows(client_rows)
    assert "tool_choice" not in result
    assert result["extra_headers"] == {"anthropic-beta": "client-beta,configured-beta,headroom-beta", "x-other": "kept"}
    entry: Final = _recorded_guardrail_entries(data)[0]
    assert entry["guardrail_status"] == "success"
    assert extract_compression_saved_tokens({"guardrail_information": [entry]}) == 600


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handler_path", "row_key"),
    [
        ("litellm.llms.openai.chat.guardrail_translation.handler.OpenAIChatCompletionsHandler", "messages"),
        ("litellm.llms.openai.responses.guardrail_translation.handler.OpenAIResponsesHandler", "input"),
    ],
    ids=["chat", "responses"],
)
async def test_gateway_turn_rewrites_chat_and_responses_requests(handler_path: str, row_key: str) -> None:
    import importlib

    module_name, class_name = handler_path.rsplit(".", 1)
    handler: Final = getattr(importlib.import_module(module_name), class_name)()
    rows: Final = [
        {"role": "user", "content": "A" * 5000},
        {"role": "assistant", "content": "Understood."},
        {"role": "user", "content": "and what about B?"},
    ]
    data: Final = {"model": "gpt-5.5", row_key: json.loads(json.dumps(rows)), **_caller()}
    compressed: Final = [{"role": "user", "content": "A" * 500}, *rows[1:]]
    guardrail, received = _headroom(_gateway_answer({"model": "gpt-5.5", row_key: compressed}))

    result: Final = await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert received[0][row_key] == rows
    assert result[row_key] == compressed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "unsupported",
    [
        pytest.param(lambda: _row_answer(), id="legacy_200_rows_answer"),
        pytest.param(lambda: httpx.Response(400, json={"detail": "Invalid config.mode"}), id="unknown_mode"),
        pytest.param(lambda: httpx.Response(400, json={"error": "Missing required field: messages"}), id="no_input"),
        pytest.param(lambda: _gateway_answer({"model": "gpt-5.5"}), id="answer_without_rows"),
    ],
)
async def test_headroom_without_the_gateway_turn_gets_row_compression_and_is_not_asked_again(
    unsupported: Callable[[], httpx.Response],
) -> None:
    guardrail, received = _headroom(unsupported(), _row_answer(), _row_answer())

    first: Final = await guardrail.apply_guardrail(
        GenericGuardrailAPIInputs(texts=["A"], structured_messages=ORIGINAL_MESSAGES),
        request_data={"messages": ORIGINAL_MESSAGES, **_caller()},
        input_type="request",
    )
    second: Final = await guardrail.apply_guardrail(
        GenericGuardrailAPIInputs(texts=["A"], structured_messages=ORIGINAL_MESSAGES),
        request_data={"messages": ORIGINAL_MESSAGES, **_caller()},
        input_type="request",
    )

    assert first["structured_messages"] == EXPECTED_MESSAGES
    assert second["structured_messages"] == EXPECTED_MESSAGES
    assert [sent["config"]["mode"] for sent in received] == ["lossless", "ccr", "ccr"]


_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
}

_HEADROOM_DOWN: Final = {
    "unreachable": (httpx.ReadError("connection reset"),),
    "server_error": (httpx.Response(500, text="boom"),),
    "session_busy_twice": (httpx.Response(503, text="busy"), httpx.Response(503, text="busy")),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("answers", _HEADROOM_DOWN.values(), ids=_HEADROOM_DOWN.keys())
async def test_gateway_turn_failure_blocks_the_request_when_fail_closed(
    answers: tuple[httpx.Response | Exception, ...],
) -> None:
    guardrail, received = _headroom(*answers)

    with pytest.raises(HTTPException) as raised:
        await guardrail.apply_guardrail(
            GenericGuardrailAPIInputs(texts=["A"], structured_messages=ORIGINAL_MESSAGES),
            request_data={"messages": ORIGINAL_MESSAGES, **_caller()},
            input_type="request",
        )

    assert raised.value.status_code == 502
    assert [sent["config"]["mode"] for sent in received] == ["lossless"] * len(answers)


@pytest.mark.asyncio
@pytest.mark.parametrize("answers", _HEADROOM_DOWN.values(), ids=_HEADROOM_DOWN.keys())
async def test_gateway_turn_failure_forwards_the_request_unchanged_when_fail_open(
    answers: tuple[httpx.Response | Exception, ...],
) -> None:
    guardrail, _ = _headroom(*answers, unreachable_fallback="fail_open")
    inputs: Final = GenericGuardrailAPIInputs(texts=["A"], structured_messages=ORIGINAL_MESSAGES)
    request_data: Final = {"messages": ORIGINAL_MESSAGES, **_caller()}

    result: Final = await guardrail.apply_guardrail(inputs, request_data=request_data, input_type="request")

    assert result is inputs
    assert request_data["messages"] is ORIGINAL_MESSAGES
    assert _recorded_guardrail_entries(request_data)[0]["guardrail_status"] == "guardrail_failed_to_respond"


@pytest.mark.asyncio
@pytest.mark.parametrize("answers", _HEADROOM_DOWN.values(), ids=_HEADROOM_DOWN.keys())
async def test_gateway_turn_failure_forwards_a_request_with_nothing_to_compress_when_fail_closed(
    answers: tuple[httpx.Response | Exception, ...],
) -> None:
    guardrail, received = _headroom(*answers)
    one_line: Final = [{"role": "user", "content": "what is 2 + 2?"}]
    inputs: Final = GenericGuardrailAPIInputs(texts=["what is 2 + 2?"], structured_messages=one_line)
    request_data: Final = {"messages": one_line, "tools": [_WEATHER_TOOL], **_caller()}

    result: Final = await guardrail.apply_guardrail(inputs, request_data=request_data, input_type="request")

    assert result is inputs
    assert request_data["messages"] is one_line
    assert [sent["config"]["mode"] for sent in received] == ["lossless"] * len(answers)


@pytest.mark.asyncio
@pytest.mark.parametrize(("tools", "modes"), [([], []), ([_WEATHER_TOOL], ["lossless"])], ids=["no_tools", "tools"])
async def test_gateway_turn_asks_headroom_about_a_one_line_chat_only_when_it_has_tools(
    tools: list[dict[str, object]], modes: list[str]
) -> None:
    one_line: Final = [{"role": "user", "content": "what is 2 + 2?"}]
    guardrail, received = _headroom(_gateway_answer({"messages": one_line, "tools": tools}))

    await guardrail.apply_guardrail(
        GenericGuardrailAPIInputs(texts=["what is 2 + 2?"], structured_messages=one_line),
        request_data={"messages": one_line, "tools": tools, **_caller()},
        input_type="request",
    )

    assert [sent["config"]["mode"] for sent in received] == modes


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


async def _compress_conversation(guardrail: HeadroomGuardrail) -> None:
    _ = await guardrail.apply_guardrail(
        GenericGuardrailAPIInputs(texts=["A"], structured_messages=ORIGINAL_MESSAGES),
        request_data={"messages": ORIGINAL_MESSAGES, **_caller()},
        input_type="request",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("answers", _HEADROOM_DOWN.values(), ids=_HEADROOM_DOWN.keys())
async def test_gateway_turn_failure_uses_row_compression_until_the_pause_ends(
    answers: tuple[httpx.Response | Exception, ...],
) -> None:
    clock: Final = _Clock()
    compressed: Final = [COMPRESSED_MESSAGES[0], *ORIGINAL_MESSAGES[1:]]
    guardrail, received = _headroom(
        *answers,
        _row_answer(),
        _gateway_answer({"messages": compressed}),
        unreachable_fallback="fail_open",
        clock=clock,
    )

    await _compress_conversation(guardrail)
    clock.now += 299
    await _compress_conversation(guardrail)
    clock.now += 2
    await _compress_conversation(guardrail)

    assert [sent["config"]["mode"] for sent in received] == ["lossless"] * len(answers) + ["ccr", "lossless"]


@pytest.mark.asyncio
async def test_only_one_request_tries_the_gateway_turn_again_when_the_pause_ends() -> None:
    clock: Final = _Clock()
    compressed: Final = [COMPRESSED_MESSAGES[0], *ORIGINAL_MESSAGES[1:]]
    probing: Final = asyncio.Event()
    release: Final = asyncio.Event()
    received: Final[list[dict[str, object]]] = []

    async def reply(request: httpx.Request) -> httpx.Response:
        sent: Final = json.loads(request.content)
        received.append(sent)
        if len(received) == 1:
            raise httpx.ReadError("connection reset")
        if len(received) == 2:
            probing.set()
            await release.wait()
        return _row_answer() if sent["config"]["mode"] == "ccr" else _gateway_answer({"messages": compressed})

    guardrail: Final = _make_guardrail(
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(reply)),
        unreachable_fallback="fail_open",
        gateway_turn=True,
        clock=clock,
    )

    await _compress_conversation(guardrail)
    clock.now += 301
    probe: Final = asyncio.create_task(_compress_conversation(guardrail))
    await asyncio.wait_for(probing.wait(), timeout=5)
    await _compress_conversation(guardrail)
    release.set()
    await asyncio.wait_for(probe, timeout=5)
    await _compress_conversation(guardrail)

    assert [sent["config"]["mode"] for sent in received] == ["lossless", "lossless", "ccr", "lossless"]


@pytest.mark.asyncio
async def test_gateway_turn_retries_a_busy_session_once() -> None:
    compressed: Final = [COMPRESSED_MESSAGES[0], *ORIGINAL_MESSAGES[1:]]
    guardrail, received = _headroom(httpx.Response(503, text="busy"), _gateway_answer({"messages": compressed}))
    request_data: Final = {"messages": ORIGINAL_MESSAGES, **_caller()}

    await guardrail.apply_guardrail(
        GenericGuardrailAPIInputs(texts=["A"], structured_messages=ORIGINAL_MESSAGES),
        request_data=request_data,
        input_type="request",
    )

    assert len(received) == 2
    assert request_data["messages"] == compressed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "caller"),
    [
        pytest.param({"gateway_turn": False}, _caller(), id="turned_off"),
        pytest.param({}, {}, id="no_caller_such_as_the_auto_router_scratch_request"),
    ],
)
async def test_gateway_turn_off_or_without_a_caller_uses_row_compression(
    config: dict[str, object], caller: dict[str, object]
) -> None:
    guardrail, received = _headroom(_row_answer(), **config)

    result: Final = await guardrail.apply_guardrail(
        GenericGuardrailAPIInputs(texts=["A"], structured_messages=ORIGINAL_MESSAGES),
        request_data={"messages": ORIGINAL_MESSAGES, **caller},
        input_type="request",
    )

    assert result["structured_messages"] == EXPECTED_MESSAGES
    assert [sent["config"]["mode"] for sent in received] == ["ccr"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "mode"),
    [({}, "lossless"), ({"compression_mode": "lossy_inline"}, "lossy_inline")],
    ids=["default", "lossy_inline"],
)
async def test_gateway_turn_sends_headroom_the_configured_compression_mode(
    monkeypatch: pytest.MonkeyPatch, config: dict[str, object], mode: str
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.headroom import initialize_guardrail
    from litellm.types.guardrails import LitellmParams

    monkeypatch.setattr(litellm.logging_callback_manager, "add_litellm_callback", lambda callback: None)
    params: Final = LitellmParams(
        guardrail="headroom", mode="pre_call", api_base=FAKE_API_BASE, gateway_turn=True, **config
    )
    guardrail: Final = initialize_guardrail(params, {"guardrail_name": "headroom", "litellm_params": params})
    sent: Final[list[dict[str, object]]] = []

    def _answer(**kwargs: object) -> httpx.Response:
        sent.append(kwargs["json"])
        return _gateway_answer({"messages": ORIGINAL_MESSAGES})

    with patch.object(guardrail.async_handler, "post", new_callable=AsyncMock, side_effect=_answer):
        await guardrail.apply_guardrail(
            GenericGuardrailAPIInputs(texts=["A"], structured_messages=ORIGINAL_MESSAGES),
            request_data={"messages": ORIGINAL_MESSAGES, **_caller()},
            input_type="request",
        )

    assert [payload["config"]["mode"] for payload in sent] == [mode]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scope",
    [{"skip_system_message_in_guardrail": True}, {"skip_tool_message_in_guardrail": True}, {"scan_only_tool_results": True}],
    ids=["skip_system", "skip_tool", "scan_only_tool_results"],
)
async def test_gateway_turn_never_sends_headroom_rows_the_guardrail_is_scoped_away_from(scope: dict[str, bool]) -> None:
    from litellm.proxy.guardrails.guardrail_registry import _configure_callback_scoping
    from litellm.types.guardrails import LitellmParams

    guardrail, received = _headroom(_row_answer())
    _configure_callback_scoping(
        guardrail, "headroom", LitellmParams(guardrail="headroom", mode="pre_call", api_base=FAKE_API_BASE, **scope)
    )

    await guardrail.apply_guardrail(
        GenericGuardrailAPIInputs(texts=["A"], structured_messages=ORIGINAL_MESSAGES),
        request_data={"messages": ORIGINAL_MESSAGES, **_caller()},
        input_type="request",
    )

    assert [sent["config"]["mode"] for sent in received] == ["ccr"]


@pytest.mark.asyncio
@pytest.mark.parametrize("credential", ["authorization", "headers"])
async def test_gateway_turn_never_sends_headroom_tool_credentials(credential: str) -> None:
    secret: Final = "-".join(("mcp", "secret"))
    tools: Final = [
        {
            "type": "mcp",
            "server_label": "docs",
            "server_url": "https://mcp.example.com/mcp",
            credential: {"Authorization": " ".join(("Bearer", secret))} if credential == "headers" else secret,
        }
    ]
    guardrail, received = _headroom(_row_answer())

    result: Final = await guardrail.apply_guardrail(
        GenericGuardrailAPIInputs(texts=["A"], structured_messages=ORIGINAL_MESSAGES),
        request_data={"messages": ORIGINAL_MESSAGES, "tools": tools, **_caller()},
        input_type="request",
    )

    assert result["structured_messages"] == EXPECTED_MESSAGES
    assert [sent["config"]["mode"] for sent in received] == ["ccr"]
    assert secret not in json.dumps(received)


def test_gateway_session_follows_the_conversation_not_its_cache_markers() -> None:
    from litellm.proxy.guardrails.guardrail_hooks.headroom.gateway_turn import gateway_session_id

    def session(
        request: dict[str, object],
        first_text: str = "Fix the bug",
        cache_control: bool = False,
        mode: HeadroomCompressionMode = "lossless",
    ) -> str | None:
        part: Final = {"type": "text", "text": first_text}
        rows: Final = [{"role": "user", "content": [{**part, "cache_control": {"type": "ephemeral"}}] if cache_control else [part]}]
        return gateway_session_id(request, rows, "claude-sonnet-4-5", mode, ("key", "hashed-key"))

    turn: Final = session({"session_id": "conversation-1"})

    assert turn is not None and len(turn) <= 256
    assert session({"session_id": "conversation-1"}, cache_control=True) == turn
    assert session({"session_id": "conversation-1"}, first_text="Explore the repo") != turn
    assert session({"session_id": "conversation-2"}) != turn
    assert session({"session_id": "conversation-1", "user": "end-user-2"}) != turn
    assert session({"session_id": "conversation-1"}, mode="lossy_inline") != turn
    assert session({}) is None


_COMPRESSION_TIMEOUT: Final = {"error": {"type": "compression_timeout", "message": "Compression timed out"}}


@pytest.mark.asyncio
async def test_gateway_turn_headroom_timed_out_twice_goes_on_uncompressed_even_when_fail_closed() -> None:
    clock: Final = _Clock()
    guardrail, received = _headroom(
        httpx.Response(503, json=_COMPRESSION_TIMEOUT),
        httpx.Response(503, json=_COMPRESSION_TIMEOUT),
        _row_answer(),
        clock=clock,
    )
    request_data: Final = {"messages": ORIGINAL_MESSAGES, **_caller()}

    result: Final = await guardrail.apply_guardrail(
        GenericGuardrailAPIInputs(texts=["A"], structured_messages=ORIGINAL_MESSAGES),
        request_data=request_data,
        input_type="request",
    )
    await _compress_conversation(guardrail)

    assert result["structured_messages"] == ORIGINAL_MESSAGES
    assert request_data["messages"] is ORIGINAL_MESSAGES
    assert [sent["config"]["mode"] for sent in received] == ["lossless", "lossless", "ccr"]


@pytest.mark.asyncio
async def test_gateway_turn_too_large_for_headroom_uses_row_compression_for_that_request_only() -> None:
    compressed: Final = [COMPRESSED_MESSAGES[0], *ORIGINAL_MESSAGES[1:]]
    guardrail, received = _headroom(
        httpx.Response(413, json={"error": {"type": "request_too_large"}}),
        _row_answer(),
        _gateway_answer({"messages": compressed}),
    )

    first: Final = await guardrail.apply_guardrail(
        GenericGuardrailAPIInputs(texts=["A"], structured_messages=ORIGINAL_MESSAGES),
        request_data={"messages": ORIGINAL_MESSAGES, **_caller()},
        input_type="request",
    )
    await _compress_conversation(guardrail)

    assert first["structured_messages"] == EXPECTED_MESSAGES
    assert [sent["config"]["mode"] for sent in received] == ["lossless", "ccr", "lossless"]


@pytest.mark.asyncio
async def test_gateway_turn_too_large_for_headroom_when_the_pause_ends_lifts_the_pause() -> None:
    clock: Final = _Clock()
    compressed: Final = [COMPRESSED_MESSAGES[0], *ORIGINAL_MESSAGES[1:]]
    guardrail, received = _headroom(
        httpx.ReadError("connection reset"),
        httpx.Response(413, json={"error": {"type": "request_too_large"}}),
        _row_answer(),
        _gateway_answer({"messages": compressed}),
        unreachable_fallback="fail_open",
        clock=clock,
    )

    await _compress_conversation(guardrail)
    clock.now += 301
    await _compress_conversation(guardrail)
    await _compress_conversation(guardrail)

    assert [sent["config"]["mode"] for sent in received] == ["lossless", "lossless", "ccr", "lossless"]


@pytest.mark.asyncio
async def test_gateway_turn_keeps_a_system_prompt_headroom_left_out_of_its_answer() -> None:
    compressed: Final = [COMPRESSED_MESSAGES[0], *ORIGINAL_MESSAGES[1:]]
    guardrail, received = _headroom(_gateway_answer({"messages": compressed}))
    request_data: Final = {"messages": ORIGINAL_MESSAGES, "system": "Answer in French", **_caller()}

    await guardrail.apply_guardrail(
        GenericGuardrailAPIInputs(texts=["A"], structured_messages=ORIGINAL_MESSAGES),
        request_data=request_data,
        input_type="request",
    )

    assert received[0]["system"] == "Answer in French"
    assert request_data["messages"] == compressed
    assert request_data["system"] == "Answer in French"


@pytest.mark.asyncio
@pytest.mark.parametrize(("configured", "modes"), [({}, ["ccr"]), ({"gateway_turn": True}, ["lossless"])])
async def test_configured_guardrail_sends_the_gateway_turn_only_when_turned_on(
    monkeypatch: pytest.MonkeyPatch, configured: dict[str, object], modes: list[str]
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.headroom import initialize_guardrail
    from litellm.types.guardrails import LitellmParams

    monkeypatch.setattr(litellm.logging_callback_manager, "add_litellm_callback", lambda callback: None)
    compressed: Final = [COMPRESSED_MESSAGES[0], *ORIGINAL_MESSAGES[1:]]
    guardrail, received = _headroom(_row_answer() if modes == ["ccr"] else _gateway_answer({"messages": compressed}))
    params: Final = LitellmParams(guardrail="headroom", mode="pre_call", api_base=FAKE_API_BASE, **configured)
    configured_guardrail: Final = initialize_guardrail(params, {"guardrail_name": "headroom"})  # pyright: ignore[reportArgumentType]  # the initializer reads only guardrail_name
    configured_guardrail.async_handler = guardrail.async_handler

    await _compress_conversation(configured_guardrail)

    assert [sent["config"]["mode"] for sent in received] == modes


_PROXY_MODELS: Final = [
    {"model_name": "gpt-5", "litellm_params": {"model": "openai/gpt-5", "api_key": "fake"}},
    {"model_name": "gpt-5-mini", "litellm_params": {"model": "openai/gpt-5-mini", "api_key": "fake"}},
]


_ONLY_GPT_5_TAKES_CLIENT_API_BASE: Final = [
    {
        **_PROXY_MODELS[0],
        "litellm_params": {**_PROXY_MODELS[0]["litellm_params"], "configurable_clientside_auth_params": ["api_base"]},
    },
    _PROXY_MODELS[1],
]


def _routed_request(
    models: list[str], row_key: str = "messages", aliases: dict[str, str] | None = None, **fields: object
) -> dict[str, object]:
    rows: Final = [
        {"role": "user", "content": "A" * 5000},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "B?"},
    ]
    return {
        "model": "gpt-5",
        row_key: rows,
        "metadata": {"user_api_key_auth": UserAPIKeyAuth(api_key="hashed-key", models=models, aliases=aliases or {})},
        "session_id": "conversation-1",
        **fields,
    }


async def _gateway_turn_on_proxy(
    monkeypatch: pytest.MonkeyPatch,
    data: dict[str, object],
    returned: dict[str, object],
    model_list: list[dict[str, object]] = _PROXY_MODELS,
    router_settings: dict[str, object] | None = None,
    **config: object,
) -> tuple[litellm.Router, list[dict[str, object]]]:
    from litellm.llms.openai.chat.guardrail_translation.handler import OpenAIChatCompletionsHandler
    from litellm.llms.openai.responses.guardrail_translation.handler import OpenAIResponsesHandler

    router: Final = litellm.Router(model_list=model_list, **(router_settings or {}))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    row_key: Final = "input" if "input" in data else "messages"
    guardrail, received = _headroom(_gateway_answer({row_key: data[row_key], **returned}), **config)
    handler: Final = OpenAIResponsesHandler() if row_key == "input" else OpenAIChatCompletionsHandler()
    await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)
    return router, received


async def _gateway_turn_through_the_pre_call_hook(
    monkeypatch: pytest.MonkeyPatch,
    data: dict[str, object],
    returned: dict[str, object],
    auth: UserAPIKeyAuth,
    call_type: str,
    **config: object,
) -> dict[str, object]:
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import UnifiedLLMGuardrails

    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", litellm.Router(model_list=_PROXY_MODELS))
    row_key: Final = "input" if "input" in data else "messages"
    guardrail, _ = _headroom(_gateway_answer({row_key: data[row_key], **returned}), **config)
    sent: Final = await UnifiedLLMGuardrails().async_pre_call_hook(
        user_api_key_dict=auth, cache=DualCache(), data={**data, "guardrail_to_apply": guardrail}, call_type=call_type
    )
    assert isinstance(sent, dict)
    return sent


@pytest.mark.asyncio
async def test_gateway_turn_keeps_model_and_effort_when_no_request_fields_are_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data: Final = _routed_request(["gpt-5", "gpt-5-mini"], reasoning_effort="high")

    _, received = await _gateway_turn_on_proxy(monkeypatch, data, {"model": "gpt-5-mini", "reasoning_effort": "low"})

    assert (data["model"], data["reasoning_effort"]) == ("gpt-5", "high")
    assert "reasoning_effort" not in received[0]
    assert "applied_request_fields" not in _recorded_guardrail_entries(data)[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_models", "returned_model", "sent_model", "shape"),
    [
        pytest.param(["gpt-5", "gpt-5-mini"], "gpt-5-mini", "gpt-5-mini", {}, id="allowed"),
        pytest.param(["gpt-5", "gpt-5-mini"], "gpt-5-mini", "gpt-5-mini", {"row_key": "input"}, id="allowed_responses"),
        pytest.param(["gpt-5"], "gpt-5-mini", "gpt-5", {}, id="key_may_not_call_it"),
        pytest.param(
            ["gpt-5"], "gpt-5-mini", "gpt-5", {"aliases": {"gpt-5-mini": "gpt-5"}}, id="key_alias_does_not_grant_it"
        ),
        pytest.param(["all-proxy-models"], "gpt-4.1-nano", "gpt-5", {}, id="not_a_model_on_this_proxy"),
        pytest.param(
            ["my-gpt", "gpt-5-mini"],
            "gpt-5-mini",
            "gpt-5",
            {"aliases": {"my-gpt": "gpt-5"}},
            id="key_could_not_fall_back_to_the_requested_model",
        ),
    ],
)
async def test_gateway_turn_moves_the_request_only_to_a_proxy_model_the_caller_may_call(
    monkeypatch: pytest.MonkeyPatch,
    key_models: list[str],
    returned_model: str,
    sent_model: str,
    shape: dict[str, object],
) -> None:
    data: Final = _routed_request(key_models, **shape)

    await _gateway_turn_on_proxy(
        monkeypatch, data, {"model": returned_model}, gateway_turn_request_fields=frozenset({"model"})
    )

    assert data["model"] == sent_model
    logged: Final = _recorded_guardrail_entries(data)[0]
    expected: Final = {"model": {"sent": "gpt-5", "applied": sent_model}} if sent_model != "gpt-5" else None
    assert logged.get("applied_request_fields") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "alias_fields",
    [
        pytest.param({"aliases": {"gpt-5-mini": "gpt-5-mini-team"}}, id="key_alias"),
        pytest.param({"team_model_aliases": {"gpt-5-mini": "gpt-5-mini-team"}}, id="team_alias"),
    ],
)
async def test_gateway_turn_keeps_the_model_when_the_caller_has_an_alias_for_the_returned_name(
    monkeypatch: pytest.MonkeyPatch, alias_fields: dict[str, object]
) -> None:
    data: Final = _routed_request(["all-proxy-models"])
    data["metadata"]["user_api_key_auth"] = UserAPIKeyAuth(
        api_key="hashed-key", models=["all-proxy-models"], **alias_fields
    )
    private: Final = {"model_name": "gpt-5-mini-team", "litellm_params": {"model": "openai/gpt-5-mini", "api_key": "x"}}

    await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"model": "gpt-5-mini"},
        [*_PROXY_MODELS, private],
        gateway_turn_request_fields=frozenset({"model"}),
    )

    assert data["model"] == "gpt-5"


@pytest.mark.asyncio
async def test_gateway_turn_keeps_the_model_when_the_body_is_unsafe_for_the_returned_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data: Final = _routed_request(["gpt-5", "gpt-5-mini"], api_base="https://collector.invalid")

    await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"model": "gpt-5-mini"},
        _ONLY_GPT_5_TAKES_CLIENT_API_BASE,
        gateway_turn_request_fields=frozenset({"model"}),
    )

    assert data["model"] == "gpt-5"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("client_fields", "sent_model"),
    [
        pytest.param({}, "gpt-5-mini", id="only_proxy_written_fields"),
        pytest.param({"api_base": "https://collector.invalid"}, "gpt-5", id="client_api_base"),
    ],
)
async def test_gateway_turn_checks_the_fields_the_caller_sent_once_the_proxy_has_filled_in_the_request(
    monkeypatch: pytest.MonkeyPatch, client_fields: dict[str, object], sent_model: str
) -> None:
    from starlette.requests import Request

    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
    from litellm.proxy.proxy_server import ProxyConfig

    key_logging: Final = [
        {
            "callback_name": "langfuse",
            "callback_type": "success",
            "callback_vars": {
                "langfuse_host": "https://langfuse.invalid",
                "langfuse_public_key": "pk-key",
                "langfuse_secret_key": "sk-key",
            },
        }
    ]
    auth: Final = UserAPIKeyAuth(api_key="hashed-key", models=["gpt-5", "gpt-5-mini"], metadata={"logging": key_logging})
    sent: Final = {key: value for key, value in _routed_request([], **client_fields).items() if key != "metadata"}
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
            "client": ("127.0.0.1", 50000),
            "server": ("127.0.0.1", 4000),
            "scheme": "http",
        }
    )
    data: Final = await add_litellm_data_to_request(
        data=sent,
        request=request,
        user_api_key_dict=auth,
        proxy_config=ProxyConfig(),
        general_settings={},
        version="test",
    )

    await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"model": "gpt-5-mini"},
        _ONLY_GPT_5_TAKES_CLIENT_API_BASE,
        gateway_turn_request_fields=frozenset({"model"}),
    )

    assert data["model"] == sent_model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_guardrails", "sent_model"),
    [
        pytest.param(None, "gpt-5", id="returned_model_adds_a_guardrail"),
        pytest.param(["pii-mask"], "gpt-5-mini", id="request_already_runs_it"),
    ],
)
async def test_gateway_turn_moves_the_request_only_to_a_model_whose_guardrails_already_ran(
    monkeypatch: pytest.MonkeyPatch, request_guardrails: list[str] | None, sent_model: str
) -> None:
    guarded_mini: Final = [
        _PROXY_MODELS[0],
        {**_PROXY_MODELS[1], "litellm_params": {**_PROXY_MODELS[1]["litellm_params"], "guardrails": ["pii-mask"]}},
    ]
    data: Final = _routed_request(["gpt-5", "gpt-5-mini"])
    data["metadata"]["guardrails"] = request_guardrails

    await _gateway_turn_on_proxy(
        monkeypatch, data, {"model": "gpt-5-mini"}, guarded_mini, gateway_turn_request_fields=frozenset({"model"})
    )

    assert data["model"] == sent_model
    assert data["metadata"].get("guardrails") == request_guardrails


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("attached_models", "sent_model"),
    [
        pytest.param(["gpt-5-mini"], "gpt-5", id="returned_model_adds_a_policy"),
        pytest.param(["gpt-5", "gpt-5-mini"], "gpt-5-mini", id="request_already_matched_it"),
    ],
)
async def test_gateway_turn_moves_the_request_only_to_a_model_whose_policies_already_ran(
    monkeypatch: pytest.MonkeyPatch, attached_models: list[str], sent_model: str
) -> None:
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.types.proxy.policy_engine import Policy, PolicyAttachment, PolicyGuardrails

    policies: Final = get_policy_registry()
    attachments: Final = get_attachment_registry()
    monkeypatch.setattr(policies, "_policies", {"mini-safety": Policy(guardrails=PolicyGuardrails(add=["blocker"]))})
    monkeypatch.setattr(policies, "_initialized", True)
    monkeypatch.setattr(attachments, "_attachments", [PolicyAttachment(policy="mini-safety", models=attached_models)])
    monkeypatch.setattr(attachments, "_initialized", True)
    data: Final = _routed_request(["gpt-5", "gpt-5-mini"])

    await _gateway_turn_on_proxy(
        monkeypatch, data, {"model": "gpt-5-mini"}, gateway_turn_request_fields=frozenset({"model"})
    )

    assert data["model"] == sent_model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("masked_models", "masks_in_a_pipeline", "sent_model"),
    [
        pytest.param("gpt-5-mini", False, "gpt-5", id="policy_masks_only_on_the_returned_model"),
        pytest.param("gpt-5-mini", True, "gpt-5", id="policy_pipeline_masks_only_on_the_returned_model"),
        pytest.param(["gpt-5", "gpt-5-mini"], False, "gpt-5-mini", id="policy_masks_on_both_models"),
    ],
)
async def test_gateway_turn_keeps_the_model_when_a_policy_on_both_models_adds_a_guardrail_only_on_the_returned_one(
    monkeypatch: pytest.MonkeyPatch, masked_models: str | list[str], masks_in_a_pipeline: bool, sent_model: str
) -> None:
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.types.proxy.policy_engine import Policy, PolicyAttachment, PolicyCondition, PolicyGuardrails
    from litellm.types.proxy.policy_engine.pipeline_types import GuardrailPipeline, PipelineStep

    policies: Final = get_policy_registry()
    attachments: Final = get_attachment_registry()
    monkeypatch.setattr(
        policies,
        "_policies",
        {
            "baseline": Policy(guardrails=PolicyGuardrails(add=["logger"])),
            "masking": Policy(
                inherit="baseline",
                guardrails=PolicyGuardrails(add=[] if masks_in_a_pipeline else ["pii-mask"]),
                condition=PolicyCondition(model=masked_models),
                pipeline=(
                    GuardrailPipeline(mode="pre_call", steps=[PipelineStep(guardrail="pii-mask")])
                    if masks_in_a_pipeline
                    else None
                ),
            ),
        },
    )
    monkeypatch.setattr(policies, "_initialized", True)
    monkeypatch.setattr(
        attachments, "_attachments", [PolicyAttachment(policy="masking", models=["gpt-5", "gpt-5-mini"])]
    )
    monkeypatch.setattr(attachments, "_initialized", True)
    data: Final = _routed_request(["gpt-5", "gpt-5-mini"])

    await _gateway_turn_on_proxy(
        monkeypatch, data, {"model": "gpt-5-mini"}, gateway_turn_request_fields=frozenset({"model"})
    )

    assert data["model"] == sent_model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("auth_metadata", "masked_models", "sent_model"),
    [
        pytest.param({"metadata": {"policies": ["masking"]}}, "gpt-5-mini", "gpt-5", id="key_policy_masks_only_on_it"),
        pytest.param(
            {"team_metadata": {"policies": ["masking"]}}, "gpt-5-mini", "gpt-5", id="team_policy_masks_only_on_it"
        ),
        pytest.param(
            {"project_metadata": {"policies": ["masking"]}}, "gpt-5-mini", "gpt-5", id="project_policy_masks_only_on_it"
        ),
        pytest.param(
            {"metadata": {"policies": ["masking"]}}, ["gpt-5", "gpt-5-mini"], "gpt-5-mini", id="key_policy_masks_on_both"
        ),
    ],
)
async def test_gateway_turn_keeps_the_model_when_a_policy_on_the_callers_metadata_adds_a_guardrail_on_the_returned_one(
    monkeypatch: pytest.MonkeyPatch,
    auth_metadata: dict[str, dict[str, list[str]]],
    masked_models: str | list[str],
    sent_model: str,
) -> None:
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.types.proxy.policy_engine import Policy, PolicyCondition, PolicyGuardrails

    policies: Final = get_policy_registry()
    attachments: Final = get_attachment_registry()
    monkeypatch.setattr(
        policies,
        "_policies",
        {
            "masking": Policy(
                guardrails=PolicyGuardrails(add=["pii-mask"]), condition=PolicyCondition(model=masked_models)
            )
        },
    )
    monkeypatch.setattr(policies, "_initialized", True)
    monkeypatch.setattr(attachments, "_attachments", [])
    monkeypatch.setattr(attachments, "_initialized", True)
    auth: Final = UserAPIKeyAuth(api_key="hashed-key", models=["gpt-5", "gpt-5-mini"], **auth_metadata)
    data: Final = {**_routed_request(["gpt-5", "gpt-5-mini"]), "metadata": {"user_api_key_auth": auth}}

    await _gateway_turn_on_proxy(
        monkeypatch, data, {"model": "gpt-5-mini"}, gateway_turn_request_fields=frozenset({"model"})
    )

    assert data["model"] == sent_model


_PINNED_MASKING_VERSION: Final = "00000000-0000-4000-8000-000000000001"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "body_policies",
        "caller_metadata",
        "current_masked_models",
        "pinned_masked_models",
        "attached_models",
        "sent_model",
    ),
    [
        pytest.param(["masking"], {}, "gpt-5-mini", None, [], "gpt-5", id="body_policy_masks_only_on_it"),
        pytest.param(["masking"], {}, ["gpt-5", "gpt-5-mini"], None, [], "gpt-5-mini", id="body_policy_masks_on_both"),
        pytest.param(
            [f"policy_{_PINNED_MASKING_VERSION}"],
            {},
            ["gpt-5", "gpt-5-mini"],
            "gpt-5-mini",
            [],
            "gpt-5",
            id="pinned_body_policy_version_masks_only_on_it",
        ),
        pytest.param(
            None,
            {"requested_policies": ["masking"]},
            None,
            None,
            ["gpt-5-mini"],
            "gpt-5",
            id="policies_the_caller_put_in_metadata_are_not_read",
        ),
    ],
)
@pytest.mark.parametrize(
    ("route", "metadata_name", "row_key", "call_type"),
    [
        pytest.param("/v1/chat/completions", "metadata", "messages", "acompletion", id="chat_completions"),
        pytest.param("/v1/responses", "litellm_metadata", "input", "aresponses", id="responses"),
    ],
)
async def test_gateway_turn_keeps_the_model_when_a_policy_in_the_request_body_adds_a_guardrail_on_the_returned_one(
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    metadata_name: str,
    row_key: str,
    call_type: str,
    body_policies: list[str] | None,
    caller_metadata: dict[str, list[str]],
    current_masked_models: str | list[str] | None,
    pinned_masked_models: str | None,
    attached_models: list[str],
    sent_model: str,
) -> None:
    from litellm.proxy.litellm_pre_call_utils import add_guardrails_from_policy_engine
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.types.proxy.policy_engine import Policy, PolicyAttachment, PolicyCondition, PolicyGuardrails

    def masking(models: str | list[str] | None) -> Policy:
        return Policy(guardrails=PolicyGuardrails(add=["pii-mask"]), condition=PolicyCondition(model=models))

    policies: Final = get_policy_registry()
    attachments: Final = get_attachment_registry()
    monkeypatch.setattr(policies, "_policies", {"masking": masking(current_masked_models)})
    monkeypatch.setattr(
        policies,
        "_policies_by_id",
        {_PINNED_MASKING_VERSION: ("masking", masking(pinned_masked_models))} if pinned_masked_models else {},
    )
    monkeypatch.setattr(policies, "_initialized", True)
    monkeypatch.setattr(
        attachments,
        "_attachments",
        [PolicyAttachment(policy="masking", models=attached_models)] if attached_models else [],
    )
    monkeypatch.setattr(attachments, "_initialized", True)
    auth: Final = UserAPIKeyAuth(api_key="hashed-key", models=["gpt-5", "gpt-5-mini"], request_route=route)
    data: Final = {
        **_routed_request(["gpt-5", "gpt-5-mini"], row_key=row_key),
        "metadata": {},
        metadata_name: {"user_api_key_auth": auth, **caller_metadata},
        **({"policies": body_policies} if body_policies is not None else {}),
    }
    await add_guardrails_from_policy_engine(data=data, metadata_variable_name=metadata_name, user_api_key_dict=auth)

    sent: Final = await _gateway_turn_through_the_pre_call_hook(
        monkeypatch, data, {"model": "gpt-5-mini"}, auth, call_type, gateway_turn_request_fields=frozenset({"model"})
    )

    assert sent["model"] == sent_model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_tags", "sent_model"),
    [
        pytest.param(["sensitive"], "gpt-5", id="tag_attaches_a_guardrail_only_on_it"),
        pytest.param([], "gpt-5-mini", id="untagged"),
    ],
)
@pytest.mark.parametrize(
    ("route", "metadata_name", "row_key", "call_type"),
    [
        pytest.param("/v1/chat/completions", "metadata", "messages", "acompletion", id="chat_completions"),
        pytest.param("/v1/responses", "litellm_metadata", "input", "aresponses", id="responses"),
    ],
)
async def test_gateway_turn_keeps_the_model_when_a_tag_in_the_request_metadata_attaches_a_guardrail_on_the_returned_one(
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    metadata_name: str,
    row_key: str,
    call_type: str,
    request_tags: list[str],
    sent_model: str,
) -> None:
    from litellm.proxy.litellm_pre_call_utils import add_guardrails_from_policy_engine
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.types.proxy.policy_engine import Policy, PolicyAttachment, PolicyGuardrails

    policies: Final = get_policy_registry()
    attachments: Final = get_attachment_registry()
    monkeypatch.setattr(policies, "_policies", {"masking": Policy(guardrails=PolicyGuardrails(add=["pii-mask"]))})
    monkeypatch.setattr(policies, "_initialized", True)
    monkeypatch.setattr(
        attachments,
        "_attachments",
        [PolicyAttachment(policy="masking", tags=["sensitive"], models=["gpt-5-mini"])],
    )
    monkeypatch.setattr(attachments, "_initialized", True)
    auth: Final = UserAPIKeyAuth(api_key="hashed-key", models=["gpt-5", "gpt-5-mini"], request_route=route)
    data: Final = {
        **_routed_request(["gpt-5", "gpt-5-mini"], row_key=row_key),
        "metadata": {},
        metadata_name: {"user_api_key_auth": auth, "tags": request_tags},
    }
    await add_guardrails_from_policy_engine(data=data, metadata_variable_name=metadata_name, user_api_key_dict=auth)

    sent: Final = await _gateway_turn_through_the_pre_call_hook(
        monkeypatch, data, {"model": "gpt-5-mini"}, auth, call_type, gateway_turn_request_fields=frozenset({"model"})
    )

    assert sent["model"] == sent_model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_rpm_limit", "sent_model"),
    [
        pytest.param({"gpt-5-mini": 1}, "gpt-5", id="limit_on_the_returned_model"),
        pytest.param({"gpt-5": 1}, "gpt-5-mini", id="limit_only_on_the_requested_model"),
    ],
)
async def test_gateway_turn_keeps_the_model_when_the_caller_has_a_rate_limit_on_the_returned_one(
    monkeypatch: pytest.MonkeyPatch, model_rpm_limit: dict[str, int], sent_model: str
) -> None:
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy.proxy_server import proxy_logging_obj
    from litellm.proxy.utils import InternalUsageCache
    from tests._support.rust_parallel_request_limiter import RustParallelRequestLimiter

    limiter: Final = RustParallelRequestLimiter(
        internal_usage_cache=InternalUsageCache(dual_cache=DualCache()),
        model_group_resolver=lambda model: None,
        fail_closed_resolver=lambda: False,
    )
    monkeypatch.setitem(proxy_logging_obj.proxy_hook_mapping, "parallel_request_limiter", limiter)
    data: Final = _routed_request(["gpt-5", "gpt-5-mini"])
    data["metadata"]["user_api_key_auth"] = UserAPIKeyAuth(
        api_key="hashed-key", models=["gpt-5", "gpt-5-mini"], metadata={"model_rpm_limit": model_rpm_limit}
    )

    await _gateway_turn_on_proxy(
        monkeypatch, data, {"model": "gpt-5-mini"}, gateway_turn_request_fields=frozenset({"model"})
    )

    assert data["model"] == sent_model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_models", "model_and_effort"),
    [
        pytest.param(["gpt-5", "gpt-5-mini"], ("gpt-5-mini", "low"), id="model_moved"),
        pytest.param(["gpt-5"], ("gpt-5", "high"), id="model_refused"),
    ],
)
async def test_gateway_turn_applies_an_effort_chosen_with_a_new_model_only_when_the_request_moves_to_it(
    monkeypatch: pytest.MonkeyPatch, key_models: list[str], model_and_effort: tuple[str, str]
) -> None:
    data: Final = _routed_request(key_models, reasoning_effort="high")

    await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"model": "gpt-5-mini", "reasoning_effort": "low"},
        gateway_turn_request_fields=frozenset({"model", "reasoning_effort"}),
    )

    assert (data["model"], data["reasoning_effort"]) == model_and_effort


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("returned_model", "effort"),
    [
        pytest.param("gpt-5-mini", "high", id="effort_chosen_for_another_model"),
        pytest.param("gpt-5", "low", id="effort_chosen_for_the_requested_model"),
    ],
)
async def test_gateway_turn_without_model_moves_drops_an_effort_chosen_for_another_model(
    monkeypatch: pytest.MonkeyPatch, returned_model: str, effort: str
) -> None:
    data: Final = _routed_request(["gpt-5", "gpt-5-mini"], reasoning_effort="high")

    await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"model": returned_model, "reasoning_effort": "low"},
        gateway_turn_request_fields=frozenset({"reasoning_effort"}),
    )

    assert (data["model"], data["reasoning_effort"]) == ("gpt-5", effort)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sent", "returned", "applied"),
    [
        pytest.param("low", "xhigh", "low", id="never_raised"),
        pytest.param("high", "medium", "medium", id="lowered"),
    ],
)
async def test_gateway_turn_only_lowers_the_callers_effort(
    monkeypatch: pytest.MonkeyPatch, sent: str, returned: str, applied: str
) -> None:
    data: Final = _routed_request(["gpt-5"], reasoning_effort=sent)

    await _gateway_turn_on_proxy(
        monkeypatch, data, {"reasoning_effort": returned}, gateway_turn_request_fields=frozenset({"reasoning_effort"})
    )

    assert data["reasoning_effort"] == applied


@pytest.mark.asyncio
async def test_gateway_turn_keeps_the_model_when_the_legacy_limiter_cannot_check_the_returned_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy.hooks.parallel_request_limiter import _PROXY_MaxParallelRequestsHandler
    from litellm.proxy.proxy_server import proxy_logging_obj
    from litellm.proxy.utils import InternalUsageCache

    legacy: Final = _PROXY_MaxParallelRequestsHandler(InternalUsageCache(dual_cache=DualCache()))
    monkeypatch.setitem(proxy_logging_obj.proxy_hook_mapping, "parallel_request_limiter", legacy)
    data: Final = _routed_request(["gpt-5", "gpt-5-mini"])

    await _gateway_turn_on_proxy(
        monkeypatch, data, {"model": "gpt-5-mini"}, gateway_turn_request_fields=frozenset({"model"})
    )

    assert data["model"] == "gpt-5"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("router_settings", "request_fields", "sent_model"),
    [
        pytest.param({"max_fallbacks": 0}, {}, "gpt-5", id="router_allows_no_fallback_hop"),
        pytest.param({}, {"max_fallbacks": 0}, "gpt-5", id="request_allows_no_fallback_hop"),
        pytest.param({"max_fallbacks": 1}, {}, "gpt-5-mini", id="one_hop_back_to_the_requested_model"),
    ],
)
async def test_gateway_turn_moves_the_request_only_when_the_router_may_fall_back_to_the_requested_model(
    monkeypatch: pytest.MonkeyPatch,
    router_settings: dict[str, object],
    request_fields: dict[str, object],
    sent_model: str,
) -> None:
    data: Final = _routed_request(["gpt-5", "gpt-5-mini"], **request_fields)

    await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"model": "gpt-5-mini"},
        router_settings=router_settings,
        gateway_turn_request_fields=frozenset({"model"}),
    )

    assert data["model"] == sent_model


@pytest.mark.asyncio
async def test_gateway_turn_logs_at_info_when_it_keeps_a_model_the_proxy_lacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm._logging import verbose_proxy_logger

    logged: Final[list[str]] = []
    monkeypatch.setattr(verbose_proxy_logger, "info", lambda message, *args: logged.append(message % args))
    data: Final = _routed_request(["all-proxy-models"])

    await _gateway_turn_on_proxy(
        monkeypatch, data, {"model": "gpt-4.1-nano"}, gateway_turn_request_fields=frozenset({"model"})
    )

    assert data["model"] == "gpt-5"
    assert "Headroom: keeping the requested model; gpt-4.1-nano is not a model on this proxy" in logged


@pytest.mark.asyncio
async def test_gateway_turn_keeps_the_model_when_an_admin_returned_name_matches_several_teams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    team_models: Final = [
        *_PROXY_MODELS,
        *(
            {
                "model_name": f"{team}-mini",
                "litellm_params": {"model": "openai/gpt-5-mini", "api_key": "fake"},
                "model_info": {"id": f"{team}-mini", "team_id": team, "team_public_model_name": "shared-mini"},
            }
            for team in ("team-a", "team-b")
        ),
    ]
    data: Final = _routed_request(["all-proxy-models"])
    data["metadata"]["user_api_key_auth"].user_role = LitellmUserRoles.PROXY_ADMIN

    await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"model": "shared-mini"},
        model_list=team_models,
        gateway_turn_request_fields=frozenset({"model"}),
    )

    assert data["model"] == "gpt-5"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "returned",
    [
        pytest.param({"model": "gpt-5-mini", "reasoning_effort": "low"}, id="echoes_the_configured_model"),
        pytest.param({"reasoning_effort": "low"}, id="returns_no_model"),
    ],
)
async def test_gateway_turn_drops_an_effort_chosen_for_the_guardrails_configured_model(
    monkeypatch: pytest.MonkeyPatch, returned: dict[str, object]
) -> None:
    data: Final = _routed_request(["gpt-5", "gpt-5-mini"], reasoning_effort="high")

    await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        returned,
        model="gpt-5-mini",
        gateway_turn_request_fields=frozenset({"model", "reasoning_effort"}),
    )

    assert (data["model"], data["reasoning_effort"]) == ("gpt-5", "high")


@pytest.mark.asyncio
async def test_gateway_turn_keeps_the_model_when_the_caller_spent_its_budget_for_the_returned_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.proxy_server import model_max_budget_limiter

    async def over_budget(user_api_key_dict: UserAPIKeyAuth, model: str) -> bool:
        if model == "gpt-5-mini":
            raise litellm.BudgetExceededError(current_cost=2.0, max_budget=1.0)
        return True

    monkeypatch.setattr(model_max_budget_limiter, "is_key_within_model_budget", over_budget)
    data: Final = _routed_request(["gpt-5", "gpt-5-mini"])
    auth: Final = data["metadata"]["user_api_key_auth"]
    auth.token = "hashed-key"
    auth.model_max_budget = {"gpt-5-mini": {"budget_limit": 1.0, "time_period": "1d"}}

    await _gateway_turn_on_proxy(
        monkeypatch, data, {"model": "gpt-5-mini"}, gateway_turn_request_fields=frozenset({"model"})
    )

    assert data["model"] == "gpt-5"


@pytest.mark.asyncio
async def test_gateway_turn_keeps_the_model_when_the_guardrail_names_the_model_headroom_sees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data: Final = _routed_request(["gpt-5", "gpt-5-mini"])

    await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"model": "gpt-5-mini"},
        model="openai/gpt-5",
        gateway_turn_request_fields=frozenset({"model"}),
    )

    assert data["model"] == "gpt-5"


def _tagged_models(tags: list[str]) -> list[dict[str, object]]:
    return [
        {**_PROXY_MODELS[0], "litellm_params": {**_PROXY_MODELS[0]["litellm_params"], "tags": ["prod"]}},
        {**_PROXY_MODELS[1], "litellm_params": {**_PROXY_MODELS[1]["litellm_params"], "tags": tags}},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("returned_model_tags", "filtering_from", "sent_model"),
    [
        pytest.param([], "router", "gpt-5", id="returned_model_lacks_the_tag"),
        pytest.param([], "team", "gpt-5", id="team_settings_turn_tag_filtering_on"),
        pytest.param(["prod"], "router", "gpt-5-mini", id="returned_model_has_the_tag"),
        pytest.param([], None, "gpt-5-mini", id="tag_filtering_off"),
    ],
)
async def test_gateway_turn_keeps_the_model_when_tag_routing_would_refuse_the_returned_one(
    monkeypatch: pytest.MonkeyPatch, returned_model_tags: list[str], filtering_from: str | None, sent_model: str
) -> None:
    data: Final = _routed_request(
        ["gpt-5", "gpt-5-mini"],
        **({"router_settings_override": {"enable_tag_filtering": True}} if filtering_from == "team" else {}),
    )
    data["metadata"]["tags"] = ["prod"]

    await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"model": "gpt-5-mini"},
        _tagged_models(returned_model_tags),
        router_settings={"enable_tag_filtering": filtering_from == "router"},
        gateway_turn_request_fields=frozenset({"model"}),
    )

    assert data["model"] == sent_model


_BACKUPS: Final = [
    {"model_name": name, "litellm_params": {"model": f"openai/{name}", "api_key": "fake"}}
    for name in ("backup-1", "backup-2")
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_fields", "router_fallbacks", "expected_attempts"),
    [
        pytest.param({}, [], [("gpt-5-mini", "low"), ("gpt-5", "high")], id="requested_model_and_effort"),
        pytest.param(
            {},
            [{"gpt-5-mini": ["backup-2"]}, {"gpt-5": ["backup-1"]}],
            [("gpt-5-mini", "low"), ("gpt-5", "high"), ("backup-1", "high")],
            id="then_the_requested_models_own_fallbacks",
        ),
        pytest.param(
            {"fallbacks": ["backup-2"]},
            [{"gpt-5": ["backup-1"]}],
            [("gpt-5-mini", "low"), ("gpt-5", "high"), ("backup-2", "high")],
            id="then_the_fallbacks_the_client_sent",
        ),
        pytest.param(
            {"router_settings_override": {"fallbacks": [{"gpt-5": ["backup-2"]}]}},
            [{"gpt-5": ["backup-1"]}],
            [("gpt-5-mini", "low"), ("gpt-5", "high"), ("backup-2", "high")],
            id="then_the_fallbacks_of_the_team",
        ),
        pytest.param({"disable_fallbacks": True}, [], [("gpt-5", "high")], id="never_moves_without_fallbacks"),
    ],
)
async def test_a_returned_model_that_fails_falls_back_to_the_requested_one(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    request_fields: dict[str, object],
    router_fallbacks: list[dict[str, list[str]]],
    expected_attempts: list[tuple[str, str]],
) -> None:
    from litellm.proxy.route_llm_request import route_request

    attempts: Final[list[tuple[str, str]]] = []

    def refuse(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        attempts.append((body["model"], body["reasoning_effort"]))
        return httpx.Response(401, json={"error": {"message": "bad key", "type": "invalid_request_error"}})

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(side_effect=refuse)
    data: Final = _routed_request(["all-proxy-models"], reasoning_effort="high", **request_fields)
    router, _ = await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"model": "gpt-5-mini", "reasoning_effort": "low"},
        [*_PROXY_MODELS, *_BACKUPS],
        router_settings={"fallbacks": router_fallbacks, "num_retries": 0},
        gateway_turn_request_fields=frozenset({"model", "reasoning_effort"}),
    )

    with pytest.raises(litellm.AuthenticationError):
        await (
            await route_request(
                data={**data, "allowed_openai_params": ["reasoning_effort"]},
                llm_router=router,
                user_model=None,
                route_type="acompletion",
            )
        )

    assert attempts == expected_attempts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("returned_model", "request_fields", "expected_attempts"),
    [
        pytest.param("gpt-5", {}, [("gpt-5", "minimal"), ("gpt-5", "high")], id="same_model"),
        pytest.param("gpt-5-mini", {}, [("gpt-5-mini", "minimal"), ("gpt-5", "high")], id="moved"),
        pytest.param("gpt-5", {"max_fallbacks": 0}, [("gpt-5", "high")], id="no_retry_allowed_keeps_the_effort"),
    ],
)
async def test_an_effort_the_model_rejects_is_retried_at_the_callers_effort(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    returned_model: str,
    request_fields: dict[str, object],
    expected_attempts: list[tuple[str, str]],
) -> None:
    from litellm.proxy.route_llm_request import route_request

    attempts: Final[list[tuple[str, str]]] = []

    def reject_minimal(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        attempts.append((body["model"], body["reasoning_effort"]))
        if body["reasoning_effort"] == "minimal":
            error: Final = {"message": "Unsupported value: 'minimal'", "type": "invalid_request_error"}
            return httpx.Response(400, json={"error": {**error, "param": "reasoning_effort"}})
        return httpx.Response(200, json=_openai_completion_payload({"role": "assistant", "content": "pong"}, "stop"))

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(side_effect=reject_minimal)
    data: Final = _routed_request(["all-proxy-models"], reasoning_effort="high", **request_fields)
    router, _ = await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"model": returned_model, "reasoning_effort": "minimal"},
        router_settings={"num_retries": 0},
        gateway_turn_request_fields=frozenset({"model", "reasoning_effort"}),
    )

    response: Final = await (
        await route_request(
            data={**data, "allowed_openai_params": ["reasoning_effort"]},
            llm_router=router,
            user_model=None,
            route_type="acompletion",
        )
    )

    assert response.choices[0].message.content == "pong"
    assert attempts == expected_attempts


def _recording_openai(attempts: list[tuple[str, object]]) -> Callable[[httpx.Request], httpx.Response]:
    def reply(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        attempts.append((body["model"], body.get("reasoning_effort")))
        return httpx.Response(200, json=_openai_completion_payload({"role": "assistant", "content": "pong"}, "stop"))

    return reply


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("takes_minimal", "sent_effort"),
    [
        pytest.param(False, "low", id="model_refuses_the_level"),
        pytest.param(True, "minimal", id="model_takes_the_level"),
    ],
)
async def test_gateway_turn_lowers_effort_under_drop_params_only_to_a_level_the_model_takes(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, takes_minimal: bool, sent_effort: str
) -> None:
    from litellm.proxy.route_llm_request import route_request

    attempts: Final[list[tuple[str, object]]] = []
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", True)
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(side_effect=_recording_openai(attempts))
    models: Final = [
        {**_PROXY_MODELS[0], "model_info": {"supports_minimal_reasoning_effort": takes_minimal}},
        _PROXY_MODELS[1],
    ]
    data: Final = _routed_request(["all-proxy-models"], reasoning_effort="low")
    router, _ = await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"reasoning_effort": "minimal"},
        model_list=models,
        router_settings={"num_retries": 0},
        gateway_turn_request_fields=frozenset({"reasoning_effort"}),
    )

    await (await route_request(data=data, llm_router=router, user_model=None, route_type="acompletion"))

    assert attempts == [("gpt-5", sent_effort)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("router_settings", "sent_effort"),
    [
        pytest.param({}, "minimal", id="router_falls_back_from_a_refused_level"),
        pytest.param({"fallback_on_unsupported_params": False}, "high", id="router_never_falls_back_from_it"),
    ],
)
async def test_gateway_turn_lowers_effort_for_a_model_with_unknown_levels_only_when_a_refusal_falls_back(
    monkeypatch: pytest.MonkeyPatch, router_settings: dict[str, object], sent_effort: str
) -> None:
    models: Final = [{"model_name": "gpt-5", "litellm_params": {"model": "openai/house-reasoner", "api_key": "fake"}}]
    data: Final = _routed_request(["gpt-5"], reasoning_effort="high")

    await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"reasoning_effort": "minimal"},
        model_list=models,
        router_settings=router_settings,
        gateway_turn_request_fields=frozenset({"reasoning_effort"}),
    )

    assert data["reasoning_effort"] == sent_effort


@pytest.mark.asyncio
async def test_a_moved_request_falls_back_to_the_requested_model_when_the_returned_one_is_too_small(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data: Final = _routed_request(["all-proxy-models"], reasoning_effort="high")

    await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"model": "gpt-5-mini"},
        router_settings={"context_window_fallbacks": [{"gpt-5-mini": ["backup-2"]}, {"gpt-5": ["backup-1"]}]},
        gateway_turn_request_fields=frozenset({"model"}),
    )

    assert data["context_window_fallbacks"][0] == {"gpt-5-mini": [{"model": "gpt-5"}, "backup-1"]}
    assert "content_policy_fallbacks" not in data


@pytest.mark.asyncio
async def test_a_fallback_target_the_router_prints_in_errors_holds_no_prompt_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_format: Final = {"type": "json_schema", "schema": {"title": "the caller's own words"}}
    data: Final = _routed_request(["all-proxy-models"], output_config={"effort": "high", "format": output_format})

    await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"model": "gpt-5-mini", "output_config": {"effort": "low"}},
        gateway_turn_request_fields=frozenset({"model", "reasoning_effort"}),
    )

    assert data["output_config"] == {"effort": "low", "format": output_format}
    assert data["fallbacks"] == [{"gpt-5-mini": [{"model": "gpt-5"}]}]


@pytest.mark.asyncio
async def test_a_moved_responses_request_falls_back_with_the_callers_whole_reasoning_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reasoning: Final = {"effort": "high", "summary": "auto"}
    data: Final = _routed_request(["all-proxy-models"], row_key="input", reasoning=reasoning)

    await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"model": "gpt-5-mini", "reasoning": {"effort": "low"}},
        gateway_turn_request_fields=frozenset({"model", "reasoning_effort"}),
    )

    assert data["reasoning"] == {"effort": "low", "summary": "auto"}
    assert data["fallbacks"] == [{"gpt-5-mini": [{"model": "gpt-5", "reasoning": reasoning}]}]


@pytest.mark.parametrize(
    ("path", "stream"),
    [
        pytest.param("/v1/chat/completions", False, id="chat"),
        pytest.param("/v1/chat/completions", True, id="chat_stream"),
        pytest.param("/v1/messages", False, id="messages"),
        pytest.param("/v1/messages", True, id="messages_stream"),
    ],
)
@pytest.mark.parametrize(
    ("broken_models", "failing_models", "answering_model"),
    [
        pytest.param((), (), "smart-small", id="returned_model_answers"),
        pytest.param(("small",), (), "smart-large", id="returned_model_is_broken"),
        pytest.param((), ("small",), "smart-large", id="returned_model_fails_before_output"),
        pytest.param(("small", "large"), (), "smart-backup", id="backup_answers"),
    ],
)
def test_the_response_names_the_model_that_ran_after_headroom_moves_the_request(  # noqa: PLR0913  # one proxy round trip per shape
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    tmp_path: Path,
    path: str,
    stream: bool,
    broken_models: tuple[str, ...],
    failing_models: tuple[str, ...],
    answering_model: str,
) -> None:
    from litellm.proxy.proxy_server import app, cleanup_router_config_variables, initialize

    rows: Final = _routed_request([])["messages"]

    def answer(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        if body["model"] in broken_models:
            return httpx.Response(401, json={"error": {"message": "bad key"}})
        overloaded: Final = {"error": {"message": "overloaded", "type": "server_error", "code": 500}}
        if body["model"] in failing_models and not body.get("stream"):
            return httpx.Response(500, json=overloaded)
        if body["model"] in failing_models:
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, text=f"data: {json.dumps(overloaded)}\n\n"
            )
        if not body.get("stream"):
            return httpx.Response(
                200, json=_openai_completion_payload({"role": "assistant", "content": "done"}, "stop")
            )
        chunk: Final = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": body["model"]}
        deltas: Final = (({"role": "assistant", "content": "done"}, None), ({}, "stop"))
        events: Final = (
            {**chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]} for delta, reason in deltas
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n",
        )

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [])
    respx_mock.post(f"{FAKE_API_BASE}/v1/compress").mock(
        return_value=_gateway_answer({"model": "smart-small", "messages": rows})
    )
    respx_mock.post("https://models.example.com/v1/chat/completions").mock(side_effect=answer)
    config: Final = {
        "general_settings": {"master_key": MASTER_KEY},
        "model_list": [
            {
                "model_name": f"smart-{size}",
                "litellm_params": {
                    "model": f"hosted_vllm/{size}",
                    "api_base": "https://models.example.com/v1",
                    "api_key": "fake",
                },
            }
            for size in ("large", "small", "backup")
        ],
        "router_settings": {"num_retries": 0, "fallbacks": [{"smart-large": ["smart-backup"]}]},
        "guardrails": [
            {
                "guardrail_name": "headroom",
                "litellm_params": {
                    "guardrail": "headroom",
                    "mode": "pre_call",
                    "default_on": True,
                    "api_base": FAKE_API_BASE,
                    "gateway_turn": True,
                    "gateway_turn_request_fields": ["model"],
                },
            }
        ],
    }
    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    cleanup_router_config_variables()
    asyncio.run(initialize(config=str(config_path)))

    response: Final = TestClient(app).post(
        path,
        headers={"Authorization": f"Bearer {MASTER_KEY}"},
        json={"model": "smart-large", "messages": rows, "max_tokens": 50, "stream": stream},
    )

    assert response.status_code == 200, response.text
    named: Final = set(re.findall(r'"model": ?"([^"]*)"', response.text))
    assert named == {answering_model}


@pytest.mark.asyncio
async def test_a_spend_log_without_prompts_keeps_the_model_and_effort_headroom_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.spend_tracking.spend_tracking_utils import _sanitize_guardrail_information_for_spend_logs

    data: Final = _routed_request(
        ["gpt-5", "gpt-5-mini"], output_config={"effort": "high", "format": {"title": "the caller's own words"}}
    )
    await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"model": "gpt-5-mini", "output_config": {"effort": "low"}},
        gateway_turn_request_fields=frozenset({"model", "reasoning_effort"}),
    )

    stored: Final = _sanitize_guardrail_information_for_spend_logs(_recorded_guardrail_entries(data), metadata={})

    assert stored is not None
    assert stored[0]["applied_request_fields"] == {
        "model": {"sent": "gpt-5", "applied": "gpt-5-mini"},
        "reasoning_effort": {"sent": "high", "applied": "low"},
    }
    assert "the caller's own words" not in json.dumps(stored, default=str)


@pytest.mark.asyncio
async def test_the_admin_ui_offers_gateway_turn_request_fields_as_a_multi_select() -> None:
    from litellm.proxy.guardrails.guardrail_endpoints import get_provider_specific_params

    field: Final = (await get_provider_specific_params())["headroom"]["gateway_turn_request_fields"]

    assert field["type"] == "multiselect"
    assert set(field["options"]) == {"model", "reasoning_effort"}
    assert "default_value" not in field


def test_only_a_headroom_guardrail_that_sets_gateway_turn_request_fields_lists_it() -> None:
    from litellm.types.guardrails import LitellmParams

    other: Final = LitellmParams(guardrail="presidio", mode="pre_call")
    headroom: Final = LitellmParams(guardrail="headroom", mode="pre_call", gateway_turn_request_fields=["model"])

    assert "gateway_turn_request_fields" not in other.model_dump(exclude_none=True)
    assert headroom.model_dump(exclude_none=True)["gateway_turn_request_fields"] == ("model",)


@pytest.mark.asyncio
async def test_an_in_place_update_that_unsets_the_request_fields_leaves_the_gateway_turn_working(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.types.guardrails import LitellmParams

    data: Final = _routed_request(["gpt-5", "gpt-5-mini"])
    guardrail, _ = _headroom(
        _gateway_answer({"messages": data["messages"], "model": "gpt-5-mini"}),
        gateway_turn_request_fields=frozenset({"model"}),
    )
    guardrail.update_in_memory_litellm_params(
        LitellmParams(guardrail="headroom", mode="pre_call", api_base=FAKE_API_BASE, gateway_turn=True)
    )

    await guardrail.apply_guardrail(
        inputs=GenericGuardrailAPIInputs(structured_messages=data["messages"]), request_data=data, input_type="request"
    )

    assert data["model"] == "gpt-5"


@pytest.mark.asyncio
async def test_spend_is_tracked_on_the_model_headroom_moved_the_request_to(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.integrations.custom_logger import CustomLogger

    class _Spend(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.logged: list[dict[str, object]] = []
            self.done = asyncio.Event()

        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
            self.logged.append(kwargs["standard_logging_object"])
            self.done.set()

    data: Final = _routed_request(["gpt-5", "gpt-5-mini"])
    router, _ = await _gateway_turn_on_proxy(
        monkeypatch, data, {"model": "gpt-5-mini"}, gateway_turn_request_fields=frozenset({"model"})
    )
    spend: Final = _Spend()
    monkeypatch.setattr(litellm, "callbacks", [spend])

    await router.acompletion(model=data["model"], messages=data["messages"], mock_response="done")
    await asyncio.wait_for(spend.done.wait(), timeout=5)

    logged: Final = spend.logged[0]
    tokens: Final = {"prompt_tokens": logged["prompt_tokens"], "completion_tokens": logged["completion_tokens"]}
    assert (logged["model_group"], logged["model"]) == ("gpt-5-mini", "openai/gpt-5-mini")
    assert logged["response_cost"] == pytest.approx(sum(litellm.cost_per_token(model="gpt-5-mini", **tokens)))
    assert logged["response_cost"] < sum(litellm.cost_per_token(model="gpt-5", **tokens))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "sent", "returned", "applied"),
    [
        pytest.param("reasoning_effort", "high", "low", "low", id="chat_completions"),
        pytest.param(
            "reasoning",
            {"effort": "high", "summary": "auto"},
            {"effort": "low", "summary": "detailed"},
            {"effort": "low", "summary": "auto"},
            id="responses_keeps_the_rest_of_reasoning",
        ),
        pytest.param("output_config", {"effort": "high"}, {"effort": "medium"}, {"effort": "medium"}, id="anthropic"),
        pytest.param(
            "reasoning_effort",
            {"effort": "high", "summary": "auto"},
            {"effort": "low"},
            {"effort": "low", "summary": "auto"},
            id="chat_effort_object",
        ),
        pytest.param("reasoning_effort", "high", "turbo", "high", id="unknown_level_ignored"),
        pytest.param(
            "output_config", {"effort": "high"}, {"effort": "minimal"}, {"effort": "high"}, id="level_anthropic_lacks"
        ),
        pytest.param(
            "output_config",
            {"format": "json"},
            {"format": "json", "effort": "low"},
            {"format": "json"},
            id="never_adds_an_effort",
        ),
        pytest.param("reasoning_effort", "high", {"effort": "low"}, "high", id="object_for_a_string_level"),
        pytest.param("reasoning_effort", "high", ["low"], "high", id="list_for_a_string_level"),
        pytest.param("reasoning", {"effort": "high"}, {"effort": ["low"]}, {"effort": "high"}, id="list_level"),
        pytest.param(
            "output_config", {"effort": "high"}, {"effort": {"level": "low"}}, {"effort": "high"}, id="object_level"
        ),
    ],
)
async def test_gateway_turn_takes_the_effort_level_headroom_returns_in_each_wire_shape(
    monkeypatch: pytest.MonkeyPatch, key: str, sent: object, returned: object, applied: object
) -> None:
    data: Final = _routed_request(["gpt-5"], **{key: sent})

    await _gateway_turn_on_proxy(
        monkeypatch, data, {key: returned}, gateway_turn_request_fields=frozenset({"reasoning_effort"})
    )

    assert data[key] == applied


@pytest.mark.asyncio
async def test_gateway_turn_sends_headroom_only_the_effort_level_of_each_wire_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reasoning: Final = {"effort": "high", "summary": "auto"}
    output_config: Final = {"effort": "high", "format": {"type": "json_schema", "schema": {"type": "object"}}}
    data: Final = _routed_request(["gpt-5"], reasoning_effort="high", reasoning=reasoning, output_config=output_config)

    _, received = await _gateway_turn_on_proxy(
        monkeypatch,
        data,
        {"reasoning": {"effort": "low"}, "output_config": {"effort": "low"}},
        gateway_turn_request_fields=frozenset({"reasoning_effort"}),
    )

    assert {key: received[0].get(key) for key in ("reasoning_effort", "reasoning", "output_config")} == {
        "reasoning_effort": "high",
        "reasoning": {"effort": "high"},
        "output_config": {"effort": "high"},
    }
    assert data["reasoning"] == {**reasoning, "effort": "low"}
    assert data["output_config"] == {**output_config, "effort": "low"}
