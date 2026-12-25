"""Tests for input-token counting shared across the reservation path's models."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import struct
import wave
from collections.abc import Sequence
from types import MappingProxyType
from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils.audio_utils.utils import audio_token_rate
from litellm.proxy.spend_tracking.input_tokens import (
    TOKENIZE_OFF_EVENT_LOOP_MIN_CHARS,
    _count_text_tokens,
    count_input_tokens,
    count_input_tokens_for_model,
    models_counted_for,
)
from litellm.router import Router

CL100K_MODEL: Final = "gpt-4"


@pytest.mark.asyncio
async def test_large_input_is_still_counted() -> None:
    request_body: Final = {
        "model": CL100K_MODEL,
        "messages": [{"role": "user", "content": "x" * (TOKENIZE_OFF_EVENT_LOOP_MIN_CHARS + 1)}],
    }

    counts: Final = await count_input_tokens(request_body=request_body, raw_body=None, models=(CL100K_MODEL,))

    assert counts[CL100K_MODEL] == count_input_tokens_for_model(request_body=request_body, model=CL100K_MODEL)
    assert isinstance(counts, MappingProxyType)


def _one_page_pdf_base64() -> str:
    stream: Final = b"BT /F1 12 Tf 72 720 Td (Revenue grew eleven percent while churn fell.) Tj ET"
    bodies: Final = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [ 4 0 R ] >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
        b"/Contents 5 0 R >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
    )
    objects: Final = tuple(f"{n} 0 obj\n".encode() + body + b"\nendobj\n" for n, body in enumerate(bodies, start=1))
    header: Final = b"%PDF-1.4\n"
    offsets: Final = tuple(len(header) + sum(len(obj) for obj in objects[:index]) for index in range(len(objects)))
    xref: Final = f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode() + b"".join(
        f"{offset:010d} 00000 n \n".encode() for offset in offsets
    )
    trailer: Final = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{offsets[-1] + len(objects[-1])}\n%%EOF\n"
    ).encode()
    return base64.b64encode(header + b"".join(objects) + xref + trailer).decode()


def _one_page_pdf_message() -> list[dict[str, object]]:
    pdf: Final = _one_page_pdf_base64()
    return [
        {
            "role": "user",
            "content": [
                {"type": "file", "file": {"filename": "report.pdf", "file_data": f"data:application/pdf;base64,{pdf}"}},
                {"type": "text", "text": "Summarize the report."},
            ],
        }
    ]


def _router(*deployments: tuple[str, str]) -> Router:
    return Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": model, "api_key": "sk-test", "api_base": "https://x"}}
            for name, model in deployments
        ]
    )


@pytest.mark.parametrize(
    ("group", "deployment_model", "counted_with"),
    [
        ("gpt-4o", "anthropic/claude-haiku-5-5", "claude-haiku-5-5"),
        ("pdf-reports", "azure/gpt-5.6-sol", "azure/gpt-5.6-sol"),
        ("pdf-reports", "azure/responses/gpt-5.6-sol", "azure/responses/gpt-5.6-sol"),
        ("pdf-reports", "openrouter/openai/gpt-5.6-sol", "openrouter/openai/gpt-5.6-sol"),
        ("pdf-reports", "openai/gpt-5.6-sol", "openai/gpt-5.6-sol"),
        ("pdf-reports", "gpt-5.6-sol", "openai/gpt-5.6-sol"),
        ("pdf-reports", "bedrock/us.deepseek.r1-v1:0", "us.deepseek.r1-v1:0"),
    ],
    ids=[
        "gpt-named-group-served-by-claude",
        "custom-group-served-by-azure-gpt",
        "custom-group-served-by-azure-responses-gpt",
        "custom-group-served-by-openrouter-gpt",
        "custom-group-served-by-openai-gpt",
        "custom-group-served-by-unprefixed-openai-gpt",
        "custom-group-served-by-bedrock-deepseek-r1",
    ],
)
def test_a_model_group_counts_like_the_deployment_that_serves_it(
    group: str, deployment_model: str, counted_with: str
) -> None:
    request_body: Final = {"model": group, "messages": _one_page_pdf_message()}

    assert models_counted_for(group, _router((group, deployment_model)), None) == (counted_with,)
    assert count_input_tokens_for_model(request_body=request_body, model=counted_with) != count_input_tokens_for_model(
        request_body=request_body, model=group
    )


@pytest.mark.parametrize(
    ("group", "deployment_model"),
    [
        ("my-claude", "anthropic/claude-haiku-5-5"),
        ("my-llama", "together_ai/meta-llama/Llama-3.3-70B-Instruct-Turbo"),
        ("my-cohere", "cohere/command-r-plus"),
        ("gpt-4o", "cohere/command-r-plus"),
    ],
    ids=["claude-alias", "llama-alias", "cohere-alias", "gpt-named-group-served-by-a-model-that-reads-no-pdf"],
)
def test_a_group_whose_deployment_prices_pdf_pages_alike_or_reads_none_counts_as_the_group(
    group: str, deployment_model: str
) -> None:
    assert models_counted_for(group, _router((group, deployment_model)), None) == (group,)


def test_a_custom_named_deployment_counts_with_its_base_model():
    router: Final = Router(
        model_list=[
            {
                "model_name": "reports",
                "litellm_params": {"model": "azure/prod-deploy-1", "api_key": "x", "api_base": "https://x"},
                "model_info": {"base_model": "azure/gpt-5.6-sol"},
            },
            {"model_name": "drafts", "litellm_params": {"model": "azure/prod-deploy-2", "api_key": "x"}},
        ]
    )

    assert models_counted_for("reports", router, None) == ("azure/gpt-5.6-sol",)
    assert models_counted_for("drafts", router, None) == ("drafts",)


def test_a_group_of_differently_priced_deployments_counts_with_each_and_a_name_no_deployment_serves_counts_as_is():
    router: Final = _router(("mixed", "anthropic/claude-haiku-5-5"), ("mixed", "azure/gpt-5.6-sol"))

    assert models_counted_for("mixed", router, None) == ("mixed", "azure/gpt-5.6-sol")
    assert models_counted_for("not-deployed", router, None) == ("not-deployed",)
    assert models_counted_for("gpt-4o", None, None) == ("gpt-4o",)


def test_a_team_request_counts_with_the_deployment_its_team_is_served_by():
    router: Final = Router(
        model_list=[
            {"model_name": "reports", "litellm_params": {"model": "anthropic/claude-haiku-5-5", "api_key": "x"}},
            {
                "model_name": "reports-team-a",
                "litellm_params": {"model": "azure/gpt-5.6-sol", "api_key": "x"},
                "model_info": {"team_id": "team-a", "team_public_model_name": "reports"},
            },
        ]
    )

    assert models_counted_for("reports", router, "team-a") == ("azure/gpt-5.6-sol",)
    assert models_counted_for("reports", router, "team-b") == ("reports",)


@pytest.mark.parametrize("requested", ["reports", "latest-reports"], ids=["routing-group", "alias-of-routing-group"])
def test_a_team_request_to_a_routing_group_counts_with_the_member_deployment_its_team_is_served_by(requested: str):
    router: Final = Router(
        model_list=[
            {
                "model_name": "drafts",
                "litellm_params": {"model": "azure/gpt-5.6-sol", "api_key": "x", "api_base": "https://x"},
            },
            {
                "model_name": "drafts-team-a",
                "litellm_params": {"model": "anthropic/claude-haiku-5-5", "api_key": "x"},
                "model_info": {"team_id": "team-a", "team_public_model_name": "drafts"},
            },
        ],
        routing_groups=[{"group_name": "reports", "models": ["drafts"], "routing_strategy": "simple-shuffle"}],
        model_group_alias={"latest-reports": "reports"},
    )

    assert models_counted_for(requested, router, "team-a") == models_counted_for(
        requested, _router((requested, "anthropic/claude-haiku-5-5")), None
    )
    assert models_counted_for(requested, router, "team-b") == ("azure/gpt-5.6-sol",)


def test_a_team_with_its_own_wildcard_counts_with_it_and_never_with_a_proxy_wide_wildcard():
    router: Final = Router(
        model_list=[
            {"model_name": "*", "litellm_params": {"model": "anthropic/*", "api_key": "x"}},
            {
                "model_name": "team-a-gpt",
                "litellm_params": {"model": "azure/gpt-*", "api_key": "x", "api_base": "https://x"},
                "model_info": {"team_id": "team-a", "team_public_model_name": "gpt-*"},
            },
        ]
    )

    assert models_counted_for("gpt-5.6-sol", router, "team-a") == ("azure/gpt-5.6-sol",)
    assert models_counted_for("gpt-5.6-sol", router, "team-b") == models_counted_for("gpt-5.6-sol", router, None)
    assert "azure/gpt-5.6-sol" not in models_counted_for("gpt-5.6-sol", router, "team-b")


def test_count_input_tokens_for_model_counts_anthropic_auto_tool_choice() -> None:
    model: Final = "claude-sonnet-5-5"
    body_without_tool_choice: Final = {
        "model": model,
        "messages": [{"role": "user", "content": "weather in pune?"}],
        "tools": [
            {
                "name": "get_weather",
                "description": "Get the weather for a location",
                "input_schema": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                },
            }
        ],
    }
    body_with_tool_choice: Final = body_without_tool_choice | {"tool_choice": {"type": "auto"}}

    expected: Final = count_input_tokens_for_model(request_body=body_without_tool_choice, model=model)
    actual: Final = count_input_tokens_for_model(request_body=body_with_tool_choice, model=model)

    assert isinstance(expected, int)
    assert actual == expected


_COMPACTION_ITEM: Final = {
    "type": "compaction",
    "id": "cmp_1",
    "encrypted_content": json.dumps({"type": "compaction", "content": "Turn one planned Tokyo."}),
}
_TURN_AFTER_COMPACTION: Final = {"role": "user", "content": "And Osaka?"}


@pytest.mark.parametrize(
    "earlier_item",
    [
        pytest.param({"role": "user", "content": "Plan a Tokyo trip. " * 500}, id="user_turn"),
        pytest.param({"role": ["system"], "content": "Plan a Tokyo trip."}, id="list_role"),
        pytest.param({"role": {"name": "system"}, "content": "Plan a Tokyo trip."}, id="dict_role"),
    ],
)
@pytest.mark.parametrize("model", [CL100K_MODEL, "claude-sonnet-5-5"])
@pytest.mark.asyncio
async def test_history_before_a_compaction_item_is_not_counted(model: str, earlier_item: dict[str, object]) -> None:
    compacted_body: Final = {"model": model, "input": [_COMPACTION_ITEM, _TURN_AFTER_COMPACTION]}
    full_body: Final = {"model": model, "input": [earlier_item, _COMPACTION_ITEM, _TURN_AFTER_COMPACTION]}

    full_counts: Final = await count_input_tokens(
        request_body=full_body, raw_body=json.dumps(full_body).encode(), models=(model,)
    )
    compacted_counts: Final = await count_input_tokens(
        request_body=compacted_body, raw_body=json.dumps(compacted_body).encode(), models=(model,)
    )

    assert full_counts[model] == compacted_counts[model]
    assert count_input_tokens_for_model(request_body=full_body, model=model) == compacted_counts[model]


def _compaction_item_carrying(extra_block_fields: dict[str, str]) -> dict[str, str]:
    return {
        "type": "compaction",
        "id": "cmp_1",
        "encrypted_content": json.dumps(
            {"type": "compaction", "content": "Turn one planned Tokyo.", **extra_block_fields}
        ),
    }


@pytest.mark.parametrize("model", [CL100K_MODEL, "claude-sonnet-5-5"])
def test_a_compaction_item_counts_only_its_summary(model: str) -> None:
    plain_body: Final = {"model": model, "input": [_compaction_item_carrying({}), _TURN_AFTER_COMPACTION]}
    padded_body: Final = {
        "model": model,
        "input": [_compaction_item_carrying({"opaque_state": "x" * 4000}), _TURN_AFTER_COMPACTION],
    }

    assert count_input_tokens_for_model(request_body=padded_body, model=model) == count_input_tokens_for_model(
        request_body=plain_body, model=model
    )


GEMINI_MODEL: Final = "gemini-3.8-flash"


def _wav_base64(seconds: int) -> str:
    buffer: Final = io.BytesIO()
    with wave.open(buffer, "wb") as recording:
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(16_000)
        recording.writeframes(b"\x00\x00" * 16_000 * seconds)
    return base64.b64encode(buffer.getvalue()).decode()


def _gemini_tokens(*contents: dict[str, object], **fields: object) -> int | None:
    return count_input_tokens_for_model(request_body={"contents": list(contents), **fields}, model=GEMINI_MODEL)


def _user(*parts: object) -> dict[str, object]:
    return {"role": "user", "parts": list(parts)}


def test_a_gemini_text_body_counts_its_text_not_the_context_window() -> None:
    text: Final = "Summarize the quarterly report in three bullet points. " * 40

    assert _gemini_tokens(_user({"text": text})) == litellm.token_counter(model=GEMINI_MODEL, text=text)


@pytest.mark.parametrize(
    "contents",
    [
        pytest.param({"role": "user", "parts": {"text": "Name a prime."}}, id="single-content-single-part"),
        pytest.param([{"role": "user", "parts": "Name a prime."}], id="bare-string-parts"),
        pytest.param("Name a prime.", id="bare-string-contents"),
    ],
)
def test_a_gemini_body_in_any_shape_gemini_accepts_counts_its_text(contents: object) -> None:
    assert count_input_tokens_for_model(request_body={"contents": contents}, model=GEMINI_MODEL) == (
        litellm.token_counter(model=GEMINI_MODEL, text="Name a prime.")
    )


def test_every_gemini_turn_counts_whatever_its_role() -> None:
    question: Final = _user({"text": "What is the weather in Paris?"})
    tool_turns: Final = (
        {"role": "model", "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}]},
        {
            "role": "function",
            "parts": [{"functionResponse": {"name": "get_weather", "response": {"forecast": "sunny " * 200}}}],
        },
    )

    with_tool_turns: Final = _gemini_tokens(question, *tool_turns)
    question_only: Final = _gemini_tokens(question)

    assert with_tool_turns is not None and question_only is not None
    assert with_tool_turns - question_only >= 200


@pytest.mark.parametrize("field", ["thoughtSignature", "thought_signature"])
def test_a_gemini_thought_signature_counts_its_decoded_size_because_gemini_bills_the_thinking_it_carries(
    field: str,
) -> None:
    call: Final = {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}
    signed: Final = {"role": "model", "parts": [{**call, field: base64.b64encode(b"s" * 3000).decode()}]}

    unsigned_tokens: Final = _gemini_tokens(_user({"text": "Weather?"}), {"role": "model", "parts": [call]})
    signed_tokens: Final = _gemini_tokens(_user({"text": "Weather?"}), signed)

    assert unsigned_tokens is not None and signed_tokens is not None
    assert signed_tokens - unsigned_tokens == 3000


@pytest.mark.parametrize("field", ["systemInstruction", "system_instruction"])
def test_a_gemini_system_instruction_is_counted(field: str) -> None:
    instruction: Final = "Answer like a pirate and never mention the weather. " * 10
    question: Final = _user({"text": "Hi"})

    with_instruction: Final = _gemini_tokens(question, **{field: {"parts": [{"text": instruction}]}})
    without_instruction: Final = _gemini_tokens(question)

    assert with_instruction is not None and without_instruction is not None
    assert with_instruction - without_instruction == litellm.token_counter(model=GEMINI_MODEL, text=instruction)


def test_gemini_function_declarations_are_counted() -> None:
    declarations: Final = [
        {
            "functionDeclarations": [
                {"name": f"lookup_{index}", "description": "Look up a customer record by id. " * 5}
                for index in range(10)
            ]
        }
    ]
    question: Final = _user({"text": "Find customer 7."})

    with_tools: Final = _gemini_tokens(question, tools=declarations)
    without_tools: Final = _gemini_tokens(question)

    assert with_tools is not None and without_tools is not None
    assert with_tools - without_tools >= 10 * litellm.token_counter(
        model=GEMINI_MODEL, text="Look up a customer record by id. " * 5
    )


@pytest.mark.parametrize(
    ("config_field", "schema_field"),
    [
        ("generationConfig", "responseSchema"),
        ("generation_config", "response_json_schema"),
        ("config", "response_schema"),
    ],
)
def test_a_gemini_response_schema_is_counted(config_field: str, schema_field: str) -> None:
    schema: Final = {
        "type": "OBJECT",
        "properties": {f"field_{index}": {"type": "STRING", "description": "A customer note. " * 5} for index in range(10)},
    }
    question: Final = _user({"text": "Fill the form."})

    with_schema: Final = _gemini_tokens(question, **{config_field: {"maxOutputTokens": 64, schema_field: schema}})
    without_schema: Final = _gemini_tokens(question, **{config_field: {"maxOutputTokens": 64}})

    assert with_schema is not None and without_schema is not None
    assert with_schema - without_schema == litellm.token_counter(model=GEMINI_MODEL, text=json.dumps(schema))


@pytest.mark.parametrize(("first", "later"), [("config", "generationConfig"), ("generationConfig", "generation_config")])
def test_a_gemini_response_schema_under_a_later_config_name_is_counted(first: str, later: str) -> None:
    schema: Final = {
        "type": "OBJECT",
        "properties": {f"field_{index}": {"type": "STRING", "description": "A customer note. " * 5} for index in range(10)},
    }
    question: Final = _user({"text": "Fill the form."})
    capped: Final = {"maxOutputTokens": 64}
    with_schema: Final = capped | {"responseSchema": schema}

    without_schema: Final = _gemini_tokens(question, **{first: capped, later: capped})
    schema_under_later: Final = _gemini_tokens(question, **{first: capped, later: with_schema})
    schema_under_both: Final = _gemini_tokens(question, **{first: with_schema, later: with_schema})

    assert without_schema is not None and schema_under_later is not None
    assert schema_under_later - without_schema == litellm.token_counter(model=GEMINI_MODEL, text=json.dumps(schema))
    assert schema_under_both == schema_under_later


@pytest.mark.asyncio
async def test_a_large_gemini_response_schema_is_counted_without_blocking_the_event_loop() -> None:
    schema: Final = {
        "type": "OBJECT",
        "properties": {
            f"field_{index}": {"type": "STRING", "description": "A customer note. " * 5}
            for index in range(TOKENIZE_OFF_EVENT_LOOP_MIN_CHARS // 50)
        },
    }
    request_body: Final = {"contents": [_user({"text": "Fill the form."})], "generationConfig": {"responseSchema": schema}}

    counting: Final = asyncio.create_task(
        count_input_tokens(request_body=request_body, raw_body=None, models=(GEMINI_MODEL,))
    )
    await asyncio.sleep(0)

    assert not counting.done()
    assert (await counting)[GEMINI_MODEL] == count_input_tokens_for_model(request_body=request_body, model=GEMINI_MODEL)


@pytest.mark.parametrize("model", ["openai/gpt-5.6-sol", "azure/gpt-5.6-sol"])
def test_a_gemini_body_for_an_openai_deployment_counts_the_chat_messages_it_is_sent_as(model: str) -> None:
    turns: Final = [{"role": role, "parts": [{"text": "ok"}]} for role in ("user", "model") * 100]
    messages: Final = [{"role": "user" if turn["role"] == "user" else "assistant", "content": "ok"} for turn in turns]

    assert count_input_tokens_for_model(request_body={"contents": turns}, model=model) == litellm.token_counter(
        model=model, messages=messages
    )


@pytest.mark.parametrize(
    ("served_models", "counted_as_chat"),
    [
        (("anthropic/claude-sonnet-5-5",), True),
        (("anthropic/claude-sonnet-5-5", "azure/my-gpt-deployment"), True),
        (("vertex_ai/gemini-3.8-flash",), False),
    ],
)
def test_a_gemini_body_for_an_alias_counts_as_chat_only_when_every_deployment_serves_it_through_the_adapter(
    served_models: tuple[str, ...], counted_as_chat: bool
) -> None:
    turns: Final = [{"role": role, "parts": [{"text": "ok"}]} for role in ("user", "model") * 100]
    messages: Final = [{"role": "user" if turn["role"] == "user" else "assistant", "content": "ok"} for turn in turns]

    counted: Final = count_input_tokens_for_model(
        request_body={"contents": turns}, model="team-assistant", served_models=served_models
    )

    assert counted == (
        litellm.token_counter(model="team-assistant", messages=messages)
        if counted_as_chat
        else litellm.token_counter(model="team-assistant", text="ok") * len(turns)
    )


_LONG_SECOND_SYSTEM_PART: Final = {
    "contents": [_user({"text": "Can I expense a taxi?"})],
    "systemInstruction": {"parts": [{"text": "Be brief."}, {"text": "Answer only from the travel policy. " * 200}]},
}
_MANY_SHORT_TURNS: Final = {"contents": [{"role": role, "parts": [{"text": "ok"}]} for role in ("user", "model") * 100]}


def test_a_gemini_body_counts_as_gemini_when_its_deployments_serve_it_natively_whatever_name_it_is_counted_as() -> None:
    counted: Final = count_input_tokens_for_model(
        request_body=_LONG_SECOND_SYSTEM_PART, model="gpt-5.6-sol", served_models=("vertex_ai/gemini-3.8-flash",)
    )

    assert counted is not None
    assert counted >= litellm.token_counter(model="gpt-5.6-sol", text="Answer only from the travel policy. " * 200)


@pytest.mark.parametrize(
    "request_body", [_LONG_SECOND_SYSTEM_PART, _MANY_SHORT_TURNS], ids=["native-count-larger", "chat-count-larger"]
)
def test_a_gemini_body_for_an_alias_mixing_native_and_adapter_deployments_holds_the_larger_count(
    request_body: dict[str, object],
) -> None:
    native: Final = count_input_tokens_for_model(
        request_body=request_body, model="team-assistant", served_models=("gemini/gemini-3.8-flash",)
    )
    adapted: Final = count_input_tokens_for_model(
        request_body=request_body, model="team-assistant", served_models=("anthropic/claude-sonnet-5-5",)
    )
    mixed: Final = count_input_tokens_for_model(
        request_body=request_body,
        model="team-assistant",
        served_models=("anthropic/claude-sonnet-5-5", "gemini/gemini-3.8-flash"),
    )

    assert native is not None and adapted is not None
    assert native != adapted
    assert mixed == max(native, adapted)


@pytest.mark.parametrize(
    "part",
    [
        pytest.param({"fileData": {"mimeType": "application/pdf", "fileUri": "https://files.example.invalid/a.pdf"}}, id="remote-pdf"),
        pytest.param({"fileData": {"mimeType": "image/png", "fileUri": "https://files.example.invalid/cat.png"}}, id="remote-image"),
        pytest.param({"fileData": {"fileUri": "gs://b/report.pdf"}}, id="remote-file-without-mime"),
        pytest.param({"inlineData": {"mimeType": "audio/wav", "data": _wav_base64(60)}}, id="inline-audio"),
        pytest.param({"inlineData": {"mimeType": "video/mp4", "data": "AAAA"}}, id="inline-video"),
    ],
)
def test_a_gemini_body_for_an_openai_deployment_with_media_the_chat_counter_cannot_read_is_unsized(
    part: dict[str, object],
) -> None:
    request_body: Final = {"contents": [_user({"text": "Describe it."}, part)]}

    assert count_input_tokens_for_model(request_body=request_body, model="openai/gpt-5.6-sol") is None


def test_a_gemini_body_for_an_openai_deployment_counts_an_inline_image_like_the_chat_request_it_becomes() -> None:
    contents: Final = [_user({"text": "Describe it."}, {"inlineData": {"mimeType": "image/png", "data": _PNG_PIXEL}})]
    image: Final = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_PNG_PIXEL}"}}
    messages: Final = [{"role": "user", "content": [{"type": "text", "text": "Describe it."}, image]}]

    assert count_input_tokens_for_model(
        request_body={"contents": contents}, model="openai/gpt-5.6-sol"
    ) == litellm.token_counter(model="openai/gpt-5.6-sol", messages=messages)


def test_a_gemini_body_an_openai_deployment_cannot_be_sent_is_left_unsized() -> None:
    assert count_input_tokens_for_model(request_body={"contents": "Fill the form."}, model="openai/gpt-5.6-sol") is None


def test_a_gemini_response_schema_for_an_openai_deployment_is_counted() -> None:
    schema: Final = {
        "type": "OBJECT",
        "properties": {f"field_{index}": {"type": "STRING", "description": "A customer note. " * 5} for index in range(10)},
    }
    contents: Final = [_user({"text": "Fill the form."})]
    capped: Final = {"maxOutputTokens": 64, "responseMimeType": "application/json"}

    with_schema: Final = count_input_tokens_for_model(
        request_body={"contents": contents, "generationConfig": capped | {"responseSchema": schema}},
        model="openai/gpt-5.6-sol",
    )
    without_schema: Final = count_input_tokens_for_model(
        request_body={"contents": contents, "generationConfig": capped}, model="openai/gpt-5.6-sol"
    )

    assert with_schema is not None and without_schema is not None
    assert with_schema - without_schema >= litellm.token_counter(model="openai/gpt-5.6-sol", text=json.dumps(schema))


def test_inline_gemini_audio_counts_by_its_duration() -> None:
    question: Final = {"text": "Transcribe this."}
    text_only: Final = _gemini_tokens(_user(question))
    two_seconds: Final = _gemini_tokens(_user(question, {"inlineData": {"mimeType": "audio/wav", "data": _wav_base64(2)}}))
    four_seconds: Final = _gemini_tokens(
        _user(question, {"inline_data": {"mime_type": "audio/wav", "data": _wav_base64(4)}})
    )

    assert text_only is not None and two_seconds is not None and four_seconds is not None
    assert two_seconds > text_only
    assert four_seconds - text_only == 2 * (two_seconds - text_only)


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param(
            {"text": "Check the weather first. " * 20, "functionCall": {"name": "get_weather", "args": {"city": "Paris"}}},
            id="text-beside-a-function-call",
        ),
        pytest.param(
            {"text": "", "functionResponse": {"name": "get_weather", "response": {"forecast": "sunny " * 200}}},
            id="empty-text-beside-a-function-response",
        ),
        pytest.param(
            {"text": "Transcribe this. " * 20, "inlineData": {"mimeType": "audio/wav", "data": _wav_base64(2)}},
            id="text-beside-inline-audio",
        ),
    ],
)
def test_a_gemini_part_carrying_several_fields_counts_each_like_its_own_part(fields: dict[str, object]) -> None:
    merged: Final = _gemini_tokens(_user(fields))

    assert merged is not None
    assert merged == _gemini_tokens(_user(*({key: value} for key, value in fields.items())))


_PNG_PIXEL: Final = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
        "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
    )
).decode()


@pytest.mark.parametrize(
    "media",
    [
        pytest.param({"inlineData": {"mimeType": "audio/wav", "data": _wav_base64(2)}}, id="audio"),
        pytest.param({"inlineData": {"mimeType": "image/png", "data": _PNG_PIXEL}}, id="image"),
    ],
)
def test_media_nested_in_a_gemini_function_response_counts_like_a_top_level_part(media: dict[str, object]) -> None:
    response: Final = {"name": "record", "response": {"status": "ok"}}

    nested: Final = _gemini_tokens(_user({"functionResponse": {**response, "parts": [media]}}))
    top_level: Final = _gemini_tokens(_user({"functionResponse": {**response, "parts": []}}, media))

    assert nested is not None
    assert nested == top_level


# Text tokens gemini-4-neon added to a request that carries media, read from its usageMetadata on AI Studio on
# 2026-12-25 (41 TEXT tokens for a 6-token prompt beside one image)
_GEMINI_MEDIA_PREAMBLE_TOKENS: Final = 35


def _gemini_media_tokens(media: dict[str, object], served: str = GEMINI_MODEL, **fields: object) -> int:
    question: Final = {"text": "Describe it."}

    def counted(*parts: object) -> int:
        tokens: Final = count_input_tokens_for_model(
            request_body={"contents": [_user(*parts)], **fields}, model=served, served_models=(served,)
        )
        assert tokens is not None
        return tokens

    return counted(question, media) - counted(question)


_IMAGE_FIELDS: Final = MappingProxyType(
    {
        "inlineData": {"mimeType": "image/png", "data": _PNG_PIXEL},
        "inline_data": {"mime_type": "image/png", "data": _PNG_PIXEL},
        "fileData": {"mimeType": "image/png", "fileUri": "gs://b/cat.png"},
        "file_data": {"mime_type": "image/png", "file_uri": "gs://b/cat.png"},
    }
)


def _image(field: str = "inlineData", resolution: object = None) -> dict[str, object]:
    image: Final = {field: _IMAGE_FIELDS[field]}
    return image if resolution is None else image | {"mediaResolution": {"level": resolution}}


@pytest.mark.parametrize("field", list(_IMAGE_FIELDS))
@pytest.mark.parametrize(
    ("resolution", "billed"),
    [
        # IMAGE tokens Vertex AI (gemini-3.8-flash) and AI Studio (gemini-3.8-flash, gemini-4-neon, gemini-4-carbon,
        # gemini-helium) billed for a 2400x1600 PNG at each level on 2026-12-25
        pytest.param(None, 1080, id="unspecified"),
        pytest.param("MEDIA_RESOLUTION_LOW", 260, id="low"),
        pytest.param("MEDIA_RESOLUTION_MEDIUM", 532, id="medium"),
        pytest.param("MEDIA_RESOLUTION_HIGH", 1080, id="high"),
        pytest.param("MEDIA_RESOLUTION_ULTRA_HIGH", 2166, id="ultra-high"),
    ],
)
def test_a_gemini_image_counts_at_least_what_gemini_bills_for_it_at_its_media_resolution(
    field: str, resolution: str | None, billed: int
) -> None:
    assert _gemini_media_tokens(_image(field, resolution)) >= billed + _GEMINI_MEDIA_PREAMBLE_TOKENS


def test_a_gemini_image_counts_more_at_each_higher_media_resolution() -> None:
    levels: Final = ("LOW", "MEDIUM", "HIGH", "ULTRA_HIGH")
    counts: Final = tuple(_gemini_media_tokens(_image(resolution=f"MEDIA_RESOLUTION_{level}")) for level in levels)

    assert counts == tuple(sorted(set(counts)))
    assert _gemini_media_tokens(_image()) == counts[2]


@pytest.mark.parametrize("config_field", ["generationConfig", "generation_config", "config"])
def test_a_gemini_part_media_resolution_wins_over_the_config_one(config_field: str) -> None:
    low_config: Final = {config_field: {"mediaResolution": "MEDIA_RESOLUTION_LOW"}}
    low_by_config: Final = _gemini_media_tokens(_image(), **low_config)

    assert low_by_config == _gemini_media_tokens(_image(resolution="MEDIA_RESOLUTION_LOW"))
    assert low_by_config < _gemini_media_tokens(_image())
    assert _gemini_media_tokens(_image(resolution="MEDIA_RESOLUTION_HIGH"), **low_config) == (
        _gemini_media_tokens(_image(resolution="MEDIA_RESOLUTION_HIGH"))
    )


@pytest.mark.parametrize(
    "part_resolution",
    [{"level": "MEDIA_RESOLUTION_UNSPECIFIED"}, {"level": None}, {}, "MEDIA_RESOLUTION_UNSPECIFIED"],
    ids=["unspecified-level", "null-level", "empty", "unspecified-string"],
)
def test_a_gemini_part_resolution_that_sets_no_level_keeps_the_config_one(part_resolution: object) -> None:
    high_config: Final = {"generationConfig": {"mediaResolution": "MEDIA_RESOLUTION_HIGH"}}

    for media in (_image(), _pdf_part(_REPORT_PAGES), _video(20)):
        assert _gemini_media_tokens(media | {"mediaResolution": part_resolution}, **high_config) == (
            _gemini_media_tokens(media, **high_config)
        )


def test_a_gemini_body_setting_media_resolution_under_two_config_names_counts_the_larger() -> None:
    both: Final = _gemini_media_tokens(
        _image(),
        generationConfig={"mediaResolution": "MEDIA_RESOLUTION_LOW"},
        generation_config={"media_resolution": "MEDIA_RESOLUTION_HIGH"},
    )

    assert both == _gemini_media_tokens(_image(resolution="MEDIA_RESOLUTION_HIGH"))


def _pdf_stream(data: bytes, fields: bytes = b"") -> bytes:
    return b"<< " + fields + f"/Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"


def _pdf_document(bodies: Sequence[bytes]) -> str:
    objects: Final = tuple(f"{n} 0 obj\n".encode() + body + b"\nendobj\n" for n, body in enumerate(bodies, start=1))
    header: Final = b"%PDF-1.4\n"
    offsets: Final = tuple(len(header) + sum(len(obj) for obj in objects[:index]) for index in range(len(objects)))
    xref: Final = f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode() + b"".join(
        f"{offset:010d} 00000 n \n".encode() for offset in offsets
    )
    trailer: Final = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{offsets[-1] + len(objects[-1])}\n%%EOF\n"
    ).encode()
    return base64.b64encode(header + b"".join(objects) + xref + trailer).decode()


def _pdf_base64(pages: Sequence[str]) -> str:
    page_ids: Final = range(4, 4 + 2 * len(pages), 2)
    kids: Final = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    page_objects: Final = tuple(
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
            + f"/Contents {page_id + 1} 0 R >>".encode(),
            _pdf_stream(stream),
        )
        for page_id, stream in zip(page_ids, (f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode() for text in pages))
    )
    return _pdf_document(
        (
            b"<< /Type /Catalog /Pages 2 0 R >>",
            f"<< /Type /Pages /Count {len(pages)} /Kids [ {kids} ] >>".encode(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            *(body for page in page_objects for body in page),
        )
    )


def _pdf_drawing_text_through_a_form_and_an_annotation(form_text: str, annotation_text: str) -> str:
    form: Final = b"/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
    return _pdf_document(
        (
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Count 1 /Kids [ 4 0 R ] >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> "
            b"/XObject << /Fm1 6 0 R >> >> /Contents 5 0 R /Annots [ 7 0 R ] >>",
            _pdf_stream(b"q /Fm1 Do Q"),
            _pdf_stream(f"BT /F1 12 Tf 72 720 Td ({form_text}) Tj ET".encode(), form),
            b"<< /Type /Annot /Subtype /FreeText /Rect [72 72 540 144] /AP << /N 8 0 R >> >>",
            _pdf_stream(f"BT /F1 10 Tf 2 2 Td ({annotation_text}) Tj ET".encode(), form),
        )
    )


def _pdf_drawing_forms(forms: int) -> str:
    form: Final = b"/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
    names: Final = " ".join(f"/Fm{index} {6 + index} 0 R" for index in range(forms))
    draws: Final = " ".join(f"q /Fm{index} Do Q" for index in range(forms)).encode()
    return _pdf_document(
        (
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Count 1 /Kids [ 4 0 R ] >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> "
            + f"/XObject << {names} >> >> /Contents 5 0 R >>".encode(),
            _pdf_stream(draws),
            *(_pdf_stream(f"BT /F1 12 Tf 72 720 Td (Cell {index}) Tj ET".encode(), form) for index in range(forms)),
        )
    )


def _pdf_part(pages: Sequence[str], resolution: object = None) -> dict[str, object]:
    pdf: Final = {"inlineData": {"mimeType": "application/pdf", "data": _pdf_base64(pages)}}
    return pdf if resolution is None else pdf | {"mediaResolution": {"level": resolution}}


_REPORT_PAGES: Final = (
    "Revenue grew eleven percent while churn fell to two percent.",
    "Operating margin held at thirty one percent for the third quarter.",
    "Headcount rose by forty engineers across the platform teams.",
)


@pytest.mark.parametrize(
    ("resolution", "billed_page_image"),
    [
        # IMAGE tokens per page Vertex AI and AI Studio billed gemini-3.8-flash and gemini-4-neon for a 5-page text PDF
        # on 2026-12-25 (2,600, 1,330 and 5,510 for the document)
        pytest.param(None, 520, id="unspecified"),
        pytest.param("MEDIA_RESOLUTION_LOW", 266, id="low"),
        pytest.param("MEDIA_RESOLUTION_HIGH", 1102, id="high"),
    ],
)
def test_an_inline_gemini_pdf_counts_each_page_image_and_its_text(
    resolution: str | None, billed_page_image: int
) -> None:
    page_text: Final = sum(litellm.token_counter(model=GEMINI_MODEL, text=page) for page in _REPORT_PAGES)

    assert _gemini_media_tokens(_pdf_part(_REPORT_PAGES, resolution)) >= (
        len(_REPORT_PAGES) * billed_page_image + page_text + _GEMINI_MEDIA_PREAMBLE_TOKENS
    )


def test_an_inline_gemini_pdf_holds_a_token_for_every_digit_of_its_text_because_gemini_bills_each_digit() -> None:
    # On 2026-12-25 gemini-4-neon on AI Studio billed 4,726 TEXT tokens for the native text of a 2-page ledger PDF
    # that LiteLLM's tokenizer counts at 2,867, since Gemini's tokenizer splits every digit, and gemini-4-hydrogen
    # billed a 20-page number table 540 IMAGE tokens a page and 103,307 TEXT tokens for 102,530 bytes of page text,
    # about 37 tokens a page past one per byte
    ledger: Final = tuple(f"{page} " + " ".join(f"{page}{row:06d}{row * 7919 % 10**9:09d}" for row in range(60)) for page in (1, 2))

    assert _gemini_media_tokens(_pdf_part(ledger)) >= (
        len(ledger) * (540 + 37) + sum(map(len, ledger)) + _GEMINI_MEDIA_PREAMBLE_TOKENS
    )


@pytest.mark.asyncio
async def test_a_gemini_body_with_an_inline_pdf_is_counted_without_blocking_the_event_loop() -> None:
    request_body: Final = {"contents": [_user({"text": "Summarize it."}, _pdf_part(_REPORT_PAGES))]}

    counting: Final = asyncio.create_task(
        count_input_tokens(request_body=request_body, raw_body=None, models=(GEMINI_MODEL,))
    )
    await asyncio.sleep(0)

    assert not counting.done()
    assert (await counting)[GEMINI_MODEL] == count_input_tokens_for_model(request_body=request_body, model=GEMINI_MODEL)


@pytest.mark.parametrize(("forms", "sized"), [(256, True), (257, False)])
def test_an_inline_gemini_pdf_with_more_xobjects_than_one_request_reads_is_unsized(forms: int, sized: bool) -> None:
    pdf: Final = {"inlineData": {"mimeType": "application/pdf", "data": _pdf_drawing_forms(forms)}}

    assert (_gemini_tokens(_user({"text": "Summarize it."}, pdf)) is not None) is sized


def test_text_an_inline_gemini_pdf_draws_through_a_form_or_an_annotation_counts_like_page_text() -> None:
    form_text: Final = "Quarterly revenue by region and segment. " * 80
    annotation_text: Final = "Reviewer note on the revenue table. " * 60
    pdf: Final = _pdf_drawing_text_through_a_form_and_an_annotation(form_text, annotation_text)

    assert _gemini_media_tokens({"inlineData": {"mimeType": "application/pdf", "data": pdf}}) >= (
        520 + len(form_text) + len(annotation_text) + _GEMINI_MEDIA_PREAMBLE_TOKENS
    )


@pytest.mark.parametrize(("pages", "sized"), [(1000, True), (1001, False)])
def test_an_inline_gemini_pdf_past_the_thousand_pages_gemini_reads_is_unsized_rather_than_read(
    pages: int, sized: bool
) -> None:
    counted: Final = _gemini_tokens(_user({"text": "Summarize it."}, _pdf_part(tuple(f"Page {page}." for page in range(pages)))))

    assert (counted is not None) is sized


@pytest.mark.parametrize(("images", "sized"), [(1, True), (2, False)])
def test_a_gemini_media_count_that_reaches_the_served_model_window_is_unsized(
    monkeypatch: pytest.MonkeyPatch, images: int, sized: bool
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "gemini/gemini-small-window",
        {"litellm_provider": "gemini", "mode": "chat", "max_input_tokens": 2_000, "input_cost_per_token": 1e-06},
    )

    counted: Final = count_input_tokens_for_model(
        request_body={"contents": [_user({"text": "Compare them."}, *(_image("fileData") for _ in range(images)))]},
        model="gemini-small-window",
        served_models=("gemini/gemini-small-window",),
    )

    assert (counted is not None) is sized


def test_each_page_of_an_inline_gemini_pdf_adds_its_page_image_and_its_text() -> None:
    two_pages: Final = _gemini_media_tokens(_pdf_part(_REPORT_PAGES[:2]))
    three_pages: Final = _gemini_media_tokens(_pdf_part(_REPORT_PAGES))

    assert three_pages - two_pages >= 520 + litellm.token_counter(model=GEMINI_MODEL, text=_REPORT_PAGES[2])


@pytest.mark.parametrize("level", ["MEDIA_RESOLUTION_SUPER_HIGH", 7])
def test_a_gemini_media_resolution_level_gemini_does_not_list_counts_the_largest(level: object) -> None:
    assert _gemini_media_tokens(_image(resolution=level)) == (
        _gemini_media_tokens(_image(resolution="MEDIA_RESOLUTION_ULTRA_HIGH"))
    )
    assert _gemini_media_tokens(_pdf_part(_REPORT_PAGES[:1], level)) == (
        _gemini_media_tokens(_pdf_part(_REPORT_PAGES[:1], "MEDIA_RESOLUTION_HIGH"))
    )


def _mp4_box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), box_type) + payload


def _mp4_base64(seconds: int, track_seconds: int | None = None, fragmented: bool = False) -> str:
    times: Final = struct.pack(">IIIII", 0, 0, 0, 1000, seconds * 1000)
    track: Final = (
        b""
        if track_seconds is None
        else _mp4_box(
            b"trak",
            _mp4_box(b"tkhd", struct.pack(">IIIIII", 0, 0, 0, 1, 0, track_seconds * 1000) + b"\x00" * 60)
            + _mp4_box(b"mdia", _mp4_box(b"mdhd", struct.pack(">IIIII", 0, 0, 0, 1000, track_seconds * 1000) + b"\x00" * 4)),
        )
    )
    extends: Final = _mp4_box(b"mvex", _mp4_box(b"trex", b"\x00" * 24)) if fragmented else b""
    movie: Final = _mp4_box(b"moov", _mp4_box(b"mvhd", times + b"\x00" * 80) + track + extends)
    return base64.b64encode(_mp4_box(b"ftyp", b"isom\x00\x00\x02\x00") + movie).decode()


def _video(seconds: int, **fields: object) -> dict[str, object]:
    return {"inlineData": {"mimeType": "video/mp4", "data": _mp4_base64(seconds)}} | fields


@pytest.mark.parametrize(
    ("served", "seconds", "fields", "billed"),
    [
        # Input tokens an MP4 with a soundtrack added on 2026-12-25. On Vertex AI gemini-3.8-flash billed a 20 s clip
        # 1,320 VIDEO and 500 AUDIO tokens, 2,640 and 500 at 2 fps, 5,280 and 500 at HIGH, and a 60 s clip at 0.25 fps
        # 990 and 1,500. On AI Studio gemini-4-neon billed 2,020 VIDEO and 113 timestamp TEXT tokens, 3,680 and 153,
        # 5,980 and 113, and 2,865 and 183
        pytest.param("vertex_ai/gemini-3.8-flash", 20, {}, 1820, id="flash-defaults"),
        pytest.param("vertex_ai/gemini-3.8-flash", 20, {"videoMetadata": {"fps": 2}}, 3140, id="flash-two-fps"),
        pytest.param(
            "vertex_ai/gemini-3.8-flash",
            20,
            {"mediaResolution": {"level": "MEDIA_RESOLUTION_HIGH"}},
            5780,
            id="flash-high",
        ),
        pytest.param("vertex_ai/gemini-3.8-flash", 60, {"videoMetadata": {"fps": 0.25}}, 2490, id="flash-quarter-fps"),
        pytest.param("gemini/gemini-4-neon", 20, {}, 2133, id="neon-defaults"),
        pytest.param("gemini/gemini-4-neon", 20, {"video_metadata": {"fps": "2"}}, 3833, id="neon-two-fps-as-a-string"),
        pytest.param(
            "gemini/gemini-4-neon", 20, {"mediaResolution": {"level": "MEDIA_RESOLUTION_HIGH"}}, 6093, id="neon-high"
        ),
        pytest.param("gemini/gemini-4-neon", 60, {"videoMetadata": {"fps": 0.25}}, 3048, id="neon-quarter-fps"),
    ],
)
def test_an_inline_gemini_video_counts_at_least_what_gemini_bills_for_its_frames_and_soundtrack(
    served: str, seconds: int, fields: dict[str, object], billed: int
) -> None:
    assert _gemini_media_tokens(_video(seconds, **fields), served=served) >= billed


def test_a_gemini_video_soundtrack_counts_as_the_text_tokens_its_audio_price_buys(monkeypatch: pytest.MonkeyPatch) -> None:
    def priced(audio_price: float) -> dict[str, object]:
        return {
            "litellm_provider": "gemini",
            "mode": "chat",
            "input_cost_per_token": 5e-07,
            "input_cost_per_audio_token": audio_price,
            "max_input_tokens": 1_000_000,
        }

    monkeypatch.setitem(litellm.model_cost, "gemini/gemini-flat-audio", priced(5e-07))
    monkeypatch.setitem(litellm.model_cost, "gemini/gemini-dear-audio", priced(1e-06))
    flat: Final = _gemini_media_tokens(_video(20), served="gemini/gemini-flat-audio")
    dear: Final = _gemini_media_tokens(_video(20), served="gemini/gemini-dear-audio")

    assert dear - flat == 20 * audio_token_rate(("gemini/gemini-dear-audio",), None)


def test_a_gemini_video_counts_the_longest_length_its_movie_track_and_media_headers_record() -> None:
    plain: Final = _gemini_media_tokens(_video(20))
    short_movie_header: Final = {"inlineData": {"mimeType": "video/mp4", "data": _mp4_base64(1, track_seconds=20)}}

    assert _gemini_media_tokens(short_movie_header) == plain


def test_a_fragmented_gemini_video_is_unsized_since_its_headers_record_only_the_first_fragment() -> None:
    fragmented: Final = {"inlineData": {"mimeType": "video/mp4", "data": _mp4_base64(2, track_seconds=2, fragmented=True)}}

    assert _gemini_tokens(_user({"text": "Describe it."}, fragmented)) is None


def test_a_longer_gemini_video_counts_more() -> None:
    assert _gemini_media_tokens(_video(40)) > _gemini_media_tokens(_video(20)) > _gemini_media_tokens(_video(3))


@pytest.mark.parametrize("fps", [0, -1, "fast", True])
def test_a_gemini_video_frame_rate_gemini_rejects_leaves_the_body_unsized(fps: object) -> None:
    assert _gemini_tokens(_user({"text": "Describe it."}, _video(20, videoMetadata={"fps": fps}))) is None


def test_media_for_a_name_no_provider_serves_is_unsized() -> None:
    counted: Final = count_input_tokens_for_model(
        request_body={"contents": [_user({"text": "Describe it."}, _image())]},
        model="vision-notes",
        served_models=("vision-notes",),
    )

    assert counted is None


@pytest.mark.parametrize(
    "media",
    [
        pytest.param(_image(), id="image"),
        pytest.param(_pdf_part(_REPORT_PAGES[:1]), id="pdf"),
        pytest.param(_video(3), id="video"),
    ],
)
@pytest.mark.parametrize(
    "served",
    [("gemini/gemini-tiled-vision",), ("gemini/gemini-3.8-flash", "gemini/gemini-tiled-vision")],
    ids=["alone", "beside-a-gemini-3-deployment"],
)
def test_media_routing_may_send_to_a_gemini_model_that_takes_no_part_media_resolution_is_unsized(
    monkeypatch: pytest.MonkeyPatch, media: dict[str, object], served: tuple[str, ...]
) -> None:
    monkeypatch.setitem(litellm.model_cost, "gemini/gemini-tiled-vision", {"supports_part_media_resolution": False})

    counted: Final = count_input_tokens_for_model(
        request_body={"contents": [_user({"text": "Describe it."}, media)]},
        model="vision-group",
        served_models=served,
    )

    assert counted is None


@pytest.mark.parametrize(
    ("part", "fields"),
    [
        pytest.param({"inlineData": {"mimeType": "image/gif", "data": _PNG_PIXEL}}, {}, id="inline-gif"),
        pytest.param(
            {"inline_data": {"mime_type": "application/pdf", "data": base64.b64encode(b"%PDF-1.4").decode()}},
            {},
            id="inline-pdf",
        ),
        pytest.param({"inlineData": {"mimeType": "video/mp4", "data": "AAAA"}}, {}, id="inline-video"),
        pytest.param({"inlineData": {"mimeType": "text/plain", "data": "aGVsbG8="}}, {}, id="inline-text-file"),
        pytest.param({"inlineData": "not-an-object"}, {}, id="malformed-inline-data"),
        pytest.param(
            {"inlineData": {"mimeType": "audio/aac", "data": base64.b64encode(b"\xff\xf1" * 4000).decode()}},
            {},
            id="audio-without-a-readable-duration",
        ),
        pytest.param({"file_data": {"mime_type": "video/mp4", "file_uri": "gs://b/clip.mp4"}}, {}, id="file-video"),
        pytest.param({"fileData": {"mimeType": "application/pdf", "fileUri": "gs://b/r.pdf"}}, {}, id="file-pdf"),
        pytest.param({"inlineData": {"mimeType": "video/webm", "data": "GkXfow=="}}, {}, id="video-without-a-duration"),
        pytest.param({"inlineData": {"mimeType": "video/mp4", "data": "not base64!"}}, {}, id="video-not-base64"),
        pytest.param({"fileData": {"fileUri": "gs://b/report.pdf"}}, {}, id="file-without-mime"),
        pytest.param(
            {"functionResponse": {"name": "snap", "response": {}, "parts": [{"fileData": {"mimeType": "video/mp4", "fileUri": "gs://b/a.mp4"}}]}},
            {},
            id="file-video-in-function-response",
        ),
        pytest.param({"text": "Search it."}, {"tools": [{"googleSearch": {}}]}, id="google-search-tool"),
        pytest.param({"text": "Read it."}, {"tools": [{"urlContext": {}}]}, id="url-context-tool"),
        pytest.param(
            {"text": "Run it."},
            {"tools": [{"functionDeclarations": [{"name": "f"}], "codeExecution": {}}]},
            id="code-execution-beside-functions",
        ),
    ],
)
def test_a_gemini_body_with_input_google_sizes_on_its_side_is_unsized(
    part: dict[str, object], fields: dict[str, object]
) -> None:
    assert _gemini_tokens(_user({"text": "Describe it."}, part), **fields) is None


@pytest.mark.asyncio
async def test_a_gemini_body_with_a_raw_body_is_counted_in_python_when_rust_declines_it() -> None:
    request_body: Final = {"contents": [_user({"text": "Explain photosynthesis to a ten year old. " * 30})]}

    counts: Final = await count_input_tokens(
        request_body=request_body, raw_body=json.dumps(request_body).encode(), models=(GEMINI_MODEL,)
    )

    assert counts == {GEMINI_MODEL: count_input_tokens_for_model(request_body=request_body, model=GEMINI_MODEL)}
    assert counts[GEMINI_MODEL] > 0


def test_input_audio_requests_reserve_at_least_the_serialised_fallback() -> None:
    """Budget reservation prices an ``input_audio`` block at the text rate, so audio-bearing requests keep the
    serialised-messages reservation they had before token_counter could count the block (#38459)."""
    model: Final = "gpt-4o-audio-preview"
    audio_b64: Final = base64.b64encode(bytes(range(256)) * 400).decode()
    audio_messages: Final = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Transcribe this recording."},
                {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "mp3"}},
            ],
        }
    ]
    text_messages: Final = [{"role": "user", "content": "Transcribe this recording."}]

    audio_count: Final = count_input_tokens_for_model(request_body={"messages": audio_messages}, model=model)
    fallback: Final = _count_text_tokens(model=model, text=audio_messages)
    text_count: Final = count_input_tokens_for_model(request_body={"messages": text_messages}, model=model)

    assert audio_count is not None, "an audio-bearing request must still be countable"
    assert fallback > 0, "the serialised fallback must see the base64 payload"
    assert audio_count >= fallback, (
        f"audio request reserved {audio_count} tokens, below the pre-#38459 fallback of {fallback}"
    )
    assert text_count is not None
    assert text_count < fallback, "a text-only request must not be floored"
