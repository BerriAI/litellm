"""Tests for input-token counting shared across the reservation path's models."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import struct
import wave
from collections.abc import Callable, Mapping
from functools import partial
from random import Random
from types import MappingProxyType
from typing import Final

import pytest

import litellm
from litellm.constants import BUDGET_HOLD_MAX_PDF_WORK, PDF_DATA_URL_PREFIX
from litellm.litellm_core_utils.token_counter import calculate_img_tokens, estimate_image_tokens, max_input_tokens
from litellm.proxy.spend_tracking.input_tokens import (
    TOKENIZE_OFF_EVENT_LOOP_MIN_CHARS,
    _count_text_tokens,
    _Counting,
    count_input_token_bounds,
    count_input_tokens,
    count_input_tokens_for_model,
    count_unread_input_tokens,
    models_counted_for,
)
from litellm.responses.litellm_completion_transformation.transformation import tool_output_to_chat_content
from litellm.router import Router
from tests.unit.litellm_core_utils.handbuilt_pdf import pdf_base64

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


def _pdf_base64(page_count: int) -> str:
    stream: Final = b"BT /F1 12 Tf 72 720 Td (Revenue grew eleven percent while churn fell.) Tj ET"
    page_ids: Final = range(5, 5 + page_count)
    page: Final = (
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
        b"/Contents 4 0 R >>"
    )
    bodies: Final = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Count {page_count} /Kids [ {' '.join(f'{n} 0 R' for n in page_ids)} ] >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
        *(page for _ in page_ids),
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
    pdf: Final = _pdf_base64(page_count=1)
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


@pytest.mark.parametrize("model", [CL100K_MODEL, "claude-sonnet-5-5"])
@pytest.mark.asyncio
async def test_history_before_a_compaction_item_beside_a_prompt_template_is_not_held(model: str) -> None:
    compacted_body: Final = {
        "model": model,
        "prompt": {"id": "pmpt_template"},
        "input": [_COMPACTION_ITEM, _TURN_AFTER_COMPACTION],
    }
    full_body: Final = compacted_body | {
        "input": [{"role": "user", "content": "Plan a Tokyo trip. " * 500}, _COMPACTION_ITEM, _TURN_AFTER_COMPACTION]
    }

    assert await count_unread_input_tokens(full_body, (model,)) == await count_unread_input_tokens(
        compacted_body, (model,)
    )
    assert await count_input_token_bounds(full_body, (model,)) == await count_input_token_bounds(
        compacted_body, (model,)
    )


@pytest.mark.parametrize("model", ["gpt-4o-mini", "claude-sonnet-5-5"])
@pytest.mark.asyncio
async def test_an_image_in_responses_input_beside_a_prompt_template_is_held_like_the_same_input_alone(
    model: str,
) -> None:
    image: Final = {"type": "input_image", "image_url": "https://example.com/cat.png", "detail": "high"}

    def responses_input(*parts: Mapping[str, object]) -> dict[str, object]:
        return {"input": [{"role": "user", "content": [{"type": "input_text", "text": "Describe it."}, *parts]}]}

    template: Final = {"prompt": {"id": "pmpt_template"}}
    beside: Final = await count_unread_input_tokens(template | responses_input(image), (model,))
    beside_without: Final = await count_unread_input_tokens(template | responses_input(), (model,))
    alone: Final = await count_input_tokens(request_body=responses_input(image), raw_body=None, models=(model,))
    alone_without: Final = await count_input_tokens(request_body=responses_input(), raw_body=None, models=(model,))
    bound_beside: Final = await count_input_token_bounds(template | responses_input(image), (model,))
    bound_beside_without: Final = await count_input_token_bounds(template | responses_input(), (model,))
    bound_alone: Final = await count_input_token_bounds(responses_input(image), (model,))
    bound_alone_without: Final = await count_input_token_bounds(responses_input(), (model,))

    assert beside[model] - beside_without[model] == alone[model] - alone_without[model]
    assert bound_beside[model] - bound_beside_without[model] == bound_alone[model] - bound_alone_without[model]


def _image_in_a_message(image: str) -> list[object]:
    parts: Final = [{"type": "input_text", "text": "Describe it."}, {"type": "input_image", "image_url": image}]
    return [{"role": "user", "content": parts}]


def _image_in_a_function_call_output(image: str) -> list[object]:
    return [
        {"type": "function_call", "call_id": "call_1", "name": "screenshot", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_1", "output": [{"type": "input_image", "image_url": image}]},
    ]


def _image_in_a_computer_call_output(image: str) -> list[object]:
    screenshot: Final = {"type": "computer_screenshot", "image_url": image}
    return [{"type": "computer_call_output", "call_id": "call_1", "output": screenshot}]


def _responses_image_body(image_bytes: int, image_input: Callable[[str], list[object]]) -> dict[str, object]:
    image: Final = f"data:image/png;base64,{base64.b64encode(b'x' * image_bytes).decode()}"
    return {"input": image_input(image)}


@pytest.mark.parametrize(
    "image_input", [_image_in_a_message, _image_in_a_function_call_output, _image_in_a_computer_call_output]
)
@pytest.mark.asyncio
async def test_a_responses_image_is_counted_and_bounded_at_the_same_count_whatever_its_size(
    image_input: Callable[[str], list[object]],
) -> None:
    model: Final = "claude-sonnet-5-5"
    small: Final = _responses_image_body(3, image_input)
    large: Final = _responses_image_body(300_000, image_input)

    small_count: Final = await count_input_tokens(request_body=small, raw_body=None, models=(model,))
    large_count: Final = await count_input_tokens(request_body=large, raw_body=None, models=(model,))
    small_bound: Final = await count_input_token_bounds(small, (model,))
    large_bound: Final = await count_input_token_bounds(large, (model,))

    assert small_count == large_count
    assert small_bound == large_bound


def _png_header_data_url(width: int, height: int) -> str:
    ihdr: Final = struct.pack(">II", width, height) + bytes((8, 6, 0, 0, 0))
    png: Final = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + bytes(4)
    return f"data:image/png;base64,{base64.b64encode(png).decode()}"


@pytest.mark.parametrize(
    ("model", "image_url", "detail"),
    [
        ("gpt-4o-mini", "https://example.com/cat.png", "low"),
        ("gpt-4o", "https://example.com/cat.png", "low"),
        ("gpt-4o-mini", _png_header_data_url(2048, 2048), "original"),
        ("claude-sonnet-5-5", _png_header_data_url(2048, 2048), "auto"),
    ],
)
@pytest.mark.asyncio
async def test_a_responses_image_is_held_at_least_at_the_serving_models_image_estimate(
    model: str, image_url: str, detail: str
) -> None:
    text: Final = {"type": "input_text", "text": "Describe it."}
    image: Final = {"type": "input_image", "image_url": image_url, "detail": detail}
    with_image: Final = {"input": [{"role": "user", "content": [text, image]}]}
    without_image: Final = {"input": [{"role": "user", "content": [text]}]}

    counted: Final = await count_input_tokens(request_body=with_image, raw_body=None, models=(model,))
    text_only: Final = await count_input_tokens(request_body=without_image, raw_body=None, models=(model,))
    image_tokens: Final = counted[model] - text_only[model]

    assert image_tokens >= estimate_image_tokens(model, image_url, detail)
    assert image_tokens >= calculate_img_tokens(data=image_url, mode="low" if detail == "low" else "auto")


@pytest.mark.parametrize(
    ("model", "served_models", "image_url", "detail", "billed"),
    [
        ("gemini/gemini-3.1-pro-preview", (), _png_header_data_url(384, 384), "auto", 1120),
        ("vertex_ai/gemini-3-flash-preview", (), "https://example.com/cat.png", "low", 1120),
        ("team-vision", ("gemini/gemini-3.1-pro-preview",), _png_header_data_url(64, 64), "high", 1120),
        ("gemini/gemini-3.1-pro-preview", (), _png_header_data_url(384, 384), "ultra_high", 2240),
    ],
)
@pytest.mark.asyncio
async def test_a_responses_image_on_gemini_is_held_at_least_at_what_gemini_bills_per_image(
    model: str, served_models: tuple[str, ...], image_url: str, detail: str, billed: int
) -> None:
    text: Final = {"type": "input_text", "text": "Describe it."}
    image: Final = {"type": "input_image", "image_url": image_url, "detail": detail}
    with_image: Final = {"input": [{"role": "user", "content": [text, image]}]}
    without_image: Final = {"input": [{"role": "user", "content": [text]}]}

    counted: Final = await count_input_tokens(
        request_body=with_image, raw_body=None, models=(model,), served_models=served_models
    )
    text_only: Final = await count_input_tokens(
        request_body=without_image, raw_body=None, models=(model,), served_models=served_models
    )

    # Gemini 3 bills 1,120 tokens per image at its default media resolution and 2,240 at ultra_high,
    # https://ai.google.dev/gemini-api/docs/media-resolution (read 2026-12-10)
    assert counted[model] - text_only[model] >= billed


@pytest.mark.asyncio
async def test_a_responses_image_is_held_at_the_url_and_detail_the_bridge_forwards() -> None:
    model: Final = "gpt-4o-mini"
    image_url: Final = _png_header_data_url(2048, 2048)
    nested: Final = {"type": "input_image", "image_url": {"url": image_url, "detail": "high"}, "detail": "low"}
    flat: Final = {"type": "input_image", "image_url": image_url, "detail": "high"}

    async def held(image: Mapping[str, object]) -> int:
        body: Final = {"input": [{"role": "user", "content": [{"type": "input_text", "text": "Describe it."}, image]}]}
        return (await count_input_tokens(request_body=body, raw_body=None, models=(model,)))[model]

    assert await held(nested) == await held(flat)


@pytest.mark.parametrize("model", ["gpt-4o-mini", "claude-sonnet-5-5"])
@pytest.mark.asyncio
async def test_an_image_url_part_in_responses_input_is_held_like_the_same_input_image(model: str) -> None:
    image_url: Final = "https://example.com/cat.png"
    as_image_url: Final = {"type": "image_url", "image_url": {"url": image_url, "detail": "high"}}
    as_input_image: Final = {"type": "input_image", "image_url": image_url, "detail": "high"}

    async def held(image: Mapping[str, object]) -> tuple[int, int]:
        body: Final = {"input": [{"role": "user", "content": [{"type": "input_text", "text": "Describe it."}, image]}]}
        counted: Final = await count_input_tokens(request_body=body, raw_body=None, models=(model,))
        bound: Final = await count_input_token_bounds(body, (model,))
        return counted[model], bound[model]

    assert await held(as_image_url) == await held(as_input_image)


_RASTER_IMAGE: Final = (
    b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 "
    b"/Length 1 >>\nstream\n\x00\nendstream"
)


@pytest.mark.parametrize("detail", [None, "low", "high"])
@pytest.mark.parametrize("model", ["gpt-4o-mini", "gpt-5.4-nano", "gpt-5.5"])
@pytest.mark.asyncio
async def test_a_responses_pdf_page_drawing_an_image_is_held_at_least_like_the_largest_image_the_model_bills(
    model: str, detail: str | None
) -> None:
    pdf: Final = pdf_base64(
        ("Chart below.",), 612, 792, xobjects=(_RASTER_IMAGE,), drawing=b" q 612 0 0 792 0 0 cm /X0 Do Q"
    )
    with_pdf: Final = {
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_file",
                        "filename": "r.pdf",
                        "file_data": f"{PDF_DATA_URL_PREFIX}{pdf}",
                        **({} if detail is None else {"detail": detail}),
                    }
                ],
            }
        ]
    }
    without_pdf: Final = {"input": [{"role": "user", "content": []}]}

    counted: Final = await count_input_tokens(request_body=with_pdf, raw_body=None, models=(model,))
    counted_without: Final = await count_input_tokens(request_body=without_pdf, raw_body=None, models=(model,))

    assert counted[model] - counted_without[model] >= max(
        estimate_image_tokens(model, "", image_detail) for image_detail in ("low", "high", "original")
    )


@pytest.mark.parametrize("model", ["gpt-4o-mini", "claude-sonnet-5-5"])
@pytest.mark.parametrize(
    "tool_output",
    [
        {"type": "function_call_output", "call_id": "call_1", "output": [{"type": "input_image", "file_id": "file-1"}]},
        {"type": "computer_call_output", "call_id": "call_1", "output": {"type": "computer_screenshot", "file_id": "file-1"}},
    ],
    ids=["function_call_output", "computer_call_output"],
)
@pytest.mark.asyncio
async def test_an_uploaded_image_in_a_tool_output_is_held_at_least_like_the_same_image_in_a_message(
    model: str, tool_output: dict[str, object]
) -> None:
    text: Final = {"role": "user", "content": [{"type": "input_text", "text": "Describe it."}]}
    image: Final = {"type": "input_image", "file_id": "file-1"}
    in_a_message: Final = {"input": [{"role": "user", "content": [*text["content"], image]}]}
    in_a_tool_output: Final = {"input": [text, tool_output]}

    message_count: Final = await count_input_tokens(request_body=in_a_message, raw_body=None, models=(model,))
    tool_output_count: Final = await count_input_tokens(request_body=in_a_tool_output, raw_body=None, models=(model,))

    assert tool_output_count[model] >= message_count[model]


@pytest.mark.parametrize("part_type", [["input_image"], {"name": "input_image"}])
@pytest.mark.parametrize("model", [CL100K_MODEL, "claude-sonnet-5-5"])
@pytest.mark.asyncio
async def test_a_responses_part_whose_type_is_not_a_string_still_gets_a_count_and_a_bound(
    part_type: object, model: str
) -> None:
    part: Final = {"type": part_type, "text": "Describe it."}
    body: Final = {
        "input": [
            {"role": "user", "content": [part]},
            {"type": "function_call_output", "call_id": "call_1", "output": [part]},
            {"type": "computer_call_output", "call_id": "call_2", "output": part},
        ]
    }

    counted: Final = await count_input_tokens(request_body=body, raw_body=None, models=(model,))
    bound: Final = await count_input_token_bounds(body, (model,))

    assert isinstance(counted[model], int)
    assert isinstance(bound[model], int)


def _pdf_upload_bodies(with_pdf: bool) -> tuple[dict[str, object], dict[str, object]]:
    pdf: Final = f"data:application/pdf;base64,{_pdf_base64(page_count=1)}"
    responses_file: Final = ({"type": "input_file", "filename": "report.pdf", "file_data": pdf},) if with_pdf else ()
    chat_file: Final = ({"type": "file", "file": {"filename": "report.pdf", "file_data": pdf}},) if with_pdf else ()
    responses: Final = {
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "Sum."}, *responses_file]}]
    }
    chat: Final = {"messages": [{"role": "user", "content": [{"type": "text", "text": "Sum."}, *chat_file]}]}
    return responses, chat


@pytest.mark.parametrize("model", [CL100K_MODEL, "claude-sonnet-5-5"])
@pytest.mark.asyncio
async def test_a_responses_pdf_upload_adds_what_the_same_pdf_adds_to_a_chat_completion(model: str) -> None:
    responses_with, chat_with = _pdf_upload_bodies(with_pdf=True)
    responses_without, chat_without = _pdf_upload_bodies(with_pdf=False)

    async def added_by_pdf(with_pdf: dict[str, object], without_pdf: dict[str, object]) -> tuple[int, int]:
        counted: Final = await count_input_tokens(request_body=with_pdf, raw_body=None, models=(model,))
        counted_without: Final = await count_input_tokens(request_body=without_pdf, raw_body=None, models=(model,))
        bound: Final = await count_input_token_bounds(with_pdf, (model,))
        bound_without: Final = await count_input_token_bounds(without_pdf, (model,))
        return counted[model] - counted_without[model], bound[model] - bound_without[model]

    assert await added_by_pdf(responses_with, responses_without) == await added_by_pdf(chat_with, chat_without)


@pytest.mark.parametrize("model", [CL100K_MODEL, "claude-sonnet-5-5"])
@pytest.mark.parametrize("surface", [0, 1], ids=["responses", "chat"])
@pytest.mark.asyncio
async def test_a_small_request_with_an_inline_pdf_is_counted_off_the_event_loop(model: str, surface: int) -> None:
    body: Final = _pdf_upload_bodies(with_pdf=True)[surface]
    assert len(json.dumps(body)) < TOKENIZE_OFF_EVENT_LOOP_MIN_CHARS
    counting: Final = asyncio.create_task(count_input_tokens(request_body=body, raw_body=None, models=(model,)))
    bounding: Final = asyncio.create_task(count_input_token_bounds(body, (model,)))
    await asyncio.sleep(0)

    assert not counting.done() and not bounding.done()
    assert (await counting)[model] > 0 and (await bounding)[model] > 0


_FORTY_PAGE_PDF: Final = f"{PDF_DATA_URL_PREFIX}{_pdf_base64(page_count=40)}"


@pytest.mark.parametrize("model", [CL100K_MODEL, "claude-sonnet-5-5"])
@pytest.mark.parametrize(
    ("same_pdf", "as_a_file"),
    [
        (
            {"type": "input_image", "image_url": _FORTY_PAGE_PDF},
            {"type": "input_file", "file_data": _FORTY_PAGE_PDF},
        ),
        (
            {"type": "input_file", "file": {"filename": "r.pdf", "file_data": _FORTY_PAGE_PDF}},
            {"type": "input_file", "filename": "r.pdf", "file_data": _FORTY_PAGE_PDF},
        ),
    ],
    ids=["as_an_image_url", "nested_under_file"],
)
@pytest.mark.asyncio
async def test_a_pdf_in_another_shape_responses_accepts_is_held_like_the_same_pdf_sent_as_a_file(
    model: str, same_pdf: Mapping[str, object], as_a_file: Mapping[str, object]
) -> None:
    async def held(part: Mapping[str, object]) -> tuple[int, int]:
        body: Final = {"input": [{"role": "user", "content": [{"type": "input_text", "text": "Sum."}, part]}]}
        counted: Final = await count_input_tokens(request_body=body, raw_body=None, models=(model,))
        bound: Final = await count_input_token_bounds(body, (model,))
        return counted[model], bound[model]

    assert await held(same_pdf) == await held(as_a_file)


def _pdf_with_a_form_drawn_on_its_page(form_operations: int) -> str:
    form_stream: Final = b"BT /F1 12 Tf 72 700 Td (Appendix row.) Tj ET " * (form_operations // 5)
    form: Final = (
        b"<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
        + f"/Length {len(form_stream)} >>\nstream\n".encode()
        + form_stream
        + b"\nendstream"
    )
    return f"data:application/pdf;base64,{pdf_base64(('Cover page.',), xobjects=(form,), drawing=b' /X0 Do')}"


def _chat_pdf(pdf: str) -> dict[str, object]:
    return {"messages": [{"role": "user", "content": [{"type": "file", "file": {"filename": "r.pdf", "file_data": pdf}}]}]}


def _responses_pdf(pdf: str) -> dict[str, object]:
    return {"input": [{"role": "user", "content": [{"type": "input_file", "filename": "r.pdf", "file_data": pdf}]}]}


def _anthropic_tool_result_pdf(pdf: str) -> dict[str, object]:
    document: Final = {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": pdf.removeprefix(PDF_DATA_URL_PREFIX)},
    }
    return {"messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [document]}]}]}


def _responses_tool_output_pdf(pdf: str) -> dict[str, object]:
    pdf_part: Final = {"type": "input_file", "filename": "r.pdf", "file_data": pdf}
    return {
        "input": [
            {"type": "function_call", "call_id": "call_1", "name": "fetch", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": [pdf_part]},
        ]
    }


_PDFS: Final = pytest.mark.parametrize(
    "pdf",
    [_FORTY_PAGE_PDF, _pdf_with_a_form_drawn_on_its_page(form_operations=200)],
    ids=["forty_text_pages", "one_page_drawing_a_form"],
)


def _counted_within(body: dict[str, object], model: str) -> Callable[[int], int | None]:
    return lambda max_pdf_work: count_input_tokens_for_model(
        request_body=body, model=model, counting=_Counting(max_pdf_work=max_pdf_work)
    )


def _least_pdf_work_that_counts(counted: Callable[[int], int | None], low: int = 0, high: int = 10**7) -> int:
    if high - low <= 1:
        return high
    middle: Final = (low + high) // 2
    if counted(middle) is None:
        return _least_pdf_work_that_counts(counted, middle, high)
    return _least_pdf_work_that_counts(counted, low, middle)


@pytest.mark.parametrize("model", [CL100K_MODEL, "claude-sonnet-5-5"])
@_PDFS
def test_a_pdf_needs_the_same_work_in_every_request_shape_and_counts_as_without_a_limit_once_it_has_it(
    model: str, pdf: str
) -> None:
    shapes: Final = (_chat_pdf, _responses_pdf, _anthropic_tool_result_pdf, _responses_tool_output_pdf)
    counters: Final = tuple(_counted_within(shape(pdf), model) for shape in shapes)
    least_work: Final = {_least_pdf_work_that_counts(counted) for counted in counters}

    assert len(least_work) == 1
    assert all(counted(min(least_work)) == counted(10**12) is not None for counted in counters)


@pytest.mark.parametrize("model", [CL100K_MODEL, "claude-sonnet-5-5"])
def test_the_pdf_work_limit_covers_every_pdf_in_a_request_together(model: str) -> None:
    pdf: Final = f"{PDF_DATA_URL_PREFIX}{_pdf_base64(page_count=12)}"
    file_part: Final = {"type": "file", "file": {"filename": "r.pdf", "file_data": pdf}}
    five_pdfs: Final = {"messages": [{"role": "user", "content": [file_part] * 5}]}

    one: Final = _least_pdf_work_that_counts(_counted_within(_chat_pdf(pdf), model))

    assert _least_pdf_work_that_counts(_counted_within(five_pdfs, model)) == 5 * one


def test_a_responses_pdf_whose_pages_cannot_be_read_holds_at_least_its_text() -> None:
    unreadable_bytes: Final = b"%PDF-1.4\n" + bytes(range(256)) * 16
    unreadable: Final = f"{PDF_DATA_URL_PREFIX}{base64.b64encode(unreadable_bytes).decode()}"

    held: Final = count_input_tokens_for_model(request_body=_responses_pdf(unreadable), model=CL100K_MODEL)

    assert held is not None
    assert held >= _count_text_tokens(model=CL100K_MODEL, text=unreadable)


def _pdf_with_extra_bytes(extra_bytes: int) -> str:
    extra: Final = Random(0).randbytes(extra_bytes)
    return f"{PDF_DATA_URL_PREFIX}{pdf_base64(('Cover page.',), xobjects=(_stream('', extra),))}"


def test_a_responses_pdf_past_the_pdf_work_limit_counts_as_text_once_that_text_is_past_the_window() -> None:
    window: Final = max_input_tokens(CL100K_MODEL)
    assert window is not None
    within_window: Final = _responses_pdf(_pdf_with_extra_bytes(0))
    past_window: Final = _responses_pdf(_pdf_with_extra_bytes(4 * window))

    def as_text(body: dict[str, object]) -> int:
        return _count_text_tokens(model=CL100K_MODEL, text=body["input"])

    assert as_text(within_window) <= window < as_text(past_window)
    assert _counted_within(past_window, CL100K_MODEL)(1) == as_text(past_window)
    assert _counted_within(within_window, CL100K_MODEL)(1) is None


_FIRST_OBJECT_AFTER_ONE_PAGE: Final = 6


def _stream(dictionary: str, data: bytes) -> bytes:
    return f"<< {dictionary} /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"


def _font_with_a_unicode_map(codes: int, map_id: int) -> tuple[bytes, ...]:
    unicode_map: Final = (
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        b"1 begincodespacerange <00> <FF> endcodespacerange\n"
        + f"1 beginbfrange <20> <{0x20 + codes - 1:02X}> <0020> endbfrange\n".encode()
        + b"endcmap CMapName currentdict /CMap defineresource pop end end"
    )
    return (
        f"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode {map_id} 0 R >>".encode(),
        _stream("", unicode_map),
    )


def _font_with_glyph_names(names: int, encoding_id: int) -> tuple[bytes, ...]:
    differences: Final = " ".join(f"/g{code}" for code in range(names))
    return (
        f"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding {encoding_id} 0 R >>".encode(),
        f"<< /Type /Encoding /Differences [ 0 {differences} ] >>".encode(),
    )


def _font_with_glyph_widths(widths: int, descendant_id: int) -> tuple[bytes, ...]:
    return (
        b"<< /Type /Font /Subtype /Type0 /BaseFont /Sans /Encoding /Identity-H "
        + f"/DescendantFonts [ {descendant_id} 0 R ] >>".encode(),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Sans "
        + b"/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> "
        + f"/W [ 0 {widths - 1} 500 ] >>".encode(),
    )


def _pdf_reading_a_font(font: Callable[[int], tuple[bytes, ...]], form_depth: int, draws: int) -> str:
    """One page that reads `font`'s text itself, or through `form_depth` nested forms it draws `draws` times."""
    font_id: Final = _FIRST_OBJECT_AFTER_ONE_PAGE + form_depth
    font_resources: Final = f"/Font << /F1 {font_id} 0 R >>"
    forms: Final = tuple(
        _stream(
            f"/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << {font_resources} >>",
            b"BT /F1 12 Tf 72 700 Td (Appendix row.) Tj ET",
        )
        if depth == form_depth - 1
        else _stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 612 792] "
            f"/Resources << /XObject << /X0 {_FIRST_OBJECT_AFTER_ONE_PAGE + depth + 1} 0 R >> >>",
            b"/X0 Do",
        )
        for depth in range(form_depth)
    )
    page_resources: Final = (
        f"<< /Font << /F1 3 0 R >> /XObject << /X0 {_FIRST_OBJECT_AFTER_ONE_PAGE} 0 R >> >>"
        if form_depth
        else f"<< {font_resources} >>"
    )
    pdf: Final = pdf_base64(
        ("Cover page.",),
        xobjects=(*forms, *font(font_id + 1)),
        drawing=b" /X0 Do" * draws,
        page_resources=page_resources,
    )
    return f"{PDF_DATA_URL_PREFIX}{pdf}"


def _least_pdf_work_reading_a_font(font: Callable[[int], tuple[bytes, ...]], form_depth: int, draws: int) -> int:
    pdf: Final = _pdf_reading_a_font(font, form_depth, draws)
    return _least_pdf_work_that_counts(_counted_within(_chat_pdf(pdf), CL100K_MODEL))


def _in_as_many_bytes_as(
    font: Callable[[int], tuple[bytes, ...]], bigger: Callable[[int], tuple[bytes, ...]]
) -> Callable[[int], tuple[bytes, ...]]:
    def padded(object_id: int) -> tuple[bytes, ...]:
        return tuple(small.ljust(len(big)) for small, big in zip(font(object_id), bigger(object_id), strict=True))

    return padded


@pytest.mark.parametrize(
    "font",
    [_font_with_a_unicode_map, _font_with_glyph_names, _font_with_glyph_widths],
    ids=["unicode_map", "glyph_names", "glyph_widths"],
)
@pytest.mark.parametrize(
    ("form_depth", "draws"),
    [(1, 1), (1, 2), (2, 1), (2, 3)],
    ids=["in_a_form", "in_a_form_drawn_twice", "in_a_form_inside_a_form", "in_nested_forms_drawn_three_times"],
)
def test_a_bigger_font_needs_more_pdf_work_each_time_its_text_is_read(
    font: Callable[[int, int], tuple[bytes, ...]], form_depth: int, draws: int
) -> None:
    bigger: Final = partial(font, 95)
    smaller: Final = _in_as_many_bytes_as(partial(font, 1), bigger)

    def extra_work(form_depth: int, draws: int) -> int:
        return _least_pdf_work_reading_a_font(bigger, form_depth, draws) - _least_pdf_work_reading_a_font(
            smaller, form_depth, draws
        )

    on_the_page: Final = extra_work(form_depth=0, draws=0)

    assert on_the_page > 0
    assert extra_work(form_depth, draws) == draws * on_the_page


def _font_mapping_a_to(text: str, map_id: int) -> tuple[bytes, ...]:
    unicode_map: Final = (
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        b"1 begincodespacerange <00> <FF> endcodespacerange\n"
        + f"1 beginbfchar <41> <{text.encode('utf-16-be').hex()}> endbfchar\n".encode()
        + b"endcmap CMapName currentdict /CMap defineresource pop end end"
    )
    return (
        f"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode {map_id} 0 R >>".encode(),
        _stream("", unicode_map),
    )


def _font_naming_a(glyph_name: str, encoding_id: int) -> tuple[bytes, ...]:
    return (
        f"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding {encoding_id} 0 R >>".encode(),
        f"<< /Type /Encoding /Differences [ 65 /{glyph_name} ] >>".encode(),
    )


@pytest.mark.parametrize(
    ("font", "counted"),
    [
        (partial(_font_mapping_a_to, "A " * 2_000), False),
        (partial(_font_mapping_a_to, "A"), True),
        (partial(_font_naming_a, "Q" * 4_000), False),
        (partial(_font_naming_a, "A"), True),
    ],
    ids=["mapped_to_a_long_string", "mapped_to_one_letter", "named_with_a_long_glyph_name", "named_a"],
)
def test_a_pdf_whose_font_turns_each_code_into_a_long_string_is_not_read_past_the_pdf_work_limit(
    font: Callable[[int], tuple[bytes, ...]], counted: bool
) -> None:
    shown: Final = BUDGET_HOLD_MAX_PDF_WORK // 500
    pdf: Final = pdf_base64(
        ("A" * shown,),
        xobjects=font(_FIRST_OBJECT_AFTER_ONE_PAGE + 1),
        page_resources=f"<< /Font << /F1 {_FIRST_OBJECT_AFTER_ONE_PAGE} 0 R >> >>",
    )

    tokens: Final = count_input_tokens_for_model(
        request_body=_chat_pdf(f"{PDF_DATA_URL_PREFIX}{pdf}"), model=CL100K_MODEL
    )

    assert (tokens is not None) is counted


_TYPE1_FONT_PROGRAM: Final = b"%!PS-AdobeFont-1.0: Sans 001.001\n/Encoding 256 array\ndup 65 /A put\ncurrentfile eexec\n"


@pytest.mark.parametrize(
    ("declared_length", "counted"),
    [(10**9, False), (len(_TYPE1_FONT_PROGRAM), True)],
    ids=["past_the_limit", "within_the_limit"],
)
def test_a_font_program_counts_toward_the_pdf_work_limit(declared_length: int, counted: bool) -> None:
    font_id: Final = _FIRST_OBJECT_AFTER_ONE_PAGE
    pdf: Final = pdf_base64(
        ("A",),
        xobjects=(
            f"<< /Type /Font /Subtype /Type1 /BaseFont /Sans /FontDescriptor {font_id + 1} 0 R >>".encode(),
            f"<< /Type /FontDescriptor /FontName /Sans /Flags 4 /FontFile {font_id + 2} 0 R >>".encode(),
            _stream(f"/Length1 {declared_length} /Length2 0 /Length3 0", _TYPE1_FONT_PROGRAM),
        ),
        page_resources=f"<< /Font << /F1 {font_id} 0 R >> >>",
    )

    tokens: Final = count_input_tokens_for_model(
        request_body=_chat_pdf(f"{PDF_DATA_URL_PREFIX}{pdf}"), model=CL100K_MODEL
    )

    assert (tokens is not None) is counted


@pytest.mark.parametrize(
    ("form_drawing", "counted"), [(b"/X0 Do", False), (b"", True)], ids=["draws_itself", "draws_nothing"]
)
def test_a_form_that_draws_itself_spends_the_whole_pdf_work_limit(form_drawing: bytes, counted: bool) -> None:
    form: Final = _stream(
        "/Type /XObject /Subtype /Form /BBox [0 0 612 792] "
        f"/Resources << /XObject << /X0 {_FIRST_OBJECT_AFTER_ONE_PAGE} 0 R >> >>",
        form_drawing,
    )
    pdf: Final = pdf_base64(("Cover page.",), xobjects=(form,), drawing=b" /X0 Do")

    tokens: Final = count_input_tokens_for_model(
        request_body=_chat_pdf(f"{PDF_DATA_URL_PREFIX}{pdf}"), model=CL100K_MODEL
    )

    assert (tokens is not None) is counted


def _counted_reading_a_form_named(resource_key: str, drawn_name: bytes) -> Callable[[int], int | None]:
    form: Final = _stream(
        "/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >>",
        b"BT /F1 12 Tf 72 700 Td (Appendix row.) Tj ET",
    )
    pdf: Final = pdf_base64(
        ("Cover page.",),
        xobjects=(form,),
        drawing=b" " + drawn_name + b" Do",
        page_resources=f"<< /Font << /F1 3 0 R >> /XObject << {resource_key} {_FIRST_OBJECT_AFTER_ONE_PAGE} 0 R >> >>",
    )
    return _counted_within(_chat_pdf(f"{PDF_DATA_URL_PREFIX}{pdf}"), CL100K_MODEL)


def test_a_form_needs_the_same_pdf_work_whatever_bytes_its_name_holds() -> None:
    plain: Final = _counted_reading_a_form_named("/X0ab", b"/X0ab")
    with_a_nul: Final = _counted_reading_a_form_named("/X0#00b", b"/X0\x00b")
    drawing_nothing: Final = _counted_reading_a_form_named("/X0ab", b"/X1ab")

    assert with_a_nul(10**12) == plain(10**12) > drawing_nothing(10**12)
    assert _least_pdf_work_that_counts(with_a_nul) == _least_pdf_work_that_counts(plain)


def _font_with_glyph_names_of(name_chars: int, encoding_id: int) -> tuple[bytes, ...]:
    differences: Final = " ".join(f"/g{code:0{name_chars - 1}d}" for code in range(256))
    return (
        f"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding {encoding_id} 0 R >>".encode(),
        f"<< /Type /Encoding /Differences [ 0 {differences} ] >>".encode(),
    )


def test_longer_glyph_names_need_more_pdf_work() -> None:
    longer: Final = partial(_font_with_glyph_names_of, 32)
    shorter: Final = _in_as_many_bytes_as(partial(_font_with_glyph_names_of, 4), longer)

    assert _least_pdf_work_reading_a_font(longer, form_depth=0, draws=0) > _least_pdf_work_reading_a_font(
        shorter, form_depth=0, draws=0
    )


def _counted_showing(pages: tuple[str, ...], drawing: bytes = b"") -> int | None:
    pdf: Final = pdf_base64(pages, drawing=drawing)
    return count_input_tokens_for_model(request_body=_chat_pdf(f"{PDF_DATA_URL_PREFIX}{pdf}"), model=CL100K_MODEL)


def test_a_page_showing_its_text_in_many_small_pieces_is_not_read_past_the_pdf_work_limit() -> None:
    text: Final = "word " * 80_000
    pieces: Final = 60_000

    assert _counted_showing((text,), drawing=b" BT /F1 12 Tf" + b" (a) Tj" * pieces + b" ET") is None
    assert _counted_showing((text + "a" * pieces,)) is not None


def test_a_page_without_resources_still_needs_pdf_work_for_each_page_and_its_content() -> None:
    def least_work(pages: int, drawing: bytes) -> int:
        pdf: Final = pdf_base64(("",) * pages, drawing=drawing, page_resources="<< >>")
        return _least_pdf_work_that_counts(_counted_within(_chat_pdf(f"{PDF_DATA_URL_PREFIX}{pdf}"), CL100K_MODEL))

    assert least_work(1, b" 0 0 m" * 10_000) > least_work(1, b"")
    assert least_work(2, b"") > least_work(1, b"")


@pytest.mark.parametrize("model", [CL100K_MODEL, "claude-sonnet-5-5"])
@pytest.mark.parametrize(
    "output",
    [
        [{"type": "input_image", "detail": "auto", "caption": "Quarterly revenue by region. " * 20_000}],
        {"summary": "季度收入按地区增长" * 20_000},
    ],
    ids=["image_part_without_an_image", "object_with_non_ascii_text"],
)
@pytest.mark.asyncio
async def test_a_tool_output_is_held_at_least_at_the_text_it_is_sent_as(model: str, output: object) -> None:
    body: Final = {
        "input": [
            {"type": "function_call", "call_id": "call_1", "name": "chart", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": output},
        ]
    }
    sent_as: Final = tool_output_to_chat_content(output)
    assert isinstance(sent_as, str)
    sent_tokens: Final = _count_text_tokens(model=model, text=sent_as)

    counted: Final = await count_input_tokens(request_body=body, raw_body=None, models=(model,))
    bound: Final = await count_input_token_bounds(body, (model,))

    assert counted[model] >= sent_tokens
    assert bound[model] >= sent_tokens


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
        "properties": {
            f"field_{index}": {"type": "STRING", "description": "A customer note. " * 5} for index in range(10)
        },
    }
    question: Final = _user({"text": "Fill the form."})

    with_schema: Final = _gemini_tokens(question, **{config_field: {"maxOutputTokens": 64, schema_field: schema}})
    without_schema: Final = _gemini_tokens(question, **{config_field: {"maxOutputTokens": 64}})

    assert with_schema is not None and without_schema is not None
    assert with_schema - without_schema == litellm.token_counter(model=GEMINI_MODEL, text=json.dumps(schema))


@pytest.mark.parametrize(
    ("first", "later"), [("config", "generationConfig"), ("generationConfig", "generation_config")]
)
def test_a_gemini_response_schema_under_a_later_config_name_is_counted(first: str, later: str) -> None:
    schema: Final = {
        "type": "OBJECT",
        "properties": {
            f"field_{index}": {"type": "STRING", "description": "A customer note. " * 5} for index in range(10)
        },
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
    request_body: Final = {
        "contents": [_user({"text": "Fill the form."})],
        "generationConfig": {"responseSchema": schema},
    }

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
        pytest.param(
            {"fileData": {"mimeType": "application/pdf", "fileUri": "https://files.example.invalid/a.pdf"}},
            id="remote-pdf",
        ),
        pytest.param(
            {"fileData": {"mimeType": "image/png", "fileUri": "https://files.example.invalid/cat.png"}},
            id="remote-image",
        ),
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
        "properties": {
            f"field_{index}": {"type": "STRING", "description": "A customer note. " * 5} for index in range(10)
        },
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
    two_seconds: Final = _gemini_tokens(
        _user(question, {"inlineData": {"mimeType": "audio/wav", "data": _wav_base64(2)}})
    )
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
            {
                "text": "Check the weather first. " * 20,
                "functionCall": {"name": "get_weather", "args": {"city": "Paris"}},
            },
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


def test_media_nested_in_a_gemini_function_response_counts_like_a_top_level_part() -> None:
    audio: Final = {"inlineData": {"mimeType": "audio/wav", "data": _wav_base64(2)}}
    response: Final = {"name": "record", "response": {"status": "ok"}}

    nested: Final = _gemini_tokens(_user({"functionResponse": {**response, "parts": [audio]}}))
    top_level: Final = _gemini_tokens(_user({"functionResponse": {**response, "parts": []}}, audio))

    assert nested is not None
    assert nested == top_level


_PNG_PIXEL: Final = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
        "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
    )
).decode()


@pytest.mark.parametrize(
    ("part", "fields"),
    [
        pytest.param({"inlineData": {"mimeType": "image/png", "data": _PNG_PIXEL}}, {}, id="inline-image"),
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
        pytest.param({"fileData": {"mimeType": "image/png", "fileUri": "gs://b/cat.png"}}, {}, id="file-image"),
        pytest.param({"file_data": {"mime_type": "video/mp4", "file_uri": "gs://b/clip.mp4"}}, {}, id="file-video"),
        pytest.param({"fileData": {"fileUri": "gs://b/report.pdf"}}, {}, id="file-without-mime"),
        pytest.param(
            {
                "functionResponse": {
                    "name": "snap",
                    "response": {},
                    "parts": [{"inlineData": {"mimeType": "image/png", "data": _PNG_PIXEL}}],
                }
            },
            {},
            id="image-in-function-response",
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


@pytest.mark.parametrize(
    ("prompt_field", "schema_field"),
    [("messages", "response_format"), ("messages", "output_format"), ("messages", "output_config"), ("input", "text")],
)
@pytest.mark.asyncio
async def test_a_large_response_schema_is_held_without_blocking_the_event_loop(
    prompt_field: str, schema_field: str
) -> None:
    schema: Final = {
        "type": "object",
        "properties": {
            f"field_{index}": {"type": "string", "description": "A customer note. " * 5}
            for index in range(TOKENIZE_OFF_EVENT_LOOP_MIN_CHARS // 50)
        },
    }
    request_body: Final = {
        prompt_field: [{"role": "user", "content": "Fill the form."}],
        schema_field: {"format": {"type": "json_schema", "schema": schema}},
    }

    counting: Final = asyncio.create_task(count_unread_input_tokens(request_body, ("claude-sonnet-5-5",)))
    bounding: Final = asyncio.create_task(count_input_token_bounds(request_body, ("claude-sonnet-5-5",)))
    await asyncio.sleep(0)

    assert not counting.done() and not bounding.done()
    assert (await bounding)["claude-sonnet-5-5"] >= len(json.dumps(schema))
    assert (await counting)["claude-sonnet-5-5"] > 0


def _wrapped_in_blocks(text: str) -> tuple[dict[str, object], dict[str, object]]:
    return (
        {"messages": [{"role": "user", "content": "Hi"}], "system": [{"type": "text", "text": text}]},
        {"input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}]},
    )


@pytest.mark.asyncio
async def test_non_ascii_text_in_content_blocks_counts_like_the_same_ascii_text_would() -> None:
    model: Final = "claude-sonnet-5-5"
    chinese: Final = "预算已超出请联系管理员" * 400
    ascii_of_same_count: Final = " ".join(["budget"] * len(chinese))

    async def strict_hold_input(body: dict[str, object]) -> int:
        counted = await count_input_tokens(request_body=body, raw_body=None, models=(model,))
        unread = await count_unread_input_tokens(body, (model,))
        return counted[model] + unread.get(model, 0)

    async def wrapper_overhead(text: str) -> tuple[int, ...]:
        bare_system, bare_input = {"messages": [{"role": "user", "content": "Hi"}], "system": text}, {"input": text}
        system_blocks, input_blocks = _wrapped_in_blocks(text)
        return (
            await strict_hold_input(system_blocks) - await strict_hold_input(bare_system),
            await strict_hold_input(input_blocks) - await strict_hold_input(bare_input),
        )

    chinese_overhead: Final = await wrapper_overhead(chinese)
    ascii_overhead: Final = await wrapper_overhead(ascii_of_same_count)
    assert all(abs(c - a) <= 4 for c, a in zip(chinese_overhead, ascii_overhead))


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
