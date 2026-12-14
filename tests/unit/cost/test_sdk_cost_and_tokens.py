from __future__ import annotations

import base64
import json
import math
import struct
import zlib
from collections.abc import Mapping

import httpx
import pytest
import respx
import tiktoken

import litellm
from litellm.cost_calculator import response_cost_calculator
from litellm.litellm_core_utils.token_counter import UnsupportedContentTypeError
from litellm.types.rerank import RerankResponse
from litellm.types.utils import (
    CacheCreationTokenDetails,
    Choices,
    CompletionTokensDetailsWrapper,
    EmbeddingResponse,
    ImageObject,
    ImageResponse,
    LlmProviders,
    Message,
    ModelInfo,
    ModelResponse,
    PromptTokensDetailsWrapper,
    TextChoices,
    TextCompletionResponse,
    TranscriptionResponse,
    Usage,
)
from tests._support.sdk_blackbox import disable_aiohttp_transport


def _png_data_url(width: int, height: int) -> str:
    signature = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr_crc = zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF
    ihdr = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + struct.pack(">I", ihdr_crc)
    iend_crc = zlib.crc32(b"IEND") & 0xFFFFFFFF
    iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", iend_crc)
    raw = signature + ihdr + iend
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _gif_data_url(width: int, height: int) -> str:
    raw = b"GIF89a" + struct.pack("<HH", width, height) + b"\x00\x00\x00;"
    return "data:image/gif;base64," + base64.b64encode(raw).decode("ascii")


def _jpeg_data_url(width: int, height: int) -> str:
    sof0 = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, height, width, 1) + b"\x01\x11\x00"
    raw = b"\xff\xd8" + sof0 + b"\xff\xd9"
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


def _webp_data_url(width: int, height: int) -> str:
    vp8x_payload = b"\x00\x00\x00\x00" + (width - 1).to_bytes(3, "little") + (height - 1).to_bytes(3, "little")
    chunk = b"VP8X" + struct.pack("<I", len(vp8x_payload)) + vp8x_payload
    raw = b"RIFF" + struct.pack("<I", 4 + len(chunk)) + b"WEBP" + chunk
    return "data:image/webp;base64," + base64.b64encode(raw).decode("ascii")


def _wav_base64(duration_seconds: float, sample_rate: int = 8000) -> str:
    num_samples = int(duration_seconds * sample_rate)
    data_size = num_samples * 2
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        data_size,
    )
    return base64.b64encode(header + (b"\x00\x00" * num_samples)).decode("ascii")


def _minimal_pdf_data_url(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("ascii")
    objects = (
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        b"5 0 obj << /Length " + str(len(stream)).encode("ascii") + b" >> stream\n" + stream + b"\nendstream endobj\n",
    )
    header = b"%PDF-1.4\n"
    offsets: list[int] = []  # mutable-ok: xref offsets depend on running byte position
    cursor = len(header)
    for obj in objects:
        offsets.append(cursor)
        cursor += len(obj)
    xref_lines = [b"xref\n", f"0 {len(objects) + 1}\n".encode("ascii"), b"0000000000 65535 f \n"]
    xref_lines.extend(f"{off:010d} 00000 n \n".encode("ascii") for off in offsets)
    trailer = (
        b"trailer << /Size "
        + str(len(objects) + 1).encode("ascii")
        + b" /Root 1 0 R >>\nstartxref\n"
        + str(cursor).encode("ascii")
        + b"\n%%EOF\n"
    )
    pdf_bytes = header + b"".join(objects) + b"".join(xref_lines) + trailer
    return "data:application/pdf;base64," + base64.b64encode(pdf_bytes).decode("ascii")


def _minimal_hf_tokenizer_json() -> str:
    spec = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": 0,
                "content": "[UNK]",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 1,
                "content": "[BOS]",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 2,
                "content": "[EOS]",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "[BOS]", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "[EOS]", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "[BOS]", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "[EOS]", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
                {"SpecialToken": {"id": "[EOS]", "type_id": 1}},
            ],
            "special_tokens": {
                "[BOS]": {"id": "[BOS]", "ids": [1], "tokens": ["[BOS]"]},
                "[EOS]": {"id": "[EOS]", "ids": [2], "tokens": ["[EOS]"]},
            },
        },
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": {
                "[UNK]": 0,
                "[BOS]": 1,
                "[EOS]": 2,
                "hello": 3,
                "world": 4,
                "litellm": 5,
            },
            "unk_token": "[UNK]",
        },
    }
    return json.dumps(spec)


def _register_model_with_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    entry: Mapping[str, object],
    *,
    persist_across_reloads: bool = True,
    add_to_provider_model_sets: bool = True,
) -> None:
    if model_name in litellm.model_cost:
        monkeypatch.setitem(litellm.model_cost, model_name, dict(litellm.model_cost[model_name]))
    else:
        monkeypatch.delitem(litellm.model_cost, model_name, raising=False)
    litellm.register_model(
        {model_name: dict(entry)},
        persist_across_reloads=persist_across_reloads,
        add_to_provider_model_sets=add_to_provider_model_sets,
    )


def _model_response(
    *,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    usage: Usage | None = None,
    hidden_params: dict[str, object] | None = None,
) -> ModelResponse:
    resolved_usage = usage or Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    resp = ModelResponse(
        id="chatcmpl-sdk-cost-test",
        choices=[Choices(finish_reason="stop", index=0, message=Message(role="assistant", content="ok"))],
        created=1700000000,
        model=model,
        object="chat.completion",
        usage=resolved_usage,
    )
    if hidden_params is not None:
        resp._hidden_params = hidden_params
    return resp


def test_token_counter_text_input_and_list_equivalence() -> None:
    single = litellm.token_counter(model="gpt-4o", text="hello world from litellm")
    parts = litellm.token_counter(model="gpt-4o", text=["hello world", " from litellm"])
    assert single > 0
    assert parts == single
    assert litellm.token_counter(model="gpt-4o", text="") == 0


def test_token_counter_disable_flag_returns_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_token_counter", True)
    assert litellm.token_counter(model="gpt-4o", text="hello world") == 0
    assert litellm.token_counter(model="gpt-4o", messages=[{"role": "user", "content": "hello"}]) == 0


def test_token_counter_validation_errors() -> None:
    with pytest.raises(ValueError, match="cannot both be set"):
        litellm.token_counter(model="gpt-4o", text="hi", messages=[{"role": "user", "content": "hi"}])

    with pytest.raises(ValueError, match="Either text or messages must be provided"):
        litellm.token_counter(model="gpt-4o")

    sample_tool = [
        {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}
    ]
    with pytest.raises(ValueError, match="tools or tool_choice cannot be set"):
        litellm.token_counter(model="gpt-4o", text="hi", tools=sample_tool)

    with pytest.raises(ValueError, match="tools or tool_choice cannot be set"):
        litellm.token_counter(model="gpt-4o", text="hi", tool_choice="none")


@pytest.mark.parametrize(
    "model",
    [
        "gpt-4o",
        "gpt-4",
        "gpt-3.5-turbo",
        "o3-mini",
        "claude-sonnet-4-20250514",
        "gemini/gemini-2.5-flash",
        "bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
        "mistral/mistral-large-latest",
        "unknown-provider/nonexistent-model-xyz",
    ],
)
def test_token_counter_across_model_families(model: str) -> None:
    text_count = litellm.token_counter(model=model, text="The quick brown fox jumps over the lazy dog.")
    msg_count = litellm.token_counter(
        model=model,
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "The quick brown fox jumps over the lazy dog."},
        ],
    )
    assert isinstance(text_count, int) and text_count > 0
    assert isinstance(msg_count, int) and msg_count > text_count


def test_token_counter_messages_roles_names_tool_calls_and_response_flag() -> None:
    base_messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "name": "alice", "content": "Check weather in Paris."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                },
                {
                    "id": "call_2",
                    "type": "custom",
                    "custom": {"name": "sql_exec", "input": "SELECT 1"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": 21}'},
        {"role": "assistant", "function_call": {"name": "legacy_fn", "arguments": '{"k":"v"}'}},
    ]
    prompt_count = litellm.token_counter(model="gpt-4o", messages=base_messages, count_response_tokens=False)
    response_count = litellm.token_counter(model="gpt-4o", messages=base_messages, count_response_tokens=True)
    assert prompt_count > response_count
    assert prompt_count - response_count == 3

    msg_obj_count = litellm.token_counter(
        model="gpt-4o",
        messages=[Message(role="user", content="hello")],
        count_response_tokens=True,
    )
    dict_count = litellm.token_counter(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hello"}],
        count_response_tokens=True,
    )
    assert msg_obj_count == dict_count
    assert litellm.token_counter(model="gpt-4o", messages=[], count_response_tokens=True) == 0
    assert litellm.token_counter(model="gpt-4o", messages=[], count_response_tokens=False) == 3


def test_token_counter_invalid_tool_call_shapes_raise() -> None:
    with pytest.raises(ValueError, match="Unsupported type"):
        litellm.token_counter(model="gpt-4o", messages=[{"role": "assistant", "tool_calls": "bad"}])

    with pytest.raises(ValueError, match="must contain a function or custom key"):
        litellm.token_counter(model="gpt-4o", messages=[{"role": "assistant", "tool_calls": [{"id": "1"}]}])

    with pytest.raises(ValueError, match="Unsupported type"):
        litellm.token_counter(model="gpt-4o", messages=[{"role": "assistant", "function_call": "bad"}])


def test_token_counter_multimodal_images_audio_and_documents() -> None:
    small_png = _png_data_url(128, 128)
    large_png = _png_data_url(1024, 1024)
    text_only = litellm.token_counter(
        model="gpt-4o",
        messages=[{"role": "user", "content": [{"type": "text", "text": "describe"}]}],
    )
    low_detail = litellm.token_counter(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": large_png, "detail": "low"}},
                ],
            }
        ],
    )
    high_detail = litellm.token_counter(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": large_png, "detail": "high"}},
                ],
            }
        ],
    )
    default_img = litellm.token_counter(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": "https://example.invalid/pic.png"}},
                ],
            }
        ],
        use_default_image_token_count=True,
    )
    assert low_detail - text_only == 85
    assert high_detail > low_detail
    assert default_img > text_only

    for data_url in (small_png, _gif_data_url(64, 64), _jpeg_data_url(256, 256), _webp_data_url(300, 200)):
        count = litellm.token_counter(
            model="gpt-4o",
            messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url}}]}],
        )
        assert count > 0

    anthropic_img = litellm.token_counter(
        model="claude-sonnet-4-20250514",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": small_png.split(",", 1)[1],
                        },
                    }
                ],
            }
        ],
    )
    assert anthropic_img > 0

    short_audio = litellm.token_counter(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [{"type": "input_audio", "input_audio": {"data": _wav_base64(1.0), "format": "wav"}}],
            }
        ],
    )
    long_audio = litellm.token_counter(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [{"type": "input_audio", "input_audio": {"data": _wav_base64(3.0), "format": "wav"}}],
            }
        ],
    )
    assert long_audio > short_audio > 0

    pdf_url = _minimal_pdf_data_url("Quarterly financial summary for Q4")
    doc_text = litellm.token_counter(
        model="claude-sonnet-4-20250514",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {"type": "text", "media_type": "text/plain", "data": "Hello document body"},
                    }
                ],
            }
        ],
    )
    doc_pdf = litellm.token_counter(
        model="claude-sonnet-4-20250514",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": pdf_url.split(",", 1)[1],
                        },
                    }
                ],
            }
        ],
    )
    file_pdf = litellm.token_counter(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [{"type": "file", "file": {"file_data": pdf_url, "filename": "report.pdf"}}],
            }
        ],
    )
    assert doc_text > 0
    assert doc_pdf > 0
    assert file_pdf > 0


def test_token_counter_thinking_anthropic_blocks_and_unsupported_block() -> None:
    blocks_count = litellm.token_counter(
        model="claude-sonnet-4-20250514",
        messages=[
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Let me reason carefully.", "signature": "sig"},
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "tool_use", "id": "tu_1", "name": "lookup", "input": {"query": "weather"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "Sunny 24C"},
                    {
                        "type": "search_result",
                        "title": "Forecast",
                        "source": "https://example.invalid",
                        "content": [{"type": "text", "text": "Clear skies"}],
                    },
                    {"type": "tool_reference", "tool_name": "lookup"},
                ],
                "provider_specific_fields": {"compaction_blocks": [{"type": "compaction", "content": "Prior summary"}]},
            },
        ],
    )
    assert blocks_count > 20

    unsupported_msg = [{"role": "user", "content": [{"type": "unknown_block_xyz", "payload": "abc"}]}]
    with pytest.raises(UnsupportedContentTypeError, match="unknown_block_xyz"):
        litellm.token_counter(model="gpt-4o", messages=unsupported_msg)

    fallback_count = litellm.token_counter(model="gpt-4o", messages=unsupported_msg, default_token_count=42)
    assert fallback_count >= 42


def test_token_counter_tools_and_tool_choice() -> None:
    messages = [{"role": "user", "content": "What is the weather in Tokyo?"}]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch current weather conditions for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        "days": {"type": "integer", "enum": [1, 3, 7]},
                        "include_hourly": {"type": "boolean"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "meta": {
                            "type": "object",
                            "properties": {"locale": {"type": "string"}, "extra": {"type": "null"}},
                        },
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    no_tools = litellm.token_counter(model="gpt-4o", messages=messages)
    with_tools = litellm.token_counter(model="gpt-4o", messages=messages, tools=tools)
    with_named_choice = litellm.token_counter(
        model="gpt-4o",
        messages=messages,
        tools=tools,
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
    )
    with_none_choice = litellm.token_counter(model="gpt-4o", messages=messages, tools=tools, tool_choice="none")
    with_required_choice = litellm.token_counter(model="gpt-4o", messages=messages, tools=tools, tool_choice="required")
    response_mode = litellm.token_counter(model="gpt-4o", messages=messages, tools=tools, count_response_tokens=True)

    assert with_tools > no_tools
    assert with_named_choice >= with_tools
    assert with_none_choice >= with_tools
    assert with_required_choice >= with_tools
    assert response_mode < no_tools

    anthropic_tools = [
        {
            "name": "search_docs",
            "description": "Search internal docs",
            "input_schema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }
    ]
    with_anthropic_tools = litellm.token_counter(
        model="claude-sonnet-4-20250514", messages=messages, tools=anthropic_tools
    )
    no_anthropic_tools = litellm.token_counter(model="claude-sonnet-4-20250514", messages=messages)
    assert with_anthropic_tools > no_anthropic_tools


def test_token_counter_custom_tokenizers() -> None:
    o200k_custom = {"type": "openai_tokenizer", "tokenizer": tiktoken.get_encoding("o200k_base")}
    cl100k_custom = {"type": "openai_tokenizer", "tokenizer": tiktoken.get_encoding("cl100k_base")}
    sample = "Hello world from a custom tokenizer test."
    assert litellm.token_counter(model="unknown/custom", text=sample, custom_tokenizer=o200k_custom) == len(
        tiktoken.get_encoding("o200k_base").encode(sample)
    )
    assert litellm.token_counter(model="unknown/custom", text=sample, custom_tokenizer=cl100k_custom) == len(
        tiktoken.get_encoding("cl100k_base").encode(sample)
    )

    hf_tokenizer = litellm.create_tokenizer(_minimal_hf_tokenizer_json())
    hf_count = litellm.token_counter(model="custom-hf", text="hello world litellm", custom_tokenizer=hf_tokenizer)
    assert hf_count == 5

    with pytest.raises(ValueError, match="Unsupported tokenizer type"):
        litellm.token_counter(model="gpt-4o", text="hello", custom_tokenizer={"type": "unsupported", "tokenizer": None})


@pytest.mark.parametrize(
    "model",
    ["gpt-4o", "gpt-4", "claude-sonnet-4-20250514", "unknown-provider/nonexistent-model-xyz"],
)
@pytest.mark.parametrize(
    "text",
    [
        "",
        "Hello, LiteLLM SDK!",
        "日本語のテストと絵文字 🚀✨ café naïve résumé مرحبا Привет",
        "before <|endoftext|> middle <|im_start|> after",
    ],
)
def test_encode_decode_round_trip(model: str, text: str) -> None:
    tokens = litellm.encode(model=model, text=text)
    assert isinstance(tokens, list)
    assert all(isinstance(tok, int) for tok in tokens)
    if text == "":
        assert tokens == []
    else:
        assert len(tokens) > 0
    assert litellm.decode(model=model, tokens=tokens) == text


def test_encode_decode_with_custom_hf_tokenizer_special_tokens() -> None:
    hf_tokenizer = litellm.create_tokenizer(_minimal_hf_tokenizer_json())
    tokens = litellm.encode(text="hello world", custom_tokenizer=hf_tokenizer)
    assert tokens == [1, 3, 4, 2]
    assert litellm.decode(tokens=tokens, custom_tokenizer=hf_tokenizer, skip_special_tokens=True) == "hello world"
    decoded_with_special = litellm.decode(tokens=tokens, custom_tokenizer=hf_tokenizer, skip_special_tokens=False)
    assert "[BOS]" in decoded_with_special and "[EOS]" in decoded_with_special


def test_get_max_tokens_known_prefixed_unknown_and_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    gpt4o_max = litellm.get_max_tokens("gpt-4o")
    assert isinstance(gpt4o_max, int) and gpt4o_max > 0
    assert gpt4o_max == litellm.model_cost["gpt-4o"]["max_output_tokens"]
    assert litellm.get_max_tokens("openai/gpt-4o") == gpt4o_max

    anthropic_model = next(
        name for name in sorted(litellm.anthropic_models) if "max_output_tokens" in litellm.model_cost.get(name, {})
    )
    claude_max = litellm.get_max_tokens(anthropic_model)
    assert isinstance(claude_max, int) and claude_max > 0
    assert claude_max == litellm.model_cost[anthropic_model]["max_output_tokens"]

    with pytest.raises(Exception, match="isn't mapped yet"):
        litellm.get_max_tokens("completely-unmapped-model-xyz")

    _register_model_with_cleanup(
        monkeypatch,
        "sdk-test/max-tokens-model",
        {"max_output_tokens": 12345, "litellm_provider": "openai", "mode": "chat"},
    )
    assert litellm.get_max_tokens("sdk-test/max-tokens-model") == 12345


def test_get_max_tokens_huggingface_fetches_config_json() -> None:
    with respx.mock(assert_all_called=True) as router:
        router.get("https://huggingface.co/test-org/test-lm/raw/main/config.json").mock(
            return_value=httpx.Response(200, json={"max_position_embeddings": 32768})
        )
        assert litellm.get_max_tokens("huggingface/test-org/test-lm") == 32768

    with respx.mock(assert_all_called=True) as router:
        router.get("https://huggingface.co/test-org/missing-lm/raw/main/config.json").mock(
            return_value=httpx.Response(404)
        )
        assert litellm.get_max_tokens("huggingface/test-org/missing-lm") is None


@pytest.mark.asyncio
async def test_acount_tokens_anthropic_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=True) as router:
        route = router.post("https://api.anthropic.com/v1/messages/count_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 77})
        )
        result = await litellm.acount_tokens(
            model="anthropic/claude-sonnet-4-20250514",
            messages=[{"role": "user", "content": "Count these tokens please."}],
            system="You are a precise assistant.",
            api_key="test-anthropic-key",
        )
    assert result.total_tokens == 77
    assert result.tokenizer_type == "anthropic_api"
    assert result.request_model == "anthropic/claude-sonnet-4-20250514"
    req = route.calls.last.request
    assert req.headers["x-api-key"] == "test-anthropic-key"
    assert "anthropic-version" in req.headers
    body = json.loads(req.content)
    assert body["model"] == "claude-sonnet-4-20250514"
    assert body["messages"][0]["role"] == "user"


@pytest.mark.asyncio
async def test_acount_tokens_openai_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=True) as router:
        route = router.post("https://api.openai.com/v1/responses/input_tokens").mock(
            return_value=httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 41})
        )
        result = await litellm.acount_tokens(
            model="openai/gpt-4o",
            messages=[{"role": "user", "content": "Hello OpenAI counter"}],
            system="Be brief.",
            api_key="test-openai-key",
        )
    assert result.total_tokens == 41
    assert result.tokenizer_type == "openai_api"
    req = route.calls.last.request
    assert req.headers["authorization"] == " ".join(("Bearer", "test-openai-key"))
    body = json.loads(req.content)
    assert body["model"] == "gpt-4o"


@pytest.mark.asyncio
async def test_acount_tokens_falls_back_to_local_on_provider_error_and_unsupported_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    messages = [{"role": "user", "content": "Fallback token count check"}]
    system = "System guidance"
    expected_local = litellm.token_counter(
        model="anthropic/claude-sonnet-4-20250514",
        messages=[{"role": "system", "content": system}, *messages],
    )
    with respx.mock(assert_all_called=True) as router:
        router.post("https://api.anthropic.com/v1/messages/count_tokens").mock(
            return_value=httpx.Response(500, json={"error": {"message": "upstream failure"}})
        )
        fallback = await litellm.acount_tokens(
            model="anthropic/claude-sonnet-4-20250514",
            messages=messages,
            system=system,
            api_key="test-anthropic-key",
        )
    assert fallback.tokenizer_type == "local_tokenizer"
    assert fallback.total_tokens == expected_local

    cohere_result = await litellm.acount_tokens(
        model="cohere/command-r",
        messages=messages,
    )
    assert cohere_result.tokenizer_type == "local_tokenizer"
    assert cohere_result.total_tokens == litellm.token_counter(model="cohere/command-r", messages=messages)


def test_completion_cost_and_cost_per_token_from_registered_model(monkeypatch: pytest.MonkeyPatch) -> None:
    model_name = "openai/sdk-test-chat-model"
    in_rate = 0.002
    out_rate = 0.005
    _register_model_with_cleanup(
        monkeypatch,
        model_name,
        {
            "input_cost_per_token": in_rate,
            "output_cost_per_token": out_rate,
            "max_tokens": 4096,
            "max_input_tokens": 8192,
            "max_output_tokens": 4096,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )

    p_cost, c_cost = litellm.cost_per_token(model=model_name, prompt_tokens=100, completion_tokens=40)
    assert p_cost == pytest.approx(100 * in_rate)
    assert c_cost == pytest.approx(40 * out_rate)

    resp = _model_response(model=model_name, prompt_tokens=100, completion_tokens=40)
    assert litellm.completion_cost(completion_response=resp) == pytest.approx(100 * in_rate + 40 * out_rate)
    assert response_cost_calculator(
        response_object=resp,
        model=model_name,
        custom_llm_provider="openai",
        call_type="completion",
        optional_params={},
    ) == pytest.approx(100 * in_rate + 40 * out_rate)

    prompt_text = "Explain token pricing clearly."
    completion_text = "Multiply tokens by their registered rates."
    expected_prompt_tokens = litellm.token_counter(model=model_name, text=prompt_text)
    expected_completion_tokens = litellm.token_counter(model=model_name, text=completion_text)
    assert litellm.completion_cost(model=model_name, prompt=prompt_text, completion=completion_text) == pytest.approx(
        expected_prompt_tokens * in_rate + expected_completion_tokens * out_rate
    )

    messages = [{"role": "user", "content": prompt_text}]
    expected_msg_tokens = litellm.token_counter(model=model_name, messages=messages)
    assert litellm.completion_cost(model=model_name, messages=messages, completion=completion_text) == pytest.approx(
        expected_msg_tokens * in_rate + expected_completion_tokens * out_rate
    )


def test_cost_per_token_and_completion_cost_cached_tokens_anthropic_and_openai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    anthropic_model = "anthropic/sdk-test-cached-claude"
    in_rate = 0.003
    out_rate = 0.015
    cache_read_rate = 0.0003
    cache_write_rate = 0.00375
    cache_write_1h_rate = 0.006
    _register_model_with_cleanup(
        monkeypatch,
        anthropic_model,
        {
            "input_cost_per_token": in_rate,
            "output_cost_per_token": out_rate,
            "cache_read_input_token_cost": cache_read_rate,
            "cache_creation_input_token_cost": cache_write_rate,
            "cache_creation_input_token_cost_above_1hr": cache_write_1h_rate,
            "litellm_provider": "anthropic",
            "mode": "chat",
        },
    )

    anthropic_usage = Usage(
        prompt_tokens=1000,
        completion_tokens=200,
        total_tokens=1200,
        cache_read_input_tokens=400,
        cache_creation_input_tokens=100,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=400,
            cache_creation_tokens=100,
            cache_creation_token_details=CacheCreationTokenDetails(
                ephemeral_5m_input_tokens=60,
                ephemeral_1h_input_tokens=40,
            ),
        ),
    )
    p_cost, c_cost = litellm.cost_per_token(model=anthropic_model, usage_object=anthropic_usage)
    expected_prompt = 500 * in_rate + 400 * cache_read_rate + 60 * cache_write_rate + 40 * cache_write_1h_rate
    assert p_cost == pytest.approx(expected_prompt)
    assert c_cost == pytest.approx(200 * out_rate)

    openai_model = "openai/sdk-test-cached-gpt"
    _register_model_with_cleanup(
        monkeypatch,
        openai_model,
        {
            "input_cost_per_token": 0.002,
            "output_cost_per_token": 0.008,
            "cache_read_input_token_cost": 0.001,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    openai_usage = Usage(
        prompt_tokens=1000,
        completion_tokens=100,
        total_tokens=1100,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=600),
    )
    resp = _model_response(model=openai_model, prompt_tokens=1000, completion_tokens=100, usage=openai_usage)
    assert litellm.completion_cost(completion_response=resp) == pytest.approx(400 * 0.002 + 600 * 0.001 + 100 * 0.008)


def test_cost_per_token_reasoning_tokens_and_tiered_long_context_pricing(monkeypatch: pytest.MonkeyPatch) -> None:
    reasoning_model = "openai/sdk-test-reasoning-model"
    _register_model_with_cleanup(
        monkeypatch,
        reasoning_model,
        {
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.004,
            "output_cost_per_reasoning_token": 0.009,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    reasoning_usage = Usage(
        prompt_tokens=100,
        completion_tokens=500,
        total_tokens=600,
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=300),
    )
    p_cost, c_cost = litellm.cost_per_token(model=reasoning_model, usage_object=reasoning_usage)
    assert p_cost == pytest.approx(100 * 0.001)
    assert c_cost == pytest.approx(200 * 0.004 + 300 * 0.009)

    tiered_model = "openai/sdk-test-tiered-model"
    _register_model_with_cleanup(
        monkeypatch,
        tiered_model,
        {
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "input_cost_per_token_above_200k_tokens": 0.003,
            "output_cost_per_token_above_200k_tokens": 0.006,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    low_p, low_c = litellm.cost_per_token(model=tiered_model, prompt_tokens=100_000, completion_tokens=1_000)
    assert low_p == pytest.approx(100_000 * 0.001)
    assert low_c == pytest.approx(1_000 * 0.002)

    high_p, high_c = litellm.cost_per_token(model=tiered_model, prompt_tokens=250_000, completion_tokens=1_000)
    assert high_p == pytest.approx(250_000 * 0.003)
    assert high_c == pytest.approx(1_000 * 0.006)


def test_cost_per_token_service_tier_and_data_residency(monkeypatch: pytest.MonkeyPatch) -> None:
    model_name = "openai/sdk-test-tier-model"
    _register_model_with_cleanup(
        monkeypatch,
        model_name,
        {
            "input_cost_per_token": 0.002,
            "output_cost_per_token": 0.006,
            "input_cost_per_token_priority": 0.004,
            "output_cost_per_token_priority": 0.012,
            "input_cost_per_token_flex": 0.001,
            "output_cost_per_token_flex": 0.003,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    prio_p, prio_c = litellm.cost_per_token(
        model=model_name, prompt_tokens=100, completion_tokens=50, service_tier="priority"
    )
    assert prio_p == pytest.approx(100 * 0.004)
    assert prio_c == pytest.approx(50 * 0.012)

    flex_p, flex_c = litellm.cost_per_token(
        model=model_name, prompt_tokens=100, completion_tokens=50, service_tier="flex"
    )
    assert flex_p == pytest.approx(100 * 0.001)
    assert flex_c == pytest.approx(50 * 0.003)


def test_custom_cost_per_token_custom_cost_per_second_override_cache_hit_and_header_cost() -> None:
    unmapped = "openai/unmapped-custom-priced-model"
    custom_rates = {
        "input_cost_per_token": 0.01,
        "output_cost_per_token": 0.02,
        "cache_read_input_token_cost": 0.002,
        "cache_creation_input_token_cost": 0.015,
    }
    p_cost, c_cost = litellm.cost_per_token(
        model=unmapped,
        prompt_tokens=100,
        completion_tokens=50,
        cache_read_input_tokens=20,
        cache_creation_input_tokens=10,
        custom_cost_per_token=custom_rates,
    )
    assert p_cost == pytest.approx(100 * 0.01 + 20 * 0.002 + 10 * 0.015)
    assert c_cost == pytest.approx(50 * 0.02)

    sec_p, sec_c = litellm.cost_per_token(
        model=unmapped,
        response_time_ms=2500.0,
        custom_cost_per_second=0.4,
    )
    assert sec_p == pytest.approx(0.0)
    assert sec_c == pytest.approx(1.0)

    override_row: ModelInfo = {
        "key": unmapped,
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 0.007,
        "output_cost_per_token": 0.011,
        "max_tokens": 4096,
        "max_input_tokens": 8192,
        "max_output_tokens": 4096,
        "supports_function_calling": False,
        "supports_parallel_function_calling": False,
        "supports_vision": False,
        "supports_audio_input": False,
        "supports_audio_output": False,
        "supports_prompt_caching": False,
        "supports_response_schema": False,
        "supports_system_messages": False,
        "supports_web_search": False,
        "supports_url_context": False,
        "supports_reasoning": False,
        "supports_assistant_prefill": False,
    }
    resp = _model_response(model=unmapped, prompt_tokens=10, completion_tokens=20)
    assert litellm.completion_cost(
        completion_response=resp, requested_model_info_override=override_row
    ) == pytest.approx(10 * 0.007 + 20 * 0.011)

    assert litellm.completion_cost(completion_response=resp, cache_hit=True) == 0.0

    header_resp = _model_response(
        model=unmapped,
        prompt_tokens=10,
        completion_tokens=20,
        hidden_params={"additional_headers": {"llm_provider-x-litellm-response-cost": "0.1234"}},
    )
    assert litellm.completion_cost(completion_response=header_resp) == pytest.approx(0.1234)
    assert litellm.completion_cost(
        completion_response=header_resp,
        custom_cost_per_token={"input_cost_per_token": 0.01, "output_cost_per_token": 0.02},
    ) == pytest.approx(10 * 0.01 + 20 * 0.02)

    bad_header_resp = _model_response(
        model=unmapped,
        prompt_tokens=10,
        completion_tokens=20,
        hidden_params={"additional_headers": {"llm_provider-x-litellm-response-cost": str(math.nan)}},
    )
    assert litellm.completion_cost(
        completion_response=bad_header_resp,
        custom_cost_per_token={"input_cost_per_token": 0.005, "output_cost_per_token": 0.005},
    ) == pytest.approx(30 * 0.005)


def test_completion_cost_and_cost_per_token_call_types(monkeypatch: pytest.MonkeyPatch) -> None:
    embed_model = "openai/sdk-test-embed"
    _register_model_with_cleanup(
        monkeypatch,
        embed_model,
        {"input_cost_per_token": 0.0005, "litellm_provider": "openai", "mode": "embedding"},
    )
    embed_resp = EmbeddingResponse(
        model=embed_model,
        data=[{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
        usage=Usage(prompt_tokens=80, completion_tokens=0, total_tokens=80),
    )
    assert litellm.completion_cost(completion_response=embed_resp, call_type="embedding") == pytest.approx(80 * 0.0005)

    text_model = "openai/sdk-test-text-complete"
    _register_model_with_cleanup(
        monkeypatch,
        text_model,
        {
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "litellm_provider": "openai",
            "mode": "completion",
        },
    )
    text_resp = TextCompletionResponse(
        id="cmpl-1",
        choices=[TextChoices(text="done", index=0, finish_reason="stop")],
        created=1700000000,
        model=text_model,
        usage=Usage(prompt_tokens=20, completion_tokens=15, total_tokens=35),
    )
    assert litellm.completion_cost(completion_response=text_resp, call_type="text_completion") == pytest.approx(
        20 * 0.001 + 15 * 0.002
    )

    img_model = "openai/sdk-test-image-gen"
    _register_model_with_cleanup(
        monkeypatch,
        img_model,
        {"output_cost_per_image": 0.04, "litellm_provider": "openai", "mode": "image_generation"},
    )
    img_resp = ImageResponse(created=1700000000, data=[ImageObject(url="https://example.invalid/1.png")] * 3)
    assert litellm.completion_cost(
        completion_response=img_resp,
        model=img_model,
        call_type="image_generation",
        custom_llm_provider="openai",
        size="1024x1024",
        quality="standard",
        n=3,
    ) == pytest.approx(3 * 0.04)

    stt_model = "openai/sdk-test-whisper"
    _register_model_with_cleanup(
        monkeypatch,
        stt_model,
        {"input_cost_per_second": 0.0001, "litellm_provider": "openai", "mode": "audio_transcription"},
    )
    stt_resp = TranscriptionResponse(text="hello", duration=45.0)
    assert litellm.completion_cost(
        completion_response=stt_resp,
        model=stt_model,
        call_type="transcription",
        custom_llm_provider="openai",
    ) == pytest.approx(45.0 * 0.0001)
    assert litellm.cost_per_token(
        model=stt_model,
        call_type="transcription",
        audio_transcription_file_duration=30.0,
    ) == pytest.approx((30.0 * 0.0001, 0.0))

    tts_model = "openai/sdk-test-tts"
    _register_model_with_cleanup(
        monkeypatch,
        tts_model,
        {"input_cost_per_character": 0.00002, "litellm_provider": "openai", "mode": "audio_speech"},
    )
    assert litellm.cost_per_token(
        model=tts_model,
        call_type="speech",
        prompt_characters=500,
    ) == pytest.approx((500 * 0.00002, 0.0))

    rerank_model = "cohere/sdk-test-rerank"
    _register_model_with_cleanup(
        monkeypatch,
        rerank_model,
        {"input_cost_per_query": 0.002, "litellm_provider": "cohere", "mode": "rerank"},
    )
    rerank_resp = RerankResponse(
        id="rr-1",
        results=[{"index": 0, "relevance_score": 0.9}],
        meta={"billed_units": {"search_units": 4}},
    )
    assert litellm.completion_cost(
        completion_response=rerank_resp,
        model=rerank_model,
        call_type="rerank",
        custom_llm_provider="cohere",
    ) == pytest.approx(4 * 0.002)

    batch_model = "openai/sdk-test-batch"
    _register_model_with_cleanup(
        monkeypatch,
        batch_model,
        {
            "input_cost_per_token": 0.004,
            "output_cost_per_token": 0.008,
            "input_cost_per_token_batches": 0.002,
            "output_cost_per_token_batches": 0.004,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    assert litellm.cost_per_token(
        model=batch_model,
        prompt_tokens=100,
        completion_tokens=50,
        call_type="retrieve_batch",
    ) == pytest.approx((100 * 0.002, 50 * 0.004))

    search_model = "perplexity/sdk-test-search"
    _register_model_with_cleanup(
        monkeypatch,
        search_model,
        {"input_cost_per_query": 0.005, "litellm_provider": "perplexity", "mode": "search"},
    )
    assert litellm.cost_per_token(
        model=search_model,
        call_type="search",
        number_of_queries=3,
    ) == pytest.approx((3 * 0.005, 0.0))

    assert litellm.completion_cost(
        model=tts_model,
        prompt="hello speech",
        call_type="speech",
        custom_llm_provider="openai",
    ) == pytest.approx(len("hello speech") * 0.00002)

    regional_model = "bedrock/us-east-1/sdk-test-regional-chat"
    _register_model_with_cleanup(
        monkeypatch,
        regional_model,
        {
            "input_cost_per_token": 0.003,
            "output_cost_per_token": 0.009,
            "litellm_provider": "bedrock",
            "mode": "chat",
        },
    )
    reg_p, reg_c = litellm.cost_per_token(
        model="sdk-test-regional-chat",
        custom_llm_provider="bedrock",
        region_name="us-east-1",
        prompt_tokens=100,
        completion_tokens=20,
    )
    assert reg_p == pytest.approx(100 * 0.003)
    assert reg_c == pytest.approx(20 * 0.009)

    base_model_name = "openai/sdk-test-base-model"
    _register_model_with_cleanup(
        monkeypatch,
        base_model_name,
        {
            "input_cost_per_token": 0.0015,
            "output_cost_per_token": 0.0045,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )
    alias_resp = _model_response(model="openai/unmapped-deployment-alias", prompt_tokens=100, completion_tokens=20)
    assert litellm.completion_cost(
        completion_response=alias_resp,
        base_model=base_model_name,
        custom_llm_provider="openai",
    ) == pytest.approx(100 * 0.0015 + 20 * 0.0045)


@pytest.mark.parametrize(
    "provider",
    [
        "bedrock",
        "vertex_ai",
        "azure",
        "gemini",
        "deepseek",
        "xai",
        "perplexity",
        "databricks",
        "fireworks_ai",
        "azure_ai",
        "dashscope",
        "tencent",
        "lemonade",
        "cohere",
    ],
)
def test_cost_per_token_provider_dispatch_with_registered_rates(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    model_name = f"{provider}/sdk-test-provider-model"
    in_rate = 0.0012
    out_rate = 0.0034
    _register_model_with_cleanup(
        monkeypatch,
        model_name,
        {
            "input_cost_per_token": in_rate,
            "output_cost_per_token": out_rate,
            "litellm_provider": provider,
            "mode": "chat",
        },
    )
    p_cost, c_cost = litellm.cost_per_token(
        model=model_name,
        custom_llm_provider=provider,
        prompt_tokens=200,
        completion_tokens=50,
    )
    if provider == "lemonade":
        assert (p_cost, c_cost) == (0.0, 0.0)
    else:
        assert p_cost == pytest.approx(200 * in_rate)
        assert c_cost == pytest.approx(50 * out_rate)


def test_cost_per_token_override_row_variants() -> None:
    base_override: ModelInfo = {
        "key": "custom/override",
        "litellm_provider": "cohere",
        "mode": "rerank",
        "input_cost_per_query": 0.003,
        "max_tokens": 4096,
        "max_input_tokens": 4096,
        "max_output_tokens": 4096,
        "supports_function_calling": False,
        "supports_parallel_function_calling": False,
        "supports_vision": False,
        "supports_audio_input": False,
        "supports_audio_output": False,
        "supports_prompt_caching": False,
        "supports_response_schema": False,
        "supports_system_messages": False,
        "supports_web_search": False,
        "supports_url_context": False,
        "supports_reasoning": False,
        "supports_assistant_prefill": False,
    }
    assert litellm.cost_per_token(
        model="cohere/unmapped",
        custom_llm_provider="cohere",
        call_type="rerank",
        rerank_billed_units={"search_units": 5},
        requested_model_info_override=base_override,
    ) == pytest.approx((5 * 0.003, 0.0))

    speech_override: ModelInfo = {
        **base_override,
        "litellm_provider": "openai",
        "mode": "audio_speech",
        "input_cost_per_character": 0.0001,
    }
    assert litellm.cost_per_token(
        model="openai/unmapped-tts",
        custom_llm_provider="openai",
        call_type="speech",
        prompt_characters=250,
        requested_model_info_override=speech_override,
    ) == pytest.approx((250 * 0.0001, 0.0))

    anthropic_override: ModelInfo = {
        **base_override,
        "litellm_provider": "anthropic",
        "mode": "chat",
        "input_cost_per_token": 0.003,
        "output_cost_per_token": 0.015,
    }
    assert litellm.cost_per_token(
        model="anthropic/unmapped-claude",
        custom_llm_provider="anthropic",
        prompt_tokens=100,
        completion_tokens=20,
        requested_model_info_override=anthropic_override,
    ) == pytest.approx((100 * 0.003, 20 * 0.015))


def test_token_counter_long_text_extrapolation_and_repeated_memo() -> None:
    long_text = "token counting benchmark phrase " * 20_000
    first = litellm.token_counter(model="gpt-4o", text=long_text)
    second = litellm.token_counter(model="gpt-4o", text=long_text)
    assert first > 50_000
    assert second == first


def test_unknown_model_and_invalid_model_cost_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(Exception, match="Model cannot be none"):
        litellm.cost_per_token(model=None, prompt_tokens=10, completion_tokens=5)  # pyright: ignore[reportArgumentType]  # testing runtime None guard

    with pytest.raises(litellm.BadRequestError, match="LLM Provider NOT provided"):
        litellm.cost_per_token(model="completely-unknown-model-xyz", prompt_tokens=10, completion_tokens=5)

    with pytest.raises(litellm.BadRequestError, match="LLM Provider NOT provided"):
        litellm.completion_cost(model="completely-unknown-model-xyz", prompt="hello", completion="world")

    with pytest.raises(litellm.ModelNotMappedError):
        litellm.cost_per_token(model="openai/nonexistent-sdk-test-model", prompt_tokens=10, completion_tokens=5)

    with pytest.raises(litellm.ModelNotMappedError):
        litellm.completion_cost(model="openai/nonexistent-sdk-test-model", prompt="hello", completion="world")

    unpriced = "cohere/sdk-test-zero-priced"
    _register_model_with_cleanup(
        monkeypatch,
        unpriced,
        {"litellm_provider": "cohere", "mode": "chat"},
    )
    assert litellm.cost_per_token(model=unpriced, prompt_tokens=50, completion_tokens=20) == (0.0, 0.0)


def test_register_model_reflects_immediately_in_cost_and_model_info(monkeypatch: pytest.MonkeyPatch) -> None:
    assert litellm.register_model(None) is None

    custom_name = "openai/sdk-registered-custom-v1"
    in_rate = 0.00123
    out_rate = 0.00456
    _register_model_with_cleanup(
        monkeypatch,
        custom_name,
        {
            "max_tokens": 2048,
            "max_input_tokens": 16384,
            "max_output_tokens": 2048,
            "input_cost_per_token": in_rate,
            "output_cost_per_token": out_rate,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    )

    info = litellm.get_model_info(custom_name)
    assert info["input_cost_per_token"] == pytest.approx(in_rate)
    assert info["output_cost_per_token"] == pytest.approx(out_rate)
    assert info["max_output_tokens"] == 2048
    assert info["litellm_provider"] == "openai"

    resp = _model_response(model=custom_name, prompt_tokens=250, completion_tokens=75)
    assert litellm.completion_cost(completion_response=resp) == pytest.approx(250 * in_rate + 75 * out_rate)
    assert custom_name in litellm.open_ai_chat_completion_models

    opaque_id = "sdk-opaque-deployment-id-99"
    _register_model_with_cleanup(
        monkeypatch,
        opaque_id,
        {
            "input_cost_per_token": 0.009,
            "output_cost_per_token": 0.018,
            "litellm_provider": "openai",
            "mode": "chat",
        },
        persist_across_reloads=False,
        add_to_provider_model_sets=False,
    )
    assert opaque_id in litellm.model_cost
    assert opaque_id not in litellm.open_ai_chat_completion_models


def test_model_registries_and_provider_lists_invariants() -> None:
    assert isinstance(litellm.model_cost, dict) and len(litellm.model_cost) > 0
    assert isinstance(litellm.model_list, list) and len(litellm.model_list) > 0
    assert litellm.model_list_set <= set(litellm.model_list)
    assert len(litellm.model_list) == len(set(litellm.model_list))

    assert isinstance(litellm.provider_list, list) and len(litellm.provider_list) > 0
    for provider in (
        LlmProviders.OPENAI,
        LlmProviders.ANTHROPIC,
        LlmProviders.BEDROCK,
        LlmProviders.VERTEX_AI,
        LlmProviders.COHERE,
        LlmProviders.MISTRAL,
        LlmProviders.GEMINI,
    ):
        assert provider in litellm.provider_list or provider.value in litellm.provider_list

    assert isinstance(litellm.models_by_provider, dict) and len(litellm.models_by_provider) > 0
    for key in ("openai", "anthropic", "bedrock", "vertex_ai", "cohere", "mistral", "gemini"):
        assert key in litellm.models_by_provider
        assert len(litellm.models_by_provider[key]) > 0
        assert all(isinstance(name, str) and name for name in litellm.models_by_provider[key])

    per_provider_sets = (
        ("openai", litellm.open_ai_chat_completion_models, True),
        ("anthropic", litellm.anthropic_models, True),
        ("bedrock", litellm.bedrock_models, True),
        ("cohere", litellm.cohere_models, True),
        ("mistral", litellm.mistral_chat_models, False),
        ("gemini", litellm.gemini_models, True),
        ("vertex_ai", litellm.vertex_ai_models, False),
        ("vertex_ai", litellm.vertex_anthropic_models, False),
    )
    for provider_key, model_set, in_model_list in per_provider_sets:
        assert isinstance(model_set, set) and len(model_set) > 0
        assert model_set <= set(litellm.models_by_provider[provider_key])
        if in_model_list:
            assert model_set <= litellm.model_list_set

    assert isinstance(litellm.vertex_chat_models, set)
    assert litellm.vertex_chat_models <= set(litellm.models_by_provider["vertex_ai"])
