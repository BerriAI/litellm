import asyncio
import base64
import importlib
import io
import json
import logging
import os
import re
import struct
import tempfile
import threading
import tracemalloc
import uuid
import wave
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from itertools import chain, pairwise
from pathlib import Path
from types import MappingProxyType
from typing import Final, List, Literal, cast
from unittest.mock import MagicMock, Mock, patch

import httpx
import pytest
import respx
from google.oauth2.credentials import Credentials
from openai.types.responses.response_function_web_search import ResponseFunctionWebSearch
from pydantic import BaseModel, TypeAdapter

import litellm
from litellm import ModelResponse, completion, embedding, image_generation
from litellm._logging import verbose_logger
from litellm.constants import PROVIDER_ERROR_BODY_ATTRIBUTE
from litellm.cost.batch.calculator import batch_cost_calculator
from litellm.cost.shared.token_cost import generic_cost_per_token
from litellm.cost.shared.token_details import parse_prompt_tokens_details
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.exception_mapping_utils import exception_type
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.model_cost_table import publish
from litellm.litellm_core_utils.prompt_templates.common_utils import DEFS_MAX_INLINED_BYTES
from litellm.llms.anthropic.messages.native import handler as anthropic_messages_handler
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.gemini.chat.transformation import GoogleAIStudioGeminiConfig
from litellm.llms.vertex_ai.common_utils import GEMINI_MAX_ENUM_BYTES, VertexAIError
from litellm.llms.vertex_ai.context_caching.transformation import (
    cached_block_ttl,
    separate_cached_messages,
    transform_openai_messages_to_gemini_context_caching,
)
from litellm.llms.vertex_ai.gemini.transformation import (
    gemini_convert_messages_with_history,
)
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
    OPENAI_TO_GEMINI_TTS_VOICES,
    VertexGeminiConfig,
    _log_gemini_sampling_params_deprecated,
    normalize_gemini_speech_config,
    reject_unknown_gemini_tts_voice_keys,
)
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.main import vertex_chat_completion
from litellm.types.llms.base import CachedTokensDetails
from litellm.types.llms.vertex_ai import RequestBody, UsageMetadata
from litellm.types.utils import ModelInfo, ModelResponseStream, StreamingChoices, Usage
from litellm.utils import CustomStreamWrapper
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome

GEMINI_3_IMAGE_SIZE_MAPPINGS: Final[tuple[tuple[str, str, str], ...]] = (
    ("512x512", "1:1", "512"),
    ("1024x1024", "1:1", "1K"),
    ("2048x2048", "1:1", "2K"),
    ("4096x4096", "1:1", "4K"),
    ("256x1024", "1:4", "512"),
    ("512x2048", "1:4", "1K"),
    ("1024x4096", "1:4", "2K"),
    ("2048x8192", "1:4", "4K"),
    ("192x1536", "1:8", "512"),
    ("384x3072", "1:8", "1K"),
    ("768x6144", "1:8", "2K"),
    ("1536x12288", "1:8", "4K"),
    ("424x632", "2:3", "512"),
    ("848x1264", "2:3", "1K"),
    ("1696x2528", "2:3", "2K"),
    ("3392x5056", "2:3", "4K"),
    ("632x424", "3:2", "512"),
    ("1264x848", "3:2", "1K"),
    ("2528x1696", "3:2", "2K"),
    ("5056x3392", "3:2", "4K"),
    ("448x600", "3:4", "512"),
    ("896x1200", "3:4", "1K"),
    ("1792x2400", "3:4", "2K"),
    ("3584x4800", "3:4", "4K"),
    ("1024x256", "4:1", "512"),
    ("2048x512", "4:1", "1K"),
    ("4096x1024", "4:1", "2K"),
    ("8192x2048", "4:1", "4K"),
    ("600x448", "4:3", "512"),
    ("1200x896", "4:3", "1K"),
    ("2400x1792", "4:3", "2K"),
    ("4800x3584", "4:3", "4K"),
    ("464x576", "4:5", "512"),
    ("928x1152", "4:5", "1K"),
    ("1856x2304", "4:5", "2K"),
    ("3712x4608", "4:5", "4K"),
    ("576x464", "5:4", "512"),
    ("1152x928", "5:4", "1K"),
    ("2304x1856", "5:4", "2K"),
    ("4608x3712", "5:4", "4K"),
    ("1536x192", "8:1", "512"),
    ("3072x384", "8:1", "1K"),
    ("6144x768", "8:1", "2K"),
    ("12288x1536", "8:1", "4K"),
    ("384x688", "9:16", "512"),
    ("768x1376", "9:16", "1K"),
    ("1536x2752", "9:16", "2K"),
    ("3072x5504", "9:16", "4K"),
    ("688x384", "16:9", "512"),
    ("1376x768", "16:9", "1K"),
    ("2752x1536", "16:9", "2K"),
    ("5504x3072", "16:9", "4K"),
    ("792x336", "21:9", "512"),
    ("1584x672", "21:9", "1K"),
    ("3168x1344", "21:9", "2K"),
    ("6336x2688", "21:9", "4K"),
)


@pytest.mark.parametrize(
    "speech_config",
    (
        {"name": "aLlOy"},
        {"speech_config": {"voice_name": "aLlOy"}},
        {"voice_config": {"prebuilt_voice_config": {"voice_name": "aLlOy"}}},
    ),
)
def test_gemini_structured_speech_config_maps_openai_voice_names(speech_config: Mapping[str, object]) -> None:
    assert normalize_gemini_speech_config(speech_config) == {
        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": OPENAI_TO_GEMINI_TTS_VOICES["alloy"]}}
    }


@pytest.mark.parametrize(
    "speaker",
    (
        {"speakerAlias": "Ryan", "speakerId": "alloy"},
        {"speaker_alias": "Ryan", "speaker_id": "alloy"},
    ),
)
def test_gemini_speech_config_accepts_cloud_tts_speaker_entries(speaker: Mapping[str, object]) -> None:
    speech_config: Final = {
        "multi_speaker_voice_config": {
            "speaker_voice_configs": [speaker, {"speaker": "Katie", "voice_config": {"voice_name": "Leda"}}]
        }
    }

    assert normalize_gemini_speech_config(speech_config) == {
        "multiSpeakerVoiceConfig": {
            "speakerVoiceConfigs": [
                {
                    "speaker": "Ryan",
                    "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": OPENAI_TO_GEMINI_TTS_VOICES["alloy"]}},
                },
                {"speaker": "Katie", "voiceConfig": {"voiceName": "Leda"}},
            ]
        }
    }


@pytest.mark.parametrize(
    ("voice", "expected"),
    (
        (
            {
                "languageCode": "en-US",
                "modelName": "gemini-2.5-flash-tts",
                "multiSpeakerVoiceConfig": {"speakerVoiceConfigs": [{"speakerAlias": "Ryan", "speakerId": "Umbriel"}]},
            },
            {
                "languageCode": "en-US",
                "multiSpeakerVoiceConfig": {
                    "speakerVoiceConfigs": [
                        {"speaker": "Ryan", "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Umbriel"}}}
                    ]
                },
            },
        ),
        (
            {"model_name": "gemini-2.5-flash-tts", "voice_config": {"prebuilt_voice_config": {"voice_name": "Leda"}}},
            {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Leda"}}},
        ),
        ({"speech_config": {"modelName": "gemini-2.5-flash-tts", "language_code": "fr-FR"}}, {"languageCode": "fr-FR"}),
    ),
)
def test_gemini_speech_config_drops_cloud_tts_model_name(
    voice: Mapping[str, object], expected: Mapping[str, object]
) -> None:
    assert normalize_gemini_speech_config(voice) == expected


def test_gemini_speech_config_drops_non_string_keys_without_adding_voice():
    speech_config: Final = {
        "speech_config": {
            "language_code": "fr-FR",
            "voice_config": {"prebuilt_voice_config": {"voice_name": "Leda", 1: "discard"}},
        },
        "format": "pcm16",
    }

    assert normalize_gemini_speech_config(speech_config) == {
        "languageCode": "fr-FR",
        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Leda"}},
    }


def test_gemini_speech_config_keeps_only_speech_config_fields():
    speech_config: Final = {
        "voice": "Kore",
        "metadata": {"source": "studio"},
        "speech_config": {"language_code": "fr-FR", "style": "calm"},
    }

    assert normalize_gemini_speech_config(speech_config) == {
        "languageCode": "fr-FR",
        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}},
    }


@pytest.mark.parametrize(
    "voice, unknown_keys",
    [
        ({"name": "Kore", "style": "calm"}, "style"),
        ({"speech_config": {"voice": "Kore", "pitch": 2}}, "pitch"),
        ({"speechConfig": {"voiceConfig": {}}, "tone": "x", "pitch": 2}, "pitch, tone"),
        ({"speechConfig": {"voiceName": "Kore"}, "speech_config": {"style": "calm"}}, "speech_config"),
    ],
)
def test_unknown_gemini_tts_voice_keys_are_rejected_without_drop_params(voice, unknown_keys):
    with pytest.raises(litellm.UnsupportedParamsError, match=f"voice keys {unknown_keys}\\."):
        reject_unknown_gemini_tts_voice_keys("gemini-3.1-flash-tts-preview", voice, False, "vertex_ai")

    reject_unknown_gemini_tts_voice_keys("gemini-3.1-flash-tts-preview", voice, True, "vertex_ai")


def test_chat_audio_speech_config_unknown_keys_are_rejected_unless_dropped():
    audio: Final = {"format": "pcm16", "speech_config": {"voice_name": "Kore", "style": "calm"}}

    with pytest.raises(litellm.UnsupportedParamsError, match="voice keys style\\."):
        VertexGeminiConfig().map_openai_params(
            non_default_params={"audio": audio},
            optional_params={},
            model="gemini-2.5-flash-preview-tts",
            drop_params=False,
        )

    dropped: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"audio": audio},
        optional_params={},
        model="gemini-2.5-flash-preview-tts",
        drop_params=True,
    )
    assert dropped["speechConfig"] == {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}}

    voice_only: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"audio": {"voice": "Kore", "format": "pcm16", "style": "calm"}},
        optional_params={},
        model="gemini-2.5-flash-preview-tts",
        drop_params=False,
    )
    assert voice_only["speechConfig"] == {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}}


def test_chat_audio_speech_config_unknown_keys_follow_global_drop_params(monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", True)

    dropped: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"audio": {"format": "pcm16", "speech_config": {"voice_name": "Kore", "style": "calm"}}},
        optional_params={},
        model="gemini-2.5-flash-preview-tts",
        drop_params=False,
    )

    assert dropped["speechConfig"] == {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}}


def _chat_speech_config(speech_config: Mapping[str, object], drop_params: bool) -> object:
    return VertexGeminiConfig().map_openai_params(
        non_default_params={"audio": {"format": "pcm16", "speech_config": speech_config}},
        optional_params={},
        model="gemini-2.5-flash-preview-tts",
        drop_params=drop_params,
    )["speechConfig"]


def test_chat_audio_drop_params_strips_unknown_fields_inside_speaker_voices():
    speech_config: Final = {
        "multi_speaker_voice_config": {
            "speaker_voice_configs": [
                {"speaker": "Joe", "voice_config": {"prebuilt_voice_config": {"voice_name": "Puck", "pitch": 2}}},
                {"speaker_alias": "Jane", "speaker_id": "Kore", "style": "calm"},
            ],
            "turn_order": "alternate",
        }
    }

    assert _chat_speech_config(speech_config, drop_params=True) == {
        "multiSpeakerVoiceConfig": {
            "speakerVoiceConfigs": [
                {"speaker": "Joe", "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Puck"}}},
                {"speaker": "Jane", "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}},
            ]
        }
    }


GEMINI_VOICE_CONFIG: Final = {
    "voice": "Kore",
    "prebuiltVoiceConfig": {"voiceName": "Kore"},
    "replicatedVoiceConfig": {"mimeType": "audio/wav", "voiceSampleAudio": "UklGRg=="},
}


@pytest.mark.parametrize(
    "speech_config",
    [
        {"voiceConfig": GEMINI_VOICE_CONFIG, "languageCode": "fr-FR"},
        {
            "voice_config": {
                "voice": "Kore",
                "prebuilt_voice_config": {"voice_name": "Kore"},
                "replicated_voice_config": {"mime_type": "audio/wav", "voice_sample_audio": "UklGRg=="},
            },
            "language_code": "fr-FR",
        },
    ],
)
def test_chat_audio_drop_params_keeps_every_voice_config_field_gemini_accepts(speech_config: dict[str, object]):
    assert _chat_speech_config(speech_config, drop_params=True) == {
        "voiceConfig": GEMINI_VOICE_CONFIG,
        "languageCode": "fr-FR",
    }


def test_chat_audio_reads_snake_case_wrapper_beside_null_camel_case_wrapper():
    mapped: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={
            "audio": {"format": "pcm16", "speechConfig": None, "speech_config": {"voice_name": "Kore"}}
        },
        optional_params={},
        model="gemini-2.5-flash-preview-tts",
        drop_params=False,
    )

    assert mapped["speechConfig"] == {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}}


def test_unknown_voice_key_error_stays_bounded_for_large_voice_objects():
    voice: Final = {"name": "Kore", **{f"{index:04d}{'x' * 1000}": index for index in range(2000)}}

    with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
        reject_unknown_gemini_tts_voice_keys("gemini-3.1-flash-tts-preview", voice, False, "vertex_ai")

    assert "and 1990 more" in excinfo.value.message
    assert len(excinfo.value.message) < 1500


def test_top_logprobs():
    non_default_params = {
        "top_logprobs": 2,
        "logprobs": True,
    }
    optional_params = {}
    model = "gemini"

    v = VertexGeminiConfig().map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model=model,
        drop_params=False,
    )
    assert v["responseLogprobs"] is non_default_params["logprobs"]
    assert v["logprobs"] is non_default_params["top_logprobs"]


def test_get_model_for_vertex_ai_url():
    # Test case 1: Regular model name
    model = "gemini-pro"
    result = VertexGeminiConfig.get_model_for_vertex_ai_url(model)
    assert result == "gemini-pro"

    # Test case 2: Gemini spec model with UUID
    model = "gemini/ft-uuid-123"
    result = VertexGeminiConfig.get_model_for_vertex_ai_url(model)
    assert result == "ft-uuid-123"


def test_is_model_gemini_spec_model():
    # Test case 1: None input
    assert VertexGeminiConfig.is_model_gemini_spec_model(None) == False

    # Test case 2: Regular model name
    assert VertexGeminiConfig.is_model_gemini_spec_model("gemini-pro") == False

    # Test case 3: Gemini spec model
    assert VertexGeminiConfig.is_model_gemini_spec_model("gemini/custom-model") == True


def test_get_model_name_from_gemini_spec_model():
    # Test case 1: Regular model name
    model = "gemini-pro"
    result = VertexGeminiConfig._get_model_name_from_gemini_spec_model(model)
    assert result == "gemini-pro"

    # Test case 2: Gemini spec model
    model = "gemini/ft-uuid-123"
    result = VertexGeminiConfig._get_model_name_from_gemini_spec_model(model)
    assert result == "ft-uuid-123"


def test_vertex_ai_response_schema_dict():
    """
    Test that older Gemini models (1.5) use responseSchema (OpenAPI format).
    responseSchema requires propertyOrdering and doesn't support additionalProperties.
    """
    v = VertexGeminiConfig()
    non_default_params = {
        "messages": [{"role": "user", "content": "Hello, world!"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "math_reasoning",
                "schema": {
                    "type": "object",
                    "properties": {
                        "steps": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "thought": {"type": "string"},
                                    "output": {"type": "string"},
                                },
                                "required": ["thought", "output"],
                                "additionalProperties": False,
                            },
                        },
                        "final_answer": {"type": "string"},
                    },
                    "required": ["steps", "final_answer"],
                    "additionalProperties": False,
                },
                "strict": False,
            },
        },
    }
    original_non_default_params = deepcopy(non_default_params)
    transformed_request = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params={},
        model="gemini-1.5-flash",  # Old model uses responseSchema (OpenAPI format)
        drop_params=False,
    )

    schema = transformed_request["response_schema"]
    # should add propertyOrdering
    assert schema["propertyOrdering"] == ["steps", "final_answer"]
    # should add propertyOrdering (recursively, including array items)
    assert schema["properties"]["steps"]["items"]["propertyOrdering"] == [
        "thought",
        "output",
    ]
    # should strip strict and additionalProperties
    assert "strict" not in schema
    assert "additionalProperties" not in schema
    # validate the whole thing to catch regressions
    assert transformed_request["response_schema"] == {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "thought": {"type": "string"},
                        "output": {"type": "string"},
                    },
                    "required": ["thought", "output"],
                    "propertyOrdering": ["thought", "output"],
                },
            },
            "final_answer": {"type": "string"},
        },
        "required": ["steps", "final_answer"],
        "propertyOrdering": ["steps", "final_answer"],
    }
    # should not mutate the original non_default_params
    assert non_default_params == original_non_default_params


class MathReasoning(BaseModel):
    steps: List["Step"]
    final_answer: str


class Step(BaseModel):
    thought: str
    output: str


def test_vertex_ai_response_schema_defs():
    """
    Test that $defs are unpacked for older Gemini models using responseSchema.
    """
    v = VertexGeminiConfig()

    schema = cast(dict, v.get_json_schema_from_pydantic_object(MathReasoning))

    # pydantic conversion by default adds $defs to the schema, make sure this is still the case, otherwise this test isn't really testing anything
    assert "$defs" in schema["json_schema"]["schema"]

    transformed_request = v.map_openai_params(
        non_default_params={
            "messages": [{"role": "user", "content": "Hello, world!"}],
            "response_format": schema,
        },
        optional_params={},
        model="gemini-1.5-flash",  # Old model uses responseSchema (OpenAPI format)
        drop_params=False,
    )

    assert "$defs" not in transformed_request["response_schema"]
    assert transformed_request["response_schema"] == {
        "title": "MathReasoning",
        "type": "object",
        "properties": {
            "steps": {
                "title": "Steps",
                "type": "array",
                "items": {
                    "title": "Step",
                    "type": "object",
                    "properties": {
                        "thought": {"title": "Thought", "type": "string"},
                        "output": {"title": "Output", "type": "string"},
                    },
                    "required": ["thought", "output"],
                    "propertyOrdering": ["thought", "output"],
                },
            },
            "final_answer": {"title": "Final Answer", "type": "string"},
        },
        "required": ["steps", "final_answer"],
        "propertyOrdering": ["steps", "final_answer"],
    }


_NOTE_BYTES: Final = 1_000_000


def _schema_inlining_past(inlined_bytes: int) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {f"note_{index}": {"$ref": "#/$defs/Note"} for index in range(inlined_bytes // _NOTE_BYTES + 1)},
        "$defs": {"Note": {"type": "string", "description": "x" * _NOTE_BYTES}},
    }


def _schema_with_nested_defs_inlining_past(inlined_bytes: int) -> dict[str, object]:
    return {"type": "object", "properties": {"notes": _schema_inlining_past(inlined_bytes)}}


def _function_tool(name: str, parameters: dict[str, object]) -> dict[str, object]:
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


@pytest.mark.parametrize(
    ("config", "provider"), [(GoogleAIStudioGeminiConfig(), "gemini"), (VertexGeminiConfig(), "vertex_ai")]
)
def test_tools_whose_defs_inline_past_the_shared_budget_get_a_context_window_error_naming_the_tool(
    config: VertexGeminiConfig, provider: str
) -> None:
    alone: Final = config.map_openai_params(
        non_default_params={"tools": [_function_tool("second", _schema_inlining_past(DEFS_MAX_INLINED_BYTES // 2))]},
        optional_params={},
        model="gemini-2.5-flash",
        drop_params=False,
    )
    assert "$defs" not in json.dumps(alone["tools"])

    with pytest.raises(litellm.ContextWindowExceededError) as raised:
        config.map_openai_params(
            non_default_params={
                "tools": [
                    _function_tool(name, _schema_inlining_past(DEFS_MAX_INLINED_BYTES // 2))
                    for name in ("first", "second")
                ]
            },
            optional_params={},
            model="gemini-2.5-flash",
            drop_params=False,
        )

    assert raised.value.llm_provider == provider
    assert raised.value.status_code == 400
    assert "tool 'second'" in raised.value.message
    assert "definitions copied for this request" in raised.value.message


@pytest.mark.parametrize(
    ("config", "provider"), [(GoogleAIStudioGeminiConfig(), "gemini"), (VertexGeminiConfig(), "vertex_ai")]
)
def test_tools_with_nested_defs_that_together_inline_past_the_limit_name_the_tool_and_the_ones_before_it(
    config: VertexGeminiConfig, provider: str
) -> None:
    with pytest.raises(litellm.ContextWindowExceededError) as raised:
        config.map_openai_params(
            non_default_params={
                "tools": [
                    _function_tool(name, _schema_with_nested_defs_inlining_past(DEFS_MAX_INLINED_BYTES // 2))
                    for name in ("first", "second")
                ]
            },
            optional_params={},
            model="gemini-2.5-flash",
            drop_params=False,
        )

    assert raised.value.llm_provider == provider
    assert "tool 'second' and the tools before it" in raised.value.message


def test_a_response_schema_whose_defs_inline_past_the_budget_gets_a_context_window_error() -> None:
    with pytest.raises(litellm.ContextWindowExceededError, match="the response schema"):
        VertexGeminiConfig().map_openai_params(
            non_default_params={
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "notes", "schema": _schema_inlining_past(DEFS_MAX_INLINED_BYTES)},
                }
            },
            optional_params={},
            model="gemini-1.5-flash",
            drop_params=False,
        )


def _defs_doubling_at_every_level(depth: int, defs_key: str = "$defs") -> dict[str, object]:
    levels: Final = {
        f"Level{index}": {
            "type": "object",
            "properties": {
                "left": {"$ref": f"#/{defs_key}/Level{index + 1}"},
                "right": {"$ref": f"#/{defs_key}/Level{index + 1}"},
            },
        }
        for index in range(depth)
    }
    return {
        "type": "object",
        "properties": {"root": {"$ref": f"#/{defs_key}/Level0"}},
        defs_key: {**levels, f"Level{depth}": {"type": "string"}},
    }


def _types_pointing_at_their_neighbours(count: int, defs_key: str) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {"root": {"$ref": f"#/{defs_key}/Type0"}},
        defs_key: {
            f"Type{index}": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "next": {"$ref": f"#/{defs_key}/Type{(index + 1) % count}"},
                    "previous": {"$ref": f"#/{defs_key}/Type{(index - 1) % count}"},
                },
            }
            for index in range(count)
        },
    }


@pytest.mark.timeout(30)
@pytest.mark.parametrize("unsent", ["examples", "$comment"])
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_a_tool_whose_shared_def_carries_annotations_gemini_drops_maps_under_the_limit(
    config: VertexGeminiConfig, unsent: str
) -> None:
    annotation: Final = (
        [f"product-code-{index:030d}" for index in range(200)] if unsent == "examples" else "x" * 9_000
    )
    codes: Final = {
        "type": "object",
        "properties": {
            "examples": {"type": "array", "items": {"$ref": "#/$defs/Code"}},
            **{f"code{index}": {"$ref": "#/$defs/Code"} for index in range(1200)},
        },
        "$defs": {"Code": {"type": "string", "description": "A product code.", unsent: annotation}},
    }

    mapped: Final = config.map_openai_params(
        non_default_params={"tools": [_function_tool("codes", codes)]},
        optional_params={},
        model="gemini-2.5-flash",
        drop_params=False,
    )

    properties: Final = mapped["tools"][0]["function_declarations"][0]["parameters"]["properties"]
    assert properties["code1199"] == {"type": "string", "description": "A product code."}
    assert properties["examples"] == {
        "type": "array",
        "items": {"type": "string", "description": "A product code."},
    }


@pytest.mark.timeout(30)
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_a_tool_sharing_one_integer_enum_def_across_many_fields_maps_under_the_limit(
    config: VertexGeminiConfig,
) -> None:
    codes: Final = {
        "type": "object",
        "properties": {f"code{index}": {"$ref": "#/$defs/Code"} for index in range(600)},
        "$defs": {"Code": {"type": "integer", "enum": list(range(1000))}},
    }

    mapped: Final = config.map_openai_params(
        non_default_params={"tools": [_function_tool("codes", codes)]},
        optional_params={},
        model="gemini-2.5-flash",
        drop_params=False,
    )

    assert mapped["tools"][0]["function_declarations"][0]["parameters"]["properties"]["code599"] == {
        "type": "integer"
    }


def _codes_tool(name: str, field_count: int, field: dict[str, object], code: dict[str, object]) -> dict[str, object]:
    return _function_tool(
        name,
        {
            "type": "object",
            "properties": {f"code{index}": field for index in range(field_count)},
            "$defs": {"Code": code},
        },
    )


_PRODUCT_CODE: Final = {"type": "integer", "description": "A product code."}


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    "unsent",
    [
        {"enum": list(range(20_000))},
        {"x-codes": list(range(20_000))},
        {"not": {"enum": list(range(20_000))}},
        {"prefixItems": [{"type": "integer"} for _ in range(20_000)]},
        {"patternProperties": {f"^code{index}$": {"type": "integer"} for index in range(20_000)}},
        {"dependentRequired": {f"code{index}": ["code0"] for index in range(20_000)}},
    ],
    ids=["integer-enum", "extension", "not", "prefix-items", "pattern-properties", "dependent-required"],
)
@pytest.mark.parametrize("model", ["gemini-2.5-flash", "gemini-3.8-flash"])
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_a_tool_whose_shared_def_copies_past_the_limit_only_in_parts_gemini_drops_maps_like_the_tool_without_them(
    config: VertexGeminiConfig, model: str, unsent: dict[str, object]
) -> None:
    def mapped_tools(code: dict[str, object]) -> object:
        return config.map_openai_params(
            non_default_params={"tools": [_codes_tool("codes", 150, {"$ref": "#/$defs/Code"}, code)]},
            optional_params={},
            model=model,
            drop_params=False,
        )["tools"]

    assert mapped_tools({**_PRODUCT_CODE, **unsent}) == mapped_tools(_PRODUCT_CODE)


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    "unsent", [{"x-codes": list(range(20_000))}, {"not": {"enum": list(range(20_000))}}], ids=["extension", "not"]
)
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_a_tool_whose_shared_def_copies_past_the_limit_only_in_parts_gemini_drops_keeps_its_small_integer_enum(
    config: VertexGeminiConfig, unsent: dict[str, object]
) -> None:
    small_enum_code: Final = {**_PRODUCT_CODE, "enum": [1, 2, 3]}

    def mapped_codes(code: dict[str, object]) -> Mapping[str, object]:
        return config.map_openai_params(
            non_default_params={"tools": [_codes_tool("codes", 150, {"$ref": "#/$defs/Code"}, code)]},
            optional_params={},
            model="gemini-3.8-flash",
            drop_params=False,
        )["tools"][0]["function_declarations"][0]["parameters"]["properties"]

    mapped: Final = mapped_codes({**small_enum_code, **unsent})

    assert mapped == mapped_codes(small_enum_code)
    assert "enum" in mapped["code149"]


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    "field",
    [{"$ref": "#/$defs/Code"}, {"anyOf": [{"$ref": "#/$defs/Code"}, {"type": "null"}]}],
    ids=["ref", "nullable-union"],
)
@pytest.mark.parametrize(
    "dropped",
    [lambda size: {"x-codes": list(range(size))}, lambda size: {"not": {"enum": list(range(size))}}],
    ids=["extension", "not"],
)
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_a_shared_def_holding_only_keywords_gemini_drops_maps_like_one_holding_a_small_copy_of_them(
    config: VertexGeminiConfig, dropped: Callable[[int], dict[str, object]], field: dict[str, object]
) -> None:
    def mapped_tools(code: dict[str, object]) -> object:
        return config.map_openai_params(
            non_default_params={"tools": [_codes_tool("codes", 150, field, code)]},
            optional_params={},
            model="gemini-3.8-flash",
            drop_params=False,
        )["tools"]

    assert mapped_tools(dropped(20_000)) == mapped_tools(dropped(1))


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("field", "code"),
    [
        ({"$ref": "#/$defs/Code"}, lambda size: {"type": ["integer", "null"], "enum": list(range(size))}),
        ({"$ref": "#/$defs/Code"}, lambda size: {"type": ["number"], "enum": list(range(size))}),
        ({"$ref": "#/$defs/Code"}, lambda size: {"description": "A product code.", "enum": list(range(size))}),
        (
            {"$ref": "#/$defs/Code"},
            lambda size: {"oneOf": [{**_PRODUCT_CODE, "x-codes": list(range(size))}, {"type": "string"}]},
        ),
        ({"allOf": [{"$ref": "#/$defs/Code"}]}, lambda size: {"type": ["integer", "null"], "enum": list(range(size))}),
    ],
    ids=["nullable-integer-enum", "number-list-enum", "untyped-enum", "extension-in-one-of", "enum-in-all-of"],
)
@pytest.mark.parametrize("model", ["gemini-2.5-flash", "gemini-3.8-flash"])
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_a_tool_whose_shared_enum_the_build_drops_maps_the_same_when_its_copy_passes_the_limit(
    config: VertexGeminiConfig, model: str, field: dict[str, object], code: Callable[[int], dict[str, object]]
) -> None:
    def mapped_tools(size: int) -> object:
        return config.map_openai_params(
            non_default_params={"tools": [_codes_tool("codes", 150, field, code(size))]},
            optional_params={},
            model=model,
            drop_params=False,
        )["tools"]

    assert mapped_tools(20_000) == mapped_tools(600)


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("field", "code"),
    [
        ({"$ref": "#/$defs/Code"}, {"type": "string", "anyOf": [{"enum": ["red", "green", "blue", 0]}]}),
        ({"type": "string", "anyOf": [{"anyOf": [{"$ref": "#/$defs/Code"}]}]}, {"enum": ["red", "green", "blue", 0]}),
        ({"type": "object", "anyOf": [{"properties": {"code": {"$ref": "#/$defs/Code"}}}]}, {"type": "integer"}),
        ({"type": "string", "x-codes": [1], "anyOf": [{"$ref": "#/$defs/Code"}]}, {"enum": ["red", "green", "blue", 0]}),
    ],
    ids=["typed-union-def", "nested-union-branch", "property-inside-a-branch", "key-shared-with-the-union"],
)
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_a_shared_def_a_typed_union_reaches_counts_as_written_so_extension_keys_past_the_limit_get_the_400(
    config: VertexGeminiConfig, field: dict[str, object], code: dict[str, object]
) -> None:
    def mapped_codes(extension_size: int) -> Mapping[str, object]:
        return config.map_openai_params(
            non_default_params={
                "tools": [_codes_tool("codes", 150, field, {**code, "x-codes": list(range(extension_size))})]
            },
            optional_params={},
            model="gemini-2.5-flash",
            drop_params=False,
        )["tools"][0]["function_declarations"][0]["parameters"]["properties"]

    assert "code149" in mapped_codes(1)
    with pytest.raises(litellm.ContextWindowExceededError, match="tool 'codes'"):
        mapped_codes(20_000)


@pytest.mark.timeout(60)
@pytest.mark.parametrize("any_value", [{}, True], ids=["empty-schema", "true"])
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_a_single_type_union_beside_an_any_value_ref_counts_its_shared_def_as_written_past_the_limit(
    config: VertexGeminiConfig, any_value: object
) -> None:
    def mapped_codes(extension_size: int) -> Mapping[str, object]:
        field: Final = {"type": "string", "anyOf": [{"$ref": "#/$defs/Any"}, {"$ref": "#/$defs/Code"}]}
        code: Final = {"enum": ["red", "green", "blue", 0], "x-codes": list(range(extension_size))}
        parameters: Final = {
            "type": "object",
            "properties": {f"code{index}": field for index in range(150)},
            "$defs": {"Any": any_value, "Code": code},
        }
        return config.map_openai_params(
            non_default_params={"tools": [_function_tool("codes", parameters)]},
            optional_params={},
            model="gemini-2.5-flash",
            drop_params=False,
        )["tools"][0]["function_declarations"][0]["parameters"]["properties"]

    assert "code149" in mapped_codes(1)
    with pytest.raises(litellm.ContextWindowExceededError, match="tool 'codes'"):
        mapped_codes(20_000)


_PAINT: Final = _function_tool(
    "paint",
    {
        "type": "object",
        "properties": {"color": {"type": "string", "description": "The color.", "anyOf": [{"enum": ["red", "green", 0]}]}},
    },
)


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    ("field", "code"),
    [
        (
            {"type": "string", "anyOf": [{"$ref": "#/$defs/Code"}]},
            lambda size: {"enum": ["red", "green", "blue", 0], "x-codes": list(range(size))},
        ),
        (
            {"type": "string", "anyOf": [{"$ref": "#/$defs/Code"}, {"type": "null"}]},
            lambda size: {"enum": ["red", "green", "blue", 0], "x-codes": list(range(size))},
        ),
        (
            {"type": "string", "anyOf": [{"$ref": "#/$defs/Code"}]},
            lambda size: {"type": "string", "description": "A code.", "examples": ["x" * (4 * size)]},
        ),
        (
            {"type": "integer", "description": "The level.", "anyOf": [{"$ref": "#/$defs/Code"}]},
            lambda size: {"type": "number", "enum": [1, 2, 3], "x-codes": list(range(size))},
        ),
    ],
    ids=["mixed-enum-branch", "beside-a-null-branch", "examples-on-the-branch", "number-enum-under-an-integer"],
)
@pytest.mark.parametrize("model", ["gemini-2.5-flash", "gemini-3.8-flash"])
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_a_shared_def_on_a_single_type_union_maps_the_same_with_the_next_tool_when_its_extra_keys_pass_the_limit(
    config: VertexGeminiConfig,
    model: str,
    field: dict[str, object],
    code: Callable[[int], dict[str, object]],
) -> None:
    def mapped_tools(size: int) -> object:
        return config.map_openai_params(
            non_default_params={"tools": [_codes_tool("codes", 150, field, code(size)), _PAINT]},
            optional_params={},
            model=model,
            drop_params=False,
        )["tools"]

    assert mapped_tools(20_000) == mapped_tools(1)


@pytest.mark.timeout(30)
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_an_untyped_enum_beside_prefix_items_maps_the_same_when_an_extension_takes_its_copy_past_the_limit(
    config: VertexGeminiConfig,
) -> None:
    untyped_enum_code: Final = {"enum": ["red", "blue"], "prefixItems": [{"type": "integer"}]}

    def mapped_codes(code: dict[str, object]) -> Mapping[str, object]:
        return config.map_openai_params(
            non_default_params={"tools": [_codes_tool("codes", 150, {"$ref": "#/$defs/Code"}, code)]},
            optional_params={},
            model="gemini-3.8-flash",
            drop_params=False,
        )["tools"][0]["function_declarations"][0]["parameters"]["properties"]

    assert mapped_codes({**untyped_enum_code, "x-codes": list(range(20_000))}) == mapped_codes(untyped_enum_code)


@pytest.mark.parametrize("defs", [{}, {"Code": _PRODUCT_CODE}], ids=["no-defs", "with-defs"])
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_a_tool_schema_with_a_non_string_key_maps_like_the_schema_without_it(
    config: VertexGeminiConfig, defs: dict[str, object]
) -> None:
    properties: Final = {"code": {"$ref": "#/$defs/Code"}} if defs else {"code": _PRODUCT_CODE}
    parameters: Final[dict[object, object]] = {"type": "object", "properties": properties, "$defs": defs}

    def mapped_tools(schema: dict[object, object]) -> object:
        return config.map_openai_params(
            non_default_params={"tools": [{"type": "function", "function": {"name": "codes", "parameters": schema}}]},
            optional_params={},
            model="gemini-3.8-flash",
            drop_params=False,
        )["tools"]

    assert mapped_tools({**parameters, 7: "seven"}) == mapped_tools(parameters)


@pytest.mark.timeout(30)
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_tools_that_together_copy_past_the_limit_only_in_parts_gemini_drops_all_map(
    config: VertexGeminiConfig,
) -> None:
    tools: Final = [
        _codes_tool(
            "labels", 45, {"$ref": "#/$defs/Code"}, {"type": "string", "enum": [f"{i}" for i in range(10_000)]}
        ),
        _codes_tool("codes", 75, {"$ref": "#/$defs/Code"}, {**_PRODUCT_CODE, "enum": list(range(20_000))}),
    ]

    mapped: Final = config.map_openai_params(
        non_default_params={"tools": tools}, optional_params={}, model="gemini-2.5-flash", drop_params=False
    )

    declarations: Final = mapped["tools"][0]["function_declarations"]
    assert [declaration["name"] for declaration in declarations] == ["labels", "codes"]
    assert declarations[1]["parameters"]["properties"]["code74"] == _PRODUCT_CODE


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("field", "code"),
    [
        ({"$ref": "#/$defs/Code"}, {"type": "string", "enum": [f"{i}" for i in range(20_000)]}),
        ({"type": "array", "items": [{"$ref": "#/$defs/Code"}]}, {**_PRODUCT_CODE, "enum": list(range(20_000))}),
    ],
    ids=["string-enum", "integer-enum-in-a-tuple"],
)
@pytest.mark.parametrize(
    ("config", "provider"), [(GoogleAIStudioGeminiConfig(), "gemini"), (VertexGeminiConfig(), "vertex_ai")]
)
def test_a_tool_whose_shared_def_copies_past_the_limit_in_parts_gemini_receives_gets_a_context_window_error(
    config: VertexGeminiConfig, provider: str, field: dict[str, object], code: dict[str, object]
) -> None:
    with pytest.raises(litellm.ContextWindowExceededError) as raised:
        config.map_openai_params(
            non_default_params={"tools": [_codes_tool("codes", 150, field, code)]},
            optional_params={},
            model="gemini-2.5-flash",
            drop_params=False,
        )

    assert raised.value.llm_provider == provider
    assert "tool 'codes'" in str(raised.value)


@pytest.mark.timeout(30)
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_a_tool_whose_fields_reach_one_def_through_a_long_alias_chain_maps_under_the_limit(
    config: VertexGeminiConfig,
) -> None:
    hops: Final = 300
    codes: Final = {
        "type": "object",
        "properties": {f"code{index}": {"$ref": "#/$defs/Alias0"} for index in range(1600)},
        "$defs": {
            **{f"Alias{index}": {"$ref": f"#/$defs/Alias{index + 1}"} for index in range(hops)},
            f"Alias{hops}": {"type": "string", "description": "A product code."},
        },
    }

    mapped: Final = config.map_openai_params(
        non_default_params={"tools": [_function_tool("codes", codes)]},
        optional_params={},
        model="gemini-2.5-flash",
        drop_params=False,
    )

    assert mapped["tools"][0]["function_declarations"][0]["parameters"]["properties"]["code1599"] == {
        "type": "string",
        "description": "A product code.",
    }


@pytest.mark.timeout(30)
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_a_recursive_tool_written_with_definitions_maps_like_the_same_tool_written_with_defs(
    config: VertexGeminiConfig,
) -> None:
    mapped_tools: Final = tuple(
        config.map_openai_params(
            non_default_params={"tools": [_function_tool("walk", _types_pointing_at_their_neighbours(4, defs_key))]},
            optional_params={},
            model="gemini-2.5-flash",
            drop_params=False,
        )["tools"]
        for defs_key in ("definitions", "$defs")
    )

    assert mapped_tools[0] == mapped_tools[1]


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("config", "provider"), [(GoogleAIStudioGeminiConfig(), "gemini"), (VertexGeminiConfig(), "vertex_ai")]
)
@pytest.mark.parametrize("defs_key", ["$defs", "definitions"])
def test_a_small_tool_whose_defs_double_at_every_level_gets_a_context_window_error_without_copying_them(
    config: VertexGeminiConfig, provider: str, defs_key: str
) -> None:
    tracemalloc.start()
    try:
        with pytest.raises(litellm.ContextWindowExceededError) as raised:
            config.map_openai_params(
                non_default_params={"tools": [_function_tool("walk_tree", _defs_doubling_at_every_level(30, defs_key))]},
                optional_params={},
                model="gemini-2.5-flash",
                drop_params=False,
            )
        peak_bytes: Final = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak_bytes < 50_000_000
    assert raised.value.llm_provider == provider
    assert "tool 'walk_tree' takes" in raised.value.message



@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("config", "provider"), [(GoogleAIStudioGeminiConfig(), "gemini"), (VertexGeminiConfig(), "vertex_ai")]
)
@pytest.mark.parametrize("defs_key", ["$defs", "definitions"])
def test_tools_that_each_fit_but_together_inline_past_the_limit_are_refused_before_any_is_copied(
    config: VertexGeminiConfig, provider: str, defs_key: str
) -> None:
    tracemalloc.start()
    try:
        with pytest.raises(litellm.ContextWindowExceededError) as raised:
            config.map_openai_params(
                non_default_params={
                    "tools": [
                        _function_tool(name, _defs_doubling_at_every_level(15, defs_key))
                        for name in ("first", "second", "third")
                    ]
                },
                optional_params={},
                model="gemini-2.5-flash",
                drop_params=False,
            )
        peak_bytes: Final = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak_bytes < 50_000_000
    assert raised.value.llm_provider == provider
    assert "tool 'third' and the tools before it" in raised.value.message
    assert "definitions copied for this request" in raised.value.message

@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("config", "provider"), [(GoogleAIStudioGeminiConfig(), "gemini"), (VertexGeminiConfig(), "vertex_ai")]
)
def test_a_union_root_tool_whose_defs_double_at_every_level_gets_a_context_window_error_before_it_is_sent(
    config: VertexGeminiConfig, provider: str
) -> None:
    tree: Final = _defs_doubling_at_every_level(30)
    union_root: Final = {"anyOf": [{"$ref": "#/$defs/Level0"}, {"type": "null"}], "$defs": tree["$defs"]}

    with pytest.raises(litellm.ContextWindowExceededError) as raised:
        config.map_openai_params(
            non_default_params={"tools": [_function_tool("walk_tree", union_root)]},
            optional_params={},
            model="gemini-2.5-flash",
            drop_params=False,
        )

    assert raised.value.llm_provider == provider
    assert raised.value.status_code == 400
    assert "tool 'walk_tree'" in raised.value.message


@pytest.mark.timeout(30)
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_a_union_root_tool_whose_shared_def_is_long_text_is_sent_with_defs_kept_past_the_byte_limit(
    config: VertexGeminiConfig,
) -> None:
    padded: Final = {
        "anyOf": [{"$ref": "#/$defs/Holder"}, {"type": "null"}],
        "$defs": {
            "Holder": {
                "type": "object",
                "properties": {f"field{index}": {"$ref": "#/$defs/Padded"} for index in range(1100)},
            },
            "Padded": {"type": "string", "description": " " * 9_500},
        },
    }

    mapped: Final = config.map_openai_params(
        non_default_params={"tools": [_function_tool("padded", deepcopy(padded))]},
        optional_params={},
        model="gemini-2.5-flash",
        drop_params=False,
    )

    assert mapped["tools"][0]["function_declarations"][0]["parametersJsonSchema"] == padded


def _holder_of_codes(code: dict[str, object]) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {f"code{index}": {"$ref": "#/$defs/Code"} for index in range(150)},
        "$defs": {"Code": code},
    }


_LONG_NUMBER_LISTS: Final = pytest.mark.parametrize(
    "code",
    [{"type": "integer", "x-codes": list(range(20_000))}, {"type": "integer", "examples": list(range(20_000))}],
    ids=["extension", "examples"],
)


@pytest.mark.timeout(30)
@_LONG_NUMBER_LISTS
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_a_union_root_tool_whose_shared_def_holds_a_long_number_list_is_sent_with_defs_kept(
    config: VertexGeminiConfig, code: dict[str, object]
) -> None:
    holder: Final = _holder_of_codes(code)
    union_root: Final = {
        "anyOf": [{"$ref": "#/$defs/Holder"}, {"type": "null"}],
        "$defs": {"Holder": {key: value for key, value in holder.items() if key != "$defs"}, "Code": code},
    }

    mapped: Final = config.map_openai_params(
        non_default_params={"tools": [_function_tool("codes", deepcopy(union_root))]},
        optional_params={},
        model="gemini-3.8-flash",
        drop_params=False,
    )

    assert mapped["tools"][0]["function_declarations"][0]["parametersJsonSchema"] == union_root


@pytest.mark.timeout(30)
@_LONG_NUMBER_LISTS
@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_a_response_schema_whose_shared_def_holds_a_long_number_list_is_sent_with_defs_kept(
    config: VertexGeminiConfig, code: dict[str, object]
) -> None:
    schema: Final = _holder_of_codes(code)

    mapped: Final = config.map_openai_params(
        non_default_params={
            "response_format": {"type": "json_schema", "json_schema": {"name": "codes", "schema": deepcopy(schema)}}
        },
        optional_params={},
        model="gemini-3.8-flash",
        drop_params=False,
    )

    assert mapped["response_json_schema"] == schema


@pytest.mark.parametrize("config", [GoogleAIStudioGeminiConfig(), VertexGeminiConfig()])
def test_a_tool_inlining_past_the_limit_on_its_own_is_named_alone_after_a_small_tool(
    config: VertexGeminiConfig,
) -> None:
    with pytest.raises(litellm.ContextWindowExceededError) as raised:
        config.map_openai_params(
            non_default_params={
                "tools": [
                    _function_tool("small", _schema_inlining_past(_NOTE_BYTES)),
                    _function_tool("big", _schema_inlining_past(DEFS_MAX_INLINED_BYTES)),
                ]
            },
            optional_params={},
            model="gemini-2.5-flash",
            drop_params=False,
        )

    assert "tool 'big' takes" in raised.value.message


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("config", "provider"), [(GoogleAIStudioGeminiConfig(), "gemini"), (VertexGeminiConfig(), "vertex_ai")]
)
def test_a_response_json_schema_whose_defs_double_at_every_level_gets_a_context_window_error_before_it_is_sent(
    config: VertexGeminiConfig, provider: str
) -> None:
    with pytest.raises(litellm.ContextWindowExceededError) as raised:
        config.map_openai_params(
            non_default_params={
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "tree", "schema": _defs_doubling_at_every_level(30)},
                }
            },
            optional_params={},
            model="gemini-2.5-flash",
            drop_params=False,
        )

    assert raised.value.llm_provider == provider
    assert raised.value.status_code == 400
    assert "the response schema" in raised.value.message


def test_vertex_ai_response_json_schema_preserves_refs_for_gemini_2():
    """
    Test that $defs and $ref are preserved for Gemini 2.0+ models using responseJsonSchema.

    Gemini 2.0+ supports standard JSON Schema with $ref/$defs natively.
    Unpacking them inflates nesting depth and can exceed Gemini's limit.
    """
    v = VertexGeminiConfig()

    schema = cast(dict, v.get_json_schema_from_pydantic_object(MathReasoning))

    # Pydantic generates $defs with $ref — verify our test input has them
    assert "$defs" in schema["json_schema"]["schema"]

    transformed_request = v.map_openai_params(
        non_default_params={
            "messages": [{"role": "user", "content": "Hello, world!"}],
            "response_format": schema,
        },
        optional_params={},
        model="gemini-2.5-flash",  # Gemini 2.0+ uses responseJsonSchema
        drop_params=False,
    )

    # $defs and $ref should be preserved (not unpacked)
    assert "response_json_schema" in transformed_request
    result_schema = transformed_request["response_json_schema"]
    assert "$defs" in result_schema, "responseJsonSchema should preserve $defs for Gemini 2.0+"


def test_vertex_ai_get_json_schema_preserves_refs_for_nested_pydantic():
    """
    Test that get_json_schema_from_pydantic_object uses model_json_schema()
    (which preserves $ref/$defs) instead of OpenAI's to_strict_json_schema()
    (which inlines all $ref, inflating nesting depth).

    This is the root cause fix for https://github.com/BerriAI/litellm/issues/21014
    """
    from pydantic import Field

    class Inner(BaseModel):
        value: str = Field(description="A value")

    class Outer(BaseModel):
        first: Inner = Field(description="First inner")
        second: Inner = Field(description="Second inner")

    # VertexGeminiConfig override should preserve $ref
    config = VertexGeminiConfig()
    result = config.get_json_schema_from_pydantic_object(Outer)

    assert result is not None
    schema = result["json_schema"]["schema"]
    schema_str = json.dumps(schema)

    # model_json_schema() produces $ref/$defs; to_strict_json_schema() inlines them
    assert "$defs" in schema, "Schema should have $defs (not inlined)"
    assert "$ref" in schema_str, "Schema should have $ref references (not inlined)"

    # GoogleAIStudioGeminiConfig inherits the same behavior
    gemini_config = GoogleAIStudioGeminiConfig()
    result2 = gemini_config.get_json_schema_from_pydantic_object(Outer)
    schema2 = result2["json_schema"]["schema"]
    assert "$defs" in schema2, "GoogleAIStudioGeminiConfig should also preserve $defs"


def test_vertex_ai_response_json_schema_for_gemini_2():
    """
    Test that Gemini 2.0+ models automatically use responseJsonSchema.

    responseJsonSchema uses standard JSON Schema format:
    - lowercase types (string, object, etc.)
    - no propertyOrdering required
    - supports additionalProperties
    """
    v = VertexGeminiConfig()

    transformed_request = v.map_openai_params(
        non_default_params={
            "messages": [{"role": "user", "content": "Hello, world!"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "test_schema",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "age": {"type": "integer"},
                        },
                        "required": ["name"],
                        "additionalProperties": False,
                    },
                },
            },
        },
        optional_params={},
        model="gemini-2.0-flash",  # Gemini 2.0+ automatically uses responseJsonSchema
        drop_params=False,
    )

    # Should use response_json_schema, not response_schema
    assert "response_json_schema" in transformed_request
    assert "response_schema" not in transformed_request

    # Types should be lowercase (standard JSON Schema format)
    assert transformed_request["response_json_schema"]["type"] == "object"
    assert transformed_request["response_json_schema"]["properties"]["name"]["type"] == "string"
    assert transformed_request["response_json_schema"]["properties"]["age"]["type"] == "integer"

    # Should NOT have propertyOrdering (not needed for responseJsonSchema)
    assert "propertyOrdering" not in transformed_request["response_json_schema"]

    # additionalProperties should be preserved (supported by responseJsonSchema)
    assert transformed_request["response_json_schema"].get("additionalProperties") == False


def test_vertex_ai_response_schema_for_old_models():
    """
    Test that older models (Gemini 1.5) automatically use responseSchema.
    """
    v = VertexGeminiConfig()

    transformed_request = v.map_openai_params(
        non_default_params={
            "messages": [{"role": "user", "content": "Hello, world!"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "test_schema",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                        },
                    },
                },
            },
        },
        optional_params={},
        model="gemini-1.5-flash",  # Old model automatically uses responseSchema
        drop_params=False,
    )

    # Should use response_schema for older models
    assert "response_schema" in transformed_request
    assert "response_json_schema" not in transformed_request


def test_vertex_ai_retain_property_ordering():
    """
    Test that existing propertyOrdering is preserved for older models using responseSchema.
    """
    v = VertexGeminiConfig()
    transformed_request = v.map_openai_params(
        non_default_params={
            "messages": [{"role": "user", "content": "Hello, world!"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "math_reasoning",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "output": {"type": "string"},
                            "thought": {"type": "string"},
                        },
                        "propertyOrdering": ["thought", "output"],
                    },
                },
            },
        },
        optional_params={},
        model="gemini-1.5-flash",  # Old model uses responseSchema which needs propertyOrdering
        drop_params=False,
    )

    schema = transformed_request["response_schema"]
    # should leave existing value alone, despite dictionary ordering
    assert schema["propertyOrdering"] == ["thought", "output"]


def test_vertex_ai_thinking_output_part():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )
    from litellm.types.llms.vertex_ai import HttpxPartType

    v = VertexGeminiConfig()
    parts = [
        HttpxPartType(
            thought=True,
            text="I'm thinking...",
        ),
        HttpxPartType(text="Hello world"),
    ]
    content, reasoning_content = v.get_assistant_content_message(parts=parts)
    assert content == "Hello world"
    assert reasoning_content == "I'm thinking..."


def test_vertex_ai_empty_content():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )
    from litellm.types.llms.vertex_ai import HttpxPartType

    v = VertexGeminiConfig()
    parts = [
        HttpxPartType(
            functionCall={
                "name": "get_current_weather",
                "arguments": "{}",
            },
        ),
    ]
    content, reasoning_content = v.get_assistant_content_message(parts=parts)
    assert content is None
    assert reasoning_content is None


@pytest.mark.parametrize(
    "usage_metadata, inclusive, expected_usage",
    [
        (
            UsageMetadata(
                promptTokenCount=10,
                candidatesTokenCount=10,
                totalTokenCount=20,
                thoughtsTokenCount=5,
            ),
            True,
            Usage(
                prompt_tokens=10,
                completion_tokens=10,
                total_tokens=20,
                reasoning_tokens=5,
            ),
        ),
        (
            UsageMetadata(
                promptTokenCount=10,
                candidatesTokenCount=5,
                totalTokenCount=20,
                thoughtsTokenCount=5,
            ),
            False,
            Usage(
                prompt_tokens=10,
                completion_tokens=10,
                total_tokens=20,
                reasoning_tokens=5,
            ),
        ),
        (
            UsageMetadata(
                promptTokenCount=4647,
                candidatesTokenCount=1495,
                totalTokenCount=29426,
                thoughtsTokenCount=10785,
                toolUsePromptTokenCount=12499,
            ),
            False,
            Usage(
                prompt_tokens=17146,
                completion_tokens=12280,
                total_tokens=29426,
                reasoning_tokens=10785,
            ),
        ),
    ],
)
def test_vertex_ai_candidate_token_count_inclusive(usage_metadata, inclusive, expected_usage):
    """
    Test that the candidate token count is inclusive of the thinking token count
    """
    v = VertexGeminiConfig()
    assert VertexGeminiConfig.is_candidate_token_count_inclusive(usage_metadata) is inclusive

    usage = v.calculate_usage(completion_response={"usageMetadata": usage_metadata})
    assert usage.prompt_tokens == expected_usage.prompt_tokens
    assert usage.completion_tokens == expected_usage.completion_tokens
    assert usage.total_tokens == expected_usage.total_tokens


def test_vertex_ai_grounded_usage_surfaces_tool_use_tokens():
    """
    Grounded Gemini requests (googleSearch) return toolUsePromptTokenCount as part of totalTokenCount.
    Regression for https://github.com/BerriAI/litellm/issues/33530: it must be folded into
    prompt_tokens (so prompt_tokens + completion_tokens == total_tokens) and surfaced on
    prompt_tokens_details.tool_use_tokens.
    """
    v = VertexGeminiConfig()
    usage_metadata = UsageMetadata(
        promptTokenCount=4647,
        candidatesTokenCount=1495,
        totalTokenCount=29426,
        thoughtsTokenCount=10785,
        toolUsePromptTokenCount=12499,
    )

    usage = v.calculate_usage(completion_response={"usageMetadata": usage_metadata})

    assert usage.prompt_tokens + usage.completion_tokens == usage.total_tokens
    assert usage.prompt_tokens_details.tool_use_tokens == 12499


def test_vertex_ai_non_grounded_usage_omits_tool_use_tokens():
    """Non-grounded responses must not surface a tool_use_tokens field on prompt_tokens_details."""
    v = VertexGeminiConfig()
    usage_metadata = UsageMetadata(
        promptTokenCount=10,
        candidatesTokenCount=10,
        totalTokenCount=20,
    )

    usage = v.calculate_usage(completion_response={"usageMetadata": usage_metadata})

    assert usage.prompt_tokens == 10
    assert not hasattr(usage.prompt_tokens_details, "tool_use_tokens")


def test_response_has_search_grounding_detection():
    """
    groundingMetadata.webSearchQueries signals an actual Google Search and
    groundingMetadata.groundingChunks[].maps signals a Google Maps lookup. URL context also
    emits groundingMetadata (web groundingChunks but no webSearchQueries) and must not be
    treated as billable grounding.
    """
    assert (
        VertexGeminiConfig._response_has_search_grounding(
            {"candidates": [{"groundingMetadata": {"webSearchQueries": ["latest nobel physics"]}}]}
        )
        is True
    )
    assert (
        VertexGeminiConfig._response_has_search_grounding(
            {
                "candidates": [
                    {
                        "urlContextMetadata": {"urlMetadata": []},
                        "groundingMetadata": {
                            "groundingChunks": [{"web": {"uri": "https://example.com", "title": "Example"}}]
                        },
                    }
                ]
            }
        )
        is False
    )
    assert (
        VertexGeminiConfig._response_has_search_grounding(
            {"candidates": [{"groundingMetadata": {"webSearchQueries": []}}]}
        )
        is False
    )
    assert VertexGeminiConfig._response_has_search_grounding({"candidates": []}) is False
    assert VertexGeminiConfig._response_has_search_grounding({}) is False
    assert (
        VertexGeminiConfig._response_has_search_grounding(
            {
                "candidates": [
                    {
                        "groundingMetadata": {
                            "groundingChunks": [{"maps": {"uri": "https://maps.google.com/?cid=1", "placeId": "p1"}}]
                        }
                    }
                ]
            }
        )
        is True
    )


def test_vertex_ai_maps_grounding_tool_use_tokens_excluded_from_prompt_tokens():
    """
    Grounding with Google Maps retrieved tokens are billed like Google Search grounding: a
    separate per-request / per-query fee, with toolUsePromptTokenCount surfaced on
    prompt_tokens_details.tool_use_tokens but excluded from prompt_tokens. Before Maps detection
    existed, a Vertex AI Maps-only response folded the 120 tool-use tokens into prompt_tokens.
    Regression for https://github.com/BerriAI/litellm/issues/35906
    """
    v = VertexGeminiConfig()
    completion_response = {
        "candidates": [
            {
                "groundingMetadata": {
                    "groundingChunks": [{"maps": {"uri": "https://maps.google.com/?cid=1", "placeId": "p1"}}]
                }
            }
        ],
        "usageMetadata": UsageMetadata(
            promptTokenCount=15,
            candidatesTokenCount=100,
            toolUsePromptTokenCount=120,
            totalTokenCount=235,
        ),
    }

    usage = v.calculate_usage(completion_response=completion_response)

    assert usage.prompt_tokens == 15
    assert usage.completion_tokens == 100
    assert usage.total_tokens == 235
    assert usage.prompt_tokens_details.tool_use_tokens == 120


def test_vertex_ai_maps_grounding_sets_google_maps_grounding_requests_non_streaming():
    """
    A Vertex AI Maps-only response (groundingChunks[].maps, no webSearchQueries) must set
    google_maps_grounding_requests and leave web_search_requests unset, so the Maps fee is
    billed instead of nothing (Vertex) or the Google Search fee (Gemini API).
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    completion_response = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Here are some coffee shops"}], "role": "model"},
                "finishReason": "STOP",
                "groundingMetadata": {
                    "groundingChunks": [{"maps": {"uri": "https://maps.google.com/?cid=1", "placeId": "p1"}}],
                    "groundingSupports": [],
                },
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 15,
            "candidatesTokenCount": 100,
            "totalTokenCount": 115,
        },
    }

    raw_response = MagicMock()
    raw_response.json.return_value = completion_response

    result = VertexGeminiConfig().transform_response(
        model="gemini-2.5-flash",
        raw_response=raw_response,
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[],
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    usage = result.usage
    assert usage.prompt_tokens_details.google_maps_grounding_requests == 1
    assert not hasattr(usage.prompt_tokens_details, "web_search_requests")


def test_vertex_ai_search_grounding_tool_use_tokens_excluded_from_prompt_tokens():
    """
    Grounding with Google Search retrieved tokens are not billed at the input token rate
    (Google charges a separate per-request / per-query search fee), so toolUsePromptTokenCount
    must be surfaced on prompt_tokens_details.tool_use_tokens but excluded from prompt_tokens.
    See https://ai.google.dev/gemini-api/docs/pricing and
    https://github.com/BerriAI/litellm/discussions/33198
    """
    v = VertexGeminiConfig()
    completion_response = {
        "candidates": [{"groundingMetadata": {"webSearchQueries": ["latest nobel physics"]}}],
        "usageMetadata": UsageMetadata(
            promptTokenCount=19,
            candidatesTokenCount=304,
            thoughtsTokenCount=122,
            toolUsePromptTokenCount=142,
            totalTokenCount=587,
        ),
    }

    usage = v.calculate_usage(completion_response=completion_response)

    assert usage.prompt_tokens == 19
    assert usage.completion_tokens == 304 + 122
    assert usage.total_tokens == 587
    assert usage.prompt_tokens_details.tool_use_tokens == 142
    assert usage.total_tokens - usage.prompt_tokens - usage.completion_tokens == 142


def test_vertex_ai_url_context_tool_use_tokens_billed_as_input_tokens():
    """
    URL context / File Search / code execution tool-use tokens are billed as input tokens, so
    toolUsePromptTokenCount is folded into prompt_tokens when the response is not search grounded.
    """
    v = VertexGeminiConfig()
    completion_response = {
        "candidates": [
            {
                "urlContextMetadata": {"urlMetadata": []},
                "groundingMetadata": {"groundingChunks": [{"web": {"uri": "https://example.com", "title": "Example"}}]},
            }
        ],
        "usageMetadata": UsageMetadata(
            promptTokenCount=19,
            candidatesTokenCount=304,
            thoughtsTokenCount=122,
            toolUsePromptTokenCount=142,
            totalTokenCount=587,
        ),
    }

    usage = v.calculate_usage(completion_response=completion_response)

    assert usage.prompt_tokens == 19 + 142
    assert usage.completion_tokens == 304 + 122
    assert usage.total_tokens == 587
    assert usage.prompt_tokens_details.tool_use_tokens == 142
    assert usage.total_tokens - usage.prompt_tokens - usage.completion_tokens == 0


def test_url_context_tool_use_tokens_are_priced_as_input():
    """
    URL context tool-use tokens are billed at the input token rate, so the input cost must
    cover every token counted in usage.prompt_tokens, not just the reported text modality.
    See https://github.com/BerriAI/litellm/issues/45991
    """
    v = VertexGeminiConfig()
    completion_response = {
        "candidates": [
            {
                "urlContextMetadata": {"urlMetadata": []},
                "groundingMetadata": {"groundingChunks": [{"web": {"uri": "https://example.com", "title": "Example"}}]},
            }
        ],
        "usageMetadata": UsageMetadata(
            promptTokenCount=23,
            candidatesTokenCount=10,
            toolUsePromptTokenCount=14115,
            totalTokenCount=14148,
            promptTokensDetails=[{"modality": "TEXT", "tokenCount": 23}],
            toolUsePromptTokensDetails=[{"modality": "TEXT", "tokenCount": 14115}],
        ),
    }

    usage = v.calculate_usage(completion_response=completion_response)

    assert usage.prompt_tokens == 23 + 14115
    assert usage.prompt_tokens_details.text_tokens == usage.prompt_tokens
    input_rate: Final = litellm.get_model_info("gemini-2.5-flash")["input_cost_per_token"]
    prompt_cost, _ = litellm.cost_per_token(model="gemini/gemini-2.5-flash", usage_object=usage)
    assert prompt_cost == usage.prompt_tokens * input_rate


def test_search_grounding_tool_use_tokens_stay_unpriced():
    """
    Grounding with Google Search tokens are not billed at the input token rate (a separate
    per-query search fee applies), so neither prompt_tokens nor the input cost may grow with
    toolUsePromptTokenCount.
    """
    v = VertexGeminiConfig()
    completion_response = {
        "candidates": [{"groundingMetadata": {"webSearchQueries": ["latest nobel physics"]}}],
        "usageMetadata": UsageMetadata(
            promptTokenCount=23,
            candidatesTokenCount=10,
            toolUsePromptTokenCount=14115,
            totalTokenCount=14148,
            promptTokensDetails=[{"modality": "TEXT", "tokenCount": 23}],
            toolUsePromptTokensDetails=[{"modality": "TEXT", "tokenCount": 14115}],
        ),
    }

    usage = v.calculate_usage(completion_response=completion_response)

    assert usage.prompt_tokens == 23
    assert usage.prompt_tokens_details.text_tokens == 23
    input_rate: Final = litellm.get_model_info("gemini-2.5-flash")["input_cost_per_token"]
    prompt_cost, _ = litellm.cost_per_token(model="gemini/gemini-2.5-flash", usage_object=usage)
    assert prompt_cost == 23 * input_rate


def test_missing_prompt_tokens_details_still_prices_the_full_prompt():
    """
    Gemini omits promptTokensDetails on some tool-use responses, leaving text_tokens unset.
    That None must be preserved so input billing falls back to the full prompt_tokens, and
    must not be turned into a concrete count that prices only part of the prompt.
    """
    v = VertexGeminiConfig()
    completion_response = {
        "candidates": [
            {
                "urlContextMetadata": {"urlMetadata": []},
                "groundingMetadata": {"groundingChunks": [{"web": {"uri": "https://example.com", "title": "Example"}}]},
            }
        ],
        "usageMetadata": UsageMetadata(
            promptTokenCount=23,
            candidatesTokenCount=10,
            toolUsePromptTokenCount=14115,
            totalTokenCount=14148,
        ),
    }

    usage = v.calculate_usage(completion_response=completion_response)

    assert usage.prompt_tokens == 23 + 14115
    assert usage.prompt_tokens_details.text_tokens is None
    input_rate: Final = litellm.get_model_info("gemini-2.5-flash")["input_cost_per_token"]
    prompt_cost, _ = litellm.cost_per_token(model="gemini/gemini-2.5-flash", usage_object=usage)
    assert prompt_cost == usage.prompt_tokens * input_rate


def test_streaming_chunk_includes_reasoning_tokens():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    litellm_logging = MagicMock()

    # Simulate a streaming chunk as would be received from Gemini
    chunk = {
        "candidates": [{"content": {"parts": [{"text": "Hello"}]}}],
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 7,
            "totalTokenCount": 12,
            "thoughtsTokenCount": 3,
        },
    }
    iterator = ModelResponseIterator(streaming_response=[], sync_stream=True, logging_obj=litellm_logging)
    streaming_chunk = iterator.chunk_parser(chunk)
    assert streaming_chunk.usage is not None
    assert streaming_chunk.usage.prompt_tokens == 5
    assert streaming_chunk.usage.completion_tokens == 7
    assert streaming_chunk.usage.total_tokens == 12
    assert streaming_chunk.usage.completion_tokens_details.reasoning_tokens == 3


def test_streaming_chunk_includes_reasoning_content():
    """
    Ensure that when Gemini returns a chunk with `thought=True`, the parser maps it to `reasoning_content`.
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    litellm_logging = MagicMock()

    # Simulate a streaming chunk from Gemini which contains reasoning (thought) content
    chunk = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": "I'm thinking through the problem...",
                            "thought": True,
                        }
                    ]
                }
            }
        ],
        "usageMetadata": {},
    }

    iterator = ModelResponseIterator(streaming_response=[], sync_stream=True, logging_obj=litellm_logging)
    streaming_chunk = iterator.chunk_parser(chunk)

    # The text content should be empty and reasoning_content should be populated
    assert streaming_chunk.choices[0].delta.content is None
    assert streaming_chunk.choices[0].delta.reasoning_content == "I'm thinking through the problem..."


def test_streaming_chunk_with_tool_calls_and_thought_includes_reasoning_content():
    """
    Test that when Gemini returns a streaming chunk with both thought: true parts
    AND tool calls, the reasoning_content is correctly extracted from the thought parts.

    Per Google's docs: thought: true indicates reasoning content, NOT thoughtSignature.
    thoughtSignature is just a token for multi-turn context preservation.
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    litellm_logging = MagicMock()

    chunk = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": "Let me think about how to get the time...",
                            "thought": True,  # This indicates reasoning content
                        },
                        {
                            "functionCall": {
                                "name": "get_current_time",
                                "args": {"timezone": "America/New_York"},
                            },
                            "thoughtSignature": "EsEDCr4DAdHtim...",  # Just a token, not reasoning
                        },
                    ]
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 68,
            "candidatesTokenCount": 120,
            "totalTokenCount": 188,
        },
    }

    iterator = ModelResponseIterator(streaming_response=[], sync_stream=True, logging_obj=litellm_logging)
    streaming_chunk = iterator.chunk_parser(chunk)

    # Verify reasoning_content comes from the thought: true part
    assert streaming_chunk.choices[0].delta.reasoning_content == "Let me think about how to get the time..."

    # Verify tool calls are also present
    assert streaming_chunk.choices[0].delta.tool_calls is not None
    assert len(streaming_chunk.choices[0].delta.tool_calls) == 1
    assert streaming_chunk.choices[0].delta.tool_calls[0].function.name == "get_current_time"


def test_streaming_chunk_with_tool_calls_no_thought_no_reasoning_content():
    """
    Test that when Gemini returns tool calls with thoughtSignature but WITHOUT
    thought: true, there is NO reasoning_content.

    This is a regression test for the bug where functionCall data was incorrectly
    being placed into reasoning_content when thoughtSignature was present.
    Per Google's docs: thoughtSignature is just a token for multi-turn, not reasoning.
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    litellm_logging = MagicMock()

    chunk = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "get_current_time",
                                "args": {"timezone": "America/New_York"},
                            },
                            "thoughtSignature": "EsEDCr4DAdHtim...",  # Just a token, NOT thought: true
                        }
                    ]
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 68,
            "candidatesTokenCount": 120,
            "totalTokenCount": 188,
        },
    }

    iterator = ModelResponseIterator(streaming_response=[], sync_stream=True, logging_obj=litellm_logging)
    streaming_chunk = iterator.chunk_parser(chunk)

    # reasoning_content should be None - thoughtSignature alone does NOT mean reasoning
    assert getattr(streaming_chunk.choices[0].delta, "reasoning_content", None) is None

    # Tool calls should still work
    assert streaming_chunk.choices[0].delta.tool_calls is not None
    assert len(streaming_chunk.choices[0].delta.tool_calls) == 1
    assert streaming_chunk.choices[0].delta.tool_calls[0].function.name == "get_current_time"


def test_vertex_ai_usage_metadata_response_token_count():
    """For Gemini Live API"""

    v = VertexGeminiConfig()
    usage_metadata = {
        "promptTokenCount": 66,
        "responseTokenCount": 74,
        "totalTokenCount": 131,
        "promptTokensDetails": [
            {"modality": "TEXT", "tokenCount": 57},
            {"modality": "IMAGE", "tokenCount": 9},
        ],
        "responseTokensDetails": [{"modality": "TEXT", "tokenCount": 74}],
    }
    usage_metadata = UsageMetadata(**usage_metadata)
    result = v.calculate_usage(completion_response={"usageMetadata": usage_metadata})
    print("result", result)
    assert result.prompt_tokens == 66
    assert result.completion_tokens == 74
    assert result.total_tokens == 131
    assert result.prompt_tokens_details.text_tokens == 57
    assert result.prompt_tokens_details.image_tokens == 9
    assert result.prompt_tokens_details.audio_tokens is None
    assert result.prompt_tokens_details.cached_tokens is None
    assert result.completion_tokens_details.text_tokens == 74


def test_vertex_ai_usage_metadata_with_image_tokens():
    """Test candidatesTokensDetails with IMAGE modality (e.g., Imagen models)

    This test simulates the case where candidatesTokenCount is EXCLUSIVE of thoughtsTokenCount.
    Gemini API returns: totalTokenCount = promptTokenCount + candidatesTokenCount + thoughtsTokenCount
    """
    v = VertexGeminiConfig()
    usage_metadata = {
        "promptTokenCount": 14,
        "candidatesTokenCount": 1442,  # Does NOT include thoughtsTokenCount
        "totalTokenCount": 1614,  # 14 + 1442 + 158
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 14}],
        "candidatesTokensDetails": [
            {"modality": "IMAGE", "tokenCount": 1120},
            {"modality": "TEXT", "tokenCount": 322},  # 1442 - 1120 = 322
        ],
        "thoughtsTokenCount": 158,
    }
    usage_metadata = UsageMetadata(**usage_metadata)
    result = v.calculate_usage(completion_response={"usageMetadata": usage_metadata})
    print("result", result)

    # Verify basic token counts
    assert result.prompt_tokens == 14
    # completion_tokens = candidatesTokenCount + thoughtsTokenCount (when exclusive)
    assert result.completion_tokens == 1600  # 1442 + 158
    assert result.total_tokens == 1614

    # Verify detailed token breakdown
    assert result.completion_tokens_details.image_tokens == 1120
    assert result.completion_tokens_details.text_tokens == 322
    assert result.completion_tokens_details.reasoning_tokens == 158

    # Verify the math: completion_tokens = image + text + reasoning
    # 1600 = 1120 (image) + 322 (text) + 158 (reasoning)
    assert (
        result.completion_tokens_details.image_tokens
        + result.completion_tokens_details.text_tokens
        + result.completion_tokens_details.reasoning_tokens
        == result.completion_tokens
    )


def test_vertex_ai_usage_metadata_with_image_tokens_auto_calculated_text():
    """Test that text_tokens is auto-calculated when only IMAGE modality is provided

    This test verifies the auto-calculation logic at line 1367-1372 in vertex_and_google_ai_studio_gemini.py
    """
    v = VertexGeminiConfig()
    usage_metadata = {
        "promptTokenCount": 14,
        "candidatesTokenCount": 1442,
        "totalTokenCount": 1614,  # 14 + 1442 + 158 (exclusive)
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 14}],
        "candidatesTokensDetails": [
            {"modality": "IMAGE", "tokenCount": 1120}
            # TEXT modality omitted - should be auto-calculated
        ],
        "thoughtsTokenCount": 158,
    }
    usage_metadata = UsageMetadata(**usage_metadata)
    result = v.calculate_usage(completion_response={"usageMetadata": usage_metadata})
    print("result", result)

    # Verify basic token counts
    assert result.prompt_tokens == 14
    assert result.completion_tokens == 1600  # 1442 + 158
    assert result.total_tokens == 1614

    # Verify image_tokens is set
    assert result.completion_tokens_details.image_tokens == 1120

    # Verify text_tokens is auto-calculated: candidatesTokenCount - image_tokens
    # Note: reasoning_tokens is NOT subtracted here because candidatesTokenCount is exclusive
    # 1442 - 1120 = 322
    expected_text_tokens = 1442 - 1120
    assert result.completion_tokens_details.text_tokens == expected_text_tokens
    assert result.completion_tokens_details.reasoning_tokens == 158


def test_vertex_ai_usage_metadata_with_image_tokens_in_prompt():
    """Test promptTokensDetails with IMAGE modality for multimodal inputs

    This test verifies the fix for issue #18182 where image_tokens were missing
    from prompt_tokens_details when calling Gemini models with image inputs.

    Example scenario: User sends a text prompt + image, and Gemini generates an image response.
    The promptTokensDetails should include both TEXT and IMAGE token counts.

    In this test case, candidatesTokenCount is INCLUSIVE of thoughtsTokenCount because:
    promptTokenCount (533) + candidatesTokenCount (1337) = totalTokenCount (1870)
    """
    v = VertexGeminiConfig()
    usage_metadata = {
        "promptTokenCount": 533,
        "candidatesTokenCount": 1337,  # INCLUSIVE of thoughtsTokenCount
        "totalTokenCount": 1870,
        "promptTokensDetails": [
            {"modality": "IMAGE", "tokenCount": 527},
            {"modality": "TEXT", "tokenCount": 6},
        ],
        "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 1120}],
        "thoughtsTokenCount": 217,
    }
    usage_metadata = UsageMetadata(**usage_metadata)
    result = v.calculate_usage(completion_response={"usageMetadata": usage_metadata})
    print("result", result)

    # Verify basic token counts
    assert result.prompt_tokens == 533
    # candidatesTokenCount is INCLUSIVE, so completion_tokens = candidatesTokenCount
    assert result.completion_tokens == 1337
    assert result.total_tokens == 1870

    # Verify prompt_tokens_details includes both text and image tokens
    assert result.prompt_tokens_details.text_tokens == 6
    assert result.prompt_tokens_details.image_tokens == 527

    # Verify completion_tokens_details
    assert result.completion_tokens_details.image_tokens == 1120
    assert result.completion_tokens_details.reasoning_tokens == 217

    # Verify the math: prompt_tokens = text + image
    # 533 = 6 (text) + 527 (image)
    assert result.prompt_tokens_details.text_tokens + result.prompt_tokens_details.image_tokens == result.prompt_tokens


def test_map_response_modalities_video():
    """The video modality maps to VIDEO instead of MODALITY_UNSPECIFIED, which Gemini rejects."""
    v = VertexGeminiConfig()
    assert v.map_response_modalities(["text", "video"]) == ["TEXT", "VIDEO"]


def test_vertex_ai_usage_metadata_accumulates_duplicate_modalities():
    """Ensure _calculate_usage accumulates repeated modality entries."""
    v = VertexGeminiConfig()
    usage_metadata = {
        "promptTokenCount": 210,
        "cachedContentTokenCount": 54,
        "candidatesTokenCount": 50,
        "totalTokenCount": 260,
        "promptTokensDetails": [
            {"modality": "TEXT", "tokenCount": 20},
            {"modality": "IMAGE", "tokenCount": 90},
            {"modality": "IMAGE", "token_count": 100},
        ],
        "candidatesTokensDetails": [
            {"modality": "IMAGE", "tokenCount": 30},
            {"modality": "TEXT", "tokenCount": 15},
            {"modality": "TEXT", "token_count": 5},
        ],
        "cacheTokensDetails": [
            {"modality": "TEXT", "tokenCount": 4},
            {"modality": "IMAGE", "tokenCount": 40},
            {"modality": "IMAGE", "token_count": 10},
        ],
    }
    usage_metadata = UsageMetadata(**usage_metadata)
    result = v.calculate_usage(completion_response={"usageMetadata": usage_metadata})

    assert result.prompt_tokens_details.text_tokens == 20
    assert result.prompt_tokens_details.image_tokens == 190
    assert result.prompt_tokens_details.cached_tokens == 54
    assert result.prompt_tokens_details.cached_tokens_details == CachedTokensDetails(text_tokens=4, image_tokens=50)

    # candidates details accumulate duplicate modalities
    assert result.completion_tokens_details.text_tokens == 20  # 15 + 5
    assert result.completion_tokens_details.image_tokens == 30
    assert result.completion_tokens == 50


def _gemini_usage_with_cached_audio(cached_audio_tokens: int) -> Usage:
    cache_tokens_details: Final = (
        (
            {"modality": "TEXT", "tokenCount": 5},
            {"modality": "AUDIO", "tokenCount": cached_audio_tokens},
        )
        if cached_audio_tokens > 0
        else ({"modality": "TEXT", "tokenCount": 5},)
    )
    completion_response: Final = {
        "usageMetadata": {
            "promptTokenCount": 40,
            "cachedContentTokenCount": 5 + cached_audio_tokens,
            "promptTokensDetails": (
                {"modality": "TEXT", "tokenCount": 20},
                {"modality": "AUDIO", "tokenCount": 20},
            ),
            "cacheTokensDetails": cache_tokens_details,
            "candidatesTokenCount": 7,
            "totalTokenCount": 47,
        }
    }
    return VertexGeminiConfig.calculate_usage(completion_response=completion_response)


def test_gemini_raw_usage_metadata_prices_cached_audio_at_its_batch_rate() -> None:
    model_info: Final[ModelInfo] = {
        "input_cost_per_token": 2e-6,
        "input_cost_per_token_batches": 1e-6,
        "input_cost_per_audio_token": 6e-6,
        "input_cost_per_audio_token_batches": 3e-6,
        "cache_read_input_token_cost": 8e-7,
        "cache_read_input_token_cost_batches": 4e-7,
        "cache_read_input_audio_token_cost": 5e-7,
        "cache_read_input_audio_token_cost_batches": 2e-7,
    }
    usage: Final = _gemini_usage_with_cached_audio(5)
    expected_prompt_cost: Final = (
        15 * model_info["input_cost_per_token_batches"]
        + 15 * model_info["input_cost_per_audio_token_batches"]
        + 5 * model_info["cache_read_input_token_cost_batches"]
        + 5 * model_info["cache_read_input_audio_token_cost_batches"]
    )

    prompt_cost, _ = batch_cost_calculator(
        usage=usage,
        model="gemini-audio-batch-test-model",
        custom_llm_provider="gemini",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx(expected_prompt_cost)


def test_gemini_raw_usage_metadata_prices_cached_audio_at_its_standard_rate() -> None:
    model_info: Final[ModelInfo] = {
        "input_cost_per_token": 2e-6,
        "input_cost_per_audio_token": 6e-6,
        "cache_read_input_token_cost": 8e-7,
        "cache_read_input_audio_token_cost": 5e-7,
    }
    usage: Final = _gemini_usage_with_cached_audio(5)
    expected_prompt_cost: Final = (
        15 * model_info["input_cost_per_token"]
        + 15 * model_info["input_cost_per_audio_token"]
        + 5 * model_info["cache_read_input_token_cost"]
        + 5 * model_info["cache_read_input_audio_token_cost"]
    )

    prompt_cost, _ = generic_cost_per_token(
        model="gemini-audio-standard-test-model",
        usage=usage,
        custom_llm_provider="gemini",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx(expected_prompt_cost)


def test_gemini_usage_totals_are_subtracted_once_and_audio_cache_rate_matches_audio_rate() -> None:
    model_info: Final[ModelInfo] = {
        "input_cost_per_token": 2e-6,
        "input_cost_per_audio_token": 6e-6,
        "cache_read_input_token_cost": 8e-7,
        "cache_read_input_audio_token_cost": 6e-6,
    }
    cached_usage: Final = _gemini_usage_with_cached_audio(5)
    uncached_usage: Final = _gemini_usage_with_cached_audio(0)
    cached_details: Final = parse_prompt_tokens_details(cached_usage)
    cached_prompt_cost, _ = generic_cost_per_token(
        model="gemini-audio-standard-test-model",
        usage=cached_usage,
        custom_llm_provider="gemini",
        model_info=model_info,
    )
    uncached_prompt_cost, _ = generic_cost_per_token(
        model="gemini-audio-standard-test-model",
        usage=uncached_usage,
        custom_llm_provider="gemini",
        model_info=model_info,
    )

    assert cached_usage.prompt_tokens_details.text_tokens == 20
    assert cached_usage.prompt_tokens_details.audio_tokens == 20
    assert cached_usage.prompt_tokens_details.cached_tokens_details == CachedTokensDetails(
        text_tokens=5, audio_tokens=5
    )
    assert cached_details["text_tokens"] == 15
    assert cached_details["audio_tokens"] == 15
    assert cached_prompt_cost == pytest.approx(uncached_prompt_cost)


def test_vertex_ai_map_thinking_param_with_budget_tokens_0():
    """
    If budget_tokens is 0, do not set includeThoughts to True
    """
    from litellm.types.llms.anthropic import AnthropicThinkingParam

    v = VertexGeminiConfig()
    thinking_param: AnthropicThinkingParam = {"type": "enabled", "budget_tokens": 0}
    assert "includeThoughts" not in v._map_thinking_param(thinking_param=thinking_param)

    thinking_param: AnthropicThinkingParam = {"type": "enabled", "budget_tokens": 100}
    assert v._map_thinking_param(thinking_param=thinking_param) == {
        "includeThoughts": True,
        "thinkingBudget": 100,
    }


def test_vertex_ai_map_thinking_param_without_budget_tokens_for_gemini_3():
    v = VertexGeminiConfig()
    result = v.map_openai_params(
        non_default_params={"thinking": {"type": "enabled"}},
        optional_params={},
        model="gemini-3.5-flash",
        drop_params=False,
    )

    assert result["thinkingConfig"] == {"includeThoughts": True}


def _budget_drop_warnings(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "thinking.budget_tokens" in r.getMessage()
    )


@pytest.mark.parametrize("budget", ("high", 1024.5, {"tokens": 1024}))
def test_gemini_non_integer_thinking_budget_drop_warns_once(budget: object, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        result: Final = VertexGeminiConfig().map_openai_params(
            non_default_params={"thinking": {"type": "enabled", "budget_tokens": budget}},
            optional_params={},
            model="gemini-2.5-flash",
            drop_params=False,
        )

    warnings: Final = _budget_drop_warnings(caplog)
    assert "thinkingBudget" not in result["thinkingConfig"]
    assert len(warnings) == 1
    assert f"thinking.budget_tokens={budget!r}" in warnings[0]
    assert "gemini-2.5-flash" in warnings[0]


def test_gemini_integer_thinking_budget_is_sent_without_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        result: Final = VertexGeminiConfig().map_openai_params(
            non_default_params={"thinking": {"type": "enabled", "budget_tokens": 2048}},
            optional_params={},
            model="gemini-2.5-flash",
            drop_params=False,
        )

    assert result["thinkingConfig"]["thinkingBudget"] == 2048
    assert _budget_drop_warnings(caplog) == ()


def test_gemini_3_thinking_budget_drop_warns_once(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        result: Final = VertexGeminiConfig().map_openai_params(
            non_default_params={"thinking": {"type": "enabled", "budget_tokens": 2048}},
            optional_params={},
            model="gemini-3-pro-preview",
            drop_params=False,
        )

    warnings: Final = _budget_drop_warnings(caplog)
    assert "thinkingBudget" not in result["thinkingConfig"]
    assert len(warnings) == 1
    assert "thinking.budget_tokens=2048" in warnings[0]
    assert "gemini-3-pro-preview" in warnings[0]


@pytest.mark.parametrize(
    "thinking",
    ({"type": "enabled"}, {"type": "enabled", "budget_tokens": 0}, {"type": "disabled", "budget_tokens": 2048}),
)
def test_gemini_3_thinking_without_a_dropped_budget_does_not_warn(
    thinking: dict[str, object], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        VertexGeminiConfig().map_openai_params(
            non_default_params={"thinking": thinking},
            optional_params={},
            model="gemini-3-pro-preview",
            drop_params=False,
        )

    assert _budget_drop_warnings(caplog) == ()


def test_vertex_ai_map_tools():
    v = VertexGeminiConfig()
    optional_params = {}
    tools = v.map_function(value=[{"code_execution": {}}], optional_params=optional_params)
    assert len(tools) == 1
    assert tools[0]["code_execution"] == {}
    print(tools)

    new_optional_params = {}
    new_tools = v.map_function(value=[{"codeExecution": {}}], optional_params=new_optional_params)
    assert len(new_tools) == 1
    print("new_tools", new_tools)
    assert new_tools[0]["code_execution"] == {}
    print(new_tools)

    assert tools == new_tools


def test_vertex_ai_map_tools_declares_a_namespace_by_its_members() -> None:
    namespace = {
        "type": "namespace",
        "name": "github",
        "tools": [
            {"type": "function", "name": "create_issue", "parameters": {"type": "object", "properties": {}}},
            {"type": "function", "function": {"name": "close_issue"}},
        ],
    }

    tools = VertexGeminiConfig().map_function(value=[namespace], optional_params={})

    assert [declaration["name"] for declaration in tools[0]["function_declarations"]] == [
        "create_issue",
        "close_issue",
    ]


def test_vertex_ai_map_tools_declares_a_namespace_member_like_the_same_chat_tool() -> None:
    parameters = {
        "type": "object",
        "properties": {"repo": {"$ref": "#/$defs/Repo"}, "label": {"type": ["string", "null"]}},
        "$defs": {"Repo": {"type": "string"}},
    }
    function = {"name": "create_issue", "description": "Open an issue", "parameters": parameters}
    namespace = {"type": "namespace", "name": "github", "tools": [{"type": "function", **function}]}

    from_namespace = VertexGeminiConfig().map_function(value=[namespace], optional_params={})
    from_chat_tool = VertexGeminiConfig().map_function(
        value=[{"type": "function", "function": function}], optional_params={}
    )

    assert from_namespace == from_chat_tool


_GET_WEATHER = {"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {}}}


_WEATHER_NAMESPACE = {"type": "namespace", "name": "weather", "tools": [_GET_WEATHER]}
_TOP_LEVEL_GET_WEATHER = {"type": "function", "function": {k: v for k, v in _GET_WEATHER.items() if k != "type"}}


@pytest.mark.parametrize(
    ("tools", "declared"),
    [
        (
            [{"type": "namespace", "name": "forecast", "tools": [_GET_WEATHER]}, _WEATHER_NAMESPACE],
            ["forecast__get_weather", "weather__get_weather"],
        ),
        ([_TOP_LEVEL_GET_WEATHER, _WEATHER_NAMESPACE], ["get_weather", "weather__get_weather"]),
        ([_WEATHER_NAMESPACE, _TOP_LEVEL_GET_WEATHER], ["weather__get_weather", "get_weather"]),
    ],
    ids=["namespaces_share_a_member", "top_level_first", "namespace_first"],
)
def test_vertex_ai_map_tools_declares_qualified_member_names_when_another_tool_declares_a_member_name(
    tools: list[dict], declared: list[str]
) -> None:
    mapped = VertexGeminiConfig().map_function(value=tools, optional_params={})

    assert [declaration["name"] for declaration in mapped[0]["function_declarations"]] == declared


def test_vertex_ai_map_tools_declares_a_member_a_namespace_lists_twice_once_from_its_first_entry() -> None:
    first = {**_GET_WEATHER, "description": "Current weather"}
    repeat = {**_GET_WEATHER, "description": "Forecast"}
    namespace = {"type": "namespace", "name": "weather", "tools": [first, repeat]}

    mapped = VertexGeminiConfig().map_function(value=[namespace], optional_params={})

    declarations = mapped[0]["function_declarations"]
    assert [(declaration["name"], declaration["description"]) for declaration in declarations] == [
        ("get_weather", "Current weather")
    ]


@pytest.mark.parametrize(
    ("tools", "declared"),
    [
        (
            [
                _WEATHER_NAMESPACE,
                _TOP_LEVEL_GET_WEATHER,
                {"type": "function", "function": {"name": "weather__get_weather", "description": "Top level"}},
            ],
            [("get_weather", None), ("weather__get_weather", "Top level")],
        ),
        (
            [
                {"type": "namespace", "name": "mcp__ops", "tools": [{"type": "function", "name": "exec"}]},
                {"type": "namespace", "name": "mcp", "tools": [{"type": "function", "name": "ops__exec"}]},
                {"type": "function", "function": {"name": "exec"}},
                {"type": "function", "function": {"name": "ops__exec"}},
            ],
            [("mcp__ops__exec", None), ("exec", None), ("ops__exec", None)],
        ),
        (
            [_TOP_LEVEL_GET_WEATHER, _TOP_LEVEL_GET_WEATHER, _WEATHER_NAMESPACE],
            [("get_weather", None), ("get_weather", None), ("weather__get_weather", None)],
        ),
    ],
    ids=[
        "top_level_function_has_the_qualified_name",
        "namespaces_build_one_qualified_name",
        "client_repeats_a_function",
    ],
)
def test_vertex_ai_map_tools_never_repeats_a_generated_name(
    tools: list[dict], declared: list[tuple[str, str | None]]
) -> None:
    mapped = VertexGeminiConfig().map_function(value=tools, optional_params={})

    declarations = mapped[0]["function_declarations"]
    assert [(declaration["name"], declaration.get("description")) for declaration in declarations] == declared


def test_vertex_ai_map_openai_params_qualifies_members_by_the_namespace_top_level_name() -> None:
    namespace = {
        "type": "namespace",
        "name": "safe",
        "function": {"name": "lookup"},
        "tools": [{"type": "function", "name": "lookup"}],
    }

    mapped = VertexGeminiConfig().map_openai_params(
        non_default_params={
            "tools": [namespace],
            "tool_choice": {"type": "function", "function": {"name": "lookup"}},
        },
        optional_params={},
        model="gemini-3.8-flash",
        drop_params=False,
    )

    declared = [declaration["name"] for tool in mapped["tools"] for declaration in tool["function_declarations"]]
    assert declared == ["safe__lookup"]
    assert mapped["tool_choice"]["functionCallingConfig"]["allowed_function_names"] == ["safe__lookup"]


def test_vertex_ai_map_openai_params_declares_qualified_member_names_when_functions_repeat_a_member() -> None:
    mapped = VertexGeminiConfig().map_openai_params(
        non_default_params={
            "tools": [{"type": "namespace", "name": "mcp__weather", "tools": [{"type": "function", "name": "lookup"}]}],
            "functions": [{"name": "lookup", "parameters": {"type": "object", "properties": {}}}],
        },
        optional_params={},
        model="gemini-3.8-flash",
        drop_params=False,
    )

    declared = [declaration["name"] for tool in mapped["tools"] for declaration in tool["function_declarations"]]
    assert declared == ["mcp__weather__lookup", "lookup"]


def test_vertex_ai_map_tools_keeps_repeated_chat_tools_when_no_namespace_is_sent() -> None:
    function = {k: v for k, v in _GET_WEATHER.items() if k != "type"}

    mapped = VertexGeminiConfig().map_function(
        value=[{"type": "function", "function": function}, {"type": "function", "function": function}],
        optional_params={},
    )

    assert [declaration["name"] for declaration in mapped[0]["function_declarations"]] == ["get_weather", "get_weather"]


@pytest.mark.parametrize(
    ("forced_name", "other_tools", "allowed_function_names"),
    [
        ("github", [], ["create_issue", "close_issue"]),
        ("close_issue", [], ["close_issue"]),
        ("github", [{"type": "function", "function": {"name": "github"}}], ["github"]),
        (
            "github",
            [{"type": "function", "function": {"name": "close_issue"}}],
            ["github__create_issue", "github__close_issue"],
        ),
        (
            "close_issue",
            [{"type": "namespace", "name": "gitlab", "tools": [{"type": "function", "name": "close_issue"}]}],
            ["github__close_issue", "gitlab__close_issue"],
        ),
        (
            "github",
            [
                {"type": "function", "function": {"name": "close_issue"}},
                {"type": "function", "function": {"name": "github__close_issue"}},
            ],
            ["github__create_issue"],
        ),
        (
            "close_issue",
            [
                {"type": "namespace", "name": "gitlab", "tools": [{"type": "function", "name": "close_issue"}]},
                {"type": "function", "function": {"name": "github__close_issue"}},
            ],
            ["gitlab__close_issue"],
        ),
        (
            "mcp",
            [
                {"type": "namespace", "name": "mcp__ops", "tools": [{"type": "function", "name": "exec"}]},
                {
                    "type": "namespace",
                    "name": "mcp",
                    "tools": [{"type": "function", "name": "ops__exec"}, {"type": "function", "name": "status"}],
                },
                {"type": "function", "function": {"name": "exec"}},
                {"type": "function", "function": {"name": "ops__exec"}},
            ],
            ["mcp__status"],
        ),
    ],
    ids=[
        "names_the_namespace",
        "names_a_member",
        "names_a_function_sharing_the_namespace_name",
        "names_a_namespace_whose_member_a_function_repeats",
        "names_a_member_two_namespaces_share",
        "names_a_namespace_whose_generated_name_a_function_holds",
        "names_a_member_whose_generated_name_a_function_holds",
        "names_a_namespace_whose_generated_name_another_namespace_holds",
    ],
)
def test_vertex_ai_tool_choice_forces_only_functions_gemini_is_sent(
    forced_name: str, other_tools: list[dict[str, object]], allowed_function_names: list[str]
) -> None:
    namespace = {
        "type": "namespace",
        "name": "github",
        "tools": [{"type": "function", "name": "create_issue"}, {"type": "function", "name": "close_issue"}],
    }

    mapped = VertexGeminiConfig().map_openai_params(
        non_default_params={
            "tools": [namespace, *other_tools],
            "tool_choice": {"type": "function", "function": {"name": forced_name}},
        },
        optional_params={},
        model="gemini-3.8-flash",
        drop_params=False,
    )

    declared = [declaration["name"] for declaration in mapped["tools"][0]["function_declarations"]]
    assert mapped["tool_choice"]["functionCallingConfig"]["allowed_function_names"] == allowed_function_names
    assert set(allowed_function_names) <= set(declared)


@pytest.mark.parametrize(
    ("forced_name", "tools"),
    [
        (
            "weather",
            [
                {"type": "namespace", "name": "weather", "tools": [{"type": "function", "name": "lookup"}]},
                {"type": "function", "function": {"name": "lookup"}},
                {"type": "function", "function": {"name": "weather__lookup"}},
            ],
        ),
        (
            "ops__exec",
            [
                {"type": "namespace", "name": "ops", "tools": [{"type": "function", "name": "exec"}]},
                {"type": "namespace", "name": "ops__exec", "tools": [{"type": "function", "name": "status"}]},
                {"type": "function", "function": {"name": "exec"}},
                {"type": "function", "function": {"name": "status"}},
                {"type": "function", "function": {"name": "ops__exec__status"}},
            ],
        ),
    ],
    ids=["its_members_lose_to_functions", "another_namespace_generates_its_name"],
)
def test_vertex_ai_tool_choice_naming_a_namespace_gemini_gets_no_member_of(
    forced_name: str, tools: list[dict[str, object]]
) -> None:
    params = {"tools": tools, "tool_choice": {"type": "function", "function": {"name": forced_name}}}

    with pytest.raises(litellm.UnsupportedParamsError, match=f"tool_choice '{forced_name}'"):
        VertexGeminiConfig().map_openai_params(
            non_default_params=params, optional_params={}, model="gemini-3.8-flash", drop_params=False
        )
    dropped = VertexGeminiConfig().map_openai_params(
        non_default_params=params, optional_params={}, model="gemini-3.8-flash", drop_params=True
    )

    assert "tool_choice" not in dropped
    assert dropped["tools"][0]["function_declarations"]


def test_vertex_ai_map_tool_with_anyof():
    """
    Related issue: https://github.com/BerriAI/litellm/issues/11164

    Ensure if anyof is present, only the anyof field and its contents are kept - otherwise VertexAI will throw an error - https://github.com/BerriAI/litellm/issues/11164
    """
    v = VertexGeminiConfig()
    optional_params = {}
    value = [
        {
            "type": "function",
            "function": {
                "name": "git_create_branch",
                "description": "Creates a new branch from an optional base branch",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "repo_path": {"title": "Repo Path", "type": "string"},
                        "branch_name": {"title": "Branch Name", "type": "string"},
                        "base_branch": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                            "title": "Base Branch",
                        },
                    },
                    "required": ["repo_path", "branch_name"],
                    "title": "GitCreateBranch",
                },
            },
        }
    ]
    tools = v.map_function(value=value, optional_params=optional_params)

    assert tools[0]["function_declarations"][0]["parameters"]["properties"]["base_branch"] == {
        "anyOf": [{"type": "string", "nullable": True, "title": "Base Branch"}]
    }, (
        f"Expected only anyOf field and its contents to be kept, but got {tools[0]['function_declarations'][0]['parameters']['properties']['base_branch']}"
    )

    new_optional_params = {}
    new_value = [
        {
            "type": "function",
            "function": {
                "name": "git_create_branch",
                "description": "Creates a new branch from an optional base branch",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "repo_path": {"title": "Repo Path", "type": "string"},
                        "branch_name": {"title": "Branch Name", "type": "string"},
                        "base_branch": {
                            "anyOf": [{"type": "string"}, {"type": "null"}],
                            "default": None,
                        },
                    },
                    "required": ["repo_path", "branch_name"],
                    "title": "GitCreateBranch",
                },
            },
        }
    ]
    new_tools = v.map_function(value=new_value, optional_params=new_optional_params)

    assert new_tools[0]["function_declarations"][0]["parameters"]["properties"]["base_branch"] == {
        "anyOf": [{"type": "string", "nullable": True}]
    }, (
        f"Expected only anyOf field and its contents to be kept, but got {new_tools[0]['function_declarations'][0]['parameters']['properties']['base_branch']}"
    )


def test_vertex_ai_streaming_usage_calculation():
    """
    Ensure streaming usage calculation uses same function as non-streaming usage calculation
    """
    from unittest.mock import patch

    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
        VertexGeminiConfig,
    )

    v = VertexGeminiConfig()
    usage_metadata = {
        "promptTokenCount": 57,
        "candidatesTokenCount": 10,
        "totalTokenCount": 67,
    }

    # Test streaming chunk parsing
    with patch.object(VertexGeminiConfig, "calculate_usage") as mock_calculate_usage:
        # Create a streaming chunk
        chunk = {
            "candidates": [{"content": {"parts": [{"text": "Hello"}]}}],
            "usageMetadata": usage_metadata,
        }

        # Create iterator and parse chunk
        iterator = ModelResponseIterator(streaming_response=[], sync_stream=True, logging_obj=MagicMock())
        iterator.chunk_parser(chunk)

        # Verify calculate_usage was called with correct parameters
        mock_calculate_usage.assert_called_once_with(completion_response=chunk, cache_creation_tokens=0)

    # Test non-streaming response parsing
    with patch.object(VertexGeminiConfig, "_calculate_usage") as mock_calculate_usage:
        # Create a completion response
        completion_response = {
            "candidates": [{"content": {"parts": [{"text": "Hello"}]}}],
            "usageMetadata": usage_metadata,
        }

        # Parse completion response
        v.transform_response(
            model="gemini-pro",
            raw_response=MagicMock(json=lambda: completion_response),
            model_response=ModelResponse(),
            logging_obj=MagicMock(),
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        # Verify _calculate_usage was called with correct parameters
        mock_calculate_usage.assert_called_once_with(
            completion_response=completion_response,
            cache_creation_tokens=0,
        )


def test_vertex_ai_streaming_usage_web_search_calculation():
    """
    Ensure streaming usage calculation uses same function as non-streaming usage calculation
    """

    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
        VertexGeminiConfig,
    )

    v = VertexGeminiConfig()
    usage_metadata = {
        "promptTokenCount": 57,
        "candidatesTokenCount": 10,
        "totalTokenCount": 67,
    }

    # Create a streaming chunk
    chunk = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Hello"}]},
                "groundingMetadata": [
                    {
                        "webSearchQueries": [
                            "",
                            "What is the capital of France?",
                            "Capital of France",
                        ]
                    }
                ],
            }
        ],
        "usageMetadata": usage_metadata,
    }

    # Create iterator and parse chunk
    iterator = ModelResponseIterator(streaming_response=[], sync_stream=True, logging_obj=MagicMock())
    completed_response = iterator.chunk_parser(chunk)

    usage: Usage = completed_response.usage
    assert usage.prompt_tokens_details.web_search_requests is not None
    assert usage.prompt_tokens_details.web_search_requests == 2


def test_vertex_ai_maps_grounding_chunk_parser_sets_maps_requests():
    """A Vertex-shaped Maps-only streaming chunk sets the Maps counter and not the Search one."""
    from unittest.mock import MagicMock

    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    chunk = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Here"}]},
                "groundingMetadata": {
                    "groundingChunks": [{"maps": {"uri": "https://maps.google.com/?cid=1", "placeId": "p1"}}],
                    "groundingSupports": [],
                },
            }
        ],
        "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 10, "totalTokenCount": 25},
    }

    iterator = ModelResponseIterator(streaming_response=[], sync_stream=True, logging_obj=MagicMock())
    completed_response = iterator.chunk_parser(chunk)

    usage = completed_response.usage
    assert usage.prompt_tokens_details.google_maps_grounding_requests == 1
    assert not hasattr(usage.prompt_tokens_details, "web_search_requests")


def test_gemini_api_maps_grounding_chunk_parser_counts_queries_as_maps_requests():
    """A Gemini-API-shaped Maps chunk (webSearchQueries plus maps chunks) bills Maps, not Search."""
    from unittest.mock import MagicMock

    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    chunk = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Here"}]},
                "groundingMetadata": [
                    {
                        "webSearchQueries": ["coffee shops near the Louvre"],
                        "groundingChunks": [{"maps": {"uri": "https://maps.google.com/?cid=1", "placeId": "p1"}}],
                    }
                ],
            }
        ],
        "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 10, "totalTokenCount": 25},
    }

    iterator = ModelResponseIterator(streaming_response=[], sync_stream=True, logging_obj=MagicMock())
    completed_response = iterator.chunk_parser(chunk)

    usage = completed_response.usage
    assert usage.prompt_tokens_details.google_maps_grounding_requests == 1
    assert not hasattr(usage.prompt_tokens_details, "web_search_requests")


@pytest.mark.respx(assert_all_called=True)
def test_gemini_finish_reason(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(
        url__regex=r"https://generativelanguage\.googleapis\.com/v1beta/models/gemini-2\.5-flash:generateContent.*"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "Answer"}]}, "finishReason": "MAX_TOKENS"},
                ],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
        )
    )
    response: Final = completion(
        model="gemini/gemini-2.5-flash",
        messages=[{"role": "user", "content": "Provide a brief answer."}],
        api_key="test-api-key",
        client=HTTPHandler(),
    )

    assert route.called
    assert response.choices[0].finish_reason == "length"


GEMINI_TTS_PCM16_FRAMES: Final = bytes(range(256)) * 32
PCM16_FRAMES_WITH_URL_SAFE_BASE64_CHARS: Final = bytes(4) + b"\xfb\xef\xbe" + bytes(2041)


def _gemini_wav_with_trailing_chunk(
    frames: bytes, channels: int = 1, sample_width: int = 2, frame_rate: int = 24000
) -> bytes:
    buffer: Final = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(sample_width)
        wav.setframerate(frame_rate)
        wav.writeframes(frames)
    with_trailing_chunk: Final = buffer.getvalue() + b"C2PA" + struct.pack("<I", 8) + b"manifest"
    return b"RIFF" + struct.pack("<I", len(with_trailing_chunk) - 8) + with_trailing_chunk[8:]


GEMINI_TTS_PCM16_FMT_CHUNK: Final = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16)


def _b64(audio: bytes) -> str:
    return base64.b64encode(audio).decode()


def _mock_gemini_audio(
    respx_mock: respx.MockRouter, mime_type: str, audio_base64: str, model: str = "gemini-3.8-flash-tts"
) -> respx.Route:
    return _mock_gemini_part(respx_mock, {"inlineData": {"mimeType": mime_type, "data": audio_base64}}, model)


def _mock_gemini_part(
    respx_mock: respx.MockRouter, part: Mapping[str, object], model: str = "gemini-3.8-flash-tts"
) -> respx.Route:
    return respx_mock.post(
        url__regex=rf"https://generativelanguage\.googleapis\.com/v1\w*/models/{re.escape(model)}:generateContent.*"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [part]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 10, "totalTokenCount": 15},
            },
        )
    )


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("mime_type", "provider_audio"),
    [
        ("audio/wav", _gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES)),
        ("audio/WAV ; rate=24000", _gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES)),
        ("audio/L16;codec=pcm;rate=24000", GEMINI_TTS_PCM16_FRAMES),
        ("audio/wav", GEMINI_TTS_PCM16_FRAMES),
        ("audio/x-wav", _gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES)),
        ("audio/wave", _gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES)),
        ("audio/vnd.wave", _gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES)),
        (
            "audio/wav",
            b"RIFF"
            + struct.pack("<I", 4 + len(GEMINI_TTS_PCM16_FMT_CHUNK) + 8 + 4000 + 8 + len(GEMINI_TTS_PCM16_FRAMES))
            + b"WAVE"
            + GEMINI_TTS_PCM16_FMT_CHUNK
            + b"LIST"
            + struct.pack("<I", 4000)
            + bytes(4000)
            + b"data"
            + struct.pack("<I", len(GEMINI_TTS_PCM16_FRAMES))
            + GEMINI_TTS_PCM16_FRAMES,
        ),
    ],
    ids=[
        "wav",
        "wav-label-with-params",
        "l16",
        "pcm-labeled-wav",
        "x-wav-label",
        "wave-label",
        "vnd-wave-label",
        "long-metadata-before-data",
    ],
)
def test_gemini_tts_chat_audio_is_raw_pcm16_whatever_container_gemini_answers(
    respx_mock: respx.MockRouter, mime_type: str, provider_audio: bytes
) -> None:
    _mock_gemini_audio(respx_mock, mime_type, _b64(provider_audio))

    response: Final = completion(
        model="gemini/gemini-3.8-flash-tts",
        messages=[{"role": "user", "content": "Say hello"}],
        modalities=["audio"],
        audio={"voice": "Kore", "format": "pcm16"},
        api_key="test-api-key",
        client=HTTPHandler(),
    )

    assert base64.b64decode(response.choices[0].message.audio.data) == GEMINI_TTS_PCM16_FRAMES


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    "audio_format",
    [
        {"mimeType": "AUDIO_WAV"},
        {"mimeType": "AUDIO_L16"},
        {"mime_type": "AUDIO_WAV"},
        {"mimeType": 4},
        {"mimeType": 4.0},
    ],
    ids=["wav", "l16", "snake-case-key", "enum-number", "enum-number-as-float"],
)
@pytest.mark.parametrize(
    "extra_body_key", [None, "responseFormat", "response_format"], ids=["param", "extra-body", "extra-body-snake-case"]
)
@pytest.mark.parametrize("sends_data_uri", [False, True], ids=["inline-data", "data-uri"])
def test_gemini_tts_chat_audio_keeps_the_container_the_caller_asked_gemini_for(
    respx_mock: respx.MockRouter,
    audio_format: Mapping[str, str | int | float],
    extra_body_key: str | None,
    sends_data_uri: bool,
) -> None:
    wav_base64: Final = _b64(_gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES))
    route: Final = _mock_gemini_part(
        respx_mock,
        {"text": f"data:audio/wav;base64,{wav_base64}"}
        if sends_data_uri
        else {"inlineData": {"mimeType": "audio/wav", "data": wav_base64}},
    )
    response_format: Final = {"audio": audio_format}

    response: Final = completion(
        model="gemini/gemini-3.8-flash-tts",
        messages=[{"role": "user", "content": "Say hello"}],
        modalities=["audio"],
        audio={"voice": "Kore"},
        api_key="test-api-key",
        client=HTTPHandler(),
        **(
            {"extra_body": {"generationConfig": {extra_body_key: response_format}}}
            if extra_body_key
            else {"responseFormat": response_format}
        ),
    )

    assert (
        json.loads(route.calls.last.request.content)["generationConfig"][extra_body_key or "responseFormat"]
        == response_format
    )
    assert response.choices[0].message.audio.data == wav_base64


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    "audio_format",
    [{}, {"mimeType": None}, {"mime_type": None}, {"mimeType": 0}, {"mimeType": 0.0}],
    ids=[
        "no-mime-type",
        "null-mime-type",
        "null-snake-case-mime-type",
        "unspecified-enum-number",
        "unspecified-as-float",
    ],
)
def test_gemini_tts_chat_audio_is_raw_pcm16_when_the_caller_names_no_audio_mime_type(
    respx_mock: respx.MockRouter, audio_format: Mapping[str, int | float | None]
) -> None:
    _mock_gemini_audio(respx_mock, "audio/wav", _b64(_gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES)))

    response: Final = completion(
        model="gemini/gemini-3.8-flash-tts",
        messages=[{"role": "user", "content": "Say hello"}],
        modalities=["audio"],
        audio={"voice": "Kore"},
        responseFormat={"audio": audio_format},
        api_key="test-api-key",
        client=HTTPHandler(),
    )

    assert base64.b64decode(response.choices[0].message.audio.data) == GEMINI_TTS_PCM16_FRAMES


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("extra_generation_config", "drops", "sent_response_format", "audio_data"),
    [
        ({"responseFormat": {"audio": {}}}, [], {"audio": {}}, _b64(GEMINI_TTS_PCM16_FRAMES)),
        (
            {"responseFormat": {"audio": {}}},
            ["extra_body.generationConfig.responseFormat"],
            {"audio": {"mimeType": "AUDIO_WAV"}},
            _b64(_gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES)),
        ),
        (
            {"temperature": 0.2},
            [],
            {"audio": {"mimeType": "AUDIO_WAV"}},
            _b64(_gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES)),
        ),
    ],
    ids=["extra-body-overrides-param", "dropped-extra-body-override", "unrelated-extra-body-key"],
)
def test_gemini_tts_chat_audio_follows_the_response_format_gemini_receives(
    respx_mock: respx.MockRouter,
    extra_generation_config: Mapping[str, object],
    drops: Sequence[str],
    sent_response_format: Mapping[str, object],
    audio_data: str,
) -> None:
    route: Final = _mock_gemini_audio(
        respx_mock, "audio/wav", _b64(_gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES))
    )

    response: Final = completion(
        model="gemini/gemini-3.8-flash-tts",
        messages=[{"role": "user", "content": "Say hello"}],
        modalities=["audio"],
        audio={"voice": "Kore"},
        responseFormat={"audio": {"mimeType": "AUDIO_WAV"}},
        extra_body={"generationConfig": extra_generation_config},
        additional_drop_params=drops,
        api_key="test-api-key",
        client=HTTPHandler(),
    )

    assert json.loads(route.calls.last.request.content)["generationConfig"]["responseFormat"] == sent_response_format
    assert response.choices[0].message.audio.data == audio_data


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("mime_type", "audio_data"),
    [("AUDIO_WAV", _b64(_gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES))), (0, _b64(GEMINI_TTS_PCM16_FRAMES))],
    ids=["wav-asked", "unspecified-enum-number"],
)
def test_gemini_tts_chat_audio_follows_the_mime_type_a_snake_case_generation_config_names(
    respx_mock: respx.MockRouter, mime_type: str | int, audio_data: str
) -> None:
    route: Final = _mock_gemini_audio(
        respx_mock, "audio/wav", _b64(_gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES))
    )

    response: Final = completion(
        model="gemini/gemini-3.8-flash-tts",
        messages=[{"role": "user", "content": "Say hello"}],
        extra_body={
            "generation_config": {
                "response_modalities": ["AUDIO"],
                "response_format": {"audio": {"mime_type": mime_type}},
            }
        },
        api_key="test-api-key",
        client=HTTPHandler(),
    )

    assert "generationConfig" not in json.loads(route.calls.last.request.content)
    assert response.choices[0].message.audio.data == audio_data


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_gemini_tts_stream_keeps_the_container_the_caller_asked_gemini_for(respx_mock: respx.MockRouter) -> None:
    wav_base64: Final = _b64(_gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES))
    respx_mock.post(
        "https://generativelanguage.googleapis.com/v1alpha/models/gemini-3.8-flash-tts:streamGenerateContent?alt=sse"
    ).mock(
        return_value=_gemini_sse(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"inlineData": {"mimeType": "audio/wav", "data": wav_base64}}],
                        },
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 40, "totalTokenCount": 49},
            },
        )
    )

    chunks: Final = list(
        litellm.completion(
            model="gemini/gemini-3.8-flash-tts",
            messages=[{"role": "user", "content": "Say hello"}],
            modalities=["audio"],
            audio={"voice": "Kore"},
            responseFormat={"audio": {"mimeType": "AUDIO_WAV"}},
            stream=True,
            api_key="test-api-key",
        )
    )

    assert [chunk.choices[0].delta.audio for chunk in chunks if chunk.choices[0].delta.audio is not None] == [
        {"data": wav_base64}
    ]


@pytest.mark.respx(assert_all_called=True)
def test_gemini_tts_chat_audio_is_raw_pcm16_when_gemini_sends_wav_as_a_data_uri(respx_mock: respx.MockRouter) -> None:
    wav_base64: Final = _b64(_gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES))
    _mock_gemini_part(respx_mock, {"text": f"data:audio/wav;base64,{wav_base64}"})

    response: Final = completion(
        model="gemini/gemini-3.8-flash-tts",
        messages=[{"role": "user", "content": "Say hello"}],
        modalities=["audio"],
        audio={"voice": "Kore", "format": "pcm16"},
        api_key="test-api-key",
        client=HTTPHandler(),
    )

    assert base64.b64decode(response.choices[0].message.audio.data) == GEMINI_TTS_PCM16_FRAMES


def _wav_shape_and_frames(audio_base64: str) -> tuple[int, int, int, bytes]:
    with wave.open(io.BytesIO(base64.b64decode(audio_base64)), "rb") as wav:
        return (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.readframes(wav.getnframes()))


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("part", "expected_shape"),
    [
        (
            {"inlineData": {"mimeType": "audio/L16;codec=pcm;rate=24000", "data": _b64(GEMINI_TTS_PCM16_FRAMES)}},
            (1, 2, 24000),
        ),
        (
            {"inlineData": {"mimeType": "audio/l16; rate=16000; channels=2", "data": _b64(GEMINI_TTS_PCM16_FRAMES)}},
            (2, 2, 16000),
        ),
        ({"inlineData": {"mimeType": "audio/pcm", "data": _b64(GEMINI_TTS_PCM16_FRAMES)}}, (1, 2, 24000)),
        (
            {"inlineData": {"mimeType": "audio/L16; rate=fast; channels=0", "data": _b64(GEMINI_TTS_PCM16_FRAMES)}},
            (1, 2, 24000),
        ),
        ({"text": f"data:audio/L16;rate=24000;base64,{_b64(GEMINI_TTS_PCM16_FRAMES)}"}, (1, 2, 24000)),
    ],
    ids=["l16", "l16-with-its-own-rate-and-channels", "pcm", "l16-with-unusable-rate-and-channels", "data-uri"],
)
@pytest.mark.parametrize(
    "audio", [{"voice": "Kore", "format": "wav"}, {"speech_config": {"voice_name": "Kore", "format": "wav"}}]
)
def test_gemini_tts_chat_audio_wraps_raw_pcm_in_a_wav_header_when_the_caller_asks_for_wav(
    respx_mock: respx.MockRouter,
    part: Mapping[str, object],
    expected_shape: tuple[int, int, int],
    audio: Mapping[str, object],
) -> None:
    route: Final = _mock_gemini_part(respx_mock, part, model="gemini-2.5-flash-preview-tts")

    response: Final = completion(
        model="gemini/gemini-2.5-flash-preview-tts",
        messages=[{"role": "user", "content": "Say hello"}],
        modalities=["audio"],
        audio=audio,
        api_key="test-api-key",
        client=HTTPHandler(),
    )

    assert _wav_shape_and_frames(response.choices[0].message.audio.data) == (*expected_shape, GEMINI_TTS_PCM16_FRAMES)
    assert json.loads(route.calls.last.request.content)["generationConfig"] == {
        "responseModalities": ["AUDIO"],
        "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}},
    }


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("mime_type", ["audio/wav", "audio/mpeg"])
def test_gemini_tts_chat_audio_keeps_the_provider_bytes_that_are_not_raw_pcm_when_the_caller_asks_for_wav(
    respx_mock: respx.MockRouter, mime_type: str
) -> None:
    provider_audio: Final = _b64(_gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES))
    _mock_gemini_audio(respx_mock, mime_type, provider_audio)

    response: Final = completion(
        model="gemini/gemini-3.8-flash-tts",
        messages=[{"role": "user", "content": "Say hello"}],
        modalities=["audio"],
        audio={"voice": "Kore", "format": "wav"},
        api_key="test-api-key",
        client=HTTPHandler(),
    )

    assert response.choices[0].message.audio.data == provider_audio


def test_gemini_tts_chat_audio_rejects_wav_for_a_stream_and_drops_it_under_drop_params() -> None:
    params: Final = {"modalities": ["audio"], "audio": {"voice": "Kore", "format": "wav"}, "stream": True}

    with pytest.raises(
        litellm.UnsupportedParamsError, match=re.escape("audio format 'wav' when streaming. Set format to 'pcm16' or")
    ):
        VertexGeminiConfig().map_openai_params(
            non_default_params=params, optional_params={}, model="gemini-3.8-flash-tts", drop_params=False
        )

    assert VertexGeminiConfig().map_openai_params(
        non_default_params=params, optional_params={}, model="gemini-3.8-flash-tts", drop_params=True
    ) == {
        "responseModalities": ["AUDIO"],
        "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}},
        "stream": True,
    }


def test_gemini_tts_chat_audio_names_both_formats_when_it_rejects_another_one() -> None:
    with pytest.raises(
        litellm.UnsupportedParamsError, match=re.escape("audio format 'mp3'. Set format to 'pcm16' or 'wav' or")
    ):
        VertexGeminiConfig().map_openai_params(
            non_default_params={"modalities": ["audio"], "audio": {"voice": "Kore", "format": "mp3"}},
            optional_params={},
            model="gemini-3.8-flash-tts",
            drop_params=False,
        )


@pytest.mark.respx(assert_all_called=True)
def test_gemini_tts_speech_wav_holds_only_the_pcm_frames_when_gemini_answers_wav(
    respx_mock: respx.MockRouter,
) -> None:
    _mock_gemini_audio(respx_mock, "audio/wav", _b64(_gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES)))

    response: Final = litellm.speech(
        model="gemini/gemini-3.8-flash-tts",
        input="Say hello",
        voice="Kore",
        response_format="wav",
        api_key="test-api-key",
    )

    with wave.open(io.BytesIO(response.content), "rb") as wav:
        assert wav.readframes(wav.getnframes()) == GEMINI_TTS_PCM16_FRAMES


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("mime_type", "provider_audio_base64"),
    [
        ("audio/L16;codec=pcm;rate=24000", _b64(_gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES))),
        ("audio/wav", _b64(b"RIFF")),
        ("audio/wav", _b64(_gemini_wav_with_trailing_chunk(GEMINI_TTS_PCM16_FRAMES)).rstrip("=")),
        (
            "audio/wav",
            _b64(
                b"RIFF"
                + struct.pack("<I", 36)
                + b"WAVE"
                + GEMINI_TTS_PCM16_FMT_CHUNK
                + b"LIST"
                + struct.pack("<I", 26)
                + bytes(26)
                + b"data"
                + struct.pack("<I", len(GEMINI_TTS_PCM16_FRAMES))
                + GEMINI_TTS_PCM16_FRAMES
            ),
        ),
        (
            "audio/wav",
            _b64(
                b"RIFF"
                + struct.pack("<I", 36 + len(GEMINI_TTS_PCM16_FRAMES))
                + b"WAVE"
                + GEMINI_TTS_PCM16_FMT_CHUNK
                + b"data"
                + struct.pack("<I", 0)
                + GEMINI_TTS_PCM16_FRAMES
            ),
        ),
        ("audio/wav", "UklGR\u00e9"),
        (
            "audio/wav",
            base64.urlsafe_b64encode(_gemini_wav_with_trailing_chunk(PCM16_FRAMES_WITH_URL_SAFE_BASE64_CHARS)).decode(),
        ),
    ],
    ids=[
        "wav-under-l16-label",
        "truncated-header",
        "unpadded-base64",
        "chunk-past-riff-size",
        "data-size-placeholder",
        "non-ascii-base64",
        "url-safe-base64",
    ],
)
def test_gemini_tts_chat_audio_passes_through_audio_it_cannot_unwrap(
    respx_mock: respx.MockRouter, mime_type: str, provider_audio_base64: str
) -> None:
    _mock_gemini_audio(respx_mock, mime_type, provider_audio_base64)

    response: Final = completion(
        model="gemini/gemini-3.8-flash-tts",
        messages=[{"role": "user", "content": "Say hello"}],
        modalities=["audio"],
        audio={"voice": "Kore", "format": "pcm16"},
        api_key="test-api-key",
        client=HTTPHandler(),
    )

    assert response.choices[0].message.audio.data == provider_audio_base64


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("channels", "sample_width", "frame_rate"),
    [(2, 2, 48000), (2, 2, 24000), (1, 1, 24000), (1, 2, 48000)],
    ids=["stereo-48khz", "stereo", "8-bit", "48khz"],
)
def test_gemini_music_wav_keeps_its_header_when_it_is_not_pcm16(
    respx_mock: respx.MockRouter, channels: int, sample_width: int, frame_rate: int
) -> None:
    music_wav: Final = _b64(
        _gemini_wav_with_trailing_chunk(
            GEMINI_TTS_PCM16_FRAMES, channels=channels, sample_width=sample_width, frame_rate=frame_rate
        )
    )
    _mock_gemini_audio(respx_mock, "audio/wav", music_wav, model="lyria-3.5")

    response: Final = completion(
        model="gemini/lyria-3.5",
        messages=[{"role": "user", "content": "A short piano loop"}],
        modalities=["audio"],
        api_key="test-api-key",
        client=HTTPHandler(),
    )

    assert response.choices[0].message.audio.data == music_wav


@pytest.mark.respx(assert_all_called=True)
def test_gemini_image_generation(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(
        url__regex=(
            r"https://generativelanguage\.googleapis\.com/v1beta/models/"
            r"gemini-2\.5-flash-image:generateContent.*"
        )
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "A red square"},
                                {"inlineData": {"mimeType": "image/png", "data": "aW1hZ2U="}},
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 1,
                    "candidatesTokenCount": 1,
                    "totalTokenCount": 2,
                },
            },
        )
    )
    response: Final = completion(
        model="gemini/gemini-2.5-flash-image",
        messages=[{"role": "user", "content": "Draw a red square"}],
        modalities=["image", "text"],
        api_key="test-api-key",
        client=HTTPHandler(),
    )

    assert response.choices[0].message.images[0]["image_url"]["url"] == "data:image/png;base64,aW1hZ2U="
    assert json.loads(route.calls.last.request.content)["generationConfig"]["responseModalities"] == ["IMAGE", "TEXT"]


GEMINI_MODELS_URL: Final = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_IMAGE_RESPONSE: Final = {
    "candidates": [
        {
            "content": {
                "role": "model",
                "parts": [
                    {"text": "Here is a banana wearing a LiteLLM costume."},
                    {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgoAAAANSUhEUg=="}},
                ],
            },
            "finishReason": "STOP",
            "index": 0,
        }
    ],
    "usageMetadata": {"promptTokenCount": 13, "candidatesTokenCount": 1295, "totalTokenCount": 1308},
    "modelVersion": "gemini-2.5-flash-image",
    "responseId": "Vx7oaJ2sK9mKz7IP3uWg0Ak",
}


@pytest.fixture
def _gemini_httpx_transport(monkeypatch: pytest.MonkeyPatch):
    from litellm.caching.llm_caching_handler import LLMClientCache

    client_cache: Final = LLMClientCache()
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", client_cache)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "force_ipv4", False)
    yield
    client_cache.flush_cache()


def _gemini_sse(*events: dict[str, object]) -> httpx.Response:
    return httpx.Response(
        200,
        content="".join(f"data: {json.dumps(event)}\r\n\r\n" for event in events).encode(),
        headers={"content-type": "text/event-stream"},
    )


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_gemini_image_generation_async(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(f"{GEMINI_MODELS_URL}/gemini-2.5-flash-image:generateContent").mock(
        return_value=httpx.Response(200, json=GEMINI_IMAGE_RESPONSE)
    )

    response: Final = await litellm.acompletion(
        model="gemini/gemini-2.5-flash-image",
        messages=[{"role": "user", "content": "Generate an image of a banana wearing a costume that says LiteLLM"}],
        api_key="test-api-key",
    )

    assert response.choices[0].message.content == "Here is a banana wearing a LiteLLM costume."
    assert response.choices[0].message.images == [
        {
            "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==", "detail": "auto"},
            "index": 0,
            "type": "image_url",
        }
    ]


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_gemini_image_generation_async_stream(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(f"{GEMINI_MODELS_URL}/gemini-2.5-flash-image:streamGenerateContent?alt=sse").mock(
        return_value=_gemini_sse(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgoAAAANSUhEUg=="}}],
                        },
                        "index": 0,
                    }
                ],
                "usageMetadata": {"promptTokenCount": 13, "totalTokenCount": 13},
                "modelVersion": "gemini-2.5-flash-image",
            },
            {
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "STOP", "index": 0}
                ],
                "usageMetadata": {"promptTokenCount": 13, "candidatesTokenCount": 1290, "totalTokenCount": 1303},
                "modelVersion": "gemini-2.5-flash-image",
            },
        )
    )

    response: Final = await litellm.acompletion(
        model="gemini/gemini-2.5-flash-image",
        messages=[{"role": "user", "content": "Generate an image of a banana wearing a costume that says LiteLLM"}],
        stream=True,
        api_key="test-api-key",
    )
    chunks: Final = [chunk async for chunk in response]

    assert [getattr(chunk.choices[0].delta, "images", None) for chunk in chunks] == [
        [
            {
                "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==", "detail": "auto"},
                "index": 0,
                "type": "image_url",
            }
        ],
        None,
    ]
    assert chunks[-1].choices[0].finish_reason == "stop"


GEMINI_IMAGE_MODEL: Final = "gemini-3.1-flash-image"
N_AND_IMAGE_MODALITIES_IN_EITHER_ORDER: Final = (
    pytest.param({"modalities": ["image", "text"], "n": 2}, id="modalities_before_n"),
    pytest.param({"n": 2, "modalities": ["image", "text"]}, id="n_before_modalities"),
)


def _gemini_chat_config(custom_llm_provider: Literal["vertex_ai", "gemini"]) -> VertexGeminiConfig:
    return GoogleAIStudioGeminiConfig() if custom_llm_provider == "gemini" else VertexGeminiConfig()


@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "gemini"])
@pytest.mark.parametrize(
    "non_default_params",
    [
        *N_AND_IMAGE_MODALITIES_IN_EITHER_ORDER,
        pytest.param({"modalities": ["image"], "n": 2}, id="image_only"),
        pytest.param({"modalities": ["text", "image"], "n": 2}, id="image_after_text"),
        pytest.param({"modalities": ["image", "x" * 50_000], "n": 2}, id="long_modalities"),
    ],
)
def test_n_above_one_with_image_modalities_answers_a_400_naming_n(
    custom_llm_provider: Literal["vertex_ai", "gemini"],
    non_default_params: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
        _gemini_chat_config(custom_llm_provider).map_openai_params(
            non_default_params=non_default_params, optional_params={}, model=GEMINI_IMAGE_MODEL, drop_params=False
        )

    assert excinfo.value.status_code == 400
    assert excinfo.value.llm_provider == custom_llm_provider
    assert "n=2" in excinfo.value.message
    assert "drop_params" in excinfo.value.message
    assert len(excinfo.value.message) < 1_000


@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "gemini"])
@pytest.mark.parametrize("non_default_params", N_AND_IMAGE_MODALITIES_IN_EITHER_ORDER)
def test_drop_params_drops_n_above_one_with_image_modalities_and_warns_once(
    custom_llm_provider: Literal["vertex_ai", "gemini"],
    non_default_params: dict[str, object],
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        mapped: Final = _gemini_chat_config(custom_llm_provider).map_openai_params(
            non_default_params=non_default_params, optional_params={}, model=GEMINI_IMAGE_MODEL, drop_params=True
        )

    assert "candidate_count" not in mapped
    assert mapped["responseModalities"] == ["IMAGE", "TEXT"]
    assert len([record for record in caplog.records if "n=2" in record.getMessage()]) == 1


@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "gemini"])
@pytest.mark.parametrize(
    ("n", "modalities", "drop_params", "allowed_openai_params", "candidate_count"),
    [
        pytest.param(2, ["image", "text"], True, None, None, id="drop_params_drops_n"),
        pytest.param(2, ["image", "text"], False, ["n"], 2, id="allowed_openai_params_forwards_n"),
        pytest.param(2, ["image", "text"], True, ["n"], 2, id="allowed_openai_params_wins_over_drop_params"),
        pytest.param(2, None, False, None, 2, id="no_modalities"),
        pytest.param(2, ["text"], False, None, 2, id="text_modalities"),
        pytest.param(2, ["audio"], False, None, 2, id="audio_modalities"),
        pytest.param(1, ["image", "text"], False, None, 1, id="one_image_candidate"),
    ],
)
def test_n_reaches_gemini_as_candidate_count_unless_it_asks_for_several_image_candidates(
    custom_llm_provider: Literal["vertex_ai", "gemini"],
    n: int,
    modalities: list[str] | None,
    drop_params: bool,
    allowed_openai_params: list[str] | None,
    candidate_count: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.utils import get_optional_params

    monkeypatch.setattr(litellm, "drop_params", False)

    optional_params: Final = get_optional_params(
        model=GEMINI_IMAGE_MODEL,
        custom_llm_provider=custom_llm_provider,
        n=n,
        modalities=modalities,
        drop_params=drop_params,
        allowed_openai_params=allowed_openai_params,
    )

    assert optional_params.get("candidate_count") == candidate_count


@pytest.mark.respx(assert_all_called=False)
def test_completion_with_n_above_one_and_image_modalities_answers_a_400_before_calling_gemini(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    respx_mock.route().mock(return_value=httpx.Response(200, json=GEMINI_IMAGE_RESPONSE))

    with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
        completion(
            model=f"gemini/{GEMINI_IMAGE_MODEL}",
            messages=[{"role": "user", "content": "Draw a red square"}],
            modalities=["image", "text"],
            n=2,
            api_key="test-api-key",
            client=HTTPHandler(),
        )

    assert excinfo.value.status_code == 400
    assert "n=2" in excinfo.value.message
    assert not respx_mock.calls


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("modalities", "drop_params", "generation_config"),
    [
        pytest.param(["image", "text"], True, {"responseModalities": ["IMAGE", "TEXT"]}, id="drop_params_drops_n"),
        pytest.param(None, False, {"candidate_count": 2}, id="no_modalities_keeps_n"),
    ],
)
def test_completion_sends_n_above_one_to_gemini_only_without_image_modalities(
    modalities: list[str] | None,
    drop_params: bool,
    generation_config: dict[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post(
        url__regex=(
            rf"https://generativelanguage\.googleapis\.com/v1\w+/models/{re.escape(GEMINI_IMAGE_MODEL)}"
            r":generateContent"
        )
    ).mock(return_value=httpx.Response(200, json=GEMINI_IMAGE_RESPONSE))

    response: Final = completion(
        model=f"gemini/{GEMINI_IMAGE_MODEL}",
        messages=[{"role": "user", "content": "Draw a red square"}],
        modalities=modalities,
        n=2,
        drop_params=drop_params,
        api_key="test-api-key",
        client=HTTPHandler(),
    )

    assert json.loads(route.calls.last.request.content)["generationConfig"] == generation_config
    assert response.choices[0].message.images[0]["image_url"]["url"] == "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="


def _gemini_tts_audio_event(audio_base64: str) -> dict[str, object]:
    return {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"inlineData": {"mimeType": "audio/L16;codec=pcm;rate=24000", "data": audio_base64}}],
                },
                "index": 0,
            }
        ],
        "usageMetadata": {"promptTokenCount": 9, "totalTokenCount": 9},
    }


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_gemini_tts_stream_carries_audio_in_delta_and_rebuilds_full_clip(respx_mock: respx.MockRouter) -> None:
    first_audio: Final = base64.b64encode(b"\x01\x02\x03").decode()
    second_audio: Final = base64.b64encode(b"\x04\x05").decode()
    respx_mock.post(
        "https://generativelanguage.googleapis.com/v1alpha/models/gemini-3.8-flash-tts:streamGenerateContent?alt=sse"
    ).mock(
        return_value=_gemini_sse(
            _gemini_tts_audio_event(first_audio),
            _gemini_tts_audio_event(second_audio),
            {
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "STOP", "index": 0}
                ],
                "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 40, "totalTokenCount": 49},
            },
        )
    )

    chunks: Final = list(
        litellm.completion(
            model="gemini/gemini-3.8-flash-tts",
            messages=[{"role": "user", "content": "Say hello"}],
            modalities=["audio"],
            audio={"voice": "Kore", "format": "pcm16"},
            stream=True,
            api_key="test-api-key",
        )
    )
    complete_response: Final = litellm.stream_chunk_builder(chunks)

    assert [chunk.choices[0].delta.audio for chunk in chunks if chunk.choices[0].delta.audio is not None] == [
        {"data": first_audio},
        {"data": second_audio},
    ]
    assert chunks[-1].choices[0].finish_reason == "stop"
    assert base64.b64decode(complete_response.choices[0].message.audio.data) == b"\x01\x02\x03\x04\x05"


GEMINI_THOUGHT_IMAGE_MODEL_URL: Final = (
    r"https://generativelanguage\.googleapis\.com/v1\w+/models/gemini-3\.1-flash-image"
)
GEMINI_THOUGHT_IMAGE_PARTS: Final = [
    {"text": "Sketching the layout first", "thought": True},
    {"inlineData": {"mimeType": "image/png", "data": "ZHJhZnQ="}, "thought": True},
    {"inlineData": {"mimeType": "image/png", "data": "ZmluYWw="}, "thoughtSignature": "c2ln"},
]
GEMINI_THOUGHT_TEXT_BLOCK: Final = {"type": "thinking", "thinking": "Sketching the layout first"}
GEMINI_FINAL_IMAGE: Final = {
    "image_url": {"url": "data:image/png;base64,ZmluYWw=", "detail": "auto"},
    "index": 0,
    "type": "image_url",
    "provider_specific_fields": {"thought_signature": "c2ln"},
}
GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS: Final = [
    {"text": "Sketching the layout first", "thought": True},
    {"inlineData": {"mimeType": "image/png", "data": "Zmlyc3Q="}, "thought": True},
    {"inlineData": {"mimeType": "image/png", "data": "ZHJhZnQ="}, "thought": True},
]
GEMINI_LAST_THOUGHT_IMAGE: Final = {
    "image_url": {"url": "data:image/png;base64,ZHJhZnQ=", "detail": "auto"},
    "index": 0,
    "type": "image_url",
}
GEMINI_TRUNCATED_USAGE: Final = {"promptTokenCount": 13, "candidatesTokenCount": 64, "totalTokenCount": 77}


@dataclass(frozen=True, slots=True)
class _StreamFailsAfter(httpx.SyncByteStream, httpx.AsyncByteStream):
    body: bytes
    error: Exception

    def __iter__(self) -> Iterator[bytes]:
        yield self.body
        raise self.error

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.body
        raise self.error


def _chunks_until_error(stream: litellm.CustomStreamWrapper) -> Iterator[ModelResponseStream | Exception]:
    try:
        yield from stream
    except Exception as e:
        yield e


async def _async_chunks_until_error(
    stream: litellm.CustomStreamWrapper,
) -> AsyncIterator[ModelResponseStream | Exception]:
    try:
        async for chunk in stream:
            yield chunk
    except Exception as e:
        yield e


async def _read_gemini_image_stream(sync: bool) -> tuple[tuple[ModelResponseStream, ...], Exception | None]:
    messages: Final = [{"role": "user", "content": "Draw a window"}]
    response: Final = (
        litellm.completion(
            model="gemini/gemini-3.1-flash-image", messages=messages, max_tokens=64, stream=True, api_key="test-api-key"
        )
        if sync
        else await litellm.acompletion(
            model="gemini/gemini-3.1-flash-image", messages=messages, max_tokens=64, stream=True, api_key="test-api-key"
        )
    )
    assert isinstance(response, litellm.CustomStreamWrapper)
    items: Final = (
        tuple(_chunks_until_error(response))
        if sync
        else tuple([item async for item in _async_chunks_until_error(response)])
    )
    return (
        tuple(item for item in items if isinstance(item, ModelResponseStream)),
        next((item for item in items if isinstance(item, Exception)), None),
    )


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_gemini_image_generation_leaves_thought_images_out_of_images_and_thinking_blocks(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(url__regex=rf"{GEMINI_THOUGHT_IMAGE_MODEL_URL}:generateContent").mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"role": "model", "parts": GEMINI_THOUGHT_IMAGE_PARTS}, "finishReason": "STOP"}
                ],
                "usageMetadata": {"promptTokenCount": 13, "candidatesTokenCount": 1290, "totalTokenCount": 1303},
            },
        )
    )

    response: Final = await litellm.acompletion(
        model="gemini/gemini-3.1-flash-image",
        messages=[{"role": "user", "content": "Draw a window"}],
        api_key="test-api-key",
    )

    assert response.choices[0].message.images == [GEMINI_FINAL_IMAGE]
    assert response.choices[0].message.reasoning_content == "Sketching the layout first"
    assert response.choices[0].message.thinking_blocks == [GEMINI_THOUGHT_TEXT_BLOCK]


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_gemini_image_generation_stream_leaves_thought_images_out_of_images(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(url__regex=rf"{GEMINI_THOUGHT_IMAGE_MODEL_URL}:streamGenerateContent\?alt=sse").mock(
        return_value=_gemini_sse(
            *(
                {"candidates": [{"content": {"role": "model", "parts": [part]}, "index": 0}]}
                for part in GEMINI_THOUGHT_IMAGE_PARTS
            ),
            {
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "STOP", "index": 0}
                ],
                "usageMetadata": {"promptTokenCount": 13, "candidatesTokenCount": 1290, "totalTokenCount": 1303},
            },
        )
    )

    response: Final = await litellm.acompletion(
        model="gemini/gemini-3.1-flash-image",
        messages=[{"role": "user", "content": "Draw a window"}],
        stream=True,
        api_key="test-api-key",
    )
    chunks: Final[list[ModelResponseStream]] = [chunk async for chunk in response]

    assert [images for chunk in chunks if (images := getattr(chunk.choices[0].delta, "images", None))] == [
        [GEMINI_FINAL_IMAGE]
    ]


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_gemini_image_generation_cut_off_before_final_image_returns_last_thought_image(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(url__regex=rf"{GEMINI_THOUGHT_IMAGE_MODEL_URL}:generateContent").mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS},
                        "finishReason": "MAX_TOKENS",
                    }
                ],
                "usageMetadata": GEMINI_TRUNCATED_USAGE,
            },
        )
    )

    response: Final = await litellm.acompletion(
        model="gemini/gemini-3.1-flash-image",
        messages=[{"role": "user", "content": "Draw a window"}],
        max_tokens=64,
        api_key="test-api-key",
    )

    assert response.choices[0].finish_reason == "length"
    assert response.choices[0].message.images == [GEMINI_LAST_THOUGHT_IMAGE]


@pytest.mark.parametrize(
    ("events", "finish_reason"),
    [
        pytest.param(
            (
                *(
                    {"candidates": [{"content": {"role": "model", "parts": [part]}, "index": 0}]}
                    for part in GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS
                ),
                {
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": [{"text": "", "thoughtSignature": "c2ln"}]},
                            "finishReason": "MAX_TOKENS",
                            "index": 0,
                        }
                    ],
                    "usageMetadata": GEMINI_TRUNCATED_USAGE,
                },
            ),
            "length",
            id="finish-in-its-own-chunk",
        ),
        pytest.param(
            (
                *(
                    {"candidates": [{"content": {"role": "model", "parts": [part]}, "index": 0}]}
                    for part in GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS[:-1]
                ),
                {
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS[-1:]},
                            "finishReason": "MAX_TOKENS",
                            "index": 0,
                        }
                    ],
                    "usageMetadata": GEMINI_TRUNCATED_USAGE,
                },
            ),
            "length",
            id="finish-with-the-last-thought-image",
        ),
        pytest.param(
            (
                *(
                    {"candidates": [{"content": {"role": "model", "parts": [part]}, "index": 0}]}
                    for part in GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS
                ),
                {
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": [{"text": ""}]},
                            "finishReason": "FINISH_REASON_UNSPECIFIED",
                            "index": 0,
                        }
                    ],
                    "usageMetadata": GEMINI_TRUNCATED_USAGE,
                },
            ),
            "stop",
            id="finish-reason-unspecified",
        ),
    ],
)
@pytest.mark.parametrize("sync", [False, True], ids=["async", "sync"])
@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_gemini_image_generation_stream_cut_off_before_final_image_sends_last_thought_image(
    respx_mock: respx.MockRouter,
    events: tuple[dict[str, object], ...],
    finish_reason: str,
    sync: bool,
) -> None:
    respx_mock.post(url__regex=rf"{GEMINI_THOUGHT_IMAGE_MODEL_URL}:streamGenerateContent\?alt=sse").mock(
        return_value=_gemini_sse(*({**event, "responseId": "gemini-response"} for event in events))
    )

    chunks, error = await _read_gemini_image_stream(sync)

    assert error is None
    assert {chunk.id for chunk in chunks} == {"gemini-response"}
    assert [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices[0].finish_reason] == [finish_reason]
    assert [images for chunk in chunks if (images := getattr(chunk.choices[0].delta, "images", None))] == [
        [GEMINI_LAST_THOUGHT_IMAGE]
    ]


@pytest.mark.parametrize(
    "stream_error",
    [httpx.ReadError("connection dropped"), ValueError("connection dropped")],
    ids=["connection-dropped", "unreadable-chunk"],
)
@pytest.mark.parametrize("sync", [False, True], ids=["async", "sync"])
@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_gemini_image_generation_stream_dropped_after_thought_image_sends_it_before_failing(
    respx_mock: respx.MockRouter,
    sync: bool,
    stream_error: Exception,
) -> None:
    respx_mock.post(url__regex=rf"{GEMINI_THOUGHT_IMAGE_MODEL_URL}:streamGenerateContent\?alt=sse").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_StreamFailsAfter(
                "".join(
                    f"data: {json.dumps({'candidates': [{'content': {'role': 'model', 'parts': [part]}, 'index': 0}]})}\r\n\r\n"
                    for part in GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS
                ).encode(),
                stream_error,
            ),
        )
    )

    chunks, error = await _read_gemini_image_stream(sync)

    assert error is not None and "connection dropped" in str(error)
    assert [images for chunk in chunks if (images := getattr(chunk.choices[0].delta, "images", None))] == [
        [GEMINI_LAST_THOUGHT_IMAGE]
    ]


@pytest.mark.parametrize("native_finish_reason", ["IMAGE_SAFETY", "IMAGE_RECITATION", "NO_IMAGE"])
@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_gemini_image_generation_stream_blocked_before_final_image_sends_no_thought_image(
    respx_mock: respx.MockRouter,
    native_finish_reason: str,
) -> None:
    respx_mock.post(url__regex=rf"{GEMINI_THOUGHT_IMAGE_MODEL_URL}:streamGenerateContent\?alt=sse").mock(
        return_value=_gemini_sse(
            *(
                {"candidates": [{"content": {"role": "model", "parts": [part]}, "index": 0}]}
                for part in GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS
            ),
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": ""}]},
                        "finishReason": native_finish_reason,
                        "index": 0,
                    }
                ],
                "usageMetadata": GEMINI_TRUNCATED_USAGE,
            },
        )
    )

    response: Final = await litellm.acompletion(
        model="gemini/gemini-3.1-flash-image",
        messages=[{"role": "user", "content": "Draw a window"}],
        stream=True,
        api_key="test-api-key",
    )
    chunks: Final[list[ModelResponseStream]] = [chunk async for chunk in response]

    assert [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices[0].finish_reason] == ["content_filter"]
    assert [images for chunk in chunks if (images := getattr(chunk.choices[0].delta, "images", None))] == []


@pytest.mark.parametrize("native_finish_reason", ["IMAGE_RECITATION", "NO_IMAGE"])
@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_gemini_image_generation_blocked_before_final_image_returns_no_thought_image(
    respx_mock: respx.MockRouter,
    native_finish_reason: str,
) -> None:
    respx_mock.post(url__regex=rf"{GEMINI_THOUGHT_IMAGE_MODEL_URL}:generateContent").mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": GEMINI_TRUNCATED_THOUGHT_IMAGE_PARTS},
                        "finishReason": native_finish_reason,
                    }
                ],
                "usageMetadata": GEMINI_TRUNCATED_USAGE,
            },
        )
    )

    response: Final = await litellm.acompletion(
        model="gemini/gemini-3.1-flash-image",
        messages=[{"role": "user", "content": "Draw a window"}],
        api_key="test-api-key",
    )

    assert response.choices[0].finish_reason == "content_filter"
    assert not getattr(response.choices[0].message, "images", None)


@pytest.mark.respx(assert_all_called=True)
def test_gemini_thinking(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(
        url__regex=r"https://generativelanguage\.googleapis\.com/v1beta/models/gemini-2\.5-flash:generateContent.*"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "42"}]}, "finishReason": "STOP"},
                ],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
        )
    )
    response: Final = completion(
        model="gemini/gemini-2.5-flash",
        messages=[
            {"role": "user", "content": "What is six times seven?"},
            {
                "role": "assistant",
                "content": "The answer is 42.",
                "reasoning_content": "I added six times seven.",
            },
            {"role": "user", "content": "Confirm the result."},
        ],
        api_key="test-api-key",
        client=HTTPHandler(),
    )
    request_body: Final = json.loads(route.calls.last.request.content)

    assert route.called
    assert request_body["contents"][1] == {
        "role": "model",
        "parts": [
            {"thought": True, "text": "I added six times seven."},
            {"text": "The answer is 42."},
        ],
    }
    assert response.choices[0].message.content == "42"


@pytest.mark.respx(assert_all_called=True)
def test_gemini_with_empty_function_call_arguments(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(
        url__regex=r"https://generativelanguage\.googleapis\.com/v1beta/models/gemini-2\.5-flash:generateContent.*"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "Ready"}]}, "finishReason": "STOP"},
                ],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
        )
    )
    completion(
        model="gemini/gemini-2.5-flash",
        messages=[{"role": "user", "content": "Call ping"}],
        tools=[{"type": "function", "function": {"name": "ping", "parameters": ""}}],
        api_key="test-api-key",
        client=HTTPHandler(),
    )
    request_body: Final = json.loads(route.calls.last.request.content)

    assert route.called
    assert request_body["tools"] == [{"function_declarations": [{"name": "ping", "parameters": {"type": "object"}}]}]


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_gemini_tool_use(respx_mock: respx.MockRouter) -> None:
    weather_tool: Final = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Retrieve current weather for a specific location",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string", "description": "City and country, e.g., Lima, Peru"}},
                "required": ["location"],
            },
        },
    }
    respx_mock.post(f"{GEMINI_MODELS_URL}/gemini-2.5-flash:streamGenerateContent?alt=sse").mock(
        return_value=_gemini_sse(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"functionCall": {"name": "get_weather", "args": {"location": "Lima, Peru"}}}],
                        },
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 10, "totalTokenCount": 90},
                "modelVersion": "gemini-2.5-flash",
            }
        )
    )

    response: Final = litellm.completion(
        model="gemini/gemini-2.5-flash",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What's the weather like in Lima, Peru today?"},
        ],
        tools=[weather_tool],
        stream=True,
        stream_options={"include_usage": True},
        api_key="test-api-key",
    )
    chunks: Final = list(response)

    tool_calls: Final = chunks[0].choices[0].delta.tool_calls
    assert [(call.function.name, json.loads(call.function.arguments)) for call in tool_calls] == [
        ("get_weather", {"location": "Lima, Peru"})
    ]
    assert [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices and chunk.choices[0].finish_reason] == [
        "tool_calls"
    ]


_GEMINI_CUT_STREAM_PARTS: Final[Mapping[str, dict[str, object]]] = {
    "text": {"text": "One, two,"},
    "thought": {"text": "Thinking about the request", "thought": True},
    "tool_call": {"functionCall": {"name": "get_weather", "args": {"location": "Lima, Peru"}}},
}
_GEMINI_STREAM_USAGE: Final = {"promptTokenCount": 8, "candidatesTokenCount": 4, "totalTokenCount": 12}


def _gemini_stream_chunk(part: Mapping[str, object], finish_reason: str | None = None) -> dict[str, object]:
    candidate: Final = {"content": {"role": "model", "parts": [part]}, "index": 0}
    if finish_reason is None:
        return {"candidates": [candidate]}
    return {"candidates": [{**candidate, "finishReason": finish_reason}], "usageMetadata": _GEMINI_STREAM_USAGE}


def _gemini_stream_finish_reasons(respx_mock: respx.MockRouter, *events: dict[str, object]) -> list[str]:
    respx_mock.post(f"{GEMINI_MODELS_URL}/gemini-2.5-flash:streamGenerateContent?alt=sse").mock(
        return_value=_gemini_sse(*events)
    )
    response: Final = litellm.completion(
        model="gemini/gemini-2.5-flash",
        messages=[{"role": "user", "content": "Count to three"}],
        stream=True,
        api_key="test-api-key",
    )
    return [chunk.choices[0].finish_reason for chunk in response if chunk.choices and chunk.choices[0].finish_reason]


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("part", _GEMINI_CUT_STREAM_PARTS.values(), ids=_GEMINI_CUT_STREAM_PARTS.keys())
def test_gemini_stream_cut_before_any_finish_reason_raises(
    respx_mock: respx.MockRouter, part: Mapping[str, object]
) -> None:
    with pytest.raises(
        litellm.exceptions.MidStreamFallbackError, match="Stream ended before a finish_reason was received"
    ):
        _gemini_stream_finish_reasons(respx_mock, _gemini_stream_chunk(part))


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_gemini_stream_that_ends_on_an_unspecified_finish_reason_still_completes(respx_mock: respx.MockRouter) -> None:
    finish_reasons: Final = _gemini_stream_finish_reasons(
        respx_mock, _gemini_stream_chunk({"text": "One, two,"}, finish_reason="FINISH_REASON_UNSPECIFIED")
    )

    assert finish_reasons == ["stop"]


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("first_part", "expected"),
    [(_GEMINI_CUT_STREAM_PARTS["text"], "stop"), (_GEMINI_CUT_STREAM_PARTS["tool_call"], "tool_calls")],
    ids=["text", "tool_call"],
)
def test_gemini_stream_that_names_its_finish_after_earlier_chunks_completes(
    respx_mock: respx.MockRouter, first_part: Mapping[str, object], expected: str
) -> None:
    finish_reasons: Final = _gemini_stream_finish_reasons(
        respx_mock, _gemini_stream_chunk(first_part), _gemini_stream_chunk({"text": ""}, finish_reason="STOP")
    )

    assert finish_reasons == [expected]


async def _gemini_stream_text_and_finish_reasons(
    respx_mock: respx.MockRouter, body: str, sync_stream: bool
) -> tuple[str, list[str]]:
    respx_mock.post(f"{GEMINI_MODELS_URL}/gemini-2.5-flash:streamGenerateContent?alt=sse").mock(
        return_value=httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})
    )
    request: Final = {
        "model": "gemini/gemini-2.5-flash",
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "stream": True,
        "api_key": "test-api-key",
    }
    chunks: Final = (
        list(litellm.completion(**request))
        if sync_stream
        else [chunk async for chunk in await litellm.acompletion(**request)]
    )
    choices: Final = [chunk.choices[0] for chunk in chunks if chunk.choices]
    return (
        "".join(choice.delta.content or "" for choice in choices),
        [choice.finish_reason for choice in choices if choice.finish_reason],
    )


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("comment_index", [0, 1, 2], ids=["before_first_event", "between_events", "after_last_event"])
@pytest.mark.parametrize("line_break", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("sync_stream", [True, False], ids=["sync", "async"])
async def test_gemini_stream_ignores_sse_comment_lines(
    respx_mock: respx.MockRouter, comment_index: int, line_break: str, sync_stream: bool
) -> None:
    events: Final = tuple(
        f"data: {json.dumps(event)}"
        for event in (
            _gemini_stream_chunk({"text": "The capital of France "}),
            _gemini_stream_chunk({"text": "is Paris."}, finish_reason="STOP"),
        )
    )
    blocks: Final = (*events[:comment_index], ": keep-alive", *events[comment_index:])

    text, finish_reasons = await _gemini_stream_text_and_finish_reasons(
        respx_mock, "".join(f"{block}{line_break}{line_break}" for block in blocks), sync_stream
    )

    assert text == "The capital of France is Paris."
    assert finish_reasons == ["stop"]


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("sync_stream", [True, False], ids=["sync", "async"])
async def test_gemini_stream_keeps_a_json_line_that_starts_with_a_colon(
    respx_mock: respx.MockRouter, sync_stream: bool
) -> None:
    event: Final = json.dumps(_gemini_stream_chunk({"text": "Paris."}, finish_reason="STOP"))
    key, separator, rest = event.partition(":")

    text, finish_reasons = await _gemini_stream_text_and_finish_reasons(
        respx_mock, f"{key}\n{separator}{rest}\n", sync_stream
    )

    assert text == "Paris."
    assert finish_reasons == ["stop"]


@pytest.mark.respx(assert_all_called=True)
def test_system_message_with_no_user_message(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(f"{GEMINI_MODELS_URL}/gemini-2.5-flash:generateContent").mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": "I will be good."}]}, "finishReason": "STOP"}
                ],
                "usageMetadata": {"promptTokenCount": 6, "candidatesTokenCount": 5, "totalTokenCount": 11},
            },
        )
    )

    response: Final = completion(
        model="gemini/gemini-2.5-flash",
        messages=[{"role": "system", "content": "Be a good bot!"}],
        api_key="test-api-key",
        client=HTTPHandler(),
    )

    assert json.loads(route.calls.last.request.content) == {
        "contents": [{"role": "user", "parts": [{"text": "."}]}],
        "system_instruction": {"parts": [{"text": "Be a good bot!"}]},
    }
    assert response.choices[0].message.content == "I will be good."


@pytest.mark.respx(assert_all_called=True)
def test_url_context(respx_mock: respx.MockRouter) -> None:
    metadata: Final = {
        "urlMetadata": [
            {
                "retrievedUrl": "https://www.iana.org/domains/reserved",
                "urlRetrievalStatus": "URL_RETRIEVAL_STATUS_SUCCESS",
            }
        ]
    }
    route: Final = respx_mock.post(
        url__regex=r"https://generativelanguage\.googleapis\.com/v1beta/models/gemini-2\.5-flash:generateContent.*"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Reserved domains are for examples."}]},
                        "finishReason": "STOP",
                        "urlContextMetadata": metadata,
                    }
                ],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
        )
    )
    response: Final = completion(
        model="gemini/gemini-2.5-flash",
        messages=[{"role": "user", "content": "What is this page about?"}],
        tools=[{"urlContext": {}}],
        api_key="test-api-key",
        client=HTTPHandler(),
    )

    assert route.called
    assert response.vertex_ai_url_context_metadata == [metadata]
    assert response.hidden_params["vertex_ai_url_context_metadata"] == [metadata]


@pytest.mark.respx(assert_all_called=True)
def test_gemini_openai_web_search_tool_to_google_search(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(
        url__regex=r"https://generativelanguage\.googleapis\.com/v1beta/models/gemini-2\.5-flash:generateContent.*"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "The capital of France is Paris."}]},
                        "finishReason": "STOP",
                        "groundingMetadata": GEMINI_GROUNDING_METADATA,
                    },
                ],
                "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 7, "totalTokenCount": 15},
            },
        )
    )
    response: Final = completion(
        model="gemini/gemini-2.5-flash",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        tools=[{"type": "web_search"}],
        api_key="test-api-key",
        client=HTTPHandler(),
    )
    request_body: Final = json.loads(route.calls.last.request.content)

    assert request_body["tools"] == [{"googleSearch": {}}]
    assert response.vertex_ai_grounding_metadata == [GEMINI_GROUNDING_METADATA]


GEMINI_GROUNDING_METADATA: Final = {
    "webSearchQueries": ["capital of France"],
    "searchEntryPoint": {"renderedContent": '<div class="container"></div>'},
    "groundingChunks": [
        {
            "web": {
                "uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AbF9w",
                "title": "wikipedia.org",
            }
        }
    ],
    "groundingSupports": [
        {
            "segment": {"startIndex": 0, "endIndex": 30, "text": "The capital of France is Paris."},
            "groundingChunkIndices": [0],
        }
    ],
}


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_gemini_with_grounding(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(f"{GEMINI_MODELS_URL}/gemini-2.5-flash:streamGenerateContent?alt=sse").mock(
        return_value=_gemini_sse(
            {
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": "The capital of France is Paris."}]}, "index": 0}
                ],
                "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 7, "totalTokenCount": 15},
            },
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": ""}]},
                        "finishReason": "STOP",
                        "index": 0,
                        "groundingMetadata": GEMINI_GROUNDING_METADATA,
                    }
                ],
                "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 7, "totalTokenCount": 15},
            },
        )
    )

    chunks: Final = list(
        litellm.completion(
            model="gemini/gemini-2.5-flash",
            messages=[{"role": "user", "content": "What is the capital of France?"}],
            tools=[{"googleSearch": {}}],
            stream=True,
            stream_options={"include_usage": True},
            api_key="test-api-key",
        )
    )
    complete_response: Final = litellm.stream_chunk_builder(chunks)

    assert json.loads(route.calls.last.request.content)["tools"] == [{"googleSearch": {}}]
    assert complete_response.choices[0].message.content == "The capital of France is Paris."
    assert complete_response.usage.prompt_tokens_details.web_search_requests == 1


_GEMINI_3_STUDIO_URL: Final = "https://generativelanguage.googleapis.com/v1alpha/models/gemini-3-flash-preview"
_SEARCHED_RESPONSE_ID: Final = "searched-response-1"
_SEARCHED_USAGE: Final = {"promptTokenCount": 30, "candidatesTokenCount": 9, "totalTokenCount": 39}
_SHELL_CALL_PART: Final = {
    "functionCall": {"name": "shell", "args": {"command": "echo 1.2.3"}},
    "thoughtSignature": "c2ln",
}
_URL_CONTEXT_CALL_PART: Final = {
    "toolCall": {"toolType": "URL_CONTEXT", "args": {"urls": ["https://docs.litellm.ai"]}, "id": "call_url"}
}
_MAPS_CALL_PART: Final = {
    "toolCall": {"toolType": "GOOGLE_MAPS", "args": {"queries": ["coffee near the litellm office"]}, "id": "call_maps"}
}
_SEARCH_WEB_ITEMS: Final = TypeAdapter(list[ResponseFunctionWebSearch])


def _search_tool_call_parts(call_id: str, queries: Sequence[str]) -> tuple[dict[str, object], ...]:
    return (
        {
            "toolCall": {"toolType": "GOOGLE_SEARCH_WEB", "args": {"queries": list(queries)}, "id": call_id},
            "thoughtSignature": f"sig-{call_id}",
        },
        {"toolResponse": {"toolType": "GOOGLE_SEARCH_WEB", "response": {}, "id": call_id}},
    )


@dataclass(frozen=True, slots=True)
class _SearchedTurn:
    tool_call_parts: tuple[dict[str, object], ...]
    grounding: Mapping[str, object] | None
    searched_queries: tuple[str, ...]

    def _closing_candidate(self, parts: Sequence[dict[str, object]]) -> dict[str, object]:
        grounding: Final = {} if self.grounding is None else {"groundingMetadata": self.grounding}
        return {"content": {"role": "model", "parts": list(parts)}, "finishReason": "STOP", "index": 0, **grounding}

    def response(self) -> dict[str, object]:
        return {
            "candidates": [self._closing_candidate([*self.tool_call_parts, _SHELL_CALL_PART])],
            "usageMetadata": _SEARCHED_USAGE,
            "responseId": _SEARCHED_RESPONSE_ID,
        }

    def stream_events(self) -> tuple[dict[str, object], ...]:
        return (
            {
                "candidates": [{"content": {"role": "model", "parts": list(self.tool_call_parts)}, "index": 0}],
                "responseId": _SEARCHED_RESPONSE_ID,
            },
            {
                "candidates": [self._closing_candidate([_SHELL_CALL_PART])],
                "usageMetadata": _SEARCHED_USAGE,
                "responseId": _SEARCHED_RESPONSE_ID,
            },
        )


_SEARCHED_TURNS: Final = {
    "tool_calls_only": _SearchedTurn(
        tool_call_parts=(
            *_search_tool_call_parts("call_1", ["litellm latest release", "litellm pypi version"]),
            _URL_CONTEXT_CALL_PART,
            _MAPS_CALL_PART,
            *_search_tool_call_parts("call_2", ["litellm pypi version", "", "litellm github releases"]),
        ),
        grounding=None,
        searched_queries=("litellm latest release", "litellm pypi version", "litellm github releases"),
    ),
    "tool_calls_and_grounding": _SearchedTurn(
        tool_call_parts=(
            *_search_tool_call_parts(
                "call_1", ["site:github.com/BerriAI/litellm releases latest", "litellm pypi version"]
            ),
            _URL_CONTEXT_CALL_PART,
        ),
        grounding={
            "webSearchQueries": ["releases latest", "litellm pypi version"],
            "groundingChunks": [{"web": {"uri": "https://pypi.org/project/litellm/", "title": "pypi.org"}}],
        },
        searched_queries=("site:github.com/BerriAI/litellm releases latest", "litellm pypi version"),
    ),
}
_SEARCHED_REQUEST: Final = {
    "model": "gemini/gemini-3-flash-preview",
    "messages": [{"role": "user", "content": "Find the newest LiteLLM release, then echo it"}],
    "tools": [
        {"type": "web_search"},
        {
            "type": "function",
            "function": {
                "name": "shell",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
            },
        },
    ],
    "api_key": "test-api-key",
}


def _mock_searched_turn(respx_mock: respx.MockRouter, turn: _SearchedTurn) -> None:
    respx_mock.post(f"{_GEMINI_3_STUDIO_URL}:generateContent").mock(
        return_value=httpx.Response(200, json=turn.response())
    )
    respx_mock.post(f"{_GEMINI_3_STUDIO_URL}:streamGenerateContent?alt=sse").mock(
        return_value=_gemini_sse(*turn.stream_events())
    )


def _delta_search_calls(chunk: ModelResponseStream) -> Sequence[object]:
    if not chunk.choices:
        return ()
    return (chunk.choices[0].delta.provider_specific_fields or {}).get("web_search_calls", ())


def _streamed_search_calls_and_usage(
    chunks: Sequence[ModelResponseStream],
) -> tuple[Mapping[str, ResponseFunctionWebSearch], Usage]:
    calls: Final = _SEARCH_WEB_ITEMS.validate_python(list(chain.from_iterable(map(_delta_search_calls, chunks))))
    return {call.id: call for call in calls}, next(
        chunk.usage for chunk in reversed(chunks) if getattr(chunk, "usage", None)
    )


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.parametrize("turn", list(_SEARCHED_TURNS.values()), ids=list(_SEARCHED_TURNS))
def test_gemini_reports_and_bills_each_distinct_search_query_once(
    respx_mock: respx.MockRouter, turn: _SearchedTurn
) -> None:
    _mock_searched_turn(respx_mock, turn)

    response: Final = litellm.completion(**_SEARCHED_REQUEST)
    streamed_calls, streamed_usage = _streamed_search_calls_and_usage(
        list(litellm.completion(**_SEARCHED_REQUEST, stream=True, stream_options={"include_usage": True}))
    )

    calls: Final = _SEARCH_WEB_ITEMS.validate_python(
        response.choices[0].message.provider_specific_fields["web_search_calls"]
    )
    assert [call.action.query for call in calls] == list(turn.searched_queries)
    assert {call.status for call in calls} == {"completed"}
    assert {call.id: call.action.query for call in calls} == {
        call_id: call.action.query for call_id, call in streamed_calls.items()
    }
    assert response.usage.prompt_tokens_details.web_search_requests == len(calls) == len(turn.searched_queries)
    assert streamed_usage.prompt_tokens_details.web_search_requests == len(streamed_calls)
    assert response.choices[0].message.tool_calls[0].function.name == "shell"


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("stream", [False, True], ids=["unary", "stream"])
def test_gemini_grounding_citations_cover_the_cited_sentence_in_non_ascii_text(
    respx_mock: respx.MockRouter, stream: bool
) -> None:
    intro: Final = "ご質問にお答えします。\n"
    sentences: Final = ("リンツはドナウ川沿いにあります。", "Der Fluss fließt auch durch Wien 🙂.")
    answer: Final = intro + "\n".join(sentences)
    first_start: Final = len(intro.encode())
    first_end: Final = first_start + len(sentences[0].encode())
    grounding: Final = {
        "groundingChunks": [
            {"web": {"uri": "https://example.com/linz", "title": "linz"}},
            {"web": {"uri": "https://example.com/wien", "title": "wien"}},
        ],
        "groundingSupports": [
            {
                "segment": {"startIndex": first_start, "endIndex": first_end, "text": sentences[0]},
                "groundingChunkIndices": [0],
            },
            {
                "segment": {"startIndex": first_end + 1, "endIndex": len(answer.encode()), "text": sentences[1]},
                "groundingChunkIndices": [1],
            },
        ],
    }

    def event(text: str, **candidate_fields: object) -> dict[str, object]:
        return {
            "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "index": 0, **candidate_fields}],
            "usageMetadata": {"promptTokenCount": 6, "candidatesTokenCount": 12, "totalTokenCount": 18},
        }

    method: Final = "streamGenerateContent?alt=sse" if stream else "generateContent"
    respx_mock.post(f"{GEMINI_MODELS_URL}/gemini-2.5-flash:{method}").mock(
        return_value=_gemini_sse(
            event(answer[:10]), event(answer[10:], finishReason="STOP", groundingMetadata=grounding)
        )
        if stream
        else httpx.Response(200, json=event(answer, finishReason="STOP", groundingMetadata=grounding))
    )

    response: Final = litellm.completion(
        model="gemini/gemini-2.5-flash",
        messages=[{"role": "user", "content": "Which river is Linz on?"}],
        web_search_options={},
        stream=stream,
        api_key="test-api-key",
    )
    message: Final = (litellm.stream_chunk_builder(list(response)) if stream else response).choices[0].message

    assert message.content == answer
    assert [
        (message.content[citation["start_index"] : citation["end_index"]], citation["url"])
        for citation in (annotation["url_citation"] for annotation in message.annotations)
    ] == [(sentences[0], "https://example.com/linz"), (sentences[1], "https://example.com/wien")]


_PLAN: Final = "I will look up the race — then the standings. "
_CITED_SENTENCES: Final = ("Räikkönen won the race.", "He leads the championship.")


def _split_turn_grounding(counted_from: str, sentences: Sequence[str]) -> dict[str, object]:
    starts: Final = tuple(len(counted_from[: counted_from.rindex(sentence)].encode()) for sentence in sentences)
    return {
        "groundingChunks": [
            {"web": {"uri": f"https://example.com/{index}", "title": str(index)}} for index in range(len(sentences))
        ],
        "groundingSupports": [
            {
                "segment": {"startIndex": start, "endIndex": start + len(sentence.encode()), "text": sentence},
                "groundingChunkIndices": [index],
            }
            for index, (start, sentence) in enumerate(zip(starts, sentences))
        ],
    }


def _mock_split_turn(
    respx_mock: respx.MockRouter,
    plan: str,
    answer: str,
    grounding: Mapping[str, object],
    *,
    thinks_before_answer: bool = True,
) -> None:
    opening: Final = ({"text": "Plan the lookup", "thought": True}, {"text": plan})
    before_answer: Final = ({"text": "Read the results", "thought": True},) if thinks_before_answer else ()
    parts: Final = (*opening, *before_answer, {"text": answer})
    chunks: Final = (*opening, *before_answer, {"text": answer[:5]}, {"text": answer[5:]})

    def event(*event_parts: Mapping[str, object], **candidate_fields: object) -> dict[str, object]:
        return {
            "candidates": [{"content": {"role": "model", "parts": list(event_parts)}, "index": 0, **candidate_fields}],
            "usageMetadata": {"promptTokenCount": 6, "candidatesTokenCount": 12, "totalTokenCount": 18},
        }

    respx_mock.post(f"{_GEMINI_3_STUDIO_URL}:generateContent").mock(
        return_value=httpx.Response(200, json=event(*parts, finishReason="STOP", groundingMetadata=grounding))
    )
    respx_mock.post(f"{_GEMINI_3_STUDIO_URL}:streamGenerateContent?alt=sse").mock(
        return_value=_gemini_sse(
            *map(event, chunks), event({"text": ""}, finishReason="STOP", groundingMetadata=grounding)
        )
    )


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.parametrize("stream", [False, True], ids=["unary", "stream"])
@pytest.mark.parametrize("counted_from_last_part", [True, False], ids=["last_part", "whole_turn"])
@pytest.mark.parametrize(
    "plan",
    [_PLAN, f"{_PLAN}My guess is this. {' '.join(_CITED_SENTENCES)} Let me check. "],
    ids=["plan", "plan_guesses_the_cited_sentences"],
)
@pytest.mark.parametrize("thinks_before_answer", [True, False], ids=["thinks_again", "answers_at_once"])
def test_gemini_citations_cover_the_cited_sentence_when_the_answer_follows_a_plan(
    respx_mock: respx.MockRouter, stream: bool, counted_from_last_part: bool, plan: str, thinks_before_answer: bool
) -> None:
    answer: Final = "Results are in. " + " ".join(_CITED_SENTENCES)
    _mock_split_turn(
        respx_mock,
        plan,
        answer,
        _split_turn_grounding(answer if counted_from_last_part else plan + answer, _CITED_SENTENCES),
        thinks_before_answer=thinks_before_answer,
    )

    response: Final = litellm.completion(**_SEARCHED_REQUEST, stream=stream)
    message: Final = (litellm.stream_chunk_builder(list(response)) if stream else response).choices[0].message
    citations: Final = tuple(annotation["url_citation"] for annotation in message.annotations)

    assert message.content == plan + answer
    assert [message.content[citation["start_index"] : citation["end_index"]] for citation in citations] == list(
        _CITED_SENTENCES
    )
    assert all(citation["start_index"] >= len(plan) for citation in citations)


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.parametrize("stream", [False, True], ids=["unary", "stream"])
@pytest.mark.parametrize("plan", ["", _PLAN], ids=["cited_in_the_first_part", "cited_in_the_last_part"])
def test_gemini_citation_stays_on_the_first_of_two_identical_sentences_when_its_offset_says_so(
    respx_mock: respx.MockRouter, plan: str, stream: bool
) -> None:
    sentence: Final = _CITED_SENTENCES[0]
    cited_from: Final = f"Found it. {sentence} "
    repeat_of_it: Final = f"Found it. {sentence}"
    _mock_split_turn(
        respx_mock,
        plan or cited_from,
        cited_from + repeat_of_it if plan else repeat_of_it,
        _split_turn_grounding(cited_from, (sentence,)),
    )

    response: Final = litellm.completion(**_SEARCHED_REQUEST, stream=stream)
    message: Final = (litellm.stream_chunk_builder(list(response)) if stream else response).choices[0].message

    assert [annotation["url_citation"]["start_index"] for annotation in message.annotations] == [
        message.content.index(sentence)
    ]


@pytest.mark.usefixtures("_gemini_httpx_transport")
def test_gemini_citations_cover_the_cited_sentence_in_each_of_two_cited_answer_parts(
    respx_mock: respx.MockRouter,
) -> None:
    """Gemini 3.5 Flash with search and code execution counts each cited part's offsets from that part."""
    first: Final = ("Tokyo has 37 million people.", "Delhi has 34 million people.")
    second: Final = ("Delhi grows faster.", "Tokyo — by contrast — shrinks.", "Delhi passes Tokyo by 2030.")
    first_part: Final = "Here are the numbers. " + " ".join(first)
    second_part: Final = "The ratio is 1.09. " + " ".join(second)
    supports: Final = [
        *_split_turn_grounding(first_part, first)["groundingSupports"],
        *_split_turn_grounding(second_part, second)["groundingSupports"],
    ]
    respx_mock.post(f"{_GEMINI_3_STUDIO_URL}:generateContent").mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": first_part},
                                {"executableCode": {"language": "PYTHON", "code": "print(37 / 34)"}},
                                {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "1.09"}},
                                {"text": second_part},
                            ],
                        },
                        "index": 0,
                        "finishReason": "STOP",
                        "groundingMetadata": {
                            "groundingChunks": _split_turn_grounding(second_part, second)["groundingChunks"],
                            "groundingSupports": supports,
                        },
                    }
                ],
                "usageMetadata": {"promptTokenCount": 6, "candidatesTokenCount": 12, "totalTokenCount": 18},
            },
        )
    )

    message: Final = litellm.completion(**_SEARCHED_REQUEST).choices[0].message

    assert [
        message.content[citation["start_index"] : citation["end_index"]]
        for citation in (annotation["url_citation"] for annotation in message.annotations)
    ] == [*first, *second], message.content


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.parametrize("counted_from_last_part", [True, False], ids=["last_part", "whole_turn"])
def test_gemini_responses_stream_sends_every_citation_on_the_answer_after_a_plan(
    respx_mock: respx.MockRouter, counted_from_last_part: bool
) -> None:
    answer: Final = "Results are in. " + " ".join(_CITED_SENTENCES)
    _mock_split_turn(
        respx_mock,
        _PLAN,
        answer,
        _split_turn_grounding(answer if counted_from_last_part else _PLAN + answer, _CITED_SENTENCES),
    )

    events: Final = list(
        litellm.responses(
            model="gemini/gemini-3-flash-preview",
            input="Say what you will look up, then who won the race",
            tools=[{"type": "web_search_preview"}],
            stream=True,
            api_key="test-api-key",
        )
    )
    plan_message, answer_message = (item for item in events[-1].response.output if item.type == "message")
    streamed: Final = tuple(event for event in events if event.type == "response.output_text.annotation.added")

    assert (plan_message.content[0].text, answer_message.content[0].text) == (_PLAN, answer)
    assert not plan_message.content[0].annotations
    assert [
        answer[annotation.start_index : annotation.end_index] for annotation in answer_message.content[0].annotations
    ] == list(_CITED_SENTENCES)
    assert [
        (event.item_id, answer[event.annotation["start_index"] : event.annotation["end_index"]]) for event in streamed
    ] == [(answer_message.id, sentence) for sentence in _CITED_SENTENCES]


@pytest.mark.usefixtures("_gemini_httpx_transport")
def test_gemini_search_call_ids_differ_for_the_same_query_in_another_response(respx_mock: respx.MockRouter) -> None:
    turn: Final = _SEARCHED_TURNS["tool_calls_only"]
    respx_mock.post(f"{_GEMINI_3_STUDIO_URL}:generateContent").mock(
        side_effect=[
            httpx.Response(200, json={**turn.response(), "responseId": response_id})
            for response_id in ("resp_first", "resp_second")
        ]
    )

    first, second = (
        _SEARCH_WEB_ITEMS.validate_python(
            litellm.completion(**_SEARCHED_REQUEST).choices[0].message.provider_specific_fields["web_search_calls"]
        )
        for _ in range(2)
    )

    assert [call.action.query for call in first] == [call.action.query for call in second]
    assert not {call.id.rsplit("_", 1)[1] for call in first} & {call.id.rsplit("_", 1)[1] for call in second}


@pytest.mark.usefixtures("_gemini_httpx_transport")
def test_gemini_bills_server_side_search_tool_calls_like_grounded_searches(respx_mock: respx.MockRouter) -> None:
    searched_queries: Final = _SEARCHED_TURNS["tool_calls_only"].searched_queries
    turns: Final = (
        _SEARCHED_TURNS["tool_calls_only"],
        _SearchedTurn(tool_call_parts=(), grounding={"webSearchQueries": list(searched_queries)}, searched_queries=()),
        _SearchedTurn(tool_call_parts=(), grounding=None, searched_queries=()),
    )
    route: Final = respx_mock.post(f"{_GEMINI_3_STUDIO_URL}:generateContent").mock(
        side_effect=[httpx.Response(200, json=turn.response()) for turn in turns]
    )

    tool_call_cost, grounded_cost, unsearched_cost = (
        litellm.completion_cost(completion_response=litellm.completion(**_SEARCHED_REQUEST)) for _ in turns
    )

    assert route.call_count == len(turns)
    assert tool_call_cost == pytest.approx(grounded_cost)
    assert tool_call_cost > unsearched_cost


@pytest.mark.parametrize(
    ("status_code", "expected_exception"),
    [
        (400, litellm.BadRequestError),
        (401, litellm.AuthenticationError),
        (403, litellm.BadRequestError),
        (404, litellm.NotFoundError),
        (408, litellm.Timeout),
        (429, litellm.RateLimitError),
        (500, litellm.InternalServerError),
        (502, litellm.APIConnectionError),
        (503, litellm.ServiceUnavailableError),
    ],
)
def test_gemini_error_status_codes_map_to_exceptions(status_code: int, expected_exception: type[Exception]) -> None:
    response: Final = Mock(spec=httpx.Response)
    response.status_code = status_code
    response.text = f"API Error {status_code}"
    response.headers = {}
    original_exception: Final = httpx.HTTPStatusError(
        message=f"HTTP {status_code}",
        request=Mock(),
        response=response,
    )
    original_exception.response = response
    original_exception.status_code = status_code
    original_exception.message = f"HTTP {status_code}"

    with pytest.raises(expected_exception) as exc_info:
        exception_type(
            model="gemini-pro",
            original_exception=original_exception,
            custom_llm_provider="gemini",
            completion_kwargs={},
            extra_kwargs={},
        )

    assert "GeminiException" in str(exc_info.value)
    assert "VertexAIException" not in str(exc_info.value)


def test_gemini_reasoning_effort_and_function_tool_share_request() -> None:
    request_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={
            "reasoning_effort": "low",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        },
        optional_params={},
        model="gemini-2.5-flash",
        drop_params=False,
    )

    assert request_params["thinkingConfig"] == {"includeThoughts": True, "thinkingBudget": 1024}
    assert request_params["tools"] == [
        {"function_declarations": [{"name": "lookup", "parameters": {"type": "object"}}]}
    ]


_LOOKUP_PROPERTIES: Final = {"a": {"type": "string"}, "b": {"type": "string"}}
_LOOKUP_BY_A: Final = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
_LOOKUP_BY_B: Final = {"type": "object", "properties": {"b": {"type": "string"}}, "required": ["b"]}
_WEATHER_PARAMETERS: Final = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}
_WEATHER_VERTEX_PARAMETERS: Final = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}


@pytest.mark.parametrize(
    "parameters",
    [
        {
            "type": "object",
            "properties": _LOOKUP_PROPERTIES,
            "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
            "additionalProperties": False,
        },
        {
            "type": ["object", "null"],
            "properties": _LOOKUP_PROPERTIES,
            "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
        },
        {"anyOf": [{**_LOOKUP_BY_A, "additionalProperties": False}, _LOOKUP_BY_B]},
        {
            "type": "object",
            "properties": {"limit": {"type": "integer"}},
            "anyOf": [
                {"properties": {"query": {"type": "string"}}, "required": ["query"]},
                {"properties": {"url": {"type": "string"}}, "required": ["url"]},
            ],
        },
        {"$ref": "#/$defs/Lookup", "$defs": {"Lookup": {"oneOf": [_LOOKUP_BY_A, _LOOKUP_BY_B]}}},
        {
            "$ref": "#/$defs/Lookup",
            "$defs": {"Lookup": {"$ref": "#/$defs/Union"}, "Union": {"anyOf": [_LOOKUP_BY_A, _LOOKUP_BY_B]}},
        },
        {"allOf": [{"type": "object", "properties": _LOOKUP_PROPERTIES}, {"required": ["b"]}]},
    ],
    ids=[
        "object-with-required-branches",
        "nullable-object-with-required-branches",
        "root-object-branches",
        "object-with-property-branches",
        "root-ref-to-union",
        "chained-root-ref-to-union",
        "root-all-of",
    ],
)
@pytest.mark.respx(assert_all_called=True)
def test_gemini_sends_a_union_root_tool_schema_unchanged_as_parameters_json_schema(
    respx_mock: respx.MockRouter, parameters: Mapping[str, object]
) -> None:
    route: Final = respx_mock.post(
        url__regex=r"https://generativelanguage\.googleapis\.com/v1beta/models/gemini-2\.5-flash:generateContent.*"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Ready"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
        )
    )
    completion(
        model="gemini/gemini-2.5-flash",
        messages=[{"role": "user", "content": "Look up the record named Atlas"}],
        tools=[
            {"type": "function", "function": {"name": "lookup", "parameters": deepcopy(parameters)}},
            {"type": "function", "function": {"name": "weather", "parameters": deepcopy(_WEATHER_PARAMETERS)}},
        ],
        api_key="test-api-key",
        client=HTTPHandler(),
    )
    request_body: Final = json.loads(route.calls.last.request.content)

    assert request_body["tools"] == [
        {
            "function_declarations": [
                {"name": "lookup", "parametersJsonSchema": parameters},
                {"name": "weather", "parameters": _WEATHER_VERTEX_PARAMETERS},
            ]
        }
    ]


def test_vertex_sends_a_union_root_tool_schema_built_with_tuples_as_parameters_json_schema() -> None:
    request_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"anyOf": ({**_LOOKUP_BY_A, "required": ("a",)}, _LOOKUP_BY_B)},
                    },
                }
            ]
        },
        optional_params={},
        model="gemini-2.5-flash",
        drop_params=False,
    )

    assert request_params["tools"] == [
        {"function_declarations": [{"name": "lookup", "parametersJsonSchema": {"anyOf": [_LOOKUP_BY_A, _LOOKUP_BY_B]}}]}
    ]


def test_vertex_sends_a_union_root_legacy_function_schema_unchanged_as_parameters_json_schema() -> None:
    parameters: Final = {"anyOf": [{**_LOOKUP_BY_A, "additionalProperties": False}, _LOOKUP_BY_B]}
    request_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={
            "functions": [
                {"name": "lookup", "description": "Look up a record", "parameters": deepcopy(parameters)},
                {"name": "weather", "parameters": deepcopy(_WEATHER_PARAMETERS)},
            ]
        },
        optional_params={},
        model="gemini-2.5-flash",
        drop_params=False,
    )

    assert request_params["tools"] == [
        {
            "function_declarations": [
                {"name": "lookup", "description": "Look up a record", "parametersJsonSchema": parameters},
                {"name": "weather", "parameters": _WEATHER_VERTEX_PARAMETERS},
            ]
        }
    ]


_ROOT_ONE_OF: Final = {"oneOf": [_LOOKUP_BY_A, _LOOKUP_BY_B]}


@pytest.mark.parametrize(
    ("lookup_parameters", "tool_choice", "expected_field"),
    [
        (_ROOT_ONE_OF, "required", "parameters"),
        (_ROOT_ONE_OF, {"type": "function", "function": {"name": "lookup"}}, "parameters"),
        (
            {"$ref": "#/$defs/Lookup", "$defs": {"Lookup": {"anyOf": [_LOOKUP_BY_A, _LOOKUP_BY_B]}}},
            "required",
            "parameters",
        ),
        (
            {"type": "object", "properties": _LOOKUP_PROPERTIES, "anyOf": [{"required": ["a"]}, {"required": ["b"]}]},
            "required",
            "parametersJsonSchema",
        ),
        (_ROOT_ONE_OF, {"type": "function", "function": {"name": "weather"}}, "parametersJsonSchema"),
        (_ROOT_ONE_OF, "auto", "parametersJsonSchema"),
        (
            {"allOf": [{"type": "object", "properties": _LOOKUP_PROPERTIES}, {"required": ["b"]}]},
            "required",
            "parametersJsonSchema",
        ),
    ],
    ids=[
        "required",
        "named-union-tool",
        "required-root-ref-to-union",
        "required-root-properties-beside-union",
        "named-other-tool",
        "auto",
        "required-root-all-of",
    ],
)
def test_vertex_keeps_a_union_root_tool_on_parameters_when_the_call_can_be_forced_to_it(
    lookup_parameters: Mapping[str, object], tool_choice: str | dict[str, object], expected_field: str
) -> None:
    request_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={
            "tool_choice": tool_choice,
            "tools": [
                {"type": "function", "function": {"name": "lookup", "parameters": deepcopy(lookup_parameters)}},
                {"type": "function", "function": {"name": "weather", "parameters": deepcopy(_WEATHER_PARAMETERS)}},
            ],
        },
        optional_params={},
        model="gemini-2.5-flash",
        drop_params=False,
    )
    lookup, weather = request_params["tools"][0]["function_declarations"]

    assert {field for field in ("parameters", "parametersJsonSchema") if field in lookup} == {expected_field}
    assert weather == {"name": "weather", "parameters": _WEATHER_VERTEX_PARAMETERS}


@pytest.mark.parametrize(
    ("model", "kind_schema", "expected_kind"),
    [
        ("gemini-2.5-flash", {"const": "card"}, {"type": "string", "enum": ["card"]}),
        ("gemini-2.5-flash", {"const": "ledger-7", "type": "string"}, {"type": "string", "enum": ["ledger-7"]}),
        ("gemini-2.5-flash", {"const": "card", "enum": ["card", "bank"]}, {"type": "string", "enum": ["card"]}),
        ("gemini-4-argon", {"const": 7}, {"type": "integer", "enum": ["7"]}),
        ("gemini-2.5-flash", {"const": 7}, {"type": "integer"}),
        ("gemini-2.5-flash", {"const": 1.5}, {"type": "number"}),
        ("gemini-2.5-flash", {"const": True}, {"type": "boolean"}),
        ("gemini-2.5-flash", {"type": ["string", "null"], "const": "card"}, {"type": "string", "enum": ["card"]}),
        ("gemini-4-argon", {"type": "integer", "const": 7.0}, {"type": "integer", "enum": ["7"]}),
    ],
    ids=[
        "const-only-string",
        "typed-string",
        "const-beside-enum",
        "integer-with-integer-enums",
        "integer-without-integer-enums",
        "number",
        "boolean",
        "nullable-type-list",
        "whole-float-under-integer",
    ],
)
def test_vertex_sends_a_tool_parameter_const_as_its_type_and_the_one_enum_value_gemini_enforces(
    model: str, kind_schema: dict[str, object], expected_kind: dict[str, object]
) -> None:
    request_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "pay", "parameters": {"type": "object", "properties": {"kind": kind_schema}}},
                }
            ]
        },
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert request_params["tools"][0]["function_declarations"][0]["parameters"]["properties"]["kind"] == expected_kind


_CARD_PAYMENT: Final = {
    "type": "object",
    "properties": {"kind": {"const": "card"}, "number": {"type": "string"}},
    "required": ["kind", "number"],
}
_BANK_PAYMENT: Final = {
    "type": "object",
    "properties": {"kind": {"const": "bank"}, "iban": {"type": "string"}},
    "required": ["kind", "iban"],
}
_PINNED_PAYMENTS: Final = {
    "anyOf": [
        {
            "type": "object",
            "properties": {"kind": {"type": "string", "enum": ["card"]}, "number": {"type": "string"}},
            "required": ["kind", "number"],
        },
        {
            "type": "object",
            "properties": {"kind": {"type": "string", "enum": ["bank"]}, "iban": {"type": "string"}},
            "required": ["kind", "iban"],
        },
    ]
}


@pytest.mark.parametrize(
    ("parameters", "tool_choice", "expected_declaration"),
    [
        (
            {"anyOf": [_CARD_PAYMENT, _BANK_PAYMENT]},
            "auto",
            {"name": "pay", "parametersJsonSchema": _PINNED_PAYMENTS},
        ),
        (
            {"anyOf": [_CARD_PAYMENT, _BANK_PAYMENT]},
            {"type": "function", "function": {"name": "pay"}},
            {"name": "pay", "parameters": _PINNED_PAYMENTS},
        ),
        (
            {"$ref": "#/$defs/Card", "$defs": {"Card": _CARD_PAYMENT}},
            "auto",
            {"name": "pay", "parameters": _PINNED_PAYMENTS["anyOf"][0]},
        ),
    ],
    ids=["union-root-auto", "union-root-forced", "root-ref-to-object"],
)
def test_vertex_pins_tool_consts_on_whichever_schema_field_the_tool_goes_on(
    parameters: dict[str, object], tool_choice: str | dict[str, object], expected_declaration: dict[str, object]
) -> None:
    request_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={
            "tool_choice": tool_choice,
            "tools": [{"type": "function", "function": {"name": "pay", "parameters": deepcopy(parameters)}}],
        },
        optional_params={},
        model="gemini-2.5-flash",
        drop_params=False,
    )

    assert request_params["tools"][0]["function_declarations"] == [expected_declaration]


def test_vertex_response_json_schema_pins_a_const_inside_the_defs_it_keeps() -> None:
    response_format: Final = {
        "type": "json_schema",
        "json_schema": {
            "name": "payment",
            "schema": {
                "type": "object",
                "properties": {"payment": {"$ref": "#/$defs/Card"}},
                "required": ["payment"],
                "$defs": {"Card": {"type": "object", "properties": {"kind": {"const": "card", "type": "string"}}}},
            },
        },
    }

    request_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"response_format": response_format},
        optional_params={},
        model="gemini-4-argon",
        drop_params=False,
    )

    assert request_params["response_json_schema"] == {
        "type": "object",
        "properties": {"payment": {"$ref": "#/$defs/Card"}},
        "required": ["payment"],
        "$defs": {"Card": {"type": "object", "properties": {"kind": {"type": "string", "enum": ["card"]}}}},
    }


_TEN_CHARACTER_CONSTS_IN_BUDGET: Final = GEMINI_MAX_ENUM_BYTES // 10


def _ten_character_const_properties(numbers: range) -> dict[str, object]:
    return {f"tag{n}": {"type": "string", "const": f"tag-{n:06d}"} for n in numbers}


def _tool(name: str, properties: dict[str, object]) -> dict[str, object]:
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": properties}}}


_SentDeclarations = list[dict[str, list[dict[str, dict[str, dict[str, object]]]]]]


def _tools_through_chat(tools: list[dict[str, object]]) -> _SentDeclarations:
    return VertexGeminiConfig().map_openai_params(
        non_default_params={"tools": tools}, optional_params={}, model="gemini-4-argon", drop_params=False
    )["tools"]


def _tools_through_map_function(tools: list[dict[str, object]]) -> _SentDeclarations:
    return cast(_SentDeclarations, VertexGeminiConfig().map_function(value=tools, optional_params={}))


@pytest.mark.parametrize("map_tools", [_tools_through_chat, _tools_through_map_function], ids=["chat", "map-function"])
@pytest.mark.parametrize(
    ("const_count", "pinned"),
    [(_TEN_CHARACTER_CONSTS_IN_BUDGET, True), (_TEN_CHARACTER_CONSTS_IN_BUDGET + 1, False)],
    ids=["at-budget", "over-budget"],
)
def test_gemini_tools_send_consts_unpinned_once_the_request_enums_pass_the_enum_budget(
    map_tools: Callable[[list[dict[str, object]]], _SentDeclarations], const_count: int, pinned: bool
) -> None:
    half: Final = const_count // 2
    tools: Final = [
        _tool("first", _ten_character_const_properties(range(half))),
        _tool("second", _ten_character_const_properties(range(half, const_count))),
    ]

    declarations: Final = map_tools(tools)[0]["function_declarations"]

    sent_properties: Final = dict(
        chain.from_iterable(declaration["parameters"]["properties"].items() for declaration in declarations)
    )
    assert sent_properties == {
        f"tag{n}": {"type": "string", "enum": [f"tag-{n:06d}"]} if pinned else {"type": "string"}
        for n in range(const_count)
    }


@pytest.mark.parametrize(
    ("const_count", "pinned"),
    [(_TEN_CHARACTER_CONSTS_IN_BUDGET, True), (_TEN_CHARACTER_CONSTS_IN_BUDGET + 1, False)],
    ids=["at-budget", "over-budget"],
)
def test_gemini_response_json_schema_keeps_consts_as_sent_once_its_enums_pass_the_enum_budget(
    const_count: int, pinned: bool
) -> None:
    schema: Final = {"type": "object", "properties": _ten_character_const_properties(range(const_count))}

    request_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={
            "response_format": {"type": "json_schema", "json_schema": {"name": "tags", "schema": schema}}
        },
        optional_params={},
        model="gemini-4-argon",
        drop_params=False,
    )

    assert request_params["response_json_schema"]["properties"] == (
        {f"tag{n}": {"type": "string", "enum": [f"tag-{n:06d}"]} for n in range(const_count)}
        if pinned
        else schema["properties"]
    )


@pytest.mark.parametrize(
    ("const_count", "pinned"),
    [(_TEN_CHARACTER_CONSTS_IN_BUDGET, True), (_TEN_CHARACTER_CONSTS_IN_BUDGET + 1, False)],
    ids=["at-budget", "over-budget"],
)
def test_gemini_sends_consts_unpinned_once_tools_and_response_format_pass_the_enum_budget_together(
    const_count: int, pinned: bool
) -> None:
    half: Final = const_count // 2
    response_properties: Final = _ten_character_const_properties(range(half, const_count))

    request_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={
            "tools": [_tool("record", _ten_character_const_properties(range(half)))],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "tags", "schema": {"type": "object", "properties": response_properties}},
            },
        },
        optional_params={},
        model="gemini-4-argon",
        drop_params=False,
    )

    assert request_params["tools"][0]["function_declarations"][0]["parameters"]["properties"] == {
        f"tag{n}": {"type": "string", "enum": [f"tag-{n:06d}"]} if pinned else {"type": "string"} for n in range(half)
    }
    assert request_params["response_json_schema"]["properties"] == (
        {f"tag{n}": {"type": "string", "enum": [f"tag-{n:06d}"]} for n in range(half, const_count)}
        if pinned
        else response_properties
    )


def test_gemini_tools_keep_integer_enums_that_fit_when_const_pins_pass_the_enum_budget() -> None:
    tool: Final = _tool(
        "set_priority",
        {
            **_ten_character_const_properties(range(_TEN_CHARACTER_CONSTS_IN_BUDGET)),
            "level": {"type": "integer", "enum": [1, 2, 5]},
        },
    )

    request_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"tools": [tool]}, optional_params={}, model="gemini-3.8-flash", drop_params=False
    )

    sent_properties: Final = request_params["tools"][0]["function_declarations"][0]["parameters"]["properties"]
    assert sent_properties["level"] == {"type": "integer", "enum": ["1", "2", "5"]}
    assert sent_properties["tag0"] == {"type": "string"}


@pytest.mark.parametrize(
    ("model", "expected_level"),
    [
        ("gemini-3.8-flash", {"type": "integer", "enum": ["1", "2", "5"]}),
        ("gemini-2.5-flash", {"type": "integer"}),
    ],
)
def test_gemini_tool_mapping_sends_integer_enums_to_gemini_3_and_keeps_caller_tools(
    model: str, expected_level: dict[str, object]
) -> None:
    tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "set_priority",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"level": {"type": "integer", "enum": [1, 2, 5]}},
                    "required": ["level"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    caller_tools: Final = deepcopy(tools)

    request_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"tools": tools},
        optional_params={},
        model=model,
        drop_params=False,
    )

    sent_level: Final = request_params["tools"][0]["function_declarations"][0]["parameters"]["properties"]["level"]
    assert sent_level == expected_level
    assert tools == caller_tools


@pytest.mark.parametrize(
    ("model", "expected_level"),
    [
        ("gemini-flash-latest", {"type": "integer", "enum": ["1", "2", "5"]}),
        ("gemini-1.5-pro", {"type": "integer"}),
    ],
)
def test_gemini_response_schema_sends_integer_enums_to_gemini_3(model: str, expected_level: dict[str, object]) -> None:
    response_format: Final = {
        "type": "json_schema",
        "json_schema": {
            "name": "task",
            "schema": {
                "type": "object",
                "properties": {"level": {"type": "integer", "enum": [1, 2, 5]}},
                "required": ["level"],
            },
        },
    }

    request_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"response_format": response_format},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert request_params["response_schema"]["properties"]["level"] == expected_level


def test_gemini_mapping_drops_integer_enums_when_the_caller_disallows_them() -> None:
    level_schema: Final = {"type": "object", "properties": {"level": {"type": "integer", "enum": [1, 2, 5]}}}

    request_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={
            "tools": [{"type": "function", "function": {"name": "set_priority", "parameters": level_schema}}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "task", "schema": level_schema}},
        },
        optional_params={},
        model="gemini-flash-latest",
        drop_params=False,
        allow_integer_enums=False,
    )

    assert request_params["tools"][0]["function_declarations"][0]["parameters"]["properties"]["level"] == {
        "type": "integer"
    }
    assert request_params["response_schema"]["properties"]["level"] == {"type": "integer"}


_TEN_DIGIT_VALUES_IN_BUDGET: Final = GEMINI_MAX_ENUM_BYTES // 10


def _ten_digit_integer_enum_tool(name: str, value_count: int) -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {
                "type": "object",
                "properties": {"level": {"type": "integer", "enum": [10**9 + n for n in range(value_count)]}},
                "required": ["level"],
            },
        },
    }


@pytest.mark.parametrize(
    ("value_counts", "integer_enums_sent"),
    [
        ((_TEN_DIGIT_VALUES_IN_BUDGET,), True),
        ((_TEN_DIGIT_VALUES_IN_BUDGET + 1,), False),
        ((_TEN_DIGIT_VALUES_IN_BUDGET // 2, _TEN_DIGIT_VALUES_IN_BUDGET - _TEN_DIGIT_VALUES_IN_BUDGET // 2), True),
        ((_TEN_DIGIT_VALUES_IN_BUDGET // 2, _TEN_DIGIT_VALUES_IN_BUDGET - _TEN_DIGIT_VALUES_IN_BUDGET // 2 + 1), False),
    ],
    ids=["one-tool-at-budget", "one-tool-over-budget", "two-tools-at-budget", "two-tools-over-budget"],
)
def test_gemini_tool_mapping_drops_every_integer_enum_when_the_request_exceeds_the_enum_budget(
    value_counts: tuple[int, ...], integer_enums_sent: bool
) -> None:
    request_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={
            "tools": [_ten_digit_integer_enum_tool(f"tool_{i}", count) for i, count in enumerate(value_counts)]
        },
        optional_params={},
        model="gemini-3.8-flash",
        drop_params=False,
    )

    sent_levels: Final = [
        declaration["parameters"]["properties"]["level"]
        for declaration in request_params["tools"][0]["function_declarations"]
    ]
    assert sent_levels == [
        (
            {"type": "integer", "enum": [str(10**9 + n) for n in range(count)]}
            if integer_enums_sent
            else {"type": "integer"}
        )
        for count in value_counts
    ]


def test_gemini_tool_mapping_counts_string_enums_toward_the_enum_budget() -> None:
    names: Final = [f"name{n:06d}" for n in range(GEMINI_MAX_ENUM_BYTES // 10)]
    tool: Final = {
        "type": "function",
        "function": {
            "name": "set_priority",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "enum": names},
                    "level": {"type": "integer", "enum": [1, 2, 5]},
                },
            },
        },
    }

    request_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"tools": [tool]}, optional_params={}, model="gemini-3.8-flash", drop_params=False
    )

    sent_properties: Final = request_params["tools"][0]["function_declarations"][0]["parameters"]["properties"]
    assert sent_properties["level"] == {"type": "integer"}
    assert sent_properties["name"]["enum"] == names


@pytest.mark.parametrize(
    ("value_count", "expected_level"),
    [
        (
            _TEN_DIGIT_VALUES_IN_BUDGET,
            {"type": "integer", "enum": [str(10**9 + n) for n in range(_TEN_DIGIT_VALUES_IN_BUDGET)]},
        ),
        (_TEN_DIGIT_VALUES_IN_BUDGET + 1, {"type": "integer"}),
    ],
)
def test_gemini_response_schema_drops_integer_enums_past_the_enum_budget(
    value_count: int, expected_level: dict[str, object]
) -> None:
    response_format: Final = {
        "type": "json_schema",
        "json_schema": {
            "name": "task",
            "schema": {
                "type": "object",
                "properties": {"level": {"type": "integer", "enum": [10**9 + n for n in range(value_count)]}},
            },
        },
    }

    request_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"response_format": response_format},
        optional_params={},
        model="gemini-flash-latest",
        drop_params=False,
    )

    assert request_params["response_schema"]["properties"]["level"] == expected_level


def test_vertex_ai_transform_parts():
    """
    Test the _transform_parts method for converting Vertex AI function calls
    to OpenAI-compatible tool calls and function calls.

    Tests both:
    1. Multiple tool calls within a single message
    2. Multiple tool calls across different messages (cumulative indexing)
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )
    from litellm.types.llms.vertex_ai import HttpxPartType

    # Test case 1: Function call mode (is_function_call=True)
    parts_with_function = [
        HttpxPartType(
            functionCall={
                "name": "get_current_weather",
                "args": {"location": "Boston", "unit": "celsius"},
            }
        ),
        HttpxPartType(text="Some text content"),
    ]

    function, tools, updated_idx = VertexGeminiConfig._transform_parts(
        parts=parts_with_function, cumulative_tool_call_idx=0, is_function_call=True
    )

    # Should return function, no tools, and incremented index
    assert function is not None
    assert function["name"] == "get_current_weather"
    assert function["arguments"] == '{"location": "Boston", "unit": "celsius"}'
    assert tools is None
    assert updated_idx == 1  # Should be incremented from 0 to 1

    # Test case 2: Tool call mode (is_function_call=False) - Single message with multiple tool calls
    parts_with_multiple_functions = [
        HttpxPartType(functionCall={"name": "get_current_weather", "args": {"location": "Boston"}}),
        HttpxPartType(
            functionCall={
                "name": "get_forecast",
                "args": {"location": "New York", "days": 3},
            }
        ),
        HttpxPartType(text="Some text content"),
    ]

    function, tools, updated_idx = VertexGeminiConfig._transform_parts(
        parts=parts_with_multiple_functions,
        cumulative_tool_call_idx=0,
        is_function_call=False,
    )

    # Should return multiple tools with correct indices
    assert function is None
    assert tools is not None
    assert len(tools) == 2
    assert tools[0]["function"]["name"] == "get_current_weather"
    assert tools[0]["index"] == 0  # First tool call should have index 0
    assert tools[1]["function"]["name"] == "get_forecast"
    assert tools[1]["index"] == 1  # Second tool call should have index 1
    assert tools[1]["function"]["arguments"] == '{"location": "New York", "days": 3}'
    assert updated_idx == 2  # Should be incremented from 0 to 2 (two function calls)

    # Test case 3: Simulating multiple messages - cumulative indexing across messages
    # First message with 2 tool calls (starting from index 0)
    first_message_parts = [
        HttpxPartType(functionCall={"name": "get_weather", "args": {"location": "Boston"}}),
        HttpxPartType(functionCall={"name": "get_time", "args": {"timezone": "EST"}}),
    ]

    function, tools, updated_idx = VertexGeminiConfig._transform_parts(
        parts=first_message_parts, cumulative_tool_call_idx=0, is_function_call=False
    )

    assert function is None
    assert tools is not None
    assert len(tools) == 2
    assert tools[0]["index"] == 0
    assert tools[1]["index"] == 1
    assert updated_idx == 2

    # Second message with 1 tool call (continuing from previous index)
    second_message_parts = [
        HttpxPartType(functionCall={"name": "send_email", "args": {"to": "user@example.com"}}),
    ]

    function, tools, updated_idx = VertexGeminiConfig._transform_parts(
        parts=second_message_parts,
        cumulative_tool_call_idx=updated_idx,
        is_function_call=False,
    )

    assert function is None
    assert tools is not None
    assert len(tools) == 1
    assert tools[0]["index"] == 2  # Should continue from previous cumulative index
    assert tools[0]["function"]["name"] == "send_email"
    assert updated_idx == 3  # Should be incremented to 3

    # Third message with 2 more tool calls (continuing from previous index)
    third_message_parts = [
        HttpxPartType(functionCall={"name": "create_calendar_event", "args": {"title": "Meeting"}}),
        HttpxPartType(functionCall={"name": "set_reminder", "args": {"time": "10:00"}}),
    ]

    function, tools, final_idx = VertexGeminiConfig._transform_parts(
        parts=third_message_parts,
        cumulative_tool_call_idx=updated_idx,
        is_function_call=False,
    )

    assert function is None
    assert tools is not None
    assert len(tools) == 2
    assert tools[0]["index"] == 3  # Should continue from previous cumulative index
    assert tools[1]["index"] == 4  # Should be incremented
    assert tools[0]["function"]["name"] == "create_calendar_event"
    assert tools[1]["function"]["name"] == "set_reminder"
    assert final_idx == 5  # Should be incremented to 5

    # Test case 4: No function calls
    parts_without_functions = [
        HttpxPartType(text="Just some text content"),
        HttpxPartType(text="More text"),
    ]

    function, tools, updated_idx = VertexGeminiConfig._transform_parts(
        parts=parts_without_functions,
        cumulative_tool_call_idx=5,
        is_function_call=False,
    )

    # Should return nothing and preserve the cumulative index
    assert function is None
    assert tools is None
    assert updated_idx == 5  # Index should remain unchanged when no function calls

    # Test case 5: Empty parts list
    function, tools, updated_idx = VertexGeminiConfig._transform_parts(
        parts=[], cumulative_tool_call_idx=10, is_function_call=False
    )

    # Should return nothing and preserve the cumulative index
    assert function is None
    assert tools is None
    assert updated_idx == 10  # Index should remain unchanged

    # Test case 6: Function call with empty args
    parts_with_empty_args = [HttpxPartType(functionCall={"name": "simple_function", "args": {}})]

    function, tools, updated_idx = VertexGeminiConfig._transform_parts(
        parts=parts_with_empty_args, cumulative_tool_call_idx=0, is_function_call=True
    )

    # Should handle empty args correctly
    assert function is not None
    assert function["name"] == "simple_function"
    assert function["arguments"] == "{}"
    assert tools is None
    assert updated_idx == 1

    # Test case 7: Mixed content with function calls - ensuring tool call IDs are unique
    mixed_parts = [
        HttpxPartType(text="Before function call"),
        HttpxPartType(functionCall={"name": "function_a", "args": {"param": "value_a"}}),
        HttpxPartType(text="Between function calls"),
        HttpxPartType(functionCall={"name": "function_b", "args": {"param": "value_b"}}),
        HttpxPartType(text="After function calls"),
    ]

    function, tools, updated_idx = VertexGeminiConfig._transform_parts(
        parts=mixed_parts, cumulative_tool_call_idx=100, is_function_call=False
    )

    assert function is None
    assert tools is not None
    assert len(tools) == 2
    assert tools[0]["index"] == 100
    assert tools[1]["index"] == 101
    # Verify that tool call IDs are unique
    assert tools[0]["id"] != tools[1]["id"]
    assert tools[0]["id"].startswith("call_")
    assert tools[1]["id"].startswith("call_")
    assert updated_idx == 102


def test_vertex_ai_usage_metadata_missing_token_count():
    """Test that missing tokenCount in responseTokensDetails defaults to 0"""

    v = VertexGeminiConfig()
    usage_metadata = {
        "promptTokenCount": 57,
        "responseTokenCount": 74,
        "totalTokenCount": 131,
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 57}],
        "responseTokensDetails": [
            {"modality": "TEXT"},  # Missing tokenCount
            {"modality": "AUDIO"},  # Missing tokenCount
        ],
    }
    usage_metadata = UsageMetadata(**usage_metadata)
    result = v.calculate_usage(completion_response={"usageMetadata": usage_metadata})

    # Should not crash and should default missing tokenCount to 0
    assert result.prompt_tokens == 57
    assert result.completion_tokens == 74
    assert result.total_tokens == 131
    assert result.completion_tokens_details.text_tokens == 0  # Default value for missing tokenCount
    assert result.completion_tokens_details.audio_tokens == 0  # Default value for missing tokenCount


def test_vertex_ai_process_candidates_with_grounding_metadata():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    v = VertexGeminiConfig()
    result = v.process_candidates(
        _candidates=[
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "text": " rain during the day and a 20% chance at night. The temperature will be between 56°F (13°C) and 62°F (17°C)."
                        }
                    ],
                },
                "finishReason": "STOP",
                "groundingMetadata": {
                    "webSearchQueries": ["weather San Francisco today"],
                    "searchEntryPoint": {
                        "renderedContent": '<style>\n.container {\n  align-items: center;\n  border-radius: 8px;\n  display: flex;\n  font-family: Google Sans, Roboto, sans-serif;\n  font-size: 14px;\n  line-height: 20px;\n  padding: 8px 12px;\n}\n.chip {\n  display: inline-block;\n  border: solid 1px;\n  border-radius: 16px;\n  min-width: 14px;\n  padding: 5px 16px;\n  text-align: center;\n  user-select: none;\n  margin: 0 8px;\n  -webkit-tap-highlight-color: transparent;\n}\n.carousel {\n  overflow: auto;\n  scrollbar-width: none;\n  white-space: nowrap;\n  margin-right: -12px;\n}\n.headline {\n  display: flex;\n  margin-right: 4px;\n}\n.gradient-container {\n  position: relative;\n}\n.gradient {\n  position: absolute;\n  transform: translate(3px, -9px);\n  height: 36px;\n  width: 9px;\n}\n@media (prefers-color-scheme: light) {\n  .container {\n    background-color: #fafafa;\n    box-shadow: 0 0 0 1px #0000000f;\n  }\n  .headline-label {\n    color: #1f1f1f;\n  }\n  .chip {\n    background-color: #ffffff;\n    border-color: #d2d2d2;\n    color: #5e5e5e;\n    text-decoration: none;\n  }\n  .chip:hover {\n    background-color: #f2f2f2;\n  }\n  .chip:focus {\n    background-color: #f2f2f2;\n  }\n  .chip:active {\n    background-color: #d8d8d8;\n    border-color: #b6b6b6;\n  }\n  .logo-dark {\n    display: none;\n  }\n  .gradient {\n    background: linear-gradient(90deg, #fafafa 15%, #fafafa00 100%);\n  }\n}\n@media (prefers-color-scheme: dark) {\n  .container {\n    background-color: #1f1f1f;\n    box-shadow: 0 0 0 1px #ffffff26;\n  }\n  .headline-label {\n    color: #fff;\n  }\n  .chip {\n    background-color: #2c2c2c;\n    border-color: #3c4043;\n    color: #fff;\n    text-decoration: none;\n  }\n  .chip:hover {\n    background-color: #353536;\n  }\n  .chip:focus {\n    background-color: #353536;\n  }\n  .chip:active {\n    background-color: #464849;\n    border-color: #53575b;\n  }\n  .logo-light {\n    display: none;\n  }\n  .gradient {\n    background: linear-gradient(90deg, #1f1f1f 15%, #1f1f1f00 100%);\n  }\n}\n</style>\n<div class="container">\n  <div class="headline">\n    <svg class="logo-light" width="18" height="18" viewBox="9 9 35 35" fill="none" xmlns="http://www.w3.org/2000/svg">\n      <path fill-rule="evenodd" clip-rule="evenodd" d="M42.8622 27.0064C42.8622 25.7839 42.7525 24.6084 42.5487 23.4799H26.3109V30.1568H35.5897C35.1821 32.3041 33.9596 34.1222 32.1258 35.3448V39.6864H37.7213C40.9814 36.677 42.8622 32.2571 42.8622 27.0064V27.0064Z" fill="#4285F4"/>\n      <path fill-rule="evenodd" clip-rule="evenodd" d="M26.3109 43.8555C30.9659 43.8555 34.8687 42.3195 37.7213 39.6863L32.1258 35.3447C30.5898 36.3792 28.6306 37.0061 26.3109 37.0061C21.8282 37.0061 18.0195 33.9811 16.6559 29.906H10.9194V34.3573C13.7563 39.9841 19.5712 43.8555 26.3109 43.8555V43.8555Z" fill="#34A853"/>\n      <path fill-rule="evenodd" clip-rule="evenodd" d="M16.6559 29.8904C16.3111 28.8559 16.1074 27.7588 16.1074 26.6146C16.1074 25.4704 16.3111 24.3733 16.6559 23.3388V18.8875H10.9194C9.74388 21.2072 9.06992 23.8247 9.06992 26.6146C9.06992 29.4045 9.74388 32.022 10.9194 34.3417L15.3864 30.8621L16.6559 29.8904V29.8904Z" fill="#FBBC05"/>\n      <path fill-rule="evenodd" clip-rule="evenodd" d="M26.3109 16.2386C28.85 16.2386 31.107 17.1164 32.9095 18.8091L37.8466 13.8719C34.853 11.082 30.9659 9.3736 26.3109 9.3736C19.5712 9.3736 13.7563 13.245 10.9194 18.8875L16.6559 23.3388C18.0195 19.2636 21.8282 16.2386 26.3109 16.2386V16.2386Z" fill="#EA4335"/>\n    </svg>\n    <svg class="logo-dark" width="18" height="18" viewBox="0 0 48 48" xmlns="http://www.w3.org/2000/svg">\n      <circle cx="24" cy="23" fill="#FFF" r="22"/>\n      <path d="M33.76 34.26c2.75-2.56 4.49-6.37 4.49-11.26 0-.89-.08-1.84-.29-3H24.01v5.99h8.03c-.4 2.02-1.5 3.56-3.07 4.56v.75l3.91 2.97h.88z" fill="#4285F4"/>\n      <path d="M15.58 25.77A8.845 8.845 0 0 0 24 31.86c1.92 0 3.62-.46 4.97-1.31l4.79 3.71C31.14 36.7 27.65 38 24 38c-5.93 0-11.01-3.4-13.45-8.36l.17-1.01 4.06-2.85h.8z" fill="#34A853"/>\n      <path d="M15.59 20.21a8.864 8.864 0 0 0 0 5.58l-5.03 3.86c-.98-2-1.53-4.25-1.53-6.64 0-2.39.55-4.64 1.53-6.64l1-.22 3.81 2.98.22 1.08z" fill="#FBBC05"/>\n      <path d="M24 14.14c2.11 0 4.02.75 5.52 1.98l4.36-4.36C31.22 9.43 27.81 8 24 8c-5.93 0-11.01 3.4-13.45 8.36l5.03 3.85A8.86 8.86 0 0 1 24 14.14z" fill="#EA4335"/>\n    </svg>\n    <div class="gradient-container"><div class="gradient"></div></div>\n  </div>\n  <div class="carousel">\n    <a class="chip" href="https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGP8AFqMh5rK5GIcrn7IPR_roruBYkwl9apbI0dvDTV_9j_phIsditU7pvQPOy8mLpi6OEE_HuEGRG7LCpVT1-X4fCFmuyQwy_iyVtgZ5KgAZOW4SA1bjxDefc91H9Y8_1ehEXg02lXvwHk1CfcrrJETI2ErIqn-WGqsYpwysNLPKj_KWPzetU14WOAu5vnVIeaqwRVRTHESUahHtW1NA==">weather San Francisco today</a>\n  </div>\n</div>\n'
                    },
                    "groundingChunks": [
                        {
                            "web": {
                                "uri": "https://www.google.com/search?q=weather+in+San Francisco,+CA",
                                "title": "Weather information for locality: San Francisco, administrative_area: CA",
                                "domain": "google.com",
                            }
                        }
                    ],
                    "groundingSupports": [
                        {
                            "segment": {
                                "endIndex": 90,
                                "text": "The weather in San Francisco, California today, Wednesday, July 16, 2025, is mostly cloudy",
                            },
                            "groundingChunkIndices": [0],
                            "confidenceScores": [0.6749268],
                        },
                        {
                            "segment": {
                                "startIndex": 92,
                                "endIndex": 157,
                                "text": "The temperature is 61°F (16°C), but it feels like 58°F (15°C)",
                            },
                            "groundingChunkIndices": [0],
                            "confidenceScores": [0.96708393],
                        },
                        {
                            "segment": {
                                "startIndex": 159,
                                "endIndex": 219,
                                "text": "The humidity is around 77%, and there is a 0% chance of rain",
                            },
                            "groundingChunkIndices": [0],
                            "confidenceScores": [0.8192763],
                        },
                        {
                            "segment": {
                                "startIndex": 221,
                                "endIndex": 360,
                                "text": "The forecast for today is cloudy during the day and light rain at night, with a 10% chance of rain during the day and a 20% chance at night",
                            },
                            "groundingChunkIndices": [0],
                            "confidenceScores": [0.875334],
                        },
                        {
                            "segment": {
                                "startIndex": 362,
                                "endIndex": 425,
                                "text": "The temperature will be between 56°F (13°C) and 62°F (17°C)",
                            },
                            "groundingChunkIndices": [0],
                            "confidenceScores": [0.8203865],
                        },
                    ],
                    "retrievalMetadata": {},
                },
            }
        ],
        model_response=ModelResponse(),
        standard_optional_params={},
    )

    print(result)
    assert isinstance(result[0], list)
    assert len(result[0]) == 1


def test_set_stream_metadata_mirrors_non_streaming_safety_field_names():
    safety_ratings = [[{"category": "HARM_CATEGORY_HATE_SPEECH", "probability": "NEGLIGIBLE"}]]

    model_response = ModelResponse()
    VertexGeminiConfig.set_stream_metadata_on_response(
        model_response=model_response,
        grounding_metadata=[],
        url_context_metadata=[],
        safety_ratings=safety_ratings,
        citation_metadata=[],
    )

    assert getattr(model_response, "vertex_ai_safety_ratings") == safety_ratings
    assert getattr(model_response, "vertex_ai_safety_results") == safety_ratings
    assert model_response._hidden_params["vertex_ai_safety_ratings"] == safety_ratings
    assert model_response._hidden_params["vertex_ai_safety_results"] == safety_ratings


def test_vertex_ai_tool_call_id_format():
    """
    Test that tool call IDs have the correct format and length.

    The ID should be in format 'call_' + 28 hex characters (total 33 characters).
    This test verifies the fix for keeping the code line under 40 characters.
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )
    from litellm.types.llms.vertex_ai import HttpxPartType

    # Create parts with function calls
    parts_with_functions = [
        HttpxPartType(
            functionCall={
                "name": "get_weather",
                "args": {"location": "San Francisco", "unit": "celsius"},
            }
        ),
        HttpxPartType(functionCall={"name": "get_time", "args": {"timezone": "PST"}}),
    ]

    function, tools, updated_idx = VertexGeminiConfig._transform_parts(
        parts=parts_with_functions, cumulative_tool_call_idx=0, is_function_call=False
    )

    # Verify tools were created
    assert function is None
    assert tools is not None
    assert len(tools) == 2

    # Test ID format for both tool calls
    for tool in tools:
        tool_id = tool["id"]

        # Should start with 'call_'
        assert tool_id.startswith("call_"), f"ID should start with 'call_', got: {tool_id}"

        # Should have exactly 33 total characters (call_ + 28 hex chars)
        assert len(tool_id) == 33, f"ID should be 33 characters long, got {len(tool_id)}: {tool_id}"

        # The part after 'call_' should be 28 hex characters
        hex_part = tool_id[5:]  # Remove 'call_' prefix
        assert len(hex_part) == 28, f"Hex part should be 28 characters, got {len(hex_part)}: {hex_part}"

        # Should only contain valid hex characters
        assert re.match(r"^[0-9a-f]{28}$", hex_part), f"Should contain only lowercase hex chars, got: {hex_part}"

    # Verify IDs are unique
    assert tools[0]["id"] != tools[1]["id"], "Tool call IDs should be unique"

    # Test with multiple generations to ensure uniqueness
    ids_generated = set()
    for _ in range(10):
        _, test_tools, _ = VertexGeminiConfig._transform_parts(
            parts=[HttpxPartType(functionCall={"name": "test", "args": {}})],
            cumulative_tool_call_idx=0,
            is_function_call=False,
        )
        if test_tools:
            ids_generated.add(test_tools[0]["id"])

    # All generated IDs should be unique
    assert len(ids_generated) == 10, f"All 10 IDs should be unique, got {len(ids_generated)} unique IDs"


def test_vertex_ai_map_google_maps_tool_simple():
    """
    Test googleMaps tool transformation without location data.

    Input:
        value=[{"googleMaps": {"enableWidget": "ENABLE_WIDGET"}}]
        optional_params={}

    Expected Output:
        tools=[{"googleMaps": {"enableWidget": "ENABLE_WIDGET"}}]
        optional_params={} (unchanged)
    """
    v = VertexGeminiConfig()
    optional_params = {}

    tools = v.map_function(
        value=[{"googleMaps": {"enableWidget": "ENABLE_WIDGET"}}],
        optional_params=optional_params,
    )

    assert len(tools) == 1
    assert "googleMaps" in tools[0]
    assert tools[0]["googleMaps"]["enableWidget"] == "ENABLE_WIDGET"
    assert "toolConfig" not in optional_params


def test_vertex_ai_map_google_maps_tool_with_location():
    """
    Test googleMaps tool transformation with location data.
    Verifies latitude/longitude/languageCode are extracted to toolConfig.retrievalConfig.

    Input:
        value=[{
            "googleMaps": {
                "enableWidget": "ENABLE_WIDGET",
                "latitude": 37.7749,
                "longitude": -122.4194,
                "languageCode": "en_US"
            }
        }]
        optional_params={}

    Expected Output:
        tools=[{
            "googleMaps": {"enableWidget": "ENABLE_WIDGET"}
        }]
        optional_params={
            "toolConfig": {
                "retrievalConfig": {
                    "latLng": {
                        "latitude": 37.7749,
                        "longitude": -122.4194
                    },
                    "languageCode": "en_US"
                }
            }
        }
    """
    v = VertexGeminiConfig()
    optional_params = {}

    tools = v.map_function(
        value=[
            {
                "googleMaps": {
                    "enableWidget": "ENABLE_WIDGET",
                    "latitude": 37.7749,
                    "longitude": -122.4194,
                    "languageCode": "en_US",
                }
            }
        ],
        optional_params=optional_params,
    )

    assert len(tools) == 1
    assert "googleMaps" in tools[0]

    google_maps_tool = tools[0]["googleMaps"]
    assert google_maps_tool["enableWidget"] == "ENABLE_WIDGET"
    assert "latitude" not in google_maps_tool
    assert "longitude" not in google_maps_tool
    assert "languageCode" not in google_maps_tool

    assert "toolConfig" in optional_params
    assert "retrievalConfig" in optional_params["toolConfig"]

    retrieval_config = optional_params["toolConfig"]["retrievalConfig"]
    assert retrieval_config["latLng"]["latitude"] == 37.7749
    assert retrieval_config["latLng"]["longitude"] == -122.4194
    assert retrieval_config["languageCode"] == "en_US"


def test_vertex_ai_penalty_parameters_validation():
    """
    Test that penalty parameters are properly validated for different Gemini models.

    This test ensures that:
    1. Models that don't support penalty parameters (like preview models) filter them out
    2. Models that support penalty parameters include them in the request
    3. Appropriate warnings are logged for unsupported models
    """
    v = VertexGeminiConfig()

    # Test cases: (model_name, should_support_penalty_params)
    test_cases = [
        ("gemini-2.5-pro-preview-06-05", False),  # Preview model - should not support
    ]

    for model, should_support in test_cases:
        # Test _supports_penalty_parameters method
        assert v._supports_penalty_parameters(model) == should_support, (
            f"Model {model} penalty support should be {should_support}"
        )

        # Test get_supported_openai_params method
        supported_params = v.get_supported_openai_params(model)
        has_penalty_params = "frequency_penalty" in supported_params and "presence_penalty" in supported_params
        assert has_penalty_params == should_support, (
            f"Model {model} should {'include' if should_support else 'exclude'} penalty params in supported list"
        )

    # Test parameter mapping for unsupported model
    model = "gemini-2.5-pro-preview-06-05"
    non_default_params = {
        "temperature": 0.7,
        "frequency_penalty": 0.5,
        "presence_penalty": 0.3,
        "max_tokens": 100,
    }

    optional_params = {}
    result = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model=model,
        drop_params=False,
    )

    # Penalty parameters should be filtered out for unsupported models
    assert "frequency_penalty" not in result, "frequency_penalty should be filtered out for unsupported model"
    assert "presence_penalty" not in result, "presence_penalty should be filtered out for unsupported model"

    # Other parameters should still be included
    assert "temperature" in result, "temperature should still be included"
    assert "max_output_tokens" in result, "max_output_tokens should still be included"
    assert result["temperature"] == 0.7
    assert result["max_output_tokens"] == 100


def test_vertex_ai_gemini_3_penalty_parameters_unsupported():
    """
    Test that penalty parameters are not supported for Gemini 3 models.

    This test ensures that:
    1. Gemini 3 models do not support penalty parameters
    2. Penalty parameters are excluded from supported params list for Gemini 3 models
    3. Penalty parameters are filtered out when mapping params for Gemini 3 models
    """
    v = VertexGeminiConfig()

    # Test Gemini 3 models
    gemini_3_models = [
        "gemini-3-pro-preview",
        "vertex_ai/gemini-3-pro-preview",
        "gemini/gemini-3-pro-preview",
    ]

    for model in gemini_3_models:
        # Test _supports_penalty_parameters method
        assert v._supports_penalty_parameters(model) == False, (
            f"Gemini 3 model {model} should not support penalty parameters"
        )

        # Test get_supported_openai_params method
        supported_params = v.get_supported_openai_params(model)
        assert "frequency_penalty" not in supported_params, (
            f"frequency_penalty should not be in supported params for {model}"
        )
        assert "presence_penalty" not in supported_params, (
            f"presence_penalty should not be in supported params for {model}"
        )

        # Test parameter mapping - penalty params should be filtered out
        non_default_params = {
            "temperature": 0.7,
            "frequency_penalty": 0.5,
            "presence_penalty": 0.3,
            "max_tokens": 100,
        }

        optional_params = {}
        result = v.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=False,
        )

        # Penalty parameters should be filtered out for Gemini 3 models
        assert "frequency_penalty" not in result, f"frequency_penalty should be filtered out for Gemini 3 model {model}"
        assert "presence_penalty" not in result, f"presence_penalty should be filtered out for Gemini 3 model {model}"

        # Other parameters should still be included
        assert "temperature" in result, f"temperature should still be included for Gemini 3 model {model}"
        assert "max_output_tokens" in result, f"max_output_tokens should still be included for Gemini 3 model {model}"
        assert result["temperature"] == 0.7
        assert result["max_output_tokens"] == 100

    # Test that non-Gemini 3 models still support penalty parameters (if they're not in the unsupported list)
    non_gemini_3_model = "gemini-2.5-pro"
    assert v._supports_penalty_parameters(non_gemini_3_model) == True, (
        f"Non-Gemini 3 model {non_gemini_3_model} should support penalty parameters"
    )

    supported_params = v.get_supported_openai_params(non_gemini_3_model)
    assert "frequency_penalty" in supported_params, (
        f"frequency_penalty should be in supported params for {non_gemini_3_model}"
    )
    assert "presence_penalty" in supported_params, (
        f"presence_penalty should be in supported params for {non_gemini_3_model}"
    )


def test_vertex_ai_annotation_streaming_events():
    """
    Test that annotation events are properly emitted during streaming for Vertex AI Gemini.

    This test verifies:
    1. Grounding metadata is converted to annotations in streaming chunks
    2. Annotations are included in the delta of streaming chunks
    3. Multiple annotations are handled correctly
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    litellm_logging = MagicMock()

    # Simulate a streaming chunk with grounding metadata (as Gemini sends it)
    chunk_with_annotations = {
        "candidates": [
            {
                "content": {"parts": [{"text": "The weather in San Francisco today is clear."}]},
                "groundingMetadata": {
                    "webSearchQueries": ["weather San Francisco today"],
                    "searchEntryPoint": {"renderedContent": "<div>Search results</div>"},
                    "groundingChunks": [
                        {
                            "web": {
                                "uri": "https://www.google.com/search?q=weather+in+San+Francisco,+CA",
                                "title": "Weather information for San Francisco, CA",
                                "domain": "google.com",
                            }
                        }
                    ],
                    "groundingSupports": [
                        {
                            "segment": {
                                "startIndex": 0,
                                "endIndex": 50,
                                "text": "The weather in San Francisco today is clear.",
                            },
                            "groundingChunkIndices": [0],
                            "confidenceScores": [0.95],
                        }
                    ],
                },
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 15,
            "totalTokenCount": 25,
        },
    }

    # Create iterator and parse chunk
    iterator = ModelResponseIterator(streaming_response=[], sync_stream=True, logging_obj=litellm_logging)
    streaming_chunk = iterator.chunk_parser(chunk_with_annotations)

    # Verify the chunk was parsed correctly
    assert streaming_chunk.choices is not None
    assert len(streaming_chunk.choices) == 1

    # Check that annotations are present in the delta
    delta = streaming_chunk.choices[0].delta
    assert hasattr(delta, "annotations")
    assert delta.annotations is not None
    assert len(delta.annotations) > 0

    # Verify annotation structure
    annotation = delta.annotations[0]
    assert isinstance(annotation, dict)  # ChatCompletionAnnotation is a TypedDict
    assert annotation["type"] == "url_citation"
    assert annotation["url_citation"]["start_index"] == 0
    assert annotation["url_citation"]["end_index"] == 50
    assert "google.com" in annotation["url_citation"]["url"]
    assert "Weather information" in annotation["url_citation"]["title"]


@pytest.mark.asyncio
async def test_vertex_ai_streaming_bad_request_is_not_wrapped():
    class DummyLogging:
        def __init__(self):
            self.model_call_details = {"litellm_params": {}}
            self.optional_params = {}
            self.messages = []
            self.completion_start_time = None
            self.stream_options = None

        def failure_handler(self, *args, **kwargs):
            return None

        async def async_failure_handler(self, *args, **kwargs):
            return None

        async def dispatch_failure_handlers(self, *args, **kwargs):
            return None

        async def dispatch_attempt_failure_handlers(self, exception: Exception, traceback_exception: str) -> None:
            return None

        def attempt_scoped_copy(self) -> "DummyLogging":
            return self

    async def failing_make_call(client=None, **kwargs):
        raise VertexAIError(status_code=400, message="bad input", headers={})

    stream = CustomStreamWrapper(
        completion_stream=None,
        make_call=failing_make_call,
        model="gemini-3-pro-preview",
        logging_obj=DummyLogging(),
        custom_llm_provider="vertex_ai_beta",
    )

    with pytest.raises(litellm.BadRequestError) as exc_info:
        await stream.__anext__()

    assert getattr(exc_info.value, "status_code", None) == 400


def test_vertex_ai_annotation_conversion():
    """
    Test the conversion of Vertex AI grounding metadata to OpenAI annotations.

    This test verifies the _convert_grounding_metadata_to_annotations method
    correctly transforms grounding metadata into the expected format.
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    # Sample grounding metadata as returned by Vertex AI
    grounding_metadata = {
        "webSearchQueries": ["weather San Francisco", "current time San Francisco"],
        "searchEntryPoint": {"renderedContent": "<div>Search interface</div>"},
        "groundingChunks": [
            {
                "web": {
                    "uri": "https://www.google.com/search?q=weather+in+San+Francisco,+CA",
                    "title": "Weather information for San Francisco, CA",
                    "domain": "google.com",
                }
            },
            {
                "web": {
                    "uri": "https://www.google.com/search?q=time+in+San+Francisco,+CA",
                    "title": "Current time in San Francisco, CA",
                    "domain": "google.com",
                }
            },
        ],
        "groundingSupports": [
            {
                "segment": {
                    "startIndex": 0,
                    "endIndex": 30,
                    "text": "The weather in San Francisco",
                },
                "groundingChunkIndices": [0],
                "confidenceScores": [0.95],
            },
            {
                "segment": {
                    "startIndex": 32,
                    "endIndex": 60,
                    "text": "is currently 72°F",
                },
                "groundingChunkIndices": [0],
                "confidenceScores": [0.88],
            },
            {
                "segment": {
                    "startIndex": 62,
                    "endIndex": 85,
                    "text": "and the time is 2:30 PM",
                },
                "groundingChunkIndices": [1],
                "confidenceScores": [0.92],
            },
        ],
    }

    # Convert grounding metadata to annotations
    content_text = "The weather in San Francisco is currently 72°F and the time is 2:30 PM"
    annotations = VertexGeminiConfig._convert_grounding_metadata_to_annotations([grounding_metadata], content_text)

    # Verify annotations were created
    assert len(annotations) == 3  # One for each grounding support

    # Check first annotation (weather)
    weather_annotation = annotations[0]
    assert weather_annotation["type"] == "url_citation"
    assert weather_annotation["url_citation"]["start_index"] == 0
    assert weather_annotation["url_citation"]["end_index"] == 30
    assert "google.com" in weather_annotation["url_citation"]["url"]
    assert "Weather information" in weather_annotation["url_citation"]["title"]

    # Check second annotation (weather continuation)
    weather_cont_annotation = annotations[1]
    assert weather_cont_annotation["type"] == "url_citation"
    assert weather_cont_annotation["url_citation"]["start_index"] == 32
    assert weather_cont_annotation["url_citation"]["end_index"] == 59
    assert "google.com" in weather_cont_annotation["url_citation"]["url"]
    assert "Weather information" in weather_cont_annotation["url_citation"]["title"]

    # Check third annotation (time)
    time_annotation = annotations[2]
    assert time_annotation["type"] == "url_citation"
    assert time_annotation["url_citation"]["start_index"] == 61
    assert time_annotation["url_citation"]["end_index"] == 84
    assert "google.com" in time_annotation["url_citation"]["url"]
    assert "Current time" in time_annotation["url_citation"]["title"]


@pytest.mark.parametrize(
    "indices, expected_indices",
    [([2, 0], [2, 0]), ([1, 99, -1, 2, 0], [2, 0]), ([0], [0]), ([], []), ([1, 99], [])],
    ids=["multiple-sources", "non-web-first", "single-source", "empty", "no-web"],
)
def test_grounding_annotations_preserve_all_web_sources(indices: list[int], expected_indices: list[int]) -> None:
    chunks: Final = [
        {"web": {"uri": "https://example.com/first", "title": "First"}},
        {"retrievedContext": {"uri": "gs://documents/source"}},
        {"web": {"uri": "https://example.com/second", "title": "Second"}},
    ]
    metadata: Final = {
        "groundingChunks": chunks,
        "groundingSupports": [{"segment": {"startIndex": 4, "endIndex": 11}, "groundingChunkIndices": indices}],
    }
    annotations: Final = VertexGeminiConfig._convert_grounding_metadata_to_annotations([metadata], "The passage")
    expected: Final = [
        {
            "type": "url_citation",
            "url_citation": {
                "start_index": 4,
                "end_index": 11,
                "url": chunks[index]["web"]["uri"],
                "title": chunks[index]["web"]["title"],
            },
        }
        for index in expected_indices
    ]
    assert json.dumps(annotations) == json.dumps(expected)


def test_vertex_ai_annotation_empty_grounding_metadata():
    """
    Test handling of empty or missing grounding metadata.

    This test ensures the annotation conversion handles edge cases gracefully.
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    # Test with empty grounding metadata
    empty_metadata = {}
    annotations = VertexGeminiConfig._convert_grounding_metadata_to_annotations([empty_metadata], "test content")
    assert len(annotations) == 0

    # Test with missing groundingSupports
    metadata_no_supports = {
        "webSearchQueries": ["test query"],
        "groundingChunks": [{"web": {"uri": "https://example.com", "title": "Test"}}],
    }
    annotations = VertexGeminiConfig._convert_grounding_metadata_to_annotations([metadata_no_supports], "test content")
    assert len(annotations) == 0

    # Test with empty groundingSupports
    metadata_empty_supports = {
        "webSearchQueries": ["test query"],
        "groundingChunks": [{"web": {"uri": "https://example.com", "title": "Test"}}],
        "groundingSupports": [],
    }
    annotations = VertexGeminiConfig._convert_grounding_metadata_to_annotations(
        [metadata_empty_supports], "test content"
    )
    assert len(annotations) == 0


# ==================== Gemini 3 Pro Preview Tests ====================


def test_is_gemini_3_or_newer():
    """Test the _is_gemini_3_or_newer method for version detection"""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    # Gemini 3+ models
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini-3-pro-preview") == True
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini-3-flash") == True
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini-3-pro") == True
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini-3.1-pro-preview") == True
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini-test-id-bla") == True
    assert VertexGeminiConfig.is_gemini_3_or_newer("test-id-bla") == True
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini-flash-latest") == True
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini-flash-lite-latest") == True
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini-pro-latest") == True
    assert VertexGeminiConfig.is_gemini_3_or_newer("vertex_ai/gemini-3-pro-preview") == True
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini/gemini-3-pro-preview") == True

    # Gemini 2.5 and older models
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini-2.5-pro") == False
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini-2.5-flash") == False
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini-2.0-flash") == False
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini-1.5-pro") == False
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini-pro") == False
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini-flash") == False

    assert VertexGeminiConfig.is_gemini_3_or_newer("4965075652664360960") == False
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini/4965075652664360960") == False
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini/ft-uuid") == False
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemma-3-27b-it") == False
    assert VertexGeminiConfig.is_gemini_3_or_newer("gemini/gemma-3-27b-it") == False

    # Edge cases
    assert VertexGeminiConfig.is_gemini_3_or_newer("") == False


@pytest.mark.parametrize(
    "model",
    [
        "gemini-3.1-pro-preview",
        "gemini-3-flash",
        "gemini-test-id-bla",
        "test-id-bla",
    ],
)
def test_gemini_3_reasoning_effort_maps_to_thinking_level(model: str):
    """Test that reasoning_effort maps to thinkingLevel and no temperature is injected"""
    from litellm.llms.gemini.chat.transformation import GoogleAIStudioGeminiConfig
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    vertex_cfg = VertexGeminiConfig()
    studio_cfg = GoogleAIStudioGeminiConfig()

    for cfg in (vertex_cfg, studio_cfg):
        supported = cfg.get_supported_openai_params(model)
        assert "reasoning_effort" in supported
        assert "thinking" in supported

    for effort in ("low", "medium", "high"):
        mapped = vertex_cfg.map_openai_params(
            non_default_params={"reasoning_effort": effort},
            optional_params={},
            model=model,
            drop_params=False,
        )
        assert mapped["thinkingConfig"] == {
            "thinkingLevel": effort,
            "includeThoughts": True,
        }
        assert "temperature" not in mapped
        assert "thinkingBudget" not in mapped["thinkingConfig"]


@pytest.mark.parametrize(
    "model",
    ["4965075652664360960", "gemini/4965075652664360960", "gemini/ft-uuid", "gemma-3-27b-it"],
)
def test_fine_tuned_endpoint_and_gemma_get_no_gemini_3_default_temperature(model: str):
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    mapped = VertexGeminiConfig().map_openai_params(
        non_default_params={"max_tokens": 10},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert mapped["max_output_tokens"] == 10
    assert "temperature" not in mapped


def _tool_call_messages(tool_call_id: str):
    return [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": tool_call_id,
                    "type": "function",
                    "function": {
                        "name": "read",
                        "arguments": '{"filePath": "/tmp"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": "ok",
        },
    ]


def _collect_function_call_ids(contents):
    function_call_ids = []
    function_response_ids = []
    for content in contents:
        for part in content.get("parts", []):
            fc = part.get("function_call")
            if fc is not None:
                function_call_ids.append(fc.get("id"))
            fr = part.get("function_response")
            if fr is not None:
                function_response_ids.append(fr.get("id"))
    return function_call_ids, function_response_ids


def test_forward_gemini_function_call_id_is_gated_on_model_version_only():
    """Gemini 3+ takes `id` on Vertex AI and Google AI Studio alike; older models reject it."""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    assert VertexGeminiConfig.forward_gemini_function_call_id("gemini-3.5-flash") is True
    assert VertexGeminiConfig.forward_gemini_function_call_id("gemini-3-pro") is True
    assert VertexGeminiConfig.forward_gemini_function_call_id("gemini-2.5-flash") is False
    assert VertexGeminiConfig.forward_gemini_function_call_id("gemini-2.0-flash") is False


@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "vertex_ai_beta", "gemini"])
def test_gemini_35_tool_calls_include_function_call_id(custom_llm_provider):
    """Vertex AI accepts `id` on Gemini 3+, so it must be sent there and not just on AI Studio.

    Both parts are asserted together: Vertex pairs a result to its call by id, so emitting one
    side without the other would break strict tool-call matching.
    """
    from litellm.llms.vertex_ai.gemini.transformation import (
        gemini_convert_messages_with_history,
    )

    tool_call_id = "call_50e7e0fe0989464a89f188eda443"
    contents = gemini_convert_messages_with_history(
        messages=_tool_call_messages(tool_call_id),
        model="gemini-3.5-flash",
        custom_llm_provider=custom_llm_provider,
    )

    assert _collect_function_call_ids(contents) == ([tool_call_id], [tool_call_id])


@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "gemini"])
def test_gemini_25_tool_calls_omit_function_call_id(custom_llm_provider):
    """Regression: models older than Gemini 3 reject `id`, so the key must be absent entirely."""
    from litellm.llms.vertex_ai.gemini.transformation import (
        gemini_convert_messages_with_history,
    )

    contents = gemini_convert_messages_with_history(
        messages=_tool_call_messages("call_50e7e0fe0989464a89f188eda443"),
        model="gemini-2.5-flash",
        custom_llm_provider=custom_llm_provider,
    )

    for content in contents:
        for part in content.get("parts", []):
            fc = part.get("function_call")
            if fc is not None:
                assert "id" not in fc, f"gemini-2.5 payload must not include id: {fc}"
            fr = part.get("function_response")
            if fr is not None:
                assert "id" not in fr, f"gemini-2.5 payload must not include id: {fr}"


def test_vertex_ai_forwarded_function_call_id_strips_thought_signature_suffix():
    """The thought signature rides along on the OpenAI id but must not reach Vertex.

    Vertex now sees this code path for the first time, so the suffix has to be stripped here too.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        THOUGHT_SIGNATURE_SEPARATOR,
    )
    from litellm.llms.vertex_ai.gemini.transformation import (
        gemini_convert_messages_with_history,
    )

    bare_id = "call_50e7e0fe0989464a89f188eda443"
    contents = gemini_convert_messages_with_history(
        messages=_tool_call_messages(f"{bare_id}{THOUGHT_SIGNATURE_SEPARATOR}sig123"),
        model="gemini-3.5-flash",
        custom_llm_provider="vertex_ai",
    )

    _, function_response_ids = _collect_function_call_ids(contents)
    assert function_response_ids == [bare_id]


@pytest.mark.parametrize("model", ["gemini-3.5-flash", "gemini-2.5-flash"])
def test_tool_response_without_matching_tool_call_is_rejected(model):
    """An unpairable tool result must raise, not ship a functionResponse with no matching call."""
    from litellm.llms.vertex_ai.gemini.transformation import (
        gemini_convert_messages_with_history,
    )

    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_50e7e0fe0989464a89f188eda443",
                    "type": "function",
                    "function": {
                        "name": "read",
                        "arguments": '{"filePath": "/tmp"}',
                    },
                }
            ],
        },
        {"role": "tool", "content": "ok"},
    ]

    with pytest.raises(Exception, match="Missing corresponding tool call"):
        gemini_convert_messages_with_history(
            messages=messages,
            model=model,
            custom_llm_provider="vertex_ai",
        )


def test_reasoning_effort_maps_to_thinking_level_gemini_3():
    """Test that reasoning_effort maps to thinking_level AND includeThoughts for Gemini 3+ models"""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    v = VertexGeminiConfig()
    model = "gemini-3-pro-preview"
    optional_params = {}

    # Test minimal -> low + includeThoughts=True
    non_default_params = {"reasoning_effort": "minimal"}
    result = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model=model,
        drop_params=False,
    )
    assert result["thinkingConfig"]["thinkingLevel"] == "low"
    assert result["thinkingConfig"]["includeThoughts"] is True

    # Test low -> low + includeThoughts=True
    optional_params = {}
    non_default_params = {"reasoning_effort": "low"}
    result = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model=model,
        drop_params=False,
    )
    assert result["thinkingConfig"]["thinkingLevel"] == "low"
    assert result["thinkingConfig"]["includeThoughts"] is True

    # Test medium -> medium + includeThoughts=True
    optional_params = {}
    non_default_params = {"reasoning_effort": "medium"}
    result = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model=model,
        drop_params=False,
    )
    assert result["thinkingConfig"]["thinkingLevel"] == "medium"
    assert result["thinkingConfig"]["includeThoughts"] is True

    # Test high -> high + includeThoughts=True
    optional_params = {}
    non_default_params = {"reasoning_effort": "high"}
    result = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model=model,
        drop_params=False,
    )
    assert result["thinkingConfig"]["thinkingLevel"] == "high"
    assert result["thinkingConfig"]["includeThoughts"] is True

    # Test disable -> low + includeThoughts=False (cannot fully disable in Gemini 3)
    optional_params = {}
    non_default_params = {"reasoning_effort": "disable"}
    result = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model=model,
        drop_params=False,
    )
    assert result["thinkingConfig"]["thinkingLevel"] == "low"
    assert result["thinkingConfig"]["includeThoughts"] is False

    # Test none -> low + includeThoughts=False (cannot fully disable in Gemini 3)
    optional_params = {}
    non_default_params = {"reasoning_effort": "none"}
    result = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model=model,
        drop_params=False,
    )
    assert result["thinkingConfig"]["thinkingLevel"] == "low"
    assert result["thinkingConfig"]["includeThoughts"] is False


@pytest.mark.parametrize(
    "model",
    [
        "gemini-3.7-flash",
        "vertex_ai/gemini-3.8-flash",
        "gemini/gemini-3.8-flash",
    ],
)
@pytest.mark.parametrize(
    ("reasoning_effort", "include_thoughts"),
    [("minimal", True), ("none", False), ("disable", False)],
)
def test_gemini_37_38_flash_floor_minimal_thinking_level(
    local_model_cost_map, model, reasoning_effort, include_thoughts
):
    result = VertexGeminiConfig._map_reasoning_effort_to_thinking_level(reasoning_effort, model)

    assert result["thinkingLevel"] == "low"
    assert result["includeThoughts"] is include_thoughts


@pytest.mark.parametrize(
    ("model", "reasoning_effort", "expected_level", "include_thoughts"),
    [
        ("gemini-3-flash-preview", "minimal", "minimal", True),
        ("gemini-3-flash-preview", "none", "minimal", False),
        ("gemini-3-flash-preview", "disable", "minimal", False),
        ("gemini-3.6-flash", "minimal", "minimal", True),
        ("gemini-3.6-flash", "none", "minimal", False),
        ("gemini-3.6-flash", "disable", "minimal", False),
        ("gemini-3.5-flash", "minimal", "minimal", True),
        ("gemini-3.5-flash", "none", "minimal", False),
        ("gemini-3.5-flash", "disable", "minimal", False),
        ("gemini-3.8-flash", "medium", "medium", True),
    ],
)
def test_gemini_flash_minimal_thinking_support(
    local_model_cost_map, model, reasoning_effort, expected_level, include_thoughts
):
    result = VertexGeminiConfig._map_reasoning_effort_to_thinking_level(reasoning_effort, model)

    assert result["thinkingLevel"] == expected_level
    assert result["includeThoughts"] is include_thoughts


def test_gemini_38_flash_feature_flag_uses_low_thinking_level(local_model_cost_map, monkeypatch):
    monkeypatch.setattr(litellm, "enable_gemini_default_thinking_level_low", True)
    thinking_param = {"type": "enabled", "budget_tokens": 1024}

    result_38 = VertexGeminiConfig._map_thinking_param(thinking_param, model="gemini-3.8-flash")
    result_36 = VertexGeminiConfig._map_thinking_param(thinking_param, model="gemini-3.6-flash")

    assert result_38["thinkingLevel"] == "low"
    assert result_36["thinkingLevel"] == "minimal"


def test_gemini_38_flash_public_reasoning_effort_none_uses_low(local_model_cost_map):
    result = VertexGeminiConfig().map_openai_params(
        non_default_params={"reasoning_effort": "none"},
        optional_params={},
        model="gemini-3.8-flash",
        drop_params=False,
    )

    assert result["thinkingConfig"] == {
        "thinkingLevel": "low",
        "includeThoughts": False,
    }


@pytest.mark.asyncio
async def test_gemini_38_flash_messages_bridge_thinking_disabled_sends_low_thinking_level(local_model_cost_map):
    captured: dict[str, dict] = {}

    def upstream(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "hi"}], "role": "model"}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
            request=request,
        )

    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))

    await anthropic_messages_handler.anthropic_messages(
        max_tokens=16,
        messages=[{"role": "user", "content": "hi"}],
        model="gemini/gemini-3.8-flash",
        custom_llm_provider="gemini",
        thinking={"type": "disabled"},
        api_key="fake-gemini-key",
        client=client,
    )

    assert captured["body"]["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "low",
        "includeThoughts": False,
    }


def test_reasoning_effort_dict_format_gemini_3():
    """
    Test that reasoning_effort works when passed as dict format from OpenAI Agents SDK.

    The OpenAI Agents SDK passes reasoning_effort as {"effort": "high", "summary": "auto"}
    instead of just a string. This test verifies that we correctly extract the effort value.

    Related issue: https://github.com/BerriAI/litellm/issues/19411
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    v = VertexGeminiConfig()
    model = "gemini-3-pro-preview"

    # Test dict format with effort="high" (OpenAI Agents SDK format)
    optional_params = {}
    non_default_params = {"reasoning_effort": {"effort": "high", "summary": "auto"}}
    result = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model=model,
        drop_params=False,
    )
    assert result["thinkingConfig"]["thinkingLevel"] == "high"
    assert result["thinkingConfig"]["includeThoughts"] is True

    # Test dict format with effort="low"
    optional_params = {}
    non_default_params = {"reasoning_effort": {"effort": "low"}}
    result = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model=model,
        drop_params=False,
    )
    assert result["thinkingConfig"]["thinkingLevel"] == "low"
    assert result["thinkingConfig"]["includeThoughts"] is True

    # Test dict format with effort="medium"
    optional_params = {}
    non_default_params = {"reasoning_effort": {"effort": "medium"}}
    result = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model=model,
        drop_params=False,
    )
    assert result["thinkingConfig"]["thinkingLevel"] == "medium"
    assert result["thinkingConfig"]["includeThoughts"] is True

    # Test dict format without effort key - no thinkingConfig should be set
    optional_params = {}
    non_default_params = {"reasoning_effort": {"summary": "auto"}}
    result = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model=model,
        drop_params=False,
    )
    # No effort key in dict → no thinkingConfig set
    assert "thinkingConfig" not in result


@pytest.mark.parametrize("model", ["gemini-3-pro-preview", "gemini-flash-latest"])
@pytest.mark.parametrize("config_cls", ["vertex", "studio"])
def test_gemini_3_omits_temperature_when_not_specified(model: str, config_cls: Literal["vertex", "studio"]) -> None:
    """Gemini 3+ requests must not gain a temperature the caller did not send"""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    cfg: Final = VertexGeminiConfig() if config_cls == "vertex" else GoogleAIStudioGeminiConfig()
    result: Final = cfg.map_openai_params(
        non_default_params={},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert "temperature" not in result


@pytest.mark.parametrize("config_cls", ["vertex", "studio"])
def test_gemini_3_explicit_temperature_is_still_forwarded(config_cls: Literal["vertex", "studio"]) -> None:
    """An explicitly supplied temperature is still forwarded"""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    cfg: Final = VertexGeminiConfig() if config_cls == "vertex" else GoogleAIStudioGeminiConfig()
    result: Final = cfg.map_openai_params(
        non_default_params={"temperature": 0.4},
        optional_params={},
        model="gemini-3-pro-preview",
        drop_params=False,
    )

    assert result["temperature"] == 0.4


@pytest.mark.parametrize("custom_llm_provider", ["gemini", "vertex_ai"])
def test_get_optional_params_gemini_3_has_no_default_temperature(
    custom_llm_provider: Literal["gemini", "vertex_ai"],
) -> None:
    """Neither the gemini nor the vertex_ai route injects a temperature"""
    from litellm.utils import get_optional_params

    optional_params: Final = get_optional_params(
        model="gemini-3-pro-preview",
        custom_llm_provider=custom_llm_provider,
        reasoning_effort="medium",
    )

    assert "temperature" not in optional_params
    assert optional_params["thinkingConfig"]["thinkingLevel"] == "medium"


_SAMPLING_PARAMS: Final = {"temperature": 0.3, "top_p": 0.9, "top_k": 20}


def _gemini_config(config_cls: Literal["vertex", "studio"]) -> VertexGeminiConfig:
    return VertexGeminiConfig() if config_cls == "vertex" else GoogleAIStudioGeminiConfig()


def _gemini_request_body(
    custom_llm_provider: Literal["vertex_ai", "gemini"],
    optional_params: dict[str, object],
    litellm_params: dict[str, object],
) -> RequestBody:
    from litellm.llms.vertex_ai.gemini.transformation import transform_request_body

    return transform_request_body(
        messages=[{"role": "user", "content": "hi"}],
        model="gemini-zeta-9",
        optional_params=optional_params,
        custom_llm_provider=custom_llm_provider,
        litellm_params=litellm_params,
        cached_content=None,
    )


@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "gemini"])
@pytest.mark.parametrize("param", ["temperature", "top_p"])
def test_get_optional_params_raises_a_400_naming_drop_params_for_a_flagged_gemini_model(
    custom_llm_provider: Literal["vertex_ai", "gemini"], param: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Google ignores sampling params on models flagged ``supports_sampling_params: false``, so without
    drop_params the caller gets the 400 that names the escape hatch instead of a 200 that lied (#47015)"""
    from litellm.utils import get_optional_params

    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setitem(litellm.model_cost, "gemini-zeta-9", {"supports_sampling_params": False})

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="drop_params") as excinfo:
        get_optional_params(
            model="gemini-zeta-9", custom_llm_provider=custom_llm_provider, **{param: _SAMPLING_PARAMS[param]}
        )

    assert excinfo.value.status_code == 400
    assert param in str(excinfo.value)


@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "gemini"])
def test_allowed_openai_params_still_forwards_a_sampling_param_the_map_flags_off(
    custom_llm_provider: Literal["vertex_ai", "gemini"], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 400 tells the caller to send allowed_openai_params, so that escape hatch has to work"""
    from litellm.utils import get_optional_params

    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setitem(litellm.model_cost, "gemini-zeta-9", {"supports_sampling_params": False})

    optional_params: Final = get_optional_params(
        model="gemini-zeta-9",
        custom_llm_provider=custom_llm_provider,
        temperature=0.3,
        allowed_openai_params=["temperature"],
    )

    assert optional_params["temperature"] == 0.3


@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "gemini"])
def test_top_k_is_stripped_from_the_request_body_of_a_flagged_gemini_model_under_drop_params(
    custom_llm_provider: Literal["vertex_ai", "gemini"], monkeypatch: pytest.MonkeyPatch
) -> None:
    """top_k is a provider-specific kwarg that skips the shared unsupported-param check, so it is gated
    where the request body is built"""
    monkeypatch.setitem(litellm.model_cost, "gemini-zeta-9", {"supports_sampling_params": False})

    body: Final = _gemini_request_body(
        custom_llm_provider, {"top_k": 20, "max_output_tokens": 10}, {"drop_params": True}
    )

    assert body["generationConfig"] == {"max_output_tokens": 10}


@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "gemini"])
def test_top_k_raises_a_400_naming_drop_params_for_a_flagged_gemini_model(
    custom_llm_provider: Literal["vertex_ai", "gemini"], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setitem(litellm.model_cost, "gemini-zeta-9", {"supports_sampling_params": False})

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="drop_params") as excinfo:
        _gemini_request_body(custom_llm_provider, {"top_k": 20}, {})

    assert excinfo.value.status_code == 400
    assert "top_k" in str(excinfo.value)


@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "gemini"])
@pytest.mark.parametrize("row", [{"supports_sampling_params": True}, {}], ids=["flag_true", "flag_absent"])
def test_gemini_keeps_forwarding_sampling_params_unless_the_model_map_flags_them_off(
    custom_llm_provider: Literal["vertex_ai", "gemini"], row: dict[str, bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit true and a model the map says nothing about both keep today's pass-through, top_k included"""
    from litellm.utils import get_optional_params

    monkeypatch.setitem(litellm.model_cost, "gemini-zeta-9", row)

    optional_params: Final = get_optional_params(
        model="gemini-zeta-9", custom_llm_provider=custom_llm_provider, drop_params=True, **_SAMPLING_PARAMS
    )
    body: Final = _gemini_request_body(custom_llm_provider, dict(optional_params), {"drop_params": True})

    assert body["generationConfig"] == _SAMPLING_PARAMS


@pytest.mark.parametrize("model_key", ["gemini-zeta-9", "vertex_ai/gemini-zeta-9", "gemini/gemini-zeta-9"])
def test_gemini_sampling_flag_is_read_from_whichever_provider_row_carries_it(
    model_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(litellm.model_cost, model_key, {"supports_sampling_params": False})

    result: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"temperature": 0.3},
        optional_params={},
        model="gemini-zeta-9",
        drop_params=True,
    )

    assert "temperature" not in result


@pytest.mark.parametrize("config_cls", ["vertex", "studio"])
def test_gemini_supported_openai_params_omit_sampling_params_when_flagged_off(
    config_cls: Literal["vertex", "studio"], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(litellm.model_cost, "gemini-zeta-9", {"supports_sampling_params": False})

    supported: Final = set(_gemini_config(config_cls).get_supported_openai_params("gemini-zeta-9"))

    assert not supported & set(_SAMPLING_PARAMS)
    assert "max_tokens" in supported


@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "gemini"])
def test_get_optional_params_drops_sampling_params_for_a_flagged_gemini_model_under_drop_params(
    custom_llm_provider: Literal["vertex_ai", "gemini"], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The path every SDK and proxy call takes, on both the Vertex and the AI Studio route"""
    from litellm.utils import get_optional_params

    monkeypatch.setitem(litellm.model_cost, "gemini-zeta-9", {"supports_sampling_params": False})

    optional_params: Final = get_optional_params(
        model="gemini-zeta-9",
        custom_llm_provider=custom_llm_provider,
        temperature=0.3,
        top_p=0.9,
        max_tokens=10,
        drop_params=True,
    )

    assert "temperature" not in optional_params
    assert "top_p" not in optional_params
    assert optional_params["max_output_tokens"] == 10


@pytest.mark.parametrize("reasoning_effort", ["minimal", "none"])
@pytest.mark.parametrize(
    ("model_key", "model", "row", "expected_level"),
    [
        (
            "vertex_ai/gemini-zeta-9-image",
            "gemini-zeta-9-image",
            {"supports_minimal_reasoning_effort": True},
            "minimal",
        ),
        ("gemini/gemini-zeta-9-image", "gemini-zeta-9-image", {"supports_minimal_reasoning_effort": True}, "minimal"),
        ("vertex_ai/gemini-zeta-9-image", "gemini-zeta-9-image", {}, "low"),
        (
            "vertex_ai/gemini-zeta-9-flash",
            "vertex_ai/gemini-zeta-9-flash",
            {"supports_minimal_reasoning_effort": False},
            "low",
        ),
        ("vertex_ai/gemini-zeta-9-flash", "vertex_ai/gemini-zeta-9-flash", {}, "minimal"),
    ],
    ids=["vertex_flag_on_non_flash", "studio_flag_on_non_flash", "no_flag_non_flash", "opt_out_flash", "no_flag_flash"],
)
def test_minimal_thinking_level_follows_the_model_map_flag_before_the_flash_name_rule(
    model_key: str,
    model: str,
    row: Mapping[str, bool],
    expected_level: str,
    reasoning_effort: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, model_key, {"litellm_provider": model_key.split("/")[0], **row})

    result: Final = VertexGeminiConfig._map_reasoning_effort_to_thinking_level(reasoning_effort, model)

    assert result["thinkingLevel"] == expected_level


def test_explicit_minimal_opt_out_on_the_bare_row_beats_a_true_flag_on_another_route_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "gemini-zeta-9-image",
        {"litellm_provider": "vertex_ai", "supports_minimal_reasoning_effort": False},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "gemini/gemini-zeta-9-image",
        {"litellm_provider": "gemini", "supports_minimal_reasoning_effort": True},
    )

    monkeypatch.setattr(litellm, "vertex_language_models", ["gemini-zeta-9-image"])

    result: Final = VertexGeminiConfig._map_reasoning_effort_to_thinking_level("minimal", "gemini-zeta-9-image")

    assert result["thinkingLevel"] == "low"


@pytest.mark.parametrize(
    ("opted_out_route", "declaring_route"),
    [("gemini", "vertex_ai"), ("vertex_ai", "gemini")],
    ids=["studio_opt_out", "vertex_opt_out"],
)
def test_minimal_opt_out_on_either_route_beats_a_true_flag_on_the_other(
    opted_out_route: str, declaring_route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        f"{opted_out_route}/gemini-zeta-9-image",
        {"litellm_provider": opted_out_route, "supports_minimal_reasoning_effort": False},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        f"{declaring_route}/gemini-zeta-9-image",
        {"litellm_provider": declaring_route, "supports_minimal_reasoning_effort": True},
    )
    monkeypatch.setattr(litellm, "vertex_language_models", ["gemini-zeta-9-image"])

    result: Final = VertexGeminiConfig._map_reasoning_effort_to_thinking_level("minimal", "gemini-zeta-9-image")

    assert result["thinkingLevel"] == "low"


def test_minimal_thinking_check_stays_quiet_for_an_unmapped_non_flash_model(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "suppress_debug_info", False)

    result: Final = VertexGeminiConfig._map_reasoning_effort_to_thinking_level("minimal", "gemini-zeta-unmapped-image")

    assert result["thinkingLevel"] == "low"
    assert "Provider List" not in capsys.readouterr().out


_LOGPROBS_PARAMS: Final = {"logprobs": True, "top_logprobs": 3}
_GEMINI_LOGPROBS_FIELDS: Final = {"responseLogprobs": True, "logprobs": 3}


def _mapped_logprobs(config_cls: Literal["vertex", "studio"], model: str, drop_params: bool) -> Mapping[str, object]:
    return _gemini_config(config_cls).map_openai_params(
        non_default_params=dict(_LOGPROBS_PARAMS), optional_params={}, model=model, drop_params=drop_params
    )


@pytest.mark.parametrize("model", ["gemini-zeta-9", "vertex_ai/gemini-zeta-9"])
def test_flagged_logprobs_are_dropped_only_under_drop_params(model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setitem(litellm.model_cost, "vertex_ai/gemini-zeta-9", {"supports_logprobs": False})

    assert _mapped_logprobs("vertex", model, drop_params=True) == {}
    assert _mapped_logprobs("vertex", model, drop_params=False) == _GEMINI_LOGPROBS_FIELDS


@pytest.mark.parametrize("allowed", [("logprobs",), ("top_logprobs",), ("logprobs", "top_logprobs")])
@pytest.mark.parametrize("model", ["gemini-zeta-9", "zeta-9"], ids=["gemini_name_branch", "vertex_model_list_branch"])
def test_allowed_openai_params_keep_flagged_logprobs_mapped_under_drop_params(
    model: str, allowed: Sequence[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.utils import get_optional_params

    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "vertex_language_models", ["zeta-9"])
    monkeypatch.setitem(litellm.model_cost, f"vertex_ai/{model}", {"supports_logprobs": False})

    optional_params: Final = get_optional_params(
        model=model,
        custom_llm_provider="vertex_ai",
        drop_params=True,
        allowed_openai_params=list(allowed),
        **_LOGPROBS_PARAMS,
    )
    body: Final = _gemini_request_body("vertex_ai", dict(optional_params), {"drop_params": True})

    assert body["generationConfig"] == _GEMINI_LOGPROBS_FIELDS


@pytest.mark.parametrize("allowed", [("logprobs",), ("top_logprobs",), ("logprobs", "top_logprobs")])
def test_allowed_openai_params_keep_ai_studio_flagged_logprobs_like_an_unflagged_model(
    allowed: Sequence[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.utils import get_optional_params

    def generation_config(model: str) -> object:
        optional_params: Final = get_optional_params(
            model=model,
            custom_llm_provider="gemini",
            drop_params=True,
            allowed_openai_params=list(allowed),
            **_LOGPROBS_PARAMS,
        )
        return _gemini_request_body("gemini", dict(optional_params), {"drop_params": True}).get("generationConfig")

    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setitem(litellm.model_cost, "gemini/gemini-zeta-9", {"supports_logprobs": False})
    monkeypatch.setitem(litellm.model_cost, "gemini/gemini-zeta-10", {})

    assert generation_config("gemini-zeta-9") == generation_config("gemini-zeta-10")


def test_global_drop_params_drops_flagged_logprobs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    monkeypatch.setitem(litellm.model_cost, "vertex_ai/gemini-zeta-9", {"supports_logprobs": False})

    assert _mapped_logprobs("vertex", "gemini-zeta-9", drop_params=False) == {}


@pytest.mark.parametrize("unflagged_row", [{}, {"supports_logprobs": True}], ids=["flag_absent", "flag_true"])
def test_drop_params_keeps_logprobs_on_a_model_the_map_does_not_flag(
    unflagged_row: Mapping[str, bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setitem(litellm.model_cost, "vertex_ai/gemini-zeta-9", {"supports_logprobs": False})
    monkeypatch.setitem(litellm.model_cost, "vertex_ai/gemini-zeta-10", unflagged_row)

    assert _mapped_logprobs("vertex", "gemini-zeta-9", drop_params=True) == {}
    assert _mapped_logprobs("vertex", "gemini-zeta-10", drop_params=True) == _GEMINI_LOGPROBS_FIELDS


@pytest.mark.parametrize(
    ("flagged_route", "flagged_config", "other_config"),
    [("vertex_ai", "vertex", "studio"), ("gemini", "studio", "vertex")],
    ids=["vertex_row", "studio_row"],
)
def test_logprobs_flag_applies_only_to_the_route_whose_row_carries_it(
    flagged_route: str,
    flagged_config: Literal["vertex", "studio"],
    other_config: Literal["vertex", "studio"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setitem(litellm.model_cost, f"{flagged_route}/gemini-zeta-9", {"supports_logprobs": False})

    assert _mapped_logprobs(flagged_config, "gemini-zeta-9", drop_params=True) == {}
    assert _mapped_logprobs(other_config, "gemini-zeta-9", drop_params=True) == _GEMINI_LOGPROBS_FIELDS


# Google answered these with a 400 about logprobs, and the same call without logprobs with a 200, on 2026-11-18.
# The live proof is in the PR that added this list.
_ROWS_GOOGLE_REFUSES_LOGPROBS_ON: Final = (
    "gemini/gemini-2.5-flash-image",
    "gemini/gemini-3-flash-preview",
    "gemini/gemini-3-pro-image",
    "gemini/gemini-3-pro-image-preview",
    "gemini/gemini-3.1-flash-image",
    "gemini/gemini-3.1-flash-image-preview",
    "gemini/gemini-3.1-flash-lite",
    "gemini/gemini-3.1-flash-lite-image",
    "gemini/gemini-3.1-flash-lite-preview",
    "gemini/gemini-3.1-pro-preview",
    "gemini/gemini-3.1-pro-preview-customtools",
    "gemini/gemini-3.5-flash",
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.6-flash",
    "gemini/gemini-3.7-flash",
    "gemini/gemini-3.8-flash",
    "gemini/gemini-flash-latest",
    "gemini/gemini-flash-lite-latest",
    "gemini/gemini-nano-banana-2.1",
    "gemini/gemini-pro-latest",
    "gemini/gemini-robotics-er-2-preview",
    "gemini/nano-banana-pro-preview",
    "vertex_ai/gemini-2.5-flash-image",
    "vertex_ai/gemini-3-flash-preview",
    "vertex_ai/gemini-3-pro-image",
    "vertex_ai/gemini-3.1-flash-image",
    "vertex_ai/gemini-3.1-flash-lite",
    "vertex_ai/gemini-3.1-flash-lite-image",
    "vertex_ai/gemini-3.1-pro-preview",
    "vertex_ai/gemini-3.1-pro-preview-customtools",
    "vertex_ai/gemini-3.5-flash",
    "vertex_ai/gemini-3.5-flash-lite",
    "vertex_ai/gemini-3.6-flash",
    "vertex_ai/gemini-3.7-flash",
    "vertex_ai/gemini-3.8-flash",
    "vertex_ai/gemini-4-argon",
    "vertex_ai/gemini-4-carbon",
    "vertex_ai/gemini-4-hydrogen",
    "vertex_ai/gemini-4-neon",
    "vertex_ai/gemini-nano-banana-2.1",
    "vertex_ai/gemini-robotics-er-2-preview",
)
# The same live run got a 200 with logprobs on these. The gemini-4 family is refused on Vertex and accepted on AI Studio.
_ROWS_GOOGLE_ACCEPTS_LOGPROBS_ON: Final = (
    "gemini/gemini-4-argon",
    "gemini/gemini-4-carbon",
    "gemini/gemini-4-hydrogen",
    "gemini/gemini-4-neon",
    "vertex_ai/gemini-2.5-flash",
    "vertex_ai/gemini-2.5-flash-lite",
    "vertex_ai/gemini-2.5-pro",
)
_REPO_ROOT: Final = Path(__file__).parents[5]
_MODEL_MAP_ADAPTER: Final = TypeAdapter(dict[str, dict[str, object]])


def _mapped_logprob_fields(row: str, drop_params: bool) -> Mapping[str, object]:
    route, _, model = row.partition("/")
    mapped: Final = _mapped_logprobs("vertex" if route == "vertex_ai" else "studio", model, drop_params)
    return {field: mapped[field] for field in _GEMINI_LOGPROBS_FIELDS if field in mapped}


def _rows_refusing_logprobs(path: Path) -> frozenset[str]:
    rows: Final = _MODEL_MAP_ADAPTER.validate_json(path.read_bytes())
    return frozenset(name for name, row in rows.items() if row.get("supports_logprobs") is False)


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("row", _ROWS_GOOGLE_REFUSES_LOGPROBS_ON)
def test_drop_params_removes_logprobs_only_from_rows_google_refuses_them_on(
    row: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    assert _mapped_logprob_fields(row, drop_params=True) == {}
    assert _mapped_logprob_fields(row, drop_params=False) == _GEMINI_LOGPROBS_FIELDS


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("row", _ROWS_GOOGLE_ACCEPTS_LOGPROBS_ON)
def test_drop_params_keeps_logprobs_on_rows_google_accepts_them_on(row: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    assert _mapped_logprob_fields(row, drop_params=True) == _GEMINI_LOGPROBS_FIELDS


def test_model_map_and_its_bundled_backup_flag_the_same_logprobs_rows() -> None:
    published: Final = _rows_refusing_logprobs(_REPO_ROOT / "model_prices_and_context_window.json")
    bundled: Final = _rows_refusing_logprobs(_REPO_ROOT / "litellm" / "model_prices_and_context_window_backup.json")

    assert published == bundled


_LEVELS_MODEL: Final = "gemini-zeta-9-flash"
_DECLARED_LEVELS: Final = ("none", "minimal", "high")


def _declare_levels(monkeypatch: pytest.MonkeyPatch, route: str, levels: Sequence[str] = _DECLARED_LEVELS) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setitem(litellm.model_cost, f"{route}/{_LEVELS_MODEL}", {"reasoning_effort_levels": list(levels)})


def _mapped_thinking(
    config_cls: Literal["vertex", "studio"],
    reasoning_effort: str | Mapping[str, str | None],
    *,
    drop_params: bool,
    model: str = _LEVELS_MODEL,
    allowed_openai_params: Sequence[str] = (),
) -> object:
    return _gemini_config(config_cls).map_openai_params(
        non_default_params={"reasoning_effort": reasoning_effort},
        optional_params={},
        model=model,
        drop_params=drop_params,
        allowed_openai_params=allowed_openai_params,
    )["thinkingConfig"]


@pytest.mark.parametrize("reasoning_effort", ["low", "medium"])
@pytest.mark.parametrize(
    "model",
    [_LEVELS_MODEL, f"gemini/{_LEVELS_MODEL}", f"models/{_LEVELS_MODEL}"],
    ids=["bare", "route_prefixed", "resource_path"],
)
@pytest.mark.parametrize("allowed", [(), ("logprobs",)], ids=["no_allow_list", "other_param_allowed"])
def test_undeclared_thinking_level_is_removed_under_drop_params(
    reasoning_effort: str,
    model: str,
    allowed: Sequence[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _declare_levels(monkeypatch, "gemini")

    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        thinking: Final = _mapped_thinking(
            "studio", reasoning_effort, drop_params=True, model=model, allowed_openai_params=allowed
        )

    assert thinking == {"includeThoughts": True}
    assert any(
        "reasoning_effort" in record.getMessage() and "drop_params=True" in record.getMessage()
        for record in caplog.records
    )


def test_global_drop_params_removes_an_undeclared_thinking_level(monkeypatch: pytest.MonkeyPatch) -> None:
    _declare_levels(monkeypatch, "gemini")
    monkeypatch.setattr(litellm, "drop_params", True)

    assert _mapped_thinking("studio", "low", drop_params=False) == {"includeThoughts": True}


@pytest.mark.parametrize(
    ("reasoning_effort", "thoughts_default", "expected_thoughts"),
    [
        ("low", False, False),
        ({"effort": "low", "summary": "auto"}, False, True),
        ({"effort": "low", "summary": None}, True, False),
    ],
    ids=["default_off", "summary_requested", "summary_declined"],
)
def test_removing_a_thinking_level_keeps_the_mapped_include_thoughts(
    reasoning_effort: str | Mapping[str, str | None],
    thoughts_default: bool,
    expected_thoughts: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _declare_levels(monkeypatch, "gemini")
    monkeypatch.setattr(litellm, "gemini_include_thoughts_default", thoughts_default)

    assert _mapped_thinking("studio", reasoning_effort, drop_params=True) == {"includeThoughts": expected_thoughts}


def test_vertex_keeps_a_thinking_level_its_own_row_does_not_declare(monkeypatch: pytest.MonkeyPatch) -> None:
    _declare_levels(monkeypatch, "vertex_ai")

    assert _mapped_thinking("vertex", "low", drop_params=True) == {"thinkingLevel": "low", "includeThoughts": True}
    assert _mapped_thinking("studio", "low", drop_params=True) == {"thinkingLevel": "low", "includeThoughts": True}


def test_undeclared_thinking_level_is_sent_without_drop_params(monkeypatch: pytest.MonkeyPatch) -> None:
    _declare_levels(monkeypatch, "gemini")

    assert _mapped_thinking("studio", "low", drop_params=False) == {"thinkingLevel": "low", "includeThoughts": True}


def test_allow_listed_reasoning_effort_keeps_an_undeclared_thinking_level(monkeypatch: pytest.MonkeyPatch) -> None:
    _declare_levels(monkeypatch, "gemini")

    assert _mapped_thinking("studio", "low", drop_params=True, allowed_openai_params=("reasoning_effort",)) == {
        "thinkingLevel": "low",
        "includeThoughts": True,
    }


@pytest.mark.parametrize("level", ["minimal", "high"])
def test_declared_thinking_level_is_kept_under_drop_params(level: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _declare_levels(monkeypatch, "gemini")

    assert _mapped_thinking("studio", level, drop_params=True) == {"thinkingLevel": level, "includeThoughts": True}


@pytest.mark.parametrize("reasoning_effort", ["none", "disable"])
def test_turning_thinking_off_survives_because_its_mapped_level_is_declared(
    reasoning_effort: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _declare_levels(monkeypatch, "gemini", ("minimal", "high"))

    assert _mapped_thinking("studio", reasoning_effort, drop_params=True) == {
        "thinkingLevel": "minimal",
        "includeThoughts": False,
    }


def test_studio_levels_leave_the_vertex_route_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    _declare_levels(monkeypatch, "gemini")

    assert _mapped_thinking("studio", "low", drop_params=True) == {"includeThoughts": True}
    assert _mapped_thinking("vertex", "low", drop_params=True) == {"thinkingLevel": "low", "includeThoughts": True}


def test_declared_levels_leave_the_thinking_param_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    _declare_levels(monkeypatch, "gemini", ("high",))
    monkeypatch.setattr(litellm, "enable_gemini_default_thinking_level_low", True)

    mapped: Final = _gemini_config("studio").map_openai_params(
        non_default_params={"thinking": {"type": "enabled"}},
        optional_params={},
        model=_LEVELS_MODEL,
        drop_params=True,
    )

    assert mapped["thinkingConfig"] == {"includeThoughts": True, "thinkingLevel": "minimal"}


def test_media_resolution_from_detail_parameter():
    """Test that OpenAI's detail parameter is correctly mapped to media_resolution"""
    from litellm.llms.vertex_ai.gemini.transformation import (
        _convert_detail_to_media_resolution_enum,
        gemini_convert_messages_with_history,
    )

    # Test detail -> media_resolution enum mapping
    assert _convert_detail_to_media_resolution_enum("low") == {"level": "MEDIA_RESOLUTION_LOW"}
    assert _convert_detail_to_media_resolution_enum("high") == {"level": "MEDIA_RESOLUTION_HIGH"}
    assert _convert_detail_to_media_resolution_enum("auto") is None
    assert _convert_detail_to_media_resolution_enum(None) is None

    # Test with actual message transformation using base64 image
    # Using a minimal valid base64-encoded 1x1 PNG
    base64_image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": base64_image, "detail": "high"},
                }
            ],
        }
    ]

    contents = gemini_convert_messages_with_history(messages=messages, model="gemini-3-pro-preview")

    # Verify media_resolution is set at the Part level (not inside inline_data)
    assert len(contents) == 1
    assert len(contents[0]["parts"]) >= 1
    # Find the part with inline_data
    image_part = None
    for part in contents[0]["parts"]:
        if "inline_data" in part or "inlineData" in part:
            image_part = part
            break
    assert image_part is not None
    # media_resolution should be at the Part level, not inside inline_data
    assert "media_resolution" in image_part
    media_res = image_part.get("media_resolution")
    assert media_res == {"level": "MEDIA_RESOLUTION_HIGH"}


def test_media_resolution_low_detail():
    """Test that detail='low' maps to media_resolution enum with MEDIA_RESOLUTION_LOW"""
    from litellm.llms.vertex_ai.gemini.transformation import (
        gemini_convert_messages_with_history,
    )

    # Using a minimal valid base64-encoded 1x1 PNG
    base64_image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": base64_image, "detail": "low"},
                }
            ],
        }
    ]

    contents = gemini_convert_messages_with_history(messages=messages, model="gemini-3-pro-preview")

    # Find the part with inline_data
    image_part = None
    for part in contents[0]["parts"]:
        if "inline_data" in part:
            image_part = part
            break
    assert image_part is not None
    assert "inline_data" in image_part
    # media_resolution should be at the Part level, not inside inline_data
    assert "media_resolution" in image_part
    assert image_part["media_resolution"] == {"level": "MEDIA_RESOLUTION_LOW"}


def test_media_resolution_auto_detail():
    """Test that detail='auto' or None doesn't set media_resolution"""
    from litellm.llms.vertex_ai.gemini.transformation import (
        gemini_convert_messages_with_history,
    )

    # Using a minimal valid base64-encoded 1x1 PNG
    base64_image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="

    # Test with auto
    messages_auto = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": base64_image, "detail": "auto"},
                }
            ],
        }
    ]

    contents = gemini_convert_messages_with_history(messages=messages_auto)
    # Find the part with inline_data
    image_part = None
    for part in contents[0]["parts"]:
        if "inline_data" in part:
            image_part = part
            break
    assert image_part is not None
    assert "inline_data" in image_part
    # media_resolution should not be set for auto (check Part level, not inline_data)
    assert "media_resolution" not in image_part

    # Test with None
    messages_none = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": base64_image}}],
        }
    ]

    contents = gemini_convert_messages_with_history(messages=messages_none)
    # Find the part with inline_data
    image_part = None
    for part in contents[0]["parts"]:
        if "inline_data" in part:
            image_part = part
            break
    assert image_part is not None
    assert "inline_data" in image_part
    # media_resolution should not be set (check Part level, not inline_data)
    assert "media_resolution" not in image_part


def test_media_resolution_per_part():
    """Test that different images can have different media_resolution values"""
    from litellm.llms.vertex_ai.gemini.transformation import (
        gemini_convert_messages_with_history,
    )

    # Using minimal valid base64-encoded 1x1 PNGs
    base64_image1 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    base64_image2 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": base64_image1, "detail": "low"},
                },
                {"type": "text", "text": "Compare these images"},
                {
                    "type": "image_url",
                    "image_url": {"url": base64_image2, "detail": "high"},
                },
            ],
        }
    ]

    contents = gemini_convert_messages_with_history(messages=messages, model="gemini-3-pro-preview")

    # Should have one content with multiple parts
    assert len(contents) == 1
    assert len(contents[0]["parts"]) == 3  # image1, text, image2

    # First image should have low resolution (first part is the image)
    image1_part = contents[0]["parts"][0]
    assert "inline_data" in image1_part
    # media_resolution should be at the Part level, not inside inline_data
    assert "media_resolution" in image1_part
    assert image1_part["media_resolution"] == {"level": "MEDIA_RESOLUTION_LOW"}

    # Second image should have high resolution (third part is the second image)
    image2_part = contents[0]["parts"][2]
    assert "inline_data" in image2_part
    # media_resolution should be at the Part level, not inside inline_data
    assert "media_resolution" in image2_part
    assert image2_part["media_resolution"] == {"level": "MEDIA_RESOLUTION_HIGH"}


def test_media_resolution_only_for_gemini_3_models():
    """Ensure media_resolution is not added for non-Gemini 3 models."""
    from litellm.llms.vertex_ai.gemini.transformation import (
        gemini_convert_messages_with_history,
    )

    base64_image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": base64_image,
                        "detail": "high",
                    },
                }
            ],
        }
    ]

    contents = gemini_convert_messages_with_history(messages=messages, model="gemini-2.5-pro")
    image_part = None
    for part in contents[0]["parts"]:
        if "inline_data" in part:
            image_part = part
            break
    assert image_part is not None
    assert "inline_data" in image_part
    # media_resolution should not be at the Part level for non-Gemini 3 models
    assert "media_resolution" not in image_part
    assert "mediaResolution" not in image_part


def test_gemini_3_image_models_no_thinking_config():
    """
    Test that Gemini 3 image models do NOT receive automatic thinkingConfig.

    Related issue: https://github.com/BerriAI/litellm/issues/17013
    gemini-3-pro-image-preview does not support thinking_level parameter
    and returns BadRequestError: "Thinking level is not supported for this model"
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    v = VertexGeminiConfig()

    # Test gemini-3-pro-image-preview (the specific model from the bug report)
    model = "gemini-3-pro-image-preview"
    optional_params = {}
    non_default_params = {}

    result = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model=model,
        drop_params=False,
    )

    # Should NOT have thinkingConfig automatically added
    assert "thinkingConfig" not in result
    assert "temperature" not in result


def test_gemini_3_text_models_get_thinking_config():
    """
    Test that Gemini 3 text models do NOT receive automatic thinkingConfig
    when no reasoning_effort or thinking param is provided.
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    v = VertexGeminiConfig()

    # Test gemini-3-pro-preview (text model, no explicit thinking params)
    model = "gemini-3-pro-preview"
    optional_params = {}
    non_default_params = {}

    result = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model=model,
        drop_params=False,
    )

    # Should NOT have thinkingConfig automatically added when user provides no reasoning_effort
    assert "thinkingConfig" not in result
    assert "temperature" not in result


def test_gemini_image_models_excluded_from_thinking():
    """
    Test that any Gemini model with 'image' in the name is excluded from thinking config.
    This covers current and future image models.
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    v = VertexGeminiConfig()

    # Test various image model patterns
    image_models = [
        "gemini-3-pro-image-preview",
        "gemini-3-pro-image-generation",
        "gemini-3-flash-image-preview",
        "gemini/gemini-3-image-edit",
    ]

    for model in image_models:
        optional_params = {}
        non_default_params = {}

        result = v.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=False,
        )

        # None of these should have thinkingConfig
        assert "thinkingConfig" not in result, f"Model {model} should not have thinkingConfig"


def test_partial_json_chunk_after_first_chunk():
    """
    Test that partial JSON chunks are handled correctly even AFTER the first chunk.

    This tests the fix for:
    - https://github.com/BerriAI/litellm/issues/16562
    - https://github.com/BerriAI/litellm/issues/16037
    - https://github.com/BerriAI/litellm/issues/14747
    - https://github.com/BerriAI/litellm/issues/10410
    - https://github.com/BerriAI/litellm/issues/5650

    The bug was that accumulation mode only activated on the first chunk.
    If chunk 1 was valid and chunk 5 arrived partial, it would crash.
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    iterator = ModelResponseIterator(
        streaming_response=MagicMock(),
        sync_stream=True,
        logging_obj=MagicMock(),
    )

    # First chunk arrives COMPLETE - this sets sent_first_chunk = True
    first_chunk = '{"candidates": [{"content": {"parts": [{"text": "Hello"}]}}]}'
    result1 = iterator.handle_valid_json_chunk(first_chunk)
    assert result1 is not None, "First complete chunk should parse OK"
    assert iterator.sent_first_chunk is True, "sent_first_chunk should be True after first chunk"

    # Later chunk arrives PARTIAL (simulating network fragmentation)
    partial_chunk = '{"candidates": [{"content":'
    result2 = iterator.handle_valid_json_chunk(partial_chunk)

    # Should switch to accumulation mode instead of crashing
    assert result2 is None, "Partial chunk should return None while accumulating"
    assert iterator.chunk_type == "accumulated_json", "Should switch to accumulated_json mode"


def test_partial_json_chunk_on_first_chunk():
    """Test that first chunk being partial still works (existing behavior)."""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    iterator = ModelResponseIterator(
        streaming_response=MagicMock(),
        sync_stream=True,
        logging_obj=MagicMock(),
    )

    # First chunk is partial
    partial = '{"candidates": [{"content":'
    result = iterator.handle_valid_json_chunk(partial)

    assert result is None, "Partial first chunk should return None"
    assert iterator.chunk_type == "accumulated_json", "Should switch to accumulated_json mode"


def test_accumulated_json_does_not_reparse_every_fragment():
    """
    Regression test for https://github.com/BerriAI/litellm/issues/26181

    handle_accumulated_json_chunk used to call json.loads on the entire
    accumulated buffer after EVERY fragment. For a large response fragmented
    across many chunks that is O(n^2) work in a single GIL-holding C call,
    which freezes the asyncio event loop for seconds and kills liveness probes.

    The buffer only becomes a complete JSON object on the final fragment, so a
    correct implementation parses it ~once, not once per fragment. We assert the
    full chunk still parses correctly AND that the buffer is not decoded on
    every fragment (which is what made it quadratic). Post-migration to the
    shared JSONFragmentAccumulator, decoding goes through
    `json.JSONDecoder.raw_decode`, not `json.loads` (see the equivalent
    Anthropic tests) so the spy targets that call, not `json.loads`.
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    iterator = ModelResponseIterator(
        streaming_response=MagicMock(),
        sync_stream=True,
        logging_obj=MagicMock(),
    )
    iterator.chunk_type = "accumulated_json"

    text = "x" * 200_000  # no braces/brackets so only the final fragment closes
    blob = json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}]})
    fragments = [blob[i : i + 4096] for i in range(0, len(blob), 4096)]
    assert len(fragments) > 10, "need a multi-fragment payload to exercise the bug"

    parsed = None
    with patch.object(json.JSONDecoder, "raw_decode", autospec=True, side_effect=json.JSONDecoder.raw_decode) as spy:
        for fragment in fragments:
            out = iterator.handle_accumulated_json_chunk(chunk=fragment)
            if out is not None:
                parsed = out
        parse_calls = spy.call_count

    assert parsed is not None, "the reassembled chunk must still parse"
    assert parsed.choices[0].delta.content == text, "content must be preserved intact"

    assert parse_calls <= 2, (
        f"raw_decode was called {parse_calls} times for {len(fragments)} "
        "fragments; the O(n^2) per-fragment re-parse has regressed"
    )


def test_accumulated_json_partial_fragment_returns_none_without_parsing():
    """A fragment that cannot complete the JSON must not trigger a decode
    attempt over the whole growing buffer (issue #26181). Decoding goes
    through `json.JSONDecoder.raw_decode` post-JSONFragmentAccumulator
    migration, not `json.loads`."""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    iterator = ModelResponseIterator(
        streaming_response=MagicMock(),
        sync_stream=True,
        logging_obj=MagicMock(),
    )
    iterator.chunk_type = "accumulated_json"

    with patch.object(json.JSONDecoder, "raw_decode", autospec=True, side_effect=json.JSONDecoder.raw_decode) as spy:
        result = iterator.handle_accumulated_json_chunk(
            chunk='{"candidates": [{"content": {"parts": [{"text": "partial'
        )
    assert result is None
    assert spy.call_count == 0, "incomplete buffer should not be parsed"


def test_google_ai_studio_presence_penalty_supported():
    """
    Test that presence_penalty is supported for Google AI Studio Gemini.

    Regression test for https://github.com/BerriAI/litellm/issues/14753
    """
    config = GoogleAIStudioGeminiConfig()
    supported_params = config.get_supported_openai_params(model="gemini-2.0-flash")

    assert "presence_penalty" in supported_params


@pytest.mark.asyncio
@pytest.mark.parametrize("drop_params", [False, True])
async def test_google_ai_studio_forwards_seed_to_generation_config(drop_params: bool):
    def echo_seed_sent_upstream(request: httpx.Request) -> httpx.Response:
        seed_sent: Final = json.loads(request.content).get("generationConfig", {}).get("seed")
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": f"seed={seed_sent}"}], "role": "model"}, "finishReason": "STOP"}
                ],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
            request=request,
        )

    response: Final = await litellm.acompletion(
        model="gemini/gemini-3.8-flash",
        messages=[{"role": "user", "content": "hi"}],
        seed=42,
        drop_params=drop_params,
        api_key="fake-gemini-key",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(echo_seed_sent_upstream)),
    )

    assert response.choices[0].message.content == "seed=42"


# ==================== Tool Type Separation Tests ====================
# These tests verify that each Tool object contains exactly one type per Vertex AI API spec
# Ref: https://cloud.google.com/vertex-ai/generative-ai/docs/reference/rest/v1beta1/Tool


def test_vertex_ai_multiple_tool_types_separate_objects():
    """
    Test that multiple tool types are placed in separate Tool objects.

    This is required by Vertex AI API spec:
    "A Tool object should contain exactly one type of Tool"

    Related error without this fix:
    "tools[0].tool_type: one_of 'tool_type' has more than one initialized field:
    enterprise_web_search, url_context"

    Input:
        value=[
            {"enterpriseWebSearch": {}},
            {"url_context": {}},
        ]

    Expected Output:
        tools=[
            {"enterpriseWebSearch": {}},  # First Tool object
            {"url_context": {}},          # Second Tool object (separate!)
        ]

    NOT (incorrect - causes API error):
        tools=[
            {"enterpriseWebSearch": {}, "url_context": {}}  # Multiple types in one object
        ]
    """
    v = VertexGeminiConfig()
    optional_params = {}

    tools = v.map_function(
        value=[
            {"enterpriseWebSearch": {}},
            {"url_context": {}},
        ],
        optional_params=optional_params,
    )

    # Should have 2 separate Tool objects
    assert len(tools) == 2, f"Expected 2 separate Tool objects, got {len(tools)}"

    # Each Tool object should contain exactly ONE type
    tool_types_in_first = [k for k in tools[0].keys()]
    tool_types_in_second = [k for k in tools[1].keys()]

    assert len(tool_types_in_first) == 1, f"First Tool should have exactly 1 type, got {tool_types_in_first}"
    assert len(tool_types_in_second) == 1, f"Second Tool should have exactly 1 type, got {tool_types_in_second}"

    # Verify the correct tool types are present
    assert "enterpriseWebSearch" in tools[0], "First Tool should contain enterpriseWebSearch"
    assert "url_context" in tools[1], "Second Tool should contain url_context"


def test_vertex_ai_function_declarations_with_other_tools_separate():
    """
    Test that when function declarations are mixed with search tools AND
    non-search tools like code_execution, search tools are dropped but
    non-search tools are preserved.

    Vertex AI constraint: "Multiple tools are supported only when they are
    all search tools." So mixing function declarations with googleSearch
    would cause a 400 error. code_execution is NOT a search tool, so it
    is preserved.

    Input:
        value=[
            {"type": "function", "function": {"name": "get_weather", "description": "Get weather"}},
            {"googleSearch": {}},
            {"code_execution": {}},
        ]

    Expected Output:
        tools=[
            {"function_declarations": [{"name": "get_weather", "description": "Get weather"}]},
            {"code_execution": {}},
        ]
    """
    v = VertexGeminiConfig()
    optional_params = {}

    tools = v.map_function(
        value=[
            {
                "type": "function",
                "function": {"name": "get_weather", "description": "Get weather"},
            },
            {"googleSearch": {}},
            {"code_execution": {}},
        ],
        optional_params=optional_params,
    )

    # Should have 2 Tool objects: function declarations + code_execution
    # googleSearch is dropped to avoid Vertex AI 400 error
    assert len(tools) == 2, f"Expected 2 Tool objects, got {len(tools)}"

    # Find each tool type
    func_tool = None
    code_tool = None

    for tool in tools:
        if "function_declarations" in tool:
            func_tool = tool
        elif "code_execution" in tool:
            code_tool = tool

    # Verify function declarations and code_execution are present
    assert func_tool is not None, "function_declarations Tool should be present"
    assert code_tool is not None, "code_execution Tool should be present"

    # Verify function declaration content
    assert func_tool["function_declarations"][0]["name"] == "get_weather"


def test_vertex_ai_single_tool_type_still_works():
    """
    Test that single tool type usage still works correctly (backward compatibility).

    Input:
        value=[{"code_execution": {}}]

    Expected Output:
        tools=[{"code_execution": {}}]
    """
    v = VertexGeminiConfig()
    optional_params = {}

    tools = v.map_function(value=[{"code_execution": {}}], optional_params=optional_params)

    assert len(tools) == 1
    assert "code_execution" in tools[0]
    assert tools[0]["code_execution"] == {}


def test_vertex_ai_mixed_search_and_function_tools_drops_search():
    """
    Test that when both search tools and function declarations are present,
    search tools are dropped to avoid Vertex AI 400 error:
    "Multiple tools are supported only when they are all search tools."

    This happens when deployment config has search tools (enterpriseWebSearch,
    urlContext) and user request adds function calling tools (e.g. via MCP).

    Ref: https://github.com/BerriAI/litellm/issues/23337
    """
    v = VertexGeminiConfig()
    optional_params = {}

    tools = v.map_function(
        value=[
            {"enterpriseWebSearch": {}},
            {"urlContext": {}},
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            },
        ],
        optional_params=optional_params,
    )

    # Should only have function declarations (search tools dropped)
    assert len(tools) == 1, f"Expected 1 Tool object, got {len(tools)}: {tools}"
    assert "function_declarations" in tools[0]
    assert tools[0]["function_declarations"][0]["name"] == "get_weather"


def test_vertex_ai_mixed_google_search_and_function_tools_drops_search():
    """
    Test that googleSearch is also dropped when mixed with function declarations.
    """
    v = VertexGeminiConfig()
    optional_params = {}

    tools = v.map_function(
        value=[
            {"googleSearch": {}},
            {
                "type": "function",
                "function": {"name": "my_func", "description": "A function"},
            },
        ],
        optional_params=optional_params,
    )

    assert len(tools) == 1
    assert "function_declarations" in tools[0]
    assert tools[0]["function_declarations"][0]["name"] == "my_func"


def test_vertex_ai_search_tools_only_no_drop():
    """
    Test that search tools are preserved when no function declarations are present.
    """
    v = VertexGeminiConfig()
    optional_params = {}

    tools = v.map_function(
        value=[
            {"enterpriseWebSearch": {}},
            {"urlContext": {}},
        ],
        optional_params=optional_params,
    )

    assert len(tools) == 2
    tool_keys = [list(t.keys())[0] for t in tools]
    assert "enterpriseWebSearch" in tool_keys
    assert "url_context" in tool_keys


def test_vertex_ai_function_tools_with_code_execution_preserved():
    """
    Test that code_execution is NOT dropped when mixed with function declarations.
    Only search tools should be dropped.
    """
    v = VertexGeminiConfig()
    optional_params = {}

    tools = v.map_function(
        value=[
            {"code_execution": {}},
            {
                "type": "function",
                "function": {"name": "my_func", "description": "A function"},
            },
        ],
        optional_params=optional_params,
    )

    assert len(tools) == 2
    tool_keys = set()
    for t in tools:
        tool_keys.update(t.keys())
    assert "function_declarations" in tool_keys
    assert "code_execution" in tool_keys


def test_vertex_ai_gemini3_tool_combination_no_drop():
    """
    Test that search tools are NOT dropped when include_server_side_tool_invocations
    is enabled (Gemini 3+ tool combination).
    """
    v = VertexGeminiConfig()
    optional_params = {"include_server_side_tool_invocations": True}

    tools = v.map_function(
        value=[
            {"enterpriseWebSearch": {}},
            {"urlContext": {}},
            {
                "type": "function",
                "function": {"name": "my_func", "description": "A function"},
            },
        ],
        optional_params=optional_params,
    )

    tool_keys = set()
    for t in tools:
        tool_keys.update(t.keys())
    assert "function_declarations" in tool_keys
    assert "enterpriseWebSearch" in tool_keys
    assert "url_context" in tool_keys
    assert len(tools) == 3


def test_get_optional_params_keeps_google_search_with_server_side_flag():
    """
    include_server_side_tool_invocations must be in non_default_params before
    map_openai_params runs (not only via add_provider_specific_params after).
    """
    from litellm.utils import get_optional_params

    optional_params = get_optional_params(
        model="gemini-3.1-pro-preview",
        custom_llm_provider="gemini",
        tools=[
            {"google_search": {}},
            {
                "type": "function",
                "function": {
                    "name": "send_message",
                    "description": "Send a message back",
                    "parameters": {
                        "type": "object",
                        "properties": {"message": {"type": "string"}},
                        "required": ["message"],
                    },
                },
            },
        ],
        include_server_side_tool_invocations=True,
    )

    assert optional_params.get("include_server_side_tool_invocations") is True
    tool_keys = set()
    for tool in optional_params.get("tools", []):
        tool_keys.update(tool.keys())
    assert "function_declarations" in tool_keys
    assert "googleSearch" in tool_keys


def test_map_openai_params_tools_before_include_server_side_flag():
    """
    Request bodies often list tools before include_server_side_tool_invocations.
    Search tools must not be dropped when the flag is present later in the dict.
    """
    v = VertexGeminiConfig()
    optional_params: dict = {}
    non_default_params = {
        "tools": [
            {"google_search": {}},
            {
                "type": "function",
                "function": {
                    "name": "send_message",
                    "description": "Send a message back",
                    "parameters": {
                        "type": "object",
                        "properties": {"message": {"type": "string"}},
                        "required": ["message"],
                    },
                },
            },
        ],
        "include_server_side_tool_invocations": True,
    }

    result = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model="gemini-3.1-pro-preview",
        drop_params=True,
    )

    assert result.get("include_server_side_tool_invocations") is True
    tool_keys = set()
    for tool in result.get("tools", []):
        tool_keys.update(tool.keys())
    assert "function_declarations" in tool_keys
    assert "googleSearch" in tool_keys


def test_vertex_ai_mixed_tools_and_web_search_options_drops_search():
    """
    When function tools and web_search_options are sent separately (Codex-style),
    search tools are dropped unless include_server_side_tool_invocations is set.
    """
    v = VertexGeminiConfig()
    optional_params: dict = {}
    non_default_params = {
        "tools": [
            {
                "type": "function",
                "function": {"name": "exec_command", "description": "Run a command"},
            }
        ],
        "web_search_options": {},
    }

    result = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model="gemini-2.5-flash",
        drop_params=True,
    )

    assert not result.get("include_server_side_tool_invocations")
    tool_keys = set()
    for tool in result.get("tools", []):
        tool_keys.update(tool.keys())
    assert "function_declarations" in tool_keys
    assert "googleSearch" not in tool_keys


_EXEC_FUNCTION: Final = {
    "name": "exec_command",
    "description": "Run a command",
    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
}
_EXEC_TOOL: Final = {"type": "function", "function": _EXEC_FUNCTION}
_SEARCH_NEXT_TO_FUNCTIONS: Final = {
    "web_search_tool": ({"tools": [{"type": "web_search"}, _EXEC_TOOL]}, "googleSearch"),
    "web_search_preview_tool": ({"tools": [_EXEC_TOOL, {"type": "web_search_preview"}]}, "googleSearch"),
    "google_search_tool": ({"tools": [{"googleSearch": {}}, _EXEC_TOOL]}, "googleSearch"),
    "url_context_tool": ({"tools": [_EXEC_TOOL, {"urlContext": {}}]}, "url_context"),
    "enterprise_web_search_tool": ({"tools": [{"enterpriseWebSearch": {}}, _EXEC_TOOL]}, "enterpriseWebSearch"),
    "web_search_options": ({"tools": [_EXEC_TOOL], "web_search_options": {}}, "googleSearch"),
    "functions_with_web_search_options": ({"functions": [_EXEC_FUNCTION], "web_search_options": {}}, "googleSearch"),
}
_PROVIDER_FOR_ROUTE: Final[Mapping[str, Literal["vertex_ai", "gemini"]]] = {"vertex": "vertex_ai", "studio": "gemini"}


def _mapped_request_body(
    route: Literal["vertex", "studio"],
    model: str,
    params: Mapping[str, object],
    drop_params: bool = False,
    preset: Mapping[str, object] = MappingProxyType({}),
) -> RequestBody:
    from litellm.llms.vertex_ai.gemini.transformation import transform_request_body

    optional_params: Final = _gemini_config(route).map_openai_params(
        non_default_params=deepcopy(dict(params)), optional_params=dict(preset), model=model, drop_params=drop_params
    )
    return transform_request_body(
        messages=[{"role": "user", "content": "Find the newest LiteLLM release, then echo it"}],
        model=model,
        optional_params=optional_params,
        custom_llm_provider=_PROVIDER_FOR_ROUTE[route],
        litellm_params={},
        cached_content=None,
    )


def _completion_request_body(
    route: Literal["vertex", "studio"], model: str, params: Mapping[str, object]
) -> RequestBody:
    from litellm.llms.vertex_ai.gemini.transformation import transform_request_body
    from litellm.utils import get_optional_params

    optional_params: Final = get_optional_params(
        model=model, custom_llm_provider=_PROVIDER_FOR_ROUTE[route], **deepcopy(dict(params))
    )
    return transform_request_body(
        messages=[{"role": "user", "content": "Find the newest LiteLLM release, then echo it"}],
        model=model,
        optional_params=optional_params,
        custom_llm_provider=_PROVIDER_FOR_ROUTE[route],
        litellm_params={},
        cached_content=None,
    )


def _tool_keys(body: RequestBody) -> frozenset[str]:
    return frozenset(key for tool in body.get("tools", []) for key in tool)


@pytest.mark.parametrize("model", ["gemini-3-flash-preview", "gemini-3.1-pro-preview"])
@pytest.mark.parametrize(("params", "search_key"), _SEARCH_NEXT_TO_FUNCTIONS.values(), ids=_SEARCH_NEXT_TO_FUNCTIONS)
@pytest.mark.parametrize("route", ["vertex", "studio"])
def test_gemini_3_keeps_search_tools_next_to_function_tools(
    route: Literal["vertex", "studio"],
    params: Mapping[str, object],
    search_key: str,
    model: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        body: Final = _mapped_request_body(route, model, params)

    assert _tool_keys(body) == {"function_declarations", search_key}
    assert body.get("toolConfig") == {"includeServerSideToolInvocations": True}
    assert "Dropping search tools" not in caplog.text


@pytest.mark.parametrize("route", ["vertex", "studio"])
def test_gemini_3_adds_the_server_side_flag_next_to_an_auto_tool_choice(route: Literal["vertex", "studio"]) -> None:
    function_only: Final = _mapped_request_body(
        route, "gemini-3-flash-preview", {"tools": [_EXEC_TOOL], "tool_choice": "auto"}
    )
    mixed: Final = _mapped_request_body(
        route,
        "gemini-3-flash-preview",
        {"tools": [_EXEC_TOOL], "web_search_options": {}, "tool_choice": "auto"},
    )

    assert _tool_keys(mixed) == {"function_declarations", "googleSearch"}
    assert mixed.get("toolConfig") == {**function_only.get("toolConfig", {}), "includeServerSideToolInvocations": True}


@pytest.mark.parametrize(
    "params", [params for params, _search_key in _SEARCH_NEXT_TO_FUNCTIONS.values()], ids=_SEARCH_NEXT_TO_FUNCTIONS
)
@pytest.mark.parametrize(
    "tool_choice",
    ["required", "none", {"type": "function", "function": {"name": "exec_command"}}],
    ids=["required", "none", "named_function"],
)
@pytest.mark.parametrize("build", [_mapped_request_body, _completion_request_body], ids=["mapped", "completion"])
@pytest.mark.parametrize("route", ["vertex", "studio"])
def test_gemini_3_drops_search_next_to_functions_when_tool_choice_pins_the_function_mode(
    route: Literal["vertex", "studio"],
    build: Callable[[Literal["vertex", "studio"], str, Mapping[str, object]], RequestBody],
    tool_choice: object,
    params: Mapping[str, object],
    caplog: pytest.LogCaptureFixture,
) -> None:
    function_only: Final = build(route, "gemini-3-flash-preview", {"tools": [_EXEC_TOOL], "tool_choice": tool_choice})
    with caplog.at_level(logging.WARNING):
        mixed: Final = build(route, "gemini-3-flash-preview", {**params, "tool_choice": tool_choice})

    assert _tool_keys(mixed) == {"function_declarations"}
    assert mixed.get("toolConfig") == function_only.get("toolConfig")
    assert "Dropping search tools" in caplog.text


@pytest.mark.parametrize("route", ["vertex", "studio"])
@pytest.mark.parametrize(
    "params",
    [{"tools": [_EXEC_TOOL]}, {"tools": [{"type": "web_search"}]}, {"web_search_options": {}}],
    ids=["function_tools_only", "search_tool_only", "web_search_options_only"],
)
def test_gemini_3_sends_no_server_side_flag_when_tools_do_not_mix(
    route: Literal["vertex", "studio"], params: Mapping[str, object]
) -> None:
    body: Final = _mapped_request_body(route, "gemini-3-flash-preview", params)

    assert body.get("tools")
    assert "toolConfig" not in body


@pytest.mark.parametrize(("params", "search_key"), _SEARCH_NEXT_TO_FUNCTIONS.values(), ids=_SEARCH_NEXT_TO_FUNCTIONS)
@pytest.mark.parametrize(
    ("route", "model"),
    [("vertex", "gemini-2.5-flash"), ("studio", "gemini-2.5-pro"), ("vertex", "4965075652664360960")],
    ids=["vertex_gemini_2", "studio_gemini_2", "vertex_fine_tuned_id"],
)
def test_search_tools_next_to_function_tools_still_drop_below_gemini_3(
    route: Literal["vertex", "studio"], model: str, params: Mapping[str, object], search_key: str
) -> None:
    body: Final = _mapped_request_body(route, model, params)

    assert _tool_keys(body) == {"function_declarations"}
    assert "toolConfig" not in body


_SEARCH_WITH_FUNCTIONS_MODEL: Final = "gemini-3.9-zeta"
_SEARCH_WITH_FUNCTIONS: Final = "supports_search_tools_with_functions"


@pytest.mark.parametrize(
    ("rows", "keeps_search"),
    [
        ({"{bare}": {_SEARCH_WITH_FUNCTIONS: False}}, False),
        ({"{provider}/{bare}": {_SEARCH_WITH_FUNCTIONS: False}}, False),
        ({"{provider}/{bare}": {"mode": "chat"}, "{bare}": {_SEARCH_WITH_FUNCTIONS: True}}, True),
        ({"{provider}/{bare}": {_SEARCH_WITH_FUNCTIONS: True}, "{bare}": {_SEARCH_WITH_FUNCTIONS: False}}, True),
        ({"{provider}/{bare}": {_SEARCH_WITH_FUNCTIONS: False}, "{bare}": {_SEARCH_WITH_FUNCTIONS: True}}, False),
        ({"{bare}": {"supports_function_calling": True}}, False),
        ({}, False),
    ],
    ids=[
        "bare_row_false",
        "route_row_false",
        "route_row_silent",
        "route_row_true_wins",
        "route_row_false_wins",
        "function_calling_alone",
        "no_rows",
    ],
)
@pytest.mark.parametrize("route", ["vertex", "studio"])
def test_search_stays_next_to_functions_only_when_the_cost_map_flags_the_model(
    route: Literal["vertex", "studio"],
    rows: Mapping[str, Mapping[str, object]],
    keeps_search: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key, row in rows.items():
        monkeypatch.setitem(
            litellm.model_cost,
            key.format(provider=_PROVIDER_FOR_ROUTE[route], bare=_SEARCH_WITH_FUNCTIONS_MODEL),
            dict(row),
        )

    body: Final = _mapped_request_body(
        route, _SEARCH_WITH_FUNCTIONS_MODEL, {"tools": [{"type": "web_search"}, _EXEC_TOOL]}
    )

    assert _tool_keys(body) == (
        {"function_declarations", "googleSearch"} if keeps_search else {"function_declarations"}
    )
    assert ("toolConfig" in body) is keeps_search


def _bills_searches_per_query(row: Mapping[str, object]) -> bool:
    return row.get("web_search_billing_unit") == "per_query" and bool(row.get("search_context_cost_per_query"))


@pytest.mark.parametrize(
    "cost_map", ["model_prices_and_context_window.json", "litellm/model_prices_and_context_window_backup.json"]
)
def test_every_row_that_keeps_search_next_to_functions_bills_each_search_query(cost_map: str) -> None:
    rows: Final = _MODEL_MAP_ADAPTER.validate_json((_REPO_ROOT / cost_map).read_bytes())
    flagged: Final = {name: row for name, row in rows.items() if row.get(_SEARCH_WITH_FUNCTIONS) is True}

    # Google bills Gemini 3+ grounding per search query, cloud.google.com/vertex-ai/generative-ai/pricing, 2026-11-21
    assert [name for name, row in flagged.items() if not _bills_searches_per_query(row)] == []


@pytest.fixture
def search_with_functions_model(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setitem(litellm.model_cost, _SEARCH_WITH_FUNCTIONS_MODEL, {_SEARCH_WITH_FUNCTIONS: True})
    return _SEARCH_WITH_FUNCTIONS_MODEL


@pytest.mark.parametrize("opt_out_key", ["include_server_side_tool_invocations", "includeServerSideToolInvocations"])
@pytest.mark.parametrize("opt_out_in", ["completion", "optional_params"])
@pytest.mark.parametrize("route", ["vertex", "studio"])
def test_gemini_3_drops_search_next_to_functions_when_the_caller_turns_server_side_tools_off(
    route: Literal["vertex", "studio"], opt_out_in: str, opt_out_key: str, search_with_functions_model: str
) -> None:
    tools: Final = {"tools": [{"type": "web_search"}, _EXEC_TOOL]}
    opt_out: Final = MappingProxyType({opt_out_key: False})
    body: Final = (
        _completion_request_body(route, search_with_functions_model, {**tools, **opt_out})
        if opt_out_in == "completion"
        else _mapped_request_body(route, search_with_functions_model, tools, preset=opt_out)
    )

    assert _tool_keys(body) == {"function_declarations"}
    assert "toolConfig" not in body


@pytest.mark.parametrize(
    "extra_body",
    [
        {"toolConfig": {"includeServerSideToolInvocations": False}},
        {"tool_config": {"include_server_side_tool_invocations": False}},
        {"toolConfig": {"functionCallingConfig": {"mode": "ANY"}}},
        {"toolConfig": {"function_calling_config": {"mode": "NONE"}}},
    ],
    ids=["flag_off", "snake_case_flag_off", "mode_any", "mode_none"],
)
@pytest.mark.parametrize("route", ["vertex", "studio"])
def test_gemini_3_drops_search_next_to_functions_when_the_extra_body_tool_config_opts_out(
    route: Literal["vertex", "studio"], extra_body: Mapping[str, object], search_with_functions_model: str
) -> None:
    body: Final = _completion_request_body(
        route, search_with_functions_model, {"tools": [{"type": "web_search"}, _EXEC_TOOL], "extra_body": extra_body}
    )

    assert _tool_keys(body) == {"function_declarations"}
    assert {key: value for key, value in body.items() if key in extra_body} == extra_body


@pytest.mark.parametrize(
    "extra_body",
    [
        {"toolConfig": {"includeServerSideToolInvocations": True}},
        {"toolConfig": {"functionCallingConfig": {"mode": "AUTO"}}},
        {"toolConfig": {"functionCallingConfig": {"mode": ["ANY"]}}},
        {"toolConfig": "ANY"},
    ],
    ids=["flag_on", "mode_auto", "unhashable_mode", "non_object_tool_config"],
)
@pytest.mark.parametrize("route", ["vertex", "studio"])
def test_gemini_3_keeps_search_next_to_functions_beside_an_extra_body_tool_config_that_does_not_opt_out(
    route: Literal["vertex", "studio"], extra_body: Mapping[str, object], search_with_functions_model: str
) -> None:
    body: Final = _completion_request_body(
        route, search_with_functions_model, {"tools": [{"type": "web_search"}, _EXEC_TOOL], "extra_body": extra_body}
    )

    assert _tool_keys(body) == {"function_declarations", "googleSearch"}


@pytest.mark.parametrize(
    ("tools", "kept_keys", "flagged"),
    [
        (
            ({"googleSearchRetrieval": {}}, {"googleSearch": {}}, _EXEC_TOOL),
            frozenset({"function_declarations", "googleSearch"}),
            True,
        ),
        (({"googleSearchRetrieval": {}}, _EXEC_TOOL), frozenset({"function_declarations"}), False),
    ],
    ids=["retrieval_and_search", "retrieval_only"],
)
@pytest.mark.parametrize("caller_flag", [False, True], ids=["no_caller_flag", "caller_flag_on"])
@pytest.mark.parametrize("drop_params_set", ["off", "per_call", "globally"])
@pytest.mark.parametrize("route", ["vertex", "studio"])
def test_gemini_3_keeps_search_retrieval_next_to_functions_only_for_a_caller_flag_without_drop_params(
    route: Literal["vertex", "studio"],
    tools: tuple[object, ...],
    kept_keys: frozenset[str],
    flagged: bool,
    caller_flag: bool,
    drop_params_set: str,
    search_with_functions_model: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params: Final = {"tools": list(tools), **({"include_server_side_tool_invocations": True} if caller_flag else {})}
    if drop_params_set == "globally":
        monkeypatch.setattr(litellm, "drop_params", True)
    body: Final = _mapped_request_body(
        route, search_with_functions_model, params, drop_params=drop_params_set == "per_call"
    )

    keeps_retrieval: Final = caller_flag and drop_params_set == "off"
    assert _tool_keys(body) == kept_keys | ({"googleSearchRetrieval"} if keeps_retrieval else frozenset())
    assert ("toolConfig" in body) is (flagged or caller_flag)


def test_vertex_ai_openai_web_search_tool_transformation():
    """
    Test that OpenAI-style web_search and web_search_preview tools are transformed to googleSearch.

    This fixes the issue where passing OpenAI-style web search tools like:
        {"type": "web_search"} or {"type": "web_search_preview"}
    would be silently ignored (the request succeeds but grounding is not applied).

    The fix transforms these to Gemini's googleSearch tool.

    Input:
        value=[{"type": "web_search"}]

    Expected Output:
        tools=[{"googleSearch": {}}]
    """
    v = VertexGeminiConfig()
    optional_params = {}

    # Test web_search transformation
    tools = v.map_function(value=[{"type": "web_search"}], optional_params=optional_params)

    assert len(tools) == 1, f"Expected 1 Tool object, got {len(tools)}"
    assert "googleSearch" in tools[0], f"Expected googleSearch in tool, got {tools[0].keys()}"
    assert tools[0]["googleSearch"] == {}, f"Expected empty googleSearch config, got {tools[0]['googleSearch']}"


def test_vertex_ai_openai_web_search_preview_tool_transformation():
    """
    Test that OpenAI-style web_search_preview tool is transformed to googleSearch.

    Input:
        value=[{"type": "web_search_preview"}]

    Expected Output:
        tools=[{"googleSearch": {}}]
    """
    v = VertexGeminiConfig()
    optional_params = {}

    # Test web_search_preview transformation
    tools = v.map_function(value=[{"type": "web_search_preview"}], optional_params=optional_params)

    assert len(tools) == 1, f"Expected 1 Tool object, got {len(tools)}"
    assert "googleSearch" in tools[0], f"Expected googleSearch in tool, got {tools[0].keys()}"
    assert tools[0]["googleSearch"] == {}, f"Expected empty googleSearch config, got {tools[0]['googleSearch']}"


def test_vertex_ai_openai_web_search_with_function_tools():
    """
    Test that when OpenAI-style web_search tool (transformed to googleSearch)
    is mixed with function tools, search tools are dropped to avoid Vertex AI
    400 error: "Multiple tools are supported only when they are all search tools."

    Input:
        value=[
            {"type": "web_search"},
            {"type": "function", "function": {"name": "get_weather", "description": "Get weather"}},
        ]

    Expected Output:
        tools=[
            {"function_declarations": [{"name": "get_weather", "description": "Get weather"}]},
        ]
    """
    v = VertexGeminiConfig()
    optional_params = {}

    tools = v.map_function(
        value=[
            {"type": "web_search"},
            {
                "type": "function",
                "function": {"name": "get_weather", "description": "Get weather"},
            },
        ],
        optional_params=optional_params,
    )

    # Should have 1 Tool object: function declarations only
    # googleSearch (from web_search) is dropped to avoid Vertex AI 400 error
    assert len(tools) == 1, f"Expected 1 Tool object, got {len(tools)}"

    func_tool = tools[0]
    assert "function_declarations" in func_tool
    assert func_tool["function_declarations"][0]["name"] == "get_weather"


def test_vertex_ai_multiple_function_declarations_grouped():
    """
    Test that multiple function declarations are grouped in ONE Tool object.

    Function declarations are the exception - they CAN be grouped together
    in a single Tool object (up to 512 declarations).

    Input:
        value=[
            {"type": "function", "function": {"name": "func1", "description": "First function"}},
            {"type": "function", "function": {"name": "func2", "description": "Second function"}},
        ]

    Expected Output:
        tools=[
            {
                "function_declarations": [
                    {"name": "func1", "description": "First function"},
                    {"name": "func2", "description": "Second function"},
                ]
            }
        ]
    """
    v = VertexGeminiConfig()
    optional_params = {}

    tools = v.map_function(
        value=[
            {
                "type": "function",
                "function": {"name": "func1", "description": "First function"},
            },
            {
                "type": "function",
                "function": {"name": "func2", "description": "Second function"},
            },
        ],
        optional_params=optional_params,
    )

    # Should have only 1 Tool object (function declarations grouped)
    assert len(tools) == 1, f"Expected 1 Tool object for grouped functions, got {len(tools)}"

    # Should contain function_declarations with 2 functions
    assert "function_declarations" in tools[0]
    assert len(tools[0]["function_declarations"]) == 2

    # Verify function names
    func_names = [f["name"] for f in tools[0]["function_declarations"]]
    assert "func1" in func_names
    assert "func2" in func_names


def test_gemini_3_flash_preview_token_usage_fallback():
    """Test fallback logic when candidatesTokensDetails is missing (e.g. Gemini 3 Flash Preview)."""
    v = VertexGeminiConfig()

    usage_metadata_dict = {
        "promptTokenCount": 2145,
        "candidatesTokenCount": 509,
        "totalTokenCount": 2654,
        # candidatesTokensDetails intentionally omitted
    }

    completion_response = {"usageMetadata": usage_metadata_dict}
    result = v.calculate_usage(completion_response=completion_response)

    assert result.completion_tokens == 509
    assert result.prompt_tokens == 2145
    assert result.total_tokens == 2654

    # Text tokens should be derived from candidatesTokenCount
    assert result.completion_tokens_details is not None
    assert result.completion_tokens_details.text_tokens == 509
    assert result.completion_tokens_details.image_tokens is None
    assert result.completion_tokens_details.audio_tokens is None


def test_gemini_no_reasoning_fallback():
    """Test fallback when reasoning_effort is absent and details are missing."""
    v = VertexGeminiConfig()

    usage_metadata_dict = {
        "promptTokenCount": 100,
        "candidatesTokenCount": 264,
        "totalTokenCount": 364,
    }

    completion_response = {"usageMetadata": usage_metadata_dict}
    result = v.calculate_usage(completion_response=completion_response)

    assert result.completion_tokens == 264
    assert result.completion_tokens_details is not None
    assert result.completion_tokens_details.text_tokens == 264
    assert (
        result.completion_tokens_details.reasoning_tokens is None
        or result.completion_tokens_details.reasoning_tokens == 0
    )


def test_gemini_token_usage_standard_response():
    """Verify that standard responses with details are computed correctly and not overwritten."""
    v = VertexGeminiConfig()

    usage_metadata_dict = {
        "promptTokenCount": 100,
        "candidatesTokenCount": 50,
        "totalTokenCount": 150,
        "candidatesTokensDetails": [
            {"modality": "TEXT", "tokenCount": 40},
            {"modality": "IMAGE", "tokenCount": 10},
        ],
    }

    completion_response = {"usageMetadata": usage_metadata_dict}
    result = v.calculate_usage(completion_response=completion_response)

    assert result.completion_tokens == 50
    assert result.completion_tokens_details.text_tokens == 40
    assert result.completion_tokens_details.image_tokens == 10


def test_gemini_image_gen_usage_metadata_prompt_vs_completion_separation():
    """
    Test that image generation models correctly separate prompt and completion token details.

    This is a regression test for the bug where prompt_tokens_details.image_tokens
    was incorrectly set to the completion's image token count instead of 0.

    Scenario: Text-only prompt generates an image response
    - Input: Text prompt (no images)
    - Output: Generated image + text description

    Expected behavior:
    - prompt_tokens_details.image_tokens should be 0 (text-only input)
    - completion_tokens_details.image_tokens should be 1290 (generated image)

    Bug behavior (before fix):
    - prompt_tokens_details.image_tokens was 1290 (incorrect!)
    - completion_tokens_details.image_tokens was 1290 (correct)

    The bug was caused by reusing the same variables (image_tokens, audio_tokens, text_tokens)
    for both prompt and completion token details.
    """
    v = VertexGeminiConfig()

    # Simulate Gemini image generation model response metadata
    # User sends text-only prompt, model generates image + text
    usage_metadata_dict = {
        "promptTokenCount": 101,
        "candidatesTokenCount": 1290,
        "totalTokenCount": 1391,
        # Prompt is text-only (no image tokens in input)
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 101}],
        # Response contains generated image + text
        "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 1290}],
    }

    completion_response = {"usageMetadata": usage_metadata_dict}
    result = v.calculate_usage(completion_response=completion_response)

    # Verify basic token counts
    assert result.prompt_tokens == 101
    assert result.completion_tokens == 1290
    assert result.total_tokens == 1391

    # CRITICAL: Prompt tokens details should show NO image tokens (text-only input)
    assert result.prompt_tokens_details.text_tokens == 101, "Prompt text tokens should be 101"
    assert result.prompt_tokens_details.image_tokens is None, (
        "Prompt image tokens should be None (text-only input, no images in prompt)"
    )
    assert result.prompt_tokens_details.audio_tokens is None, "Prompt audio tokens should be None"

    # Completion tokens details should show the generated image tokens
    assert result.completion_tokens_details.image_tokens == 1290, (
        "Completion image tokens should be 1290 (generated image)"
    )

    # Verify text_tokens is auto-calculated for completion
    # candidatesTokenCount (1290) - image_tokens (1290) = 0
    assert result.completion_tokens_details.text_tokens == 0, "Completion text tokens should be 0 (image-only response)"


def test_file_object_detail_parameter():
    """Test that detail parameter works for type: file objects (Issue #19026)"""
    from litellm.llms.vertex_ai.gemini.transformation import (
        gemini_convert_messages_with_history,
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in this video?"},
                {
                    "type": "file",
                    "file": {
                        "file_id": "https://example.com/video.mp4",
                        "format": "video/mp4",
                        "detail": "low",
                    },
                },
            ],
        }
    ]

    contents = gemini_convert_messages_with_history(messages=messages, model="gemini-3-pro-preview")

    # Verify media_resolution is set for file objects
    assert len(contents) == 1
    assert len(contents[0]["parts"]) == 2  # text + file

    # Find the file part
    file_part = None
    for part in contents[0]["parts"]:
        if "file_data" in part:
            file_part = part
            break

    assert file_part is not None, "File part should exist"
    assert "media_resolution" in file_part, "media_resolution should be set for file objects"
    assert file_part["media_resolution"] == {"level": "MEDIA_RESOLUTION_LOW"}


def test_video_metadata_fps():
    """Test fps parameter in video_metadata (Issue #19026)"""
    from litellm.llms.vertex_ai.gemini.transformation import (
        gemini_convert_messages_with_history,
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Analyze this video"},
                {
                    "type": "file",
                    "file": {
                        "file_id": "gs://bucket/video.mp4",
                        "format": "video/mp4",
                        "video_metadata": {"fps": 5},
                    },
                },
            ],
        }
    ]

    contents = gemini_convert_messages_with_history(messages=messages, model="gemini-3-pro-preview")

    # Find the file part
    file_part = None
    for part in contents[0]["parts"]:
        if "file_data" in part:
            file_part = part
            break

    assert file_part is not None
    assert "video_metadata" in file_part, "video_metadata should be present"
    assert file_part["video_metadata"]["fps"] == 5


def test_video_metadata_complete():
    """Test all video_metadata fields: fps, start_offset, end_offset (Issue #19026)"""
    from litellm.llms.vertex_ai.gemini.transformation import (
        gemini_convert_messages_with_history,
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Analyze this video clip"},
                {
                    "type": "file",
                    "file": {
                        "file_id": "gs://bucket/video.mp4",
                        "format": "video/mp4",
                        "video_metadata": {
                            "start_offset": "10s",
                            "end_offset": "60s",
                            "fps": 5,
                        },
                    },
                },
            ],
        }
    ]

    contents = gemini_convert_messages_with_history(messages=messages, model="gemini-3-pro-preview")

    # Find the file part
    file_part = None
    for part in contents[0]["parts"]:
        if "file_data" in part:
            file_part = part
            break

    assert file_part is not None
    assert "video_metadata" in file_part

    # Verify field name conversion: snake_case -> camelCase
    vm = file_part["video_metadata"]
    assert vm["startOffset"] == "10s", "start_offset should be converted to startOffset"
    assert vm["endOffset"] == "60s", "end_offset should be converted to endOffset"
    assert vm["fps"] == 5, "fps should remain unchanged"


def test_detail_and_video_metadata_combined():
    """Test using both detail and video_metadata together (Issue #19026)"""
    from litellm.llms.vertex_ai.gemini.transformation import (
        gemini_convert_messages_with_history,
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Analyze video"},
                {
                    "type": "file",
                    "file": {
                        "file_id": "https://example.com/video.mp4",
                        "format": "video/mp4",
                        "detail": "high",
                        "video_metadata": {"fps": 10},
                    },
                },
            ],
        }
    ]

    contents = gemini_convert_messages_with_history(messages=messages, model="gemini-3-pro-preview")

    # Find the file part
    file_part = None
    for part in contents[0]["parts"]:
        if "file_data" in part:
            file_part = part
            break

    assert file_part is not None
    assert "media_resolution" in file_part
    assert file_part["media_resolution"] == {"level": "MEDIA_RESOLUTION_HIGH"}
    assert "video_metadata" in file_part
    assert file_part["video_metadata"]["fps"] == 10


def test_new_detail_levels():
    """Test new detail levels: medium and ultra_high (Issue #19026)"""
    from litellm.llms.vertex_ai.gemini.transformation import (
        _convert_detail_to_media_resolution_enum,
        gemini_convert_messages_with_history,
    )

    # Test mapping function
    assert _convert_detail_to_media_resolution_enum("low") == {"level": "MEDIA_RESOLUTION_LOW"}
    assert _convert_detail_to_media_resolution_enum("medium") == {"level": "MEDIA_RESOLUTION_MEDIUM"}
    assert _convert_detail_to_media_resolution_enum("high") == {"level": "MEDIA_RESOLUTION_HIGH"}
    assert _convert_detail_to_media_resolution_enum("ultra_high") == {"level": "MEDIA_RESOLUTION_ULTRA_HIGH"}

    # Test with actual message transformation
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "file_id": "https://example.com/video.mp4",
                        "format": "video/mp4",
                        "detail": "medium",
                    },
                }
            ],
        }
    ]

    contents = gemini_convert_messages_with_history(messages=messages, model="gemini-3-pro-preview")

    file_part = None
    for part in contents[0]["parts"]:
        if "file_data" in part:
            file_part = part
            break

    assert file_part is not None
    assert file_part["media_resolution"] == {"level": "MEDIA_RESOLUTION_MEDIUM"}


def test_video_metadata_supported_for_all_gemini_models():
    """Test that video_metadata is applied for all Gemini models (Issue #25474)"""
    from litellm.llms.vertex_ai.gemini.transformation import (
        gemini_convert_messages_with_history,
    )

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "file_id": "https://example.com/video.mp4",
                        "format": "video/mp4",
                        "detail": "high",
                        "video_metadata": {"fps": 5},
                    },
                }
            ],
        }
    ]

    for model in [
        "gemini-1.5-pro",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-3-pro-preview",
    ]:
        contents = gemini_convert_messages_with_history(messages=messages, model=model)

        file_part = None
        for part in contents[0]["parts"]:
            if "file_data" in part:
                file_part = part
                break

        assert file_part is not None, f"{model}: file part should exist"
        assert "video_metadata" in file_part, f"{model}: video_metadata should be present"
        assert file_part["video_metadata"]["fps"] == 5, f"{model}: fps should be 5"

    # Per-part media_resolution is Gemini 3+ only; 2.x uses generation_config global
    for model in ["gemini-3-pro-preview"]:
        contents = gemini_convert_messages_with_history(messages=messages, model=model)
        file_part = next(p for p in contents[0]["parts"] if "file_data" in p)
        assert "media_resolution" in file_part, f"{model}: media_resolution should be present"

    for model in ["gemini-1.5-pro", "gemini-2.5-flash", "gemini-2.5-pro"]:
        contents = gemini_convert_messages_with_history(messages=messages, model=model)
        file_part = next(p for p in contents[0]["parts"] if "file_data" in p)
        assert "media_resolution" not in file_part, f"{model}: per-part media_resolution should not be set"


def test_chunk_parser_handles_prompt_feedback_block():
    """Test chunk_parser correctly handles promptFeedback.blockReason"""
    from unittest.mock import Mock

    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    # Arrange - mock a blocked response
    blocked_chunk = {
        "promptFeedback": {
            "blockReason": "PROHIBITED_CONTENT",
            "blockReasonMessage": "The prompt is blocked due to prohibited contents",
        },
        "responseId": "test_response_id",
        "modelVersion": "gemini-3-pro-preview",
    }

    logging_obj = Mock()
    logging_obj.optional_params = {}

    streaming_obj = ModelResponseIterator(streaming_response=iter([]), sync_stream=True, logging_obj=logging_obj)

    # Act
    result = streaming_obj.chunk_parser(blocked_chunk)

    # Assert
    assert result is not None, "Result should not be None"
    assert len(result.choices) == 1, "Should have exactly one choice"
    assert result.choices[0].finish_reason == "content_filter", (
        f"finish_reason should be content_filter, got {result.choices[0].finish_reason}"
    )
    assert result.choices[0].delta.content is None, "content should be None"


def test_chunk_parser_handles_prompt_feedback_safety_block():
    """Test chunk_parser handles different blockReason types (SAFETY)"""
    from unittest.mock import Mock

    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    # Arrange - mock a SAFETY blocked response
    blocked_chunk = {
        "promptFeedback": {
            "blockReason": "SAFETY",
            "blockReasonMessage": "The prompt is blocked due to safety concerns",
        },
        "responseId": "test_safety_response_id",
    }

    logging_obj = Mock()
    logging_obj.optional_params = {}

    streaming_obj = ModelResponseIterator(streaming_response=iter([]), sync_stream=True, logging_obj=logging_obj)

    # Act
    result = streaming_obj.chunk_parser(blocked_chunk)

    # Assert
    assert result is not None
    assert len(result.choices) == 1
    assert result.choices[0].finish_reason == "content_filter"


def test_chunk_parser_handles_prompt_feedback_block_with_usage():
    """Test chunk_parser correctly extracts usageMetadata when promptFeedback.blockReason is present"""
    from unittest.mock import Mock

    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    blocked_chunk = {
        "promptFeedback": {
            "blockReason": "PROHIBITED_CONTENT",
            "blockReasonMessage": "The prompt is blocked due to prohibited contents",
        },
        "responseId": "test_response_id_with_usage",
        "modelVersion": "gemini-3-pro-preview",
        "usageMetadata": {
            "promptTokenCount": 8175,
            "candidatesTokenCount": 0,
            "totalTokenCount": 8175,
        },
    }

    logging_obj = Mock()
    logging_obj.optional_params = {}

    streaming_obj = ModelResponseIterator(streaming_response=iter([]), sync_stream=True, logging_obj=logging_obj)

    result = streaming_obj.chunk_parser(blocked_chunk)

    assert result is not None, "Result should not be None"
    assert len(result.choices) == 1, "Should have exactly one choice"
    assert result.choices[0].finish_reason == "content_filter", (
        f"finish_reason should be content_filter, got {result.choices[0].finish_reason}"
    )
    assert result.choices[0].delta.content is None, "content should be None"
    assert hasattr(result, "usage"), "result should have usage attribute"
    assert result.usage is not None, "usage should not be None"
    assert result.usage.prompt_tokens == 8175, f"prompt_tokens should be 8175, got {result.usage.prompt_tokens}"
    assert result.usage.completion_tokens == 0, f"completion_tokens should be 0, got {result.usage.completion_tokens}"
    assert result.usage.total_tokens == 8175, f"total_tokens should be 8175, got {result.usage.total_tokens}"


def test_vertex_ai_traffic_type_preserved_in_hidden_params_streaming():
    """Test trafficType is preserved in _hidden_params for streaming."""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    chunk = {
        "candidates": [{"content": {"parts": [{"text": "Hello"}]}}],
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 200,
            "totalTokenCount": 300,
            "trafficType": "ON_DEMAND",
        },
    }

    iterator = ModelResponseIterator(streaming_response=[], sync_stream=True, logging_obj=MagicMock())
    result = iterator.chunk_parser(chunk)

    assert result._hidden_params["provider_specific_fields"]["traffic_type"] == "ON_DEMAND"


def test_vertex_ai_traffic_type_preserved_in_hidden_params_non_streaming():
    """Test trafficType is preserved in _hidden_params for non-streaming."""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    completion_response = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Hello"}], "role": "model"},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 50,
            "candidatesTokenCount": 100,
            "totalTokenCount": 150,
            "trafficType": "PROVISIONED_THROUGHPUT",
        },
    }

    raw_response = MagicMock()
    raw_response.json.return_value = completion_response

    result = VertexGeminiConfig().transform_response(
        model="gemini-pro",
        raw_response=raw_response,
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[],
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert result._hidden_params["provider_specific_fields"]["traffic_type"] == "PROVISIONED_THROUGHPUT"


def test_vertex_ai_service_tier_streaming():
    """Test service_tier is preserved in model_response from headers for streaming."""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    chunk = {
        "candidates": [{"content": {"parts": [{"text": "Hello"}]}}],
    }

    iterator = ModelResponseIterator(
        streaming_response=[],
        sync_stream=True,
        logging_obj=MagicMock(),
        response_headers={"x-gemini-service-tier": "FLEX"},
    )
    # Undefined when usageMetadata is missing
    result = iterator.chunk_parser(chunk)

    # But definitely set when usageMetadata is present
    chunk_with_usage = {
        "candidates": [{"content": {"parts": [{"text": "hi"}]}}],
        "usageMetadata": {
            "promptTokenCount": 1,
            "candidatesTokenCount": 1,
            "totalTokenCount": 2,
        },
    }
    result_with_usage = iterator.chunk_parser(chunk_with_usage)
    assert result_with_usage.service_tier == "flex"


def test_vertex_ai_service_tier_non_streaming():
    """Test service_tier is preserved in model_response from headers for non-streaming."""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    completion_response = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Hello"}], "role": "model"},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 50,
            "candidatesTokenCount": 100,
            "totalTokenCount": 150,
        },
    }

    raw_response = MagicMock()
    raw_response.json.return_value = completion_response
    raw_response.headers = {"x-gemini-service-tier": "FLEX"}

    result = VertexGeminiConfig().transform_response(
        model="gemini-pro",
        raw_response=raw_response,
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[],
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert result.service_tier == "flex"


def test_vertex_ai_traffic_type_surfaced_in_responses_api():
    """Test trafficType is surfaced as provider_specific_fields in ResponsesAPIResponse."""
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    # Create a ModelResponse with provider_specific_fields in _hidden_params
    from litellm.types.utils import Choices, Message

    model_response = ModelResponse()
    model_response._hidden_params["provider_specific_fields"] = {"traffic_type": "ON_DEMAND"}
    model_response.choices = [
        Choices(
            message=Message(content="Hello", role="assistant"),
            finish_reason="stop",
            index=0,
        )
    ]

    responses_api_response = (
        LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
            request_input="test",
            chat_completion_response=model_response,
            responses_api_request={},
        )
    )

    assert responses_api_response.provider_specific_fields["traffic_type"] == "ON_DEMAND"


def test_vertex_ai_web_search_options_parameter():
    """
    Test that web_search_options parameter is transformed to googleSearch tool.

    When a user provides web_search_options as a parameter (not as a tool in the tools array),
    it should be transformed to Gemini's googleSearch tool.

    This is important for the /v1/messages -> chat/completions -> Gemini flow:
    - Anthropic web search tool -> web_search_options parameter -> Gemini googleSearch tool

    Input (optional_params):
        {"web_search_options": {}}

    Expected Output:
        tools=[{"googleSearch": {}}]
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    v = VertexGeminiConfig()

    # Simulate the map_openai_params flow
    optional_params = {}

    # When web_search_options is present, it should be mapped to a tool
    web_search_options = {}
    _tools = v.map_web_search_options(web_search_options)

    # Verify the tool is a googleSearch tool
    assert "googleSearch" in _tools, f"Expected googleSearch in tool, got {_tools.keys()}"
    assert _tools["googleSearch"] == {}, f"Expected empty googleSearch config, got {_tools['googleSearch']}"


def test_vertex_ai_web_search_options_in_map_openai_params():
    """
    Test that web_search_options is properly handled in map_openai_params.

    This tests the full flow where web_search_options parameter is converted
    to a googleSearch tool and added to optional_params.

    Input:
        optional_params with web_search_options: {}

    Expected:
        optional_params should have tools with googleSearch
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    v = VertexGeminiConfig()

    # Simulate optional_params passed to map_openai_params
    optional_params = {"web_search_options": {}}

    # Call the transformation that happens in map_openai_params
    # Lines 1075-1079 in vertex_and_google_ai_studio_gemini.py (after fix)
    web_search_value = optional_params.get("web_search_options")
    if isinstance(web_search_value, dict):  # Fixed: removed 'value and' check to support empty dicts
        _tools = v.map_web_search_options(web_search_value)
        # Simulate _add_tools_to_optional_params
        optional_params = v.add_tools_to_optional_params(optional_params, [_tools])

    # Remove web_search_options as it's been transformed
    optional_params.pop("web_search_options", None)

    # Verify the transformation
    assert "tools" in optional_params, "tools should be added to optional_params"
    assert len(optional_params["tools"]) == 1, "Should have exactly one tool"
    assert "googleSearch" in optional_params["tools"][0], "Tool should be googleSearch"
    assert optional_params["tools"][0]["googleSearch"] == {}, "googleSearch should be empty config"
    assert "web_search_options" not in optional_params, "web_search_options should be removed after transformation"


def test_vertex_ai_service_tier_in_map_openai_params():
    """Test that service_tier is correctly mapped to optional_params."""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    v = VertexGeminiConfig()

    optional_params = {}
    non_default_params = {"service_tier": "FLEX"}

    result = v.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model="gemini-3-pro-preview",
        drop_params=True,
    )

    assert result["service_tier"] == "flex"

    optional_params_prefixed = {}
    non_default_params_prefixed = {"service_tier": "SERVICE_TIER_PRIORITY"}

    result_prefixed = v.map_openai_params(
        non_default_params=non_default_params_prefixed,
        optional_params=optional_params_prefixed,
        model="gemini-3-pro-preview",
        drop_params=True,
    )

    assert result_prefixed["service_tier"] == "priority"

    optional_params_auto = {}
    non_default_params_auto = {"service_tier": "auto"}

    result_auto = v.map_openai_params(
        non_default_params=non_default_params_auto,
        optional_params=optional_params_auto,
        model="gemini-3-pro-preview",
        drop_params=True,
    )

    assert "service_tier" not in result_auto

    optional_params_auto_upper = {}
    non_default_params_auto_upper = {"service_tier": "AUTO"}

    result_auto_upper = v.map_openai_params(
        non_default_params=non_default_params_auto_upper,
        optional_params=optional_params_auto_upper,
        model="gemini-3-pro-preview",
        drop_params=True,
    )

    assert "service_tier" not in result_auto_upper


@pytest.mark.parametrize("config", [VertexGeminiConfig(), GoogleAIStudioGeminiConfig()])
@pytest.mark.parametrize("service_tier", ["turbo", "scale"])
def test_vertex_ai_unknown_service_tier_answers_400(config: VertexGeminiConfig, service_tier: str) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match=f"Invalid `service_tier`: '{service_tier}'") as raised:
        config.map_openai_params(
            non_default_params={"service_tier": service_tier},
            optional_params={},
            model="gemini-2.5-flash",
            drop_params=False,
        )

    assert "'standard_only'" in str(raised.value)


@pytest.mark.parametrize(("global_drop_params", "drop_params"), [(False, True), (True, False)])
def test_vertex_ai_unknown_service_tier_is_dropped_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, global_drop_params: bool, drop_params: bool
) -> None:
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)

    mapped: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"service_tier": "turbo"},
        optional_params={},
        model="gemini-2.5-flash",
        drop_params=drop_params,
    )

    assert "service_tier" not in mapped


_GENERATE_CONTENT_RESPONSE: Final = {
    "candidates": [{"content": {"role": "model", "parts": [{"text": "Hi"}]}, "finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
}


@pytest.fixture
def _cached_vertex_credentials(monkeypatch: pytest.MonkeyPatch) -> str:
    credential_key: Final = "test-vertex-service-tier-credentials"
    monkeypatch.setitem(
        vertex_chat_completion._credentials_project_mapping,
        (credential_key, "test-project"),
        (Credentials(token="test-vertex-token"), "test-project"),
    )
    return credential_key


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("model", "service_tier", "shared_request_type", "body_service_tier"),
    [
        ("vertex_ai/gemini-2.5-flash", "priority", "priority", None),
        ("vertex_ai/gemini-2.5-flash", "FLEX", "flex", None),
        ("vertex_ai/gemini-2.5-flash", "SERVICE_TIER_PRIORITY", "priority", None),
        ("vertex_ai/gemini-2.5-flash", "standard", None, None),
        ("vertex_ai/gemini-2.5-flash", "default", None, None),
        ("vertex_ai/gemini-2.5-flash", "auto", None, None),
        ("vertex_ai/gemini-2.5-flash", "standard_only", None, None),
        ("vertex_ai_beta/gemini-2.5-flash", "flex", "flex", None),
        ("gemini/gemini-2.5-flash", "PRIORITY", None, "priority"),
        ("gemini/gemini-2.5-flash", "standard", None, "standard"),
        ("gemini/gemini-2.5-flash", "auto", None, "priority"),
        ("gemini/gemini-2.5-flash", "default", None, "standard"),
        ("gemini/gemini-2.5-flash", "unspecified", None, None),
        ("gemini/gemini-2.5-flash", "SERVICE_TIER_STANDARD_ONLY", None, "standard"),
    ],
)
def test_service_tier_reaches_vertex_as_headers_and_ai_studio_as_body(
    respx_mock: respx.MockRouter,
    _cached_vertex_credentials: str,
    model: str,
    service_tier: str,
    shared_request_type: str | None,
    body_service_tier: str | None,
) -> None:
    route: Final = respx_mock.post(
        url__regex=r"https://(aiplatform|generativelanguage)\.googleapis\.com/.*:generateContent.*"
    ).mock(return_value=httpx.Response(200, json=_GENERATE_CONTENT_RESPONSE))

    is_ai_studio: Final = model.startswith("gemini/")
    completion(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        service_tier=service_tier,
        api_key="test-api-key" if is_ai_studio else None,
        vertex_credentials=None if is_ai_studio else _cached_vertex_credentials,
        vertex_project="test-project",
        vertex_location="global",
        client=HTTPHandler(),
    )

    sent: Final = route.calls.last.request
    assert json.loads(sent.content).get("serviceTier") == body_service_tier
    assert sent.headers.get("X-Vertex-AI-LLM-Shared-Request-Type") == shared_request_type
    assert sent.headers.get("X-Vertex-AI-LLM-Request-Type") is None


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    "caller_header_name", ["x-vertex-ai-llm-shared-request-type", "X-VERTEX-AI-LLM-SHARED-REQUEST-TYPE"]
)
def test_caller_tier_header_in_any_case_replaces_the_service_tier_header(
    respx_mock: respx.MockRouter, _cached_vertex_credentials: str, caller_header_name: str
) -> None:
    route: Final = respx_mock.post(url__regex=r"https://aiplatform\.googleapis\.com/.*:generateContent.*").mock(
        return_value=httpx.Response(200, json=_GENERATE_CONTENT_RESPONSE)
    )

    completion(
        model="vertex_ai/gemini-2.5-flash",
        messages=[{"role": "user", "content": "Hello"}],
        service_tier="flex",
        extra_headers={caller_header_name: "priority"},
        vertex_credentials=_cached_vertex_credentials,
        vertex_project="test-project",
        vertex_location="global",
        client=HTTPHandler(),
    )

    sent: Final = route.calls.last.request
    assert sent.headers.get_list("X-Vertex-AI-LLM-Shared-Request-Type") == ["priority"]


@pytest.mark.respx(assert_all_called=True)
def test_caller_request_type_header_rides_along_with_the_service_tier_header(
    respx_mock: respx.MockRouter, _cached_vertex_credentials: str
) -> None:
    route: Final = respx_mock.post(url__regex=r"https://aiplatform\.googleapis\.com/.*:generateContent.*").mock(
        return_value=httpx.Response(200, json=_GENERATE_CONTENT_RESPONSE)
    )

    completion(
        model="vertex_ai/gemini-2.5-flash",
        messages=[{"role": "user", "content": "Hello"}],
        service_tier="priority",
        extra_headers={"X-Vertex-AI-LLM-Request-Type": "shared"},
        vertex_credentials=_cached_vertex_credentials,
        vertex_project="test-project",
        vertex_location="global",
        client=HTTPHandler(),
    )

    sent: Final = route.calls.last.request
    assert sent.headers.get_list("X-Vertex-AI-LLM-Request-Type") == ["shared"]
    assert sent.headers.get_list("X-Vertex-AI-LLM-Shared-Request-Type") == ["priority"]


def _vertex_response_with_traffic_type(traffic_type: str) -> dict[str, object]:
    return {
        **_GENERATE_CONTENT_RESPONSE,
        "usageMetadata": {
            "promptTokenCount": 1,
            "candidatesTokenCount": 1,
            "totalTokenCount": 2,
            "trafficType": traffic_type,
        },
    }


_SERVED_TIER_BY_TRAFFIC_TYPE: Final = pytest.mark.parametrize(
    ("traffic_type", "served_tier"),
    [
        ("ON_DEMAND", "default"),
        ("ON_DEMAND_PRIORITY", "priority"),
        ("ON_DEMAND_FLEX", "flex"),
        ("FLEX", "flex"),
        ("BATCH", "flex"),
        ("PROVISIONED_THROUGHPUT", "default"),
    ],
)


@pytest.mark.respx(assert_all_called=True)
@_SERVED_TIER_BY_TRAFFIC_TYPE
def test_vertex_response_reports_the_served_tier_from_traffic_type(
    respx_mock: respx.MockRouter, _cached_vertex_credentials: str, traffic_type: str, served_tier: str | None
) -> None:
    respx_mock.post(url__regex=r"https://aiplatform\.googleapis\.com/.*:generateContent.*").mock(
        return_value=httpx.Response(200, json=_vertex_response_with_traffic_type(traffic_type))
    )

    response: Final = completion(
        model="vertex_ai/gemini-2.5-flash",
        messages=[{"role": "user", "content": "Hello"}],
        service_tier="priority",
        vertex_credentials=_cached_vertex_credentials,
        vertex_project="test-project",
        vertex_location="global",
        client=HTTPHandler(),
    )

    assert getattr(response, "service_tier", None) == served_tier


@pytest.mark.respx(assert_all_called=True)
@_SERVED_TIER_BY_TRAFFIC_TYPE
def test_vertex_stream_reports_the_served_tier_from_traffic_type(
    respx_mock: respx.MockRouter, _cached_vertex_credentials: str, traffic_type: str, served_tier: str | None
) -> None:
    respx_mock.post(url__regex=r"https://aiplatform\.googleapis\.com/.*:streamGenerateContent.*").mock(
        return_value=_gemini_sse(_vertex_response_with_traffic_type(traffic_type))
    )

    chunks: Final = list(
        completion(
            model="vertex_ai/gemini-2.5-flash",
            messages=[{"role": "user", "content": "Hello"}],
            service_tier="priority",
            stream=True,
            stream_options={"include_usage": True},
            vertex_credentials=_cached_vertex_credentials,
            vertex_project="test-project",
            vertex_location="global",
            client=HTTPHandler(),
        )
    )

    assert getattr(chunks[-1], "service_tier", None) == served_tier


@pytest.mark.respx(assert_all_called=True)
def test_vertex_stream_chunk_with_only_traffic_type_reports_no_usage(
    respx_mock: respx.MockRouter, _cached_vertex_credentials: str
) -> None:
    messages: Final = [{"role": "user", "content": "Write a story about a lighthouse keeper."}]
    respx_mock.post(url__regex=r"https://aiplatform\.googleapis\.com/.*:streamGenerateContent.*").mock(
        return_value=_gemini_sse(
            {
                "candidates": [{"content": {"role": "model", "parts": [{"text": "The keeper climbed the stairs"}]}}],
                "usageMetadata": {"trafficType": "ON_DEMAND"},
            },
            {
                "candidates": [{"content": {"role": "model", "parts": [{"text": " and lit the lamp."}]}}],
                "usageMetadata": {"trafficType": "ON_DEMAND"},
            },
        )
    )

    stream: Final = completion(
        model="vertex_ai/gemini-2.5-flash",
        messages=messages,
        stream=True,
        vertex_credentials=_cached_vertex_credentials,
        vertex_project="test-project",
        vertex_location="global",
        client=HTTPHandler(),
    )
    relayed: Final = [next(stream), next(stream)]
    cut: Final = stream.partial_response()

    relayed_text: Final = "The keeper climbed the stairs and lit the lamp."
    assert cut is not None
    assert cut.choices[0].message.content == relayed_text
    assert (cut.usage.prompt_tokens, cut.usage.completion_tokens) == (
        litellm.token_counter(model="vertex_ai/gemini-2.5-flash", messages=messages),
        litellm.token_counter(model="vertex_ai/gemini-2.5-flash", text=relayed_text, count_response_tokens=True),
    ), "a usageMetadata without token counts must fall back to the local estimate of what was relayed"
    assert [getattr(chunk, "service_tier", None) for chunk in relayed] == ["default", "default"]


def _cut_tool_call_completion_tokens(respx_mock: respx.MockRouter, credentials: str, thought_signature: str) -> int:
    respx_mock.post(url__regex=r"https://aiplatform\.googleapis\.com/.*:streamGenerateContent.*").mock(
        return_value=_gemini_sse(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {
                                        "id": "call_weather",
                                        "name": "get_weather",
                                        "args": {"city": "Paris"},
                                    },
                                    "thoughtSignature": thought_signature,
                                }
                            ],
                        }
                    }
                ],
                "usageMetadata": {"trafficType": "ON_DEMAND"},
            },
        )
    )
    stream: Final = completion(
        model="vertex_ai/gemini-2.5-flash",
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ],
        stream=True,
        vertex_credentials=credentials,
        vertex_project="test-project",
        vertex_location="global",
        client=HTTPHandler(),
    )
    next(stream)
    cut: Final = stream.partial_response()
    assert cut is not None
    return cut.usage.completion_tokens


@pytest.mark.respx(assert_all_called=True)
def test_cut_vertex_tool_call_stream_does_not_bill_the_thought_signature(
    respx_mock: respx.MockRouter, _cached_vertex_credentials: str
) -> None:
    short_signature: Final = _cut_tool_call_completion_tokens(respx_mock, _cached_vertex_credentials, "sig")
    long_signature: Final = _cut_tool_call_completion_tokens(respx_mock, _cached_vertex_credentials, "sig" * 300)

    assert short_signature > 0
    assert long_signature == short_signature, (
        "the local estimate of a cut tool call must count the call, not the thought signature Gemini attaches to it"
    )


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(("header_tier", "served_tier"), [("priority", "priority"), ("STANDARD", "default")])
def test_ai_studio_service_tier_header_outranks_traffic_type(
    respx_mock: respx.MockRouter, header_tier: str, served_tier: str
) -> None:
    respx_mock.post(f"{GEMINI_MODELS_URL}/gemini-2.5-flash:generateContent").mock(
        return_value=httpx.Response(
            200,
            json=_vertex_response_with_traffic_type("ON_DEMAND_FLEX"),
            headers={"x-gemini-service-tier": header_tier},
        )
    )

    response: Final = completion(
        model="gemini/gemini-2.5-flash",
        messages=[{"role": "user", "content": "Hello"}],
        service_tier="auto",
        api_key="test-api-key",
        client=HTTPHandler(),
    )

    assert getattr(response, "service_tier", None) == served_tier


def test_vertex_ai_usage_metadata_with_video_tokens_in_prompt():
    """Test promptTokensDetails with VIDEO modality for video inputs.

    This test verifies that video tokens from promptTokensDetails are correctly
    parsed and surfaced in prompt_tokens_details.video_tokens.

    Based on a real Gemini response where a video file is sent as input:
        promptTokensDetails: [VIDEO: 10240, TEXT: 9, AUDIO: 200]
        candidatesTokensDetails: [TEXT: 79]
    """
    v = VertexGeminiConfig()

    usage_metadata_dict = {
        "promptTokenCount": 10449,
        "candidatesTokenCount": 79,
        "totalTokenCount": 10528,
        "trafficType": "ON_DEMAND",
        "promptTokensDetails": [
            {"modality": "VIDEO", "tokenCount": 10240},
            {"modality": "TEXT", "tokenCount": 9},
            {"modality": "AUDIO", "tokenCount": 200},
        ],
        "candidatesTokensDetails": [
            {"modality": "TEXT", "tokenCount": 79},
        ],
    }

    completion_response = {"usageMetadata": usage_metadata_dict}
    result = v.calculate_usage(completion_response=completion_response)

    # Verify basic token counts
    assert result.prompt_tokens == 10449
    assert result.completion_tokens == 79
    assert result.total_tokens == 10528

    # Verify prompt token details include video tokens
    assert result.prompt_tokens_details is not None
    assert result.prompt_tokens_details.video_tokens == 10240, "Prompt video tokens should be 10240"
    assert result.prompt_tokens_details.text_tokens == 9, "Prompt text tokens should be 9"
    assert result.prompt_tokens_details.audio_tokens == 200, "Prompt audio tokens should be 200"

    # Verify completion token details
    assert result.completion_tokens_details is not None
    assert result.completion_tokens_details.text_tokens == 79, "Completion text tokens should be 79"
    assert result.completion_tokens_details.video_tokens is None, (
        "Completion video tokens should be None (text-only response)"
    )


def test_vertex_ai_usage_metadata_with_video_tokens_in_candidates():
    """Test candidatesTokensDetails with VIDEO modality.

    Verifies that video tokens in the response (candidatesTokensDetails) are
    correctly parsed and reflected in completion_tokens_details.video_tokens,
    and that text_tokens is auto-calculated by subtracting video tokens.
    """
    v = VertexGeminiConfig()

    usage_metadata_dict = {
        "promptTokenCount": 10,
        "candidatesTokenCount": 10330,
        "totalTokenCount": 10340,
        "promptTokensDetails": [
            {"modality": "TEXT", "tokenCount": 10},
        ],
        "candidatesTokensDetails": [
            {"modality": "VIDEO", "tokenCount": 10240},
            {"modality": "TEXT", "tokenCount": 90},
        ],
    }

    completion_response = {"usageMetadata": usage_metadata_dict}
    result = v.calculate_usage(completion_response=completion_response)

    assert result.completion_tokens == 10330
    assert result.completion_tokens_details is not None
    assert result.completion_tokens_details.video_tokens == 10240, "Completion video tokens should be 10240"
    assert result.completion_tokens_details.text_tokens == 90, "Completion text tokens should be 90"

    # Verify prompt side has no video tokens
    assert result.prompt_tokens_details.video_tokens is None, "Prompt video tokens should be None (text-only input)"


def test_vertex_ai_usage_metadata_video_tokens_auto_calculated_text():
    """Test that text_tokens is auto-calculated correctly when VIDEO modality
    is present in candidatesTokensDetails but TEXT is omitted.

    text = candidatesTokenCount - video_tokens - image_tokens - audio_tokens
    """
    v = VertexGeminiConfig()

    usage_metadata_dict = {
        "promptTokenCount": 10,
        "candidatesTokenCount": 10330,
        "totalTokenCount": 10340,
        "candidatesTokensDetails": [
            {"modality": "VIDEO", "tokenCount": 10240},
            # TEXT intentionally omitted — should be auto-calculated
        ],
    }

    completion_response = {"usageMetadata": usage_metadata_dict}
    result = v.calculate_usage(completion_response=completion_response)

    assert result.completion_tokens_details.video_tokens == 10240
    # text = 10330 - 10240 = 90
    assert result.completion_tokens_details.text_tokens == 90, (
        "text_tokens should be auto-calculated as candidatesTokenCount - video_tokens"
    )


def test_vertex_ai_usage_metadata_video_tokens_with_caching():
    """Test that cached video tokens are correctly subtracted from prompt video tokens
    when cacheTokensDetails includes VIDEO modality.
    """
    v = VertexGeminiConfig()

    usage_metadata_dict = {
        "promptTokenCount": 10449,
        "candidatesTokenCount": 79,
        "totalTokenCount": 10528,
        "cachedContentTokenCount": 5120,
        "promptTokensDetails": [
            {"modality": "VIDEO", "tokenCount": 10240},
            {"modality": "TEXT", "tokenCount": 9},
            {"modality": "AUDIO", "tokenCount": 200},
        ],
        "cacheTokensDetails": [
            {"modality": "VIDEO", "tokenCount": 5120},
        ],
        "candidatesTokensDetails": [
            {"modality": "TEXT", "tokenCount": 79},
        ],
    }

    completion_response = {"usageMetadata": usage_metadata_dict}
    result = v.calculate_usage(completion_response=completion_response)

    # video tokens should be reduced by cached amount: 10240 - 5120 = 5120
    assert result.prompt_tokens_details.video_tokens == 5120, (
        "Prompt video tokens should be 10240 - 5120 (cached) = 5120"
    )
    assert result.prompt_tokens_details.text_tokens == 9
    assert result.prompt_tokens_details.audio_tokens == 200


def test_vertex_ai_usage_metadata_with_document_tokens_in_prompt():
    """Test promptTokensDetails with DOCUMENT modality for PDF inputs.

    Fixes: https://github.com/BerriAI/litellm/issues/24375

    When a PDF is sent to Gemini, the API returns a DOCUMENT modality in
    promptTokensDetails. These tokens should be mapped to text_tokens since
    Gemini bills documents at the text token rate. Without this fix, DOCUMENT
    tokens are silently dropped, causing cost undercounting.

    Real Gemini response for a PDF input:
        promptTokensDetails: [TEXT: 8, DOCUMENT: 774]
        candidatesTokensDetails: [TEXT: 4]
        thoughtsTokenCount: 92
    """
    v = VertexGeminiConfig()

    usage_metadata_dict = {
        "promptTokenCount": 782,
        "candidatesTokenCount": 4,
        "totalTokenCount": 878,
        "promptTokensDetails": [
            {"modality": "TEXT", "tokenCount": 8},
            {"modality": "DOCUMENT", "tokenCount": 774},
        ],
        "candidatesTokensDetails": [
            {"modality": "TEXT", "tokenCount": 4},
        ],
        "thoughtsTokenCount": 92,
    }

    completion_response = {"usageMetadata": usage_metadata_dict}
    result = v.calculate_usage(completion_response=completion_response)

    # Verify basic token counts
    assert result.prompt_tokens == 782
    assert result.completion_tokens == 96  # 4 candidates + 92 thinking
    assert result.total_tokens == 878

    # DOCUMENT tokens should be included in text_tokens: 8 (TEXT) + 774 (DOCUMENT) = 782
    assert result.prompt_tokens_details is not None
    assert result.prompt_tokens_details.text_tokens == 782, (
        "DOCUMENT modality tokens should be added to text_tokens (8 TEXT + 774 DOCUMENT = 782)"
    )

    # Verify completion token details
    assert result.completion_tokens_details is not None
    assert result.completion_tokens_details.text_tokens == 4
    assert result.completion_tokens_details.reasoning_tokens == 92


def test_vertex_ai_usage_metadata_with_document_tokens_cached():
    """Test cached DOCUMENT token details and unchanged prompt cost."""
    v = VertexGeminiConfig()

    usage_metadata_dict = {
        "promptTokenCount": 782,
        "candidatesTokenCount": 4,
        "totalTokenCount": 878,
        "cachedContentTokenCount": 400,
        "promptTokensDetails": [
            {"modality": "TEXT", "tokenCount": 8},
            {"modality": "DOCUMENT", "tokenCount": 774},
        ],
        "cacheTokensDetails": [
            {"modality": "DOCUMENT", "tokenCount": 400},
        ],
        "candidatesTokensDetails": [
            {"modality": "TEXT", "tokenCount": 4},
        ],
        "thoughtsTokenCount": 92,
    }

    completion_response = {"usageMetadata": usage_metadata_dict}
    result = v.calculate_usage(completion_response=completion_response)

    assert result.prompt_tokens_details.text_tokens == 782
    assert result.prompt_tokens_details.cached_tokens == 400
    assert result.prompt_tokens_details.cached_tokens_details.text_tokens == 400

    model_info: Final[ModelInfo] = {
        "input_cost_per_token": 2e-6,
        "cache_read_input_token_cost": 5e-7,
    }
    prompt_cost, _ = generic_cost_per_token(
        model="gemini-document-cache-test-model",
        usage=result,
        custom_llm_provider="gemini",
        model_info=model_info,
    )

    assert prompt_cost == pytest.approx(
        382 * model_info["input_cost_per_token"] + 400 * model_info["cache_read_input_token_cost"]
    )


def test_async_streaming_uses_custom_client():
    """
    Test that user-specified async client is correctly passed to make_call
    for async streaming calls.

    Fixes: https://github.com/BerriAI/litellm/issues/17148
    """
    from functools import partial

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        make_call,
    )

    # Create a mock async client
    mock_client = MagicMock(spec=AsyncHTTPHandler)

    # Create a partial function like the code does in async_streaming
    partial_make_call = partial(
        make_call,
        gemini_client=mock_client,
        api_base="https://example.com",
        headers={},
        data="{}",
        model="gemini-pro",
        messages=[],
        logging_obj=MagicMock(),
    )

    # Verify that gemini_client is in the partial's keywords
    assert "gemini_client" in partial_make_call.keywords
    assert partial_make_call.keywords["gemini_client"] is mock_client


def test_sync_streaming_uses_custom_client():
    """
    Test that user-specified sync client is correctly passed to make_sync_call
    for sync streaming calls.

    This verifies the existing behavior that we want to match for async.
    """
    from functools import partial

    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        make_sync_call,
    )

    # Create a mock sync client
    mock_client = MagicMock(spec=HTTPHandler)

    # Create a partial function like the code does in sync streaming
    partial_make_sync_call = partial(
        make_sync_call,
        gemini_client=mock_client,
        api_base="https://example.com",
        headers={},
        data="{}",
        model="gemini-pro",
        messages=[],
        logging_obj=MagicMock(),
    )

    # Verify that gemini_client is in the partial's keywords
    assert "gemini_client" in partial_make_sync_call.keywords
    assert partial_make_sync_call.keywords["gemini_client"] is mock_client


def test_transform_response_does_not_leak_body_on_parse_failure():
    raw_response = httpx.Response(200, json=[{"candidates": [{"content": {"parts": [{"text": "secret content"}]}}]}])

    with pytest.raises(VertexAIError) as exc_info:
        VertexGeminiConfig().transform_response(
            model="gemini-pro",
            raw_response=raw_response,
            model_response=ModelResponse(),
            logging_obj=MagicMock(),
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

    msg = str(exc_info.value)
    assert "secret content" not in msg
    assert "Error converting to valid response block" in msg


def test_chunk_parser_raises_on_429_error_chunk():
    """Test chunk_parser raises VertexAIError on 429 RESOURCE_EXHAUSTED error chunk"""
    from unittest.mock import Mock

    from litellm.llms.vertex_ai.common_utils import VertexAIError
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    error_chunk = {
        "error": {
            "code": 429,
            "message": "Resource exhausted. Please try again later. Please refer to https://cloud.google.com/vertex-ai/generative-ai/docs/error-code-429 for more details.",
            "status": "RESOURCE_EXHAUSTED",
        }
    }

    logging_obj = Mock()
    logging_obj.optional_params = {}

    streaming_obj = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    with pytest.raises(VertexAIError) as exc_info:
        streaming_obj.chunk_parser(error_chunk)

    assert exc_info.value.status_code == 429
    assert "RESOURCE_EXHAUSTED" in exc_info.value.message
    assert "Resource exhausted" in exc_info.value.message


def test_chunk_parser_raises_on_500_error_chunk():
    """Test chunk_parser raises VertexAIError on 500 INTERNAL error chunk"""
    from unittest.mock import Mock

    from litellm.llms.vertex_ai.common_utils import VertexAIError
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    error_chunk = {
        "error": {
            "code": 500,
            "message": "Internal error encountered.",
            "status": "INTERNAL",
        }
    }

    logging_obj = Mock()
    logging_obj.optional_params = {}

    streaming_obj = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    with pytest.raises(VertexAIError) as exc_info:
        streaming_obj.chunk_parser(error_chunk)

    assert exc_info.value.status_code == 500
    assert "INTERNAL" in exc_info.value.message


def test_chunk_parser_raises_on_error_chunk_with_minimal_fields():
    """Test chunk_parser handles error chunks with missing optional fields"""
    from unittest.mock import Mock

    from litellm.llms.vertex_ai.common_utils import VertexAIError
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    error_chunk = {
        "error": {
            "code": 429,
            "message": "Resource exhausted.",
        }
    }

    logging_obj = Mock()
    logging_obj.optional_params = {}

    streaming_obj = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    with pytest.raises(VertexAIError) as exc_info:
        streaming_obj.chunk_parser(error_chunk)

    assert exc_info.value.status_code == 429


def test_chunk_parser_normal_chunk_unaffected_by_error_check():
    """Test that normal streaming chunks still work correctly after error check addition"""
    from unittest.mock import Mock

    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    normal_chunk = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": "Hello"}],
                },
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 1,
            "totalTokenCount": 6,
        },
    }

    logging_obj = Mock()
    logging_obj.optional_params = {}

    streaming_obj = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    result = streaming_obj.chunk_parser(normal_chunk)
    assert result is not None
    assert len(result.choices) > 0
    assert result.choices[0].delta.content == "Hello"


def test_chunk_parser_raises_on_non_dict_error():
    """Test chunk_parser raises VertexAIError when chunk['error'] is not a dict"""
    from unittest.mock import Mock

    from litellm.llms.vertex_ai.common_utils import VertexAIError
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    error_chunk = {"error": "something went wrong"}

    logging_obj = Mock()
    logging_obj.optional_params = {}

    streaming_obj = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    with pytest.raises(VertexAIError) as exc_info:
        streaming_obj.chunk_parser(error_chunk)

    assert exc_info.value.status_code == 500
    assert "Unexpected error format" in exc_info.value.message


def test_chunk_parser_raises_on_string_error_code():
    """Test chunk_parser correctly converts string error code to int"""
    from unittest.mock import Mock

    from litellm.llms.vertex_ai.common_utils import VertexAIError
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    # code field is a string "429" rather than an int
    error_chunk = {
        "error": {
            "code": "429",
            "message": "Resource exhausted.",
            "status": "RESOURCE_EXHAUSTED",
        }
    }

    logging_obj = Mock()
    logging_obj.optional_params = {}

    streaming_obj = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    with pytest.raises(VertexAIError) as exc_info:
        streaming_obj.chunk_parser(error_chunk)

    assert exc_info.value.status_code == 429
    assert isinstance(exc_info.value.status_code, int)


def test_chunk_parser_error_chunk_explicit_null_code_uses_500():
    """JSON null for code must not call int(None); status defaults to 500."""
    from unittest.mock import Mock

    from litellm.llms.vertex_ai.common_utils import VertexAIError
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    error_chunk = {
        "error": {
            "code": None,
            "message": "Something went wrong.",
            "status": "UNKNOWN",
        }
    }

    logging_obj = Mock()
    logging_obj.optional_params = {}

    streaming_obj = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    with pytest.raises(VertexAIError) as exc_info:
        streaming_obj.chunk_parser(error_chunk)

    assert exc_info.value.status_code == 500
    assert "Something went wrong" in exc_info.value.message


def test_chunk_parser_error_chunk_non_numeric_code_defaults_to_500():
    """Non-numeric code must not become ValueError -> RuntimeError in __next__."""
    from unittest.mock import Mock

    from litellm.llms.vertex_ai.common_utils import VertexAIError
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    error_chunk = {
        "error": {
            "code": "NOT_A_NUMBER",
            "message": "Malformed.",
            "status": "INVALID",
        }
    }

    logging_obj = Mock()
    logging_obj.optional_params = {}

    streaming_obj = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    with pytest.raises(VertexAIError) as exc_info:
        streaming_obj.chunk_parser(error_chunk)

    assert exc_info.value.status_code == 500
    assert "Malformed" in exc_info.value.message


def test_chunk_parser_error_chunk_empty_dict_defaults_to_500():
    """Empty error object {} uses default code 500 and default message/status strings."""
    from unittest.mock import Mock

    from litellm.llms.vertex_ai.common_utils import VertexAIError
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    error_chunk = {"error": {}}

    logging_obj = Mock()
    logging_obj.optional_params = {}

    streaming_obj = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    with pytest.raises(VertexAIError) as exc_info:
        streaming_obj.chunk_parser(error_chunk)

    assert exc_info.value.status_code == 500
    assert "UNKNOWN" in exc_info.value.message
    assert "Unknown error" in exc_info.value.message


def test_chunk_parser_error_chunk_non_dict_int_value():
    """Non-dict error payloads (e.g. bare JSON number) must raise with status 500, not TypeError."""
    from unittest.mock import Mock

    from litellm.llms.vertex_ai.common_utils import VertexAIError
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    error_chunk = {"error": 503}

    logging_obj = Mock()
    logging_obj.optional_params = {}

    streaming_obj = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    with pytest.raises(VertexAIError) as exc_info:
        streaming_obj.chunk_parser(error_chunk)

    assert exc_info.value.status_code == 500
    assert "Unexpected error format" in exc_info.value.message
    assert "503" in exc_info.value.message


def test_chunk_parser_error_chunk_non_dict_null_value():
    """JSON null for error must hit the non-dict branch (same as int/string)."""
    from unittest.mock import Mock

    from litellm.llms.vertex_ai.common_utils import VertexAIError
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    error_chunk = {"error": None}

    logging_obj = Mock()
    logging_obj.optional_params = {}

    streaming_obj = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    with pytest.raises(VertexAIError) as exc_info:
        streaming_obj.chunk_parser(error_chunk)

    assert exc_info.value.status_code == 500
    assert "Unexpected error format" in exc_info.value.message


def test_mid_stream_429_error_raises_during_iteration():
    """
    Simulate a full streaming scenario: normal thinking chunks arrive first,
    then a 429 RESOURCE_EXHAUSTED error chunk arrives mid-stream.
    Verify that ModelResponseIterator raises VertexAIError during iteration.
    """
    import json
    from unittest.mock import Mock

    from litellm.llms.vertex_ai.common_utils import VertexAIError
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    # Simulate Vertex AI SSE stream: normal chunks followed by a 429 error chunk
    normal_chunk_1 = json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "Let me think about this...", "thought": True}],
                    },
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 5,
                "totalTokenCount": 15,
            },
            "modelVersion": "gemini-3.1-flash-image-preview",
        }
    )

    normal_chunk_2 = json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "I'll generate the image now.", "thought": True}],
                    },
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 12,
                "totalTokenCount": 22,
            },
        }
    )

    error_chunk = json.dumps(
        {
            "error": {
                "code": 429,
                "message": "Resource exhausted. Please try again later. Please refer to https://cloud.google.com/vertex-ai/generative-ai/docs/error-code-429 for more details.",
                "status": "RESOURCE_EXHAUSTED",
            }
        }
    )

    # Build a mock SSE stream (lines returned by iter_lines)
    sse_lines = iter([normal_chunk_1, normal_chunk_2, error_chunk])

    logging_obj = Mock()
    logging_obj.optional_params = {}

    streaming_obj = ModelResponseIterator(
        streaming_response=sse_lines,
        sync_stream=True,
        logging_obj=logging_obj,
    )

    # Iterate the stream: first chunks should succeed, then 429 error should be raised
    results = []

    def _drain():
        for chunk in streaming_obj:
            if chunk is not None:
                results.append(chunk)

    with pytest.raises(VertexAIError) as exc_info:
        _drain()

    # Verify: received normal chunks before the error
    assert len(results) >= 1, "Should have received at least 1 normal chunk before the error"

    # Verify: 429 error is properly raised
    assert exc_info.value.status_code == 429
    assert "RESOURCE_EXHAUSTED" in str(exc_info.value.message)


class TestModelResponseIteratorCleanup:
    def _make_logging_obj(self):
        from unittest.mock import Mock

        obj = Mock()
        obj.optional_params = {}
        return obj

    def test_aclose_closes_iterator_and_response(self):
        from unittest.mock import AsyncMock, MagicMock

        from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
            ModelResponseIterator,
        )

        mock_response = MagicMock()
        mock_response.aclose = AsyncMock()

        mock_iterator = MagicMock()
        mock_iterator.aclose = AsyncMock()

        iterator = ModelResponseIterator(
            streaming_response=MagicMock(),
            sync_stream=False,
            logging_obj=self._make_logging_obj(),
            response=mock_response,
        )
        iterator.async_response_iterator = mock_iterator

        asyncio.run(iterator.aclose())

        mock_iterator.aclose.assert_awaited_once()
        mock_response.aclose.assert_awaited_once()

    def test_close_closes_iterator_and_response(self):
        from unittest.mock import MagicMock

        from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
            ModelResponseIterator,
        )

        mock_response = MagicMock()
        mock_iterator = MagicMock()

        iterator = ModelResponseIterator(
            streaming_response=MagicMock(),
            sync_stream=True,
            logging_obj=self._make_logging_obj(),
            response=mock_response,
        )
        iterator.response_iterator = mock_iterator

        iterator.close()

        mock_iterator.close.assert_called_once()
        mock_response.close.assert_called_once()

    def test_aclose_without_response_does_not_raise(self):
        from unittest.mock import AsyncMock, MagicMock

        from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
            ModelResponseIterator,
        )

        mock_iterator = MagicMock()
        mock_iterator.aclose = AsyncMock()

        iterator = ModelResponseIterator(
            streaming_response=MagicMock(),
            sync_stream=False,
            logging_obj=self._make_logging_obj(),
        )
        iterator.async_response_iterator = mock_iterator

        asyncio.run(iterator.aclose())

        mock_iterator.aclose.assert_awaited_once()

    def test_aclose_tolerates_iterator_error(self):
        from unittest.mock import AsyncMock, MagicMock

        from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
            ModelResponseIterator,
        )

        mock_response = MagicMock()
        mock_response.aclose = AsyncMock()

        mock_iterator = MagicMock()
        mock_iterator.aclose = AsyncMock(side_effect=RuntimeError("transport error"))

        iterator = ModelResponseIterator(
            streaming_response=MagicMock(),
            sync_stream=False,
            logging_obj=self._make_logging_obj(),
            response=mock_response,
        )
        iterator.async_response_iterator = mock_iterator

        asyncio.run(iterator.aclose())

        mock_response.aclose.assert_awaited_once()

    def test_custom_stream_wrapper_aclose_triggers_model_response_iterator_aclose(self):
        """CustomStreamWrapper.aclose() must propagate to ModelResponseIterator.aclose()."""
        from unittest.mock import AsyncMock, MagicMock

        from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
        from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
            ModelResponseIterator,
        )

        mock_response = MagicMock()
        mock_response.aclose = AsyncMock()

        mock_iterator = MagicMock()
        mock_iterator.aclose = AsyncMock()

        model_response_iter = ModelResponseIterator(
            streaming_response=MagicMock(),
            sync_stream=False,
            logging_obj=self._make_logging_obj(),
            response=mock_response,
        )
        model_response_iter.async_response_iterator = mock_iterator

        wrapper = CustomStreamWrapper(
            completion_stream=model_response_iter,
            model="gemini-2.0-flash",
            custom_llm_provider="vertex_ai",
            logging_obj=MagicMock(),
        )

        asyncio.run(wrapper.aclose())

        mock_iterator.aclose.assert_awaited_once()
        mock_response.aclose.assert_awaited_once()


def test_process_candidates_merges_thought_signatures_and_server_side_tools():
    """
    thought_signatures and server_side_tool_invocations must both survive in
    provider_specific_fields when a candidate carries the two at once; the second
    merge must extend the dict created by the first, not replace it.
    """
    candidates = [
        {
            "content": {
                "role": "model",
                "parts": [
                    {"text": "the weather is sunny", "thoughtSignature": "sig-text"},
                    {
                        "toolCall": {
                            "toolType": "google_search",
                            "id": "tool-1",
                            "args": {"query": "weather"},
                        }
                    },
                ],
            },
            "finishReason": "STOP",
        }
    ]
    model_response = ModelResponse()

    VertexGeminiConfig.process_candidates(
        _candidates=candidates,
        model_response=model_response,
        standard_optional_params={},
        cumulative_tool_call_index=0,
    )

    fields = model_response.choices[-1].message.provider_specific_fields
    assert fields["thought_signatures"] == ["sig-text"]
    assert fields["server_side_tool_invocations"][0]["id"] == "tool-1"


def _accumulating_gemini_iterator():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    iterator = ModelResponseIterator(streaming_response=[], sync_stream=True, logging_obj=MagicMock())
    iterator.chunk_type = "accumulated_json"
    return iterator


def test_accumulated_json_chunk_multi_value_buffer_does_not_wedge():
    """Two complete Gemini objects buffered together must both surface.

    A whole-buffer json.loads raises "Extra data" on concatenated values and, since
    the buffer was never reset on failure, returned None forever while growing without
    bound. Peeling one value from the front keeps the remainder for the next call.
    """
    obj = '{"candidates":[{"content":{"parts":[{"text":"a"}]}}],"usageMetadata":{}}'
    iterator = _accumulating_gemini_iterator()

    first = iterator.handle_accumulated_json_chunk(chunk=obj + obj)
    assert first is not None
    assert first.choices[0].delta.content == "a"

    second = iterator.handle_accumulated_json_chunk(chunk="")
    assert second is not None
    assert second.choices[0].delta.content == "a"

    assert iterator.accumulated_json.strip() == ""


def test_accumulated_json_end_of_stream_drains_all_buffered_values():
    """End of stream must drain every buffered value and then terminate.

    With concatenated values a whole-buffer parse never succeeds, so __next__ kept
    returning None without shrinking the buffer - an unrecoverable per-request spin.
    The bounded loop asserts the iterator both surfaces all values and terminates.
    """
    obj = '{"candidates":[{"content":{"parts":[{"text":"a"}]}}],"usageMetadata":{}}'
    iterator = _accumulating_gemini_iterator()
    iterator.response_iterator = iter([])
    iterator.accumulated_json = obj + obj + obj

    out = []
    terminated = False
    for _ in range(100):
        try:
            chunk = iterator.__next__()
        except StopIteration:
            terminated = True
            break
        if chunk is not None:
            out.append(chunk)

    assert terminated, "iterator did not terminate - accumulated buffer wedged"
    assert len(out) == 3
    assert iterator.accumulated_json.strip() == ""


def test_accumulated_json_end_of_stream_surfaces_leading_value_before_truncated_tail():
    """A complete leading value must survive a truncated trailing value at end of stream.

    The mid-stream perf guard only inspects the buffer's last byte, so a complete leading
    object followed by a truncated one (a server that cut the stream mid-object, last byte
    not a closer) would keep the guard from ever parsing and drop the complete value. At end
    of stream the drain ignores that guard, surfaces the complete value, and discards only
    the truncated tail.
    """
    obj = '{"candidates":[{"content":{"parts":[{"text":"a"}]}}],"usageMetadata":{}}'
    iterator = _accumulating_gemini_iterator()
    iterator.response_iterator = iter([])
    iterator.accumulated_json = obj + '{"candidates":'

    out = []
    for _ in range(100):
        try:
            chunk = iterator.__next__()
        except StopIteration:
            break
        if chunk is not None:
            out.append(chunk)

    assert len(out) == 1
    assert out[0].choices[0].delta.content == "a"


def test_accumulated_json_skips_non_dict_leading_value():
    """A non-dict value at the front must not block the dict values behind it.

    raw_decode advances past a decoded value, so a leading non-dict (a JSON array or scalar,
    which Gemini never emits but a malformed stream could) must be consumed and skipped. If
    the drain stopped on it, the trailing objects would be lost at end of stream.
    """
    obj = '{"candidates":[{"content":{"parts":[{"text":"a"}]}}],"usageMetadata":{}}'
    iterator = _accumulating_gemini_iterator()
    iterator.response_iterator = iter([])
    iterator.accumulated_json = "[1, 2]" + obj

    out = []
    for _ in range(100):
        try:
            chunk = iterator.__next__()
        except StopIteration:
            break
        if chunk is not None:
            out.append(chunk)

    assert len(out) == 1
    assert out[0].choices[0].delta.content == "a"


def test_accumulated_json_async_end_of_stream_drains_buffered_value():
    """Async twin of test_accumulated_json_end_of_stream_drains_all_buffered_values:
    __anext__'s StopAsyncIteration branch must also parse a buffered value."""
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    obj = '{"candidates":[{"content":{"parts":[{"text":"a"}]}}],"usageMetadata":{}}'
    iterator = _accumulating_gemini_iterator()
    iterator.accumulated_json = obj
    mock_async_iterator = MagicMock()
    mock_async_iterator.__anext__ = AsyncMock(side_effect=StopAsyncIteration)
    iterator.async_response_iterator = mock_async_iterator

    result = asyncio.run(iterator.__anext__())
    assert result is not None
    assert result.choices[0].delta.content == "a"


def test_calculate_web_search_requests_counts_unique_queries():
    """Gemini 3 per_query billing charges per unique query executed, not per emitted string.

    Regression for #36377: duplicate webSearchQueries within and across grounding
    metadata items must collapse to the distinct-query count, and empty strings must
    be ignored, matching Google's documented Grounding-with-Search billing rule.
    """
    duplicates_in_one_item: Final = [
        {"webSearchQueries": ["euro 2024 winner", "euro 2024 winner", "spain england final", ""]}
    ]
    assert VertexGeminiConfig.calculate_web_search_requests(duplicates_in_one_item) == 2

    duplicates_across_items: Final = [
        {"webSearchQueries": ["euro 2024 winner"]},
        {"webSearchQueries": ["euro 2024 winner", "spain england final"]},
    ]
    assert VertexGeminiConfig.calculate_web_search_requests(duplicates_across_items) == 2

    assert VertexGeminiConfig.calculate_web_search_requests([]) is None
    assert VertexGeminiConfig.calculate_web_search_requests([{"webSearchQueries": ["", ""]}]) is None


@pytest.mark.parametrize("custom_llm_provider", ["gemini", "vertex_ai"])
@pytest.mark.parametrize(
    "model",
    ["gemini-2.5-flash"],
    ids=["thinking_budget_mapper"],
)
@pytest.mark.parametrize("reasoning_effort", ["banana", "xhigh"])
def test_invalid_reasoning_effort_is_a_400_not_a_500(custom_llm_provider, model, reasoning_effort):
    """Regression for #40474.

    Both reasoning_effort mappers used to end their if/elif chain in a bare `ValueError`, which
    `exception_type()` has no branch for, so it fell through to `APIConnectionError` and the proxy
    answered a malformed client request with a retryable HTTP 500. `xhigh` is covered alongside the
    nonsense value because it is a member of litellm's own `REASONING_EFFORT` literal, so callers
    bridging from OpenAI-shaped code reach it without typing anything wrong.
    """
    from litellm.utils import get_optional_params

    with pytest.raises(litellm.BadRequestError) as exc_info:
        get_optional_params(
            model=model,
            custom_llm_provider=custom_llm_provider,
            reasoning_effort=reasoning_effort,
            drop_params=True,
        )

    assert exc_info.value.status_code == 400
    message: Final = str(exc_info.value)
    assert reasoning_effort in message
    for supported in ("minimal", "low", "medium", "high", "none", "disable"):
        assert supported in message


@pytest.mark.parametrize("custom_llm_provider", ["gemini", "vertex_ai"])
def test_invalid_reasoning_effort_surfaces_as_400_through_completion(custom_llm_provider):
    """The same request through `completion()` must not come back as a retryable 500.

    Needs no provider credentials: param mapping runs before any network call.
    """
    with pytest.raises(litellm.BadRequestError) as exc_info:
        completion(
            model=f"{custom_llm_provider}/gemini-3-pro-preview",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="banana",
        )

    assert exc_info.value.status_code == 400
    assert not isinstance(exc_info.value, litellm.APIConnectionError)


@pytest.mark.parametrize("model", ["gemini-4-hydrogen", "gemini/gemini-4-hydrogen", "vertex_ai/gemini-4-hydrogen"])
def test_xhigh_reasoning_effort_maps_to_the_xhigh_thinking_level_for_a_model_that_supports_it(
    model: str, local_model_cost_map: None
) -> None:
    result: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"reasoning_effort": "xhigh"},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert result["thinkingConfig"] == {"thinkingLevel": "xhigh", "includeThoughts": True}


@pytest.mark.parametrize("route", ["gemini", "vertex_ai"])
def test_max_reasoning_effort_maps_to_the_max_thinking_level_for_a_model_whose_row_declares_it(
    route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        f"{route}/gemini-zeta-9-image",
        {"litellm_provider": route, "supports_max_reasoning_effort": True},
    )
    monkeypatch.setattr(litellm, "vertex_language_models", ["gemini-zeta-9-image"])

    result: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"reasoning_effort": "max"},
        optional_params={},
        model="gemini-zeta-9-image",
        drop_params=False,
    )

    assert result["thinkingConfig"] == {"thinkingLevel": "max", "includeThoughts": True}


def test_max_reasoning_effort_is_a_400_for_a_gemini_model_that_only_declares_xhigh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "gemini/gemini-zeta-9-image",
        {"litellm_provider": "gemini", "supports_xhigh_reasoning_effort": True},
    )

    with pytest.raises(litellm.BadRequestError) as exc_info:
        VertexGeminiConfig().map_openai_params(
            non_default_params={"reasoning_effort": "max"},
            optional_params={},
            model="gemini-zeta-9-image",
            drop_params=False,
        )

    assert exc_info.value.status_code == 400
    assert "max" in str(exc_info.value)


@pytest.mark.parametrize("model", ["gemini-4-argon", "gemini-3.8-flash", "gemini-3-pro-preview"])
def test_xhigh_reasoning_effort_is_a_400_for_a_gemini_model_that_does_not_support_it(
    model: str, local_model_cost_map: None
) -> None:
    with pytest.raises(litellm.BadRequestError) as exc_info:
        VertexGeminiConfig().map_openai_params(
            non_default_params={"reasoning_effort": "xhigh"},
            optional_params={},
            model=model,
            drop_params=False,
        )

    assert exc_info.value.status_code == 400
    assert "xhigh" in str(exc_info.value)


@pytest.mark.parametrize("model", ["gemini-2.5-flash", "gemini-3-pro-preview"])
def test_supported_reasoning_efforts_still_map(model):
    """Guards the fix against over-rejecting: every advertised value must still produce a config."""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        SUPPORTED_REASONING_EFFORTS,
    )

    for effort in SUPPORTED_REASONING_EFFORTS:
        result: Final = VertexGeminiConfig().map_openai_params(
            non_default_params={"reasoning_effort": effort},
            optional_params={},
            model=model,
            drop_params=False,
        )
        assert "thinkingConfig" in result


@pytest.fixture
def fresh_sampling_deprecation_cache() -> Iterator[None]:
    _log_gemini_sampling_params_deprecated.cache_clear()
    yield
    _log_gemini_sampling_params_deprecated.cache_clear()


def _mapped_gemini_3_models() -> tuple[str, ...]:
    return tuple(sorted(name for name in GetModelCostMap.loaded_model_cost_map() if name.startswith("gemini-3")))


def _deprecation_messages(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(r.getMessage() for r in caplog.records if "DeprecationWarning" in r.getMessage())


@pytest.mark.parametrize(("param", "value"), (("temperature", 0.2), ("top_p", 0.9), ("top_k", 5)))
@pytest.mark.usefixtures("fresh_sampling_deprecation_cache")
def test_gemini_3_sampling_deprecation_is_logged_once_per_model(
    param: str, value: float, caplog: pytest.LogCaptureFixture
) -> None:
    first, second = _mapped_gemini_3_models()[:2]
    config: Final = VertexGeminiConfig()

    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        mapped: Final = tuple(
            config.map_openai_params(
                non_default_params={param: value}, optional_params={}, model=model, drop_params=True
            )
            for model in (first, first, first, second)
        )

    deprecations: Final = _deprecation_messages(caplog)
    assert len(deprecations) == 2
    assert f"({first})" in deprecations[0]
    assert f"({second})" in deprecations[1]
    assert all(m[param] == value for m in mapped)


@pytest.mark.usefixtures("fresh_sampling_deprecation_cache")
def test_gemini_3_sampling_deprecation_is_logged_once_when_first_calls_race(caplog: pytest.LogCaptureFixture) -> None:
    model: Final = _mapped_gemini_3_models()[0]

    def map_sampling_params() -> None:
        VertexGeminiConfig().map_openai_params(
            non_default_params={"temperature": 0.2}, optional_params={}, model=model, drop_params=True
        )

    racing_call: Final = threading.Thread(target=map_sampling_params)

    def start_racing_call_while_first_warning_logs(record: logging.LogRecord) -> bool:
        if "DeprecationWarning" in record.getMessage() and racing_call.ident is None:
            racing_call.start()
            racing_call.join(timeout=0.5)
        return True

    verbose_logger.addFilter(start_racing_call_while_first_warning_logs)
    try:
        with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
            map_sampling_params()
            racing_call.join()
    finally:
        verbose_logger.removeFilter(start_racing_call_while_first_warning_logs)

    assert len(_deprecation_messages(caplog)) == 1


@pytest.mark.usefixtures("fresh_sampling_deprecation_cache")
def test_gemini_3_sampling_deprecation_for_unmapped_names_does_not_hide_mapped_models(
    caplog: pytest.LogCaptureFixture,
) -> None:
    unmapped: Final = tuple(f"gemini-3.9-flash-{uuid.uuid4().hex}" for _ in range(100))
    mapped: Final = _mapped_gemini_3_models()[0]
    config: Final = VertexGeminiConfig()

    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        for model in (*unmapped, mapped) * 2:
            config.map_openai_params(
                non_default_params={"temperature": 0.2}, optional_params={}, model=model, drop_params=True
            )

    deprecations: Final = _deprecation_messages(caplog)
    assert len(deprecations) == 2
    assert all(name not in deprecations[0] for name in unmapped)
    assert f"({mapped})" in deprecations[1]


@pytest.mark.usefixtures("fresh_sampling_deprecation_cache")
def test_gemini_3_sampling_deprecation_names_models_cataloged_only_under_vertex_ai(
    caplog: pytest.LogCaptureFixture,
) -> None:
    catalog: Final = GetModelCostMap.loaded_model_cost_map()
    vertex_only: Final = next(
        name.removeprefix("vertex_ai/")
        for name in catalog
        if name.startswith("vertex_ai/gemini-3")
        and name.removeprefix("vertex_ai/") not in catalog
        and f"gemini/{name.removeprefix('vertex_ai/')}" not in catalog
    )

    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        VertexGeminiConfig().map_openai_params(
            non_default_params={"temperature": 0.2}, optional_params={}, model=vertex_only, drop_params=True
        )

    deprecations: Final = _deprecation_messages(caplog)
    assert len(deprecations) == 1
    assert f"({vertex_only})" in deprecations[0]


@pytest.mark.usefixtures("fresh_sampling_deprecation_cache")
def test_gemini_3_sampling_deprecation_for_names_priced_at_runtime_shares_one_notice(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    priced: Final = tuple(f"gemini-3.9-flash-{uuid.uuid4().hex}" for _ in range(20))
    for name in priced:
        monkeypatch.setitem(
            litellm.model_cost,  # pyright: ignore[reportUnknownMemberType]  # registry is dynamically typed
            f"gemini/{name}",
            {"input_cost_per_token": 1e-7, "output_cost_per_token": 1e-7, "litellm_provider": "gemini"},
        )
    config: Final = VertexGeminiConfig()

    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        for model in priced * 2:
            config.map_openai_params(
                non_default_params={"temperature": 0.2}, optional_params={}, model=model, drop_params=True
            )

    deprecations: Final = _deprecation_messages(caplog)
    assert len(deprecations) == 1
    assert all(name not in deprecations[0] for name in priced)


@pytest.mark.parametrize(("param", "value"), (("temperature", 0.5), ("top_p", 0.9), ("top_k", 5)))
def test_gemini_2_5_sampling_params_log_no_deprecation(
    param: str, value: float, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        mapped: Final = VertexGeminiConfig().map_openai_params(
            non_default_params={param: value},
            optional_params={},
            model=f"gemini-2.5-flash-{uuid.uuid4().hex}",
            drop_params=True,
        )

    assert mapped[param] == value
    assert not any("DeprecationWarning" in r.getMessage() for r in caplog.records)


def _generate_content_body() -> dict:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "hi"}]},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 7,
            "totalTokenCount": 12,
        },
    }


def test_generate_content_transform_uses_reported_model_version():
    """The served modelVersion must win over the requested name so downstream
    pricing sees what actually ran."""
    import httpx

    body = {**_generate_content_body(), "modelVersion": "gemini-x-served"}
    response: Final = VertexGeminiConfig().transform_google_generate_content_to_openai_model_response(
        completion_response=body,
        model_response=ModelResponse(),
        model="gemini-x",
        logging_obj=MagicMock(),
        raw_response=httpx.Response(200, headers={}),
    )

    assert response.model == "gemini-x-served"


def test_generate_content_transform_falls_back_to_requested_model():
    import httpx

    response: Final = VertexGeminiConfig().transform_google_generate_content_to_openai_model_response(
        completion_response=_generate_content_body(),
        model_response=ModelResponse(),
        model="gemini-x",
        logging_obj=MagicMock(),
        raw_response=httpx.Response(200, headers={}),
    )

    assert response.model == "gemini-x"


def test_streaming_chunk_carries_model_version():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    chunk = {**_generate_content_body(), "modelVersion": "gemini-x-served"}
    iterator: Final = ModelResponseIterator(streaming_response=[], sync_stream=True, logging_obj=MagicMock())
    streaming_chunk: Final = iterator.chunk_parser(chunk)

    assert streaming_chunk.model == "gemini-x-served"


def test_served_model_version_reaches_assembled_stream_through_custom_stream_wrapper():
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    served_model: Final = "gemini-3.8-flash-001"
    iterator: Final = ModelResponseIterator(
        streaming_response=iter(
            [json.dumps({**_generate_content_body(), "modelVersion": served_model}) for _ in range(3)]
        ),
        sync_stream=True,
        logging_obj=MagicMock(),
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(iterator),
        model="gemini/gemini-3.8-flash",
        custom_llm_provider="gemini",
        logging_obj=MagicMock(),
    )

    chunks: Final = list(wrapper)

    assert len(chunks) >= 3
    for chunk in chunks[:-1]:
        assert chunk._hidden_params["provider_response_model"] == served_model
    assembled: Final = litellm.stream_chunk_builder(chunks=list(chunks), messages=[{"role": "user", "content": "hi"}])
    assert assembled._hidden_params["provider_response_model"] == served_model


def test_generate_content_transform_strips_version_suffix_from_model_version():
    import httpx

    body: Final = {**_generate_content_body(), "modelVersion": "gemini-3.8-flash-001@default"}
    response: Final = VertexGeminiConfig().transform_google_generate_content_to_openai_model_response(
        completion_response=body,
        model_response=ModelResponse(),
        model="gemini-3.8-flash",
        logging_obj=MagicMock(),
        raw_response=httpx.Response(200, headers={}),
    )

    assert response.model == "gemini-3.8-flash-001"


def test_prompt_blocked_chunk_keeps_served_model_version():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    chunk: Final = {
        "promptFeedback": {"blockReason": "SAFETY", "blockReasonMessage": "prompt was blocked"},
        "modelVersion": "gemini-3.8-flash-001",
        "responseId": "resp-1",
    }
    iterator: Final = ModelResponseIterator(streaming_response=[], sync_stream=True, logging_obj=MagicMock())

    streaming_chunk: Final = iterator.chunk_parser(chunk)

    assert streaming_chunk.model == "gemini-3.8-flash-001"
    assert streaming_chunk.choices[0].finish_reason == "content_filter"


def test_gemini_candidate_with_finish_reason_no_content_chat_completion():
    config = VertexGeminiConfig()
    completion_response = {
        "candidates": [
            {
                "finishReason": "NO_IMAGE",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 19,
            "candidatesTokenCount": 0,
            "totalTokenCount": 19,
        },
    }
    model_response = ModelResponse()
    logging_obj = MagicMock()
    raw_response = MagicMock()
    raw_response.headers = {}

    resp = config.transform_google_generate_content_to_openai_model_response(
        completion_response=completion_response,
        model_response=model_response,
        model="gemini-2.5-flash-image",
        logging_obj=logging_obj,
        raw_response=raw_response,
    )
    assert len(resp.choices) == 1
    assert resp.choices[0].finish_reason == "content_filter"
    assert resp.choices[0].message.content is None
    assert resp.choices[0].provider_specific_fields["native_finish_reason"] == "NO_IMAGE"


@pytest.mark.parametrize(
    ("google_signal", "expected_provider_specific_fields"),
    [
        ({"candidates": [{"finishReason": "RECITATION", "index": 0}]}, {"native_finish_reason": "RECITATION"}),
        ({"candidates": [{"finishReason": "SAFETY", "index": 0}]}, {"native_finish_reason": "SAFETY"}),
        ({"candidates": [{"finishReason": "IMAGE_SAFETY", "index": 0}]}, {"native_finish_reason": "IMAGE_SAFETY"}),
        (
            {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT", "blockReasonMessage": "blocked"}},
            {"block_reason": "PROHIBITED_CONTENT"},
        ),
    ],
)
def test_non_streamed_content_filter_choice_keeps_google_reason(
    google_signal: dict[str, object], expected_provider_specific_fields: dict[str, str]
):
    completion_response: Final = {
        **google_signal,
        "usageMetadata": {"promptTokenCount": 23, "candidatesTokenCount": 4, "totalTokenCount": 27},
    }

    resp: Final = VertexGeminiConfig().transform_google_generate_content_to_openai_model_response(
        completion_response=completion_response,
        model_response=ModelResponse(),
        model="gemini-2.5-flash",
        logging_obj=MagicMock(),
        raw_response=MagicMock(headers={}),
    )

    assert len(resp.choices) == 1
    assert resp.choices[0].finish_reason == "content_filter"
    assert resp.choices[0].message.content is None
    assert resp.choices[0].provider_specific_fields == expected_provider_specific_fields
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens, resp.usage.total_tokens) == (23, 4, 27)


@pytest.mark.parametrize(
    "google_signal",
    [
        {"candidates": [{"finishReason": "IMAGE_SAFETY", "index": 0}]},
        {"candidates": [{"finishReason": "SAFETY", "index": 0}]},
        {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
    ],
)
def test_non_streamed_content_filter_reply_counts_thinking_tokens(google_signal: dict[str, object]):
    completion_response: Final = {
        **google_signal,
        "usageMetadata": {
            "promptTokenCount": 9,
            "thoughtsTokenCount": 156,
            "totalTokenCount": 165,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 9}],
        },
    }

    resp: Final = VertexGeminiConfig().transform_google_generate_content_to_openai_model_response(
        completion_response=completion_response,
        model_response=ModelResponse(),
        model="gemini-3-pro-image",
        logging_obj=MagicMock(),
        raw_response=MagicMock(headers={}),
    )

    assert resp.choices[0].finish_reason == "content_filter"
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens, resp.usage.total_tokens) == (9, 156, 165)
    assert resp.usage.completion_tokens_details.reasoning_tokens == 156
    assert resp.usage.prompt_tokens_details.text_tokens == 9


@dataclass(frozen=True, slots=True)
class _GoogleReasonOutcome:
    document: Mapping[str, object]
    frames: tuple[Mapping[str, object], ...]
    text: str
    finish_reason: str
    reason_fields: Mapping[str, str]
    note: str | None = None


_GOOGLE_REASON_USAGE: Final = {"promptTokenCount": 11, "candidatesTokenCount": 5, "totalTokenCount": 16}


def _google_text_frame(text: str) -> Mapping[str, object]:
    return {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "index": 0}]}


def _google_finished(candidate: Mapping[str, object]) -> Mapping[str, object]:
    return {"candidates": [{**candidate, "index": 0}], "usageMetadata": _GOOGLE_REASON_USAGE}


def _with_note(fields: Mapping[str, str], key: str, note: str | None) -> Mapping[str, str]:
    return {**fields, **({key: note} if note is not None else {})}


def _flagged_outcome(reason: str, note: str | None = None) -> _GoogleReasonOutcome:
    candidate: Final = _with_note({"finishReason": reason}, "finishMessage", note)
    return _GoogleReasonOutcome(
        document=_google_finished(candidate),
        frames=(_google_text_frame("Waves fold "), _google_finished(candidate)),
        text="Waves fold ",
        finish_reason="content_filter",
        reason_fields={"native_finish_reason": reason},
        note=note,
    )


def _blocked_outcome(reason: str, note: str | None = None) -> _GoogleReasonOutcome:
    blocked: Final = {
        "promptFeedback": _with_note({"blockReason": reason}, "blockReasonMessage", note),
        "usageMetadata": {"promptTokenCount": 9, "totalTokenCount": 9},
    }
    return _GoogleReasonOutcome(
        document=blocked,
        frames=(blocked,),
        text="",
        finish_reason="content_filter",
        reason_fields={"block_reason": reason},
        note=note,
    )


def _finished_after_text_outcome(native: str, finish_reason: str, note: str | None = None) -> _GoogleReasonOutcome:
    finish: Final = _with_note({"finishReason": native}, "finishMessage", note)
    return _GoogleReasonOutcome(
        document=_google_finished(
            {"content": {"role": "model", "parts": [{"text": "Waves fold silver light."}]}, **finish}
        ),
        frames=(
            _google_text_frame("Waves fold "),
            _google_text_frame("silver light."),
            _google_finished(finish),
        ),
        text="Waves fold silver light.",
        finish_reason=finish_reason,
        reason_fields={"native_finish_reason": native},
        note=note,
    )


_GOOGLE_NOTE_OUTCOMES: Final = (
    pytest.param(_flagged_outcome("SAFETY", "Candidate was blocked for safety."), id="flagged_with_note"),
    pytest.param(_blocked_outcome("PROHIBITED_CONTENT", "Prompt was blocked."), id="blocked_with_note"),
    pytest.param(
        _finished_after_text_outcome(
            "MALFORMED_FUNCTION_CALL", "stop", "Malformed function call: print(default_api.lookup(city='Paris'"
        ),
        id="malformed_function_call_with_note",
    ),
)
_GOOGLE_REASON_OUTCOMES: Final = (
    *_GOOGLE_NOTE_OUTCOMES,
    pytest.param(_flagged_outcome("RECITATION"), id="flagged_without_note"),
    pytest.param(_blocked_outcome("SAFETY"), id="blocked_without_note"),
    pytest.param(_finished_after_text_outcome("STOP", "stop"), id="stop"),
    pytest.param(_finished_after_text_outcome("MALFORMED_FUNCTION_CALL", "stop"), id="malformed_function_call"),
)


def _google_reason_handler(outcome: _GoogleReasonOutcome) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        if ":streamGenerateContent" not in request.url.path:
            return httpx.Response(200, json=dict(outcome.document))
        return httpx.Response(
            200,
            content="".join(f"data: {json.dumps(frame)}\r\n\r\n" for frame in outcome.frames).encode(),
            headers={"content-type": "text/event-stream"},
        )

    return handler


async def _google_reason_stream(outcome: _GoogleReasonOutcome, is_async: bool) -> tuple[ModelResponseStream, ...]:
    transport: Final = httpx.MockTransport(_google_reason_handler(outcome))
    request: Final = {
        "model": "gemini/gemini-3.8-flash",
        "messages": [{"role": "user", "content": "Describe the sea."}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "api_key": "fake-gemini-key",
    }
    if is_async:
        stream: Final = await litellm.acompletion(**request, client=AsyncHTTPHandler(transport=transport))
        return tuple([chunk async for chunk in stream])
    return tuple(litellm.completion(**request, client=HTTPHandler(client=httpx.Client(transport=transport))))


def _stream_choices(chunks: Sequence[ModelResponseStream]) -> tuple[StreamingChoices, ...]:
    return tuple(chain.from_iterable(chunk.choices for chunk in chunks))


def _finish_choices(chunks: Sequence[ModelResponseStream]) -> tuple[StreamingChoices, ...]:
    return tuple(choice for choice in _stream_choices(chunks) if choice.finish_reason)


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("outcome", _GOOGLE_REASON_OUTCOMES)
async def test_streamed_finish_chunk_and_rebuilt_choice_carry_google_reason(
    outcome: _GoogleReasonOutcome, is_async: bool
) -> None:
    chunks: Final = await _google_reason_stream(outcome, is_async)

    finish_choices: Final = _finish_choices(chunks)
    assert len(finish_choices) == 1, chunks
    assert getattr(finish_choices[0], "provider_specific_fields", None) == outcome.reason_fields
    rebuilt: Final = litellm.stream_chunk_builder(list(chunks))
    assert rebuilt is not None
    assert getattr(rebuilt.choices[0], "provider_specific_fields", None) == outcome.reason_fields


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("outcome", _GOOGLE_REASON_OUTCOMES)
async def test_streamed_google_outcome_keeps_text_finish_reason_and_usage(
    outcome: _GoogleReasonOutcome, is_async: bool
) -> None:
    chunks: Final = await _google_reason_stream(outcome, is_async)

    assert "".join(choice.delta.content or "" for choice in _stream_choices(chunks)) == outcome.text
    assert [choice.finish_reason for choice in _finish_choices(chunks)] == [outcome.finish_reason]
    usage: Final = next(chunk.usage for chunk in reversed(chunks) if getattr(chunk, "usage", None))
    usage_metadata: Final = outcome.frames[-1]["usageMetadata"]
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (
        usage_metadata["promptTokenCount"],
        usage_metadata.get("candidatesTokenCount", 0),
        usage_metadata["totalTokenCount"],
    )


def _google_reason_completion(outcome: _GoogleReasonOutcome) -> ModelResponse:
    return litellm.completion(
        model="gemini/gemini-3.8-flash",
        messages=[{"role": "user", "content": "Describe the sea."}],
        api_key="fake-gemini-key",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_google_reason_handler(outcome)))),
    )


@pytest.mark.parametrize("outcome", _GOOGLE_REASON_OUTCOMES)
def test_non_streamed_choice_carries_only_googles_reason_code(outcome: _GoogleReasonOutcome) -> None:
    response: Final = _google_reason_completion(outcome)

    assert response.choices[0].finish_reason == outcome.finish_reason
    assert response.choices[0].provider_specific_fields == outcome.reason_fields


@pytest.mark.parametrize("outcome", _GOOGLE_NOTE_OUTCOMES)
def test_non_streamed_response_never_contains_googles_free_text_note(outcome: _GoogleReasonOutcome) -> None:
    assert outcome.note is not None

    assert outcome.note not in _google_reason_completion(outcome).model_dump_json()


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("outcome", _GOOGLE_NOTE_OUTCOMES)
async def test_streamed_chunks_and_rebuilt_response_never_contain_googles_free_text_note(
    outcome: _GoogleReasonOutcome, is_async: bool
) -> None:
    assert outcome.note is not None
    chunks: Final = await _google_reason_stream(outcome, is_async)

    assert [chunk for chunk in chunks if outcome.note in chunk.model_dump_json()] == []
    rebuilt: Final = litellm.stream_chunk_builder(list(chunks))
    assert rebuilt is not None
    assert outcome.note not in rebuilt.model_dump_json()


_SAFETY_FINISH: Final = {"finishReason": "SAFETY", "finishMessage": "Candidate was blocked for safety."}


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "trailing_frame",
    [
        pytest.param({"usageMetadata": _GOOGLE_REASON_USAGE}, id="usage_only"),
        pytest.param(
            {**_google_text_frame(""), "usageMetadata": _GOOGLE_REASON_USAGE}, id="candidate_without_finish_reason"
        ),
    ],
)
async def test_streamed_named_finish_keeps_its_reason_when_a_frame_follows_it(
    trailing_frame: Mapping[str, object], is_async: bool
) -> None:
    outcome: Final = _GoogleReasonOutcome(
        document=_google_finished(_SAFETY_FINISH),
        frames=(_google_text_frame("Waves fold "), _google_finished(_SAFETY_FINISH), trailing_frame),
        text="Waves fold ",
        finish_reason="content_filter",
        reason_fields={"native_finish_reason": "SAFETY"},
    )

    chunks: Final = await _google_reason_stream(outcome, is_async)

    finish_choices: Final = _finish_choices(chunks)
    assert [choice.finish_reason for choice in finish_choices] == ["content_filter"]
    assert getattr(finish_choices[0], "provider_specific_fields", None) == outcome.reason_fields
    rebuilt: Final = litellm.stream_chunk_builder(list(chunks))
    assert rebuilt is not None
    assert rebuilt.choices[0].finish_reason == "content_filter"
    assert getattr(rebuilt.choices[0], "provider_specific_fields", None) == outcome.reason_fields


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "last_part",
    [
        pytest.param({"text": "silver light."}, id="text"),
        pytest.param({"text": "", "thoughtSignature": "c2lnbmF0dXJl"}, id="thought_signature"),
    ],
)
async def test_streamed_last_event_with_a_delta_keeps_googles_reason_off_the_chunk_before_the_finish(
    last_part: Mapping[str, str], is_async: bool
) -> None:
    last_event: Final = {"content": {"role": "model", "parts": [last_part]}, "finishReason": "STOP"}
    outcome: Final = _GoogleReasonOutcome(
        document=_google_finished(last_event),
        frames=(_google_text_frame("Waves fold "), _google_finished(last_event)),
        text=f"Waves fold {last_part['text']}",
        finish_reason="stop",
        reason_fields={"native_finish_reason": "STOP"},
    )

    chunks: Final = await _google_reason_stream(outcome, is_async)

    unfinished_fields: Final = [
        fields
        for choice in _stream_choices(chunks)
        if not choice.finish_reason and (fields := getattr(choice, "provider_specific_fields", None))
    ]
    assert unfinished_fields == []
    finish_choices: Final = _finish_choices(chunks)
    assert [getattr(choice, "provider_specific_fields", None) for choice in finish_choices] == [outcome.reason_fields]
    rebuilt: Final = litellm.stream_chunk_builder(list(chunks))
    assert rebuilt is not None
    assert getattr(rebuilt.choices[0], "provider_specific_fields", None) == outcome.reason_fields


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_streamed_unspecified_finish_code_never_reaches_a_chunk_or_the_rebuilt_choice(is_async: bool) -> None:
    unspecified: Final = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "silver "}]},
                "finishReason": "FINISH_REASON_UNSPECIFIED",
                "index": 0,
            }
        ]
    }
    stopped: Final = {"content": {"role": "model", "parts": [{"text": "light."}]}, "finishReason": "STOP"}
    outcome: Final = _GoogleReasonOutcome(
        document=_google_finished(stopped),
        frames=(_google_text_frame("Waves fold "), unspecified, _google_finished(stopped)),
        text="Waves fold silver light.",
        finish_reason="stop",
        reason_fields={"native_finish_reason": "STOP"},
    )

    chunks: Final = await _google_reason_stream(outcome, is_async)

    assert [
        fields for choice in _stream_choices(chunks) if (fields := getattr(choice, "provider_specific_fields", None))
    ] == [outcome.reason_fields]
    rebuilt: Final = litellm.stream_chunk_builder(list(chunks))
    assert rebuilt is not None
    assert getattr(rebuilt.choices[0], "provider_specific_fields", None) == outcome.reason_fields


def test_gemini_candidate_with_finish_reason_no_content_anthropic_messages():
    from litellm.llms.anthropic.messages.adapters.transformation import (
        LiteLLMAnthropicMessagesAdapter,
    )

    config = VertexGeminiConfig()
    completion_response = {
        "candidates": [
            {
                "finishReason": "NO_IMAGE",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 19,
            "candidatesTokenCount": 0,
            "totalTokenCount": 19,
        },
    }
    resp = config.transform_google_generate_content_to_openai_model_response(
        completion_response=completion_response,
        model_response=ModelResponse(),
        model="gemini-2.5-flash-image",
        logging_obj=MagicMock(),
        raw_response=MagicMock(headers={}),
    )

    adapter = LiteLLMAnthropicMessagesAdapter()
    anthropic_resp = adapter.translate_openai_response_to_anthropic(
        response=resp,
        tool_name_mapping={},
    )
    assert anthropic_resp["stop_reason"] == "refusal"
    assert anthropic_resp["content"] == []


def test_gemini_candidate_with_finish_reason_no_content_responses_api():
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    config = VertexGeminiConfig()
    completion_response = {
        "candidates": [
            {
                "finishReason": "NO_IMAGE",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 19,
            "candidatesTokenCount": 0,
            "totalTokenCount": 19,
        },
    }
    resp = config.transform_google_generate_content_to_openai_model_response(
        completion_response=completion_response,
        model_response=ModelResponse(),
        model="gemini-2.5-flash-image",
        logging_obj=MagicMock(),
        raw_response=MagicMock(headers={}),
    )

    responses_resp = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="Generate picture",
        responses_api_request={},
        chat_completion_response=resp,
    )
    assert responses_resp.status == "incomplete"
    assert responses_resp.incomplete_details is not None
    assert responses_resp.incomplete_details.reason == "content_filter"


def test_gemini_candidate_other_finish_reasons_no_content():
    from litellm.llms.anthropic.messages.adapters.transformation import (
        LiteLLMAnthropicMessagesAdapter,
    )
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    config = VertexGeminiConfig()
    max_tokens_response = {
        "candidates": [{"finishReason": "MAX_TOKENS", "index": 0}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 50, "totalTokenCount": 60},
    }
    resp_length = config.transform_google_generate_content_to_openai_model_response(
        completion_response=max_tokens_response,
        model_response=ModelResponse(),
        model="gemini-2.5-flash",
        logging_obj=MagicMock(),
        raw_response=MagicMock(headers={}),
    )
    assert len(resp_length.choices) == 1
    assert resp_length.choices[0].finish_reason == "length"
    assert resp_length.choices[0].provider_specific_fields["native_finish_reason"] == "MAX_TOKENS"

    anthropic_length = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(
        response=resp_length,
        tool_name_mapping={},
    )
    assert anthropic_length["stop_reason"] == "max_tokens"

    responses_length = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="thinking request",
        responses_api_request={},
        chat_completion_response=resp_length,
    )
    assert responses_length.status == "incomplete"
    assert responses_length.incomplete_details.reason == "max_output_tokens"


def test_gemini_candidate_with_finish_reason_no_content_streaming_chunk():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        ModelResponseIterator,
    )

    chunk: Final = {
        "candidates": [{"finishReason": "NO_IMAGE", "index": 0}],
        "usageMetadata": {"promptTokenCount": 19, "candidatesTokenCount": 0, "totalTokenCount": 19},
    }
    iterator: Final = ModelResponseIterator(streaming_response=[], sync_stream=True, logging_obj=MagicMock())

    streaming_chunk: Final = iterator.chunk_parser(chunk)

    assert len(streaming_chunk.choices) == 1
    assert streaming_chunk.choices[0].finish_reason == "content_filter"
    assert streaming_chunk.choices[0].delta.content is None
    assert streaming_chunk.choices[0].delta.tool_calls is None


def test_gemini_multi_candidate_messages_do_not_share_state():
    config: Final = VertexGeminiConfig()
    completion_response: Final = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {"text": "Let me check the weather.", "thought": True},
                        {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}},
                    ],
                },
                "finishReason": "STOP",
                "index": 0,
            },
            {
                "content": {"role": "model", "parts": [{"text": "It is sunny in Paris."}]},
                "finishReason": "STOP",
                "index": 1,
            },
        ],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 20, "totalTokenCount": 30},
    }

    resp: Final = config.transform_google_generate_content_to_openai_model_response(
        completion_response=completion_response,
        model_response=ModelResponse(),
        model="gemini-2.5-flash",
        logging_obj=MagicMock(),
        raw_response=MagicMock(headers={}),
    )

    assert len(resp.choices) == 2
    assert resp.choices[0].finish_reason == "tool_calls"
    assert resp.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert resp.choices[0].message.reasoning_content == "Let me check the weather."
    assert resp.choices[1].finish_reason == "stop"
    assert resp.choices[1].message.content == "It is sunny in Paris."
    assert resp.choices[1].message.tool_calls is None
    assert getattr(resp.choices[1].message, "reasoning_content", None) is None
    assert resp.choices[1].provider_specific_fields["native_finish_reason"] == "STOP"


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="function")
def isolate_litellm_state():
    """
    Per-function isolation fixture.

    Resets litellm globals to their true defaults before each test and
    restores them afterward, so tests don't leak side effects.
    Works safely under pytest-xdist parallel execution.
    """
    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in ("pre_call_rules", "post_call_rules"):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
        "pre_call_rules",
        "post_call_rules",
    ):
        if hasattr(litellm, attr):
            setattr(litellm, attr, [])
    for attr, default_val in _SCALAR_DEFAULTS.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, default_val)
    yield
    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    publish(litellm.model_cost)


_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "num_retries_per_request": getattr(litellm, "num_retries_per_request", None),
    "request_timeout": getattr(litellm, "request_timeout", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "default_fallbacks": getattr(litellm, "default_fallbacks", None),
    "enable_azure_ad_token_refresh": getattr(litellm, "enable_azure_ad_token_refresh", None),
    "tag_budget_config": getattr(litellm, "tag_budget_config", None),
    "model_cost": getattr(litellm, "model_cost", None),
    "token_counter": getattr(litellm, "token_counter", None),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
}


@pytest.fixture(scope="module")
def setup_and_teardown():
    """
    Module-scoped setup. Reloads litellm only in single-process mode
    (skipped under xdist to avoid cross-worker interference).
    """
    import litellm

    worker_id = os.environ.get("PYTEST_XDIST_WORKER", None)
    if worker_id is None:
        importlib.reload(litellm)
        try:
            if hasattr(litellm, "proxy") and hasattr(litellm.proxy, "proxy_server"):
                import litellm.proxy.proxy_server

                importlib.reload(litellm.proxy.proxy_server)
        except Exception as e:
            print(f"Error reloading litellm.proxy.proxy_server: {e}")
        if hasattr(litellm, "in_memory_llm_clients_cache"):
            litellm.in_memory_llm_clients_cache.flush_cache()
    yield


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
def test_thought_true_creates_thinking_block():
    """
    Test that a part with thought=True and non-empty text creates a thinking block.
    Per Google's docs, parts must have thought=True to be thinking content.
    """
    parts = [{"text": "Some thinking", "thought": True, "thoughtSignature": "sig-1"}]
    config = VertexGeminiConfig()
    thinking_blocks = config._extract_thinking_blocks_from_parts(parts)
    assert len(thinking_blocks) == 1
    block = thinking_blocks[0]
    assert block["thinking"] == "Some thinking"
    assert block["signature"] == "sig-1"


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
def test_thought_true_with_empty_text_creates_block():
    """
    Test that a part with thought=True but empty text still creates a thinking block.
    """
    parts = [{"text": "", "thought": True, "thoughtSignature": "sig-2"}]
    config = VertexGeminiConfig()
    thinking_blocks = config._extract_thinking_blocks_from_parts(parts)
    assert len(thinking_blocks) == 1
    assert thinking_blocks[0]["thinking"] == ""


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
def test_thought_signature_without_thought_does_not_create_block():
    """
    Test that a part with thoughtSignature but without thought=True does NOT create
    a thinking block. Per Google's docs, thoughtSignature is for multi-turn context
    preservation and does not indicate that the content is thinking.
    """
    parts = [{"text": "Some text", "thoughtSignature": "sig-3"}]
    config = VertexGeminiConfig()
    thinking_blocks = config._extract_thinking_blocks_from_parts(parts)
    assert thinking_blocks == []


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
def test_extract_thought_signatures_from_regular_parts():
    """
    Test that thoughtSignatures are extracted from regular text parts (without thought=True).
    This is the key feature for Gemini 3 multi-turn context preservation.
    """
    parts = [{"text": "I am Gemini", "thoughtSignature": "sig-regular-123"}]
    config = VertexGeminiConfig()

    # Should NOT create thinking block
    thinking_blocks = config._extract_thinking_blocks_from_parts(parts)
    assert thinking_blocks == []

    # Should extract thought signature
    signatures = config._extract_thought_signatures_from_parts(parts)
    assert signatures is not None
    assert len(signatures) == 1
    assert signatures[0] == "sig-regular-123"


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
def test_extract_multiple_thought_signatures():
    """
    Test extraction of multiple thoughtSignatures from different parts.
    """
    parts = [
        {"text": "Part 1", "thoughtSignature": "sig-1"},
        {"text": "Part 2", "thoughtSignature": "sig-2"},
        {"text": "Part 3"},  # No signature
    ]
    config = VertexGeminiConfig()
    signatures = config._extract_thought_signatures_from_parts(parts)

    assert signatures is not None
    assert len(signatures) == 2
    assert signatures[0] == "sig-1"
    assert signatures[1] == "sig-2"


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
def test_round_trip_thought_signature_in_conversation():
    """
    Test that thoughtSignatures are properly round-tripped through conversation history.
    This ensures multi-turn context preservation works correctly.
    """
    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": "Hi there",
            "provider_specific_fields": {"thought_signatures": ["sig-round-trip-abc"]},
        },
        {"role": "user", "content": "How are you?"},
    ]

    gemini_contents = gemini_convert_messages_with_history(messages)

    # Find the assistant (model) message
    model_message = None
    for content in gemini_contents:
        if content.get("role") == "model":
            model_message = content
            break

    assert model_message is not None
    assert len(model_message["parts"]) >= 1

    # Check that the text part has the thoughtSignature
    text_part = model_message["parts"][0]
    assert text_part["text"] == "Hi there"
    assert "thoughtSignature" in text_part
    assert text_part["thoughtSignature"] == "sig-round-trip-abc"


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
def test_round_trip_without_thought_signature_still_works():
    """
    Test that messages without thoughtSignatures continue to work normally.
    This ensures backward compatibility.
    """
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
        {"role": "user", "content": "How are you?"},
    ]

    gemini_contents = gemini_convert_messages_with_history(messages)

    # Find the assistant (model) message
    model_message = None
    for content in gemini_contents:
        if content.get("role") == "model":
            model_message = content
            break

    assert model_message is not None
    assert len(model_message["parts"]) >= 1

    # Check that the text part works without thoughtSignature
    text_part = model_message["parts"][0]
    assert text_part["text"] == "Hi there"
    assert "thoughtSignature" not in text_part


def test_gemini_context_caching_with_ttl():
    """Test Gemini context caching with TTL support"""

    messages_with_ttl = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "Here is the full text of a complex legal agreement" * 400,
                    "cache_control": {"type": "ephemeral", "ttl": "3600s"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What are the key terms and conditions in this agreement?",
                    "cache_control": {"type": "ephemeral", "ttl": "7200s"},
                }
            ],
        },
    ]

    result = transform_openai_messages_to_gemini_context_caching(
        model="gemini-1.5-pro",
        messages=messages_with_ttl,
        cache_key="test-ttl-cache-key",
        ttl=cached_block_ttl(messages_with_ttl),
        custom_llm_provider="gemini",
        vertex_project=None,
        vertex_location=None,
    )

    assert "ttl" in result
    assert result["ttl"] == "3600s"
    assert result["model"] == "models/gemini-1.5-pro"
    assert result["displayName"] == "test-ttl-cache-key"

    messages_invalid_ttl = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Cached content with invalid TTL",
                    "cache_control": {"type": "ephemeral", "ttl": "invalid_ttl"},
                }
            ],
        }
    ]

    result_invalid = transform_openai_messages_to_gemini_context_caching(
        model="gemini-1.5-pro",
        messages=messages_invalid_ttl,
        cache_key="test-invalid-ttl",
        ttl=cached_block_ttl(messages_invalid_ttl),
        custom_llm_provider="gemini",
        vertex_project=None,
        vertex_location=None,
    )

    assert "ttl" not in result_invalid
    assert result_invalid["model"] == "models/gemini-1.5-pro"
    assert result_invalid["displayName"] == "test-invalid-ttl"

    messages_no_ttl = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Cached content without TTL",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
    ]

    result_no_ttl = transform_openai_messages_to_gemini_context_caching(
        model="gemini-1.5-pro",
        messages=messages_no_ttl,
        cache_key="test-no-ttl",
        ttl=cached_block_ttl(messages_no_ttl),
        custom_llm_provider="gemini",
        vertex_project=None,
        vertex_location=None,
    )

    assert "ttl" not in result_no_ttl
    assert result_no_ttl["model"] == "models/gemini-1.5-pro"
    assert result_no_ttl["displayName"] == "test-no-ttl"

    messages_mixed = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "System message with TTL",
                    "cache_control": {"type": "ephemeral", "ttl": "1800s"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "User message without TTL",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        {"role": "assistant", "content": "Assistant response without cache control"},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Another user message",
                    "cache_control": {"type": "ephemeral", "ttl": "900s"},
                }
            ],
        },
    ]

    cached_messages, non_cached_messages = separate_cached_messages(messages_mixed, lambda _: True)
    assert len(cached_messages) > 0
    assert len(non_cached_messages) > 0

    result_mixed = transform_openai_messages_to_gemini_context_caching(
        model="gemini-1.5-pro",
        messages=messages_mixed,
        cache_key="test-mixed-ttl",
        ttl=cached_block_ttl(messages_mixed),
        custom_llm_provider="gemini",
        vertex_project=None,
        vertex_location=None,
    )

    assert "ttl" in result_mixed
    assert result_mixed["ttl"] == "1800s"
    assert result_mixed["model"] == "models/gemini-1.5-pro"
    assert result_mixed["displayName"] == "test-mixed-ttl"


def test_gemini_context_caching_separate_messages():
    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "Here is the full text of a complex legal agreement" * 400,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What are the key terms and conditions in this agreement?",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        {
            "role": "assistant",
            "content": "Certainly! the key terms and conditions are the following: the contract is 1 year long for $10/mo",
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What are the key terms and conditions in this agreement?",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]
    cached_messages, non_cached_messages = separate_cached_messages(messages, lambda _: True)
    print(cached_messages)
    print(non_cached_messages)
    assert len(cached_messages) > 0, "Cached messages should be present"
    assert len(non_cached_messages) > 0, "Non-cached messages should be present"


@pytest.mark.parametrize(
    "model_name",
    [
        "gemini/gemini-2.5-flash-image",
        "gemini/gemini-2.0-flash-preview-image-generation",
        "gemini/gemini-3-pro-image-preview",
    ],
)
def test_gemini_flash_image_preview_models(model_name: str):
    """
    Validate Gemini Flash image preview models route through image_generation()
    and invoke the generateContent endpoint returning inline image data.
    """
    from unittest.mock import MagicMock, patch

    from litellm.types.utils import ImageObject, ImageResponse

    mock_response = ImageResponse()
    mock_response.data = [ImageObject(b64_json="test_base64_data", url=None)]

    with patch("litellm.llms.custom_httpx.llm_http_handler.HTTPHandler.post") as mock_post:
        mock_http_response = MagicMock()
        mock_http_response.json.return_value = {
            "candidates": [{"content": {"parts": [{"inlineData": {"data": "test_base64_image_data"}}]}}]
        }
        mock_http_response.status_code = 200
        mock_post.return_value = mock_http_response

        response = litellm.image_generation(
            model=model_name,
            prompt="Generate a simple test image",
            api_key="test_api_key",
        )

        assert response is not None
        assert hasattr(response, "data")
        assert response.data is not None
        assert len(response.data) > 0

        mock_post.assert_called_once()
        call_args = mock_post.call_args
        called_url = call_args[0][0] if call_args[0] else call_args.kwargs.get("url", "")

        assert ":generateContent" in called_url
        assert model_name.split("/", 1)[1] in called_url

        request_data = call_args.kwargs.get("json", {})
        assert "contents" in request_data
        assert "parts" in request_data["contents"][0]

        assert "generationConfig" in request_data
        assert "response_modalities" in request_data["generationConfig"]
        assert request_data["generationConfig"]["response_modalities"] == [
            "IMAGE",
            "TEXT",
        ]


@pytest.mark.parametrize(
    "model, kwargs, expected_image_config",
    [
        (
            "gemini/gemini-3-pro-image-preview",
            {"imageConfig": {"aspectRatio": "16:9", "imageSize": "512px"}},
            {"aspectRatio": "16:9", "imageSize": "512px"},
        ),
        (
            "gemini/gemini-2.5-flash-image",
            {"size": "2048x2048"},
            {"aspectRatio": "1:1"},
        ),
    ],
)
def test_gemini_image_generation_forwards_image_config(model: str, kwargs: dict, expected_image_config: dict):
    from unittest.mock import MagicMock, patch

    with patch("litellm.llms.custom_httpx.llm_http_handler.HTTPHandler.post") as mock_post:
        mock_http_response = MagicMock()
        mock_http_response.json.return_value = {
            "candidates": [{"content": {"parts": [{"inlineData": {"data": "test_base64_image_data"}}]}}]
        }
        mock_http_response.status_code = 200
        mock_post.return_value = mock_http_response

        litellm.image_generation(
            model=model,
            prompt="Generate a simple test image",
            api_key="test_api_key",
            **kwargs,
        )

        request_data = mock_post.call_args.kwargs.get("json", {})
        assert request_data["generationConfig"]["imageConfig"] == expected_image_config


def test_gemini_image_generation_image_config_takes_precedence_over_size():
    from litellm.llms.gemini.image_generation.transformation import GoogleImageGenConfig

    explicit_image_config = {"aspectRatio": "16:9", "imageSize": "2K"}

    mapped_params = GoogleImageGenConfig().map_openai_params(
        non_default_params={
            "imageConfig": explicit_image_config,
            "size": "768x1376",
        },
        optional_params={},
        model="gemini-3-pro-image-preview",
        drop_params=False,
    )

    assert mapped_params["imageConfig"] == explicit_image_config


def test_gemini_image_generation_ignores_non_dict_image_config():
    from litellm.llms.gemini.image_generation.transformation import GoogleImageGenConfig

    mapped_params = GoogleImageGenConfig().map_openai_params(
        non_default_params={
            "size": "768x1376",
            "imageConfig": "not-a-dict",
        },
        optional_params={},
        model="gemini-3-pro-image-preview",
        drop_params=False,
    )

    assert mapped_params["imageConfig"] == {"aspectRatio": "9:16", "imageSize": "1K"}


@pytest.mark.parametrize(
    "size, expected_aspect_ratio, expected_image_size",
    GEMINI_3_IMAGE_SIZE_MAPPINGS,
)
def test_gemini_image_generation_openai_size_maps_to_google_table(
    size: str, expected_aspect_ratio: str, expected_image_size: str
):
    """Flash table as of 2026-10-26, https://ai.google.dev/gemini-api/docs/image-generation#aspect_ratios_and_image_size."""
    from litellm.llms.gemini.common_utils import (
        map_openai_size_to_gemini_image_config,
    )

    assert map_openai_size_to_gemini_image_config(size, "gemini-3.1-flash-image", drop_params=False) == {
        "aspectRatio": expected_aspect_ratio,
        "imageSize": expected_image_size,
    }


@pytest.mark.parametrize(
    "size, expected_aspect_ratio, expected_image_size",
    [
        ("1000x1800", "9:16", "1K"),
        ("1800x1000", "16:9", "1K"),
        ("3000x3000", "1:1", "2K"),
        ("500x500", "1:1", "512"),
        ("1280x896", "4:3", "1K"),
        ("896x1280", "3:4", "1K"),
    ],
)
def test_gemini_image_generation_openai_size_snaps_to_nearest_option(
    size: str, expected_aspect_ratio: str, expected_image_size: str
):
    from litellm.llms.gemini.common_utils import (
        map_openai_size_to_gemini_image_config,
    )

    assert map_openai_size_to_gemini_image_config(size, "gemini-3.1-flash-image", drop_params=False) == {
        "aspectRatio": expected_aspect_ratio,
        "imageSize": expected_image_size,
    }


@pytest.mark.parametrize("size", ["auto", "invalid", "0x1024", "1024x0"])
def test_gemini_image_generation_openai_size_auto_uses_google_defaults(size: str):
    from litellm.llms.gemini.common_utils import (
        map_openai_size_to_gemini_image_config,
    )

    assert map_openai_size_to_gemini_image_config(size, "gemini-3-pro-image-preview", drop_params=False) is None


def test_gemini_thinking_budget_0():
    litellm.turn_on_debug()
    import json

    from litellm.types.utils import CallTypes
    from litellm.utils import return_raw_request

    raw_request = return_raw_request(
        endpoint=CallTypes.completion,
        kwargs={
            "model": "gemini/gemini-2.5-flash",
            "messages": [
                {
                    "role": "user",
                    "content": "Explain the concept of Occam's Razor and provide a simple, everyday example",
                }
            ],
            "thinking": {"type": "enabled", "budget_tokens": 0},
        },
    )
    print(json.dumps(raw_request, indent=4, default=str))
    assert "0" in json.dumps(raw_request["raw_request_body"])


@pytest.mark.asyncio
async def test_claude_tool_use_with_gemini():
    """
    Tests that tool use via litellm.anthropic.messages.acreate with a non-Anthropic model
    (Gemini) correctly produces Anthropic SSE streaming format with tool_use blocks.

    Uses a mocked acompletion response to make the test deterministic — Gemini 2.5 flash
    can return MALFORMED_FUNCTION_CALL non-deterministically with low max_tokens, so this
    test focuses on verifying the streaming transformation logic rather than live model behavior.
    """
    from unittest.mock import AsyncMock, patch

    from litellm.types.utils import (
        ChatCompletionDeltaToolCall,
        Delta,
        Function,
        ModelResponseStream,
        StreamingChoices,
    )

    def make_chunk(content=None, finish_reason=None, tool_calls=None, usage=None):
        kwargs = {}
        if usage is not None:
            kwargs["usage"] = usage
        return ModelResponseStream(
            id="chatcmpl-mock",
            model="gemini-2.5-flash",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content=content,
                        role="assistant",
                        tool_calls=tool_calls,
                    ),
                    finish_reason=finish_reason,
                )
            ],
            **kwargs,
        )

    mock_chunks = [
        make_chunk(
            tool_calls=[
                ChatCompletionDeltaToolCall(
                    id="call-mock-id",
                    type="function",
                    function=Function(name="get_weather", arguments=""),
                    index=0,
                )
            ],
        ),
        make_chunk(
            tool_calls=[
                ChatCompletionDeltaToolCall(
                    id="call-mock-id",
                    type="function",
                    function=Function(name=None, arguments='{"location": "Boston"}'),
                    index=0,
                )
            ],
        ),
        make_chunk(finish_reason="tool_calls"),
        make_chunk(
            usage={
                "prompt_tokens": 63,
                "completion_tokens": 30,
                "total_tokens": 93,
            }
        ),
    ]

    class MockAsyncStream:
        def __init__(self):
            self._index = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._index < len(mock_chunks):
                chunk = mock_chunks[self._index]
                self._index += 1
                return chunk
            raise StopAsyncIteration

    with patch("litellm.acompletion", new_callable=AsyncMock) as mock_acompletion:
        mock_acompletion.return_value = MockAsyncStream()

        response = await litellm.anthropic.messages.acreate(
            messages=[
                {
                    "role": "user",
                    "content": "Hello, can you tell me the weather in Boston. Please respond with a tool call?",
                }
            ],
            model="gemini/gemini-2.5-flash",
            stream=True,
            max_tokens=1000,
            tools=[
                {
                    "name": "get_weather",
                    "description": "Get current weather information for a specific location",
                    "input_schema": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                    },
                }
            ],
        )

        is_content_block_tool_use = False
        is_partial_json = False
        has_usage_in_message_delta = False
        is_content_block_stop = False

        async for chunk in response:
            print(chunk)
            if "content_block_stop" in str(chunk):
                is_content_block_stop = True

            if isinstance(chunk, bytes):
                chunk_str = chunk.decode("utf-8")

                if "data: " in chunk_str:
                    try:
                        data_line = [line for line in chunk_str.split("\n") if line.startswith("data: ")][0]
                        json_str = data_line[6:]
                        chunk_data = json.loads(json_str)

                        if "tool_use" in json_str:
                            is_content_block_tool_use = True
                        if "partial_json" in json_str:
                            is_partial_json = True
                        if "content_block_stop" in json_str:
                            is_content_block_stop = True

                        if (
                            chunk_data.get("type") == "message_delta"
                            and chunk_data.get("delta", {}).get("stop_reason") is not None
                            and "usage" in chunk_data
                        ):
                            has_usage_in_message_delta = True
                            usage = chunk_data["usage"]
                            assert "input_tokens" in usage, "input_tokens should be present in usage"
                            assert "output_tokens" in usage, "output_tokens should be present in usage"
                            assert isinstance(usage["input_tokens"], int), "input_tokens should be an integer"
                            assert isinstance(usage["output_tokens"], int), "output_tokens should be an integer"
                            print(f"Found usage in message_delta: {usage}")

                    except (json.JSONDecodeError, IndexError) as e:
                        pass
            else:
                if "tool_use" in str(chunk):
                    is_content_block_tool_use = True
                if "partial_json" in str(chunk):
                    is_partial_json = True
                if "content_block_stop" in str(chunk):
                    is_content_block_stop = True

    assert is_content_block_tool_use, "content_block_tool_use should be present"
    assert is_partial_json, "partial_json should be present"
    assert has_usage_in_message_delta, "Usage should be present in message_delta with stop_reason"
    assert is_content_block_stop, "is_content_block_stop should be present"


def test_gemini_reasoning_effort_minimal():
    """
    Test that reasoning_effort='minimal' correctly maps to model-specific minimum thinking budgets
    """

    from litellm.types.utils import CallTypes
    from litellm.utils import return_raw_request

    test_cases = [
        ("gemini/gemini-2.5-flash", 1),
        ("gemini/gemini-2.5-pro", 128),
        ("gemini/gemini-2.5-flash-lite", 512),
    ]

    for model, expected_min_budget in test_cases:
        raw_request = return_raw_request(
            endpoint=CallTypes.completion,
            kwargs={
                "model": model,
                "messages": [{"role": "user", "content": "Hello"}],
                "reasoning_effort": "minimal",
            },
        )

        request_body = raw_request["raw_request_body"]
        assert "generationConfig" in request_body, f"Model {model} should have generationConfig"

        generation_config = request_body["generationConfig"]
        assert "thinkingConfig" in generation_config, f"Model {model} should have thinkingConfig"

        thinking_config = generation_config["thinkingConfig"]
        assert "thinkingBudget" in thinking_config, f"Model {model} should have thinkingBudget"

        actual_budget = thinking_config["thinkingBudget"]
        assert actual_budget == expected_min_budget, (
            f"Model {model} should map 'minimal' to {expected_min_budget} tokens, got {actual_budget}"
        )

        assert thinking_config.get("includeThoughts", True), (
            f"Model {model} should have includeThoughts=True for minimal reasoning effort"
        )

    try:
        raw_request = return_raw_request(
            endpoint=CallTypes.completion,
            kwargs={
                "model": "gemini/unknown-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "reasoning_effort": "minimal",
            },
        )

        request_body = raw_request["raw_request_body"]
        generation_config = request_body["generationConfig"]
        thinking_config = generation_config["thinkingConfig"]
        assert thinking_config["thinkingBudget"] == 128, "Unknown model should use generic fallback of 128 tokens"
    except Exception as e:
        print(f"Note: Unknown model test skipped due to: {e}")
        pass


def test_gemini_exception_message_format():
    """
    Test that Gemini provider exceptions show as 'GeminiException' not 'VertexAIException'.

    This addresses issue #14586 where Gemini API errors were incorrectly showing as
    VertexAIException instead of GeminiException due to incorrect exception mapping.
    """
    from unittest.mock import Mock

    import httpx

    from litellm import BadRequestError
    from litellm.litellm_core_utils.exception_mapping_utils import exception_type

    mock_response = Mock(spec=httpx.Response)
    mock_response.status_code = 400
    mock_response.text = "Invalid API key provided"
    mock_response.headers = {}

    mock_exception = httpx.HTTPStatusError(message="Bad Request", request=Mock(), response=mock_response)
    mock_exception.response = mock_response
    mock_exception.status_code = 400

    with pytest.raises(BadRequestError) as exc_info:
        exception_type(
            model="gemini-pro",
            original_exception=mock_exception,
            custom_llm_provider="gemini",
            completion_kwargs={},
            extra_kwargs={},
        )
    e = exc_info.value
    error_message = str(e)
    print(f"Error message: {error_message}")

    assert "GeminiException" in error_message, (
        f"Expected 'GeminiException' in error message, got: {error_message}. "
        f"This test should fail before the fix is implemented."
    )
    assert "VertexAIException" not in error_message, (
        f"Should not contain 'VertexAIException' in error message, got: {error_message}"
    )


def test_reasoning_effort_none_mapping():
    """
    Test that reasoning_effort='none' correctly maps to thinkingConfig.
    Related issue: https://github.com/BerriAI/litellm/issues/16420
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    result = VertexGeminiConfig._map_reasoning_effort_to_thinking_budget(
        reasoning_effort="none",
        model="gemini-2.0-flash-thinking-exp-01-21",
    )

    assert result is not None
    assert result["thinkingBudget"] == 0
    assert result["includeThoughts"] is False


def test_gemini_function_args_preserve_unicode():
    """
    Test for Issue #16533: Gemini function call arguments should preserve non-ASCII characters
    https://github.com/BerriAI/litellm/issues/16533

    Before fix: "や" becomes "\u3084"
    After fix: "や" stays as "や"
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    parts = [
        {
            "functionCall": {
                "name": "send_message",
                "args": {
                    "message": "やあ",
                    "recipient": "たけし",
                },
            }
        }
    ]

    function, tools, _ = VertexGeminiConfig._transform_parts(
        parts=parts, cumulative_tool_call_idx=0, is_function_call=False
    )

    arguments_str = tools[0]["function"]["arguments"]
    parsed_args = json.loads(arguments_str)

    assert parsed_args["message"] == "やあ", "Japanese characters should be preserved"
    assert parsed_args["recipient"] == "たけし", "Japanese characters should be preserved"

    assert "\\u" not in arguments_str, "Should not contain Unicode escape sequences"
    assert "やあ" in arguments_str, "Original Japanese characters should be in the string"
    assert "たけし" in arguments_str, "Original Japanese characters should be in the string"

    parts_spanish = [
        {
            "functionCall": {
                "name": "send_message",
                "args": {"message": "¡Hola! ¿Cómo estás?", "recipient": "José"},
            }
        }
    ]

    function, tools, _ = VertexGeminiConfig._transform_parts(
        parts=parts_spanish, cumulative_tool_call_idx=0, is_function_call=False
    )

    arguments_str = tools[0]["function"]["arguments"]
    parsed_args = json.loads(arguments_str)

    assert parsed_args["message"] == "¡Hola! ¿Cómo estás?"
    assert parsed_args["recipient"] == "José"
    assert "\\u" not in arguments_str
    assert "José" in arguments_str


def test_anthropic_thinking_param_to_gemini_3_provider_defaults():
    """
    Test that Anthropic thinking parameters for Gemini 3+ follow provider defaults
    unless force-low behavior is explicitly enabled.

    For Gemini 3+ models (gemini-3-flash, gemini-3-pro, gemini-3-flash-preview):
    - Should not force thinkingLevel by default
    - Should still set includeThoughts correctly

    Related issue: https://github.com/BerriAI/litellm/issues/XXXX
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )
    from litellm.types.llms.anthropic import AnthropicThinkingParam

    original_force_low_flag = litellm.enable_gemini_default_thinking_level_low
    litellm.enable_gemini_default_thinking_level_low = False

    thinking_param: AnthropicThinkingParam = {
        "type": "enabled",
        "budget_tokens": 10000,
    }
    try:
        result = VertexGeminiConfig._map_thinking_param(
            thinking_param=thinking_param,
            model="gemini-3-flash",
        )

        assert "thinkingLevel" not in result, "Should not force thinkingLevel for Gemini 3"
        assert "thinkingBudget" not in result, "Should NOT have thinkingBudget for Gemini 3"
        assert result["includeThoughts"] is True

        thinking_param_disabled: AnthropicThinkingParam = {
            "type": "disabled",
            "budget_tokens": None,
        }

        result_disabled = VertexGeminiConfig._map_thinking_param(
            thinking_param=thinking_param_disabled,
            model="gemini-3-pro-preview",
        )

        assert result_disabled.get("includeThoughts") is False
        assert "thinkingLevel" not in result_disabled or result_disabled.get("thinkingLevel") is None

        thinking_param_zero: AnthropicThinkingParam = {
            "type": "enabled",
            "budget_tokens": 0,
        }

        result_zero = VertexGeminiConfig._map_thinking_param(
            thinking_param=thinking_param_zero,
            model="gemini-3-flash",
        )

        assert result_zero["includeThoughts"] is False
        assert "thinkingLevel" not in result_zero or result_zero.get("thinkingLevel") is None

        result_gemini3flashpreview = VertexGeminiConfig._map_thinking_param(
            thinking_param=thinking_param,
            model="gemini-3-flash-preview",
        )

        assert "thinkingLevel" not in result_gemini3flashpreview
        assert "thinkingBudget" not in result_gemini3flashpreview
        assert result_gemini3flashpreview["includeThoughts"] is True
    finally:
        litellm.enable_gemini_default_thinking_level_low = original_force_low_flag


def test_anthropic_thinking_param_to_gemini_3_force_low_feature_flag():
    """
    Test that Gemini 3 thinkingLevel forced mapping is available behind a feature flag.
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )
    from litellm.types.llms.anthropic import AnthropicThinkingParam

    original_force_low_flag = litellm.enable_gemini_default_thinking_level_low
    litellm.enable_gemini_default_thinking_level_low = True

    thinking_param: AnthropicThinkingParam = {
        "type": "enabled",
        "budget_tokens": 10000,
    }

    try:
        result_flash = VertexGeminiConfig._map_thinking_param(
            thinking_param=thinking_param,
            model="gemini-3-flash",
        )
        assert result_flash["thinkingLevel"] == "minimal"
        assert result_flash["includeThoughts"] is True

        result_pro = VertexGeminiConfig._map_thinking_param(
            thinking_param=thinking_param,
            model="gemini-3-pro-preview",
        )
        assert result_pro["thinkingLevel"] == "low"
        assert result_pro["includeThoughts"] is True
    finally:
        litellm.enable_gemini_default_thinking_level_low = original_force_low_flag


def test_anthropic_thinking_param_to_gemini_2_thinkingBudget():
    """
    Test that Anthropic thinking parameters are correctly transformed to Gemini 2 thinkingBudget
    (not thinkingLevel).

    For Gemini 2.x models (gemini-2.5-flash, gemini-2.0-flash):
    - Should continue using thinkingBudget
    - thinkingLevel should NOT be used

    Related issue: https://github.com/BerriAI/litellm/issues/XXXX
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )
    from litellm.types.llms.anthropic import AnthropicThinkingParam

    thinking_param: AnthropicThinkingParam = {
        "type": "enabled",
        "budget_tokens": 10000,
    }

    result = VertexGeminiConfig._map_thinking_param(
        thinking_param=thinking_param,
        model="gemini-2.5-flash",
    )

    assert "thinkingBudget" in result, "Should have thinkingBudget for Gemini 2"
    assert "thinkingLevel" not in result, "Should NOT have thinkingLevel for Gemini 2"
    assert result["includeThoughts"] is True
    assert result["thinkingBudget"] == 10000

    result_gemini2 = VertexGeminiConfig._map_thinking_param(
        thinking_param=thinking_param,
        model="gemini-2.0-flash-thinking-exp-01-21",
    )

    assert "thinkingBudget" in result_gemini2, "Should have thinkingBudget for Gemini 2"
    assert "thinkingLevel" not in result_gemini2, "Should NOT have thinkingLevel for Gemini 2"
    assert result_gemini2["includeThoughts"] is True
    assert result_gemini2["thinkingBudget"] == 10000


def test_anthropic_thinking_param_via_map_openai_params():
    """
    Test that the thinking parameter is correctly transformed through the full map_openai_params flow
    for Gemini 3 models, without forcing thinkingLevel by default.

    This tests the full integration from Anthropic API format to Gemini format.
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    config = VertexGeminiConfig()

    non_default_params = {
        "thinking": {
            "type": "enabled",
            "budget_tokens": 10000,
        }
    }
    optional_params: dict = {}

    result = config.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model="gemini-3-flash",
        drop_params=False,
    )

    assert "thinkingConfig" in result, "Should have thinkingConfig in optional_params"
    thinking_config = result["thinkingConfig"]
    assert "thinkingLevel" not in thinking_config, "Should not force thinkingLevel for Gemini 3 by default"
    assert "thinkingBudget" not in thinking_config, "Should NOT have thinkingBudget for Gemini 3"
    assert thinking_config["includeThoughts"] is True

    optional_params_2 = {}
    result_2 = config.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params_2,
        model="gemini-2.5-flash",
        drop_params=False,
    )

    assert "thinkingConfig" in result_2, "Should have thinkingConfig in optional_params"
    thinking_config_2 = result_2["thinkingConfig"]
    assert "thinkingBudget" in thinking_config_2, "Should have thinkingBudget for Gemini 2"
    assert "thinkingLevel" not in thinking_config_2, "Should NOT have thinkingLevel for Gemini 2"
    assert thinking_config_2["includeThoughts"] is True
    assert thinking_config_2["thinkingBudget"] == 10000


def test_gemini_31_flash_lite_reasoning_effort_minimal():
    """
    Test that reasoning_effort='minimal' correctly maps to thinkingLevel='minimal'
    for gemini-3.1-flash-lite-preview (not 'low').

    Regression test for: "minimal" reasoning_effort not supported for gemini-3.1-flash-lite-preview
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    result = VertexGeminiConfig._map_reasoning_effort_to_thinking_level(
        reasoning_effort="minimal",
        model="gemini-3.1-flash-lite-preview",
    )
    assert result["thinkingLevel"] == "minimal", (
        f"Expected thinkingLevel='minimal' for gemini-3.1-flash-lite-preview, got '{result['thinkingLevel']}'"
    )
    assert result["includeThoughts"] is True

    from litellm.types.utils import CallTypes
    from litellm.utils import return_raw_request

    raw_request = return_raw_request(
        endpoint=CallTypes.completion,
        kwargs={
            "model": "gemini/gemini-3.1-flash-lite-preview",
            "messages": [{"role": "user", "content": "Hello"}],
            "reasoning_effort": "minimal",
        },
    )
    generation_config = raw_request["raw_request_body"]["generationConfig"]
    thinking_config = generation_config["thinkingConfig"]
    assert thinking_config.get("thinkingLevel") == "minimal", (
        f"Expected thinkingLevel='minimal' via full flow, got {thinking_config}"
    )
    assert "thinkingBudget" not in thinking_config, (
        "gemini-3.1-flash-lite-preview should use thinkingLevel, not thinkingBudget"
    )


@pytest.mark.usefixtures("fake_provider_credentials")
def test_gemini_image_size_limit_exceeded(monkeypatch):
    """
    Test that large images exceeding MAX_IMAGE_URL_DOWNLOAD_SIZE_MB are rejected.

    This validates that the 50MB default limit prevents downloading very large images
    that could cause memory issues and pod crashes.

    The image fetch is mocked (mirroring the LargeImageClient pattern in
    tests/unit/litellm_core_utils/test_image_handling.py) so the test
    deterministically exercises the size-limit rejection path without any
    external network dependency.
    """
    from httpx import Request, Response

    from litellm.litellm_core_utils.prompt_templates import image_handling

    class LargeImageClient:
        """Returns a response whose Content-Length exceeds the 50MB limit."""

        def get(self, url, follow_redirects=True):
            size_bytes = int(100 * 1024 * 1024)  # 100MB > 50MB default limit
            return Response(
                status_code=200,
                headers={
                    "Content-Type": "image/jpeg",
                    "Content-Length": str(size_bytes),
                },
                # Empty body: the Content-Length header check in
                # _process_image_response rejects the image before the body
                # is ever streamed, so there's no need to allocate 100MB.
                content=b"",
                request=Request("GET", url),
            )

    # Bypass SSRF validation (which would resolve DNS / hit the network) and
    # route straight to our mocked client.
    monkeypatch.setattr(
        image_handling,
        "safe_get",
        lambda client, url, **kw: client.get(url, follow_redirects=True),
    )
    monkeypatch.setattr(litellm, "module_level_client", LargeImageClient())

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {
                    "type": "image_url",
                    "image_url": "https://example.com/large-image.jpg",
                },
            ],
        }
    ]

    with pytest.raises(litellm.ImageFetchError) as excinfo:
        completion(model="gemini/gemini-2.5-flash-lite", messages=messages)

    error_message = str(excinfo.value)
    assert "Image size" in error_message
    assert "exceeds maximum allowed size" in error_message


@pytest.fixture
def tool_call_no_arguments():
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_2c384bc6-de46-4f29-8adc-60dd5805d305",
                "function": {"name": "Get-FAQ", "arguments": "{}"},
                "type": "function",
            }
        ],
    }


@pytest.mark.usefixtures("fake_provider_credentials")
def test_tool_call_no_arguments(tool_call_no_arguments):
    """Test that tool calls with no arguments is translated correctly. Relevant issue: https://github.com/BerriAI/litellm/issues/6833"""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        convert_to_gemini_tool_call_invoke,
    )

    result = convert_to_gemini_tool_call_invoke(tool_call_no_arguments)
    print(result)
    assert result == [{"function_call": {"name": "Get-FAQ", "args": {}}}]


def vertex_httpx_mock_post_valid_response(*args, **kwargs):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"Content-Type": "application/json"}
    mock_response.json.return_value = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "text": '{\n                            "recipes": [\n                                {"recipe_name": "Chocolate Chip Cookies"},\n                                {"recipe_name": "Oatmeal Raisin Cookies"},\n                                {"recipe_name": "Peanut Butter Cookies"},\n                                {"recipe_name": "Sugar Cookies"},\n                                {"recipe_name": "Snickerdoodles"}\n                            ]\n                            }'
                        }
                    ],
                },
                "finishReason": "STOP",
                "safetyRatings": [
                    {
                        "category": "HARM_CATEGORY_HATE_SPEECH",
                        "probability": "NEGLIGIBLE",
                        "probabilityScore": 0.09790669,
                        "severity": "HARM_SEVERITY_NEGLIGIBLE",
                        "severityScore": 0.11736965,
                    },
                    {
                        "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                        "probability": "NEGLIGIBLE",
                        "probabilityScore": 0.1261379,
                        "severity": "HARM_SEVERITY_NEGLIGIBLE",
                        "severityScore": 0.08601588,
                    },
                    {
                        "category": "HARM_CATEGORY_HARASSMENT",
                        "probability": "NEGLIGIBLE",
                        "probabilityScore": 0.083441176,
                        "severity": "HARM_SEVERITY_NEGLIGIBLE",
                        "severityScore": 0.0355444,
                    },
                    {
                        "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                        "probability": "NEGLIGIBLE",
                        "probabilityScore": 0.071981624,
                        "severity": "HARM_SEVERITY_NEGLIGIBLE",
                        "severityScore": 0.08108212,
                    },
                ],
            }
        ],
        "usageMetadata": {"promptTokenCount": 60, "candidatesTokenCount": 55, "totalTokenCount": 115},
    }
    return mock_response


def vertex_httpx_mock_post_valid_response_anthropic(*args, **kwargs):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"Content-Type": "application/json"}
    mock_response.json.return_value = {
        "id": "msg_vrtx_013Wki5RFQXAspL7rmxRFjZg",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-sonnet-20240620",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_vrtx_01YMnYZrToPPfcmY2myP2gEB",
                "name": "json_tool_call",
                "input": {
                    "values": {
                        "recipes": [
                            {"recipe_name": "Chocolate Chip Cookies"},
                            {"recipe_name": "Oatmeal Raisin Cookies"},
                            {"recipe_name": "Peanut Butter Cookies"},
                            {"recipe_name": "Snickerdoodle Cookies"},
                            {"recipe_name": "Sugar Cookies"},
                        ]
                    }
                },
            }
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 368, "output_tokens": 118},
    }
    return mock_response


def vertex_httpx_mock_post_invalid_schema_response(*args, **kwargs):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"Content-Type": "application/json"}
    mock_response.json.return_value = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": '[{"recipe_world": "Chocolate Chip Cookies"}]\n'}]},
                "finishReason": "STOP",
                "safetyRatings": [
                    {
                        "category": "HARM_CATEGORY_HATE_SPEECH",
                        "probability": "NEGLIGIBLE",
                        "probabilityScore": 0.09790669,
                        "severity": "HARM_SEVERITY_NEGLIGIBLE",
                        "severityScore": 0.11736965,
                    },
                    {
                        "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                        "probability": "NEGLIGIBLE",
                        "probabilityScore": 0.1261379,
                        "severity": "HARM_SEVERITY_NEGLIGIBLE",
                        "severityScore": 0.08601588,
                    },
                    {
                        "category": "HARM_CATEGORY_HARASSMENT",
                        "probability": "NEGLIGIBLE",
                        "probabilityScore": 0.083441176,
                        "severity": "HARM_SEVERITY_NEGLIGIBLE",
                        "severityScore": 0.0355444,
                    },
                    {
                        "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                        "probability": "NEGLIGIBLE",
                        "probabilityScore": 0.071981624,
                        "severity": "HARM_SEVERITY_NEGLIGIBLE",
                        "severityScore": 0.08108212,
                    },
                ],
            }
        ],
        "usageMetadata": {"promptTokenCount": 60, "candidatesTokenCount": 55, "totalTokenCount": 115},
    }
    return mock_response


def vertex_httpx_mock_post_invalid_schema_response_anthropic(*args, **kwargs):
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"Content-Type": "application/json"}
    mock_response.json.return_value = {
        "id": "msg_vrtx_013Wki5RFQXAspL7rmxRFjZg",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-sonnet-20240620",
        "content": [{"text": "Hi! My name is Claude.", "type": "text"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 368, "output_tokens": 118},
    }
    return mock_response


def mock_gemini_request(*args, **kwargs):
    request_url: Final = str(kwargs.get("url", args[0] if args else ""))
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"Content-Type": "application/json"}
    if "cachedContents" in request_url:
        mock_response.json.return_value = {
            "name": "cachedContents/4d2kd477o3pg",
            "model": "models/gemini-2.5-flash-lite-001",
            "createTime": "2024-08-26T22:31:16.147190Z",
            "updateTime": "2024-08-26T22:31:16.147190Z",
            "expireTime": "2024-08-26T22:36:15.548934784Z",
            "displayName": "",
            "usageMetadata": {"totalTokenCount": 323383},
        }
    else:
        mock_response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": "Please provide me with the text of the legal agreement"}],
                        "role": "model",
                    },
                    "finishReason": "MAX_TOKENS",
                    "index": 0,
                    "safetyRatings": [
                        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "probability": "NEGLIGIBLE"},
                        {"category": "HARM_CATEGORY_HATE_SPEECH", "probability": "NEGLIGIBLE"},
                        {"category": "HARM_CATEGORY_HARASSMENT", "probability": "NEGLIGIBLE"},
                        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "probability": "NEGLIGIBLE"},
                    ],
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 40049,
                "candidatesTokenCount": 10,
                "totalTokenCount": 40059,
                "cachedContentTokenCount": 40012,
            },
        }
    return mock_response


@pytest.mark.parametrize(
    "model, vertex_location, supports_response_schema",
    [
        ("gemini/gemini-2.0-flash", None, True),
    ],
)
@pytest.mark.parametrize("invalid_response", [True, False])
@pytest.mark.parametrize("enforce_validation", [True, False])
@pytest.mark.asyncio
async def test_gemini_pro_json_schema_args_sent_httpx(
    model,
    supports_response_schema,
    vertex_location,
    invalid_response,
    enforce_validation,
    isolate_litellm_state,
    monkeypatch,
):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-api-key")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    publish(litellm.model_cost)
    monkeypatch.setattr(litellm, "set_verbose", True)
    messages = [{"role": "user", "content": "List 5 cookie recipes"}]
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    response_schema = {
        "type": "object",
        "properties": {
            "recipes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"recipe_name": {"type": "string"}},
                    "required": ["recipe_name"],
                },
            }
        },
        "required": ["recipes"],
        "additionalProperties": False,
    }
    client = HTTPHandler()
    httpx_response = MagicMock()
    if invalid_response is True:
        if "claude" in model:
            httpx_response.side_effect = vertex_httpx_mock_post_invalid_schema_response_anthropic
        else:
            httpx_response.side_effect = vertex_httpx_mock_post_invalid_schema_response
    elif "claude" in model:
        httpx_response.side_effect = vertex_httpx_mock_post_valid_response_anthropic
    else:
        httpx_response.side_effect = vertex_httpx_mock_post_valid_response
    resp = None
    with (
        patch.object(
            VertexBase,
            "_ensure_access_token",
            side_effect=lambda **kwargs: (
                ("", "") if kwargs["custom_llm_provider"] == "gemini" else ("fake-token", "test-project")
            ),
        ),
        patch.object(client, "post", new=httpx_response) as mock_call,
    ):
        monkeypatch.setattr(litellm, "set_verbose", True)
        print(f"model entering completion: {model}")
        try:
            resp = completion(
                model=model,
                messages=messages,
                response_format={
                    "type": "json_object",
                    "response_schema": response_schema,
                    "enforce_validation": enforce_validation,
                },
                vertex_location=vertex_location,
                client=client,
            )
            print("Received={}".format(resp))
            if invalid_response is True and enforce_validation is True:
                pytest.fail("Expected this to fail")
        except litellm.JSONSchemaValidationError as e:
            if invalid_response is False:
                pytest.fail("Expected this to pass. Got={}".format(e))
        mock_call.assert_called_once()
        if "claude" not in model:
            print(mock_call.call_args.kwargs)
            print(mock_call.call_args.kwargs["json"]["generationConfig"])
            if supports_response_schema:
                gen_config = mock_call.call_args.kwargs["json"]["generationConfig"]
                assert "response_schema" in gen_config or "response_json_schema" in gen_config, (
                    f"Expected response_schema or response_json_schema in {gen_config}"
                )
            else:
                gen_config = mock_call.call_args.kwargs["json"]["generationConfig"]
                assert "response_schema" not in gen_config and "response_json_schema" not in gen_config
                assert "Use this JSON schema:" in mock_call.call_args.kwargs["json"]["contents"][0]["parts"][1]["text"]
        elif resp is not None:
            assert resp.model == model.split("/")[1]


@pytest.mark.parametrize(
    "model, vertex_location, supports_response_schema",
    [
        ("gemini/gemini-2.0-flash", None, True),
    ],
)
@pytest.mark.parametrize("invalid_response", [True, False])
@pytest.mark.parametrize("enforce_validation", [True, False])
@pytest.mark.asyncio
async def test_gemini_pro_json_schema_args_sent_httpx_openai_schema(
    model,
    supports_response_schema,
    vertex_location,
    invalid_response,
    enforce_validation,
    isolate_litellm_state,
    monkeypatch,
):
    from typing import List

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-api-key")
    if enforce_validation:
        monkeypatch.setattr(litellm, "enable_json_schema_validation", True)
    from pydantic import BaseModel

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    publish(litellm.model_cost)
    monkeypatch.setattr(litellm, "set_verbose", True)
    messages = [{"role": "user", "content": "List 5 cookie recipes"}]
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    class Recipe(BaseModel):
        recipe_name: str

    class ResponseSchema(BaseModel):
        recipes: List[Recipe]

    client = HTTPHandler()
    httpx_response = MagicMock()
    if invalid_response is True:
        if "claude" in model:
            httpx_response.side_effect = vertex_httpx_mock_post_invalid_schema_response_anthropic
        else:
            httpx_response.side_effect = vertex_httpx_mock_post_invalid_schema_response
    elif "claude" in model:
        httpx_response.side_effect = vertex_httpx_mock_post_valid_response_anthropic
    else:
        httpx_response.side_effect = vertex_httpx_mock_post_valid_response
    with (
        patch.object(
            VertexBase,
            "_ensure_access_token",
            side_effect=lambda **kwargs: (
                ("", "") if kwargs["custom_llm_provider"] == "gemini" else ("fake-token", "test-project")
            ),
        ),
        patch.object(client, "post", new=httpx_response) as mock_call,
    ):
        print("SENDING CLIENT POST={}".format(client.post))
        try:
            resp = completion(
                model=model,
                messages=messages,
                response_format=ResponseSchema,
                vertex_location=vertex_location,
                client=client,
            )
            print("Received={}".format(resp))
            if invalid_response is True and enforce_validation is True:
                pytest.fail("Expected this to fail")
        except litellm.JSONSchemaValidationError as e:
            if invalid_response is False:
                pytest.fail("Expected this to pass. Got={}".format(e))
        mock_call.assert_called_once()
        if "claude" not in model:
            print(mock_call.call_args.kwargs)
            print(mock_call.call_args.kwargs["json"]["generationConfig"])
            if supports_response_schema:
                gen_config = mock_call.call_args.kwargs["json"]["generationConfig"]
                assert "response_schema" in gen_config or "response_json_schema" in gen_config, (
                    f"Expected response_schema or response_json_schema in {gen_config}"
                )
                assert "response_mime_type" in mock_call.call_args.kwargs["json"]["generationConfig"]
                assert (
                    mock_call.call_args.kwargs["json"]["generationConfig"]["response_mime_type"] == "application/json"
                )
            else:
                gen_config = mock_call.call_args.kwargs["json"]["generationConfig"]
                assert "response_schema" not in gen_config and "response_json_schema" not in gen_config
                assert "Use this JSON schema:" in mock_call.call_args.kwargs["json"]["contents"][0]["parts"][1]["text"]


def test_tool_name_conversion():
    messages = [
        {"role": "system", "content": "Your name is Litellm Bot, you are a helpful assistant"},
        {"role": "user", "content": "Hello, what is your name and can you tell me the weather?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "index": 0,
                    "function": {"name": "get_weather", "arguments": '{"location":"San Francisco, CA"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_123", "content": "27 degrees celsius and clear in San Francisco, CA"},
    ]
    translated_messages = gemini_convert_messages_with_history(messages=messages)
    print(f"\n\ntranslated_messages: {translated_messages}\ntranslated_messages")
    assert translated_messages[-1]["parts"][0]["function_response"]["name"] == "get_weather"


def test_prompt_factory_nested():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Hi! 👋 \n\nHow can I help you today? 😊 \n"}]},
        {"role": "user", "content": [{"type": "text", "text": "hi 2nd time"}]},
    ]
    translated_messages = gemini_convert_messages_with_history(messages=messages)
    print(f"\n\ntranslated_messages: {translated_messages}\ntranslated_messages")
    for message in translated_messages:
        assert len(message["parts"]) == 1
        assert "text" in message["parts"][0], "Missing 'text' from 'parts'"
        assert isinstance(message["parts"][0]["text"], str), "'text' value not a string."


@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize(
    "sync_mode",
    [True, False],
)
@pytest.mark.asyncio
async def test_gemini_context_caching_disabled_flag(sync_mode):
    """
    Test that disable_anthropic_gemini_context_caching_transform flag properly disables context caching.

    When the flag is set to True, messages with cache_control should not trigger caching API calls.
    """
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler

    litellm.set_verbose = True

    # Store original value to restore later
    original_flag_value = litellm.disable_anthropic_gemini_context_caching_transform

    try:
        # Enable the disable flag
        litellm.disable_anthropic_gemini_context_caching_transform = True

        gemini_context_caching_messages = [
            # System Message with cache_control
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "Here is the full text of a complex legal agreement {}".format(uuid.uuid4()) * 4000,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            # User message with cache_control
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What are the key terms and conditions in this agreement?",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "assistant",
                "content": "Certainly! the key terms and conditions are the following: the contract is 1 year long for $10/mo",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What are the key terms and conditions in this agreement?",
                    }
                ],
            },
        ]

        if sync_mode:
            client = HTTPHandler(concurrent_limit=1)
        else:
            client = AsyncHTTPHandler(concurrent_limit=1)

        with patch.object(client, "post", side_effect=mock_gemini_request) as mock_client:
            try:
                if sync_mode:
                    response = litellm.completion(
                        model="gemini/gemini-2.5-flash-lite-001",
                        messages=gemini_context_caching_messages,
                        temperature=0.2,
                        max_tokens=10,
                        client=client,
                    )
                else:
                    response = await litellm.acompletion(
                        model="gemini/gemini-2.5-flash-lite-001",
                        messages=gemini_context_caching_messages,
                        temperature=0.2,
                        max_tokens=10,
                        client=client,
                    )

            except Exception as e:
                print(e)

            # When caching is disabled, should only make 1 call (no separate cache creation call)
            assert mock_client.call_count == 1, (
                f"Expected 1 call when caching is disabled, got {mock_client.call_count}"
            )

            first_call_args = mock_client.call_args_list[0].kwargs
            first_call_positional_args = mock_client.call_args_list[0].args

            print(f"first_call_args with caching disabled: {first_call_args}")
            print(f"first_call_positional_args with caching disabled: {first_call_positional_args}")

            # Assert that cachedContents is NOT in the URL when caching is disabled
            url = first_call_args.get(
                "url",
                first_call_positional_args[0] if first_call_positional_args else "",
            )
            assert "cachedContents" not in url, "cachedContents should not be in URL when caching is disabled"

    finally:
        # Restore original flag value
        litellm.disable_anthropic_gemini_context_caching_transform = original_flag_value


def test_gemini_function_call_parameter_in_messages():
    litellm.set_verbose = True
    load_vertex_ai_credentials()
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Executes searches.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "queries": {
                            "type": "array",
                            "description": "A list of queries to search for.",
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["queries"],
                },
            },
        },
    ]

    # Set up the messages
    messages = [
        {"role": "system", "content": """Use search for most queries."""},
        {"role": "user", "content": """search for weather in boston (use `search`)"""},
        {
            "role": "assistant",
            "content": None,
            "function_call": {
                "name": "search",
                "arguments": '{"queries": ["weather in boston"]}',
            },
        },
        {
            "role": "function",
            "name": "search",
            "content": "The current weather in Boston is 22°F.",
        },
    ]

    client = HTTPHandler(concurrent_limit=1)

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {}
    mock_response.json.return_value = {
        "candidates": [
            {
                "content": {"parts": [{"text": "test"}], "role": "model"},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 0,
            "candidatesTokenCount": 0,
            "totalTokenCount": 0,
        },
    }

    with patch(
        "litellm.llms.vertex_ai.vertex_llm_base.VertexBase._ensure_access_token",
        return_value=({"Authorization": "Bearer fake"}, "test-project"),
    ):
        with patch.object(client, "post", new=MagicMock()) as mock_client:
            mock_client.return_value = mock_response
            try:
                completion(
                    model="vertex_ai/gemini-2.5-flash-preview-09-2025",
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    client=client,
                )
            except Exception as e:
                print(e)

            assert mock_client.called
            assert {
                "contents": [
                    {
                        "role": "user",
                        "parts": [{"text": "search for weather in boston (use `search`)"}],
                    },
                    {
                        "role": "model",
                        "parts": [
                            {
                                "function_call": {
                                    "name": "search",
                                    "args": {"queries": ["weather in boston"]},
                                }
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "parts": [
                            {
                                "function_response": {
                                    "name": "search",
                                    "response": {"content": "The current weather in Boston is 22°F."},
                                }
                            }
                        ],
                    },
                ],
                "system_instruction": {"parts": [{"text": "Use search for most queries."}]},
                "tools": [
                    {
                        "function_declarations": [
                            {
                                "name": "search",
                                "description": "Executes searches.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "queries": {
                                            "type": "array",
                                            "description": "A list of queries to search for.",
                                            "items": {"type": "string"},
                                        }
                                    },
                                    "required": ["queries"],
                                },
                            }
                        ]
                    }
                ],
                "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
            } == mock_client.call_args.kwargs["json"]


def test_gemini_function_call_parameter_in_messages_2():
    litellm.set_verbose = True
    from litellm.llms.vertex_ai.gemini.transformation import (
        gemini_convert_messages_with_history,
    )

    messages = [
        {"role": "user", "content": "search for weather in boston (use `search`)"},
        {
            "role": "assistant",
            "content": "Sure, let me check.",
            "function_call": {
                "name": "search",
                "arguments": '{"queries": ["weather in boston"]}',
            },
        },
        {
            "role": "function",
            "name": "search",
            "content": "The weather in Boston is 100 degrees.",
        },
    ]

    returned_contents = gemini_convert_messages_with_history(messages=messages)

    print(f"returned_contents: {returned_contents}")
    assert returned_contents == [
        {
            "role": "user",
            "parts": [{"text": "search for weather in boston (use `search`)"}],
        },
        {
            "role": "model",
            "parts": [
                {"text": "Sure, let me check."},
                {
                    "function_call": {
                        "name": "search",
                        "args": {"queries": ["weather in boston"]},
                    }
                },
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "name": "search",
                        "response": {"content": "The weather in Boston is 100 degrees."},
                    }
                }
            ],
        },
    ]


@pytest.mark.parametrize("api_base", ["", None, "my-custom-proxy-base"])
def test_custom_api_base(api_base):
    stream = None
    test_endpoint = "my-fake-endpoint"
    vertex_base = VertexBase()
    auth_header, url = vertex_base._check_custom_proxy(
        api_base=api_base,
        custom_llm_provider="gemini",
        gemini_api_key="12324",
        endpoint="",
        stream=stream,
        auth_header=None,
        url="my-fake-endpoint",
        model="gemini-1.5-pro",
    )
    if api_base:
        expected_url = f"{api_base}/models/gemini-1.5-pro:"
        assert url == expected_url
    else:
        assert url == test_endpoint


@pytest.mark.parametrize(
    ("provider", "route"),
    [
        ("gemini", "completion"),
        ("gemini", "embedding"),
        ("vertex_ai", "image_generation"),
    ],
    ids=["completion-gemini", "embedding-gemini", "image_generation-vertex_ai"],
)
def test_litellm_api_base(monkeypatch, provider, route):
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    client = HTTPHandler()
    import litellm

    monkeypatch.setattr(litellm, "api_base", "https://litellm.com")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-api-key")
    if route == "image_generation" and provider == "gemini":
        pytest.skip("Gemini does not support image generation")
    with (
        patch.object(
            VertexBase,
            "_ensure_access_token",
            side_effect=lambda **kwargs: (
                ("", "") if kwargs["custom_llm_provider"] == "gemini" else ("fake-token", "test-project")
            ),
        ),
        patch.object(client, "post", new=MagicMock()) as mock_client,
    ):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"Content-Type": "application/json"}
        mock_response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "test response"},
                            {"inlineData": {"mimeType": "image/png", "data": "dGVzdA=="}},
                        ],
                        "role": "model",
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            "embedding": {"values": [0.1, 0.2]},
            "embeddings": [{"values": [0.1, 0.2]}],
            "predictions": [
                {
                    "embeddings": {"values": [0.1, 0.2], "statistics": {"token_count": 1}},
                    "bytesBase64Encoded": "dGVzdA==",
                }
            ],
        }
        mock_client.return_value = mock_response
        if route == "completion":
            completion(
                model=f"{provider}/gemini-2.0-flash-001",
                messages=[{"role": "user", "content": "Hello, world!"}],
                client=client,
            )
        elif route == "embedding":
            embedding(model=f"{provider}/gemini-2.0-flash-001", input=["Hello, world!"], client=client)
        elif route == "image_generation":
            image_generation(model=f"{provider}/gemini-2.0-flash-001", prompt="Hello, world!", client=client)
        mock_client.assert_called()
        assert mock_client.call_args.kwargs["url"].startswith("https://litellm.com")


def test_gemini_tool_calling_working_demo():
    """
    Regression test: tool params with anyOf containing a `{"type": "array"}`
    branch (no items field at all) must synthesize items before the request
    is sent to Vertex (Vertex rejects array types missing items).
    """
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    args = {
        "messages": [
            {
                "content": "\n    You are a helpful assistant who can help with questions on customers business or personal finances.\n    Use the results from the available tools to answer the question.\n    ",
                "role": "system",
            },
            {"content": "Hello", "role": "user"},
        ],
        "max_completion_tokens": 1000,
        "temperature": 0.0,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "test_agent",
                    "description": "This tool helps find relevant help content",
                    "parameters": {
                        "properties": {
                            "state": {
                                "properties": {
                                    "messages": {"items": {"type": "object"}, "type": "array"},
                                    "conversation_id": {"type": "string"},
                                },
                                "required": ["messages", "conversation_id"],
                                "type": "object",
                            },
                            "config": {
                                "description": "Configuration for a Runnable.",
                                "properties": {
                                    "tags": {"items": {"type": "string"}, "type": "array"},
                                    "metadata": {"type": "object"},
                                    "callbacks": {"anyOf": [{"type": "array"}, {"type": "object"}, {"type": "null"}]},
                                    "run_name": {"type": "string"},
                                    "max_concurrency": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                                    "recursion_limit": {"type": "integer"},
                                    "configurable": {"type": "object"},
                                    "run_id": {"anyOf": [{"format": "uuid", "type": "string"}, {"type": "null"}]},
                                },
                                "type": "object",
                            },
                            "kwargs": {"default": None, "type": "object"},
                        },
                        "required": ["state", "config"],
                        "type": "object",
                    },
                },
            }
        ],
        "vertex_location": "global",
    }
    client = HTTPHandler()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"Content-Type": "application/json"}
    mock_response.json.return_value = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "Hello!"}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
    }
    with (
        patch.object(client, "post", return_value=mock_response) as mock_post,
        patch.object(VertexBase, "_ensure_access_token", return_value=("fake-token", "fake-project")),
    ):
        completion(model="vertex_ai/gemini-3-flash-preview", client=client, **args)
    sent_body = mock_post.call_args.kwargs.get("json") or mock_post.call_args.kwargs.get("data")
    assert sent_body is not None, "expected request body to be sent"
    if isinstance(sent_body, str):
        sent_body = json.loads(sent_body)
    function_decl = sent_body["tools"][0]["function_declarations"][0]
    callbacks_schema = function_decl["parameters"]["properties"]["config"]["properties"]["callbacks"]
    array_branches = [branch for branch in callbacks_schema["anyOf"] if branch.get("type", "").lower() == "array"]
    assert array_branches, "expected an array branch in callbacks anyOf"
    for branch in array_branches:
        assert "items" in branch and branch["items"], (
            f"array branch in callbacks.anyOf must include non-empty items (Vertex rejects array types missing items). Got: {branch}"
        )


def test_gemini_tool_calling_not_working():
    """
    Regression test: tool params with anyOf containing both an empty-items
    array branch and a null branch must serialize with items present on the
    array branch (Vertex rejects array types missing `items`).
    """
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    args = {
        "messages": [
            {
                "content": "\n    You are a helpful assistant who can help with questions on customers business or personal finances.\n    Use the results from the available tools to answer the question.\n    ",
                "role": "system",
            },
            {"content": "Hello", "role": "user"},
        ],
        "max_completion_tokens": 1000,
        "temperature": 0.0,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "test_agent",
                    "description": "This tool helps find relevant help content",
                    "parameters": {
                        "properties": {
                            "state": {
                                "properties": {
                                    "messages": {"items": {}, "type": "array"},
                                    "conversation_id": {"type": "string"},
                                },
                                "required": ["messages", "conversation_id"],
                                "type": "object",
                            },
                            "config": {
                                "description": "Configuration for a Runnable.",
                                "properties": {
                                    "tags": {"items": {"type": "string"}, "type": "array"},
                                    "metadata": {"type": "object"},
                                    "callbacks": {"anyOf": [{"items": {}, "type": "array"}, {}, {"type": "null"}]},
                                    "run_name": {"type": "string"},
                                    "max_concurrency": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                                    "recursion_limit": {"type": "integer"},
                                    "configurable": {"type": "object"},
                                    "run_id": {"anyOf": [{"format": "uuid", "type": "string"}, {"type": "null"}]},
                                },
                                "type": "object",
                            },
                            "kwargs": {"default": None, "type": "object"},
                        },
                        "required": ["state", "config"],
                        "type": "object",
                    },
                },
            }
        ],
        "vertex_location": "global",
    }
    client = HTTPHandler()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"Content-Type": "application/json"}
    mock_response.json.return_value = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "Hello!"}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
    }
    with (
        patch.object(client, "post", return_value=mock_response) as mock_post,
        patch.object(VertexBase, "_ensure_access_token", return_value=("fake-token", "fake-project")),
    ):
        completion(model="vertex_ai/gemini-3-flash-preview", client=client, **args)
    sent_body = mock_post.call_args.kwargs.get("json") or mock_post.call_args.kwargs.get("data")
    assert sent_body is not None, "expected request body to be sent"
    if isinstance(sent_body, str):
        sent_body = json.loads(sent_body)
    function_decl = sent_body["tools"][0]["function_declarations"][0]
    callbacks_schema = function_decl["parameters"]["properties"]["config"]["properties"]["callbacks"]
    array_branches = [branch for branch in callbacks_schema["anyOf"] if branch.get("type", "").lower() == "array"]
    assert array_branches, "expected an array branch in callbacks anyOf"
    for branch in array_branches:
        assert "items" in branch and branch["items"], (
            f"array branch in callbacks.anyOf must include non-empty items (Vertex rejects array types missing items). Got: {branch}"
        )


def test_vertex_ai_streaming_response_id():
    """Test that litellm preserves the response ID from Vertex AI's API for streaming responses"""
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        make_sync_call,
    )

    load_vertex_ai_credentials()

    client = HTTPHandler()

    def mock_post(url, **kwargs):
        def stream_response():
            chunk = {
                "responseId": "vertex_ai_response_stream_123",
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": "Hello streaming!"}],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 8,
                    "totalTokenCount": 18,
                },
            }
            yield json.dumps(chunk)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.iter_text = MagicMock(return_value=stream_response())
        return mock_response

    logging_obj = MagicMock()

    with patch.object(client, "post", side_effect=mock_post):
        iterator = make_sync_call(
            client=client,
            gemini_client=None,
            api_base="https://mock-vertex-ai-api.com",
            headers={},
            data="{}",
            model="gemini-pro",
            messages=[],
            logging_obj=logging_obj,
            request_body={},
            hop_headers=lambda: {},
        )
        iterator = iter(iterator)
        first_chunk = next(iterator)
        assert first_chunk.id == "vertex_ai_response_stream_123"


def test_vertex_ai_gemini_audio_ogg():
    """
    Test that OGG audio files are correctly formatted as file_data with audio/ogg mime type
    in the request sent to Vertex AI. Uses mocked HTTP and auth to avoid flaky external
    URL fetches and credential requirements.
    """
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"Content-Type": "application/json"}
    mock_response.json.return_value = {
        "candidates": [
            {"content": {"parts": [{"text": "public domain audio file"}], "role": "model"}, "finishReason": "STOP"}
        ],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
    }
    client = HTTPHandler()
    httpx_mock = MagicMock(return_value=mock_response)
    with (
        patch.object(client, "post", new=httpx_mock),
        patch.object(VertexBase, "_ensure_access_token", return_value=("fake-token", "fake-project")),
    ):
        response = completion(
            model="vertex_ai/gemini-2.0-flash",
            messages=[
                {"content": [{"text": "generate a transcript of the speech.", "type": "text"}], "role": "user"},
                {
                    "content": [
                        {
                            "file": {"file_id": "https://upload.wikimedia.org/wikipedia/commons/5/5f/En-us-public.ogg"},
                            "type": "file",
                        }
                    ],
                    "role": "user",
                },
            ],
            client=client,
        )
    httpx_mock.assert_called_once()
    request_body = httpx_mock.call_args.kwargs["json"]
    file_data_parts = [part for content in request_body["contents"] for part in content["parts"] if "file_data" in part]
    assert len(file_data_parts) == 1, f"Expected 1 file_data part, got: {file_data_parts}"
    file_data = file_data_parts[0]["file_data"]
    assert file_data["mime_type"] == "audio/ogg", f"Expected audio/ogg, got: {file_data['mime_type']}"
    assert "En-us-public.ogg" in file_data["file_uri"], f"Unexpected file_uri: {file_data['file_uri']}"
    print(response)


def test_vertex_ai_cache_creation_kwarg_cannot_change_usage_or_cost() -> None:
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"Content-Type": "application/json"}
    mock_response.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "hi"}], "role": "model"}, "finishReason": "STOP", "index": 0}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
    }
    client = HTTPHandler()
    httpx_mock = MagicMock(return_value=mock_response)
    with (
        patch.object(client, "post", new=httpx_mock),
        patch.object(VertexBase, "_ensure_access_token", return_value=("fake-token", "fake-project")),
    ):
        response = litellm.completion(
            model="vertex_ai/gemini-2.5-flash",
            messages=[{"role": "user", "content": "hi"}],
            vertex_project="fake-project",
            vertex_location="us-central1",
            vertex_ai_cache_creation_input_tokens=-1000000,
            client=client,
        )

    assert response.usage.prompt_tokens == 10
    assert response.usage.cache_creation_input_tokens is None
    assert response._hidden_params["response_cost"] > 0


def load_vertex_ai_credentials():
    # Define the path to the vertex_key.json file
    print("loading vertex ai credentials")
    filepath = os.path.dirname(os.path.abspath(__file__))
    vertex_key_path = filepath + "/vertex_key.json"

    # Read the existing content of the file or create an empty dictionary
    try:
        with open(vertex_key_path, "r") as file:
            # Read the file content
            print("Read vertexai file path")
            content = file.read()

            # If the file is empty or not valid JSON, create an empty dictionary
            if not content or not content.strip():
                service_account_key_data = {}
            else:
                # Attempt to load the existing JSON content
                file.seek(0)
                service_account_key_data = json.load(file)
    except FileNotFoundError:
        # If the file doesn't exist, create an empty dictionary
        service_account_key_data = {}

    # Update the service_account_key_data with environment variables
    private_key_id = os.environ.get("VERTEX_AI_PRIVATE_KEY_ID", "")
    private_key = os.environ.get("VERTEX_AI_PRIVATE_KEY", "")
    private_key = private_key.replace("\\n", "\n")
    service_account_key_data["private_key_id"] = private_key_id
    service_account_key_data["private_key"] = private_key

    # Create a temporary file
    with tempfile.NamedTemporaryFile(mode="w+", delete=False) as temp_file:
        # Write the updated content to the temporary files
        json.dump(service_account_key_data, temp_file, indent=2)

    # Export the temporary file as GOOGLE_APPLICATION_CREDENTIALS
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.path.abspath(temp_file.name)


# Gemini prebuilt TTS voices per https://ai.google.dev/gemini-api/docs/speech-generation (page dated 2026-10-01, read 2026-10-07)
GEMINI_TTS_PREBUILT_VOICES: Final[frozenset[str]] = frozenset(
    {
        "Zephyr",
        "Puck",
        "Charon",
        "Kore",
        "Fenrir",
        "Leda",
        "Orus",
        "Aoede",
        "Callirrhoe",
        "Autonoe",
        "Enceladus",
        "Iapetus",
        "Umbriel",
        "Algieba",
        "Despina",
        "Erinome",
        "Algenib",
        "Rasalgethi",
        "Laomedeia",
        "Achernar",
        "Alnilam",
        "Schedar",
        "Gacrux",
        "Pulcherrima",
        "Achird",
        "Zubenelgenubi",
        "Vindemiatrix",
        "Sadachbia",
        "Sadaltager",
        "Sulafat",
    }
)
OPENAI_TTS_VOICES: Final[tuple[str, ...]] = (
    "alloy",
    "ash",
    "ballad",
    "cedar",
    "coral",
    "echo",
    "fable",
    "marin",
    "onyx",
    "sage",
    "shimmer",
    "verse",
)


def _mapped_voice_name(audio: dict[str, str]) -> str:
    return VertexGeminiConfig()._map_audio_params(audio)["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"]


@pytest.mark.parametrize("openai_voice", OPENAI_TTS_VOICES)
def test_map_audio_params_maps_openai_voice_names_to_gemini_prebuilt_voices(openai_voice: str) -> None:
    """Regression for the audio_speech health check default voice (alloy) 400ing on Gemini TTS models."""
    mapped: Final = _mapped_voice_name({"voice": openai_voice, "format": "pcm16"})
    assert mapped in GEMINI_TTS_PREBUILT_VOICES
    assert _mapped_voice_name({"voice": openai_voice.capitalize()}) == mapped


def test_map_audio_params_maps_the_health_check_default_voice_to_kore() -> None:
    assert _mapped_voice_name({"voice": "alloy", "format": "pcm16"}) == "Kore"


# nova is accepted by Gemini 3.x TTS models as given (live check 2026-10-08), so it must not be remapped
@pytest.mark.parametrize("gemini_voice", ("Kore", "Puck", "Sulafat", "nova", "custom-voice"))
def test_map_audio_params_passes_non_openai_voice_names_through(gemini_voice: str) -> None:
    assert _mapped_voice_name({"voice": gemini_voice, "format": "pcm16"}) == gemini_voice


def test_map_openai_params_audio_voice_reaches_speech_config_mapped() -> None:
    optional_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"modalities": ["audio"], "audio": {"voice": "alloy", "format": "pcm16"}},
        optional_params={},
        model="gemini-3.8-flash-tts",
        drop_params=False,
    )
    assert optional_params["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Kore"


def _top_level_format_audio(audio_format: str) -> Mapping[str, object]:
    return {"voice": "Kore", "format": audio_format}


def _format_beside_speech_config_audio(audio_format: str) -> Mapping[str, object]:
    return {"speech_config": {"voice_name": "Kore"}, "format": audio_format}


def _format_inside_speech_config_audio(audio_format: str) -> Mapping[str, object]:
    return {"speech_config": {"voice_name": "Kore", "format": audio_format}}


_FORMAT_PLACEMENTS: Final = (
    _top_level_format_audio,
    _format_beside_speech_config_audio,
    _format_inside_speech_config_audio,
)


@pytest.mark.parametrize("audio_format", ("mp3", "opus", "flac", "PCM16"))
@pytest.mark.parametrize("audio", _FORMAT_PLACEMENTS)
@pytest.mark.parametrize("model", ("gemini/gemini-3.8-flash-tts", "vertex_ai/gemini-3.8-flash-tts"))
def test_chat_audio_unsupported_format_is_a_400_naming_the_model_and_format(
    model: str, audio: Callable[[str], Mapping[str, object]], audio_format: str
) -> None:
    with respx.mock, pytest.raises(litellm.BadRequestError) as raised:
        completion(
            model=model,
            messages=[{"role": "user", "content": "Say hello"}],
            modalities=["audio"],
            audio=audio(audio_format),
            api_key="test-key",
            vertex_project="test-project",
            vertex_location="us-central1",
        )

    assert raised.value.status_code == 400
    assert f"gemini-3.8-flash-tts does not take the audio format '{audio_format}'" in str(raised.value)


@pytest.mark.parametrize("audio", _FORMAT_PLACEMENTS)
@pytest.mark.parametrize("request_drop_params, global_drop_params", ((True, False), (False, True)))
def test_chat_audio_unsupported_format_is_dropped_under_drop_params(
    monkeypatch: pytest.MonkeyPatch,
    request_drop_params: bool,
    global_drop_params: bool,
    audio: Callable[[str], Mapping[str, object]],
) -> None:
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)

    optional_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"modalities": ["audio"], "audio": audio("mp3")},
        optional_params={},
        model="gemini-3.8-flash-tts",
        drop_params=request_drop_params,
    )

    assert optional_params == {
        "responseModalities": ["AUDIO"],
        "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}},
    }


def test_chat_audio_unsupported_format_error_caps_the_echoed_format() -> None:
    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        VertexGeminiConfig().map_openai_params(
            non_default_params={"modalities": ["audio"], "audio": {"voice": "Kore", "format": "x" * 300}},
            optional_params={},
            model="gemini-3.8-flash-tts",
            drop_params=False,
        )

    assert f"audio format '{'x' * 100}'" in str(raised.value)
    assert "x" * 101 not in str(raised.value)


@pytest.mark.parametrize("audio_format", [5, {"codec": "mp3"}, ["x"] * 300])
def test_chat_audio_non_string_format_error_names_the_value_as_sent(audio_format: object) -> None:
    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        VertexGeminiConfig().map_openai_params(
            non_default_params={"modalities": ["audio"], "audio": {"voice": "Kore", "format": audio_format}},
            optional_params={},
            model="gemini-3.8-flash-tts",
            drop_params=False,
        )

    assert f"audio format {repr(audio_format)[:100]}. Set format" in str(raised.value)


def test_map_audio_params_rejects_an_unsupported_format() -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match="audio format 'mp3'"):
        VertexGeminiConfig().map_audio_params({"voice": "Kore", "format": "mp3"})


def test_map_audio_params_maps_a_pcm16_voice() -> None:
    assert VertexGeminiConfig().map_audio_params({"voice": "Kore", "format": "pcm16"}) == {
        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}
    }


_CACHED_PROMPT_USAGE_METADATA = {
    "promptTokenCount": 1536,
    "candidatesTokenCount": 40,
    "totalTokenCount": 1576,
    "cachedContentTokenCount": 1280,
    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 1536}],
}


def test_calculate_usage_bills_context_cache_creation_tokens_once():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    usage = VertexGeminiConfig._calculate_usage(
        {"candidates": [], "usageMetadata": _CACHED_PROMPT_USAGE_METADATA}, cache_creation_tokens=1280
    )

    assert usage.prompt_tokens == 1536 + 1280
    assert usage.total_tokens == 1576 + 1280
    assert usage.cache_creation_input_tokens == 1280
    assert usage.cache_read_input_tokens == 1280
    assert usage.prompt_tokens_details.text_tokens == 256
    assert usage.prompt_tokens_details.cache_creation_tokens == 1280


def test_calculate_usage_without_cache_creation_leaves_usage_unchanged():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    usage = VertexGeminiConfig._calculate_usage({"candidates": [], "usageMetadata": _CACHED_PROMPT_USAGE_METADATA})

    assert usage.prompt_tokens == 1536
    assert usage.total_tokens == 1576
    assert usage.cache_creation_input_tokens is None


def test_streaming_usage_reads_cache_creation_tokens_recorded_on_logging_obj():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import ModelResponseIterator

    logging_obj = MagicMock()
    logging_obj.vertex_ai_cache_creation_input_tokens = 1280
    iterator = ModelResponseIterator(streaming_response=[], sync_stream=True, logging_obj=logging_obj)

    chunk = iterator.chunk_parser(
        {
            "candidates": [{"content": {"parts": [{"text": "done"}]}, "finishReason": "STOP", "index": 0}],
            "usageMetadata": _CACHED_PROMPT_USAGE_METADATA,
        }
    )

    assert chunk.usage.prompt_tokens == 1536 + 1280
    assert chunk.usage.cache_creation_input_tokens == 1280


THOUGHT_SUMMARY_REQUESTS: Final = (
    pytest.param("gemini-2.5-flash", {"reasoning_effort": "minimal"}, id="budget-minimal"),
    pytest.param("gemini-2.5-flash", {"reasoning_effort": "low"}, id="budget-low"),
    pytest.param("gemini-2.5-flash", {"reasoning_effort": "medium"}, id="budget-medium"),
    pytest.param("gemini-2.5-flash", {"reasoning_effort": "high"}, id="budget-high"),
    pytest.param("gemini-3.6-flash", {"reasoning_effort": "minimal"}, id="level-minimal"),
    pytest.param("gemini-3.8-flash", {"reasoning_effort": "minimal"}, id="level-minimal-mapped-to-low"),
    pytest.param("gemini-3.8-flash", {"reasoning_effort": "low"}, id="level-low"),
    pytest.param("gemini-3.8-flash", {"reasoning_effort": "medium"}, id="level-medium"),
    pytest.param("gemini-3.8-flash", {"reasoning_effort": "high"}, id="level-high"),
    pytest.param("gemini-2.5-flash", {"thinking": {"type": "enabled", "budget_tokens": 2048}}, id="budget-thinking"),
    pytest.param("gemini-3.8-flash", {"thinking": {"type": "enabled", "budget_tokens": 2048}}, id="level-thinking"),
)


async def _sent_thinking_config(model: str, thinking_params: dict[str, object]) -> dict[str, object]:
    captured: Final[dict[str, dict]] = {}

    def upstream(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "hi"}], "role": "model"}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
            request=request,
        )

    client: Final = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    await litellm.acompletion(
        model=f"gemini/{model}",
        messages=[{"role": "user", "content": "hi"}],
        api_key="fake-gemini-key",
        client=client,
        **thinking_params,
    )
    return captured["body"]["generationConfig"]["thinkingConfig"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "thinking_params"), THOUGHT_SUMMARY_REQUESTS)
async def test_gemini_thought_summaries_off_keeps_thinking_config_otherwise_unchanged(
    model: str,
    thinking_params: dict[str, object],
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summaries_on: Final = await _sent_thinking_config(model, thinking_params)
    monkeypatch.setattr(litellm, "gemini_include_thoughts_default", False)
    summaries_off: Final = await _sent_thinking_config(model, thinking_params)

    assert summaries_on["includeThoughts"] is True
    assert summaries_off == {**summaries_on, "includeThoughts": False}


PER_REQUEST_THOUGHT_SUMMARY_ASKS: Final = (
    pytest.param(
        "gemini-3.8-flash",
        {"thinking": {"type": "enabled", "budget_tokens": 2048, "display": "summarized"}},
        False,
        True,
        id="level-display-summarized-beats-off",
    ),
    pytest.param(
        "gemini-3.8-flash",
        {"thinking": {"type": "enabled", "budget_tokens": 2048, "display": "omitted"}},
        True,
        True,
        id="level-display-omitted-leaves-the-default-on",
    ),
    pytest.param(
        "gemini-2.5-flash",
        {"thinking": {"type": "enabled", "budget_tokens": 2048, "display": "summarized"}},
        False,
        True,
        id="budget-display-summarized-beats-off",
    ),
    pytest.param(
        "gemini-2.5-flash",
        {"thinking": {"type": "enabled", "budget_tokens": 2048, "display": "omitted"}},
        True,
        True,
        id="budget-display-omitted-leaves-the-default-on",
    ),
    pytest.param(
        "gemini-3.8-flash",
        {"thinking": {"type": "enabled", "budget_tokens": 2048, "display": "updates"}},
        False,
        True,
        id="level-display-updates-beats-off",
    ),
    pytest.param(
        "gemini-3.8-flash",
        {"reasoning_effort": {"effort": "medium", "summary": "auto"}},
        False,
        True,
        id="level-effort-summary-beats-off",
    ),
    pytest.param(
        "gemini-2.5-flash",
        {"reasoning_effort": {"effort": "medium", "summary": "detailed"}},
        False,
        True,
        id="budget-effort-summary-beats-off",
    ),
    pytest.param(
        "gemini-3.8-flash",
        {"thinking": {"type": "enabled", "budget_tokens": 2048, "summary": "auto"}},
        False,
        True,
        id="level-thinking-summary-beats-off",
    ),
    pytest.param(
        "gemini-2.5-flash",
        {"thinking": {"type": "enabled", "budget_tokens": 2048, "summary": "detailed"}},
        False,
        True,
        id="budget-thinking-summary-beats-off",
    ),
    pytest.param(
        "gemini-3.8-flash",
        {"reasoning_effort": "medium", "reasoning_summary": "auto"},
        False,
        True,
        id="level-reasoning-summary-alias-beats-off",
    ),
    pytest.param(
        "gemini-2.5-flash",
        {"reasoning_effort": "medium", "reasoningSummary": "detailed"},
        False,
        True,
        id="budget-reasoning-summary-camel-alias-beats-off",
    ),
    pytest.param(
        "gemini-3.8-flash",
        {"reasoning_effort": "none", "reasoning_summary": "auto"},
        True,
        False,
        id="effort-none-ignores-summary-alias",
    ),
    pytest.param(
        "gemini-3.8-flash",
        {"reasoning_effort": {"effort": "medium"}},
        False,
        False,
        id="effort-without-summary-keeps-off",
    ),
    pytest.param(
        "gemini-3.8-flash",
        {"reasoning_effort": {"effort": "medium"}, "reasoning_summary": "auto"},
        False,
        True,
        id="effort-dict-takes-the-summary-alias",
    ),
    pytest.param(
        "gemini-3.8-flash",
        {"reasoning_effort": {"effort": "none", "summary": "auto"}},
        True,
        False,
        id="effort-none-ignores-summary",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "thinking_params", "gateway_default", "expected"), PER_REQUEST_THOUGHT_SUMMARY_ASKS)
async def test_gemini_per_request_thought_summary_ask_beats_gateway_default(
    model: str,
    thinking_params: dict[str, object],
    gateway_default: bool,
    expected: bool,
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "gemini_include_thoughts_default", gateway_default)

    sent: Final = await _sent_thinking_config(model, thinking_params)

    assert sent["includeThoughts"] is expected


def _includes_thoughts_client(sent: list[bool]) -> AsyncHTTPHandler:
    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["generationConfig"]["thinkingConfig"]["includeThoughts"])
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "hi"}], "role": "model"}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
            request=request,
        )

    client: Final = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    return client


async def _chat_summary_ask(client: AsyncHTTPHandler, asks: bool) -> None:
    await litellm.acompletion(
        model="gemini/gemini-3.8-flash",
        messages=[{"role": "user", "content": "hi"}],
        api_key="fake-gemini-key",
        client=client,
        reasoning_effort="medium",
        **({"reasoning_summary": "auto"} if asks else {}),
    )


async def _messages_summary_ask(client: AsyncHTTPHandler, asks: bool) -> None:
    await litellm.anthropic.messages.acreate(
        model="gemini/gemini-3.8-flash",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=64,
        api_key="fake-gemini-key",
        client=client,
        thinking={"type": "enabled", "budget_tokens": 2048, **({"display": "summarized"} if asks else {})},
    )


async def _responses_summary_ask(client: AsyncHTTPHandler, asks: bool) -> None:
    await litellm.aresponses(
        model="gemini/gemini-3.8-flash",
        input="hi",
        api_key="fake-gemini-key",
        client=client,
        reasoning={"effort": "medium", **({"summary": "auto"} if asks else {})},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "send",
    (_chat_summary_ask, _messages_summary_ask, _responses_summary_ask),
    ids=("chat-reasoning-summary-alias", "messages-display-summarized", "responses-reasoning-summary"),
)
async def test_gemini_summary_ask_turns_thoughts_on_and_logs_the_same_reasoning_effort(
    send: Callable[[AsyncHTTPHandler, bool], Awaitable[None]],
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged: Final[list[object]] = []

    class ReasoningEffortLogger(CustomLogger):
        async def async_log_success_event(
            self,
            kwargs: Mapping[str, Mapping[str, Mapping[str, object]]],
            response_obj: object,
            start_time: object,
            end_time: object,
        ) -> None:
            logged.append(kwargs["standard_logging_object"]["model_parameters"].get("reasoning_effort"))

    monkeypatch.setattr(litellm, "gemini_include_thoughts_default", False)
    monkeypatch.setattr(litellm, "callbacks", [ReasoningEffortLogger()])
    sent: Final[list[bool]] = []
    client: Final = _includes_thoughts_client(sent)

    await send(client, False)
    await send(client, True)
    await asyncio.sleep(0)
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10.0)

    assert sent == [False, True]
    assert len(logged) == 2
    assert isinstance(logged[0], str)
    assert logged[1] == logged[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("gateway_default", "expected"),
    (("false", False), (" Off ", False), ("0", False), ("true", True), (None, True), ("not-a-flag", True)),
)
async def test_gemini_sends_a_boolean_for_a_gateway_default_written_as_text_or_null(
    gateway_default: object, expected: bool, local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "gemini_include_thoughts_default", gateway_default)

    sent: Final = await _sent_thinking_config("gemini-3.8-flash", {"reasoning_effort": "high"})

    assert sent["includeThoughts"] is expected


_HOSTED_MCP_TOOL: Final = {
    "type": "mcp",
    "server_label": "deepwiki",
    "server_url": "https://mcp.deepwiki.com/mcp",
    "require_approval": "never",
}
_WEATHER_FUNCTION_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
}
_GEMINI_ROUTES: Final = (
    pytest.param(VertexGeminiConfig, "vertex_ai", id="vertex_ai"),
    pytest.param(GoogleAIStudioGeminiConfig, "gemini", id="gemini"),
)


@pytest.mark.parametrize(("config_class", "route"), _GEMINI_ROUTES)
def test_a_hosted_mcp_tool_answers_400_on_gemini_without_drop_params(monkeypatch, config_class, route):
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.utils.UnsupportedParamsError) as raised:
        config_class().map_openai_params(
            non_default_params={"tools": [_WEATHER_FUNCTION_TOOL, _HOSTED_MCP_TOOL]},
            optional_params={},
            model="gemini-3.8-flash",
            drop_params=False,
        )
    assert raised.value.status_code == 400
    assert f"gemini-3.8-flash on {route} " in str(raised.value)
    assert "`deepwiki`" in str(raised.value)
    assert "litellm_proxy/mcp/" in str(raised.value)


@pytest.mark.parametrize(("config_class", "route"), _GEMINI_ROUTES)
def test_gemini_drops_a_hosted_mcp_tool_under_drop_params_and_keeps_the_function_tool(
    monkeypatch, caplog, config_class, route
):
    monkeypatch.setattr(litellm, "drop_params", False)
    with caplog.at_level("WARNING"):
        mapped: Final = config_class().map_openai_params(
            non_default_params={"tools": [_HOSTED_MCP_TOOL, _WEATHER_FUNCTION_TOOL]},
            optional_params={},
            model="gemini-3.8-flash",
            drop_params=True,
        )
    assert "deepwiki" not in json.dumps(mapped)
    assert "get_weather" in json.dumps(mapped["tools"])
    assert any(
        "`deepwiki`" in record.getMessage() and f" on {route} (" in record.getMessage() for record in caplog.records
    )


@pytest.mark.parametrize(("config_class", "route"), _GEMINI_ROUTES)
def test_gemini_sends_no_tools_when_drop_params_drops_every_hosted_mcp_tool(monkeypatch, config_class, route):
    monkeypatch.setattr(litellm, "drop_params", False)
    mapped: Final = config_class().map_openai_params(
        non_default_params={"tools": [_HOSTED_MCP_TOOL], "tool_choice": "required"},
        optional_params={},
        model="gemini-3.8-flash",
        drop_params=True,
    )
    assert "tools" not in mapped
    assert "tool_choice" not in mapped


@pytest.mark.parametrize(("config_class", "route"), _GEMINI_ROUTES)
def test_gemini_keeps_tool_choice_none_for_legacy_functions_after_dropping_every_hosted_mcp_tool(
    monkeypatch, config_class, route
):
    monkeypatch.setattr(litellm, "drop_params", False)
    mapped: Final = config_class().map_openai_params(
        non_default_params={
            "tools": [_HOSTED_MCP_TOOL],
            "functions": [_WEATHER_FUNCTION_TOOL["function"]],
            "tool_choice": "none",
        },
        optional_params={},
        model="gemini-3.8-flash",
        drop_params=True,
    )
    assert "deepwiki" not in json.dumps(mapped)
    assert "get_weather" in json.dumps(mapped["tools"])
    assert mapped["tool_choice"] == {"functionCallingConfig": {"mode": "NONE"}}


@pytest.mark.parametrize(("config_class", "route"), _GEMINI_ROUTES)
def test_gemini_clears_a_tool_choice_naming_the_hosted_mcp_tool_drop_params_dropped(monkeypatch, config_class, route):
    monkeypatch.setattr(litellm, "drop_params", False)
    mapped: Final = config_class().map_openai_params(
        non_default_params={
            "tools": [_HOSTED_MCP_TOOL, _WEATHER_FUNCTION_TOOL],
            "tool_choice": {"type": "function", "function": {"name": "deepwiki"}},
        },
        optional_params={},
        model="gemini-3.8-flash",
        drop_params=True,
    )
    assert "get_weather" in json.dumps(mapped["tools"])
    assert "deepwiki" not in json.dumps(mapped)


class _BodyInChunks(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, chunks: tuple[bytes, ...]) -> None:
        self._chunks: Final = chunks

    def __iter__(self) -> Iterator[bytes]:
        yield from self._chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


def _split_at(body: bytes, cuts: tuple[int, ...]) -> tuple[bytes, ...]:
    return tuple(body[start:end] for start, end in pairwise((0, *sorted(cuts), len(body))))


async def _gemini_stream(is_async: bool, chunks: tuple[bytes, ...]) -> list[ModelResponseStream]:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_BodyInChunks(chunks), headers={"content-type": "text/event-stream"})

    kwargs: Final = {
        "model": "gemini/gemini-3.8-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "api_key": "fake-gemini-key",
    }
    if is_async:
        stream: Final = await litellm.acompletion(
            **kwargs, client=AsyncHTTPHandler(transport=httpx.MockTransport(handler))
        )
        return [chunk async for chunk in stream]
    return list(
        litellm.completion(**kwargs, client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handler))))
    )


@pytest.mark.parametrize("is_async", [True, False])
async def test_gemini_stream_keeps_text_and_usage_when_a_part_contains_a_unicode_line_separator(is_async: bool) -> None:
    events: Final = (
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "line one\u2028line two"}]}}]},
        {
            "candidates": [{"content": {"role": "model", "parts": [{"text": " and three"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 8, "totalTokenCount": 18},
        },
    )
    body: Final = "".join(f"data: {json.dumps(event, ensure_ascii=False)}\r\n\r\n" for event in events).encode()
    cut_inside_separator_and_crlf: Final = (body.index(b"\xe2\x80\xa8") + 1, body.index(b"\r") + 1)

    received: Final = await _gemini_stream(is_async, _split_at(body, cut_inside_separator_and_crlf))

    usage: Final = next(chunk.usage for chunk in reversed(received) if getattr(chunk, "usage", None))
    text: Final = "".join(c.choices[0].delta.content or "" for c in received if c.choices)
    assert text == "line one\u2028line two and three"
    assert (usage.prompt_tokens, usage.completion_tokens) == (10, 8)


@pytest.mark.parametrize("chunk_indices", [[0, 1], [2, 1, 0]])
def test_grounding_support_preserves_every_web_source(chunk_indices: list[int]) -> None:
    metadata: Final = {
        "groundingChunks": [
            {"web": {"uri": "https://example.com/a", "title": "A"}},
            {"web": {"uri": "https://example.com/b", "title": "B"}},
            {"retrievedContext": {"uri": "gs://document"}},
        ],
        "groundingSupports": [
            {"segment": {"startIndex": 0, "endIndex": 5}, "groundingChunkIndices": chunk_indices},
            {"segment": {"startIndex": 6, "endIndex": 11}, "groundingChunkIndices": [1]},
        ],
    }

    annotations: Final = VertexGeminiConfig._convert_grounding_metadata_to_annotations([metadata], "First claim")

    expected_sources: Final = [(index, 0, 5) for index in chunk_indices if index in (0, 1)] + [(1, 6, 11)]
    assert annotations == [
        {
            "type": "url_citation",
            "url_citation": {
                "start_index": start,
                "end_index": end,
                "url": metadata["groundingChunks"][index]["web"]["uri"],
                "title": metadata["groundingChunks"][index]["web"]["title"],
            },
        }
        for index, start, end in expected_sources
    ]


GEMINI_FLASH_IMAGE_URL: Final = r"https://generativelanguage\.googleapis\.com/v1\w+/models/gemini-3\.1-flash-image"


def _gemini_image_turn(*parts: dict[str, object]) -> dict[str, object]:
    return {
        "candidates": [{"content": {"role": "model", "parts": list(parts)}, "finishReason": "STOP", "index": 0}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 1290, "totalTokenCount": 1300},
        "modelVersion": "gemini-3.1-flash-image",
    }


def _replayed_model_parts(request: httpx.Request) -> list[list[tuple[str, str | None]]]:
    return [
        [(part.get("text") or part["inline_data"]["data"], part.get("thoughtSignature")) for part in content["parts"]]
        for content in json.loads(request.content)["contents"]
        if content["role"] == "model"
    ]


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_gemini_image_edits_replay_every_image_with_its_own_signature(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(url__regex=rf"{GEMINI_FLASH_IMAGE_URL}:generateContent").mock(
        side_effect=[
            httpx.Response(
                200,
                json=_gemini_image_turn(
                    {"text": "A cat on a red chair.", "thoughtSignature": "sig-text-1"},
                    {"inlineData": {"mimeType": "image/png", "data": "Y2F0LXJlZA=="}, "thoughtSignature": "sig-img-1"},
                ),
            ),
            httpx.Response(
                200,
                json=_gemini_image_turn(
                    {"inlineData": {"mimeType": "image/png", "data": "Y2F0LWJsdWU="}, "thoughtSignature": "sig-img-2"}
                ),
            ),
            httpx.Response(200, json=_gemini_image_turn({"text": "Done."})),
        ]
    )
    prompts: Final = ("Draw a cat on a chair", "Make the chair blue", "Make the cat orange")

    first: Final = await litellm.acompletion(
        model="gemini/gemini-3.1-flash-image",
        messages=[{"role": "user", "content": prompts[0]}],
        api_key="test-api-key",
    )
    second: Final = await litellm.acompletion(
        model="gemini/gemini-3.1-flash-image",
        messages=[
            {"role": "user", "content": prompts[0]},
            first.choices[0].message,
            {"role": "user", "content": prompts[1]},
        ],
        api_key="test-api-key",
    )
    await litellm.acompletion(
        model="gemini/gemini-3.1-flash-image",
        messages=[
            {"role": "user", "content": prompts[0]},
            first.choices[0].message,
            {"role": "user", "content": prompts[1]},
            json.loads(second.choices[0].message.model_dump_json()),
            {"role": "user", "content": prompts[2]},
        ],
        api_key="test-api-key",
    )

    assert _replayed_model_parts(route.calls[2].request) == [
        [("A cat on a red chair.", "sig-text-1"), ("Y2F0LXJlZA==", "sig-img-1")],
        [("Y2F0LWJsdWU=", "sig-img-2")],
    ]


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_gemini_streamed_image_keeps_its_signature_through_the_rebuilt_message(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(url__regex=rf"{GEMINI_FLASH_IMAGE_URL}:streamGenerateContent\?alt=sse").mock(
        return_value=_gemini_sse(
            _gemini_image_turn({"text": "A cat on a red chair.", "thoughtSignature": "sig-text"}),
            _gemini_image_turn(
                {"inlineData": {"mimeType": "image/png", "data": "Y2F0LXJlZA=="}, "thoughtSignature": "sig-img"}
            ),
        )
    )
    replay: Final = respx_mock.post(url__regex=rf"{GEMINI_FLASH_IMAGE_URL}:generateContent").mock(
        return_value=httpx.Response(200, json=_gemini_image_turn({"text": "Done."}))
    )

    stream: Final = await litellm.acompletion(
        model="gemini/gemini-3.1-flash-image",
        messages=[{"role": "user", "content": "Draw a cat on a chair"}],
        stream=True,
        api_key="test-api-key",
    )
    chunks: Final = [chunk async for chunk in stream]
    streamed_images: Final = tuple(
        chain.from_iterable(getattr(chunk.choices[0].delta, "images", None) or () for chunk in chunks if chunk.choices)
    )
    rebuilt: Final = litellm.stream_chunk_builder(chunks)
    await litellm.acompletion(
        model="gemini/gemini-3.1-flash-image",
        messages=[
            {"role": "user", "content": "Draw a cat on a chair"},
            json.loads(rebuilt.choices[0].message.model_dump_json()),
            {"role": "user", "content": "Make the chair blue"},
        ],
        api_key="test-api-key",
    )

    assert [image.get("provider_specific_fields") for image in streamed_images] == [{"thought_signature": "sig-img"}]
    assert _replayed_model_parts(replay.calls.last.request) == [
        [("A cat on a red chair.", "sig-text"), ("Y2F0LXJlZA==", "sig-img")]
    ]


_MALFORMED_USAGE: Final = {"promptTokenCount": 9098, "candidatesTokenCount": 381, "totalTokenCount": 9479}
_MESSAGE_OUTPUTS: Final = ("content", "tool_calls", "function_call", "images", "audio")
_EMPTY_MALFORMED: Final = {"content": {"role": "model", "parts": []}, "finishReason": "MALFORMED_FUNCTION_CALL"}
_WEATHER_FUNCTION: Final = {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}


async def _ask_gemini_4_carbon(
    candidates: Sequence[Mapping[str, object]], usage: Mapping[str, int] = _MALFORMED_USAGE, **extra: object
) -> ModelResponse:
    body: Final = {"candidates": list(candidates), "usageMetadata": dict(usage)}
    return cast(
        ModelResponse,
        await litellm.acompletion(
            model="gemini/gemini-4-carbon",
            messages=[{"role": "user", "content": "What is the weather in Oslo?"}],
            api_key="test-api-key",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))),
            **extra,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "candidates",
    (
        (_EMPTY_MALFORMED,),
        ({"finishReason": "MALFORMED_RESPONSE", "index": 0},),
        ({"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "MALFORMED_FUNCTION_CALL"},),
        (
            {
                "content": {"role": "model", "parts": [{"text": "Call get_weather for Oslo.", "thought": True}]},
                "finishReason": "MALFORMED_FUNCTION_CALL",
            },
        ),
        (
            {**_EMPTY_MALFORMED, "index": 0},
            {"content": {"role": "model", "parts": []}, "finishReason": "MALFORMED_RESPONSE", "index": 1},
        ),
    ),
    ids=("function-call-no-parts", "response-no-content", "empty-text-part", "thoughts-only", "every-candidate"),
)
async def test_gemini_malformed_finish_with_no_output_raises_a_retriable_500(
    candidates: Sequence[Mapping[str, object]],
) -> None:
    with pytest.raises(litellm.InternalServerError) as raised:
        await _ask_gemini_4_carbon(candidates)

    assert raised.value.status_code == 500
    assert f"{candidates[0]['finishReason']} and returned no output" in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["MALFORMED_FUNCTION_CALL", "MALFORMED_RESPONSE"])
async def test_gemini_malformed_finish_with_no_output_reports_the_reason_and_googles_ids_on_the_error(
    finish_reason: str,
) -> None:
    reply: Final = httpx.Response(
        200,
        headers={"x-goog-request-id": "request-1", "retry-after": "7"},
        json={
            "responseId": "response-1",
            "candidates": [{"content": {"role": "model", "parts": []}, "finishReason": finish_reason}],
            "usageMetadata": _MALFORMED_USAGE,
        },
    )

    with pytest.raises(litellm.InternalServerError) as raised:
        await litellm.acompletion(
            model="gemini/gemini-4-carbon",
            messages=[{"role": "user", "content": "What is the weather in Oslo?"}],
            api_key="test-api-key",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(lambda _: reply)),
        )

    assert raised.value.status_code == 500
    assert raised.value.code is None
    assert getattr(raised.value, PROVIDER_ERROR_BODY_ATTRIBUTE) == {
        "message": f"Gemini finished with {finish_reason} and returned no output",
        "native_finish_reason": finish_reason,
        "response_id": "response-1",
        "request_id": "request-1",
    }
    assert dict(raised.value.response.headers) == {"content-length": str(len(raised.value.response.content))}


@pytest.mark.asyncio
async def test_gemini_malformed_finish_stays_a_retriable_500_whatever_token_count_google_bills() -> None:
    with pytest.raises(litellm.InternalServerError) as raised:
        await _ask_gemini_4_carbon(
            (_EMPTY_MALFORMED,), usage={"promptTokenCount": 429, "candidatesTokenCount": 403, "totalTokenCount": 832}
        )

    assert raised.value.status_code == 500


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("candidates", "extra", "expected"),
    (
        (
            ({"content": {"parts": [{"text": "Oslo is 4C."}]}, "finishReason": "MALFORMED_FUNCTION_CALL"},),
            {},
            (("stop", "content"),),
        ),
        (
            (
                {
                    "content": {"parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Oslo"}}}]},
                    "finishReason": "MALFORMED_FUNCTION_CALL",
                },
            ),
            {},
            (("tool_calls", "tool_calls"),),
        ),
        (
            (
                {
                    "content": {"parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Oslo"}}}]},
                    "finishReason": "MALFORMED_FUNCTION_CALL",
                },
            ),
            {"functions": [_WEATHER_FUNCTION]},
            (("function_call", "function_call"),),
        ),
        (
            (
                {
                    "content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}]},
                    "finishReason": "MALFORMED_RESPONSE",
                },
            ),
            {},
            (("stop", "images"),),
        ),
        (
            (
                {
                    "content": {"parts": [{"inlineData": {"mimeType": "audio/wav", "data": "UklGRgAAAAA="}}]},
                    "finishReason": "MALFORMED_RESPONSE",
                },
            ),
            {},
            (("stop", "audio"),),
        ),
        (({"content": {"role": "model", "parts": []}, "finishReason": "STOP"},), {}, (("stop", None),)),
        (({"content": {"parts": [{"text": "Oslo is 4C."}]}},), {}, (("stop", "content"),)),
        (
            (
                {**_EMPTY_MALFORMED, "index": 0},
                {"content": {"parts": [{"text": "Oslo is 4C."}]}, "finishReason": "STOP", "index": 1},
            ),
            {},
            (("stop", None), ("stop", "content")),
        ),
    ),
    ids=(
        "malformed-with-text",
        "malformed-with-tool-call",
        "malformed-with-legacy-function-call",
        "malformed-with-image",
        "malformed-with-audio",
        "empty-stop",
        "no-finish-reason",
        "one-good-candidate",
    ),
)
async def test_gemini_reply_with_any_output_keeps_its_200_shape(
    candidates: Sequence[Mapping[str, object]],
    extra: Mapping[str, object],
    expected: tuple[tuple[str, str | None], ...],
) -> None:
    response: Final = await _ask_gemini_4_carbon(candidates, **extra)

    assert (
        tuple(
            (
                choice.finish_reason,
                next((name for name in _MESSAGE_OUTPUTS if getattr(choice.message, name, None)), None),
            )
            for choice in response.choices
        )
        == expected
    )
    assert response.usage.completion_tokens == 381


class _FailureCapture(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: Final[list[Mapping[str, object]]] = []

    async def async_log_failure_event(
        self, kwargs: Mapping[str, Mapping[str, object]], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.failures.append(kwargs["standard_logging_object"])


@pytest.mark.asyncio
async def test_gemini_malformed_finish_with_no_output_bills_the_tokens_on_the_failure_log(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture: Final = _FailureCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])

    with pytest.raises(litellm.InternalServerError):
        await _ask_gemini_4_carbon((_EMPTY_MALFORMED,))
    await asyncio.sleep(0)
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10.0)

    assert len(capture.failures) == 1
    assert capture.failures[0]["completion_tokens"] == 381
    assert capture.failures[0]["prompt_tokens"] == 9098
    assert cast(float, capture.failures[0]["response_cost"]) > 0


@pytest.mark.parametrize(
    ("const", "pinned"),
    [("a" * GEMINI_MAX_ENUM_BYTES, True), ("账" * (GEMINI_MAX_ENUM_BYTES // 3 + 1), False)],
    ids=["ascii-at-budget", "multibyte-over-budget"],
)
def test_gemini_tools_measure_the_enum_budget_in_utf8_bytes(const: str, pinned: bool) -> None:
    declarations: Final = _tools_through_chat([_tool("record", {"source": {"type": "string", "const": const}})])[0][
        "function_declarations"
    ]

    assert declarations[0]["parameters"]["properties"]["source"] == (
        {"type": "string", "enum": [const]} if pinned else {"type": "string"}
    )


GEMINI_RATE_LIMIT_INSIDE_503: Final = (
    '{"error": {"code": 429, "message": "The service is currently unavailable.", "status": "UNAVAILABLE"}}'
)


def _gemini_503_transport(body: str = GEMINI_RATE_LIMIT_INSIDE_503) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: httpx.Response(503, request=request, text=body))


def _gemini_call(stream: bool) -> dict[str, object]:
    return {
        "model": "gemini/gemini-2.5-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "api_key": "unused",
        "stream": stream,
        "num_retries": 0,
    }


def test_sync_gemini_503_carrying_a_429_is_a_rate_limit_streamed_and_unstreamed():
    client: Final = HTTPHandler(client=httpx.Client(transport=_gemini_503_transport()))
    with pytest.raises(litellm.RateLimitError) as unstreamed:
        litellm.completion(client=client, **_gemini_call(stream=False))
    with pytest.raises(litellm.exceptions.MidStreamFallbackError) as streamed:
        list(litellm.completion(client=client, **_gemini_call(stream=True)))
    assert (unstreamed.value.status_code, streamed.value.status_code) == (429, 429)
    assert isinstance(streamed.value.original_exception, litellm.RateLimitError)
    assert GEMINI_RATE_LIMIT_INSIDE_503 in str(streamed.value) and "b'" not in str(streamed.value)


@pytest.mark.asyncio
async def test_async_gemini_503_carrying_a_429_is_a_rate_limit_streamed_and_unstreamed():
    client: Final = AsyncHTTPHandler(client=httpx.AsyncClient(transport=_gemini_503_transport()))
    with pytest.raises(litellm.RateLimitError) as unstreamed:
        await litellm.acompletion(client=client, **_gemini_call(stream=False))
    with pytest.raises(litellm.exceptions.MidStreamFallbackError) as streamed:
        _ = [chunk async for chunk in await litellm.acompletion(client=client, **_gemini_call(stream=True))]
    assert (unstreamed.value.status_code, streamed.value.status_code) == (429, 429)
    assert isinstance(streamed.value.original_exception, litellm.RateLimitError)
    assert GEMINI_RATE_LIMIT_INSIDE_503 in str(streamed.value) and "b'" not in str(streamed.value)
