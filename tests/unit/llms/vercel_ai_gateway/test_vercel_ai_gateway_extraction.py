import json
from typing import Final

import httpx
import pytest

import litellm
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.extraction.transformation import BaseExtractionConfig
from litellm.types.extraction import ExtractionRequestBody
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager


def _config() -> BaseExtractionConfig:
    config: Final = ProviderConfigManager.get_provider_extraction_config(
        "scaledown/extract-1", LlmProviders.VERCEL_AI_GATEWAY
    )
    assert config is not None
    return config


def test_vercel_ai_gateway_serves_extraction() -> None:
    assert isinstance(_config(), litellm.VercelAIGatewayExtractionConfig)


@pytest.mark.parametrize(
    ("api_base", "expected"),
    (
        ("https://ai-gateway.vercel.sh/v1", "https://ai-gateway.vercel.sh/v4/ai/extraction-model"),
        ("https://ai-gateway.vercel.sh/v1/", "https://ai-gateway.vercel.sh/v4/ai/extraction-model"),
        ("https://gateway.example", "https://gateway.example/v4/ai/extraction-model"),
        (
            "https://gateway.example/v4/ai/extraction-model",
            "https://gateway.example/v4/ai/extraction-model",
        ),
    ),
)
def test_complete_url_targets_the_native_extraction_endpoint(api_base: str, expected: str) -> None:
    assert _config().get_complete_url(api_base, "scaledown/extract-1") == expected


def test_headers_carry_model_and_specification_version() -> None:
    headers: Final = _config().validate_environment(
        {"ai-model-id": "spoofed", "X-Trace": "1"}, "scaledown/extract-1", "key", {}
    )

    assert headers["ai-model-id"] == "scaledown/extract-1"
    assert headers["ai-extraction-model-specification-version"] == "4"
    assert headers["Authorization"] == "Bearer key"
    assert headers["X-Trace"] == "1"


def test_request_maps_state_fields_and_reference_date() -> None:
    request: Final = ExtractionRequestBody.model_validate(
        {
            "state": "Invoice INV-2041 from Acme Corp. Contacts: Ana, Bo.",
            "fields": {
                "invoiceNumber": {"type": "text", "instructions": "The invoice number"},
                "contacts": {"type": "list", "items": "text"},
            },
            "reference_date": "2026-03-01",
            "images": [{"content_type": "image/png", "base64": "iVBORw0KGgo="}],
        }
    )

    assert _config().transform_extraction_request("scaledown/extract-1", request) == {
        "stateParts": [
            {"type": "text", "text": "Invoice INV-2041 from Acme Corp. Contacts: Ana, Bo."},
            {"type": "file", "data": "iVBORw0KGgo=", "mediaType": "image/png"},
        ],
        "fields": {
            "invoiceNumber": {"type": "text", "instructions": "The invoice number"},
            "contacts": {"type": "list", "items": "text"},
        },
        "referenceDate": "2026-03-01",
    }


def test_data_url_image_becomes_a_file_part() -> None:
    request: Final = ExtractionRequestBody.model_validate(
        {"fields": {"vendor": {"type": "text"}}, "images": ["data:image/jpeg;base64,/9j/4AAQ"]}
    )

    body: Final = _config().transform_extraction_request("scaledown/extract-1", request)

    assert body["stateParts"] == [{"type": "file", "data": "/9j/4AAQ", "mediaType": "image/jpeg"}]


def test_unsupported_options_are_rejected() -> None:
    request: Final = ExtractionRequestBody.model_validate(
        {"state": "x", "fields": {"vendor": {"type": "text"}}, "options": {"return_state_text": True}}
    )

    with pytest.raises(BaseLLMException):
        _config().transform_extraction_request("scaledown/extract-1", request)


def test_response_maps_answers_source_spans_and_usage() -> None:
    payload: Final = {
        "answers": {
            "invoiceNumber": {
                "type": "text",
                "value": "INV-2041",
                "confidence": 1,
                "source": {"type": "text", "part": 0, "start": 8, "end": 16},
            },
            "contacts": {
                "type": "list",
                "value": ["Ana", "Bo"],
                "items": [
                    {"confidence": 1, "source": {"type": "text", "part": 0, "start": 43, "end": 46}},
                    {"confidence": 1, "source": {"type": "text", "part": 0, "start": 48, "end": 50}},
                ],
            },
        },
        "usage": {"inputTokens": 42, "outputTokens": 7},
        "warnings": [],
    }
    raw: Final = httpx.Response(status_code=200, content=json.dumps(payload).encode())

    response: Final = _config().transform_extraction_response(
        "scaledown/extract-1", "vercel_ai_gateway", raw
    )

    assert response.model == "scaledown/extract-1"
    assert response.answers["invoiceNumber"].value == "INV-2041"
    assert response.answers["invoiceNumber"].span == (8, 16)
    assert response.answers["contacts"].spans == ((43, 46), (48, 50))
    assert response.usage.input_tokens == 42
    assert response.usage.output_tokens == 7
    assert response.truncated is False
