"""Extraction through Vercel AI Gateway's native endpoint.

The gateway serves extraction only on ``POST /v4/ai/extraction-model`` (not on
its OpenAI-compatible surface): the model rides in the ``ai-model-id`` header,
the specification version in ``ai-extraction-model-specification-version``,
and the state as ``stateParts``. See
https://vercel.com/docs/ai-gateway/modalities/extraction
"""

import re
from collections.abc import Mapping
from typing import Final

from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.extraction.transformation import BaseExtractionConfig
from litellm.types.extraction import ExtractionRequestBody

_DEFAULT_API_BASE: Final = "https://ai-gateway.vercel.sh/v1"
_EXTRACTION_PATH: Final = "/v4/ai/extraction-model"
_DATA_URL: Final = re.compile(r"^data:(?P<media_type>[^;,]+)?(?:;base64)?,(?P<data>.*)$", re.DOTALL)
_RESERVED_HEADERS: Final = frozenset(
    {"ai-extraction-model-specification-version", "ai-model-id"}
)


def _state_parts(request: ExtractionRequestBody) -> list[Mapping[str, object]]:
    parts: list[Mapping[str, object]] = []
    if request.state:
        parts.append({"type": "text", "text": request.state})
    for image in request.images or ():
        if isinstance(image, str):
            match = _DATA_URL.match(image)
            if match is None:
                raise BaseLLMException(
                    status_code=400,
                    message="Vercel AI Gateway extraction images must be data URLs or base64 objects",
                )
            parts.append(
                {
                    "type": "file",
                    "data": match.group("data"),
                    "mediaType": match.group("media_type") or "image/png",
                }
            )
        else:
            parts.append({"type": "file", "data": image.base64, "mediaType": image.content_type})
    return parts


def _answer(answer: object) -> object:
    if not isinstance(answer, Mapping):
        return answer
    mapped: dict[str, object] = {
        name: answer[name] for name in ("type", "value", "confidence", "guess") if name in answer
    }
    if "pNull" in answer:
        mapped["p_null"] = answer["pNull"]
    source = answer.get("source")
    if isinstance(source, Mapping) and isinstance(source.get("start"), int) and isinstance(source.get("end"), int):
        mapped["span"] = [source["start"], source["end"]]
    items = answer.get("items")
    if isinstance(items, list):
        spans = [
            [item["source"]["start"], item["source"]["end"]]
            for item in items
            if isinstance(item, Mapping)
            and isinstance(item.get("source"), Mapping)
            and isinstance(item["source"].get("start"), int)
            and isinstance(item["source"].get("end"), int)
        ]
        if spans:
            mapped["spans"] = spans
    return mapped


class VercelAIGatewayExtractionConfig(BaseExtractionConfig):
    api_key_env = ("VERCEL_AI_GATEWAY_API_KEY", "AI_GATEWAY_API_KEY")
    api_base_env = ("VERCEL_AI_GATEWAY_API_BASE",)

    def get_default_api_base(self) -> str | None:
        return _DEFAULT_API_BASE

    def get_complete_url(self, api_base: str, model: str) -> str:
        base = api_base.rstrip("/")
        if base.endswith(_EXTRACTION_PATH):
            return base
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        return f"{base}{_EXTRACTION_PATH}"

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, str]:
        return {
            **super().validate_environment(
                {name: value for name, value in headers.items() if name.lower() not in _RESERVED_HEADERS},
                model,
                api_key,
                litellm_params,
            ),
            "ai-extraction-model-specification-version": "4",
            "ai-model-id": model,
        }

    def transform_extraction_request(self, model: str, request: ExtractionRequestBody) -> Mapping[str, object]:
        if request.options is not None and (
            request.options.include_quantiles or request.options.return_state_text
        ):
            raise BaseLLMException(
                status_code=400,
                message="Vercel AI Gateway extraction does not support include_quantiles/return_state_text options",
            )
        body: dict[str, object] = {
            "stateParts": _state_parts(request),
            "fields": {
                name: field.model_dump(mode="json", exclude_none=True)
                for name, field in request.fields.items()
            },
        }
        if request.reference_date is not None:
            body["referenceDate"] = request.reference_date
        return body

    def unwrap_response(self, payload: object) -> object:
        if not isinstance(payload, Mapping):
            return payload
        usage = payload.get("usage") if isinstance(payload.get("usage"), Mapping) else {}
        answers = payload.get("answers") if isinstance(payload.get("answers"), Mapping) else {}
        return {
            "model": payload.get("model", ""),
            "answers": {name: _answer(answer) for name, answer in answers.items()},
            "truncated": bool(payload.get("truncated", False)),
            "usage": {
                "input_tokens": usage.get("inputTokens", usage.get("input_tokens", 0)),
                "output_tokens": usage.get("outputTokens", usage.get("output_tokens", 0)),
            },
        }

    def transform_extraction_response(self, model, custom_llm_provider, raw_response):
        response = super().transform_extraction_response(model, custom_llm_provider, raw_response)
        if response.model:
            return response
        return response.model_copy(update={"model": model})
