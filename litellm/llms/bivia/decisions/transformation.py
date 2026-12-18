import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter

from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.types.decisions import DecisionsIRRequest, UnsupportedDecisionsRequest

_DATA_URL_PREFIX: Final = "data:"
_DEFAULT_API_BASE: Final = "https://api.articul8.ai/bivia"
_MAX_IMAGES: Final = 16
_MAX_IMAGE_BYTES: Final = 25 * 1024 * 1024
_URL_SAFE_TO_STANDARD_BASE64: Final = str.maketrans("-_", "+/")
_MAPPING: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_ENTRIES: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])
_ANSWER_VALUE_FIELDS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "choice": ("choice", "confidence"),
        "score": ("score", "confidence"),
        "box": ("box",),
        "noul": ("noul",),
    }
)


def _as_mapping(value: object) -> Mapping[str, object] | None:
    return _MAPPING.validate_python(value) if isinstance(value, Mapping) else None


def _as_entries(value: object) -> tuple[object, ...] | None:
    return _ENTRIES.validate_python(value) if isinstance(value, (list, tuple)) else None


def _standard_b64(value: object) -> object:
    return value.translate(_URL_SAFE_TO_STANDARD_BASE64) if isinstance(value, str) else value


def _data_url_ref(data_url: str, default_mime: str) -> Mapping[str, object]:
    header, _, data = data_url[len(_DATA_URL_PREFIX) :].partition(",")
    return {"b64": _standard_b64(data), "mime": header.split(";", 1)[0].strip().lower() or default_mime}


def _bivia_media_ref(item: object, default_mime: str) -> object:
    if isinstance(item, str):
        return _data_url_ref(item, default_mime) if item.lower().startswith(_DATA_URL_PREFIX) else {"url": item}
    fields: Final = _as_mapping(item)
    if fields is None or "base64" not in fields:
        return item
    return {
        "b64": _standard_b64(fields["base64"]),
        "mime": fields.get("content_type") or fields.get("mime") or default_mime,
    }


def _is_blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _with_criteria(instructions: object, criteria: Mapping[str, object]) -> str:
    folded: Final = "; ".join(f"{key}: {value}" for key, value in criteria.items())
    if _is_blank(instructions):
        return folded
    text: Final = (
        instructions
        if isinstance(instructions, str)
        else json.dumps(instructions, separators=(",", ":"), ensure_ascii=False)
    )
    return f"{text}\n{folded}"


def _noul_question(question: Mapping[str, object]) -> Mapping[str, object]:
    criteria: Final = _as_mapping(question.get("criteria"))
    if criteria is None:
        return question
    return {**question, "instructions": _with_criteria(question.get("instructions"), criteria)}


def _score_question(question: Mapping[str, object]) -> Mapping[str, object]:
    levels: Final = _as_entries(question.get("criteria"))
    if levels is None or "levels" in question:
        return question
    return {**{key: value for key, value in question.items() if key != "criteria"}, "levels": list(levels)}


def _bivia_question(question: object) -> object:
    fields: Final = _as_mapping(question)
    if fields is None:
        return question
    match fields.get("type"):
        case "score":
            return _score_question(fields)
        case "noul":
            return _noul_question(fields)
        case _:
            return fields


def _is_abstained(answer: object) -> bool:
    fields: Final = _as_mapping(answer)
    if fields is None:
        return False
    if fields.get("abstain") is True or fields.get("abstained") is True:
        return True
    answer_type: Final = fields.get("type")
    required: Final = _ANSWER_VALUE_FIELDS.get(answer_type, ()) if isinstance(answer_type, str) else ()
    return any(fields.get(name) is None for name in required)


def _billed_usage(usage: object) -> object:
    fields: Final = _as_mapping(usage)
    if fields is None:
        return usage
    billable: Final = fields.get("billable_tokens")
    if not isinstance(billable, int) or isinstance(billable, bool) or billable <= 0:
        return usage
    return {**fields, "input_tokens": billable}


class BiviaDecisionsConfig(BaseDecisionsConfig):
    api_key_env = ("A8_API_KEY", "BIVIA_API_KEY")
    api_base_env = ("BIVIA_API_BASE",)
    supports_images = True
    max_images = _MAX_IMAGES
    max_image_bytes = _MAX_IMAGE_BYTES
    provider_request_fields = ("mode", "documents", "signals")

    def get_default_api_base(self) -> str | None:
        return _DEFAULT_API_BASE

    def supports_assets(self, headers: Mapping[str, str]) -> bool:
        return True

    def transform_decisions_request(
        self,
        model: str,
        request: DecisionsIRRequest,
        custom_llm_provider: str,
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        transformed: Final = super().transform_decisions_request(model, request, custom_llm_provider)
        if isinstance(transformed, UnsupportedDecisionsRequest):
            return transformed
        state: Final = transformed.get("state")
        questions: Final = _as_mapping(transformed.get("questions"))
        images: Final = _as_entries(transformed.get("images"))
        audio: Final = _as_entries(transformed.get("audio"))
        return {
            **request.provider_fields,
            **transformed,
            **({"state": json.dumps(state)} if state is not None and not isinstance(state, str) else {}),
            **({"questions": {name: _bivia_question(q) for name, q in questions.items()}} if questions else {}),
            **({"images": [_bivia_media_ref(image, "image/png") for image in images]} if images else {}),
            **({"audio": [_bivia_media_ref(clip, "audio/wav") for clip in audio]} if audio else {}),
        }

    def unwrap_response(self, payload: object) -> object:
        response: Final = _as_mapping(payload)
        answers: Final = _as_mapping(response.get("answers")) if response is not None else None
        if response is None or answers is None:
            return payload
        kept_answers: Final = {name: answer for name, answer in answers.items() if not _is_abstained(answer)}
        return {
            **response,
            "answers": kept_answers,
            **({"usage": _billed_usage(response["usage"])} if "usage" in response else {}),
        }
