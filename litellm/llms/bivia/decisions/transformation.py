import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter

from litellm.cost.shared.model_resolution import raw_cost_map_entry
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.types.decisions import DecisionsIRRequest, DecisionsIRResponse, UnsupportedDecisionsRequest

_DATA_URL_PREFIX: Final = "data:"
_DEFAULT_API_BASE: Final = "https://api.articul8.ai/bivia"
_FALLBACK_PRICED_MODEL: Final = "bivia/dec-1"
_MAX_IMAGES: Final = 16
_MAX_IMAGE_BYTES: Final = 25 * 1024 * 1024
_MIN_RESCALED_LEVELS: Final = 3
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


def _noul_question(question: Mapping[str, object]) -> Mapping[str, object]:
    criteria: Final = _as_mapping(question.get("criteria"))
    if criteria is None or not _is_blank(question.get("instructions")):
        return question
    return {**question, "instructions": "; ".join(f"{key}: {value}" for key, value in criteria.items())}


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


def _expected_level_index(probabilities: Mapping[str, object]) -> float | None:
    weights: Final = tuple(
        (int(level), float(weight))
        for level, weight in probabilities.items()
        if level.isdigit() and isinstance(weight, (int, float))
    )
    if len(weights) != len(probabilities):
        return None
    return sum(level * weight for level, weight in weights)


def _score_on_level_index_scale(answer: object) -> object:
    fields: Final = _as_mapping(answer)
    score: Final = fields.get("score") if fields is not None else None
    probabilities: Final = _as_mapping(fields.get("probabilities")) if fields is not None else None
    if fields is None or fields.get("type") != "score" or probabilities is None:
        return answer
    if not isinstance(score, (int, float)) or isinstance(score, bool) or not 0.0 <= score <= 1.0:
        return answer
    expected: Final = _expected_level_index(probabilities)
    if expected is None or len(probabilities) < _MIN_RESCALED_LEVELS:
        return answer
    top_level: Final = len(probabilities) - 1
    if abs(score * top_level - expected) >= abs(score - expected):
        return answer
    return {**fields, "score": expected}


def _input_cost_per_token(model_key: str) -> float | None:
    entry: Final = raw_cost_map_entry(model_key)
    rate: Final = entry.get("input_cost_per_token") if entry is not None else None
    if not isinstance(rate, (int, float)) or isinstance(rate, bool):
        return None
    return float(rate)


class BiviaDecisionsConfig(BaseDecisionsConfig):
    api_key_env = ("A8_API_KEY", "BIVIA_API_KEY")
    api_base_env = ("BIVIA_API_BASE",)
    supports_images = True
    max_images = _MAX_IMAGES
    max_image_bytes = _MAX_IMAGE_BYTES

    def get_default_api_base(self) -> str | None:
        return _DEFAULT_API_BASE

    def supports_assets(self, headers: Mapping[str, str]) -> bool:
        return True

    def provider_reported_cost(self, response: DecisionsIRResponse) -> float | None:
        billable: Final = response.usage.extra.get("billable_tokens") if response.usage is not None else None
        if not isinstance(billable, int) or isinstance(billable, bool) or billable <= 0:
            return None
        returned_model_rate: Final = _input_cost_per_token(f"bivia/{response.model}")
        rate: Final = (
            returned_model_rate if returned_model_rate is not None else _input_cost_per_token(_FALLBACK_PRICED_MODEL)
        )
        return None if rate is None else billable * rate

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
        kept_answers: Final = {
            name: _score_on_level_index_scale(answer) for name, answer in answers.items() if not _is_abstained(answer)
        }
        return {**response, "answers": kept_answers}
