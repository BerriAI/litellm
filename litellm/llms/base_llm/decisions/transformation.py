import json
from abc import ABC
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain
from types import MappingProxyType
from typing import Final, TypeAlias

import httpx
from pydantic import BaseModel, TypeAdapter, ValidationError
from pydantic_core import ErrorDetails
from typing_extensions import TypeIs, assert_never  # noqa: TID251  # TypeIs reaches typing only on 3.13

import litellm
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.litellm_core_utils.prompt_templates.prompt_cache_breakpoint_utils import prompt_cache_breakpoint_for_wire
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.decisions import (
    BoxAnswer,
    BoxQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionQuestion,
    DecisionsBase64Image,
    DecisionsImage,
    DecisionsIRAnswer,
    DecisionsIRBoxAnswer,
    DecisionsIRBoxQuestion,
    DecisionsIRChoiceAnswer,
    DecisionsIRChoiceOption,
    DecisionsIRChoiceProbability,
    DecisionsIRChoiceQuestion,
    DecisionsIRMessages,
    DecisionsIRPredicateAnswer,
    DecisionsIRPredicateQuestion,
    DecisionsIRQuestion,
    DecisionsIRRefusal,
    DecisionsIRRequest,
    DecisionsIRResponse,
    DecisionsIRScoreAnswer,
    DecisionsIRScoreLevel,
    DecisionsIRScoreProbability,
    DecisionsIRScoreQuestion,
    DecisionsIRState,
    DecisionsIRUsage,
    DecisionsJSON,
    DecisionsRequestBody,
    DecisionsResponse,
    DecisionsUsage,
    NoulAnswer,
    NoulQuestion,
    OpenAIDecisionContentPart,
    OpenAIDecisionInputImage,
    OpenAIDecisionInputJSON,
    OpenAIDecisionInputMessage,
    OpenAIDecisionInputText,
    ScoreAnswer,
    ScoreQuestion,
    UnsupportedDecisionsRequest,
    systemone_choice_key,
)
from litellm.types.utils import is_decisions_model_mode, normalize_legacy_decisions_mode
from litellm.utils import get_model_info_helper

_PAYLOAD_ADAPTER: Final[TypeAdapter[object]] = TypeAdapter(object)
_SYSTEMONE_RESPONSE_ADAPTER: Final[TypeAdapter[DecisionsResponse]] = TypeAdapter(DecisionsResponse)
_RESERVED_HEADERS: Final[frozenset[str]] = frozenset({"authorization", "content-type"})
_REMOTE_URL_PREFIXES: Final = ("http://", "https://")
_DATA_URL_PREFIX: Final = "data:"
_URL_SAFE_TO_STANDARD_BASE64: Final = str.maketrans("-_", "+/")
_MEDIA_TYPE_ALIASES: Final[Mapping[str, str]] = MappingProxyType({"image/jpg": "image/jpeg"})

_StateItem: TypeAlias = str | Mapping[str, object]


def decisions_text(value: DecisionsJSON) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def standard_base64(value: str) -> str:
    return "".join(value.split()).translate(_URL_SAFE_TO_STANDARD_BASE64)


def systemone_keys(questions: Sequence[DecisionsIRQuestion]) -> tuple[str, ...]:
    names: Final = tuple(question.name for question in questions if question.name is not None)
    if len(frozenset(names)) == len(questions):
        return names
    return tuple(str(index) for index in range(len(questions)))


def _ir_question(name: str, question: DecisionQuestion) -> DecisionsIRQuestion:
    extra: Final = MappingProxyType(question.model_extra or {})
    match question:
        case NoulQuestion():
            return DecisionsIRPredicateQuestion(
                name=name, instructions=question.instructions, criteria=question.criteria, extra=extra
            )
        case ChoiceQuestion():
            return DecisionsIRChoiceQuestion(
                name=name,
                instructions=question.instructions,
                choices=tuple(
                    DecisionsIRChoiceOption(value=value, description=description)
                    for value, description in question.criteria.items()
                ),
                extra=extra,
            )
        case ScoreQuestion():
            return DecisionsIRScoreQuestion(
                name=name,
                instructions=question.instructions,
                levels=tuple(
                    DecisionsIRScoreLevel(label=criterion, description=None) for criterion in question.criteria
                ),
                extra=extra,
            )
        case BoxQuestion():
            return DecisionsIRBoxQuestion(name=name, instructions=question.instructions, extra=extra)
        case _:
            assert_never(question)


def systemone_request_to_ir(request: DecisionsRequestBody) -> DecisionsIRRequest:
    return DecisionsIRRequest(
        input=DecisionsIRState(state=request.state, images=tuple(request.images or ())),
        assets=MappingProxyType(dict(request.assets or {})),
        audio=request.audio,
        videos=request.videos,
        questions=tuple(_ir_question(name, question) for name, question in request.questions.items()),
    )


def _image_urls(message: OpenAIDecisionInputMessage) -> tuple[str, ...]:
    if isinstance(message.content, str):
        return ()
    return tuple(part.image_url for part in message.content if isinstance(part, OpenAIDecisionInputImage))


def input_images(decision_input: DecisionsIRState | DecisionsIRMessages) -> tuple[DecisionsImage, ...]:
    match decision_input:
        case DecisionsIRState():
            return decision_input.images
        case DecisionsIRMessages():
            return tuple(chain.from_iterable(_image_urls(message) for message in decision_input.messages))
        case _:
            assert_never(decision_input)


def image_param(decision_input: DecisionsIRState | DecisionsIRMessages) -> str | None:
    if not input_images(decision_input):
        return None
    match decision_input:
        case DecisionsIRState():
            return "images"
        case DecisionsIRMessages():
            return "input_image"
        case _:
            assert_never(decision_input)


def _message_with_parts_where(
    message: OpenAIDecisionInputMessage, keep: Callable[[OpenAIDecisionContentPart], bool]
) -> OpenAIDecisionInputMessage | None:
    if isinstance(message.content, str):
        return message
    kept_parts: Final = tuple(filter(keep, message.content))
    return message.model_copy(update={"content": kept_parts}) if kept_parts else None


def _messages_with_parts_where(
    decision_input: DecisionsIRMessages, keep: Callable[[OpenAIDecisionContentPart], bool]
) -> DecisionsIRMessages:
    return DecisionsIRMessages(
        messages=tuple(
            kept
            for message in decision_input.messages
            if (kept := _message_with_parts_where(message, keep)) is not None
        )
    )


def with_images_where(
    decision_input: DecisionsIRState | DecisionsIRMessages, keep: Callable[[DecisionsImage], bool]
) -> DecisionsIRState | DecisionsIRMessages:
    match decision_input:
        case DecisionsIRState():
            return replace(decision_input, images=tuple(image for image in decision_input.images if keep(image)))
        case DecisionsIRMessages():
            return _messages_with_parts_where(
                decision_input, lambda part: not isinstance(part, OpenAIDecisionInputImage) or keep(part.image_url)
            )
        case _:
            assert_never(decision_input)


def _is_json_part(part: OpenAIDecisionContentPart) -> bool:
    return isinstance(part, OpenAIDecisionInputJSON)


def _has_json_part(message: OpenAIDecisionInputMessage) -> bool:
    return not isinstance(message.content, str) and any(map(_is_json_part, message.content))


def has_json_input(decision_input: DecisionsIRState | DecisionsIRMessages) -> bool:
    return isinstance(decision_input, DecisionsIRMessages) and any(map(_has_json_part, decision_input.messages))


def without_json_input(
    decision_input: DecisionsIRState | DecisionsIRMessages,
) -> DecisionsIRState | DecisionsIRMessages:
    if isinstance(decision_input, DecisionsIRState):
        return decision_input
    return _messages_with_parts_where(decision_input, lambda part: not _is_json_part(part))


def remote_image_urls(decision_input: DecisionsIRState | DecisionsIRMessages) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            image
            for image in input_images(decision_input)
            if isinstance(image, str) and image.lower().startswith(_REMOTE_URL_PREFIXES)
        )
    )


def _inlined_image(image: DecisionsImage, data_urls: Mapping[str, str]) -> DecisionsImage:
    return data_urls.get(image, image) if isinstance(image, str) else image


def _inlined_part(part: OpenAIDecisionContentPart, data_urls: Mapping[str, str]) -> OpenAIDecisionContentPart:
    if isinstance(part, OpenAIDecisionInputImage) and part.image_url in data_urls:
        return part.model_copy(update={"image_url": data_urls[part.image_url]})
    return part


def _inlined_message(message: OpenAIDecisionInputMessage, data_urls: Mapping[str, str]) -> OpenAIDecisionInputMessage:
    if isinstance(message.content, str):
        return message
    return message.model_copy(update={"content": tuple(_inlined_part(part, data_urls) for part in message.content)})


def with_inlined_images(
    decision_input: DecisionsIRState | DecisionsIRMessages, data_urls: Mapping[str, str]
) -> DecisionsIRState | DecisionsIRMessages:
    match decision_input:
        case DecisionsIRState():
            return replace(
                decision_input, images=tuple(_inlined_image(image, data_urls) for image in decision_input.images)
            )
        case DecisionsIRMessages():
            return DecisionsIRMessages(
                messages=tuple(_inlined_message(message, data_urls) for message in decision_input.messages)
            )
        case _:
            assert_never(decision_input)


def _message_without_breakpoints(message: OpenAIDecisionInputMessage) -> OpenAIDecisionInputMessage:
    if isinstance(message.content, str):
        return message
    return message.model_copy(
        update={"content": tuple(part.model_copy(update={"prompt_cache_breakpoint": None}) for part in message.content)}
    )


def without_prompt_cache_breakpoints(
    decision_input: DecisionsIRState | DecisionsIRMessages,
) -> DecisionsIRState | DecisionsIRMessages:
    match decision_input:
        case DecisionsIRState():
            return decision_input
        case DecisionsIRMessages():
            return DecisionsIRMessages(
                messages=tuple(_message_without_breakpoints(message) for message in decision_input.messages)
            )
        case _:
            assert_never(decision_input)


_RAW_ENTRIES_ADAPTER: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])
_RAW_FIELDS_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def _raw_entries(value: object) -> tuple[object, ...] | None:
    try:
        return _RAW_ENTRIES_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _raw_fields(value: object) -> Mapping[str, object] | None:
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_none=True)
    try:
        return _RAW_FIELDS_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _raw_part_without_breakpoint(part: object) -> object:
    fields: Final = _raw_fields(part)
    if fields is None:
        return part
    return {key: value for key, value in fields.items() if key != "prompt_cache_breakpoint"}


def _raw_part_with_readable_breakpoint(part: object) -> object:
    fields: Final = _raw_fields(part)
    marker: Final = None if fields is None else fields.get("prompt_cache_breakpoint")
    if fields is None or marker is None:
        return part
    without_breakpoint: Final = {key: value for key, value in fields.items() if key != "prompt_cache_breakpoint"}
    if fields.get("type") == "input_json":
        return without_breakpoint
    marker_fields: Final = _raw_fields(marker)
    readable: Final = prompt_cache_breakpoint_for_wire(
        marker if marker_fields is None else marker_fields, drop_params=True
    )
    return without_breakpoint if readable is None else {**without_breakpoint, "prompt_cache_breakpoint": readable}


def _raw_message_with_parts(message: object, raw_part: Callable[[object], object]) -> object:
    fields: Final = _raw_fields(message)
    parts: Final = None if fields is None else _raw_entries(fields.get("content"))
    if fields is None or parts is None:
        return message
    return {**fields, "content": tuple(map(raw_part, parts))}


def _raw_input_with_parts(decision_input: object, raw_part: Callable[[object], object]) -> object:
    messages: Final = _raw_entries(decision_input)
    if messages is None:
        return decision_input
    return tuple(_raw_message_with_parts(message, raw_part) for message in messages)


def without_raw_prompt_cache_breakpoints(decision_input: object) -> object:
    return _raw_input_with_parts(decision_input, _raw_part_without_breakpoint)


def with_readable_raw_prompt_cache_breakpoints(decision_input: object) -> object:
    return _raw_input_with_parts(decision_input, _raw_part_with_readable_breakpoint)


def _message_texts(message: OpenAIDecisionInputMessage) -> tuple[str, ...]:
    if isinstance(message.content, str):
        return (message.content,)
    return tuple(part.text for part in message.content if isinstance(part, OpenAIDecisionInputText))


def _systemone_state(decision_input: DecisionsIRState | DecisionsIRMessages) -> DecisionsJSON:
    match decision_input:
        case DecisionsIRState():
            return decision_input.state
        case DecisionsIRMessages():
            return "\n\n".join(chain.from_iterable(_message_texts(message) for message in decision_input.messages))
        case _:
            assert_never(decision_input)


def _is_json_object(value: object) -> TypeIs[Mapping[str, object]]:  # guard-ok: JSON object keys are strings
    return isinstance(value, Mapping)


def _is_json_array(value: object) -> TypeIs[Sequence[object]]:  # guard-ok: only the items are read
    return isinstance(value, Sequence)


def _holds_no_text(value: object, depth: int = 0) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if depth >= DEFAULT_MAX_RECURSE_DEPTH:
        return True
    if _is_json_object(value):
        return all(
            _holds_no_text(item, depth + 1) for key, item in value.items() if key != "type" or "text" not in value
        )
    if _is_json_array(value):
        return all(_holds_no_text(item, depth + 1) for item in value)
    return False


def input_has_no_text(decision_input: DecisionsIRState | DecisionsIRMessages) -> bool:
    return _holds_no_text(_systemone_state(decision_input))


def _media_type(content_type: str) -> str:
    return content_type.split(";", 1)[0].strip().lower()


def image_media_type(image: DecisionsImage) -> str | None:
    if isinstance(image, DecisionsBase64Image):
        return _media_type(image.content_type)
    if not image.lower().startswith(_DATA_URL_PREFIX):
        return None
    return _media_type(image[len(_DATA_URL_PREFIX) :])


def _systemone_image(image: DecisionsImage) -> str | Mapping[str, object]:
    if isinstance(image, DecisionsBase64Image):
        return {"content_type": image_media_type(image), "base64": image.base64}
    media_type: Final = image_media_type(image)
    if media_type is None:
        return image
    return f"{_DATA_URL_PREFIX}{media_type};base64,{image.partition(',')[2]}"


def _standard_data_url(media_type: str, payload: str) -> str:
    standard_payload: Final = standard_base64(payload)
    padding: Final = "=" * (-len(standard_payload) % 4)
    standard_type: Final = _MEDIA_TYPE_ALIASES.get(media_type, media_type)
    return f"{_DATA_URL_PREFIX}{standard_type};base64,{standard_payload}{padding}"


def _data_url(image: DecisionsImage) -> str:
    if isinstance(image, DecisionsBase64Image):
        return _standard_data_url(_media_type(image.content_type), image.base64)
    media_type: Final = image_media_type(image)
    if media_type is None:
        return image
    return _standard_data_url(media_type, image.partition(",")[2])


def _image_item(image: DecisionsImage) -> _StateItem:
    return {"type": "image_url", "image_url": {"url": _data_url(image)}}


def _part_item(part: OpenAIDecisionInputText | OpenAIDecisionInputImage) -> _StateItem:
    if isinstance(part, OpenAIDecisionInputText):
        return part.text
    return _image_item(part.image_url)


def _message_items(message: OpenAIDecisionInputMessage) -> tuple[_StateItem, ...]:
    if isinstance(message.content, str):
        return (message.content,)
    return tuple(_part_item(part) for part in message.content if not isinstance(part, OpenAIDecisionInputJSON))


def _state_items(state: DecisionsJSON) -> tuple[object, ...]:
    if isinstance(state, (str, Mapping)):
        return (state,)
    return tuple(state)


def _multimodal_state(decision_input: DecisionsIRState | DecisionsIRMessages) -> tuple[object, ...]:
    match decision_input:
        case DecisionsIRState():
            return (*_state_items(decision_input.state), *map(_image_item, decision_input.images))
        case DecisionsIRMessages():
            return tuple(chain.from_iterable(map(_message_items, decision_input.messages)))
        case _:
            assert_never(decision_input)


def _optional(key: str, value: object) -> Mapping[str, object]:
    return {} if value is None else {key: value}


def _level_criterion(level: DecisionsIRScoreLevel) -> DecisionsJSON:
    return level.label if level.description is None else f"{decisions_text(level.label)}: {level.description}"


def _systemone_question(question: DecisionsIRQuestion) -> Mapping[str, object]:
    match question:
        case DecisionsIRPredicateQuestion():
            return {
                "type": "noul",
                **_optional("instructions", question.instructions),
                **_optional("criteria", question.criteria),
                **question.extra,
            }
        case DecisionsIRChoiceQuestion():
            return {
                "type": "choice",
                **_optional("instructions", question.instructions),
                "criteria": {systemone_choice_key(option.value): option.description for option in question.choices},
                **question.extra,
            }
        case DecisionsIRScoreQuestion():
            return {
                "type": "score",
                **_optional("instructions", question.instructions),
                "criteria": [_level_criterion(level) for level in question.levels],
                **question.extra,
            }
        case DecisionsIRBoxQuestion():
            return {"type": "box", "instructions": question.instructions, **question.extra}
        case _:
            assert_never(question)


def ir_to_systemone_request(
    model: str, request: DecisionsIRRequest, *, images_in_state: bool = False
) -> Mapping[str, object]:
    keyed_questions: Final = zip(systemone_keys(request.questions), request.questions, strict=True)
    images: Final = input_images(request.input)
    state_carries_images: Final = images_in_state and bool(images)
    return {
        "model": model,
        "state": [*_multimodal_state(request.input)] if state_carries_images else _systemone_state(request.input),
        **(
            {"audio": [clip if isinstance(clip, str) else clip.model_dump() for clip in request.audio]}
            if request.audio
            else {}
        ),
        **(
            {"videos": [clip if isinstance(clip, str) else clip.model_dump() for clip in request.videos]}
            if request.videos
            else {}
        ),
        "questions": {key: _systemone_question(question) for key, question in keyed_questions},
        **({"images": [_systemone_image(image) for image in images]} if images and not state_carries_images else {}),
        **(
            {"assets": {key: asset.model_dump(exclude_none=True) for key, asset in request.assets.items()}}
            if request.assets
            else {}
        ),
    }


def _ir_choice_answer(question: DecisionsIRChoiceQuestion, answer: ChoiceAnswer) -> DecisionsIRChoiceAnswer:
    typed_values: Final = {systemone_choice_key(option.value): option.value for option in question.choices}
    return DecisionsIRChoiceAnswer(
        choice=typed_values.get(answer.choice, answer.choice),
        confidence=answer.confidence,
        probabilities=tuple(
            DecisionsIRChoiceProbability(value=typed_values.get(key, key), probability=probability)
            for key, probability in answer.probabilities.items()
        ),
        extra=MappingProxyType(answer.model_extra or {}),
    )


def _ir_score_answer(question: DecisionsIRScoreQuestion, answer: ScoreAnswer) -> DecisionsIRScoreAnswer:
    return DecisionsIRScoreAnswer(
        score=answer.score,
        confidence=answer.confidence,
        probabilities=tuple(
            DecisionsIRScoreProbability(
                value=index,
                label=answer.legend.get(str(index), level.label),
                probability=answer.probabilities[str(index)],
            )
            for index, level in enumerate(question.levels)
            if str(index) in answer.probabilities
        ),
        extra=MappingProxyType(answer.model_extra or {}),
    )


def _ir_answer(question: DecisionsIRQuestion, answer: DecisionAnswer | None) -> DecisionsIRAnswer:
    match question, answer:
        case DecisionsIRPredicateQuestion(), NoulAnswer():
            return DecisionsIRPredicateAnswer(probability=answer.noul, extra=MappingProxyType(answer.model_extra or {}))
        case DecisionsIRChoiceQuestion(), ChoiceAnswer():
            return _ir_choice_answer(question, answer)
        case DecisionsIRScoreQuestion(), ScoreAnswer():
            return _ir_score_answer(question, answer)
        case DecisionsIRBoxQuestion(), BoxAnswer():
            return DecisionsIRBoxAnswer(
                box=answer.box, confidence=answer.confidence, extra=MappingProxyType(answer.model_extra or {})
            )
        case _:
            return DecisionsIRRefusal()


def systemone_response_to_ir(response: DecisionsResponse, request: DecisionsIRRequest) -> DecisionsIRResponse:
    usage: Final = response.usage
    keyed_questions: Final = zip(systemone_keys(request.questions), request.questions, strict=True)
    return DecisionsIRResponse(
        model=response.model,
        answers=tuple(_ir_answer(question, response.answers.get(key)) for key, question in keyed_questions),
        usage=None
        if usage is None
        else DecisionsIRUsage(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_tokens=usage.cached_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            extra=MappingProxyType(usage.model_extra or {}),
        ),
        extra=MappingProxyType(response.model_extra or {}),
    )


_MAPPING: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_LABELS: Final[TypeAdapter[tuple[str, ...]]] = TypeAdapter(tuple[str, ...])


def _normalize_answer(value: object) -> object:
    if not isinstance(value, Mapping):
        return value
    answer: Final = _MAPPING.validate_python(value)
    legend: Final = answer.get("legend")
    if answer.get("type") != "score" or not isinstance(legend, list):
        return answer
    labels: Final = _LABELS.validate_python(legend)
    return {**answer, "legend": {str(index): label for index, label in enumerate(labels)}}


def _normalize_systemone_response(payload: object) -> object:
    if not isinstance(payload, Mapping):
        return payload
    response: Final = _MAPPING.validate_python(payload)
    answers: Final = response.get("answers")
    if not isinstance(answers, Mapping):
        return response
    return {
        **response,
        "answers": {name: _normalize_answer(answer) for name, answer in _MAPPING.validate_python(answers).items()},
    }


def _validation_detail(detail: ErrorDetails) -> str:
    location: Final = ".".join(str(part) for part in detail["loc"])
    return f"{location}: {detail['msg']}" if location else detail["msg"]


def _validation_summary(error: ValidationError) -> str:
    return "; ".join(_validation_detail(detail) for detail in error.errors(include_url=False, include_input=False))


class DecisionsResponseValidationError(BaseLLMException):
    pass


def _lacks_confidence(answer: DecisionsIRAnswer) -> bool:
    return isinstance(answer, (DecisionsIRChoiceAnswer, DecisionsIRScoreAnswer)) and answer.confidence is None


def parse_systemone_response(payload: object, request: DecisionsIRRequest) -> DecisionsIRResponse:
    return systemone_response_to_ir(
        _SYSTEMONE_RESPONSE_ADAPTER.validate_python(_normalize_systemone_response(payload)), request
    )


def _systemone_answer(answer: DecisionsIRAnswer) -> DecisionAnswer | None:
    match answer:
        case DecisionsIRPredicateAnswer():
            return NoulAnswer.model_validate({**answer.extra, "type": "noul", "noul": answer.probability})
        case DecisionsIRChoiceAnswer():
            return ChoiceAnswer.model_validate(
                {
                    **answer.extra,
                    "type": "choice",
                    "choice": systemone_choice_key(answer.choice),
                    "confidence": answer.confidence,
                    "probabilities": {
                        systemone_choice_key(item.value): item.probability for item in answer.probabilities
                    },
                }
            )
        case DecisionsIRScoreAnswer():
            return ScoreAnswer.model_validate(
                {
                    **answer.extra,
                    "type": "score",
                    "score": answer.score,
                    "confidence": answer.confidence,
                    "legend": {str(item.value): item.label for item in answer.probabilities},
                    "probabilities": {str(item.value): item.probability for item in answer.probabilities},
                }
            )
        case DecisionsIRBoxAnswer():
            return BoxAnswer.model_validate(
                {**answer.extra, "type": "box", "box": answer.box, "confidence": answer.confidence}
            )
        case DecisionsIRRefusal():
            return None
        case _:
            assert_never(answer)


def ir_to_systemone_response(response: DecisionsIRResponse, request: DecisionsIRRequest) -> DecisionsResponse:
    keyed_answers: Final = zip(
        systemone_keys(request.questions), (_systemone_answer(answer) for answer in response.answers), strict=True
    )
    return DecisionsResponse.model_validate(
        {
            **response.extra,
            "model": response.model,
            "answers": {key: answer for key, answer in keyed_answers if answer is not None},
            "usage": None
            if response.usage is None
            else DecisionsUsage.model_validate(
                {
                    **response.usage.extra,
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "cached_tokens": response.usage.cached_tokens,
                    "cache_write_tokens": response.usage.cache_write_tokens,
                }
            ),
        }
    )


def catalog_mode(model: str, custom_llm_provider: str) -> str | None:
    try:
        key: Final = get_model_info_helper(model=model, custom_llm_provider=custom_llm_provider, catalog_only=True)[
            "key"
        ]
    except Exception:  # noqa: BLE001  # the lookup raises bare Exception for an unmapped model, which the catalog does not list
        return None
    entry: Final = GetModelCostMap.loaded_model_cost_map().get(key)
    mode: Final = entry.get("mode") if entry is not None else None
    return mode if isinstance(mode, str) else None


def _is_decisions_model(model: str, custom_llm_provider: str) -> bool:
    try:
        model_mode: Final = get_model_info_helper(
            model=model, custom_llm_provider=custom_llm_provider, catalog_only=True
        ).get("mode")
    except Exception:  # noqa: BLE001  # the lookup raises bare Exception for an unmapped model, which has no mode
        return False
    return is_decisions_model_mode(normalize_legacy_decisions_mode(model_mode))


def usage_reported_cost(response: DecisionsIRResponse) -> float | None:
    cost: Final = response.usage.extra.get("cost") if response.usage is not None else None
    if not isinstance(cost, (int, float)):
        return None
    return float(cost)


@dataclass(frozen=True, slots=True)
class DecisionsInputLimits:
    max_request_tokens: int | None = None
    max_question_tokens: int | None = None


class BaseDecisionsConfig(ABC):
    path: str = "/v1/systemone"
    api_key_env: tuple[str, ...] = ()
    api_base_env: tuple[str, ...] = ()
    api_key_required: bool = True
    supports_safety_identifier: bool = False
    supports_prompt_cache: bool = False
    supports_developer_and_system_messages: bool = False
    supports_images: bool = False
    supports_json_input: bool = False
    max_images: int | None = None
    max_image_bytes: int | None = None
    max_total_image_bytes: int | None = None
    image_media_types: frozenset[str] | None = None
    inlines_remote_images: bool = False
    images_in_state: bool = False
    openai_evidence_fields: frozenset[str] = frozenset()
    confidence_optional: bool = False
    health_check_questions: Mapping[str, Mapping[str, object]] = MappingProxyType(
        {"reachable": MappingProxyType({"type": "noul", "instructions": "Is the service reachable?"})}
    )

    def get_default_api_base(self) -> str | None:
        return None

    def provider_reported_cost(self, response: DecisionsIRResponse) -> float | None:
        return None

    def systemone_config(self) -> "BaseDecisionsConfig":
        return self

    def get_input_limits(
        self, model: str, custom_llm_provider: str, headers: Mapping[str, str]
    ) -> DecisionsInputLimits:
        try:
            limit: Final = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider).get(
                "max_input_tokens"
            )
        except Exception:  # noqa: BLE001  # get_model_info raises bare Exception for an unmapped model
            return DecisionsInputLimits()
        return DecisionsInputLimits(
            max_request_tokens=limit if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0 else None
        )

    def missing_api_base_message(self, custom_llm_provider: str) -> str:
        return f"api_base is required for Decisions provider '{custom_llm_provider}'"

    def missing_api_key_message(self, custom_llm_provider: str) -> str:
        return f"Missing API key for Decisions provider '{custom_llm_provider}'"

    def resolve_api_base(self, api_base: str | None) -> str | None:
        return api_base or self._first_secret(self.api_base_env) or self.get_default_api_base()

    def resolve_api_key(self, api_key: str | None) -> str | None:
        return api_key or self._first_secret(self.api_key_env)

    def validate_client_connection(self, api_base: str | None, api_key: str | None) -> None:
        return

    def resolve_connection(self, api_base: str | None, api_key: str | None) -> tuple[str | None, str | None]:
        self.validate_client_connection(api_base, api_key)
        return self.resolve_api_base(api_base), self.resolve_api_key(api_key)

    def resolve_credential(
        self, api_key: str | None, api_base: str, litellm_params: Mapping[str, object]
    ) -> str | None:
        return api_key

    @staticmethod
    def _first_secret(names: tuple[str, ...]) -> str | None:
        return next((value for value in (get_secret_str(name) for name in names) if value), None)

    def canonical_model(self, model: str) -> str:
        return model

    def request_model(self, model: str) -> str:
        return model

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, str]:
        return {
            **{name: value for name, value in headers.items() if name.lower() not in _RESERVED_HEADERS},
            **({"Authorization": f"Bearer {api_key}"} if api_key is not None else {}),
            "Content-Type": "application/json",
        }

    async def avalidate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, str]:
        return self.validate_environment(
            headers=headers,
            model=model,
            api_key=api_key,
            litellm_params=litellm_params,
        )

    def get_complete_url(self, api_base: str, model: str) -> str:
        return join_api_base(api_base.rstrip("/").removesuffix("/v1"), self.path)

    def signs_with_aws(self, api_base: str) -> bool:
        return False

    def sign_request(
        self,
        headers: Mapping[str, str],
        url: str,
        api_base: str,
        body: Mapping[str, object],
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> tuple[Mapping[str, str], bytes | None]:
        return headers, None

    def supports_images_in(
        self, model: str, decision_input: DecisionsIRState | DecisionsIRMessages, headers: Mapping[str, str]
    ) -> bool:
        return self.supports_images

    def image_rules_for(self, model: str) -> "BaseDecisionsConfig":
        return self

    def supports_assets(self, headers: Mapping[str, str]) -> bool:
        return False

    def supports_box_questions(
        self, model: str, custom_llm_provider: str, headers: Mapping[str, str], deployment_flag: bool | None
    ) -> bool:
        if deployment_flag is not None:
            return deployment_flag
        return _is_decisions_model(model, custom_llm_provider) and litellm.supports_box_questions(
            model=model, custom_llm_provider=custom_llm_provider
        )

    def supports_audio_input(self, model: str, custom_llm_provider: str, deployment_flag: bool | None) -> bool:
        if deployment_flag is not None:
            return deployment_flag
        return _is_decisions_model(model, custom_llm_provider) and litellm.supports_audio_input(
            model=model, custom_llm_provider=custom_llm_provider
        )

    def supports_video_input(self, model: str, custom_llm_provider: str, deployment_flag: bool | None) -> bool:
        if deployment_flag is not None:
            return deployment_flag
        return _is_decisions_model(model, custom_llm_provider) and litellm.supports_video_input(
            model=model, custom_llm_provider=custom_llm_provider
        )

    def transform_decisions_request(
        self,
        model: str,
        request: DecisionsIRRequest,
        custom_llm_provider: str,
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        return ir_to_systemone_request(self.request_model(model), request, images_in_state=self.images_in_state)

    def unwrap_response(self, payload: object) -> object:
        return payload

    def parse_response(self, payload: object, request: DecisionsIRRequest) -> DecisionsIRResponse:
        return parse_systemone_response(self.unwrap_response(payload), request)

    def transform_decisions_response(
        self,
        model: str,
        custom_llm_provider: str,
        raw_response: httpx.Response,
        request: DecisionsIRRequest,
    ) -> DecisionsIRResponse:
        try:
            payload: Final[object] = _PAYLOAD_ADAPTER.validate_json(raw_response.content)
            response: Final = self.parse_response(payload, request)
        except ValidationError as error:
            raise DecisionsResponseValidationError(
                status_code=500,
                message=f"Decisions provider '{custom_llm_provider}' returned an unexpected response: "
                f"{error.title} {_validation_summary(error)}",
            ) from error
        if not self.confidence_optional and any(_lacks_confidence(answer) for answer in response.answers):
            raise DecisionsResponseValidationError(
                status_code=500,
                message=f"Decisions provider '{custom_llm_provider}' returned an unexpected response: "
                "a choice or score answer has no confidence",
            )
        return response

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str] | httpx.Headers,
    ) -> BaseLLMException:
        return BaseLLMException(status_code=status_code, message=error_message, headers=headers)
