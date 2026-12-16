from collections.abc import Mapping, Sequence
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm.llms.base_llm.guardrail_translation.base_translation import BaseTranslation
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

_QUESTION_FIELDS_SCANNED_WITH_KEYS: Final[Mapping[str, bool]] = MappingProxyType(
    {"instructions": True, "criteria": True, "choices": False, "levels": False}
)
_JSON_ADAPTER: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_IMAGE_SUBTYPE_BY_ASSET_FORMAT: Final[Mapping[str, str]] = MappingProxyType({"jpg": "jpeg"})


def _json(value: object) -> JsonValue:
    try:
        return _JSON_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _json_object(value: JsonValue) -> Mapping[str, JsonValue] | None:
    return value if isinstance(value, dict) else None


def _json_array(value: JsonValue) -> Sequence[JsonValue] | None:
    return value if isinstance(value, list) else None


def _texts(value: JsonValue, with_keys: bool) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value else ()
    entries: Final = _json_object(value)
    if entries is not None:
        return tuple(
            chain.from_iterable(
                (*((key,) if with_keys and key else ()), *_texts(entry, with_keys)) for key, entry in entries.items()
            )
        )
    items: Final = _json_array(value)
    return () if items is None else tuple(chain.from_iterable(_texts(item, with_keys) for item in items))


def _guardrailed(value: JsonValue, guardrailed_by_text: Mapping[str, str]) -> JsonValue:
    if isinstance(value, str):
        return guardrailed_by_text.get(value, value)
    entries: Final = _json_object(value)
    if entries is not None:
        return {key: _guardrailed(entry, guardrailed_by_text) for key, entry in entries.items()}
    items: Final = _json_array(value)
    return value if items is None else [_guardrailed(item, guardrailed_by_text) for item in items]


def _content_parts(message: JsonValue) -> tuple[Mapping[str, JsonValue], ...]:
    entries: Final = _json_object(message)
    parts: Final = _json_array(entries.get("content")) if entries is not None else None
    return tuple(part for part in map(_json_object, parts or ()) if part is not None)


def _message_texts(message: JsonValue) -> tuple[str, ...]:
    entries: Final = _json_object(message)
    content: Final = entries.get("content") if entries is not None else None
    if isinstance(content, str):
        return _texts(content, with_keys=False)
    return tuple(
        chain.from_iterable(
            (*_texts(part.get("text"), with_keys=False), *_texts(part.get("data"), with_keys=True))
            for part in _content_parts(message)
        )
    )


def _input_texts(decision_input: JsonValue) -> tuple[str, ...]:
    if isinstance(decision_input, str):
        return _texts(decision_input, with_keys=False)
    return tuple(chain.from_iterable(map(_message_texts, _json_array(decision_input) or ())))


def _guardrailed_part(part: JsonValue, guardrailed_by_text: Mapping[str, str]) -> JsonValue:
    entries: Final = _json_object(part)
    if entries is None:
        return part
    return {
        **entries,
        **{key: _guardrailed(entries[key], guardrailed_by_text) for key in ("text", "data") if key in entries},
    }


def _guardrailed_message(message: JsonValue, guardrailed_by_text: Mapping[str, str]) -> JsonValue:
    entries: Final = _json_object(message)
    if entries is None:
        return message
    content: Final = entries.get("content")
    parts: Final = _json_array(content)
    return {
        **entries,
        "content": (
            _guardrailed(content, guardrailed_by_text)
            if parts is None
            else [_guardrailed_part(part, guardrailed_by_text) for part in parts]
        ),
    }


def _guardrailed_input(decision_input: JsonValue, guardrailed_by_text: Mapping[str, str]) -> JsonValue:
    messages: Final = _json_array(decision_input)
    if messages is None:
        return _guardrailed(decision_input, guardrailed_by_text)
    return [_guardrailed_message(message, guardrailed_by_text) for message in messages]


def _question_texts(question: JsonValue) -> tuple[str, ...]:
    entries: Final = _json_object(question) or {}
    return tuple(
        chain.from_iterable(
            _texts(entries.get(field), with_keys) for field, with_keys in _QUESTION_FIELDS_SCANNED_WITH_KEYS.items()
        )
    )


def _guardrailed_question(question: JsonValue, guardrailed_by_text: Mapping[str, str]) -> JsonValue:
    entries: Final = _json_object(question)
    if entries is None:
        return question
    return {
        **entries,
        **{
            field: _guardrailed(entries[field], guardrailed_by_text)
            for field in _QUESTION_FIELDS_SCANNED_WITH_KEYS
            if field in entries
        },
    }


def _questions(questions: JsonValue) -> tuple[JsonValue, ...]:
    named: Final = _json_object(questions)
    return tuple(named.values()) if named is not None else tuple(_json_array(questions) or ())


def _guardrailed_questions(questions: JsonValue, guardrailed_by_text: Mapping[str, str]) -> JsonValue:
    named: Final = _json_object(questions)
    if named is not None:
        return {name: _guardrailed_question(question, guardrailed_by_text) for name, question in named.items()}
    listed: Final = _json_array(questions)
    if listed is None:
        return questions
    return [_guardrailed_question(question, guardrailed_by_text) for question in listed]


def _image_url(image: JsonValue) -> str | None:
    if isinstance(image, str):
        return image or None
    entries: Final = _json_object(image) or {}
    content_type: Final = entries.get("content_type")
    base64: Final = entries.get("base64")
    return f"data:{content_type};base64,{base64}" if isinstance(content_type, str) and isinstance(base64, str) else None


def _asset_url(asset: JsonValue) -> str | None:
    entries: Final = _json_object(asset) or {}
    image_format: Final = entries.get("format")
    data_base64: Final = entries.get("data_base64")
    if not isinstance(image_format, str) or not isinstance(data_base64, str):
        return None
    return f"data:image/{_IMAGE_SUBTYPE_BY_ASSET_FORMAT.get(image_format, image_format)};base64,{data_base64}"


def _image_urls(decision_input: JsonValue, images: JsonValue, assets: JsonValue) -> tuple[str, ...]:
    message_parts: Final = chain.from_iterable(map(_content_parts, _json_array(decision_input) or ()))
    urls: Final = (
        *map(_image_url, _json_array(images) or ()),
        *map(_asset_url, (_json_object(assets) or {}).values()),
        *(_image_url(part.get("image_url")) for part in message_parts),
    )
    return tuple(url for url in urls if url is not None)


class DecisionsHandler(BaseTranslation):
    async def process_input_messages(
        self,
        data: dict[str, object],  # mutable-ok: BaseTranslation hands over the proxy's request dict
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> Mapping[str, object]:
        state: Final = _json(data.get("state"))
        decision_input: Final = _json(data.get("input"))
        questions: Final = _json(data.get("questions"))
        texts: Final = tuple(
            dict.fromkeys(
                (
                    *_texts(state, with_keys=True),
                    *_input_texts(decision_input),
                    *chain.from_iterable(map(_question_texts, _questions(questions))),
                )
            )
        )
        images: Final = _image_urls(decision_input, _json(data.get("images")), _json(data.get("assets")))
        if not texts and not images:
            return data
        model: Final = data.get("model")
        inputs: Final = GenericGuardrailAPIInputs(texts=list(texts), model=model if isinstance(model, str) else None)
        if images:
            inputs["images"] = list(images)
        returned: Final = (
            await guardrail_to_apply.apply_guardrail(  # pyright: ignore[reportUnknownMemberType]  # CustomGuardrail.apply_guardrail types request_data as a bare dict
                inputs=inputs,
                request_data=data,
                input_type="request",
                logging_obj=litellm_logging_obj,
            )
        ).get("texts", [])
        guardrailed_by_text: Final = MappingProxyType(dict(zip(texts, returned)))
        return {
            **data,
            **({"state": _guardrailed(state, guardrailed_by_text)} if state is not None else {}),
            **(
                {"input": _guardrailed_input(decision_input, guardrailed_by_text)} if decision_input is not None else {}
            ),
            **({"questions": _guardrailed_questions(questions, guardrailed_by_text)} if questions is not None else {}),
        }

    async def process_output_response(
        self,
        response: object,
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
        user_api_key_dict: "UserAPIKeyAuth | None" = None,
        request_data: dict[str, object] | None = None,  # mutable-ok: BaseTranslation hands over the request dict
    ) -> object:
        return response
