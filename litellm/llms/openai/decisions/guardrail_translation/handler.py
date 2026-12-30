from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException

from litellm.decisions.caller_request import UnmodeledFields, unmodeled_fields
from litellm.decisions.google_format import (
    GOOGLE_REQUEST_KEY,
    GoogleDecisionsCarry,
    google_carry,
    unchanged_google_carry,
)
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.llms.base_llm.guardrail_translation.base_translation import BaseTranslation
from litellm.llms.openai.responses.guardrail_translation.handler import OpenAIResponsesHandler
from litellm.proxy.mcp_server.utils import (
    JSONLeafPath,
    json_string_leaves,
    json_unrewritable_labels,
    with_json_string_leaves,
)
from litellm.types.decisions import QUESTION_OPTION_LIST_FIELDS, decision_input_item_kind
from litellm.types.llms.openai import AllMessageValues, ChatCompletionUserMessage
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

_SCANNED_REQUEST_FIELDS: Final = ("state", "input", "questions")
_QUESTION_STRUCTURE_FIELDS: Final = frozenset(("type", "name"))
_FREE_FORM_PART_FIELDS: Final = ("data", "annotations", "logprobs")
_IMAGE_SUBTYPE_BY_ASSET_FORMAT: Final[Mapping[str, str]] = {"jpg": "jpeg"}
_ITEM_TEXT_FIELDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "function_call": "arguments",
        "function_call_output": "output",
        "custom_tool_call": "input",
        "custom_tool_call_output": "output",
    }
)


def _blocked(reason: str) -> HTTPException:
    return HTTPException(status_code=400, detail={"error": f"Content blocked: {reason}"})


@dataclass(frozen=True, slots=True)
class _Scan:
    leaves: tuple[tuple[JSONLeafPath, str], ...] = ()
    labels: tuple[str, ...] = ()


def _merged(scans: Sequence[_Scan]) -> _Scan:
    return _Scan(
        leaves=tuple(chain.from_iterable(scan.leaves for scan in scans)),
        labels=tuple(chain.from_iterable(scan.labels for scan in scans)),
    )


def _free_form_scan(value: object, path: JSONLeafPath) -> _Scan:
    leaves: Final = json_string_leaves(value, path)
    labels: Final = json_unrewritable_labels(value)
    if leaves is None or labels is None:
        raise _blocked(
            f"decision request field {'.'.join(map(str, path))} is nested too deeply "
            "to be scanned by the configured guardrail"
        )
    return _Scan(leaves=tuple((leaf_path, text) for leaf_path, text in leaves if text), labels=labels)


def _part_scan(part: object, path: JSONLeafPath) -> _Scan:
    entries: Final = as_str_mapping(part) or {}
    field: Final = "refusal" if entries.get("type") == "refusal" else "text"
    text: Final = entries.get(field)
    return _merged(
        (
            _Scan(leaves=(((*path, field), text),)) if isinstance(text, str) and text else _Scan(),
            *(_free_form_scan(entries.get(name), (*path, name)) for name in _FREE_FORM_PART_FIELDS),
        )
    )


def _item_text_field(item: object) -> str:
    return _ITEM_TEXT_FIELDS.get(decision_input_item_kind(item), "content")


def _message_scan(message: object, path: JSONLeafPath) -> _Scan:
    field: Final = _item_text_field(message)
    content: Final = (as_str_mapping(message) or {}).get(field)
    if isinstance(content, str):
        return _Scan(leaves=(((*path, field), content),)) if content else _Scan()
    return _merged(
        tuple(_part_scan(part, (*path, field, index)) for index, part in enumerate(as_object_list(content) or ()))
    )


def _input_scan(decision_input: object) -> _Scan:
    if isinstance(decision_input, str):
        return _Scan(leaves=((("input",), decision_input),)) if decision_input else _Scan()
    return _merged(
        tuple(
            _message_scan(message, ("input", index))
            for index, message in enumerate(as_object_list(decision_input) or ())
        )
    )


def _option_scan(option: object, path: JSONLeafPath) -> _Scan:
    entries: Final = as_str_mapping(option) or {}
    value: Final = entries.get("value")
    return _merged(
        (
            *(_free_form_scan(field, (*path, key)) for key, field in entries.items() if key != "value"),
            _Scan(labels=(value,) if isinstance(value, str) and value else ()),
        )
    )


def _options_scan(options: object, path: JSONLeafPath) -> _Scan:
    return _merged(
        tuple(_option_scan(option, (*path, index)) for index, option in enumerate(as_object_list(options) or ()))
    )


def _is_image_part(part: object) -> bool:
    entries: Final = as_str_mapping(part) or {}
    return entries.get("type", "input_image" if "image_url" in entries else None) == "input_image"


def _instruction_part_scan(part: object, path: JSONLeafPath) -> _Scan:
    return _Scan() if _is_image_part(part) else _free_form_scan(part, path)


def _instructions_scan(instructions: object, path: JSONLeafPath) -> _Scan:
    parts: Final = as_object_list(instructions)
    if parts is None:
        return _free_form_scan(instructions, path)
    return _merged(tuple(_instruction_part_scan(part, (*path, index)) for index, part in enumerate(parts)))


def _question_field_scan(key: str, value: object, path: JSONLeafPath) -> _Scan:
    if key in QUESTION_OPTION_LIST_FIELDS:
        return _options_scan(value, path)
    return _instructions_scan(value, path) if key == "instructions" else _free_form_scan(value, path)


def _question_scan(question: object, path: JSONLeafPath) -> _Scan:
    entries: Final = as_str_mapping(question) or {}
    name: Final = entries.get("name")
    return _merged(
        (
            _Scan(labels=(name,) if isinstance(name, str) and name else ()),
            *(
                _question_field_scan(key, value, (*path, key))
                for key, value in entries.items()
                if key not in _QUESTION_STRUCTURE_FIELDS
            ),
        )
    )


def _questions_scan(questions: object) -> _Scan:
    named: Final = as_str_mapping(questions)
    if named is not None:
        return _merged(
            (
                _Scan(labels=tuple(name for name in named if name)),
                *(_question_scan(question, ("questions", name)) for name, question in named.items()),
            )
        )
    return _merged(
        tuple(
            _question_scan(question, ("questions", index))
            for index, question in enumerate(as_object_list(questions) or ())
        )
    )


def _unmodeled_scan(data: Mapping[str, object], unmodeled: UnmodeledFields | None) -> _Scan:
    if unmodeled is None:
        return _Scan()
    extra_body: Final = as_str_mapping(data.get("extra_body")) or {}
    return _merged(
        (
            *(_free_form_scan(data[name], (name,)) for name in unmodeled.top_level),
            *(_free_form_scan(extra_body[name], ("extra_body", name)) for name in unmodeled.in_extra_body),
        )
    )


def _rewritable_fields(unmodeled: UnmodeledFields | None) -> tuple[str, ...]:
    if unmodeled is None:
        return _SCANNED_REQUEST_FIELDS
    return (
        *_SCANNED_REQUEST_FIELDS,
        *unmodeled.top_level,
        *(("extra_body",) if unmodeled.in_extra_body else ()),
    )


def _google_block_scan(block: object, path: JSONLeafPath) -> _Scan:
    text: Final = (as_str_mapping(block) or {}).get("text")
    return _Scan(leaves=(((*path, "text"), text),)) if isinstance(text, str) and text else _Scan()


def _google_text_scan(value: object, path: JSONLeafPath) -> _Scan:
    if isinstance(value, str):
        return _Scan(leaves=((path, value),)) if value else _Scan()
    blocks: Final = as_object_list(value)
    if blocks is None:
        return _google_block_scan(value, path)
    return _merged(tuple(_google_block_scan(block, (*path, index)) for index, block in enumerate(blocks)))


def _google_question_scan(question: object, path: JSONLeafPath) -> _Scan:
    entries: Final = as_str_mapping(question) or {}
    return _merged(
        (
            _google_text_scan(entries.get("instructions"), (*path, "instructions")),
            _free_form_scan(entries.get("criteria"), (*path, "criteria")),
        )
    )


def _google_scan(carried: GoogleDecisionsCarry) -> _Scan:
    questions: Final = as_str_mapping(carried.body.get("questions")) or {}
    return _merged(
        (
            _google_text_scan(carried.body.get("input"), ("input",)),
            _Scan(labels=tuple(name for name in questions if name)),
            *(_google_question_scan(question, ("questions", name)) for name, question in questions.items()),
        )
    )


def _with_google_request(data: Mapping[str, object], google_request: object) -> Mapping[str, object]:
    rewritten: Final = google_carry(google_request)
    if rewritten is None:
        raise _blocked("the configured guardrail rewrote the request into one that is no longer valid")
    return {**data, **rewritten.systemone_fields, GOOGLE_REQUEST_KEY: dict(rewritten.body)}


def _image_url(image: object) -> str | None:
    if isinstance(image, str):
        return image
    entries: Final = as_str_mapping(image) or {}
    content_type: Final = entries.get("content_type")
    encoded: Final = entries.get("base64")
    return (
        f"data:{content_type};base64,{encoded}" if isinstance(content_type, str) and isinstance(encoded, str) else None
    )


def _asset_url(asset: object) -> str | None:
    entries: Final = as_str_mapping(asset) or {}
    image_format: Final = entries.get("format")
    encoded: Final = entries.get("data_base64")
    if not isinstance(image_format, str) or not isinstance(encoded, str):
        return None
    return f"data:image/{_IMAGE_SUBTYPE_BY_ASSET_FORMAT.get(image_format, image_format)};base64,{encoded}"


def _message_image_urls(message: object) -> tuple[object, ...]:
    parts: Final = as_object_list((as_str_mapping(message) or {}).get(_item_text_field(message))) or ()
    return tuple((as_str_mapping(part) or {}).get("image_url") for part in parts)


def _question_entries(questions: object) -> tuple[object, ...]:
    named: Final = as_str_mapping(questions)
    return tuple(named.values()) if named is not None else tuple(as_object_list(questions) or ())


def _question_image_urls(question: object) -> tuple[object, ...]:
    parts: Final = as_object_list((as_str_mapping(question) or {}).get("instructions")) or ()
    return tuple((as_str_mapping(part) or {}).get("image_url") for part in parts if _is_image_part(part))


def _image_urls(data: Mapping[str, object]) -> tuple[str, ...]:
    urls: Final = (
        *map(_image_url, as_object_list(data.get("images")) or ()),
        *map(_asset_url, (as_str_mapping(data.get("assets")) or {}).values()),
        *chain.from_iterable(map(_message_image_urls, as_object_list(data.get("input")) or ())),
        *chain.from_iterable(map(_question_image_urls, _question_entries(data.get("questions")))),
    )
    return tuple(url for url in urls if isinstance(url, str) and url)


class DecisionsHandler(BaseTranslation):
    def get_structured_messages(
        self,
        data: dict[str, object],  # mutable-ok: BaseTranslation hands over the proxy's request dict
        *,
        keep_tool_errors: bool = False,
    ) -> list[AllMessageValues] | None:  # mutable-ok: BaseTranslation.get_structured_messages returns a list
        if "input" in data:
            return OpenAIResponsesHandler().get_structured_messages(data, keep_tool_errors=keep_tool_errors)
        if not data.get("questions"):
            return None
        state_texts: Final = [text for _, text in json_string_leaves(data.get("state"), ("state",)) or () if text]
        if not state_texts:
            return None
        return [ChatCompletionUserMessage(role="user", content="\n".join(state_texts))]

    async def process_input_messages(
        self,
        data: dict[str, object],  # mutable-ok: BaseTranslation hands over the proxy's request dict
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> Mapping[str, object]:
        carried: Final = unchanged_google_carry(data)
        unmodeled: Final = unmodeled_fields(data)
        scan: Final = (
            _google_scan(carried)
            if carried is not None
            else _merged(
                (
                    _free_form_scan(data.get("state"), ("state",)),
                    _input_scan(data.get("input")),
                    _questions_scan(data.get("questions")),
                    _unmodeled_scan(data, unmodeled),
                )
            )
        )
        images: Final = _image_urls(data)
        originals: Final = (*(text for _, text in scan.leaves), *scan.labels)
        if not originals and not images:
            return data
        model: Final = data.get("model")
        model_name: Final = model if isinstance(model, str) else None
        inputs: Final = (
            GenericGuardrailAPIInputs(texts=list(originals), model=model_name, images=list(images))
            if images
            else GenericGuardrailAPIInputs(texts=list(originals), model=model_name)
        )
        guardrailed: Final = await guardrail_to_apply.apply_guardrail(  # pyright: ignore[reportUnknownMemberType]  # CustomGuardrail.apply_guardrail types request_data as a bare dict
            inputs=inputs,
            request_data=data,
            input_type="request",
            logging_obj=litellm_logging_obj,
        )
        returned_images: Final = guardrailed.get("images")
        if returned_images is not None and tuple(returned_images) != images:
            raise _blocked("the configured guardrail rewrote an image, which a decision request cannot carry back")
        masked: Final = guardrailed.get("texts")
        if masked is None:
            return data
        if len(masked) != len(originals):
            raise _blocked(
                f"guardrail returned {len(masked)} texts for {len(originals)} decision request texts, "
                "so the redaction cannot be mapped back"
            )
        if tuple(masked[len(scan.leaves) :]) != scan.labels:
            raise _blocked(
                "decision request matched a masking rule on a non-rewritable field "
                "(a JSON key, a number, a question name, or a choice value), which cannot be redacted "
                "without changing the answer contract"
            )
        replacements: Final = {path: text for (path, original), text in zip(scan.leaves, masked) if text != original}
        if not replacements:
            return data
        if carried is not None:
            return _with_google_request(data, with_json_string_leaves(carried.body, replacements))
        scanned_fields: Final = {field: data[field] for field in _rewritable_fields(unmodeled) if field in data}
        return {**data, **(as_str_mapping(with_json_string_leaves(scanned_fields, replacements)) or {})}

    async def process_output_response(
        self,
        response: object,
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
        user_api_key_dict: "UserAPIKeyAuth | None" = None,
        request_data: dict[str, object] | None = None,  # mutable-ok: BaseTranslation hands over the request dict
    ) -> object:
        return response
