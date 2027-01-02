import base64
import re
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import chain
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import ConfigDict, Field, JsonValue, TypeAdapter, ValidationError
from typing_extensions import assert_never

from litellm.constants import GOOGLE_DECISIONS_REQUEST_KWARG
from litellm.litellm_core_utils.token_counter import get_image_type
from litellm.types.decisions import (
    BoxAnswer,
    ChoiceAnswer,
    DecisionAnswer,
    DecisionsResponse,
    DecisionsUsage,
    MultiChoiceAnswer,
    NoulAnswer,
    ScoreAnswer,
)
from litellm.types.llms.base import LiteLLMPydanticObjectBase


class GoogleDecisionsText(LiteLLMPydanticObjectBase):
    type: Literal["text"]
    text: str

    model_config = ConfigDict(extra="allow", frozen=True)


class GoogleDecisionsMedia(LiteLLMPydanticObjectBase):
    type: Literal["image", "audio", "video", "document"]
    data: Annotated[str | None, Field(description="Base64-encoded bytes")] = None
    uri: Annotated[
        str | None, Field(description="A URL. Other providers than Gemini take it for images and documents only")
    ] = None
    mime_type: str | None = None

    model_config = ConfigDict(extra="allow", frozen=True)


GoogleDecisionsBlock: TypeAlias = Annotated[GoogleDecisionsText | GoogleDecisionsMedia, Field(discriminator="type")]
GoogleDecisionsInstructions: TypeAlias = str | GoogleDecisionsText | tuple[GoogleDecisionsText, ...]


class GoogleNoulCriteria(LiteLLMPydanticObjectBase):
    true_description: str | None = None
    false_description: str | None = None

    model_config = ConfigDict(extra="allow", frozen=True)


class GoogleNoulQuestion(LiteLLMPydanticObjectBase):
    type: Literal["noul"]
    instructions: GoogleDecisionsInstructions | None = None
    criteria: GoogleNoulCriteria | None = None

    model_config = ConfigDict(extra="allow", frozen=True)


class GoogleChoiceQuestion(LiteLLMPydanticObjectBase):
    type: Literal["choice"]
    instructions: GoogleDecisionsInstructions | None = None
    criteria: Annotated[
        Mapping[str, str | None], Field(description="Candidate labels mapped to an optional description of each")
    ]

    model_config = ConfigDict(extra="allow", frozen=True)


class GoogleScoreQuestion(LiteLLMPydanticObjectBase):
    type: Literal["score"]
    instructions: GoogleDecisionsInstructions | None = None
    criteria: Annotated[tuple[str, ...], Field(description="Scale levels from lowest to highest")]

    model_config = ConfigDict(extra="allow", frozen=True)


GoogleDecisionsQuestion: TypeAlias = Annotated[
    GoogleNoulQuestion | GoogleChoiceQuestion | GoogleScoreQuestion, Field(discriminator="type")
]


class GoogleDecisionsRequestBody(LiteLLMPydanticObjectBase):
    input: Annotated[
        str | GoogleDecisionsBlock | tuple[GoogleDecisionsBlock, ...],
        Field(
            description=(
                "Text, or text, image, audio, video and document blocks. Gemini models get the blocks as sent unless "
                "the proxy refuses one, other providers get the text blocks joined in order"
            )
        ),
    ]
    questions: Annotated[
        Mapping[str, GoogleDecisionsQuestion],
        Field(description="Named noul, choice and score questions. Each key becomes a key in the answers"),
    ]

    model_config = ConfigDict(extra="allow", frozen=True)


class GoogleDecisionsRequest(GoogleDecisionsRequestBody):
    model: Annotated[str, Field(description="A decision model from the proxy model_list")]


class GoogleDecisionsUsage(LiteLLMPydanticObjectBase):
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int

    model_config = ConfigDict(extra="allow", frozen=True)


class GoogleDecisionsResponse(LiteLLMPydanticObjectBase):
    answers: Mapping[str, DecisionAnswer] | None = None
    usage: GoogleDecisionsUsage | None = None

    model_config = ConfigDict(extra="allow", frozen=True)


@dataclass(frozen=True, slots=True)
class InvalidGoogleDecisionsRequest:
    error: ValidationError | str


GoogleClip: TypeAlias = Literal["audio", "video"]


@dataclass(frozen=True, slots=True)
class GoogleDecisionsCarry:
    body: Mapping[str, JsonValue]
    systemone_fields: Mapping[str, JsonValue]
    unsupported: tuple[str, ...]
    unscreened: tuple[str, ...]
    as_sent_clips: frozenset[GoogleClip]
    blocks: tuple[GoogleDecisionsText | GoogleDecisionsMedia, ...]


GOOGLE_REQUEST_KEY: Final = GOOGLE_DECISIONS_REQUEST_KWARG
_REQUEST_ADAPTER: Final[TypeAdapter[GoogleDecisionsRequestBody]] = TypeAdapter(GoogleDecisionsRequestBody)
_JSON_OBJECT: Final[TypeAdapter[Mapping[str, JsonValue]]] = TypeAdapter(Mapping[str, JsonValue])
_GOOGLE_FIELDS: Final = frozenset({"input", "questions"})
_SYSTEMONE_MEDIA_FIELDS: Final = ("images", "audio", "videos", "documents")
_NOT_FORWARDED_FIELDS: Final = _GOOGLE_FIELDS | {"state", "assets", *_SYSTEMONE_MEDIA_FIELDS, GOOGLE_REQUEST_KEY}
_STATE_SEPARATOR: Final = "\n\n"
_HTTP_URL: Final = re.compile(r"(?i)https?://\S+")
_TYPE_SCAN_CHARS: Final = 4096
_URL_SAFE_TO_STANDARD_BASE64: Final = str.maketrans("-_", "+/")


def _blocks(body: GoogleDecisionsRequestBody) -> tuple[GoogleDecisionsText | GoogleDecisionsMedia, ...]:
    match body.input:
        case str():
            return (GoogleDecisionsText(type="text", text=body.input),)
        case tuple():
            return body.input
        case GoogleDecisionsText() | GoogleDecisionsMedia():
            return (body.input,)
        case _:
            assert_never(body.input)


def _instruction_blocks(instructions: GoogleDecisionsInstructions | None) -> tuple[GoogleDecisionsText, ...]:
    match instructions:
        case None | str():
            return ()
        case tuple():
            return instructions
        case GoogleDecisionsText():
            return (instructions,)
        case _:
            assert_never(instructions)


def _mime_type(block: GoogleDecisionsMedia) -> str | None:
    if block.mime_type is not None or block.type != "image" or block.data is None:
        return block.mime_type
    prefix: Final = "".join(block.data[:_TYPE_SCAN_CHARS].lstrip()[:256].split())[:64]
    try:
        head: Final = base64.b64decode(prefix[: len(prefix) - len(prefix) % 4].translate(_URL_SAFE_TO_STANDARD_BASE64))
    except ValueError:
        return None
    detected: Final = get_image_type(head) or _bmp_or_tiff(head)
    return None if detected is None else f"image/{detected}"


def _bmp_or_tiff(head: bytes) -> str | None:
    if head.startswith(b"BM") and head[6:10] == bytes(4):
        return "bmp"
    return "tiff" if head.startswith((b"II*\x00", b"MM\x00*")) else None


def _untranslatable(block: GoogleDecisionsText | GoogleDecisionsMedia) -> str | None:
    if not isinstance(block, GoogleDecisionsMedia):
        return None
    if block.type == "document":
        return "document block `uri` that is not an http(s) URL" if _has_non_http_uri(block) else None
    if block.data is None:
        return None if block.type == "image" and block.uri is not None else f"{block.type} block without `data`"
    return None if _mime_type(block) is not None else f"{block.type} block without `mime_type`"


def _carried(block: GoogleDecisionsText | GoogleDecisionsMedia) -> bool:
    return _untranslatable(block) is None


def _has_non_http_uri(block: GoogleDecisionsText | GoogleDecisionsMedia) -> bool:
    return isinstance(block, GoogleDecisionsMedia) and block.uri is not None and not _HTTP_URL.fullmatch(block.uri)


def _unscreened(block: GoogleDecisionsText | GoogleDecisionsMedia) -> str | None:
    if not isinstance(block, GoogleDecisionsMedia):
        return None
    if _has_non_http_uri(block):
        return f"{block.type} block `uri` that is not an http(s) URL"
    return _untranslatable(block) if block.type == "image" and block.data is not None else None


def _unscreened_blocks(blocks: tuple[GoogleDecisionsText | GoogleDecisionsMedia, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(reason for reason in map(_unscreened, blocks) if reason is not None))


def _as_sent_clip(block: GoogleDecisionsText | GoogleDecisionsMedia) -> GoogleClip | None:
    if not isinstance(block, GoogleDecisionsMedia) or _carried(block) or _has_non_http_uri(block):
        return None
    match block.type:
        case "audio" | "video":
            return block.type
        case "image" | "document":
            return None
        case _:
            assert_never(block.type)


def _dropped(block: GoogleDecisionsText | GoogleDecisionsMedia, clips: frozenset[GoogleClip]) -> bool:
    return _unscreened(block) is not None or _as_sent_clip(block) in clips


def _input_without(
    sent: JsonValue, blocks: tuple[GoogleDecisionsText | GoogleDecisionsMedia, ...], clips: frozenset[GoogleClip]
) -> JsonValue:
    if isinstance(sent, list):
        return [entry for entry, block in zip(sent, blocks, strict=True) if not _dropped(block, clips)]
    return [] if any(_dropped(block, clips) for block in blocks) else sent


def google_body_without(carried: GoogleDecisionsCarry, clips: frozenset[GoogleClip]) -> Mapping[str, JsonValue]:
    return {**carried.body, "input": _input_without(carried.body["input"], carried.blocks, clips)}


def _extra_fields(owner: str, model: LiteLLMPydanticObjectBase) -> tuple[str, ...]:
    extra: Final = _JSON_OBJECT.validate_python(model.model_extra or {})
    return tuple(f"{owner} field `{name}`" for name, value in extra.items() if value not in (None, [], {}))


def _unsupported(body: GoogleDecisionsRequestBody) -> tuple[str, ...]:
    blocks: Final = _blocks(body)
    instruction_blocks: Final = tuple(
        chain.from_iterable(_instruction_blocks(question.instructions) for question in body.questions.values())
    )
    noul_criteria: Final = tuple(
        question.criteria
        for question in body.questions.values()
        if isinstance(question, GoogleNoulQuestion) and question.criteria is not None
    )
    return tuple(
        dict.fromkeys(
            (
                *(missing for missing in map(_untranslatable, blocks) if missing is not None),
                *chain.from_iterable(_extra_fields(f"{block.type} block", block) for block in blocks),
                *chain.from_iterable(_extra_fields("text block", block) for block in instruction_blocks),
                *chain.from_iterable(_extra_fields("question", question) for question in body.questions.values()),
                *chain.from_iterable(_extra_fields("noul criteria", criteria) for criteria in noul_criteria),
            )
        )
    )


def _text(instructions: GoogleDecisionsInstructions) -> str:
    if isinstance(instructions, str):
        return instructions
    return _STATE_SEPARATOR.join(block.text for block in _instruction_blocks(instructions))


def _noul_criteria(criteria: GoogleNoulCriteria | None) -> Mapping[str, JsonValue]:
    if criteria is None:
        return {}
    described: Final = tuple(
        (side, description)
        for side, description in (("true", criteria.true_description), ("false", criteria.false_description))
        if description is not None
    )
    return {"criteria": {side: description for side, description in described}} if described else {}


def _criteria(question: GoogleDecisionsQuestion) -> Mapping[str, JsonValue]:
    match question:
        case GoogleNoulQuestion():
            return _noul_criteria(question.criteria)
        case GoogleChoiceQuestion():
            return {"criteria": {label: description for label, description in question.criteria.items()}}
        case GoogleScoreQuestion():
            return {"criteria": [level for level in question.criteria]}
        case _:
            assert_never(question)


def _systemone_question(question: GoogleDecisionsQuestion) -> Mapping[str, JsonValue]:
    return {
        "type": question.type,
        **({} if question.instructions is None else {"instructions": _text(question.instructions)}),
        **_criteria(question),
    }


def _media(block: GoogleDecisionsMedia) -> JsonValue:
    if block.data is None and block.uri is not None:
        return block.uri
    return {
        key: value for key, value in (("content_type", _mime_type(block)), ("base64", block.data)) if value is not None
    }


def _media_field(
    field: str,
    kind: Literal["image", "audio", "video", "document"],
    blocks: tuple[GoogleDecisionsText | GoogleDecisionsMedia, ...],
) -> Mapping[str, JsonValue]:
    entries: Final = [
        _media(block)
        for block in blocks
        if isinstance(block, GoogleDecisionsMedia) and block.type == kind and _carried(block)
    ]
    return {field: entries} if entries else {}


def _systemone_fields(body: GoogleDecisionsRequestBody) -> Mapping[str, JsonValue]:
    blocks: Final = _blocks(body)
    return {
        "state": _STATE_SEPARATOR.join(block.text for block in blocks if isinstance(block, GoogleDecisionsText)),
        "questions": {name: dict(_systemone_question(question)) for name, question in body.questions.items()},
        **_media_field("images", "image", blocks),
        **_media_field("audio", "audio", blocks),
        **_media_field("videos", "video", blocks),
        **_media_field("documents", "document", blocks),
    }


def _google_fields(data: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    return {key: data[key] for key in _GOOGLE_FIELDS if key in data}


def systemone_request(data: Mapping[str, JsonValue]) -> Mapping[str, JsonValue] | InvalidGoogleDecisionsRequest:
    google: Final = _google_fields(data)
    try:
        body: Final = _REQUEST_ADAPTER.validate_python(google)
    except ValidationError as error:
        return InvalidGoogleDecisionsRequest(error)
    return {
        **{key: value for key, value in data.items() if key not in _NOT_FORWARDED_FIELDS},
        **_systemone_fields(body),
        GOOGLE_REQUEST_KEY: dict(google),
    }


def google_carry(value: object) -> GoogleDecisionsCarry | None:
    try:
        google: Final = _google_fields(_JSON_OBJECT.validate_python(value))
        body: Final = _REQUEST_ADAPTER.validate_python(google)
    except ValidationError:
        return None
    blocks: Final = _blocks(body)
    return GoogleDecisionsCarry(
        body=google,
        systemone_fields=_systemone_fields(body),
        unsupported=_unsupported(body),
        unscreened=_unscreened_blocks(blocks),
        as_sent_clips=frozenset(clip for clip in map(_as_sent_clip, blocks) if clip is not None),
        blocks=blocks,
    )


def google_as_sent_clips(value: object) -> frozenset[GoogleClip]:
    carried: Final = google_carry(value)
    return frozenset() if carried is None else carried.as_sent_clips


def unchanged_google_carry(data: Mapping[str, object]) -> GoogleDecisionsCarry | None:
    carried: Final = google_carry(data.get(GOOGLE_REQUEST_KEY))
    if carried is None:
        return None
    current: Final = {
        "state": data.get("state"),
        "questions": data.get("questions"),
        **{name: data[name] for name in _SYSTEMONE_MEDIA_FIELDS if data.get(name)},
    }
    return carried if current == carried.systemone_fields else None


def _score_confidence(answer: ScoreAnswer) -> float | None:
    levels: Final = tuple(chain(answer.probabilities, answer.legend))
    if not all(level.isdecimal() for level in levels):
        return None
    top_level: Final = max((int(level) for level in levels), default=0)
    if top_level == 0 or not answer.probabilities:
        return None
    spread: Final = sum(
        probability * abs(int(level) - answer.score) for level, probability in answer.probabilities.items()
    )
    return 1 - 2 * spread / top_level


def _derived_confidence(answer: DecisionAnswer) -> float | None:
    match answer:
        case NoulAnswer():
            return max(answer.noul, 1 - answer.noul)
        case ChoiceAnswer():
            return max(answer.probabilities.values(), default=None)
        case ScoreAnswer():
            return _score_confidence(answer)
        case BoxAnswer() | MultiChoiceAnswer():
            return None
        case _:
            assert_never(answer)


def _confidence(answer: DecisionAnswer, reported: JsonValue) -> JsonValue:
    if isinstance(answer, ChoiceAnswer) and answer.choice in answer.probabilities:
        return answer.probabilities[answer.choice]
    return _derived_confidence(answer) if reported is None else reported


def _google_answer(answer: DecisionAnswer) -> Mapping[str, JsonValue]:
    dumped: Final = _JSON_OBJECT.validate_python(answer.model_dump(mode="json"))
    reported: Final = dumped.get("confidence")
    confidence: Final = _confidence(answer, reported)
    return {
        **{key: value for key, value in dumped.items() if key != "confidence"},
        **({} if confidence is None else {"confidence": confidence}),
    }


def _google_usage(usage: DecisionsUsage) -> Mapping[str, JsonValue]:
    reported: Final = _JSON_OBJECT.validate_python(
        usage.model_dump(mode="json", exclude={"input_tokens", "output_tokens"})
    )
    total_tokens: Final = reported.get("total_tokens")
    return {
        **reported,
        "total_input_tokens": usage.input_tokens,
        "total_output_tokens": usage.output_tokens,
        "total_tokens": total_tokens if isinstance(total_tokens, int) else usage.input_tokens + usage.output_tokens,
    }


def google_response(response: DecisionsResponse) -> Mapping[str, JsonValue]:
    usage: Final = response.usage
    return {
        **_JSON_OBJECT.validate_python(response.model_dump(mode="json", exclude={"model", "answers", "usage"})),
        **(
            {"answers": {name: dict(_google_answer(answer)) for name, answer in response.answers.items()}}
            if response.answers
            else {}
        ),
        **({} if usage is None else {"usage": dict(_google_usage(usage))}),
    }
