from collections.abc import Mapping
from dataclasses import dataclass
from itertools import chain
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import ConfigDict, Field, JsonValue, TypeAdapter, ValidationError
from typing_extensions import assert_never

from litellm.types.decisions import (
    BoxAnswer,
    ChoiceAnswer,
    DecisionAnswer,
    DecisionsResponse,
    DecisionsUsage,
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
    uri: Annotated[str | None, Field(description="An http(s) URL for images. Audio and video need data")] = None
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
    criteria: Annotated[Mapping[str, str], Field(description="Candidate labels mapped to a description of each")]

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
        Field(description="Text, or text, image, audio and video blocks. Text blocks are joined in order"),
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
    answers: Mapping[str, DecisionAnswer]
    usage: GoogleDecisionsUsage | None = None

    model_config = ConfigDict(extra="allow", frozen=True)


@dataclass(frozen=True, slots=True)
class InvalidGoogleDecisionsRequest:
    error: ValidationError | str


_REQUEST_ADAPTER: Final[TypeAdapter[GoogleDecisionsRequestBody]] = TypeAdapter(GoogleDecisionsRequestBody)
_JSON_OBJECT: Final[TypeAdapter[Mapping[str, JsonValue]]] = TypeAdapter(Mapping[str, JsonValue])
_GOOGLE_FIELDS: Final = frozenset({"input", "questions"})
_STATE_SEPARATOR: Final = "\n\n"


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


def _carried(block: GoogleDecisionsText | GoogleDecisionsMedia) -> bool:
    return not isinstance(block, GoogleDecisionsMedia) or block.type not in ("audio", "video") or block.data is not None


def _extra_fields(owner: str, model: LiteLLMPydanticObjectBase) -> tuple[str, ...]:
    return tuple(f"{owner} field `{name}`" for name in model.model_extra or {})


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
                *(("document input",) if any(block.type == "document" for block in blocks) else ()),
                *(f"{block.type} block without `data`" for block in blocks if not _carried(block)),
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
        key: value for key, value in (("content_type", block.mime_type), ("base64", block.data)) if value is not None
    }


def _media_field(
    field: str, kind: Literal["image", "audio", "video"], blocks: tuple[GoogleDecisionsText | GoogleDecisionsMedia, ...]
) -> Mapping[str, JsonValue]:
    entries: Final = [
        _media(block)
        for block in blocks
        if isinstance(block, GoogleDecisionsMedia) and block.type == kind and _carried(block)
    ]
    return {field: entries} if entries else {}


def systemone_request(
    data: Mapping[str, JsonValue], *, drops_params: bool
) -> Mapping[str, JsonValue] | InvalidGoogleDecisionsRequest:
    try:
        body: Final = _REQUEST_ADAPTER.validate_python({key: data[key] for key in _GOOGLE_FIELDS if key in data})
    except ValidationError as error:
        return InvalidGoogleDecisionsRequest(error)
    unsupported: Final = _unsupported(body)
    if unsupported and not drops_params:
        return InvalidGoogleDecisionsRequest(
            f"the proxy cannot send {', '.join(unsupported)} to a decision model. "
            + "Remove them, or set drop_params to drop them"
        )
    blocks: Final = _blocks(body)
    return {
        **{key: value for key, value in data.items() if key not in _GOOGLE_FIELDS},
        "state": _STATE_SEPARATOR.join(block.text for block in blocks if isinstance(block, GoogleDecisionsText)),
        "questions": {name: dict(_systemone_question(question)) for name, question in body.questions.items()},
        **_media_field("images", "image", blocks),
        **_media_field("audio", "audio", blocks),
        **_media_field("videos", "video", blocks),
    }


def _derived_confidence(answer: DecisionAnswer) -> float | None:
    match answer:
        case NoulAnswer():
            return max(answer.noul, 1 - answer.noul)
        case ChoiceAnswer() | ScoreAnswer():
            return max(answer.probabilities.values(), default=None)
        case BoxAnswer():
            return None
        case _:
            assert_never(answer)


def _google_answer(answer: DecisionAnswer) -> Mapping[str, JsonValue]:
    dumped: Final = _JSON_OBJECT.validate_python(answer.model_dump(mode="json"))
    reported: Final = dumped.get("confidence")
    confidence: Final = _derived_confidence(answer) if reported is None else reported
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
        "answers": {name: dict(_google_answer(answer)) for name, answer in response.answers.items()},
        **({} if usage is None else {"usage": dict(_google_usage(usage))}),
    }
