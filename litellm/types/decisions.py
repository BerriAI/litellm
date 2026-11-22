from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import (
    AfterValidator,
    ConfigDict,
    Discriminator,
    Field,
    PrivateAttr,
    Tag,
    TypeAdapter,
    field_validator,
    model_validator,
    with_config,
)
from typing_extensions import ReadOnly, Required, TypedDict

from litellm.types.llms.base import LiteLLMPydanticObjectBase

DecisionsJSON: TypeAlias = str | Mapping[str, object] | Sequence[object]
NoulCriteria: TypeAlias = Mapping[Literal["true", "false"], DecisionsJSON | None]
MAX_DECISION_QUESTIONS: Final = 128
MAX_ASSET_REFERENCE_BYTES: Final = 1024


class NoulQuestion(LiteLLMPydanticObjectBase):
    type: Literal["noul"]
    instructions: Annotated[DecisionsJSON | None, Field(description="The yes/no question to ask about the state")] = (
        None
    )
    criteria: Annotated[
        NoulCriteria | None,
        Field(description="Optional descriptions of what makes the answer true and what makes it false"),
    ] = None

    model_config = ConfigDict(extra="allow", frozen=True)

    @model_validator(mode="after")
    def require_instructions_or_criteria(self) -> "NoulQuestion":
        if self.instructions is None and self.criteria is None:
            raise ValueError("A noul question requires instructions or criteria")
        return self


class ChoiceQuestion(LiteLLMPydanticObjectBase):
    type: Literal["choice"]
    instructions: Annotated[DecisionsJSON | None, Field(description="The question to ask about the state")] = None
    criteria: Annotated[
        Mapping[str, DecisionsJSON | None],
        Field(min_length=1, max_length=255, description="Candidate labels mapped to an optional description of each"),
    ]

    model_config = ConfigDict(extra="allow", frozen=True)


class ScoreQuestion(LiteLLMPydanticObjectBase):
    type: Literal["score"]
    instructions: Annotated[DecisionsJSON | None, Field(description="The question to ask about the state")] = None
    criteria: Annotated[
        Sequence[DecisionsJSON],
        Field(
            min_length=1, max_length=10, description="Scale levels from lowest to highest. The score is a level index"
        ),
    ]

    model_config = ConfigDict(extra="allow", frozen=True)


class BoxQuestion(LiteLLMPydanticObjectBase):
    type: Literal["box"]
    instructions: Annotated[
        DecisionsJSON, Field(description="What to find, and in which image, such as 'the coffee mug in `photo`'")
    ]

    model_config = ConfigDict(extra="allow", frozen=True)


DecisionQuestion: TypeAlias = Annotated[
    NoulQuestion | ChoiceQuestion | ScoreQuestion | BoxQuestion,
    Field(discriminator="type"),
]

DecisionQuestionMap: TypeAlias = Annotated[
    Mapping[Annotated[str, Field(min_length=1)], DecisionQuestion],
    Field(min_length=1),
]


class DecisionsBase64Image(LiteLLMPydanticObjectBase):
    content_type: Annotated[str, Field(pattern=r"^image/\S+$", description="An image/* media type, such as image/png")]
    base64: Annotated[str, Field(min_length=1, description="Base64-encoded image bytes")]

    model_config = ConfigDict(extra="forbid", frozen=True)


DecisionsImage: TypeAlias = (
    Annotated[
        str, Field(pattern=r"^(?i:data:image/[^;,\s]+(?:;[^;,\s]+)*;base64,[A-Za-z0-9+/_-]+={0,2}|https?://\S+)$")
    ]
    | DecisionsBase64Image
)


class DecisionsAsset(LiteLLMPydanticObjectBase):
    type: Literal["image"] | None = None
    format: Annotated[Literal["png", "jpg", "jpeg"], Field(description="The image's format, in lowercase")]
    data_base64: Annotated[
        str, Field(pattern=r"^[A-Za-z0-9+/]+={0,2}$", description="Base64-encoded image bytes, no data: prefix")
    ]

    model_config = ConfigDict(extra="forbid", frozen=True)


def _fits_reference_limit(reference: str) -> str:
    if len(reference.encode()) > MAX_ASSET_REFERENCE_BYTES:
        raise ValueError(f"an asset reference can be at most {MAX_ASSET_REFERENCE_BYTES} bytes of UTF-8")
    return reference


DecisionsAssetReference: TypeAlias = Annotated[str, Field(pattern=r"\S"), AfterValidator(_fits_reference_limit)]
DecisionsAssets: TypeAlias = Mapping[DecisionsAssetReference, DecisionsAsset]


class DecisionsBase64Audio(LiteLLMPydanticObjectBase):
    content_type: Annotated[str, Field(pattern=r"^audio/\S+$", description="An audio/* media type, such as audio/wav")]
    base64: Annotated[str, Field(min_length=1, description="Base64-encoded audio bytes")]

    model_config = ConfigDict(extra="forbid", frozen=True)


class DecisionsBase64Video(LiteLLMPydanticObjectBase):
    content_type: Annotated[str, Field(pattern=r"^video/\S+$", description="A video/* media type, such as video/mp4")]
    base64: Annotated[str, Field(min_length=1, description="Base64-encoded video bytes")]

    model_config = ConfigDict(extra="forbid", frozen=True)


DecisionsAudio: TypeAlias = Annotated[str, Field(pattern=r"^data:audio/[^;,\s]+;base64,.+$")] | DecisionsBase64Audio
DecisionsVideo: TypeAlias = Annotated[str, Field(pattern=r"^data:video/[^;,\s]+;base64,.+$")] | DecisionsBase64Video


class DecisionsMediaBody(LiteLLMPydanticObjectBase):
    audio: Annotated[
        tuple[DecisionsAudio, ...],
        Field(
            max_length=4,
            description="Clef-omni only. Up to 4 embedded audio clips, each a base64 data URL or {content_type, base64}",
        ),
    ] = ()
    videos: Annotated[
        tuple[DecisionsVideo, ...],
        Field(
            max_length=2,
            description="Clef-omni only. Up to 2 embedded videos, each a base64 data URL or {content_type, base64}",
        ),
    ] = ()

    model_config = ConfigDict(extra="allow", frozen=True)

    @field_validator("audio", "videos", mode="before")
    @classmethod
    def _null_means_no_clips(cls, value: object) -> object:
        return () if value is None else value


class DecisionsRequestBody(DecisionsMediaBody):
    state: Annotated[
        DecisionsJSON,
        Field(description="The thing being judged, such as a support ticket, a document or a chat transcript"),
    ]
    questions: Annotated[
        DecisionQuestionMap,
        Field(description="Named noul, choice and score questions. Each key becomes a key in the answers"),
    ]
    images: Annotated[
        Sequence[DecisionsImage] | None,
        Field(description="Images as data URLs or content_type plus base64, for providers that look at images"),
    ] = None
    assets: Annotated[
        DecisionsAssets | None,
        Field(
            description=(
                "TypeSafe only. Images keyed by a reference string. Write the reference in state, instructions "
                "or criteria where the image belongs"
            )
        ),
    ] = None

    model_config = ConfigDict(extra="allow", frozen=True)


class DecisionsRequest(DecisionsRequestBody):
    model: Annotated[str, Field(description="A decision model from the proxy model_list")]


@with_config(ConfigDict(extra="allow"))
class DecisionsCallParams(TypedDict, total=False):
    model: Required[ReadOnly[str]]
    state: Required[ReadOnly[DecisionsJSON]]
    questions: Required[ReadOnly[DecisionQuestionMap]]
    images: ReadOnly[Sequence[DecisionsImage] | None]
    assets: ReadOnly[DecisionsAssets | None]
    audio: ReadOnly[Sequence[DecisionsAudio]]
    videos: ReadOnly[Sequence[DecisionsVideo]]
    api_key: ReadOnly[str | None]
    api_base: ReadOnly[str | None]
    timeout: ReadOnly[float | None]
    custom_llm_provider: ReadOnly[str | None]
    extra_headers: ReadOnly[Mapping[str, str] | None]


class NoulAnswer(LiteLLMPydanticObjectBase):
    type: Literal["noul"]
    noul: float

    model_config = ConfigDict(extra="allow", frozen=True)


class ChoiceAnswer(LiteLLMPydanticObjectBase):
    type: Literal["choice"]
    choice: str
    confidence: float | None = None
    probabilities: Mapping[str, float]

    model_config = ConfigDict(extra="allow", frozen=True)


class ScoreAnswer(LiteLLMPydanticObjectBase):
    type: Literal["score"]
    score: float
    confidence: float | None = None
    legend: Mapping[str, DecisionsJSON]
    probabilities: Mapping[str, float]

    model_config = ConfigDict(extra="allow", frozen=True)


class DecisionsBox(LiteLLMPydanticObjectBase):
    top: float
    bottom: float
    left: float
    right: float

    model_config = ConfigDict(extra="allow", frozen=True)


class BoxAnswer(LiteLLMPydanticObjectBase):
    type: Literal["box"]
    box: DecisionsBox
    confidence: float | None

    model_config = ConfigDict(extra="allow", frozen=True)


DecisionAnswer: TypeAlias = Annotated[
    NoulAnswer | ChoiceAnswer | ScoreAnswer | BoxAnswer,
    Field(discriminator="type"),
]


class DecisionsUsage(LiteLLMPydanticObjectBase):
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: Annotated[int, Field(exclude=True)] = 0
    cache_write_tokens: Annotated[int, Field(exclude=True)] = 0

    model_config = ConfigDict(extra="allow", frozen=True)


class _HiddenParamsResponse(LiteLLMPydanticObjectBase):
    _hidden_params: dict[str, object] = PrivateAttr(default_factory=dict)

    @property
    def hidden_params(self) -> dict[str, object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    def set_hidden_params(self, params: Mapping[str, object]) -> None:
        self._hidden_params.update(params)


class DecisionsResponse(_HiddenParamsResponse):
    model: str | None = None
    answers: Mapping[str, DecisionAnswer]
    usage: DecisionsUsage | None = None

    model_config = ConfigDict(extra="allow", frozen=True)


class OpenAIDecisionPromptCacheBreakpoint(LiteLLMPydanticObjectBase):
    mode: Literal["explicit"]
    ttl: str | None = None

    model_config = ConfigDict(extra="allow", frozen=True)


class OpenAIDecisionPromptCacheOptions(LiteLLMPydanticObjectBase):
    mode: str | None = None
    ttl: str | None = None

    model_config = ConfigDict(extra="allow", frozen=True)


class OpenAIDecisionPromptCacheOptionsFields(TypedDict, total=False):
    mode: ReadOnly[Literal["implicit", "explicit"]]
    ttl: ReadOnly[Literal["30m", "12h"]]


class OpenAIDecisionInputText(LiteLLMPydanticObjectBase):
    type: Literal["input_text"]
    text: str
    prompt_cache_breakpoint: OpenAIDecisionPromptCacheBreakpoint | None = None

    model_config = ConfigDict(extra="forbid", frozen=True)


class OpenAIDecisionInputImage(LiteLLMPydanticObjectBase):
    type: Literal["input_image"]
    image_url: str
    detail: str | None = None
    prompt_cache_breakpoint: OpenAIDecisionPromptCacheBreakpoint | None = None

    model_config = ConfigDict(extra="forbid", frozen=True)


class OpenAIDecisionInputJSON(LiteLLMPydanticObjectBase):
    type: Literal["input_json"]
    data: Mapping[str, object] | Sequence[Mapping[str, object]]

    model_config = ConfigDict(extra="forbid", frozen=True)


OpenAIDecisionContentPart: TypeAlias = Annotated[
    OpenAIDecisionInputText | OpenAIDecisionInputImage | OpenAIDecisionInputJSON,
    Field(discriminator="type"),
]


class OpenAIDecisionInputMessage(LiteLLMPydanticObjectBase):
    role: Literal["user", "developer", "system"] = "user"
    type: Literal["message"] = "message"
    content: str | Sequence[OpenAIDecisionContentPart]

    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def _developer_and_system_are_text(self) -> "OpenAIDecisionInputMessage":
        if self.role == "user" or isinstance(self.content, str):
            return self
        if any(not isinstance(part, OpenAIDecisionInputText) for part in self.content):
            raise ValueError(f"{self.role} messages only accept input text")
        return self


class OpenAIDecisionOutputText(LiteLLMPydanticObjectBase):
    type: Literal["output_text"]
    text: str

    model_config = ConfigDict(extra="forbid", frozen=True)


class OpenAIDecisionRefusalPart(LiteLLMPydanticObjectBase):
    type: Literal["refusal"]
    refusal: str

    model_config = ConfigDict(extra="forbid", frozen=True)


OpenAIDecisionAssistantPart: TypeAlias = Annotated[
    OpenAIDecisionOutputText | OpenAIDecisionRefusalPart,
    Field(discriminator="type"),
]
OpenAIDecisionToolOutputPart: TypeAlias = Annotated[
    OpenAIDecisionInputText | OpenAIDecisionInputImage,
    Field(discriminator="type"),
]
OpenAIDecisionItemStatus: TypeAlias = Literal["in_progress", "completed", "incomplete"]


class OpenAIDecisionAssistantMessage(LiteLLMPydanticObjectBase):
    role: Literal["assistant"]
    type: Literal["message"] = "message"
    content: str | Sequence[OpenAIDecisionAssistantPart]
    phase: Literal["commentary", "final_answer"] | None = None

    model_config = ConfigDict(extra="forbid", frozen=True)


class OpenAIDecisionFunctionCall(LiteLLMPydanticObjectBase):
    type: Literal["function_call"]
    call_id: str
    name: str
    arguments: str
    id: str | None = None
    namespace: str | None = None
    status: OpenAIDecisionItemStatus | None = None

    model_config = ConfigDict(extra="forbid", frozen=True)


class OpenAIDecisionFunctionCallOutput(LiteLLMPydanticObjectBase):
    type: Literal["function_call_output"]
    call_id: str
    output: str | Sequence[OpenAIDecisionToolOutputPart]
    id: str | None = None
    status: OpenAIDecisionItemStatus | None = None

    model_config = ConfigDict(extra="forbid", frozen=True)


class OpenAIDecisionCustomToolCall(LiteLLMPydanticObjectBase):
    type: Literal["custom_tool_call"]
    call_id: str
    name: str
    input: str
    id: str | None = None
    namespace: str | None = None
    status: OpenAIDecisionItemStatus | None = None

    model_config = ConfigDict(extra="forbid", frozen=True)


class OpenAIDecisionCustomToolCallOutput(LiteLLMPydanticObjectBase):
    type: Literal["custom_tool_call_output"]
    call_id: str
    output: str | Sequence[OpenAIDecisionToolOutputPart]
    id: str | None = None
    status: OpenAIDecisionItemStatus | None = None

    model_config = ConfigDict(extra="forbid", frozen=True)


OpenAIDecisionConversationItem: TypeAlias = (
    OpenAIDecisionAssistantMessage
    | OpenAIDecisionFunctionCall
    | OpenAIDecisionFunctionCallOutput
    | OpenAIDecisionCustomToolCall
    | OpenAIDecisionCustomToolCallOutput
)


def decision_input_item_kind(item: object) -> str:
    match item:
        case {"type": "function_call"} | OpenAIDecisionFunctionCall():
            return "function_call"
        case {"type": "function_call_output"} | OpenAIDecisionFunctionCallOutput():
            return "function_call_output"
        case {"type": "custom_tool_call"} | OpenAIDecisionCustomToolCall():
            return "custom_tool_call"
        case {"type": "custom_tool_call_output"} | OpenAIDecisionCustomToolCallOutput():
            return "custom_tool_call_output"
        case {"role": "assistant"} | OpenAIDecisionAssistantMessage():
            return "assistant"
        case _:
            return "message"


OpenAIDecisionInputItem: TypeAlias = Annotated[
    Annotated[OpenAIDecisionInputMessage, Tag("message")]
    | Annotated[OpenAIDecisionAssistantMessage, Tag("assistant")]
    | Annotated[OpenAIDecisionFunctionCall, Tag("function_call")]
    | Annotated[OpenAIDecisionFunctionCallOutput, Tag("function_call_output")]
    | Annotated[OpenAIDecisionCustomToolCall, Tag("custom_tool_call")]
    | Annotated[OpenAIDecisionCustomToolCallOutput, Tag("custom_tool_call_output")],
    Discriminator(decision_input_item_kind),
]
OpenAIDecisionInput: TypeAlias = str | Sequence[OpenAIDecisionInputItem]


class OpenAIPredicateQuestion(LiteLLMPydanticObjectBase):
    type: Literal["predicate"]
    name: Annotated[str | None, Field(description="Echoed in the matching answer")] = None
    instructions: Annotated[str, Field(description="The yes/no question to ask about the input")]

    model_config = ConfigDict(extra="forbid", frozen=True)


class OpenAIChoiceOption(LiteLLMPydanticObjectBase):
    value: str | bool
    description: str | None = None

    model_config = ConfigDict(extra="forbid", frozen=True)


def systemone_choice_key(value: str | bool) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


class OpenAIChoiceQuestion(LiteLLMPydanticObjectBase):
    type: Literal["choice"]
    name: Annotated[str | None, Field(description="Echoed in the matching answer")] = None
    instructions: Annotated[str, Field(description="The question to ask about the input")]
    choices: Annotated[
        Sequence[OpenAIChoiceOption],
        Field(min_length=2, max_length=255, description="The options the model picks from. Values must be unique"),
    ]

    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def require_unique_systemone_keys(self) -> "OpenAIChoiceQuestion":
        keys: Final = frozenset(systemone_choice_key(option.value) for option in self.choices)
        if len(keys) != len(self.choices):
            raise ValueError("Choice values must be unique, and a boolean cannot share its text with a string choice")
        return self


class OpenAIScoreLevel(LiteLLMPydanticObjectBase):
    label: str
    description: str | None = None

    model_config = ConfigDict(extra="forbid", frozen=True)


class OpenAIScoreQuestion(LiteLLMPydanticObjectBase):
    type: Literal["score"]
    name: Annotated[str | None, Field(description="Echoed in the matching answer")] = None
    instructions: Annotated[str, Field(description="The question to ask about the input")]
    levels: Annotated[
        Sequence[OpenAIScoreLevel],
        Field(
            min_length=2, max_length=10, description="Scale levels from lowest to highest. The score is a level index"
        ),
    ]

    model_config = ConfigDict(extra="forbid", frozen=True)


class OpenAIBoxQuestion(LiteLLMPydanticObjectBase):
    type: Literal["box"]
    name: Annotated[str | None, Field(description="Echoed in the matching answer")] = None
    instructions: Annotated[str, Field(description="What to find in the input's image")]

    model_config = ConfigDict(extra="forbid", frozen=True)


OpenAIDecisionQuestion: TypeAlias = Annotated[
    OpenAIPredicateQuestion | OpenAIChoiceQuestion | OpenAIScoreQuestion | OpenAIBoxQuestion,
    Field(discriminator="type"),
]


class OpenAIDecisionRequestBody(DecisionsMediaBody):
    input: Annotated[
        OpenAIDecisionInput,
        Field(
            description=(
                "The text being judged, or user, developer, system, and assistant messages, tool calls, and tool "
                "call outputs. Developer and system messages are input text. User messages can mix input text, "
                "images, and JSON. Assistant messages are output text or refusals. Tool call outputs are text or "
                "images. Assistant messages, tool calls, and tool call outputs are sent to OpenAI and Azure. Other "
                "providers reject them, or drop them with drop_params."
            )
        ),
    ]
    questions: Annotated[
        Sequence[OpenAIDecisionQuestion],
        Field(
            min_length=1,
            max_length=MAX_DECISION_QUESTIONS,
            description="Predicate, choice and score questions. Answers come back in the same order",
        ),
    ]
    safety_identifier: Annotated[
        str | None,
        Field(description="A stable id for your end user. Sent to OpenAI and dropped for other providers"),
    ] = None
    prompt_cache_key: Annotated[
        str | None,
        Field(description="Partitions prompt-cache reuse. Sent to OpenAI and dropped for other providers"),
    ] = None
    prompt_cache_options: OpenAIDecisionPromptCacheOptions | None = None

    model_config = ConfigDict(extra="allow", frozen=True)


class OpenAIDecisionRequest(OpenAIDecisionRequestBody):
    model: Annotated[str, Field(description="A decision model from the proxy model_list")]
    questions: Annotated[  # pyright: ignore[reportIncompatibleVariableOverride]  # docs-only, wider schema
        Sequence[OpenAIDecisionQuestion | Mapping[str, object]],
        Field(
            min_length=1,
            description=(
                "Questions, answered in the same order. OpenAI and Azure models also take question types and fields "
                f"that are not listed here. Other providers take up to {MAX_DECISION_QUESTIONS} of the listed questions"
            ),
        ),
    ]


class OpenAIPredicateAnswer(LiteLLMPydanticObjectBase):
    type: Literal["predicate"] = "predicate"
    name: str | None
    probability: float

    model_config = ConfigDict(extra="allow", frozen=True)


class OpenAIChoiceProbability(LiteLLMPydanticObjectBase):
    value: str | bool
    probability: float

    model_config = ConfigDict(extra="allow", frozen=True)


class OpenAIChoiceAnswer(LiteLLMPydanticObjectBase):
    type: Literal["choice"] = "choice"
    name: str | None
    choice: str | bool
    probabilities: tuple[OpenAIChoiceProbability, ...]
    confidence: float | None = None

    model_config = ConfigDict(extra="allow", frozen=True)


class OpenAIScoreProbability(LiteLLMPydanticObjectBase):
    value: int
    label: str
    probability: float

    model_config = ConfigDict(extra="allow", frozen=True)


class OpenAIScoreAnswer(LiteLLMPydanticObjectBase):
    type: Literal["score"] = "score"
    name: str | None
    score: float
    probabilities: tuple[OpenAIScoreProbability, ...]
    confidence: float | None = None

    model_config = ConfigDict(extra="allow", frozen=True)


class OpenAIRefusalAnswer(LiteLLMPydanticObjectBase):
    type: Literal["refusal"] = "refusal"
    name: str | None

    model_config = ConfigDict(extra="allow", frozen=True)


class OpenAIBoxAnswer(LiteLLMPydanticObjectBase):
    type: Literal["box"] = "box"
    name: str | None
    box: DecisionsBox
    confidence: float | None

    model_config = ConfigDict(extra="allow", frozen=True)


class OpenAIUnknownAnswer(LiteLLMPydanticObjectBase):
    type: str
    name: str | None = None

    model_config = ConfigDict(extra="allow", frozen=True)


_KNOWN_OPENAI_ANSWER_TYPES: Final = frozenset({"predicate", "choice", "score", "box", "refusal"})


class _TaggedAnswer(TypedDict, total=False):
    type: ReadOnly[object]


_TAGGED_ANSWER_ADAPTER: Final[TypeAdapter[_TaggedAnswer]] = TypeAdapter(_TaggedAnswer)


def _openai_answer_tag(answer: object) -> str:
    answer_type: Final = (
        _TAGGED_ANSWER_ADAPTER.validate_python(answer).get("type")
        if isinstance(answer, Mapping)
        else getattr(answer, "type", None)
    )
    return answer_type if isinstance(answer_type, str) and answer_type in _KNOWN_OPENAI_ANSWER_TYPES else "unknown"


OpenAIDecisionAnswer: TypeAlias = Annotated[
    Annotated[OpenAIPredicateAnswer, Tag("predicate")]
    | Annotated[OpenAIChoiceAnswer, Tag("choice")]
    | Annotated[OpenAIScoreAnswer, Tag("score")]
    | Annotated[OpenAIBoxAnswer, Tag("box")]
    | Annotated[OpenAIRefusalAnswer, Tag("refusal")]
    | Annotated[OpenAIUnknownAnswer, Tag("unknown")],
    Discriminator(_openai_answer_tag),
]


def _is_none(value: object) -> bool:
    return value is None


class OpenAIDecisionCacheWriteTokensDetails(LiteLLMPydanticObjectBase):
    ttl_30m_tokens: int = 0
    ttl_12h_tokens: int = 0

    model_config = ConfigDict(extra="allow", frozen=True)


class OpenAIDecisionInputTokensDetails(LiteLLMPydanticObjectBase):
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_tokens_details: OpenAIDecisionCacheWriteTokensDetails | None = Field(default=None, exclude_if=_is_none)

    model_config = ConfigDict(extra="allow", frozen=True)


class OpenAIDecisionOutputTokensDetails(LiteLLMPydanticObjectBase):
    reasoning_tokens: int = 0

    model_config = ConfigDict(extra="allow", frozen=True)


class OpenAIDecisionUsage(LiteLLMPydanticObjectBase):
    input_tokens: int
    input_tokens_details: OpenAIDecisionInputTokensDetails = OpenAIDecisionInputTokensDetails()
    output_tokens: int
    output_tokens_details: OpenAIDecisionOutputTokensDetails = OpenAIDecisionOutputTokensDetails()
    total_tokens: int

    model_config = ConfigDict(extra="allow", frozen=True)


class OpenAIDecisionResponse(_HiddenParamsResponse):
    model: str
    answers: tuple[OpenAIDecisionAnswer, ...]
    usage: OpenAIDecisionUsage

    model_config = ConfigDict(extra="allow", frozen=True)


_NO_EXTRA: Final[Mapping[str, object]] = MappingProxyType({})
_NO_ASSETS: Final[Mapping[str, DecisionsAsset]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class DecisionsIRState:
    state: DecisionsJSON
    images: tuple[DecisionsImage, ...] = ()


@dataclass(frozen=True, slots=True)
class DecisionsIRMessages:
    messages: tuple[OpenAIDecisionInputMessage, ...]
    untranslated: tuple[OpenAIDecisionConversationItem, ...] = ()


@dataclass(frozen=True, slots=True)
class DecisionsIRPredicateQuestion:
    name: str | None
    instructions: DecisionsJSON | None
    criteria: NoulCriteria | None = None
    extra: Mapping[str, object] = field(default_factory=lambda: _NO_EXTRA)


@dataclass(frozen=True, slots=True)
class DecisionsIRChoiceOption:
    value: str | bool
    description: DecisionsJSON | None


@dataclass(frozen=True, slots=True)
class DecisionsIRChoiceQuestion:
    name: str | None
    instructions: DecisionsJSON | None
    choices: tuple[DecisionsIRChoiceOption, ...]
    extra: Mapping[str, object] = field(default_factory=lambda: _NO_EXTRA)


@dataclass(frozen=True, slots=True)
class DecisionsIRScoreLevel:
    label: DecisionsJSON
    description: str | None


@dataclass(frozen=True, slots=True)
class DecisionsIRScoreQuestion:
    name: str | None
    instructions: DecisionsJSON | None
    levels: tuple[DecisionsIRScoreLevel, ...]
    extra: Mapping[str, object] = field(default_factory=lambda: _NO_EXTRA)


@dataclass(frozen=True, slots=True)
class DecisionsIRBoxQuestion:
    name: str | None
    instructions: DecisionsJSON
    extra: Mapping[str, object] = field(default_factory=lambda: _NO_EXTRA)


DecisionsIRQuestion: TypeAlias = (
    DecisionsIRPredicateQuestion | DecisionsIRChoiceQuestion | DecisionsIRScoreQuestion | DecisionsIRBoxQuestion
)


@dataclass(frozen=True, slots=True)
class DecisionsIRRequest:
    input: DecisionsIRState | DecisionsIRMessages
    questions: tuple[DecisionsIRQuestion, ...]
    safety_identifier: str | None = None
    prompt_cache_key: str | None = None
    prompt_cache_options: OpenAIDecisionPromptCacheOptions | None = None
    assets: Mapping[str, DecisionsAsset] = field(default_factory=lambda: _NO_ASSETS)
    audio: tuple[DecisionsAudio, ...] = ()
    videos: tuple[DecisionsVideo, ...] = ()
    drop_params: bool = False


@dataclass(frozen=True, slots=True)
class DecisionsIRPredicateAnswer:
    probability: float
    extra: Mapping[str, object] = field(default_factory=lambda: _NO_EXTRA)


@dataclass(frozen=True, slots=True)
class DecisionsIRChoiceProbability:
    value: str | bool
    probability: float


@dataclass(frozen=True, slots=True)
class DecisionsIRChoiceAnswer:
    choice: str | bool
    confidence: float | None
    probabilities: tuple[DecisionsIRChoiceProbability, ...]
    extra: Mapping[str, object] = field(default_factory=lambda: _NO_EXTRA)


@dataclass(frozen=True, slots=True)
class DecisionsIRScoreProbability:
    value: int
    label: DecisionsJSON
    probability: float


@dataclass(frozen=True, slots=True)
class DecisionsIRScoreAnswer:
    score: float
    confidence: float | None
    probabilities: tuple[DecisionsIRScoreProbability, ...]
    extra: Mapping[str, object] = field(default_factory=lambda: _NO_EXTRA)


@dataclass(frozen=True, slots=True)
class DecisionsIRBoxAnswer:
    box: DecisionsBox
    confidence: float | None
    extra: Mapping[str, object] = field(default_factory=lambda: _NO_EXTRA)


@dataclass(frozen=True, slots=True)
class DecisionsIRRefusal:
    pass


DecisionsIRAnswer: TypeAlias = (
    DecisionsIRPredicateAnswer
    | DecisionsIRChoiceAnswer
    | DecisionsIRScoreAnswer
    | DecisionsIRBoxAnswer
    | DecisionsIRRefusal
)


@dataclass(frozen=True, slots=True)
class DecisionsIRUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_tokens_details: OpenAIDecisionCacheWriteTokensDetails | None = None
    reasoning_tokens: int = 0
    extra: Mapping[str, object] = field(default_factory=lambda: _NO_EXTRA)


@dataclass(frozen=True, slots=True)
class DecisionsIRResponse:
    model: str | None
    answers: tuple[DecisionsIRAnswer, ...]
    usage: DecisionsIRUsage | None
    extra: Mapping[str, object] = field(default_factory=lambda: _NO_EXTRA)
    reported_cost: float | None = None


@dataclass(frozen=True, slots=True)
class UnsupportedDecisionsRequest:
    reason: str
