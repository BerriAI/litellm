from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, TypeAlias

from pydantic import ConfigDict, Field, PrivateAttr

from litellm.types.llms.base import LiteLLMPydanticObjectBase

DecisionsJSON: TypeAlias = str | Mapping[str, object] | Sequence[object]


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


class OpenAIPredicateAnswer(LiteLLMPydanticObjectBase):
    type: Literal["predicate"] = "predicate"
    name: str | None
    probability: float

    model_config = ConfigDict(frozen=True)


class OpenAIChoiceProbability(LiteLLMPydanticObjectBase):
    value: str | bool
    probability: float

    model_config = ConfigDict(frozen=True)


class OpenAIChoiceAnswer(LiteLLMPydanticObjectBase):
    type: Literal["choice"] = "choice"
    name: str | None
    choice: str | bool
    probabilities: tuple[OpenAIChoiceProbability, ...]
    confidence: float | None = None

    model_config = ConfigDict(frozen=True)


class OpenAIScoreProbability(LiteLLMPydanticObjectBase):
    value: int
    label: str
    probability: float

    model_config = ConfigDict(frozen=True)


class OpenAIScoreAnswer(LiteLLMPydanticObjectBase):
    type: Literal["score"] = "score"
    name: str | None
    score: float
    probabilities: tuple[OpenAIScoreProbability, ...]
    confidence: float | None = None

    model_config = ConfigDict(frozen=True)


class OpenAIRefusalAnswer(LiteLLMPydanticObjectBase):
    type: Literal["refusal"] = "refusal"
    name: str | None

    model_config = ConfigDict(frozen=True)


class OpenAIBoxAnswer(LiteLLMPydanticObjectBase):
    type: Literal["box"] = "box"
    name: str | None
    box: DecisionsBox
    confidence: float | None

    model_config = ConfigDict(frozen=True)


OpenAIDecisionAnswer: TypeAlias = Annotated[
    OpenAIPredicateAnswer | OpenAIChoiceAnswer | OpenAIScoreAnswer | OpenAIBoxAnswer | OpenAIRefusalAnswer,
    Field(discriminator="type"),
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

    model_config = ConfigDict(frozen=True)


class OpenAIDecisionOutputTokensDetails(LiteLLMPydanticObjectBase):
    reasoning_tokens: int = 0

    model_config = ConfigDict(frozen=True)


class OpenAIDecisionUsage(LiteLLMPydanticObjectBase):
    input_tokens: int
    input_tokens_details: OpenAIDecisionInputTokensDetails = OpenAIDecisionInputTokensDetails()
    output_tokens: int
    output_tokens_details: OpenAIDecisionOutputTokensDetails = OpenAIDecisionOutputTokensDetails()
    total_tokens: int

    model_config = ConfigDict(frozen=True)


class OpenAIDecisionResponse(_HiddenParamsResponse):
    model: str
    answers: tuple[OpenAIDecisionAnswer, ...]
    usage: OpenAIDecisionUsage

    model_config = ConfigDict(extra="allow", frozen=True)


__all__ = [
    "BoxAnswer",
    "ChoiceAnswer",
    "DecisionAnswer",
    "DecisionsBox",
    "DecisionsJSON",
    "DecisionsResponse",
    "DecisionsUsage",
    "NoulAnswer",
    "OpenAIBoxAnswer",
    "OpenAIChoiceAnswer",
    "OpenAIChoiceProbability",
    "OpenAIDecisionAnswer",
    "OpenAIDecisionCacheWriteTokensDetails",
    "OpenAIDecisionInputTokensDetails",
    "OpenAIDecisionOutputTokensDetails",
    "OpenAIDecisionResponse",
    "OpenAIDecisionUsage",
    "OpenAIPredicateAnswer",
    "OpenAIRefusalAnswer",
    "OpenAIScoreAnswer",
    "OpenAIScoreProbability",
    "ScoreAnswer",
]
