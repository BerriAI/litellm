from collections import Counter
from collections.abc import Mapping, Sequence
from http import HTTPStatus
from typing import Final, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from typing_extensions import assert_never

import litellm
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.decisions.transformation import (
    BaseDecisionsConfig,
    DecisionsResponseValidationError,
    decisions_text,
    unexpected_response_error,
)
from litellm.llms.openai.workload_identity import resolve_openai_bearer_token
from litellm.secret_managers.main import get_secret_str
from litellm.types.decisions import (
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
    OpenAIBoxAnswer,
    OpenAIBoxQuestion,
    OpenAIChoiceAnswer,
    OpenAIChoiceProbability,
    OpenAIChoiceQuestion,
    OpenAIDecisionAnswer,
    OpenAIDecisionInput,
    OpenAIDecisionInputImage,
    OpenAIDecisionInputMessage,
    OpenAIDecisionInputText,
    OpenAIDecisionInputTokensDetails,
    OpenAIDecisionOutputTokensDetails,
    OpenAIDecisionPromptCacheOptions,
    OpenAIDecisionQuestion,
    OpenAIDecisionRequestBody,
    OpenAIDecisionResponse,
    OpenAIDecisionUsage,
    OpenAIPredicateAnswer,
    OpenAIPredicateQuestion,
    OpenAIRefusalAnswer,
    OpenAIScoreAnswer,
    OpenAIScoreProbability,
    OpenAIScoreQuestion,
    OpenAIUnknownAnswer,
    UnsupportedDecisionsRequest,
    systemone_choice_key,
)

_OPENAI_RESPONSE_ADAPTER: Final[TypeAdapter[OpenAIDecisionResponse]] = TypeAdapter(OpenAIDecisionResponse)
_UNKNOWN_PARAMETER_CODE: Final = "unknown_parameter"


class _OpenAIErrorDetail(BaseModel):
    message: object = None
    code: object = None
    param: object = None

    model_config = ConfigDict(extra="allow", frozen=True)


class _OpenAIErrorBody(BaseModel):
    error: _OpenAIErrorDetail

    model_config = ConfigDict(extra="allow", frozen=True)


_OPENAI_ERROR_ADAPTER: Final[TypeAdapter[_OpenAIErrorBody]] = TypeAdapter(_OpenAIErrorBody)


def _openai_error_body(error: BaseLLMException) -> _OpenAIErrorBody | None:
    if error.status_code != HTTPStatus.BAD_REQUEST:
        return None
    try:
        return _OPENAI_ERROR_ADAPTER.validate_json(error.message)
    except ValidationError:
        return None


def openai_unknown_parameter(error: BaseLLMException) -> str | None:
    body: Final = _openai_error_body(error)
    if body is None or body.error.code != _UNKNOWN_PARAMETER_CODE:
        return None
    return body.error.param if isinstance(body.error.param, str) and body.error.param else None


class _ProviderReplyHeaders(Protocol):
    @property
    def headers(self) -> Mapping[str, str] | httpx.Headers | None: ...


def _provider_reply_headers(error: _ProviderReplyHeaders) -> httpx.Headers:
    return httpx.Headers(error.headers)


def with_openai_error_hint(error: BaseLLMException, hint: str) -> BaseLLMException:
    body: Final = _openai_error_body(error)
    if body is None:
        return error
    message: Final = body.error.message
    hinted: Final = body.model_copy(
        update={"error": body.error.model_copy(update={"message": f"{message} {hint}" if message else hint})}
    )
    return BaseLLMException(
        status_code=error.status_code,
        message=hinted.model_dump_json(),
        headers=_provider_reply_headers(error),
        request=error.request,
        response=error.response,
        status_code_is_synthesized=error.status_code_is_synthesized,
    )


_SINGLE_OPTION: Final = UnsupportedDecisionsRequest(
    reason="OpenAI needs at least 2 choices or levels on every choice or score question"
)


def openai_input_to_ir(decision_input: OpenAIDecisionInput) -> DecisionsIRState | DecisionsIRMessages:
    if isinstance(decision_input, str):
        return DecisionsIRState(state=decision_input)
    return DecisionsIRMessages(
        messages=tuple(item for item in decision_input if isinstance(item, OpenAIDecisionInputMessage)),
        untranslated=tuple(item for item in decision_input if not isinstance(item, OpenAIDecisionInputMessage)),
    )


def _ir_question(question: OpenAIDecisionQuestion) -> DecisionsIRQuestion:
    match question:
        case OpenAIPredicateQuestion():
            return DecisionsIRPredicateQuestion(name=question.name, instructions=question.instructions)
        case OpenAIChoiceQuestion():
            return DecisionsIRChoiceQuestion(
                name=question.name,
                instructions=question.instructions,
                choices=tuple(
                    DecisionsIRChoiceOption(value=option.value, description=option.description)
                    for option in question.choices
                ),
            )
        case OpenAIScoreQuestion():
            return DecisionsIRScoreQuestion(
                name=question.name,
                instructions=question.instructions,
                levels=tuple(
                    DecisionsIRScoreLevel(label=level.label, description=level.description) for level in question.levels
                ),
            )
        case OpenAIBoxQuestion():
            return DecisionsIRBoxQuestion(name=question.name, instructions=question.instructions)
        case _:
            assert_never(question)


def _nonempty_prompt_cache_options(
    options: OpenAIDecisionPromptCacheOptions | None,
) -> OpenAIDecisionPromptCacheOptions | None:
    return options if options is not None and options.model_dump(exclude_none=True) else None


def openai_request_to_ir(request: OpenAIDecisionRequestBody) -> DecisionsIRRequest:
    return DecisionsIRRequest(
        input=openai_input_to_ir(request.input),
        audio=request.audio,
        videos=request.videos,
        documents=request.documents,
        questions=tuple(_ir_question(question) for question in request.questions),
        safety_identifier=request.safety_identifier,
        prompt_cache_key=request.prompt_cache_key,
        prompt_cache_options=_nonempty_prompt_cache_options(request.prompt_cache_options),
    )


def _text_field(key: str, value: DecisionsJSON | None) -> Mapping[str, str]:
    return {} if value is None else {key: decisions_text(value)}


def _instructions(value: DecisionsJSON | None, default: str) -> str:
    return default if value is None else decisions_text(value)


def _predicate_instructions(question: DecisionsIRPredicateQuestion) -> str:
    instructions: Final = () if question.instructions is None else (decisions_text(question.instructions),)
    criteria: Final = tuple(
        f"Answer {answer} when: {decisions_text(rule)}"
        for answer, rule in (question.criteria or {}).items()
        if rule is not None
    )
    return "\n\n".join((*instructions, *criteria))


def _openai_question(question: DecisionsIRQuestion) -> Mapping[str, object]:
    match question:
        case DecisionsIRPredicateQuestion():
            return {
                "type": "predicate",
                **_text_field("name", question.name),
                "instructions": _predicate_instructions(question) or "Is this true of the input?",
            }
        case DecisionsIRChoiceQuestion():
            return {
                "type": "choice",
                **_text_field("name", question.name),
                "instructions": _instructions(question.instructions, "Which choice best fits the input?"),
                "choices": [
                    {"value": option.value, **_text_field("description", option.description)}
                    for option in question.choices
                ],
            }
        case DecisionsIRScoreQuestion():
            return {
                "type": "score",
                **_text_field("name", question.name),
                "instructions": _instructions(question.instructions, "Which level best fits the input?"),
                "levels": [
                    {"label": decisions_text(level.label), **_text_field("description", level.description)}
                    for level in question.levels
                ],
            }
        case DecisionsIRBoxQuestion():
            return {
                "type": "box",
                **_text_field("name", question.name),
                "instructions": decisions_text(question.instructions),
            }
        case _:
            assert_never(question)


def _image_url(image: DecisionsImage) -> str:
    return image if isinstance(image, str) else f"data:{image.content_type};base64,{image.base64}"


def _state_message(state: DecisionsIRState) -> OpenAIDecisionInputMessage:
    return OpenAIDecisionInputMessage(
        content=(
            *(OpenAIDecisionInputImage(type="input_image", image_url=_image_url(image)) for image in state.images),
            OpenAIDecisionInputText(type="input_text", text=decisions_text(state.state)),
        )
    )


def _openai_input(decision_input: DecisionsIRState | DecisionsIRMessages) -> str | Sequence[Mapping[str, object]]:
    match decision_input:
        case DecisionsIRState() if decision_input.images:
            return [_state_message(decision_input).model_dump(mode="json", exclude_none=True)]
        case DecisionsIRState():
            return decisions_text(decision_input.state)
        case DecisionsIRMessages():
            return [message.model_dump(mode="json", exclude_none=True) for message in decision_input.messages]
        case _:
            assert_never(decision_input)


def _has_one_option(question: DecisionsIRQuestion) -> bool:
    match question:
        case DecisionsIRChoiceQuestion():
            return len(question.choices) < 2
        case DecisionsIRScoreQuestion():
            return len(question.levels) < 2
        case _:
            return False


def _prompt_cache_options_field(options: OpenAIDecisionPromptCacheOptions | None) -> Mapping[str, object]:
    return {} if options is None else {"prompt_cache_options": options.model_dump(mode="json", exclude_none=True)}


def ir_to_openai_request(model: str, request: DecisionsIRRequest) -> Mapping[str, object] | UnsupportedDecisionsRequest:
    if request.audio or request.videos:
        return UnsupportedDecisionsRequest(reason="audio/video input is not supported by this Decisions provider")
    if any(_has_one_option(question) for question in request.questions):
        return _SINGLE_OPTION
    return {
        "model": model,
        "input": _openai_input(request.input),
        "questions": [_openai_question(question) for question in request.questions],
        **_text_field("safety_identifier", request.safety_identifier),
        **_text_field("prompt_cache_key", request.prompt_cache_key),
        **_prompt_cache_options_field(request.prompt_cache_options),
    }


def _level_label(question: DecisionsIRScoreQuestion, probability: OpenAIScoreProbability) -> DecisionsJSON:
    if 0 <= probability.value < len(question.levels):
        return question.levels[probability.value].label
    return probability.label


def _ir_answer(question: DecisionsIRQuestion, answer: OpenAIDecisionAnswer | None) -> DecisionsIRAnswer:
    match question, answer:
        case DecisionsIRPredicateQuestion(), OpenAIPredicateAnswer():
            return DecisionsIRPredicateAnswer(probability=answer.probability)
        case DecisionsIRChoiceQuestion(), OpenAIChoiceAnswer():
            return DecisionsIRChoiceAnswer(
                choice=answer.choice,
                confidence=answer.confidence,
                probabilities=tuple(
                    DecisionsIRChoiceProbability(value=item.value, probability=item.probability)
                    for item in answer.probabilities
                ),
            )
        case DecisionsIRScoreQuestion(), OpenAIScoreAnswer():
            return DecisionsIRScoreAnswer(
                score=answer.score,
                confidence=answer.confidence,
                probabilities=tuple(
                    DecisionsIRScoreProbability(
                        value=item.value, label=_level_label(question, item), probability=item.probability
                    )
                    for item in answer.probabilities
                ),
            )
        case DecisionsIRBoxQuestion(), OpenAIBoxAnswer():
            return DecisionsIRBoxAnswer(box=answer.box, confidence=answer.confidence, found=answer.found)
        case _:
            return DecisionsIRRefusal()


def _unmatched_answers(reason: str) -> DecisionsResponseValidationError:
    return DecisionsResponseValidationError(
        status_code=500,
        message=f"Decisions provider returned answers that cannot be matched to the requested questions: {reason}",
    )


def _answers_in_question_order(
    questions: Sequence[DecisionsIRQuestion], answers: Sequence[OpenAIDecisionAnswer]
) -> tuple[OpenAIDecisionAnswer | None, ...] | DecisionsResponseValidationError:
    unknown_types: Final = tuple(answer.type for answer in answers if isinstance(answer, OpenAIUnknownAnswer))
    if unknown_types:
        return _unmatched_answers(f"the answer type {unknown_types[0]!r} is not one this provider route can translate")
    question_names: Final = tuple(question.name for question in questions)
    answer_names: Final = tuple(answer.name for answer in answers)
    if answer_names == question_names[: len(answer_names)]:
        return (*answers, *(None for _ in questions[len(answers) :]))
    question_counts: Final = Counter(question_names)
    unknown: Final = tuple(name for name in answer_names if name not in question_counts)
    if unknown:
        return _unmatched_answers(f"no requested question is named {unknown[0]!r}")
    answer_counts: Final = Counter(answer_names)
    ambiguous: Final = tuple(name for name in answer_names if answer_counts[name] > 1 or question_counts[name] > 1)
    if ambiguous:
        return _unmatched_answers(f"answers are out of order and the name {ambiguous[0]!r} is used more than once")
    by_name: Final = {answer.name: answer for answer in answers}
    return tuple(by_name.get(name) for name in question_names)


def openai_response_to_ir(response: OpenAIDecisionResponse, request: DecisionsIRRequest) -> DecisionsIRResponse:
    answers: Final = _answers_in_question_order(request.questions, response.answers)
    if isinstance(answers, DecisionsResponseValidationError):
        raise answers
    return DecisionsIRResponse(
        model=response.model,
        answers=tuple(
            _ir_answer(question, answer) for question, answer in zip(request.questions, answers, strict=True)
        ),
        usage=DecisionsIRUsage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cached_tokens=response.usage.input_tokens_details.cached_tokens,
            cache_write_tokens=response.usage.input_tokens_details.cache_write_tokens,
            cache_write_tokens_details=response.usage.input_tokens_details.cache_write_tokens_details,
            reasoning_tokens=response.usage.output_tokens_details.reasoning_tokens,
        ),
    )


def _openai_choice_answer(question: DecisionsIRChoiceQuestion, answer: DecisionsIRChoiceAnswer) -> OpenAIChoiceAnswer:
    probabilities: Final = {systemone_choice_key(item.value): item.probability for item in answer.probabilities}
    return OpenAIChoiceAnswer(
        name=question.name,
        choice=answer.choice,
        probabilities=tuple(
            OpenAIChoiceProbability(value=option.value, probability=probabilities[systemone_choice_key(option.value)])
            for option in question.choices
            if systemone_choice_key(option.value) in probabilities
        ),
        confidence=answer.confidence,
    )


def _openai_score_answer(question: DecisionsIRScoreQuestion, answer: DecisionsIRScoreAnswer) -> OpenAIScoreAnswer:
    probabilities: Final = {item.value: item.probability for item in answer.probabilities}
    return OpenAIScoreAnswer(
        name=question.name,
        score=answer.score,
        probabilities=tuple(
            OpenAIScoreProbability(value=index, label=decisions_text(level.label), probability=probabilities[index])
            for index, level in enumerate(question.levels)
            if index in probabilities
        ),
        confidence=answer.confidence,
    )


def _openai_answer(question: DecisionsIRQuestion, answer: DecisionsIRAnswer) -> OpenAIDecisionAnswer:
    match question, answer:
        case DecisionsIRPredicateQuestion(), DecisionsIRPredicateAnswer():
            return OpenAIPredicateAnswer(name=question.name, probability=answer.probability)
        case DecisionsIRChoiceQuestion(), DecisionsIRChoiceAnswer():
            return _openai_choice_answer(question, answer)
        case DecisionsIRScoreQuestion(), DecisionsIRScoreAnswer():
            return _openai_score_answer(question, answer)
        case DecisionsIRBoxQuestion(), DecisionsIRBoxAnswer():
            return OpenAIBoxAnswer(name=question.name, box=answer.box, confidence=answer.confidence, found=answer.found)
        case _:
            return OpenAIRefusalAnswer(name=question.name)


def ir_to_openai_response(
    response: DecisionsIRResponse,
    request: DecisionsIRRequest,
    requested_model: str,
    evidence_fields: frozenset[str] = frozenset(),
) -> OpenAIDecisionResponse:
    usage: Final = response.usage or DecisionsIRUsage()
    formatted: Final = OpenAIDecisionResponse(
        model=response.model or requested_model,
        answers=tuple(
            _openai_answer(question, answer)
            for question, answer in zip(request.questions, response.answers, strict=True)
        ),
        usage=OpenAIDecisionUsage(
            input_tokens=usage.input_tokens,
            input_tokens_details=OpenAIDecisionInputTokensDetails(
                cached_tokens=usage.cached_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                cache_write_tokens_details=usage.cache_write_tokens_details,
            ),
            output_tokens=usage.output_tokens,
            output_tokens_details=OpenAIDecisionOutputTokensDetails(reasoning_tokens=usage.reasoning_tokens),
            total_tokens=usage.input_tokens + usage.output_tokens,
        ),
    )
    return formatted.model_copy(update={name: response.extra[name] for name in evidence_fields & response.extra.keys()})


class OpenAIDecisionsConfig(BaseDecisionsConfig):
    path = "/v1/decisions"
    supports_safety_identifier = True
    safety_identifier_max_length = 128
    supports_prompt_cache = True
    supports_developer_and_system_messages = True
    supports_images = True
    supports_json_input = True

    def get_default_api_base(self) -> str | None:
        return "https://api.openai.com"

    def resolve_api_base(self, api_base: str | None) -> str | None:
        return (
            api_base
            or litellm.api_base
            or get_secret_str("OPENAI_BASE_URL")
            or get_secret_str("OPENAI_API_BASE")
            or self.get_default_api_base()
        )

    def resolve_api_key(self, api_key: str | None) -> str | None:
        return api_key or litellm.api_key or litellm.openai_key or get_secret_str("OPENAI_API_KEY")

    def resolve_credential(
        self, api_key: str | None, api_base: str, litellm_params: Mapping[str, object]
    ) -> str | None:
        return resolve_openai_bearer_token(api_key=api_key, api_base=api_base, litellm_params=litellm_params)

    def supports_audio_input(self, model: str, custom_llm_provider: str, deployment_flag: bool | None) -> bool:
        return False

    def supports_video_input(self, model: str, custom_llm_provider: str, deployment_flag: bool | None) -> bool:
        return False

    def supports_pdf_input(self, model: str, custom_llm_provider: str, deployment_flag: bool | None) -> bool:
        return False

    def transform_decisions_request(
        self,
        model: str,
        request: DecisionsIRRequest,
        custom_llm_provider: str,
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        return ir_to_openai_request(self.request_model(model), request)

    def parse_response(self, payload: object, request: DecisionsIRRequest) -> DecisionsIRResponse:
        return openai_response_to_ir(_OPENAI_RESPONSE_ADAPTER.validate_python(payload), request)

    def parse_native_response(self, custom_llm_provider: str, raw_response: httpx.Response) -> OpenAIDecisionResponse:
        try:
            return _OPENAI_RESPONSE_ADAPTER.validate_json(raw_response.content)
        except ValidationError as error:
            raise unexpected_response_error(custom_llm_provider, error) from error
