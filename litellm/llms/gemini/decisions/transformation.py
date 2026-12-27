from collections.abc import Mapping
from dataclasses import replace
from itertools import chain
from typing import Final

import httpx2 as httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self, assert_never

from litellm.llms.base_llm.decisions.transformation import (
    BaseDecisionsConfig,
    decisions_text,
    parse_systemone_response,
    systemone_keys,
)
from litellm.types.decisions import (
    DecisionsBase64Audio,
    DecisionsBase64Document,
    DecisionsBase64Image,
    DecisionsBase64Video,
    DecisionsDocument,
    DecisionsIRBoxQuestion,
    DecisionsIRChoiceQuestion,
    DecisionsIRMessages,
    DecisionsIRPredicateQuestion,
    DecisionsIRQuestion,
    DecisionsIRRequest,
    DecisionsIRResponse,
    DecisionsIRScoreQuestion,
    DecisionsIRState,
    OpenAIDecisionInputFile,
    OpenAIDecisionInputImage,
    OpenAIDecisionInputJSON,
    OpenAIDecisionInputMessage,
    OpenAIDecisionInputText,
    UnsupportedDecisionsRequest,
    systemone_choice_key,
)


class _GeminiUsage(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)
    total_input_tokens: int = Field(ge=0)
    total_output_tokens: int = Field(default=0, ge=0)


class _GeminiPromptFeedback(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)
    block_reason: str | None = None


class _GeminiResponse(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)
    answers: Mapping[str, object] | None = None
    prompt_feedback: _GeminiPromptFeedback | None = None
    usage: _GeminiUsage | None = None

    @model_validator(mode="after")
    def _answered_or_blocked(self) -> Self:
        if self.answers is None and (self.prompt_feedback is None or self.prompt_feedback.block_reason is None):
            raise ValueError("the response has neither answers nor a prompt_feedback block_reason")
        return self


def _instructions(question: DecisionsIRQuestion, default: str) -> str:
    return default if question.instructions is None else decisions_text(question.instructions)


def _question(question: DecisionsIRQuestion) -> Mapping[str, object]:
    match question:
        case DecisionsIRPredicateQuestion():
            return {
                "type": "noul",
                "instructions": _instructions(question, "Does the input match the true rather than false criteria?"),
                **(
                    {
                        "criteria": {
                            f"{key}_description": decisions_text(value) if value is not None else ""
                            for key, value in question.criteria.items()
                        }
                    }
                    if question.criteria is not None
                    else {}
                ),
            }
        case DecisionsIRChoiceQuestion():
            return {
                "type": "choice",
                "instructions": _instructions(question, "Choose the option that best matches the input."),
                "criteria": {
                    systemone_choice_key(option.value): decisions_text(option.description)
                    if option.description is not None
                    else ""
                    for option in question.choices
                },
            }
        case DecisionsIRScoreQuestion():
            return {
                "type": "score",
                "instructions": _instructions(question, "Rate the input against the ordered criteria."),
                "criteria": [
                    decisions_text(level.label)
                    if level.description is None
                    else f"{decisions_text(level.label)}: {level.description}"
                    for level in question.levels
                ],
            }
        case DecisionsIRBoxQuestion():
            return {}
        case _:
            assert_never(question)


def _media(
    media: str | DecisionsBase64Image | DecisionsBase64Audio | DecisionsBase64Video, kind: str
) -> Mapping[str, object]:
    if not isinstance(media, str):
        return {"type": kind, "data": media.base64, "mime_type": media.content_type}
    header, data = media.split(",", 1)
    return {"type": kind, "data": data, "mime_type": header.removeprefix("data:").split(";", 1)[0]}


def _document(document: DecisionsDocument) -> Mapping[str, object]:
    if isinstance(document, DecisionsBase64Document):
        return {"type": "document", "data": document.base64, "mime_type": document.content_type}
    if document.lower().startswith(("http://", "https://")):
        return {"type": "document", "uri": document, "mime_type": "application/pdf"}
    header, data = document.split(",", 1)
    return {"type": "document", "data": data, "mime_type": header.lower().removeprefix("data:").split(";", 1)[0]}


def _input_file(part: OpenAIDecisionInputFile) -> Mapping[str, object]:
    if part.file_url is not None:
        return {"type": "document", "uri": part.file_url, "mime_type": "application/pdf"}
    if part.file_data is None:
        raise ValueError("input_file requires file_data or file_url")
    header, data = part.file_data.split(",", 1)
    return {"type": "document", "data": data, "mime_type": header.lower().removeprefix("data:").split(";", 1)[0]}


def _part(part: OpenAIDecisionInputText | OpenAIDecisionInputImage | OpenAIDecisionInputFile) -> Mapping[str, object]:
    match part:
        case OpenAIDecisionInputText():
            return {"type": "text", "text": part.text}
        case OpenAIDecisionInputImage():
            return _media(part.image_url, "image")
        case OpenAIDecisionInputFile():
            return _input_file(part)
        case _:
            assert_never(part)


def _message_parts(message: OpenAIDecisionInputMessage) -> tuple[Mapping[str, object], ...]:
    if isinstance(message.content, str):
        return ({"type": "text", "text": message.content},)
    return tuple(_part(part) for part in message.content if not isinstance(part, OpenAIDecisionInputJSON))


def _state_parts(text: str, google_route: bool) -> tuple[Mapping[str, object], ...]:
    if google_route and not text:
        return ()
    return ({"type": "text", "text": text},)


def _input_parts(
    input_: DecisionsIRState | DecisionsIRMessages, google_route: bool
) -> tuple[Mapping[str, object], ...]:
    match input_:
        case DecisionsIRState():
            return _state_parts(decisions_text(input_.state), google_route) + tuple(
                _media(image, "image") for image in input_.images
            )
        case DecisionsIRMessages():
            return tuple(chain.from_iterable(_message_parts(message) for message in input_.messages))
        case _:
            assert_never(input_)


class GeminiDecisionsConfig(BaseDecisionsConfig):
    path = "/v1beta/decisions"
    api_key_env = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    api_base_env = ("GEMINI_API_BASE",)
    supports_images = True
    inlines_remote_images = True
    takes_google_requests = True
    max_images = 16
    max_total_image_bytes = 20 * 1024 * 1024

    def systemone_config(self) -> BaseDecisionsConfig:
        return GeminiSystemOneConfig()

    def get_default_api_base(self) -> str | None:
        return "https://generativelanguage.googleapis.com"

    def get_complete_url(self, api_base: str, model: str) -> str:
        return f"{api_base.rstrip('/').removesuffix('/v1beta')}/v1beta/decisions"

    def validate_client_connection(self, api_base: str | None, api_key: str | None) -> None:
        if api_base and not api_key:
            raise ValueError(
                "When overriding api_base for Gemini Decisions, supply an explicit api_key "
                "to prevent sending the shared Google key to a custom host"
            )

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, str]:
        return {
            **{
                key: value
                for key, value in headers.items()
                if key.lower() not in {"authorization", "x-goog-api-key", "content-type"}
            },
            **({"x-goog-api-key": api_key} if api_key is not None else {}),
            "Content-Type": "application/json",
        }

    def transform_decisions_request(
        self,
        model: str,
        request: DecisionsIRRequest,
        custom_llm_provider: str,
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        if request.google_request is not None:
            return {**request.google_request, "model": model}
        if any(isinstance(question, DecisionsIRBoxQuestion) for question in request.questions):
            return UnsupportedDecisionsRequest("Gemini Decisions does not support box questions")
        parts: Final = (
            _input_parts(request.input, request.google_route)
            + tuple(_document(document) for document in request.documents)
            + tuple(_media(audio, "audio") for audio in request.audio)
            + tuple(_media(video, "video") for video in request.videos)
        )
        return {
            "model": model,
            "input": parts,
            "questions": {
                key: _question(question)
                for key, question in zip(systemone_keys(request.questions), request.questions, strict=True)
            },
        }

    def parse_response(self, payload: object, request: DecisionsIRRequest) -> DecisionsIRResponse:
        response: Final = _GeminiResponse.model_validate(payload)
        usage: Final = response.usage
        return parse_systemone_response(
            {
                **response.model_dump(exclude={"usage"}, exclude_unset=True),
                "answers": response.answers or {},
                **(
                    {
                        "usage": {
                            **usage.model_dump(),
                            "input_tokens": usage.total_input_tokens,
                            "output_tokens": usage.total_output_tokens,
                        }
                    }
                    if usage is not None
                    else {}
                ),
            },
            request,
        )


class GeminiSystemOneConfig(GeminiDecisionsConfig):
    def transform_decisions_response(
        self,
        model: str,
        custom_llm_provider: str,
        raw_response: httpx.Response,
        request: DecisionsIRRequest,
    ) -> DecisionsIRResponse:
        response: Final = super().transform_decisions_response(model, custom_llm_provider, raw_response, request)
        if response.model is not None:
            return response
        return replace(response, model=f"{custom_llm_provider}/{model}")
