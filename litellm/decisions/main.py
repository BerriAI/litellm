import asyncio
import warnings
from collections.abc import Mapping
from functools import partial
from os import environ
from typing import Final

import httpx
from pydantic import TypeAdapter

import litellm
from litellm.decisions.call import (
    DecisionsAudioClips,
    DecisionsCall,
    DecisionsPromptCacheOptions,
    DecisionsVideoClips,
    OpenAIDecisionQuestions,
    OpenAIDecisionRequestFields,
    RequestFields,
    SystemOneQuestions,
    SystemOneRequestFields,
    asend,
    log_caller_request,
    prepare_call,
    reject_images_next_to_input,
    send,
)
from litellm.types.decisions import (
    DecisionsJSON,
    DecisionsResponse,
    OpenAIDecisionInput,
    OpenAIDecisionInputMessage,
    OpenAIDecisionQuestion,
    OpenAIDecisionResponse,
)
from litellm.utils import client

_STATE_ADAPTER: Final[TypeAdapter[DecisionsJSON | None]] = TypeAdapter(DecisionsJSON | None)
_SYSTEMONE_QUESTIONS_ADAPTER: Final[TypeAdapter[SystemOneQuestions | None]] = TypeAdapter(SystemOneQuestions | None)
_OPENAI_QUESTIONS_ADAPTER: Final[TypeAdapter[OpenAIDecisionQuestions | None]] = TypeAdapter(
    OpenAIDecisionQuestions | None
)
_SYSTEMONE_FIELDS: Final = frozenset({"state", "images", "assets"})


def _request_fields(
    *,
    model: str,
    decision_input: OpenAIDecisionInput | None,
    questions: OpenAIDecisionQuestions | SystemOneQuestions | None,
    audio: DecisionsAudioClips | None,
    videos: DecisionsVideoClips | None,
    prompt_cache_key: str | None,
    prompt_cache_options: DecisionsPromptCacheOptions | None,
    kwargs: Mapping[str, object],
) -> RequestFields:
    if "state" not in kwargs:
        reject_images_next_to_input(model=model, kwargs=kwargs)
        return OpenAIDecisionRequestFields(
            input=decision_input,
            questions=_OPENAI_QUESTIONS_ADAPTER.validate_python(questions),
            audio=audio,
            videos=videos,
            prompt_cache_key=prompt_cache_key,
            prompt_cache_options=prompt_cache_options,
        )
    warnings.warn(
        "litellm.decisions(state=...) is deprecated, call litellm.systemone for the System One request format",
        UserWarning,
        stacklevel=5,
    )
    return SystemOneRequestFields(
        state=_STATE_ADAPTER.validate_python(kwargs["state"]),
        questions=_SYSTEMONE_QUESTIONS_ADAPTER.validate_python(questions),
        images=kwargs.get("images"),
        assets=kwargs.get("assets"),
        audio=audio,
        videos=videos,
    )


def _prepare_decisions_call(
    *,
    model: str,
    decision_input: OpenAIDecisionInput | None,
    questions: OpenAIDecisionQuestions | SystemOneQuestions | None,
    safety_identifier: str | None,
    audio: DecisionsAudioClips | None,
    videos: DecisionsVideoClips | None,
    prompt_cache_key: str | None,
    prompt_cache_options: DecisionsPromptCacheOptions | None,
    api_key: str | None,
    api_base: str | None,
    timeout: float | httpx.Timeout | None,
    custom_llm_provider: str | None,
    extra_headers: Mapping[str, str] | None,
    kwargs: Mapping[str, object],
) -> DecisionsCall:
    log_caller_request(
        kwargs,
        {
            "input": decision_input,
            "questions": questions,
            "audio": audio,
            "videos": videos,
            "prompt_cache_key": prompt_cache_key,
            "prompt_cache_options": prompt_cache_options,
            **{key: kwargs[key] for key in _SYSTEMONE_FIELDS if key in kwargs},
        },
    )
    return prepare_call(
        model=model,
        fields=_request_fields(
            model=model,
            decision_input=decision_input,
            questions=questions,
            audio=audio,
            videos=videos,
            prompt_cache_key=prompt_cache_key,
            prompt_cache_options=prompt_cache_options,
            kwargs=kwargs,
        ),
        safety_identifier=safety_identifier,
        api_key=api_key,
        api_base=api_base,
        timeout=timeout,
        custom_llm_provider=custom_llm_provider,
        extra_headers=extra_headers,
        kwargs={key: value for key, value in kwargs.items() if key not in _SYSTEMONE_FIELDS},
    )


def _small_text_record(record: OpenAIDecisionInputMessage | OpenAIDecisionQuestion | Mapping[str, object]) -> bool:
    record_type: Final = type(record)
    if record_type is not dict or not isinstance(record, Mapping) or len(record) > 4:
        return False
    return all(_short_string(k, 128) and _short_string(v, 1024) for k, v in record.items())


def _short_string(value: object, limit: int) -> bool:
    return isinstance(value, str) and len(value) <= limit


def _small_text_records(value: OpenAIDecisionInput | OpenAIDecisionQuestions | SystemOneQuestions | None) -> bool:
    if value is None or isinstance(value, (str, Mapping)):
        return False
    return type(value) in (list, tuple) and len(value) <= 4 and all(_small_text_record(row) for row in value)


def _explicit_openai_connection(
    model: object, provider: str | None, api_key: str | None, api_base: str | None, kwargs: Mapping[str, object]
) -> bool:
    return (
        isinstance(model, str)
        and model.startswith("openai/")
        and provider in (None, "openai")
        and isinstance(api_key, str)
        and bool(api_key.strip())
        and not api_key.startswith(("oidc/", "os.environ/"))
        and isinstance(api_base, str)
        and bool(api_base)
        and litellm.secret_manager_client is None
        and not litellm.use_litellm_proxy
        and not environ.get("USE_LITELLM_PROXY")
        and not kwargs.get("use_litellm_proxy")
    )


@client
async def adecisions(
    model: str,
    input: OpenAIDecisionInput | None = None,
    questions: OpenAIDecisionQuestions | SystemOneQuestions | None = None,
    safety_identifier: str | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    timeout: float | httpx.Timeout | None = None,
    custom_llm_provider: str | None = None,
    extra_headers: Mapping[str, str] | None = None,
    audio: DecisionsAudioClips | None = None,
    videos: DecisionsVideoClips | None = None,
    prompt_cache_key: str | None = None,
    prompt_cache_options: DecisionsPromptCacheOptions | None = None,
    **kwargs: object,
) -> OpenAIDecisionResponse | DecisionsResponse:
    prepare: Final = partial(
        _prepare_decisions_call,
        model=model,
        decision_input=input,
        questions=questions,
        safety_identifier=safety_identifier,
        audio=audio,
        videos=videos,
        prompt_cache_key=prompt_cache_key,
        prompt_cache_options=prompt_cache_options,
        api_key=api_key,
        api_base=api_base,
        timeout=timeout,
        custom_llm_provider=custom_llm_provider,
        extra_headers=extra_headers,
        kwargs=kwargs,
    )
    inline: Final = (
        _explicit_openai_connection(model, custom_llm_provider, api_key, api_base, kwargs)
        and not _SYSTEMONE_FIELDS.intersection(kwargs)
        and audio is None
        and videos is None
        and prompt_cache_options is None
        and (_short_string(input, 4096) or _small_text_records(input))
        and _small_text_records(questions)
    )
    call: Final = prepare() if inline else await asyncio.to_thread(prepare)
    return await asend(call)


@client
def decisions(
    model: str,
    input: OpenAIDecisionInput | None = None,
    questions: OpenAIDecisionQuestions | SystemOneQuestions | None = None,
    safety_identifier: str | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    timeout: float | httpx.Timeout | None = None,
    custom_llm_provider: str | None = None,
    extra_headers: Mapping[str, str] | None = None,
    audio: DecisionsAudioClips | None = None,
    videos: DecisionsVideoClips | None = None,
    prompt_cache_key: str | None = None,
    prompt_cache_options: DecisionsPromptCacheOptions | None = None,
    **kwargs: object,
) -> OpenAIDecisionResponse | DecisionsResponse:
    call: Final = _prepare_decisions_call(
        model=model,
        decision_input=input,
        questions=questions,
        safety_identifier=safety_identifier,
        audio=audio,
        videos=videos,
        prompt_cache_key=prompt_cache_key,
        prompt_cache_options=prompt_cache_options,
        api_key=api_key,
        api_base=api_base,
        timeout=timeout,
        custom_llm_provider=custom_llm_provider,
        extra_headers=extra_headers,
        kwargs=kwargs,
    )
    return send(call)


__all__ = ["adecisions", "decisions"]
