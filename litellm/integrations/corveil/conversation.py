"""Turn LiteLLM's standard logging payloads into Corveil conversations."""

import math
from collections.abc import Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.types.integrations.corveil import MAX_MODELS_PER_CONVERSATION, Conversation, LoggedRequest

_REDACTED_MESSAGES: Final = ({"role": "user", "content": "redacted-by-litellm"},)
_EMPTY_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})
_FIELDS: Final = TypeAdapter(Mapping[str, object])
_OBJECTS: Final = TypeAdapter(tuple[object, ...])


def fields(value: object) -> Mapping[str, object]:
    """Read a JSON object from a payload, treating anything else as empty."""
    if not isinstance(value, Mapping):
        return _EMPTY_FIELDS
    try:
        return _FIELDS.validate_python(value)
    except ValidationError:
        return _EMPTY_FIELDS


def role(message: object) -> object:
    return fields(message).get("role")


def objects(value: object) -> tuple[object, ...]:
    """Read a JSON array from a payload, treating anything else as empty."""
    if not isinstance(value, list):
        return ()
    return _OBJECTS.validate_python(value)


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return 0
    try:
        count: Final = int(value)
    except ValueError:
        return 0
    return max(count, 0)


def _timestamp(value: object, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value:
        return default
    return float(value)


def _response_text(response: object) -> str:
    choices: Final = objects(fields(response).get("choices"))
    if not choices:
        return ""
    return _text(fields(fields(choices[0]).get("message")).get("content"))


def _listed(name: object) -> bool:
    return name in litellm.model_cost  # pyright: ignore[reportUnknownMemberType]  # registry is dynamically typed


def in_price_map(model: str, provider: str) -> bool:
    """
    Whether LiteLLM's price map has its own entry for this model, so that a cost of 0 means free.

    ``get_model_info`` answers with zero prices for some models the map does not list, so its answer
    counts only when it names an entry of the map.
    """
    if not model:
        return False
    names: Final = frozenset((model, model.split("/", 1)[-1], f"{provider}/{model}" if provider else model))
    if any(_listed(name) for name in names):
        return True
    try:
        info: Final = litellm.get_model_info(model=model, custom_llm_provider=provider or None)
    except Exception:  # noqa: BLE001  # an unmapped model raises, and any other failure also means unknown
        return False
    return _listed(info.get("key"))


def _known_cost(payload: Mapping[str, object], model: str, provider: str) -> float | None:
    """
    The request's cost, or ``None`` when LiteLLM does not know it.

    LiteLLM reports 0.0 for a model it has no price for. It usually says so in
    ``response_cost_failure_debug_info``, but for some models it falls back to zero prices of its own,
    so a 0 counts only for a model the price map lists.
    """
    if payload.get("response_cost_failure_debug_info"):
        return None
    cost: Final = payload.get("response_cost")
    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
        return None
    if not math.isfinite(cost) or cost < 0:
        return None
    if cost > 0 or in_price_map(model, provider):
        return float(cost)
    return None


def logged_request(payload: Mapping[str, object], now: float) -> LoggedRequest | None:
    """
    The request a conversation keeps, or ``None`` when it carries no conversation.

    ``session_id`` is the caller's conversation id when the proxy runs with ``request_correlation_in_logs``,
    and ``trace_id`` then names a single request.
    """
    conversation_id: Final = _text(payload.get("session_id")) or _text(payload.get("trace_id"))
    messages: Final = objects(payload.get("messages"))
    if not conversation_id or not messages or messages == _REDACTED_MESSAGES:
        return None
    metadata: Final = fields(payload.get("metadata"))
    model: Final = _text(payload.get("model"))
    provider: Final = _text(payload.get("custom_llm_provider"))
    prompt_tokens: Final = _count(payload.get("prompt_tokens"))
    completion_tokens: Final = _count(payload.get("completion_tokens"))
    return LoggedRequest(
        conversation_id=conversation_id,
        messages=messages,
        response_text=_response_text(payload.get("response")),
        started=_timestamp(payload.get("startTime"), now),
        ended=_timestamp(payload.get("endTime"), now),
        email=_text(metadata.get("user_api_key_user_email")).lower(),
        key_alias=_text(metadata.get("user_api_key_alias")),
        team_id=_text(metadata.get("user_api_key_team_id")),
        team_alias=_text(metadata.get("user_api_key_team_alias")),
        provider=provider,
        call_type=_text(payload.get("call_type")),
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=_count(payload.get("total_tokens")) or prompt_tokens + completion_tokens,
        cost=_known_cost(payload, model, provider),
    )


def _started_conversation(request: LoggedRequest, now: float) -> Conversation:
    return Conversation(
        messages=(),
        times=(),
        final="",
        final_ts=None,
        email=request.email,
        key_alias=request.key_alias,
        team_alias=request.team_alias,
        provider=request.provider,
        call_type=request.call_type,
        models=(),
        calls=0,
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        cost=None,
        last_seen=now,
    )


def _replayed_times(new_messages: Sequence[object], answer_ts: float | None, started: float) -> Iterator[float]:
    """The first assistant turn after a replayed history is the answer logged last time, so it keeps that time."""
    first_answer: Final = next((i for i, message in enumerate(new_messages) if role(message) == "assistant"), None)
    for index in range(len(new_messages)):
        yield answer_ts if index == first_answer and answer_ts is not None else started


def _merged_turns(conversation: Conversation, request: LoggedRequest) -> tuple[tuple[object, ...], tuple[float, ...]]:
    """
    The conversation's turns after this request, each with its own time.

    A user turn is stamped when its request reached the proxy, and an answer when the request that
    produced it finished.
    """
    history: Final = conversation.messages
    if len(request.messages) >= len(history) and request.messages[: len(history)] == history:
        new_messages: Final = request.messages[len(history) :]
        replayed: Final = tuple(_replayed_times(new_messages, conversation.final_ts, request.started))
        return request.messages, conversation.times + replayed
    answer: Final[tuple[object, ...]] = (
        ({"role": "assistant", "content": conversation.final},) if conversation.final else ()
    )
    answer_times: Final = (conversation.final_ts or request.started,) if conversation.final else ()
    questions: Final = tuple(message for message in request.messages if role(message) == "user")
    return (
        history + answer + questions,
        conversation.times + answer_times + tuple(request.started for _ in questions),
    )


def _models_with(models: tuple[str, ...], model: str) -> tuple[str, ...]:
    if not model or model in models or len(models) >= MAX_MODELS_PER_CONVERSATION:
        return models
    return (*models, model)


def conversation_after(previous: Conversation | None, request: LoggedRequest, now: float) -> Conversation:
    """The conversation once this request is added, with its tokens and cost as LiteLLM computed them."""
    conversation: Final = previous if previous is not None else _started_conversation(request, now)
    messages, times = _merged_turns(conversation, request)
    return Conversation(
        messages=messages,
        times=times,
        final=request.response_text,
        final_ts=request.ended,
        email=conversation.email,
        key_alias=conversation.key_alias,
        team_alias=conversation.team_alias,
        provider=conversation.provider,
        call_type=conversation.call_type,
        models=_models_with(conversation.models, request.model),
        calls=conversation.calls + 1,
        prompt_tokens=conversation.prompt_tokens + request.prompt_tokens,
        completion_tokens=conversation.completion_tokens + request.completion_tokens,
        total_tokens=conversation.total_tokens + request.total_tokens,
        cost=conversation.cost if request.cost is None else (conversation.cost or 0.0) + request.cost,
        last_seen=now,
        attempts=conversation.attempts,
        retry_at=conversation.retry_at,
    )


def user_turns(messages: Sequence[object]) -> int:
    return sum(1 for message in messages if role(message) == "user")
