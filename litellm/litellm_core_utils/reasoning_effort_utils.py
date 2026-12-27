import hashlib
import json
import re
import reprlib
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import partial
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, get_args

from pydantic import BaseModel, TypeAdapter

import litellm
from litellm._logging import verbose_logger
from litellm.constants import (
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
)
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.dot_notation_indexing import delete_nested_values
from litellm.litellm_core_utils.reasoning_effort_strength import DEFAULT_REASONING_EFFORT
from litellm.litellm_core_utils.tool_fields import drop_policy

OpenAIStyleReasoningEffort = Literal["minimal", "low", "medium", "high"]

ANTHROPIC_DEFAULT_EFFORT: Final = "high"

_DROP_WARNING: Final = "Dropping %s=%s for model=%r because %s"
_DROP_PARAMS_DROP_WARNING: Final = "Dropping %s=%s for model=%r (drop_params=True) because %s"
_NON_NUMERIC_BUDGET_REASON: Final = "it is not a number. Send budget_tokens as an integer to set a reasoning level."
_NON_STRING_EFFORT_REASON: Final = (
    "it is not a string. Send reasoning_effort as a level name such as 'high' to set a reasoning level."
)
REASONING_PARAMS: Final = ("reasoning", "reasoning_effort", "thinking")
_REASONING_PARAMS: Final = REASONING_PARAMS
_CHAT_TEMPLATE_THINKING_SWITCHES: Final = ("thinking", "enable_thinking")
OPAQUE_VALUE: Final = TypeAdapter(object)


def warn_dropped_reasoning(
    param: str, value: object, model: str | None, reason: str, *, drop_params_gated: bool
) -> None:
    verbose_logger.warning(
        _DROP_PARAMS_DROP_WARNING if drop_params_gated else _DROP_WARNING, param, reprlib.repr(value), model, reason
    )


def warn_non_string_reasoning_effort(value: object, model: str | None) -> None:
    effort: Final = as_str_mapping(value)
    requested_level: Final = effort.get("effort") if effort is not None else value
    if requested_level is None or isinstance(value, str):
        return
    warn_dropped_reasoning("reasoning_effort", value, model, _NON_STRING_EFFORT_REASON, drop_params_gated=False)


def warn_dropped_reasoning_params(
    dropped: Collection[object],
    request: Mapping[str, object],
    model: str | None,
    reason: str,
    *,
    drop_params_gated: bool,
) -> None:
    for param in _REASONING_PARAMS:
        if param in dropped and param in request:
            warn_dropped_reasoning(param, request[param], model, reason, drop_params_gated=drop_params_gated)


@dataclass(frozen=True, slots=True)
class DroppedThinkingBudget:
    budget_tokens: object

    def warn(self, model: str) -> None:
        warn_dropped_reasoning(
            "thinking.budget_tokens", self.budget_tokens, model, _NON_NUMERIC_BUDGET_REASON, drop_params_gated=True
        )


def reasoning_effort_from_thinking_budget(
    budget_tokens: float,
) -> OpenAIStyleReasoningEffort:
    """Bucket an Anthropic ``thinking.budget_tokens`` into an OpenAI-style
    ``reasoning_effort`` using the shared ``DEFAULT_REASONING_EFFORT_*_THINKING_BUDGET``
    thresholds, so every backend that translates a budget into an effort label
    reads the same numbers.
    """
    if budget_tokens >= DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET:
        return "high"
    if budget_tokens >= DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET:
        return "medium"
    if budget_tokens >= DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET:
        return "low"
    return "minimal"


def _effort_or_dropped_budget(
    thinking: object, *, drop_params: bool
) -> OpenAIStyleReasoningEffort | DroppedThinkingBudget | None:
    fields: Final = as_str_mapping(thinking)
    if fields is None or fields.get("type") != "enabled":
        return None
    budget: Final = fields.get("budget_tokens", 0)
    if isinstance(budget, (int, float)) and not isinstance(budget, bool):
        return reasoning_effort_from_thinking_budget(budget)
    if drop_params or litellm.drop_params is True:
        return DroppedThinkingBudget(budget)
    raise non_numeric_thinking_budget_error(budget)


def reasoning_effort_from_thinking(
    thinking: object, *, model: str, drop_params: bool
) -> OpenAIStyleReasoningEffort | None:
    effort: Final = _effort_or_dropped_budget(thinking, drop_params=drop_params)
    if not isinstance(effort, DroppedThinkingBudget):
        return effort
    effort.warn(model)
    return None


def reasoning_effort_from_thinking_silently(
    thinking: object, *, drop_params: bool
) -> OpenAIStyleReasoningEffort | None:
    effort: Final = _effort_or_dropped_budget(thinking, drop_params=drop_params)
    return None if isinstance(effort, DroppedThinkingBudget) else effort


def requested_reasoning_effort_or(fallback: str | None, requested: object) -> str | None:
    return requested if isinstance(requested, str) and requested not in ("", DEFAULT_REASONING_EFFORT) else fallback


def turns_reasoning_off(value: object) -> bool:
    match value:
        case "none" | {"effort": "none"} | {"type": "disabled"}:
            return True
        case _:
            return False


def _switch_thinking(value: object) -> bool | None:
    match value:
        case {"enabled": bool(enabled)}:
            return enabled
        case True | {"type": "enabled" | "adaptive"}:
            return True
        case _ if turns_reasoning_off(value):
            return False
        case _:
            return None if reasoning_effort_level(value) is None else True


def _first_decided(states: tuple[bool | None, ...]) -> bool | None:
    return False if False in states else (True if True in states else None)


def _template_thinking(chat_template_kwargs: object) -> bool | None:
    switches: Final = as_str_mapping(chat_template_kwargs) or {}
    return _first_decided(
        tuple(value for name in _CHAT_TEMPLATE_THINKING_SWITCHES if isinstance(value := switches.get(name), bool))
    )


def requested_thinking(params: Mapping[str, object]) -> bool | None:
    return _first_decided(
        (
            *(_switch_thinking(params.get(name)) for name in _REASONING_PARAMS),
            _template_thinking(params.get("chat_template_kwargs")),
        )
    )


def reasoning_effort_level(reasoning_effort: object) -> str | None:
    fields: Final = as_str_mapping(reasoning_effort)
    level: Final = fields.get("effort") if fields is not None else reasoning_effort
    return level if isinstance(level, str) and level else None


def requests_persistent_reasoning(reasoning: object) -> bool:
    experimental: Final = as_str_mapping((as_str_mapping(reasoning) or {}).get("experimental"))
    return experimental is not None and experimental.get("persistent") is not None


def is_hosted_clock_tool(tool: object) -> bool:
    return (as_str_mapping(tool) or {}).get("type") == "clock"


PersistentReasoningItemType: TypeAlias = Literal[
    "reasoning_deadline", "current_time_reminder", "clock_call", "clock_call_output"
]
PERSISTENT_REASONING_ITEM_TYPES: Final = frozenset(get_args(PersistentReasoningItemType))


def persistent_reasoning_item(item: object) -> Mapping[str, object] | None:
    fields: Final = as_str_mapping(item.model_dump(exclude_unset=True) if isinstance(item, BaseModel) else item)
    if fields is None or fields.get("type") not in PERSISTENT_REASONING_ITEM_TYPES:
        return None
    return MappingProxyType({key: value for key, value in fields.items() if value is not None})


def persistent_reasoning_items(items: Iterable[object]) -> tuple[Mapping[str, object], ...]:
    return tuple(carried for item in items if (carried := persistent_reasoning_item(item)) is not None)


def without_dropped_reasoning_fields(
    fields: Mapping[str, object], dropped: frozenset[str], *, key: str = "reasoning", sent_as: str = "reasoning"
) -> Mapping[str, object]:
    requested: Final = as_str_mapping(fields.get(key))
    if requested is None:
        return fields
    names: Final = frozenset({"reasoning", key, sent_as})
    rest: Final = {name: value for name, value in fields.items() if name != key}
    if not names.isdisjoint(dropped):
        return rest
    paths: Final = _drop_paths_below(names, dropped)
    if not paths:
        return fields
    kept: Final = delete_nested_values(requested, paths)
    if kept == requested:
        return fields
    return {**rest, key: kept} if kept else rest


def _drop_paths_below(names: frozenset[str], dropped: frozenset[str]) -> tuple[str, ...]:
    split: Final = (entry.partition(".") for entry in dropped)
    return tuple(below for name, _, below in split if name in names and below)


ReasoningSource: TypeAlias = Literal[
    "extra_body.reasoning", "extra_body.reasoning_effort", "reasoning", "reasoning_effort"
]
ReasoningDrops: TypeAlias = Callable[[object, ReasoningSource], object]


def _undropped(reasoning: object, source: ReasoningSource) -> object:
    return reasoning


def responses_reasoning_drops(dropped: frozenset[str], reasoning: object, source: ReasoningSource) -> object:
    sent_as: Final = "reasoning_effort" if source.endswith("reasoning_effort") else "reasoning"
    return without_dropped_reasoning_fields({"reasoning": reasoning}, dropped, sent_as=sent_as).get("reasoning")


def _sent_reasoning(request: Mapping[str, object], drops: ReasoningDrops = _undropped) -> object:
    extra_body: Final = as_str_mapping(request.get("extra_body")) or {}
    if "reasoning" in extra_body:
        return drops(extra_body["reasoning"], "extra_body.reasoning")
    candidates: Final[tuple[tuple[object, ReasoningSource], ...]] = (
        (extra_body.get("reasoning_effort"), "extra_body.reasoning_effort"),
        (request.get("reasoning"), "reasoning"),
        (request.get("reasoning_effort"), "reasoning_effort"),
    )
    return next((drops(candidate, source) for candidate, source in candidates if candidate is not None), None)


_ALLOWED_TOOLS_HOSTED_TYPES: Final = frozenset(
    {
        "apply_patch",
        "code_interpreter",
        "computer",
        "computer_use_preview",
        "container_web_search",
        "file_search",
        "image_generation",
        "programmatic_tool_calling",
        "shell",
        "web_search",
        "web_search_preview",
    }
)


def _allowed_tool(tool: object) -> Mapping[str, object] | None:
    fields: Final = as_str_mapping(tool) or {}
    match fields.get("type"), fields.get("name"), fields.get("server_label"):
        case ("function" | "custom") as kind, str() as name, _:
            return {"type": kind, "name": name}
        case "mcp", _, str() as server_label:
            return {"type": "mcp", "server_label": server_label}
        case str() as kind, _, _ if kind in _ALLOWED_TOOLS_HOSTED_TYPES:
            return {"type": kind}
        case _:
            return None


def _tool_choice_without_clock(tool_choice: object, tools: Sequence[object]) -> object:
    if tool_choice != "required":
        return tool_choice
    allowed: Final = tuple(map(_allowed_tool, tools))
    if not allowed or None in allowed:
        return tool_choice
    return {"type": "allowed_tools", "mode": "required", "tools": list(allowed)}


def with_hosted_clock(request: Mapping[str, object]) -> Mapping[str, object]:
    tools: Final = as_object_list(request.get("tools")) or ()
    if any(is_hosted_clock_tool(tool) for tool in tools):
        return request
    tool_choice: Final = request.get("tool_choice")
    return {
        **request,
        "tools": [*tools, {"type": "clock"}],
        **({"tool_choice": _tool_choice_without_clock(tool_choice, tools)} if tool_choice is not None else {}),
    }


_DEADLINE_UNITS: Final = MappingProxyType({"s": "seconds", "m": "minutes", "h": "hours", "d": "days"})
_DEADLINE: Final = re.compile(r"(\d{1,4})([smhd])")


def _persistent_deadline_window(reasoning: object) -> timedelta | None:
    experimental: Final = as_str_mapping((as_str_mapping(reasoning) or {}).get("experimental")) or {}
    deadline: Final = (as_str_mapping(experimental.get("persistent")) or {}).get("deadline")
    window: Final = _DEADLINE.fullmatch(deadline) if isinstance(deadline, str) else None
    return None if window is None else timedelta(**{_DEADLINE_UNITS[window[2]]: int(window[1])})


def _is_caller_message(item: object) -> bool:
    message: Final = as_str_mapping(item) or {}
    return message.get("type") in (None, "message") and message.get("role") in ("user", "system", "developer")


def _utc_timestamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_MINTED_TIME_STEP: Final = timedelta(minutes=5)


def _minted_timing_items(
    conversation_start: Sequence[object], window: timedelta, now: datetime
) -> tuple[Mapping[str, object], ...]:
    current: Final = now.astimezone(timezone.utc)
    started: Final = current - (current - current.replace(minute=0, second=0, microsecond=0)) % _MINTED_TIME_STEP
    seed: Final = hashlib.sha256(
        json.dumps([_utc_timestamp(started), list(conversation_start)], sort_keys=True, default=str).encode()
    ).hexdigest()
    return (
        {
            "type": "reasoning_deadline",
            "id": f"rd_litellm_{seed[:32]}",
            "deadline": _utc_timestamp(started + window),
            "reason": "activated",
        },
        {"type": "current_time_reminder", "id": f"ctr_litellm_{seed[32:]}", "current_time": _utc_timestamp(started)},
    )


def _with_reasoning_deadline(
    request: Mapping[str, object],
    window: timedelta,
    now: datetime,
    known_timing: Sequence[Mapping[str, object]] = (),
) -> Mapping[str, object]:
    items: Final = as_object_list(request.get("input")) or ()
    first_output: Final = next((index for index, item in enumerate(items) if not _is_caller_message(item)), None)
    if first_output is None or (as_str_mapping(items[first_output]) or {}).get("type") == "reasoning_deadline":
        return request
    timing: Final = known_timing or _minted_timing_items(items[:first_output], window, now)
    return {**request, "input": [*items[:first_output], *timing, *items[first_output:]]}


def input_with_reasoning_deadline(
    items: object,
    sent: Mapping[str, object],
    now: datetime | None = None,
    known_timing: Sequence[Mapping[str, object]] = (),
) -> object:
    window: Final = _persistent_deadline_window(_sent_reasoning(sent))
    if window is None:
        return items
    return _with_reasoning_deadline({"input": items}, window, now or datetime.now(timezone.utc), known_timing)["input"]


def reasoning_deadline_items(items: Iterable[object]) -> tuple[Mapping[str, object], ...]:
    carried: Final = persistent_reasoning_items(items)
    deadline_at: Final = next(
        (index for index, item in enumerate(carried) if item.get("type") == "reasoning_deadline"), None
    )
    if deadline_at is None:
        return ()
    reminder: Final = next(
        (item for item in carried[deadline_at + 1 :] if item.get("type") == "current_time_reminder"), None
    )
    kept: Final = (carried[deadline_at],) if reminder is None else (carried[deadline_at], reminder)
    return tuple(dict(item) for item in kept)


def without_persistent_reasoning_items(request: Mapping[str, object]) -> Mapping[str, object]:
    items: Final = as_object_list(request.get("input")) or ()
    kept: Final = [item for item in items if persistent_reasoning_item(item) is None]
    return request if len(kept) == len(items) else {**request, "input": kept}


def with_persistent_reasoning_requirements(
    request: Mapping[str, object], now: datetime | None = None
) -> Mapping[str, object]:
    sent: Final = _sent_reasoning(
        request, partial(responses_reasoning_drops, drop_policy(request).additional_drop_params)
    )
    if not requests_persistent_reasoning(sent):
        return without_persistent_reasoning_items(request)
    window: Final = _persistent_deadline_window(sent)
    with_clock: Final = with_hosted_clock(request)
    if window is None:
        return with_clock
    return _with_reasoning_deadline(with_clock, window, now or datetime.now(timezone.utc))


def persistent_reasoning_over_effort(reasoning: object, persistent: object) -> object:
    target: Final = as_str_mapping(reasoning)
    override: Final = as_str_mapping(persistent)
    if target is None or override is None or not requests_persistent_reasoning(override):
        return reasoning
    if requests_persistent_reasoning(target):
        return reasoning
    return {**{key: value for key, value in target.items() if key != "effort"}, **override}


def persistent_reasoning_setting(
    request: Mapping[str, object], drops: ReasoningDrops = _undropped
) -> Mapping[str, object] | None:
    sent: Final = as_str_mapping(_sent_reasoning(request, drops))
    return sent if requests_persistent_reasoning(sent) else None


def extra_body_sets_reasoning(params: Mapping[str, object]) -> bool:
    return "reasoning" in (as_str_mapping(params.get("extra_body")) or {})


def with_deployment_persistent_reasoning(
    persistent: Mapping[str, object],
    turn: Mapping[str, object],
    connection_timing: Sequence[Mapping[str, object]] = (),
) -> Mapping[str, object]:
    current: Final = turn.get("reasoning")
    if requests_persistent_reasoning(current):
        return turn
    shaped: Final = with_hosted_clock(
        {**turn, "reasoning": persistent if current is None else persistent_reasoning_over_effort(current, persistent)}
    )
    if "input" not in shaped or shaped.get("previous_response_id") is not None:
        return shaped
    return {
        **shaped,
        "input": input_with_reasoning_deadline(shaped["input"], shaped, known_timing=connection_timing),
    }


def non_numeric_thinking_budget_error(budget: object) -> UnsupportedParamsError:
    return UnsupportedParamsError(
        message=(
            f"thinking.budget_tokens must be a number, got {type(budget).__name__}. To drop it, set "
            "`litellm.drop_params=True`, or `drop_params: true` under `litellm_settings` on the proxy"
        )
    )
