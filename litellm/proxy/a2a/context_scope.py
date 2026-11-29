"""
Keep the A2A conversations of different callers apart on an agent that remembers by ``contextId``.

With ``scope_context_id_to_key`` on an agent's ``litellm_params``, every ``contextId`` a caller sends
reaches the agent prefixed with a hash of the calling key (or, for a keyless caller such as a JWT, of
its user), and every ``contextId`` carrying that prefix comes back without it, so two callers that send
the same id never share a conversation.
"""

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from litellm.a2a_protocol.utils import scope_session_to_principal, unscope_session_from_principal
from litellm.litellm_core_utils.core_helpers import as_object_list
from litellm.litellm_core_utils.llm_cost_calc.guardrail_cost import is_str_keyed_dict
from litellm.proxy._types import UserAPIKeyAuth

SCOPE_CONTEXT_ID_TO_KEY_PARAM: Final = "scope_context_id_to_key"

# a2a-sdk parses the protobuf field name as well as the JSON name, so a caller could pick either.
_CONTEXT_ID_KEYS: Final = ("contextId", "context_id")
_TASK_ID_KEYS: Final = ("taskId", "task_id")
_REFERENCE_TASK_IDS_KEYS: Final = ("referenceTaskIds", "reference_task_ids")
# Every named task costs one lookup at the agent, so a request may name only a few.
MAX_NAMED_TASKS: Final = 16
# Message parts and metadata are the caller's and the agent's own data, never protocol ids.
_OPAQUE_KEYS: Final = frozenset({"parts", "metadata"})


@dataclass(frozen=True, slots=True)
class ContextScope:
    principal: str | None
    params: object


@dataclass(frozen=True, slots=True)
class ContextScopeRefusal:
    jsonrpc_code: int
    http_status: int
    message: str


def scope_context(
    litellm_params: Mapping[str, object], caller: UserAPIKeyAuth, params: object, *, method: str | None
) -> ContextScope | ContextScopeRefusal:
    if not is_context_scoped(litellm_params):
        return ContextScope(principal=None, params=params)
    principal: Final = caller.api_key or (f"user:{caller.user_id}" if caller.user_id else None)
    if principal is None:
        return ContextScopeRefusal(-32000, 403, "This agent keeps conversations per caller and needs a key or a user")
    if not is_str_keyed_dict(params):
        return ContextScope(principal=principal, params=params)
    if method == "tasks/list":
        return _scoped_task_list(params, principal)
    # The task ownership check reads one task id, so the request must not carry a second spelling the agent prefers.
    if method == "tasks/pushNotificationConfig/set":
        return ContextScope(principal=principal, params=_with_one_key(params, _TASK_ID_KEYS))
    message: Final = params.get("message")
    if method not in ("message/send", "message/stream") or not is_str_keyed_dict(message):
        return ContextScope(principal=principal, params=params)
    one_task_message: Final = _with_one_key(_with_one_key(message, _TASK_ID_KEYS), _REFERENCE_TASK_IDS_KEYS)
    if len(_message_task_ids(one_task_message)) > MAX_NAMED_TASKS:
        return ContextScopeRefusal(-32602, 400, f"Invalid params: a message may name at most {MAX_NAMED_TASKS} tasks")
    # An agent infers the context of a task it already holds, so only a fresh conversation needs a new id.
    is_fresh_conversation: Final = _first_str(one_task_message, _TASK_ID_KEYS) is None
    scoped_message: Final = _with_scoped_context_id(one_task_message, principal, new_context=is_fresh_conversation)
    return ContextScope(principal=principal, params={**params, "message": scoped_message})


def unscope_context_ids(payload: object, principal: str | None) -> object:
    if principal is None:
        return payload
    items: Final = as_object_list(payload)
    if items is not None:
        return [unscope_context_ids(item, principal) for item in items]
    if not is_str_keyed_dict(payload):
        return payload
    return {key: _unscoped_field(key, value, principal) for key, value in payload.items()}


def _unscoped_field(key: str, value: object, principal: str) -> object:
    if key in _OPAQUE_KEYS:
        return value
    if key in _CONTEXT_ID_KEYS and isinstance(value, str):
        return unscope_session_from_principal(value, principal)
    return unscope_context_ids(value, principal)


def is_context_scoped(litellm_params: Mapping[str, object]) -> bool:
    return litellm_params.get(SCOPE_CONTEXT_ID_TO_KEY_PARAM) is True and not litellm_params.get("custom_llm_provider")


def named_task_ids(params: object, method: str | None) -> tuple[str, ...]:
    if not is_str_keyed_dict(params):
        return ()
    if method in ("message/send", "message/stream"):
        message: Final = params.get("message")
        return _message_task_ids(message) if is_str_keyed_dict(message) else ()
    if method == "tasks/pushNotificationConfig/set":
        return _as_ids(_first_str(params, _TASK_ID_KEYS))
    if method is not None and method.startswith("tasks/") and method != "tasks/list":
        return _as_ids(_first_str(params, ("id",)))
    return ()


def _message_task_ids(message: Mapping[str, object]) -> tuple[str, ...]:
    references: Final = as_object_list(_first_present(message, _REFERENCE_TASK_IDS_KEYS)) or ()
    referenced: Final = tuple(reference for reference in references if isinstance(reference, str))
    return tuple(dict.fromkeys((*_as_ids(_first_str(message, _TASK_ID_KEYS)), *referenced)))


def _as_ids(task_id: str | None) -> tuple[str, ...]:
    return () if task_id is None else (task_id,)


def owns_task(task: object, principal: str) -> bool:
    context_id: Final = task.get("contextId") if is_str_keyed_dict(task) else None
    return isinstance(context_id, str) and context_id.startswith(scope_session_to_principal("", principal))


def _scoped_task_list(params: Mapping[str, object], principal: str) -> ContextScope | ContextScopeRefusal:
    if _sent_context_id(params) is None:
        return ContextScopeRefusal(-32602, 400, "Invalid params: tasks/list on this agent needs a contextId")
    return ContextScope(principal=principal, params=_with_scoped_context_id(params, principal, new_context=False))


def _sent_context_id(fields: Mapping[str, object]) -> str | None:
    return _first_str(fields, _CONTEXT_ID_KEYS)


def _with_one_key(fields: Mapping[str, object], keys: tuple[str, ...]) -> Mapping[str, object]:
    value: Final = _first_present(fields, keys)
    others: Final = {key: field for key, field in fields.items() if key not in keys}
    return others if value is None else {**others, keys[0]: value}


def _first_present(fields: Mapping[str, object], keys: tuple[str, ...]) -> object:
    return next((value for key in keys if (value := fields.get(key)) is not None), None)


def _first_str(fields: Mapping[str, object], keys: tuple[str, ...]) -> str | None:
    return next((value for key in keys if isinstance(value := fields.get(key), str) and value), None)


def _with_scoped_context_id(fields: Mapping[str, object], principal: str, *, new_context: bool) -> object:
    sent: Final = _sent_context_id(fields)
    context_id: Final = sent if sent is not None else (str(uuid.uuid4()) if new_context else None)
    others: Final = {key: value for key, value in fields.items() if key not in _CONTEXT_ID_KEYS}
    if context_id is None:
        return others
    return {**others, "contextId": scope_session_to_principal(context_id, principal)}
