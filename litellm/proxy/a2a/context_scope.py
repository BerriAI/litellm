"""
Keep the A2A conversations of different keys apart on an agent that remembers by ``contextId``.

With ``scope_context_id_to_key`` on an agent's ``litellm_params``, every ``contextId`` a caller sends
reaches the agent prefixed with a hash of the calling key, and every ``contextId`` carrying that
prefix comes back without it, so two keys that send the same id never share a conversation.
"""

import uuid
from collections.abc import Mapping
from typing import Final

from litellm.a2a_protocol.utils import scope_session_to_principal, unscope_session_from_principal
from litellm.litellm_core_utils.core_helpers import as_object_list
from litellm.litellm_core_utils.llm_cost_calc.guardrail_cost import is_str_keyed_dict

SCOPE_CONTEXT_ID_TO_KEY_PARAM: Final = "scope_context_id_to_key"

# a2a-sdk parses the protobuf field name as well as the JSON name, so a caller could pick either.
_CONTEXT_ID_KEYS: Final = ("contextId", "context_id")
_SCOPED_METHODS: Final = frozenset({"message/send", "message/stream", "tasks/list"})


def context_scope_principal(litellm_params: Mapping[str, object], api_key: str | None) -> str | None:
    if litellm_params.get(SCOPE_CONTEXT_ID_TO_KEY_PARAM) is not True or litellm_params.get("custom_llm_provider"):
        return None
    return api_key or None


def scope_request_params(params: object, principal: str | None, *, method: str | None) -> object:
    if principal is None or method not in _SCOPED_METHODS or not is_str_keyed_dict(params):
        return params
    if method == "tasks/list":
        return _with_scoped_context_id(params, principal, new_context=False)
    message: Final = params.get("message")
    if not is_str_keyed_dict(message):
        return params
    # An agent infers the context of a task it already holds, so only a fresh conversation needs a new id.
    is_fresh_conversation: Final = not message.get("taskId") and not message.get("task_id")
    return {**params, "message": _with_scoped_context_id(message, principal, new_context=is_fresh_conversation)}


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
    if key in _CONTEXT_ID_KEYS and isinstance(value, str):
        return unscope_session_from_principal(value, principal)
    return unscope_context_ids(value, principal)


def _with_scoped_context_id(fields: Mapping[str, object], principal: str, *, new_context: bool) -> object:
    sent: Final = next((value for key in _CONTEXT_ID_KEYS if isinstance(value := fields.get(key), str) and value), None)
    context_id: Final = sent if sent is not None else (str(uuid.uuid4()) if new_context else None)
    others: Final = {key: value for key, value in fields.items() if key not in _CONTEXT_ID_KEYS}
    if context_id is None:
        return others
    return {**others, "contextId": scope_session_to_principal(context_id, principal)}
