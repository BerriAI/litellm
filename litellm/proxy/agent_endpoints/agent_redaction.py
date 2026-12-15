import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker
from litellm.proxy.agent_endpoints.kill_switch import redact_kill_switch
from litellm.types.agents import AgentResponse

AGENT_PARAMS_MASKER: Final = SensitiveDataMasker()
AGENT_PARAMS_ADAPTER: Final[TypeAdapter[dict[str, object]]] = TypeAdapter(dict[str, object])
AGENT_PARAMS_SEQUENCE_ADAPTER: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])
EMPTY_LITELLM_PARAMS: Final[Mapping[str, object]] = MappingProxyType({})
_REDACT_AGENT_PARAMS_MAX_DEPTH: Final = 10


# interface-ok: the one secret redaction every admin response and every stored snapshot goes through
def redact_agent_secrets(agent: AgentResponse) -> AgentResponse:
    """A copy with each litellm_params secret and the kill-switch auth replaced by the redaction marker."""
    litellm_params: Final = (
        dict(parse_agent_litellm_params(redact_sensitive_agent_litellm_params(agent.litellm_params)))
        if agent.litellm_params
        else agent.litellm_params
    )
    return agent.model_copy(
        update={"litellm_params": litellm_params, "kill_switch": redact_kill_switch(agent.kill_switch)}
    )


def redact_sensitive_agent_litellm_params(litellm_params: object, _depth: int = 0) -> object:
    """
    Replace credential-bearing values in an agent's litellm_params with
    ``REDACTED_BY_LITELM_STRING`` while preserving non-secret keys (``model``,
    ``is_public``, rate-limit config). Used so list/get/create/update
    responses never echo a stored provider credential back to the caller.

    Handles a plain dict, a JSON-serialized string (some callers hold the
    in-memory registry's params that way), and ``None`` at the top level;
    anything else is passed through. Recursion depth is bounded to match the
    convention documented in ``tests/code_coverage_tests/recursive_detector.py``.
    """
    if litellm_params is None:
        return None
    if isinstance(litellm_params, str):
        if _depth >= _REDACT_AGENT_PARAMS_MAX_DEPTH:
            return REDACTED_BY_LITELM_STRING
        try:
            parsed_params: Final = AGENT_PARAMS_ADAPTER.validate_json(litellm_params)
        except ValidationError:
            return REDACTED_BY_LITELM_STRING
        return json.dumps(_redact_agent_params_tree(parsed_params, _depth + 1))
    return _redact_agent_params_tree(litellm_params, _depth)


def _redact_agent_params_tree(value: object, _depth: int) -> object:
    """Structural recursion over an already-parsed litellm_params value: a
    dict redacts sensitive keys and recurses into the rest, a list redacts
    each element (so a secret nested inside a list of provider configs is
    still caught), and anything else -- including a plain string leaf, which
    must never be re-interpreted as a JSON blob -- passes through unchanged.
    """
    if _depth >= _REDACT_AGENT_PARAMS_MAX_DEPTH:
        return REDACTED_BY_LITELM_STRING
    if isinstance(value, list):
        typed_items: Final = AGENT_PARAMS_SEQUENCE_ADAPTER.validate_python(value)
        return tuple(_redact_agent_params_tree(item, _depth + 1) for item in typed_items)
    if not isinstance(value, dict):
        return value
    typed_params: Final = AGENT_PARAMS_ADAPTER.validate_python(value)
    return {
        key: (
            REDACTED_BY_LITELM_STRING
            if AGENT_PARAMS_MASKER.is_sensitive_key(key)
            else _redact_agent_params_tree(nested_value, _depth + 1)
        )
        for key, nested_value in typed_params.items()
    }


def parse_agent_litellm_params(value: object) -> Mapping[str, object]:
    """Normalize a stored litellm_params column to a read-only mapping.

    The prisma Json column comes back as either an already-parsed dict or a
    JSON string depending on the read path, so handle both rather than
    assuming one. Only ever read from (merge-source lookups), never mutated
    or re-serialized directly, so a read-only view is enough here.
    """
    if isinstance(value, str):
        try:
            return AGENT_PARAMS_ADAPTER.validate_json(value)
        except ValidationError:
            return EMPTY_LITELLM_PARAMS
    if isinstance(value, Mapping):
        try:
            return AGENT_PARAMS_ADAPTER.validate_python(value)
        except ValidationError:
            return EMPTY_LITELLM_PARAMS
    return EMPTY_LITELLM_PARAMS
