from collections.abc import Iterable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, TypeAlias

from litellm.integrations.custom_logger_v2.enums import Field, Hook, HookValue, Record, Surface
from litellm.integrations.custom_logger_v2.hooks import HOOK_SPECS, Filter, allowed_writes

Key: TypeAlias = Field | Surface | Record | HookValue
NamedKey: TypeAlias = Surface | Record | HookValue
Home: TypeAlias = Surface | Record | HookValue | None


@dataclass(frozen=True, slots=True)
class HookValueSpec:
    hook: Hook
    writable: bool


HOOK_VALUES: Final = MappingProxyType(
    {
        HookValue.deployment_result: HookValueSpec(Hook.post_deployment_call, writable=False),
        HookValue.call_result: HookValueSpec(Hook.post_call, writable=False),
        HookValue.stream_chunk: HookValueSpec(Hook.stream_chunk, writable=True),
        HookValue.log_payload: HookValueSpec(Hook.log_prepare, writable=True),
        HookValue.event: HookValueSpec(Hook.lifecycle_event, writable=False),
        HookValue.model_list: HookValueSpec(Hook.list_models, writable=True),
        HookValue.tool_result: HookValueSpec(Hook.mcp_tool_result, writable=True),
    }
)
READ_ONLY_SURFACES: Final = frozenset({Surface.provider_response})
WRITABLE_RECORDS: Final = frozenset({Record.error})

FIELD_HOMES: Final[MappingProxyType[Field, Home]] = MappingProxyType(
    {
        Field.model: Record.model,
        Field.key_identity: Record.key_identity,
        Field.deployment: Surface.route,
        Field.candidate_deployments: Surface.route,
        Field.request_tags: Surface.metadata,
        Field.dynamic_params: Surface.request_params,
        Field.guardrail_info: Surface.metadata,
        Field.outcome: Record.outcome,
        Field.error: Record.error,
        Field.usage: Record.usage,
        Field.cost: Record.cost,
        Field.metadata: Surface.metadata,
        Field.messages: Surface.request_messages,
        Field.input: Surface.request_messages,
        Field.tools: Surface.request_params,
        Field.optional_params: Surface.request_params,
        Field.request_headers: Surface.request_headers,
        Field.response: Surface.response_body,
        Field.response_headers: Surface.response_headers,
        Field.stream_chunk: HookValue.stream_chunk,
        Field.assembled_stream: Surface.response_body,
        Field.tool_result: HookValue.tool_result,
        Field.model_list: HookValue.model_list,
        Field.request_body: Surface.request_params,
        Field.provider_request_body: Surface.provider_request,
        Field.provider_response_raw: Surface.provider_response,
        Field.provider_response_headers: Surface.provider_response,
        Field.standard_logging_payload: HookValue.log_payload,
        Field.deprecated_kwargs: None,
        Field.deprecated_response_obj: None,
        Field.key_limits: Record.key_limits,
        Field.budget_plan: None,
        Field.budget_reservation: None,
        Field.rate_limit_statuses: None,
        Field.output_cap: None,
        Field.attempt_timing: Record.attempt_timing,
        Field.rate_limit_state: None,
        Field.logged_request: None,
        Field.mcp_tool_call: None,
        Field.log_id: Record.log_id,
        Field.cold_storage_object_key: None,
        Field.standard_logging_payload_ref: None,
        Field.logged_key_identity: None,
        Field.logged_model_group: None,
        Field.metadata_labels: None,
        Field.input_sequence_length: None,
        Field.limiter_request: None,
        Field.spend_log_id: None,
        Field.billed_retry_attempts: None,
        Field.spend_log_input: None,
    }
)
ALIASES: Final[MappingProxyType[NamedKey, frozenset[Field]]] = MappingProxyType(
    {
        Surface.route: frozenset({Field.model}),
        HookValue.deployment_result: frozenset({Field.response}),
        HookValue.call_result: frozenset({Field.response}),
    }
)


def _fields_of(key: NamedKey) -> frozenset[Field]:
    homed: Final = frozenset(field for field, home in FIELD_HOMES.items() if home is key)
    return homed | ALIASES.get(key, frozenset())


KEY_FIELDS: Final[MappingProxyType[NamedKey, frozenset[Field]]] = MappingProxyType(
    {key: _fields_of(key) for key in (*Surface, *Record, *HookValue)}
)
RECORD_FIELDS: Final = frozenset[Field]().union(*(KEY_FIELDS[record] for record in Record))


def _hook_value_fields(hook: Hook) -> frozenset[Field]:
    return frozenset[Field]().union(*(KEY_FIELDS[value] for value, spec in HOOK_VALUES.items() if spec.hook is hook))


IMPLICIT_READS: Final = MappingProxyType({hook: RECORD_FIELDS | _hook_value_fields(hook) for hook in Hook})
ORDERING_READS: Final = KEY_FIELDS[Record.error]


def fields_of(key: Key) -> frozenset[Field]:
    return frozenset({key}) if isinstance(key, Field) else KEY_FIELDS[key]


@dataclass(frozen=True, slots=True)
class Resolved:
    reads: frozenset[Field]
    writes: frozenset[Field]


@dataclass(frozen=True, slots=True)
class KeyProblem:
    message: str


def _not_own(hook: Hook, verb: str, value: HookValue) -> str | None:
    owner: Final = HOOK_VALUES[value].hook
    return None if owner is hook else f"{verb} {value.value}, which only {owner.value} subscribers see"


def _read_problem(hook: Hook, key: Key) -> str | None:
    return _not_own(hook, "reads", key) if isinstance(key, HookValue) else None


def _writable_events(hook: Hook, fields: frozenset[Field]) -> tuple[str, ...]:
    return tuple(
        event.value for event, spec in HOOK_SPECS[hook].events.items() if event is not None and spec.writes & fields
    )


def _unapplied(hook: Hook, key: NamedKey) -> str:
    events: Final = _writable_events(hook, KEY_FIELDS[key])
    only: Final = f", only on {' or '.join(events)}" if events else ""
    return f"writes {key.value}, which {hook.value} cannot apply{only}"


def _named_write_problem(hook: Hook, filter: Filter | None, key: NamedKey) -> str | None:
    match key:
        case Surface() if key in READ_ONLY_SURFACES:
            return f"writes {key.value}, which is read-only"
        case Record() if key not in WRITABLE_RECORDS:
            return f"writes {key.value}, which is a read-only record"
        case HookValue() if HOOK_VALUES[key].hook is not hook:
            return _not_own(hook, "writes", key)
        case HookValue() if not HOOK_VALUES[key].writable:
            return f"writes {key.value}, which is read-only"
        case _:
            pass
    if KEY_FIELDS[key] & allowed_writes(hook, filter):
        return None
    return _unapplied(hook, key)


def _write_problem(hook: Hook, filter: Filter | None, key: Key) -> str | None:
    return None if isinstance(key, Field) else _named_write_problem(hook, filter, key)


def _written(hook: Hook, filter: Filter | None, key: Key) -> frozenset[Field]:
    return frozenset({key}) if isinstance(key, Field) else KEY_FIELDS[key] & allowed_writes(hook, filter)


def _union(keys: Iterable[frozenset[Field]]) -> frozenset[Field]:
    return frozenset[Field]().union(*keys)


def resolve_keys(
    hook: Hook, filter: Filter | None, reads: Iterable[Key], writes: Iterable[Key]
) -> Resolved | KeyProblem:
    read_keys: Final = tuple(reads)
    write_keys: Final = tuple(writes)
    problems: Final = tuple(
        problem
        for problem in (
            *(_read_problem(hook, key) for key in read_keys),
            *(_write_problem(hook, filter, key) for key in write_keys),
        )
        if problem is not None
    )
    if problems:
        return KeyProblem("; ".join(problems))
    return Resolved(
        reads=_union(map(fields_of, read_keys)),
        writes=_union(_written(hook, filter, key) for key in write_keys),
    )


def implicit_reads(hook: Hook) -> frozenset[Field]:
    return IMPLICIT_READS[hook]


__all__ = [
    "ALIASES",
    "FIELD_HOMES",
    "HOOK_VALUES",
    "IMPLICIT_READS",
    "KEY_FIELDS",
    "ORDERING_READS",
    "READ_ONLY_SURFACES",
    "RECORD_FIELDS",
    "WRITABLE_RECORDS",
    "Home",
    "HookValueSpec",
    "Key",
    "KeyProblem",
    "NamedKey",
    "Resolved",
    "fields_of",
    "implicit_reads",
    "resolve_keys",
]
