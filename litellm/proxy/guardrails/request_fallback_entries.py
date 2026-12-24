import copy
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, TypeAlias

from fastapi import HTTPException

from litellm.constants import SERVER_STREAMING_CLASSIFICATION_KEY
from litellm.integrations.custom_guardrail import MCP_SERVER_GUARDRAILS_KEY
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, independent_snapshot
from litellm.proxy.auth.auth_utils import REQUEST_FALLBACK_FIELDS, ROUTER_SETTINGS_OVERRIDE_FIELD
from litellm.proxy.litellm_pre_call_utils import UNTRUSTED_ROOT_CONTROL_FIELDS
from litellm.types.router import LiteLLMParamsTypedDict

EntryScanner: TypeAlias = Callable[[dict[str, object]], Awaitable[Mapping[str, object] | None]]
EntryMapper: TypeAlias = Callable[[Mapping[str, object]], Mapping[str, object]]

_TARGET_LIST_FIELD: Final = "fallbacks"
_ROUTER_PARAM_KEYS: Final = frozenset(LiteLLMParamsTypedDict.__annotations__)
_GUARDRAIL_SELECTION_FIELDS: Final = frozenset(
    {
        "metadata",
        "litellm_metadata",
        "litellm_params",
        "guardrails",
        "tags",
        "stream",
        SERVER_STREAMING_CLASSIFICATION_KEY,
        MCP_SERVER_GUARDRAILS_KEY,
        *UNTRUSTED_ROOT_CONTROL_FIELDS,
    }
)
_KEPT_FROM_ENTRY: Final = _GUARDRAIL_SELECTION_FIELDS | frozenset(REQUEST_FALLBACK_FIELDS)


def _overlaid(key: str) -> bool:
    return key not in _KEPT_FROM_ENTRY


def _carries_content(entry: Mapping[str, object]) -> bool:
    return any(
        isinstance(value, (str, list, dict)) for key, value in entry.items() if key != "model" and _overlaid(key)
    )


def _entry_after_scan(entry: Mapping[str, object], scanned: Mapping[str, object]) -> Mapping[str, object]:
    return {
        key: scanned[key] if _overlaid(key) else value
        for key, value in entry.items()
        if not _overlaid(key) or key in scanned
    }


def _sets_a_param(entry: Mapping[str, object] | None) -> bool:
    return entry is not None and any(
        key in _ROUTER_PARAM_KEYS and not isinstance(value, list) for key, value in entry.items()
    )


def _is_target_list(field: str, entries: Sequence[object]) -> bool:
    if field != _TARGET_LIST_FIELD or not entries:
        return False
    entry_maps: Final = tuple(as_str_mapping(entry) for entry in entries)
    return all(isinstance(entry, str) for entry in entries) or (
        None not in entry_maps and any(_sets_a_param(entry) for entry in entry_maps)
    )


def _group_chain(entry: object) -> Sequence[object] | None:
    groups: Final = as_str_mapping(entry)
    return as_object_list(next(iter(groups.values()), None)) if groups is not None else None


def _dict_targets(chain: Sequence[object]) -> Iterator[Mapping[str, object]]:
    return (entry for target in chain if (entry := as_str_mapping(target)) is not None)


def _list_targets(field: str, value: object) -> Iterator[Mapping[str, object]]:
    entries: Final = as_object_list(value) or ()
    if _is_target_list(field, entries):
        yield from _dict_targets(entries)
        return
    for entry in entries:
        yield from _dict_targets(_group_chain(entry) or ())


def _fallback_sources(request: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    override: Final = as_str_mapping(request.get(ROUTER_SETTINGS_OVERRIDE_FIELD))
    return (request,) if override is None else (request, override)


def _request_fallback_targets(request: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
    for source in _fallback_sources(request):
        for field in REQUEST_FALLBACK_FIELDS:
            yield from _list_targets(field, source.get(field))


def has_content_fallback_entries(request: Mapping[str, object]) -> bool:
    return any(_carries_content(target) for target in _request_fallback_targets(request))


def _mapped_target(target: object, mapper: EntryMapper) -> object:
    entry: Final = as_str_mapping(target)
    return target if entry is None else mapper(entry)


def _mapped_group_map(entry: object, mapper: EntryMapper) -> object:
    groups: Final = as_str_mapping(entry)
    chain: Final = _group_chain(entry)
    if groups is None or chain is None:
        return entry
    return {**groups, next(iter(groups)): [_mapped_target(target, mapper) for target in chain]}


def _mapped_list(field: str, value: object, mapper: EntryMapper) -> object:
    entries: Final = as_object_list(value)
    if entries is None:
        return value
    if _is_target_list(field, entries):
        return [_mapped_target(target, mapper) for target in entries]
    return [_mapped_group_map(entry, mapper) for entry in entries]


def _mapped_fields(source: Mapping[str, object], mapper: EntryMapper) -> Mapping[str, object]:
    return {field: _mapped_list(field, source[field], mapper) for field in REQUEST_FALLBACK_FIELDS if field in source}


def map_request_fallback_targets(
    request: dict[str, object],  # mutable-ok: the proxy request payload, returned as a new dict
    mapper: EntryMapper,
) -> dict[str, object]:  # mutable-ok: the proxy request payload callers keep handing on
    override: Final = as_str_mapping(request.get(ROUTER_SETTINGS_OVERRIDE_FIELD))
    override_fields: Final = (
        {ROUTER_SETTINGS_OVERRIDE_FIELD: {**override, **_mapped_fields(override, mapper)}}
        if override is not None
        else {}
    )
    return {**request, **_mapped_fields(request, mapper), **override_fields}


@dataclass(frozen=True, slots=True)
class _EntryScan:
    request: dict[str, object]  # mutable-ok: the checked request payload, only read
    scanner: EntryScanner

    async def scanned_entry(self, entry: Mapping[str, object]) -> Mapping[str, object]:
        overlay: Final = {key: copy.deepcopy(value) for key, value in entry.items() if _overlaid(key)}
        base: Final[Mapping[str, object]] = independent_snapshot(
            {key: value for key, value in self.request.items() if key not in overlay}
        )
        scan_input: Final = {**base, **overlay}
        scanned: Final = await self.scanner(scan_input)
        return _entry_after_scan(entry, scan_input if scanned is None else scanned)


def _refused(content_entries: int, max_content_entries: int) -> HTTPException:
    return HTTPException(
        status_code=400,
        detail={
            "error": (
                f"Rejected Request: at most {max_content_entries} fallbacks entries can bring their own messages "
                f"or other content while guardrails run, and this request has {content_entries}."
            )
        },
    )


async def scan_request_fallback_entries(
    request: dict[str, object],  # mutable-ok: the proxy request payload, returned as-is or replaced
    scanner: EntryScanner,
    max_content_entries: int,
) -> dict[str, object]:  # mutable-ok: the proxy request payload callers keep handing on
    content_targets: Final = tuple(target for target in _request_fallback_targets(request) if _carries_content(target))
    if not content_targets:
        return request
    if len(content_targets) > max_content_entries:
        raise _refused(len(content_targets), max_content_entries)
    scan: Final = _EntryScan(request, scanner)
    scanned: Final = {id(target): await scan.scanned_entry(target) for target in content_targets}
    return map_request_fallback_targets(request, lambda entry: scanned.get(id(entry), entry))
