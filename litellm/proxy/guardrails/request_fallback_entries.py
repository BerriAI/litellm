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
from litellm.router_utils.fallback_event_handlers import check_non_standard_fallback_format

EntryScanner: TypeAlias = Callable[[dict[str, object]], Awaitable[Mapping[str, object] | None]]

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


@dataclass(frozen=True, slots=True)
class FallbackScanLimits:
    max_content_entries: int
    max_depth: int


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


def _refused(message: str) -> HTTPException:
    return HTTPException(status_code=400, detail={"error": f"Rejected Request: {message}"})


def _every_target_is_a_dict(entries: Sequence[object]) -> bool:
    return check_non_standard_fallback_format(list(entries))


def _group_chain(entry: object) -> object:
    groups: Final = as_str_mapping(entry)
    return next(iter(groups.values()), None) if groups is not None else None


def _list_targets(value: object, depth: int, limits: FallbackScanLimits) -> Iterator[Mapping[str, object]]:
    entries: Final = as_object_list(value)
    if entries is None:
        return
    if depth > limits.max_depth:
        raise _refused("fallback nesting exceeds the allowed validation depth.")
    if _every_target_is_a_dict(entries):
        yield from _chain_targets(entries, depth, limits)
        return
    for entry in entries:
        yield from _chain_targets(as_object_list(_group_chain(entry)) or (), depth + 1, limits)


def _chain_targets(chain: Sequence[object], depth: int, limits: FallbackScanLimits) -> Iterator[Mapping[str, object]]:
    for entry in (mapping for target in chain if (mapping := as_str_mapping(target)) is not None):
        yield entry
        for field in REQUEST_FALLBACK_FIELDS:
            yield from _list_targets(entry.get(field), depth + 1, limits)


def _request_targets(request: Mapping[str, object], limits: FallbackScanLimits) -> Iterator[Mapping[str, object]]:
    override: Final = as_str_mapping(request.get(ROUTER_SETTINGS_OVERRIDE_FIELD)) or {}
    for source in (request, override):
        for field in REQUEST_FALLBACK_FIELDS:
            yield from _list_targets(source.get(field), 0, limits)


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

    async def rebuilt_list(self, value: object) -> object:
        entries: Final = as_object_list(value)
        if entries is None:
            return value
        if _every_target_is_a_dict(entries):
            return await self._rebuilt_chain(entries)
        return [await self._rebuilt_group_map(entry) for entry in entries]

    async def _rebuilt_group_map(self, entry: object) -> object:
        groups: Final = as_str_mapping(entry)
        targets: Final = as_object_list(_group_chain(entry))
        if groups is None or targets is None:
            return entry
        group: Final = next(iter(groups))
        return {**groups, group: await self._rebuilt_chain(targets)}

    async def _rebuilt_chain(self, chain: Sequence[object]) -> list[object]:  # mutable-ok: the JSON list it replaces
        return [await self._rebuilt_target(target) for target in chain]

    async def _rebuilt_target(self, target: object) -> object:
        entry: Final = as_str_mapping(target)
        if entry is None:
            return target
        scanned: Final = await self.scanned_entry(entry) if _carries_content(entry) else dict(entry)
        nested: Final = {
            field: await self.rebuilt_list(scanned[field]) for field in REQUEST_FALLBACK_FIELDS if field in scanned
        }
        return {**scanned, **nested}

    async def rebuilt_fields(self, source: Mapping[str, object]) -> Mapping[str, object]:
        return {field: await self.rebuilt_list(source[field]) for field in REQUEST_FALLBACK_FIELDS if field in source}


async def scan_request_fallback_entries(
    request: dict[str, object],  # mutable-ok: the proxy request payload, returned as-is or replaced
    scanner: EntryScanner,
    limits: FallbackScanLimits,
) -> dict[str, object]:  # mutable-ok: the proxy request payload callers keep handing on
    content_entries: Final = sum(1 for target in _request_targets(request, limits) if _carries_content(target))
    if content_entries == 0:
        return request
    if content_entries > limits.max_content_entries:
        raise _refused(
            f"at most {limits.max_content_entries} fallbacks entries can bring their own messages or other content, "
            f"and this request has {content_entries}."
        )
    scan: Final = _EntryScan(request, scanner)
    root_fields: Final = await scan.rebuilt_fields(request)
    override: Final = as_str_mapping(request.get(ROUTER_SETTINGS_OVERRIDE_FIELD))
    override_fields: Final = (
        {ROUTER_SETTINGS_OVERRIDE_FIELD: {**override, **(await scan.rebuilt_fields(override))}}
        if override is not None
        else {}
    )
    return {**request, **root_fields, **override_fields}
