import copy
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Final, TypeAlias

from litellm.constants import SERVER_STREAMING_CLASSIFICATION_KEY
from litellm.integrations.custom_guardrail import MCP_SERVER_GUARDRAILS_KEY
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, independent_snapshot
from litellm.proxy.auth.auth_utils import (
    REQUEST_FALLBACK_FIELDS,
    ROUTER_SETTINGS_OVERRIDE_FIELD,
    fallback_entry_is_target,
    fallback_entry_nested_keys,
    iter_request_fallback_targets,
    reject_deep_fallback_nesting,
)
from litellm.proxy.litellm_pre_call_utils import UNTRUSTED_ROOT_CONTROL_FIELDS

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


def _overlaid(key: str) -> bool:
    return key not in _KEPT_FROM_ENTRY


def _carries_content(entry: Mapping[str, object]) -> bool:
    return any(
        isinstance(value, (str, list, dict)) for key, value in entry.items() if key != "model" and _overlaid(key)
    )


def _is_scanned_target(target: str | Mapping[str, object]) -> bool:
    return not isinstance(target, str) and _carries_content(target)


def _entry_after_scan(entry: Mapping[str, object], scanned: Mapping[str, object]) -> Mapping[str, object]:
    return {
        key: scanned[key] if _overlaid(key) else value
        for key, value in entry.items()
        if not _overlaid(key) or key in scanned
    }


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

    async def rebuilt_targets(self, value: object, depth: int) -> object:
        reject_deep_fallback_nesting(depth)
        targets: Final = as_object_list(value)
        if targets is None:
            return value
        return [await self._rebuilt_target(target, depth) for target in targets]

    async def _rebuilt_target(self, target: object, depth: int) -> object:
        entry: Final = as_str_mapping(target)
        if entry is None:
            return target
        scanned: Final = (
            await self.scanned_entry(entry)
            if fallback_entry_is_target(entry) and _carries_content(entry)
            else dict(entry)
        )
        nested: Final = {
            key: await self.rebuilt_targets(scanned[key], depth + 1)
            for key in fallback_entry_nested_keys(entry)
            if key in scanned
        }
        return {**scanned, **nested}

    async def rebuilt_fields(self, source: Mapping[str, object]) -> Mapping[str, object]:
        return {
            field: await self.rebuilt_targets(source[field], 0) for field in REQUEST_FALLBACK_FIELDS if field in source
        }


async def scan_request_fallback_entries(
    request: dict[str, object],  # mutable-ok: the proxy request payload, returned as-is or replaced
    scanner: EntryScanner,
) -> dict[str, object]:  # mutable-ok: the proxy request payload callers keep handing on
    if not any(_is_scanned_target(target) for target in iter_request_fallback_targets(request)):
        return request
    scan: Final = _EntryScan(request, scanner)
    root_fields: Final = await scan.rebuilt_fields(request)
    override: Final = as_str_mapping(request.get(ROUTER_SETTINGS_OVERRIDE_FIELD))
    override_fields: Final = (
        {ROUTER_SETTINGS_OVERRIDE_FIELD: {**override, **(await scan.rebuilt_fields(override))}}
        if override is not None
        else {}
    )
    return {**request, **root_fields, **override_fields}
