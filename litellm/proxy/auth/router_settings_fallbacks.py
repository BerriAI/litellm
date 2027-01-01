import json
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING, Final

from cachetools import TTLCache
from fastapi import HTTPException
from pydantic import BaseModel, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.proxy.auth.auth_utils import (
    fallback_target_model_name,
    is_request_body_safe,
    reject_url_valued_fallback_target,
)

if TYPE_CHECKING:
    from litellm.router import Router

ROUTER_SETTINGS_FALLBACK_FIELDS: Final = ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks")
_TARGET: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_ENTRIES: Final[TypeAdapter[Sequence[object]]] = TypeAdapter(Sequence[object])
_OBJECT: Final[TypeAdapter[object]] = TypeAdapter(object)
_MALFORMED_TARGET: Final = "Rejected Request: a fallback target must be a JSON object with string keys."
_TOO_DEEP: Final = "Rejected Request: fallback nesting exceeds the allowed validation depth."
_SCREENED_TTL_SECONDS: Final = 60


class RouterSettingsFallbackRefused(HTTPException):
    pass


@dataclass(frozen=True, slots=True)
class FallbackTargetJudge:
    """Judges a fallback target from a key's or team's ``router_settings`` by the rules a request body's own
    fallback target gets, since the proxy lays those settings over the request after the body check ran."""

    general_settings: Mapping[str, object]
    llm_router: "Router | None"
    team_id: str | None
    admits_stored_credential_name: bool

    def refusal(self, target: str | Mapping[str, object]) -> str | None:
        name: Final = fallback_target_model_name(target)
        try:
            if name is not None:
                reject_url_valued_fallback_target(name)
            if isinstance(target, Mapping):
                is_request_body_safe(
                    request_body=target,
                    general_settings=self.general_settings,
                    llm_router=self.llm_router,
                    model=name or "",
                    team_id=self.team_id,
                    admits_stored_credential_name=self.admits_stored_credential_name,
                )
        except ValueError as error:
            return str(error)
        return None

    def stripped(self, target: Mapping[str, object]) -> Mapping[str, object] | None:
        name: Final = fallback_target_model_name(target)
        if name is None or self.refusal(name) is not None:
            return None
        kept: Final = {
            key: value
            for key, value in target.items()
            if key == "model" or self.refusal({"model": name, key: value}) is None
        }
        return kept if self.refusal(kept) is None else None


@dataclass(frozen=True, slots=True)
class _Refused:
    target: str
    reason: str


@dataclass(frozen=True, slots=True)
class _Kept:
    value: object
    refused: tuple[_Refused, ...] = field(default=())


@dataclass(frozen=True, slots=True)
class _Dropped:
    refused: tuple[_Refused, ...]


def _fingerprint(target: object) -> str:
    return json.dumps(target, sort_keys=True, default=str)


def _ordered_json(value: object) -> str:
    return json.dumps(value, default=str)


def _is_target_map(entry: Mapping[str, object]) -> bool:
    values: Final = tuple(entry.values())
    return bool(values) and all(isinstance(value, list) for value in values)


def _judged_target(target: str | Mapping[str, object], judge: FallbackTargetJudge) -> _Kept | _Dropped:
    reason: Final = judge.refusal(target)
    if reason is None:
        return _Kept(target)
    refused: Final = (_Refused(_fingerprint(target), reason),)
    replacement: Final = judge.stripped(target) if isinstance(target, Mapping) else None
    return _Dropped(refused) if replacement is None else _Kept(replacement, refused)


def _with_refused(screened: _Kept | _Dropped, refused: tuple[_Refused, ...]) -> _Kept | _Dropped:
    match screened:
        case _Kept(value=value, refused=own):
            return _Kept(value, (*own, *refused))
        case _Dropped(refused=own):
            return _Dropped((*own, *refused))


def _screen_mapping(
    entry: Mapping[str, object], judge: FallbackTargetJudge, depth: int, *, in_target_list: bool
) -> _Kept | _Dropped:
    if in_target_list and isinstance(entry.get("model"), str):
        return _judged_target(entry, judge)
    chain_keys: Final = tuple(entry) if _is_target_map(entry) else tuple(entry)[:1]
    nested: Final = {key: _screen_list(entry[key], judge, depth + 1, targets=True) for key in chain_keys}
    rebuilt: Final = {key: nested[key].value if key in nested else value for key, value in entry.items()}
    nested_refused: Final = tuple(chain.from_iterable(kept.refused for kept in nested.values()))
    if _is_target_map(entry):
        chains: Final = {key: value for key, value in rebuilt.items() if value or not entry[key]}
        return _Kept(chains, nested_refused) if chains else _Dropped(nested_refused)
    return _with_refused(_judged_target(rebuilt, judge), nested_refused)


def _screen_entry(entry: object, judge: FallbackTargetJudge, depth: int, *, in_target_list: bool) -> _Kept | _Dropped:
    if isinstance(entry, Mapping):
        try:
            return _screen_mapping(_TARGET.validate_python(entry), judge, depth, in_target_list=in_target_list)
        except ValidationError:
            return _Dropped((_Refused(_fingerprint(_OBJECT.validate_python(entry)), _MALFORMED_TARGET),))
    if isinstance(entry, str):
        return _judged_target(entry, judge)
    return _Kept(entry)


def _screen_list(value: object, judge: FallbackTargetJudge, depth: int, *, targets: bool) -> _Kept:
    if not isinstance(value, list):
        return _Kept(value)
    entries: Final = _ENTRIES.validate_python(value)
    if depth > 2 * litellm.ROUTER_MAX_FALLBACKS:
        return _Kept(list[object](), (_Refused(_fingerprint(entries), _TOO_DEEP),))
    screened: Final = tuple(_screen_entry(entry, judge, depth, in_target_list=targets) for entry in entries)
    return _Kept(
        [kept.value for kept in screened if isinstance(kept, _Kept)],
        tuple(chain.from_iterable(kept.refused for kept in screened)),
    )


def _screen_fields(settings: Mapping[str, object], judge: FallbackTargetJudge) -> Mapping[str, _Kept]:
    return {
        name: _screen_list(settings[name], judge, 0, targets=False)
        for name in ROUTER_SETTINGS_FALLBACK_FIELDS
        if name in settings
    }


def _named_refusals(settings: Mapping[str, object], judge: FallbackTargetJudge) -> tuple[tuple[str, _Refused], ...]:
    return tuple(
        chain.from_iterable(
            ((name, refused) for refused in kept.refused) for name, kept in _screen_fields(settings, judge).items()
        )
    )


def _settings_mapping(value: object) -> Mapping[str, object]:
    plain: Final = value.model_dump(exclude_none=True) if isinstance(value, BaseModel) else value
    try:
        return _TARGET.validate_json(plain) if isinstance(plain, str) else _TARGET.validate_python(plain)
    except ValidationError:
        return {}


@dataclass(frozen=True, slots=True)
class _Screened:
    router: "Callable[[], Router | None]"
    fields_json: str


def _no_router() -> None:
    return None


def _router_ref(llm_router: "Router | None") -> "Callable[[], Router | None]":
    return _no_router if llm_router is None else weakref.ref(llm_router)


_SCREENED: Final = TTLCache[str, _Screened](maxsize=1000, ttl=_SCREENED_TTL_SECONDS)


def _cache_key(fields: Mapping[str, object], judge: FallbackTargetJudge) -> str:
    general_settings: Final = judge.general_settings
    return _ordered_json(
        (
            fields,
            judge.team_id,
            judge.admits_stored_credential_name,
            general_settings.get("allow_client_side_credentials"),
            general_settings.get("allowed_client_side_s3_buckets"),
            general_settings.get("allowed_client_side_s3_endpoint_urls"),
            getattr(litellm, "provider_url_destination_allowed_hosts", None),
            id(judge.llm_router),
        )
    )


def router_settings_with_safe_fallbacks(
    settings: Mapping[str, object],
    *,
    team_id: str | None,
    admits_stored_credential_name: bool,
    general_settings: Mapping[str, object],
    llm_router: "Router | None",
) -> Mapping[str, object]:
    fields: Final = {name: settings[name] for name in ROUTER_SETTINGS_FALLBACK_FIELDS if name in settings}
    if not fields:
        return settings
    judge: Final = FallbackTargetJudge(general_settings, llm_router, team_id, admits_stored_credential_name)
    cache_key: Final = _cache_key(fields, judge)
    cached: Final = _SCREENED.get(cache_key)
    if cached is not None and cached.router() is llm_router:
        return {**settings, **_TARGET.validate_json(cached.fields_json)}
    screened: Final = _screen_fields(fields, judge)
    for name, kept in screened.items():
        for refused in kept.refused:
            verbose_proxy_logger.warning("Ignoring a key or team fallback target in %s: %s", name, refused.reason)
    kept_fields: Final = {name: kept.value for name, kept in screened.items()}
    _SCREENED[cache_key] = _Screened(_router_ref(llm_router), _ordered_json(kept_fields))
    return {**settings, **kept_fields}


def router_settings_fallback_refusal(
    router_settings: BaseModel | Mapping[str, object] | None,
    *,
    stored_row: BaseModel | Mapping[str, object] | None = None,
    team_id: str | None,
    admits_stored_credential_name: bool,
    general_settings: Mapping[str, object],
    llm_router: "Router | None",
) -> str | None:
    if router_settings is None:
        return None
    judge: Final = FallbackTargetJudge(general_settings, llm_router, team_id, admits_stored_credential_name)
    refused: Final = _named_refusals(_settings_mapping(router_settings), judge)
    if not refused:
        return None
    stored: Final = _settings_mapping(_settings_mapping(stored_row).get("router_settings"))
    already_saved: Final = frozenset(saved.target for _, saved in _named_refusals(stored, judge))
    new: Final = tuple((name, target) for name, target in refused if target.target not in already_saved)
    if not new:
        return None
    name, first = new[0]
    return (
        f"router_settings.{name}: {first.reason} A fallback target in key or team router_settings follows the "
        "request body rules. To fall back to another endpoint, region, role, or credential, add a model_list "
        "deployment that sets it and name that deployment as the fallback target."
    )


def reject_unsafe_router_settings_fallbacks(
    router_settings: BaseModel | Mapping[str, object] | None,
    *,
    stored_row: BaseModel | Mapping[str, object] | None = None,
    team_id: str | None,
    admits_stored_credential_name: bool,
    general_settings: Mapping[str, object],
    llm_router: "Router | None",
) -> None:
    refusal: Final = router_settings_fallback_refusal(
        router_settings,
        stored_row=stored_row,
        team_id=team_id,
        admits_stored_credential_name=admits_stored_credential_name,
        general_settings=general_settings,
        llm_router=llm_router,
    )
    if refusal is not None:
        raise RouterSettingsFallbackRefused(status_code=400, detail={"error": refusal})
