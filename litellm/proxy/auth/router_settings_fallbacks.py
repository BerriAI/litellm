from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException
from pydantic import BaseModel, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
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
_MALFORMED_TARGET: Final = "Rejected Request: a fallback target must be a JSON object with string keys."


@dataclass(frozen=True, slots=True)
class FallbackTargetJudge:
    """Judges a fallback target from a key's or team's ``router_settings`` by the rules a request body's own
    fallback target gets, since the proxy lays those settings over the request after the body check ran."""

    general_settings: Mapping[str, object]
    llm_router: "Router | None"
    team_id: str | None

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
                )
        except ValueError as error:
            return str(error)
        return None


@dataclass(frozen=True, slots=True)
class _Kept:
    value: object
    refusals: tuple[str, ...] = field(default=())


@dataclass(frozen=True, slots=True)
class _Dropped:
    refusal: str


def _refusals_of(screened: _Kept | _Dropped) -> tuple[str, ...]:
    match screened:
        case _Kept(refusals=refusals):
            return refusals
        case _Dropped(refusal=refusal):
            return (refusal,)


def _is_target_map(entry: Mapping[str, object]) -> bool:
    values: Final = tuple(entry.values())
    return bool(values) and all(isinstance(value, list) for value in values)


def _screen_mapping(entry: Mapping[str, object], judge: FallbackTargetJudge, depth: int) -> _Kept | _Dropped:
    refusal: Final = None if _is_target_map(entry) else judge.refusal(entry)
    if refusal is not None:
        return _Dropped(refusal)
    if isinstance(entry.get("model"), str):
        return _Kept(entry)
    screened: Final = {key: _screen_list(value, judge, depth + 1) for key, value in entry.items()}
    return _Kept(
        {key: kept.value for key, kept in screened.items()},
        tuple(chain.from_iterable(kept.refusals for kept in screened.values())),
    )


def _screen_entry(entry: object, judge: FallbackTargetJudge, depth: int) -> _Kept | _Dropped:
    if isinstance(entry, Mapping):
        try:
            return _screen_mapping(_TARGET.validate_python(entry), judge, depth)
        except ValidationError:
            return _Dropped(_MALFORMED_TARGET)
    refusal: Final = judge.refusal(entry) if isinstance(entry, str) else None
    return _Kept(entry) if refusal is None else _Dropped(refusal)


def _screen_list(value: object, judge: FallbackTargetJudge, depth: int) -> _Kept:
    if not isinstance(value, list):
        return _Kept(value)
    if depth > 2 * litellm.ROUTER_MAX_FALLBACKS:
        return _Kept([], ("Rejected Request: fallback nesting exceeds the allowed validation depth.",))
    entries: Final = _ENTRIES.validate_python(value)
    screened: Final = tuple(_screen_entry(entry, judge, depth) for entry in entries)
    return _Kept(
        [kept.value for kept in screened if isinstance(kept, _Kept)],
        tuple(chain.from_iterable(map(_refusals_of, screened))),
    )


def _screen_settings(
    settings: Mapping[str, object], judge: FallbackTargetJudge
) -> tuple[Mapping[str, object], tuple[str, ...]]:
    screened: Final = {
        name: _screen_list(settings[name], judge, 0) for name in ROUTER_SETTINGS_FALLBACK_FIELDS if name in settings
    }
    refusals: Final = tuple(
        chain.from_iterable(
            tuple(f"router_settings.{name}: {refusal}" for refusal in kept.refusals) for name, kept in screened.items()
        )
    )
    return {**settings, **{name: kept.value for name, kept in screened.items()}}, refusals


def _is_proxy_admin(user: UserAPIKeyAuth | None) -> bool:
    return user is not None and user.user_role == LitellmUserRoles.PROXY_ADMIN


def router_settings_for_caller(
    settings: Mapping[str, object],
    caller: UserAPIKeyAuth,
    general_settings: Mapping[str, object],
    llm_router: "Router | None",
) -> Mapping[str, object]:
    if not any(name in settings for name in ROUTER_SETTINGS_FALLBACK_FIELDS) or _is_proxy_admin(caller):
        return settings
    kept, refusals = _screen_settings(settings, FallbackTargetJudge(general_settings, llm_router, caller.team_id))
    for refusal in refusals:
        verbose_proxy_logger.warning("Skipping a key or team fallback target: %s", refusal)
    return kept


def router_settings_fallback_refusal(
    router_settings: BaseModel | Mapping[str, object] | None,
    *,
    actor: UserAPIKeyAuth | None,
    team_id: str | None,
    general_settings: Mapping[str, object],
    llm_router: "Router | None",
) -> str | None:
    if router_settings is None or _is_proxy_admin(actor):
        return None
    settings: Final = (
        _TARGET.validate_python(router_settings.model_dump(exclude_none=True))
        if isinstance(router_settings, BaseModel)
        else router_settings
    )
    _, refusals = _screen_settings(settings, FallbackTargetJudge(general_settings, llm_router, team_id))
    if not refusals:
        return None
    return (
        f"{refusals[0]} A fallback target in key or team router_settings follows the request body rules, "
        "and only a proxy admin may set it otherwise."
    )


def reject_unsafe_router_settings_fallbacks(
    router_settings: BaseModel | Mapping[str, object] | None,
    *,
    actor: UserAPIKeyAuth | None,
    team_id: str | None,
    general_settings: Mapping[str, object],
    llm_router: "Router | None",
) -> None:
    refusal: Final = router_settings_fallback_refusal(
        router_settings, actor=actor, team_id=team_id, general_settings=general_settings, llm_router=llm_router
    )
    if refusal is not None:
        raise HTTPException(status_code=400, detail={"error": refusal})
