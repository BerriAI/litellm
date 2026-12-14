"""Classifies a /key/update request's budget edits as tightening or loosening the key's stored limits."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.duration_parser import normalize_duration
from litellm.models.team import BudgetLimitEntry
from litellm.models.verification_token import LiteLLM_VerificationToken
from litellm.proxy._types import UpdateKeyRequest


@dataclass(frozen=True, slots=True)
class KeyBudgetUnchanged:
    kind: Literal["unchanged"] = "unchanged"


@dataclass(frozen=True, slots=True)
class KeyBudgetTightened:
    kind: Literal["tightened"] = "tightened"


@dataclass(frozen=True, slots=True)
class KeyBudgetLoosened:
    kind: Literal["loosened"] = "loosened"


@dataclass(frozen=True, slots=True)
class KeyBudgetAdminOnly:
    kind: Literal["admin_only"] = "admin_only"


KeyBudgetChange: TypeAlias = KeyBudgetUnchanged | KeyBudgetTightened | KeyBudgetLoosened | KeyBudgetAdminOnly

_FieldChange: TypeAlias = Literal["unchanged", "tightened", "loosened"]

SELF_SERVE_BUDGET_POLICY_SETTING: Final = "self_serve_budget_policy"
SelfServeBudgetPolicy: TypeAlias = Literal["disabled", "lower_only", "ceiling"]

_STORED_WINDOWS: Final = TypeAdapter(list[BudgetLimitEntry])
_STORED_METADATA: Final = TypeAdapter(dict[str, object])
_POLICY: Final[TypeAdapter[SelfServeBudgetPolicy]] = TypeAdapter(SelfServeBudgetPolicy)


def resolve_self_serve_budget_policy(general_settings: Mapping[str, object]) -> SelfServeBudgetPolicy:
    configured: Final = general_settings.get(SELF_SERVE_BUDGET_POLICY_SETTING, "disabled")
    try:
        return _POLICY.validate_python(configured)
    except ValidationError:
        verbose_proxy_logger.warning(
            "general_settings.%s=%r is not one of disabled, lower_only, ceiling; using disabled",
            SELF_SERVE_BUDGET_POLICY_SETTING,
            configured,
        )
        return "disabled"


def _max_budget_change(data: UpdateKeyRequest, existing: LiteLLM_VerificationToken) -> _FieldChange:
    if "max_budget" not in data.model_fields_set or data.max_budget == existing.max_budget:
        return "unchanged"
    if data.max_budget is None:
        return "loosened"
    if existing.max_budget is None or data.max_budget < existing.max_budget:
        return "tightened"
    return "loosened"


def _duration(window: BudgetLimitEntry) -> str:
    return window.budget_duration


def _caps_by_duration(windows: Sequence[BudgetLimitEntry]) -> Mapping[str, float]:
    grouped: Final = groupby(sorted(windows, key=_duration), key=_duration)
    return MappingProxyType({duration: min(w.max_budget for w in group) for duration, group in grouped})


def _stored_caps(existing: LiteLLM_VerificationToken) -> Mapping[str, float] | None:
    try:
        return _caps_by_duration(_STORED_WINDOWS.validate_python(existing.budget_limits or []))
    except ValidationError:
        return None


def _budget_limits_change(data: UpdateKeyRequest, existing: LiteLLM_VerificationToken) -> _FieldChange:
    """
    Window spend counters are keyed by the exact `budget_duration` string, so a window only
    counts as kept when the same string survives with a cap no higher than before.
    """
    if "budget_limits" not in data.model_fields_set:
        return "unchanged"
    stored: Final = _stored_caps(existing)
    if stored is None:
        return "loosened"
    requested: Final = _caps_by_duration(data.budget_limits or ())
    kept_or_lowered: Final = all(d in requested and requested[d] <= cap for d, cap in stored.items())
    return "tightened" if kept_or_lowered else "loosened"


def _reset_schedule(budget_duration: str | None) -> str | None:
    return None if budget_duration is None else normalize_duration(budget_duration)


def _changes_budget_duration(data: UpdateKeyRequest, existing: LiteLLM_VerificationToken) -> bool:
    return "budget_duration" in data.model_fields_set and _reset_schedule(data.budget_duration) != _reset_schedule(
        existing.budget_duration
    )


def _changes_budget_id(data: UpdateKeyRequest, existing: LiteLLM_VerificationToken) -> bool:
    return "budget_id" in data.model_fields_set and data.budget_id != existing.budget_id


def _metadata_fields(metadata: object) -> Mapping[str, object]:
    return _STORED_METADATA.validate_python(metadata) if isinstance(metadata, dict) else {}


def _changes_temp_budget(data: UpdateKeyRequest, existing: LiteLLM_VerificationToken) -> bool:
    """
    The temp fields reach stored metadata from the top-level request fields and from `metadata` itself.
    A null one never raises the budget, so only a sent value that differs from the stored one counts.
    """
    stored: Final = _metadata_fields(existing.metadata)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # stored metadata is a bare dict
    nested: Final = _metadata_fields(data.metadata)
    expiry: Final = None if data.temp_budget_expiry is None else data.temp_budget_expiry.isoformat()
    sent: Final = (
        ("temp_budget_increase", data.temp_budget_increase),
        ("temp_budget_expiry", expiry),
        ("temp_budget_increase", nested.get("temp_budget_increase")),
        ("temp_budget_expiry", nested.get("temp_budget_expiry")),
    )
    return any(value is not None and value != stored.get(field) for field, value in sent)


def _budget_duration_change(data: UpdateKeyRequest, existing: LiteLLM_VerificationToken) -> _FieldChange:
    """
    Any new `budget_duration` restarts the reset schedule from now, so only clearing it tightens the
    stored `max_budget`. A key with no `max_budget` has no cap for the schedule to reset.
    """
    if existing.max_budget is None or not _changes_budget_duration(data, existing):
        return "unchanged"
    return "tightened" if data.budget_duration is None else "loosened"


@dataclass(frozen=True, slots=True)
class EffectiveKeyBudget:
    max_budget: float | None
    budget_limits: tuple[BudgetLimitEntry, ...]


def stored_budget_windows(existing: LiteLLM_VerificationToken) -> tuple[BudgetLimitEntry, ...]:
    """The key's stored windows, or none when the column holds something the window model cannot read."""
    try:
        return tuple(_STORED_WINDOWS.validate_python(existing.budget_limits or []))
    except ValidationError:
        return ()


def effective_key_budget(data: UpdateKeyRequest, existing: LiteLLM_VerificationToken) -> EffectiveKeyBudget:
    """The budget the key would carry after the update, with omitted fields keeping their stored values."""
    max_budget: Final = data.max_budget if "max_budget" in data.model_fields_set else existing.max_budget
    if "budget_limits" in data.model_fields_set:
        return EffectiveKeyBudget(max_budget=max_budget, budget_limits=tuple(data.budget_limits or ()))
    return EffectiveKeyBudget(max_budget=max_budget, budget_limits=stored_budget_windows(existing))


def classify_key_budget_change(data: UpdateKeyRequest, existing: LiteLLM_VerificationToken) -> KeyBudgetChange:
    overrides_linked_budget: Final = existing.budget_id is not None and (
        _max_budget_change(data, existing) != "unchanged" or _changes_budget_duration(data, existing)
    )
    if (
        data.spend is not None
        or "soft_budget" in data.model_fields_set
        or overrides_linked_budget
        or _changes_budget_id(data, existing)
        or _changes_temp_budget(data, existing)
    ):
        return KeyBudgetAdminOnly()
    changes: Final = frozenset(
        (
            _max_budget_change(data, existing),
            _budget_limits_change(data, existing),
            _budget_duration_change(data, existing),
        )
    )
    if "loosened" in changes:
        return KeyBudgetLoosened()
    if "tightened" in changes:
        return KeyBudgetTightened()
    return KeyBudgetUnchanged()
