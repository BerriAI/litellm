from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from litellm.litellm_core_utils.core_helpers import (
    get_or_create_metadata_bucket,  # pyright: ignore[reportUnknownVariableType]  # it returns a bare dict
)
from litellm.types.utils import EmissaryFallbackReason

EMISSARY_ROUTE_STATE_METADATA_KEY: Final = "emissary_route_state"
_BUCKETS: Final = ("litellm_metadata", "metadata")


class EmissaryPick(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: str
    model_group: str
    confidence: float | None = None
    effort: str | None = None


class EmissaryRouteState(BaseModel):
    """One Emissary decision for one client request, carried on its internal metadata bucket."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    router_model_name: str
    strategy_key: str
    trace_id: str | None
    decision_id: str | None
    reason: str | None
    picks: tuple[EmissaryPick, ...] = Field(min_length=1)
    warnings: tuple[str, ...]
    fallback_reason: EmissaryFallbackReason | None
    error_status: int | None
    calls: int = Field(ge=0)


class _Bucket(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    emissary_route_state: EmissaryRouteState | None = None


def _stored(bucket: object) -> EmissaryRouteState | None:
    try:
        return _Bucket.model_validate(bucket).emissary_route_state
    except ValidationError:
        return None


def read_route_state(container: Mapping[str, object]) -> EmissaryRouteState | None:
    return next((state for state in map(_stored, map(container.get, _BUCKETS)) if state is not None), None)


def write_route_state(
    request_kwargs: dict[str, object],  # mutable-ok: the request kwargs the hook stamps
    state: EmissaryRouteState,
) -> None:
    get_or_create_metadata_bucket(request_kwargs)[1][EMISSARY_ROUTE_STATE_METADATA_KEY] = state.model_dump(mode="json")
