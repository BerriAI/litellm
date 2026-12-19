"""Per-deployment cadence for the background health check loop.

A deployment's ``model_info.health_check_interval`` (seconds) overrides
``general_settings.health_check_interval`` for that deployment. Each tick probes
only the deployments that are due, so one loop serves every cadence.
"""

import hashlib
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping

_DUE_TOLERANCE_SECONDS: Final = 1.0


def deployment_key(deployment: Mapping[str, object]) -> str:
    ident: Final = (as_str_mapping(deployment.get("model_info")) or {}).get("id")
    if ident:
        return str(ident)
    model: Final = (as_str_mapping(deployment.get("litellm_params")) or {}).get("model")
    return f"{deployment.get('model_name')}:{model}"


def deployment_interval(deployment: Mapping[str, object], default_interval: int) -> int:
    override: Final = (as_str_mapping(deployment.get("model_info")) or {}).get("health_check_interval")
    if override is None:
        return default_interval
    if isinstance(override, int) and not isinstance(override, bool) and override > 0:
        return override
    verbose_proxy_logger.warning(
        "background_health_check_invalid_interval deployment=%s health_check_interval=%r "
        "must be a positive integer number of seconds; using %ss",
        deployment_key(deployment),
        override,
        default_interval,
    )
    return default_interval


@dataclass(frozen=True, slots=True)
class DueDeployments:
    """The deployments to probe this tick, the shortest interval among them, and a digest naming the subset.

    ``scope`` is None when every enabled deployment is due, so a full tick shares and persists its
    results exactly as the single-interval loop always has.
    """

    deployments: tuple[Mapping[str, object], ...]
    window_seconds: int
    scope: str | None


def _scope_digest(keys: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()[:16]


class BackgroundHealthCheckSchedule:
    """Tracks when each deployment is next due. The global interval is passed per call since a config update can change it."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock: Final = clock
        self._next_due: Mapping[str, float] = MappingProxyType({})

    def due(self, enabled: Sequence[Mapping[str, object]], default_interval: int) -> DueDeployments:
        horizon: Final = self._clock() + _DUE_TOLERANCE_SECONDS
        due: Final = tuple(d for d in enabled if self._next_due.get(deployment_key(d), horizon) <= horizon)
        return DueDeployments(
            deployments=due,
            window_seconds=min((deployment_interval(d, default_interval) for d in due), default=default_interval),
            scope=None if len(due) == len(enabled) else _scope_digest(deployment_key(d) for d in due),
        )

    def record_checked(
        self,
        probed: Sequence[Mapping[str, object]],
        enabled: Sequence[Mapping[str, object]],
        default_interval: int,
    ) -> None:
        """Start each probed deployment's next interval now, and forget deployments no longer enabled."""
        now: Final = self._clock()
        enabled_keys: Final = frozenset(deployment_key(d) for d in enabled)
        self._next_due = MappingProxyType(
            {
                **{key: at for key, at in self._next_due.items() if key in enabled_keys},
                **{deployment_key(d): now + deployment_interval(d, default_interval) for d in probed},
            }
        )

    def seconds_until_next_due(self, enabled: Sequence[Mapping[str, object]], default_interval: int) -> float:
        """How long to sleep before the next tick, never longer than the global interval."""
        now: Final = self._clock()
        next_due: Final = min((self._next_due.get(deployment_key(d), now) for d in enabled), default=None)
        if next_due is None:
            return float(default_interval)
        return min(max(next_due - now, 0.0), float(default_interval))


def merge_endpoints(
    previous: object,
    fresh: Sequence[object],
    keep_ids: frozenset[str],
) -> tuple[object, ...]:
    """``fresh`` plus the previous results of deployments in ``keep_ids``, i.e. enabled ones not probed this tick."""
    kept: Final = tuple(
        endpoint
        for endpoint in as_object_list(previous) or ()
        if (as_str_mapping(endpoint) or {}).get("model_id") in keep_ids
    )
    return (*kept, *fresh)
