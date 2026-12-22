"""The ``weight``, ``rpm`` and ``tpm`` a deployment is written with, and which of them the router cannot balance load with."""

import math
from collections.abc import Mapping
from typing import Final

_ROUTING_METRICS: Final = ("weight", "rpm", "tpm")


def _reads_as_negative_or_non_finite(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return False
    try:
        number: Final = float(value)
    except (ValueError, OverflowError):
        return False
    return not math.isfinite(number) or number < 0


def invalid_routing_metrics(params: Mapping[str, object]) -> tuple[str, ...]:
    """The ``weight``, ``rpm`` and ``tpm`` of these params the router cannot balance load with."""
    return tuple(metric for metric in _ROUTING_METRICS if _reads_as_negative_or_non_finite(params.get(metric)))


def routing_metric_error(params: Mapping[str, object]) -> str | None:
    """Why the router cannot balance load with these params' ``weight``, ``rpm`` or ``tpm``, if it cannot."""
    return next(
        (
            f"{metric} is {params[metric]!r}, and the router only balances load with finite values of 0 or more. "
            "Set it to 0 or more, or remove it."
            for metric in invalid_routing_metrics(params)
        ),
        None,
    )
