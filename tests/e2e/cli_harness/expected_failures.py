from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import pytest
from _pytest.mark.structures import ParameterSet


class MissingFeature(AssertionError):
    pass


def require_feature(present: bool, evidence: object) -> None:
    if not present:
        raise MissingFeature(evidence)


def with_expected_failures[SetupId: str](
    setups: tuple[ParameterSet, ...], reasons: Mapping[SetupId, str]
) -> tuple[ParameterSet, ...]:
    return tuple(_expected_to_fail(setup, reasons) for setup in setups)


def _expected_to_fail[SetupId: str](setup: ParameterSet, reasons: Mapping[SetupId, str]) -> ParameterSet:
    reason: Final = next((reason for setup_id, reason in reasons.items() if setup_id == setup.id), None)
    if reason is None:
        return setup
    expected_failure: Final = pytest.mark.xfail(strict=True, raises=MissingFeature, reason=reason)
    return pytest.param(*setup.values, id=setup.id, marks=(*setup.marks, expected_failure))
