import sys
import warnings
from typing import Final

import pytest

from litellm import _process_defaults
from litellm._process_defaults import (
    PYTHON_310_REMOVAL_DATE,
    apply_process_defaults,
    python_310_deprecation_message,
)


def test_python_310_gets_a_message_naming_the_removal_date_and_the_new_floor() -> None:
    message: Final = python_310_deprecation_message((3, 10))

    assert message is not None
    assert PYTHON_310_REMOVAL_DATE in message
    assert "Python 3.11 or newer" in message
    assert "https://docs.litellm.ai/docs/troubleshoot/python_310_deprecation" in message


@pytest.mark.parametrize("python_version", [(3, 11), (3, 12), (3, 13), (3, 14), (3, 15)])
def test_supported_python_versions_get_no_message(python_version: tuple[int, int]) -> None:
    assert python_310_deprecation_message(python_version) is None


@pytest.mark.parametrize(("python_version", "warns"), [((3, 10), True), ((3, 11), False), ((3, 14), False)])
def test_process_defaults_warn_only_on_python_310(
    monkeypatch: pytest.MonkeyPatch, python_version: tuple[int, int], warns: bool
) -> None:
    monkeypatch.setenv("LITELLM_MODE", "PRODUCTION")
    monkeypatch.setattr(sys, "version_info", (*python_version, 0, "final", 0))
    monkeypatch.setattr(_process_defaults, "_shown_deprecation_messages", set())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        apply_process_defaults()
        apply_process_defaults()

    messages: Final = [str(warning.message) for warning in caught if warning.category is FutureWarning]
    assert messages == ([python_310_deprecation_message((3, 10))] if warns else [])
