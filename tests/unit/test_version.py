import importlib.metadata
import runpy
from typing import Final
from unittest.mock import patch

import pytest

from litellm import _version


@pytest.mark.parametrize(
    ("installed", "expected"),
    [
        ({"litellm": "1.2.3"}, "1.2.3"),
        ({"litellm-core": "2.3.4"}, "2.3.4"),
        ({}, "unknown"),
    ],
)
def test_version_uses_installed_distribution(installed: dict[str, str], expected: str) -> None:
    def lookup(name: str) -> str:
        if name not in installed:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed[name]

    with patch("importlib.metadata.version", side_effect=lookup):
        result: Final = runpy.run_path(_version.__file__)
    assert result["version"] == expected


@pytest.mark.parametrize("core_version", ["1.2.3", "2.3.4"])
def test_version_rejects_overlapping_distributions(core_version: str) -> None:
    installed: Final = {"litellm": "1.2.3", "litellm-core": core_version}
    with patch("importlib.metadata.version", side_effect=installed.__getitem__):
        with pytest.raises(RuntimeError, match=r"litellm and litellm-core.*separate environments"):
            runpy.run_path(_version.__file__)


def test_version_handles_unreadable_metadata() -> None:
    with patch("importlib.metadata.version", side_effect=ValueError("Invalid metadata")):
        result: Final = runpy.run_path(_version.__file__)
    assert result["version"] == "unknown"
