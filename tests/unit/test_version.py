import importlib.metadata
import runpy
from pathlib import Path
from typing import Final
from unittest.mock import patch

import pytest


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
        result: Final = runpy.run_path(str(Path(__file__).resolve().parents[2] / "litellm/_version.py"))
    assert result["version"] == expected


@pytest.mark.parametrize("core_version", ["1.2.3", "2.3.4"])
def test_version_rejects_overlapping_distributions(core_version: str) -> None:
    installed: Final = {"litellm": "1.2.3", "litellm-core": core_version}
    with patch("importlib.metadata.version", side_effect=installed.__getitem__):
        with pytest.raises(RuntimeError, match=r"litellm and litellm-core.*separate environments"):
            runpy.run_path(str(Path(__file__).resolve().parents[2] / "litellm/_version.py"))


def test_version_handles_unreadable_metadata() -> None:
    with patch("importlib.metadata.version", side_effect=ValueError("Invalid metadata")):
        result: Final = runpy.run_path(str(Path(__file__).resolve().parents[2] / "litellm/_version.py"))
    assert result["version"] == "unknown"


@pytest.mark.parametrize(
    ("requirements", "allowed"),
    [
        (["litellm-core[all]==1.2.3", "httpx>=0.28"], True),
        (["httpx>=0.28"], False),
        (None, False),
    ],
)
def test_version_accepts_litellm_only_when_it_installs_through_core(
    requirements: list[str] | None, allowed: bool
) -> None:
    installed: Final = {"litellm": "1.2.3", "litellm-core": "1.2.3"}
    version_path: Final = str(Path(__file__).resolve().parents[2] / "litellm/_version.py")
    with (
        patch("importlib.metadata.version", side_effect=installed.__getitem__),
        patch("importlib.metadata.requires", return_value=requirements),
    ):
        if allowed:
            assert runpy.run_path(version_path)["version"] == "1.2.3"
        else:
            with pytest.raises(RuntimeError, match=r"litellm and litellm-core.*separate environments"):
                runpy.run_path(version_path)
