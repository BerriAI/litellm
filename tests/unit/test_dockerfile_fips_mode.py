import re
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pytest

DOCKERFILE: Final = Path(__file__).resolve().parents[2] / "litellm/deploy/docker/Dockerfile"

_FROM: Final = re.compile(r"^FROM\s+(?:--\S+\s+)*(\S+)(?:\s+AS\s+(\S+))?\s*$", re.MULTILINE | re.IGNORECASE)
_ENV: Final = re.compile(r"^ENV\s+(.+)$", re.MULTILINE)


def _env_value(body: str, name: str) -> str | None:
    """The value the last ENV instruction in a stage body gives name, or None when none sets it."""
    joined: Final = body.replace("\\\n", " ")
    values: Final = tuple(
        value.strip('"')
        for instruction in _ENV.findall(joined)
        for key, _, value in (pair.partition("=") for pair in instruction.split())
        if key == name
    )
    return values[-1] if values else None


def _image_env(name: str, flavor: str) -> str | None:
    """The value of name in the environment of the image the Dockerfile builds for flavor."""
    text: Final = re.sub(r"\$\{?FLAVOR\}?", flavor, DOCKERFILE.read_text())
    matches: Final = tuple(_FROM.finditer(text))
    ends: Final = (*(match.start() for match in matches[1:]), len(text))
    stages: Final[Mapping[str, tuple[str, str]]] = MappingProxyType(
        {
            match.group(2): (match.group(1), text[match.end() : end])
            for match, end in zip(matches, ends)
            if match.group(2)
        }
    )
    stage: str | None = matches[-1].group(2)
    while stage in stages:
        base, body = stages[stage]
        value = _env_value(body, name)
        if value is not None:
            return value
        stage = base
    return None


@pytest.mark.parametrize(("flavor", "expected"), [("fips", "true"), ("standard", None)])
def test_only_the_fips_image_turns_on_fips_mode(flavor: str, expected: str | None):
    assert _image_env("LITELLM_FIPS_MODE", flavor) == expected
