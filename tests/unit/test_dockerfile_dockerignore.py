import re
from pathlib import Path
from typing import Final

import pytest

DOCKERIGNORE: Final = Path(__file__).resolve().parents[2] / "litellm/deploy/docker/Dockerfile.dockerignore"


def _pattern_regex(pattern: str) -> re.Pattern[str]:
    parts: Final = re.split(r"(\*\*/|/\*\*|\*\*|\*|\?)", pattern.strip("/"))
    wildcards: Final = {"**/": "(?:.*/)?", "/**": "(?:/.*)?", "**": ".*", "*": "[^/]*", "?": "[^/]"}
    return re.compile("".join(wildcards.get(part, re.escape(part)) for part in parts))


def _matches(pattern: str, path: str) -> bool:
    regex: Final = _pattern_regex(pattern)
    parts: Final = path.split("/")
    return any(regex.fullmatch("/".join(parts[:end])) for end in range(1, len(parts) + 1))


def _excluded_from_context(path: str) -> bool:
    lines: Final = (line.strip() for line in DOCKERIGNORE.read_text().splitlines())
    patterns: Final = tuple(line for line in lines if line and not line.startswith("#"))
    matching: Final = tuple(p for p in patterns if _matches(p.removeprefix("!"), path))
    return bool(matching) and not matching[-1].startswith("!")


@pytest.mark.parametrize(
    "path",
    ["litellm/deploy/docker/build_admin_ui.sh", "litellm/deploy/docker/docker-entrypoint.sh"],
)
def test_default_build_context_keeps_the_scripts_the_image_runs(path: str):
    assert not _excluded_from_context(path)


@pytest.mark.parametrize(
    "path",
    ["litellm/deploy/docker/scan_bundled_crypto.sh", "litellm/deploy/docker/fips_elf_inventory.txt"],
)
def test_default_build_context_leaves_out_the_fips_scan_inputs(path: str):
    assert _excluded_from_context(path), (
        f"{path} is in the default build context, so COPY . . puts it in the standard builder image. "
        "FIPS builds get it from the fips-scan build context instead"
    )
