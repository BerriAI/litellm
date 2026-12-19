import re
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pytest

DOCKER_DIR: Final = Path(__file__).resolve().parents[2] / "litellm/deploy/docker"
DOCKERIGNORE: Final = DOCKER_DIR / "Dockerfile.dockerignore"

_FROM: Final = re.compile(r"^FROM\s+(?:--\S+\s+)*(\S+)(?:\s+AS\s+(\S+))?\s*$", re.MULTILINE | re.IGNORECASE)
_COPY_FROM: Final = re.compile(r"--from=(\S+)")
_RUNNABLE: Final = re.compile(r"^(?:ENTRYPOINT|EXPOSE)\s", re.MULTILINE)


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
    [
        "litellm/deploy/docker/build_admin_ui.sh",
        "litellm/deploy/docker/docker-entrypoint.sh",
        "litellm/deploy/docker/liteadmin-overrides.txt",
    ],
)
def test_default_build_context_keeps_the_files_the_image_build_reads(path: str):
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


def _fips_stages() -> Mapping[str, tuple[str, frozenset[str], bool]]:
    text: Final = re.sub(r"\$\{?FLAVOR\}?", "fips", (DOCKER_DIR / "Dockerfile").read_text())
    matches: Final = tuple(_FROM.finditer(text))
    bodies: Final = tuple(
        text[match.end() : end] for match, end in zip(matches, (*(m.start() for m in matches[1:]), len(text)))
    )
    return MappingProxyType(
        {
            match.group(2) or f"stage {index}": (
                match.group(1),
                frozenset(_COPY_FROM.findall(body)),
                bool(_RUNNABLE.search(body)),
            )
            for index, (match, body) in enumerate(zip(matches, bodies))
        }
    )


def _is_runnable(stages: Mapping[str, tuple[str, frozenset[str], bool]], name: str) -> bool:
    if name not in stages:
        return False
    base, _, runnable = stages[name]
    return runnable or _is_runnable(stages, base)


def _depends_on(stages: Mapping[str, tuple[str, frozenset[str], bool]], name: str, goal: str) -> bool:
    if name == goal:
        return True
    if name not in stages:
        return False
    base, copied_from, _ = stages[name]
    return any(_depends_on(stages, parent, goal) for parent in (base, *copied_from))


def test_every_runnable_fips_image_runs_the_fips_scan():
    stages: Final = _fips_stages()
    runnable: Final = tuple(name for name in stages if _is_runnable(stages, name))

    assert runnable, "no FLAVOR=fips stage sets an ENTRYPOINT or EXPOSE"
    assert tuple(name for name in runnable if not _depends_on(stages, name, "fips-check")) == (), (
        "with FLAVOR=fips these targets build a runnable image without running fips-check"
    )
