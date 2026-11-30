import re
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

DOCKERFILE: Final = Path(__file__).resolve().parents[2] / "litellm/deploy/docker/Dockerfile"

_FROM: Final = re.compile(r"^FROM\s+(?:--\S+\s+)*(\S+)(?:\s+AS\s+(\S+))?\s*$", re.MULTILINE | re.IGNORECASE)
_REFUSE_MD5: Final = re.compile(r'^ENV PGREQUIREAUTH="!md5"$', re.MULTILINE)


def _chain(stages: Mapping[str, tuple[str, str]], base: str, body: str) -> tuple[str, ...]:
    parent: Final = stages.get(base)
    return (body,) if parent is None else (body, *_chain(stages, *parent))


def _image_stage_bodies(flavor: str) -> tuple[str, ...]:
    text: Final = re.sub(r"\$\{?FLAVOR\}?", flavor, DOCKERFILE.read_text(encoding="utf-8"))
    matches: Final = tuple(_FROM.finditer(text))
    ends: Final = (*(match.start() for match in matches[1:]), len(text))
    stages: Final = tuple(
        (match.group(2), match.group(1), text[match.end() : end]) for match, end in zip(matches, ends)
    )
    named: Final = MappingProxyType({name: (base, body) for name, base, body in stages if name})
    _, base, body = stages[-1]
    return _chain(named, base, body)


def test_fips_runtime_stage_refuses_md5_postgres_auth():
    assert any(_REFUSE_MD5.search(body) for body in _image_stage_bodies("fips")), (
        'The FLAVOR=fips image must set PGREQUIREAUTH="!md5" so libpq refuses MD5 password authentication, '
        "whose hash would come from OpenSSL's legacy provider instead of the FIPS provider"
    )


def test_standard_image_leaves_postgres_auth_alone():
    assert not any("PGREQUIREAUTH" in body for body in _image_stage_bodies("standard"))
