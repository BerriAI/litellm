"""
Static checks on the shipped Dockerfile's runtime user.

The image is deployed into hardened Kubernetes clusters where
`securityContext.runAsNonRoot: true` is enforced. The kubelet validates
non-root status by parsing the image's USER field as an integer: a string
name like "nonroot" is rejected with CreateContainerConfigError because the
kubelet cannot resolve /etc/passwd inside the image at admission time.
"""

import os
import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import pytest

DOCKERFILE_PATH: Final = os.path.join(
    os.path.dirname(__file__), "..", "..", "litellm", "deploy", "docker", "Dockerfile"
)

_ARG: Final = re.compile(r"^ARG\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)\s*$", re.MULTILINE)
_FROM: Final = re.compile(r"^FROM\s+(?:--\S+\s+)*(\S+)(?:\s+AS\s+(\S+))?\s*$", re.MULTILINE | re.IGNORECASE)
_USER: Final = re.compile(r"^USER\s+(\S+)\s*$", re.MULTILINE)


def _global_arg_defaults(dockerfile_text: str) -> Mapping[str, str]:
    first_from: Final = _FROM.search(dockerfile_text)
    preamble: Final = dockerfile_text[: first_from.start()] if first_from else dockerfile_text
    return MappingProxyType({m.group(1): m.group(2).strip().strip("\"'") for m in _ARG.finditer(preamble)})


def _stages(dockerfile_text: str) -> tuple[tuple[str, str | None, str], ...]:
    matches: Final = tuple(_FROM.finditer(dockerfile_text))
    ends: Final = tuple(match.start() for match in matches[1:]) + (len(dockerfile_text),)
    return tuple(
        (match.group(1), match.group(2), dockerfile_text[match.end() : end]) for match, end in zip(matches, ends)
    )


def _resolve_base(base: str, args: Mapping[str, str]) -> str:
    return re.sub(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", lambda m: args.get(m.group(1), m.group(0)), base)


def _effective_user(stages: Mapping[str, tuple[str, str]], base: str, body: str, args: Mapping[str, str]) -> str | None:
    users: Final = _USER.findall(body)
    if users:
        return users[-1].split(":", 1)[0]
    parent: Final = stages.get(_resolve_base(base, args))
    if parent is None:
        return None
    return _effective_user(stages, *parent, args)


def _image_user(dockerfile_text: str, flavor: str) -> str | None:
    stages: Final = _stages(dockerfile_text)
    assert stages, "Dockerfile has no FROM instruction"
    named: Final = MappingProxyType({name: (base, body) for base, name, body in stages if name})
    args: Final = MappingProxyType({**_global_arg_defaults(dockerfile_text), "FLAVOR": flavor})
    base, _, body = stages[-1]
    return _effective_user(named, base, body, args)


@pytest.mark.parametrize("flavor", ["standard", "fips"])
def test_image_user_is_a_numeric_non_root_uid(flavor: str):
    with open(DOCKERFILE_PATH, "r", encoding="utf-8") as f:
        contents: Final = f.read()

    image_user: Final = _image_user(contents, flavor)

    assert image_user is not None, f"the {flavor} image never sets USER, so it runs as the base image's user"
    assert image_user.isdigit(), (
        f"the {flavor} image's USER is {image_user!r}; must be a numeric UID "
        "so Kubernetes' runAsNonRoot admission check can verify non-root status. "
        "See https://kubernetes.io/docs/tasks/configure-pod-container/security-context/"
    )
    assert int(image_user) != 0, f"the {flavor} image's USER is {image_user} (root); it must run as a non-zero UID."
