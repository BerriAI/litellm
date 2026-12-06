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

_FROM: Final = re.compile(r"^FROM\s+(?:--\S+\s+)*(\S+)(?:\s+AS\s+(\S+))?\s*$", re.MULTILINE | re.IGNORECASE)
_USER: Final = re.compile(r"^USER\s+(\S+)\s*$", re.MULTILINE)


def _stages(dockerfile_text: str) -> tuple[tuple[str, str | None, str], ...]:
    matches: Final = tuple(_FROM.finditer(dockerfile_text))
    ends: Final = tuple(match.start() for match in matches[1:]) + (len(dockerfile_text),)
    return tuple(
        (match.group(1), match.group(2), dockerfile_text[match.end() : end]) for match, end in zip(matches, ends)
    )


def _effective_user(stages: Mapping[str, tuple[str, str]], base: str, body: str, flavor: str) -> str | None:
    users: Final = _USER.findall(body)
    if users:
        return users[-1].split(":", 1)[0]
    parent: Final = stages.get(re.sub(r"\$\{?FLAVOR\}?", flavor, base))
    if parent is None:
        return None
    return _effective_user(stages, *parent, flavor)


def _image_user(dockerfile_text: str, flavor: str) -> str | None:
    stages: Final = _stages(dockerfile_text)
    assert stages, "Dockerfile has no FROM instruction"
    named: Final = MappingProxyType({name: (base, body) for base, name, body in stages if name})
    base, _, body = stages[-1]
    return _effective_user(named, base, body, flavor)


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


_RUNTIME_OWNED_PATHS: Final = ("/app", "/var/lib/litellm")


def _runtime_stage_bodies(dockerfile_text: str) -> tuple[str, ...]:
    return tuple(body for _, name, body in _stages(dockerfile_text) if name and name.startswith("runtime"))


def test_runtime_stages_set_ownership_at_copy_time():
    """
    A chown in a later layer makes overlayfs store a second full copy of every file it touches,
    which doubled the image's venv (https://github.com/BerriAI/litellm/issues/55018).
    """
    with open(DOCKERFILE_PATH, "r", encoding="utf-8") as f:
        runtime: Final = "\n".join(_runtime_stage_bodies(f.read()))

    assert runtime, "Dockerfile has no runtime stage"
    assert not re.search(r"\bchown\s+(?:-\w+\s+)*-\w*R", runtime), "runtime stages must not chown recursively"

    copies: Final = re.findall(r"^COPY\s+(.*)$", runtime, re.MULTILINE)
    unowned: Final = tuple(
        line
        for line in copies
        if line.split()[-1].startswith(_RUNTIME_OWNED_PATHS) and not re.search(r"--chown=\d+:0\b", line)
    )
    assert not unowned, f"COPY into a path the runtime user owns must carry --chown: {unowned}"
