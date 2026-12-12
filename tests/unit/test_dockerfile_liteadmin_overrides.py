import re
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[2]
DOCKERFILE: Final = ROOT / "litellm/deploy/docker/Dockerfile"
OVERRIDES: Final = "litellm/deploy/docker/liteadmin-overrides.txt"

_AGENT_ARCHIVE: Final = re.compile(r"litellm-admin-agent/archive/([0-9a-f]{40})\.tar\.gz")
_WRITTEN_FOR: Final = re.compile(r"^# litellm-admin-agent ([0-9a-f]{40})$", re.MULTILINE)
_COPIED_TO: Final = re.compile(rf"^COPY {re.escape(OVERRIDES)} (\S+)$", re.MULTILINE)


def _commands(dockerfile: str) -> tuple[str, ...]:
    joined: Final = dockerfile.replace("\\\n", " ").replace("&&", "\n")
    return tuple(" ".join(line.split()) for line in joined.splitlines())


def test_bundled_agent_install_applies_the_overrides():
    dockerfile: Final = DOCKERFILE.read_text()
    copied_to: Final = _COPIED_TO.findall(dockerfile)
    agent_installs: Final = tuple(c for c in _commands(dockerfile) if "-r /tmp/liteadmin/requirements.txt" in c)

    assert len(copied_to) == 1
    assert agent_installs
    assert all(f"--override {copied_to[0]}" in install for install in agent_installs)


def test_overrides_were_written_for_the_bundled_agent_commit():
    bundled: Final = _AGENT_ARCHIVE.findall(DOCKERFILE.read_text())
    written_for: Final = _WRITTEN_FOR.findall((ROOT / OVERRIDES).read_text())

    assert bundled == written_for, (
        "The bundled litellm-admin-agent commit changed. Keep each pin in liteadmin-overrides.txt unless that "
        "commit's requirements.txt already has the same version or newer, then put the new commit on the first line"
    )
