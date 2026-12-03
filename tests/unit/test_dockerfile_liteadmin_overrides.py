import re
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[2]
DOCKERFILE: Final = ROOT / "litellm/deploy/docker/Dockerfile"
OVERRIDES: Final = "litellm/deploy/docker/liteadmin-overrides.txt"

_AGENT_ARCHIVE: Final = re.compile(r"litellm-admin-agent/archive/([0-9a-f]{40})\.tar\.gz")
_WRITTEN_FOR: Final = re.compile(r"^# litellm-admin-agent ([0-9a-f]{40})$", re.MULTILINE)
_COPIED_TO: Final = re.compile(rf"^COPY {re.escape(OVERRIDES)} (\S+)$", re.MULTILINE)


def _instructions(dockerfile: str) -> tuple[str, ...]:
    return tuple(" ".join(line.split()) for line in dockerfile.replace("\\\n", " ").splitlines())


def test_bundled_agent_install_applies_the_overrides():
    dockerfile: Final = DOCKERFILE.read_text()
    copied_to: Final = _COPIED_TO.findall(dockerfile)
    agent_installs: Final = tuple(i for i in _instructions(dockerfile) if "/tmp/liteadmin/requirements.txt" in i)

    assert len(copied_to) == 1
    assert agent_installs
    assert all(f"--override {copied_to[0]}" in install for install in agent_installs)


def test_overrides_were_written_for_the_bundled_agent_commit():
    bundled: Final = _AGENT_ARCHIVE.findall(DOCKERFILE.read_text())
    written_for: Final = _WRITTEN_FOR.findall((ROOT / OVERRIDES).read_text())

    assert bundled == written_for, (
        "The bundled litellm-admin-agent commit changed. Compare liteadmin-overrides.txt with that commit's "
        "requirements.txt, drop every pin the new lock already meets, and put the new commit on the file's first line"
    )
