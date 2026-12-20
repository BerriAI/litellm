import os
import shutil
import subprocess
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from importlib.metadata import distributions
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict

from tests.integration._support.client import GATEWAY_LIMITS, Gateway
from tests.integration._support.ports import allocate_port
from tests.integration._support.process import is_ready, owns_listener, stop_process_group
from tests.unit.proxy.mcp_server.auth.last_release.record import VERSION

READY_SECONDS: Final = 180
LOG_TAIL_LINES: Final = 40
SERVE: Final = """
import importlib.metadata, json, pathlib, sys
import litellm
identity = pathlib.Path(sys.argv.pop(1))
partial = identity.with_suffix(".partial")
partial.write_text(json.dumps({"file": litellm.__file__, "version": importlib.metadata.version("litellm")}))
partial.rename(identity)
litellm.run_server()
"""


class CouldNotCheck(Exception):
    pass


class _Identity(BaseModel):
    model_config = ConfigDict(frozen=True)

    file: Path
    version: str


def _tail(log: Path) -> str:
    return "\n".join(log.read_text(errors="replace").splitlines()[-LOG_TAIL_LINES:]) if log.exists() else "no log"


def _runs_the_release(identity: Path, environment: Path) -> bool:
    if not identity.exists():
        return False
    running: Final = _Identity.model_validate_json(identity.read_text())
    assert running.file.is_relative_to(environment), f"it runs {running.file}, which is outside {environment}"
    assert running.version == VERSION, f"it runs litellm {running.version}, and the record is for {VERSION}"
    return True


def _search_path(python: Path) -> str:
    """Prisma needs the runner's own node, since the suite has no network to download one."""
    node: Final = shutil.which("node")
    return os.pathsep.join((str(python.parent), *((str(Path(node).parent),) if node else ()), "/usr/bin", "/bin"))


def _wait_until_ready(
    process: subprocess.Popen[bytes], port: int, client: httpx.Client, identity: Path, environment: Path
) -> None:
    deadline: Final = time.monotonic() + READY_SECONDS
    while not (_runs_the_release(identity, environment) and owns_listener(process.pid, port) and is_ready(client)):
        assert process.poll() is None, f"it exited with {process.returncode} before it was ready"
        assert time.monotonic() < deadline, f"it was not ready within {READY_SECONDS}s"
        time.sleep(0.1)


def installed_release(python: Path) -> Path:
    """The site-packages of the release environment, which holds litellm at the recorded version."""
    site: Final = next(python.parent.parent.glob("lib/python*/site-packages"), None) if python.is_file() else None
    if site is None:
        raise CouldNotCheck(f"could not check: MCP_LAST_RELEASE_PYTHON names no environment: {str(python)!r}")
    found: Final = tuple(package.version for package in distributions(name="litellm", path=[str(site)]))
    if found != (VERSION,):
        raise CouldNotCheck(f"could not check: {site} holds litellm {found}, and the record is for {VERSION}")
    return site


@contextmanager
def _serving(python: Path, log: Path, settings: Mapping[str, str], config: Path) -> Iterator[httpx.Client]:
    assert python.is_file(), f"MCP_LAST_RELEASE_PYTHON names no interpreter: {str(python)!r}"
    port: Final = allocate_port()
    with (
        TemporaryDirectory(prefix="last-release-") as scratch,
        log.open("wb") as output,
        httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=15, trust_env=False, limits=GATEWAY_LIMITS) as client,
    ):
        identity: Final = Path(scratch) / "identity.json"
        empty: Final = Path(scratch) / "empty"
        empty.mkdir()
        process: Final = subprocess.Popen(
            (
                *(str(python), "-c", SERVE, str(identity), "--config", str(config)),
                *("--host", "127.0.0.1", "--port", str(port), "--num_workers", "1", "--telemetry", "False"),
            ),
            cwd=empty,
            env={**settings, "PATH": _search_path(python)},
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            _wait_until_ready(process, port, client, identity, python.parent.parent)
            yield client
        finally:
            stop_process_group(process, grace_seconds=30)


@contextmanager
def released_proxy(python: Path, directory: Path, settings: Mapping[str, str], config: Path) -> Iterator[Gateway]:
    """The last release on ``settings``, which is its whole environment: the harness puts this checkout on the path."""
    log: Final = Path(os.environ.get("INTEGRATION_RESULTS_DIR", directory)) / f"last-release-{directory.name}.log"
    try:
        with _serving(python, log, settings, config) as client:
            yield Gateway(client, settings["LITELLM_MASTER_KEY"], "")
    except Exception as error:
        raise CouldNotCheck(
            f"could not check against litellm {VERSION}: {error}\nlast lines of {log}:\n{_tail(log)}"
        ) from error
