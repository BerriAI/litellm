"""Image-level regression net for arbitrary-uid boot of the `ui` component.

OpenShift ``restricted-v2`` ignores the image ``USER`` and assigns an
arbitrary uid in GID 0. A stock nginx install expects to start as root, so
its cache (``/var/cache/nginx``) and pid (``/run``) paths are root-owned
755 and the master process dies at startup with
``mkdir() "/var/cache/nginx/client_temp" failed (13: Permission denied)``.
The fix anchors everything nginx writes under ``/tmp`` in ``litellm/ui/nginx.conf``.

Booting the image the way that deployment does, with a read-only root
filesystem and ``/tmp`` as the only writable mount, is what catches the
whole class: a boot as the default (root) uid passes even on the broken
config.

Gated on LITELLM_IMAGE so it is skipped in the normal unit-test run and
exercised only where an image has been built (the image-scan workflow).
Requires a working docker CLI.
"""

import os
import shutil
import subprocess
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest

IMAGE = os.getenv("LITELLM_IMAGE")
CURL_IMAGE = os.getenv("LITELLM_TEST_CURL_IMAGE", "curlimages/curl:8.11.1")
UI_PORT = os.getenv("LITELLM_UI_PORT", "3000")
ARBITRARY_UID = "1001200000:0"
STARTUP_TIMEOUT_SECONDS = int(os.getenv("LITELLM_UI_STARTUP_TIMEOUT", "60"))

pytestmark = [
    pytest.mark.skipif(IMAGE is None, reason="requires a built image (set LITELLM_IMAGE)"),
    pytest.mark.skipif(shutil.which("docker") is None, reason="requires the docker CLI"),
]


def _docker(*args: str, check: bool = True) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check)


def _run_ui_container(*run_args: str) -> Iterator[tuple[str, str]]:
    run_id = f"uiserve-{uuid.uuid4().hex[:8]}"
    network = f"{run_id}-net"
    container = f"{run_id}-ui"

    _docker("pull", "--quiet", CURL_IMAGE)
    _docker("network", "create", "--internal", network)
    try:
        assert IMAGE is not None
        _docker(
            "run", "-d", "--name", container, "--network", network,
            "--user", ARBITRARY_UID,
            "--read-only", "--tmpfs", "/tmp",
            *run_args,
            IMAGE, "ui",
        )
        yield network, container
    finally:
        _docker("logs", container, check=False)
        _docker("rm", "-f", container, check=False)
        _docker("network", "rm", network, check=False)


@pytest.fixture()
def ui_container() -> Iterator[tuple[str, str]]:
    """The UI container as an arbitrary uid in GID 0 on a network with no egress.

    ``--read-only`` with a tmpfs on ``/tmp`` mirrors the strictest supported
    deployment: ``readOnlyRootFilesystem: true`` with an emptyDir on ``/tmp``.
    A config that writes anywhere else fails here exactly like it does on
    OpenShift.
    """
    yield from _run_ui_container()


@pytest.fixture(params=["\nhttp {\n", "    server_name _;\n"], ids=["http-block", "server-block"])
def ui_container_with_operator_server_tokens(
    request: pytest.FixtureRequest, tmp_path: Path
) -> Iterator[tuple[str, str]]:
    """The UI container with the shipped config patched the way a derived image patches it.

    Operators hid the nginx version before the image did by adding their own
    ``server_tokens off;`` to the ``http`` or ``server`` block of the shipped config.
    """
    assert IMAGE is not None
    anchor: Final[str] = request.param
    shipped: Final = _docker(
        "run", "--rm", "--entrypoint", "cat", IMAGE, "/etc/nginx/nginx.conf"
    ).stdout
    assert anchor in shipped, f"the shipped nginx.conf has no {anchor!r} to patch after:\n{shipped[:500]}"
    patched: Final = tmp_path / "nginx.conf"
    patched.write_text(shipped.replace(anchor, f"{anchor}  server_tokens off;\n", 1))
    patched.chmod(0o644)
    yield from _run_ui_container("--volume", f"{patched}:/etc/nginx/nginx.conf:ro")


def _container_logs(container: str) -> str:
    logs = _docker("logs", container, check=False)
    return f"stdout:\n{logs.stdout}\nstderr:\n{logs.stderr}"


def _is_running(container: str) -> bool:
    return bool(
        _docker(
            "ps", "--filter", f"name={container}", "--filter", "status=running",
            "--format", "{{.Names}}", check=False,
        ).stdout.strip()
    )


def _probe(network: str, container: str, path: str) -> "subprocess.CompletedProcess[str]":
    return _docker(
        "run", "--rm", "--network", network, CURL_IMAGE,
        "--silent", "--show-error", "--max-time", "10",
        "--output", "/dev/null", "--write-out", "%{http_code}",
        f"http://{container}:{UI_PORT}{path}",
        check=False,
    )


def _wait_for_healthz(network: str, container: str) -> None:
    deadline = time.time() + STARTUP_TIMEOUT_SECONDS
    healthz = None
    while time.time() < deadline:
        if not _is_running(container):
            pytest.fail(
                f"the UI container exited during startup as uid {ARBITRARY_UID} with a "
                f"read-only root filesystem. nginx writes outside /tmp.\n"
                f"{_container_logs(container)}"
            )
        healthz = _probe(network, container, "/healthz")
        if healthz.returncode == 0 and healthz.stdout.strip() == "200":
            break
        time.sleep(2)

    assert healthz is not None and healthz.stdout.strip() == "200", (
        f"/healthz never answered 200 within {STARTUP_TIMEOUT_SECONDS}s as uid "
        f"{ARBITRARY_UID}.\n{_container_logs(container)}"
    )


def test_ui_serves_as_arbitrary_uid_read_only(ui_container: tuple[str, str]) -> None:
    """nginx boots and serves as an arbitrary uid with a read-only root fs.

    On the pre-fix config nginx exits during startup with
    ``mkdir() "/var/cache/nginx/client_temp" failed (13: Permission denied)``
    and the running-check below fails; it never reaches the probes.
    """
    network, container = ui_container
    _wait_for_healthz(network, container)

    for path in ("/", "/ui", "/ui/login"):
        page = _probe(network, container, path)
        assert page.stdout.strip() == "200", (
            f"GET {path} returned {page.stdout.strip()!r} as uid {ARBITRARY_UID}.\n"
            f"{_container_logs(container)}"
        )

    for payload in ("/__next._tree.txt", "/login/index.txt", "/login/__next._tree.txt", "/projects/__next._full.txt"):
        exported: Final = _docker("exec", container, "cat", f"/var/lib/litellm/ui{payload}").stdout
        assert exported, f"empty exported payload at {payload}"
        for prefix in ("", "/ui"):
            response: Final = _docker(
                "run", "--rm", "--network", network, CURL_IMAGE,
                "--silent", "--show-error", "--max-time", "10",
                "--write-out", "\n%{http_code} %{content_type}",
                f"http://{container}:{UI_PORT}{prefix}{payload}?_rsc=regression",
            )
            assert response.stdout == f"{exported}\n200 text/plain", (
                f"GET {prefix}{payload} did not serve the exported RSC payload.\n{response.stdout}"
            )

    for path in ("/ui/login/__next.missing.txt", "/ui/missing.txt", "/missing.txt"):
        missing: Final = _probe(network, container, path)
        assert missing.stdout.strip() == "404", f"GET {path} must not fall back to HTML, got {missing.stdout!r}"


def _assert_nginx_version_hidden(
    network: str, container: str, paths: tuple[str, ...] = ("/ui/login", "/ui/missing.txt", "/not-a-ui-route")
) -> None:
    version_output: Final = _docker("exec", container, "nginx", "-v")
    nginx_version: Final = (version_output.stdout + version_output.stderr).strip().rsplit("/", 1)[-1]
    assert nginx_version[:1].isdigit(), f"could not read the nginx version from {version_output!r}"

    for path in paths:
        response = _docker(
            "run", "--rm", "--network", network, CURL_IMAGE,
            "--silent", "--show-error", "--max-time", "10", "--include",
            f"http://{container}:{UI_PORT}{path}",
        ).stdout
        assert "server: nginx" in response.lower(), f"GET {path} was not answered by nginx.\n{response[:500]}"
        assert nginx_version not in response, f"GET {path} discloses nginx {nginx_version}.\n{response[:500]}"


def test_ui_responses_do_not_disclose_nginx_version(ui_container: tuple[str, str]) -> None:
    network, container = ui_container
    _wait_for_healthz(network, container)
    _assert_nginx_version_hidden(network, container)


def test_ui_boots_when_the_operator_already_set_server_tokens(
    ui_container_with_operator_server_tokens: tuple[str, str],
) -> None:
    network, container = ui_container_with_operator_server_tokens
    _wait_for_healthz(network, container)
    _assert_nginx_version_hidden(network, container)


def test_operator_config_keeps_relative_paths_and_nginx_commands(tmp_path: Path) -> None:
    """A config that sets server_tokens still resolves relative paths under /etc/nginx and passes nginx -t and reload."""
    assert IMAGE is not None
    shipped: Final = _docker("run", "--rm", "--entrypoint", "cat", IMAGE, "/etc/nginx/nginx.conf").stdout
    patched: Final = (
        shipped.replace("\nhttp {\n", "\nhttp {\n  server_tokens off;\n", 1)
        .replace("include       /etc/nginx/mime.types;", "include       mime.types;", 1)
        .replace("    server_name _;\n", "    server_name _;\n    include conf.d/*.conf;\n", 1)
    )
    assert "  server_tokens off;\n" in patched and "include       mime.types;" in patched and "conf.d/*.conf" in patched, (
        f"the shipped nginx.conf has lost an anchor this test patches:\n{shipped[:800]}"
    )
    config: Final = tmp_path / "nginx.conf"
    config.write_text(patched)
    config.chmod(0o644)
    conf_d: Final = tmp_path / "conf.d"
    conf_d.mkdir()
    conf_d.chmod(0o755)
    (conf_d / "access.conf").write_text("location = /ui/login { deny all; }\n")
    (conf_d / "access.conf").chmod(0o644)
    tmp_path.chmod(0o755)

    for network, container in _run_ui_container(
        "--volume", f"{config}:/etc/nginx/nginx.conf:ro", "--volume", f"{conf_d}:/etc/nginx/conf.d:ro"
    ):
        _wait_for_healthz(network, container)
        assert _probe(network, container, "/ui/login").stdout.strip() == "403", (
            f"the access rule in the relative include was not applied.\n{_container_logs(container)}"
        )
        for command in (("nginx", "-t"), ("nginx", "-s", "reload")):
            ran = _docker("exec", container, *command, check=False)
            assert ran.returncode == 0, f"{' '.join(command)} failed in the running container.\n{ran.stderr}"
        _wait_for_healthz(network, container)
        _assert_nginx_version_hidden(network, container, paths=("/ui/missing.txt", "/not-a-ui-route"))
