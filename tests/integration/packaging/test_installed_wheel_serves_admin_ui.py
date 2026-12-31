import os
import re
import secrets
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest

from tests.integration._support.client import eventually
from tests.integration._support.ports import allocate_port
from tests.integration._support.process import stop_child

INSTALLED_LITELLM: Final = os.getenv("INSTALLED_LITELLM")
STARTUP_TIMEOUT_SECONDS: Final = 120
PAGE_ASSET: Final = re.compile(r"""(?:src|href)=["'](/[^"']*/_next/static/[^"']+)["']""")


def _is_live(url: str) -> bool:
    try:
        return httpx.get(f"{url}/health/liveliness", timeout=5).status_code == 200
    except httpx.TransportError:
        return False


@pytest.fixture
def installed_proxy(tmp_path: Path) -> Iterator[str]:
    if INSTALLED_LITELLM is None:
        pytest.skip("requires a wheel install, set INSTALLED_LITELLM to its litellm command")
    port: Final = allocate_port()
    url: Final = f"http://127.0.0.1:{port}"
    log: Final = tmp_path / "proxy.log"
    with log.open("wb") as output:
        proxy: Final = subprocess.Popen(
            (INSTALLED_LITELLM, "--host", "127.0.0.1", "--port", str(port)),
            cwd=tmp_path,
            env={
                "PATH": os.environ["PATH"],
                "HOME": str(tmp_path),
                "LITELLM_MODE": "PRODUCTION",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "LITELLM_MASTER_KEY": f"sk-{secrets.token_hex(16)}",
            },
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    try:
        eventually(lambda: proxy.poll() is not None or _is_live(url), bool, seconds=STARTUP_TIMEOUT_SECONDS)
        assert proxy.poll() is None, f"The installed proxy exited during startup:\n{log.read_text()}"
        yield url
    finally:
        stop_child(proxy)


def test_installed_wheel_serves_the_admin_ui(installed_proxy: str) -> None:
    with httpx.Client(base_url=installed_proxy, timeout=30) as client:
        page: Final = client.get("/ui/")
        assert page.status_code == 200, page.text
        assert page.headers["content-type"].startswith("text/html")

        assets: Final = frozenset(PAGE_ASSET.findall(page.text))
        assert assets, "The Admin UI page loads no scripts or styles"

        statuses: Final = {asset: client.get(asset).status_code for asset in assets}
        missing: Final = sorted(asset for asset, status in statuses.items() if status != 200)
        assert not missing, f"The Admin UI page loads files the wheel does not serve: {missing}"
