import os
from pathlib import Path
from typing import Final

import pytest
from integration._support.client import Gateway, eventually
from integration._support.process import owned_proxy_process

_SKIPPED: Final = "Enterprise package not installed, skipping key expiry alerts"
_SETUP_FAILURE: Final = "Failed to set up key expiry alert job"
_UNINSTALL_ENTERPRISE: Final = """
import sys
from pathlib import Path

sys.path[:] = [entry for entry in sys.path if not Path(entry, "litellm_enterprise").is_dir()]
"""


@pytest.mark.timeout(300)
def test_licensed_proxy_without_the_enterprise_package_starts_without_an_expiry_alert_error(
    gateway: Gateway, tmp_path: Path
) -> None:
    assert os.environ.get("LITELLM_LICENSE"), "the expiry alert job is only set up on a licensed proxy"
    (tmp_path / "sitecustomize.py").write_text(_UNINSTALL_ENTERPRISE)
    without_enterprise: Final = {
        "PYTHONPATH": os.pathsep.join((str(tmp_path), os.environ["PYTHONPATH"])),
        "LITELLM_LOG": "DEBUG",
    }
    with owned_proxy_process(gateway, tmp_path, without_enterprise) as proxy:
        log: Final = eventually(
            lambda: proxy.log.read_text(errors="replace"),
            lambda text: _SKIPPED in text or _SETUP_FAILURE in text,
            seconds=60,
        )
    assert _SKIPPED in log
    assert _SETUP_FAILURE not in log
