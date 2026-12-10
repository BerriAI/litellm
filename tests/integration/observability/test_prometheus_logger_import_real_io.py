import subprocess
import sys
from typing import Final


def test_importing_the_prometheus_logger_does_not_import_prometheus_client() -> None:
    """``prometheus_client`` is not a dependency of the proxy, and it fixes its single or multi-process mode when
    first imported, which has to happen after the CLI exports ``PROMETHEUS_MULTIPROC_DIR``."""
    probe: Final = (
        "import sys; import litellm.integrations.prometheus; sys.exit(int('prometheus_client' in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-P", "-c", probe], check=False).returncode == 0
