import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest
import yaml

import litellm

SCRIPT: Final = """
import sys
sys.path.insert(0, sys.argv[2])
import asyncio, resource, signal
from litellm.proxy import proxy_server
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
proxy_server.user_config_file_path = sys.argv[1]
proxy_server.prisma_client = None
resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096))
try:
    asyncio.run(proxy_server.ProxyConfig().save_config(new_config={"model_list": ["x" * 100] * 200}))
except OSError:
    sys.stdout.write("refused")
"""


@pytest.mark.skipif(sys.platform != "linux", reason="needs a per-process file size limit")
def test_a_settings_save_that_cannot_be_written_leaves_config_yaml_whole(tmp_path: Path) -> None:
    config_file: Final = tmp_path / "config.yaml"
    original: Final = yaml.safe_dump(
        {"general_settings": {"pass_through_endpoints": [{"path": "/keep", "target": "https://keep.example"}]}}
    )
    config_file.write_text(original)

    result: Final = subprocess.run(
        [sys.executable, "-I", "-c", SCRIPT, str(config_file), str(Path(litellm.__file__).parents[1])],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )

    assert (result.stdout, config_file.read_text(), sorted(path.name for path in tmp_path.iterdir())) == (
        "refused",
        original,
        ["config.yaml"],
    ), result.stderr
