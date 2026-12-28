import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

import litellm

SCRIPT: Final = """
import asyncio, json, sys
sys.path.insert(0, sys.argv[2])
from litellm.proxy.proxy_server import ProxyConfig
sys.stdout.write(json.dumps(asyncio.run(ProxyConfig()._get_config_from_file(config_file_path=sys.argv[1]))["model_list"]))
"""


def test_a_utf8_config_that_starts_with_a_byte_order_mark_loads_its_models_when_the_locale_encoding_is_not_utf8(
    tmp_path: Path,
) -> None:
    included: Final = tmp_path / "models.yaml"
    included.write_bytes(b"\xef\xbb\xbf" + b"model_list:\n  - model_name: included-model\n")
    config_file: Final = tmp_path / "config.yaml"
    config_file.write_bytes(
        b"\xef\xbb\xbf" + b"include:\n  - models.yaml\nmodel_list:\n  - model_name: " + "café-model\n".encode("utf-8")
    )

    result: Final = subprocess.run(
        [sys.executable, "-I", "-X", "utf8=0", "-c", SCRIPT, str(config_file), str(Path(litellm.__file__).parents[1])],
        env={**os.environ, "LC_ALL": "C"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [{"model_name": "café-model"}, {"model_name": "included-model"}], result.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no /dev/stdin")
def test_a_config_read_from_a_pipe_loads_its_models(tmp_path: Path) -> None:
    result: Final = subprocess.run(
        [sys.executable, "-I", "-c", SCRIPT, "/dev/stdin", str(Path(litellm.__file__).parents[1])],
        input="model_list:\n  - model_name: piped-model\n",
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [{"model_name": "piped-model"}], result.stderr
