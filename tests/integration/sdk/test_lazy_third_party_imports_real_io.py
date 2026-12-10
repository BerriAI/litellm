import json
import os
import subprocess
import sys
from typing import Final

_DEFERRED: Final = ("requests", "jinja2", "yaml", "importlib_metadata")
_PROBE: Final = f"""
import json, sys, litellm
print(json.dumps([name for name in {_DEFERRED!r} if name in sys.modules]))
"""


def test_import_litellm_does_not_load_packages_needed_only_by_optional_features() -> None:
    result: Final = subprocess.run(
        (sys.executable, "-I", "-c", _PROBE),
        env={**os.environ, "PYDANTIC_DISABLE_PLUGINS": "__all__", "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []
