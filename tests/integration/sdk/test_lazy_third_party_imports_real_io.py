import json
import os
from typing import Final

from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter

_DEFERRED: Final = ("requests", "jinja2", "yaml", "importlib_metadata")
_PROBE: Final = f"""
import json, sys
print(json.dumps([name for name in {_DEFERRED!r} if name in sys.modules]))
"""


def test_import_litellm_does_not_load_packages_needed_only_by_optional_features() -> None:
    result: Final = run_child_interpreter(
        _PROBE,
        env={**os.environ, "PYDANTIC_DISABLE_PLUGINS": "__all__", "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []
