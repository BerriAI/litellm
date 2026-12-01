import subprocess
import sys
from typing import Final

import pytest

from litellm._process_defaults import PYTHON_310_REMOVAL_DATE, python_310_deprecation_message


def test_python_310_gets_a_message_naming_the_removal_date_and_the_new_floor() -> None:
    message: Final = python_310_deprecation_message((3, 10))

    assert message is not None
    assert PYTHON_310_REMOVAL_DATE in message
    assert "Python 3.11 or newer" in message
    assert "https://docs.litellm.ai/docs/troubleshoot/python_310_deprecation" in message


@pytest.mark.parametrize("python_version", [(3, 11), (3, 12), (3, 13), (3, 14), (3, 15)])
def test_supported_python_versions_get_no_message(python_version: tuple[int, int]) -> None:
    assert python_310_deprecation_message(python_version) is None


def test_importing_litellm_warns_only_on_python_310() -> None:
    result: Final = subprocess.run(
        [sys.executable, "-W", "always", "-c", "import litellm"],
        capture_output=True,
        text=True,
        check=True,
    )

    warned: Final = "FutureWarning: Python 3.10 reached end of life" in result.stderr
    assert warned == (sys.version_info[:2] == (3, 10))
