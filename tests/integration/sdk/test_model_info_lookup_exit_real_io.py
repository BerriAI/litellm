import os
import subprocess
import sys
from typing import Final

import pytest

SCRIPT: Final = """
import os, socket
silent = socket.create_server(("127.0.0.1", 0))
os.environ["OLLAMA_API_BASE"] = f"http://127.0.0.1:{silent.getsockname()[1]}"
import litellm
try:
    litellm.get_model_info("ollama/never-answered")
except Exception as error:
    print("lookup raised", type(error).__name__, flush=True)
print("script finished", flush=True)
"""


def test_a_script_exits_right_after_asking_an_ollama_server_that_never_answers_for_model_info() -> None:
    with subprocess.Popen(
        [sys.executable, "-I", "-c", SCRIPT],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
    ) as script:
        try:
            printed: Final = script.communicate(timeout=15)[0]
        except subprocess.TimeoutExpired as still_running:
            pytest.fail(f"The script was still running after 15 seconds: {still_running.output!r}")
        assert (script.returncode, printed.splitlines()[-1:]) == (0, ["script finished"]), printed
