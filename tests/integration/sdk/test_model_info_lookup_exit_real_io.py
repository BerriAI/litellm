import os
import subprocess
import sys
from typing import Final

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
        assert script.stdout is not None
        printed: Final = list[str]()
        for line in script.stdout:
            printed.append(line)
            if line.strip() == "script finished":
                break
        assert printed[-1:] == ["script finished\n"], "".join(printed)
        assert script.wait(timeout=15) == 0, "".join(printed)
