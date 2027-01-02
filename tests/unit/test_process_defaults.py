import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

import litellm._process_defaults as process_defaults

READ_ENV: Final = """
import json, os, sys
sys.path.insert(0, sys.argv[1])
import process_defaults
process_defaults.apply_process_defaults()
if sys.argv[2] == "names":
    print(json.dumps(process_defaults.names_exported_over_dotenv(os.environ)))
else:
    print(json.dumps({name: os.environ.get(name) for name in ("EXPORTED", "FROM_FILE", "SAME", "ADDED")}))
"""


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    shutil.copy(process_defaults.__file__, tmp_path / "process_defaults.py")
    return tmp_path


def run_process(checkout: Path, what: str, env: dict[str, str]) -> str:
    base: Final = {"PATH": os.environ["PATH"], "LITELLM_MODE": "DEV"}
    script: Final = checkout / "read_env.py"
    script.write_text(READ_ENV)
    done: Final = subprocess.run(
        [sys.executable, "-I", str(script), str(checkout), what],
        env={**base, **env},
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout


def test_reloaded_worker_keeps_exported_values_and_takes_dotenv_edits(checkout: Path) -> None:
    dotenv_file: Final = checkout / ".env"
    dotenv_file.write_text("EXPORTED=file\nFROM_FILE=old\nSAME=same\n")
    shell: Final = {"EXPORTED": "shell", "SAME": "same"}
    names: Final = run_process(checkout, "names", shell)
    assert json.loads(names) == ["EXPORTED"]

    dotenv_file.write_text("EXPORTED=file-edited\nFROM_FILE=new\nSAME=edited\nADDED=added\n")
    inherited: Final = {
        **shell,
        "EXPORTED": "shell-with-pool-params",
        "FROM_FILE": "old",
        process_defaults.DEV_ENV_HOT_RELOAD: "True",
        process_defaults.DEV_ENV_EXPORTED_NAMES: ",".join(json.loads(names)),
    }
    assert json.loads(run_process(checkout, "values", inherited)) == {
        "EXPORTED": "shell-with-pool-params",
        "FROM_FILE": "new",
        "SAME": "edited",
        "ADDED": "added",
    }


def test_an_exported_empty_value_counts_as_exported(checkout: Path) -> None:
    (checkout / ".env").write_text("EXPORTED=file\nBLANK=\n")
    assert json.loads(run_process(checkout, "names", {"EXPORTED": "", "BLANK": ""})) == ["EXPORTED"]


def test_no_dotenv_file_means_nothing_is_exported_over_it(checkout: Path) -> None:
    assert json.loads(run_process(checkout, "names", {"EXPORTED": "shell"})) == []
