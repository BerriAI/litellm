import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

ROOT: Final = Path(__file__).resolve().parents[3]
SYNC: Final = ("sync", "--inexact", "--frozen", "--extra", "proxy", "--group", "proxy-dev")
PROXY_START: Final = ("run", "--no-sync", "litellm")
ENV_ARGS_NOTE: Final = "run-proxy ignores ARGS from the environment"
MAKE_STATE: Final = frozenset({"ARGS", "MAKEFLAGS", "MAKELEVEL", "MFLAGS"})


def run_proxy(
    tmp_path: Path, *, config: bool, make_args: tuple[str, ...] = (), env_args: str | None = None
) -> tuple[subprocess.CompletedProcess[str], tuple[tuple[str, ...], ...]]:
    log: Final = tmp_path / "uv.log"
    uv: Final = tmp_path / "uv"
    uv.write_text(
        f"#!{sys.executable}\n"
        "import shlex, sys\n"
        f"open({str(log)!r}, 'a').write(shlex.join(sys.argv[1:]) + '\\n')\n"
        "sys.exit(1 if 'litellm/scripts/prisma_generate_if_needed.py' in sys.argv else 0)\n"
    )
    uv.chmod(0o755)
    if config:
        (tmp_path / "config.yaml").write_text("model_list: []\n")
    inherited: Final = {key: value for key, value in os.environ.items() if key not in MAKE_STATE}
    result: Final = subprocess.run(
        ["make", "--no-print-directory", "-C", str(tmp_path), "-f", str(ROOT / "Makefile"), "run-proxy", f"UV={uv}", *make_args],
        capture_output=True,
        text=True,
        check=False,
        env={**inherited, "RUSTUP_TOOLCHAIN": "stable", **({} if env_args is None else {"ARGS": env_args})},
    )
    return result, tuple(tuple(shlex.split(line)) for line in log.read_text().splitlines())


def test_run_proxy_installs_and_generates_then_starts_even_when_the_generate_fails(tmp_path: Path) -> None:
    result, calls = run_proxy(tmp_path, config=True)

    assert result.returncode == 0, result.stdout + result.stderr
    assert [call[0] for call in calls] == ["sync", "run", "run"]
    assert calls[0] == SYNC
    assert calls[1][-1] == "litellm/scripts/prisma_generate_if_needed.py"
    assert calls[2][: len(PROXY_START)] == PROXY_START


@pytest.mark.parametrize(("config", "proxy_flags"), [(True, ("--config", "config.yaml")), (False, ())])
def test_run_proxy_passes_the_root_config_only_when_present(
    tmp_path: Path, config: bool, proxy_flags: tuple[str, ...]
) -> None:
    result, calls = run_proxy(tmp_path, config=config)

    assert calls[-1] == PROXY_START + proxy_flags
    assert ("No config.yaml in the repo root" in result.stdout) is not config


@pytest.mark.parametrize(
    ("make_args", "env_args", "proxy_flags", "note"),
    [
        (("ARGS=--detailed_debug --port 5001",), None, ("--detailed_debug", "--port", "5001"), False),
        ((), "--detailed_debug", (), True),
        (("ARGS=--port 5001",), "--detailed_debug", ("--port", "5001"), False),
        ((), "", (), False),
    ],
)
def test_run_proxy_takes_flags_from_the_make_command_line_only(
    tmp_path: Path, make_args: tuple[str, ...], env_args: str | None, proxy_flags: tuple[str, ...], note: bool
) -> None:
    result, calls = run_proxy(tmp_path, config=False, make_args=make_args, env_args=env_args)

    assert calls[-1] == PROXY_START + proxy_flags
    assert (ENV_ARGS_NOTE in result.stdout) is note
