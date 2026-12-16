import hashlib
import json
import os
import socket
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final

import pytest

import litellm

_LITE: Final = (
    f"import sys; sys.path.insert(0, {str(Path(litellm.__file__).resolve().parents[1])!r}); "
    "from litellm.proxy.client.cli.main import cli; cli()"
)
_RECORD_INVOCATION: Final = """
import hashlib, json, os, sys, uuid
key = os.environ.get("OPENAI_API_KEY", "")
entry = {"argv": sys.argv[1:], "key_sha256": hashlib.sha256(key.encode()).hexdigest()}
if sys.argv[1:] == ["models"]:
    entry["cwd"] = os.getcwd()
with open(os.environ["STAND_IN_LOG"], "a") as log:
    log.write(json.dumps(entry) + "\\n")
if sys.argv[1:] == ["models"]:
    with open(os.environ["STAND_IN_LOG"]) as log:
        answered = sum(1 for line in log if json.loads(line)["argv"] == ["models"]) - 1
    listings = os.environ["STAND_IN_MODELS"].split("|")
    print(listings[min(answered, len(listings) - 1)].replace(",", "\\n"))
if sys.argv[1:] == ["service", "status"]:
    print(os.environ["STAND_IN_STATUS"])
    sys.exit(int(os.environ["STAND_IN_STATUS_EXIT"]))
if sys.argv[1:] in (["service", "restart"], ["service", "start"]):
    print("http://127.0.0.1:4096")
    print("restart notice", file=sys.stderr)
    if os.environ["STAND_IN_RESTART_EXIT"] != "0":
        sys.exit(int(os.environ["STAND_IN_RESTART_EXIT"]))
    state = os.path.join(os.environ["XDG_STATE_HOME"], "opencode")
    os.makedirs(state, exist_ok=True)
    with open(os.path.join(state, "service.json"), "w") as f:
        json.dump({"id": str(uuid.uuid4()), "url": os.environ["STAND_IN_SERVER_URL"], "pid": os.getpid()}, f)
"""

_OPENCODE_CONFIG: Final = '{"provider":{"litellm":{"models":{"gpt":{"name":"gpt"}}}}}'

_Launch = Callable[..., tuple[list[dict[str, object]], str]]


def _sha256(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


@pytest.fixture
def opencode_server_url() -> Iterator[str]:
    with socket.create_server(("127.0.0.1", 0)) as server:
        yield f"http://127.0.0.1:{server.getsockname()[1]}"


@pytest.fixture
def launch_lite_opencode(tmp_path: Path, opencode_server_url: str) -> _Launch:
    bin_dir: Final = tmp_path / "bin"
    bin_dir.mkdir()
    log: Final = tmp_path / "invocations.jsonl"
    recorder: Final = tmp_path / "record.py"
    recorder.write_text(_RECORD_INVOCATION)
    opencode: Final = bin_dir / "opencode"
    opencode.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{recorder}" "$@"\n')
    opencode.chmod(0o700)
    state: Final = tmp_path / "state" / "opencode"
    state.mkdir(parents=True)
    (state / "service.json").write_text(json.dumps({"id": "running-before-lite", "url": opencode_server_url}))

    def launch(
        key: str,
        *args: str,
        restart_exit: int = 0,
        status: str = "http://127.0.0.1:4096",
        status_exit: int = 0,
        config: str | None = _OPENCODE_CONFIG,
        models: str = "litellm/gpt",
    ) -> tuple[list[dict[str, object]], str]:
        log.write_text("")
        lite: Final = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                _LITE,
                "--base-url",
                "http://127.0.0.1:9",
                "--api-key",
                key,
                "opencode",
                "--skip-verify",
                *args,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
            cwd=tmp_path,
            env={
                **os.environ,
                "HOME": str(tmp_path),
                "XDG_CONFIG_HOME": str(tmp_path / "config"),
                "XDG_STATE_HOME": str(tmp_path / "state"),
                "OPENAI_API_KEY": "sk-stale",
                "STAND_IN_LOG": str(log),
                "STAND_IN_RESTART_EXIT": str(restart_exit),
                "STAND_IN_STATUS": status,
                "STAND_IN_STATUS_EXIT": str(status_exit),
                "STAND_IN_MODELS": models,
                "STAND_IN_SERVER_URL": opencode_server_url,
                "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                **({} if config is None else {"OPENCODE_CONFIG_CONTENT": config}),
            },
        )
        assert lite.returncode == 0, lite.stderr
        assert "4096" not in lite.stdout and "restart notice" not in lite.stderr
        return [json.loads(line) for line in log.read_text().splitlines()], lite.stderr

    return launch


def _service(action: str, key: str) -> dict[str, object]:
    return {"argv": ["service", action], "key_sha256": _sha256(key)}


def _launch(key: str, *args: str) -> dict[str, object]:
    return {"argv": list(args), "key_sha256": _sha256(key)}


def _load_config(key: str, directory: Path) -> dict[str, object]:
    return {"argv": ["models"], "key_sha256": _sha256(key), "cwd": str(directory.resolve())}


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the stand-in opencode is a POSIX shell script")
def test_lite_opencode_restarts_a_running_background_server_only_when_the_launch_key_changed(
    launch_lite_opencode: _Launch, tmp_path: Path
):
    first, _ = launch_lite_opencode("sk-first", "run", "hello")
    assert first == [
        _service("status", "sk-first"),
        _service("restart", "sk-first"),
        _load_config("sk-first", tmp_path),
        _launch("sk-first", "run", "hello"),
    ]
    assert launch_lite_opencode("sk-first", "run", "hello")[0] == [_launch("sk-first", "run", "hello")]
    standalone, _ = launch_lite_opencode("sk-renewed", "--standalone")
    assert standalone == [_launch("sk-renewed", "--standalone")]
    renewed, _ = launch_lite_opencode("sk-renewed", "run", "hello")
    assert renewed == [
        _service("status", "sk-renewed"),
        _service("restart", "sk-renewed"),
        _load_config("sk-renewed", tmp_path),
        _launch("sk-renewed", "run", "hello"),
    ]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the stand-in opencode is a POSIX shell script")
@pytest.mark.parametrize("command", [(), ("mini",), ("run", "x")], ids=["tui", "mini", "run"])
def test_lite_opencode_starts_a_stopped_background_server_with_the_launch_key(
    launch_lite_opencode: _Launch, tmp_path: Path, command: tuple[str, ...]
):
    (tmp_path / "state" / "opencode" / "service.json").unlink()
    stopped, _ = launch_lite_opencode("sk-key", *command, status="stopped")
    assert stopped == [
        _service("status", "sk-key"),
        _service("start", "sk-key"),
        _load_config("sk-key", tmp_path),
        _launch("sk-key", *command),
    ]
    assert launch_lite_opencode("sk-key")[0] == [_launch("sk-key")]
    assert launch_lite_opencode("sk-key", "run", "x")[0] == [_launch("sk-key", "run", "x")]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the stand-in opencode is a POSIX shell script")
def test_a_server_running_after_opencode_had_none_is_restarted_with_the_launch_key(
    launch_lite_opencode: _Launch, tmp_path: Path, opencode_server_url: str
):
    state_file: Final = tmp_path / "state" / "opencode" / "service.json"
    state_file.unlink()
    assert launch_lite_opencode("sk-key", status_exit=1)[0] == [_service("status", "sk-key"), _launch("sk-key")]
    assert launch_lite_opencode("sk-key")[0] == [_launch("sk-key")]
    state_file.write_text(json.dumps({"id": "started-by-plain-opencode", "url": opencode_server_url}))
    assert launch_lite_opencode("sk-key")[0] == [
        _service("status", "sk-key"),
        _service("restart", "sk-key"),
        _load_config("sk-key", tmp_path),
        _launch("sk-key"),
    ]
    assert launch_lite_opencode("sk-key")[0] == [_launch("sk-key")]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the stand-in opencode is a POSIX shell script")
def test_an_upgraded_opencode_has_its_stopped_server_started_before_a_run(
    launch_lite_opencode: _Launch, tmp_path: Path
):
    (tmp_path / "state" / "opencode" / "service.json").unlink()
    assert launch_lite_opencode("sk-key", status_exit=1)[0] == [_service("status", "sk-key"), _launch("sk-key")]
    opencode: Final = tmp_path / "bin" / "opencode"
    upgrade: Final = tmp_path / "bin" / "opencode.new"
    upgrade.write_text(opencode.read_text())
    upgrade.chmod(0o700)
    upgrade.replace(opencode)
    assert launch_lite_opencode("sk-key", "run", "x", status="stopped")[0] == [
        _service("status", "sk-key"),
        _service("start", "sk-key"),
        _load_config("sk-key", tmp_path),
        _launch("sk-key", "run", "x"),
    ]
    assert launch_lite_opencode("sk-key")[0] == [_launch("sk-key")]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the stand-in opencode is a POSIX shell script")
def test_a_background_server_restarted_outside_lite_is_restarted_by_the_next_same_key_launch(
    launch_lite_opencode: _Launch, tmp_path: Path, opencode_server_url: str
):
    restart_then_launch = [
        _service("status", "sk-key"),
        _service("restart", "sk-key"),
        _load_config("sk-key", tmp_path),
        _launch("sk-key", "run", "x"),
    ]
    assert launch_lite_opencode("sk-key", "run", "x")[0] == restart_then_launch
    (tmp_path / "state" / "opencode" / "service.json").write_text(
        json.dumps({"id": "started-by-plain-opencode", "url": opencode_server_url})
    )
    assert launch_lite_opencode("sk-key", "run", "x")[0] == restart_then_launch
    assert launch_lite_opencode("sk-key", "run", "x")[0] == [_launch("sk-key", "run", "x")]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the stand-in opencode is a POSIX shell script")
def test_a_background_server_that_crashed_is_started_once_and_then_left_alone(
    launch_lite_opencode: _Launch, tmp_path: Path
):
    launch_lite_opencode("sk-key", "run", "x")
    state_file: Final = tmp_path / "state" / "opencode" / "service.json"
    with socket.create_server(("127.0.0.1", 0)) as closed:
        dead_url: Final = f"http://127.0.0.1:{closed.getsockname()[1]}"
    state_file.write_text(json.dumps({**json.loads(state_file.read_text()), "url": dead_url}))
    restarted, _ = launch_lite_opencode("sk-key", status="stopped")
    assert restarted == [
        _service("status", "sk-key"),
        _service("start", "sk-key"),
        _load_config("sk-key", tmp_path),
        _launch("sk-key"),
    ]
    assert launch_lite_opencode("sk-key", "run", "x")[0] == [_launch("sk-key", "run", "x")]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the stand-in opencode is a POSIX shell script")
def test_a_failed_restart_is_reported_and_retried_on_the_next_launch(launch_lite_opencode: _Launch, tmp_path: Path):
    failed, stderr = launch_lite_opencode("sk-key", "run", "x", restart_exit=1)
    assert failed == [_service("status", "sk-key"), _service("restart", "sk-key"), _launch("sk-key", "run", "x")]
    assert "could not restart OpenCode's background server" in stderr
    retried, stderr = launch_lite_opencode("sk-key", "run", "x")
    assert retried == [
        _service("status", "sk-key"),
        _service("restart", "sk-key"),
        _load_config("sk-key", tmp_path),
        _launch("sk-key", "run", "x"),
    ]
    assert "could not restart" not in stderr
    assert launch_lite_opencode("sk-key", "run", "x")[0] == [_launch("sk-key", "run", "x")]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the stand-in opencode is a POSIX shell script")
def test_a_prompt_for_another_directory_has_the_server_load_that_directorys_config_first(
    launch_lite_opencode: _Launch, tmp_path: Path
):
    project: Final = tmp_path / "project"
    project.mkdir()
    events, _ = launch_lite_opencode("sk-key", str(project), "-p", "hi")
    assert events == [
        _service("status", "sk-key"),
        _service("restart", "sk-key"),
        _load_config("sk-key", project),
        _launch("sk-key", str(project), "-p", "hi"),
    ]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the stand-in opencode is a POSIX shell script")
def test_a_prompt_waits_until_opencode_lists_the_litellm_models(launch_lite_opencode: _Launch, tmp_path: Path):
    project: Final = tmp_path / "project"
    project.mkdir()
    launch_lite_opencode("sk-key")
    late_listing: Final = "opencode/big-pickle|opencode/big-pickle|opencode/big-pickle,litellm/gpt"
    events, stderr = launch_lite_opencode("sk-key", str(project), "-p", "hi", models=late_listing)
    assert events == [*[_load_config("sk-key", project)] * 3, _launch("sk-key", str(project), "-p", "hi")]
    assert "not loaded" not in stderr


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the stand-in opencode is a POSIX shell script")
def test_a_launch_without_a_model_list_leaves_the_background_server_alone(
    launch_lite_opencode: _Launch, tmp_path: Path
):
    assert launch_lite_opencode("sk-key", "-p", "hi", config=None)[0] == [_launch("sk-key", "-p", "hi")]
    assert launch_lite_opencode("sk-key", "run", "x")[0] == [
        _service("status", "sk-key"),
        _service("restart", "sk-key"),
        _load_config("sk-key", tmp_path),
        _launch("sk-key", "run", "x"),
    ]
