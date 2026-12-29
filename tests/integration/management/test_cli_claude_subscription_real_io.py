import os
import pty
import sys
import uuid
from pathlib import Path
from typing import Final

import pytest
from pydantic import JsonValue

from tests.integration._support.client import Gateway, eventually
from tests.integration._support.database import read_rows

pytestmark: Final = pytest.mark.skipif(sys.platform == "win32", reason="Windows has no pseudo-terminal to capture from")

FIRST_TOKEN: Final = "sk-ant-oat" + "-first" * 20
SECOND_TOKEN: Final = "sk-ant-oat" + "-second" * 20


def _install_claude(directory: Path, token: str, *, exit_code: int = 0) -> None:
    directory.mkdir(exist_ok=True)
    executable: Final = directory / "claude"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "assert sys.argv[1:] == ['setup-token'] and sys.stdin.isatty() and sys.stdout.isatty()\n"
        f"token, width = {token!r}, os.get_terminal_size().columns\n"
        "print('Your OAuth token (valid for 1 year):\\n')\n"
        "print(*(token[start:start + width] for start in range(0, len(token), width)), sep='\\n')\n"
        "print('\\nStore this token securely.')\n"
        f"sys.exit({exit_code})\n"
    )
    executable.chmod(0o700)


def _lite_claude(gateway: Gateway, tmp_path: Path, *arguments: str) -> tuple[int, str]:
    root: Final = Path(os.environ.get("INTEGRATION_PROXY_ROOT") or Path(__file__).resolve().parents[3])
    chunks: Final[list[bytes]] = []

    def read(terminal: int) -> bytes:
        chunk: Final = os.read(terminal, 65536)
        chunks.append(chunk)
        return chunk

    status: Final = pty.spawn(
        (
            "/usr/bin/env",
            f"PATH={tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
            f"PYTHONPATH={root}",
            f"HOME={tmp_path}",
            sys.executable,
            "-P",
            "-c",
            "from litellm.cli.main import cli; cli()",
            "--base-url",
            str(gateway.client.base_url),
            "--api-key",
            gateway.key,
            "claude",
            *arguments,
        ),
        read,
        lambda _stdin: b"",
    )
    return os.waitstatus_to_exitcode(status), b"".join(chunks).decode()


def _stored(name: str) -> list[dict[str, JsonValue]]:
    return read_rows(
        'SELECT credential_values::text AS credential_values FROM "LiteLLM_CredentialsTable" WHERE credential_name = %s',
        (name,),
    )


def _models_on(gateway: Gateway, name: str) -> list[JsonValue]:
    return sorted(
        f"{model['model_name']} -> {model['litellm_params']['model']}"
        for model in gateway.get("/v1/model/info")["data"]
        if model["litellm_params"].get("litellm_credential_name") == name
    )


def test_one_command_connects_reconnects_and_disconnects_a_claude_subscription(
    gateway: Gateway, tmp_path: Path
) -> None:
    name: Final = f"subscription-{uuid.uuid4().hex}"
    models: Final = [
        "claude-subscription-haiku -> anthropic/claude-haiku-5-5",
        "claude-subscription-opus -> anthropic/claude-opus-5-6",
        "claude-subscription-sonnet -> anthropic/claude-sonnet-5-6",
    ]

    _install_claude(tmp_path / "bin", FIRST_TOKEN)
    code, output = _lite_claude(gateway, tmp_path, "connect", name)
    assert code == 0 and f"Connected {name}" in output and "-first" not in output, output
    first: Final = _stored(name)
    assert len(first) == 1 and FIRST_TOKEN not in str(first[0]["credential_values"]), first
    assert eventually(lambda: _models_on(gateway, name), lambda found: len(found) == len(models)) == models
    listed: Final = gateway.request("GET", "/credentials")
    assert name in listed.text and FIRST_TOKEN not in listed.text

    code, output = _lite_claude(gateway, tmp_path, "status")
    assert code == 0 and f"{name}: expires by " in output and "claude-subscription-opus (claude-opus-5-6)" in output, (
        output
    )

    _install_claude(tmp_path / "bin", SECOND_TOKEN)
    code, output = _lite_claude(gateway, tmp_path, "reconnect", name)
    assert code == 0 and "-second" not in output, output
    assert _stored(name) != first
    assert _models_on(gateway, name) == models

    code, output = _lite_claude(gateway, tmp_path, "disconnect", name)
    assert code == 0, output
    assert _stored(name) == []
    assert eventually(lambda: _models_on(gateway, name), lambda models: not models) == []


def test_a_failed_official_sign_in_saves_nothing(gateway: Gateway, tmp_path: Path) -> None:
    name: Final = f"subscription-{uuid.uuid4().hex}"
    _install_claude(tmp_path / "bin", FIRST_TOKEN, exit_code=1)

    code, output = _lite_claude(gateway, tmp_path, "connect", name)

    assert code == 1 and "Nothing was saved" in output and "-first" not in output, output
    assert _stored(name) == []
