"""Run only against a new AWS Emulator instance with its own local credentials."""

import os
import shutil
import signal
import subprocess
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Final

import boto3
import pytest
from botocore.client import BaseClient

from tests.integration._support.process import stop_child


@pytest.fixture
def emulator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unused_tcp_port: int
) -> Iterator[tuple[BaseClient, BaseClient]]:
    binary: Final = shutil.which("aws-emulator")
    if not binary:
        pytest.fail("Install AWS Emulator to exercise the AgentCore lifecycle")

    port: Final = str(unused_tcp_port)
    endpoint: Final = f"https://127.0.0.1:{port}"
    state: Final = tmp_path / ".aws" / "emulator" / port
    for key in list(os.environ):
        if key.startswith("AWS_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("AWS_ENDPOINT_URL", endpoint)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_CA_BUNDLE", str(state / "ca.pem"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(state / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(state / "emulator_credentials"))

    process: Final = subprocess.Popen(
        [binary, "--bind", "127.0.0.1", "-p", port, "-t", "off", "--idle-timeout", "180"],
        env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(150):
            assert process.poll() is None, f"Emulator exited during startup with status {process.returncode}"
            if (state / "emulator_credentials").is_file() and (state / "ca.pem").is_file():
                break
            time.sleep(0.2)
        else:
            pytest.fail("Emulator did not initialize")
        session: Final = boto3.Session()
        with closing(session.client("sts", endpoint_url=endpoint)) as sts:
            assert sts.get_caller_identity()["Account"] == "000000000000"
        with (
            closing(session.client("iam", endpoint_url=endpoint)) as iam,
            closing(session.client("bedrock-agentcore-control", endpoint_url=endpoint)) as control,
        ):
            yield iam, control
    finally:
        assert stop_child(process, grace_seconds=5) != -signal.SIGKILL, "Emulator did not stop gracefully"
