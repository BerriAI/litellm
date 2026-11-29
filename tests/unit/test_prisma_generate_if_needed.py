import hashlib
import importlib.util
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from subprocess import CompletedProcess
from typing import Final

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[2] / "litellm/scripts" / "prisma_generate_if_needed.py"
)
_spec = importlib.util.spec_from_file_location("prisma_generate_if_needed", _MODULE_PATH)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_stamp_changes_with_schema_and_with_prisma_version():
    stamp = mod.stamp_value(b"model A {}", "0.11.0")
    assert mod.stamp_value(b"model A {}", "0.11.0") == stamp
    assert mod.stamp_value(b"model B {}", "0.11.0") != stamp
    assert mod.stamp_value(b"model A {}", "0.12.0") != stamp


def test_skip_requires_a_matching_stamp(tmp_path):
    stamp = tmp_path / "stamp"
    expected = mod.stamp_value(b"schema", "0.11.0")
    assert mod.should_skip(stamp, expected, client_generated=True) is False
    stamp.write_text(expected)
    assert mod.should_skip(stamp, expected, client_generated=True) is True
    assert (
        mod.should_skip(stamp, mod.stamp_value(b"other", "0.11.0"), client_generated=True)
        is False
    )


def test_skip_requires_a_generated_client_even_with_a_matching_stamp(tmp_path):
    stamp = tmp_path / "stamp"
    expected = mod.stamp_value(b"schema", "0.11.0")
    stamp.write_text(expected)
    assert mod.should_skip(stamp, expected, client_generated=False) is False


def test_env_puts_this_interpreters_bin_dir_first_on_path():
    env = mod.env_with_own_bin_first({"PATH": "/usr/bin", "HOME": "/home"})
    bin_dir = str(Path(sys.executable).parent)
    assert env["PATH"].split(os.pathsep) == [bin_dir, "/usr/bin"]
    assert env["HOME"] == "/home"


def test_env_without_an_inherited_path_is_just_the_bin_dir():
    env = mod.env_with_own_bin_first({})
    assert env["PATH"] == str(Path(sys.executable).parent)


def test_generate_runs_prisma_with_its_own_bin_dir_leading_the_childs_path():
    seen = {}

    def recorder(cmd, cwd, env):
        seen["cmd"] = cmd
        seen["cwd"] = cwd
        seen["env"] = env
        return 0

    assert mod.run_generate(run=recorder) == 0
    assert seen["cmd"][:4] == [sys.executable, "-m", "prisma", "generate"]
    assert seen["cwd"] == mod.REPO_ROOT
    assert seen["env"]["PATH"].split(os.pathsep)[0] == str(Path(sys.executable).parent)


def test_failed_prisma_generation_retries_even_if_it_left_a_client_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    schema: Final = tmp_path / "schema.prisma"
    schema.write_text("model Example {}")
    stamp: Final = tmp_path / "stamp"
    installed: Final = tmp_path / "prisma-0.11.0.dist-info"
    installed.mkdir()
    (installed / "METADATA").write_text("Name: prisma\nVersion: 0.11.0\n")
    expected: Final = f"{hashlib.sha256(schema.read_bytes()).hexdigest()}:0.11.0"
    stamp.write_text(expected)
    package: Final = tmp_path / "prisma"
    package.mkdir()
    (package / "__init__.py").touch()
    client: Final = package / "client.py"
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "prisma", raising=False)
    monkeypatch.setattr(mod, "SCHEMA", schema)
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(mod, "STAMP", stamp)

    def first_attempt(cmd: Sequence[str], **_kwargs: object) -> CompletedProcess[str]:
        client.write_text("partial client")
        return CompletedProcess(cmd, 1)

    def retry(cmd: Sequence[str], **_kwargs: object) -> CompletedProcess[str]:
        client.write_text("complete client")
        return CompletedProcess(cmd, 0)

    monkeypatch.setattr(mod.subprocess, "run", first_attempt)
    assert mod.main() == 1
    monkeypatch.setattr(mod.subprocess, "run", retry)
    assert mod.main() == 0
    assert client.read_text() == "complete client"
    assert stamp.read_text() == expected
