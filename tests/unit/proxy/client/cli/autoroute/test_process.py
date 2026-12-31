import json
import locale
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final, Optional
from unittest.mock import patch

import click
import pytest
import requests
from dotenv import dotenv_values, find_dotenv
from pydantic import TypeAdapter

from litellm.proxy.client.cli.commands.autoroute import process as process_module
from litellm.proxy.client.cli.commands.autoroute.process import (
    pid_record_is_fresh,
    PidRecord,
    ProcessLaunchError,
    UpError,
    clear_pid_record,
    is_port_available,
    is_running,
    launch_proxy,
    missing_proxy_runtime_modules,
    poll_liveliness,
    read_pid_record,
    stop_launched_proxy,
    terminate,
    write_pid_record,
)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home: Final = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.delenv("LITELLM_MODE", raising=False)
    return home


def _write_home_dotenv(home: Path, monkeypatch: pytest.MonkeyPatch, settings: Mapping[str, str | Path]) -> None:
    (home / ".env").write_text("".join(f"{name}={value}\n" for name, value in settings.items()))
    for name in settings:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def _serve_once_shown(pipe: Path, content: str, shown: threading.Event) -> None:
    shown.wait(timeout=30)
    pipe.write_text(content)


_ENVIRONMENT: Final = TypeAdapter(dict[str, str])
_FOLDER: Final = TypeAdapter(Path)


def _settings_the_proxy_runs_with(
    popen_kwargs: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
) -> Mapping[str, str | None]:
    environment: Final = _ENVIRONMENT.validate_python(popen_kwargs.get("env") or os.environ)
    monkeypatch.chdir(_FOLDER.validate_python(popen_kwargs["cwd"]))
    if environment.get("LITELLM_MODE", "DEV") != "DEV":
        return dict(environment)
    return {**dotenv_values(find_dotenv(usecwd=True)), **environment}


class FakeProcess:
    def __init__(self, returncode: Optional[int] = None):
        self.returncode = returncode

    def poll(self) -> Optional[int]:
        return self.returncode


class FakeResponse:
    def __init__(self, status_code: int):
        self.status_code = status_code


class TestIsPortAvailable:
    def test_true_for_a_free_port(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            free_port = sock.getsockname()[1]
        assert is_port_available(free_port) is True

    def test_false_while_another_socket_holds_the_port(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            held_port = sock.getsockname()[1]
            assert is_port_available(held_port) is False


class TestLaunchProxy:
    def test_binds_loopback_only_not_all_interfaces(self, tmp_path):
        """proxy_cli.py's own --host default is 0.0.0.0 -- without an explicit override here, the
        ephemeral proxy would be reachable from other hosts on the network despite base_url always
        being built from 127.0.0.1, exposing its unauthenticated-until-master-key-lands routes."""
        config_path = tmp_path / "config.yaml"
        log_path = tmp_path / "proxy.log"

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(config_path, 12345, log_path)

        args = mock_popen.call_args[0][0]
        assert "--host" in args
        assert args[args.index("--host") + 1] == "127.0.0.1"

    def test_folders_the_proxy_puts_on_its_import_path_stay_inside_lites_folder(self, tmp_path, monkeypatch):
        start_folder = tmp_path / "home" / "project"
        start_folder.mkdir(parents=True)
        monkeypatch.chdir(start_folder)
        lite_folder = tmp_path / "home" / ".litellm" / "autorouter"

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(lite_folder / "config.yaml", 12345, lite_folder / "proxy.log")

        proxy_folder = mock_popen.call_args.kwargs["cwd"]
        import_path_folders = (proxy_folder.resolve(), (proxy_folder / ".." / "..").resolve())
        assert all(folder.is_relative_to(lite_folder.resolve()) for folder in import_path_folders)

    def test_relative_tls_paths_the_caller_exported_still_open_the_callers_files(self, tmp_path, monkeypatch):
        start_folder = tmp_path / "project"
        (start_folder / "certs").mkdir(parents=True)
        (start_folder / "corp-ca.pem").write_text("caller's bundle")
        monkeypatch.chdir(start_folder)
        monkeypatch.setenv("SSL_CERT_FILE", "corp-ca.pem")
        monkeypatch.setenv("REQUESTS_CA_BUNDLE", "./corp-ca.pem")
        monkeypatch.setenv("SSL_CERT_DIR", "certs")

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(tmp_path / "lite" / "config.yaml", 12345, tmp_path / "lite" / "proxy.log")

        proxy_folder = mock_popen.call_args.kwargs["cwd"]
        proxy_environment = mock_popen.call_args.kwargs.get("env", os.environ)
        assert (proxy_folder / proxy_environment["SSL_CERT_FILE"]).read_text() == "caller's bundle"
        assert (proxy_folder / proxy_environment["REQUESTS_CA_BUNDLE"]).read_text() == "caller's bundle"
        assert (proxy_folder / proxy_environment["SSL_CERT_DIR"]).samefile(start_folder / "certs")

    def test_relative_paths_in_other_settings_point_into_the_callers_folder_even_before_they_exist(
        self, tmp_path, monkeypatch
    ):
        start_folder = tmp_path / "project"
        start_folder.mkdir()
        (start_folder / "service-account.json").write_text("caller's credentials")
        monkeypatch.chdir(start_folder)
        monkeypatch.setenv("CUSTOM_TIKTOKEN_CACHE_DIR", "./tiktoken-cache")
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "service-account.json")
        monkeypatch.setenv("VERTEX_CREDENTIALS", "service-account.json")
        monkeypatch.setenv("GCS_PATH_SERVICE_ACCOUNT", "./service-account.json")

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(tmp_path / "lite" / "config.yaml", 12345, tmp_path / "lite" / "proxy.log")

        proxy_folder = mock_popen.call_args.kwargs["cwd"]
        proxy_environment = mock_popen.call_args.kwargs.get("env", os.environ)
        cache_folder = proxy_folder / proxy_environment["CUSTOM_TIKTOKEN_CACHE_DIR"]
        assert os.path.normpath(cache_folder) == os.path.normpath(start_folder / "tiktoken-cache")
        credentials_file = proxy_folder / proxy_environment["GOOGLE_APPLICATION_CREDENTIALS"]
        assert credentials_file.read_text() == "caller's credentials"
        assert (proxy_folder / proxy_environment["VERTEX_CREDENTIALS"]).read_text() == "caller's credentials"
        assert (proxy_folder / proxy_environment["GCS_PATH_SERVICE_ACCOUNT"]).read_text() == "caller's credentials"

    @pytest.mark.parametrize(
        "setting",
        [
            "AZURE_CLIENT_CERTIFICATE_PATH",
            "CLOUDSDK_CONFIG",
            "CLOUDSDK_CONTEXT_AWARE_CERTIFICATE_CONFIG_FILE_PATH",
            "OCI_KEY_FILE",
            "AICORE_CONFIG",
            "AICORE_HOME",
            "AICORE_CERT_FILE_PATH",
            "AICORE_KEY_FILE_PATH",
            "REDIS_GCP_SSL_CA_CERTS",
            "DATABASE_SSLROOTCERT",
            "OTEL_EXPORTER_OTLP_TRACES_CLIENT_CERTIFICATE",
            "OTEL_EXPORTER_OTLP_LOGS_CLIENT_KEY",
            "NETRC",
            "SSLKEYLOGFILE",
            "HF_HOME",
        ],
    )
    def test_relative_credential_paths_still_point_into_the_callers_folder(self, tmp_path, monkeypatch, setting):
        start_folder = tmp_path / "project"
        start_folder.mkdir()
        monkeypatch.chdir(start_folder)
        monkeypatch.setenv(setting, "credentials/key")

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(tmp_path / "lite" / "config.yaml", 12345, tmp_path / "lite" / "proxy.log")

        proxy_folder = mock_popen.call_args.kwargs["cwd"]
        proxy_environment = mock_popen.call_args.kwargs.get("env", os.environ)
        assert os.path.normpath(proxy_folder / proxy_environment[setting]) == os.path.normpath(
            start_folder / "credentials" / "key"
        )

    def test_relative_config_and_log_paths_still_point_into_the_callers_folder(self, tmp_path, monkeypatch):
        start_folder = tmp_path / "project"
        (start_folder / "lite").mkdir(parents=True)
        (start_folder / "lite" / "config.yaml").write_text("caller's config")
        monkeypatch.chdir(start_folder)

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(Path("lite") / "config.yaml", 12345, Path("lite") / "proxy.log")

        proxy_folder = mock_popen.call_args.kwargs["cwd"]
        proxy_arguments = mock_popen.call_args.args[0]
        config_argument = proxy_arguments[proxy_arguments.index("--config") + 1]
        assert (proxy_folder / config_argument).read_text() == "caller's config"
        assert Path(mock_popen.call_args.kwargs["stdout"].name).samefile(start_folder / "lite" / "proxy.log")

    @pytest.mark.parametrize("setting", ["SSL_CERT_DIR", "AWS_DATA_PATH", "PYTHONPATH"])
    def test_every_relative_folder_in_a_path_list_still_points_into_the_callers_folder(
        self, tmp_path, monkeypatch, setting
    ):
        start_folder = tmp_path / "project"
        start_folder.mkdir()
        monkeypatch.chdir(start_folder)
        monkeypatch.setenv(setting, os.pathsep.join(("certs", str(tmp_path / "shared"), "more/certs")))

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(tmp_path / "lite" / "config.yaml", 12345, tmp_path / "lite" / "proxy.log")

        proxy_folder = mock_popen.call_args.kwargs["cwd"]
        proxy_environment = mock_popen.call_args.kwargs.get("env", os.environ)
        assert [
            os.path.normpath(proxy_folder / entry) for entry in proxy_environment[setting].split(os.pathsep)
        ] == [
            os.path.normpath(start_folder / "certs"),
            os.path.normpath(tmp_path / "shared"),
            os.path.normpath(start_folder / "more" / "certs"),
        ]

    def test_settings_that_are_not_relative_paths_in_the_callers_folder_pass_through_unchanged(
        self, tmp_path, monkeypatch
    ):
        (tmp_path / "DEBUG").write_text("")
        monkeypatch.chdir(tmp_path)
        unchanged = {
            "SSL_VERIFY": "False",
            "SSL_CERT_FILE": "",
            "SSL_CERTIFICATE": "/etc/ssl/client.pem",
            "AWS_SHARED_CREDENTIALS_FILE": "~/.aws/credentials",
            "VERTEX_CREDENTIALS": '{"type": "service_account"}',
            "GCS_PATH_SERVICE_ACCOUNT": '{"type": "service_account"}',
            "FOCUS_GCS_PATH_SERVICE_ACCOUNT": '{"type": "service_account"}',
            "UI_LOGO_PATH": "https://example.com/logo.png",
            "LITELLM_LOG": "DEBUG",
        }
        for name, value in unchanged.items():
            monkeypatch.setenv(name, value)

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(tmp_path / "config.yaml", 12345, tmp_path / "proxy.log")

        proxy_environment = mock_popen.call_args.kwargs.get("env", os.environ)
        assert {name: proxy_environment[name] for name in unchanged} == unchanged

    @pytest.mark.parametrize(
        ("start_folder_parts", "other_dotenv_parts", "home_dotenv_reaches_proxy"),
        [
            (("home", "project"), ("unrelated",), True),
            (("outside", "project"), ("unrelated",), False),
            (("home", "project"), ("home", "project"), False),
        ],
        ids=["start_inside_home", "start_outside_home", "start_below_its_own_dotenv"],
    )
    def test_home_dotenv_reaches_the_proxy_only_when_the_callers_folder_would_have_found_it(
        self, tmp_path, monkeypatch, home, start_folder_parts, other_dotenv_parts, home_dotenv_reaches_proxy
    ):
        start_folder = tmp_path.joinpath(*start_folder_parts)
        other_dotenv_folder = tmp_path.joinpath(*other_dotenv_parts)
        start_folder.mkdir(parents=True)
        other_dotenv_folder.mkdir(parents=True, exist_ok=True)
        _write_home_dotenv(home, monkeypatch, {"FROM_HOME_DOTENV": "home"})
        (other_dotenv_folder / ".env").write_text("FROM_OTHER_DOTENV=other\n")
        monkeypatch.chdir(start_folder)

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(home / ".litellm" / "config.yaml", 12345, home / ".litellm" / "proxy.log")

        proxy_settings = _settings_the_proxy_runs_with(mock_popen.call_args.kwargs, monkeypatch)
        assert proxy_settings.get("FROM_HOME_DOTENV") == ("home" if home_dotenv_reaches_proxy else None)
        assert "FROM_OTHER_DOTENV" not in proxy_settings

    def test_relative_paths_in_home_dotenv_still_open_the_callers_files(self, monkeypatch, home):
        (home / "corp-ca.pem").write_text("caller's bundle")
        _write_home_dotenv(home, monkeypatch, {"SSL_CERT_FILE": "corp-ca.pem"})
        monkeypatch.chdir(home)

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(home / ".litellm" / "config.yaml", 12345, home / ".litellm" / "proxy.log")

        proxy_folder = mock_popen.call_args.kwargs["cwd"]
        proxy_settings = _settings_the_proxy_runs_with(mock_popen.call_args.kwargs, monkeypatch)
        assert (proxy_folder / proxy_settings["SSL_CERT_FILE"]).read_text() == "caller's bundle"

    @pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")
    def test_home_dotenv_still_reaches_the_proxy_when_lites_folder_is_a_symlink(self, tmp_path, monkeypatch, home):
        (tmp_path / "elsewhere").mkdir()
        (home / ".litellm").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
        _write_home_dotenv(home, monkeypatch, {"FROM_HOME_DOTENV": "home"})
        monkeypatch.chdir(home)

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(home / ".litellm" / "config.yaml", 12345, home / ".litellm" / "proxy.log")

        proxy_settings = _settings_the_proxy_runs_with(mock_popen.call_args.kwargs, monkeypatch)
        assert proxy_settings.get("FROM_HOME_DOTENV") == "home"

    @pytest.mark.parametrize(
        ("setting", "value"),
        [("LITELLM_MODE", "PRODUCTION"), ("PYTHON_DOTENV_DISABLED", "True")],
        ids=["outside_dev_mode", "dotenv_loading_disabled"],
    )
    def test_home_dotenv_stays_out_of_the_proxy_when_the_caller_turned_it_off(self, monkeypatch, home, setting, value):
        _write_home_dotenv(home, monkeypatch, {"FROM_HOME_DOTENV": "home"})
        monkeypatch.setenv(setting, value)
        monkeypatch.chdir(home)

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(home / ".litellm" / "config.yaml", 12345, home / ".litellm" / "proxy.log")

        proxy_settings = _settings_the_proxy_runs_with(mock_popen.call_args.kwargs, monkeypatch)
        assert "FROM_HOME_DOTENV" not in proxy_settings

    @pytest.mark.skipif(sys.flags.utf8_mode, reason="UTF-8 mode reads every file as UTF-8 whatever the locale says")
    def test_non_ascii_home_dotenv_reaches_the_proxy_under_a_non_utf8_locale(self, monkeypatch, home):
        (home / ".env").write_text("# 東京\nCITY=café\n", encoding="utf-8")
        monkeypatch.delenv("CITY", raising=False)
        monkeypatch.chdir(home)
        previous_locale = locale.setlocale(locale.LC_CTYPE)
        locale.setlocale(locale.LC_CTYPE, "C")
        try:
            with patch.object(process_module.subprocess, "Popen") as mock_popen:
                launch_proxy(home / ".litellm" / "config.yaml", 12345, home / ".litellm" / "proxy.log")
        finally:
            locale.setlocale(locale.LC_CTYPE, previous_locale)

        proxy_settings = _settings_the_proxy_runs_with(mock_popen.call_args.kwargs, monkeypatch)
        assert proxy_settings.get("CITY") == "café"

    def test_settings_the_caller_exported_win_over_home_dotenv(self, monkeypatch, home):
        _write_home_dotenv(home, monkeypatch, {"LITELLM_LOG": "DEBUG"})
        monkeypatch.setenv("LITELLM_LOG", "INFO")
        monkeypatch.chdir(home)

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(home / ".litellm" / "config.yaml", 12345, home / ".litellm" / "proxy.log")

        proxy_settings = _settings_the_proxy_runs_with(mock_popen.call_args.kwargs, monkeypatch)
        assert proxy_settings["LITELLM_LOG"] == "INFO"

    def test_references_in_home_dotenv_read_the_callers_exported_value_first(self, monkeypatch, home):
        _write_home_dotenv(home, monkeypatch, {"DOCS_FLAG": "True", "NO_DOCS": "${DOCS_FLAG}"})
        monkeypatch.setenv("DOCS_FLAG", "False")
        monkeypatch.chdir(home)

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(home / ".litellm" / "config.yaml", 12345, home / ".litellm" / "proxy.log")

        proxy_settings = _settings_the_proxy_runs_with(mock_popen.call_args.kwargs, monkeypatch)
        assert proxy_settings["NO_DOCS"] == "False"

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes need a POSIX system")
    def test_a_home_dotenv_served_through_a_named_pipe_still_reaches_the_proxy(self, monkeypatch, home):
        monkeypatch.delenv("FROM_HOME_DOTENV", raising=False)
        os.mkfifo(home / ".env")
        threading.Thread(
            target=(home / ".env").write_text, args=("FROM_HOME_DOTENV=home\n",), daemon=True
        ).start()
        monkeypatch.chdir(home)

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(home / ".litellm" / "config.yaml", 12345, home / ".litellm" / "proxy.log")

        proxy_settings = _settings_the_proxy_runs_with(mock_popen.call_args.kwargs, monkeypatch)
        assert proxy_settings.get("FROM_HOME_DOTENV") == "home"

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes need a POSIX system")
    def test_start_says_it_is_waiting_while_nothing_serves_a_home_dotenv_pipe(self, monkeypatch, home, capfd):
        monkeypatch.delenv("FROM_HOME_DOTENV", raising=False)
        monkeypatch.setattr(process_module, "_SLOW_DOTENV_NOTICE_SECONDS", 0)
        os.mkfifo(home / ".env")
        notice_shown: Final = threading.Event()
        show: Final = process_module.click.echo

        def show_and_flag(*args: object, **kwargs: object) -> None:
            show(*args, **kwargs)
            notice_shown.set()

        monkeypatch.setattr(process_module.click, "echo", show_and_flag)
        threading.Thread(
            target=_serve_once_shown, args=(home / ".env", "FROM_HOME_DOTENV=home\n", notice_shown), daemon=True
        ).start()
        monkeypatch.chdir(home)

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(home / ".litellm" / "config.yaml", 12345, home / ".litellm" / "proxy.log")

        assert f"Still reading {home / '.env'}" in capfd.readouterr().err
        proxy_settings = _settings_the_proxy_runs_with(mock_popen.call_args.kwargs, monkeypatch)
        assert proxy_settings.get("FROM_HOME_DOTENV") == "home"

    def test_a_proxy_server_in_home_dotenv_reaches_the_proxy_but_not_lites_health_check(self, monkeypatch, home):
        for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy"):
            monkeypatch.delenv(name, raising=False)
        _write_home_dotenv(home, monkeypatch, {"HTTP_PROXY": "http://proxy.invalid:3128"})
        monkeypatch.chdir(home)

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(home / ".litellm" / "config.yaml", 12345, home / ".litellm" / "proxy.log")

        proxy_settings = _settings_the_proxy_runs_with(mock_popen.call_args.kwargs, monkeypatch)
        health_check_proxies = requests.utils.get_environ_proxies("http://127.0.0.1:12345/health/liveliness")
        assert proxy_settings["HTTP_PROXY"] == "http://proxy.invalid:3128"
        assert health_check_proxies.get("http") != "http://proxy.invalid:3128"

    @pytest.mark.parametrize(
        "setting",
        [
            "PYTHONPATH",
            "LC_ALL",
            "LANG",
            "LANGUAGE",
            "LD_PRELOAD",
            "DYLD_INSERT_LIBRARIES",
            "MALLOC_ARENA_MAX",
            "GLIBC_TUNABLES",
        ],
    )
    def test_settings_that_shape_how_a_process_starts_stay_out_of_the_proxys_start(
        self, tmp_path, monkeypatch, home, setting
    ):
        _write_home_dotenv(
            home,
            monkeypatch,
            {setting: tmp_path / "planted", "FROM_HOME_DOTENV": "home", "LANGFUSE_HOST": "http://langfuse.invalid"},
        )
        with (home / ".env").open("a") as home_dotenv:
            home_dotenv.write("SETTING_WITHOUT_A_VALUE\n")
        monkeypatch.chdir(home)

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(home / ".litellm" / "config.yaml", 12345, home / ".litellm" / "proxy.log")

        proxy_settings: Final = _settings_the_proxy_runs_with(mock_popen.call_args.kwargs, monkeypatch)
        assert setting not in proxy_settings
        assert "SETTING_WITHOUT_A_VALUE" not in proxy_settings
        assert proxy_settings["FROM_HOME_DOTENV"] == "home"
        assert proxy_settings["LANGFUSE_HOST"] == "http://langfuse.invalid"

    @pytest.mark.parametrize(
        ("setting", "value"),
        [("PYTHON_GC_THRESHOLD", "12345,11,12"), ("PYTHONASYNCIODEBUG", "1"), ("PYTHONBREAKPOINT", "0")],
    )
    def test_python_settings_read_after_start_in_home_dotenv_still_reach_the_proxy(
        self, monkeypatch, home, setting, value
    ):
        _write_home_dotenv(home, monkeypatch, {setting: value})
        monkeypatch.chdir(home)

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(home / ".litellm" / "config.yaml", 12345, home / ".litellm" / "proxy.log")

        proxy_settings: Final = _settings_the_proxy_runs_with(mock_popen.call_args.kwargs, monkeypatch)
        assert proxy_settings[setting] == value

    @pytest.mark.parametrize(
        ("setting", "value"),
        [("HF_HOME", "$HOME/hf-cache"), ("HF_HOME", "%USERPROFILE%/hf-cache"), ("AWS_DATA_PATH", "$HOME/aws-data")],
    )
    def test_paths_in_home_dotenv_that_start_from_a_variable_reach_the_proxy_unchanged(
        self, monkeypatch, home, setting, value
    ):
        _write_home_dotenv(home, monkeypatch, {setting: value})
        monkeypatch.chdir(home)

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(home / ".litellm" / "config.yaml", 12345, home / ".litellm" / "proxy.log")

        proxy_settings: Final = _settings_the_proxy_runs_with(mock_popen.call_args.kwargs, monkeypatch)
        assert proxy_settings[setting] == value

    def test_an_unreadable_home_dotenv_stops_start_with_an_error_naming_it(self, monkeypatch, home):
        (home / ".env").write_bytes(b"FROM_HOME_DOTENV=caf\xe9\n")
        monkeypatch.chdir(home)

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            with pytest.raises(click.ClickException, match=r"\.env"):
                launch_proxy(home / ".litellm" / "config.yaml", 12345, home / ".litellm" / "proxy.log")

        mock_popen.assert_not_called()

    @pytest.mark.skipif(os.name == "nt", reason="Windows cannot remove the current folder")
    def test_starting_from_a_deleted_folder_still_launches_the_proxy_with_the_callers_settings(
        self, tmp_path, monkeypatch
    ):
        deleted_folder = tmp_path / "deleted"
        deleted_folder.mkdir()
        monkeypatch.chdir(deleted_folder)
        deleted_folder.rmdir()
        monkeypatch.setenv("SSL_CERT_FILE", "corp-ca.pem")

        with patch.object(process_module.subprocess, "Popen") as mock_popen:
            launch_proxy(tmp_path / "lite" / "config.yaml", 12345, tmp_path / "lite" / "proxy.log")

        assert mock_popen.call_args.kwargs["cwd"].is_dir()
        proxy_environment = mock_popen.call_args.kwargs.get("env") or os.environ
        assert proxy_environment["SSL_CERT_FILE"] == "corp-ca.pem"


@pytest.fixture
def platform_shows_no_command(monkeypatch):
    monkeypatch.setattr(process_module, "_command_line", lambda pid: None)


def _raise_process_lookup(_pid: int) -> int:
    raise ProcessLookupError


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")
@pytest.mark.parametrize(
    ("session_of", "port_is_free", "group_exists", "expected_target"),
    [
        (lambda pid: pid, False, True, "group"),
        (_raise_process_lookup, False, True, "group"),
        (lambda pid: pid, False, False, "pid"),
        (lambda pid: pid - 1, False, True, "pid"),
        (_raise_process_lookup, True, True, "pid"),
    ],
    ids=[
        "launched_proxy_and_its_workers",
        "workers_left_by_a_dead_proxy_still_holding_its_port",
        "pid_leading_no_group",
        "group_leader_inside_another_session",
        "group_left_by_a_dead_leader_that_does_not_hold_the_port",
    ],
)
def test_terminate_signals_the_group_only_for_a_proxy_leading_its_own_session(
    monkeypatch, session_of, port_is_free, group_exists, expected_target
):
    proxy_pid = 4242
    sent: list[tuple[str, int, int]] = []

    def _killpg(pgid: int, sig: int) -> None:
        if not group_exists:
            raise ProcessLookupError
        sent.append(("group", pgid, sig))

    monkeypatch.setattr(process_module.os, "getsid", session_of)
    monkeypatch.setattr(process_module, "is_port_available", lambda port: port_is_free)
    monkeypatch.setattr(process_module.os, "killpg", _killpg)
    monkeypatch.setattr(process_module.os, "kill", lambda pid, sig: sent.append(("pid", pid, sig)))

    terminate(proxy_pid, 4321, grace_period=0)

    assert [signalled for signalled in sent if signalled[2] != 0] == [
        (expected_target, proxy_pid, signal.SIGTERM),
        (expected_target, proxy_pid, signal.SIGKILL),
    ]


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")
def test_terminate_leaves_the_rest_of_another_sessions_job_alone_after_its_leader_dies(monkeypatch):
    job_leader_pid = 4242
    sent: list[tuple[str, int]] = []

    def _session_of(pid: int) -> int:
        if ("pid", signal.SIGTERM) in sent:
            raise ProcessLookupError
        return pid - 1

    def _kill(_pid: int, sig: int) -> None:
        if ("pid", signal.SIGTERM) in sent:
            raise ProcessLookupError
        sent.append(("pid", sig))

    monkeypatch.setattr(process_module.os, "getsid", _session_of)
    monkeypatch.setattr(process_module.os, "killpg", lambda _pgid, sig: sent.append(("group", sig)))
    monkeypatch.setattr(process_module.os, "kill", _kill)

    terminate(job_leader_pid, 4321, grace_period=5)

    assert [signalled for signalled in sent if signalled[1] != 0] == [("pid", signal.SIGTERM)]


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")
def test_terminate_does_not_escalate_once_the_proxy_has_stopped(monkeypatch):
    sent: list[int] = []

    def _killpg(_pgid: int, sig: int) -> None:
        if signal.SIGTERM in sent:
            raise ProcessLookupError
        sent.append(sig)

    def _kill(_pid: int, sig: int) -> None:
        sent.append(sig)
        raise ProcessLookupError

    monkeypatch.setattr(process_module.os, "getsid", lambda pid: pid)
    monkeypatch.setattr(process_module.os, "killpg", _killpg)
    monkeypatch.setattr(process_module.os, "kill", _kill)

    terminate(4242, 4321, grace_period=5)

    assert [sig for sig in sent if sig != 0] == [signal.SIGTERM]


_PROXY_ON_4321 = "/usr/bin/python3 -m litellm.proxy.proxy_cli --config /h/config.yaml --port 4321 --host 127.0.0.1"


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")
@pytest.mark.parametrize(
    ("signal_answer", "command", "port_is_free", "expected"),
    [
        (None, _PROXY_ON_4321, True, True),
        (None, "-zsh", False, False),
        (None, _PROXY_ON_4321.replace("4321", "43210"), False, False),
        (None, "/usr/bin/python3 -m http.server --port 4321", False, False),
        (PermissionError, _PROXY_ON_4321, False, True),
        (PermissionError, "/usr/sbin/sshd -D", False, False),
    ],
    ids=[
        "proxy_still_starting_before_it_binds_its_port",
        "own_shell_that_took_the_pid_while_another_program_holds_the_port",
        "another_proxy_on_a_different_port",
        "another_program_on_the_recorded_port",
        "another_accounts_proxy_on_the_recorded_port",
        "another_accounts_daemon_while_another_program_holds_the_port",
    ],
)
def test_a_recorded_pid_counts_as_running_only_when_it_runs_the_proxy_on_the_recorded_port(
    monkeypatch, signal_answer, command, port_is_free, expected
):
    def _answer(_pgid: int, _sig: int) -> None:
        if signal_answer is not None:
            raise signal_answer

    monkeypatch.setattr(process_module.os, "getsid", lambda pid: pid)
    monkeypatch.setattr(process_module.os, "killpg", _answer)
    monkeypatch.setattr(process_module, "_command_line", lambda pid: command)
    monkeypatch.setattr(process_module, "is_port_available", lambda port: port_is_free)

    assert is_running(4242, 4321) is expected


def _holds_within_30_seconds(condition: Callable[[], bool]) -> bool:
    deadline: Final = time.monotonic() + 30
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.05)
    return condition()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_the_command_line_names_a_live_process_and_nothing_for_a_zombie_or_a_gone_pid():
    child = subprocess.Popen(
        [sys.executable, "-I", "-c", "import time; time.sleep(120)", "autoroute-command-line-marker"],
    )
    try:
        assert _holds_within_30_seconds(
            lambda: "autoroute-command-line-marker" in (process_module._command_line(child.pid) or "")
        )
        child.kill()
        assert _holds_within_30_seconds(
            lambda: Path(f"/proc/{child.pid}/stat").read_text().split(") ", 1)[1][0] == "Z"
        )

        assert process_module._command_line(child.pid) is None
    finally:
        child.kill()
        child.wait()
    assert process_module._command_line(child.pid) is None


@pytest.mark.parametrize(
    ("stdout", "returncode", "expected"),
    [
        ("Ss   " + _PROXY_ON_4321 + "\n", 0, _PROXY_ON_4321),
        ("Z    <defunct>\n", 0, None),
        ("Ss   (python3.12)\n", 0, None),
        ("", 1, None),
    ],
    ids=["live_proxy", "zombie", "another_accounts_process", "gone"],
)
def test_macos_reads_the_command_line_from_ps(monkeypatch, stdout, returncode, expected):
    monkeypatch.setattr(process_module.sys, "platform", "darwin")
    monkeypatch.setattr(
        process_module.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], returncode, stdout=stdout, stderr=""),
    )

    assert process_module._command_line(4242) == expected


class _ProxyHeldUnreapedByAnotherLite:
    """What `lite autoroute stop` sees while a `lite autoroute start` in another terminal still holds the proxy: SIGTERM
    makes it exit, and from then on macOS refuses its group with EPERM while its zombie still accepts a signal by
    pid."""

    def __init__(self) -> None:
        self.pid: Final = 4242
        self.received: Final[list[tuple[str, int]]] = []
        self._exited = False

    def getsid(self, pid: int) -> int:
        if self._exited:
            raise ProcessLookupError
        return pid

    def killpg(self, _pgid: int, sig: int) -> None:
        if sig != 0:
            self.received.append(("group", sig))
        if self._exited:
            raise PermissionError
        if sig == signal.SIGTERM:
            self._exited = True

    def kill(self, _pid: int, sig: int) -> None:
        if sig != 0:
            self.received.append(("pid", sig))


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")
def test_stop_from_another_terminal_treats_a_group_macos_refuses_after_sigterm_as_stopped(monkeypatch):
    proxy = _ProxyHeldUnreapedByAnotherLite()
    waits: list[float] = []
    monkeypatch.setattr(process_module.os, "getsid", proxy.getsid)
    monkeypatch.setattr(process_module.os, "killpg", proxy.killpg)
    monkeypatch.setattr(process_module.os, "kill", proxy.kill)
    monkeypatch.setattr(process_module.time, "sleep", waits.append)

    terminate(proxy.pid, 4321, grace_period=5)

    assert proxy.received == [("group", signal.SIGTERM)]
    assert waits == []


def _refuse(_pid: int, _sig: int) -> None:
    raise PermissionError


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")
@pytest.mark.parametrize(
    ("session_of", "port_is_free", "expected"),
    [
        (lambda pid: pid, False, True),
        (lambda pid: pid - 1, False, True),
        (lambda pid: pid, True, False),
        (lambda pid: pid - 1, True, False),
    ],
    ids=[
        "live_proxy_group_still_holding_its_port",
        "live_proxy_pid_still_holding_its_port",
        "group_leader_that_took_a_dead_proxys_pid",
        "process_that_took_a_dead_proxys_pid",
    ],
)
def test_a_recorded_pid_this_user_may_not_signal_counts_as_running_only_while_the_proxy_port_is_held(
    monkeypatch, platform_shows_no_command, session_of, port_is_free, expected
):
    monkeypatch.setattr(process_module.os, "getsid", session_of)
    monkeypatch.setattr(process_module.os, "killpg", _refuse)
    monkeypatch.setattr(process_module.os, "kill", _refuse)
    monkeypatch.setattr(process_module, "is_port_available", lambda port: port_is_free)

    assert is_running(4242, 4321) is expected


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")
@pytest.mark.parametrize(
    ("starting", "port_is_free", "expected"),
    [(False, False, True), (False, True, False), (True, True, True)],
    ids=["proxy_holding_its_port", "pid_reused_after_the_proxy_exited", "proxy_still_starting"],
)
def test_a_live_recorded_pid_this_user_may_signal_counts_as_running_only_while_the_port_is_in_use_or_it_is_starting(
    monkeypatch, platform_shows_no_command, starting, port_is_free, expected
):
    monkeypatch.setattr(process_module.os, "getsid", lambda pid: pid)
    monkeypatch.setattr(process_module.os, "killpg", lambda _pgid, _sig: None)
    monkeypatch.setattr(process_module, "is_port_available", lambda port: port_is_free)

    assert is_running(4242, 4321, starting=starting) is expected


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")
def test_stop_shrugs_off_the_refused_sigkill_when_the_last_worker_exits_just_before_it(monkeypatch):
    sent: list[int] = []

    def _killpg(_pgid: int, sig: int) -> None:
        if sig == signal.SIGKILL:
            raise PermissionError
        sent.append(sig)

    monkeypatch.setattr(process_module.os, "getsid", lambda pid: pid)
    monkeypatch.setattr(process_module.os, "killpg", _killpg)

    terminate(4242, 4321, grace_period=0)

    assert [sig for sig in sent if sig != 0] == [signal.SIGTERM]


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")
def test_stop_never_reports_a_live_proxy_this_user_may_not_signal_as_stopped(monkeypatch):
    monkeypatch.setattr(process_module.os, "getsid", lambda pid: pid)
    monkeypatch.setattr(process_module.os, "killpg", _refuse)

    with pytest.raises(PermissionError):
        terminate(4242, 4321, grace_period=0)


class _ProxyThatExitsOnSigterm:
    """A launched proxy that exits on SIGTERM and stays a zombie until polled, with the group answers the OS gives."""

    def __init__(
        self,
        zombie_group_answer: Optional[type[OSError]],
        reaped_group_answer: type[OSError],
        worker_outlives_it_for: int = 0,
    ) -> None:
        self.pid: Final = 4242
        self.received: Final[list[int]] = []
        self._zombie_group_answer: Final = zombie_group_answer
        self._reaped_group_answer: Final = reaped_group_answer
        self._worker_probes_left = worker_outlives_it_for
        self._state = "running"

    def poll(self) -> Optional[int]:
        if self._state == "running":
            return None
        self._state = "reaped"
        return -signal.SIGTERM

    def killpg(self, pgid: int, sig: int) -> None:
        assert pgid == self.pid
        if sig == signal.SIGKILL:
            self.received.append(sig)
        if self._state == "reaped" and self._worker_probes_left > 0:
            self._worker_probes_left -= 1
            if sig not in (0, signal.SIGKILL):
                self.received.append(sig)
            return
        if self._state == "reaped":
            raise self._reaped_group_answer
        if self._state == "exited" and self._zombie_group_answer is not None:
            raise self._zombie_group_answer
        if sig not in (0, signal.SIGKILL):
            self.received.append(sig)
        if sig == signal.SIGTERM:
            self._state = "exited"


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")
@pytest.mark.parametrize(
    ("zombie_group_answer", "reaped_group_answer"),
    [(PermissionError, ProcessLookupError), (None, ProcessLookupError), (PermissionError, PermissionError)],
    ids=[
        "macos_refuses_a_group_holding_only_the_zombie",
        "linux_signals_a_group_holding_only_the_zombie",
        "macos_refuses_a_group_holding_only_exited_workers_after_the_reap",
    ],
)
def test_stopping_the_launched_proxy_neither_raises_nor_waits_out_the_grace_period_once_it_exits(
    monkeypatch, zombie_group_answer, reaped_group_answer
):
    proxy = _ProxyThatExitsOnSigterm(zombie_group_answer, reaped_group_answer)
    monkeypatch.setattr(process_module.os, "killpg", proxy.killpg)

    stop_launched_proxy(proxy, grace_period=5)

    assert proxy.received == [signal.SIGTERM]


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")
@pytest.mark.parametrize(
    ("worker_outlives_it_for", "grace_period", "expected"),
    [(2, 5.0, [signal.SIGTERM]), (1_000_000, 0.0, [signal.SIGTERM, signal.SIGKILL])],
    ids=["worker_exits_within_the_grace_period", "worker_ignores_sigterm"],
)
def test_stopping_the_launched_proxy_keeps_after_a_worker_still_in_its_group_once_the_proxy_exits(
    monkeypatch, worker_outlives_it_for, grace_period, expected
):
    proxy = _ProxyThatExitsOnSigterm(None, ProcessLookupError, worker_outlives_it_for=worker_outlives_it_for)
    monkeypatch.setattr(process_module.os, "killpg", proxy.killpg)

    stop_launched_proxy(proxy, grace_period=grace_period)

    assert proxy.received == expected


class _ProxyThatAlreadyExited:
    def __init__(self) -> None:
        self.pid: Final = 4242
        self.attempted: Final[list[int]] = []

    def poll(self) -> Optional[int]:
        return 1

    def killpg(self, _pgid: int, sig: int) -> None:
        self.attempted.append(sig)
        raise ProcessLookupError


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")
def test_stopping_a_launched_proxy_that_already_exited_with_no_workers_left_sends_no_signal(monkeypatch):
    proxy = _ProxyThatAlreadyExited()
    monkeypatch.setattr(process_module.os, "killpg", proxy.killpg)

    stop_launched_proxy(proxy, grace_period=5)

    assert [sig for sig in proxy.attempted if sig != 0] == []


class _ProxyWithoutItsOwnSession:
    def __init__(self) -> None:
        self.pid: Final = 4242
        self.received: Final[list[int]] = []
        self._returncode: Optional[int] = None

    def poll(self) -> Optional[int]:
        return self._returncode

    def send_signal(self, sig: int) -> None:
        self.received.append(sig)
        self._returncode = 1


def test_stopping_a_launched_proxy_that_has_no_session_of_its_own_signals_only_that_process(monkeypatch):
    proxy = _ProxyWithoutItsOwnSession()
    monkeypatch.setattr(process_module, "_STARTS_OWN_SESSION", False)
    monkeypatch.setattr(process_module.os, "killpg", lambda *_: pytest.fail("signalled a group"), raising=False)

    stop_launched_proxy(proxy, grace_period=5)

    assert proxy.received == [signal.SIGTERM]


class _ProxyThatExitsRightAfterTheFirstPoll:
    def __init__(self) -> None:
        self.pid: Final = 4242
        self.attempted: Final[list[int]] = []
        self._polls = 0

    def poll(self) -> Optional[int]:
        self._polls += 1
        return None if self._polls == 1 else -signal.SIGTERM

    def killpg(self, _pgid: int, sig: int) -> None:
        self.attempted.append(sig)
        raise PermissionError if self._polls == 1 else ProcessLookupError


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX only")
def test_stopping_the_launched_proxy_shrugs_off_the_refusal_when_it_exits_between_the_check_and_the_signal(
    monkeypatch,
):
    proxy = _ProxyThatExitsRightAfterTheFirstPoll()
    monkeypatch.setattr(process_module.os, "killpg", proxy.killpg)

    stop_launched_proxy(proxy, grace_period=5)

    assert signal.SIGKILL not in proxy.attempted


class TestPidRecordRoundTrip:
    def test_write_then_read_round_trips(self, tmp_path):
        path = tmp_path / "pid.json"
        record = PidRecord(pid=123, port=4000, config_path="/tmp/config.yaml", log_path="/tmp/proxy.log")

        write_pid_record(record, path)

        assert read_pid_record(path) == record

    def test_read_missing_file_returns_none(self, tmp_path):
        assert read_pid_record(tmp_path / "missing.json") is None

    def test_read_raises_clean_error_on_corrupt_content(self, tmp_path):
        path = tmp_path / "pid.json"
        path.write_text("not json at all {{{")

        with pytest.raises(UpError, match="invalid or unexpected JSON"):
            read_pid_record(path)

    @pytest.mark.parametrize("recorded_pid", [1, 0, -1])
    def test_read_refuses_a_pid_no_launched_proxy_can_have(self, tmp_path, recorded_pid):
        path = tmp_path / "pid.json"
        path.write_text(json.dumps({"pid": recorded_pid, "port": 4321, "config_path": "c", "log_path": "l"}))

        with pytest.raises(UpError, match="names a pid of 1 or below"):
            read_pid_record(path)

    def test_read_refuses_a_pid_past_what_the_process_calls_take(self, tmp_path):
        path = tmp_path / "pid.json"
        path.write_text(json.dumps({"pid": 2_147_483_648, "port": 4321, "config_path": "c", "log_path": "l"}))

        with pytest.raises(UpError, match="names a pid above 2147483647"):
            read_pid_record(path)

    @pytest.mark.parametrize("recorded_port", [0, 65536])
    def test_read_refuses_a_port_no_proxy_can_listen_on(self, tmp_path, recorded_port):
        path = tmp_path / "pid.json"
        path.write_text(json.dumps({"pid": 123, "port": recorded_port, "config_path": "c", "log_path": "l"}))

        with pytest.raises(UpError, match="invalid or unexpected JSON"):
            read_pid_record(path)

    @pytest.mark.parametrize(("age_seconds", "expected"), [(0, True), (120, False)], ids=["just_written", "stale"])
    def test_a_record_counts_as_fresh_only_while_its_proxy_may_still_be_starting(self, tmp_path, age_seconds, expected):
        path = tmp_path / "pid.json"
        write_pid_record(PidRecord(pid=123, port=4321, config_path="c", log_path="l"), path)
        written_at = time.time() - age_seconds
        os.utime(path, (written_at, written_at))

        assert pid_record_is_fresh(path) is expected

    def test_a_missing_record_is_not_fresh(self, tmp_path):
        assert pid_record_is_fresh(tmp_path / "missing.json") is False

    def test_clear_removes_an_existing_record(self, tmp_path):
        path = tmp_path / "pid.json"
        write_pid_record(PidRecord(pid=1, port=1, config_path="a", log_path="b"), path)
        assert path.exists()

        clear_pid_record(path)

        assert not path.exists()

    def test_clear_missing_file_is_a_no_op(self, tmp_path):
        clear_pid_record(tmp_path / "missing.json")

    def test_write_creates_parent_directories(self, tmp_path):
        path = tmp_path / "nested" / "dir" / "pid.json"

        write_pid_record(PidRecord(pid=1, port=1, config_path="a", log_path="b"), path)

        assert path.exists()


class TestIsRunning:
    def test_current_process_holding_the_port_is_running(self, platform_shows_no_command):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()

            assert is_running(os.getpid(), listener.getsockname()[1]) is True

    def test_huge_unlikely_pid_is_not_running(self):
        assert is_running(2**30, 4321) is False


class TestPollLiveliness:
    def test_succeeds_when_health_check_returns_200_quickly(self, monkeypatch, tmp_path):
        monkeypatch.setattr(process_module.requests, "get", lambda url, timeout: FakeResponse(200))

        poll_liveliness("http://127.0.0.1:4000", tmp_path / "proxy.log", FakeProcess(), timeout=5.0)

    def test_raises_with_log_tail_when_timeout_elapses(self, monkeypatch, tmp_path):
        log_path = tmp_path / "proxy.log"
        log_path.write_text("line one\nline two\nline three\n")
        monkeypatch.setattr(process_module.requests, "get", lambda url, timeout: FakeResponse(500))
        monkeypatch.setattr(process_module.time, "sleep", lambda seconds: None)

        with pytest.raises(ProcessLaunchError) as exc_info:
            poll_liveliness("http://127.0.0.1:4000", log_path, FakeProcess(), timeout=0.05)

        assert "never became healthy" in str(exc_info.value)
        assert "line three" in str(exc_info.value)

    def test_raises_immediately_when_process_already_exited(self, tmp_path):
        log_path = tmp_path / "proxy.log"
        log_path.write_text("crash log line")

        with pytest.raises(ProcessLaunchError) as exc_info:
            poll_liveliness("http://127.0.0.1:4000", log_path, FakeProcess(returncode=1), timeout=5.0)

        assert "exited early" in str(exc_info.value)
        assert "crash log line" in str(exc_info.value)


class TestMissingProxyRuntimeModules:
    def test_flags_absent_modules_only(self, monkeypatch):
        """A thin litellm[cli] install lacks the proxy runtime; the missing ones must be reported
        (by name, for an actionable error) while modules that are importable are not."""
        monkeypatch.setattr(
            process_module,
            "_PROXY_RUNTIME_MODULES",
            ("os", "litellm_autoroute_definitely_absent_pkg", "socket"),
        )

        assert missing_proxy_runtime_modules() == ("litellm_autoroute_definitely_absent_pkg",)

    def test_empty_when_all_present(self, monkeypatch):
        monkeypatch.setattr(process_module, "_PROXY_RUNTIME_MODULES", ("os", "socket"))

        assert missing_proxy_runtime_modules() == ()
