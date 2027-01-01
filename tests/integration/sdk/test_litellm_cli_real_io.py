import json
import os
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Final

import pytest

import litellm
from litellm.cli.main import cli
from litellm.proxy.client.cli.commands.claude_settings import installed_executable
from litellm.proxy.client.cli.commands.codex_settings import installed_codex_version

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

_HELP_ARGV: Final = (
    ("--help",),
    ("logout", "--help"),
    ("login", "--help"),
    ("models", "list", "--help"),
    ("claude", "--help"),
    ("opencode", "--help"),
    ("codex", "--help"),
    ("pi", "--help"),
    ("keys", "list", "--help"),
)

_COMMAND_ARGV: Final = (("logout",), ("whoami",))

_RUN_EACH_ARGV: Final = """
import contextlib, io, json, sys
from {module} import cli
runs = {{}}
for argv in json.loads(sys.argv[1]):
    sys.argv = ["lite", *argv]
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        try:
            cli()
        except SystemExit as stopped:
            code = stopped.code
        else:
            code = 0
    runs[" ".join(argv)] = {{"exit": code, "output": output.getvalue()}}
print(json.dumps({{"runs": runs, "sdk_initialized": "completion" in vars(sys.modules["litellm"])}}))
"""

_USE_SDK_AFTER_HELP: Final = """
import builtins, importlib, json, sys
interpreter_imports = (builtins.__import__, importlib.import_module)
from {module} import cli
sys.argv = ["lite", "--help"]
try:
    cli()
except SystemExit:
    pass
before = "completion" in vars(sys.modules["litellm"])
{first_use}
from litellm.router import Router
import litellm
import litellm.responses.main
from litellm import acompletion
print(json.dumps({{
    "before": before,
    "router": Router.__name__,
    "completion": callable(litellm.completion),
    "acompletion": acompletion is litellm.acompletion,
    "responses_is_function": callable(litellm.responses) and not isinstance(litellm.responses, type(litellm)),
    "namespace": sorted(vars(litellm)),
    "module_type": type(litellm).__name__,
    "imports_restored": (builtins.__import__, importlib.import_module) == interpreter_imports,
}}))
"""

_FIRST_USE_FROM_THREADS: Final = """
import json, sys, threading
from litellm_cli.main import cli
sys.argv = ["lite", "--help"]
try:
    cli()
except SystemExit:
    pass
import litellm
start = threading.Barrier(4)
seen = []
def use_sdk():
    start.wait()
    try:
        seen.append(callable(litellm.completion))
    except AttributeError as error:
        seen.append(str(error))
threads = [threading.Thread(target=use_sdk) for _ in range(4)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print(json.dumps({"seen": seen}))
"""

_STAR_IMPORT_AFTER_HELP: Final = """
import json, sys
from litellm_cli.main import cli
sys.argv = ["lite", "--help"]
try:
    cli()
except SystemExit:
    pass
before = "completion" in vars(sys.modules["litellm"])
from litellm import *
print(json.dumps({"before": before, "completion": callable(globals().get("completion")), "acompletion": callable(globals().get("acompletion"))}))
"""

_SDK_WHOSE_SUBMODULE_READS_IT_WHILE_LOADING: Final = {
    "sdk_sync.py": """
import threading
initializing = threading.Event()
submodule_loading = threading.Event()
""",
    "litellm/__init__.py": """
import sdk_sync
sdk_sync.initializing.set()
sdk_sync.submodule_loading.wait(2)
from litellm import submodule
ready = True
""",
    "litellm/submodule.py": """
import litellm
import sdk_sync
sdk_sync.submodule_loading.set()
ready_when_loaded = getattr(litellm, "ready", False)
""",
    "litellm/_process_defaults.py": "def apply_process_defaults() -> None: ...\n",
    "litellm/proxy/__init__.py": "",
    "litellm/proxy/client/__init__.py": "",
    "litellm/proxy/client/cli/__init__.py": "",
    "litellm/proxy/client/cli/main.py": """
import json, threading
import litellm
import sdk_sync

def cli():
    def initialize_sdk():
        litellm.ready

    def import_submodule_once_initialization_starts():
        sdk_sync.initializing.wait()
        import litellm.submodule

    threads = [threading.Thread(target=initialize_sdk, daemon=True),
               threading.Thread(target=import_submodule_once_initialization_starts, daemon=True)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    print(json.dumps({"finished": [not thread.is_alive() for thread in threads]}))

litellm_proxy_cli = cli
""",
}

_SDK_WHOSE_INIT_FAILS: Final = {
    "litellm/__init__.py": 'raise ImportError("a dependency of the SDK is broken")\n',
    "litellm/utils.py": "",
    "litellm/_process_defaults.py": "def apply_process_defaults() -> None: ...\n",
    "litellm/proxy/__init__.py": "",
    "litellm/proxy/client/__init__.py": "",
    "litellm/proxy/client/cli/__init__.py": "",
    "litellm/proxy/client/cli/main.py": """
import json
import litellm

def error_from(use):
    try:
        use()
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return None

def import_sdk_code():
    import litellm.utils

def cli():
    print(json.dumps([error_from(lambda: litellm.completion), error_from(lambda: litellm.completion), error_from(import_sdk_code)]))

litellm_proxy_cli = cli
""",
}

_RUN_LITE_AGAINST_SDK_AT: Final = """
import sys
sys.path.insert(0, sys.argv[1])
from litellm_cli.main import cli
cli()
"""

_PYPROJECT: Final = Path(__file__).resolve().parents[3] / "pyproject.toml"

_RUN_ENTRY_POINT_HELP: Final = """
import contextlib, io, json, sys
from {module} import {function}
imported_sdk = "litellm" in sys.modules
sys.argv = ["litellm", "--help"]
output = io.StringIO()
with contextlib.redirect_stdout(output):
    try:
        {function}()
    except SystemExit as stopped:
        code = stopped.code
    else:
        code = 0
print(json.dumps({{"imported_sdk": imported_sdk, "exit": code, "help": output.getvalue()}}))
"""

_WORKER_LOGGERS_UNDER_A_DEFAULT_LOG_CONFIG: Final = """
import json, logging, os
os.environ["LITELLM_WORKER_LOG_CONFIG"] = json.dumps({{"version": 1, "root": {{"level": "INFO"}}}})
from litellm_cli.main import proxy_worker_app
proxy_worker_app()
print(json.dumps({{name: logging.getLogger(name).disabled for name in {names!r}}}))
"""

_COMMAND_MODULES_LOADED_BY: Final = """
import json, sys
from litellm_cli.main import cli
sys.argv = ["lite", *sys.argv[1:]]
try:
    cli()
except SystemExit:
    pass
prefix = "litellm.proxy.client.cli.commands."
print(json.dumps({"modules": sorted(name[len(prefix):] for name in sys.modules if name.startswith(prefix))}))
"""

_CLIENT_SUBMODULE_AFTER_A_BARE_IMPORT: Final = """
import json, sys
import litellm.proxy.client as client
name = sys.argv[1]
loaded_by_import = sorted(module for module in sys.modules if module.startswith("litellm.proxy.client."))
listed = name in dir(client)
served = getattr(client, name) is sys.modules[f"litellm.proxy.client.{name}"]
print(json.dumps({"loaded_by_import": loaded_by_import, "listed": listed, "served": served}))
"""

_PRINT_A_STORED_LOGIN: Final = """
import contextlib, io, json, sys
from litellm_cli.main import cli
argv, libraries = json.loads(sys.argv[1]), json.loads(sys.argv[2])
sys.argv = ["lite", *argv]
output = io.StringIO()
with contextlib.redirect_stdout(output):
    try:
        cli()
    except SystemExit as stopped:
        code = stopped.code
    else:
        code = 0
print(json.dumps({"exit": code, "printed": output.getvalue(), "loaded": sorted(set(libraries) & set(sys.modules))}))
"""

_RUN_LITE: Final = """
import json, sys
from litellm_cli.main import cli
sys.argv = ["lite", *json.loads(sys.argv[1])]
cli()
"""


def _from_this_checkout(source: str) -> str:
    checkout: Final = str(_PYPROJECT.parent)
    return (
        "import pathlib,sys\n"
        f"sys.path.insert(0, {checkout!r})\n"
        f"sys.path.insert(0, str(pathlib.Path({checkout!r}) / '.github/packaging'))\n"
        "from cli_package import editable_support\n"
        f"exec(editable_support(pathlib.Path({checkout!r}) / 'litellm/cli')[0][1])\n"
    ) + source


def _run(source: str, argv: tuple[str, ...], home: Path) -> dict[str, object]:
    result: Final = subprocess.run(
        [sys.executable, "-I", "-c", _from_this_checkout(source), *argv],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "HOME": str(home), "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.rstrip("\n").rpartition("\n")[2])


@pytest.fixture(scope="module")
def cli_runs(tmp_path_factory: pytest.TempPathFactory) -> Mapping[str, dict[str, object]]:
    argv: Final = (json.dumps(_HELP_ARGV + _COMMAND_ARGV),)
    return {
        "thin": _run(_RUN_EACH_ARGV.format(module="litellm_cli.main"), argv, tmp_path_factory.mktemp("thin")),
        "full": _run(
            _RUN_EACH_ARGV.format(module="litellm.proxy.client.cli.main"), argv, tmp_path_factory.mktemp("full")
        ),
    }


def test_litellm_command_imports_the_proxy_only_when_it_runs(tmp_path: Path):
    module, _, function = tomllib.loads(_PYPROJECT.read_text())["project"]["scripts"]["litellm"].partition(":")
    run: Final = _run(_RUN_ENTRY_POINT_HELP.format(module=module, function=function), (), tmp_path)
    assert run["imported_sdk"] is False
    assert run["exit"] == 0
    assert "--num_workers" in str(run["help"])


def test_a_worker_log_config_silences_the_sdk_loggers_but_not_the_ones_the_proxy_app_creates(tmp_path: Path):
    disabled: Final = _run(
        _WORKER_LOGGERS_UNDER_A_DEFAULT_LOG_CONFIG.format(names=("LiteLLM Proxy", "litellm.proxy.health_check")),
        (),
        tmp_path,
    )
    assert disabled == {"LiteLLM Proxy": True, "litellm.proxy.health_check": False}


def test_lite_runs_commands_without_initializing_the_sdk(cli_runs: Mapping[str, dict[str, object]]):
    assert cli_runs["thin"]["sdk_initialized"] is False
    assert cli_runs["full"]["sdk_initialized"] is True


@pytest.mark.parametrize("argv", _HELP_ARGV + _COMMAND_ARGV, ids=" ".join)
def test_lite_prints_what_the_full_sdk_cli_prints(argv: tuple[str, ...], cli_runs: Mapping[str, dict[str, object]]):
    thin: Final = cli_runs["thin"]["runs"]
    full: Final = cli_runs["full"]["runs"]
    assert isinstance(thin, dict) and isinstance(full, dict)

    assert thin[" ".join(argv)] == full[" ".join(argv)]
    assert thin[" ".join(argv)]["output"]


@pytest.mark.parametrize(
    ("argv", "loaded", "not_loaded"),
    [
        (("logout", "--help"), {"auth"}, {"agents", "autoroute.commands", "models", "keys"}),
        (("models", "list", "--help"), {"models"}, {"agents", "autoroute.commands", "keys"}),
        (("claude", "--help"), {"agents"}, {"autoroute.commands", "models", "keys"}),
    ],
)
def test_lite_imports_only_the_command_it_runs(
    argv: tuple[str, ...], loaded: set[str], not_loaded: set[str], tmp_path: Path
):
    modules: Final = _run(_COMMAND_MODULES_LOADED_BY, argv, tmp_path)["modules"]
    assert isinstance(modules, list)

    assert loaded <= set(modules)
    assert not not_loaded & set(modules)


@pytest.mark.parametrize(
    "submodule",
    [
        "chat",
        "client",
        "credentials",
        "exceptions",
        "health",
        "http_client",
        "keys",
        "model_groups",
        "models",
        "teams",
        "users",
    ],
)
def test_the_client_package_loads_no_submodule_on_import_and_still_serves_it_as_an_attribute(
    submodule: str, tmp_path: Path
):
    run: Final = _run(_CLIENT_SUBMODULE_AFTER_A_BARE_IMPORT, (submodule,), tmp_path)

    assert run == {"loaded_by_import": [], "listed": True, "served": True}


def _stored_login(home: Path, gateway: str, monkeypatch: pytest.MonkeyPatch) -> str:
    key: Final = "-".join(("sk", uuid.uuid4().hex))
    monkeypatch.setenv("LITELLM_CLI_DISABLE_KEYRING", "1")
    login: Final = home / ".litellm" / "token.json"
    login.parent.mkdir()
    login.write_text(json.dumps({"base_url": gateway, "key": key, "timestamp": time.time()}))
    return key


def test_the_mcp_headers_helper_prints_a_stored_login_without_loading_the_command_parser_or_an_llm_client_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gateway: Final = "http://gateway.invalid"
    key: Final = _stored_login(tmp_path, gateway, monkeypatch)
    helper: Final = ("--base-url", gateway, "auth", "print-token", "--mcp-headers")
    not_needed: Final = ("openai", "httpx", "click", "requests", "rich", "prompt_toolkit")

    run: Final = _run(_PRINT_A_STORED_LOGIN, (json.dumps(helper), json.dumps(not_needed)), tmp_path)

    assert run == {"exit": 0, "printed": f'{{"x-litellm-api-key": "Bearer {key}"}}\n', "loaded": []}


@pytest.mark.parametrize(
    "login",
    [
        pytest.param(None, id="no login"),
        pytest.param(
            {"base_url": "http://gateway.invalid", "key": "stored-login-key", "expires_at": 1.0}, id="expired"
        ),
        pytest.param(
            {"base_url": "http://other.invalid", "key": "stored-login-key", "expires_at": 4_102_444_800.0},
            id="issued by another gateway",
        ),
    ],
)
def test_the_mcp_headers_helper_prints_nothing_and_fails_for_a_login_it_cannot_use(
    login: Mapping[str, object] | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("LITELLM_CLI_DISABLE_KEYRING", "1")
    if login is not None:
        (tmp_path / ".litellm").mkdir()
        (tmp_path / ".litellm" / "token.json").write_text(json.dumps(login))
    helper: Final = ("--base-url", "http://gateway.invalid", "auth", "print-token", "--mcp-headers")

    run: Final = _run(_PRINT_A_STORED_LOGIN, (json.dumps(helper), json.dumps(())), tmp_path)

    assert (run["exit"], run["printed"]) == (1, "")


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(
            ("--help", "--base-url", "http://gateway.invalid", "auth", "print-token", "--mcp-headers"),
            id="an option before the gateway",
        ),
        pytest.param(
            ("--base-url", "http://gateway.invalid", "auth", "print-token", "--mcp-headers", "--help"),
            id="an option after the flag",
        ),
    ],
)
def test_the_mcp_headers_helper_command_with_anything_added_runs_the_full_command(
    argv: tuple[str, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    key: Final = _stored_login(tmp_path, "http://gateway.invalid", monkeypatch)

    run: Final = _run(_PRINT_A_STORED_LOGIN, (json.dumps(argv), json.dumps(("click",))), tmp_path)

    assert (run["exit"], run["loaded"], key in str(run["printed"])) == (0, ["click"], False)


POSIX_ONLY: Final = pytest.mark.skipif(sys.platform == "win32", reason="the child gets its stdout closed before exec")
LINUX_ONLY: Final = pytest.mark.skipif(sys.platform != "linux", reason="/dev/full is a Linux device")


def _helper_ending(home: Path, gateway: str, stdout: int | None) -> tuple[int, str]:
    helper: Final = ("--base-url", gateway, "auth", "print-token", "--mcp-headers")
    ended: Final = subprocess.run(
        [sys.executable, "-I", "-c", _from_this_checkout(_RUN_LITE), json.dumps(helper)],
        stdout=stdout,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
        env={**os.environ, "HOME": str(home)},
        preexec_fn=(lambda: os.close(1)) if stdout is None else None,
    )
    return ended.returncode, ended.stderr


@POSIX_ONLY
def test_the_mcp_headers_helper_ends_quietly_as_the_full_command_does_when_its_stdout_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _stored_login(tmp_path, "http://gateway.invalid", monkeypatch)

    assert _helper_ending(tmp_path, "http://gateway.invalid", None) == (0, "")


@POSIX_ONLY
def test_the_mcp_headers_helper_fails_quietly_as_the_full_command_does_when_its_reader_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _stored_login(tmp_path, "http://gateway.invalid", monkeypatch)
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        ending: Final = _helper_ending(tmp_path, "http://gateway.invalid", write_end)
    finally:
        os.close(write_end)

    assert ending == (1, "")


@LINUX_ONLY
def test_the_mcp_headers_helper_reports_an_output_it_cannot_write_for_any_other_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _stored_login(tmp_path, "http://gateway.invalid", monkeypatch)
    full_device: Final = os.open("/dev/full", os.O_WRONLY)
    try:
        exit_code, complaint = _helper_ending(tmp_path, "http://gateway.invalid", full_device)
    finally:
        os.close(full_device)

    assert (exit_code != 0, complaint != "") == (True, True)


@pytest.mark.parametrize(
    ("options", "printed"),
    [
        pytest.param(("--otel-headers",), '{{"Authorization": "Bearer {key}"}}\n', id="otel headers"),
        pytest.param((), "{key}\n", id="plain token"),
    ],
)
def test_every_other_way_to_print_the_stored_login_still_prints_what_it_printed(
    options: tuple[str, ...], printed: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gateway: Final = "http://gateway.invalid"
    key: Final = _stored_login(tmp_path, gateway, monkeypatch)
    argv: Final = ("--base-url", gateway, "auth", "print-token", *options)

    run: Final = _run(_PRINT_A_STORED_LOGIN, (json.dumps(argv), json.dumps(())), tmp_path)

    assert (run["exit"], run["printed"]) == (0, printed.format(key=key))


def test_asking_for_both_kinds_of_headers_at_once_is_refused_instead_of_printing_only_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gateway: Final = "http://gateway.invalid"
    _stored_login(tmp_path, gateway, monkeypatch)
    argv: Final = ("--base-url", gateway, "auth", "print-token", "--otel-headers", "--mcp-headers")

    run: Final = _run(_PRINT_A_STORED_LOGIN, (json.dumps(argv), json.dumps(())), tmp_path)

    assert (run["exit"], run["printed"]) == (2, "")


def test_an_uncaught_error_is_one_json_log_line_when_json_logs_is_on_for_a_command_that_never_uses_the_sdk(
    tmp_path: Path,
):
    unreachable: Final = ("--base-url", "http://127.0.0.1:9", "--api-key", "any-key", "http", "request", "GET", "/x")

    failed: Final = subprocess.run(
        [sys.executable, "-I", "-c", _from_this_checkout(_RUN_LITE), json.dumps(unreachable)],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "HOME": str(tmp_path), "JSON_LOGS": "true", "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
    )

    assert failed.returncode == 1
    logged: Final = [json.loads(line) for line in failed.stderr.splitlines()]
    assert [line["level"] for line in logged] == ["ERROR"]


@pytest.fixture(scope="module")
def sdk_used_after_full_cli(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    return _run(
        _USE_SDK_AFTER_HELP.format(module="litellm.proxy.client.cli.main", first_use="pass"),
        (),
        tmp_path_factory.mktemp("full"),
    )


@pytest.mark.parametrize(
    "first_use",
    [
        "import litellm; litellm.completion",
        "import litellm; litellm.types.utils.ModelResponse",
        "from litellm import acompletion",
        "from litellm.router import Router",
        "from litellm.types import utils",
        "import litellm.responses.main",
        'importlib.import_module("litellm.router")',
        'importlib.import_module(".utils", "litellm")',
        'exec("from .types import utils", {"__name__": "litellm.lazy_import", "__package__": "litellm"})',
    ],
)
def test_sdk_initializes_in_place_on_first_use_after_lite_imports(
    first_use: str, sdk_used_after_full_cli: dict[str, object], tmp_path: Path
):
    thin: Final = _run(_USE_SDK_AFTER_HELP.format(module="litellm_cli.main", first_use=first_use), (), tmp_path)

    assert thin["before"] is False
    assert sdk_used_after_full_cli["before"] is True
    assert {**thin, "before": True} == sdk_used_after_full_cli
    assert (thin["router"], thin["completion"], thin["acompletion"], thin["responses_is_function"]) == (
        "Router",
        True,
        True,
        True,
    )


def test_star_import_after_lite_imports_gets_the_whole_sdk(tmp_path: Path):
    assert _run(_STAR_IMPORT_AFTER_HELP, (), tmp_path) == {"before": False, "completion": True, "acompletion": True}


def test_threads_that_use_the_sdk_at_once_all_wait_for_one_initialization(tmp_path: Path):
    used: Final = _run(_FIRST_USE_FROM_THREADS, (), tmp_path)

    assert used == {"seen": [True, True, True, True]}


def _write_sdk(root: Path, files: Mapping[str, str]) -> Path:
    for relative_path, source in files.items():
        (root / relative_path).parent.mkdir(parents=True, exist_ok=True)
        (root / relative_path).write_text(source)
    return root


def test_importing_sdk_code_while_another_thread_initializes_the_sdk_does_not_hang(tmp_path: Path):
    sdk_root: Final = _write_sdk(tmp_path / "sdk", _SDK_WHOSE_SUBMODULE_READS_IT_WHILE_LOADING)

    assert _run(_RUN_LITE_AGAINST_SDK_AT, (str(sdk_root),), tmp_path) == {"finished": [True, True]}


def test_every_use_after_a_failed_sdk_init_raises_the_init_error(tmp_path: Path):
    sdk_root: Final = _write_sdk(tmp_path / "sdk", _SDK_WHOSE_INIT_FAILS)

    assert _run(_RUN_LITE_AGAINST_SDK_AT, (str(sdk_root),), tmp_path) == ["ImportError: a dependency of the SDK is broken"] * 3


def _script(path: Path, body: str) -> None:
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o700)


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the planted codex is a sh script")
def test_version_probe_runs_the_codex_it_resolved_and_never_one_planted_in_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo: Final = tmp_path / "repo"
    on_path: Final = tmp_path / "bin"
    scripts: Final = tmp_path / "scripts"
    for directory in (repo, on_path, scripts):
        directory.mkdir()
    planted_ran: Final = tmp_path / "planted-codex-ran"
    for planted in (repo / "codex", repo / "codex.exe"):
        _script(planted, f"touch '{planted_ran}'\necho 'codex-cli 9.9.9'")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("PATH", os.pathsep + str(on_path))
    resolve: Final = partial(installed_executable, scripts_dir=str(scripts), platform="win32")

    assert installed_codex_version(resolve) is None

    _script(on_path / "codex.exe", "echo 'codex-cli 0.150.0'")
    assert installed_codex_version(resolve) == "codex-cli 0.150.0\n"
    assert not planted_ran.exists()
