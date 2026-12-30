"""Console entry points for `litellm`, `lite` and `litellm-proxy`.

`litellm` imports the proxy only when it runs. Every worker that `--num_workers` spawns
imports this module again before it can answer uvicorn's first health ping, which fails
within 5 s, so importing the SDK here makes slow hosts kill each new worker in a loop.
Each worker then loads the proxy app through `proxy_worker_app`, while its ping thread runs.
A full garbage collection during that load holds the GIL long enough to miss a ping, so
collection waits until the app is loaded and never revisits it. The log config is applied
after the SDK loads but before the proxy app does, as in earlier releases, so a config that
disables existing loggers silences the SDK's loggers and leaves the proxy app's enabled.

The CLI is a thin HTTP client, but it lives inside the `litellm` package, so a plain
import would run the whole SDK `__init__` before Click parses argv. `lite` and
`litellm-proxy` import the CLI against an uninitialized `litellm` package object instead. CLI code under
`litellm.proxy.client`, and whatever it imports, loads without the SDK whenever it is
first imported. The first attribute read on the SDK, or the first import of any other
new code under `litellm`, initializes the SDK in place before that code runs, so code
that needs the SDK sees it exactly as a plain `import litellm` would leave it. An init that
raises leaves the SDK uninitialized, so the next use runs it again and raises the same error.
"""

import builtins
import contextvars
import gc
import importlib
import importlib.util
import os
import subprocess
import sys
import threading
import types
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from typing import Protocol

    from filelock import BaseFileLock

    from litellm.proxy.rust_forward.peer import ASGIApp

    class _Import(Protocol):
        def __call__(
            self,
            name: str,
            globals: Mapping[str, object] | None = None,
            locals: Mapping[str, object] | None = None,
            fromlist: Sequence[str] | None = (),
            level: int = 0,
        ) -> types.ModuleType: ...


def _interpreter_import() -> "_Import":
    return builtins.__import__


def _module_attribute_lookup() -> Callable[[types.ModuleType, str], object]:
    return types.ModuleType.__getattribute__


def _attribute_lookup() -> Callable[[object, str], object]:
    return getattr


SDK_PACKAGE: Final = "litellm"
CLI_PACKAGE: Final = "litellm.proxy.client"
_INITIALIZATION_LOCK: Final = threading.RLock()
_BUILTIN_IMPORT: Final = _interpreter_import()
_IMPORT_MODULE: Final = importlib.import_module
_MODULE_ATTRIBUTE_LOOKUP: Final = _module_attribute_lookup()
_ATTRIBUTE_LOOKUP: Final = _attribute_lookup()
_LOADING_CLI_CODE: Final = contextvars.ContextVar("_LOADING_CLI_CODE", default=False)


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


class _SDKUntilFirstUse(types.ModuleType):
    def __getattribute__(self, name: str) -> object:
        if not _is_dunder(name):
            _initialize(self)
        return _MODULE_ATTRIBUTE_LOOKUP(self, name)


class _SDKInitializing(types.ModuleType):
    def __getattr__(self, name: str) -> object:
        with _INITIALIZATION_LOCK:
            if type(self) is _SDKInitializing:
                raise AttributeError(f"partially initialized module {SDK_PACKAGE!r} has no attribute {name!r}")
        return _ATTRIBUTE_LOOKUP(self, name)


def _become(sdk: types.ModuleType, state: type[types.ModuleType]) -> None:
    sdk.__class__ = state  # rebind-ok: every holder of the litellm module must see its state change in place


def _restore_interpreter_imports() -> None:
    if builtins.__import__ is _import_initializing_sdk:
        builtins.__import__ = _BUILTIN_IMPORT
    if importlib.import_module is _import_module_initializing_sdk:
        importlib.import_module = _IMPORT_MODULE


def _initialize(sdk: types.ModuleType) -> None:
    with _INITIALIZATION_LOCK:
        if type(sdk) is not _SDKUntilFirstUse:
            return
        spec: Final = sdk.__spec__
        if spec is None or spec.loader is None:
            raise ModuleNotFoundError(f"No module named {SDK_PACKAGE!r}", name=SDK_PACKAGE)
        _become(sdk, _SDKInitializing)
        try:
            spec.loader.exec_module(sdk)
        except BaseException:
            _become(sdk, _SDKUntilFirstUse)
            raise
        if isinstance(sdk, _SDKInitializing):
            _become(sdk, types.ModuleType)
        _restore_interpreter_imports()


def _in_package(target: str, package: str) -> bool:
    return target == package or target.startswith(f"{package}.")


def _needs_more_of(loaded: types.ModuleType, name: str) -> bool:
    if name == "*":
        return type(loaded) is _SDKUntilFirstUse
    return name not in vars(loaded)


def _loads_new_sdk_code(target: str, fromlist: Sequence[str]) -> bool:
    if not _in_package(target, SDK_PACKAGE):
        return False
    loaded: Final = sys.modules.get(target)
    if loaded is None:
        return True
    return any(_needs_more_of(loaded, name) for name in fromlist)


def _load_cli_code(load: Callable[[], types.ModuleType]) -> types.ModuleType:
    token: Final = _LOADING_CLI_CODE.set(True)
    try:
        return load()
    finally:
        _LOADING_CLI_CODE.reset(token)


def _imported(target: str | None, fromlist: Sequence[str], load: Callable[[], types.ModuleType]) -> types.ModuleType:
    if _LOADING_CLI_CODE.get() or target is None or not _loads_new_sdk_code(target, fromlist):
        return load()
    if _in_package(target, CLI_PACKAGE):
        return _load_cli_code(load)
    sdk: Final = sys.modules.get(SDK_PACKAGE)
    if sdk is not None:
        _initialize(sdk)
    return load()


def _import_target(name: str, importer_globals: Mapping[str, object] | None, level: int) -> str | None:
    if level == 0:
        return name
    package: Final = (importer_globals or {}).get("__package__")
    if not isinstance(package, str) or not package:
        return None
    return importlib.util.resolve_name("." * level + name, package)


def _import_initializing_sdk(
    name: str,
    globals: Mapping[str, object] | None = None,
    locals: Mapping[str, object] | None = None,
    fromlist: Sequence[str] | None = (),
    level: int = 0,
) -> types.ModuleType:
    return _imported(
        _import_target(name, globals, level),
        fromlist or (),
        lambda: _BUILTIN_IMPORT(name, globals, locals, fromlist or (), level),
    )


def _import_module_target(name: str, package: str | None) -> str | None:
    if not name.startswith("."):
        return name
    if not package:
        return None
    return importlib.util.resolve_name(name, package)


def _import_module_initializing_sdk(name: str, package: str | None = None) -> types.ModuleType:
    return _imported(_import_module_target(name, package), (), lambda: _IMPORT_MODULE(name, package))


def _install_sdk_until_first_use() -> None:
    sdk_spec: Final = importlib.util.find_spec(SDK_PACKAGE)
    if sdk_spec is None:
        raise ModuleNotFoundError(f"No module named {SDK_PACKAGE!r}", name=SDK_PACKAGE)
    sdk: Final = importlib.util.module_from_spec(sdk_spec)
    sdk.__class__ = _SDKUntilFirstUse
    sys.modules[SDK_PACKAGE] = sdk

    from litellm._process_defaults import apply_process_defaults

    apply_process_defaults()
    builtins.__import__ = _import_initializing_sdk
    importlib.import_module = _import_module_initializing_sdk


def trust_system_certificates() -> None:
    if importlib.util.find_spec("truststore") is None:
        return
    import truststore

    truststore.inject_into_ssl()
    _reload_requests_ca_bundle_into_its_preloaded_truststore_context()


def _reload_requests_ca_bundle_into_its_preloaded_truststore_context() -> None:
    import requests.adapters
    import requests.utils
    import truststore

    preloaded: Final[object] = getattr(requests.adapters, "_preloaded_ssl_context", None)
    ca_bundle: Final[object] = getattr(requests.utils, "DEFAULT_CA_BUNDLE_PATH", None)
    if isinstance(preloaded, truststore.SSLContext) and isinstance(ca_bundle, str):
        preloaded.load_verify_locations(ca_bundle)


def _entry_points() -> tuple[Callable[[], None], Callable[[], None]]:
    if SDK_PACKAGE not in sys.modules:
        _install_sdk_until_first_use()
    trust_system_certificates()

    from litellm.proxy.client.cli.main import cli as lite
    from litellm.proxy.client.cli.main import litellm_proxy_cli as deprecated_litellm_proxy

    return lite, deprecated_litellm_proxy


UPGRADE_LOCK: Final = Path(".litellm") / "upgrade.lock"
UPGRADE_WAIT_SECONDS: Final = 600
RERUN_AFTER_UPGRADE: Final = "LITE_RERUN_AFTER_UPGRADE"


def _flock_only_lock(lock_path: Path, timeout: float) -> "BaseFileLock":
    from filelock import FileLock

    return FileLock(str(lock_path), timeout=timeout, mode=0o600, fallback_to_soft=False)


def waited_for_upgrade(lock_path: Path, timeout: float) -> bool:
    """Wait out an upgrade that is replacing this install's files, True when one was running and has finished. Like
    lite's own upgrade lock, it uses `flock` alone, so a folder without `flock` makes it go on at once"""
    from filelock import Timeout

    if not lock_path.exists():
        return False
    try:
        with _flock_only_lock(lock_path, 0):
            return False
    except Timeout:
        pass
    except (OSError, NotImplementedError):
        return False
    try:
        with _flock_only_lock(lock_path, timeout):
            return True
    except (Timeout, OSError, NotImplementedError):
        return False


def _rerun_lite() -> int:
    return subprocess.run(
        (sys.executable, *sys.orig_argv[1:]), env={**os.environ, RERUN_AFTER_UPGRADE: "1"}, check=False
    ).returncode


def run_lite(
    load: Callable[[], Callable[[], None]],
    *,
    lock_path: Path,
    may_rerun: bool,
    rerun: Callable[[], int] = _rerun_lite,
    timeout: float = UPGRADE_WAIT_SECONDS,
) -> None:
    """Load lite and run it, starting it once more when loading failed because a background upgrade was replacing
    its files. A command that already started is never run again, since it may have changed saved state"""
    try:
        lite: Final = load()
    except (ImportError, OSError):
        if not may_rerun or not waited_for_upgrade(lock_path, timeout):
            raise
        sys.exit(rerun())
    lite()


def _owned_by_another_user(path: Path) -> bool:
    try:
        return path.stat().st_uid != 0
    except OSError:
        return True


def root_runs_another_users_install(prefix: Path) -> bool:
    """Whether root runs a user's own lite, as `sudo lite` does wherever sudo keeps HOME. Any bytecode root or a
    Python process it starts, like the autoroute proxy, writes there goes into `__pycache__` folders that the user's
    later upgrades cannot remove"""
    return sys.platform != "win32" and os.geteuid() == 0 and _owned_by_another_user(prefix)


def _run_after_any_upgrade(load: Callable[[], Callable[[], None]]) -> None:
    if root_runs_another_users_install(Path(sys.prefix)):
        sys.dont_write_bytecode = True
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    run_lite(
        load,
        lock_path=Path.home() / UPGRADE_LOCK,
        may_rerun=os.environ.pop(RERUN_AFTER_UPGRADE, None) is None,
    )


def cli() -> None:
    _run_after_any_upgrade(lambda: _entry_points()[0])


def litellm_proxy_cli() -> None:
    _run_after_any_upgrade(lambda: _entry_points()[1])


def proxy_server() -> None:
    from litellm.proxy.proxy_cli import run_server

    run_server()


@contextmanager
def without_gc_pauses() -> Generator[None, None, None]:
    gc.disable()
    try:
        yield
    finally:
        gc.freeze()
        gc.enable()


def proxy_worker_app() -> "ASGIApp":
    with without_gc_pauses():
        from litellm.proxy.proxy_cli import ProxyInitializationHelpers

        ProxyInitializationHelpers.apply_worker_log_config(os.environ)
        ProxyInitializationHelpers.apply_worker_logging_settings(os.environ)
        from litellm.proxy.proxy_server import app
        from litellm.proxy.rust_forward.mode import rust_forward_mode
        from litellm.proxy.rust_forward.peer import wrap
    return wrap(app, rust_forward_mode(os.environ))
