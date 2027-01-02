"""Local zero-config proxy attach/spawn and interactive NxN model picker for `lite --local`."""

import atexit
import importlib
import importlib.util
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Final

import click
import requests
from pydantic import BaseModel, TypeAdapter, ValidationError

DEFAULT_LOCAL_HOST: Final = "127.0.0.1"
DEFAULT_LOCAL_PORT: Final = 4000
LOCAL_API_KEY: Final = "litellm-local"
LOCAL_STATE_DIR_ENV_VAR: Final = "LITELLM_LOCAL_STATE_DIR"
LOCAL_PROXY_RENDEZVOUS_NAME: Final = re.compile(r"local-proxy-(\d+)\.json")

_ENTER_CUSTOM_CHOICE: Final = "__enter_custom__"
_SKIP_MODEL_CHOICE: Final = "__skip__"


class _ModelListItem(BaseModel, frozen=True):
    id: str = ""


class _ModelsResponsePayload(BaseModel, frozen=True):
    object: str = ""
    data: tuple[_ModelListItem, ...] = ()


class _LocalRendezvousPayload(BaseModel, frozen=True):
    pid: int = 0
    port: int
    token: str = ""


_MODELS_RESPONSE_ADAPTER: Final = TypeAdapter(_ModelsResponsePayload)
_RENDEZVOUS_ADAPTER: Final = TypeAdapter(_LocalRendezvousPayload)


class LocalProxyError(RuntimeError):
    """Raised when `lite --local` cannot reach or start a local LiteLLM proxy."""


def local_proxy_url(port: int = DEFAULT_LOCAL_PORT) -> str:
    return f"http://{DEFAULT_LOCAL_HOST}:{port}"


def loopback_get(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = 1.0,
) -> requests.Response:
    """GET a loopback URL directly without honoring HTTP_PROXY/ALL_PROXY environment variables."""
    with requests.Session() as session:
        session.trust_env = False
        return session.get(url, headers=headers, timeout=timeout)


_loopback_get: Final = loopback_get


def _is_models_list_response(response: requests.Response) -> bool:
    if response.status_code != 200:
        return False
    try:
        payload: Final = _MODELS_RESPONSE_ADAPTER.validate_python(response.json())
    except (ValidationError, ValueError):
        return False
    return payload.object == "list"


def is_local_proxy_running(
    base_url: str,
    *,
    timeout_s: float = 1.0,
    get: Callable[..., requests.Response] = _loopback_get,
) -> bool:
    url: Final = base_url.rstrip("/")
    try:
        liveliness: Final = get(f"{url}/health/liveliness", timeout=timeout_s)
        if liveliness.status_code == 200 and "I'm alive!" in liveliness.text:
            return True
    except requests.RequestException:
        return False

    try:
        models_resp: Final = get(f"{url}/v1/models", timeout=timeout_s)
    except requests.RequestException:
        return False
    return _is_models_list_response(models_resp)


def proxy_runtime_installed() -> bool:
    return importlib.util.find_spec("uvicorn") is not None and importlib.util.find_spec("fastapi") is not None


def _start_command_hint(port: int) -> str:
    port_flag: Final = f" --port {port}" if port != DEFAULT_LOCAL_PORT else ""
    return f"uvx 'litellm[proxy]' --local{port_flag}"


def local_proxy_rendezvous_path(port: int, environ: Mapping[str, str] | None = None) -> Path:
    env: Final = environ if environ is not None else os.environ
    state_dir_raw: Final = env.get(LOCAL_STATE_DIR_ENV_VAR, "").strip()
    state_dir: Final = Path(state_dir_raw) if state_dir_raw else Path.home() / ".litellm"
    return state_dir / f"local-proxy-{port}.json"


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        return True
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    return True


def _read_local_proxy_rendezvous_payload(
    port: int,
    environ: Mapping[str, str] | None = None,
) -> _LocalRendezvousPayload | None:
    path: Final = local_proxy_rendezvous_path(port, environ)
    try:
        file_stat: Final = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(file_stat.st_mode):
        return None
    if hasattr(os, "getuid"):
        if file_stat.st_uid != os.getuid():
            return None
        if (file_stat.st_mode & 0o077) != 0:
            return None
    try:
        payload: Final = _RENDEZVOUS_ADAPTER.validate_json(path.read_bytes())
    except (OSError, ValidationError, ValueError):
        return None
    if payload.port != port:
        return None
    if not _is_pid_alive(payload.pid):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    return payload


def read_local_proxy_rendezvous(port: int, environ: Mapping[str, str] | None = None) -> str | None:
    payload: Final = _read_local_proxy_rendezvous_payload(port, environ)
    if payload is None:
        return None
    token: Final = payload.token.strip()
    return token or None


def has_owned_local_proxy_rendezvous(port: int, environ: Mapping[str, str] | None = None) -> bool:
    return _read_local_proxy_rendezvous_payload(port, environ) is not None


def _rendezvous_port(path: Path) -> int | None:
    match: Final = LOCAL_PROXY_RENDEZVOUS_NAME.fullmatch(path.name)
    return None if match is None else int(match.group(1))


def local_proxy_is_running(environ: Mapping[str, str] | None = None) -> bool:
    """Whether a `--local` proxy this user started is alive on any port, read from the rendezvous files it writes"""
    state_dir: Final = local_proxy_rendezvous_path(DEFAULT_LOCAL_PORT, environ).parent
    try:
        paths: Final = tuple(state_dir.iterdir())
    except OSError:
        return False
    ports: Final = tuple(port for port in map(_rendezvous_port, paths) if port is not None)
    return any(has_owned_local_proxy_rendezvous(port, environ) for port in ports)


def explicit_cli_api_key(ctx: click.Context) -> str | None:
    """Return an API key only when explicitly passed via `--api-key`, never from stored remote logins or remote env."""
    from .auth import cli_context_obj

    ctx_obj: Final = cli_context_obj(ctx)
    if ctx_obj.get("api_key_from_token_file"):
        return None
    source: Final = ctx.find_root().get_parameter_source("api_key")
    if source is not None and source is not click.core.ParameterSource.COMMANDLINE:
        return None
    return ctx_obj.get("api_key")


def resolve_local_api_key(
    explicit_api_key: str | None = None,
    *,
    port: int = DEFAULT_LOCAL_PORT,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    if explicit_api_key and explicit_api_key.strip():
        return explicit_api_key.strip()
    env: Final = environ if environ is not None else os.environ
    payload: Final = _read_local_proxy_rendezvous_payload(port, env)
    if payload is None:
        return None
    rendezvous_token: Final = payload.token.strip()
    if rendezvous_token:
        return rendezvous_token
    master_key: Final = env.get("LITELLM_MASTER_KEY", "").strip()
    return master_key or None


def verify_local_proxy_token(
    base_url: str,
    api_key: str,
    *,
    timeout_s: float = 1.0,
    get: Callable[..., requests.Response] = _loopback_get,
) -> bool:
    url: Final = f"{base_url.rstrip('/')}/v1/models"
    try:
        unauth_response: Final = get(url, timeout=timeout_s)
    except requests.RequestException:
        return False
    if unauth_response.status_code not in (401, 403):
        return False
    try:
        response: Final = get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout_s)
    except requests.RequestException:
        return False
    return _is_models_list_response(response)


def _candidate_local_tokens(
    explicit_api_key: str | None,
    port: int,
    token_resolver: Callable[[str | None, int], str | None],
) -> tuple[str, ...]:
    if explicit_api_key and explicit_api_key.strip():
        resolved_explicit: Final = token_resolver(explicit_api_key, port)
        return (resolved_explicit,) if resolved_explicit else ()
    primary: Final = token_resolver(None, port)
    master_key: Final = (
        os.environ.get("LITELLM_MASTER_KEY", "").strip() if has_owned_local_proxy_rendezvous(port) else ""
    )
    ordered: Final = tuple(tok for tok in (primary, master_key) if tok)
    return tuple(dict.fromkeys(ordered))


def _default_resolve_token(explicit: str | None, target_port: int) -> str | None:
    return resolve_local_api_key(explicit, port=target_port)


def no_upgrade_while_the_proxy_boots() -> AbstractContextManager[None]:
    """Keeps lite's daily upgrade from replacing the files a local proxy is still importing, until the proxy has
    written the rendezvous file the upgrade checks for, the way `lite autoroute start` does"""
    from .update import no_upgrade_meanwhile

    return no_upgrade_meanwhile(
        "Waiting for a lite upgrade or another proxy start to finish before starting the local proxy"
    )


def ensure_local_proxy(
    port: int = DEFAULT_LOCAL_PORT,
    *,
    explicit_api_key: str | None = None,
    wait_timeout_s: float = 30.0,
    poll_interval_s: float = 0.25,
    is_running: Callable[[str], bool] = is_local_proxy_running,
    verify_token: Callable[[str, str], bool] = verify_local_proxy_token,
    resolve_token: Callable[[str | None, int], str | None] | None = None,
    has_proxy_runtime: Callable[[], bool] = proxy_runtime_installed,
    popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
    boot_guard: Callable[[], AbstractContextManager[object]] = no_upgrade_while_the_proxy_boots,
) -> tuple[str, str, subprocess.Popen[bytes] | None]:
    base_url: Final = local_proxy_url(port)
    token_resolver: Final[Callable[[str | None, int], str | None]] = (
        resolve_token if resolve_token is not None else _default_resolve_token
    )
    existing_tokens: Final = _candidate_local_tokens(explicit_api_key, port, token_resolver)
    if is_running(base_url):
        for candidate in existing_tokens:
            if verify_token(base_url, candidate):
                return base_url, candidate, None
        raise LocalProxyError(
            f"A server is already listening at {base_url}, but no matching local rendezvous token or valid "
            "--api-key / LITELLM_MASTER_KEY was found for it. Refusing to attach to an unverified listener. "
            f"Pass `--api-key`, set `LITELLM_MASTER_KEY`, or pick another port with `--local-port`."
        )

    if not has_proxy_runtime():
        raise LocalProxyError(
            f"No local LiteLLM proxy is running at {base_url}, and `litellm[proxy]` is not installed in this "
            f"environment. Start one in another terminal with:\n  {_start_command_hint(port)}"
        )

    configured_token: Final = (
        explicit_api_key.strip()
        if explicit_api_key and explicit_api_key.strip()
        else os.environ.get("LITELLM_MASTER_KEY", "").strip() or None
    )
    state_dir: Final = local_proxy_rendezvous_path(port).parent.resolve()
    state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    spawn_env: Final[Mapping[str, str]] = {
        **{key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", "PYTHONSTARTUP")},
        **({LOCAL_STATE_DIR_ENV_VAR: str(state_dir)} if os.environ.get(LOCAL_STATE_DIR_ENV_VAR, "").strip() else {}),
        **({"LITELLM_MASTER_KEY": configured_token} if configured_token is not None else {}),
    }
    python_flags: Final[tuple[str, ...]] = ("-P",) if sys.version_info >= (3, 11) else ()
    cmd: Final = [sys.executable, *python_flags, "-m", "litellm.proxy.proxy_cli", "--local", "--port", str(port)]
    popen_extra: Final[Mapping[str, object]] = (
        {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
        if sys.platform == "win32"
        else {"start_new_session": True}
    )
    with boot_guard(), tempfile.TemporaryFile() as stderr_log:
        proc: Final = popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=stderr_log,
            env=spawn_env,
            cwd=str(state_dir),
            **popen_extra,
        )

        def _cleanup() -> None:
            stop_local_proxy(proc)

        atexit.register(_cleanup)

        deadline: Final = time.monotonic() + wait_timeout_s
        while time.monotonic() < deadline:
            exit_code = proc.poll()
            if exit_code is not None:
                if proc.stderr is not None:
                    raw_stderr: bytes = proc.stderr.read()
                else:
                    stderr_log.seek(0)
                    raw_stderr = stderr_log.read()
                stderr_text = raw_stderr.decode("utf-8", errors="replace").strip()
                detail = f"\n{stderr_text}" if stderr_text else ""
                raise LocalProxyError(f"Local LiteLLM proxy exited early (code {exit_code}).{detail}")
            candidate_token = configured_token or token_resolver(None, port)
            if is_running(base_url) and candidate_token and verify_token(base_url, candidate_token):
                return base_url, candidate_token, proc
            time.sleep(poll_interval_s)

        stop_local_proxy(proc)
    raise LocalProxyError(
        f"Timed out waiting for local LiteLLM proxy at {base_url} to become ready. "
        f"Try running `{_start_command_hint(port)}` directly to inspect startup logs."
    )


def stop_local_proxy(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)


def fetch_local_models(
    base_url: str,
    api_key: str = LOCAL_API_KEY,
    *,
    timeout_s: float = 3.0,
    get: Callable[..., requests.Response] = _loopback_get,
) -> tuple[str, ...]:
    try:
        response: Final = get(
            f"{base_url.rstrip('/')}/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_s,
        )
        response.raise_for_status()
        payload: Final = _MODELS_RESPONSE_ADAPTER.validate_python(response.json())
    except (requests.RequestException, ValueError, ValidationError):
        return ()

    ids: Final = frozenset(item.id.strip() for item in payload.data if item.id.strip())
    return tuple(sorted(ids))


def has_explicit_model_arg(args: Sequence[str]) -> bool:
    for arg in args:
        if arg in ("--model", "-m") or arg.startswith("--model="):
            return True
    return False


def _prompt_fuzzy(message: str, choices: Sequence[Mapping[str, str]]) -> object:
    inquirer_mod: Final = importlib.import_module("InquirerPy.inquirer")
    return inquirer_mod.fuzzy(message=message, choices=list(choices)).execute()


def _prompt_text(message: str) -> object:
    inquirer_mod: Final = importlib.import_module("InquirerPy.inquirer")
    return inquirer_mod.text(message=message).execute()


def pick_local_model(
    base_url: str,
    *,
    binary: str,
    api_key: str = LOCAL_API_KEY,
    interactive: bool | None = None,
    fetch_models: Callable[[str, str], tuple[str, ...]] = fetch_local_models,
) -> str | None:
    is_tty: Final = sys.stdin.isatty() if interactive is None else interactive
    if not is_tty:
        return None

    models: Final = fetch_models(base_url, api_key)
    if not models:
        return None

    model_choices: Final[tuple[Mapping[str, str], ...]] = tuple(
        {
            "name": f"{model_id}  (provider wildcard - enter model name)" if model_id.endswith("/*") else model_id,
            "value": model_id,
        }
        for model_id in models
    )
    choices: Final[tuple[Mapping[str, str], ...]] = (
        *model_choices,
        {"name": "Enter any <provider>/<model> directly...", "value": _ENTER_CUSTOM_CHOICE},
        {"name": f"Skip (use {binary}'s default model)", "value": _SKIP_MODEL_CHOICE},
    )

    selected: Final[object] = _prompt_fuzzy(
        message=f"Select a model for {binary} (local proxy at {base_url}):",
        choices=choices,
    )

    if not isinstance(selected, str) or selected == _SKIP_MODEL_CHOICE:
        return None

    if selected == _ENTER_CUSTOM_CHOICE:
        custom_input: Final[object] = _prompt_text(message="Model ID (<provider>/<model>):")
        return custom_input.strip() if isinstance(custom_input, str) and custom_input.strip() else None

    if selected.endswith("/*"):
        prefix: Final = selected[:-2]
        wildcard_input: Final[object] = _prompt_text(message=f"Enter model name for {prefix} (e.g. {prefix}/<model>):")
        if not isinstance(wildcard_input, str) or not wildcard_input.strip():
            return None
        cleaned: Final = wildcard_input.strip()
        return cleaned if cleaned.startswith(f"{prefix}/") else f"{prefix}/{cleaned}"

    return selected


def local_model_launch_overrides(binary: str, model: str) -> tuple[Mapping[str, str], tuple[str, ...]]:
    name: Final = binary.rsplit("/", 1)[-1]
    if name == "claude":
        return (
            {
                "ANTHROPIC_MODEL": model,
                "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
                "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
                "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
            },
            ("--model", model),
        )
    if name == "codex":
        return ({}, ("--model", model))
    if name in ("opencode", "pi"):
        return ({}, ("--model", f"litellm/{model}"))
    return ({}, ())


def _termination_signals() -> tuple[signal.Signals, ...]:
    candidates: Final[tuple[signal.Signals | None, ...]] = (
        getattr(signal, "SIGTERM", None),
        getattr(signal, "SIGHUP", None),
    )
    sighup: Final = getattr(signal, "SIGHUP", None)
    return tuple(
        sig
        for sig in candidates
        if isinstance(sig, signal.Signals) and not (sig == sighup and signal.getsignal(sig) == signal.SIG_IGN)
    )


def _run_subprocess_exit_code(
    binary: str,
    argv: Sequence[str],
    env: Mapping[str, str],
    managed_proxy: subprocess.Popen[bytes] | None = None,
) -> int:
    command: Final[str | tuple[str, ...]] = _managed_command(binary, argv)
    proc: Final = subprocess.Popen(command, env=dict(env))
    terminated_signal: int | None = None  # rebind-ok: recorded from signal handler

    def _handle_termination(signum: int, _frame: object) -> None:
        nonlocal terminated_signal
        terminated_signal = signum  # rebind-ok: recorded from signal handler
        if proc.poll() is None:
            proc.terminate()
        if managed_proxy is not None:
            stop_local_proxy(managed_proxy)

    saved_handlers: Final[tuple[tuple[signal.Signals, object], ...]] = (
        tuple((sig, signal.signal(sig, _handle_termination)) for sig in _termination_signals())
        if managed_proxy is not None
        else ()
    )
    try:
        while True:
            try:
                code = proc.wait()
                return 128 + terminated_signal if terminated_signal is not None else code
            except KeyboardInterrupt:
                continue
    finally:
        for sig, previous in saved_handlers:
            try:
                if callable(previous) or isinstance(previous, int):
                    signal.signal(sig, previous)
            except (OSError, ValueError):
                pass


def _managed_command(binary: str, argv: Sequence[str]) -> str | tuple[str, ...]:
    if sys.platform == "win32":
        from .agents import windows_command

        return windows_command(binary, argv)
    return (binary, *argv[1:])


def run_managed_subprocess(
    binary: str,
    argv: Sequence[str],
    env: Mapping[str, str],
    proc: subprocess.Popen[bytes],
) -> None:
    try:
        exit_code: Final = _run_subprocess_exit_code(binary, argv, env, managed_proxy=proc)
    finally:
        stop_local_proxy(proc)
    click.get_current_context().exit(exit_code)
