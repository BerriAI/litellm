"""Local zero-config proxy attach/spawn and interactive NxN model picker for `lite --local`."""

import atexit
import importlib
import importlib.util
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Final

import click
import requests
from pydantic import BaseModel, TypeAdapter, ValidationError

DEFAULT_LOCAL_HOST: Final = "127.0.0.1"
DEFAULT_LOCAL_PORT: Final = 4000
LOCAL_API_KEY: Final = "litellm-local"

_ENTER_CUSTOM_CHOICE: Final = "__enter_custom__"
_SKIP_MODEL_CHOICE: Final = "__skip__"


class _ModelListItem(BaseModel, frozen=True):
    id: str = ""


class _ModelsResponsePayload(BaseModel, frozen=True):
    data: tuple[_ModelListItem, ...] = ()


_MODELS_RESPONSE_ADAPTER: Final = TypeAdapter(_ModelsResponsePayload)


class LocalProxyError(RuntimeError):
    """Raised when `lite --local` cannot reach or start a local LiteLLM proxy."""


def local_proxy_url(port: int = DEFAULT_LOCAL_PORT) -> str:
    return f"http://{DEFAULT_LOCAL_HOST}:{port}"


def is_local_proxy_running(
    base_url: str,
    *,
    timeout_s: float = 1.0,
    get: Callable[..., requests.Response] = requests.get,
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
        if models_resp.status_code != 200:
            return False
        payload: Final[object] = models_resp.json()
        return (
            isinstance(payload, Mapping)
            and payload.get("object") == "list"
            and isinstance(payload.get("data"), list)
        )
    except (requests.RequestException, ValueError):
        return False


def proxy_runtime_installed() -> bool:
    return importlib.util.find_spec("uvicorn") is not None and importlib.util.find_spec("fastapi") is not None


def _start_command_hint(port: int) -> str:
    port_flag: Final = f" --port {port}" if port != DEFAULT_LOCAL_PORT else ""
    return f"uvx 'litellm[proxy]' --local{port_flag}"


def ensure_local_proxy(
    port: int = DEFAULT_LOCAL_PORT,
    *,
    wait_timeout_s: float = 30.0,
    poll_interval_s: float = 0.25,
    is_running: Callable[[str], bool] = is_local_proxy_running,
    has_proxy_runtime: Callable[[], bool] = proxy_runtime_installed,
    popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
) -> tuple[str, subprocess.Popen[bytes] | None]:
    base_url: Final = local_proxy_url(port)
    if is_running(base_url):
        return base_url, None

    if not has_proxy_runtime():
        raise LocalProxyError(
            f"No local LiteLLM proxy is running at {base_url}, and `litellm[proxy]` is not installed in this "
            f"environment. Start one in another terminal with:\n  {_start_command_hint(port)}"
        )

    cmd: Final = [sys.executable, "-m", "litellm.proxy.proxy_cli", "--local", "--port", str(port)]
    with tempfile.TemporaryFile() as stderr_log:
        proc: Final = popen(cmd, stdout=subprocess.DEVNULL, stderr=stderr_log)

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
            if is_running(base_url):
                return base_url, proc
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
    get: Callable[..., requests.Response] = requests.get,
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
            (),
        )
    if name == "codex":
        return ({}, ("--model", model))
    if name in ("opencode", "pi"):
        return ({}, ("--model", f"litellm/{model}"))
    return ({}, ())


def _run_subprocess_exit_code(binary: str, argv: Sequence[str], env: Mapping[str, str]) -> int:
    try:
        completed: Final = subprocess.run([binary, *argv[1:]], env=dict(env), check=False)
    except KeyboardInterrupt:
        return 130
    else:
        return completed.returncode


def run_managed_subprocess(
    binary: str,
    argv: Sequence[str],
    env: Mapping[str, str],
    proc: subprocess.Popen[bytes],
) -> None:
    try:
        exit_code: Final = _run_subprocess_exit_code(binary, argv, env)
    finally:
        stop_local_proxy(proc)
    click.get_current_context().exit(exit_code)
