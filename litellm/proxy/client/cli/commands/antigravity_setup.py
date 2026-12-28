import os
import subprocess
from collections.abc import Callable, Mapping
from enum import StrEnum
from functools import partial
from typing import Final
from urllib.parse import urlparse

import click
import requests

from litellm.proxy.antigravity import CodeAssistHost

from ..presentation import interactive_terminal, select, show_next
from .antigravity_forwarder import subscription_forwarder
from .antigravity_profile import save_antigravity_profile, save_antigravity_subscription_profile
from .config import normalize_base_url
from .pi import PiSyncError, fetch_model_listing


class AntigravityAuth(StrEnum):
    SUBSCRIPTION = "subscription"
    GATEWAY = "gateway"


_AUTH_CHOICES: Final = (
    (AntigravityAuth.SUBSCRIPTION.value, "Keep my Google subscription"),
    (AntigravityAuth.GATEWAY.value, "Route through LiteLLM"),
)
_AUTH_DESCRIPTIONS: Final = {
    AntigravityAuth.SUBSCRIPTION.value: "Use your Google account \xb7 tracked in LiteLLM",
    AntigravityAuth.GATEWAY.value: "Pay-as-you-go \xb7 no seat quota",
}
_BACK: Final = "\u2039  Back"


def choose_antigravity_auth(*, back: bool = False, proxy_url: str | None = None) -> AntigravityAuth | None:
    choice: Final = select(
        "How do you use Antigravity?",
        (*_AUTH_CHOICES, ("back", _BACK)) if back else _AUTH_CHOICES,
        separate_back=back,
        section="02" if back else "01",
        descriptions=_AUTH_DESCRIPTIONS,
        proxy_url=proxy_url,
    )
    return None if choice == "back" else AntigravityAuth(choice)


def _https_gateway(url: str) -> str:
    gateway: Final = normalize_base_url(url).removesuffix("/v1")
    if urlparse(gateway).scheme != "https":
        raise click.UsageError("Antigravity gateway mode requires an HTTPS LiteLLM URL.")
    return gateway


def choose_antigravity_model(url: str, key: str, *, back: bool = False) -> str | None:
    gateway: Final = _https_gateway(url)
    ca: Final = os.environ.get("AGY_LLM_GATEWAY_CA_CERT")
    listed: Final = fetch_model_listing(
        gateway,
        key,
        get=partial(requests.get, allow_redirects=False, **({"verify": ca} if ca else {})),
    )
    if isinstance(listed, PiSyncError):
        raise click.ClickException("Could not list available models from the LiteLLM gateway for this key.")
    models: Final = sorted(
        (model for model in listed if _valid_model(model.id)),
        key=lambda model: ("gemini" not in (model.source_model or model.id).casefold(), model.id.casefold(), model.id),
    )
    if not models:
        raise click.ClickException("This LiteLLM key has no model names that Antigravity can use.")
    options: Final = tuple((str(index), model.id) for index, model in enumerate(models))
    choice: Final = select("Choose your Gemini model on the gateway", (*options, ("back", _BACK)) if back else options)
    return None if choice == "back" else models[int(choice)].id


def _valid_gateway_value(value: str) -> bool:
    return bool(value) and not any(ord(char) <= 32 or ord(char) == 127 for char in value)


def _valid_model(model: str) -> bool:
    return _valid_gateway_value(model) and "," not in model


def launch_antigravity(url: str, key: str, model: str, args: tuple[str, ...], *, save_setup: bool = False) -> None:
    gateway: Final = _https_gateway(url)
    if not _valid_gateway_value(key):
        raise click.UsageError("The LiteLLM virtual key must not be blank or contain whitespace or control characters.")
    if not _valid_model(model):
        raise click.UsageError("Enter one Gemini model name from the LiteLLM gateway.")
    env: Final = {
        **{name: value for name, value in os.environ.items() if name != "CLOUD_CODE_URL"},
        "AGY_LLM_GATEWAY_URL": gateway,
        "AGY_LLM_GATEWAY_API_KEY": key,
        "AGY_LLM_GATEWAY_WIRE_PROTOCOL": "genai",
        "AGY_LLM_GATEWAY_MODELS": model,
    }
    saved: Final = save_setup and _try_save_setup(url, gateway, model)
    if saved:
        click.echo("Setup saved. Run agy in a new terminal.")
    elif save_setup:
        click.echo("Launching agy through LiteLLM for this session only.")
    else:
        click.echo("Launching agy through LiteLLM for this session.")
    click.echo("Antigravity subscription quota is not used.")
    if saved and interactive_terminal():
        show_next("03")
    _run_agy(args, env)


def launch_antigravity_subscription(
    url: str,
    key: str,
    args: tuple[str, ...],
    *,
    save_setup: bool = False,
    key_provider: Callable[[], str | None] | None = None,
) -> None:
    endpoint: Final = _https_gateway(url) + "/antigravity/code-assist"
    if not key or len(key) > 8192 or any(not 32 < ord(char) < 127 for char in key):
        raise click.UsageError("LiteLLM requires a valid user credential.")
    upstream_host: Final = _subscription_upstream(os.environ.get("CLOUD_CODE_URL"))
    _check_subscription_status(endpoint)
    if save_setup:
        save_antigravity_subscription_profile(url)
        click.echo("Setup saved.")
    click.echo("Launching agy with your Google subscription.")
    click.echo("LiteLLM tracks usage. Google manages your subscription quota.")
    if save_setup and interactive_terminal():
        show_next("03")
    env: Final = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("AGY_LLM_GATEWAY_") and name != "LITELLM_PROXY_API_KEY"
    }
    with subscription_forwarder(
        endpoint, key, os.environ.get("AGY_CA_CERT"), upstream_host=upstream_host, key_provider=key_provider
    ) as local_endpoint:
        _run_agy(args, {**env, "CLOUD_CODE_URL": local_endpoint})


def _subscription_upstream(url: str | None) -> CodeAssistHost:
    if not url:
        return CodeAssistHost.DAILY
    for host in CodeAssistHost:
        if url.rstrip("/") == f"https://{host.value}":
            return host
    raise click.UsageError("CLOUD_CODE_URL must point to a supported Google Code Assist host.")


def _check_subscription_status(endpoint: str) -> None:
    try:
        status: Final = requests.get(
            f"{endpoint}/status",
            timeout=10,
            allow_redirects=False,
            verify=os.environ.get("AGY_CA_CERT") or True,
        ).status_code
    except requests.RequestException as error:
        raise click.ClickException("Could not check Antigravity subscription routing on this proxy.") from error
    if status != 204:
        raise click.ClickException("Antigravity subscription routing is not enabled on this proxy.")


def _try_save_setup(url: str, gateway: str, model: str) -> bool:
    try:
        save_antigravity_profile(url, gateway, model)
    except click.ClickException as error:
        click.echo(error.format_message(), err=True)
        return False
    return True


def _run_agy(args: tuple[str, ...], env: Mapping[str, str]) -> None:
    try:
        result: Final = subprocess.run(("agy", *args), env=env, check=False)
    except FileNotFoundError as e:
        raise click.ClickException("Install the Antigravity CLI (agy) and make sure it is on your PATH.") from e
    except OSError as e:
        raise click.ClickException("Could not start the Antigravity CLI (agy).") from e
    if result.returncode < 0:
        raise click.exceptions.Exit(128 - result.returncode)
    if result.returncode:
        raise click.exceptions.Exit(result.returncode)
