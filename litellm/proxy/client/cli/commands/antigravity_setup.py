import os
import subprocess
from collections.abc import Mapping
from functools import partial
from typing import Final
from urllib.parse import urlparse

import click
import requests

from ..presentation import select
from .config import normalize_base_url
from .pi import PiSyncError, fetch_model_listing

_AUTH_CHOICES: Final = (
    ("subscription", "Keep my Google subscription   \u00b7  Direct to Google, no LiteLLM logs"),
    ("gateway", "Route through LiteLLM         \u00b7  LiteLLM logs, pay-as-you-go"),
)
_BACK: Final = "\u2039  Back"


def choose_antigravity_auth(*, back: bool = False) -> str:
    return select("How do you use Antigravity?", (*_AUTH_CHOICES, ("back", _BACK)) if back else _AUTH_CHOICES)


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


def _valid_model(model: str) -> bool:
    return bool(model) and not any(ord(char) <= 32 or ord(char) == 127 or char == "," for char in model)


def launch_direct() -> None:
    click.echo("Opening Antigravity with Google sign-in. Requests stay direct to Google.")
    env: Final = {name: value for name, value in os.environ.items() if not name.startswith("AGY_LLM_GATEWAY_")}
    _run_agy((), env)


def launch_antigravity(url: str, key: str, model: str, args: tuple[str, ...]) -> None:
    gateway: Final = _https_gateway(url)
    if not key or any(ord(char) <= 32 or ord(char) == 127 for char in key):
        raise click.UsageError("The LiteLLM virtual key must not be blank or contain whitespace or control characters.")
    if not _valid_model(model):
        raise click.UsageError("Enter one Gemini model name from the LiteLLM gateway.")
    env: Final = {
        **os.environ,
        "AGY_LLM_GATEWAY_URL": gateway,
        "AGY_LLM_GATEWAY_API_KEY": key,
        "AGY_LLM_GATEWAY_WIRE_PROTOCOL": "genai",
        "AGY_LLM_GATEWAY_MODELS": model,
    }
    click.echo("Launching agy through LiteLLM for this session. Antigravity subscription quota is not used.")
    _run_agy(args, env)


def _run_agy(args: tuple[str, ...], env: Mapping[str, str]) -> None:
    try:
        result: Final = subprocess.run(("agy", *args), env=env, check=False)
    except FileNotFoundError as e:
        raise click.ClickException("Install the Antigravity CLI (agy) and make sure it is on your PATH.") from e
    except OSError as e:
        raise click.ClickException("Could not start the Antigravity CLI (agy).") from e
    if result.returncode:
        raise click.exceptions.Exit(result.returncode)
