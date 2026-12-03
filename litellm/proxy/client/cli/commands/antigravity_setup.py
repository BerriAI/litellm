import os
import subprocess
from typing import Final
from urllib.parse import urlparse

import click

from .config import normalize_base_url


def launch_antigravity(url: str, key: str, model: str, args: tuple[str, ...]) -> None:
    gateway: Final = normalize_base_url(url).removesuffix("/v1")
    if urlparse(gateway).scheme != "https":
        raise click.UsageError("Antigravity gateway mode requires an HTTPS LiteLLM URL.")
    if not key or any(ord(char) <= 32 or ord(char) == 127 for char in key):
        raise click.UsageError("The LiteLLM virtual key must not be blank or contain whitespace or control characters.")
    if not model or any(ord(char) <= 32 or ord(char) == 127 or char == "," for char in model):
        raise click.UsageError("Enter one Gemini model name from the LiteLLM gateway.")
    env: Final = {
        **os.environ,
        "AGY_LLM_GATEWAY_URL": gateway,
        "AGY_LLM_GATEWAY_API_KEY": key,
        "AGY_LLM_GATEWAY_WIRE_PROTOCOL": "genai",
        "AGY_LLM_GATEWAY_MODELS": model,
    }
    click.echo("Launching agy through LiteLLM for this session. Antigravity subscription quota is not used.")
    try:
        result: Final = subprocess.run(("agy", *args), env=env, check=False)
    except FileNotFoundError as e:
        raise click.ClickException("Install the Antigravity CLI (agy) and make sure it is on your PATH.") from e
    except OSError as e:
        raise click.ClickException("Could not start the Antigravity CLI (agy).") from e
    if result.returncode:
        raise click.exceptions.Exit(result.returncode)
