import os
import re
import shutil
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import product, starmap
from types import MappingProxyType
from typing import Final
from urllib.parse import urlsplit

import click
import requests
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.litellm_core_utils.url_utils import is_https_url_with_host, is_loopback_host
from litellm.types.llms.anthropic import ANTHROPIC_OAUTH_TOKEN_PREFIX

from ...credentials import CredentialsManagementClient
from ...exceptions import NotFoundError, UnauthorizedError
from ...models import ModelsManagementClient
from .auth import cli_context_obj

DEFAULT_NAME: Final = "claude-subscription"
DEFAULT_MODELS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "claude-subscription-haiku": "claude-haiku-5-5",
        "claude-subscription-sonnet": "claude-sonnet-5-6",
        "claude-subscription-opus": "claude-opus-5-6",
    }
)
SETUP_TOKEN_LIFETIME: Final = timedelta(days=365)
_AUTH_TYPE: Final = "claude_subscription"
_PROVIDER: Final = "anthropic/"
_EXPIRES_AT: Final = "claude_subscription_expires_at"
_MODEL_IDS: Final = "claude_subscription_model_ids"
_SYNC_HINT: Final = "Every LiteLLM worker sees it within about a minute."
_INSTALL_URL: Final = "https://code.claude.com/docs/en/setup"

_RUN_AT_SIZE: Final = 'stty rows "$1" cols "$2"; shift 2; exec "$@"'
_TERMINAL_CODES: Final = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-Z\\-_]")
_PRINTED_TOKEN: Final = re.compile(
    rf"({re.escape(ANTHROPIC_OAUTH_TOKEN_PREFIX)}[\w\-\s]+?)\s*Store\s*this\s*token", re.ASCII
)
_TOKEN: Final = re.compile(rf"{re.escape(ANTHROPIC_OAUTH_TOKEN_PREFIX)}[\w-]{{20,}}", re.ASCII)
_HIDDEN_OUTPUT: Final = re.compile(rb"(\x1b\[[0-?]*[ -/]*(?:[@-~]|\Z))|[\w-]")

_IDS: Final = TypeAdapter(frozenset[str])


class _Credential(BaseModel):
    model_config = ConfigDict(frozen=True)

    credential_name: str
    credential_info: Mapping[str, object] = MappingProxyType({})
    credential_values: Mapping[str, object] = MappingProxyType({})

    @property
    def is_subscription(self) -> bool:
        return self.credential_values.get("anthropic_auth_type") == _AUTH_TYPE

    @property
    def model_ids(self) -> frozenset[str]:
        """The models `connect` added, which a proxy worker can list later than the credential itself."""
        return _IDS.validate_python(self.credential_info.get(_MODEL_IDS, ()))


class _Credentials(BaseModel):
    model_config = ConfigDict(frozen=True)

    credentials: tuple[_Credential, ...] = ()


class _ModelParams(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str | None = None
    litellm_credential_name: str | None = None


class _ModelInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str | None = None
    db_model: bool | None = None


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_name: str
    litellm_params: _ModelParams = _ModelParams()
    model_info: _ModelInfo = _ModelInfo()


_MODELS: Final = TypeAdapter(tuple[_Model, ...])


@dataclass(frozen=True, slots=True)
class SetupToken:
    """How the official client signs in, how a token is pasted, and what time it is."""

    sign_in: Callable[[], str | None]
    paste: Callable[[], str]
    now: Callable[[], datetime]


def printed_token(output: str) -> str | None:
    """The token `claude setup-token` printed, rejoined when the terminal wrapped it."""
    text: Final = _TERMINAL_CODES.sub("", output)
    found: Final = frozenset("".join(match[1].split()) for match in _PRINTED_TOKEN.finditer(text))
    token: Final = next(iter(found), "")
    return token if len(found) == 1 and _TOKEN.fullmatch(token) else None


def hide_token(output: bytes) -> bytes:
    """Star out everything after a token starts, keeping length and cursor codes so it can run on partial output."""
    before, prefix, after = output.partition(ANTHROPIC_OAUTH_TOKEN_PREFIX.encode())
    return before + prefix + _HIDDEN_OUTPUT.sub(lambda match: match[1] or b"*", after)


def _spawn_with_terminal(argv: Sequence[str]) -> str:
    import pty

    chunks: Final[list[bytes]] = []  # mutable-ok: pty.spawn hands output to a callback one chunk at a time

    def read(terminal: int) -> bytes:
        chunk: Final = os.read(terminal, 65536)
        chunks.append(chunk)
        return hide_token(b"".join(chunks))[-len(chunk) :] if chunk else chunk

    size: Final = shutil.get_terminal_size()
    sized: Final = ("/bin/sh", "-c", _RUN_AT_SIZE, "sh", str(size.lines), str(size.columns), *argv)
    if os.waitstatus_to_exitcode(pty.spawn(sized, read)) != 0:
        raise click.ClickException("Claude Code did not finish the sign-in. Nothing was saved.")
    return b"".join(chunks).decode("utf-8", "replace")


def _official_sign_in() -> str | None:
    executable: Final = shutil.which("claude")
    if executable is None:
        click.echo(f"Claude Code is not installed here. Install it from {_INSTALL_URL}, or run")
        click.echo("`claude setup-token` on another machine and paste the token below.")
        return None
    if sys.platform == "win32" or not (sys.stdin.isatty() and sys.stdout.isatty()):
        click.echo("Run `claude setup-token` in another terminal, then paste the token below.")
        return None
    token: Final = printed_token(_spawn_with_terminal((executable, "setup-token")))
    if token is None:
        click.echo(
            "LiteLLM could not read the token. Run `claude setup-token` in another terminal, then paste it below."
        )
    return token


def _paste() -> str:
    pasted: Final[str] = click.prompt("Paste the token from `claude setup-token`", hide_input=True)
    return "".join(pasted.split())


OFFICIAL_SETUP_TOKEN: Final = SetupToken(
    sign_in=_official_sign_in, paste=_paste, now=lambda: datetime.now(timezone.utc)
)


def _failure(error: Exception) -> click.ClickException:
    if isinstance(error, UnauthorizedError):
        return click.ClickException("LiteLLM rejected your key. Run `lite login` and try again.")
    status: Final = error.response.status_code if isinstance(error, requests.HTTPError) else None
    if status == 403:
        return click.ClickException("Only a LiteLLM proxy admin can manage shared Claude subscriptions.")
    return click.ClickException(
        f"LiteLLM returned HTTP {status}." if status else "Could not reach LiteLLM or read its answer."
    )


_API_ERRORS: Final = (UnauthorizedError, NotFoundError, requests.RequestException, ValidationError)


@dataclass(frozen=True, slots=True)
class Gateway:
    base_url: str
    credentials: CredentialsManagementClient
    models: ModelsManagementClient

    def subscriptions(self) -> tuple[_Credential, ...]:
        return tuple(credential for credential in self.all_credentials() if credential.is_subscription)

    def all_credentials(self) -> tuple[_Credential, ...]:
        return _Credentials.model_validate(self.credentials.list()).credentials

    def deployments(self) -> tuple[_Model, ...]:
        return _MODELS.validate_python(self.models.info())

    def wildcard_groups(self) -> tuple[_Model, ...]:
        """The wildcard groups by their own pattern, which `deployments` lists as the models each one serves."""
        return tuple(
            group for group in _MODELS.validate_python(self.models.wildcard_groups()) if "*" in group.model_name
        )


def _require_private_upload(base_url: str) -> None:
    if is_https_url_with_host(base_url):
        return
    try:
        url: Final = urlsplit(base_url)
        local: Final = url.scheme == "http" and is_loopback_host(url.hostname or "")
    except ValueError:
        raise click.ClickException("The LiteLLM URL is not valid.") from None
    if not local:
        raise click.ClickException(
            "This would send your Claude token unencrypted. Use an https:// LiteLLM URL. "
            "Plain http:// works only for a proxy on this computer."
        )


def _new_token(setup: SetupToken, paste: bool) -> str:
    captured: Final = None if paste else setup.sign_in()
    token: Final = captured or setup.paste()
    if not _TOKEN.fullmatch(token):
        raise click.ClickException("That is not a token from `claude setup-token`. Nothing was saved.")
    return token


def _info(setup: SetupToken) -> Mapping[str, object]:
    return {
        "custom_llm_provider": "anthropic",
        _EXPIRES_AT: (setup.now() + SETUP_TOKEN_LIFETIME).isoformat(timespec="seconds"),
    }


def _values(token: str) -> Mapping[str, object]:
    return {"anthropic_auth_type": _AUTH_TYPE, "api_key": token}


def _public_and_upstream(model: str) -> tuple[str, str]:
    """`NAME` serves the Claude model of that name, `NAME=CLAUDE_MODEL` serves another one under NAME."""
    public, _, upstream = (part.strip() for part in model.partition("="))
    served: Final = (upstream or public).removeprefix(_PROVIDER)
    if not public or not served:
        raise click.ClickException(f"`--model {model}` names no model. Use NAME or NAME=CLAUDE_MODEL.")
    return public, served


def _shared_with_other_billing(model: str, deployments: Sequence[_Model], subscriptions: frozenset[str]) -> bool:
    return any(
        deployment.model_name == model and deployment.litellm_params.litellm_credential_name not in subscriptions
        for deployment in deployments
    )


def _serves(group: str, model: str) -> bool:
    return "*" in group and re.fullmatch(re.escape(group).replace(r"\*", ".*"), model) is not None


def _replaced_wildcards(
    models: Sequence[str], named: frozenset[str], wildcards: Sequence[_Model], subscriptions: frozenset[str]
) -> tuple[tuple[str, str], ...]:
    """Each model no group serves by name yet, with the wildcard group on other billing that serves it until now."""
    metered: Final = tuple(
        group.model_name for group in wildcards if group.litellm_params.litellm_credential_name not in subscriptions
    )
    return tuple(
        (model, group) for model, group in product(models, metered) if model not in named and _serves(group, model)
    )


def _named_groups(deployments: Sequence[_Model], wildcards: Sequence[_Model]) -> frozenset[str]:
    """The names a deployment of its own serves, leaving out the rows the proxy lists for a wildcard group's models."""
    expanded: Final = frozenset(group.model_info.id for group in wildcards)
    return frozenset(deployment.model_name for deployment in deployments if deployment.model_info.id not in expanded)


def connect_subscription(gateway: Gateway, setup: SetupToken, name: str, models: Sequence[str], *, paste: bool) -> None:
    _require_private_upload(gateway.base_url)
    try:
        existing: Final = gateway.all_credentials()
        deployments: Final = gateway.deployments()
        wildcards: Final = gateway.wildcard_groups() if models else ()
    except _API_ERRORS as error:
        raise _failure(error) from None
    if any(credential.credential_name == name for credential in existing):
        raise click.ClickException(
            f"{name} already exists. Use `lite claude reconnect {name}`, or connect another account under a new name."
        )
    subscriptions: Final = frozenset(
        credential.credential_name for credential in existing if credential.is_subscription
    )
    pairs: Final = tuple(map(_public_and_upstream, models))
    chosen: Final = dict(pairs) or DEFAULT_MODELS
    if len(chosen) < len(pairs):
        raise click.ClickException("Two `--model` values share a name. Give each model its own NAME.")
    taken: Final = next(
        (model for model in chosen if not models and _shared_with_other_billing(model, deployments, subscriptions)),
        None,
    )
    if taken is not None:
        raise click.ClickException(
            f"{taken} on this proxy already uses another credential. "
            f"Pass `--model {taken}` to share that name with it, or choose another model."
        )
    token: Final = _new_token(setup, paste)
    ids: Final = tuple(str(uuid.uuid4()) for _ in chosen)
    try:
        gateway.credentials.create(name, {**_info(setup), _MODEL_IDS: ids}, _values(token))
    except _API_ERRORS as error:
        raise _failure(error) from None
    try:
        for (model, upstream), model_id in zip(chosen.items(), ids):
            gateway.models.new(
                model, {"model": f"{_PROVIDER}{upstream}", "litellm_credential_name": name}, {"id": model_id}
            )
    except _API_ERRORS as error:
        raise click.ClickException(
            f"{_failure(error).message} {name} is saved but not every model was added. "
            f"Run `lite claude disconnect {name}` and connect again."
        ) from None
    click.echo(f"Connected {name}. Models: {', '.join(starmap(_served, chosen.items()))}. {_SYNC_HINT}")
    named: Final = _named_groups(deployments, wildcards)
    for model, wildcard in _replaced_wildcards(tuple(chosen) if models else (), named, wildcards, subscriptions):
        click.echo(f"{model} was served by the {wildcard} group. Requests for {model} now go only to {name}.")


def reconnect_subscription(gateway: Gateway, setup: SetupToken, name: str, *, paste: bool) -> None:
    _require_private_upload(gateway.base_url)
    _require_subscription(gateway, name)
    token: Final = _new_token(setup, paste)
    try:
        gateway.credentials.update_values(name, _info(setup), _values(token))
    except _API_ERRORS as error:
        raise _failure(error) from None
    click.echo(f"Reconnected {name}. Its models are unchanged.")


def disconnect_subscription(gateway: Gateway, name: str) -> None:
    credential: Final = _require_subscription(gateway, name)
    try:
        deployments: Final = gateway.deployments()
        using: Final = tuple(
            deployment for deployment in deployments if deployment.litellm_params.litellm_credential_name == name
        )
        in_config_file: Final = sorted(
            {deployment.model_name for deployment in using if deployment.model_info.db_model is False}
        )
        if in_config_file:
            raise click.ClickException(
                f"{name} was not disconnected because models in config.yaml use it: {', '.join(in_config_file)}. "
                "Remove them from config.yaml, restart the proxy, and disconnect again."
            )
        used_elsewhere: Final = frozenset(
            deployment.model_info.id
            for deployment in deployments
            if deployment.litellm_params.litellm_credential_name != name
        )
        listed: Final = frozenset(deployment.model_info.id for deployment in using if deployment.model_info.id)
        for model_id in sorted(listed | (credential.model_ids - used_elsewhere)):
            _delete_model(gateway, model_id)
        gateway.credentials.delete(name)
    except _API_ERRORS as error:
        raise _failure(error) from None
    click.echo(f"Disconnected {name}. The token stays valid at Anthropic until you revoke it in your Claude account.")


def _delete_model(gateway: Gateway, model_id: str) -> None:
    try:
        gateway.models.delete(model_id)
    except NotFoundError:
        return


def _require_subscription(gateway: Gateway, name: str) -> _Credential:
    try:
        found: Final = next((item for item in gateway.subscriptions() if item.credential_name == name), None)
    except _API_ERRORS as error:
        raise _failure(error) from None
    if found is None:
        raise click.ClickException(
            f"No Claude subscription called {name}. Run `lite claude status` to list them. "
            "If you connected it in the last minute, wait and try again."
        )
    return found


def _expiry(credential: _Credential, now: datetime) -> str:
    try:
        expires: Final = datetime.fromisoformat(str(credential.credential_info.get(_EXPIRES_AT)))
    except ValueError:
        return "expiry unknown"
    if expires <= now:
        return f"expired, run `lite claude reconnect {credential.credential_name}`"
    return f"expires by {expires.date().isoformat()}"


def _served(model: str, upstream: str | None) -> str:
    name: Final = (upstream or model).removeprefix(_PROVIDER)
    return model if name == model.removeprefix(_PROVIDER) else f"{model} ({name})"


def _status_line(credential: _Credential, deployments: Sequence[_Model], now: datetime) -> str:
    models: Final = sorted(
        _served(deployment.model_name, deployment.litellm_params.model)
        for deployment in deployments
        if deployment.litellm_params.litellm_credential_name == credential.credential_name
    )
    return f"{credential.credential_name}: {_expiry(credential, now)}, models: {', '.join(models) or 'none'}"


def show_status(gateway: Gateway, now: datetime) -> None:
    try:
        subscriptions: Final = gateway.subscriptions()
        deployments: Final = gateway.deployments()
    except _API_ERRORS as error:
        raise _failure(error) from None
    if not subscriptions:
        click.echo("No Claude subscription is connected. Run `lite claude connect`.")
    for credential in subscriptions:
        click.echo(_status_line(credential, deployments, now))


def _gateway(ctx: click.Context) -> Gateway:
    from .agents import resolve_api_key

    key: Final = resolve_api_key(ctx)
    base_url: Final = cli_context_obj(ctx)["base_url"]
    return Gateway(
        base_url,
        CredentialsManagementClient(base_url, key, strict_transport=True),
        ModelsManagementClient(base_url, key),
    )


_PASTE_HELP: Final = "Paste a token from `claude setup-token` instead of signing in here."


def _trimmed_name(_ctx: click.Context, _param: click.Parameter, value: str) -> str:
    """The name as the proxy saves it, so the models and later commands find the credential."""
    name: Final = value.strip()
    if not name:
        raise click.BadParameter("Give the subscription a name.")
    return name


@click.group()
def claude_subscription_group() -> None:
    """Connect Claude subscriptions to LiteLLM"""


@claude_subscription_group.command()
@click.argument("name", default=DEFAULT_NAME, callback=_trimmed_name)
@click.option(
    "--model",
    "models",
    multiple=True,
    help=(
        f"Claude model to add under its own name, instead of {', '.join(DEFAULT_MODELS)}. "
        "NAME=CLAUDE_MODEL adds it under another name. Repeat for several."
    ),
)
@click.option("--paste", is_flag=True, help=_PASTE_HELP)
@click.pass_context
def connect(ctx: click.Context, name: str, models: tuple[str, ...], paste: bool) -> None:
    """Sign in with Claude Code and add the subscription to LiteLLM as models.

    Connect a second account under another NAME to share the same models between them.
    """
    connect_subscription(_gateway(ctx), OFFICIAL_SETUP_TOKEN, name, models, paste=paste)


@claude_subscription_group.command()
@click.argument("name", default=DEFAULT_NAME, callback=_trimmed_name)
@click.option("--paste", is_flag=True, help=_PASTE_HELP)
@click.pass_context
def reconnect(ctx: click.Context, name: str, paste: bool) -> None:
    """Replace a subscription's token and keep its models"""
    reconnect_subscription(_gateway(ctx), OFFICIAL_SETUP_TOKEN, name, paste=paste)


@claude_subscription_group.command()
@click.argument("name", default=DEFAULT_NAME, callback=_trimmed_name)
@click.pass_context
def disconnect(ctx: click.Context, name: str) -> None:
    """Remove a subscription and the models it serves"""
    disconnect_subscription(_gateway(ctx), name)


@claude_subscription_group.command()
@click.pass_context
def status(ctx: click.Context) -> None:
    """List connected subscriptions, their models and expiry"""
    show_status(_gateway(ctx), OFFICIAL_SETUP_TOKEN.now())
