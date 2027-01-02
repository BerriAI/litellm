"""
Constants for Copilot integration
"""

import os
import re
from collections.abc import Mapping, MutableMapping
from functools import lru_cache
from types import MappingProxyType
from typing import Final
from uuid import uuid4

import httpx2 as httpx
from openai import Omit

from litellm._logging import verbose_logger
from litellm.llms.base_llm.chat.transformation import BaseLLMException

# Constants
COPILOT_VERSION: Final = "0.26.7"
EDITOR_PLUGIN_VERSION: Final = f"copilot-chat/{COPILOT_VERSION}"
USER_AGENT: Final = f"GitHubCopilotChat/{COPILOT_VERSION}"
API_VERSION: Final = "2025-04-01"
DEFAULT_GITHUB_COPILOT_API_BASE: Final = "https://api.githubcopilot.com"
DEFAULT_GITHUB_CLIENT_ID: Final = "Iv1.b507a08c87ecfe98"
_API_VERSION_PATTERN: Final = re.compile(r"\d{4}-\d{2}-\d{2}")
VSCODE_CHAT_INTEGRATION_ID: Final = "vscode-chat"
COPILOT_CLI_INTEGRATION_ID: Final = "copilot-developer-cli"
# Families VS Code's Copilot client forwards to Copilot (microsoft/vscode anthropicBetas.ts and chatEndpoint.ts),
# plus mid-conversation-output-config, which BerriAI/litellm#44174 showed Copilot accepts.
_COPILOT_ANTHROPIC_BETA_PREFIXES: Final = tuple(
    f"{family}-"
    for family in (
        "interleaved-thinking",
        "context-management",
        "advanced-tool-use",
        "per-turn-control",
        "thinking-display-updates",
        "extended-cache-ttl",
        "mid-conversation-output-config",
    )
)


def copilot_supported_anthropic_betas(header_value: str) -> str | None:
    """Keep the ``anthropic-beta`` values Copilot is known to accept, or None when none remain."""
    betas: Final = (beta.strip() for beta in header_value.split(","))
    return ",".join(beta for beta in betas if beta.startswith(_COPILOT_ANTHROPIC_BETA_PREFIXES)) or None


def custom_github_app_hint() -> str | None:
    """Explain the GitHub App permission a custom Copilot sign-in app needs, or None for the default app."""
    if os.getenv("GITHUB_COPILOT_CLIENT_ID", DEFAULT_GITHUB_CLIENT_ID) in ("", DEFAULT_GITHUB_CLIENT_ID):
        return None
    return (
        "LiteLLM signs in to GitHub Copilot with a custom GitHub App (GITHUB_COPILOT_CLIENT_ID). Check that the "
        "app's 'Copilot Requests' permission is set to 'Read-only' and that the app's installation accepted it: "
        "open https://github.com/settings/apps (or your organization's Settings > Developer settings > GitHub Apps), "
        "select the app, then Permissions & events > Organization permissions > Copilot Requests."
    )


class GithubCopilotError(BaseLLMException):
    def __init__(
        self,
        status_code: int,
        message: str,
        request: httpx.Request | None = None,
        response: httpx.Response | None = None,
        headers: httpx.Headers | dict[str, str] | None = None,
        body: dict | None = None,
    ):
        super().__init__(
            status_code=status_code,
            message=message,
            request=request,
            response=response,
            headers=headers,
            body=body,
        )


class GetDeviceCodeError(GithubCopilotError):
    pass


class GetAccessTokenError(GithubCopilotError):
    pass


def copilot_integration_id() -> str:
    """Copilot serves a custom GitHub App's user tokens only as the Copilot CLI integration."""
    client_id: Final = os.getenv("GITHUB_COPILOT_CLIENT_ID", DEFAULT_GITHUB_CLIENT_ID)
    if client_id in ("", DEFAULT_GITHUB_CLIENT_ID):
        return VSCODE_CHAT_INTEGRATION_ID
    return COPILOT_CLI_INTEGRATION_ID


def _is_sendable_api_version(value: str) -> bool:
    """Copilot rejects versions older than the one these requests are built for with 400 invalid apiVersion."""
    return _API_VERSION_PATTERN.fullmatch(value) is not None and value >= API_VERSION


@lru_cache(maxsize=64)
def _client_header(variable: str, configured: str | None, default: str) -> str | None:
    """Unset keeps the default, empty or whitespace-only leaves the header out, and an unusable value falls back."""
    if configured is None:
        return default
    value: Final = configured.strip()
    if not value:
        return None
    sendable: Final = value.isascii() and value.isprintable()
    if sendable and (variable != "GITHUB_COPILOT_API_VERSION" or _is_sendable_api_version(value)):
        return value
    verbose_logger.warning("Ignoring %s=%r, which Copilot cannot accept. Sending %s instead", variable, value, default)
    return default


def _configured_client_header(variable: str, default: str) -> str | None:
    return _client_header(variable, os.getenv(variable), default)


def get_copilot_default_headers(
    api_key: str,
) -> dict[str, str]:  # mutable-ok: callers merge caller headers into the returned dict
    """Headers every Copilot API request carries. The client identity headers are read from GITHUB_COPILOT_*."""
    client_headers: Final = (
        (
            "copilot-integration-id",
            _configured_client_header("GITHUB_COPILOT_INTEGRATION_ID", copilot_integration_id()),
        ),
        ("editor-version", _configured_client_header("GITHUB_COPILOT_EDITOR_VERSION", "vscode/1.95.0")),
        (
            "editor-plugin-version",
            _configured_client_header("GITHUB_COPILOT_EDITOR_PLUGIN_VERSION", EDITOR_PLUGIN_VERSION),
        ),
        ("user-agent", _configured_client_header("GITHUB_COPILOT_USER_AGENT", USER_AGENT)),
        ("openai-intent", _configured_client_header("GITHUB_COPILOT_OPENAI_INTENT", "conversation-panel")),
        ("x-github-api-version", _configured_client_header("GITHUB_COPILOT_API_VERSION", API_VERSION)),
        (
            "x-vscode-user-agent-library-version",
            _configured_client_header("GITHUB_COPILOT_USER_AGENT_LIBRARY_VERSION", "electron-fetch"),
        ),
    )
    return {
        "Authorization": f"Bearer {api_key}",
        "content-type": "application/json",
        **{name: value for name, value in client_headers if value is not None},
        "x-request-id": str(uuid4()),
    }


def with_caller_headers(
    defaults: Mapping[str, str], *caller_headers: Mapping[str, object] | None
) -> dict[str, object]:  # mutable-ok: callers pin the session identity into the returned dict
    """Later mappings win. Names match case-insensitively and keep the first spelling seen, so a default
    and its override can never both reach the wire. An `Omit` keeps the caller's spelling, because the
    OpenAI SDK only drops a header whose name matches exactly."""
    merged: Final = dict[str, object](defaults)
    names: Final = {name.lower(): name for name in defaults}
    for overrides in caller_headers:
        for name, value in (overrides or {}).items():
            if isinstance(value, Omit):
                _ = merged.pop(names.get(name.lower(), name), None)
                names[name.lower()] = name
            merged[names.setdefault(name.lower(), name)] = value
    return merged


_OPENAI_SDK_HEADER_NAMES: Final = MappingProxyType(
    {"accept": "Accept", "content-type": "Content-Type", "user-agent": "User-Agent"}
)


def with_openai_sdk_header_names(
    headers: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: callers pin the session identity into the returned dict
    """The OpenAI SDK merges extra_headers case-sensitively, so a lowercase name would go out next to its own."""
    return {_OPENAI_SDK_HEADER_NAMES.get(name.lower(), name): value for name, value in headers.items()}


def pin_session_authorization(
    headers: MutableMapping[str, str] | MutableMapping[str, object],  # mutable-ok: fixes caller-owned headers in place
    session_token: str,
    integration_id: str | None = None,
) -> None:
    """The stored per-user session token owns Authorization outright: drop every
    caller-supplied bearer header (any casing) so it can never displace the
    session's on the wire."""
    for key in tuple(k for k in headers if k.lower() == "authorization"):
        del headers[key]
    headers["Authorization"] = f"Bearer {session_token}"
    if integration_id is not None:
        for key in tuple(k for k in headers if k.lower() == "copilot-integration-id"):
            del headers[key]  # rebind-ok: pin the authenticated identity in caller-owned headers
        headers["copilot-integration-id"] = integration_id  # rebind-ok: pin the authenticated identity
