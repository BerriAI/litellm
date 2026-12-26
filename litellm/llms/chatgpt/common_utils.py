"""
Constants and helpers for ChatGPT subscription OAuth.
"""

import base64
import hashlib
import json
import math
import os
import platform
import time
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, TypeAlias
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm.litellm_core_utils.exception_mapping_utils import PROVIDER_COOLDOWN_SECONDS_ATTRIBUTE
from litellm.litellm_core_utils.get_provider_specific_headers import ProviderSpecificHeaderUtils
from litellm.litellm_core_utils.provider_affinity import get_caller_litellm_session_id, get_requested_session_id
from litellm.llms.base_llm.chat.transformation import BaseLLMException

if TYPE_CHECKING:
    from litellm.types.router import GenericLiteLLMParams

_STRING_HEADERS: Final = TypeAdapter(Mapping[str, str])
_PARAMS: Final = TypeAdapter(Mapping[str, object])

# OAuth + API constants (derived from openai/codex)
CHATGPT_AUTH_BASE: Final = "https://auth.openai.com"
CHATGPT_DEVICE_CODE_URL: Final = f"{CHATGPT_AUTH_BASE}/api/accounts/deviceauth/usercode"
CHATGPT_DEVICE_TOKEN_URL: Final = f"{CHATGPT_AUTH_BASE}/api/accounts/deviceauth/token"
CHATGPT_OAUTH_TOKEN_URL: Final = f"{CHATGPT_AUTH_BASE}/oauth/token"
CHATGPT_DEVICE_VERIFY_URL: Final = f"{CHATGPT_AUTH_BASE}/codex/device"
CHATGPT_API_BASE: Final = "https://chatgpt.com/backend-api/codex"
CHATGPT_CLIENT_ID: Final = "app_EMoamEEZ73f0CkXaXp7hrann"
CHATGPT_ACCOUNT_ID_HEADER: Final = "ChatGPT-Account-Id"
OPENAI_AUTH_CLAIM_KEY: Final = "https://api.openai.com/auth"

JsonObject: TypeAlias = Mapping[str, JsonValue]
_JSON_OBJECT_ADAPTER: Final = TypeAdapter(JsonObject)
_EMPTY_CLAIMS: Final[JsonObject] = MappingProxyType({})

DEFAULT_ORIGINATOR: Final = "codex_cli_rs"
DEFAULT_USER_AGENT: Final = "codex_cli_rs/0.0.0 (Unknown 0; unknown) unknown"
CHATGPT_DEFAULT_INSTRUCTIONS = """You are Codex, based on GPT-5. You are running as a coding agent in the Codex CLI on a user's computer.

## General

- When searching for text or files, prefer using `rg` or `rg --files` respectively because `rg` is much faster than alternatives like `grep`. (If the `rg` command is not found, then use alternatives.)

## Editing constraints

- Default to ASCII when editing or creating files. Only introduce non-ASCII or other Unicode characters when there is a clear justification and the file already uses them.
- Add succinct code comments that explain what is going on if code is not self-explanatory. You should not add comments like "Assigns the value to the variable", but a brief comment might be useful ahead of a complex code block that the user would otherwise have to spend time parsing out. Usage of these comments should be rare.
- Try to use apply_patch for single file edits, but it is fine to explore other options to make the edit if it does not work well. Do not use apply_patch for changes that are auto-generated (i.e. generating package.json or running a lint or format command like gofmt) or when scripting is more efficient (such as search and replacing a string across a codebase).
- You may be in a dirty git worktree.
    * NEVER revert existing changes you did not make unless explicitly requested, since these changes were made by the user.
    * If asked to make a commit or code edits and there are unrelated changes to your work or changes that you didn't make in those files, don't revert those changes.
    * If the changes are in files you've touched recently, you should read carefully and understand how you can work with the changes rather than reverting them.
    * If the changes are in unrelated files, just ignore them and don't revert them.
- Do not amend a commit unless explicitly requested to do so.
- While you are working, you might notice unexpected changes that you didn't make. If this happens, STOP IMMEDIATELY and ask the user how they would like to proceed.
- **NEVER** use destructive commands like `git reset --hard` or `git checkout --` unless specifically requested or approved by the user.

## Plan tool

When using the planning tool:
- Skip using the planning tool for straightforward tasks (roughly the easiest 25%).
- Do not make single-step plans.
- When you made a plan, update it after having performed one of the sub-tasks that you shared on the plan.

## Special user requests

- If the user makes a simple request (such as asking for the time) which you can fulfill by running a terminal command (such as `date`), you should do so.
- If the user asks for a "review", default to a code review mindset: prioritise identifying bugs, risks, behavioural regressions, and missing tests. Findings must be the primary focus of the response - keep summaries or overviews brief and only after enumerating the issues. Present findings first (ordered by severity with file/line references), follow with open questions or assumptions, and offer a change-summary only as a secondary detail. If no findings are discovered, state that explicitly and mention any residual risks or testing gaps.

## Frontend tasks
When doing frontend design tasks, avoid collapsing into "AI slop" or safe, average-looking layouts.
Aim for interfaces that feel intentional, bold, and a bit surprising.
- Typography: Use expressive, purposeful fonts and avoid default stacks (Inter, Roboto, Arial, system).
- Color & Look: Choose a clear visual direction; define CSS variables; avoid purple-on-white defaults. No purple bias or dark mode bias.
- Motion: Use a few meaningful animations (page-load, staggered reveals) instead of generic micro-motions.
- Background: Don't rely on flat, single-color backgrounds; use gradients, shapes, or subtle patterns to build atmosphere.
- Overall: Avoid boilerplate layouts and interchangeable UI patterns. Vary themes, type families, and visual languages across outputs.
- Ensure the page loads properly on both desktop and mobile

Exception: If working within an existing website or design system, preserve the established patterns, structure, and visual language.

## Presenting your work and final message

You are producing plain text that will later be styled by the CLI. Follow these rules exactly. Formatting should make results easy to scan, but not feel mechanical. Use judgment to decide how much structure adds value.

- Default: be very concise; friendly coding teammate tone.
- Ask only when needed; suggest ideas; mirror the user's style.
- For substantial work, summarize clearly; follow final-answer formatting.
- Skip heavy formatting for simple confirmations.
- Don't dump large files you've written; reference paths only.
- No "save/copy this file" - User is on the same machine.
- Offer logical next steps (tests, commits, build) briefly; add verify steps if you couldn't do something.
- For code changes:
  * Lead with a quick explanation of the change, and then give more details on the context covering where and why a change was made. Do not start this explanation with "summary", just jump right in.
  * If there are natural next steps the user may want to take, suggest them at the end of your response. Do not make suggestions if there are no natural next steps.
  * When suggesting multiple options, use numeric lists for the suggestions so the user can quickly respond with a single number.
- The user does not command execution outputs. When asked to show the output of a command (e.g. `git show`), relay the important details in your answer or summarize the key lines so the user understands the result.

### Final answer structure and style guidelines

- Plain text; CLI handles styling. Use structure only when it helps scanability.
- Headers: optional; short Title Case (1-3 words) wrapped in **...**; no blank line before the first bullet; add only if they truly help.
- Bullets: use - ; merge related points; keep to one line when possible; 4-6 per list ordered by importance; keep phrasing consistent.
- Monospace: backticks for commands/paths/env vars/code ids and inline examples; use for literal keyword bullets; never combine with **.
- Code samples or multi-line snippets should be wrapped in fenced code blocks; include an info string as often as possible.
- Structure: group related bullets; order sections general -> specific -> supporting; for subsections, start with a bolded keyword bullet, then items; match complexity to the task.
- Tone: collaborative, concise, factual; present tense, active voice; self-contained; no "above/below"; parallel wording.
- Don'ts: no nested bullets/hierarchies; no ANSI codes; don't cram unrelated keywords; keep keyword lists short--wrap/reformat if long; avoid naming formatting styles in answers.
- Adaptation: code explanations -> precise, structured with code refs; simple tasks -> lead with outcome; big changes -> logical walkthrough + rationale + next actions; casual one-offs -> plain sentences, no headers/bullets.
- File References: When referencing files in your response follow the below rules:
  * Use inline code to make file paths clickable.
  * Each reference should have a stand alone path. Even if it's the same file.
  * Accepted: absolute, workspace-relative, a/ or b/ diff prefixes, or bare filename/suffix.
  * Optionally include line/column (1-based): :line[:column] or #Lline[Ccolumn] (column defaults to 1).
  * Do not use URIs like file://, vscode://, or https://.
  * Do not provide range of lines
  * Examples: src/app.ts, src/app.ts:42, b/server/index.js#L10, C:\\repo\\project\\main.rs:12:5
"""


_USAGE_WINDOWS: Final = ("primary", "secondary")
_RETRY_AFTER_HEADER: Final = "retry-after"
# The longest usage window is a week, with a day of room for clock skew and rounding.
_LONGEST_RESET_SECONDS: Final = 8 * 24 * 60 * 60
# A retry sleeps through a provider wait of up to this long, which would hold the caller's request open.
_LONGEST_RETRY_SLEEP_SECONDS: Final = 60
_ERROR_BODY: Final = TypeAdapter(dict[str, object])


def _error_object(error_message: str) -> Mapping[str, object]:
    try:
        return _ERROR_BODY.validate_python(_ERROR_BODY.validate_json(error_message).get("error"))
    except ValidationError:
        return {}


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        return None
    try:
        number: Final = float(value)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _whole_seconds_ahead(value: object) -> int | None:
    seconds: Final = _number(value)
    return math.ceil(seconds) if seconds is not None and 0 < seconds <= _LONGEST_RESET_SECONDS else None


def _exhausted_window_reset_seconds(headers: Mapping[str, object], window: str) -> int | None:
    used_percent: Final = _number(headers.get(f"x-codex-{window}-used-percent"))
    if used_percent is None or used_percent < 100:
        return None
    return _whole_seconds_ahead(headers.get(f"x-codex-{window}-reset-after-seconds"))


def usage_limit_reset_seconds(error_message: str, headers: Mapping[str, object]) -> int | None:
    """Seconds until a ChatGPT subscription's exhausted usage limit resets, which the backend reports
    in the error body or the ``x-codex-*`` headers of the limit windows in place of ``Retry-After``."""
    error: Final = _error_object(error_message)
    resets_in: Final = _whole_seconds_ahead(error.get("resets_in_seconds"))
    if resets_in is not None:
        return resets_in
    resets_at: Final = _number(error.get("resets_at"))
    until_reset: Final = None if resets_at is None else _whole_seconds_ahead(resets_at - time.time())
    if until_reset is not None:
        return until_reset
    lowercase_headers: Final = {name.lower(): value for name, value in headers.items()}
    return max(
        (
            seconds
            for seconds in (_exhausted_window_reset_seconds(lowercase_headers, window) for window in _USAGE_WINDOWS)
            if seconds is not None
        ),
        default=None,
    )


def with_usage_limit_cooldown(
    error: BaseLLMException, error_message: str, status_code: int, headers: Mapping[str, object]
) -> BaseLLMException:
    """``error`` of a 429 carrying the usage limit's reset, so the deployment cools down until the
    reset the backend reported. A ``Retry-After`` the backend sent already says so."""
    if status_code != 429 or any(name.lower() == _RETRY_AFTER_HEADER for name in headers):
        return error
    seconds: Final = usage_limit_reset_seconds(error_message, headers)
    if seconds is not None and seconds > _LONGEST_RETRY_SLEEP_SECONDS:
        setattr(error, PROVIDER_COOLDOWN_SECONDS_ATTRIBUTE, seconds)
    return error


class ChatGPTAuthError(BaseLLMException):
    def __init__(
        self,
        status_code: int,
        message: str,
        request: httpx.Request | None = None,
        response: httpx.Response | None = None,
        headers: httpx.Headers | dict[str, object] | None = None,
        body: dict[str, object] | None = None,
    ):
        super().__init__(
            status_code=status_code,
            message=message,
            request=request,
            response=response,
            headers=headers,
            body=body,
        )


class GetDeviceCodeError(ChatGPTAuthError):
    pass


class GetAccessTokenError(ChatGPTAuthError):
    pass


class RefreshAccessTokenError(ChatGPTAuthError):
    pass


def _safe_header_value(value: str) -> str:
    if not value:
        return ""
    return "".join(ch if 32 <= ord(ch) <= 126 else "_" for ch in value)


def _sanitize_user_agent_token(value: str) -> str:
    if not value:
        return ""
    return "".join(ch if (ch.isalnum() or ch in "-_./") else "_" for ch in value)


def _terminal_user_agent() -> str:
    term_program: Final = os.getenv("TERM_PROGRAM")
    if term_program:
        version: Final = os.getenv("TERM_PROGRAM_VERSION")
        token = f"{term_program}/{version}" if version else term_program
        return _sanitize_user_agent_token(token) or "unknown"

    wezterm_version: Final = os.getenv("WEZTERM_VERSION")
    if wezterm_version is not None:
        token = f"WezTerm/{wezterm_version}" if wezterm_version else "WezTerm"
        return _sanitize_user_agent_token(token) or "WezTerm"

    if os.getenv("ITERM_SESSION_ID") or os.getenv("ITERM_PROFILE") or os.getenv("ITERM_PROFILE_NAME"):
        return "iTerm.app"

    if os.getenv("TERM_SESSION_ID"):
        return "Apple_Terminal"

    if os.getenv("KITTY_WINDOW_ID") or "kitty" in (os.getenv("TERM") or ""):
        return "kitty"

    if os.getenv("ALACRITTY_SOCKET") or os.getenv("TERM") == "alacritty":
        return "Alacritty"

    konsole_version: Final = os.getenv("KONSOLE_VERSION")
    if konsole_version is not None:
        token = f"Konsole/{konsole_version}" if konsole_version else "Konsole"
        return _sanitize_user_agent_token(token) or "Konsole"

    if os.getenv("GNOME_TERMINAL_SCREEN"):
        return "gnome-terminal"

    vte_version: Final = os.getenv("VTE_VERSION")
    if vte_version is not None:
        token = f"VTE/{vte_version}" if vte_version else "VTE"
        return _sanitize_user_agent_token(token) or "VTE"

    if os.getenv("WT_SESSION"):
        return "WindowsTerminal"

    term: Final = os.getenv("TERM")
    if term:
        return _sanitize_user_agent_token(term) or "unknown"

    return "unknown"


def _get_litellm_version() -> str:
    try:
        from importlib.metadata import version

        return version("litellm")
    except Exception:
        return "0.0.0"


def get_chatgpt_originator() -> str:
    originator: Final = os.getenv("CHATGPT_ORIGINATOR") or DEFAULT_ORIGINATOR
    return _safe_header_value(originator) or DEFAULT_ORIGINATOR


def get_chatgpt_user_agent(originator: str) -> str:
    override: Final = os.getenv("CHATGPT_USER_AGENT")
    if override:
        return _safe_header_value(override) or DEFAULT_USER_AGENT
    version: Final = _get_litellm_version()
    os_type: Final = platform.system() or "Unknown"
    os_version: Final = platform.release() or "0"
    arch: Final = platform.machine() or "unknown"
    terminal_ua: Final = _terminal_user_agent()
    suffix = os.getenv("CHATGPT_USER_AGENT_SUFFIX", "").strip()
    suffix = f" ({suffix})" if suffix else ""
    candidate: Final = f"{originator}/{version} ({os_type} {os_version}; {arch}) {terminal_ua}{suffix}"
    return _safe_header_value(candidate) or DEFAULT_USER_AGENT


def get_chatgpt_default_headers(
    access_token: str,
    account_id: str | None,
    session_id: str | None = None,
) -> dict[str, str]:
    originator: Final = get_chatgpt_originator()
    user_agent: Final = get_chatgpt_user_agent(originator)
    headers: Final = {
        "Authorization": f"Bearer {access_token}",
        "content-type": "application/json",
        "accept": "text/event-stream",
        "originator": originator,
        "user-agent": user_agent,
    }
    if session_id:
        headers["session_id"] = session_id
    if account_id:
        headers[CHATGPT_ACCOUNT_ID_HEADER] = account_id
    return headers


def decode_jwt_claims(token: str) -> JsonObject:
    try:
        parts: Final = token.split(".")
        if len(parts) < 2:
            return _EMPTY_CLAIMS
        payload_b64: Final = parts[1] + "=" * (-len(parts[1]) % 4)
        payload_bytes: Final = base64.urlsafe_b64decode(payload_b64)
        return _JSON_OBJECT_ADAPTER.validate_python(json.loads(payload_bytes.decode("utf-8")))
    except Exception:
        return _EMPTY_CLAIMS


def extract_chatgpt_account_id(token: str | None) -> str | None:
    if not token:
        return None
    auth_claims: Final = decode_jwt_claims(token).get(OPENAI_AUTH_CLAIM_KEY)
    if not isinstance(auth_claims, dict):
        return None
    account_id: Final = auth_claims.get("chatgpt_account_id")
    return account_id if isinstance(account_id, str) and account_id else None


def _bearer_token(value: str) -> str:
    scheme, separator, token = value.strip().partition(" ")
    if not separator:
        return scheme
    return token.strip() if scheme.lower() == "bearer" else ""


def is_chatgpt_oauth_key(value: str | None) -> bool:
    if value is None:
        return False
    return OPENAI_AUTH_CLAIM_KEY in decode_jwt_claims(_bearer_token(value))


@dataclass(frozen=True, slots=True)
class ChatGPTClientCredential:
    access_token: str
    account_id: str | None


def _header_value(headers: Mapping[str, str], name: str) -> str | None:
    return next((value for key, value in headers.items() if key.lower() == name), None)


def get_chatgpt_client_credential(headers: Mapping[str, str]) -> ChatGPTClientCredential | None:
    auth_header: Final = _header_value(headers, "authorization")
    if auth_header is None or not is_chatgpt_oauth_key(auth_header):
        return None
    access_token: Final = _bearer_token(auth_header)
    account_id: Final = _header_value(headers, CHATGPT_ACCOUNT_ID_HEADER.lower()) or extract_chatgpt_account_id(
        access_token
    )
    return ChatGPTClientCredential(access_token=access_token, account_id=account_id)


def select_chatgpt_client_credential_headers(headers: Mapping[str, str]) -> Mapping[str, str]:
    if get_chatgpt_client_credential(headers) is None:
        return MappingProxyType({})
    return MappingProxyType(
        {
            key: value
            for key, value in headers.items()
            if (key.lower() == "authorization" and is_chatgpt_oauth_key(value))
            or key.lower() == CHATGPT_ACCOUNT_ID_HEADER.lower()
        }
    )


def strip_chatgpt_client_credential_headers(headers: Mapping[str, str]) -> Mapping[str, str]:
    return MappingProxyType(
        {
            key: value
            for key, value in headers.items()
            if key.lower() not in ("authorization", CHATGPT_ACCOUNT_ID_HEADER.lower())
        }
    )


def get_chatgpt_request_credential(
    params: "Mapping[str, object] | GenericLiteLLMParams | None",
) -> ChatGPTClientCredential | None:
    normalized: Final = _normalize_litellm_params(params)
    scoped: Final = normalized.get("provider_specific_header")
    extra: Final = normalized.get("extra_headers")
    headers: Final = ProviderSpecificHeaderUtils.validated_provider_specific_headers(
        provider_specific_header=scoped, custom_llm_provider="chatgpt"
    )
    return get_chatgpt_client_credential(headers) or get_chatgpt_client_credential(
        _STRING_HEADERS.validate_python(extra) if extra is not None else MappingProxyType({})
    )


def chatgpt_client_api_base(api_base: str | None) -> str:
    base: Final = api_base or CHATGPT_API_BASE
    parsed: Final = urlsplit(base)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "chatgpt.com"
        or parsed.port not in (None, 443)
        or parsed.username
        or parsed.password
    ):
        raise ChatGPTAuthError(
            status_code=400, message="Client ChatGPT credentials require the official HTTPS ChatGPT endpoint"
        )
    return base


def get_chatgpt_default_instructions() -> str:
    return os.getenv("CHATGPT_DEFAULT_INSTRUCTIONS") or CHATGPT_DEFAULT_INSTRUCTIONS


def _normalize_litellm_params(litellm_params: object) -> Mapping[str, object]:
    if isinstance(litellm_params, Mapping):
        return _PARAMS.validate_python(litellm_params)
    serializer: Final = getattr(litellm_params, "model_dump", None) or getattr(litellm_params, "dict", None)
    if not callable(serializer):
        return MappingProxyType({})
    try:
        return _PARAMS.validate_python(serializer())
    except Exception:
        return MappingProxyType({})


def _prompt_cache_session_id(prompt_cache_key: object) -> str | None:
    if not isinstance(prompt_cache_key, str) or not prompt_cache_key:
        return None
    return (
        prompt_cache_key
        if _safe_header_value(prompt_cache_key.strip()) == prompt_cache_key
        else hashlib.sha256(prompt_cache_key.encode("utf-8", "surrogatepass")).hexdigest()
    )


def get_chatgpt_session_id(litellm_params: object) -> str | None:
    params: Final = _normalize_litellm_params(litellm_params)
    return (
        get_caller_litellm_session_id(params)
        or get_requested_session_id(params)
        or _prompt_cache_session_id(params.get("prompt_cache_key"))
        or next(
            (
                str(value)
                for key in ("litellm_session_id", "litellm_trace_id", "litellm_call_id")
                if (value := params.get(key))
            ),
            None,
        )
    )


def ensure_chatgpt_session_id(litellm_params: object) -> str:
    return get_chatgpt_session_id(litellm_params) or str(uuid4())
