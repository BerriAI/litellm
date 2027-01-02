"""Read the Corveil settings and build each conversation's upload."""

import gzip
import json
import os
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Final
from urllib.parse import quote

from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_logger
from litellm._version import version as litellm_version
from litellm.integrations.corveil.conversation import fields, role, user_turns
from litellm.secret_managers.main import get_secret_str
from litellm.types.integrations.corveil import DEFAULT_CORVEIL_URL, Conversation, CorveilSettings, CorveilUpload

_NO_KEYS: Final[Mapping[str, str]] = MappingProxyType({})
_FINISHED_STATUSES: Final = frozenset((200, 201))
_REFUSED_STATUSES: Final = frozenset((400, 401, 403, 404, 413))
_MIN_LINES_KEPT: Final = 4
_JSON_VALUE: Final = TypeAdapter(object)


def keys_by_email(raw: str) -> Mapping[str, str]:
    """
    Parse ``CORVEIL_KEYS_BY_EMAIL``.

    Anything but a JSON object of strings is ignored with a warning, so a typo in the setting never stops
    the proxy from loading the callback.
    """
    if not raw.strip():
        return _NO_KEYS
    try:
        parsed: Final = _JSON_VALUE.validate_json(raw)
    except ValidationError:
        verbose_logger.warning("corveil: CORVEIL_KEYS_BY_EMAIL is not valid JSON, ignoring it")
        return _NO_KEYS
    entries: Final = fields(parsed)
    if not isinstance(parsed, dict):
        verbose_logger.warning("corveil: CORVEIL_KEYS_BY_EMAIL must be a JSON object of email to key, ignoring it")
        return _NO_KEYS
    keys: Final = MappingProxyType(
        {email.strip().lower(): key.strip() for email, key in entries.items() if isinstance(key, str) and key.strip()}
    )
    if len(keys) != len(entries):
        verbose_logger.warning(
            "corveil: CORVEIL_KEYS_BY_EMAIL ignores %d entries that are not an email and a key",
            len(entries) - len(keys),
        )
    return keys


def user_agent() -> str:
    return f"litellm/{litellm_version}"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def corveil_settings_from_env() -> CorveilSettings:
    return CorveilSettings(
        api_key=(get_secret_str("CORVEIL_API_KEY") or "").strip(),
        keys_by_email=keys_by_email(os.getenv("CORVEIL_KEYS_BY_EMAIL", "")),
        url=(os.getenv("CORVEIL_URL") or DEFAULT_CORVEIL_URL).rstrip("/"),
        idle_seconds=_env_int("CORVEIL_SESSION_IDLE_SECONDS", 900),
        min_user_turns=_env_int("CORVEIL_MIN_USER_TURNS", 2),
        teams=frozenset(team.strip() for team in os.getenv("CORVEIL_TEAMS", "").split(",") if team.strip()),
        max_tool_result_chars=_env_int("CORVEIL_MAX_TOOL_RESULT_CHARS", 2000),
        max_upload_bytes=_env_int("CORVEIL_MAX_UPLOAD_BYTES", 8_000_000),
        max_buffered_bytes=_env_int("CORVEIL_MAX_BUFFERED_BYTES", 100_000_000),
        dry_run=os.getenv("CORVEIL_DRY_RUN", "") == "1",
    )


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _transcript_line(message: object, timestamp: float) -> str | None:
    message_role: Final = role(message)
    if message_role not in ("user", "assistant"):
        return None
    content: Final = fields(message).get("content")
    line: Final = {
        "type": message_role,
        "timestamp": _iso(timestamp),
        "message": {"role": message_role, "content": content},
    }
    return json.dumps(line, default=str)


def _transcript_lines(conversation: Conversation) -> tuple[str, ...]:
    """
    User and assistant turns, oldest first, then the latest answer. System prompts are left out.

    The messages were compacted when each request was recorded, so they are sent as stored.
    """
    turns: Final = (
        _transcript_line(message, timestamp) for message, timestamp in zip(conversation.messages, conversation.times)
    )
    kept: Final = tuple(line for line in turns if line is not None)
    if not conversation.final:
        return kept
    final: Final = {"role": "assistant", "content": [{"type": "text", "text": conversation.final}]}
    final_ts: Final = conversation.final_ts if conversation.final_ts is not None else conversation.last_seen
    final_line: Final = json.dumps({"type": "assistant", "timestamp": _iso(final_ts), "message": final})
    return (*kept, final_line)


def _usage_line(conversation: Conversation) -> str:
    """The conversation's usage as LiteLLM computed it. Corveil shows it as reported by LiteLLM and never bills it."""
    usage: Final = {
        "type": "litellm_usage",
        "prompt_tokens": conversation.prompt_tokens,
        "completion_tokens": conversation.completion_tokens,
        "total_tokens": conversation.total_tokens,
        "models": list(conversation.models),
        "requests": conversation.calls,
    }
    if conversation.cost is None:
        return json.dumps(usage)
    return json.dumps({**usage, "cost": round(conversation.cost, 10)})


def _fitted_body(usage_line: str, lines: Sequence[str], max_bytes: int) -> tuple[bytes, int, bool]:
    """
    The gzipped NDJSON body, with the oldest middle turns dropped until it fits.

    The usage record goes first so Corveil reads it even from a long transcript, and the opening turn is kept.
    Each pass keeps the opening turn and drops at least the oldest turn after it, so the loop ends once the body
    fits or no more than _MIN_LINES_KEPT turns are left.
    """
    kept: Sequence[str] = lines  # rebind-ok: loop state, each pass keeps a shorter cut of the turns
    truncated = False  # rebind-ok: loop state, set once the first cut is made
    while True:
        body = gzip.compress(("\n".join((usage_line, *kept)) + "\n").encode())
        if len(body) <= max_bytes or len(kept) <= _MIN_LINES_KEPT:
            return body, len(kept), truncated
        kept = (*kept[:1], *kept[max(2, len(kept) // 4) :])
        truncated = True


def _upload_key(conversation: Conversation, settings: CorveilSettings) -> str:
    return settings.keys_by_email.get(conversation.email, settings.api_key)


def worth_sending(conversation: Conversation, settings: CorveilSettings) -> bool:
    """
    Whether there is a key to send this conversation with, and it is long enough to send.

    A part that continues one already being sent is long enough at any length. A client that sends only its
    new message leaves a single turn in it, which would otherwise be lost.
    """
    if not _upload_key(conversation, settings) and not settings.dry_run:
        return False
    return conversation.continues or user_turns(conversation.messages) >= settings.min_user_turns


def build_upload(upload_id: str, conversation: Conversation, settings: CorveilSettings) -> CorveilUpload | None:
    """The upload for one conversation, or ``None`` when it is too short or has no key to send it with."""
    if not worth_sending(conversation, settings):
        return None
    key: Final = _upload_key(conversation, settings)
    lines: Final = _transcript_lines(conversation)
    body, turns, truncated = _fitted_body(_usage_line(conversation), lines, settings.max_upload_bytes)
    is_claude: Final = conversation.call_type == "anthropic_messages" or conversation.provider == "anthropic"
    who: Final = conversation.email or conversation.key_alias or "someone"
    team: Final = f" · {conversation.team_alias}" if conversation.team_alias else ""
    params: Final = {
        "harness": "claude" if is_claude else "unknown",
        "format": "ndjson",
        "event_count": str(turns + 1),
        "agent_kind": "litellm",
        "name": f"LiteLLM · {who}{team}",
    }
    return CorveilUpload(
        url=f"{settings.url}/api/crow-sessions/{quote('litellm-' + upload_id, safe='')}/artifacts",
        params=MappingProxyType({**params, "truncated": "true"} if truncated else params),
        body=body,
        headers=MappingProxyType(
            {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/x-ndjson",
                "User-Agent": user_agent(),
            }
        ),
        turns=turns,
    )


def upload_finished(upload_id: str, status: int, text: str, turns: int) -> bool:
    """Whether Corveil's answer ends this conversation's upload, so it should not be retried."""
    if status in _FINISHED_STATUSES:
        verbose_logger.info("corveil: sent conversation %s (%d turns)", upload_id, turns)
        return True
    if status == 409:
        verbose_logger.info("corveil: conversation %s was already sent", upload_id)
        return True
    if status in _REFUSED_STATUSES:
        verbose_logger.warning("corveil: Corveil refused conversation %s (%s): %s", upload_id, status, text[:200])
        return True
    verbose_logger.warning("corveil: Corveil answered %s for %s, will retry", status, upload_id)
    return False


def log_dry_run(upload_id: str, conversation: Conversation, upload: CorveilUpload) -> None:
    cost: Final = (
        "unknown" if conversation.cost is None else "$" + (f"{conversation.cost:.6f}".rstrip("0").rstrip(".") or "0")
    )
    verbose_logger.info(
        "corveil: dry run, would send conversation %s (LiteLLM user %s): %d turns, %d tokens, "
        "cost %s as LiteLLM reports it, %d bytes gzipped, %s",
        upload_id,
        conversation.email or "unknown",
        upload.turns,
        conversation.total_tokens,
        cost,
        len(upload.body),
        dict(upload.params),
    )
