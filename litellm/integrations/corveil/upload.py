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
from litellm.integrations.corveil.conversation import fields, objects, role, user_turns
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
        dry_run=os.getenv("CORVEIL_DRY_RUN", "") == "1",
    )


def _trimmed_block(block: object, max_chars: int) -> object:
    """Cut long tool output, which bloats the upload, and replace images with a placeholder."""
    block_fields: Final = fields(block)
    kind: Final = block_fields.get("type")
    if kind == "image":
        return {"type": "text", "text": "[image]"}
    if kind != "tool_result":
        return block
    inner: Final = block_fields.get("content")
    text: Final = inner if isinstance(inner, str) else json.dumps(inner, default=str)
    if len(text) <= max_chars:
        return block
    return {**block_fields, "content": text[:max_chars] + f"\n[cut {len(text) - max_chars} chars]"}


def _trimmed_content(content: object, max_chars: int) -> object:
    blocks: Final = objects(content)
    if not isinstance(content, list):
        return content
    return [_trimmed_block(block, max_chars) for block in blocks]


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _transcript_line(message: object, timestamp: float, max_chars: int) -> str | None:
    message_role: Final = role(message)
    if message_role not in ("user", "assistant"):
        return None
    content: Final = _trimmed_content(fields(message).get("content"), max_chars)
    line: Final = {
        "type": message_role,
        "timestamp": _iso(timestamp),
        "message": {"role": message_role, "content": content},
    }
    return json.dumps(line, default=str)


def _transcript_lines(conversation: Conversation, max_chars: int) -> tuple[str, ...]:
    """User and assistant turns, oldest first, then the latest answer. System prompts are left out."""
    turns: Final = (
        _transcript_line(message, timestamp, max_chars)
        for message, timestamp in zip(conversation.messages, conversation.times)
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


def _fitted_body(
    usage_line: str, lines: Sequence[str], max_bytes: int, truncated: bool = False
) -> tuple[bytes, int, bool]:
    """
    The gzipped NDJSON body, with the oldest middle turns dropped until it fits.

    The usage record goes first so Corveil reads it even from a long transcript, and the opening turn is kept.
    """
    body: Final = gzip.compress(("\n".join((usage_line, *lines)) + "\n").encode())
    if len(body) <= max_bytes or len(lines) <= _MIN_LINES_KEPT:
        return body, len(lines), truncated
    shorter: Final = (*lines[:1], *lines[max(2, len(lines) // 4) :])
    return _fitted_body(usage_line, shorter, max_bytes, truncated=True)


def build_upload(conversation_id: str, conversation: Conversation, settings: CorveilSettings) -> CorveilUpload | None:
    """The upload for one conversation, or ``None`` when it is too short or has no key to send it with."""
    key: Final = settings.keys_by_email.get(conversation.email, settings.api_key)
    if not key and not settings.dry_run:
        return None
    if user_turns(conversation.messages) < settings.min_user_turns:
        return None
    lines: Final = _transcript_lines(conversation, settings.max_tool_result_chars)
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
        url=f"{settings.url}/api/crow-sessions/{quote('litellm-' + conversation_id, safe='')}/artifacts",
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


def upload_finished(conversation_id: str, status: int, text: str, turns: int) -> bool:
    """Whether Corveil's answer ends this conversation's upload, so it should not be retried."""
    if status in _FINISHED_STATUSES:
        verbose_logger.info("corveil: sent conversation %s (%d turns)", conversation_id, turns)
        return True
    if status == 409:
        verbose_logger.info("corveil: conversation %s was already sent", conversation_id)
        return True
    if status in _REFUSED_STATUSES:
        verbose_logger.warning("corveil: Corveil refused conversation %s (%s): %s", conversation_id, status, text[:200])
        return True
    verbose_logger.warning("corveil: Corveil answered %s for %s, will retry", status, conversation_id)
    return False


def log_dry_run(conversation_id: str, conversation: Conversation, upload: CorveilUpload) -> None:
    cost: Final = (
        "unknown" if conversation.cost is None else "$" + (f"{conversation.cost:.6f}".rstrip("0").rstrip(".") or "0")
    )
    verbose_logger.info(
        "corveil: dry run, would send conversation %s (LiteLLM user %s): %d turns, %d tokens, "
        "cost %s as LiteLLM reports it, %d bytes gzipped, %s",
        conversation_id,
        conversation.email or "unknown",
        upload.turns,
        conversation.total_tokens,
        cost,
        len(upload.body),
        dict(upload.params),
    )
