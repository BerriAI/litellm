from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

DEFAULT_CORVEIL_URL: Final = "https://corveil.io"
MAX_BUFFERED_CONVERSATIONS: Final = 5000
MAX_MODELS_PER_CONVERSATION: Final = 20
MAX_UPLOAD_ATTEMPTS: Final = 5


@dataclass(frozen=True, slots=True)
class CorveilSettings:
    """How the Corveil callback groups, filters and uploads conversations, read once from the environment."""

    api_key: str
    keys_by_email: Mapping[str, str]
    url: str = DEFAULT_CORVEIL_URL
    idle_seconds: int = 900
    min_user_turns: int = 2
    teams: frozenset[str] = frozenset()
    max_tool_result_chars: int = 2000
    max_upload_bytes: int = 8_000_000
    max_buffered_bytes: int = 100_000_000
    dry_run: bool = False


@dataclass(frozen=True, slots=True)
class LoggedRequest:
    """The parts of one request's standard logging payload that a conversation keeps."""

    conversation_id: str
    messages: tuple[object, ...]
    response_text: str
    started: float
    ended: float
    email: str
    key_alias: str
    team_id: str
    team_alias: str
    provider: str
    call_type: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost: float | None


@dataclass(frozen=True, slots=True)
class Conversation:
    """
    One buffered conversation, rebuilt on every request it receives.

    ``times`` holds one timestamp per entry of ``messages``. ``final`` is the latest answer, which no
    request has replayed yet, so it is not in ``messages``. ``cost`` stays ``None`` until some request
    reports a cost LiteLLM actually knows. ``size`` is about how many bytes it and its id hold, which the
    logger counts against ``CORVEIL_MAX_BUFFERED_BYTES``. ``continues`` is set when an earlier part of the
    same session was still uploading as this one started.
    """

    messages: tuple[object, ...]
    times: tuple[float, ...]
    final: str
    final_ts: float | None
    email: str
    key_alias: str
    team_alias: str
    provider: str
    call_type: str
    models: tuple[str, ...]
    calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost: float | None
    last_seen: float
    size: int = 0
    continues: bool = False


@dataclass(frozen=True, slots=True)
class PendingUpload:
    """
    A conversation whose upload has started, held until Corveil answers it.

    ``conversation`` never changes from here on, so every attempt sends the same turns under the same
    ``upload_id``. A 409 can then only mean that an earlier attempt already delivered these turns.
    """

    upload_id: str
    conversation_id: str
    conversation: Conversation
    attempts: int = 0
    retry_at: float = 0.0


@dataclass(frozen=True, slots=True)
class CorveilUpload:
    """One conversation's upload request, ready to send."""

    url: str
    params: Mapping[str, str]
    body: bytes
    headers: Mapping[str, str]
    turns: int
