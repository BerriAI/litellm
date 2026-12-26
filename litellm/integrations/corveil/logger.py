"""
Corveil logging integration.

Groups the requests of each conversation by the session id the caller gave, scoped to the key that sent them,
and uploads every conversation once to Corveil after it has been quiet for ``CORVEIL_SESSION_IDLE_SECONDS``.
A request that names no session is not sent. Requests still go straight to the providers, this only reads
a copy of each log after the response is sent.
"""

import asyncio
import atexit
import random
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime
from typing import Final

import httpx

from litellm._logging import verbose_logger
from litellm.integrations.corveil.conversation import (
    caller_conversation_id,
    conversation_after,
    fields,
    logged_request,
    owned_conversation_id,
)
from litellm.integrations.corveil.upload import (
    build_upload,
    corveil_settings_from_env,
    log_dry_run,
    upload_finished,
    user_agent,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # shared client factory has an untyped params dict
    httpxSpecialProvider,
)
from litellm.types.integrations.base_health_check import IntegrationHealthCheckStatus
from litellm.types.integrations.corveil import (
    MAX_BUFFERED_CONVERSATIONS,
    MAX_UPLOAD_ATTEMPTS,
    Conversation,
    CorveilSettings,
    CorveilUpload,
    LoggedRequest,
)

_UPLOAD_TIMEOUT_SECONDS: Final = 30
_HEALTH_CHECK_TIMEOUT_SECONDS: Final = 10
_SHUTDOWN_TIMEOUT_SECONDS: Final = 10
_REJECTED_KEY_STATUSES: Final = frozenset((401, 403))


def _shutdown_client() -> httpx.Client:
    return httpx.Client(timeout=_SHUTDOWN_TIMEOUT_SECONDS)


def _retry_delay(attempts: int) -> float:
    return min(600, 15 << attempts) + random.random() * 5


def _unhealthy(message: str) -> IntegrationHealthCheckStatus:
    return IntegrationHealthCheckStatus(status="unhealthy", error_message=message)


class CorveilLogger(CustomLogger):
    """Sends each conversation the proxy handles to Corveil, once it has gone quiet."""

    def __init__(
        self,
        settings: CorveilSettings | None = None,
        http_client: AsyncHTTPHandler | None = None,
        shutdown_client: Callable[[], httpx.Client] = _shutdown_client,
        clock: Callable[[], float] = time.time,
    ) -> None:
        super().__init__()
        self.given_settings: Final = settings
        self.settings: CorveilSettings = settings if settings is not None else corveil_settings_from_env()
        self.given_http_client: Final = http_client
        self.shutdown_client: Final = shutdown_client
        self.clock: Final = clock
        self.conversations: dict[str, Conversation] = {}  # mutable-ok: copying up to 5000 entries per request
        self.buffered_bytes: int = 0
        self._warned_unnamed: bool = False
        self._warned_full: bool = False
        self._flusher: asyncio.Task[None] | None = None
        self._flush_at_exit_registered: bool = False
        if not self.settings.api_key and not self.settings.keys_by_email and not self.settings.dry_run:
            verbose_logger.warning("corveil: CORVEIL_API_KEY is not set, nothing will be sent")
            return
        verbose_logger.info(
            "corveil: sending conversations to %s after %ss idle%s",
            self.settings.url,
            self.settings.idle_seconds,
            " (dry run)" if self.settings.dry_run else "",
        )

    @property
    def http_client(self) -> AsyncHTTPHandler:
        if self.given_http_client is not None:
            return self.given_http_client
        return get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)

    def refreshed_settings(self) -> CorveilSettings:
        """
        The settings as configured now.

        A key or url saved from the admin ui reaches the proxy's environment after this logger may
        already exist, so every flush reads them again instead of needing a restart.
        """
        if self.given_settings is None:
            self.settings = corveil_settings_from_env()
        return self.settings

    async def async_log_success_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime,
        end_time: datetime,
    ) -> None:
        try:
            self.record(fields(kwargs.get("standard_logging_object")), fields(kwargs.get("litellm_params")))
        except Exception:  # noqa: BLE001  # logging must never break the request path
            verbose_logger.exception("corveil: could not record a request")

    def record(self, payload: Mapping[str, object], litellm_params: Mapping[str, object]) -> None:
        """Add one request to its conversation, unless it names none or the buffer is full."""
        session_id: Final = caller_conversation_id(payload, litellm_params)
        if not session_id:
            self._warn_unnamed_once()
            return
        conversation_id: Final = owned_conversation_id(session_id, payload)
        now: Final = self.clock()
        request: Final = logged_request(payload, conversation_id, now, self.settings.max_tool_result_chars)
        if request is None or not self._team_included(request):
            return
        previous: Final = self.conversations.get(conversation_id)
        if previous is None and len(self.conversations) >= MAX_BUFFERED_CONVERSATIONS:
            self._warn_full_once()
            return
        conversation: Final = conversation_after(previous, request, now)
        grown: Final = conversation.size - (previous.size if previous is not None else 0)
        if self.buffered_bytes + grown > self.settings.max_buffered_bytes:
            self._warn_full_once()
            return
        self._ensure_flusher()
        self.conversations[conversation_id] = conversation
        self.buffered_bytes += grown

    def _warn_unnamed_once(self) -> None:
        if self._warned_unnamed:
            return
        self._warned_unnamed = True
        verbose_logger.warning(
            "corveil: requests that name no session are not sent to Corveil. Send an x-litellm-session-id "
            "header or litellm_session_id to group a conversation (Claude Code sends its own session id)"
        )

    def _warn_full_once(self) -> None:
        """Warn when the buffer first fills. It warns again only after uploads have made room."""
        if self._warned_full:
            return
        self._warned_full = True
        verbose_logger.warning(
            "corveil: buffer is full (%d conversations, %d bytes, limits %d and CORVEIL_MAX_BUFFERED_BYTES=%d), "
            "requests are not recorded until buffered conversations are sent",
            len(self.conversations),
            self.buffered_bytes,
            MAX_BUFFERED_CONVERSATIONS,
            self.settings.max_buffered_bytes,
        )

    def _team_included(self, request: LoggedRequest) -> bool:
        teams: Final = self.settings.teams
        return not teams or request.team_id in teams or request.team_alias in teams

    def _ensure_flusher(self) -> None:
        if not self._flush_at_exit_registered:
            # Registered on the first buffered request, so a logger built only to answer a health check
            # is not kept alive until exit.
            _ = atexit.register(self.flush_all_sync)
            self._flush_at_exit_registered = True
        if self._flusher is None or self._flusher.done():
            self._flusher = asyncio.get_running_loop().create_task(self._flush_loop())

    async def _flush_loop(self) -> None:
        interval: Final = max(5, min(60, self.settings.idle_seconds // 4))
        while True:
            await asyncio.sleep(interval)
            try:
                await self.flush_idle()
            except Exception:  # noqa: BLE001  # one bad flush must not stop every later upload
                verbose_logger.exception("corveil: flushing idle conversations failed")

    async def flush_idle(self) -> None:
        """Upload every conversation that has been quiet for the idle period and is not waiting to retry."""
        settings: Final = self.refreshed_settings()
        now: Final = self.clock()
        cutoff: Final = now - settings.idle_seconds
        due: Final = tuple(
            conversation_id
            for conversation_id, conversation in self.conversations.items()
            if conversation.last_seen < cutoff and conversation.retry_at <= now
        )
        for conversation_id in due:
            sent = self.conversations[conversation_id]
            retry = await self._send(conversation_id, sent, settings)
            self._settle(conversation_id, sent, retry)
        if self._warned_full and self._has_room(settings):
            self._warned_full = False

    def _settle(self, conversation_id: str, sent: Conversation, retry: Conversation | None) -> None:
        """
        Keep or drop a conversation once its upload is answered.

        The conversation stays buffered while it uploads, so a request for the same session that arrives meanwhile
        joins it instead of starting a conversation of its own. A conversation that grew that way is kept with
        everything it holds: retried on the schedule of the failed upload, or sent again once it goes quiet.
        """
        current: Final = self.conversations.get(conversation_id)
        if current is None:
            return
        if current is not sent:
            if retry is not None:
                self.conversations[conversation_id] = replace(current, attempts=retry.attempts, retry_at=retry.retry_at)
            return
        if retry is not None:
            self.conversations[conversation_id] = retry
            return
        del self.conversations[conversation_id]
        self.buffered_bytes -= sent.size

    def _has_room(self, settings: CorveilSettings) -> bool:
        return (
            len(self.conversations) < MAX_BUFFERED_CONVERSATIONS and self.buffered_bytes < settings.max_buffered_bytes
        )

    async def _send(
        self, conversation_id: str, conversation: Conversation, settings: CorveilSettings
    ) -> Conversation | None:
        """Upload one conversation. Returns the conversation to retry later, or ``None`` when it is done."""
        # Serializing and gzipping a long transcript takes a while, so it runs off the event loop.
        upload: Final = await asyncio.to_thread(build_upload, conversation_id, conversation, settings)
        if upload is None:
            return None
        attempted: Final = replace(conversation, attempts=conversation.attempts + 1)
        if settings.dry_run:
            log_dry_run(conversation_id, attempted, upload)
            return None
        if await self._post(conversation_id, upload) or attempted.attempts >= MAX_UPLOAD_ATTEMPTS:
            return None
        return replace(attempted, retry_at=self.clock() + _retry_delay(attempted.attempts))

    async def _post(self, conversation_id: str, upload: CorveilUpload) -> bool:
        try:
            response: Final = await self.http_client.post(
                upload.url,
                params=dict(upload.params),
                content=upload.body,
                headers=dict(upload.headers),
                timeout=_UPLOAD_TIMEOUT_SECONDS,
            )
        except httpx.HTTPStatusError as answered:
            return upload_finished(conversation_id, answered.response.status_code, answered.response.text, upload.turns)
        except Exception as error:  # noqa: BLE001  # a transport fault or timeout is worth another attempt
            verbose_logger.warning("corveil: upload of %s failed, %s", conversation_id, error)
            return False
        return upload_finished(conversation_id, response.status_code, response.text, upload.turns)

    async def async_health_check(self) -> IntegrationHealthCheckStatus:
        """Answer the admin ui's test button by asking Corveil whether it accepts the configured key."""
        settings: Final = self.refreshed_settings()
        if not settings.api_key:
            return _unhealthy("CORVEIL_API_KEY is not set")
        try:
            response: Final = await self.http_client.get(
                f"{settings.url}/api/auth/whoami",
                headers={"Authorization": f"Bearer {settings.api_key}", "User-Agent": user_agent()},
                timeout=_HEALTH_CHECK_TIMEOUT_SECONDS,
            )
        except Exception as error:  # noqa: BLE001  # an unreachable Corveil is the answer, not a server error
            return _unhealthy(f"could not reach Corveil at {settings.url}, {type(error).__name__}")
        if response.status_code == 200:
            return IntegrationHealthCheckStatus(status="healthy", error_message=None)
        if response.status_code in _REJECTED_KEY_STATUSES:
            return _unhealthy(f"Corveil at {settings.url} rejected CORVEIL_API_KEY ({response.status_code})")
        return _unhealthy(f"Corveil at {settings.url} answered {response.status_code}")

    def flush_all_sync(self) -> None:
        """On shutdown, send what is still buffered instead of dropping it."""
        if not self.conversations:
            return
        settings: Final = self.refreshed_settings()
        uploads: Final = tuple(
            (conversation_id, conversation, build_upload(conversation_id, conversation, settings))
            for conversation_id, conversation in self.conversations.items()
        )
        ready: Final = tuple((cid, conv, upload) for cid, conv, upload in uploads if upload is not None)
        if not ready:
            return
        if settings.dry_run:
            for conversation_id, conversation, upload in ready:
                log_dry_run(conversation_id, conversation, upload)
            return
        try:
            with self.shutdown_client() as client:
                for conversation_id, _conversation, upload in ready:
                    response = client.post(
                        upload.url, params=dict(upload.params), content=upload.body, headers=dict(upload.headers)
                    )
                    _ = upload_finished(conversation_id, response.status_code, response.text, upload.turns)
        except Exception as error:  # noqa: BLE001  # the process is exiting, so report and stop
            verbose_logger.warning("corveil: could not send buffered conversations at shutdown, %s", error)
