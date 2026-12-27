"""
Corveil logging integration.

Groups the requests of each conversation by the session id the caller gave, scoped to the key that sent them,
and uploads every conversation to Corveil after it has been quiet for ``CORVEIL_SESSION_IDLE_SECONDS``. A
session that continues after that is uploaded again as a new part, under an id of its own, because Corveil
keeps one transcript per id. A request that names no session is not sent. Requests still go straight to the
providers, this only reads a copy of each log after the response is sent.
"""

import asyncio
import atexit
import random
import time
import uuid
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
    worth_sending,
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
    PendingUpload,
)

_UPLOAD_TIMEOUT_SECONDS: Final = 30
_HEALTH_CHECK_TIMEOUT_SECONDS: Final = 10
_SHUTDOWN_TIMEOUT_SECONDS: Final = 10
_REJECTED_KEY_STATUSES: Final = frozenset((401, 403))


def _shutdown_client() -> httpx.Client:
    return httpx.Client(timeout=_SHUTDOWN_TIMEOUT_SECONDS)


def _retry_delay(attempts: int) -> float:
    return min(600, 15 << attempts) + random.random() * 5


def _new_upload_id(conversation_id: str) -> str:
    """
    An id for one part of a session, different for every part.

    It is random rather than taken from the part's start time, because two workers can start their parts of
    one session at the same moment.
    """
    return f"{conversation_id}-{uuid.uuid4().hex[:12]}"


def _unhealthy(message: str) -> IntegrationHealthCheckStatus:
    return IntegrationHealthCheckStatus(status="unhealthy", error_message=message)


def _unexpected_answer(settings: CorveilSettings, status: int | str) -> str:
    if isinstance(status, str):
        return f"could not reach Corveil at {settings.url}, {status}"
    return f"Corveil at {settings.url} answered {status}"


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
        self.pending: dict[str, PendingUpload] = {}  # mutable-ok: uploads in flight or waiting to retry, by upload id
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
        if previous is None and self._buffered_conversations() >= MAX_BUFFERED_CONVERSATIONS:
            self._warn_full_once()
            return
        continues: Final = previous is None and any(
            pending.conversation_id == conversation_id for pending in self.pending.values()
        )
        conversation: Final = conversation_after(previous, request, now, continues)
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
            self._buffered_conversations(),
            self.buffered_bytes,
            MAX_BUFFERED_CONVERSATIONS,
            self.settings.max_buffered_bytes,
        )

    def _buffered_conversations(self) -> int:
        return len(self.conversations) + len(self.pending)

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
        """Retry the uploads that are due, then upload every conversation that has been quiet for the idle period."""
        settings: Final = self.refreshed_settings()
        now: Final = self.clock()
        retries: Final = tuple(upload_id for upload_id, pending in self.pending.items() if pending.retry_at <= now)
        quiet: Final = tuple(
            conversation_id
            for conversation_id, conversation in self.conversations.items()
            if self._is_quiet(conversation, settings)
        )
        for upload_id in retries:
            await self._send(upload_id, settings)
        for conversation_id in quiet:
            # The uploads before this one took time, so the conversation may have become active again.
            if not self._is_quiet(self.conversations[conversation_id], settings):
                continue
            new_upload = self._sealed(conversation_id, settings)
            if new_upload is not None:
                await self._send(new_upload, settings)
        if self._warned_full and self._has_room(settings):
            self._warned_full = False

    def _is_quiet(self, conversation: Conversation, settings: CorveilSettings) -> bool:
        return conversation.last_seen < self.clock() - settings.idle_seconds

    def _sealed(self, conversation_id: str, settings: CorveilSettings) -> str | None:
        """
        Close a conversation for upload and return its upload id, or drop it when it is not worth sending.

        What an upload holds is fixed here, along with its id. A request for the same session that arrives while
        it is sent or waits to retry starts the session's next part. No turn is then lost to a 409, and no
        request's tokens and cost are sent under two ids.
        """
        conversation: Final = self.conversations.pop(conversation_id)
        if not worth_sending(conversation, settings):
            self.buffered_bytes -= conversation.size
            return None
        upload_id: Final = _new_upload_id(conversation_id)
        self.pending[upload_id] = PendingUpload(upload_id, conversation_id, conversation)
        return upload_id

    def _has_room(self, settings: CorveilSettings) -> bool:
        return (
            self._buffered_conversations() < MAX_BUFFERED_CONVERSATIONS
            and self.buffered_bytes < settings.max_buffered_bytes
        )

    async def _send(self, upload_id: str, settings: CorveilSettings) -> None:
        """Make one attempt at an upload, then forget it when it is done or keep it to retry later."""
        pending: Final = self.pending[upload_id]
        attempts: Final = pending.attempts + 1
        if await self._attempted(pending, settings) or attempts >= MAX_UPLOAD_ATTEMPTS:
            del self.pending[upload_id]
            self.buffered_bytes -= pending.conversation.size
            return
        self.pending[upload_id] = replace(pending, attempts=attempts, retry_at=self.clock() + _retry_delay(attempts))

    async def _attempted(self, pending: PendingUpload, settings: CorveilSettings) -> bool:
        """Try one upload. Returns whether it is done, so it should not be retried."""
        # Serializing and gzipping a long transcript takes a while, so it runs off the event loop.
        upload: Final = await asyncio.to_thread(build_upload, pending.upload_id, pending.conversation, settings)
        if upload is None:
            return True
        if settings.dry_run:
            log_dry_run(pending.upload_id, pending.conversation, upload)
            return True
        return await self._post(pending.upload_id, upload)

    async def _post(self, upload_id: str, upload: CorveilUpload) -> bool:
        try:
            response: Final = await self.http_client.post(
                upload.url,
                params=dict(upload.params),
                content=upload.body,
                headers=dict(upload.headers),
                timeout=_UPLOAD_TIMEOUT_SECONDS,
            )
        except httpx.HTTPStatusError as answered:
            return upload_finished(upload_id, answered.response.status_code, answered.response.text, upload.turns)
        except Exception as error:  # noqa: BLE001  # a transport fault or timeout is worth another attempt
            verbose_logger.warning("corveil: upload of %s failed, %s", upload_id, error)
            return False
        return upload_finished(upload_id, response.status_code, response.text, upload.turns)

    async def async_health_check(self) -> IntegrationHealthCheckStatus:
        """
        Answer the admin ui's test button by asking Corveil whether it accepts the configured key.

        It lists models, because that is a read both kinds of Corveil key may do. A gateway-only key can upload
        conversations, but Corveil's own API answers it 401.
        """
        settings: Final = self.refreshed_settings()
        if not settings.api_key:
            return await self._health_without_a_shared_key(settings)
        status: Final = await self._status_of(
            f"{settings.url}/v1/models", {"Authorization": f"Bearer {settings.api_key}"}
        )
        if status == 200:
            return IntegrationHealthCheckStatus(status="healthy", error_message=None)
        if status in _REJECTED_KEY_STATUSES:
            return _unhealthy(f"Corveil at {settings.url} rejected CORVEIL_API_KEY ({status})")
        return _unhealthy(_unexpected_answer(settings, status))

    async def _health_without_a_shared_key(self, settings: CorveilSettings) -> IntegrationHealthCheckStatus:
        """
        Per-email keys alone are a setup that works, so it is healthy when Corveil can be reached.

        The keys themselves are not tried, since one person's key says nothing about the others, and the message
        says so.
        """
        if not settings.keys_by_email:
            return _unhealthy("CORVEIL_API_KEY is not set")
        status: Final = await self._status_of(f"{settings.url}/health", {})
        if status != 200:
            return _unhealthy(_unexpected_answer(settings, status))
        return IntegrationHealthCheckStatus(
            status="healthy",
            error_message=(
                f"Corveil at {settings.url} is reachable. Only per-email keys are configured "
                "(CORVEIL_KEYS_BY_EMAIL), and they are not checked"
            ),
        )

    async def _status_of(self, url: str, headers: Mapping[str, str]) -> int | str:
        """The status Corveil answers a GET with, or the name of the error when it cannot be reached."""
        try:
            response: Final = await self.http_client.get(
                url, headers={**headers, "User-Agent": user_agent()}, timeout=_HEALTH_CHECK_TIMEOUT_SECONDS
            )
        except Exception as error:  # noqa: BLE001  # an unreachable Corveil is the answer, not a server error
            return type(error).__name__
        return response.status_code

    def flush_all_sync(self) -> None:
        """On shutdown, send what is still buffered instead of dropping it, retries under the id they already have."""
        if not self.conversations and not self.pending:
            return
        settings: Final = self.refreshed_settings()
        for conversation_id in tuple(self.conversations):
            _ = self._sealed(conversation_id, settings)
        uploads: Final = tuple(
            (pending, build_upload(pending.upload_id, pending.conversation, settings))
            for pending in self.pending.values()
        )
        ready: Final = tuple((pending, upload) for pending, upload in uploads if upload is not None)
        if not ready:
            return
        if settings.dry_run:
            for pending, upload in ready:
                log_dry_run(pending.upload_id, pending.conversation, upload)
            return
        try:
            with self.shutdown_client() as client:
                for pending, upload in ready:
                    response = client.post(
                        upload.url, params=dict(upload.params), content=upload.body, headers=dict(upload.headers)
                    )
                    _ = upload_finished(pending.upload_id, response.status_code, response.text, upload.turns)
        except Exception as error:  # noqa: BLE001  # the process is exiting, so report and stop
            verbose_logger.warning("corveil: could not send buffered conversations at shutdown, %s", error)
