from __future__ import annotations

import asyncio
from contextvars import Context
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_proxy_logger
from litellm.types.integrations.slack_alerting import AgentChangeEvent

if TYPE_CHECKING:
    from .slack_alerting import SlackAlerting


class ChangeAlerts:
    CAPACITY: Final = 256

    def __init__(self, sender: SlackAlerting) -> None:
        self._sender: Final = sender
        self._queue: Final[asyncio.Queue[AgentChangeEvent]] = asyncio.Queue(maxsize=self.CAPACITY)
        self._worker: asyncio.Task[None] | None = None

    def enqueue(self, event: AgentChangeEvent) -> None:
        if not self._sender.alerting or event.event not in self._sender.alert_types:
            return
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            verbose_proxy_logger.warning("Dropping agent change alert: queue full")
            return
        if self._worker is None or self._worker.done():
            self._worker = Context().run(asyncio.create_task, self._drain())
            self._worker.add_done_callback(self._stopped, context=Context())

    def _stopped(self, worker: asyncio.Task[None]) -> None:
        if self._worker is not worker:
            return
        self._worker = None
        if worker.cancelled():
            while not self._queue.empty():
                self._queue.get_nowait()
                self._queue.task_done()

    async def join(self) -> None:
        await self._queue.join()

    async def _drain(self) -> None:
        while not self._queue.empty():
            event = self._queue.get_nowait()
            try:
                await asyncio.wait_for(self._deliver(event), timeout=5)
            except Exception as exc:  # noqa: BLE001  # never block later alerts on a receiver
                verbose_proxy_logger.warning("Agent change delivery failed: %s", type(exc).__name__)
            finally:
                self._queue.task_done()

    async def _deliver(self, event: AgentChangeEvent) -> None:
        sender: Final = self._sender
        chat: Final = sender.send_alert(
            message=f"Agent change request {event.proposal_id}: {event.status}",
            level="Low",
            alert_type=event.event,
            alerting_metadata={},
            request_model=str(event.proposal_id),  # a digest merges alerts that share a model
        )
        if "webhook" not in (sender.alerting or ()):
            await chat
            return
        results: Final = await asyncio.gather(chat, sender.send_webhook_alert(event), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                verbose_proxy_logger.warning("Agent change delivery failed: %s", type(result).__name__)
