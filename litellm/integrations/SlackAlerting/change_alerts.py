from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from contextvars import Context
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_proxy_logger
from litellm.types.integrations.slack_alerting import AgentChangeEvent

if TYPE_CHECKING:
    from .slack_alerting import SlackAlerting


class ChangeAlerts:
    CAPACITY: Final = 256

    def __init__(self, sender: SlackAlerting, *, answer_seconds: float = 5) -> None:
        self._sender: Final = sender
        self._answer_seconds: Final = answer_seconds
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

    async def _drain(self) -> None:
        while not self._queue.empty():
            await self._deliver(self._queue.get_nowait())

    async def _deliver(self, event: AgentChangeEvent) -> None:
        sender: Final = self._sender
        chat: Final = sender.send_alert(
            message=f"Agent change request {event.proposal_id}: {event.status}",
            level="Low",
            alert_type=event.event,
            alerting_metadata={},
            request_model=str(event.proposal_id),  # a digest merges alerts that share a model
        )
        webhook: Final = (sender.send_webhook_alert(event),) if "webhook" in (sender.alerting or ()) else ()
        # A slow receiver must not hold up later alerts. Slack gets whole batches, so one that is under way may finish.
        deliveries: Final[tuple[Awaitable[object], ...]] = (asyncio.shield(chat), *webhook)
        answers: Final = (asyncio.wait_for(delivery, timeout=self._answer_seconds) for delivery in deliveries)
        for result in await asyncio.gather(*answers, return_exceptions=True):
            if isinstance(result, BaseException):
                verbose_proxy_logger.warning("Agent change delivery failed: %s", type(result).__name__)
