from __future__ import annotations

import asyncio
import html
from collections.abc import Awaitable
from contextvars import Context
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_proxy_logger
from litellm.types.integrations.slack_alerting import AgentChangeEvent

if TYPE_CHECKING:
    from .slack_alerting import SlackAlerting


def _quoted(value: str) -> str:
    """User text as inline code, where Slack makes no mention or link out of it."""
    one_line: Final = " ".join(value.split()).replace("`", "'")
    return f"`{html.escape(one_line, quote=False)}`"


class ChangeAlerts:
    """Sends change alerts in the background, so that the change being reported never waits for a receiver."""

    CAPACITY: Final = 256

    def __init__(self, sender: SlackAlerting, *, answer_seconds: float = 5) -> None:
        self._sender: Final = sender
        self._answer_seconds: Final = answer_seconds
        self._queue: Final[asyncio.Queue[AgentChangeEvent]] = asyncio.Queue(maxsize=self.CAPACITY)
        self._worker: asyncio.Task[None] | None = None

    def enqueue(self, event: AgentChangeEvent) -> None:
        if not self._is_on(event):
            return
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            verbose_proxy_logger.warning("Dropping agent change alert: queue full")
            return
        if self._worker is None or self._worker.done():
            self._worker = Context().run(asyncio.create_task, self._drain())

    def _is_on(self, event: AgentChangeEvent) -> bool:
        return bool(self._sender.alerting) and event.event in self._sender.selected_alert_types()

    async def _drain(self) -> None:
        while not self._queue.empty():
            await self._deliver(self._queue.get_nowait())

    async def _deliver(self, event: AgentChangeEvent) -> None:
        if not self._is_on(event):  # it may have been turned off while the event waited
            return
        sender: Final = self._sender
        chat: Final = sender.send_alert(
            message=(
                f"Agent change request {event.proposal_id}: {event.status}\n"
                f"Agent: {_quoted(event.agent_name)}\nBy: {_quoted(event.actor)}"
            ),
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
