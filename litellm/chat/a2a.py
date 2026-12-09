from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from typing import Final, TypeAlias

import anyio
from pydantic import ConfigDict, Field

from .models import ChatDraft, ChatEvent, ChatRecord, Message, Record, StoredTurn, TextPart, TurnRequest, TurnStatus
from .stores import ChatNotFound, ChatStore, TurnConflict, create_conversation, persist_turn, reserve_turn


class _WireRecord(Record):
    model_config = ConfigDict(frozen=True, extra="ignore")


class _Part(_WireRecord):
    text: str = ""


class _Content(_WireRecord):
    parts: tuple[_Part, ...] = ()


class _Status(_WireRecord):
    state: str = ""
    message: _Content | None = None


class _Update(_Content):
    kind: str = ""
    context_id: str | None = Field(default=None, alias="contextId")
    task_id: str | None = Field(default=None, alias="taskId")
    id: str | None = None
    status: _Status | None = None
    artifact: _Content | None = None
    artifacts: tuple[_Content, ...] = ()

    def text(self) -> str:
        status_message: Final = self.status.message if self.status is not None else None
        contents: Final = (self, *self.artifacts, self.artifact, status_message)
        groups: Final = (content.parts for content in contents if content is not None)
        return "".join("".join(part.text for part in group) for group in groups)


A2AStream: TypeAlias = Callable[[str, str, str, str | None, str | None], AsyncGenerator[object, None]]


class A2AChat:
    def __init__(self, *, store: ChatStore, stream: A2AStream) -> None:
        self._store = store
        self._stream = stream

    async def create(self, owner: str, draft: ChatDraft) -> ChatRecord:
        if draft.a2a_agent_id is None:
            raise ValueError("An A2A agent is required")
        return await create_conversation(self._store, owner, draft)

    async def history(self, owner: str, conversation_id: str) -> ChatRecord | None:
        record: Final = await self._store.load(owner, conversation_id)
        return record if record is not None and record.a2a_agent_id is not None else None

    async def stream_turn(
        self,
        *,
        owner: str,
        conversation_id: str,
        message_id: str,
        text: str,
        model: str | None = None,
    ) -> AsyncGenerator[ChatEvent, None]:
        if model is not None:
            raise TurnConflict("A2A conversations do not support model overrides")
        record: Final = await self.history(owner, conversation_id)
        if record is None or record.a2a_agent_id is None:
            raise ChatNotFound("A2A conversation not found")
        reservation: Final = await reserve_turn(
            self._store, owner, record, TurnRequest(message_id=message_id, text=text)
        )
        assistant_id: Final = f"assistant-{reservation.id}"
        context_id = record.a2a_context_id  # rebind-ok: agent may establish a context during the stream
        task_id = record.a2a_task_id  # rebind-ok: agent may establish or complete a task
        text_parts: Final[list[str]] = []  # mutable-ok: accumulated streaming text
        status: TurnStatus = "aborted"  # rebind-ok: finalized when streaming ends
        try:
            yield ChatEvent(type="start", id=assistant_id)
            yield ChatEvent(type="start-step")
            yield ChatEvent(type="text-start", id=assistant_id)
            updates: Final = self._stream(record.a2a_agent_id, message_id, text, context_id, task_id)
            async with aclosing(updates):
                async for payload in updates:
                    update = _Update.model_validate(payload)
                    context_id = update.context_id or context_id
                    task_id = update.task_id or (update.id if update.kind == "task" else None) or task_id
                    if update.status is not None:
                        if update.status.state in {"failed", "canceled", "rejected", "auth-required"}:
                            raise RuntimeError("A2A task did not complete")
                        if update.status.state == "completed":
                            task_id = None
                    delta = update.text()
                    if delta:
                        text_parts.append(delta)
                        yield ChatEvent(type="text-delta", id=assistant_id, delta=delta)
            status = "complete"  # rebind-ok: the remote stream ended successfully.
        except Exception:  # noqa: BLE001  # Do not disclose agent payloads after headers are sent.
            status = "failed"  # rebind-ok: the remote stream failed.
        finally:
            with anyio.CancelScope(shield=True):
                await persist_turn(
                    self._store,
                    owner,
                    conversation_id,
                    reservation=reservation,
                    turn=StoredTurn(
                        status=status,
                        assistant=Message(
                            id=assistant_id,
                            role="assistant",
                            parts=(TextPart(text="".join(text_parts)),) if status == "complete" and text_parts else (),
                            a2a_agent_id=record.a2a_agent_id,
                        ),
                        a2a_context_id=context_id,
                        a2a_task_id=task_id,
                    ),
                )
        if status == "failed":
            yield ChatEvent(type="error", delta="The A2A turn failed.")
            return
        yield ChatEvent(type="text-end", id=assistant_id)
        yield ChatEvent(type="finish-step")
        yield ChatEvent(type="finish", finish_reason="stop")
