from typing import TYPE_CHECKING
from litellm._providers import providers as _shared_providers

_lazy_providers = _shared_providers.bound(globals())
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from typing import Final, TypeAlias

import anyio
from pydantic import ConfigDict, Field

from litellm.litellm_core_utils.core_helpers import as_str_mapping

if TYPE_CHECKING:
    from litellm.llms.a2a.common_utils import unwrap_a2a_v1_envelope

from .models import ChatDraft, ChatEvent, ChatRecord, Message, Record, StoredTurn, TextPart, TurnRequest, TurnStatus
from .stores import ChatNotFound, ChatStore, TurnConflict, create_conversation, persist_turn, reserve_turn


class _WireRecord(Record):
    model_config = ConfigDict(frozen=True, extra="ignore")


class _Part(_WireRecord):
    text: str = ""


class _Content(_WireRecord):
    parts: tuple[_Part, ...] = ()

    def text(self) -> str:
        return "".join(part.text for part in self.parts)


class _Artifact(_Content):
    artifact_id: str | None = Field(default=None, alias="artifactId")


class _Status(_WireRecord):
    state: str = ""
    message: _Content | None = None


class _Update(_Content):
    kind: str = ""
    context_id: str | None = Field(default=None, alias="contextId")
    task_id: str | None = Field(default=None, alias="taskId")
    id: str | None = None
    status: _Status | None = None
    append: bool = False
    artifact: _Artifact | None = None
    artifacts: tuple[_Artifact, ...] = ()

    def content(self) -> tuple[_Content, ...]:
        status_message: Final = self.status.message if self.status is not None else None
        return tuple(part for part in (self, *self.artifacts, self.artifact, status_message) if part is not None)


def _parse_update(payload: object) -> tuple[tuple[str, ...], _Update]:
    mapping: Final = as_str_mapping(payload)
    envelope, body = _lazy_providers.unwrap_a2a_v1_envelope(mapping) if mapping is not None else ((), payload)
    return envelope, _Update.model_validate(body)


def _apply_content(
    content: _Content,
    *,
    append: bool,
    text: dict[str | int, str],  # mutable-ok: ordered accumulated stream content
) -> str:
    delta: Final = content.text()
    if not isinstance(content, _Artifact) or content.artifact_id is None:
        if delta:
            text[len(text)] = delta  # rebind-ok: record the next standalone text fragment in stream order
        return delta
    artifact_id: Final = content.artifact_id
    previous: Final = text.get(artifact_id, "")
    snapshot: Final = previous + delta if append else delta
    text[artifact_id] = snapshot  # rebind-ok: update the artifact in place
    if append:
        return delta
    return delta[len(previous) :] if delta.startswith(previous) else ""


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
        text_parts: Final[dict[str | int, str]] = {}  # mutable-ok: ordered accumulated stream content
        status: TurnStatus = "aborted"  # rebind-ok: finalized when streaming ends
        try:
            yield ChatEvent(type="start", id=assistant_id)
            yield ChatEvent(type="start-step")
            yield ChatEvent(type="text-start", id=assistant_id)
            updates: Final = self._stream(record.a2a_agent_id, message_id, text, context_id, task_id)
            async with aclosing(updates):
                async for payload in updates:
                    envelope, update = _parse_update(payload)
                    context_id = update.context_id or context_id
                    task_id = (
                        update.task_id
                        or (update.id if update.kind == "task" or envelope == ("task",) else None)
                        or task_id
                    )
                    if update.status is not None:
                        state = update.status.state.removeprefix("TASK_STATE_").lower().replace("_", "-")
                        if state in {"failed", "canceled", "rejected", "auth-required"}:
                            raise RuntimeError("A2A task did not complete")
                        if state == "completed":
                            task_id = None
                    for content in update.content():
                        delta = _apply_content(content, append=update.append, text=text_parts)
                        if delta:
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
                            parts=(TextPart(text="".join(text_parts.values())),)
                            if status == "complete" and text_parts
                            else (),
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


def __getattr__(name: str) -> object:
    return getattr(_lazy_providers, name)
