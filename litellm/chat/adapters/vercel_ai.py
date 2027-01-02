import json
import re
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

from pydantic import Field, ValidationError, field_validator

from ..backend import ChatBackend
from ..core import Chat
from ..mcp import MCPAuthorizationRequired
from ..models import (
    DEFAULT_CHAT_TITLE,
    ChatDraft,
    ChatEvent,
    ChatPatch,
    ChatRecord,
    Identifier,
    Message,
    ModelAttribution,
    Record,
    SourcePart,
    TextPart,
    ToolPart,
)
from ..stores import ChatMetadataUpdates, ChatNotFound, ConversationStore, TurnConflict
from ..tools import ChatToolset

if TYPE_CHECKING:
    from fastapi import APIRouter
    from fastapi.responses import StreamingResponse
    from starlette.types import Send

AISDKVersion: TypeAlias = Literal[5, 6]
_PRIVATE_CACHE_CONTROL: Final = "private, no-store"
_URL_SELECTOR: Final = re.compile(r"://|(?:^|/)\s*(?://|(?:https?|wss?|ftp|file|data):)", re.IGNORECASE)


def _metadata(model: ModelAttribution) -> Mapping[str, str | None]:
    return {"requestedModel": model.requested_model, "resolvedModel": model.resolved_model}


def _part(event: ChatEvent, version: AISDKVersion) -> Mapping[str, object]:
    kind: Final = event.type
    match kind:
        case "start":
            return {
                "type": kind,
                "messageId": event.id,
                **({"messageMetadata": _metadata(event.model)} if event.model is not None else {}),
            }
        case "finish":
            reason: Final = {
                "stop": "stop",
                "length": "length",
                "content_filter": "content-filter",
                "tool_calls": "tool-calls",
            }.get(event.finish_reason or "", "other")
            return {
                "type": kind,
                **({"finishReason": reason} if version == 6 else {}),
                **({"messageMetadata": _metadata(event.model)} if event.model is not None else {}),
            }
        case "text-start" | "text-end" | "reasoning-start" | "reasoning-end":
            return {"type": kind, "id": event.id}
        case "text-delta" | "reasoning-delta":
            return {"type": kind, "id": event.id, "delta": event.delta}
        case "tool-input-start" | "tool-input-available":
            return {
                "type": kind,
                "toolCallId": event.id,
                "toolName": event.tool_name,
                "dynamic": True,
                "providerExecuted": True,
                **(
                    {"providerMetadata": {"litellm": {"mcpServerId": event.mcp_server_id}}}
                    if event.mcp_server_id
                    else {}
                ),
                **({"input": {}} if kind == "tool-input-available" else {}),
            }
        case "tool-output-available":
            return {"type": kind, "toolCallId": event.id, "dynamic": True, "output": {"status": "complete"}}
        case "tool-output-error":
            return {"type": kind, "toolCallId": event.id, "dynamic": True, "errorText": "Tool execution failed"}
        case "source":
            return {"type": "source-document", "sourceId": event.id, "title": event.title, "mediaType": "text/plain"}
        case "error":
            return {"type": kind, "errorText": event.delta}
        case "start-step" | "finish-step" | "abort":
            return {"type": kind}


async def stream_ui_messages(
    events: AsyncGenerator[ChatEvent, None],
    *,
    version: AISDKVersion = 5,
) -> AsyncGenerator[str, None]:
    async with aclosing(events):
        async for event in events:
            yield f"data: {json.dumps(_part(event, version), ensure_ascii=True)}\n\n"
    yield "data: [DONE]\n\n"


def _ui_part(part: TextPart | SourcePart | ToolPart) -> Mapping[str, object]:
    if isinstance(part, TextPart):
        return {"type": part.type, "text": part.text, "state": "done"}
    if isinstance(part, SourcePart):
        return _part(ChatEvent(type="source", id=part.id, title=part.title), 5)
    return {
        "type": "dynamic-tool",
        "providerExecuted": True,
        "toolCallId": part.id,
        "toolName": part.name,
        **({"callProviderMetadata": {"litellm": {"mcpServerId": part.mcp_server_id}}} if part.mcp_server_id else {}),
        "input": {},
        **(
            {"state": "output-error", "errorText": "Tool execution failed"}
            if part.failed
            else {"state": "output-available", "output": {"status": "complete"}}
        ),
    }


def _ui_message(message: Message) -> Mapping[str, object]:
    return {
        "id": message.id,
        "role": message.role,
        "parts": [_ui_part(part) for part in message.parts],
        "metadata": {
            "status": message.status,
            **({"a2aAgentId": message.a2a_agent_id} if message.a2a_agent_id else {}),
            **(_metadata(message.model) if message.model is not None else {}),
        },
    }


class _NewChat(Record):
    title: Identifier = DEFAULT_CHAT_TITLE
    default_model: Identifier | None = None
    a2a_agent_id: Identifier | None = None


class _IncomingMessage(Record):
    id: Identifier
    role: Literal["user"]
    parts: tuple[Mapping[str, object], ...]
    metadata: object = None

    def user_text(self, max_message_chars: int) -> str:
        texts: Final = tuple(part.get("text") for part in self.parts if part.get("type") == "text")
        segments: Final = tuple(text for text in texts if isinstance(text, str))
        if sum(map(len, segments)) > max_message_chars:
            raise ValueError(f"User message exceeds {max_message_chars} characters")
        return "".join(segments)


class _Send(Record):
    id: Identifier
    model: Identifier | None = Field(default=None, description="Required for model-backed turns. Omit for A2A turns.")
    mcp_server_ids: tuple[Identifier, ...] | None = Field(default=None, max_length=16)
    message: _IncomingMessage | None = None
    messages: tuple[Mapping[str, object], ...] = ()
    trigger: Literal["submit-message", "regenerate-message"] = "submit-message"
    messageId: str | None = None

    @field_validator("messages", mode="before")
    @classmethod
    def _keep_latest_message(cls, value: object) -> object:
        if isinstance(value, list):
            return value[-1:]  # pyright: ignore[reportUnknownVariableType]  # Pydantic validates the retained item.
        return value

    def user_message(self) -> _IncomingMessage:
        if self.message is not None:
            return self.message
        return _IncomingMessage.model_validate(self.messages[-1] if self.messages else None)

    def prompt(self, max_message_chars: int) -> tuple[str, str]:
        if self.trigger != "submit-message":
            raise ValueError("Only new user messages are supported")
        message: Final = self.user_message()
        text: Final = message.user_text(max_message_chars)
        if not text.strip():
            raise ValueError("Expected a text message")
        return message.id, text


async def _chat_events(
    chat: ChatBackend,
    owner: str,
    chat_id: str,
    message_id: str,
    text: str,
    model: str | None,
    toolsets: tuple[ChatToolset, ...] = (),
) -> AsyncGenerator[ChatEvent, None]:
    turn: Final = (
        chat.stream_turn(
            owner=owner, conversation_id=chat_id, message_id=message_id, text=text, model=model, toolsets=toolsets
        )
        if toolsets and isinstance(chat, Chat)
        else chat.stream_turn(owner=owner, conversation_id=chat_id, message_id=message_id, text=text, model=model)
    )
    async with aclosing(turn):
        try:
            async for event in turn:
                yield event
        except (ChatNotFound, TurnConflict, MCPAuthorizationRequired) as exc:
            yield ChatEvent(type="error", delta=str(exc))
        except Exception:  # noqa: BLE001  # Do not disclose internal details after headers are sent.
            yield ChatEvent(type="error", delta="The chat turn failed.")


def _response(stream: AsyncGenerator[str, None]) -> "StreamingResponse":
    from fastapi.responses import StreamingResponse

    class ChatStreamResponse(StreamingResponse):
        async def stream_response(self, send: "Send") -> None:
            async with aclosing(stream):
                await super().stream_response(send)

    return ChatStreamResponse(
        stream,
        media_type="text/event-stream",
        headers={
            "x-vercel-ai-ui-message-stream": "v1",
            "Cache-Control": _PRIVATE_CACHE_CONTROL,
            "X-Accel-Buffering": "no",
        },
    )


async def _check_model(owner: str, model: str, authorize_model: Callable[[str, str], Awaitable[object]]) -> None:
    from fastapi import HTTPException

    if _URL_SELECTOR.search(model):
        raise HTTPException(422, "Expected a model selector, not a URL")
    if await authorize_model(owner, model) is not None:
        raise HTTPException(403, "Model denied")


def _checked_principal(principal: Callable[..., object]) -> Callable[..., Awaitable[str]]:
    from fastapi import Depends, HTTPException

    dependency: Final = Depends(principal)  # pyright: ignore[reportAny]  # FastAPI types dependency markers as Any.

    async def require_owner(owner: Annotated[object, dependency]) -> str:
        if not isinstance(owner, str) or not owner.strip():
            raise HTTPException(401, "Authentication required")
        return owner

    return require_owner


@dataclass(frozen=True, slots=True)
class ChatRouterBackend:
    store: ConversationStore
    chat: ChatBackend
    authorize_model: Callable[[str, str], Awaitable[None]]
    default_model: str | None = None
    a2a_chat: ChatBackend | None = None
    authorize_a2a: Callable[[str], Awaitable[None]] | None = None
    resolve_mcp: Callable[[tuple[str, ...]], Awaitable[tuple[ChatToolset, ...]]] | None = None

    async def create(self, body: _NewChat, owner: str) -> ChatRecord:
        from fastapi import HTTPException

        if body.a2a_agent_id is not None:
            if body.default_model is not None or self.a2a_chat is None or self.authorize_a2a is None:
                raise HTTPException(422, "Choose a supported A2A agent without a model")
            await self.authorize_a2a(body.a2a_agent_id)
            return await self.a2a_chat.create(owner, ChatDraft(title=body.title, a2a_agent_id=body.a2a_agent_id))
        model: Final = body.default_model or self.default_model
        if model is None:
            raise HTTPException(422, "Choose a model")
        await _check_model(owner, model, self.authorize_model)
        return await self.chat.create(owner, ChatDraft(title=body.title, default_model=model))

    async def resolve(self, owner: str, record: ChatRecord, model: str | None) -> tuple[ChatBackend, str | None]:
        from fastapi import HTTPException

        if record.a2a_agent_id is not None:
            if model is not None:
                raise HTTPException(422, "A2A conversations do not support model overrides")
            if self.a2a_chat is None or self.authorize_a2a is None:
                raise HTTPException(403, "A2A agent unavailable")
            await self.authorize_a2a(record.a2a_agent_id)
            return self.a2a_chat, None
        if model is None:
            raise HTTPException(422, "Model-backed turns require a model")
        await _check_model(owner, model, self.authorize_model)
        return self.chat, model


def _legacy_backend(
    chat: Chat | None, authorize_model: Callable[[str, str], Awaitable[None]] | None
) -> ChatRouterBackend:
    if chat is None or authorize_model is None:
        raise RuntimeError("A chat backend is required")
    if not isinstance(chat.store, ConversationStore):
        raise TypeError("The chat router requires conversation management")
    return ChatRouterBackend(chat.store, chat, authorize_model, chat.default_model)


async def _owned_chat(store: ConversationStore, owner: str, chat_id: str) -> ChatRecord:
    from fastapi import HTTPException

    record: Final = await store.load(owner, chat_id)
    if record is None:
        raise HTTPException(404, "Conversation not found")
    return record


def _check_mcp_selection(runtime: ChatRouterBackend, record: ChatRecord, body: _Send) -> None:
    from fastapi import HTTPException

    if "mcp_server_ids" in body.model_fields_set and (record.a2a_agent_id is not None or runtime.resolve_mcp is None):
        raise HTTPException(422, "MCP server selection is not supported for this conversation")


def create_chat_router(
    *,
    chat: Chat | None = None,
    principal: Callable[..., object],
    authorize_model: Callable[[str, str], Awaitable[None]] | None = None,
    backend: Callable[..., ChatRouterBackend] | None = None,
    version: AISDKVersion = 5,
    max_message_chars: int = 32_768,
) -> "APIRouter":
    """Mount the chat endpoints with a character limit on the submitted user message.

    In `authorize_model`, allow exact selectors, not prefixes: routing uses the full model string.
    Return None to allow an exact selector and raise to deny it. Any other return value is denied.

    Send `model` on every model-backed turn, even when using the saved default. Omit it for A2A turns.

    Set a request byte limit at ASGI or ingress to reject oversized bodies before FastAPI buffers them.
    """
    from fastapi import APIRouter, Depends, HTTPException, Query
    from fastapi.responses import Response, StreamingResponse

    router: Final = APIRouter(strict_content_type=True)
    owner_dependency: Final = Depends(_checked_principal(principal))  # pyright: ignore[reportAny]  # FastAPI types dependency markers as Any.

    def resources() -> ChatRouterBackend:
        return _legacy_backend(chat, authorize_model)

    resources_dependency: Final = Depends(backend or resources)  # pyright: ignore[reportAny]  # FastAPI dependency marker.

    async def create(
        body: _NewChat,
        owner: Annotated[str, owner_dependency],
        runtime: Annotated[ChatRouterBackend, resources_dependency],
    ) -> Mapping[str, object]:
        """Create a conversation bound to a model or A2A agent."""
        return (await runtime.create(body, owner)).model_dump(exclude={"messages"})

    async def list_chats(
        owner: Annotated[str, owner_dependency],
        runtime: Annotated[ChatRouterBackend, resources_dependency],
        response: Response,
        cursor: str | None = None,
        limit: int = Query(50, ge=1, le=100),
    ) -> Mapping[str, object]:
        response.headers["Cache-Control"] = _PRIVATE_CACHE_CONTROL  # rebind-ok: FastAPI response headers.
        return (await runtime.store.list_chats(owner, cursor=cursor, limit=limit)).model_dump()

    async def get(
        chat_id: str,
        owner: Annotated[str, owner_dependency],
        runtime: Annotated[ChatRouterBackend, resources_dependency],
        response: Response,
    ) -> Mapping[str, object]:
        record: Final = await _owned_chat(runtime.store, owner, chat_id)
        response.headers["Cache-Control"] = _PRIVATE_CACHE_CONTROL  # rebind-ok: FastAPI response headers.
        return {**record.model_dump(exclude={"messages"}), "messages": [_ui_message(msg) for msg in record.messages]}

    async def patch(
        chat_id: str,
        body: ChatPatch,
        owner: Annotated[str, owner_dependency],
        runtime: Annotated[ChatRouterBackend, resources_dependency],
    ) -> Mapping[str, object]:
        if body.default_model is not None:
            await _check_model(owner, body.default_model, runtime.authorize_model)
        store: Final = runtime.store
        update: Final = store.update_chat_metadata if isinstance(store, ChatMetadataUpdates) else store.update_chat
        try:
            record: Final = await update(owner, chat_id, body)
        except ChatNotFound as exc:
            raise HTTPException(404, "Conversation not found") from exc
        except TurnConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        return record.model_dump(exclude={"messages"})

    async def delete(
        chat_id: str,
        owner: Annotated[str, owner_dependency],
        runtime: Annotated[ChatRouterBackend, resources_dependency],
    ) -> Response:
        try:
            await runtime.store.delete_chat(owner, chat_id)
        except ChatNotFound as exc:
            raise HTTPException(404, "Conversation not found") from exc
        except TurnConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        return Response(status_code=204)

    async def send(
        body: _Send,
        owner: Annotated[str, owner_dependency],
        runtime: Annotated[ChatRouterBackend, resources_dependency],
    ) -> StreamingResponse:
        """Stream a turn using the Vercel AI SDK data stream protocol."""
        try:
            message_id, text = body.prompt(max_message_chars)
        except ValidationError as exc:
            raise HTTPException(422, "Expected a user message") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        record: Final = await _owned_chat(runtime.store, owner, body.id)
        _check_mcp_selection(runtime, record, body)
        selected_backend, model = await runtime.resolve(owner, record, body.model)
        toolsets: Final = (
            await runtime.resolve_mcp(tuple(dict.fromkeys(body.mcp_server_ids)))
            if body.mcp_server_ids and runtime.resolve_mcp is not None
            else ()
        )
        return _response(
            stream_ui_messages(
                _chat_events(selected_backend, owner, body.id, message_id, text, model, toolsets), version=version
            )
        )

    router.add_api_route("/conversations", create, methods=["POST"], status_code=201)
    router.add_api_route("/conversations", list_chats, methods=["GET"])
    router.add_api_route("/conversations/{chat_id}", get, methods=["GET"])
    router.add_api_route("/conversations/{chat_id}", patch, methods=["PATCH"])
    router.add_api_route(
        "/conversations/{chat_id}", delete, methods=["DELETE"], status_code=204, response_class=Response
    )
    router.add_api_route(
        "/vercel-ai/chat",
        send,
        methods=["POST"],
        response_model=None,
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
    )
    return router
