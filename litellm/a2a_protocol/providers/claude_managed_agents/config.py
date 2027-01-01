from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from contextlib import aclosing, asynccontextmanager
from itertools import count
from typing import Final, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError

from litellm.a2a_protocol.litellm_completion_bridge.transformation import (
    A2ACompletionBridgeTransformation,
    A2AStreamingContext,
)
from litellm.a2a_protocol.providers.base import BaseA2AProviderConfig
from litellm.a2a_protocol.providers.claude_managed_agents.client import BedrockSessions, ManagedAgentError, Registration
from litellm.a2a_protocol.providers.claude_managed_agents.handler import Started, TurnStore, run_turn
from litellm.a2a_protocol.utils import A2ARequestUtils, get_session_id_from_a2a_params
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping


class GatewayParams(dict[str, object]):
    def __init__(
        self,
        params: Mapping[str, object],
        bind: Callable[[str | None, str, BedrockSessions], TurnStore],
    ) -> None:
        super().__init__(params)
        self.bind = bind


class _TextPart(BaseModel, frozen=True):
    kind: Literal["text"]
    text: str


class _UserMessage(BaseModel, frozen=True):
    role: Literal["user"]
    message_id: str = Field(alias="messageId", pattern=r"\S")
    context_id: str | None = Field(None, alias="contextId", min_length=1)
    task_id: None = Field(None, alias="taskId")
    parts: tuple[_TextPart, ...] = Field(min_length=1)


@asynccontextmanager
async def _turn(
    params: Mapping[str, object], gateway: object, api_base: str | None
) -> AsyncGenerator[tuple[str, AsyncIterator[str | Started]], None]:
    if not isinstance(gateway, GatewayParams) or api_base:
        raise ManagedAgentError("Use this managed agent through its Agent Gateway registration")
    try:
        message: Final = _UserMessage.model_validate(params.get("message"))
        text: Final = A2ARequestUtils.extract_text_from_message(params.get("message"))
        if not text.strip():
            raise ValueError
    except ValueError:
        raise BadRequestError(
            "Provide a user text message with a fresh messageId and, for follow-ups, the returned contextId",
            model=None,
            llm_provider="bedrock_claude_managed_agents",
        ) from None
    try:
        client: Final = BedrockSessions.connect(Registration.model_validate(gateway))
    except ValidationError:
        raise ManagedAgentError("Invalid managed agent configuration or AWS credential") from None
    store: Final = gateway.bind(get_session_id_from_a2a_params(params), message.message_id, client)
    async with aclosing(run_turn(client, store, text)) as turn:
        started: Final = await anext(turn)
        if not isinstance(started, Started):
            raise ManagedAgentError("Missing managed agent context")
        yield started.context_id, turn


class ClaudeManagedAgentConfig(BaseA2AProviderConfig):
    async def handle_non_streaming(
        self,
        request_id: str,
        params: Mapping[str, object],
        api_base: str | None = None,
        **kwargs: object,  # kwargs-ok: BaseA2AProviderConfig accepts provider-specific keyword arguments
    ) -> dict[str, object]:  # mutable-ok: BaseA2AProviderConfig requires a dict response
        async with _turn(params, kwargs.get("litellm_params"), api_base) as (context, turn):
            text: Final = "".join([part async for part in turn if isinstance(part, str)])
        return {
            "id": request_id,
            "jsonrpc": "2.0",
            "result": {
                "kind": "message",
                "role": "agent",
                "contextId": context,
                "messageId": uuid4().hex,
                "parts": [{"kind": "text", "text": text}],
            },
        }

    async def handle_streaming(
        self,
        request_id: str,
        params: Mapping[str, object],
        api_base: str | None = None,
        **kwargs: object,  # kwargs-ok: BaseA2AProviderConfig accepts provider-specific keyword arguments
    ) -> AsyncIterator[dict[str, object]]:  # mutable-ok: BaseA2AProviderConfig requires dict events
        async with _turn(params, kwargs.get("litellm_params"), api_base) as (context, turn):
            ctx: Final = A2AStreamingContext(request_id, as_str_mapping(params["message"]) or {}, context_id=context)
            yield A2ACompletionBridgeTransformation.create_task_event(ctx)
            yield A2ACompletionBridgeTransformation.create_status_update_event(ctx, "working")
            artifact_id: Final = str(uuid4())
            blocks: Final = count()
            async for part in turn:
                if isinstance(part, str):
                    yield A2ACompletionBridgeTransformation.create_artifact_update_event(
                        ctx, part, artifact_id=artifact_id, append=next(blocks) > 0
                    )
        yield A2ACompletionBridgeTransformation.create_status_update_event(ctx, "completed", final=True)
