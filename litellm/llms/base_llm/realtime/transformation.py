import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, Protocol

import httpx

from litellm._uuid import uuid
from litellm.types.llms.openai import OpenAIRealtimeDoneEvent, OpenAIRealtimeStreamSessionEvents
from litellm.types.realtime import (
    RealtimeInputAudioTranscriptionUsage,
    RealtimeResponseTransformInput,
    RealtimeResponseTypedDict,
)

from ..chat.transformation import BaseLLMException

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


@dataclasses.dataclass(frozen=True, slots=True)
class RealtimeSessionUpdateRejection:
    code: Literal["invalid_type", "invalid_value", "session_update_not_applied", "session_update_too_large"]
    message: str
    param: str

    def error_event(self, client_event_id: object) -> dict[str, object]:
        return {
            "type": "error",
            "event_id": f"event_{uuid.uuid4()}",
            "error": {
                "type": "invalid_request_error",
                "code": self.code,
                "message": self.message,
                "param": self.param,
                "event_id": client_event_id if isinstance(client_event_id, str) else None,
            },
        }


class RealtimeBackend(Protocol):
    async def __aenter__(self) -> object: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...

    async def send(self, message: str | bytes) -> None: ...

    async def recv(self, decode: bool | None = None) -> str | bytes: ...

    async def close(self) -> None: ...


class BaseRealtimeConfig(ABC):
    @abstractmethod
    def validate_environment(
        self,
        headers: dict[str, str],
        model: str,
        api_key: str | None = None,
    ) -> dict[str, str]:
        pass

    @abstractmethod
    def get_complete_url(self, api_base: str | None, model: str, api_key: str | None = None) -> str:
        """
        OPTIONAL

        Get the complete url for the request

        Some providers need `model` in `api_base`
        """
        return api_base or ""

    def get_error_class(self, error_message: str, status_code: int, headers: dict | httpx.Headers) -> BaseLLMException:
        raise BaseLLMException(
            status_code=status_code,
            message=error_message,
            headers=headers,
        )

    @abstractmethod
    def transform_realtime_request(
        self,
        message: str,
        model: str,
        session_configuration_request: str | None = None,
    ) -> Sequence[str | bytes]:
        pass

    async def pace_backend_send(self, message: bytes) -> None:
        return None

    def is_setup_message(self, msg_obj: dict[str, object]) -> bool:
        return False

    def is_content_message(self, msg_obj: dict[str, object]) -> bool:
        return False

    def requires_session_configuration(
        self,
    ) -> bool:  # initial configuration message sent to setup the realtime session
        return False

    def session_configuration_request(self, model: str) -> str | None:  # message sent to setup the realtime session
        return None

    def builds_setup_from_session_update(self) -> bool:
        return False

    def setup_must_complete_before_content(self, setup_message: Mapping[str, object]) -> bool:
        return False

    def setup_session_update_rejection(
        self, model: str, session: Mapping[str, object], *, setup_sent: bool
    ) -> RealtimeSessionUpdateRejection | None:
        return None

    def held_session_update_rejection(
        self, model: str, held_session: Mapping[str, object]
    ) -> RealtimeSessionUpdateRejection | None:
        """Checks the merged session.updates held before the setup is sent, once the latest passed its own check."""
        return None

    def session_update_rejection_after_setup(
        self, session: Mapping[str, object]
    ) -> RealtimeSessionUpdateRejection | None:
        """Checks the session fields the proxy applies itself on an update that leaves a sent setup unchanged."""
        return None

    def record_accepted_session_update(self, session: Mapping[str, object]) -> None:
        """Called once per client session.update the proxy accepts, never for a rejected one."""

    def unbilled_usage_on_session_close(self, model: str) -> RealtimeInputAudioTranscriptionUsage | None:
        return None

    def unbilled_response_on_session_close(self, model: str) -> OpenAIRealtimeDoneEvent | None:
        return None

    def transcription_addon_pricing_models(self) -> tuple[str, ...]:
        return ()

    def session_refusal(self) -> Exception | None:
        return None

    def client_event_starts_response(self, client_event: Mapping[str, object]) -> bool:
        return client_event.get("type") == "response.create"

    def forwards_session_instructions(self) -> bool:
        return True

    def forwards_response_instructions(self) -> bool:
        return self.forwards_session_instructions()

    def forwards_prompt_variables(self) -> bool:
        return False

    def client_event_ends_turn(self, client_event: Mapping[str, object]) -> bool:
        return True

    def has_assistant_turn(self) -> bool:
        return True

    def accepts_transcription_intent(self) -> bool:
        return True

    def ends_sessions_with_normal_close(self) -> bool:
        return False

    def note_client_message(self) -> None:
        return None

    def cancels_responses_locally(self) -> bool:
        return False

    def cancel_response_locally(
        self,
        realtime_response_transform_input: RealtimeResponseTransformInput,
        requested_response_id: str | None = None,
    ) -> RealtimeResponseTypedDict | None:
        return None

    async def open_backend(self, url: str, headers: Mapping[str, str]) -> RealtimeBackend | None:
        return None

    def wrap_backend(self, backend: RealtimeBackend) -> RealtimeBackend:
        return backend

    def transform_session_created_event(
        self,
        model: str,
        logging_session_id: str,
        session_configuration_request: str | None = None,
    ) -> Mapping[str, object] | OpenAIRealtimeStreamSessionEvents | None:
        """
        Optional hook for providers that defer session setup until client `session.update`.

        Return an OpenAI-compatible `session.created` payload when the proxy should
        emit a synthetic event immediately after backend websocket connection.
        """
        return None

    @abstractmethod
    def transform_realtime_response(
        self,
        message: str | bytes,
        model: str,
        logging_obj: LiteLLMLoggingObj,
        realtime_response_transform_input: RealtimeResponseTransformInput,
    ) -> RealtimeResponseTypedDict:  # message sent to setup the realtime session
        """
        Keep this state less - leave the state management (e.g. tracking current_output_item_id, current_response_id, current_conversation_id, current_delta_chunks) to the caller.
        """
