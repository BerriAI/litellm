from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.responses.utils import ResponsesAPIRequestUtils


@dataclass(frozen=True, slots=True)
class Deployment:
    custom_llm_provider: str | None
    model_id: str | None


@dataclass(frozen=True, slots=True)
class IssuedContainer:
    issuer: Deployment
    container_id: str


def deployment(custom_llm_provider: object, model_id: object) -> Deployment:
    return Deployment(
        custom_llm_provider=custom_llm_provider
        if isinstance(custom_llm_provider, str) and custom_llm_provider
        else None,
        model_id=None if model_id is None or model_id in ("", "None") else str(model_id),
    )


def serving_deployment(custom_llm_provider: str | None, litellm_metadata: object) -> Deployment:
    """The deployment LiteLLM encodes into the ``cntr_`` ids of the reply it is about to return."""
    model_info: Final = as_str_mapping((as_str_mapping(litellm_metadata) or {}).get("model_info")) or {}
    return deployment(custom_llm_provider, model_info.get("id"))


def _issued_container(container_id: object, issuer: Deployment | None) -> IssuedContainer | None:
    if not isinstance(container_id, str) or not container_id:
        return None
    decoded: Final = ResponsesAPIRequestUtils.decode_container_id(container_id)
    original_id: Final = decoded.get("response_id")
    if decoded.get("custom_llm_provider") is not None and isinstance(original_id, str):
        return IssuedContainer(
            issuer=deployment(decoded.get("custom_llm_provider"), decoded.get("model_id")), container_id=original_id
        )
    return None if issuer is None else IssuedContainer(issuer=issuer, container_id=container_id)


def _code_run_container(item: object, issuer: Deployment | None) -> IssuedContainer | None:
    fields: Final = as_str_mapping(item) or {}
    if fields.get("type") != "code_interpreter_call":
        return None
    return _issued_container(fields.get("container_id"), issuer)


def containers_of_code_runs(items: Iterable[object], issuer: Deployment | None = None) -> tuple[IssuedContainer, ...]:
    """
    The container each ``code_interpreter_call`` item ran in, oldest first. A
    ``cntr_`` id names the deployment that issued it, and a raw id belongs to
    ``issuer`` when the caller knows which deployment wrote the item.
    """
    return tuple(filter(None, (_code_run_container(item, issuer) for item in items)))


def _message_container(choice: object, issuer: Deployment) -> IssuedContainer | None:
    message: Final = as_str_mapping((as_str_mapping(choice) or {}).get("message")) or {}
    container: Final = as_str_mapping((as_str_mapping(message.get("provider_specific_fields")) or {}).get("container"))
    return _issued_container((container or {}).get("id"), issuer)


def containers_of_chat_reply(stored_response: object, issuer: Deployment) -> tuple[IssuedContainer, ...]:
    choices: Final = as_object_list((as_str_mapping(stored_response) or {}).get("choices")) or ()
    return tuple(filter(None, (_message_container(choice, issuer) for choice in choices)))


def offers_code_execution(tools: object) -> bool:
    return any(
        isinstance(tool_type := (as_str_mapping(tool) or {}).get("type"), str)
        and tool_type.startswith("code_execution_")
        for tool in as_object_list(tools) or ()
    )


def _sets_its_own_container(request_kwargs: Mapping[str, object]) -> bool:
    extra_body: Final = as_str_mapping(request_kwargs.get("extra_body")) or {}
    return request_kwargs.get("container") is not None or extra_body.get("container") is not None


def container_for_deployment(
    issued: Sequence[IssuedContainer],
    tools: object,
    custom_llm_provider: str | None,
    request_kwargs: Mapping[str, object],
) -> str | None:
    """
    The newest container the deployment serving this request issued, so a
    follow-up's code reads the files earlier turns wrote there. A container id
    goes only to the deployment that issued it, since any other answers every
    code call with a tool error.
    """
    if not offers_code_execution(tools) or _sets_its_own_container(request_kwargs):
        return None
    serving: Final = serving_deployment(custom_llm_provider, request_kwargs.get("litellm_metadata"))
    return next((container.container_id for container in reversed(issued) if container.issuer == serving), None)


def containers_of_stored_turn(
    stored_input: Iterable[object], stored_output: Iterable[object] | None, stored_response: object, issuer: Deployment
) -> tuple[IssuedContainer, ...]:
    return tuple(
        chain(
            containers_of_code_runs(stored_input),
            containers_of_chat_reply(stored_response, issuer)
            if stored_output is None
            else containers_of_code_runs(stored_output, issuer),
        )
    )
