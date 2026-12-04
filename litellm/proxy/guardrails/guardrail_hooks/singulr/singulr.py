import json
import os
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, Literal, Protocol, overload
from urllib.parse import urlparse

import httpx
import pydantic
from typing_extensions import TypedDict, Unpack

from litellm._logging import verbose_proxy_logger
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.litellm_core_utils.litellm_logging import (
    Logging as LiteLLMLoggingObj,
)
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.llms.openai import AllMessageValues, ChatCompletionToolCallChunk
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from litellm.types.proxy.guardrails.guardrail_hooks.base import (
    GuardrailConfigModel,
)
from litellm.types.proxy.guardrails.guardrail_hooks.singulr import (
    AssistantMessage,
    SingulrGuardrailPayload,
    SingulrGuardrailResponse,
    SingulrMcpGuardrailPayload,
    ToolCall,
    ToolCallFunction,
)
from litellm.types.utils import CallTypes, ChatCompletionMessageToolCall, GenericGuardrailAPIInputs

_DEFAULT_API_BASE: Final = "http://localhost:8003"
_GUARD_ENDPOINT: Final = "/api/v1/ai-gateway/litellm-v2"
_DEFAULT_TIMEOUT: Final = 30.0
_EMPTY_MAPPING: Final[Mapping[str, Mapping[str, object]]] = MappingProxyType({})
_MCP_MODEL_PREFIX: Final = "MCP:"


class _ToolCallFunctionFields(Protocol):
    @overload
    def get(self, key: Literal["name"], /) -> str | None: ...

    @overload
    def get(self, key: Literal["arguments"], /) -> object: ...


class _ToolCallFields(Protocol):
    @overload
    def get(self, key: Literal["id", "type"], /) -> str | None: ...

    @overload
    def get(self, key: Literal["function"], /) -> _ToolCallFunctionFields | None: ...


class _MetadataContainer(Protocol):
    def get(self, key: str, /) -> object: ...


class _CustomGuardrailOptions(TypedDict, total=False, extra_items=object):
    """Base-class constructor options this guardrail forwards untouched to CustomGuardrail."""


class SingulrGuardrail(CustomGuardrail):
    def __init__(
        self,
        singulr_api_key: str | None = None,
        singulr_api_base: str | None = None,
        singulr_application_id: str | None = None,
        singulr_guardrail_id: str | None = None,
        block_on_error: bool | None = None,
        timeout: float | None = None,
        **kwargs: Unpack[_CustomGuardrailOptions],
    ) -> None:
        self.singulr_api_key = singulr_api_key or os.environ.get("SINGULR_API_KEY")
        self.singulr_api_base = (
            (singulr_api_base or os.environ.get("SINGULR_API_BASE") or _DEFAULT_API_BASE).strip().rstrip("/")
        )
        parsed: Final = urlparse(self.singulr_api_base)
        if parsed.scheme == "http" and parsed.hostname not in (
            "localhost",
            "127.0.0.1",
        ):
            raise ValueError(
                f"Singulr: api_base {self.singulr_api_base} uses plain HTTP for a "
                "non-local endpoint. Guardrail payloads contain the API token, full "
                "conversation content, and the guardrail decision, so this endpoint "
                "must use HTTPS."
            )

        self.singulr_application_id = singulr_application_id or os.environ.get("SINGULR_ENFORCEMENT_ENTITY_ID")
        self.singulr_guardrail_id = singulr_guardrail_id or os.environ.get("SINGULR_GUARDRAIL_ID")

        if block_on_error is None:
            env: Final = os.environ.get("SINGULR_BLOCK_ON_ERROR", "true")
            self.block_on_error = env.lower() in ("true", "1", "yes")
        else:
            self.block_on_error = block_on_error

        self.async_handler = get_async_httpx_client(
            llm_provider=httpxSpecialProvider.GuardrailCallback,
        )

        if "supported_event_hooks" not in kwargs:
            kwargs["supported_event_hooks"] = [
                GuardrailEventHooks.pre_call,
                GuardrailEventHooks.post_call,
                GuardrailEventHooks.logging_only,
                GuardrailEventHooks.pre_mcp_call,
                GuardrailEventHooks.post_mcp_call,
            ]

        super().__init__(**kwargs)
        self.timeout = _DEFAULT_TIMEOUT if timeout is None else timeout

    @staticmethod
    def get_config_model() -> type["GuardrailConfigModel[pydantic.BaseModel]"] | None:
        from litellm.types.proxy.guardrails.guardrail_hooks.singulr import (
            SingulrGuardrailConfigModel,
        )

        return SingulrGuardrailConfigModel

    @staticmethod
    def _metadata_containers(request_data: Mapping[str, object]) -> tuple[object, ...]:
        litellm_params: Final = require_attributes(
            request_data.get("litellm_params") or _EMPTY_MAPPING, _MetadataContainer, "get"
        )
        return tuple(
            container
            for container in (
                request_data.get("litellm_metadata"),
                request_data.get("metadata"),
                litellm_params.get("litellm_metadata") if litellm_params else None,
                litellm_params.get("metadata") if litellm_params else None,
            )
            if container
        )

    @classmethod
    def _resolve_metadata_value(cls, request_data: Mapping[str, object], key: str) -> object:
        for container in cls._metadata_containers(request_data=request_data):
            value = require_attributes(container, _MetadataContainer, "get").get(key)
            if value:
                return value
        return None

    @classmethod
    def _resolve_user_role_from_request_data(cls, request_data: Mapping[str, object]) -> str | None:
        for container in cls._metadata_containers(request_data=request_data):
            auth = require_attributes(container, _MetadataContainer, "get").get("user_api_key_auth")
            if isinstance(auth, UserAPIKeyAuth) and auth.user_role:
                return auth.user_role.value if isinstance(auth.user_role, LitellmUserRoles) else auth.user_role
        return None

    @classmethod
    def _build_metadata(cls, request_data: Mapping[str, object]) -> Mapping[str, object] | None:
        fields: Final = (
            "user_api_key_alias",
            "user_api_key_user_id",
            "user_api_key_user_email",
            "user_api_key_org_id",
            "user_api_key_org_alias",
            "user_api_key_team_id",
            "user_api_key_team_alias",
        )
        resolved: Final = (
            *((field, cls._resolve_metadata_value(request_data=request_data, key=field)) for field in fields),
            ("user_api_key_user_role", cls._resolve_user_role_from_request_data(request_data=request_data)),
        )
        if not any(value for _, value in resolved):
            return None
        return {key: value for key, value in resolved if value}

    @staticmethod
    def _build_user_message(text: str) -> Mapping[str, str]:
        return {"role": "user", "content": text}

    def _build_headers(self) -> Mapping[str, str]:
        all_headers: Final = MappingProxyType(
            {
                "Content-Type": "application/json",
                "X-Singulr-Gateway-Token": self.singulr_api_key,
                "X-Singulr-Enforcement-Entity-Id": self.singulr_application_id,
                "X-Singulr-Guardrail-Id": self.singulr_guardrail_id,
            }
        )
        return MappingProxyType({header: value for header, value in all_headers.items() if value})

    async def _call_api(self, payload: dict[str, object]) -> SingulrGuardrailResponse | None:
        endpoint: Final = f"{self.singulr_api_base}{_GUARD_ENDPOINT}"
        verbose_proxy_logger.debug("Singulr: %s", endpoint)

        try:
            response: Final = await self.async_handler.post(
                url=endpoint,
                headers=self._build_headers(),
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            result: Final = SingulrGuardrailResponse.model_validate(response.json())
            verbose_proxy_logger.debug("Singulr: result=%s", result)
            return result

        except httpx.HTTPStatusError as exc:
            verbose_proxy_logger.error(
                "Singulr API returned HTTP %s: %s",
                exc.response.status_code,
                str(exc),
            )
            if self.block_on_error:
                raise GuardrailRaisedException(
                    guardrail_name=self.guardrail_name,
                    message=f"Singulr API returned HTTP {exc.response.status_code}: {exc.response.text}",
                ) from exc
            return None

        except httpx.TransportError as exc:
            verbose_proxy_logger.error("Singulr API unreachable: %s", str(exc))
            if self.block_on_error:
                raise GuardrailRaisedException(
                    guardrail_name=self.guardrail_name,
                    message=f"Singulr API unreachable (block_on_error=True): {exc}",
                ) from exc
            return None

        except (ValueError, pydantic.ValidationError) as exc:
            verbose_proxy_logger.error("Singulr API returned an invalid response: %s", str(exc))
            if self.block_on_error:
                raise GuardrailRaisedException(
                    guardrail_name=self.guardrail_name,
                    message=f"Singulr API returned an invalid response: {exc}",
                ) from exc
            return None

    async def _apply_guardrail_on_request(
        self,
        inputs: GenericGuardrailAPIInputs,
        texts: Sequence[str],
        structured_messages: Sequence[AllMessageValues],
        request_data: Mapping[str, object],
    ) -> GenericGuardrailAPIInputs:
        messages: Final = (
            tuple(structured_messages)
            if structured_messages
            else tuple(self._build_user_message(text) for text in texts)
        )

        images: Final = inputs.get("images")
        tools: Final = inputs.get("tools")

        if not messages and not images and not tools:
            verbose_proxy_logger.debug("Singulr: No messages, images, or tools to check after filtering")
            return inputs

        metadata: Final = self._build_metadata(request_data=request_data)

        singulr_req_obj = SingulrGuardrailPayload.model_validate(
            {
                "correlation_id": request_data.get("litellm_call_id"),
                "model_name": inputs.get("model"),
                "guardrail_scope": "request",
                "messages": messages,
                "images": images,
                "tools": tools,
                "metadata": metadata,
            }
        )
        payload = singulr_req_obj.model_dump(mode="json")
        guardrail_resp = await self._call_api(payload)

        if guardrail_resp is None:
            return inputs

        if guardrail_resp.should_block:
            raise GuardrailRaisedException(
                guardrail_name=self.guardrail_name,
                status_code=400,
                message=f"Blocked by Singulr, Blocking due to {guardrail_resp.blocking_due_to or 'unknown'}",
                blocked_content=True,
            )
        return inputs

    @staticmethod
    def _mcp_tool_name(request_data: Mapping[str, object]) -> object:
        return request_data.get("mcp_tool_name") or request_data.get("name")

    @staticmethod
    def _mcp_arguments(request_data: Mapping[str, object]) -> object:
        arguments: Final = request_data.get("mcp_arguments")
        return arguments if arguments is not None else request_data.get("arguments")

    @staticmethod
    def _is_mcp_call(request_data: Mapping[str, object], logging_obj: LiteLLMLoggingObj | None) -> bool:
        call_type: Final = logging_obj.call_type if logging_obj is not None else request_data.get("call_type")
        if call_type is not None:
            return call_type == CallTypes.call_mcp_tool.value
        model: Final = request_data.get("model")
        return "mcp_tool_name" in request_data or (isinstance(model, str) and model.startswith(_MCP_MODEL_PREFIX))

    async def _apply_guardrail_on_mcp_request(self, request_data: Mapping[str, object]) -> None:
        metadata: Final = self._build_metadata(request_data=request_data)

        singulr_mcp_obj = SingulrMcpGuardrailPayload.model_validate(
            {
                "guardrail_scope": "mcp_request",
                "tool_name": self._mcp_tool_name(request_data),
                "tool_arguments": self._mcp_arguments(request_data),
                "mcp_server_name": request_data.get("mcp_server_name"),
                "metadata": metadata,
            }
        )
        payload = singulr_mcp_obj.model_dump(mode="json")
        guardrail_resp = await self._call_api(payload)

        if guardrail_resp is None:
            return

        if guardrail_resp.should_block:
            raise GuardrailRaisedException(
                guardrail_name=self.guardrail_name,
                status_code=400,
                message=f"Blocked by Singulr, Blocking due to {guardrail_resp.blocking_due_to or 'unknown'}",
                blocked_content=True,
            )

    async def _apply_guardrail_on_mcp_response(
        self, inputs: GenericGuardrailAPIInputs, texts: Sequence[str], request_data: Mapping[str, object]
    ) -> GenericGuardrailAPIInputs:
        if not texts:
            return inputs

        metadata: Final = self._build_metadata(request_data=request_data)

        singulr_mcp_obj = SingulrMcpGuardrailPayload.model_validate(
            {
                "model_name": request_data.get("model"),
                "guardrail_scope": "mcp_response",
                "tool_result": texts,
                "metadata": metadata,
            }
        )
        payload = singulr_mcp_obj.model_dump(mode="json")
        guardrail_resp = await self._call_api(payload)

        if guardrail_resp is None:
            return inputs

        if guardrail_resp.should_block:
            raise GuardrailRaisedException(
                guardrail_name=self.guardrail_name,
                status_code=400,
                message=f"Blocked by Singulr, Blocking due to {guardrail_resp.blocking_due_to or 'unknown'}",
                blocked_content=True,
            )

        return inputs

    @staticmethod
    def _build_tool_call(tool_call: ChatCompletionToolCallChunk | ChatCompletionMessageToolCall) -> "ToolCall | None":
        tool_call_fields: Final = require_attributes(tool_call, _ToolCallFields, "get")
        tool_call_id: Final = tool_call_fields.get("id")
        fun: Final = tool_call_fields.get("function")
        if not tool_call_id or not fun:
            return None
        func_name: Final = fun.get("name")
        args: Final = fun.get("arguments")
        if not func_name or args is None:
            return None
        call_type: Final = tool_call_fields.get("type")
        return ToolCall(
            id=tool_call_id,
            type=call_type if isinstance(call_type, str) and call_type else "function",
            function=ToolCallFunction(
                name=func_name,
                arguments=args if isinstance(args, str) else json.dumps(args, default=str),
            ),
        )

    async def _apply_guardrail_on_response(
        self, inputs: GenericGuardrailAPIInputs, texts: Sequence[str], request_data: Mapping[str, object]
    ) -> GenericGuardrailAPIInputs:
        combined_texts: Final = "\n".join(texts) if texts else None

        tool_calls: Final = inputs.get("tool_calls", ())
        tool_calls_res: Final = tuple(
            tool_call_res
            for tool_call_res in (self._build_tool_call(tool_call) for tool_call in tool_calls)
            if tool_call_res is not None
        )

        assistant_message: Final = AssistantMessage(
            role="assistant",
            content=combined_texts,
            tool_calls=tool_calls_res,
        )

        metadata: Final = self._build_metadata(request_data=request_data)

        singulr_resp_obj = SingulrGuardrailPayload.model_validate(
            {
                "correlation_id": request_data.get("litellm_call_id"),
                "guardrail_scope": "response",
                "model_name": request_data.get("model"),
                "messages": request_data.get("messages"),
                "images": inputs.get("images"),
                "response": assistant_message,
                "metadata": metadata,
            }
        )

        payload = singulr_resp_obj.model_dump(mode="json")
        guardrail_resp = await self._call_api(payload)

        if guardrail_resp is None:
            return inputs

        if guardrail_resp.should_block:
            raise GuardrailRaisedException(
                guardrail_name=self.guardrail_name,
                status_code=400,
                message=f"Blocked by Singulr, Blocking due to {guardrail_resp.blocking_due_to or 'unknown'}",
                blocked_content=True,
            )
        return inputs

    def supports_structured_messages(self) -> bool:
        return False

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: required by CustomGuardrail.apply_guardrail override signature
        input_type: str,
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = inputs.get("texts", ())
        structured_messages: Final = inputs.get("structured_messages", ())

        verbose_proxy_logger.debug(
            "Singulr Guardrail: apply_guardrail called with input_type=%s, texts=%d, structured_messages=%d",
            input_type,
            len(texts),
            len(structured_messages),
        )

        is_mcp_call: Final = self._is_mcp_call(request_data, logging_obj)
        if input_type == "request":
            if is_mcp_call:
                await self._apply_guardrail_on_mcp_request(request_data=request_data)
                return inputs
            return await self._apply_guardrail_on_request(
                inputs=inputs, texts=texts, structured_messages=structured_messages, request_data=request_data
            )
        elif input_type == "response":
            if is_mcp_call:
                return await self._apply_guardrail_on_mcp_response(
                    inputs=inputs, texts=texts, request_data=request_data
                )
            return await self._apply_guardrail_on_response(inputs=inputs, texts=texts, request_data=request_data)
        return inputs
