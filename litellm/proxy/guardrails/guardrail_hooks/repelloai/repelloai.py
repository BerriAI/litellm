from __future__ import annotations

from collections.abc import AsyncGenerator
from datetime import datetime
from typing import Final, Literal, TypeGuard

from fastapi import HTTPException
from httpx import HTTPError
from httpx import Response as HttpxResponse
from pydantic import BaseModel, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.llms.anthropic.common_utils import tool_calls_with_server_tool_calls
from litellm.llms.base_llm.guardrail_translation.utils import message_commentary
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]
    httpxSpecialProvider,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.callback_utils import (
    add_guardrail_to_applied_guardrails_header,  # pyright: ignore[reportUnknownVariableType]
)
from litellm.proxy.guardrails._content_utils import build_inspection_messages
from litellm.secret_managers.main import get_secret_str
from litellm.types.guardrails import GuardrailEventHooks, Mode
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.proxy.guardrails.guardrail_hooks.base import GuardrailConfigModel
from litellm.types.proxy.guardrails.guardrail_hooks.repelloai import (
    RepelloAIAnalyzeResponse,
)
from litellm.types.utils import (
    CallTypesLiteral,
    GuardrailStatus,
    LLMResponseTypes,
    ModelResponse,
    ModelResponseStream,
)

DEFAULT_REPELLOAI_API_BASE: Final = "https://argusapi.repello.ai/sdk/v1"
DEFAULT_REPELLOAI_TIMEOUT: Final = 30.0
BLOCKED_VERDICT: Final = "blocked"
FLAGGED_VERDICT: Final = "flagged"
PASSED_VERDICT: Final = "passed"

# Argus returns these for a permanently broken guardrail (bad key, unknown
# asset_id, malformed payload), not a transient outage. They must always
# block, never honour fail_open.
CONFIG_ERROR_STATUS_CODES: Final = frozenset({400, 401, 403, 404, 422})
_SCHEMA_SCALAR_KEYS: Final = frozenset(("name", "description", "title", "const", "default"))
_SCHEMA_LIST_KEYS: Final = frozenset(("enum", "examples"))
_SCHEMA_EXTRACTED_KEYS: Final = _SCHEMA_SCALAR_KEYS | _SCHEMA_LIST_KEYS


class RepelloAIGuardrailMissingSecrets(Exception):
    pass


def _is_object_dict(value: object) -> TypeGuard[dict[str, object]]:  # guard-ok: isinstance narrows correctly; predicate is trivially correct  # fmt: skip
    return isinstance(value, dict)


def _is_object_list(value: object) -> TypeGuard[list[object]]:  # guard-ok: isinstance narrows correctly; predicate is trivially correct  # fmt: skip
    return isinstance(value, list)


class RepelloAIGuardrail(CustomGuardrail):
    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.post_call,
        ]

    @staticmethod
    def _get_field(obj: object, key: str) -> object:
        if _is_object_dict(obj):
            return obj.get(key)
        return getattr(obj, key, None)

    @classmethod
    def _extract_tool_call_args_from_message(cls, message: object) -> list[str]:
        args: Final[list[str]] = []

        for tool_call in tool_calls_with_server_tool_calls(message):
            function = cls._get_field(tool_call, "function")
            arguments = cls._get_field(function, "arguments")
            if isinstance(arguments, str) and arguments.strip():
                args.append(arguments)

        function_call: Final = cls._get_field(message, "function_call")
        arguments = cls._get_field(function_call, "arguments")
        if isinstance(arguments, str) and arguments.strip():
            args.append(arguments)

        return args

    @staticmethod
    def _iter_schema_text(node: object) -> list[str]:
        texts: Final[list[str]] = []
        stack: Final[list[object]] = [node]

        while stack:
            current = stack.pop()
            if _is_object_dict(current):
                for key in _SCHEMA_SCALAR_KEYS:
                    value = current.get(key)
                    if isinstance(value, str) and value:
                        texts.append(value)
                for key in _SCHEMA_LIST_KEYS:
                    items = current.get(key)
                    if _is_object_list(items):
                        for item in items:
                            if isinstance(item, str) and item:
                                texts.append(item)
                remaining: list[object] = [v for k, v in current.items() if k not in _SCHEMA_EXTRACTED_KEYS]
                stack.extend(reversed(remaining))
            elif _is_object_list(current):
                stack.extend(reversed(current))

        return texts

    @classmethod
    def _extract_tool_definition_text(cls, data: dict[str, object]) -> list[str]:
        texts: Final[list[str]] = []

        tools: Final = data.get("tools")
        for tool in tools if _is_object_list(tools) else []:
            if not _is_object_dict(tool):
                continue
            function = tool.get("function")
            if _is_object_dict(function):
                texts.extend(cls._iter_schema_text(function))

        functions: Final = data.get("functions")
        for function in functions if _is_object_list(functions) else []:
            if _is_object_dict(function):
                texts.extend(cls._iter_schema_text(function))

        return texts

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        asset_id: str | None = None,
        unreachable_fallback: Literal["fail_closed", "fail_open"] = "fail_closed",
        guardrail_name: str | None = None,
        event_hook: (GuardrailEventHooks | list[GuardrailEventHooks] | Mode | None) = None,
        default_on: bool = False,
        timeout: float | None = None,
    ):
        self.repelloai_api_key = api_key or get_secret_str("ARGUS_API_KEY") or get_secret_str("REPELLOAI_API_KEY") or ""
        if not self.repelloai_api_key:
            raise RepelloAIGuardrailMissingSecrets(
                "Couldn't get Repello API key. Set `ARGUS_API_KEY` in the environment "
                "or pass `api_key` to the guardrail in the config file."
            )

        self.asset_id = asset_id
        if not self.asset_id:
            raise ValueError(
                "Repello guardrail requires an `asset_id`. Create an asset in the Repello "
                "dashboard and set `asset_id` on the guardrail in the config file."
            )

        self.api_base = api_base or get_secret_str("REPELLOAI_API_BASE") or DEFAULT_REPELLOAI_API_BASE
        self.unreachable_fallback: Literal["fail_closed", "fail_open"] = (
            "fail_open" if unreachable_fallback == "fail_open" else "fail_closed"
        )
        self.async_handler = get_async_httpx_client(
            llm_provider=httpxSpecialProvider.GuardrailCallback,
            params={"timeout": DEFAULT_REPELLOAI_TIMEOUT},
        )
        super().__init__(  # pyright: ignore[reportUnknownMemberType]
            guardrail_name=guardrail_name,
            event_hook=event_hook,
            default_on=default_on,
            supported_event_hooks=list(self.get_supported_event_hooks()),
            timeout=timeout,
        )

    async def _call_analyze(
        self,
        text: str,
        stage: Literal["prompt", "response"],
        request_data: dict[str, object],
        event_type: GuardrailEventHooks,
    ) -> RepelloAIAnalyzeResponse | None:
        endpoint: Final = f"{self.api_base}/analyze/{stage}"
        request: Final[dict[str, object]] = {
            "asset_id": self.asset_id or "",
            "scan_data": {stage: text},
        }

        status: GuardrailStatus = "success"
        guardrail_json_response: str | dict[str, object] | list[dict[str, object]] = ""
        start_time: Final[datetime] = datetime.now()
        repelloai_response: RepelloAIAnalyzeResponse | None = None
        try:
            verbose_proxy_logger.debug("RepelloAI Argus request: %s", request)
            response: Final[HttpxResponse] = await self.async_handler.post(  # pyright: ignore[reportUnknownMemberType]  # AsyncHTTPHandler.post is untyped
                url=endpoint,
                headers={"X-API-Key": self.repelloai_api_key},
                json=request,
                timeout=self.timeout,
            )
            self._raise_for_config_error(response)
            response.raise_for_status()
            try:
                repelloai_response = TypeAdapter(RepelloAIAnalyzeResponse).validate_json(response.text)
            except ValidationError as e:
                raise HTTPException(
                    status_code=500,
                    detail={
                        "error": "RepelloAI Argus guardrail returned invalid JSON",
                        "status_code": response.status_code,
                    },
                ) from e
            verbose_proxy_logger.debug("RepelloAI Argus response: %s", repelloai_response)
            if self._verdict_blocks(repelloai_response):
                status = "guardrail_intervened"
            return repelloai_response
        except HTTPException as e:
            status = "guardrail_failed_to_respond"
            guardrail_json_response = str(e.detail) if not isinstance(e.detail, (dict, list)) else e.detail
            raise
        except HTTPError as e:
            status = "guardrail_failed_to_respond"
            guardrail_json_response = str(e)
            return self._handle_unreachable(e)
        except Exception as e:
            status = "guardrail_failed_to_respond"
            guardrail_json_response = str(e)
            raise HTTPException(status_code=500, detail={"error": "RepelloAI Argus guardrail failed"}) from e
        finally:
            end_time: Final = datetime.now()
            if repelloai_response is not None:
                guardrail_json_response = dict(repelloai_response)
            self.add_standard_logging_guardrail_information_to_request_data(  # pyright: ignore[reportUnknownMemberType]
                guardrail_json_response=guardrail_json_response,
                guardrail_status=status,
                request_data=request_data,
                start_time=start_time.timestamp(),
                end_time=end_time.timestamp(),
                duration=(end_time - start_time).total_seconds(),
                masked_entity_count={},
                event_type=event_type,
            )

    @staticmethod
    def _raise_for_config_error(response: HttpxResponse) -> None:
        if response.status_code in CONFIG_ERROR_STATUS_CODES:
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "RepelloAI Argus guardrail is misconfigured",
                    "status_code": response.status_code,
                },
            )

    def _verdict_blocks(self, repelloai_response: RepelloAIAnalyzeResponse | None) -> bool:
        if repelloai_response is None:
            return False
        verdict: Final = repelloai_response.get("verdict")
        if verdict == BLOCKED_VERDICT:
            return True
        if verdict in (PASSED_VERDICT, FLAGGED_VERDICT):
            return False
        verbose_proxy_logger.warning(
            "RepelloAI Argus returned an unrecognized verdict (%s) - blocking.",
            verdict,
        )
        return True

    def _handle_unreachable(self, error: Exception) -> RepelloAIAnalyzeResponse | None:
        verbose_proxy_logger.warning("RepelloAI Argus unreachable: %s", str(error))
        if self.unreachable_fallback == "fail_closed":
            raise HTTPException(
                status_code=500,
                detail={"error": "RepelloAI Argus guardrail unreachable"},
            )
        return None

    def _raise_if_blocked(self, repelloai_response: RepelloAIAnalyzeResponse | None) -> None:
        if repelloai_response is None:
            return
        if self._verdict_blocks(repelloai_response):
            raise HTTPException(
                status_code=400,
                detail=self._format_blocked_detail(repelloai_response),
            )
        self._log_flagged_verdict(repelloai_response)

    @classmethod
    def _format_blocked_detail(cls, repelloai_response: RepelloAIAnalyzeResponse) -> str:
        policies: Final = repelloai_response.get("policies_violated")
        if not isinstance(policies, list) or not policies:
            return "Blocked by RepelloAI Argus guardrail."

        formatted_policies: Final[list[str]] = []
        for policy in policies:
            policy_name = policy.get("policy_name") or "unknown_policy"
            details: list[str] = []
            action_taken = policy.get("action_taken")
            if action_taken:
                details.append(f"action: {action_taken}")
            policy_details = policy.get("details")
            if isinstance(policy_details, dict):
                score = policy_details.get("score")
                if score is not None:
                    details.append(f"score: {score}")
            suffix = f" ({', '.join(details)})" if details else ""
            formatted_policies.append(f"{policy_name}{suffix}")

        if not formatted_policies:
            return "Blocked by RepelloAI Argus guardrail."
        return f"Blocked by RepelloAI Argus guardrail. Policies violated: {'; '.join(formatted_policies)}."

    @staticmethod
    def _log_flagged_verdict(repelloai_response: RepelloAIAnalyzeResponse) -> None:
        if repelloai_response.get("verdict") == FLAGGED_VERDICT:
            verbose_proxy_logger.warning(
                "RepelloAI Argus flagged content (allowed): %s",
                repelloai_response.get("policies_violated"),
            )

    @staticmethod
    def _extract_prompt_message_text(data: dict[str, object]) -> list[str]:
        messages: Final = build_inspection_messages(data, include_commentary=True)
        return [content for message in messages if isinstance(content := message.get("content"), str) and content]

    @staticmethod
    def _extract_input_text_parts(content: object) -> list[str]:
        if not _is_object_list(content):
            return []
        return [
            text
            for part in content
            if _is_object_dict(part) and part.get("type") == "input_text"
            if isinstance(text := part.get("text"), str) and text
        ]

    @staticmethod
    def _extract_prompt_field_text(data: dict[str, object]) -> list[str]:
        prompt: Final = data.get("prompt")
        if isinstance(prompt, str) and prompt:
            return [prompt]
        if _is_object_list(prompt):
            return [item for item in prompt if isinstance(item, str) and item]
        return []

    @classmethod
    def _extract_prompt_text(cls, data: dict[str, object]) -> str | None:
        texts: Final = cls._extract_prompt_message_text(data)
        texts.extend(cls._extract_prompt_field_text(data))

        instructions: Final = data.get("instructions")
        if isinstance(instructions, str) and instructions:
            texts.append(instructions)

        raw_messages: Final = data.get("messages")
        if _is_object_list(raw_messages):
            for message in raw_messages:
                texts.extend(cls._extract_tool_call_args_from_message(message))

        raw_input: Final = data.get("input")
        if _is_object_list(raw_input):
            for item in raw_input:
                if _is_object_dict(item):
                    if "role" not in item:
                        continue
                    texts.extend(cls._extract_tool_call_args_from_message(item))
                    texts.extend(cls._extract_input_text_parts(item.get("content")))

        texts.extend(cls._extract_tool_definition_text(data))
        return "\n".join(text for text in texts if text) if texts else None

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: litellm.DualCache,
        data: dict[str, object],
        call_type: CallTypesLiteral,
    ) -> Exception | str | dict[str, object] | None:
        verbose_proxy_logger.debug("RepelloAI Argus: pre_call_hook")

        event_type: Final = GuardrailEventHooks.pre_call
        if (
            self.should_run_guardrail(  # pyright: ignore[reportUnknownMemberType]
                data=data, event_type=event_type
            )
            is not True
        ):
            return data

        text: Final = self._extract_prompt_text(data)
        if not text:
            verbose_proxy_logger.warning("RepelloAI Argus: no inspectable prompt text in data - skipping.")
            return data

        repelloai_response: Final = await self._call_analyze(
            text=text,
            stage="prompt",
            request_data=data,
            event_type=event_type,
        )
        self._raise_if_blocked(repelloai_response)

        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
        return data

    async def async_post_call_success_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        response: LLMResponseTypes,
    ):
        verbose_proxy_logger.debug("RepelloAI Argus: post_call_success_hook")

        event_type: Final = GuardrailEventHooks.post_call
        if (
            self.should_run_guardrail(  # pyright: ignore[reportUnknownMemberType]
                data=data, event_type=event_type
            )
            is not True
        ):
            return response

        text: Final = self._extract_response_text(response)
        if not text:
            verbose_proxy_logger.warning("RepelloAI Argus: no inspectable response text - skipping.")
            return response

        repelloai_response: Final = await self._call_analyze(
            text=text,
            stage="response",
            request_data=data,
            event_type=event_type,
        )
        self._raise_if_blocked(repelloai_response)

        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
        return response

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncGenerator[ModelResponseStream, None],
        request_data: dict[str, object],
    ) -> AsyncGenerator[ModelResponseStream, None]:
        from litellm import main as litellm_main

        event_type: Final = GuardrailEventHooks.post_call
        if (
            self.should_run_guardrail(  # pyright: ignore[reportUnknownMemberType]
                data=request_data, event_type=event_type
            )
            is not True
        ):
            async for chunk in response:
                yield chunk
            return

        chunks: Final[list[ModelResponseStream]] = []
        async for chunk in response:
            chunks.append(chunk)

        assembled = litellm_main.stream_chunk_builder(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            chunks=chunks
        )
        text: Final = self._extract_response_text(assembled) if isinstance(assembled, ModelResponse) else None
        if text:
            repelloai_response: Final = await self._call_analyze(
                text=text,
                stage="response",
                request_data=request_data,
                event_type=event_type,
            )
            if repelloai_response is not None:
                self._log_flagged_verdict(repelloai_response)
            if self._verdict_blocks(repelloai_response):
                from litellm.proxy.proxy_server import StreamingCallbackError

                raise StreamingCallbackError("Blocked by RepelloAI Argus guardrail")
            add_guardrail_to_applied_guardrails_header(request_data=request_data, guardrail_name=self.guardrail_name)
        else:
            verbose_proxy_logger.warning(
                "RepelloAI Argus: no inspectable text in streamed response; skipping scan. "
                "guardrail=%s assembled_type=%s",
                self.guardrail_name,
                type(assembled).__name__,
            )

        for chunk in chunks:
            yield chunk

    @staticmethod
    def _extract_response_text(response: object) -> str | None:
        if _is_object_dict(response):
            response_dict = response
        elif isinstance(response, (ModelResponse, ResponsesAPIResponse)):
            response_dict = (
                response.model_dump()  # pyright: ignore[reportUnknownMemberType]
            )
        else:
            output_text: Final = getattr(response, "output_text", None)
            if isinstance(output_text, str) and output_text:
                return output_text
            response_dict = {}

        texts: Final = (
            RepelloAIGuardrail._extract_chat_completion_text(response_dict),
            RepelloAIGuardrail._extract_responses_api_text(response_dict),
        )
        return "\n".join(filter(None, texts)) or None

    @classmethod
    def _extract_chat_completion_text(cls, response_dict: dict[str, object]) -> str | None:
        choices: Final = response_dict.get("choices")
        if not _is_object_list(choices):
            return None
        parts: Final[list[str]] = []
        for choice in choices:
            if not _is_object_dict(choice):
                continue
            message = choice.get("message")
            if _is_object_dict(message):
                if commentary := message_commentary(message):
                    parts.append(commentary)
                content = message.get("content")
                if isinstance(content, str) and content:
                    parts.append(content)
                parts.extend(cls._extract_tool_call_args_from_message(message))
            text = choice.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
        return "\n".join(parts) if parts else None

    @staticmethod
    def _extract_responses_api_text(response_dict: dict[str, object]) -> str | None:
        output: Final = response_dict.get("output")
        if not _is_object_list(output):
            return None
        texts: Final[list[str]] = []
        for output_item in output:
            if not _is_object_dict(output_item):
                continue
            if output_item.get("type") != "message":
                continue
            content = output_item.get("content")
            if not _is_object_list(content):
                continue
            for content_item in content:
                if not _is_object_dict(content_item):
                    continue
                if content_item.get("type") not in ("output_text", "text"):
                    continue
                text = content_item.get("text")
                if isinstance(text, str) and text:
                    texts.append(text)
        tool_texts: Final = tuple(map(RepelloAIGuardrail._responses_tool_call_text, output))
        return "\n".join(filter(None, ("".join(texts), *tool_texts))) or None

    @staticmethod
    def _responses_tool_call_text(output_item: object) -> str:
        if not _is_object_dict(output_item):
            return ""
        item_type: Final = output_item.get("type")
        if item_type not in ("function_call", "custom_tool_call"):
            return ""
        text: Final = output_item.get("arguments" if item_type == "function_call" else "input")
        return text if isinstance(text, str) else ""

    @staticmethod
    def get_config_model() -> type[GuardrailConfigModel[BaseModel]] | None:
        from litellm.types.proxy.guardrails.guardrail_hooks.repelloai import (
            RepelloAIGuardrailConfigModel,
        )

        return RepelloAIGuardrailConfigModel
