# +-------------------------------------------------------------+
#
#           Use Cato Networks Guardrails for your LLM calls
#                   https://www.catonetworks.com/
#
# +-------------------------------------------------------------+
import asyncio
import contextlib
import json
import os
import ssl
from collections.abc import AsyncGenerator, AsyncIterable, Iterator, Mapping, Sequence
from ssl import SSLContext
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias

from fastapi import HTTPException
from pydantic import BaseModel, TypeAdapter
from typing_extensions import NotRequired, TypedDict
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from litellm import DualCache
from litellm._logging import verbose_proxy_logger
from litellm._version import version as litellm_version
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.core_helpers import (
    SupportsGet,
    attribute_items,
    iter_items,
    require_attributes,
    require_get,
    subscript,
)
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field
from litellm.llms.anthropic.common_utils import (
    anthropic_server_tool_calls,
    write_anthropic_server_tool_call_arguments,
)
from litellm.llms.base_llm.guardrail_translation.utils import (
    chunk_notes,
    drop_citations_of_rewritten_notes,
    hosted_web_tool_arguments,
    message_commentary,
    with_web_search_call_arguments,
    write_message_commentary,
)
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    get_ssl_configuration,
    httpxSpecialProvider,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails._content_utils import (
    apply_redacted_messages_back,
    build_inspection_messages,
    is_non_conversational_call_type,
    is_string_batch_input,
)
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import (
    CallTypesLiteral,
    Choices,
    LLMResponseTypes,
    Message,
    ModelResponse,
    ModelResponseStream,
    ResponsesAPIResponse,
)

if TYPE_CHECKING:
    from litellm.types.proxy.guardrails.guardrail_hooks.base import GuardrailConfigModel


_ToolCallKind: TypeAlias = Literal["server_tool_call", "tool_call"]
_OutputTarget: TypeAlias = tuple[Literal["content", "commentary"], None] | tuple[_ToolCallKind, int]


class _ToolCallFunction(Protocol):
    arguments: str


class _FunctionToolCall(Protocol):
    @property
    def function(self) -> _ToolCallFunction: ...


class CatoNetworksGuardrailMissingSecrets(Exception):
    pass


class _WsSslKwargs(TypedDict, total=False):
    ssl: bool | str | SSLContext


class _CatoRequiredAction(TypedDict, total=False):
    action_type: str
    detection_message: str


class _CatoRedactedMessage(TypedDict):
    role: NotRequired[str]
    content: str | None


class _CatoRedactedChat(TypedDict, total=False):
    all_redacted_messages: Sequence[_CatoRedactedMessage]


class _CatoAnalysisResult(TypedDict, total=False):
    policy_drill_down: Mapping[str, object]


class _CatoAnalyzeResponse(TypedDict):
    required_action: NotRequired[_CatoRequiredAction | None]
    analysis_result: NotRequired[_CatoAnalysisResult]
    redacted_chat: NotRequired[_CatoRedactedChat]


class _CatoOutputRedaction(TypedDict):
    redacted_output: str


_DECODED_JSON: Final = TypeAdapter(object)


class CatoNetworksGuardrail(CustomGuardrail):
    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.post_call,
        ]

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        inspect_embeddings: bool | None = None,
        **kwargs,
    ):
        kwargs.setdefault("supported_event_hooks", list(self.get_supported_event_hooks()))
        self.inspect_embeddings: Final = inspect_embeddings is True
        ssl_verify: Final = kwargs.pop("ssl_verify", None)
        self.async_handler = get_async_httpx_client(
            llm_provider=httpxSpecialProvider.GuardrailCallback,
            params={"ssl_verify": ssl_verify} if ssl_verify is not None else None,
        )
        self.api_key = api_key or os.environ.get("CATO_API_KEY")
        if not self.api_key:
            msg: Final = (
                "Couldn't get Cato Networks api key, either set the `CATO_API_KEY` in the environment or "
                "pass it as a parameter to the guardrail in the config file"
            )
            raise CatoNetworksGuardrailMissingSecrets(msg)
        self.api_base = api_base or os.environ.get("CATO_API_BASE") or "https://api.aisec.catonetworks.com"
        self.api_base = self.api_base.rstrip("/")
        self.ws_api_base = self.api_base.replace("http://", "ws://").replace("https://", "wss://")
        self._ws_connect_ssl_kwargs = self._build_ws_ssl_kwargs(ssl_verify, self.ws_api_base)
        super().__init__(**kwargs)

    @staticmethod
    def _build_ws_ssl_kwargs(ssl_verify: bool | str | None, ws_api_base: str) -> _WsSslKwargs:
        """Resolve the ``ssl`` argument for ``websockets.connect``. Mirrors the
        ``ssl_verify`` handling applied to the HTTP handler so a custom Cato instance
        behind TLS honours the same verification settings for streaming."""
        if ssl_verify is None or not ws_api_base.startswith("wss://"):
            return {}
        ssl_config = get_ssl_configuration(ssl_verify)
        if ssl_config is False:
            ssl_config = ssl.create_default_context()
            ssl_config.check_hostname = False
            ssl_config.verify_mode = ssl.CERT_NONE
        return {"ssl": ssl_config}

    @staticmethod
    def _resolve_cato_user_email(user_api_key_dict: UserAPIKeyAuth) -> str | None:
        """Only the key/JWT-bound user email is trusted. ``end_user_id`` is derived from
        caller-supplied request fields (OpenAI ``user``, headers, metadata) and is spoofable,
        so it must never be forwarded as the Cato user identity."""
        return user_api_key_dict.user_email

    @staticmethod
    async def _cancel_background_task(task: asyncio.Task[object]) -> None:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: CallTypesLiteral,
    ) -> Exception | str | dict[str, object] | None:
        verbose_proxy_logger.debug("Inside Cato Pre-Call Hook")
        # /embeddings carries documents being indexed, not a conversation to inspect.
        if is_non_conversational_call_type(call_type) and not self.inspect_embeddings:
            verbose_proxy_logger.debug("Cato: skipping non-conversational call type %s", call_type)
            return data
        return await self.call_cato_guardrail(
            data,
            hook="pre_call",
            key_alias=user_api_key_dict.key_alias,
            user_email=self._resolve_cato_user_email(user_api_key_dict),
        )

    async def async_moderation_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        call_type: CallTypesLiteral,
    ) -> Exception | str | dict[str, object] | None:
        verbose_proxy_logger.debug("Inside Cato Moderation Hook")
        if is_non_conversational_call_type(call_type) and not self.inspect_embeddings:
            verbose_proxy_logger.debug("Cato: skipping non-conversational call type %s", call_type)
            return data
        return await self.call_cato_guardrail(
            data,
            hook="moderation",
            key_alias=user_api_key_dict.key_alias,
            user_email=self._resolve_cato_user_email(user_api_key_dict),
        )

    @classmethod
    def _inspection_messages(cls, data: dict) -> list[object]:
        """Flatten multimodal list ``content`` into plain text so Cato inspects
        every text fragment. Chat ``messages`` stay 1:1 with the request so
        redacted results map back by index, and every other field the proxy
        forwards to the model (Responses-API ``input``/``instructions``, legacy
        completion ``prompt`` and tool/function/``response_format`` schema strings)
        is appended as synthetic messages so blocked text cannot bypass inspection
        by hiding in one of them."""
        flattened: Final[list[object]] = []
        for message in data.get("messages") or []:
            if isinstance(message, dict) and isinstance(message.get("content"), list):
                parts = build_inspection_messages({"messages": [message]})
                flattened.append({**message, "content": parts[0]["content"] if parts else ""})
            else:
                flattened.append(message)
        for _field, messages in cls._extra_inspection_sources(data):
            flattened.extend(messages)
        return flattened

    @staticmethod
    def _prompt_inspection_messages(prompt: object) -> Sequence[Mapping[str, str]]:
        """Synthetic user messages for a legacy completion ``prompt`` (a string
        or a list of string prompts)."""
        if isinstance(prompt, str):
            return [{"role": "user", "content": prompt}] if prompt else []
        if isinstance(prompt, list):
            return [{"role": "user", "content": part} for part in prompt if isinstance(part, str) and part]
        return []

    @staticmethod
    def _iter_schema_string_refs(data: Mapping[str, object]):
        """Yield ``(container, key)`` for every non-empty schema string the proxy
        forwards to the model inside tool/function and structured-output schemas:
        each ``tools[].function`` and legacy ``functions[]`` entry plus the
        ``response_format`` JSON schema, walked recursively for the free-text and
        value strings a caller could hide blocked text in (``description``,
        ``title``, ``const``, ``default`` and every ``enum``/``examples`` item).
        Blocked text in any of them must be inspected and redacted like any other
        prompt."""
        scalar_keys: Final = ("description", "title", "const", "default")
        list_keys: Final = ("enum", "examples")

        stack: Final[list[object]] = []
        for tool in iter_items(data.get("tools") or ()):
            if isinstance(tool, dict) and isinstance(tool.get("function"), dict):
                stack.append(tool["function"])
        for function in iter_items(data.get("functions") or ()):
            if isinstance(function, dict):
                stack.append(function)
        response_format: Final = data.get("response_format")
        if isinstance(response_format, dict):
            stack.append(response_format)
        stack.reverse()

        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                for key in scalar_keys:
                    value = node.get(key)
                    if isinstance(value, str) and value:
                        yield node, key
                for key in list_keys:
                    items = node.get(key)
                    if isinstance(items, list):
                        for idx, item in enumerate(items):
                            if isinstance(item, str) and item:
                                yield items, idx
                stack.extend(reversed(list(node.values())))
            elif isinstance(node, list):
                stack.extend(reversed(node))

    @classmethod
    def _extra_inspection_sources(cls, data: Mapping[str, object]) -> Sequence[tuple[str, Sequence[Mapping[str, str]]]]:
        """Text the proxy forwards to the model outside chat ``messages``:
        Responses-API ``input`` and ``instructions``, legacy completion
        ``prompt`` and tool/function/``response_format`` schema strings. Returned
        as ``(field, messages)`` in a fixed order so the anonymize path can slice
        redactions back to the field they came from."""
        sources: Final[list[tuple[str, Sequence[Mapping[str, str]]]]] = []
        input_messages: Final = build_inspection_messages({"input": data.get("input")})
        if input_messages:
            sources.append(("input", input_messages))
        instructions: Final = data.get("instructions")
        if isinstance(instructions, str) and instructions:
            sources.append(("instructions", [{"role": "system", "content": instructions}]))
        prompt_messages: Final = cls._prompt_inspection_messages(data.get("prompt"))
        if prompt_messages:
            sources.append(("prompt", prompt_messages))
        schema_strings: Final = [
            {"role": "system", "content": container[key]} for container, key in cls._iter_schema_string_refs(data)
        ]
        if schema_strings:
            sources.append(("schema_strings", schema_strings))
        commentary_messages: Final = tuple(
            {"role": "assistant", "content": note} for _, note in cls._commentary_message_refs(data)
        )
        return (*sources, *((("commentary", commentary_messages),) if commentary_messages else ()))

    @staticmethod
    def _commentary_message_refs(data: Mapping[str, object]) -> Iterator[tuple[object, str]]:
        for message in iter_items(data.get("messages") or ()):
            if note := message_commentary(message):
                yield message, note

    async def call_cato_guardrail(
        self,
        data: dict,
        hook: str,
        key_alias: str | None,
        user_email: str | None = None,
    ) -> dict[str, object]:
        call_id: Final = data.get("litellm_call_id")
        headers: Final = self._build_cato_headers(
            hook=hook,
            key_alias=key_alias,
            user_email=user_email,
            litellm_call_id=call_id,
        )
        response: Final = await self.async_handler.post(
            f"{self.api_base}/fw/v1/analyze",
            headers=headers,
            json={"messages": self._inspection_messages(data)},
            timeout=self.timeout,
        )
        response.raise_for_status()
        res: Final[_CatoAnalyzeResponse] = response.json()
        required_action: Final = res.get("required_action")
        action_type: Final = required_action and required_action.get("action_type", None)
        if action_type is None:
            verbose_proxy_logger.debug("Cato: No required action specified")
            return data
        if action_type == "monitor_action":
            verbose_proxy_logger.info("Cato: monitor action")
        elif action_type == "block_action" and required_action is not None:
            self._handle_block_action(res.get("analysis_result", {}), required_action)
        elif action_type == "anonymize_action":
            return self._anonymize_request(res, data)
        else:
            verbose_proxy_logger.error("Cato: %s action", action_type)
        return data

    def _handle_block_action(
        self,
        analysis_result: _CatoAnalysisResult,
        required_action: _CatoRequiredAction,
    ) -> None:
        detection_message: Final = required_action.get("detection_message", None)
        verbose_proxy_logger.info(
            "Cato: Violation detected enabled policies: {policies}".format(
                policies=list(analysis_result.get("policy_drill_down", {}).keys()),
            ),
        )
        raise HTTPException(status_code=400, detail=detection_message)

    def _anonymize_request(self, res: _CatoAnalyzeResponse, data: dict) -> dict[str, object]:
        verbose_proxy_logger.info("Cato: anonymize action")
        redacted_chat: Final = res.get("redacted_chat")
        if not redacted_chat:
            return data
        redacted_messages: Final = redacted_chat.get("all_redacted_messages") or []
        original_messages: Final = data.get("messages")
        sources: Final = self._extra_inspection_sources(data)
        if is_string_batch_input(data) and len(redacted_messages) != sum(len(messages) for _, messages in sources):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Cato: anonymize action returned a redacted batch of a different "
                    "size than the inspected input, so the request cannot be rewritten "
                    "without forwarding unredacted text."
                ),
            )
        offset = 0
        if original_messages:
            data["messages"] = [
                (
                    {**original, "content": redacted_messages[idx]["content"]}
                    if idx < len(redacted_messages) and redacted_messages[idx].get("content") is not None
                    else original
                )
                for idx, original in enumerate(original_messages)
            ]
            offset = len(original_messages)
        for field, messages in sources:
            redacted_slice = redacted_messages[offset : offset + len(messages)]
            offset += len(messages)
            if not self._apply_extra_redaction(data, field, redacted_slice):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Cato: anonymize action returned a redacted batch of a different "
                        "size than the inspected input, so the request cannot be rewritten "
                        "without forwarding unredacted text."
                    ),
                )
        return data

    @classmethod
    def _apply_extra_redaction(
        cls, data: dict[str, object], field: str, redacted: Sequence[Mapping[str, object]]
    ) -> bool:
        if field == "commentary":
            targets: Final = tuple(cls._commentary_message_refs(data))
            if len(targets) != len(redacted) or any(not isinstance(item.get("content"), str) for item in redacted):
                return False
            for (message, _), replacement in zip(targets, redacted):
                if isinstance(text := replacement.get("content"), str):
                    write_message_commentary(message, text)
            return True
        if field == "input":
            input_only: Final = {"input": data["input"]}
            if not redacted:
                return not is_string_batch_input(input_only)
            if not apply_redacted_messages_back(input_only, redacted):
                return False
            data["input"] = input_only["input"]
            return True
        if not redacted:
            return True
        if field == "instructions":
            if redacted[0].get("content") is not None:
                data["instructions"] = redacted[0]["content"]
        elif field == "prompt":
            cls._apply_prompt_redaction(data, redacted)
        elif field == "schema_strings":
            cls._apply_schema_string_redaction(data, redacted)
        return True

    @classmethod
    def _apply_schema_string_redaction(
        cls, data: Mapping[str, object], redacted: Sequence[Mapping[str, object]]
    ) -> None:
        redactions: Final = iter(redacted)
        for container, key in cls._iter_schema_string_refs(data):
            replacement = next(redactions, None)
            if replacement is not None and replacement.get("content") is not None:
                container[key] = replacement["content"]

    @staticmethod
    def _apply_prompt_redaction(data: dict[str, object], redacted: Sequence[Mapping[str, object]]) -> None:
        contents: Final = [m.get("content") for m in redacted if isinstance(m, dict)]
        prompt: Final = data.get("prompt")
        if isinstance(prompt, str):
            if contents and contents[0] is not None:
                data["prompt"] = contents[0]
            return
        if isinstance(prompt, list):
            new_prompt: Final = list(prompt)
            redactions: Final = iter(contents)
            for idx, part in enumerate(new_prompt):
                if isinstance(part, str) and part:
                    replacement = next(redactions, None)
                    if replacement is not None:
                        new_prompt[idx] = replacement
            data["prompt"] = new_prompt

    async def call_cato_guardrail_on_output(
        self,
        request_data: dict,
        output: str,
        hook: str,
        key_alias: str | None,
        user_email: str | None = None,
    ) -> _CatoOutputRedaction | None:
        call_id: Final = request_data.get("litellm_call_id")
        inspection_messages: Final = self._inspection_messages(request_data)
        assistant_index: Final = len(inspection_messages)
        response: Final = await self.async_handler.post(
            f"{self.api_base}/fw/v1/analyze",
            headers=self._build_cato_headers(
                hook=hook,
                key_alias=key_alias,
                user_email=user_email,
                litellm_call_id=call_id,
            ),
            json={"messages": inspection_messages + [{"role": "assistant", "content": output}]},
            timeout=self.timeout,
        )
        response.raise_for_status()
        res: Final[_CatoAnalyzeResponse] = response.json()
        required_action: Final = res.get("required_action")
        action_type: Final = required_action and required_action.get("action_type", None)
        if action_type == "block_action" and required_action is not None:
            self._handle_block_action_on_output(res.get("analysis_result", {}), required_action)
        redacted_chat: Final = res.get("redacted_chat", None)

        if action_type and action_type == "anonymize_action" and redacted_chat:
            all_redacted: Final = redacted_chat.get("all_redacted_messages") or []
            if assistant_index < len(all_redacted):
                redacted_output: Final = all_redacted[assistant_index].get("content")
                if redacted_output is not None:
                    return {"redacted_output": redacted_output}
        return None

    def _handle_block_action_on_output(
        self,
        analysis_result: _CatoAnalysisResult,
        required_action: _CatoRequiredAction,
    ) -> None:
        detection_message: Final = required_action.get("detection_message", None)
        verbose_proxy_logger.info(
            "Cato: detected: {detected}, enabled policies: {policies}".format(
                detected=True,
                policies=list(analysis_result.get("policy_drill_down", {}).keys()),
            ),
        )
        raise HTTPException(status_code=400, detail=detection_message)

    def _build_cato_headers(
        self,
        *,
        hook: str,
        key_alias: str | None,
        user_email: str | None,
        litellm_call_id: str | None,
    ):
        """
        A helper function to build the http headers that are required by Cato guardrails.
        """
        return (
            {
                "Authorization": f"Bearer {self.api_key}",
                # Used by Cato Networks to apply only the guardrails that should be applied in a specific request phase.
                "x-cato-litellm-hook": hook,
                # Used by Cato Networks to track LiteLLM version and provide backward compatibility.
                "x-cato-litellm-version": litellm_version,
            }
            # Used by Cato Networks to track together single call input and output
            | ({"x-cato-call-id": litellm_call_id} if litellm_call_id else {})
            # Used by Cato Networks to track guardrails violations by user.
            | ({"x-cato-user-email": user_email} if user_email else {})
            | (
                {
                    # Used by Cato Networks apply only the guardrails that are associated with the key alias.
                    "x-cato-gateway-key-alias": key_alias,
                }
                if key_alias
                else {}
            )
        )

    @staticmethod
    def _output_fragments(message: Message) -> Sequence[tuple[_OutputTarget, str]]:
        """Assistant text the proxy returns to the caller: ``content`` plus every
        tool call's ``function.arguments`` string, Claude's server tool calls first,
        each tagged with where a redaction must be written back. ``content`` is only
        included when present so a tool-call-only choice keeps its ``None`` content
        (the text-vs-tool-call signal downstream consumers rely on) while its
        arguments are still inspected."""
        content: Final[tuple[tuple[_OutputTarget, str], ...]] = (
            () if message.content is None else ((("content", None), message.content),)
        )
        commentary: Final = message_commentary(message)
        note: Final[tuple[tuple[_OutputTarget, str], ...]] = ((("commentary", None), commentary),) if commentary else ()
        return (
            *content,
            *note,
            *CatoNetworksGuardrail._tool_call_fragments("server_tool_call", anthropic_server_tool_calls(message)),
            *CatoNetworksGuardrail._tool_call_fragments("tool_call", message.tool_calls or ()),
        )

    @staticmethod
    def _tool_call_fragments(
        kind: _ToolCallKind, tool_calls: Sequence[object]
    ) -> tuple[tuple[tuple[_ToolCallKind, int], str], ...]:
        return tuple(
            ((kind, idx), arguments)
            for idx, arguments in enumerate(
                getattr(getattr(tool_call, "function", None), "arguments", None) for tool_call in tool_calls
            )
            if isinstance(arguments, str) and arguments
        )

    @staticmethod
    def _apply_output_fragment(message: Message, target: _OutputTarget, redacted: str) -> None:
        match target:
            case ("content", _):
                message.content = redacted
            case ("commentary", _):
                write_message_commentary(message, redacted)
            case ("server_tool_call", int() as idx):
                write_anthropic_server_tool_call_arguments(message, idx, redacted)
            case (_, idx):
                require_attributes(
                    subscript(message.tool_calls, idx), _FunctionToolCall, "function"
                ).function.arguments = redacted

    @staticmethod
    def _responses_output_field(item: object, key: str) -> str | Sequence[object] | None:
        return item.get(key) if isinstance(item, dict) else getattr(item, key, None)

    @classmethod
    def _responses_output_fragments(cls, response: ResponsesAPIResponse) -> Sequence[tuple[object, str, str]]:
        """Assistant text the Responses API returns to the caller: every
        ``output_text`` content block plus every function-call ``arguments``
        and custom-tool-call ``input`` string, each paired with the ``(container, key)`` a Cato redaction is
        written back to. Output items and their content may be pydantic objects
        or plain dicts, so both access patterns are handled."""
        fragments: Final[list[tuple[object, str, str]]] = []
        for item in response.output or []:
            item_type = cls._responses_output_field(item, "type")
            if item_type in ("function_call", "custom_tool_call"):
                key = "arguments" if item_type == "function_call" else "input"
                arguments = cls._responses_output_field(item, key)
                if isinstance(arguments, str) and arguments:
                    fragments.append((item, key, arguments))
            elif item_type == "message":
                for content in cls._responses_output_field(item, "content") or []:
                    if cls._responses_output_field(content, "type") != "output_text":
                        continue
                    text = cls._responses_output_field(content, "text")
                    if isinstance(text, str) and text:
                        fragments.append((content, "text", text))
        return fragments

    @staticmethod
    def _apply_responses_output_fragment(container: object, key: str, redacted: object) -> None:
        if isinstance(container, dict):
            container[key] = redacted
        else:
            setattr(container, key, redacted)

    @staticmethod
    def _responses_hosted_web_calls(response: ResponsesAPIResponse) -> Iterator[tuple[object, str]]:
        for item in attribute_items(response, "output"):
            hosted_arguments = hosted_web_tool_arguments(item)
            if hosted_arguments:
                yield item, hosted_arguments

    async def _inspect_output_text(
        self,
        data: dict[str, object],
        text: str,
        user_api_key_dict: UserAPIKeyAuth,
        user_email: str | None,
    ) -> str | None:
        """Run the Cato output guardrail on a single assistant text fragment.
        Raises on a block action and returns the redacted replacement, or
        ``None`` when the fragment must be left unchanged."""
        cato_output_guardrail_result: Final = await self.call_cato_guardrail_on_output(
            data,
            text,
            hook="output",
            key_alias=user_api_key_dict.key_alias,
            user_email=user_email,
        )
        if cato_output_guardrail_result:
            return cato_output_guardrail_result.get("redacted_output")
        return None

    async def async_post_call_success_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        response: LLMResponseTypes,
    ) -> LLMResponseTypes:
        user_email: Final = self._resolve_cato_user_email(user_api_key_dict)
        if isinstance(response, ModelResponse) and response.choices:
            for choice in response.choices:
                if not isinstance(choice, Choices):
                    continue
                for target, text in self._output_fragments(choice.message):
                    redacted_output = await self._inspect_output_text(data, text, user_api_key_dict, user_email)
                    if redacted_output is not None:
                        self._apply_output_fragment(choice.message, target, redacted_output)
        elif isinstance(response, ResponsesAPIResponse):
            for container, key, text in self._responses_output_fragments(response):
                redacted_output = await self._inspect_output_text(data, text, user_api_key_dict, user_email)
                if redacted_output is not None:
                    self._apply_responses_output_fragment(container, key, redacted_output)
            for item, hosted_arguments in self._responses_hosted_web_calls(response):
                redacted_output = await self._inspect_output_text(data, hosted_arguments, user_api_key_dict, user_email)
                if redacted_output is not None:
                    self._apply_responses_output_fragment(
                        item, "action", message_field(with_web_search_call_arguments(item, redacted_output), "action")
                    )
        return response

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterable[object],
        request_data: dict,
    ) -> AsyncGenerator[ModelResponseStream, None]:
        from litellm.proxy.proxy_server import StreamingCallbackError

        user_email: Final = self._resolve_cato_user_email(user_api_key_dict)
        call_id: Final = request_data.get("litellm_call_id")
        async with connect(
            f"{self.ws_api_base}/fw/v1/analyze/stream",
            additional_headers=self._build_cato_headers(
                hook="output",
                key_alias=user_api_key_dict.key_alias,
                user_email=user_email,
                litellm_call_id=call_id,
            ),
            **self._ws_connect_ssl_kwargs,
        ) as websocket:
            sender: Final = asyncio.create_task(self.forward_the_stream_to_cato(websocket, response))
            rewritten_notes: frozenset[object] = frozenset()  # rebind-ok: the choices whose note Cato rewrote
            try:
                while True:
                    raw_message = await self._await_cato_message(websocket, sender)
                    result: SupportsGet = require_get(_DECODED_JSON.validate_python(json.loads(raw_message)))
                    if verified_chunk := result.get("verified_chunk"):
                        chunk = ModelResponseStream.model_validate(verified_chunk)
                        notes_before = chunk_notes(chunk)
                        checked = await self._checked_stream_commentary(chunk, request_data, user_api_key_dict)
                        rewritten_notes = drop_citations_of_rewritten_notes(checked, notes_before, rewritten_notes)
                        yield checked
                        continue
                    if result.get("done"):
                        return
                    if blocking_message := result.get("blocking_message"):
                        raise StreamingCallbackError(blocking_message)
                    verbose_proxy_logger.error("Unknown message received from Cato: %s", result)
                    return
            finally:
                await self._cancel_background_task(sender)

    async def _checked_stream_commentary(
        self, chunk: ModelResponseStream, request_data: dict[str, object], user_api_key_dict: UserAPIKeyAuth
    ) -> ModelResponseStream:
        for choice in chunk.choices:
            if not (note := message_commentary(choice.delta)):
                continue
            if (masked_note := await self._inspect_stream_note(request_data, note, user_api_key_dict)) is not None:
                write_message_commentary(choice.delta, masked_note)
        return chunk

    async def _inspect_stream_note(
        self, request_data: dict[str, object], note: str, user_api_key_dict: UserAPIKeyAuth
    ) -> str | None:
        try:
            return await self._inspect_output_text(
                request_data, note, user_api_key_dict, self._resolve_cato_user_email(user_api_key_dict)
            )
        except HTTPException as exc:
            if exc.status_code != 400:
                raise
            from litellm.proxy.proxy_server import StreamingCallbackError

            raise StreamingCallbackError(exc.detail) from exc

    async def _await_cato_message(self, websocket: ClientConnection, sender: asyncio.Task[None]) -> str | bytes:
        """Wait for the next Cato message, surfacing a dead forwarding task instead of blocking."""
        from litellm.proxy.proxy_server import StreamingCallbackError

        recv_task: Final = asyncio.ensure_future(websocket.recv())
        pending: Final = {recv_task, sender} if not sender.done() else {recv_task}
        await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        if sender.done() and (sender_exc := sender.exception()) is not None:
            await self._cancel_background_task(recv_task)
            raise StreamingCallbackError("Cato guardrail upstream stream failed") from sender_exc
        try:
            return await recv_task
        except ConnectionClosed as exc:
            raise StreamingCallbackError("Cato guardrail connection closed unexpectedly") from exc

    async def forward_the_stream_to_cato(
        self,
        websocket: ClientConnection,
        response_iter: AsyncIterable[object],
    ) -> None:
        async for chunk in response_iter:
            if isinstance(chunk, BaseModel):
                chunk = chunk.model_dump_json()
            elif not isinstance(chunk, (str, bytes)):
                chunk = json.dumps(chunk)
            await websocket.send(chunk)
        await websocket.send(json.dumps({"done": True}))

    @staticmethod
    def get_config_model() -> type["GuardrailConfigModel[BaseModel]"] | None:
        from litellm.types.proxy.guardrails.guardrail_hooks.cato_networks import (
            CatoNetworksGuardrailConfigModel,
        )

        return CatoNetworksGuardrailConfigModel
