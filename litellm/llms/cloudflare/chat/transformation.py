from collections.abc import Coroutine, Mapping
from dataclasses import replace
from typing import Final, Literal, overload

import httpx

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    handle_messages_with_text_only_content_lists_as_str,
)
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException, ChatCallTarget
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.secret_managers.main import (
    get_secret_str,
    normalize_nonempty_secret_str,
)
from litellm.types.llms.openai import AllMessageValues


class CloudflareError(BaseLLMException):
    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        self.message = message
        self.request = httpx.Request(method="POST", url="https://api.cloudflare.com")
        self.response = httpx.Response(status_code=status_code, request=self.request)
        super().__init__(
            status_code=status_code,
            message=message,
            request=self.request,
            response=self.response,
        )


class CloudflareChatConfig(OpenAIGPTConfig):
    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        stream: bool | None = None,
    ) -> str:
        return super().get_complete_url(
            api_base=self._resolve_api_base(api_base),
            api_key=api_key,
            model=model,
            optional_params=optional_params,
            litellm_params=litellm_params,
            stream=stream,
        )

    @staticmethod
    def _resolve_api_base(api_base: str | None) -> str:
        if not api_base:
            account_id: Final = normalize_nonempty_secret_str(get_secret_str("CLOUDFLARE_ACCOUNT_ID"))
            if account_id is None:
                raise ValueError(
                    "Missing CLOUDFLARE_ACCOUNT_ID - set CLOUDFLARE_ACCOUNT_ID in the environment or pass api_base explicitly"
                )
            return f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"
        trimmed: Final = api_base.rstrip("/")
        if trimmed.endswith("/ai/run"):
            verbose_logger.warning(
                "Cloudflare chat completions require the OpenAI-compatible '/ai/v1' endpoint; rewriting api_base ending in '/ai/run' to '/ai/v1'. Decision models continue to use the native Workers AI '/ai/run/{model}' endpoint."
            )
            return join_api_base(trimmed[: -len("/ai/run")], "ai/v1")
        return api_base

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        if api_key is None:
            raise ValueError(
                "Missing Cloudflare API Key - A call is being made to cloudflare but no key is set either in the environment variables or via params"
            )
        return super().validate_environment(
            headers=headers,
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            api_key=api_key,
            api_base=api_base,
        )

    @overload
    def _transform_messages(
        self,
        messages: list[AllMessageValues],  # mutable-ok: base signature
        model: str,
        is_async: Literal[True],
    ) -> Coroutine[object, object, list[AllMessageValues]]: ...  # mutable-ok: base signature

    @overload
    def _transform_messages(
        self,
        messages: list[AllMessageValues],  # mutable-ok: base signature
        model: str,
        is_async: Literal[False] = False,
    ) -> list[AllMessageValues]: ...  # mutable-ok: base signature

    def _transform_messages(
        self,
        messages: list[AllMessageValues],  # mutable-ok: base signature
        model: str,
        is_async: bool = False,
    ) -> list[AllMessageValues] | Coroutine[object, object, list[AllMessageValues]]:  # mutable-ok: base signature
        # Join after the base transform: it can leave a tool message with only its text parts.
        transform: Final = super()._transform_messages

        async def _async_transform() -> list[AllMessageValues]:  # mutable-ok: base signature
            transformed: Final = await transform(messages=messages, model=model, is_async=True)
            return list(handle_messages_with_text_only_content_lists_as_str(transformed))

        if is_async:
            return _async_transform()
        transformed: Final = transform(messages=messages, model=model, is_async=False)
        return list(handle_messages_with_text_only_content_lists_as_str(transformed))

    def get_error_class(
        self, error_message: str, status_code: int, headers: Mapping[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return CloudflareError(
            status_code=status_code,
            message=error_message,
        )

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return replace(
            target,
            api_key=target.api_key
            or litellm.cloudflare_api_key
            or litellm.api_key
            or get_secret_str("CLOUDFLARE_API_KEY"),
            api_base=target.api_base or litellm.api_base or get_secret_str("CLOUDFLARE_API_BASE"),
        )
