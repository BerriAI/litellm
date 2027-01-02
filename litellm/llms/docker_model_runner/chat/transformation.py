"""
Translates from OpenAI's `/v1/chat/completions` to Docker Model Runner's `/engines/v1/chat/completions`

Docker Model Runner API Reference: https://docs.docker.com/ai/model-runner/api-reference/
"""

from collections.abc import Coroutine, Mapping
from typing import Final, Literal, overload

from pydantic import TypeAdapter

from litellm.litellm_core_utils.prompt_templates.common_utils import (
    handle_messages_with_content_list_to_str_conversion,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues

from ...openai.chat.gpt_transformation import OpenAIGPTConfig

_MESSAGE_OBJECT: Final = TypeAdapter(dict[str, object])
_CONTENT_BLOCKS: Final = TypeAdapter(list[dict[str, object]])


class DockerModelRunnerChatConfig(OpenAIGPTConfig):
    @overload
    def _transform_messages(
        self,
        messages: list[AllMessageValues],  # mutable-ok: signature dictated by OpenAIGPTConfig
        model: str,
        is_async: Literal[True],
    ) -> Coroutine[object, object, list[AllMessageValues]]: ...

    @overload
    def _transform_messages(
        self,
        messages: list[AllMessageValues],
        model: str,
        is_async: Literal[False] = False,
    ) -> list[AllMessageValues]: ...

    @staticmethod
    def _has_multimodal_content(message: AllMessageValues) -> bool:
        message_data: Final = _MESSAGE_OBJECT.validate_python(message)
        message_content: Final = message_data.get("content")
        if not message_content or not isinstance(message_content, list):
            return False
        for block in _CONTENT_BLOCKS.validate_python(message_content):
            if (block_type := block.get("type")) is not None and block_type != "text":
                return True
            if block_type is None and "text" not in block:
                return True
        return False

    def _transform_messages(
        self,
        messages: list[AllMessageValues],  # mutable-ok: signature dictated by OpenAIGPTConfig
        model: str,
        is_async: bool = False,
    ) -> list[AllMessageValues] | Coroutine[object, object, list[AllMessageValues]]:
        text_only_messages: Final = [m for m in messages if not self._has_multimodal_content(m)]
        converted: Final = iter(handle_messages_with_content_list_to_str_conversion(text_only_messages))
        transformed: Final = [m if self._has_multimodal_content(m) else next(converted) for m in messages]

        if is_async:
            return super()._transform_messages(messages=transformed, model=model, is_async=True)
        return super()._transform_messages(messages=transformed, model=model, is_async=False)

    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        """
        Get API base and key for Docker Model Runner.

        Default API base: http://localhost:12434/engines/v1
        """
        resolved_api_base: Final = (
            api_base or get_secret_str("DOCKER_MODEL_RUNNER_API_BASE") or "http://localhost:12434/engines/v1"
        )
        dynamic_api_key: Final = api_key or get_secret_str("DOCKER_MODEL_RUNNER_API_KEY") or "dummy-key"
        return resolved_api_base, dynamic_api_key

    def get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str | None, str | None]:
        return self._get_openai_compatible_provider_info(api_base, api_key)

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: signature dictated by OpenAIGPTConfig
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: signature dictated by OpenAIGPTConfig
        default_headers: Final = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key or 'dummy-key'}",
        }
        return {**default_headers, **headers}

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        base_url: Final = (api_base or "http://localhost:12434/engines/v1").rstrip("/")
        return f"{base_url}/chat/completions"

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Get the supported OpenAI params for Docker Model Runner.

        Docker Model Runner is OpenAI-compatible and supports standard parameters.
        """
        return super().get_supported_openai_params(model=model)

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        """
        Map OpenAI parameters to Docker Model Runner parameters.

        Docker Model Runner is OpenAI-compatible, so most parameters map directly.
        """
        supported_openai_params: Final = self.get_supported_openai_params(model)
        for param, value in non_default_params.items():
            if param == "max_completion_tokens":
                optional_params["max_tokens"] = value  # rebind-ok: out-param store
            elif param in supported_openai_params:
                optional_params[param] = value  # rebind-ok: out-param store

        return optional_params
