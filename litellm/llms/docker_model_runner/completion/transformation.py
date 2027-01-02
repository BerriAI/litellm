"""
Translates calls from OpenAI's `/v1/completions` endpoint to
Docker Model Runner's `/engines/v1/completions` endpoint.

Docker Model Runner API Reference: https://docs.docker.com/ai/model-runner/api-reference/
"""

from collections.abc import Mapping
from typing import Final

from litellm.llms.openai.completion.transformation import OpenAITextCompletionConfig
from litellm.llms.openai.completion.utils import (
    _transform_prompt,  # pyright: ignore[reportPrivateUsage]  # shared helper already imported by the fireworks_ai and together_ai completion transforms
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues, OpenAITextCompletionUserMessage


class DockerModelRunnerCompletionConfig(OpenAITextCompletionConfig):
    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        resolved_api_base: Final = (
            api_base or get_secret_str("DOCKER_MODEL_RUNNER_API_BASE") or "http://localhost:12434/engines/v1"
        )
        dynamic_api_key: Final = api_key or get_secret_str("DOCKER_MODEL_RUNNER_API_KEY") or "dummy-key"
        return resolved_api_base, dynamic_api_key

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        base_url: Final = api_base or "http://localhost:12434/engines/v1"
        return f"{base_url.rstrip('/')}/completions"

    def transform_text_completion_request(
        self,
        model: str,
        messages: list[AllMessageValues]  # mutable-ok: signature dictated by OpenAITextCompletionConfig
        | list[OpenAITextCompletionUserMessage],
        optional_params: dict[str, object],  # mutable-ok: signature dictated by OpenAITextCompletionConfig
        headers: dict[str, object],  # mutable-ok: signature dictated by OpenAITextCompletionConfig
    ) -> dict[str, object]:  # mutable-ok: provider transform contract returns a request payload
        prompt: Final = _transform_prompt(messages)
        return {
            "model": model,
            "prompt": prompt,
            **optional_params,
        }
