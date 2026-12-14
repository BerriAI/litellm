"""
Translate from OpenAI's `/v1/chat/completions` to VLLM's `/v1/chat/completions`
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict

import litellm
from litellm import verbose_logger
from litellm.constants import NON_LLM_CONNECTION_TIMEOUT, OPENAI_CHAT_COMPLETION_PARAMS
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.secret_managers.main import get_secret_bool, get_secret_str
from litellm.types.router import LiteLLM_Params
from litellm.utils import add_path_to_api_base

from ...openai.chat.gpt_transformation import OpenAIGPTConfig
from ..common_utils import discovered_model_info

if TYPE_CHECKING:
    from litellm.types.llms.openai import AllMessageValues


class _ProxyModel(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str


class _ProxyModelList(BaseModel):
    model_config = ConfigDict(frozen=True)

    data: tuple[_ProxyModel, ...]


class LiteLLMProxyChatConfig(OpenAIGPTConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:
        params_list: Final = super().get_supported_openai_params(model)
        params_list.extend(OPENAI_CHAT_COMPLETION_PARAMS)
        return params_list

    def _map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        supported_openai_params: Final = self.get_supported_openai_params(model)
        for param, value in non_default_params.items():
            if param == "thinking":
                optional_params.setdefault("extra_body", {})["thinking"] = value
            elif param in supported_openai_params:
                optional_params[param] = value
        return optional_params

    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        api_base = api_base or get_secret_str("LITELLM_PROXY_API_BASE")
        dynamic_api_key: Final = api_key or get_secret_str("LITELLM_PROXY_API_KEY")
        return api_base, dynamic_api_key

    def get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str | None, str | None]:
        return self._get_openai_compatible_provider_info(api_base, api_key)

    def get_models(self, api_key: str | None = None, api_base: str | None = None) -> list[str]:
        api_base, api_key = self._get_openai_compatible_provider_info(api_base, api_key)
        if api_base is None:
            raise ValueError("api_base not set for LiteLLM Proxy route. Set in env via `LITELLM_PROXY_API_BASE`")
        response: Final = litellm.module_level_client.client.get(
            url=add_path_to_api_base(api_base, "/v1/models"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=NON_LLM_CONNECTION_TIMEOUT,
        )
        response.raise_for_status()
        return [f"litellm_proxy/{model.id}" for model in _ProxyModelList.model_validate_json(response.content).data]

    @staticmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        return api_key or get_secret_str("LITELLM_PROXY_API_KEY")

    @staticmethod
    def should_use_litellm_proxy_by_default(
        litellm_params: LiteLLM_Params | None = None,
    ):
        """
        Returns True if litellm proxy should be used by default for a given request

        Issue: https://github.com/BerriAI/litellm/issues/10559

        Use case:
        - When using Google ADK, users want a flag to dynamically enable sending the request to litellm proxy or not
        - Allow the model name to be passed in original format and still use litellm proxy:
        "gemini/gemini-1.5-pro", "openai/gpt-4", "mistral/llama-2-70b-chat" etc.
        """
        import litellm

        if get_secret_bool("USE_LITELLM_PROXY") is True:
            return True
        if litellm_params and litellm_params.use_litellm_proxy is True:
            return True
        if litellm.use_litellm_proxy is True:
            return True
        return False

    @staticmethod
    def litellm_proxy_get_custom_llm_provider_info(
        model: str, api_base: str | None = None, api_key: str | None = None
    ) -> tuple[str, str, str | None, str | None]:
        """
        Force use litellm proxy for all models

        Issue: https://github.com/BerriAI/litellm/issues/10559

        Expected behavior:
        - custom_llm_provider will be 'litellm_proxy'
        - api_base = api_base OR LITELLM_PROXY_API_BASE
        - api_key = api_key OR LITELLM_PROXY_API_KEY

        Use case:
        - When using Google ADK, users want a flag to dynamically enable sending the request to litellm proxy or not
        -  Allow the model name to be passed in original format and still use litellm proxy:
        "gemini/gemini-1.5-pro", "openai/gpt-4", "mistral/llama-2-70b-chat" etc.

        Return model, custom_llm_provider, dynamic_api_key, api_base
        """
        import litellm

        custom_llm_provider: Final = "litellm_proxy"
        if model.startswith("litellm_proxy/"):
            model = model.split("/", 1)[1]

        (
            api_base,
            api_key,
        ) = litellm.LiteLLMProxyChatConfig()._get_openai_compatible_provider_info(api_base=api_base, api_key=api_key)

        return model, custom_llm_provider, api_key, api_base

    def look_up_model_info(
        self,
        model: str,
        api_base: str | None = None,
        api_key: str | None = None,
    ) -> Mapping[str, object] | None:
        resolved_base, resolved_key = self._get_openai_compatible_provider_info(api_base, api_key)
        return discovered_model_info(model=model, api_base=resolved_base, api_key=resolved_key)

    def _gated_optional_params(
        self,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, object]:
        if "reasoning_effort" not in optional_params:
            return optional_params
        raw_api_base: Final = litellm_params.get("api_base")
        raw_api_key: Final = litellm_params.get("api_key")
        api_base, api_key = self._get_openai_compatible_provider_info(
            raw_api_base if isinstance(raw_api_base, str) else None,
            raw_api_key if isinstance(raw_api_key, str) else None,
        )
        info: Final = discovered_model_info(model=model, api_base=api_base, api_key=api_key)
        if info is None or info.get("reasoning_effort_levels"):
            return optional_params
        if drops_unsupported_params(litellm_params.get("drop_params")):
            verbose_logger.warning(
                "Dropped reasoning_effort for model %s because the upstream proxy does not advertise reasoning_effort_levels.",
                model,
            )
            return {param: value for param, value in optional_params.items() if param != "reasoning_effort"}
        raise UnsupportedParamsError(
            message=(
                f"Model {model} declares no reasoning_effort_levels, so reasoning_effort is not forwarded. "
                "Set drop_params=True to drop it."
            ),
            model=model,
            llm_provider="litellm_proxy",
        )

    def transform_request(
        self,
        model: str,
        messages: list["AllMessageValues"],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        # don't transform the request
        return {
            "model": model,
            "messages": messages,
            **self._gated_optional_params(model, optional_params, litellm_params),
        }

    async def async_transform_request(
        self,
        model: str,
        messages: list["AllMessageValues"],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        # don't transform the request
        return {
            "model": model,
            "messages": messages,
            **self._gated_optional_params(model, optional_params, litellm_params),
        }
