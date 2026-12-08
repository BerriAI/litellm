"""Support for Azure OpenAI gpt-5 model family."""

from collections.abc import Collection, Mapping
from typing import ClassVar, Final

import litellm
from litellm._logging import WarningLogger, verbose_logger
from litellm.llms.openai.chat.gpt_reasoning_transformation import (
    ModelMapKey,
    OpenAIGPT5Config,
    is_chat_latest_name,
)
from litellm.types.llms.openai import AllMessageValues

from .gpt_transformation import AzureOpenAIConfig

AZURE_GPT5_DEPLOYMENT_PARAMS: Final = ("tool_choice",)
AZURE_CHAT_LATEST_DEPLOYMENT_PARAMS: Final = ("tool_choice", "user")
AZURE_LOGPROB_PARAMS: Final = ("logprobs", "top_logprobs")


class AzureOpenAIGPT5Config(AzureOpenAIConfig, OpenAIGPT5Config):
    """Azure specific handling for gpt-5 models.

    reasoning_effort none joins xhigh as opt-in here: Azure rejected it on every gpt-5
    deployment before gpt-5.1 (https://github.com/BerriAI/litellm/issues/16704), and a deployment
    name the map never heard of must not forward it. See
    https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/reasoning
    """

    GPT5_SERIES_ROUTE = "gpt5_series/"
    OPT_IN_REASONING_EFFORTS: ClassVar[frozenset[str]] = frozenset(("xhigh", "none"))
    LOOKS_UP_BASE_MODEL: ClassVar[bool] = True
    MODEL_MAP_PROVIDER: ClassVar[str] = "azure"

    @classmethod
    def _model_map_lookup_name(cls, model: str) -> str:
        """Normalise an Azure routing name to its cost-map key.

        Neither ``gpt5_series/gpt-5.1`` nor a bare ``gpt-5.1`` is a key in
        model_prices_and_context_window.json; ``azure/gpt-5.1`` is. Overriding the shared
        resolver rather than one lookup means the supports, explicitly-disabled and
        default-effort answers all read the same entry.

        An ``azure_ai/`` name reaches this config when ``get_llm_provider`` re-routes a Foundry
        deployment on an OpenAI-v1 host to the azure provider with the prefix intact. It is the
        same product the azure_ai config reads ``azure_ai/<model>`` for, so that row answers when
        the map carries it, and the azure/ twin when it does not.
        """
        if model.startswith(cls.GPT5_SERIES_ROUTE):
            return "azure/" + model[len(cls.GPT5_SERIES_ROUTE) :]
        if model.startswith("azure/"):
            return model
        if model.startswith("azure_ai/"):
            return model if model in litellm.model_cost else "azure/" + model.removeprefix("azure_ai/")
        return "azure/" + model

    @classmethod
    def _model_map_key(cls, model: str) -> ModelMapKey:
        lookup_name: Final = cls._model_map_lookup_name(model)
        return ModelMapKey(lookup_name, "azure_ai" if lookup_name.startswith("azure_ai/") else cls.MODEL_MAP_PROVIDER)

    @classmethod
    def _is_gpt_5_model_name(cls, model: str) -> bool:
        return super()._is_gpt_5_model_name(model) or "gpt5_series" in model

    def get_supported_openai_params(self, model: str) -> list[str]:
        """Get supported parameters for Azure OpenAI GPT-5 models.

        Azure OpenAI GPT-5.2/5.4 models support logprobs, unlike OpenAI's GPT-5.
        This overrides the parent class to add logprobs support back for gpt-5.2+.

        Reference:
        - Tested with Azure OpenAI GPT-5.2 (api-version: 2025-01-01-preview)
        - Azure returns logprobs successfully despite Microsoft's general
          documentation stating reasoning models don't support it.
        """
        params = OpenAIGPT5Config.get_supported_openai_params(self, model=model)

        # Azure supports tool_choice for GPT-5 deployments (and user for chat-latest ones), but the base
        # GPT-5 config can drop them when the deployment name isn't in the OpenAI model registry.
        deployment_params: Final = (
            AZURE_CHAT_LATEST_DEPLOYMENT_PARAMS if is_chat_latest_name(model) else AZURE_GPT5_DEPLOYMENT_PARAMS
        )

        # Only gpt-5.2+ has been verified to support logprobs on Azure.
        # The base OpenAI class includes logprobs for gpt-5.1+, but Azure
        # hasn't verified support for gpt-5.1, so remove them unless gpt-5.2/5.4+.
        supports_logprobs: Final = self.is_model_gpt_5_2_model(model)
        if self._supports_reasoning_effort_level(model, "none") and not supports_logprobs:
            params = [p for p in params if p not in AZURE_LOGPROB_PARAMS]
        azure_params: Final = (*deployment_params, *AZURE_LOGPROB_PARAMS) if supports_logprobs else deployment_params
        missing_azure_params: Final = tuple(param for param in azure_params if param not in params)
        params.extend(missing_azure_params)

        return params

    def map_openai_params(
        self,
        non_default_params: dict[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
        api_version: str = "",
        *,
        declared_reasoning_efforts: Collection[str] | None = None,
        reasoning_drop_logger: WarningLogger = verbose_logger,
    ) -> dict[str, object]:
        return OpenAIGPT5Config.map_openai_params(
            self,
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=drop_params,
            declared_reasoning_efforts=declared_reasoning_efforts,
            reasoning_drop_logger=reasoning_drop_logger,
        )

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: Mapping[str, object],
        headers: dict[str, object],
    ) -> dict[str, object]:
        model = model.replace(self.GPT5_SERIES_ROUTE, "")
        return super().transform_request(
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )
