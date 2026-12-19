from collections.abc import Coroutine, Mapping
from typing import Final, cast

import httpx
from openai import AsyncAzureOpenAI, AsyncOpenAI, AzureOpenAI, OpenAI

from litellm._logging import verbose_logger
from litellm.llms.azure.common_utils import BaseAzureLLM
from litellm.llms.openai.common_utils import asend_create_without_duplicates, send_create_without_duplicates
from litellm.llms.openai.fine_tuning.handler import (
    OpenAIFineTuningAPI,
    acreate_job_once,
    create_job_once,
    litellm_fine_tuning_job_from_response,
)
from litellm.types.llms.openai import CreateFineTuningJobRequest
from litellm.types.utils import LiteLLMFineTuningJob

_SUPERVISED_TRAINING: Final = 1


class AzureOpenAIFineTuningAPI(OpenAIFineTuningAPI, BaseAzureLLM):
    """
    AzureOpenAI methods to support fine tuning, inherits from OpenAIFineTuningAPI.
    """

    @staticmethod
    def _with_training_type(create_fine_tuning_job_data: CreateFineTuningJobRequest) -> CreateFineTuningJobRequest:
        """
        Azure requires trainingType in extra_body. Default to 1 (supervised) if omitted.
        """
        extra_body: Final = create_fine_tuning_job_data.get("extra_body") or {}
        if extra_body.get("trainingType") is not None or create_fine_tuning_job_data.get("trainingType") is not None:
            return create_fine_tuning_job_data
        verbose_logger.debug("Azure fine-tuning: defaulting trainingType=1 (supervised)")
        return {**create_fine_tuning_job_data, "extra_body": {**extra_body, "trainingType": _SUPERVISED_TRAINING}}

    async def acreate_fine_tuning_job(
        self,
        create_fine_tuning_job_data: CreateFineTuningJobRequest,
        openai_client: AsyncOpenAI | AsyncAzureOpenAI,
    ) -> LiteLLMFineTuningJob:
        response: Final = await asend_create_without_duplicates(
            openai_client, create_fine_tuning_job_data, acreate_job_once
        )
        return litellm_fine_tuning_job_from_response(response, is_azure=True)

    async def acancel_fine_tuning_job(
        self,
        fine_tuning_job_id: str,
        openai_client: AsyncOpenAI | AsyncAzureOpenAI,
    ) -> LiteLLMFineTuningJob:
        response: Final = await openai_client.fine_tuning.jobs.cancel(fine_tuning_job_id=fine_tuning_job_id)
        return litellm_fine_tuning_job_from_response(response, is_azure=True)

    async def aretrieve_fine_tuning_job(
        self,
        fine_tuning_job_id: str,
        openai_client: AsyncOpenAI | AsyncAzureOpenAI,
    ) -> LiteLLMFineTuningJob:
        response: Final = await openai_client.fine_tuning.jobs.retrieve(fine_tuning_job_id=fine_tuning_job_id)
        return litellm_fine_tuning_job_from_response(response, is_azure=True)

    def create_fine_tuning_job(
        self,
        _is_async: bool,
        create_fine_tuning_job_data: CreateFineTuningJobRequest,
        api_key: str | None,
        api_base: str | None,
        api_version: str | None,
        timeout: float | httpx.Timeout,
        max_retries: int | None,
        organization: str | None,
        client: OpenAI | AsyncOpenAI | AzureOpenAI | AsyncAzureOpenAI | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> LiteLLMFineTuningJob | Coroutine[object, object, LiteLLMFineTuningJob]:
        request: Final = self._with_training_type(create_fine_tuning_job_data)
        openai_client: Final[OpenAI | AsyncOpenAI | AzureOpenAI | AsyncAzureOpenAI | None] = self.get_openai_client(
            api_key=api_key,
            api_base=api_base,
            timeout=timeout,
            max_retries=max_retries,
            organization=organization,
            client=client,
            _is_async=_is_async,
            api_version=api_version,
            litellm_params=litellm_params,
        )
        if openai_client is None:
            raise ValueError(
                "Azure OpenAI client is not initialized. Make sure api_key is passed or AZURE_API_KEY is set in the environment."
            )

        if _is_async is True:
            if not isinstance(openai_client, (AsyncOpenAI, AsyncAzureOpenAI)):
                raise ValueError(
                    "OpenAI client is not an instance of AsyncOpenAI. Make sure you passed an AsyncOpenAI client."
                )
            return self.acreate_fine_tuning_job(create_fine_tuning_job_data=request, openai_client=openai_client)

        verbose_logger.debug("creating fine tuning job, args= %s", request)
        response: Final = send_create_without_duplicates(cast(OpenAI, openai_client), request, create_job_once)
        return litellm_fine_tuning_job_from_response(response, is_azure=True)

    def cancel_fine_tuning_job(
        self,
        _is_async: bool,
        fine_tuning_job_id: str,
        api_key: str | None,
        api_base: str | None,
        api_version: str | None,
        timeout: float | httpx.Timeout,
        max_retries: int | None,
        organization: str | None,
        client: OpenAI | AsyncOpenAI | AzureOpenAI | AsyncAzureOpenAI | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> LiteLLMFineTuningJob | Coroutine[object, object, LiteLLMFineTuningJob]:
        openai_client: Final[OpenAI | AsyncOpenAI | AzureOpenAI | AsyncAzureOpenAI | None] = self.get_openai_client(
            api_key=api_key,
            api_base=api_base,
            timeout=timeout,
            max_retries=max_retries,
            organization=organization,
            client=client,
            _is_async=_is_async,
            api_version=api_version,
            litellm_params=litellm_params,
        )
        if openai_client is None:
            raise ValueError(
                "Azure OpenAI client is not initialized. Make sure api_key is passed or AZURE_API_KEY is set in the environment."
            )

        if _is_async is True:
            if not isinstance(openai_client, (AsyncOpenAI, AsyncAzureOpenAI)):
                raise ValueError(
                    "OpenAI client is not an instance of AsyncOpenAI. Make sure you passed an AsyncOpenAI client."
                )
            return self.acancel_fine_tuning_job(
                fine_tuning_job_id=fine_tuning_job_id,
                openai_client=openai_client,
            )

        response: Final = cast(OpenAI, openai_client).fine_tuning.jobs.cancel(fine_tuning_job_id=fine_tuning_job_id)
        return litellm_fine_tuning_job_from_response(response, is_azure=True)

    def retrieve_fine_tuning_job(
        self,
        _is_async: bool,
        fine_tuning_job_id: str,
        api_key: str | None,
        api_base: str | None,
        api_version: str | None,
        timeout: float | httpx.Timeout,
        max_retries: int | None,
        organization: str | None,
        client: OpenAI | AsyncOpenAI | AzureOpenAI | AsyncAzureOpenAI | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> LiteLLMFineTuningJob | Coroutine[object, object, LiteLLMFineTuningJob]:
        openai_client: Final[OpenAI | AsyncOpenAI | AzureOpenAI | AsyncAzureOpenAI | None] = self.get_openai_client(
            api_key=api_key,
            api_base=api_base,
            timeout=timeout,
            max_retries=max_retries,
            organization=organization,
            client=client,
            _is_async=_is_async,
            api_version=api_version,
            litellm_params=litellm_params,
        )
        if openai_client is None:
            raise ValueError(
                "Azure OpenAI client is not initialized. Make sure api_key is passed or AZURE_API_KEY is set in the environment."
            )

        if _is_async is True:
            if not isinstance(openai_client, (AsyncOpenAI, AsyncAzureOpenAI)):
                raise ValueError(
                    "OpenAI client is not an instance of AsyncOpenAI. Make sure you passed an AsyncOpenAI client."
                )
            return self.aretrieve_fine_tuning_job(
                fine_tuning_job_id=fine_tuning_job_id,
                openai_client=openai_client,
            )

        response: Final = cast(OpenAI, openai_client).fine_tuning.jobs.retrieve(fine_tuning_job_id=fine_tuning_job_id)
        return litellm_fine_tuning_job_from_response(response, is_azure=True)

    def get_openai_client(
        self,
        api_key: str | None,
        api_base: str | None,
        timeout: float | httpx.Timeout,
        max_retries: int | None,
        organization: str | None,
        client: OpenAI | AsyncOpenAI | AzureOpenAI | AsyncAzureOpenAI | None = None,
        _is_async: bool = False,
        api_version: str | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> OpenAI | AsyncOpenAI | AzureOpenAI | AsyncAzureOpenAI | None:
        # Override to use Azure-specific client initialization
        if isinstance(client, OpenAI) or isinstance(client, AsyncOpenAI):
            client = None

        return self.get_azure_openai_client(
            litellm_params=dict(litellm_params) if litellm_params is not None else None,
            api_key=api_key,
            api_base=api_base,
            api_version=api_version,
            client=client,
            _is_async=_is_async,
        )
