from collections.abc import Coroutine, Mapping
from typing import Final, cast

import httpx
from openai import NOT_GIVEN, AsyncAzureOpenAI, AsyncOpenAI, AzureOpenAI, OpenAI, omit
from openai.types.fine_tuning import FineTuningJob

from litellm._logging import verbose_logger
from litellm.llms.openai.common_utils import asend_create_without_duplicates, send_create_without_duplicates
from litellm.llms.openai.workload_identity import build_async_openai_client, build_openai_client
from litellm.types.llms.openai import CreateFineTuningJobRequest
from litellm.types.utils import LiteLLMFineTuningJob

_AZURE_STATUS_MAP: Final[Mapping[object, str]] = {
    "pending": "queued",
    "notRunning": "queued",
    "running": "running",
    "succeeded": "succeeded",
    "failed": "failed",
    "canceled": "cancelled",
    "canceling": "cancelled",
}
# Note: Azure's "canceling" (in-progress) is mapped to "cancelled" (terminal)
# because LiteLLMFineTuningJob schema has no intermediate cancellation state.


def _normalize_fine_tuning_job_dict(data: dict[str, object], is_azure: bool = False) -> dict[str, object]:
    """
    Normalize Azure OpenAI FineTuningJob response to match OpenAI schema.

    Azure differences:
    - organization_id: null → ""
    - result_files: null → []
    - status: mapped via _AZURE_STATUS_MAP
    """
    if not is_azure:
        return data

    normalized: Final = data.copy()

    if normalized.get("organization_id") is None:
        normalized["organization_id"] = ""

    if normalized.get("result_files") is None:
        normalized["result_files"] = []

    status: Final = normalized.get("status")
    if status in _AZURE_STATUS_MAP:
        normalized["status"] = _AZURE_STATUS_MAP[status]

    return normalized


def litellm_fine_tuning_job_from_response(response: FineTuningJob, is_azure: bool = False) -> LiteLLMFineTuningJob:
    return LiteLLMFineTuningJob(**_normalize_fine_tuning_job_dict(response.model_dump(), is_azure=is_azure))


_litellm_fine_tuning_job_from_response = litellm_fine_tuning_job_from_response


_SDK_CREATE_ARGUMENTS: Final = frozenset(
    {
        "model",
        "training_file",
        "suffix",
        "validation_file",
        "seed",
        "extra_headers",
        "extra_query",
        "extra_body",
        "timeout",
    }
)


def _body_wider_than_the_sdk_types(request: CreateFineTuningJobRequest) -> Mapping[str, object]:
    return {
        **{key: value for key, value in request.items() if key not in _SDK_CREATE_ARGUMENTS},
        **(request.get("extra_body") or {}),
    }


def create_job_once(client: OpenAI, request: CreateFineTuningJobRequest) -> FineTuningJob:
    return client.fine_tuning.jobs.create(
        model=request["model"],
        training_file=request["training_file"],
        suffix=request.get("suffix", omit),
        validation_file=request.get("validation_file", omit),
        seed=request.get("seed", omit),
        extra_headers=request.get("extra_headers"),
        extra_query=request.get("extra_query"),
        extra_body=_body_wider_than_the_sdk_types(request),
        timeout=request.get("timeout", NOT_GIVEN),
    )


async def acreate_job_once(client: AsyncOpenAI, request: CreateFineTuningJobRequest) -> FineTuningJob:
    return await client.fine_tuning.jobs.create(
        model=request["model"],
        training_file=request["training_file"],
        suffix=request.get("suffix", omit),
        validation_file=request.get("validation_file", omit),
        seed=request.get("seed", omit),
        extra_headers=request.get("extra_headers"),
        extra_query=request.get("extra_query"),
        extra_body=_body_wider_than_the_sdk_types(request),
        timeout=request.get("timeout", NOT_GIVEN),
    )


class OpenAIFineTuningAPI:
    """
    OpenAI methods to support for batches
    """

    def __init__(self) -> None:
        super().__init__()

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
        if client is not None:
            return client
        if _is_async:
            return build_async_openai_client(
                api_key=api_key,
                api_base=api_base,
                timeout=timeout,
                max_retries=max_retries,
                organization=organization,
                litellm_params=litellm_params,
            )
        return build_openai_client(
            api_key=api_key,
            api_base=api_base,
            timeout=timeout,
            max_retries=max_retries,
            organization=organization,
            litellm_params=litellm_params,
        )

    async def acreate_fine_tuning_job(
        self,
        create_fine_tuning_job_data: CreateFineTuningJobRequest,
        openai_client: AsyncOpenAI | AsyncAzureOpenAI,
    ) -> LiteLLMFineTuningJob:
        response: Final = await asend_create_without_duplicates(
            openai_client, create_fine_tuning_job_data, acreate_job_once
        )
        return litellm_fine_tuning_job_from_response(response)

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
                "OpenAI client is not initialized. Make sure api_key is passed or OPENAI_API_KEY is set in the environment."
            )

        if _is_async is True:
            if not isinstance(openai_client, (AsyncOpenAI, AsyncAzureOpenAI)):
                raise ValueError(
                    "OpenAI client is not an instance of AsyncOpenAI. Make sure you passed an AsyncOpenAI client."
                )
            return self.acreate_fine_tuning_job(
                create_fine_tuning_job_data=create_fine_tuning_job_data,
                openai_client=openai_client,
            )
        verbose_logger.debug("creating fine tuning job, args= %s", create_fine_tuning_job_data)
        response: Final = send_create_without_duplicates(
            cast(OpenAI, openai_client), create_fine_tuning_job_data, create_job_once
        )
        return litellm_fine_tuning_job_from_response(response)

    async def acancel_fine_tuning_job(
        self,
        fine_tuning_job_id: str,
        openai_client: AsyncOpenAI | AsyncAzureOpenAI,
    ) -> LiteLLMFineTuningJob:
        response: Final = await openai_client.fine_tuning.jobs.cancel(fine_tuning_job_id=fine_tuning_job_id)
        return litellm_fine_tuning_job_from_response(response)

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
                "OpenAI client is not initialized. Make sure api_key is passed or OPENAI_API_KEY is set in the environment."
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
        verbose_logger.debug("canceling fine tuning job, args= %s", fine_tuning_job_id)
        response: Final = cast(OpenAI, openai_client).fine_tuning.jobs.cancel(fine_tuning_job_id=fine_tuning_job_id)
        return litellm_fine_tuning_job_from_response(response)

    async def alist_fine_tuning_jobs(
        self,
        openai_client: AsyncOpenAI | AsyncAzureOpenAI,
        after: str | None = None,
        limit: int | None = None,
    ):
        response: Final = await openai_client.fine_tuning.jobs.list(after=after, limit=limit)
        return response

    def list_fine_tuning_jobs(
        self,
        _is_async: bool,
        api_key: str | None,
        api_base: str | None,
        api_version: str | None,
        timeout: float | httpx.Timeout,
        max_retries: int | None,
        organization: str | None,
        client: OpenAI | AsyncOpenAI | AzureOpenAI | AsyncAzureOpenAI | None = None,
        litellm_params: Mapping[str, object] | None = None,
        after: str | None = None,
        limit: int | None = None,
    ):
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
                "OpenAI client is not initialized. Make sure api_key is passed or OPENAI_API_KEY is set in the environment."
            )

        if _is_async is True:
            if not isinstance(openai_client, (AsyncOpenAI, AsyncAzureOpenAI)):
                raise ValueError(
                    "OpenAI client is not an instance of AsyncOpenAI. Make sure you passed an AsyncOpenAI client."
                )
            return self.alist_fine_tuning_jobs(
                after=after,
                limit=limit,
                openai_client=openai_client,
            )
        verbose_logger.debug("list fine tuning job, after= %s, limit= %s", after, limit)
        response: Final = openai_client.fine_tuning.jobs.list(after=after, limit=limit)
        return response

    async def aretrieve_fine_tuning_job(
        self,
        fine_tuning_job_id: str,
        openai_client: AsyncOpenAI | AsyncAzureOpenAI,
    ) -> LiteLLMFineTuningJob:
        response: Final = await openai_client.fine_tuning.jobs.retrieve(fine_tuning_job_id=fine_tuning_job_id)
        return litellm_fine_tuning_job_from_response(response)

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
                "OpenAI client is not initialized. Make sure api_key is passed or OPENAI_API_KEY is set in the environment."
            )

        if _is_async is True:
            if not isinstance(openai_client, AsyncOpenAI):
                raise ValueError(
                    "OpenAI client is not an instance of AsyncOpenAI. Make sure you passed an AsyncOpenAI client."
                )
            return self.aretrieve_fine_tuning_job(
                fine_tuning_job_id=fine_tuning_job_id,
                openai_client=openai_client,
            )
        verbose_logger.debug("retrieving fine tuning job, id= %s", fine_tuning_job_id)
        response: Final = cast(OpenAI, openai_client).fine_tuning.jobs.retrieve(fine_tuning_job_id=fine_tuning_job_id)
        return litellm_fine_tuning_job_from_response(response)
