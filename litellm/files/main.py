"""
Main File for Files API implementation

https://platform.openai.com/docs/api-reference/files

"""

import asyncio
import contextvars
import time
import uuid as uuid_module
from collections.abc import Awaitable, Coroutine
from functools import partial
from typing import Final, Literal, cast

import httpx
from openai import AsyncOpenAI, OpenAI
from pydantic import TypeAdapter

# Type aliases for provider parameters
FileCreateProvider = Literal[
    "openai",
    "azure",
    "gemini",
    "vertex_ai",
    "bedrock",
    "hosted_vllm",
    "litellm_proxy",
    "manus",
    "anthropic",
    "mistral",
    "xai",
]
FileDeleteProvider = Literal[
    "openai", "azure", "gemini", "bedrock", "litellm_proxy", "manus", "anthropic", "mistral", "xai"
]
FileListProvider = Literal["openai", "azure", "litellm_proxy", "manus", "anthropic", "mistral", "xai"]
import litellm
from litellm.files.streaming import FileContentStreamingResponse
from litellm.files.types import FileContentProvider, FileContentStreamingResult, FileRetrieveProvider
from litellm.litellm_core_utils.call_kwargs import logging_obj_of
from litellm.litellm_core_utils.core_helpers import float_of, require_attributes
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.azure.common_utils import get_azure_credentials
from litellm.llms.azure.files.handler import AzureOpenAIFilesAPI
from litellm.llms.bedrock.files.handler import BedrockFilesHandler
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
from litellm.llms.openai.common_utils import get_openai_credentials
from litellm.llms.openai.openai import FileDeleted, FileObject, OpenAIFilesAPI
from litellm.llms.xai.batches.handler import XAIBatchesHandler
from litellm.llms.xai.batches.transformation import is_xai_batch_results_id
from litellm.types.llms.openai import (
    CreateFileRequest,
    FileContentRequest,
    FileExpiresAfter,
    FileTypes,
    HttpxBinaryResponseContent,
    OpenAIFileObject,
)
from litellm.types.router import *
from litellm.types.utils import (
    FILE_CONTENT_STREAMING_PROVIDERS,
    OPENAI_COMPATIBLE_BATCH_AND_FILES_PROVIDERS,
    LlmProviders,
)
from litellm.utils import (
    ProviderConfigManager,
    client,
    get_litellm_params,
    supports_httpx_timeout,
)

base_llm_http_handler = BaseLLMHTTPHandler()

####### ENVIRONMENT VARIABLES ###################


def _should_sdk_support_streaming(
    custom_llm_provider: FileContentProvider | str | None,
) -> bool:
    """
    Return whether file content streaming is supported for the provider.
    """
    return custom_llm_provider in FILE_CONTENT_STREAMING_PROVIDERS


def _openai_client_of(value: object) -> OpenAI | AsyncOpenAI | None:
    if value is None or isinstance(value, (OpenAI, AsyncOpenAI)):
        return value
    return require_attributes(value, OpenAI, "files")


def _openai_client_or_none(value: object) -> OpenAI | AsyncOpenAI | None:
    return _openai_client_of(value) if hasattr(value, "files") else None


def _sdk_client_of(value: object) -> OpenAI | AsyncOpenAI | HTTPHandler | AsyncHTTPHandler | None:
    return value if isinstance(value, (HTTPHandler, AsyncHTTPHandler)) else _openai_client_of(value)


def _file_content_logging_obj(kwargs: dict[str, object], _is_async: bool) -> LiteLLMLoggingObj:
    logging_obj: Final = kwargs.get("litellm_logging_obj")
    if isinstance(logging_obj, LiteLLMLoggingObj):
        return logging_obj
    return LiteLLMLoggingObj(
        model="",
        messages=[],
        stream=False,
        call_type="afile_content" if _is_async else "file_content",
        start_time=time.time(),
        litellm_call_id=str(kwargs.get("litellm_call_id") or uuid_module.uuid4()),
        function_id=str(kwargs.get("id") or ""),
    )


openai_files_instance: Final = OpenAIFilesAPI()
azure_files_instance: Final = AzureOpenAIFilesAPI()
bedrock_files_instance: Final = BedrockFilesHandler()
xai_batch_results_instance: Final = XAIBatchesHandler()
_LITELLM_PARAMS: Final = TypeAdapter(dict[str, object])
#################################################


@client
async def acreate_file(
    file: FileTypes,
    purpose: Literal["assistants", "batch", "fine-tune", "messages"],
    expires_after: FileExpiresAfter | None = None,
    custom_llm_provider: FileCreateProvider = "openai",
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, str] | None = None,
    **kwargs: object,
) -> OpenAIFileObject:
    """
    Async: Files are used to upload documents that can be used with features like Assistants, Fine-tuning, and Batch API.

    LiteLLM Equivalent of POST: POST https://api.openai.com/v1/files
    """
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["acreate_file"] = True

        call_args: Final = {
            "file": file,
            "purpose": purpose,
            "expires_after": expires_after,
            "custom_llm_provider": custom_llm_provider,
            "extra_headers": extra_headers,
            "extra_body": extra_body,
            **kwargs,
        }

        # Use a partial function to pass your keyword arguments
        func: Final = partial(create_file, **call_args)
        # Add the context to the function
        ctx: Final = contextvars.copy_context()
        func_with_context: Final = partial(ctx.run, func)
        init_response: Final = await loop.run_in_executor(None, func_with_context)
        if asyncio.iscoroutine(init_response):
            response = await init_response
        else:
            response = init_response

        return response
    except Exception as e:
        raise e


@client
def create_file(
    file: FileTypes,
    purpose: Literal["assistants", "batch", "fine-tune", "messages"],
    expires_after: FileExpiresAfter | None = None,
    custom_llm_provider: FileCreateProvider | None = None,
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, str] | None = None,
    **kwargs: object,
) -> OpenAIFileObject | Coroutine[object, None, OpenAIFileObject]:
    """
    Files are used to upload documents that can be used with features like Assistants, Fine-tuning, and Batch API.

    LiteLLM Equivalent of POST: POST https://api.openai.com/v1/files

    Specify either provider_list or custom_llm_provider.
    """
    try:
        _is_async: Final = kwargs.pop("acreate_file", False) is True
        optional_params: Final = GenericLiteLLMParams(**kwargs)
        litellm_params_dict: Final = dict(**kwargs)
        logging_obj: Final = cast(LiteLLMLoggingObj | None, kwargs.get("litellm_logging_obj"))
        if logging_obj is None:
            raise ValueError("logging_obj is required")
        client: Final = kwargs.get("client")
        if litellm_params_dict.get("passthrough") is True and (
            custom_llm_provider != "vertex_ai" or purpose != "batch"
        ):
            raise litellm.exceptions.BadRequestError(
                message=(
                    "`passthrough=True` uploads the file bytes unchanged for a native Vertex AI batch, so it needs "
                    f"custom_llm_provider='vertex_ai' and purpose='batch', got '{custom_llm_provider}' and '{purpose}'."
                ),
                model="n/a",
                llm_provider=custom_llm_provider or "n/a",
                response=httpx.Response(
                    status_code=400,
                    content="passthrough needs a vertex_ai batch",
                    request=httpx.Request(method="create_file", url="https://github.com/BerriAI/litellm"),
                ),
            )

        ### TIMEOUT LOGIC ###
        timeout = optional_params.timeout or kwargs.get("request_timeout", 600) or 600
        # set timeout for 10 minutes by default

        if (
            timeout is not None
            and isinstance(timeout, httpx.Timeout)
            and supports_httpx_timeout(cast(str, custom_llm_provider)) is False
        ):
            read_timeout: Final = timeout.read or 600
            timeout = read_timeout  # default 10 min timeout
        elif timeout is not None and not isinstance(timeout, httpx.Timeout):
            timeout = float_of(timeout)
        elif timeout is None:
            timeout = 600.0

        if expires_after is not None:
            _create_file_request = CreateFileRequest(
                file=file,
                purpose=purpose,
                expires_after=expires_after,
                extra_headers=extra_headers,
                extra_body=extra_body,
            )
        else:
            _create_file_request = CreateFileRequest(
                file=file,
                purpose=purpose,
                extra_headers=extra_headers,
                extra_body=extra_body,
            )

        try:
            _llm_provider = LlmProviders(custom_llm_provider)
        except ValueError:
            raise litellm.exceptions.BadRequestError(
                message=f"Unsupported provider: '{custom_llm_provider}' is not a valid LLM provider for 'create_file'.",
                model="n/a",
                llm_provider=custom_llm_provider or "unknown",
                response=httpx.Response(
                    status_code=400,
                    content=f"Unsupported provider: {custom_llm_provider}",
                    request=httpx.Request(method="create_file", url="https://github.com/BerriAI/litellm"),
                ),
            )
        provider_config: Final = ProviderConfigManager.get_provider_files_config(
            model="",
            provider=_llm_provider,
        )
        if provider_config is not None:
            response = base_llm_http_handler.create_file(
                provider_config=provider_config,
                litellm_params=litellm_params_dict,
                create_file_data=_create_file_request,
                headers=extra_headers or {},
                api_base=optional_params.api_base,
                api_key=optional_params.api_key,
                logging_obj=logging_obj,
                _is_async=_is_async,
                client=(client if client is not None and isinstance(client, (HTTPHandler, AsyncHTTPHandler)) else None),
                timeout=timeout,
            )
        elif custom_llm_provider in OPENAI_COMPATIBLE_BATCH_AND_FILES_PROVIDERS:
            openai_creds: Final = get_openai_credentials(
                api_base=optional_params.api_base,
                api_key=optional_params.api_key,
                organization=optional_params.organization,
            )
            response = openai_files_instance.create_file(
                _is_async=_is_async,
                api_base=openai_creds.api_base,
                api_key=openai_creds.api_key,
                timeout=timeout,
                max_retries=optional_params.max_retries,
                organization=openai_creds.organization,
                create_file_data=_create_file_request,
                litellm_params=litellm_params_dict,
            )
        elif custom_llm_provider == "azure":
            azure_creds: Final = get_azure_credentials(
                api_base=optional_params.api_base,
                api_key=optional_params.api_key,
                api_version=optional_params.api_version,
                litellm_params=litellm_params_dict,
            )
            response = azure_files_instance.create_file(
                _is_async=_is_async,
                api_base=azure_creds.api_base,
                api_key=azure_creds.api_key,
                api_version=azure_creds.api_version,
                timeout=timeout,
                max_retries=optional_params.max_retries,
                create_file_data=_create_file_request,
                litellm_params=litellm_params_dict,
            )
        else:
            raise litellm.exceptions.BadRequestError(
                message=f"LiteLLM doesn't support {custom_llm_provider} for 'create_file'. Only ['openai', 'azure', 'vertex_ai', 'manus', 'anthropic'] are supported.",
                model="n/a",
                llm_provider=custom_llm_provider,
                response=httpx.Response(
                    status_code=400,
                    content="Unsupported provider",
                    request=httpx.Request(method="create_file", url="https://github.com/BerriAI/litellm"),
                ),
            )
        return response
    except Exception as e:
        raise e


async def _await_retrieved_file(pending: Awaitable[FileObject | OpenAIFileObject]) -> FileObject | OpenAIFileObject:
    return await pending


async def _await_deleted_file(pending: Awaitable[object]) -> object:
    return await pending


@client
async def afile_retrieve(
    file_id: str,
    custom_llm_provider: FileRetrieveProvider = "openai",
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, str] | None = None,
    **kwargs: object,
) -> OpenAIFileObject:
    """
    Async: Get file contents

    LiteLLM Equivalent of GET https://api.openai.com/v1/files
    """
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["is_async"] = True

        # Use a partial function to pass your keyword arguments
        func: Final = partial(
            file_retrieve,
            file_id,
            custom_llm_provider,
            extra_headers,
            extra_body,
            **kwargs,
        )

        # Add the context to the function
        ctx: Final = contextvars.copy_context()
        func_with_context: Final = partial(ctx.run, func)
        init_response: Final = await loop.run_in_executor(None, func_with_context)
        if asyncio.iscoroutine(init_response):
            response = await _await_retrieved_file(init_response)
        else:
            response = init_response

        return OpenAIFileObject.model_validate(response.model_dump())
    except Exception as e:
        raise e


@client
def file_retrieve(
    file_id: str,
    custom_llm_provider: FileRetrieveProvider = "openai",
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, str] | None = None,
    **kwargs: object,
) -> FileObject:
    """
    Returns the contents of the specified file.

    LiteLLM Equivalent of POST: POST https://api.openai.com/v1/files
    """
    try:
        optional_params: Final = GenericLiteLLMParams(**kwargs)
        ### TIMEOUT LOGIC ###
        timeout = optional_params.timeout or kwargs.get("request_timeout", 600) or 600
        # set timeout for 10 minutes by default

        if (
            timeout is not None
            and isinstance(timeout, httpx.Timeout)
            and supports_httpx_timeout(custom_llm_provider) is False
        ):
            read_timeout: Final = timeout.read or 600
            timeout = read_timeout  # default 10 min timeout
        elif timeout is not None and not isinstance(timeout, httpx.Timeout):
            timeout = float_of(timeout)
        elif timeout is None:
            timeout = 600.0

        _is_async: Final = kwargs.pop("is_async", False) is True
        litellm_params_dict: Final = _LITELLM_PARAMS.validate_python(get_litellm_params(**kwargs))

        if custom_llm_provider == LlmProviders.XAI.value and is_xai_batch_results_id(file_id):
            response = xai_batch_results_instance.batch_results_file(  # rebind-ok: shares the result slot with the provider branches below
                _is_async=_is_async,
                batch_id=file_id,
                api_base=optional_params.api_base,
                api_key=optional_params.api_key,
                timeout=timeout,
            )
        elif custom_llm_provider in OPENAI_COMPATIBLE_BATCH_AND_FILES_PROVIDERS:
            openai_creds: Final = get_openai_credentials(
                api_base=optional_params.api_base,
                api_key=optional_params.api_key,
                organization=optional_params.organization,
            )
            response = openai_files_instance.retrieve_file(
                file_id=file_id,
                _is_async=_is_async,
                api_base=openai_creds.api_base,
                api_key=openai_creds.api_key,
                timeout=timeout,
                max_retries=optional_params.max_retries,
                organization=openai_creds.organization,
                litellm_params=optional_params.model_dump(exclude_none=True),
            )
        elif custom_llm_provider == "azure":
            azure_creds: Final = get_azure_credentials(
                api_base=optional_params.api_base,
                api_key=optional_params.api_key,
                api_version=optional_params.api_version,
                litellm_params=optional_params,
            )
            response = azure_files_instance.retrieve_file(
                _is_async=_is_async,
                api_base=azure_creds.api_base,
                api_key=azure_creds.api_key,
                api_version=azure_creds.api_version,
                timeout=timeout,
                max_retries=optional_params.max_retries,
                file_id=file_id,
                client=_openai_client_or_none(kwargs.get("client")),
                litellm_params=litellm_params_dict,
            )
        else:
            # Try using provider config pattern (for Manus, Bedrock, etc.)
            try:
                _llm_provider = LlmProviders(custom_llm_provider)
            except ValueError:
                raise litellm.exceptions.BadRequestError(
                    message=f"Unsupported provider: '{custom_llm_provider}' is not a valid LLM provider for 'file_retrieve'.",
                    model="n/a",
                    llm_provider=custom_llm_provider or "unknown",
                    response=httpx.Response(
                        status_code=400,
                        content=f"Unsupported provider: {custom_llm_provider}",
                        request=httpx.Request(
                            method="file_retrieve",
                            url="https://github.com/BerriAI/litellm",
                        ),
                    ),
                )
            provider_config: Final = ProviderConfigManager.get_provider_files_config(
                model="",
                provider=_llm_provider,
            )
            if provider_config is not None:
                litellm_params_dict["api_key"] = optional_params.api_key
                litellm_params_dict["api_base"] = optional_params.api_base

                raw_logging_obj: Final = kwargs.get("litellm_logging_obj")
                logging_obj = None if raw_logging_obj is None else logging_obj_of(raw_logging_obj)
                if logging_obj is None:
                    from litellm.litellm_core_utils.litellm_logging import (
                        Logging as LiteLLMLoggingObj,
                    )

                    logging_obj = LiteLLMLoggingObj(
                        model="",
                        messages=[],
                        stream=False,
                        call_type="afile_retrieve" if _is_async else "file_retrieve",
                        start_time=time.time(),
                        litellm_call_id=str(kwargs.get("litellm_call_id") or uuid_module.uuid4()),
                        function_id=str(kwargs.get("id") or ""),
                    )

                client: Final = kwargs.get("client")
                response = base_llm_http_handler.retrieve_file(
                    file_id=file_id,
                    provider_config=provider_config,
                    litellm_params=litellm_params_dict,
                    headers=extra_headers or {},
                    logging_obj=logging_obj,
                    _is_async=_is_async,
                    client=(
                        client if client is not None and isinstance(client, (HTTPHandler, AsyncHTTPHandler)) else None
                    ),
                    timeout=timeout,
                )
            else:
                raise litellm.exceptions.BadRequestError(
                    message=f"LiteLLM doesn't support {custom_llm_provider} for 'file_retrieve'. Only 'openai', 'azure', 'manus', and 'anthropic' are supported.",
                    model="n/a",
                    llm_provider=custom_llm_provider,
                    response=httpx.Response(
                        status_code=400,
                        content="Unsupported provider",
                        request=httpx.Request(
                            method="create_thread",
                            url="https://github.com/BerriAI/litellm",
                        ),
                    ),
                )

        return cast(FileObject, response)
    except Exception as e:
        raise e


# Delete file
@client
async def afile_delete(
    file_id: str,
    custom_llm_provider: FileDeleteProvider = "openai",
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, str] | None = None,
    **kwargs: object,
) -> Coroutine[object, object, FileObject]:
    """
    Async: Delete file

    LiteLLM Equivalent of DELETE https://api.openai.com/v1/files
    """
    try:
        loop: Final = asyncio.get_event_loop()
        model: Final = kwargs.pop("model", None)
        kwargs["is_async"] = True

        # Use a partial function to pass your keyword arguments
        func: Final = partial(
            file_delete,
            file_id,
            model,
            custom_llm_provider,
            extra_headers,
            extra_body,
            **kwargs,
        )

        # Add the context to the function
        ctx: Final = contextvars.copy_context()
        func_with_context: Final = partial(ctx.run, func)
        init_response: Final = await loop.run_in_executor(None, func_with_context)
        if asyncio.iscoroutine(init_response):
            response = await _await_deleted_file(init_response)
        else:
            response = init_response

        return cast(FileDeleted, response)
    except Exception as e:
        raise e


@client
def file_delete(
    file_id: str,
    model: str | None = None,
    custom_llm_provider: FileDeleteProvider | str = "openai",
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, str] | None = None,
    **kwargs: object,
) -> FileDeleted:
    """
    Delete file

    LiteLLM Equivalent of DELETE https://api.openai.com/v1/files
    """
    try:
        try:
            if model is not None:
                _, custom_llm_provider, _, _ = get_llm_provider(model, custom_llm_provider)
        except Exception:
            pass
        optional_params: Final = GenericLiteLLMParams(**kwargs)
        litellm_params_dict: Final = get_litellm_params(**kwargs)
        ### TIMEOUT LOGIC ###
        timeout = optional_params.timeout or kwargs.get("request_timeout", 600) or 600
        # set timeout for 10 minutes by default
        client: Final = kwargs.get("client")

        if (
            timeout is not None
            and isinstance(timeout, httpx.Timeout)
            and supports_httpx_timeout(custom_llm_provider) is False
        ):
            read_timeout: Final = timeout.read or 600
            timeout = read_timeout  # default 10 min timeout
        elif timeout is not None and not isinstance(timeout, httpx.Timeout):
            timeout = float_of(timeout)
        elif timeout is None:
            timeout = 600.0
        _is_async: Final = kwargs.pop("is_async", False) is True
        if custom_llm_provider in OPENAI_COMPATIBLE_BATCH_AND_FILES_PROVIDERS:
            openai_creds: Final = get_openai_credentials(
                api_base=optional_params.api_base,
                api_key=optional_params.api_key,
                organization=optional_params.organization,
            )
            response = openai_files_instance.delete_file(
                file_id=file_id,
                _is_async=_is_async,
                api_base=openai_creds.api_base,
                api_key=openai_creds.api_key,
                timeout=timeout,
                max_retries=optional_params.max_retries,
                organization=openai_creds.organization,
                litellm_params=litellm_params_dict,
            )
        elif custom_llm_provider == "azure":
            azure_creds: Final = get_azure_credentials(
                api_base=optional_params.api_base,
                api_key=optional_params.api_key,
                api_version=optional_params.api_version,
                litellm_params=optional_params,
            )
            response = azure_files_instance.delete_file(
                _is_async=_is_async,
                api_base=azure_creds.api_base,
                api_key=azure_creds.api_key,
                api_version=azure_creds.api_version,
                timeout=timeout,
                max_retries=optional_params.max_retries,
                file_id=file_id,
                client=_openai_client_of(client),
                litellm_params=litellm_params_dict,
            )
        else:
            # Try using provider config pattern (for Manus, Bedrock, etc.)
            try:
                _llm_provider = LlmProviders(custom_llm_provider)
            except ValueError:
                raise litellm.exceptions.BadRequestError(
                    message=f"Unsupported provider: '{custom_llm_provider}' is not a valid LLM provider for 'file_delete'.",
                    model="n/a",
                    llm_provider=custom_llm_provider or "unknown",
                    response=httpx.Response(
                        status_code=400,
                        content=f"Unsupported provider: {custom_llm_provider}",
                        request=httpx.Request(
                            method="file_delete",
                            url="https://github.com/BerriAI/litellm",
                        ),
                    ),
                )
            provider_config: Final = ProviderConfigManager.get_provider_files_config(
                model="",
                provider=_llm_provider,
            )
            if provider_config is not None:
                litellm_params_dict["api_key"] = optional_params.api_key
                litellm_params_dict["api_base"] = optional_params.api_base

                raw_logging_obj: Final = kwargs.get("litellm_logging_obj")
                logging_obj = None if raw_logging_obj is None else logging_obj_of(raw_logging_obj)
                if logging_obj is None:
                    from litellm.litellm_core_utils.litellm_logging import (
                        Logging as LiteLLMLoggingObj,
                    )

                    logging_obj = LiteLLMLoggingObj(
                        model="",
                        messages=[],
                        stream=False,
                        call_type="afile_delete" if _is_async else "file_delete",
                        start_time=time.time(),
                        litellm_call_id=str(kwargs.get("litellm_call_id") or uuid_module.uuid4()),
                        function_id=str(kwargs.get("id") or ""),
                    )

                response = base_llm_http_handler.delete_file(
                    file_id=file_id,
                    provider_config=provider_config,
                    litellm_params=litellm_params_dict,
                    headers=extra_headers or {},
                    logging_obj=logging_obj,
                    _is_async=_is_async,
                    client=(
                        client if client is not None and isinstance(client, (HTTPHandler, AsyncHTTPHandler)) else None
                    ),
                    timeout=timeout,
                )
            else:
                raise litellm.exceptions.BadRequestError(
                    message=f"LiteLLM doesn't support {custom_llm_provider} for 'file_delete'. Only 'openai', 'azure', 'gemini', 'manus', and 'anthropic' are supported.",
                    model="n/a",
                    llm_provider=custom_llm_provider,
                    response=httpx.Response(
                        status_code=400,
                        content="Unsupported provider",
                        request=httpx.Request(
                            method="create_thread",
                            url="https://github.com/BerriAI/litellm",
                        ),
                    ),
                )
        return cast(FileDeleted, response)
    except Exception as e:
        raise e


# List files
@client
async def afile_list(
    custom_llm_provider: FileListProvider = "openai",
    purpose: str | None = None,
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, str] | None = None,
    **kwargs: object,
):
    """
    Async: List files

    LiteLLM Equivalent of GET https://api.openai.com/v1/files
    """
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["is_async"] = True

        # Use a partial function to pass your keyword arguments
        func: Final = partial(
            file_list,
            custom_llm_provider,
            purpose,
            extra_headers,
            extra_body,
            **kwargs,
        )

        # Add the context to the function
        ctx: Final = contextvars.copy_context()
        func_with_context: Final = partial(ctx.run, func)
        init_response: Final = await loop.run_in_executor(None, func_with_context)
        if asyncio.iscoroutine(init_response):
            response = await init_response
        else:
            response = init_response

        return response
    except Exception as e:
        raise e


@client
def file_list(
    custom_llm_provider: FileListProvider = "openai",
    purpose: str | None = None,
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, str] | None = None,
    **kwargs: object,
):
    """
    List files

    LiteLLM Equivalent of GET https://api.openai.com/v1/files
    """
    try:
        optional_params: Final = GenericLiteLLMParams(**kwargs)
        ### TIMEOUT LOGIC ###
        timeout = optional_params.timeout or kwargs.get("request_timeout", 600) or 600
        # set timeout for 10 minutes by default

        if (
            timeout is not None
            and isinstance(timeout, httpx.Timeout)
            and supports_httpx_timeout(custom_llm_provider) is False
        ):
            read_timeout: Final = timeout.read or 600
            timeout = read_timeout  # default 10 min timeout
        elif timeout is not None and not isinstance(timeout, httpx.Timeout):
            timeout = float_of(timeout)
        elif timeout is None:
            timeout = 600.0

        _is_async: Final = kwargs.pop("is_async", False) is True
        litellm_params_dict: Final = _LITELLM_PARAMS.validate_python(get_litellm_params(**kwargs))

        # Check if provider has a custom files config (e.g., Manus, Bedrock, Vertex AI)
        try:
            _llm_provider = LlmProviders(custom_llm_provider)
        except ValueError:
            raise litellm.exceptions.BadRequestError(
                message=f"Unsupported provider: '{custom_llm_provider}' is not a valid LLM provider for 'file_list'.",
                model="n/a",
                llm_provider=custom_llm_provider or "unknown",
                response=httpx.Response(
                    status_code=400,
                    content=f"Unsupported provider: {custom_llm_provider}",
                    request=httpx.Request(method="file_list", url="https://github.com/BerriAI/litellm"),
                ),
            )
        provider_config: Final = ProviderConfigManager.get_provider_files_config(
            model="",
            provider=_llm_provider,
        )
        if provider_config is not None:
            litellm_params_dict["api_key"] = optional_params.api_key
            litellm_params_dict["api_base"] = optional_params.api_base

            raw_logging_obj: Final = kwargs.get("litellm_logging_obj")
            logging_obj = None if raw_logging_obj is None else logging_obj_of(raw_logging_obj)
            if logging_obj is None:
                from litellm.litellm_core_utils.litellm_logging import (
                    Logging as LiteLLMLoggingObj,
                )

                logging_obj = LiteLLMLoggingObj(
                    model="",
                    messages=[],
                    stream=False,
                    call_type="afile_list" if _is_async else "file_list",
                    start_time=time.time(),
                    litellm_call_id=str(kwargs.get("litellm_call_id") or uuid_module.uuid4()),
                    function_id=str(kwargs.get("id", "")),
                )

            client: Final = kwargs.get("client")
            response = base_llm_http_handler.list_files(
                purpose=purpose,
                provider_config=provider_config,
                litellm_params=litellm_params_dict,
                headers=extra_headers or {},
                logging_obj=logging_obj,
                _is_async=_is_async,
                client=(client if client is not None and isinstance(client, (HTTPHandler, AsyncHTTPHandler)) else None),
                timeout=timeout,
            )
            return response
        elif custom_llm_provider in OPENAI_COMPATIBLE_BATCH_AND_FILES_PROVIDERS:
            openai_creds: Final = get_openai_credentials(
                api_base=optional_params.api_base,
                api_key=optional_params.api_key,
                organization=optional_params.organization,
            )
            response = openai_files_instance.list_files(
                purpose=purpose,
                _is_async=_is_async,
                api_base=openai_creds.api_base,
                api_key=openai_creds.api_key,
                timeout=timeout,
                max_retries=optional_params.max_retries,
                organization=openai_creds.organization,
                litellm_params=optional_params.model_dump(exclude_none=True),
            )
        elif custom_llm_provider == "azure":
            azure_creds: Final = get_azure_credentials(
                api_base=optional_params.api_base,
                api_key=optional_params.api_key,
                api_version=optional_params.api_version,
                litellm_params=optional_params,
            )
            response = azure_files_instance.list_files(
                _is_async=_is_async,
                api_base=azure_creds.api_base,
                api_key=azure_creds.api_key,
                api_version=azure_creds.api_version,
                timeout=timeout,
                max_retries=optional_params.max_retries,
                purpose=purpose,
                client=_openai_client_or_none(kwargs.get("client")),
                litellm_params=litellm_params_dict,
            )
        else:
            raise litellm.exceptions.BadRequestError(
                message=f"LiteLLM doesn't support {custom_llm_provider} for 'file_list'. Only 'openai', 'azure', 'manus', and 'anthropic' are supported.",
                model="n/a",
                llm_provider=custom_llm_provider,
                response=httpx.Response(
                    status_code=400,
                    content="Unsupported provider",
                    request=httpx.Request(method="file_list", url="https://github.com/BerriAI/litellm"),
                ),
            )
        return response
    except Exception as e:
        raise e


@client
async def afile_content(
    file_id: str,
    custom_llm_provider: FileContentProvider = "openai",
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, str] | None = None,
    chunk_size: int = 1024 * 1024,
    stream: bool = False,
    **kwargs: object,
) -> HttpxBinaryResponseContent | FileContentStreamingResult:
    """
    Async: Get file contents

    LiteLLM Equivalent of GET https://api.openai.com/v1/files
    """
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["afile_content"] = True
        model: Final = kwargs.pop("model", None)

        # Use a partial function to pass your keyword arguments
        func: Final = partial(
            file_content,
            file_id=file_id,
            model=model,
            custom_llm_provider=custom_llm_provider,
            extra_headers=extra_headers,
            extra_body=extra_body,
            chunk_size=chunk_size,
            stream=stream,
            **kwargs,
        )

        # Add the context to the function
        ctx: Final = contextvars.copy_context()
        func_with_context: Final = partial(ctx.run, func)
        init_response: Final = await loop.run_in_executor(None, func_with_context)
        if asyncio.iscoroutine(init_response):
            response = await init_response
        else:
            response = init_response

        return response
    except Exception as e:
        raise e


@client
def file_content(
    file_id: str,
    model: str | None = None,
    custom_llm_provider: FileContentProvider | str | None = None,
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, str] | None = None,
    chunk_size: int = 1024 * 1024,
    stream: bool = False,
    **kwargs: object,
) -> (
    HttpxBinaryResponseContent
    | FileContentStreamingResult
    | Coroutine[object, None, HttpxBinaryResponseContent]
    | Coroutine[object, None, FileContentStreamingResult]
):
    """
    Returns the contents of the specified file.

    LiteLLM Equivalent of POST: POST https://api.openai.com/v1/files
    """
    try:
        optional_params: Final = GenericLiteLLMParams(**kwargs)
        litellm_params_dict: Final = get_litellm_params(**kwargs)
        ### TIMEOUT LOGIC ###
        timeout = optional_params.timeout or kwargs.get("request_timeout", 600) or 600
        client: Final = kwargs.get("client")
        # set timeout for 10 minutes by default

        try:
            if model is not None:
                _, custom_llm_provider, _, _ = get_llm_provider(model, custom_llm_provider)
        except Exception:
            pass

        if (
            timeout is not None
            and isinstance(timeout, httpx.Timeout)
            and supports_httpx_timeout(cast(str, custom_llm_provider)) is False
        ):
            read_timeout: Final = timeout.read or 600
            timeout = read_timeout  # default 10 min timeout
        elif timeout is not None and not isinstance(timeout, httpx.Timeout):
            timeout = float_of(timeout)
        elif timeout is None:
            timeout = 600.0

        _file_content_request: Final = FileContentRequest(
            file_id=file_id,
            extra_headers=extra_headers,
            extra_body=extra_body,
        )

        _is_async: Final = kwargs.pop("afile_content", False) is True
        litellm_params_dict["api_key"] = optional_params.api_key
        litellm_params_dict["api_base"] = optional_params.api_base

        if stream and _should_sdk_support_streaming(custom_llm_provider):
            return file_content_streaming(
                file_id=file_id,
                model=model,
                custom_llm_provider=custom_llm_provider,
                file_content_request=_file_content_request,
                extra_headers=extra_headers,
                chunk_size=chunk_size,
                optional_params=optional_params,
                litellm_params=litellm_params_dict,
                timeout=timeout,
                logging_obj=_file_content_logging_obj(kwargs, _is_async),
                _is_async=_is_async,
                client=_sdk_client_of(client),
            )

        if custom_llm_provider == LlmProviders.XAI.value and is_xai_batch_results_id(file_id):
            return xai_batch_results_instance.batch_results_content(
                _is_async=_is_async,
                batch_id=file_id,
                api_base=optional_params.api_base,
                api_key=optional_params.api_key,
                timeout=timeout,
            )

        # Check if provider has a custom files config (e.g., Anthropic, Manus)
        try:
            _llm_provider = LlmProviders(custom_llm_provider)
        except ValueError:
            raise litellm.exceptions.BadRequestError(
                message=f"Unsupported provider: '{custom_llm_provider}' is not a valid LLM provider for 'file_content'.",
                model="n/a",
                llm_provider=custom_llm_provider or "unknown",
                response=httpx.Response(
                    status_code=400,
                    content=f"Unsupported provider: {custom_llm_provider}",
                    request=httpx.Request(method="file_content", url="https://github.com/BerriAI/litellm"),
                ),
            )
        provider_config: Final = ProviderConfigManager.get_provider_files_config(
            model="",
            provider=_llm_provider,
        )
        if provider_config is not None:
            response = base_llm_http_handler.retrieve_file_content(
                file_content_request=_file_content_request,
                provider_config=provider_config,
                litellm_params=litellm_params_dict,
                headers=extra_headers or {},
                logging_obj=_file_content_logging_obj(kwargs, _is_async),
                _is_async=_is_async,
                client=(client if client is not None and isinstance(client, (HTTPHandler, AsyncHTTPHandler)) else None),
                timeout=timeout,
            )
            return response

        if custom_llm_provider in OPENAI_COMPATIBLE_BATCH_AND_FILES_PROVIDERS:
            openai_creds: Final = get_openai_credentials(
                api_base=optional_params.api_base,
                api_key=optional_params.api_key,
                organization=optional_params.organization,
            )
            response = openai_files_instance.file_content(
                _is_async=_is_async,
                file_content_request=_file_content_request,
                api_base=openai_creds.api_base,
                api_key=openai_creds.api_key,
                timeout=timeout,
                max_retries=optional_params.max_retries,
                organization=openai_creds.organization,
                litellm_params=litellm_params_dict,
            )
        elif custom_llm_provider == "azure":
            azure_creds: Final = get_azure_credentials(
                api_base=optional_params.api_base,
                api_key=optional_params.api_key,
                api_version=optional_params.api_version,
                litellm_params=optional_params,
            )
            response = azure_files_instance.file_content(
                _is_async=_is_async,
                api_base=azure_creds.api_base,
                api_key=azure_creds.api_key,
                api_version=azure_creds.api_version,
                timeout=timeout,
                max_retries=optional_params.max_retries,
                file_content_request=_file_content_request,
                client=_openai_client_of(client),
                litellm_params=litellm_params_dict,
            )
        elif custom_llm_provider == "bedrock":
            response = bedrock_files_instance.file_content(
                _is_async=_is_async,
                file_content_request=_file_content_request,
                api_base=optional_params.api_base,
                optional_params=litellm_params_dict,
                timeout=timeout,
                max_retries=optional_params.max_retries,
            )
        else:
            raise litellm.exceptions.BadRequestError(
                message=f"LiteLLM doesn't support {custom_llm_provider} for 'file_content'. Supported providers are 'openai', 'azure', 'vertex_ai', 'bedrock', 'manus', 'anthropic'.",
                model="n/a",
                llm_provider=custom_llm_provider,
                response=httpx.Response(
                    status_code=400,
                    content="Unsupported provider",
                    request=httpx.Request(method="create_thread", url="https://github.com/BerriAI/litellm"),
                ),
            )
        return response
    except Exception as e:
        raise e


def file_content_streaming(
    *,
    file_id: str,
    model: str | None,
    custom_llm_provider: FileContentProvider | str | None,
    file_content_request: FileContentRequest,
    extra_headers: dict[str, str] | None,
    chunk_size: int,
    optional_params: GenericLiteLLMParams,
    litellm_params: dict[str, object],
    timeout: float | httpx.Timeout,
    logging_obj: LiteLLMLoggingObj,
    _is_async: bool,
    client: OpenAI | AsyncOpenAI | HTTPHandler | AsyncHTTPHandler | None,
) -> FileContentStreamingResult | Coroutine[object, object, FileContentStreamingResult]:
    logging_obj.model = model or ""
    logging_obj.model_call_details["model"] = model or ""
    logging_obj.model_call_details["custom_llm_provider"] = custom_llm_provider

    logged_litellm_params: Final = logging_obj.model_call_details.get("litellm_params", {}) or {}
    if optional_params.api_base is not None:
        logged_litellm_params["api_base"] = optional_params.api_base
    logging_obj.model_call_details["litellm_params"] = logged_litellm_params

    def _wrap_streaming_result(
        response: FileContentStreamingResult,
    ) -> FileContentStreamingResult:
        return FileContentStreamingResult(
            stream_iterator=FileContentStreamingResponse(
                stream_iterator=response.stream_iterator,
                file_id=file_id,
                model=model,
                custom_llm_provider=custom_llm_provider,
                logging_obj=logging_obj,
            ),
            headers=response.headers,
        )

    response: FileContentStreamingResult | Coroutine[object, object, FileContentStreamingResult] = (
        FileContentStreamingResult(stream_iterator=iter(()), headers={})
    )
    if custom_llm_provider in OPENAI_COMPATIBLE_BATCH_AND_FILES_PROVIDERS:
        openai_creds: Final = get_openai_credentials(
            api_base=optional_params.api_base,
            api_key=optional_params.api_key,
            organization=optional_params.organization,
        )
        response = openai_files_instance.file_content_streaming(
            _is_async=_is_async,
            file_content_request=file_content_request,
            api_base=openai_creds.api_base,
            api_key=openai_creds.api_key,
            timeout=timeout,
            max_retries=optional_params.max_retries,
            organization=openai_creds.organization,
            chunk_size=chunk_size,
            client=client if isinstance(client, (OpenAI, AsyncOpenAI)) else None,
            litellm_params=optional_params.model_dump(exclude_none=True),
        )
    elif custom_llm_provider in (LlmProviders.VERTEX_AI.value, LlmProviders.GEMINI.value):
        if not _is_async:
            raise litellm.exceptions.BadRequestError(
                message=f"Streaming 'file_content' for {custom_llm_provider} is only supported through 'afile_content'.",
                model="n/a",
                llm_provider=custom_llm_provider,
                response=httpx.Response(
                    status_code=400,
                    content="Unsupported provider",
                    request=httpx.Request(method="file_content", url="https://github.com/BerriAI/litellm"),
                ),
            )
        google_files_config: Final = ProviderConfigManager.get_provider_files_config(
            model="",
            provider=LlmProviders(custom_llm_provider),
        )
        assert google_files_config is not None
        response = base_llm_http_handler.async_retrieve_file_content_streaming(
            file_content_request=file_content_request,
            provider_config=google_files_config,
            litellm_params=litellm_params,
            headers=extra_headers or {},
            logging_obj=logging_obj,
            chunk_size=chunk_size,
            client=client if isinstance(client, AsyncHTTPHandler) else None,
            timeout=timeout,
        )
    else:
        raise litellm.exceptions.BadRequestError(
            message=f"LiteLLM doesn't support {custom_llm_provider} for streaming 'file_content'. Supported providers are {sorted(FILE_CONTENT_STREAMING_PROVIDERS)}.",
            model="n/a",
            llm_provider=custom_llm_provider,
            response=httpx.Response(
                status_code=400,
                content="Unsupported provider",
                request=httpx.Request(method="create_thread", url="https://github.com/BerriAI/litellm"),
            ),
        )

    if asyncio.iscoroutine(response):

        async def _await_and_wrap() -> FileContentStreamingResult:
            return _wrap_streaming_result(await response)

        return _await_and_wrap()

    return _wrap_streaming_result(response)
