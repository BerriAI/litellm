from collections.abc import Coroutine, Mapping
from typing import TYPE_CHECKING, Final

from openai._client import AsyncOpenAI, OpenAI
from openai._streaming import AsyncStream, Stream
from openai.lib.azure import AsyncAzureOpenAI, AzureOpenAI
from openai.types.audio.transcription_stream_event import TranscriptionStreamEvent
from pydantic import BaseModel

from litellm._uuid import uuid
from litellm.litellm_core_utils.audio_utils.utils import get_audio_file_name
from litellm.llms.base_llm.audio_transcription.transformation import (
    acreate_sdk_transcription,
    create_sdk_transcription,
    sdk_compatible_transcription_request_data,
)
from litellm.types.utils import FileTypes
from litellm.utils import (
    TranscriptionResponse,
    convert_to_model_response_object,
    extract_duration_from_srt_or_vtt,
)

from .azure import AzureChatCompletion
from .common_utils import AzureOpenAIError

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


class AzureAudioTranscription(AzureChatCompletion):
    def audio_transcriptions(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj",
        model_response: TranscriptionResponse,
        timeout: float,
        max_retries: int,
        api_key: str | None = None,
        api_base: str | None = None,
        api_version: str | None = None,
        client: AzureOpenAI | AsyncAzureOpenAI | OpenAI | AsyncOpenAI | None = None,
        azure_ad_token: str | None = None,
        atranscription: bool = False,
        litellm_params: dict[str, object] | None = None,
        custom_llm_provider: str = "azure",
    ) -> (
        TranscriptionResponse
        | Stream[TranscriptionStreamEvent]
        | Coroutine[object, object, TranscriptionResponse | AsyncStream[TranscriptionStreamEvent]]
    ):
        data: Final = {"model": model, "file": audio_file, **optional_params}
        sdk_data: Final = sdk_compatible_transcription_request_data(data)
        client_api_version: Final = (
            None
            if self.is_api_version_opt_out(api_version) or self.is_azure_v1_api_version((api_version or "").lower())
            else api_version
        )

        if atranscription is True:
            return self.async_audio_transcriptions(
                audio_file=audio_file,
                data=sdk_data,
                model_response=model_response,
                timeout=timeout,
                api_key=api_key,
                api_base=api_base,
                api_version=client_api_version,
                client=client,
                max_retries=max_retries,
                logging_obj=logging_obj,
                model=model,
                litellm_params=litellm_params,
                custom_llm_provider=custom_llm_provider,
            )

        azure_client: Final = self.get_azure_openai_client(
            api_version=client_api_version,
            api_base=api_base,
            api_key=api_key,
            model=model,
            _is_async=False,
            client=client,
            litellm_params=litellm_params,
        )
        if not isinstance(azure_client, AzureOpenAI):
            raise AzureOpenAIError(
                status_code=500,
                message="azure_client is not an instance of AzureOpenAI",
            )

        ## LOGGING
        logging_obj.pre_call(
            input=f"audio_file_{uuid.uuid4()}",
            api_key=azure_client.api_key,
            additional_args={
                "headers": {"Authorization": f"Bearer {azure_client.api_key}"},
                "api_base": azure_client._base_url._uri_reference,  # pyright: ignore[reportPrivateUsage]  # SDK URL internals
                "atranscription": True,
                "complete_input_dict": data,
            },
        )

        _, response = create_sdk_transcription(azure_client, sdk_data, timeout)
        if isinstance(response, Stream):
            return response

        if isinstance(response, BaseModel):
            stringified_response = response.model_dump()
        else:
            stringified_response = TranscriptionResponse(text=response).model_dump()

        ## LOGGING
        logging_obj.post_call(
            input=get_audio_file_name(audio_file),
            api_key=api_key,
            additional_args={"complete_input_dict": data},
            original_response=stringified_response,
        )
        hidden_params: Final = {"model": model, "custom_llm_provider": custom_llm_provider}
        final_response: Final[TranscriptionResponse] = convert_to_model_response_object(
            response_object=stringified_response,
            model_response_object=model_response,
            hidden_params=hidden_params,
            response_type="audio_transcription",
        )
        return final_response

    async def async_audio_transcriptions(
        self,
        audio_file: FileTypes,
        model: str,
        data: Mapping[str, object],
        model_response: TranscriptionResponse,
        timeout: float,
        logging_obj: "LiteLLMLoggingObj",
        api_version: str | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        client: AzureOpenAI | AsyncAzureOpenAI | OpenAI | AsyncOpenAI | None = None,
        max_retries: int | None = None,
        litellm_params: dict[str, object] | None = None,
        custom_llm_provider: str = "azure",
    ) -> TranscriptionResponse | AsyncStream[TranscriptionStreamEvent]:
        response = None
        try:
            async_azure_client: Final = self.get_azure_openai_client(
                api_version=api_version,
                api_base=api_base,
                api_key=api_key,
                model=model,
                _is_async=True,
                client=client,
                litellm_params=litellm_params,
            )
            if not isinstance(async_azure_client, AsyncAzureOpenAI):
                raise AzureOpenAIError(
                    status_code=500,
                    message="async_azure_client is not an instance of AsyncAzureOpenAI",
                )

            ## LOGGING
            logging_obj.pre_call(
                input=f"audio_file_{uuid.uuid4()}",
                api_key=async_azure_client.api_key,
                additional_args={
                    "headers": {"Authorization": f"Bearer {async_azure_client.api_key}"},
                    "api_base": async_azure_client._base_url._uri_reference,  # pyright: ignore[reportPrivateUsage]  # SDK URL internals
                    "atranscription": True,
                    "complete_input_dict": data,
                },
            )

            headers, response = await acreate_sdk_transcription(async_azure_client, data, timeout)
            if isinstance(response, AsyncStream):
                return response

            if isinstance(response, BaseModel):
                stringified_response = response.model_dump()
            else:
                stringified_response = TranscriptionResponse(text=response).model_dump()
                duration: Final = extract_duration_from_srt_or_vtt(response)
                stringified_response["_audio_transcription_duration"] = duration

            ## LOGGING
            logging_obj.post_call(
                input=get_audio_file_name(audio_file),
                api_key=api_key,
                additional_args={
                    "headers": {"Authorization": f"Bearer {async_azure_client.api_key}"},
                    "api_base": async_azure_client._base_url._uri_reference,  # pyright: ignore[reportPrivateUsage]  # SDK URL internals
                    "atranscription": True,
                    "complete_input_dict": data,
                },
                original_response=stringified_response,
            )
            hidden_params: Final = {"model": model, "custom_llm_provider": custom_llm_provider}
            response = convert_to_model_response_object(
                _response_headers=headers,
                response_object=stringified_response,
                model_response_object=model_response,
                hidden_params=hidden_params,
                response_type="audio_transcription",
            )
            if not isinstance(response, TranscriptionResponse):
                raise AzureOpenAIError(
                    status_code=500,
                    message="response is not an instance of TranscriptionResponse",
                )
            return response
        except Exception as e:
            ## LOGGING
            logging_obj.post_call(
                input=input,
                api_key=api_key,
                original_response=str(e),
            )
            raise e
