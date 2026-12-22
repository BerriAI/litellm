from collections.abc import Coroutine, Mapping
from typing import TYPE_CHECKING, Final, Optional, cast

import httpx
from openai import AsyncOpenAI, AsyncStream, OpenAI, Stream
from openai.types.audio import TranscriptionStreamEvent
from pydantic import BaseModel

if TYPE_CHECKING:
    from aiohttp import ClientSession
from litellm.litellm_core_utils.audio_utils.utils import get_audio_file_name
from litellm.litellm_core_utils.core_helpers import set_provider_response_headers_in_hidden_params
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.audio_transcription.transformation import (
    BaseAudioTranscriptionConfig,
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

from ..openai import OpenAIChatCompletion


class OpenAIAudioTranscription(OpenAIChatCompletion):
    # Audio Transcriptions
    async def make_openai_audio_transcriptions_request(
        self,
        openai_aclient: AsyncOpenAI,
        data: Mapping[str, object],
        timeout: float | httpx.Timeout,
    ):
        return await acreate_sdk_transcription(openai_aclient, sdk_compatible_transcription_request_data(data), timeout)

    def make_sync_openai_audio_transcriptions_request(
        self,
        openai_client: OpenAI,
        data: Mapping[str, object],
        timeout: float | httpx.Timeout,
    ):
        return create_sdk_transcription(openai_client, sdk_compatible_transcription_request_data(data), timeout)

    def audio_transcriptions(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        model_response: TranscriptionResponse,
        timeout: float,
        max_retries: int,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None,
        api_base: str | None,
        client: OpenAI | AsyncOpenAI | None = None,
        atranscription: bool = False,
        provider_config: BaseAudioTranscriptionConfig | None = None,
        shared_session: Optional["ClientSession"] = None,
        custom_llm_provider: str = "openai",
    ) -> (
        TranscriptionResponse
        | Stream[TranscriptionStreamEvent]
        | Coroutine[object, object, TranscriptionResponse | AsyncStream[TranscriptionStreamEvent]]
    ):
        """
        Handle audio transcription request
        """
        if provider_config is not None:
            transformed_data: Final = provider_config.transform_audio_transcription_request(
                model=model,
                audio_file=audio_file,
                optional_params=optional_params,
                litellm_params=litellm_params,
            )

            data = cast(dict, transformed_data.data)
        else:
            data = {"model": model, "file": audio_file, **optional_params}

        if atranscription is True:
            return self.async_audio_transcriptions(
                audio_file=audio_file,
                data=data,
                model_response=model_response,
                timeout=timeout,
                api_key=api_key,
                api_base=api_base,
                client=client,
                max_retries=max_retries,
                logging_obj=logging_obj,
                shared_session=shared_session,
                litellm_params=litellm_params,
                custom_llm_provider=custom_llm_provider,
            )

        openai_client: Final[OpenAI] = self._get_openai_client(
            is_async=False,
            api_key=api_key,
            api_base=api_base,
            timeout=timeout,
            max_retries=max_retries,
            client=client,
            litellm_params=litellm_params,
        )

        ## LOGGING
        logging_obj.pre_call(
            input=None,
            api_key=openai_client.api_key,
            additional_args={
                "api_base": openai_client._base_url._uri_reference,  # pyright: ignore[reportPrivateUsage]  # SDK URL internals
                "atranscription": True,
                "complete_input_dict": data,
            },
        )
        headers, response = self.make_sync_openai_audio_transcriptions_request(
            openai_client=openai_client,
            data=data,
            timeout=timeout,
        )
        logging_obj.model_call_details["response_headers"] = headers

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
        if custom_llm_provider == "openrouter":
            from litellm.llms.openrouter.audio_transcription.transformation import (
                normalize_openrouter_transcription_response,
            )

            normalized_response: Final = normalize_openrouter_transcription_response(
                final_response, stringified_response
            )
            set_provider_response_headers_in_hidden_params(normalized_response, headers)
            return normalized_response

        set_provider_response_headers_in_hidden_params(final_response, headers)
        return final_response

    async def async_audio_transcriptions(
        self,
        audio_file: FileTypes,
        data: Mapping[str, object],
        model_response: TranscriptionResponse,
        timeout: float,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None = None,
        api_base: str | None = None,
        client: OpenAI | AsyncOpenAI | None = None,
        max_retries: int | None = None,
        shared_session: Optional["ClientSession"] = None,
        litellm_params: Mapping[str, object] | None = None,
        custom_llm_provider: str = "openai",
    ):
        try:
            openai_aclient: Final[AsyncOpenAI] = self._get_openai_client(
                is_async=True,
                api_key=api_key,
                api_base=api_base,
                timeout=timeout,
                max_retries=max_retries,
                client=client,
                shared_session=shared_session,
                litellm_params=litellm_params,
            )

            ## LOGGING
            logging_obj.pre_call(
                input=None,
                api_key=openai_aclient.api_key,
                additional_args={
                    "api_base": openai_aclient._base_url._uri_reference,  # pyright: ignore[reportPrivateUsage]  # SDK URL internals
                    "atranscription": True,
                    "complete_input_dict": data,
                },
            )
            headers, response = await self.make_openai_audio_transcriptions_request(
                openai_aclient=openai_aclient,
                data=data,
                timeout=timeout,
            )
            logging_obj.model_call_details["response_headers"] = headers
            if isinstance(response, AsyncStream):
                return response
            if isinstance(response, BaseModel):
                stringified_response = response.model_dump()
            else:
                duration: Final = extract_duration_from_srt_or_vtt(response)
                stringified_response = TranscriptionResponse(text=response).model_dump()
                stringified_response["_audio_transcription_duration"] = duration
            ## LOGGING
            logging_obj.post_call(
                input=get_audio_file_name(audio_file),
                api_key=api_key,
                additional_args={"complete_input_dict": data},
                original_response=stringified_response,
            )
            # Extract the actual model from data instead of hardcoding "whisper-1"
            actual_model: Final = data.get("model", "whisper-1")
            hidden_params: Final = {"model": actual_model, "custom_llm_provider": custom_llm_provider}

            final_response: Final[TranscriptionResponse] = convert_to_model_response_object(
                response_object=stringified_response,
                model_response_object=model_response,
                hidden_params=hidden_params,
                response_type="audio_transcription",
            )
            if custom_llm_provider == "openrouter":
                from litellm.llms.openrouter.audio_transcription.transformation import (
                    normalize_openrouter_transcription_response,
                )

                normalized_response: Final = normalize_openrouter_transcription_response(
                    final_response, stringified_response
                )
                set_provider_response_headers_in_hidden_params(normalized_response, headers)
                return normalized_response

            set_provider_response_headers_in_hidden_params(final_response, headers)
            return final_response
        except Exception as e:
            ## LOGGING
            logging_obj.post_call(
                input=input,
                api_key=api_key,
                original_response=str(e),
            )
            raise e
