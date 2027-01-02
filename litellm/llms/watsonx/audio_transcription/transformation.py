"""
Translates from OpenAI's `/v1/audio/transcriptions` to IBM WatsonX's `/ml/v1/audio/transcriptions`

WatsonX follows the OpenAI spec for audio transcription.
"""

from collections.abc import Mapping
from typing import Final

from httpx import Response
from pydantic import ConfigDict, TypeAdapter

import litellm
from litellm.litellm_core_utils.audio_utils.utils import process_audio_file
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.types.llms.openai import (
    AllMessageValues,
    OpenAIAudioTranscriptionOptionalParams,
)
from litellm.types.llms.watsonx import WatsonXAudioTranscriptionRequestBody
from litellm.types.utils import FileTypes, TranscriptionResponse

from ...base_llm.audio_transcription.transformation import (
    AudioTranscriptionRequestData,
)
from ...openai.transcriptions.whisper_transformation import (
    OpenAIWhisperAudioTranscriptionConfig,
)
from ..common_utils import IBMWatsonXMixin, WatsonXCallAuth, credential_str, with_watsonx_credentials

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_DECODED_JSON: Final = TypeAdapter(object)


class IBMWatsonXAudioTranscriptionConfig(IBMWatsonXMixin, OpenAIWhisperAudioTranscriptionConfig):
    """
    IBM WatsonX Audio Transcription Config

    WatsonX follows the OpenAI spec for audio transcription, so this class
    inherits from OpenAIWhisperAudioTranscriptionConfig and uses IBMWatsonXMixin
    for authentication and URL construction.
    """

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
        """
        Validate environment for audio transcription.

        Removes Content-Type header so httpx can set multipart/form-data automatically.
        """
        auth: Final = _call_auth(optional_params, api_key, api_base)
        result: Final = IBMWatsonXMixin.validate_environment(
            self,
            headers=headers,
            model=model,
            messages=messages,
            optional_params={**optional_params, "token": auth.token, "zen_api_key": auth.zen_api_key},
            litellm_params=litellm_params,
            api_key=auth.api_key,
            api_base=auth.api_base,
        )
        # Remove Content-Type so httpx sets multipart/form-data automatically
        result.pop("Content-Type", None)
        return result

    def get_supported_openai_params(self, model: str) -> list[OpenAIAudioTranscriptionOptionalParams]:
        """
        Get the supported OpenAI params for WatsonX audio transcription.
        """
        return [
            "language",
            "prompt",
            "response_format",
            "temperature",
            "timestamp_granularities",
        ]

    def transform_audio_transcription_request(
        self,
        model: str,
        audio_file: FileTypes,
        optional_params: dict,
        litellm_params: Mapping[str, object],
    ) -> AudioTranscriptionRequestData:
        """
        Transform the audio transcription request for WatsonX.

        WatsonX expects multipart/form-data with:
        - file: the audio file
        - model: the model name (without watsonx/ prefix)
        - project_id: the project ID (as form field, not query param)
        - space_id: the space ID (as form field, not query param)
        - other optional params
        """
        # Use common utility to process the audio file
        processed_audio: Final = process_audio_file(audio_file)
        project_id: Final = optional_params.get("project_id") or optional_params.get("watsonx_project")
        space_id: Final = optional_params.get("space_id")
        # api_params = _get_api_params(params=optional_params, model=model)

        # Initialize form data with required fields
        form_data: Final[WatsonXAudioTranscriptionRequestBody] = {"model": model}

        # Only add project_id or space_id if they were explicitly provided by the user
        if project_id:
            form_data["project_id"] = project_id
        elif space_id:
            form_data["space_id"] = space_id

        # Add supported OpenAI params to form data
        supported_params: Final = self.get_supported_openai_params(model)
        for key, value in optional_params.items():
            if key in supported_params and value is not None:
                form_data[key] = value

        # Prepare files dict with the audio file
        files: Final = {
            "file": (
                processed_audio.filename,
                processed_audio.file_content,
                processed_audio.content_type,
            )
        }

        # Convert TypedDict to regular dict for AudioTranscriptionRequestData
        form_data_dict: Final[dict[str, object]] = dict(form_data)

        return AudioTranscriptionRequestData(data=form_data_dict, files=files)

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        """
        Construct the complete URL for WatsonX audio transcription.

        URL format: {api_base}/ml/v1/audio/transcriptions?version={version}

        Note: project_id or space_id is sent as form data, not as a query parameter
        """
        # Get base URL
        url = self._get_base_url(api_base=_call_auth(optional_params, api_key, api_base).api_base)

        # Add the audio transcription endpoint
        url = join_api_base(url, "ml/v1/audio/transcriptions")

        # Add version parameter (only version in query string, not project_id)
        api_version: Final = optional_params.get("api_version", None) or litellm.WATSONX_DEFAULT_API_VERSION
        url = f"{url}?version={api_version}"

        return url

    def transform_audio_transcription_response(
        self,
        raw_response: Response,
    ) -> TranscriptionResponse:
        """
        Transform the audio transcription response from WatsonX.

        WatsonX may include a 'model' field in the response, which needs to be
        removed before creating the TranscriptionResponse object.
        """
        try:
            raw_response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            raise ValueError(f"Error transforming response to json: {e}")

        # Extract only valid fields for TranscriptionResponse.__init__()
        # TranscriptionResponse only accepts 'text' and 'usage' in __init__()
        response_object: Final = _JSON_OBJECT.validate_python(raw_response_json)
        text: Final = response_object.get("text")
        usage: Final = response_object.get("usage")

        # Create response with only valid fields
        response_kwargs: Final = {}
        if text is not None:
            response_kwargs["text"] = text
        if usage is not None:
            response_kwargs["usage"] = usage

        if not response_kwargs:
            raise ValueError("Invalid response format. Received response does not match the expected format.")

        response: Final = TranscriptionResponse(**response_kwargs)

        # Add other fields using dictionary-style assignment (like duration, task, etc.)
        # Skip fields that TranscriptionResponse doesn't accept in __init__()
        for key, value in response_object.items():
            if key not in [
                "text",
                "usage",
                "model",
            ]:  # text/usage already set, model should be excluded
                response[key] = value

        return response


def _call_auth(optional_params: Mapping[str, object], api_key: str | None, api_base: str | None) -> WatsonXCallAuth:
    return with_watsonx_credentials(
        optional_params.get("wx_credentials", optional_params.get("watsonx_credentials")),
        WatsonXCallAuth(
            api_key=api_key,
            api_base=api_base,
            token=credential_str(optional_params.get("token")),
            zen_api_key=credential_str(optional_params.get("zen_api_key")),
        ),
    )
