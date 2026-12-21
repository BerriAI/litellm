"""
Vertex AI Video Generation Transformation

Handles transformation of requests/responses for Vertex AI's Veo video generation API.
Based on: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/veo-video-generation
"""

import base64
import time
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final, Protocol, SupportsFloat, SupportsIndex, TypedDict, cast

import httpx
from httpx._types import FileContent, RequestFiles
from typing_extensions import Buffer, ReadOnly

import litellm
from litellm.constants import DEFAULT_GOOGLE_VIDEO_DURATION_SECONDS
from litellm.images.utils import ImageEditRequestUtils
from litellm.litellm_core_utils.core_helpers import (
    decoded_json_object,
    has_attributes,
    json_contains,
    require_attributes,
    require_get,
    subscript,
)
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.unparseable_response import reply_wording_note
from litellm.llms.base_llm.videos.async_task_utils import unsupported_video_fields
from litellm.llms.base_llm.videos.transformation import BaseVideoConfig
from litellm.llms.vertex_ai.common_utils import (
    convert_vertex_datetime_to_openai_datetime,
    get_vertex_base_url,
    pop_vertex_request_labels,
)
from litellm.llms.vertex_ai.request_labels import caller_labels_header_names, vertex_request_label_fields
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.types.router import GenericLiteLLMParams
from litellm.types.videos.main import CharacterObject, VideoCreateOptionalRequestParams, VideoObject
from litellm.types.videos.utils import (
    encode_video_id_with_provider,
    extract_original_video_id,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.llms.base_llm.chat.transformation import (
        BaseLLMException as _BaseLLMException,
    )
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    LiteLLMLoggingObj = _LiteLLMLoggingObj
    BaseLLMException = _BaseLLMException
else:
    LiteLLMLoggingObj = Any
    BaseLLMException = Any


class _VeoVideo(TypedDict, total=False):
    gcsUri: ReadOnly[str]
    bytesBase64Encoded: ReadOnly[str]
    mimeType: ReadOnly[str]


class _VeoOperationResponse(TypedDict, total=False):
    videos: ReadOnly[Sequence[_VeoVideo]]


class _VeoOperationMetadata(TypedDict, total=False):
    createTime: ReadOnly[str]


class _VeoOperation(TypedDict, total=False):
    name: ReadOnly[str]
    done: ReadOnly[bool]
    metadata: ReadOnly[_VeoOperationMetadata]
    response: ReadOnly[_VeoOperationResponse]


def _parse_veo_operation(raw_response: httpx.Response) -> _VeoOperation:
    operation: Final[_VeoOperation] = raw_response.json()
    return operation


def veo_video_count_from_parameters(parameters: Mapping[str, object]) -> int | None:
    sample_count: Final = parameters.get("sampleCount")
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 1:
        return None
    return sample_count


def _build_vertex_video_usage_from_request_data(
    request_data: Mapping[str, object] | None,
) -> dict[str, float | str]:
    """Build usage metadata (duration, resolution, video count) for video cost calculation."""
    usage_data: Final[dict[str, float | str]] = {}
    if not request_data:
        return usage_data

    parameters: Final = decoded_json_object(request_data.get("parameters", {}))
    duration: Final = parameters.get("durationSeconds") or DEFAULT_GOOGLE_VIDEO_DURATION_SECONDS
    if isinstance(duration, (str, Buffer, SupportsFloat, SupportsIndex)):
        try:
            usage_data["duration_seconds"] = float(duration)
        except (ValueError, TypeError):
            pass
    res: Final = parameters.get("resolution")
    if res is not None and str(res).strip() != "":
        usage_data["video_resolution"] = str(res).strip().lower()
    video_count: Final = veo_video_count_from_parameters(parameters)
    if video_count is not None:
        usage_data["video_count"] = video_count
    return usage_data


class _Seekable(Protocol):
    def seek(self, offset: int, /) -> object: ...


class _BinaryReadable(Protocol):
    def read(self) -> bytes: ...


def _convert_image_to_vertex_format(image_file: object) -> dict[str, str]:
    """
    Convert image file to Vertex AI format with base64 encoding and MIME type.

    Args:
        image_file: File-like object opened in binary mode (e.g., open("path", "rb"))

    Returns:
        Dict with bytesBase64Encoded and mimeType
    """
    mime_type: Final = ImageEditRequestUtils.get_image_content_type(image_file)

    if has_attributes(image_file, _Seekable, "seek"):
        image_file.seek(0)
    image_bytes: Final = require_attributes(image_file, _BinaryReadable, "read").read()
    base64_encoded: Final = base64.b64encode(image_bytes).decode("utf-8")

    return {"bytesBase64Encoded": base64_encoded, "mimeType": mime_type}


class VertexAIVideoConfig(BaseVideoConfig, VertexBase):
    """
    Configuration class for Vertex AI (Veo) video generation.

    Veo uses a long-running operation model:
    1. POST to :predictLongRunning returns operation name
    2. Poll operation using :fetchPredictOperation until done=true
    3. Extract video data (base64) from response
    """

    _OPENAI_VIDEO_SIZE_TO_ASPECT_RATIO: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "1280x720": "16:9",
            "1920x1080": "16:9",
            "720x1280": "9:16",
            "1080x1920": "9:16",
        }
    )
    _OPENAI_VIDEO_SIZE_TO_RESOLUTION: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "1280x720": "720p",
            "1920x1080": "1080p",
            "720x1280": "720p",
            "1080x1920": "1080p",
        }
    )

    def __init__(self):
        BaseVideoConfig.__init__(self)
        VertexBase.__init__(self)

    @staticmethod
    def extract_model_from_operation_name(operation_name: str) -> str | None:
        """
        Extract the model name from a Vertex AI operation name.

        Args:
            operation_name: Operation name in format:
                projects/PROJECT/locations/LOCATION/publishers/google/models/MODEL/operations/OPERATION_ID

        Returns:
            Model name (e.g., "veo-2.0-generate-001") or None if extraction fails
        """
        parts: Final = operation_name.split("/")
        # Model is at index 7 in the operation name format
        if len(parts) >= 8:
            return parts[7]
        return None

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Get the list of supported OpenAI parameters for Veo video generation.
        Veo supports minimal parameters compared to OpenAI.
        """
        return ["model", "prompt", "input_reference", "seconds", "size"]

    def map_openai_params(
        self,
        video_create_optional_params: VideoCreateOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        """
        Map OpenAI-style parameters to Veo format.

        Mappings:
        - prompt → prompt (in instances)
        - input_reference → image (in instances)
        - size → aspectRatio (e.g., "1280x720" → "16:9")
        - size → resolution for models with resolution-tier pricing when inferable
          ("1280x720"/"720x1280" → "720p", "1920x1080"/"1080x1920" → "1080p");
          skipped if ``resolution`` is already set
        - seconds → durationSeconds (defaults to 4 seconds if not provided)
        """
        _ = unsupported_video_fields(
            video_create_optional_params,
            model,
            "vertex_ai",
            drop_params,
            frozenset({"duration", "seed", "aspect_ratio", "generate_audio"}),
        )
        mapped_params: Final[dict[str, object]] = {}

        # Map input_reference to image (will be processed in transform_video_create_request)
        if "input_reference" in video_create_optional_params:
            mapped_params["image"] = video_create_optional_params["input_reference"]
        elif "image" in video_create_optional_params:
            mapped_params["image"] = video_create_optional_params["image"]

        # Pass through a provider-specific parameters block if provided directly
        if "parameters" in video_create_optional_params:
            mapped_params["parameters"] = video_create_optional_params["parameters"]

        if "resolution" in video_create_optional_params:
            mapped_params["resolution"] = video_create_optional_params["resolution"]

        # Map size to aspectRatio
        if "size" in video_create_optional_params:
            size: Final = video_create_optional_params["size"]
            if size is not None:
                aspect_ratio: Final = self._convert_size_to_aspect_ratio(size)
                if aspect_ratio:
                    mapped_params["aspectRatio"] = aspect_ratio
                nested_params: Final = video_create_optional_params.get("parameters")
                has_resolution = "resolution" in mapped_params or (
                    isinstance(nested_params, dict) and nested_params.get("resolution") is not None
                )
                supports_resolution = self._supports_resolution_inference(model)
                if supports_resolution and not has_resolution:
                    inferred_resolution = self._convert_size_to_resolution(size)
                    if inferred_resolution is not None:
                        mapped_params["resolution"] = inferred_resolution

        # Map seconds to durationSeconds, default to 4 seconds (matching OpenAI)
        if "seconds" in video_create_optional_params:
            seconds: Final = video_create_optional_params["seconds"]
            try:
                duration: Final = int(seconds) if isinstance(seconds, str) else seconds
                if duration is not None:
                    mapped_params["durationSeconds"] = duration
            except (ValueError, TypeError):
                # If conversion fails, use default
                pass

        return mapped_params

    def _convert_size_to_aspect_ratio(self, size: str) -> str | None:
        """
        Convert OpenAI size format to Veo aspectRatio format.

        Supported aspect ratios: 9:16 (portrait), 16:9 (landscape)
        """
        if not size:
            return None

        return self._OPENAI_VIDEO_SIZE_TO_ASPECT_RATIO.get(size, "16:9")

    def _convert_size_to_resolution(self, size: str) -> str | None:
        return self._OPENAI_VIDEO_SIZE_TO_RESOLUTION.get(size)

    @staticmethod
    def _supports_resolution_inference(model: str) -> bool:
        model_key: Final = model if model.startswith("vertex_ai/") else f"vertex_ai/{model}"
        model_info: Final = litellm.model_cost.get(model_key)
        return model_info is not None and model_info.get("output_cost_per_second_1080p") is not None

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        api_key: str | None = None,
        litellm_params: GenericLiteLLMParams | Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """
        Validate environment and return headers for Vertex AI OCR.

        Vertex AI uses Bearer token authentication with access token from credentials.
        """
        # Extract Vertex AI parameters using safe helpers from VertexBase
        # Use safe_get_* methods that don't mutate litellm_params dict
        # Ensure litellm_params is a dict for type checking
        params_dict: Final[dict[str, object]] = (
            cast(dict[str, object], litellm_params) if litellm_params is not None else {}
        )

        vertex_project: Final = VertexBase.safe_get_vertex_ai_project(litellm_params=params_dict)
        vertex_credentials: Final = VertexBase.safe_get_vertex_ai_credentials(litellm_params=params_dict)

        # Get access token from Vertex credentials
        access_token, project_id = self.get_access_token(
            credentials=vertex_credentials,
            project_id=vertex_project,
        )

        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            **headers,
        }

        return headers

    def get_complete_url(
        self,
        model: str,
        api_base: str | None,
        litellm_params: dict[str, object],
    ) -> str:
        """
        Get the complete URL for Veo video generation.

        Returns URL for :predictLongRunning endpoint:
        https://LOCATION-aiplatform.googleapis.com/v1/projects/PROJECT/locations/LOCATION/publishers/google/models/MODEL:predictLongRunning
        """
        vertex_project: Final = VertexBase.safe_get_vertex_ai_project(litellm_params)
        vertex_location = VertexBase.safe_get_vertex_ai_location(litellm_params)

        if not vertex_project:
            raise ValueError(
                "vertex_project is required for Vertex AI video generation. "
                "Set it via environment variable VERTEXAI_PROJECT or pass as parameter."
            )

        # Default to us-central1 if no location specified
        vertex_location = vertex_location or "us-central1"

        # Extract model name (remove vertex_ai/ prefix if present)
        model_name: Final = model.replace("vertex_ai/", "")

        # Construct the URL
        base_url: Final = api_base or get_vertex_base_url(vertex_location)

        url: Final = join_api_base(
            base_url, f"v1/projects/{vertex_project}/locations/{vertex_location}/publishers/google/models/{model_name}"
        )

        return url

    def transform_video_create_request(
        self,
        model: str,
        prompt: str,
        api_base: str,
        video_create_optional_request_params: dict[str, object],
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, str],
    ) -> tuple[dict[str, object], RequestFiles, str]:
        """
        Transform the video creation request for Veo API.

        Veo expects:
        {
            "instances": [
                {
                    "prompt": "A cat playing with a ball of yarn",
                    "image": {
                        "bytesBase64Encoded": "...",
                        "mimeType": "image/jpeg"
                    }
                }
            ],
            "parameters": {
                "aspectRatio": "16:9",
                "durationSeconds": 8
            }
        }
        """
        for name in caller_labels_header_names(headers):
            del headers[name]  # rebind-ok: the handler posts this dict, so a caller-set labels header must go
        # Build instance with prompt
        instance_dict: Final[dict[str, object]] = {"prompt": prompt}
        params_copy: Final = video_create_optional_request_params.copy()
        labels: Final = (
            pop_vertex_request_labels(params_copy, dict(litellm_params)) if vertex_request_label_fields() else None
        )

        # Check if user wants to provide full instance dict
        if "instances" in params_copy and isinstance(params_copy["instances"], dict):
            # Replace/merge with user-provided instance
            instance_dict.update(params_copy["instances"])
            params_copy.pop("instances")
        elif "image" in params_copy and params_copy["image"] is not None:
            image: Final = params_copy["image"]
            if isinstance(image, dict):
                # Already in Vertex format e.g. {"gcsUri": "gs://..."} or
                # {"bytesBase64Encoded": "...", "mimeType": "..."}
                image_data = image
            elif isinstance(image, str) and image.startswith("gs://"):
                # Bare GCS URI — Vertex AI accepts gcsUri natively, no download needed
                image_data = {"gcsUri": image}
            elif isinstance(image, str):
                raise ValueError(
                    f"Unsupported image value '{image}'. "
                    "Provide a GCS URI (gs://...), a dict with 'gcsUri' or "
                    "'bytesBase64Encoded'/'mimeType', or a binary file-like object."
                )
            else:
                # File-like object — encode to base64
                image_data = _convert_image_to_vertex_format(image)
            instance_dict["image"] = image_data
            params_copy.pop("image")

        # Extract a nested "parameters" block that map_openai_params may have placed
        # inside params_copy (e.g. from provider-specific pass-through).  Merging it
        # flat prevents the double-nesting bug:
        #   {"parameters": {"parameters": {...}}}  ← wrong
        #   {"parameters": {...}}                  ← correct
        nested_params: Final = params_copy.pop("parameters", None)
        vertex_params: Final[dict[str, object]] = {}
        if isinstance(nested_params, dict):
            vertex_params.update(nested_params)
        vertex_params.update(params_copy)

        # Build request data directly (TypedDict doesn't have model_dump)
        request_data: Final[dict[str, object]] = {"instances": [instance_dict]}

        # Only add parameters if there are any
        if vertex_params:
            request_data["parameters"] = vertex_params
        if labels:
            request_data["labels"] = labels

        # Append :predictLongRunning endpoint to api_base
        url: Final = f"{api_base}:predictLongRunning"

        # No files needed - everything is in JSON
        return request_data, [], url

    def transform_video_create_response(
        self,
        model: str,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None = None,
        request_data: Mapping[str, object] | None = None,
    ) -> VideoObject:
        """
        Transform the Veo video creation response.

        Veo returns:
        {
            "name": "projects/PROJECT_ID/locations/LOCATION/publishers/google/models/MODEL/operations/OPERATION_ID"
        }

        We return this as a VideoObject with:
        - id: operation name (used for polling)
        - status: "processing"
        - usage: includes duration_seconds and optional video_resolution for cost calculation
        """
        response_data: Final = _parse_veo_operation(raw_response)

        operation_name: Final = response_data.get("name")
        if not operation_name:
            raise ValueError(
                f"No operation name in Veo response, it has no 'name' field{reply_wording_note(response_data)}"
            ) from None

        if custom_llm_provider:
            video_id = encode_video_id_with_provider(operation_name, custom_llm_provider, model)
        else:
            video_id = operation_name

        video_obj: Final = VideoObject(id=video_id, object="video", status="processing", model=model)

        video_obj.usage = _build_vertex_video_usage_from_request_data(request_data)
        return video_obj

    def transform_video_status_retrieve_request(
        self,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
    ) -> tuple[str, dict[str, str]]:
        """
        Transform the video status retrieve request for Veo API.

        Veo polls operations using :fetchPredictOperation endpoint with POST request.
        """
        operation_name: Final = extract_original_video_id(video_id)
        model: Final = self.extract_model_from_operation_name(operation_name)

        if not model:
            raise ValueError(
                f"Invalid operation name format: {operation_name}. "
                "Expected format: projects/PROJECT/locations/LOCATION/publishers/google/models/MODEL/operations/OPERATION_ID"
            )

        # Construct the full URL including model ID
        # URL format: https://LOCATION-aiplatform.googleapis.com/v1/projects/PROJECT/locations/LOCATION/publishers/google/models/MODEL:fetchPredictOperation
        # Strip trailing slashes from api_base and append model
        url: Final = join_api_base(api_base, f"{model}:fetchPredictOperation")

        # Request body contains the operation name
        params: Final = {"operationName": operation_name}

        return url, params

    def transform_video_status_retrieve_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None = None,
        client: "HTTPHandler | None" = None,
    ) -> VideoObject:
        """
        Transform the Veo operation status response.

        Veo returns:
        {
            "name": "projects/.../operations/OPERATION_ID",
            "done": false  # or true when complete
        }

        When done=true:
        {
            "name": "projects/.../operations/OPERATION_ID",
            "done": true,
            "response": {
                "@type": "type.googleapis.com/cloud.ai.large_models.vision.GenerateVideoResponse",
                "raiMediaFilteredCount": 0,
                "videos": [
                    {
                        "bytesBase64Encoded": "...",
                        "mimeType": "video/mp4"
                    }
                ]
            }
        }
        """
        response_data: Final = _parse_veo_operation(raw_response)

        operation_name: Final = response_data.get("name", "")
        is_done: Final = response_data.get("done", False)
        error_data: Final = response_data.get("error")

        # Extract model from operation name
        model: Final = self.extract_model_from_operation_name(operation_name)

        if custom_llm_provider:
            video_id = encode_video_id_with_provider(operation_name, custom_llm_provider, model)
        else:
            video_id = operation_name

        # Convert createTime to Unix timestamp
        create_time_str: Final = response_data.get("metadata", {}).get("createTime")
        if create_time_str:
            try:
                created_at = convert_vertex_datetime_to_openai_datetime(create_time_str)
            except Exception:
                created_at = int(time.time())
        else:
            created_at = int(time.time())

        if error_data:
            status = "failed"
        elif is_done:
            status = "completed"
        else:
            status = "processing"

        video_obj: Final = VideoObject(
            id=video_id,
            object="video",
            status=status,
            model=model,
            created_at=created_at,
            error=error_data,
        )
        return video_obj

    def transform_video_content_request(
        self,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
        variant: str | None = None,
    ) -> tuple[str, dict[str, str]]:
        """
        Transform the video content request for Veo API.

        For Veo, we need to:
        1. Poll the operation status to ensure it's complete
        2. Extract the base64 video data from the response
        3. Return it for decoding

        Since we need to make an HTTP call here, we'll use the same fetchPredictOperation
        approach as status retrieval.
        """
        return self.transform_video_status_retrieve_request(video_id, api_base, litellm_params, headers)

    def transform_video_content_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        client: "HTTPHandler | None" = None,
    ) -> bytes:
        """
        Transform the Veo video content download response.

        Extracts the base64 encoded video from the response and decodes it to bytes.
        """
        response_data: Final = _parse_veo_operation(raw_response)

        if not response_data.get("done", False):
            raise ValueError(
                "Video generation is not complete yet. Please check status with video_status() before downloading."
            )

        try:
            video_response: Final = response_data.get("response", {})
            videos: Final = video_response.get("videos", [])

            if not videos or len(videos) == 0:
                raise ValueError("No video data found in completed operation")

            # Get the first video
            video_data: Final = videos[0]
            base64_encoded: Final = video_data.get("bytesBase64Encoded")

            if not base64_encoded:
                raise ValueError("No base64 encoded video data found")

            # Decode base64 to bytes
            video_bytes: Final = base64.b64decode(base64_encoded)
            return video_bytes

        except (KeyError, IndexError) as e:
            raise ValueError(f"Failed to extract video data: {e}")

    def transform_video_remix_request(
        self,
        video_id: str,
        prompt: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
        extra_body: dict[str, object] | None = None,
    ) -> tuple[str, dict[str, object]]:
        """
        Video remix is not supported by Veo API.
        """
        raise NotImplementedError(
            "Video remix is not supported by Vertex AI Veo. Please use video_generation() to create new videos."
        )

    def transform_video_remix_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None = None,
    ) -> VideoObject:
        """Video remix is not supported."""
        raise NotImplementedError("Video remix is not supported by Vertex AI Veo.")

    def transform_video_list_request(
        self,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
        after: str | None = None,
        limit: int | None = None,
        order: str | None = None,
        extra_query: dict[str, object] | None = None,
    ) -> tuple[str, dict[str, object]]:
        """
        Video list is not supported by Veo API.
        """
        raise NotImplementedError(
            "Video list is not supported by Vertex AI Veo. "
            "Use the operations endpoint directly if you need to list operations."
        )

    def transform_video_list_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None = None,
    ) -> dict[str, str]:
        """Video list is not supported."""
        raise NotImplementedError("Video list is not supported by Vertex AI Veo.")

    def transform_video_delete_request(
        self,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
    ) -> tuple[str, dict[str, object]]:
        """
        Video delete is not supported by Veo API.
        """
        raise NotImplementedError(
            "Video delete is not supported by Vertex AI Veo. Videos are automatically cleaned up by Google."
        )

    def transform_video_delete_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> VideoObject:
        """Video delete is not supported."""
        raise NotImplementedError("Video delete is not supported by Vertex AI Veo.")

    def transform_video_create_character_request(
        self,
        name: str,
        video: object,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
    ) -> tuple[str, list[object]]:
        raise NotImplementedError("video create character is not supported for Vertex AI")

    def transform_video_create_character_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> CharacterObject:
        raise NotImplementedError("video create character is not supported for Vertex AI")

    def transform_video_get_character_request(
        self,
        character_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
    ) -> tuple[str, dict[str, object]]:
        raise NotImplementedError("video get character is not supported for Vertex AI")

    def transform_video_get_character_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
    ) -> CharacterObject:
        raise NotImplementedError("video get character is not supported for Vertex AI")

    def get_video_edit_prefetch_params(
        self,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
    ) -> tuple[str, dict[str, str]]:
        """Return the fetchPredictOperation URL and body needed to retrieve the source video."""
        return self.transform_video_status_retrieve_request(
            video_id=video_id,
            api_base=api_base,
            litellm_params=litellm_params,
            headers=headers,
        )

    def transform_video_edit_request(
        self,
        prompt: str,
        video_id: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
        video_file: FileContent | None = None,
        extra_body: dict[str, object] | None = None,
        prefetched_source_data: dict[str, object] | None = None,
    ) -> tuple[str, Mapping[str, object], RequestFiles | None]:
        """
        Build a predictLongRunning edit request from the pre-fetched source video.

        The actual fetchPredictOperation HTTP call is hoisted into the handler so
        it can use the shared async/sync httpx client instead of blocking the loop.
        """
        if prefetched_source_data is None:
            raise ValueError(
                "prefetched_source_data is required for Vertex AI video edit. "
                "Ensure get_video_edit_prefetch_params is called by the handler."
            )

        if not prefetched_source_data.get("done", False):
            raise ValueError("Source video generation is not complete yet. Check the video status before editing.")

        source_response: Final = require_get(prefetched_source_data.get("response", {}))
        videos: Final = source_response.get("videos", [])
        if not videos:
            raise ValueError("No videos found in the completed operation. Cannot edit.")

        source_video: Final = subscript(videos, 0)
        video_input: Final[dict[str, object]] = {}
        if json_contains(source_video, "gcsUri"):
            video_input["gcsUri"] = subscript(source_video, "gcsUri")
        elif json_contains(source_video, "bytesBase64Encoded"):
            video_input["bytesBase64Encoded"] = subscript(source_video, "bytesBase64Encoded")
            video_input["mimeType"] = require_get(source_video).get("mimeType", "video/mp4")
        else:
            raise ValueError("Source video has neither gcsUri nor bytesBase64Encoded. Cannot edit.")

        operation_name: Final = extract_original_video_id(video_id)
        model: Final = self.extract_model_from_operation_name(operation_name) or ""

        instance_dict: Final[dict[str, object]] = {"prompt": prompt, "video": video_input}
        request_data: Final[dict[str, object]] = {"instances": [instance_dict]}

        if extra_body:
            extra_body_copy: Final = dict(extra_body)
            nested_params: Final = extra_body_copy.pop("parameters", None)
            vertex_params: Final[dict[str, object]] = {}
            if isinstance(nested_params, dict):
                vertex_params.update(nested_params)
            vertex_params.update(extra_body_copy)
            if vertex_params:
                request_data["parameters"] = vertex_params

        edit_url: Final = join_api_base(api_base, f"{model}:predictLongRunning")
        return edit_url, request_data, None

    def transform_video_edit_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None = None,
        request_data: Mapping[str, object] | None = None,
    ) -> VideoObject:
        """
        Transform the Veo video edit response.

        Veo returns the same operation response as video generation:
        {"name": "projects/.../operations/OPERATION_ID"}

        usage includes duration_seconds and optional video_resolution from the
        edit request parameters for cost calculation.
        """
        response_data: Final = _parse_veo_operation(raw_response)

        operation_name: Final = response_data.get("name")
        if not operation_name:
            raise ValueError(
                f"No operation name in Veo edit response, it has no 'name' field{reply_wording_note(response_data)}"
            ) from None

        model: Final = self.extract_model_from_operation_name(operation_name) or ""

        if custom_llm_provider:
            video_id = encode_video_id_with_provider(operation_name, custom_llm_provider, model)
        else:
            video_id = operation_name

        video_obj: Final = VideoObject(
            id=video_id,
            object="video",
            status="processing",
            model=model,
        )
        video_obj.usage = _build_vertex_video_usage_from_request_data(request_data)
        return video_obj

    def transform_video_extension_request(
        self,
        prompt: str,
        video_id: str,
        seconds: str,
        api_base: str,
        litellm_params: GenericLiteLLMParams,
        headers: Mapping[str, object],
        extra_body: dict[str, object] | None = None,
    ) -> tuple[str, dict[str, object]]:
        raise NotImplementedError("video extension is not supported for Vertex AI")

    def transform_video_extension_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None = None,
    ) -> VideoObject:
        raise NotImplementedError("video extension is not supported for Vertex AI")

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        from litellm.llms.vertex_ai.common_utils import VertexAIError

        return VertexAIError(
            status_code=status_code,
            message=error_message,
            headers=headers,
        )
