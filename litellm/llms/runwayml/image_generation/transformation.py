import asyncio
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, cast

import httpx
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_logger
from litellm.constants import (
    RUNWAYML_DEFAULT_API_VERSION,
    RUNWAYML_DEFAULT_IMAGE_RATIO,
    RUNWAYML_IMAGE_SIZE_TO_RATIO,
    RUNWAYML_POLLING_TIMEOUT,
    RUNWAYML_RENDERED_RATIO_HIDDEN_PARAM,
)
from litellm.litellm_core_utils.core_helpers import decoded_json_object
from litellm.litellm_core_utils.url_utils import encode_url_path_segment, join_api_base
from litellm.llms.base_llm.image_generation.transformation import (
    BaseImageGenerationConfig,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import (
    AllMessageValues,
    OpenAIImageGenerationOptionalParams,
)
from litellm.types.utils import ImageObject, ImageResponse

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


class _RunwayMLTask(TypedDict, total=False):
    """The RunwayML task payload returned by POST /v1/text_to_image and GET /v1/tasks/{id}."""

    id: ReadOnly[str]
    status: ReadOnly[str]
    output: ReadOnly[Sequence[str | Mapping[str, str | None]] | None]
    failure: ReadOnly[str | None]
    failureCode: ReadOnly[str | None]


_JSON_VALUE: Final = TypeAdapter(object)


def _decoded_json(response: httpx.Response) -> object:
    return _JSON_VALUE.validate_python(response.json())


def _runway_task(decoded: object) -> _RunwayMLTask:
    task: Final = decoded_json_object(decoded)
    return cast(_RunwayMLTask, task)  # cast-ok: the payload passes through unvalidated, as before it was typed


def _parse_runway_task(response: httpx.Response) -> _RunwayMLTask:
    return _runway_task(_decoded_json(response))


class RunwayMLImageGenerationConfig(BaseImageGenerationConfig):
    """
    Configuration for RunwayML image generation models.
    """

    DEFAULT_BASE_URL: str = "https://api.dev.runwayml.com"
    IMAGE_GENERATION_ENDPOINT: str = "v1/text_to_image"

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        stream: bool | None = None,
    ) -> str:
        """
        Get the complete url for the request

        Some providers need `model` in `api_base`
        """
        return join_api_base(self._base_url(api_base), self.IMAGE_GENERATION_ENDPOINT)

    def _base_url(self, api_base: object) -> str:
        configured: Final = api_base if isinstance(api_base, str) else None
        return configured or get_secret_str("RUNWAYML_API_BASE") or self.DEFAULT_BASE_URL

    def _task_url(self, api_base: object, task_id: str) -> str:
        encoded_task_id: Final = encode_url_path_segment(task_id, field_name="task id")
        return join_api_base(self._base_url(api_base), f"v1/tasks/{encoded_task_id}")

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        final_api_key: Final[str | None] = (
            api_key or get_secret_str("RUNWAYML_API_SECRET") or get_secret_str("RUNWAYML_API_KEY")
        )
        if not final_api_key:
            raise ValueError("RUNWAYML_API_SECRET or RUNWAYML_API_KEY is not set")

        headers["Authorization"] = f"Bearer {final_api_key}"
        headers["X-Runway-Version"] = RUNWAYML_DEFAULT_API_VERSION
        return headers

    @staticmethod
    def _transform_runwayml_response_to_openai(
        response_data: _RunwayMLTask,
        model_response: ImageResponse,
    ) -> ImageResponse:
        """
        Transform RunwayML response format to OpenAI ImageResponse format.

        RunwayML response format (after polling):
        {
            "id": "task_123...",
            "status": "SUCCEEDED",
            "output": ["https://cloudfront.net/.../image.png"],
            "completedAt": "2025-11-13T..."
        }

        OpenAI ImageResponse format:
        {
            "data": [
                {
                    "url": "https://cloudfront.net/.../image.png",
                    "b64_json": null
                }
            ]
        }

        Args:
            response_data: JSON response from RunwayML (after polling completes)
            model_response: ImageResponse object to populate

        Returns:
            Populated ImageResponse in OpenAI format
        """
        if not model_response.data:
            model_response.data = []

        # Handle RunwayML response format
        # Response contains task.output with image URL(s)
        output: Final = response_data.get("output", [])

        if isinstance(output, list):
            for image_item in output:
                if isinstance(image_item, str):
                    # If output is a list of URL strings
                    model_response.data.append(
                        ImageObject(
                            url=image_item,
                            b64_json=None,
                        )
                    )
                elif isinstance(image_item, dict):
                    # If output contains dict with url/b64_json
                    model_response.data.append(
                        ImageObject(
                            url=image_item.get("url", None),
                            b64_json=image_item.get("b64_json", None),
                        )
                    )

        return model_response

    @staticmethod
    def _check_timeout(start_time: float, timeout_secs: float) -> None:
        """
        Check if operation has timed out.

        Args:
            start_time: Start time of the operation
            timeout_secs: Timeout duration in seconds

        Raises:
            TimeoutError: If operation has exceeded timeout
        """
        if time.time() - start_time > timeout_secs:
            raise TimeoutError(f"RunwayML task polling timed out after {timeout_secs} seconds")

    @staticmethod
    def _check_task_status(response_data: _RunwayMLTask) -> str:
        """
        Check RunwayML task status from response.

        RunwayML statuses: PENDING, RUNNING, SUCCEEDED, FAILED, CANCELLED, THROTTLED

        Args:
            response_data: JSON response from RunwayML task endpoint

        Returns:
            Normalized status string: "running", "succeeded", or raises on failure

        Raises:
            ValueError: If task failed or status is unknown
        """
        status: Final = response_data.get("status", "").upper()

        verbose_logger.debug("RunwayML task status: %s", status)

        if status == "SUCCEEDED":
            return "succeeded"
        elif status == "FAILED":
            failure_reason: Final = response_data.get("failure", "Unknown error")
            failure_code: Final = response_data.get("failureCode", "unknown")
            raise ValueError(f"RunwayML image generation failed: {failure_reason} (code: {failure_code})")
        elif status == "CANCELLED":
            raise ValueError("RunwayML image generation was cancelled")
        elif status in ["PENDING", "RUNNING", "THROTTLED"]:
            return "running"
        else:
            raise ValueError(f"Unknown RunwayML task status: {status}")

    @staticmethod
    def _raise_for_poll_status(response: httpx.Response) -> None:
        if not response.is_success:
            raise httpx.HTTPStatusError(
                f"RunwayML task status request failed with status code {response.status_code}",
                request=response.request,
                response=response,
            )

    def _poll_task_sync(
        self,
        task_url: str,
        headers: dict[str, str],
        timeout_secs: float = 600,
        ssl_verify: object = None,
    ) -> httpx.Response:
        """
        Poll RunwayML task until completion (sync).

        RunwayML POST returns immediately with a task that has status PENDING/RUNNING.
        We need to poll GET /v1/tasks/{task_id} until status is SUCCEEDED or FAILED.

        Args:
            task_url: The task status URL to poll
            headers: Request headers (including auth)
            timeout_secs: Total timeout in seconds (default: 600s = 10 minutes)
            ssl_verify: The deployment's TLS verification setting, as used to create the task

        Returns:
            Final response with completed task
        """
        from litellm.llms.custom_httpx.http_handler import default_cached_client_timeout, get_httpx_client

        client: Final = get_httpx_client(params={"ssl_verify": ssl_verify, "timeout": default_cached_client_timeout()})
        start_time: Final = time.time()

        verbose_logger.debug("Polling RunwayML task: %s", task_url)

        while True:
            self._check_timeout(start_time=start_time, timeout_secs=timeout_secs)

            # Poll the task status
            response = client.get(url=task_url, headers=headers)
            self._raise_for_poll_status(response)

            response_data: _RunwayMLTask = _parse_runway_task(response)

            # Check task status
            status = self._check_task_status(response_data=response_data)

            if status == "succeeded":
                return response
            elif status == "running":
                # Wait before polling again (RunwayML recommends 1-2 second intervals)
                time.sleep(2)

    async def _poll_task_async(
        self,
        task_url: str,
        headers: dict[str, str],
        timeout_secs: float = 600,
        ssl_verify: object = None,
    ) -> httpx.Response:
        """
        Poll RunwayML task until completion (async).

        Args:
            task_url: The task status URL to poll
            headers: Request headers (including auth)
            timeout_secs: Total timeout in seconds (default: 600s = 10 minutes)
            ssl_verify: The deployment's TLS verification setting, as used to create the task

        Returns:
            Final response with completed task
        """
        import litellm
        from litellm.llms.custom_httpx.http_handler import default_cached_client_timeout, get_async_httpx_client

        client: Final = get_async_httpx_client(
            llm_provider=litellm.LlmProviders.RUNWAYML,
            params={"ssl_verify": ssl_verify, "timeout": default_cached_client_timeout()},
        )
        start_time: Final = time.time()

        verbose_logger.debug("Polling RunwayML task (async): %s", task_url)

        while True:
            self._check_timeout(start_time=start_time, timeout_secs=timeout_secs)

            # Poll the task status
            response = await client.get(url=task_url, headers=headers)
            self._raise_for_poll_status(response)

            response_data: _RunwayMLTask = _parse_runway_task(response)

            # Check task status
            status = self._check_task_status(response_data=response_data)

            if status == "succeeded":
                return response
            elif status == "running":
                # Wait before polling again (RunwayML recommends 1-2 second intervals)
                await asyncio.sleep(2)

    def transform_image_generation_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ImageResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict[str, object],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ImageResponse:
        """
        Transform the image generation response to the litellm image response.

        RunwayML returns a task immediately with status PENDING/RUNNING.
        We need to poll the task until it completes (status SUCCEEDED).

        Initial response:
        {
            "id": "task_123...",
            "status": "PENDING" | "RUNNING",
            "createdAt": "2025-11-13T..."
        }

        After polling:
        {
            "id": "task_123...",
            "status": "SUCCEEDED",
            "output": ["https://cloudfront.net/.../image.png"],
            "completedAt": "2025-11-13T..."
        }
        """
        try:
            decoded: Final = _decoded_json(raw_response)
        except Exception as e:
            raise self.get_error_class(
                error_message=f"Error transforming image generation response: {e}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )
        response_data: _RunwayMLTask = _runway_task(decoded)

        verbose_logger.debug("RunwayML starting polling...")

        # Get task ID
        task_id: Final = response_data.get("id")
        if not task_id:
            raise ValueError("RunwayML response missing task ID")

        # Get headers for polling (need auth)
        poll_headers: Final = {
            "Authorization": raw_response.request.headers.get("Authorization", ""),
            "X-Runway-Version": raw_response.request.headers.get("X-Runway-Version", RUNWAYML_DEFAULT_API_VERSION),
        }

        # Poll until task completes
        raw_response = self._poll_task_sync(
            task_url=self._task_url(api_base=litellm_params.get("api_base"), task_id=task_id),
            headers=poll_headers,
            timeout_secs=RUNWAYML_POLLING_TIMEOUT,
            ssl_verify=litellm_params.get("ssl_verify"),
        )

        # Update response_data with polled result
        response_data = _parse_runway_task(raw_response)

        verbose_logger.debug("RunwayML polling complete, transforming to OpenAI format")

        # Transform RunwayML response to OpenAI format
        image_response: Final = self._transform_runwayml_response_to_openai(
            response_data=response_data,
            model_response=model_response,
        )
        rendered_ratio: Final = request_data.get("ratio")
        if isinstance(rendered_ratio, str):
            image_response.hidden_params[RUNWAYML_RENDERED_RATIO_HIDDEN_PARAM] = rendered_ratio
        return image_response

    async def async_transform_image_generation_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ImageResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict[str, object],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ImageResponse:
        """
        Async transform the image generation response to the litellm image response.

        RunwayML returns a task immediately with status PENDING/RUNNING.
        We need to poll the task until it completes (status SUCCEEDED) using async polling.
        """
        try:
            decoded: Final = _decoded_json(raw_response)
        except Exception as e:
            raise self.get_error_class(
                error_message=f"Error transforming image generation response: {e}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )
        response_data: _RunwayMLTask = _runway_task(decoded)

        verbose_logger.debug("RunwayML starting polling (async)...")

        # Get task ID
        task_id: Final = response_data.get("id")
        if not task_id:
            raise ValueError("RunwayML response missing task ID")

        # Get headers for polling (need auth)
        poll_headers: Final = {
            "Authorization": raw_response.request.headers.get("Authorization", ""),
            "X-Runway-Version": raw_response.request.headers.get("X-Runway-Version", RUNWAYML_DEFAULT_API_VERSION),
        }

        # Poll until task completes (async)
        raw_response = await self._poll_task_async(
            task_url=self._task_url(api_base=litellm_params.get("api_base"), task_id=task_id),
            headers=poll_headers,
            timeout_secs=RUNWAYML_POLLING_TIMEOUT,
            ssl_verify=litellm_params.get("ssl_verify"),
        )

        # Update response_data with polled result
        response_data = _parse_runway_task(raw_response)

        verbose_logger.debug("RunwayML polling complete (async), transforming to OpenAI format")

        # Transform RunwayML response to OpenAI format
        image_response: Final = self._transform_runwayml_response_to_openai(
            response_data=response_data,
            model_response=model_response,
        )
        rendered_ratio: Final = request_data.get("ratio")
        if isinstance(rendered_ratio, str):
            image_response.hidden_params[RUNWAYML_RENDERED_RATIO_HIDDEN_PARAM] = rendered_ratio
        return image_response

    def get_supported_openai_params(self, model: str) -> list[OpenAIImageGenerationOptionalParams]:
        """
        Get supported OpenAI parameters for RunwayML image generation
        """
        return [
            "size",
        ]

    def map_openai_params(
        self,
        non_default_params: dict[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        supported_params: Final = self.get_supported_openai_params(model)

        # Map OpenAI 'size' parameter to RunwayML 'ratio' parameter
        if "size" in non_default_params:
            optional_params["ratio"] = RUNWAYML_IMAGE_SIZE_TO_RATIO.get(
                non_default_params["size"], RUNWAYML_DEFAULT_IMAGE_RATIO
            )

        for k in non_default_params:
            if k not in optional_params:
                if k in supported_params:
                    optional_params[k] = non_default_params[k]
                elif drop_params:
                    pass
                else:
                    raise ValueError(
                        f"Parameter {k} is not supported for model {model}. Supported parameters are {supported_params}. Set drop_params=True to drop unsupported parameters."
                    )

        return optional_params

    def transform_image_generation_request(
        self,
        model: str,
        prompt: str,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict[str, object]:
        """
        Transform the image generation request to the RunwayML image generation request body

        RunwayML expects:
        - model: The model to use (e.g., 'gen4_image')
        - promptText: The text prompt
        - ratio: The aspect ratio (e.g., '1920:1080', '1080:1920', '1024:1024')
        """
        runwayml_request_body: Final[dict[str, object]] = {
            "model": model or "gen4_image",
            "promptText": prompt,
        }

        # Add any RunwayML-specific parameters
        runwayml_request_body["ratio"] = optional_params.get("ratio", RUNWAYML_DEFAULT_IMAGE_RATIO)

        # Add any other optional parameters
        for k, v in optional_params.items():
            if k not in runwayml_request_body and k not in ["size"]:
                runwayml_request_body[k] = v

        return runwayml_request_body
