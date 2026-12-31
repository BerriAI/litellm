# What is this?
## Log success + failure events to Braintrust

import os
from collections.abc import Mapping
from datetime import datetime
from typing import Final, Protocol

import httpx2 as httpx
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm import verbose_logger
from litellm.integrations.braintrust_mock_client import (
    create_mock_braintrust_client,
    should_use_braintrust_mock,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import (
    json_contains,
    require_attributes,
    require_get,
    set_item,
    str_param,
)
from litellm.litellm_core_utils.logging_utils import logged_request_messages
from litellm.llms.custom_httpx.http_handler import (
    HTTPHandler,
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.utils import print_verbose

API_BASE: Final = "https://api.braintrustdata.com/v1"


class _BraintrustProjectBody(TypedDict):
    id: ReadOnly[str]


class _BraintrustProjectResponse(Protocol):
    def json(self) -> _BraintrustProjectBody: ...


def _project_id(response: _BraintrustProjectResponse) -> str:
    return response.json()["id"]


def get_utc_datetime():
    import datetime as dt

    if hasattr(dt, "UTC"):
        return datetime.now(dt.UTC)
    else:
        return datetime.utcnow()


def _dict_or_none(value: object) -> Mapping[object, object] | None:
    return value if isinstance(value, dict) else None


def _event_metadata(payload: object, caller_version: str | None) -> object:
    fields: Final = _dict_or_none(payload)
    return payload if fields is None or caller_version is None else {**fields, "litellm_version": caller_version}


class BraintrustLogger(CustomLogger):
    def __init__(self, api_key: str | None = None, api_base: str | None = None) -> None:
        super().__init__()
        self.is_mock_mode = should_use_braintrust_mock()
        if self.is_mock_mode:
            create_mock_braintrust_client()
            verbose_logger.info("[BRAINTRUST MOCK] Braintrust logger initialized in mock mode")
        self.validate_environment(api_key=api_key)
        self.api_base = api_base or os.getenv("BRAINTRUST_API_BASE") or API_BASE
        self.default_project_id = None
        self.api_key: str = api_key or os.getenv("BRAINTRUST_API_KEY")
        self.headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
        }
        self._project_id_cache: dict[object, str] = {}  # Cache mapping project names to IDs
        self.global_braintrust_http_handler = get_async_httpx_client(llm_provider=httpxSpecialProvider.LoggingCallback)
        self.global_braintrust_sync_http_handler = HTTPHandler()

    def validate_environment(self, api_key: str | None):
        """
        Expects
        BRAINTRUST_API_KEY

        in the environment
        """
        missing_keys: Final[list[str]] = []
        if api_key is None and os.getenv("BRAINTRUST_API_KEY", None) is None:
            missing_keys.append("BRAINTRUST_API_KEY")

        if len(missing_keys) > 0:
            raise Exception(f"Missing keys={missing_keys} in environment.")

    def get_project_id_sync(self, project_name: object) -> str:
        """
        Get project ID from name, using cache if available.
        If project doesn't exist, creates it.
        """
        if project_name in self._project_id_cache:
            return self._project_id_cache[project_name]

        try:
            response: Final = self.global_braintrust_sync_http_handler.post(
                f"{self.api_base}/project",
                headers=self.headers,
                json={"name": project_name},
            )
            project_id: Final = _project_id(response)
            self._project_id_cache[project_name] = project_id
            return project_id
        except httpx.HTTPStatusError as e:
            raise Exception(f"Failed to register project: {e.response.text}")

    async def get_project_id_async(self, project_name: object) -> str:
        """
        Async version of get_project_id_sync
        """
        if project_name in self._project_id_cache:
            return self._project_id_cache[project_name]

        try:
            response: Final = await self.global_braintrust_http_handler.post(
                f"{self.api_base}/project/register",
                headers=self.headers,
                json={"name": project_name},
            )
            project_id: Final = _project_id(response)
            self._project_id_cache[project_name] = project_id
            return project_id
        except httpx.HTTPStatusError as e:
            raise Exception(f"Failed to register project: {e.response.text}")

    async def create_default_project_and_experiment(self):
        project: Final = await self.global_braintrust_http_handler.post(
            f"{self.api_base}/project", headers=self.headers, json={"name": "litellm"}
        )

        self.default_project_id = _project_id(project)

    def create_sync_default_project_and_experiment(self):
        project: Final = self.global_braintrust_sync_http_handler.post(
            f"{self.api_base}/project", headers=self.headers, json={"name": "litellm"}
        )

        self.default_project_id = _project_id(project)

    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ):
        verbose_logger.debug("REACHES BRAINTRUST SUCCESS")
        try:
            litellm_call_id: Final = kwargs.get("litellm_call_id")
            standard_logging_object: Final = kwargs.get("standard_logging_object", {})
            prompt: Final = {"messages": logged_request_messages(kwargs.get("messages"))}

            output = None
            choices = []
            if response_obj is not None and (
                kwargs.get("call_type", None) == "embedding" or isinstance(response_obj, litellm.EmbeddingResponse)
            ):
                output = None
            elif response_obj is not None and isinstance(response_obj, litellm.ModelResponse):
                output = response_obj.choices[0].message.json()
                choices = response_obj["choices"]
            elif response_obj is not None and isinstance(response_obj, litellm.TextCompletionResponse):
                output = response_obj.choices[0].text
                choices = response_obj.choices
            elif response_obj is not None and isinstance(response_obj, litellm.ImageResponse):
                output = response_obj.data

            litellm_params: Final = require_get(kwargs.get("litellm_params", {}) or {})
            dynamic_metadata: Final = require_get(litellm_params.get("metadata", {}) or {})

            # Get project_id from metadata or create default if needed
            project_id = dynamic_metadata.get("project_id")
            if project_id is None:
                project_name: Final = dynamic_metadata.get("project_name")
                project_id = self.get_project_id_sync(project_name) if project_name else None

            if project_id is None:
                if self.default_project_id is None:
                    self.create_sync_default_project_and_experiment()
                project_id = self.default_project_id

            tags: Final[list[str]] = []

            metadata_entries: Final = _dict_or_none(dynamic_metadata)
            if metadata_entries is not None:
                for key, value in metadata_entries.items():
                    # generate langfuse tags - Default Tags sent to Langfuse from LiteLLM Proxy
                    if (
                        litellm.langfuse_default_tags is not None
                        and isinstance(litellm.langfuse_default_tags, list)
                        and key in litellm.langfuse_default_tags
                    ):
                        tags.append(f"{key}:{value}")

                    if isinstance(value, str) and not json_contains(
                        standard_logging_object, key
                    ):  # support logging dynamic metadata to braintrust
                        set_item(standard_logging_object, key, value)

            cost: Final = kwargs.get("response_cost", None)

            metrics: dict[str, object] | None = None
            usage_obj: Final = getattr(response_obj, "usage", None)
            if usage_obj and isinstance(usage_obj, litellm.Usage):
                litellm.utils.get_logging_id(start_time, response_obj)
                metrics = {
                    "prompt_tokens": usage_obj.prompt_tokens,
                    "completion_tokens": usage_obj.completion_tokens,
                    "total_tokens": usage_obj.total_tokens,
                    "total_cost": cost,
                    "time_to_first_token": end_time.timestamp() - start_time.timestamp(),
                    "start": start_time.timestamp(),
                    "end": end_time.timestamp(),
                }

            # Allow metadata override for span name
            span_name: Final = dynamic_metadata.get("span_name", "Chat Completion")

            # Span parents is a special case
            span_parents = dynamic_metadata.get("span_parents")

            # Convert comma-separated string to list if present
            if span_parents:
                span_parents = [
                    s.strip() for s in require_attributes(span_parents, str, "split").split(",") if s.strip()
                ]

            # Add optional span attributes only if present
            span_attributes: Final = {
                "span_id": dynamic_metadata.get("span_id"),
                "root_span_id": dynamic_metadata.get("root_span_id"),
                "span_parents": span_parents,
            }

            request_data: Final = {
                "id": litellm_call_id,
                "input": prompt["messages"],
                "metadata": _event_metadata(standard_logging_object, str_param(dynamic_metadata, "litellm_version")),
                "span_attributes": {"name": span_name, "type": "llm"},
            }

            # Braintrust cannot specify 'tags' for non-root spans
            if dynamic_metadata.get("root_span_id") is None:
                request_data["tags"] = tags

            # Only add those that are not None (or falsy)
            for key, value in span_attributes.items():
                if value:
                    request_data[key] = value

            if choices is not None:
                request_data["output"] = [choice.dict() for choice in choices]
            else:
                request_data["output"] = output

            if metrics is not None:
                request_data["metrics"] = metrics

            try:
                print_verbose(
                    f"self.global_braintrust_sync_http_handler.post: {self.global_braintrust_sync_http_handler.post}"
                )
                self.global_braintrust_sync_http_handler.post(
                    url=f"{self.api_base}/project_logs/{project_id}/insert",
                    json={"events": [request_data]},
                    headers=self.headers,
                )
                if self.is_mock_mode:
                    print_verbose("[BRAINTRUST MOCK] Sync event successfully mocked")
            except httpx.HTTPStatusError as e:
                raise Exception(e.response.text)
        except Exception as e:
            raise e  # don't use verbose_logger.exception, if exception is raised

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ):
        verbose_logger.debug("REACHES BRAINTRUST SUCCESS")
        try:
            litellm_call_id: Final = kwargs.get("litellm_call_id")
            standard_logging_object: Final = kwargs.get("standard_logging_object", {})
            prompt: Final = {"messages": logged_request_messages(kwargs.get("messages"))}
            output = None
            choices = []
            if response_obj is not None and (
                kwargs.get("call_type", None) == "embedding" or isinstance(response_obj, litellm.EmbeddingResponse)
            ):
                output = None
            elif response_obj is not None and isinstance(response_obj, litellm.ModelResponse):
                output = response_obj.choices[0].message.json()
                choices = response_obj.choices
            elif response_obj is not None and isinstance(response_obj, litellm.TextCompletionResponse):
                output = response_obj.choices[0].text
                choices = response_obj.choices
            elif response_obj is not None and isinstance(response_obj, litellm.ImageResponse):
                output = response_obj.data

            litellm_params: Final = require_get(kwargs.get("litellm_params", {}))
            dynamic_metadata: Final = require_get(litellm_params.get("metadata", {}) or {})

            # Get project_id from metadata or create default if needed
            project_id = dynamic_metadata.get("project_id")
            if project_id is None:
                project_name: Final = dynamic_metadata.get("project_name")
                project_id = await self.get_project_id_async(project_name) if project_name else None

            if project_id is None:
                if self.default_project_id is None:
                    await self.create_default_project_and_experiment()
                project_id = self.default_project_id

            tags: Final[list[str]] = []

            metadata_entries: Final = _dict_or_none(dynamic_metadata)
            if metadata_entries is not None:
                for key, value in metadata_entries.items():
                    # generate langfuse tags - Default Tags sent to Langfuse from LiteLLM Proxy
                    if (
                        litellm.langfuse_default_tags is not None
                        and isinstance(litellm.langfuse_default_tags, list)
                        and key in litellm.langfuse_default_tags
                    ):
                        tags.append(f"{key}:{value}")

                    if isinstance(value, str) and not json_contains(
                        standard_logging_object, key
                    ):  # support logging dynamic metadata to braintrust
                        set_item(standard_logging_object, key, value)

            cost: Final = kwargs.get("response_cost", None)

            metrics: dict[str, object] | None = None
            usage_obj: Final = getattr(response_obj, "usage", None)
            if usage_obj and isinstance(usage_obj, litellm.Usage):
                litellm.utils.get_logging_id(start_time, response_obj)
                metrics = {
                    "prompt_tokens": usage_obj.prompt_tokens,
                    "completion_tokens": usage_obj.completion_tokens,
                    "total_tokens": usage_obj.total_tokens,
                    "total_cost": cost,
                    "start": start_time.timestamp(),
                    "end": end_time.timestamp(),
                }

                api_call_start_time: Final = kwargs.get("api_call_start_time")
                completion_start_time: Final = kwargs.get("completion_start_time")

                if api_call_start_time is not None and completion_start_time is not None:
                    metrics["time_to_first_token"] = (
                        require_attributes(completion_start_time, datetime, "timestamp").timestamp()
                        - require_attributes(api_call_start_time, datetime, "timestamp").timestamp()
                    )

            # Allow metadata override for span name
            span_name: Final = dynamic_metadata.get("span_name", "Chat Completion")

            # Span parents is a special case
            span_parents = dynamic_metadata.get("span_parents")

            # Convert comma-separated string to list if present
            if span_parents:
                span_parents = [
                    s.strip() for s in require_attributes(span_parents, str, "split").split(",") if s.strip()
                ]

            # Add optional span attributes only if present
            span_attributes: Final = {
                "span_id": dynamic_metadata.get("span_id"),
                "root_span_id": dynamic_metadata.get("root_span_id"),
                "span_parents": span_parents,
            }

            request_data: Final[dict[str, object]] = {  # mutable-ok: built here, sent as is
                "id": litellm_call_id,
                "input": prompt["messages"],
                "output": output,
                "metadata": _event_metadata(standard_logging_object, str_param(dynamic_metadata, "litellm_version")),
                "span_attributes": {"name": span_name, "type": "llm"},
            }

            # Braintrust cannot specify 'tags' for non-root spans
            if dynamic_metadata.get("root_span_id") is None:
                request_data["tags"] = tags

            # Only add those that are not None (or falsy)
            for key, value in span_attributes.items():
                if value:
                    request_data[key] = value

            request_data["output"] = [choice.dict() for choice in choices]

            if metrics is not None:
                request_data["metrics"] = metrics

            try:
                await self.global_braintrust_http_handler.post(
                    url=f"{self.api_base}/project_logs/{project_id}/insert",
                    json={"events": [request_data]},
                    headers=self.headers,
                )
                if self.is_mock_mode:
                    print_verbose("[BRAINTRUST MOCK] Async event successfully mocked")
            except httpx.HTTPStatusError as e:
                raise Exception(e.response.text)
        except Exception as e:
            raise e  # don't use verbose_logger.exception, if exception is raised

    def log_failure_event(self, kwargs: object, response_obj: object, start_time: object, end_time: object):
        return super().log_failure_event(kwargs, response_obj, start_time, end_time)
