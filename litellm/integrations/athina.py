import datetime
from collections.abc import Callable, Mapping
from typing import Final

from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.logging_utils import logged_request_messages

_REQUEST_MESSAGES: Final = TypeAdapter(object)
_REQUEST_MESSAGE_KEYS: Final = ("messages", "input")


def _logged_keys(source: Mapping[str, object]) -> dict[str, object]:  # mutable-ok: merged into the logged request
    return {
        key: logged_request_messages(_REQUEST_MESSAGES.validate_python(source[key]))
        for key in _REQUEST_MESSAGE_KEYS
        if key in source
    }


def _logged_provider_args(kwargs: Mapping[str, object]) -> dict[str, object]:  # mutable-ok: merged into the request
    additional_args: Final = as_str_mapping(kwargs.get("additional_args"))
    complete_input: Final = as_str_mapping(additional_args.get("complete_input_dict")) if additional_args else None
    if additional_args is None or complete_input is None:
        return {}
    return {
        "additional_args": {
            **additional_args,
            "complete_input_dict": {**complete_input, **_logged_keys(complete_input)},
        }
    }


def _logged_client_request(kwargs: Mapping[str, object]) -> dict[str, object]:  # mutable-ok: merged into the request
    litellm_params: Final = as_str_mapping(kwargs.get("litellm_params"))
    proxy_request: Final = as_str_mapping(litellm_params.get("proxy_server_request")) if litellm_params else None
    body: Final = as_str_mapping(proxy_request.get("body")) if proxy_request else None
    if litellm_params is None or proxy_request is None or body is None:
        return {}
    return {
        "litellm_params": {
            **litellm_params,
            "proxy_server_request": {**proxy_request, "body": {**body, **_logged_keys(body)}},
        }
    }


def _logged_request(kwargs: Mapping[str, object]) -> dict[str, object]:  # mutable-ok: serialized with json.dumps
    return {**kwargs, **_logged_keys(kwargs), **_logged_provider_args(kwargs), **_logged_client_request(kwargs)}


class AthinaLogger:
    def __init__(self):
        import os

        self.athina_api_key = os.getenv("ATHINA_API_KEY")
        self.headers = {
            "athina-api-key": self.athina_api_key,
            "Content-Type": "application/json",
        }
        self.athina_logging_url = os.getenv("ATHINA_BASE_URL", "https://log.athina.ai") + "/api/v1/log/inference"
        self.additional_keys = [
            "environment",
            "prompt_slug",
            "customer_id",
            "customer_user_id",
            "session_id",
            "external_reference_id",
            "context",
            "expected_response",
            "user_query",
            "tags",
            "user_feedback",
            "model_options",
            "custom_attributes",
        ]

    def log_event(
        self, kwargs, response_obj, start_time: object, end_time: object, print_verbose: Callable[[str], object]
    ):
        import json
        import traceback

        try:
            is_stream: Final = kwargs.get("stream", False)
            if is_stream:
                if "complete_streaming_response" in kwargs:
                    # Log the completion response in streaming mode
                    completion_response: Final = kwargs["complete_streaming_response"]
                    response_json = completion_response.model_dump() if completion_response else {}
                else:
                    # Skip logging if the completion response is not available
                    return
            else:
                # Log the completion response in non streaming mode
                response_json = response_obj.model_dump() if response_obj else {}
            data: Final = {
                "language_model_id": kwargs.get("model"),
                "request": _logged_request(kwargs),
                "response": response_json,
                "prompt_tokens": response_json.get("usage", {}).get("prompt_tokens"),
                "completion_tokens": response_json.get("usage", {}).get("completion_tokens"),
                "total_tokens": response_json.get("usage", {}).get("total_tokens"),
            }

            if type(end_time) is datetime.datetime and type(start_time) is datetime.datetime:
                data["response_time"] = int((end_time - start_time).total_seconds() * 1000)

            if "messages" in kwargs:
                data["prompt"] = logged_request_messages(
                    _REQUEST_MESSAGES.validate_python(kwargs.get("messages", None))
                )

            # Directly add tools or functions if present
            optional_params: Final = kwargs.get("optional_params", {})
            data.update((k, v) for k, v in optional_params.items() if k in ["tools", "functions"])

            # Add additional metadata keys
            metadata: Final = kwargs.get("litellm_params", {}).get("metadata", {})
            if metadata:
                for key in self.additional_keys:
                    if key in metadata:
                        data[key] = metadata[key]
            response: Final = litellm.module_level_client.post(
                self.athina_logging_url,
                headers=self.headers,
                data=json.dumps(data, default=str),
            )
            if response.status_code != 200:
                print_verbose(f"Athina Logger Error - {response.text}, {response.status_code}")
            else:
                print_verbose(f"Athina Logger Succeeded - {response.text}")
        except Exception as e:
            print_verbose(f"Athina Logger Error - {e}, Stack trace: {traceback.format_exc()}")
