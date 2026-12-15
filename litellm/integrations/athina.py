import datetime
from collections.abc import Callable
from typing import Final

from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.logging_utils import logged_request_messages

_REQUEST_MESSAGES: Final = TypeAdapter(object)
_REQUEST_MESSAGE_KEYS: Final = ("messages", "input")


def _logged_request(kwargs: dict[str, object]) -> dict[str, object]:  # mutable-ok: serialized with json.dumps
    return {
        **kwargs,
        **{
            key: logged_request_messages(_REQUEST_MESSAGES.validate_python(kwargs[key]))
            for key in _REQUEST_MESSAGE_KEYS
            if key in kwargs
        },
    }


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
