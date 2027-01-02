#### What this does ####
#    On success, logs events to Promptlayer
import os
import traceback
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Final

from pydantic import BaseModel, TypeAdapter

import litellm
from litellm.litellm_core_utils.core_helpers import decoded_json_object
from litellm.litellm_core_utils.logging_utils import logged_request_messages

_DECODED_JSON: Final = TypeAdapter(object)
_REQUEST_MESSAGES: Final = TypeAdapter(object)


def _tracked_metadata(metadata: Mapping[str, object]) -> dict[str, object]:  # mutable-ok: sent as is
    return {
        key: value
        for key, value in metadata.items()
        if key not in ("pl_tags", "litellm_parent_otel_span", "_otel_internal")
    }


class PromptLayerLogger:
    # Class variables or attributes
    def __init__(self):
        # Instance variables
        self.key = os.getenv("PROMPTLAYER_API_KEY")

    def log_event(
        self,
        kwargs,
        response_obj,
        start_time: datetime,
        end_time: datetime,
        print_verbose: Callable[[str], object],
    ):
        # Method definition
        try:
            new_kwargs: Final[dict[str, object]] = {}
            new_kwargs["model"] = kwargs["model"]
            new_kwargs["messages"] = logged_request_messages(_REQUEST_MESSAGES.validate_python(kwargs["messages"]))

            # add kwargs["optional_params"] to new_kwargs
            for optional_param in kwargs["optional_params"]:
                new_kwargs[optional_param] = kwargs["optional_params"][optional_param]

            # Extract PromptLayer tags from metadata, if such exists
            tags: list[object] = []  # mutable-ok: built here, sent as is
            metadata: dict[str, object] = {}  # mutable-ok: built here, sent as is
            if "metadata" in kwargs["litellm_params"]:
                if "pl_tags" in kwargs["litellm_params"]["metadata"]:
                    tags = kwargs["litellm_params"]["metadata"]["pl_tags"]

                metadata = _tracked_metadata(kwargs["litellm_params"]["metadata"])

            print_verbose(
                f"Prompt Layer Logging - Enters logging function for model kwargs: {new_kwargs}\n, response: {response_obj}"
            )

            # python-openai >= 1.0.0 returns Pydantic objects instead of jsons
            if isinstance(response_obj, BaseModel):
                response_obj = response_obj.model_dump()

            request_response: Final = litellm.module_level_client.post(
                "https://api.promptlayer.com/rest/track-request",
                json={
                    "function_name": "openai.ChatCompletion.create",
                    "kwargs": new_kwargs,
                    "tags": tags,
                    "request_response": dict(response_obj),
                    "request_start_time": int(start_time.timestamp()),
                    "request_end_time": int(end_time.timestamp()),
                    "api_key": self.key,
                    # Optional params for PromptLayer
                    # "prompt_id": "<PROMPT ID>",
                    # "prompt_input_variables": "<Dictionary of variables for prompt>",
                    # "prompt_version":1,
                },
            )

            response_json: Final = decoded_json_object(_DECODED_JSON.validate_python(request_response.json()))
            if not response_json.get("success", False):
                raise Exception("Promptlayer did not successfully log the response!")

            print_verbose(f"Prompt Layer Logging: success - final response object: {request_response.text}")

            if "request_id" in response_json:
                if metadata:
                    response: Final = litellm.module_level_client.post(
                        "https://api.promptlayer.com/rest/track-metadata",
                        json={
                            "request_id": response_json["request_id"],
                            "api_key": self.key,
                            "metadata": metadata,
                        },
                    )
                    print_verbose(f"Prompt Layer Logging: success - metadata post response object: {response.text}")

        except Exception:
            print_verbose(f"error: Prompt Layer Error - {traceback.format_exc()}")
