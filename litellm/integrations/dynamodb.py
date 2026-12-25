#### What this does ####
#    On success + failure, log events to DynamoDB

import os
import traceback
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Final, Protocol

import litellm
from litellm._uuid import uuid
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.internal_call_metadata import logged_event_key
from litellm.litellm_core_utils.logging_utils import logged_request_messages


class _DynamoTable(Protocol):
    def put_item(self, *, Item: Mapping[str, object]) -> object: ...


class _DynamoResource(Protocol):
    def Table(self, name: str) -> _DynamoTable: ...


class DyanmoDBLogger:
    # Class variables or attributes

    def __init__(self, dynamodb: _DynamoResource | None = None):
        # Instance variables
        import boto3

        self.dynamodb: Final[_DynamoResource] = dynamodb or boto3.resource(
            "dynamodb", region_name=os.environ["AWS_REGION_NAME"]
        )
        if litellm.dynamodb_table_name is None:
            raise ValueError(
                "LiteLLM Error, trying to use DynamoDB but not table name passed. Create a table and set `litellm.dynamodb_table_name=<your-table>`"
            )
        self.table_name = litellm.dynamodb_table_name

    async def async_log_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime,
        end_time: datetime,
        print_verbose: Callable[[str], object],
    ) -> None:
        self.log_event(kwargs, response_obj, start_time, end_time, print_verbose)

    _async_log_event = async_log_event

    def log_event(
        self,
        kwargs: Mapping[str, object],
        response_obj,
        start_time: datetime,
        end_time: datetime,
        print_verbose: Callable[[str], object],
    ):
        try:
            print_verbose(f"DynamoDB Logging - Enters logging function for model {kwargs}")

            # construct payload to send to DynamoDB
            # follows the same params as langfuse.py
            litellm_params: Final = as_str_mapping(kwargs.get("litellm_params")) or {}
            metadata: Final = as_str_mapping(litellm_params.get("metadata")) or {}
            messages: Final = logged_request_messages(kwargs.get("messages"))
            optional_params: Final = kwargs.get("optional_params", {})
            call_type: Final = kwargs.get("call_type", "litellm.completion")
            usage: Final = response_obj["usage"]
            response_id: Final = response_obj.get("id", str(uuid.uuid4()))

            # Build the initial payload
            payload: Final[dict[str, object]] = {
                "id": logged_event_key(kwargs, response_id) if isinstance(response_id, str) else response_id,
                "call_type": call_type,
                "startTime": start_time,
                "endTime": end_time,
                "model": kwargs.get("model", ""),
                "user": kwargs.get("user", ""),
                "modelParameters": optional_params,
                "messages": messages,
                "response": response_obj,
                "usage": usage,
                "metadata": metadata,
            }

            # Ensure everything in the payload is converted to str
            for key, value in payload.items():
                try:
                    payload[key] = str(value)
                except Exception:
                    # non blocking if it can't cast to a str
                    pass

            print_verbose(f"\nDynamoDB Logger - Logging payload = {payload}")

            # put data in dyanmo DB
            table: Final = self.dynamodb.Table(self.table_name)
            # Assuming log_data is a dictionary with log information
            response: Final = table.put_item(Item=payload)

            print_verbose(f"Response from DynamoDB:{response}")

            print_verbose(f"DynamoDB Layer Logging - final response object: {response_obj}")
            return response
        except Exception:
            print_verbose(f"DynamoDB Layer Error - {traceback.format_exc()}")
