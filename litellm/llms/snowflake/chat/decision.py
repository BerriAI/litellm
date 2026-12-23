"""
Snowflake Decision models answer typed questions about a `state` on the Cortex AI Gateway `systemone` route.

Ref: https://docs.snowflake.com/en/user-guide/snowflake-cortex/snowflake-decision
"""

import json
from collections.abc import Mapping, Sequence
from typing import Final
from urllib.parse import urlsplit

import httpx

from litellm.litellm_core_utils.core_helpers import as_str_mapping, loads_json_object
from litellm.litellm_core_utils.prompt_templates.common_utils import convert_content_list_to_str
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.types.llms.openai import AllMessageValues

from ..utils import SnowflakeException

DECISION_ROUTE: Final = "aigateways/SNOWFLAKE/v1/systemone"

_DECISION_MODEL_PREFIX: Final = "snowflake-decision"
_GATEWAY_PATH_SEGMENT: Final = "/aigateways/"
_GATEWAY_SYSTEMONE_ROUTE: Final = "v1/systemone"


def is_snowflake_decision_model(model: str) -> bool:
    return model.lower().removeprefix("snowflake/").startswith(_DECISION_MODEL_PREFIX)


def decision_gateway_url(api_base: str) -> str | None:
    """Return the systemone URL when api_base already names a Cortex AI Gateway, else None."""
    if _GATEWAY_PATH_SEGMENT not in urlsplit(api_base).path:
        return None
    gateway_base: Final = api_base.rstrip("/").removesuffix("/systemone").removesuffix("/v1")
    return join_api_base(gateway_base, _GATEWAY_SYSTEMONE_ROUTE)


def _last_user_text(messages: Sequence[AllMessageValues]) -> str:
    return next(
        (convert_content_list_to_str(message) for message in reversed(messages) if message["role"] == "user"),
        "",
    )


def transform_decision_request(
    model: str,
    messages: Sequence[AllMessageValues],
    optional_params: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: JSON request body
    questions: Final = as_str_mapping(optional_params.get("questions"))
    if not questions:
        raise SnowflakeException(
            status_code=400,
            message=(
                f"{model} requires a non-empty `questions` object. Pass it as `questions=...` in the SDK "
                "or as a top-level `questions` field in the proxy request body."
            ),
        )
    state: Final = optional_params["state"] if optional_params.get("state") is not None else _last_user_text(messages)
    if state == "":
        raise SnowflakeException(
            status_code=400,
            message=f"{model} requires a `state`. Pass it as `state=...` or as the content of the last user message.",
        )
    return {**optional_params, "model": model.removeprefix("snowflake/"), "state": state, "questions": questions}


def transform_decision_response(model: str, raw_response: httpx.Response) -> httpx.Response:
    """Re-express a Snowflake Decision response as a chat completion whose content is the JSON `answers` object."""
    response_json: Final = loads_json_object(raw_response.content) or {}
    answers: Final = as_str_mapping(response_json.get("answers"))
    if answers is None:
        raise SnowflakeException(
            status_code=502,
            message=f"Snowflake Decision response has no `answers` object: {raw_response.text}",
        )
    return httpx.Response(
        status_code=raw_response.status_code,
        headers={"content-type": "application/json"},
        json={
            "model": model.removeprefix("snowflake/"),
            **{key: value for key, value in response_json.items() if key != "answers"},
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(answers)},
                }
            ],
        },
    )
