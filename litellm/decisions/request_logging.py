import json
from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter
from pydantic_core import to_jsonable_python

from litellm.decisions.request_fields import sent_provider_fields
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.types.decisions import BIVIA_REQUEST_FIELDS
from litellm.types.llms.openai import ChatCompletionUserMessage

_LOGGED_PROVIDER_FIELDS: Final = tuple(sorted(BIVIA_REQUEST_FIELDS))
_LOGGED_FIELDS_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def _jsonable_fallback(value: object) -> object:
    return dict(_LOGGED_FIELDS_ADAPTER.validate_python(value)) if isinstance(value, Mapping) else str(value)


def _jsonable_fields(fields: object) -> Mapping[str, object]:
    return _LOGGED_FIELDS_ADAPTER.validate_python(
        to_jsonable_python(fields, fallback=_jsonable_fallback, bytes_mode="base64")
    )


def _logged_request_message(caller_request: object, provider_fields: Mapping[str, object]) -> ChatCompletionUserMessage:
    caller_fields: Final = {**_jsonable_fields(caller_request), **_jsonable_fields(dict(provider_fields))}
    sent_fields: Final = json.dumps(
        dict((name, value) for name, value in caller_fields.items() if value not in (None, [], {}))
    )
    return ChatCompletionUserMessage(role="user", content=sent_fields)


def log_caller_request(kwargs: Mapping[str, object], caller_request: object) -> None:
    """Record every request field the caller sent as the logged `messages`, before any validation."""
    logging_obj: Final = kwargs.get("litellm_logging_obj")
    if isinstance(logging_obj, LiteLLMLoggingObj):
        logging_obj.update_messages(
            [_logged_request_message(caller_request, sent_provider_fields(kwargs, _LOGGED_PROVIDER_FIELDS))]
        )
