from typing import Final, TypeVar

from pydantic import TypeAdapter, ValidationError

_T = TypeVar("_T")
_CHANGE_REQUESTS_FLAG: Final = TypeAdapter(bool)
_WITHDRAW_BODY: Final = TypeAdapter(dict[str, object])


def change_requests_enabled() -> bool:
    from litellm.proxy.proxy_server import current_general_settings

    try:
        return _CHANGE_REQUESTS_FLAG.validate_python(current_general_settings().get("enable_change_requests", False))
    except ValidationError:
        return False
