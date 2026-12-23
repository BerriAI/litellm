"""Serialize OpenAI SDK request bodies with meteorjson when it is installed.

The SDK encodes every request body with the stdlib ``json.dumps`` through a Python-level
encoder subclass, which costs tens of milliseconds on megabyte bodies. meteorjson emits the
same compact UTF-8 JSON for plain JSON values. Anything it refuses (pydantic models, datetimes,
dataclasses, non-string keys, integers past 64 bits, lone surrogates) goes to the SDK encoder,
which keeps the SDK's output and errors for those. A NaN or infinite float is sent as ``null``,
and a UUID or plain Enum as its value, where the SDK encoder raised.
"""

from collections.abc import Callable
from typing import Final

import openai._base_client as _openai_base_client


def _strict_meteorjson_dumps() -> Callable[[object], bytes] | None:
    try:
        import meteorjson
    except ImportError:
        return None
    option: Final = (
        meteorjson.OPT_PASSTHROUGH_DATACLASS | meteorjson.OPT_PASSTHROUGH_DATETIME | meteorjson.OPT_PASSTHROUGH_SUBCLASS
    )

    def dumps(obj: object) -> bytes:
        return meteorjson.dumps(obj, option=option)

    return dumps


_FAST_JSON_DUMPS: Final = _strict_meteorjson_dumps()


def _meteorjson_first(
    fast_dumps: Callable[[object], bytes], sdk_dumps: Callable[[object], bytes]
) -> Callable[[object], bytes]:
    def meteorjson_first_dumps(obj: object) -> bytes:
        try:
            return fast_dumps(obj)
        except TypeError:
            return sdk_dumps(obj)

    return meteorjson_first_dumps


def install() -> None:
    if _FAST_JSON_DUMPS is None or not hasattr(_openai_base_client, "openapi_dumps"):
        return
    sdk_dumps: Final[Callable[[object], bytes]] = _openai_base_client.openapi_dumps
    if sdk_dumps.__name__ != "meteorjson_first_dumps":
        _openai_base_client.openapi_dumps = _meteorjson_first(_FAST_JSON_DUMPS, sdk_dumps)
