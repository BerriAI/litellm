"""Serialize OpenAI SDK request bodies with meteorjson when it is installed.

The SDK encodes every request body with the stdlib ``json.dumps`` through a Python-level
encoder subclass, which costs tens of milliseconds on megabyte bodies. meteorjson emits the
same compact UTF-8 JSON for plain JSON values and datetimes. Anything it refuses (pydantic
models, non-string keys, integers past 64 bits, lone surrogates) goes to the SDK encoder, which
keeps the SDK's output and errors for those. A NaN or infinite float is sent as ``null`` where
the SDK encoder raised ``ValueError``.
"""

from collections.abc import Callable
from typing import Final

import openai._base_client as _openai_base_client

try:
    import meteorjson
except ImportError:
    meteorjson = None


def _meteorjson_first(sdk_dumps: Callable[[object], bytes]) -> Callable[[object], bytes]:
    def meteorjson_first_dumps(obj: object) -> bytes:
        try:
            return meteorjson.dumps(obj)
        except TypeError:
            return sdk_dumps(obj)

    return meteorjson_first_dumps


def install() -> None:
    sdk_dumps: Final = getattr(_openai_base_client, "openapi_dumps", None)
    if meteorjson is None or sdk_dumps is None or sdk_dumps.__name__ == "meteorjson_first_dumps":
        return
    _openai_base_client.openapi_dumps = _meteorjson_first(sdk_dumps)
