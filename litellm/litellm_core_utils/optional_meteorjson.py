"""``meteorjson.dumps`` when the proxy extra is installed, for callers that have a slower fallback without it."""

from collections.abc import Callable
from typing import Final


def _dumps() -> Callable[[object], bytes] | None:
    try:
        import meteorjson
    except ImportError:
        return None
    return meteorjson.dumps


DUMPS: Final = _dumps()
