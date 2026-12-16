import re
from typing import Final

_RATE_LIMIT_WORDING: Final = re.compile(r"rate[\s_\-]*limit|service tier capacity exceeded", re.IGNORECASE)


def mentions_rate_limit(text: str) -> bool:
    return _RATE_LIMIT_WORDING.search(text) is not None
