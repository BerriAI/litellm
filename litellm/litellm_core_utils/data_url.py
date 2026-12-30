import re
from typing import Final, NamedTuple

_LEADING_C0_OR_SPACE: Final = r"[\x00-\x20]*"
_DATA_URL: Final = re.compile(_LEADING_C0_OR_SPACE + "data:", re.IGNORECASE)
_BASE64_DATA_URL: Final = re.compile(_LEADING_C0_OR_SPACE + r"data:([^,]*?);base64,(.*)", re.IGNORECASE | re.DOTALL)


class Base64DataUrl(NamedTuple):
    media_type: str
    data: str


def is_data_url(url: str) -> bool:
    return _DATA_URL.match(url) is not None


def parse_base64_data_url(url: str) -> Base64DataUrl | None:
    parsed: Final = _BASE64_DATA_URL.match(url)
    return None if parsed is None else Base64DataUrl(media_type=parsed.group(1).lower(), data=parsed.group(2))
