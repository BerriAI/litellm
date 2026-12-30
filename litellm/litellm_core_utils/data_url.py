import re
from typing import Final, NamedTuple

_DATA_URL: Final = re.compile(r"[\x00-\x20]*data:", re.IGNORECASE)
_BASE64_FLAG: Final = "base64"


class Base64DataUrl(NamedTuple):
    media_type: str
    data: str


def is_data_url(url: str) -> bool:
    return _DATA_URL.match(url) is not None


def parse_base64_data_url(url: str) -> Base64DataUrl | None:
    scheme: Final = _DATA_URL.match(url)
    if scheme is None:
        return None
    header, comma, data = url[scheme.end() :].partition(",")
    parts: Final = tuple(part.strip().lower() for part in header.split(";"))
    if not comma or _BASE64_FLAG not in parts[1:]:
        return None
    kept: Final = (parts[0], *(parameter for parameter in parts[1:] if parameter != _BASE64_FLAG))
    return Base64DataUrl(media_type=";".join(kept), data=data)
