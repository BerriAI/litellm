import base64
import ssl
from typing import Final

PREFIX: Final = "sk-pat-"
_SECRET_BYTES: Final = 32


def is_personal_access_token(token: str | None) -> bool:
    return token is not None and token.startswith(PREFIX)


def key_alias(token_id: str) -> str:
    return f"pat-{token_id}"


def mint() -> str:
    return PREFIX + base64.urlsafe_b64encode(ssl.RAND_bytes(_SECRET_BYTES)).rstrip(b"=").decode()
