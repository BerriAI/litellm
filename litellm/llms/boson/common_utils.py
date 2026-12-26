import re
from typing import Final

from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str

BOSON_API_BASE: Final = "https://api.boson.ai/v1"
_CONTROL_TAG: Final = re.compile(r"<\|[^|>]*\|>")


class BosonException(BaseLLMException):
    pass


def boson_api_base(api_base: str | None) -> str:
    return api_base or get_secret_str("BOSON_API_BASE") or BOSON_API_BASE


def boson_api_key(api_key: str | None) -> str | None:
    return api_key or get_secret_str("BOSON_API_KEY")


def boson_billed_characters(text: str) -> int:
    return len(_CONTROL_TAG.sub("", text))
