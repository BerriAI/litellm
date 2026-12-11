"""Shared pieces of the Yoob provider (https://yoob.com)."""

from typing import Final

from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str

YOOB_API_BASE: Final = "https://tts-api.yoob.com/v1"


class YoobException(BaseLLMException):
    pass


def resolve_yoob_api_key(api_key: str | None) -> str | None:
    return api_key or get_secret_str("YOOB_API_KEY")


def resolve_yoob_api_base(api_base: str | None) -> str:
    return (api_base or get_secret_str("YOOB_API_BASE") or YOOB_API_BASE).rstrip("/")
