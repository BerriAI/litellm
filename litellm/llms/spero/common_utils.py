from typing import Final

from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str

SPERO_DEFAULT_API_BASE: Final = "https://api.spero.audio/v1"
SPERO_API_KEY_ENV_VAR: Final = "SPERO_API_KEY"
SPERO_API_BASE_ENV_VAR: Final = "SPERO_API_BASE"


class SperoException(BaseLLMException):
    pass


class SperoModelInfo:
    @staticmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        return api_key or get_secret_str(SPERO_API_KEY_ENV_VAR)

    @staticmethod
    def get_api_base(api_base: str | None = None) -> str:
        return (api_base or get_secret_str(SPERO_API_BASE_ENV_VAR) or SPERO_DEFAULT_API_BASE).rstrip("/")
