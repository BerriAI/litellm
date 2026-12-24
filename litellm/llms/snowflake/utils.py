import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


_ACCOUNT_ID: Final = re.compile(r"[a-zA-Z0-9_-]+")
_PAT_KEY_PREFIX: Final = "pat/"


class SnowflakeException(BaseLLMException):
    """Snowflake AI Endpoints exception handling class"""


def snowflake_account_api_base(account_id: str) -> str:
    if _ACCOUNT_ID.fullmatch(account_id) is None:
        raise ValueError("Invalid account_id format")
    return f"https://{account_id}.snowflakecomputing.com/api/v2"


def snowflake_auth_headers(api_key: str) -> Mapping[str, str]:
    token: Final = api_key.removeprefix(_PAT_KEY_PREFIX)
    return MappingProxyType(
        {
            "Authorization": f"Bearer {token}",
            "X-Snowflake-Authorization-Token-Type": (
                "PROGRAMMATIC_ACCESS_TOKEN" if api_key.startswith(_PAT_KEY_PREFIX) else "KEYPAIR_JWT"
            ),
        }
    )


class SnowflakeBaseConfig:
    def get_supported_openai_params(self, model: str) -> list[str]:
        return [
            "temperature",
            "max_tokens",
            "top_p",
            "stream",
            "response_format",
            "tools",
            "tool_choice",
        ]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        """
        If any supported_openai_params are in non_default_params, add them to optional_params, so they are used in API call

        Args:
            non_default_params (dict): Non-default parameters to filter.
            optional_params (dict): Optional parameters to update.
            model (str): Model name for parameter support check.

        Returns:
            dict: Updated optional_params with supported non-default parameters.
        """
        supported_openai_params: Final = self.get_supported_openai_params(model)
        for param, value in non_default_params.items():
            if param in supported_openai_params:
                optional_params[param] = value
        return optional_params

    def _get_api_base(self, api_base: str | None, optional_params) -> str:
        if not api_base:
            if "account_id" in optional_params:
                account_id = optional_params.pop("account_id")
            else:
                account_id = get_secret_str("SNOWFLAKE_ACCOUNT_ID")
            if account_id is None:
                raise ValueError("Missing snowflake account_id")
            api_base = snowflake_account_api_base(account_id)

        return ensure_api_route(api_base, "api/v2")

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        """
        Return headers to use for Snowflake completion request

        Snowflake REST API Ref: https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-llm-rest-api#api-reference
        Expected headers:
        {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": "Bearer " + <JWT>,
            "X-Snowflake-Authorization-Token-Type": "KEYPAIR_JWT"
        }
        """

        if api_key is None:
            raise ValueError("Missing Snowflake JWT key")

        headers.update(
            {
                "Content-Type": "application/json",
                "Accept": "application/json",
                **snowflake_auth_headers(api_key),
            }
        )
        return headers

    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        dynamic_api_key: Final = api_key or get_secret_str("SNOWFLAKE_JWT")
        return api_base, dynamic_api_key

    def get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str | None, str | None]:
        return self._get_openai_compatible_provider_info(api_base, api_key)
