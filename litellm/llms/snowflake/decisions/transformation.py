import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final
from urllib.parse import urlsplit, urlunsplit

from pydantic import TypeAdapter, ValidationError

from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.secret_managers.main import get_secret_str

_ACCOUNT_ID: Final = re.compile(r"[a-zA-Z0-9_-]+")
_PAT_PREFIX: Final = "pat/"
_GATEWAY_PATH_SEGMENT: Final = "/aigateways/"
_DEFAULT_GATEWAY_ROUTE: Final = "api/v2/aigateways/SNOWFLAKE"
_RESERVED_HEADERS: Final = frozenset(
    {"authorization", "content-type", "accept", "x-snowflake-authorization-token-type"}
)
_MAPPING_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_OPENAI_USAGE_FIELDS: Final = MappingProxyType({"prompt_tokens": "input_tokens", "completion_tokens": "output_tokens"})


def _mapping(value: object) -> Mapping[str, object] | None:
    try:
        return _MAPPING_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _with_systemone_usage(payload: Mapping[str, object]) -> Mapping[str, object]:
    usage: Final = _mapping(payload.get("usage"))
    if usage is None:
        return payload
    renamed: Final = {
        systemone_field: usage[openai_field]
        for openai_field, systemone_field in _OPENAI_USAGE_FIELDS.items()
        if openai_field in usage and systemone_field not in usage
    }
    return MappingProxyType({**payload, "usage": MappingProxyType({**usage, **renamed})})


class SnowflakeDecisionsConfig(BaseDecisionsConfig):
    api_key_env = ("SNOWFLAKE_JWT", "SNOWFLAKE_API_KEY")
    api_base_env = ("SNOWFLAKE_API_BASE",)

    def get_default_api_base(self) -> str | None:
        account_id: Final = get_secret_str("SNOWFLAKE_ACCOUNT_ID")
        if not account_id or _ACCOUNT_ID.fullmatch(account_id) is None:
            return None
        return f"https://{account_id}.snowflakecomputing.com/api/v2"

    def missing_api_base_message(self, custom_llm_provider: str) -> str:
        return (
            f"api_base is required for Decisions provider '{custom_llm_provider}': set SNOWFLAKE_ACCOUNT_ID, or set "
            "SNOWFLAKE_API_BASE to https://<account>.snowflakecomputing.com/api/v2"
        )

    def request_model(self, model: str) -> str:
        return model.removeprefix("snowflake/")

    def get_complete_url(self, api_base: str, model: str) -> str:
        parts: Final = urlsplit(api_base)
        path: Final = parts.path.rstrip("/").removesuffix("/systemone").removesuffix("/v1")
        gateway_path: Final = (
            path if _GATEWAY_PATH_SEGMENT in f"{path}/" else f"{path.removesuffix('/api/v2')}/{_DEFAULT_GATEWAY_ROUTE}"
        )
        return join_api_base(urlunsplit(parts._replace(path=gateway_path)), self.path)

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, str]:
        is_pat: Final = api_key is not None and api_key.startswith(_PAT_PREFIX)
        token: Final = api_key.removeprefix(_PAT_PREFIX) if api_key is not None else None
        return {
            **{name: value for name, value in headers.items() if name.lower() not in _RESERVED_HEADERS},
            **({"Authorization": f"Bearer {token}"} if token is not None else {}),
            "X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN" if is_pat else "KEYPAIR_JWT",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def unwrap_response(self, payload: object) -> object:
        fields: Final = _mapping(payload)
        return payload if fields is None else _with_systemone_usage(fields)
