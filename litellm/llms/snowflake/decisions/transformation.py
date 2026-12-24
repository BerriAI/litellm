import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final
from urllib.parse import urlsplit, urlunsplit

from pydantic import TypeAdapter, ValidationError

from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.decisions.transformation import BaseDecisionsConfig
from litellm.llms.snowflake.utils import snowflake_account_api_base, snowflake_auth_headers
from litellm.secret_managers.main import get_secret_str

_API_V2: Final = "/api/v2"
_DEFAULT_GATEWAY: Final = "/aigateways/SNOWFLAKE"
_GATEWAY_PATH: Final = re.compile(r"/aigateways/[^/]+")
_SYSTEMONE_ROUTE: Final = "v1/systemone"
_MAPPING: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_ENTRIES: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])


def snowflake_gateway_base(api_base: str) -> str:
    parts: Final = urlsplit(api_base)
    path: Final = parts.path.rstrip("/").removesuffix("/systemone").removesuffix("/v1")
    gateway: Final = _GATEWAY_PATH.search(path)
    gateway_path: Final = (
        path[: gateway.end()] if gateway is not None else f"{path.partition(_API_V2)[0]}{_API_V2}{_DEFAULT_GATEWAY}"
    )
    return urlunsplit((parts.scheme, parts.netloc, gateway_path, parts.query, ""))


def _mapping(value: object) -> Mapping[str, object] | None:
    try:
        return _MAPPING.validate_python(value)
    except ValidationError:
        return None


def _entries(value: object) -> tuple[object, ...]:
    try:
        return _ENTRIES.validate_python(value)
    except ValidationError:
        return ()


def _raw_message(entry: object) -> Mapping[str, object] | None:
    fields: Final = _mapping(entry)
    return None if fields is None else _mapping(fields.get("raw_message"))


def _detailed_answers(response: Mapping[str, object]) -> Mapping[str, object] | None:
    raw_messages: Final = (_raw_message(entry) for entry in _entries(response.get("structured_output")))
    return next((raw for raw in raw_messages if raw is not None and "answers" in raw), None)


def _answered(response: Mapping[str, object]) -> Mapping[str, object]:
    detailed: Final = None if "answers" in response else _detailed_answers(response)
    if detailed is None:
        return response
    return MappingProxyType(
        {**{key: value for key, value in response.items() if key != "structured_output"}, **detailed}
    )


def _systemone_usage(usage: Mapping[str, object]) -> Mapping[str, object]:
    if "input_tokens" in usage or "output_tokens" in usage:
        return usage
    return MappingProxyType(
        {
            **usage,
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        }
    )


def _account_id(litellm_params: Mapping[str, object]) -> str | None:
    account_id: Final = litellm_params.get("account_id")
    return account_id if isinstance(account_id, str) and account_id else None


class SnowflakeDecisionsConfig(BaseDecisionsConfig):
    api_key_env = ("SNOWFLAKE_JWT",)

    def resolve_call_api_base(
        self, api_base: str | None, model: str, litellm_params: Mapping[str, object]
    ) -> str | None:
        if api_base is not None:
            return api_base
        account_id: Final = _account_id(litellm_params) or get_secret_str("SNOWFLAKE_ACCOUNT_ID")
        return None if account_id is None else snowflake_account_api_base(account_id)

    def missing_api_base_message(self, custom_llm_provider: str) -> str:
        return (
            "Snowflake Decisions needs api_base set to https://<account>.snowflakecomputing.com/api/v2 or a Cortex AI "
            "Gateway endpoint, or account_id or SNOWFLAKE_ACCOUNT_ID set"
        )

    def missing_api_key_message(self, custom_llm_provider: str) -> str:
        return "Snowflake Decisions needs api_key or SNOWFLAKE_JWT set to a key-pair JWT or to pat/<programmatic token>"

    def get_complete_url(self, api_base: str, model: str) -> str:
        return join_api_base(snowflake_gateway_base(api_base), _SYSTEMONE_ROUTE)

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        api_key: str | None,
        litellm_params: Mapping[str, object],
    ) -> Mapping[str, str]:
        return {
            **super().validate_environment(headers=headers, model=model, api_key=None, litellm_params=litellm_params),
            **(snowflake_auth_headers(api_key) if api_key is not None else {}),
            "Accept": "application/json",
        }

    def unwrap_response(self, payload: object) -> object:
        response: Final = _mapping(payload)
        if response is None:
            return payload
        answered: Final = _answered(response)
        usage: Final = _mapping(answered.get("usage"))
        return answered if usage is None else MappingProxyType({**answered, "usage": _systemone_usage(usage)})
