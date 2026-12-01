from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Final

from pydantic import Field, SecretStr, StrictStr, TypeAdapter, ValidationError

if TYPE_CHECKING:
    from starlette.requests import Request

TOKEN_HEADER_PREFIX: Final = "X-Amzn-Bedrock-AgentCore-Runtime-Custom-Gateway-Token-"
_RUNTIME_ARN: Final = r"^arn:aws(?:-[a-z0-9-]+)?:bedrock-agentcore:[a-z0-9-]+:[0-9]{12}:runtime/[A-Za-z0-9_-]+$"
_BEARER: Final = re.compile(r"[A-Za-z0-9._~+/-]+=*")


_ARN_LIST: Final = TypeAdapter(frozenset[Annotated[StrictStr, Field(pattern=_RUNTIME_ARN)]])


def validate_runtime_arns(value: object) -> frozenset[str]:
    try:
        return _ARN_LIST.validate_python(value)
    except ValidationError:
        raise ValueError(
            "agentcore_caller_token_runtime_arns requires a list of complete AgentCore runtime ARNs"
        ) from None


def set_agentcore_caller_token(request: Request, token: SecretStr) -> None:
    """Supply a bearer credential after custom_auth verifies it for this request."""
    request.state.agentcore_caller_token = token  # rebind-ok: attach the verified credential to this request


class CallerTokenParams(dict[str, object]):
    """Keep the credential outside the mapping serialized by the A2A logging hooks."""

    def __init__(self, params: Mapping[str, object], token: SecretStr, runtime_arn: str) -> None:
        super().__init__(params)
        self.token = token
        self.runtime_arn = runtime_arn


def bind_caller_token(
    request: Request,
    params: dict[str, object],  # mutable-ok: preserve the original SDK params on ordinary calls
    authenticated_by_custom_auth: bool,
    allowed: frozenset[str],
) -> dict[str, object]:  # mutable-ok: the A2A SDK accepts a dict
    if not allowed or not authenticated_by_custom_auth or params.get("custom_llm_provider") != "bedrock":
        return params
    model: Final = params.get("model")
    if not isinstance(model, str):
        return params
    runtime_arn: Final = model.removeprefix("bedrock/").removeprefix("agentcore/")
    token: Final = getattr(request.state, "agentcore_caller_token", None)
    if runtime_arn in allowed and isinstance(token, SecretStr):
        return CallerTokenParams(params, token, runtime_arn)
    return params


class _CanonicalRequestFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return TOKEN_HEADER_PREFIX.lower() not in record.getMessage().lower()


_CANONICAL_FILTER: Final = _CanonicalRequestFilter()


def token_headers(token: SecretStr) -> Mapping[str, str]:
    value: Final = token.get_secret_value()
    if len(value) > 32_000 or not _BEARER.fullmatch(value):
        raise ValueError("AgentCore caller token must be a valid bearer token of at most 32000 characters")
    logging.getLogger("botocore.auth").addFilter(_CANONICAL_FILTER)
    return {
        f"{TOKEN_HEADER_PREFIX}{offset // 4000}": value[offset : offset + 4000] for offset in range(0, len(value), 4000)
    }
