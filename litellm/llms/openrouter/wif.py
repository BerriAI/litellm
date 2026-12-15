import os
import re
from collections.abc import Mapping
from functools import partial
from types import MappingProxyType
from typing import Final, Literal

from pydantic import ConfigDict, SecretStr, model_validator
from typing_extensions import Self

import litellm
from litellm.llms.base_llm.auth.google_id_token import google_service_account_id_token
from litellm.llms.base_llm.auth.token_exchange import JwtBearerTokenExchangeEngine, default_token_exchange_engine
from litellm.llms.base_llm.auth.types import (
    AssertionSource,
    AssertionSourceError,
    MintedToken,
    TokenEndpointError,
    TokenExchangeResponse,
    TokenExchangeSpec,
    TokenTransportError,
)
from litellm.secret_managers.main import (
    API_KEY_OIDC_SECRET_PREFIXES,
    GOOGLE_OIDC_SECRET_PREFIX,
    get_secret_str,
    resolve_api_key_oidc_reference,
)

_BASE: Final = "https://openrouter.ai/api/v1"
_CI_PREFIXES: Final = ("oidc/github/", "oidc/circleci/", "oidc/circleci_v2/")


class _OpenRouterToken(TokenExchangeResponse):
    model_config = ConfigDict(frozen=True, strict=True, hide_input_in_errors=True)

    scope: Literal["inference"]
    issued_token_type: Literal["urn:ietf:params:oauth:token-type:access_token"]

    @model_validator(mode="after")
    def validate_bearer(self) -> Self:
        if not re.fullmatch(r"[a-zA-Z0-9._~+/-]+=*", self.access_token):
            raise ValueError("Invalid bearer token")
        if not self.token_type or self.token_type.lower() != "bearer":
            raise ValueError("Expected a bearer access token")
        if self.expires_in is None or not 0 < self.expires_in <= 900:
            raise ValueError("Expected an access token lifetime of 1 to 900 seconds")
        return self


def _read_oidc(reference: str) -> str | None:
    if reference.startswith(_CI_PREFIXES):
        return get_secret_str(reference)
    value: Final = resolve_api_key_oidc_reference(reference)
    return value if isinstance(value, str) else None


def _identity_source(reference: str, service_account: str | None, model: str) -> AssertionSource:
    if service_account is not None:
        if not service_account.strip() or not reference.startswith(GOOGLE_OIDC_SECRET_PREFIX):
            raise litellm.AuthenticationError(
                "OPENROUTER_GOOGLE_SERVICE_ACCOUNT requires a service account email and an oidc/google/ reference.",
                llm_provider="openrouter",
                model=model,
            )
        return partial(
            google_service_account_id_token, service_account, reference.removeprefix(GOOGLE_OIDC_SECRET_PREFIX)
        )
    return partial(_read_oidc, reference)


def get_openrouter_wif_token(
    *,
    model: str,
    api_base: str,
    api_key: str | None,
    headers: Mapping[str, object],
    engine: JwtBearerTokenExchangeEngine = default_token_exchange_engine,
) -> SecretStr | None:
    policy: Final = os.getenv("OPENROUTER_FEDERATION_POLICY_ID")
    reference: Final = os.getenv("OPENROUTER_IDENTITY_TOKEN_REF")
    service_account: Final = os.getenv("OPENROUTER_GOOGLE_SERVICE_ACCOUNT")
    if policy is None and reference is None and service_account is None:
        return None
    if not policy or not policy.strip() or not reference:
        raise litellm.AuthenticationError(
            "Set both OPENROUTER_FEDERATION_POLICY_ID and OPENROUTER_IDENTITY_TOKEN_REF.",
            llm_provider="openrouter",
            model=model,
        )
    if not reference.startswith(API_KEY_OIDC_SECRET_PREFIXES + _CI_PREFIXES) or not reference.split("/", 2)[2].strip():
        raise litellm.AuthenticationError(
            "Set OPENROUTER_IDENTITY_TOKEN_REF to a supported OIDC reference.",
            llm_provider="openrouter",
            model=model,
        )
    if api_base.rstrip("/") != _BASE or any(name.lower() == "host" for name in headers):
        raise litellm.AuthenticationError(
            f"OpenRouter workload identity requires {_BASE} without a Host override.",
            llm_provider="openrouter",
            model=model,
        )
    if api_key or any(name.lower() == "authorization" for name in headers):
        raise litellm.AuthenticationError(
            "Remove the API key and Authorization header when using OpenRouter workload identity.",
            llm_provider="openrouter",
            model=model,
        )
    spec: Final = TokenExchangeSpec(
        token_url=f"{_BASE}/oauth/token",
        assertion_ref=reference,
        assertion_field="subject_token",
        assertion_source=_identity_source(reference, service_account, model),
        static_body=MappingProxyType(
            {
                "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
                "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
                "federation_policy_id": policy,
                "scope": "inference",
            }
        ),
        body_encoding="form",
        request_headers=MappingProxyType({}),
        cache_key_identity=(policy, service_account or ""),
        response_model=_OpenRouterToken,
    )
    result: Final = engine.get_token(spec)
    match result:
        case MintedToken():
            return result.access_token
        case TokenEndpointError(status_code=429, retry_after_seconds=delay):
            raise litellm.RateLimitError(
                "OpenRouter token exchange rate limited.",
                "openrouter",
                model,
                headers={"retry-after": str(delay)} if delay is not None else None,
            )
        case TokenTransportError() | TokenEndpointError(status_code=500 | 502 | 503 | 504):
            raise litellm.ServiceUnavailableError("OpenRouter token exchange unavailable.", "openrouter", model)
        case AssertionSourceError():
            raise litellm.AuthenticationError(
                "OpenRouter could not obtain an OIDC token. Check the identity source and its permissions. "
                "Google service account impersonation requires google-auth[requests].",
                "openrouter",
                model,
            )
        case TokenEndpointError(status_code=status):
            raise litellm.AuthenticationError(
                f"OpenRouter token exchange returned HTTP {status}. Check the policy, issuer, subject, and audience.",
                "openrouter",
                model,
            )
        case _:
            raise litellm.AuthenticationError("Invalid token exchange response from OpenRouter.", "openrouter", model)
