import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import Final

from pydantic import SecretStr

from litellm.proxy._types import ProxyErrorTypes, ProxyException
from litellm.secret_managers.main import async_get_secret_str_with_env_fallback, get_secret_str_with_env_fallback


@dataclass(frozen=True, slots=True)
class MicrosoftSSOCredential:
    secret: SecretStr | None = None
    assertion_provider: Callable[[], str] | None = None


@lru_cache(maxsize=1)
def _managed_identity_provider(client_id: str) -> Callable[[], str]:
    from azure.identity import ManagedIdentityCredential

    from litellm.secret_managers.get_azure_ad_token_provider import single_flight_bearer_token_provider

    return single_flight_bearer_token_provider(
        ManagedIdentityCredential(client_id=client_id), "api://AzureADTokenExchange/.default"
    )


def _managed_identity_assertion(client_id: str) -> str:
    return _managed_identity_provider(client_id)()


def _auth_method() -> str:
    return os.getenv("MICROSOFT_CLIENT_AUTH_METHOD") or "client_secret"


def _secret_credential(secret: str | None) -> MicrosoftSSOCredential | str:
    return MicrosoftSSOCredential(secret=SecretStr(secret)) if secret else "MICROSOFT_CLIENT_SECRET"


def microsoft_sso_credential(*, allow_secret_manager: bool) -> MicrosoftSSOCredential | str:
    match _auth_method():
        case "client_secret":
            return _secret_credential(
                get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET")
                if allow_secret_manager
                else os.getenv("MICROSOFT_CLIENT_SECRET")
            )
        case "projected_token":
            path: Final = os.getenv("AZURE_FEDERATED_TOKEN_FILE")
            if not path or not os.path.isfile(path) or not os.access(path, os.R_OK):
                return "AZURE_FEDERATED_TOKEN_FILE"
            return MicrosoftSSOCredential(assertion_provider=partial(Path(path).read_text, encoding="utf-8"))
        case "managed_identity":
            client_id: Final = os.getenv("MICROSOFT_MANAGED_IDENTITY_CLIENT_ID")
            if not client_id:
                return "MICROSOFT_MANAGED_IDENTITY_CLIENT_ID"
            return MicrosoftSSOCredential(assertion_provider=partial(_managed_identity_assertion, client_id))
        case _:
            return "MICROSOFT_CLIENT_AUTH_METHOD"


async def async_microsoft_sso_credential() -> MicrosoftSSOCredential | str:
    if _auth_method() == "client_secret":
        return _secret_credential(await async_get_secret_str_with_env_fallback("MICROSOFT_CLIENT_SECRET"))
    return microsoft_sso_credential(allow_secret_manager=False)


def _projected_token_is_usable() -> bool:
    try:
        return bool(Path(os.getenv("AZURE_FEDERATED_TOKEN_FILE", "")).read_text(encoding="utf-8").strip())
    except (OSError, UnicodeError):
        return False


def microsoft_sso_sign_in_ready(credential: MicrosoftSSOCredential | str) -> bool:
    if isinstance(credential, str):
        return False
    if credential.assertion_provider is None:
        return bool(credential.secret)
    return os.getenv("MICROSOFT_CLIENT_AUTH_METHOD") != "projected_token" or _projected_token_is_usable()


async def require_microsoft_sso_credential() -> MicrosoftSSOCredential:
    credential: Final = await async_microsoft_sso_credential()
    if isinstance(credential, MicrosoftSSOCredential):
        return credential
    raise ProxyException(
        message=(
            "MICROSOFT_CLIENT_SECRET not set. Set it in .env file or configured secret manager"
            if credential == "MICROSOFT_CLIENT_SECRET"
            else f"{credential} missing or invalid"
        ),
        type=ProxyErrorTypes.auth_error,
        param=credential,
        code=500,
    )
