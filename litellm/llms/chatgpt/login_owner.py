"""Restricts a ChatGPT login stored on the proxy to the one LiteLLM user who owns it."""

from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_logger
from litellm.exceptions import CallerCredentialAuthenticationError

from .authenticator import Authenticator, get_chatgpt_auth_file
from .common_utils import get_chatgpt_request_credential

if TYPE_CHECKING:
    from litellm.types.router import GenericLiteLLMParams

CHATGPT_OWNER_PARAM: Final = "chatgpt_owner_user_id"
_OBJECT_MAPPING: Final = TypeAdapter(Mapping[str, object])


def has_unverified_chatgpt_owner(litellm_params: "Mapping[str, object] | GenericLiteLLMParams | None") -> bool:
    """``verify_chatgpt_login_owner`` removes the owner from an approved call, so one still present means the
    stored login must not be used."""
    if litellm_params is None:
        return False
    owner: Final = (
        litellm_params.get(CHATGPT_OWNER_PARAM)
        if isinstance(litellm_params, Mapping)
        else litellm_params.chatgpt_owner_user_id
    )
    return owner is not None


def chatgpt_owner_error(model: object) -> CallerCredentialAuthenticationError:
    return CallerCredentialAuthenticationError(
        message=(
            "The ChatGPT login stored for this model belongs to another LiteLLM user. Send your own ChatGPT login "
            "in the Authorization header with your LiteLLM key in x-litellm-api-key, or call the model with a key "
            f"that belongs to the user set in {CHATGPT_OWNER_PARAM}"
        ),
        llm_provider="chatgpt",
        model=model if isinstance(model, str) else "",
    )


def _authenticated_user_id(kwargs: Mapping[str, object]) -> str | None:
    try:
        secret_fields: Final = _OBJECT_MAPPING.validate_python(kwargs.get("secret_fields"))
    except ValidationError:
        return None
    user_id: Final = secret_fields.get("authenticated_user_id")
    return user_id if isinstance(user_id, str) and user_id else None


def verify_chatgpt_login_owner(kwargs: Mapping[str, object]) -> bool:
    """Whether the caller owns the stored login. Raises for anyone else who did not send a login of their own."""
    if not has_unverified_chatgpt_owner(kwargs):
        return False
    if _authenticated_user_id(kwargs) == kwargs[CHATGPT_OWNER_PARAM]:
        return True
    if get_chatgpt_request_credential(kwargs) is None:
        raise chatgpt_owner_error(kwargs.get("model"))
    return False


@lru_cache(maxsize=128)
def _warn_shared_login(auth_file: str) -> None:
    verbose_logger.warning(
        "Every user who can call a model backed by the ChatGPT login in %s shares that one account, which OpenAI's "
        "terms do not allow. Set %s on the model to the LiteLLM user who owns the login",
        auth_file,
        CHATGPT_OWNER_PARAM,
    )


def _shared_login_file(deployment: Mapping[str, object]) -> str | None:
    params: Final = _OBJECT_MAPPING.validate_python(deployment.get("litellm_params") or {})
    is_chatgpt: Final = params.get("custom_llm_provider") == "chatgpt" or str(params.get("model")).startswith(
        "chatgpt/"
    )
    if not is_chatgpt or has_unverified_chatgpt_owner(params):
        return None
    auth_file: Final = get_chatgpt_auth_file(params)
    return auth_file if auth_file or params.get("api_key") else Authenticator().auth_file


def warn_about_shared_chatgpt_logins(deployments: Iterable[Mapping[str, object]]) -> None:
    for auth_file in filter(None, map(_shared_login_file, deployments)):
        _warn_shared_login(auth_file)
