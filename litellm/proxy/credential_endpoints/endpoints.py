"""
CRUD endpoints for storing reusable credentials.
"""

import asyncio
import time
import unicodedata
from collections.abc import Mapping
from types import MappingProxyType
from typing import (
    Annotated,
    Final,
    cast,  # noqa: TID251  # jsonify_object in proxy/utils.py is annotated with a bare dict
)

from fastapi import APIRouter, Depends, HTTPException, Path, Request, Response, status
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    GITHUB_COPILOT_AUTH_TYPE_KEY,
    GITHUB_COPILOT_HOST_KEY,
    GITHUB_COPILOT_PER_USER_AUTH_TYPE,
    LITELLM_PROXY_ADMIN_NAME,
)
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.litellm_core_utils.litellm_logging import get_masked_values, has_sensitive_keyword, is_masked_value
from litellm.llms.anthropic.wif import (
    ExportedJwks,
    NotAnInternalIssuerCredential,
    UnbuildableIdentitySource,
    anthropic_internal_issuer_jwks,
)
from litellm.llms.chatgpt.authenticator import (
    DEVICE_CODE_TIMEOUT_SECONDS,
    ChatGPTOAuthClient,
    aexchange_chatgpt_authorization_code,
    apoll_chatgpt_device_login,
    astart_chatgpt_device_login,
    chatgpt_login_values,
    new_chatgpt_oauth_client,
)
from litellm.llms.chatgpt.common_utils import CHATGPT_DEVICE_VERIFY_URL, ChatGPTAuthError
from litellm.llms.chatgpt.subscription_login import chatgpt_login_owner, is_chatgpt_subscription_login
from litellm.models.credentials import (
    ChatGPTLoginFlowHandle,
    ChatGPTLoginPollResponse,
    ChatGPTLoginStartRequest,
    ClaudeCodeConnectionRequest,
    ClaudeCodeConnectionResponse,
    ClaudeCodeIdentity,
    CredentialView,
    ResolvedCredentialItem,
    UpdateCredentialItem,
    UserConnectionDeleteResponse,
    UserConnectionFlowHandle,
    UserConnectionPollRequest,
    UserConnectionPollResponse,
    UserConnectionStartResponse,
    UserProviderConnection,
    UserProviderConnectionsResponse,
)
from litellm.proxy._types import (
    CommonProxyErrors,
    LitellmUserRoles,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.credential_hydration import (
    decrypted_credential,
    environment_reference,
    hydrate_named_credential_authoritative,
    named_credential_wif_fields,
    resolved_credential,
    stored_credential_provider,
)
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    decrypt_value_helper,
    encrypt_value_helper,
)
from litellm.proxy.db.routing_prisma_wrapper import WriterPinnedClient
from litellm.proxy.route_metadata import RouteCategory, route_category
from litellm.proxy.utils import handle_exception_on_proxy, jsonify_object
from litellm.repositories.base_repository import is_unique_violation
from litellm.repositories.credentials_repository import CredentialsRepository
from litellm.types.router import server_owned_wif_fields_named, server_owned_wif_fields_written
from litellm.types.utils import CreateCredentialItem, CredentialItem

from .chatgpt_subscription_logins import blocks_chatgpt_login, save_chatgpt_login
from .nim_model_discovery import router as nim_model_discovery_router
from .user_provider_credentials import (
    GithubCopilotUserConnectionPayload,
    decode_claude_code_identity,
    decode_user_provider_credential,
    delete_claude_code_identity,
    delete_user_provider_credential,
    delete_user_provider_credentials_for_credential,
    get_claude_code_identity,
    invalidate_user_provider_credential_cache,
    list_user_provider_credentials,
    list_user_provider_credentials_for_credential,
    set_user_provider_credential_cache,
    upsert_user_provider_credential,
)

router: Final = APIRouter()
router.include_router(nim_model_discovery_router)
_CREDENTIAL_DICT_ADAPTER: Final = TypeAdapter(dict[str, object])
_GITHUB_COPILOT_PROVIDER: Final = "github_copilot"
_DISPLAY_NAME_MAX_LENGTH: Final = 255
_DISPLAY_NAME_FORBIDDEN_CATEGORIES: Final = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})
_MASK_UNMASKED_LENGTH: Final = 4
_MASK_ASTERISKS: Final = 4
_MASKED_READ_BACK_DEPTH: Final = 20
_NO_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})


def _normalized_github_copilot_values(
    credential_values: Mapping[str, object],
    credential_info: Mapping[str, object],
) -> Mapping[str, object]:
    provider: Final = stored_credential_provider(credential_info.get("custom_llm_provider"))
    if provider != _GITHUB_COPILOT_PROVIDER or GITHUB_COPILOT_HOST_KEY not in credential_values:
        return credential_values

    from litellm.llms.github_copilot.github_host import normalized_github_host

    host: Final = normalized_github_host(credential_values[GITHUB_COPILOT_HOST_KEY])
    if host is None:
        raise HTTPException(status_code=400, detail=f"Invalid {GITHUB_COPILOT_HOST_KEY}")
    return {**credential_values, GITHUB_COPILOT_HOST_KEY: host}


def _validate_github_app_values(values: Mapping[str, object]) -> None:
    from litellm.exceptions import BadRequestError
    from litellm.llms.github_copilot.app_auth import app_config

    try:
        app_config(
            {key: value for key, value in values.items() if key != "litellm_credential_name"},
            validate_stored_key=True,
        )
    except BadRequestError:
        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid GitHub App configuration. Use an App/client ID, positive installation ID, "
                "and a valid RSA PEM private key or private-key secret reference."
            ),
        ) from None


def _reject_non_admin_wif_fields(
    wif_fields: tuple[str, ...],
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    """A credential referenced by ``litellm_credential_name`` feeds its values into the same
    server-owned federation or OAuth token-exchange configuration as a deployment's own
    ``litellm_params``. Only proxy admins may touch one, whether they write it, drop it, or edit a
    stored credential that already carries it.
    """
    if not wif_fields or user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
        return
    raise ProxyException(
        message=(
            f"Only proxy admins can change {wif_fields[0]!r}, a server-owned workload identity federation "
            "or OAuth token exchange parameter or oidc/ api_key secret reference."
        ),
        type=ProxyErrorTypes.auth_error.value,
        code=status.HTTP_403_FORBIDDEN,
        param=wif_fields[0],
    )


def _reject_non_admin_environment_references(
    values: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    """An ``os.environ/`` reference makes the proxy read one of its own secrets, and a credential's other values
    decide where that secret is sent. Only proxy admins may write one, or edit a credential that holds one.
    """
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
        return
    referenced: Final = next((key for key, value in values.items() if environment_reference(key, value)), None)
    if referenced is not None:
        raise ProxyException(
            message=f"Only proxy admins can write a credential with an os.environ/ reference ({referenced!r}).",
            type=ProxyErrorTypes.auth_error.value,
            code=status.HTTP_403_FORBIDDEN,
            param=referenced,
        )


def _incoming_wif_fields(incoming_values: Mapping[str, object], credential: UpdateCredentialItem) -> tuple[str, ...]:
    """WIF fields the request touches: the ones its values set (to any value, ``None`` included,
    since the key alone is what the federation resolver reacts to), whether the caller sent them
    or named a deployment through ``model_id`` for the proxy to copy them from, plus the ones it
    names in ``credential_values_to_delete``, since dropping a federation field off the stored
    credential breaks every deployment referencing it just as installing one would redirect them.
    """
    return server_owned_wif_fields_written(incoming_values) + server_owned_wif_fields_named(
        credential.credential_values_to_delete or ()
    )


def _stored_wif_fields(stored_credential: CredentialItem) -> tuple[str, ...]:
    return server_owned_wif_fields_written(decrypted_credential(stored_credential).credential_values)


def _reject_overlapping_credential_values(credential: UpdateCredentialItem) -> None:
    overlap: Final = frozenset(credential.credential_values or ()) & frozenset(
        credential.credential_values_to_delete or ()
    )
    if overlap:
        raise HTTPException(
            status_code=400,
            detail=f"credential_values_to_delete overlaps credential_values for key(s): {sorted(overlap)}",
        )


def _without_keys(credential_values: Mapping[str, object], keys: tuple[str, ...]) -> Mapping[str, object]:
    return MappingProxyType({key: value for key, value in credential_values.items() if key not in keys})


def _without_null_values(credential_values: Mapping[str, object]) -> dict[str, object]:
    """A null carries no credential, and the federation resolver refuses a foreign variant's field by
    KEY, so a stored ``{"anthropic_issuer_url": null}`` wedges every deployment that names this
    credential. ``model_dump(exclude_none=True)`` cannot do this: it drops the model's own null
    fields, and ``credential_values`` is a mapping inside one of them.
    """
    return {key: value for key, value in credential_values.items() if value is not None}


async def _sync_in_memory_credential(credential: CredentialItem, credential_name: str) -> None:
    """Mirror a DB credential update into the in-memory ``credential_list`` used by request-time
    resolution; a no-op if the credential isn't loaded in memory (e.g. proxy restarted since boot).
    """
    existing_in_memory: CredentialItem | None = None
    for cred in litellm.credential_list:
        if cred.credential_name == credential_name:
            existing_in_memory = cred
            break

    if existing_in_memory is None:
        return

    in_memory_values: Final = dict(existing_in_memory.written_values)
    if credential.credential_values:
        in_memory_values.update(_without_null_values(credential.credential_values))
    for key in credential.credential_values_to_delete or ():
        in_memory_values.pop(key, None)
    in_memory_info: Final = dict(existing_in_memory.credential_info or {})
    if credential.credential_info:
        in_memory_info.update(credential.credential_info)
    updated_in_memory: Final = CredentialItem(
        credential_name=credential_name,
        display_name=credential.display_name,
        credential_values=in_memory_values,
        credential_info=in_memory_info,
    )
    CredentialAccessor.upsert_credentials([await asyncio.to_thread(resolved_credential, updated_in_memory)])


class CredentialHelperUtils:
    @staticmethod
    def encrypt_credential_values(credential: CredentialItem, new_encryption_key: str | None = None) -> CredentialItem:
        """Encrypt values in credential.credential_values and add to DB"""
        encrypted_credential_values: Final[dict[str, object]] = {}  # mutable-ok: built one entry per credential value
        for key, value in (credential.credential_values or {}).items():
            encrypted_credential_values[key] = encrypt_value_helper(
                cast("str", value),  # cast-ok: credential values are str at the encryption boundary
                new_encryption_key,
            )

        # Return a new object to avoid mutating the caller's credential, which
        # is kept in memory and should remain unencrypted.
        return CredentialItem(
            credential_name=credential.credential_name,
            display_name=credential.display_name,
            credential_values=encrypted_credential_values,
            credential_info=credential.credential_info or {},
        )


def _normalized_display_name(display_name: str | None) -> str | None:
    if display_name is None:
        return None
    trimmed: Final = display_name.strip()
    if not trimmed:
        raise ProxyException(
            message="display_name cannot be blank. Send null to clear it or omit the field to leave it unchanged.",
            type=ProxyErrorTypes.validation_error.value,
            code=status.HTTP_400_BAD_REQUEST,
            param="display_name",
        )
    if len(trimmed) > _DISPLAY_NAME_MAX_LENGTH:
        raise ProxyException(
            message=f"display_name cannot be longer than {_DISPLAY_NAME_MAX_LENGTH} characters.",
            type=ProxyErrorTypes.validation_error.value,
            code=status.HTTP_400_BAD_REQUEST,
            param="display_name",
        )
    if any(unicodedata.category(character) in _DISPLAY_NAME_FORBIDDEN_CATEGORIES for character in trimmed):
        raise ProxyException(
            message="display_name cannot contain control, formatting, or line separator characters.",
            type=ProxyErrorTypes.validation_error.value,
            code=status.HTTP_400_BAD_REQUEST,
            param="display_name",
        )
    return trimmed


def _normalized_credential_name(credential_name: str) -> str:
    trimmed: Final = credential_name.strip()
    if not trimmed:
        raise ProxyException(
            message="credential_name cannot be blank.",
            type=ProxyErrorTypes.validation_error.value,
            code=status.HTTP_400_BAD_REQUEST,
            param="credential_name",
        )
    return trimmed


def _reject_config_defined_name(credential_name: str) -> None:
    in_memory: Final = CredentialAccessor.find_credential(credential_name)
    if in_memory is None or in_memory.source != "config":
        return
    raise ProxyException(
        message=f"Credential '{credential_name}' is defined in config. Edit config.yaml to change it.",
        type=ProxyErrorTypes.validation_error.value,
        code=status.HTTP_409_CONFLICT,
        param="credential_name",
    )


def _not_found_unless_config_defined(credential_name: str, not_found_detail: str) -> HTTPException | ProxyException:
    in_memory: Final = CredentialAccessor.find_credential(credential_name)
    if in_memory is None or in_memory.source != "config":
        return HTTPException(status_code=404, detail=not_found_detail)
    return ProxyException(
        message=f"Credential '{credential_name}' is defined in config and cannot be edited from the API or UI.",
        type=ProxyErrorTypes.validation_error.value,
        code=status.HTTP_405_METHOD_NOT_ALLOWED,
        param="credential_name",
        headers={"Allow": "GET"},
    )


def _credential_view(credential: CredentialItem, credential_values: Mapping[str, object]) -> CredentialView:
    return CredentialView(
        credential_name=credential.credential_name,
        display_name=credential.display_name,
        credential_values=credential_values,
        credential_info=credential.credential_info,
        source=credential.source,
    )


def _credential_exists_detail(credential_name: str) -> str:
    return (
        f"Credential '{credential_name}' already exists. "
        f"Update it with PATCH /credentials/{credential_name}, or delete it first."
    )


def get_llm_router() -> litellm.Router | None:
    from litellm.proxy.proxy_server import llm_router

    return llm_router


def _as_written(credential_name: str | None, credential_values: Mapping[str, object]) -> Mapping[str, object]:
    """A deployment's credential values with the ``os.environ/`` references its named credential holds put back.

    A value the deployment sets itself wins over its named credential, so that value stays as it is.
    """
    named: Final = None if credential_name is None else CredentialAccessor.find_credential(credential_name)
    if not isinstance(named, ResolvedCredentialItem):
        return credential_values
    return MappingProxyType({**named.references, **credential_values})


def _resolve_deployment_credentials(llm_router: litellm.Router | None, model_id: str) -> Mapping[str, object]:
    if llm_router is None:
        raise HTTPException(
            status_code=500,
            detail="LLM router not found. Please ensure you have a valid router instance.",
        )
    registry: Final = llm_router.registry()
    deployment: Final = registry.deployment(model_id)
    if deployment is None:
        raise HTTPException(status_code=404, detail="Model not found")
    credential_values: Final = registry.credentials(model_id)
    if credential_values is None:
        raise HTTPException(status_code=404, detail="Model not found")
    return _CREDENTIAL_DICT_ADAPTER.validate_python(
        _as_written(deployment.litellm_params.litellm_credential_name, credential_values)
    )


@router.post(
    "/credentials",
    dependencies=[Depends(user_api_key_auth)],
    tags=["credential management"],
)
async def create_credential(
    request: Request,
    fastapi_response: Response,
    credential: CreateCredentialItem,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    llm_router: Annotated[litellm.Router | None, Depends(get_llm_router)] = None,
):
    """
    [BETA] endpoint. This might change unexpectedly.
    Stores credential in DB.
    Reloads credentials in memory.
    """
    from litellm.llms.github_copilot.app_auth import blank_app_fields
    from litellm.proxy.proxy_server import DB_RECONCILE_LOCK, prisma_client

    try:
        credential_name: Final = _normalized_credential_name(credential.credential_name)
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )
        credential_values: Final = (
            _resolve_deployment_credentials(llm_router, credential.model_id)
            if credential.model_id
            else credential.credential_values
        )
        if credential_values is None:
            raise HTTPException(
                status_code=400,
                detail="Credential values are required. Unable to infer credential values from model ID.",
            )
        credential_info: Final = _CREDENTIAL_DICT_ADAPTER.validate_python(
            credential.credential_info  # pyright: ignore[reportUnknownMemberType]  # untyped credential field
        )
        copilot_values: Final = _normalized_github_copilot_values(
            _CREDENTIAL_DICT_ADAPTER.validate_python(credential_values),
            credential_info,
        )
        _reject_non_admin_wif_fields(server_owned_wif_fields_written(copilot_values), user_api_key_dict)
        _reject_non_admin_environment_references(copilot_values, user_api_key_dict)
        normalized_values: Final = _without_keys(copilot_values, blank_app_fields(copilot_values))
        _validate_github_app_values(normalized_values)
        _reject_non_admin_wif_fields(
            await named_credential_wif_fields(credential_name, prisma_client), user_api_key_dict
        )
        _reject_config_defined_name(credential_name)
        processed_credential: Final = CredentialItem(
            credential_name=credential_name,
            display_name=_normalized_display_name(credential.display_name),
            credential_values=_without_null_values(normalized_values),
            credential_info=credential_info,
        )
        _reject_unowned_chatgpt_login(processed_credential)
        await _require_new_chatgpt_login_owner_exists(
            WriterPinnedClient(prisma_client.db), processed_credential, (None, None)
        )
        encrypted_credential: Final = CredentialHelperUtils.encrypt_credential_values(processed_credential)
        credentials_dict: Final = encrypted_credential.model_dump(exclude_none=True)
        credentials_dict_jsonified: Final = cast(  # cast-ok: deep-copies a model_dump, so keys are str
            "dict[str, object]", jsonify_object(credentials_dict)
        )
        loaded_credential: Final = await asyncio.to_thread(resolved_credential, processed_credential)
        async with DB_RECONCILE_LOCK:
            try:
                await CredentialsRepository(prisma_client).create(
                    data={
                        **credentials_dict_jsonified,
                        "created_by": user_api_key_dict.user_id,
                        "updated_by": user_api_key_dict.user_id,
                    }
                )
            except Exception as e:
                if not is_unique_violation(e):
                    raise
                raise HTTPException(status_code=409, detail=_credential_exists_detail(credential_name))

            ## ADD TO LITELLM ##
            CredentialAccessor.upsert_credentials([loaded_credential])

        return {"success": True, "message": "Credential created successfully"}
    except Exception as e:
        verbose_proxy_logger.exception(e)
        raise handle_exception_on_proxy(e)


@router.get(
    "/credentials",
    dependencies=[Depends(user_api_key_auth)],
    tags=["credential management"],
)
async def get_credentials(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    [BETA] endpoint. This might change unexpectedly.
    """
    try:
        masked_credentials: Final = [
            _credential_view(
                credential,
                get_masked_values(
                    credential.written_values,
                    unmasked_length=_MASK_UNMASKED_LENGTH,
                    number_of_asterisks=_MASK_ASTERISKS,
                ),
            )
            for credential in litellm.credential_list
        ]
        return {"success": True, "credentials": masked_credentials}
    except Exception as e:
        raise handle_exception_on_proxy(e)


@router.get(
    "/credentials/by_name/{credential_name:path}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["credential management"],
    response_model=CredentialView,
)
async def get_credential_by_name(
    request: Request,
    fastapi_response: Response,
    credential_name: str = Path(..., description="The credential name, percent-decoded; may contain slashes"),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    [BETA] endpoint. This might change unexpectedly.
    """
    try:
        for credential in litellm.credential_list:
            if credential.credential_name == credential_name:
                return _credential_view(
                    credential,
                    get_masked_values(
                        credential.written_values,
                        unmasked_length=_MASK_UNMASKED_LENGTH,
                        number_of_asterisks=_MASK_ASTERISKS,
                    ),
                )
        raise HTTPException(
            status_code=404,
            detail="Credential not found. Got credential name: " + credential_name,
        )
    except Exception as e:
        verbose_proxy_logger.exception(e)
        raise handle_exception_on_proxy(e)


@router.get(
    "/credentials/{credential_name:path}/jwks",
    dependencies=(Depends(user_api_key_auth),),
    tags=["credential management"],
)
async def get_credential_internal_issuer_jwks(
    credential_name: str = Path(..., description="The credential name, percent-decoded; may contain slashes"),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI resolves the dependency from the default
):
    """
    Export the public JWKS for an anthropic ``internal_issuer`` credential, so the operator can
    register it on the Anthropic federation issuer from the UI. Never touches the private signing
    key: only its derived public JWKS leaves this process. 404s for any other credential shape.
    """
    from litellm.proxy.proxy_server import prisma_client

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(
            status_code=403,
            detail={"error": "Only proxy admins can export a credential's JWKS."},
        )

    try:
        credential: Final = await hydrate_named_credential_authoritative(credential_name, prisma_client)
        credential_provider: Final = (
            None
            if credential is None
            else stored_credential_provider(credential.credential_info.get("custom_llm_provider"))
        )
        if credential is None or credential_provider != "anthropic":
            raise HTTPException(
                status_code=404,
                detail={"error": f"No anthropic credential named {credential_name!r}."},
            )
        match anthropic_internal_issuer_jwks(credential.credential_values):
            case ExportedJwks(document):
                return Response(content=document, media_type="application/json")
            case NotAnInternalIssuerCredential(required_param, required_value):
                raise HTTPException(
                    status_code=404,
                    detail={
                        "error": (
                            f"Credential {credential_name!r} is not configured with "
                            f"{required_param}={required_value!r}."
                        )
                    },
                )
            case UnbuildableIdentitySource(message):
                raise HTTPException(
                    status_code=400,
                    detail={"error": message},
                )
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001  # endpoint boundary: every failure becomes the proxy's error contract
        verbose_proxy_logger.exception(e)
        raise handle_exception_on_proxy(e)


@router.get(
    "/credentials/by_model/{model_id}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["credential management"],
    response_model=CredentialItem,
)
async def get_credential_by_model(
    request: Request,
    fastapi_response: Response,
    model_id: str = Path(..., description="The model ID to look up credentials for"),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    [BETA] endpoint. This might change unexpectedly.
    """
    from litellm.proxy.proxy_server import llm_router

    try:
        if llm_router is None:
            raise HTTPException(status_code=500, detail="LLM router not found")
        registry: Final = llm_router.registry()
        model: Final = registry.deployment(model_id)
        if model is None:
            raise HTTPException(status_code=404, detail="Model not found")
        credential_values: Final = registry.credentials(model_id)
        if credential_values is None:
            raise HTTPException(status_code=404, detail="Model not found")
        masked_credential_values: Final = get_masked_values(
            _as_written(model.litellm_params.litellm_credential_name, credential_values),
            unmasked_length=_MASK_UNMASKED_LENGTH,
            number_of_asterisks=_MASK_ASTERISKS,
        )
        credential: Final = CredentialItem(
            credential_name=f"{model.model_name}-credential-{model_id}",
            credential_values=masked_credential_values,
            credential_info={},
        )
        return credential
    except Exception as e:
        verbose_proxy_logger.exception(e)
        raise handle_exception_on_proxy(e)


def _authenticated_user_id(user_api_key_dict: UserAPIKeyAuth) -> str:
    user_id: Final = user_api_key_dict.user_id
    if not isinstance(user_id, str) or not user_id:
        raise HTTPException(status_code=401, detail="An authenticated user is required")
    return user_id


def _is_claude_code_connection(credential: CredentialItem | None) -> bool:
    if credential is None or credential.credential_values != {"anthropic_auth_type": "claude_code_per_user"}:
        return False
    info: Final = _CREDENTIAL_DICT_ADAPTER.validate_python(
        credential.credential_info  # pyright: ignore[reportUnknownMemberType]  # untyped credential field
    )
    return stored_credential_provider(info.get("custom_llm_provider")) == "anthropic"


def _per_user_credential_or_404(credential_name: str) -> CredentialItem:
    credential: Final = CredentialAccessor.find_credential(credential_name)
    values: Final = credential.credential_values if credential is not None else None
    if (
        credential is None
        or not isinstance(values, Mapping)
        or values.get(GITHUB_COPILOT_AUTH_TYPE_KEY) != GITHUB_COPILOT_PER_USER_AUTH_TYPE
    ):
        raise HTTPException(status_code=404, detail="Credential not found")
    return credential


def _per_user_credential_names() -> tuple[str, ...]:
    return tuple(
        credential.credential_name
        for credential in litellm.credential_list
        if cast(  # cast-ok: credential_values is a plain dict at runtime
            Mapping[object, object], credential.credential_values
        ).get(GITHUB_COPILOT_AUTH_TYPE_KEY)
        == GITHUB_COPILOT_PER_USER_AUTH_TYPE
    )


@router.post(
    "/credentials/{credential_name:path}/user_connection/claude_code",
    openapi_extra=route_category(RouteCategory.USER_CREDENTIALS),
    dependencies=[Depends(user_api_key_auth)],
    tags=["credential management"],
    response_model=ClaudeCodeConnectionResponse,
)
@with_service_target("user_provider_connections")
async def claude_code_connection(
    request: Request,
    fastapi_response: Response,
    body: ClaudeCodeConnectionRequest,
    credential_name: str = Path(..., description="The credential name, percent-decoded"),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI resolves the caller
) -> ClaudeCodeConnectionResponse:
    """Record or compare the caller's local Claude Code account fingerprint. No inference or login tokens."""
    from litellm.proxy.proxy_server import prisma_client

    try:
        user_id: Final = _authenticated_user_id(user_api_key_dict)
        if not _is_claude_code_connection(CredentialAccessor.find_credential(credential_name)):
            raise HTTPException(status_code=404, detail="Credential not found")
        if prisma_client is None:
            raise HTTPException(status_code=500, detail={"error": CommonProxyErrors.db_not_connected_error.value})
        identity: Final = ClaudeCodeIdentity(account_hash=body.account_hash)
        if body.action == "connect":
            await upsert_user_provider_credential(prisma_client, user_id, credential_name, "anthropic", identity)
        current: Final = await get_claude_code_identity(prisma_client, user_id, credential_name)
        return ClaudeCodeConnectionResponse(connected=current == identity)
    except Exception as e:  # noqa: BLE001  # translate proxy endpoint errors
        raise handle_exception_on_proxy(e)


@router.get(
    "/credentials/user_connections",
    openapi_extra=route_category(RouteCategory.USER_CREDENTIALS),
    dependencies=[Depends(user_api_key_auth)],
    tags=["credential management"],
    response_model=UserProviderConnectionsResponse,
)
async def list_user_connections(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI resolves the dependency from the default
) -> UserProviderConnectionsResponse:
    """List the calling user's per-user provider connections."""
    from litellm.proxy.proxy_server import prisma_client

    try:
        user_id: Final = _authenticated_user_id(user_api_key_dict)
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )
        rows: Final = await list_user_provider_credentials(prisma_client, user_id)
        copilot_rows: Final = tuple(row for row in rows if row.provider == _GITHUB_COPILOT_PROVIDER)
        payloads: Final = {
            row.credential_name: decode_user_provider_credential(row.credential_b64) for row in copilot_rows
        }
        github_logins: Final = {name: payload.github_login for name, payload in payloads.items() if payload is not None}
        connected_at: Final = {row.credential_name: row.updated_at.isoformat() for row in copilot_rows}
        claude_connections: Final = {
            row.credential_name: row.updated_at.isoformat()
            for row in rows
            if row.provider == "anthropic" and decode_claude_code_identity(row.credential_b64) is not None
        }
        return UserProviderConnectionsResponse(
            connections=[
                UserProviderConnection(
                    credential_name=name,
                    provider=_GITHUB_COPILOT_PROVIDER,
                    connected=name in github_logins,
                    github_login=github_logins.get(name),
                    connected_at=connected_at.get(name),
                )
                for name in _per_user_credential_names()
            ]
            + [
                UserProviderConnection(
                    credential_name=credential.credential_name,
                    provider="anthropic",
                    connected=credential.credential_name in claude_connections,
                    connected_at=claude_connections.get(credential.credential_name),
                )
                for credential in litellm.credential_list
                if _is_claude_code_connection(credential)
            ]
        )
    except Exception as e:  # noqa: BLE001  # endpoint boundary: every failure becomes the proxy error contract
        raise handle_exception_on_proxy(e)


def _decode_flow_handle(flow_handle: str) -> UserConnectionFlowHandle | None:
    decrypted: Final = decrypt_value_helper(
        value=flow_handle,
        key="device_flow_handle",
        exception_type="debug",
        return_original_value=False,
    )
    if decrypted is None:
        return None
    try:
        return UserConnectionFlowHandle.model_validate_json(decrypted)
    except ValidationError:
        return None


@router.post(
    "/credentials/{credential_name:path}/user_connection/start",
    openapi_extra=route_category(RouteCategory.USER_CREDENTIALS),
    dependencies=[Depends(user_api_key_auth)],
    tags=["credential management"],
    response_model=UserConnectionStartResponse,
)
@with_service_target("user_provider_connections")
async def start_user_connection(
    request: Request,
    fastapi_response: Response,
    credential_name: str = Path(..., description="The credential name, percent-decoded"),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI resolves the dependency from the default
) -> UserConnectionStartResponse:
    """Begin a GitHub device flow for the calling user's connection to a per-user credential."""
    from litellm.llms.github_copilot.per_user_auth import astart_device_flow, github_copilot_host_endpoints
    from litellm.proxy.proxy_server import prisma_client

    try:
        user_id: Final = _authenticated_user_id(user_api_key_dict)
        _per_user_credential_or_404(credential_name)
        endpoints: Final = github_copilot_host_endpoints(credential_name)
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )
        flow: Final = await astart_device_flow(endpoints)
        handle: Final = encrypt_value_helper(
            UserConnectionFlowHandle(
                user_id=user_id,
                credential_name=credential_name,
                github_host=endpoints.host,
                device_code=flow.device_code,
                interval=flow.interval,
                expires_at=time.time() + flow.expires_in,
            ).model_dump_json()
        )
        return UserConnectionStartResponse(
            user_code=flow.user_code,
            verification_uri=flow.verification_uri,
            expires_in=flow.expires_in,
            interval=flow.interval,
            flow_handle=handle,
        )
    except Exception as e:  # noqa: BLE001  # endpoint boundary: every failure becomes the proxy error contract
        raise handle_exception_on_proxy(e)


@router.post(
    "/credentials/{credential_name:path}/user_connection/poll",
    openapi_extra=route_category(RouteCategory.USER_CREDENTIALS),
    dependencies=[Depends(user_api_key_auth)],
    tags=["credential management"],
    response_model=UserConnectionPollResponse,
)
@with_service_target("user_provider_connections")
async def poll_user_connection(
    request: Request,
    fastapi_response: Response,
    body: UserConnectionPollRequest,
    credential_name: str = Path(..., description="The credential name, percent-decoded"),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI resolves the dependency from the default
) -> UserConnectionPollResponse:
    """Poll the device flow once and persist the connection on completion."""
    from litellm.llms.github_copilot.per_user_auth import (
        acheck_copilot_seat,
        afetch_github_login,
        apoll_device_flow,
        github_copilot_host_endpoints,
    )
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    try:
        user_id: Final = _authenticated_user_id(user_api_key_dict)
        _per_user_credential_or_404(credential_name)
        endpoints: Final = github_copilot_host_endpoints(credential_name)
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )
        handle: Final = _decode_flow_handle(body.flow_handle)
        if (
            handle is None
            or handle.user_id != user_id
            or handle.credential_name != credential_name
            or handle.github_host != endpoints.host
            or handle.expires_at <= time.time()
        ):
            raise HTTPException(status_code=400, detail="invalid or expired flow_handle")

        poll: Final = await apoll_device_flow(handle.device_code, endpoints)
        if poll.status in ("expired", "denied", "pending", "slow_down"):
            return UserConnectionPollResponse(status=poll.status, interval=poll.interval)

        github_token: Final = poll.access_token
        if not github_token:
            raise HTTPException(status_code=502, detail="GitHub device flow completed without a token")
        try:
            await acheck_copilot_seat(
                user_id=user_id,
                github_token=github_token,
                credential_name=credential_name,
                endpoints=endpoints,
            )
        except litellm.CallerCredentialAuthenticationError:
            return UserConnectionPollResponse(status="no_copilot_seat")
        github_login: Final = await afetch_github_login(github_token, endpoints)
        connection_payload: Final = GithubCopilotUserConnectionPayload(
            access_token=github_token,
            github_login=github_login,
            github_host=handle.github_host,
        )
        await upsert_user_provider_credential(
            prisma_client,
            user_id,
            credential_name,
            _GITHUB_COPILOT_PROVIDER,
            connection_payload,
        )
        if not await set_user_provider_credential_cache(
            user_api_key_cache, user_id, credential_name, connection_payload
        ):
            raise HTTPException(
                status_code=503,
                detail="GitHub connection saved, but the cache could not be refreshed; "
                "requests may be rejected for up to 60 seconds",
            )
        return UserConnectionPollResponse(status="connected", github_login=github_login)
    except litellm.CallerCredentialRateLimitError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except Exception as e:  # noqa: BLE001  # every remaining failure maps to the proxy error shape
        raise handle_exception_on_proxy(e)


@router.delete(
    "/credentials/{credential_name:path}/user_connection",
    openapi_extra=route_category(RouteCategory.USER_CREDENTIALS),
    dependencies=[Depends(user_api_key_auth)],
    tags=["credential management"],
    response_model=UserConnectionDeleteResponse,
)
@with_service_target("user_provider_connections")
async def delete_user_connection(
    request: Request,
    fastapi_response: Response,
    credential_name: str = Path(..., description="The credential name, percent-decoded"),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI resolves the dependency from the default
) -> UserConnectionDeleteResponse:
    """Disconnect the calling user's per-user credential. Idempotent."""
    from litellm.llms.github_copilot.per_user_auth import evict_copilot_user_session
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    try:
        user_id: Final = _authenticated_user_id(user_api_key_dict)
        is_claude: Final = _is_claude_code_connection(CredentialAccessor.find_credential(credential_name))
        if not is_claude:
            _per_user_credential_or_404(credential_name)
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )
        if is_claude:
            await delete_claude_code_identity(prisma_client, user_id, credential_name)
            return UserConnectionDeleteResponse(status="disconnected")
        # Tombstone first: while a token may still be cached, the DB row stays.
        # If the tombstone write fails and the row were deleted, the stale token
        # would keep working until its TTL with no connection left to re-check.
        tombstoned: Final = await invalidate_user_provider_credential_cache(
            user_api_key_cache, user_id, credential_name
        )
        if not tombstoned:
            raise HTTPException(
                status_code=503,
                detail={"error": "could not revoke cached connection, retry"},
            )
        prior: Final = await delete_user_provider_credential(prisma_client, user_id, credential_name)
        if prior is not None:
            evict_copilot_user_session(user_id, credential_name, prior.github_host)
        return UserConnectionDeleteResponse(status="disconnected")
    except Exception as e:  # noqa: BLE001  # endpoint boundary: every failure becomes the proxy error contract
        raise handle_exception_on_proxy(e)


def get_chatgpt_oauth_client() -> ChatGPTOAuthClient:
    return new_chatgpt_oauth_client()


def _require_proxy_admin(user_api_key_dict: UserAPIKeyAuth) -> None:
    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only a proxy admin can sign in to ChatGPT for a team or key")


def _chatgpt_login_owner(body: ChatGPTLoginStartRequest) -> tuple[str | None, str | None]:
    owner_team_id: Final = body.owner_team_id or None
    owner_key_hash: Final = body.owner_key_hash or None
    if (owner_team_id is None) == (owner_key_hash is None):
        raise HTTPException(status_code=400, detail="Set exactly one of owner_team_id or owner_key_hash")
    return owner_team_id, owner_key_hash


async def _require_chatgpt_login_owner_exists(
    writer: WriterPinnedClient, owner_team_id: str | None, owner_key_hash: str | None
) -> None:
    from litellm.repositories.team_repository import TeamRepository
    from litellm.repositories.verification_token_repository import VerificationTokenRepository

    if owner_team_id is not None and await TeamRepository(writer).find_by_id(owner_team_id) is None:
        raise HTTPException(status_code=400, detail=f"Team '{owner_team_id}' not found")
    if owner_key_hash is not None and await VerificationTokenRepository(writer).find_by_id(owner_key_hash) is None:
        raise HTTPException(status_code=400, detail="Virtual key not found. Send the key's hashed token (Key ID)")


async def _require_new_chatgpt_login_owner_exists(
    writer: WriterPinnedClient, credential: CredentialItem, previous_owner: tuple[str | None, str | None]
) -> None:
    owner: Final = chatgpt_login_owner(credential)
    if not is_chatgpt_subscription_login(credential) or owner == previous_owner:
        return
    await _require_chatgpt_login_owner_exists(writer, *owner)


def _reject_unowned_chatgpt_login(credential: CredentialItem) -> None:
    if not is_chatgpt_subscription_login(credential) or chatgpt_login_owner(credential) != (None, None):
        return
    raise ProxyException(
        message=(
            "A ChatGPT subscription login needs exactly one owner in credential_info, "
            "either a team id (chatgpt_owner_team_id) or a key hash (chatgpt_owner_key_hash)"
        ),
        type=ProxyErrorTypes.validation_error.value,
        code=status.HTTP_400_BAD_REQUEST,
        param="credential_info",
    )


def _another_providers_credential(credential_name: str) -> ProxyException:
    return ProxyException(
        message=f"Credential '{credential_name}' belongs to another provider. Pick another name.",
        type=ProxyErrorTypes.validation_error.value,
        code=status.HTTP_409_CONFLICT,
        param="credential_name",
    )


async def _reject_non_chatgpt_credential(credentials_repository: CredentialsRepository, credential_name: str) -> None:
    _reject_config_defined_name(credential_name)
    if blocks_chatgpt_login(await credentials_repository.find_by_name(credential_name)):
        raise _another_providers_credential(credential_name)


def _decode_chatgpt_flow_handle(flow_handle: str) -> ChatGPTLoginFlowHandle | None:
    decrypted: Final = decrypt_value_helper(
        value=flow_handle,
        key="chatgpt_login_flow_handle",
        exception_type="debug",
        return_original_value=False,
    )
    if decrypted is None:
        return None
    try:
        return ChatGPTLoginFlowHandle.model_validate_json(decrypted)
    except ValidationError:
        return None


def _chatgpt_upstream_error(error: ChatGPTAuthError) -> HTTPException:
    return HTTPException(status_code=502, detail=error.message)


@router.post(
    "/credentials/{credential_name:path}/chatgpt_login/start",
    dependencies=[Depends(user_api_key_auth)],
    tags=["credential management"],
    response_model=UserConnectionStartResponse,
)
async def start_chatgpt_login(
    request: Request,
    fastapi_response: Response,
    body: ChatGPTLoginStartRequest,
    oauth_client: Annotated[ChatGPTOAuthClient, Depends(get_chatgpt_oauth_client)],
    credential_name: str = Path(..., description="The credential name, percent-decoded"),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI resolves the dependency from the default
) -> UserConnectionStartResponse:
    """Start a ChatGPT device-code sign-in whose login only the given team or virtual key can use. Proxy admin only."""
    from litellm.proxy.proxy_server import prisma_client

    try:
        _require_proxy_admin(user_api_key_dict)
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )
        owner_team_id, owner_key_hash = _chatgpt_login_owner(body)
        display_name: Final = _normalized_display_name(body.display_name)
        await _require_chatgpt_login_owner_exists(WriterPinnedClient(prisma_client.db), owner_team_id, owner_key_hash)
        await _reject_non_chatgpt_credential(
            CredentialsRepository(WriterPinnedClient(prisma_client.db)), credential_name
        )
        try:
            login: Final = await astart_chatgpt_device_login(oauth_client)
        except ChatGPTAuthError as e:
            raise _chatgpt_upstream_error(e) from None
        handle: Final = encrypt_value_helper(
            ChatGPTLoginFlowHandle(
                credential_name=credential_name,
                device_auth_id=login.device_auth_id,
                user_code=login.user_code,
                owner_team_id=owner_team_id,
                owner_key_hash=owner_key_hash,
                display_name=display_name,
                interval=login.interval,
                expires_at=time.time() + DEVICE_CODE_TIMEOUT_SECONDS,
            ).model_dump_json()
        )
        return UserConnectionStartResponse(
            user_code=login.user_code,
            verification_uri=CHATGPT_DEVICE_VERIFY_URL,
            expires_in=DEVICE_CODE_TIMEOUT_SECONDS,
            interval=login.interval,
            flow_handle=handle,
        )
    except Exception as e:  # noqa: BLE001  # endpoint boundary: every failure becomes the proxy error contract
        raise handle_exception_on_proxy(e)


@router.post(
    "/credentials/{credential_name:path}/chatgpt_login/poll",
    dependencies=[Depends(user_api_key_auth)],
    tags=["credential management"],
    response_model=ChatGPTLoginPollResponse,
)
async def poll_chatgpt_login(
    request: Request,
    fastapi_response: Response,
    body: UserConnectionPollRequest,
    oauth_client: Annotated[ChatGPTOAuthClient, Depends(get_chatgpt_oauth_client)],
    credential_name: str = Path(..., description="The credential name, percent-decoded"),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI resolves the dependency from the default
) -> ChatGPTLoginPollResponse:
    """Poll a ChatGPT sign-in once and save the login on the credential when it completes. Proxy admin only."""
    from litellm.proxy.proxy_server import prisma_client

    try:
        _require_proxy_admin(user_api_key_dict)
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )
        handle: Final = _decode_chatgpt_flow_handle(body.flow_handle)
        if handle is None or handle.credential_name != credential_name or handle.expires_at <= time.time():
            raise HTTPException(status_code=400, detail="invalid or expired flow_handle")
        try:
            code: Final = await apoll_chatgpt_device_login(oauth_client, handle.device_auth_id, handle.user_code)
            if code is None:
                return ChatGPTLoginPollResponse(status="pending", interval=handle.interval)
            tokens: Final = await aexchange_chatgpt_authorization_code(oauth_client, code)
        except ChatGPTAuthError as e:
            raise _chatgpt_upstream_error(e) from None
        _reject_config_defined_name(credential_name)
        await _require_chatgpt_login_owner_exists(
            WriterPinnedClient(prisma_client.db), handle.owner_team_id, handle.owner_key_hash
        )
        login_values: Final = chatgpt_login_values(tokens)
        saved: Final = await save_chatgpt_login(
            CredentialsRepository(WriterPinnedClient(prisma_client.db)),
            credential_name=credential_name,
            display_name=handle.display_name,
            login_values=login_values,
            owner=(handle.owner_team_id, handle.owner_key_hash),
            actor=user_api_key_dict.user_id or LITELLM_PROXY_ADMIN_NAME,
        )
        if saved is None:
            raise _another_providers_credential(credential_name)
        return ChatGPTLoginPollResponse(status="connected", account_id=login_values.get("chatgpt_account_id"))
    except Exception as e:  # noqa: BLE001  # endpoint boundary: every failure becomes the proxy error contract
        raise handle_exception_on_proxy(e)


@with_service_target("user_provider_connections")
async def _purge_user_connections_for_credential(credential_name: str) -> None:
    """Drop every user connection under a per-user credential and clear caches.

    Shared cleanup for DELETE (credential removed) and PATCH (renamed or no
    longer per-user)."""
    from litellm.llms.github_copilot.per_user_auth import evict_copilot_user_session
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if prisma_client is None:
        return
    try:
        prior_rows: Final = await list_user_provider_credentials_for_credential(prisma_client, credential_name)
        user_ids: Final = await delete_user_provider_credentials_for_credential(prisma_client, credential_name)
    except Exception:  # noqa: BLE001  # best-effort purge must not break credential deletion
        verbose_proxy_logger.exception(
            "_purge_user_connections_for_credential: failed to drop user connections for %s", credential_name
        )
        return
    github_hosts: Final = {
        row.user_id: decoded.github_host
        for row in prior_rows
        if (decoded := decode_user_provider_credential(row.credential_b64)) is not None
    }
    for user_id in user_ids:
        await invalidate_user_provider_credential_cache(user_api_key_cache, user_id, credential_name)
        if user_id in github_hosts:
            evict_copilot_user_session(user_id, credential_name, github_hosts[user_id])


@router.delete(
    "/credentials/{credential_name:path}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["credential management"],
)
async def delete_credential(
    request: Request,
    fastapi_response: Response,
    credential_name: str = Path(..., description="The credential name, percent-decoded; may contain slashes"),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    [BETA] endpoint. This might change unexpectedly.
    """
    from litellm.proxy.proxy_server import DB_RECONCILE_LOCK, prisma_client

    try:
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )
        _reject_non_admin_wif_fields(
            await named_credential_wif_fields(credential_name, prisma_client), user_api_key_dict
        )
        async with DB_RECONCILE_LOCK:
            deleted: Final = await CredentialsRepository(prisma_client).delete_by_name(credential_name)
            if deleted is None:
                raise _not_found_unless_config_defined(
                    credential_name, "Credential not found. Got credential name: " + credential_name
                )

            ## DELETE FROM LITELLM ##
            litellm.credential_list = [
                cred for cred in litellm.credential_list if cred.credential_name != credential_name
            ]
        await _purge_user_connections_for_credential(credential_name)
        return {"success": True, "message": "Credential deleted successfully"}
    except Exception as e:
        raise handle_exception_on_proxy(e)


def update_db_credential(
    db_credential: CredentialItem,
    updated_patch: CredentialItem,
    new_encryption_key: str | None = None,
) -> CredentialItem:
    """
    Update a credential in the DB.
    """
    merged_credential: Final = CredentialItem(
        credential_name=db_credential.credential_name,
        display_name=updated_patch.display_name,
        credential_info=db_credential.credential_info,
        credential_values=db_credential.credential_values,
    )

    encrypted_credential: Final = CredentialHelperUtils.encrypt_credential_values(
        updated_patch,
        new_encryption_key,
    )
    # update litellm params
    if encrypted_credential.credential_values:
        # Encrypt any sensitive values
        merged_credential.credential_values.update(_without_null_values(encrypted_credential.credential_values))

    for key in updated_patch.credential_values_to_delete or ():
        merged_credential.credential_values.pop(key, None)

    # update model info
    if encrypted_credential.credential_info:
        """Update credential info"""
        merged_credential.credential_info.update(encrypted_credential.credential_info)

    return merged_credential


def _as_fields(value: object) -> Mapping[str, object] | None:
    try:
        return _CREDENTIAL_DICT_ADAPTER.validate_python(value, strict=True)
    except ValidationError:
        return None


def _kept_value(key: str, value: object, stored: Mapping[str, object], depth: int) -> tuple[str, object] | None:
    if not has_sensitive_keyword(key):
        return key, value
    fields: Final = _as_fields(value)
    if fields is not None and depth < _MASKED_READ_BACK_DEPTH:
        return key, _without_masked_read_backs(fields, _as_fields(stored.get(key)) or _NO_FIELDS, depth + 1)
    if not is_masked_value(value, _MASK_UNMASKED_LENGTH, _MASK_ASTERISKS):
        return key, value
    if key in stored:
        return key, stored[key]
    return None


def _without_masked_read_backs(
    requested: Mapping[str, object], stored: Mapping[str, object], depth: int = 0
) -> Mapping[str, object]:
    kept: Final = (_kept_value(key, value, stored, depth) for key, value in requested.items())
    return _CREDENTIAL_DICT_ADAPTER.validate_python(
        MappingProxyType(dict(entry for entry in kept if entry is not None))
    )


def _stored_objects(stored_values: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({key: value for key, value in stored_values.items() if _as_fields(value) is not None})


@router.patch(
    "/credentials/{credential_name:path}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["credential management"],
)
async def update_credential(
    request: Request,
    fastapi_response: Response,
    credential: UpdateCredentialItem,
    credential_name: str = Path(..., description="The credential name, percent-decoded; may contain slashes"),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    llm_router: Annotated[litellm.Router | None, Depends(get_llm_router)] = None,
):
    """
    [BETA] endpoint. This might change unexpectedly.
    """
    from litellm.llms.github_copilot.app_auth import blank_app_fields
    from litellm.proxy.proxy_server import DB_RECONCILE_LOCK, prisma_client

    try:
        if credential.credential_name and credential.credential_name != credential_name:
            raise ProxyException(
                message="credential_name is immutable. Set display_name to change how the credential is labeled.",
                type=ProxyErrorTypes.validation_error.value,
                code=status.HTTP_400_BAD_REQUEST,
                param="credential_name",
            )
        requested_display_name: Final = _normalized_display_name(credential.display_name)
        _reject_overlapping_credential_values(credential)
        requested_values: Final = _CREDENTIAL_DICT_ADAPTER.validate_python(
            _resolve_deployment_credentials(llm_router, credential.model_id)
            if credential.model_id
            else credential.credential_values or {}
        )
        _reject_non_admin_wif_fields(_incoming_wif_fields(requested_values, credential), user_api_key_dict)
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )
        credentials_repository: Final = CredentialsRepository(WriterPinnedClient(prisma_client.db))
        async with DB_RECONCILE_LOCK:
            db_credential: Final = await credentials_repository.find_by_name(credential_name)
            if db_credential is None:
                raise _not_found_unless_config_defined(credential_name, "Credential not found in DB.")
            stored_owner: Final = chatgpt_login_owner(db_credential)
            _reject_non_admin_wif_fields(_stored_wif_fields(db_credential), user_api_key_dict)
            decrypted_stored_credential: Final = decrypted_credential(db_credential)
            decrypted_values: Final = _CREDENTIAL_DICT_ADAPTER.validate_python(
                decrypted_stored_credential.credential_values
            )
            unmasked_values: Final = _without_masked_read_backs(requested_values, _stored_objects(decrypted_values))
            _reject_non_admin_environment_references(decrypted_values, user_api_key_dict)
            _reject_non_admin_environment_references(unmasked_values, user_api_key_dict)
            cleared_app_fields: Final = blank_app_fields(unmasked_values)
            incoming_values: Final = _without_keys(unmasked_values, cleared_app_fields)
            patch: Final = CredentialItem(
                credential_name=credential_name,
                display_name=(
                    requested_display_name
                    if "display_name" in credential.model_fields_set
                    else db_credential.display_name
                ),
                credential_info=_CREDENTIAL_DICT_ADAPTER.validate_python(credential.credential_info),
                credential_values=_CREDENTIAL_DICT_ADAPTER.validate_python(incoming_values),
                credential_values_to_delete=(*(credential.credential_values_to_delete or ()), *cleared_app_fields),
            )
            stored_info: Final = _CREDENTIAL_DICT_ADAPTER.validate_python(
                db_credential.credential_info  # pyright: ignore[reportUnknownMemberType]  # untyped credential field
            )
            patch_info: Final = _CREDENTIAL_DICT_ADAPTER.validate_python(
                patch.credential_info  # pyright: ignore[reportUnknownMemberType]  # untyped credential field
            )
            effective_info: Final = {**stored_info, **patch_info}
            normalized_patch: Final = (
                patch.model_copy(
                    update={"credential_values": _normalized_github_copilot_values(incoming_values, effective_info)}
                )
                if incoming_values.get(GITHUB_COPILOT_HOST_KEY) is not None
                else patch
            )
            merged_credential: Final = update_db_credential(db_credential, normalized_patch)
            _reject_unowned_chatgpt_login(merged_credential)
            await _require_new_chatgpt_login_owner_exists(
                WriterPinnedClient(prisma_client.db), merged_credential, stored_owner
            )
            _validate_github_app_values(
                _CREDENTIAL_DICT_ADAPTER.validate_python(decrypted_credential(merged_credential).credential_values)
            )
            credential_object_jsonified: Final = cast(  # cast-ok: deep-copies a model_dump, so keys are str
                "dict[str, object]", jsonify_object(merged_credential.model_dump(exclude_none=True))
            )
            await credentials_repository.update_by_name(
                credential_name,
                data={
                    **credential_object_jsonified,
                    "display_name": merged_credential.display_name,
                    "updated_by": user_api_key_dict.user_id,
                },
            )
            # Sync in-memory credential_list (skip if not in memory - e.g., proxy restarted)
            await _sync_in_memory_credential(normalized_patch, credential_name)

        from litellm.llms.github_copilot.github_host import normalized_github_host

        new_decrypted_values: Final = _CREDENTIAL_DICT_ADAPTER.validate_python(
            decrypted_credential(merged_credential).credential_values
        )
        still_per_user: Final = (
            new_decrypted_values.get(GITHUB_COPILOT_AUTH_TYPE_KEY) == GITHUB_COPILOT_PER_USER_AUTH_TYPE
        )
        old_host: Final = normalized_github_host(decrypted_values.get(GITHUB_COPILOT_HOST_KEY))
        new_host: Final = normalized_github_host(new_decrypted_values.get(GITHUB_COPILOT_HOST_KEY))
        host_changed: Final = old_host is None or old_host != new_host
        was_claude: Final = _is_claude_code_connection(decrypted_stored_credential)
        same_claude_mode: Final = was_claude and _is_claude_code_connection(decrypted_credential(merged_credential))
        same_copilot_host: Final = still_per_user and not host_changed and not was_claude
        if not same_claude_mode and not same_copilot_host:
            await _purge_user_connections_for_credential(credential_name)

        return {"success": True, "message": "Credential updated successfully"}
    except Exception as e:
        raise handle_exception_on_proxy(e)
