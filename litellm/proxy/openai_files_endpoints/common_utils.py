import asyncio
import base64
import fnmatch
import functools
import hashlib
import itertools
import logging
import mimetypes
import re
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import IntEnum
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    Optional,
    Protocol,
    TypeAlias,
    cast,  # noqa: TID251  # prisma types Json columns as fields.Json but de-serializes them to plain python on read
    get_args,
    runtime_checkable,
)
from urllib.parse import unquote, urlparse

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.batches.batch_utils import RecordedBatchCost
from litellm.constants import MAX_FILE_LIST_LIMIT, MODEL_INFO_CACHE_SIZE, UNPOLLED_BATCH_STATUSES
from litellm.cost.shared.guardrail_cost import guardrail_share_of_spend
from litellm.litellm_core_utils import file_id_codec
from litellm.litellm_core_utils.batch_utils import BATCH_COST_REQUEST_ID_SUFFIX, batch_cost_is_final
from litellm.litellm_core_utils.clientside_credential_handler import is_blank_credential
from litellm.litellm_core_utils.cloud_storage_security import REQUEST_S3_BUCKET_PARAMS
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    attribute_or_none,
    iter_items,
    require_attributes,
    subscript,
)
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.base_llm.managed_resources.utils import is_base64_encoded_unified_id
from litellm.llms.gemini.files.utils import gemini_file_id
from litellm.llms.openai.common_utils import resolve_openai_compatible_api_base
from litellm.llms.vertex_ai.common_utils import GEMINI_FILES_API_V1_URI_PREFIX
from litellm.proxy._types import ProxyException
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.spend_tracking.customer_cost_margin import customer_margin_share_of_spend
from litellm.repositories.managed_file_repository import ManagedFileRepository
from litellm.repositories.spend_logs_repository import SpendLogsRepository
from litellm.repositories.table_repositories import (
    ManagedObjectRepository,
)
from litellm.router_api import RoutingContext
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import OpenAIFilesPurpose
from litellm.types.utils import CallTypes, SpecialEnums

if TYPE_CHECKING:
    from fastapi import Request
    from opentelemetry.trace import Span
    from prisma.models import LiteLLM_ManagedObjectTable, LiteLLM_SpendLogs

    from litellm.litellm_core_utils.model_cost_table import ModelCostVersion
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import PrismaClient
    from litellm.router import Router
    from litellm.router_api import RouterRegistry
    from litellm.types.utils import LiteLLMBatch


FILE_LIST_CONTINUATION_CHUNK_SIZE: Final = 500

BATCH_CREATE_HIDDEN_PARAM: Final = "batch_create"
BATCH_CREATE_PROVIDER_HIDDEN_PARAM: Final = "batch_create_provider"
BATCH_CREATE_MODEL_HIDDEN_PARAM: Final = "batch_create_model"
LITELLM_EXECUTED_BATCH_ID_PREFIX: Final = "litellm_batch_"
EXPLICIT_CREDENTIAL_KEYS: Final = frozenset({"api_key", "api_base", "litellm_credential_name"})


def validate_file_list_limit(limit: int | None) -> None:
    """Reject a ``limit`` outside the range OpenAI documents for GET /v1/files."""
    if limit is None or 1 <= limit <= MAX_FILE_LIST_LIMIT:
        return
    bound, expected, openai_code = (
        ("below minimum", ">= 1", "integer_below_min_value")
        if limit < 1
        else ("above maximum", f"<= {MAX_FILE_LIST_LIMIT}", "integer_above_max_value")
    )
    raise ProxyException(
        message=f"Invalid 'limit': integer {bound} value. Expected a value {expected}, but got {limit} instead.",
        type="invalid_request_error",
        param="limit",
        code=400,
        openai_code=openai_code,
    )


def validate_file_list_purpose(purpose: str | None) -> None:
    """Reject a ``purpose`` filter no upload to this proxy could have stored.

    An unknown purpose matches no file, so filtering on it would report an
    empty page for what is really a bad request. Rejecting it keeps a managed
    listing consistent with the upload route, which refuses the same values
    against this same set. The provider-backed listings do not: they pass
    ``purpose`` upstream, so a purpose OpenAI accepts before it is added here
    is rejected on the managed path while still working on those.
    """
    valid_purposes: Final = get_args(OpenAIFilesPurpose)
    if purpose is None or purpose in valid_purposes:
        return
    raise ProxyException(
        message=f"Invalid purpose: {purpose}. Must be one of: {valid_purposes}",
        type="invalid_request_error",
        param="purpose",
        code=400,
    )


@runtime_checkable
class ManagedResourceAccessChecker(Protocol):
    async def can_user_call_unified_file_id(
        self,
        unified_file_id: str,
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> bool: ...

    async def can_user_call_unified_object_id(
        self,
        unified_object_id: str,
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> bool: ...


@dataclass(frozen=True, slots=True)
class TeamProviderDeployment:
    deployment_id: str
    public_model_name: str
    credentials: Mapping[str, object]


@runtime_checkable
class ManagedFileIdResolver(Protocol):
    async def get_unified_file_ids_for_provider_file_ids(
        self,
        provider_file_ids: Sequence[str],
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> Mapping[str, str]: ...


@runtime_checkable
class ManagedBatchOutputFileWriter(Protocol):
    def get_unified_output_file_id(
        self,
        output_file_id: str,
        model_id: str,
        model_name: str | None = None,
    ) -> str: ...

    async def store_batch_output_file(
        self,
        *,
        unified_file_id: str,
        provider_file_id: str,
        model_id: str | None,
        model_name: str | None = None,
        owner: "UserAPIKeyAuth",
        litellm_parent_otel_span: "Span | None",
        size_bytes: int | None = None,
        fetch_provider_details: bool = True,
    ) -> None:
        """Register file metadata, optionally fetching provider details."""
        ...


@runtime_checkable
class ManagedFileModelMappingReader(Protocol):
    async def get_model_file_id_mapping(
        self,
        file_ids: Sequence[str],
        litellm_parent_otel_span: "Span | None",
    ) -> Mapping[str, Mapping[str, str]]: ...


@runtime_checkable
class ManagedProviderFileRegistrar(Protocol):
    async def register_provider_file(
        self,
        *,
        provider_file_id: str,
        content_type: str,
        deployment: TeamProviderDeployment,
        owner: "UserAPIKeyAuth",
        llm_router: "Router | None",
    ) -> str | None: ...


async def managed_file_copy_on_deployment(
    file_id: str,
    deployment: TeamProviderDeployment | None,
    managed_files_obj: object | None,
    litellm_parent_otel_span: "Span | None",
) -> str | None:
    if deployment is None or not isinstance(managed_files_obj, ManagedFileModelMappingReader):
        return None
    mappings: Final = await managed_files_obj.get_model_file_id_mapping((file_id,), litellm_parent_otel_span)
    model_mappings: Final = mappings.get(file_id)
    return None if model_mappings is None else model_mappings.get(deployment.deployment_id)


def provider_file_id_from_managed_id(managed_file_id: str) -> str:
    decoded_id: Final = is_base64_encoded_unified_id(managed_file_id)
    if not decoded_id:
        return managed_file_id

    match: Final = re.search(r"(?:^|;)llm_output_file_id,([^;]+)", decoded_id)
    return match.group(1).strip() if match else managed_file_id


async def _unified_file_ids_or_empty_on_db_failure(
    managed_files_obj: ManagedFileIdResolver,
    provider_file_ids: Sequence[str],
    user_api_key_dict: "UserAPIKeyAuth",
) -> Mapping[str, str]:
    try:
        return await managed_files_obj.get_unified_file_ids_for_provider_file_ids(
            provider_file_ids=provider_file_ids,
            user_api_key_dict=user_api_key_dict,
        )
    except Exception as e:
        if not PrismaDBExceptionHandler.is_database_infrastructure_error(e):
            raise
        verbose_proxy_logger.warning("Managed file id lookup failed, keeping provider file ids: %s", e)
        return MappingProxyType({})


async def managed_file_ids_for_provider_file_ids(
    provider_file_ids: Sequence[str],
    managed_files_obj: object | None,
    user_api_key_dict: "UserAPIKeyAuth",
) -> Mapping[str, str]:
    if not provider_file_ids or not isinstance(managed_files_obj, ManagedFileIdResolver):
        return MappingProxyType({})
    id_map: Final = await _unified_file_ids_or_empty_on_db_failure(
        managed_files_obj, tuple(dict.fromkeys(provider_file_ids)), user_api_key_dict
    )
    return MappingProxyType(
        {
            provider_file_id: managed_file_id
            for provider_file_id, managed_file_id in id_map.items()
            if provider_file_id_from_managed_id(managed_file_id) == provider_file_id
        }
    )


convert_b64_uid_to_unified_uid: Final = file_id_codec.convert_b64_uid_to_unified_uid
decode_model_from_file_id: Final = file_id_codec.decode_model_from_file_id
get_original_file_id: Final = file_id_codec.get_original_file_id
is_base64_encoded_unified_file_id: Final = file_id_codec.is_base64_encoded_unified_file_id
is_model_embedded_id: Final = file_id_codec.is_model_embedded_id
_is_base64_encoded_unified_file_id: Final = is_base64_encoded_unified_file_id


def resolve_managed_output_file_model_name(
    unified_input_file_id: str | None, fallback_model_name: str | None
) -> str | None:
    if not unified_input_file_id:
        return fallback_model_name
    target_model_names: Final = get_models_from_unified_file_id(convert_b64_uid_to_unified_uid(unified_input_file_id))
    if target_model_names:
        return ",".join(target_model_names)
    return fallback_model_name


def get_models_from_unified_file_id(unified_file_id: str) -> list[str]:
    """
    Extract model names from unified file ID.

    Example:
    unified_file_id = "litellm_proxy:application/octet-stream;unified_id,c4843482-b176-4901-8292-7523fd0f2c6e;target_model_names,gpt-4o-mini,gemini-2.0-flash"
    returns: ["gpt-4o-mini", "gemini-2.0-flash"]
    """
    try:
        # Ensure unified_file_id is a string and not a mock object
        if not isinstance(unified_file_id, str):
            return []
        match: Final = re.search(r"target_model_names,([^;]+)", unified_file_id)
        if match:
            # Split on comma and strip whitespace from each model name
            return [model.strip() for model in match.group(1).split(",")]
        return []
    except Exception:
        return []


def get_model_id_from_unified_batch_id(file_id: str) -> str | None:
    """
    Get the model_id from the file_id

    Expected format: litellm_proxy;model_id:{};llm_batch_id:{};llm_output_file_id:{}
    """
    ## use regex to get the model_id from the file_id
    try:
        # Ensure file_id is a string and not a mock object
        if not isinstance(file_id, str):
            return None
        return file_id.split("model_id:")[1].split(";")[0]
    except Exception:
        return None


def get_batch_id_from_unified_batch_id(file_id: str) -> str:
    ## use regex to get the batch_id from the file_id
    # Ensure file_id is a string and not a mock object
    if not isinstance(file_id, str):
        return ""
    if "llm_batch_id" in file_id:
        batch_id = file_id.split("llm_batch_id:", 1)[1]
    else:
        batch_id = file_id.split("generic_response_id:", 1)[1]
    return re.split(r"[;,]", batch_id, maxsplit=1)[0]


def is_litellm_executed_batch(decoded_unified_batch_id: str) -> bool:
    _, marker, batch_id = decoded_unified_batch_id.partition("llm_batch_id:")
    return bool(marker) and batch_id.startswith(LITELLM_EXECUTED_BATCH_ID_PREFIX)


class _FileIdLike(Protocol):
    def startswith(self, prefix: str, /) -> object: ...


def encode_file_id_with_model(
    file_id: str | _FileIdLike, model: str, id_type: Literal["file", "batch"] = "file"
) -> str:
    """
    Encode a file/batch ID with model routing information.

    Format: <prefix><base64(litellm:<original_id>;model,<model_name>)>
    The result preserves the original prefix (file-, batch_, etc.) for OpenAI compliance.

    Args:
        file_id: Original file/batch ID from the provider (e.g., "file-abc123", "batch_xyz")
        model: Model name from model_list (e.g., "gpt-4o-litellm")
        id_type: Type of ID being encoded. Used to determine the correct prefix when
                 the raw ID lacks a recognizable prefix (e.g., Vertex AI numeric IDs).
                 Defaults to "file" for backward compatibility.

    Returns:
        Encoded ID starting with appropriate prefix and containing routing information

    Examples:
        encode_file_id_with_model("file-abc123", "gpt-4o-litellm")
        -> "file-bGl0ZWxsbTpmaWxlLWFiYzEyMzttb2RlbCxncHQtNG8taWZvb2Q"

        encode_file_id_with_model("batch_abc123", "gpt-4o-test")
        -> "batch_bGl0ZWxsbTpiYXRjaF9hYmMxMjM7bW9kZWwsZ3B0LTRvLXRlc3Q"

        encode_file_id_with_model("3814889423749775360", "gemini-2.5-pro", id_type="batch")
        -> "batch_bGl0ZWxsbTozODE0ODg5NDIzNzQ5Nzc1MzYwO21vZGVsLGdlbWluaS0yLjUtcHJv"
    """
    encoded_str: Final = f"litellm:{file_id};model,{model}"
    encoded_bytes: Final = base64.urlsafe_b64encode(encoded_str.encode())
    encoded_b64: Final = encoded_bytes.decode().rstrip("=")

    # Detect the prefix from the original ID (file-, batch_, etc.)
    # For provider-specific IDs without a recognizable prefix (e.g., Vertex AI
    # numeric batch IDs), fall back to id_type to determine the correct prefix.
    if file_id.startswith("batch_"):
        prefix = "batch_"
    elif file_id.startswith("file-"):
        prefix = "file-"
    else:
        prefix = "batch_" if id_type == "batch" else "file-"

    return f"{prefix}{encoded_b64}"


def encode_batch_response_ids(response, model: str) -> None:
    """Encode all IDs in a batch response with model routing info (in-place)."""
    if not response or not hasattr(response, "id") or not response.id:
        return
    response.id = encode_file_id_with_model(file_id=response.id, model=model, id_type="batch")
    for attr in ("output_file_id", "error_file_id", "input_file_id"):
        if hasattr(response, attr) and getattr(response, attr):
            setattr(
                response,
                attr,
                encode_file_id_with_model(
                    file_id=require_attributes(attribute_or_none(response, attr), _FileIdLike, "startswith"),
                    model=model,
                ),
            )


def provider_upload_model_id(custom_llm_provider: str) -> str:
    return f"_provider_upload_{custom_llm_provider}"


_GEMINI_FILES_HOST: Final = "generativelanguage.googleapis.com"


def canonical_provider_file_id(file_id: str) -> str:
    """The one spelling of a provider file id that ownership rows store and look up, so ``files/abc``,
    ``files%2Fabc``, ``abc/`` and the Gemini file URL all resolve to the bare ``abc``. Every other URL or URI
    (``s3://``, ``gs://``, a storage blob URL) is returned unchanged, so an upload whose name happens to contain
    ``files/<id>`` never indexes someone else's ``<id>``."""
    decoded: Final = unquote(file_id).strip()
    is_url: Final = "://" in decoded
    if is_url and urlparse(decoded).hostname != _GEMINI_FILES_HOST:
        return file_id
    path: Final = urlparse(decoded).path if is_url else decoded
    files_index: Final = path.find("files/")
    bare: Final = (path[files_index:] if files_index != -1 else path).strip("/").removeprefix("files/").strip("/")
    return bare or decoded


_GEMINI_FILES_URL: Final = "https://generativelanguage.googleapis.com/v1beta/files/"


def _gemini_files_tail(file_id: str) -> str:
    return gemini_file_id(file_id) if file_id.startswith(("http://", "https://")) or "files/" in file_id else ""


def _iter_stored_forms(bare_ids: Sequence[str]) -> Iterator[str]:
    for bare_id in bare_ids:
        yield bare_id
        yield f"files/{bare_id}"
        yield f"{_GEMINI_FILES_URL}{bare_id}"
        yield f"{GEMINI_FILES_API_V1_URI_PREFIX}{bare_id}"


def provider_file_id_spellings(file_id: str) -> tuple[str, ...]:
    """Every spelling an ownership row may hold for ``file_id``: as sent, unwrapped from a model-encoded id and
    canonicalized, reduced the way Gemini reduces it, plus the ``files/`` and Gemini URL forms that upload rows
    stored before ids were canonicalized."""
    original: Final = get_original_file_id(file_id)
    reductions: Final = (
        canonical_provider_file_id(original),
        _gemini_files_tail(unquote(original)),
        _gemini_files_tail(original),
    )
    bare_ids: Final = tuple(dict.fromkeys(bare for bare in reductions if bare))
    return tuple(dict.fromkeys((file_id, *_iter_stored_forms(bare_ids))))


# ============================================================================
#                    MODEL-BASED CREDENTIAL ROUTING HELPERS
# ============================================================================


def extract_model_from_sources(
    file_id: str,
    request: "Request",  # FastAPI Request object
    data: dict | None = None,
) -> tuple[str | None, str | None]:
    """
    Extract model information from multiple sources in priority order:
    1. Embedded in file_id (highest priority)
    2. Request headers (x-litellm-model)
    3. Query parameters (?model=)
    4. Request body/data dict

    Args:
        file_id: File ID that may contain embedded model info
        request: FastAPI request object
        data: Optional request data dictionary

    Returns:
        Tuple of (model_from_id, model_from_param)
        - model_from_id: Model decoded from file ID (if embedded)
        - model_from_param: Model from header/query/body
    """
    if data is None:
        data = {}

    # Check if file_id has embedded model info
    model_from_id: Final = decode_model_from_file_id(file_id)

    # Check other sources for model parameter
    model_from_param = data.get("model") or request.query_params.get("model") or request.headers.get("x-litellm-model")

    return model_from_id, model_from_param


def get_credentials_for_model(
    llm_router: Optional["Router"],  # Router instance
    model_id: str,
    operation_context: str = "file operation",
):
    """
    Retrieve API credentials for a model from the LLM Router.

    Does not check whether the caller may use ``model_id``; use
    ``get_authorized_credentials_for_model`` for anything driven by a caller-supplied
    model name (request body, header, query param, or a model-encoded resource id).

    Args:
        llm_router: LiteLLM Router instance
        model_id: Model name or deployment ID
        operation_context: Description for error messages (e.g., "file upload", "batch creation")

    Returns:
        Dictionary with credentials (api_key, api_base, custom_llm_provider, etc.)

    Raises:
        HTTPException: If router not initialized or model not found
    """
    from fastapi import HTTPException

    from litellm.proxy.route_llm_request import ProxyModelNotFoundError

    if llm_router is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Router not initialized. Cannot use model-based routing."},
        )

    credentials: Final = llm_router.registry().credentials(model_id, form="with_provider")

    if credentials is None:
        raise ProxyModelNotFoundError(
            route=operation_context, model_name=model_id, retryable_with_model_read_through=False
        )

    return credentials


async def authorize_model_for_key(
    model_id: str,
    llm_router: Optional["Router"],
    user_api_key_dict: "UserAPIKeyAuth",
) -> None:
    """
    Enforce the caller's model grants on a model name the auth layer never saw.

    The files and batches routes carry their model in a header, query param, or a
    model-encoded resource id rather than the request body, so ``user_api_key_auth``
    cannot check it. Run the same key, team (incl. team-member and access-group
    fallbacks), org and project allowlist checks a chat request would get, so a
    restricted key cannot borrow another deployment's server-side credentials.

    Raises:
        ProxyException (403): the caller is not allowed to use ``model_id``
    """
    from litellm.proxy.auth.auth_checks import can_key_call_resolved_model

    await can_key_call_resolved_model(
        model=model_id,
        llm_model_list=None,
        valid_token=user_api_key_dict,
        llm_router=llm_router,
    )


async def team_deployment_the_caller_may_use(
    llm_router: Optional["Router"],
    user_api_key_dict: "UserAPIKeyAuth",
    custom_llm_provider: str,
) -> TeamProviderDeployment | None:
    if llm_router is None:
        return None
    return await _first_team_deployment_the_caller_may_use(
        _team_provider_deployments(llm_router, user_api_key_dict, custom_llm_provider),
        custom_llm_provider,
        llm_router,
        user_api_key_dict,
    )


async def model_less_team_deployment(
    llm_router: Optional["Router"],
    user_api_key_dict: "UserAPIKeyAuth",
    custom_llm_provider: str,
) -> TeamProviderDeployment | None:
    """
    The team's own deployment for a provider-scoped call that names no model.

    A key without its own model allowlist gets the team's first deployment for
    the provider, and a restricted key the first one whose model it reaches the
    deployment by passes the key, team, org and project checks a chat request
    would get.
    """
    if llm_router is None:
        return None
    return await _model_less_pick(
        _team_provider_deployments(llm_router, user_api_key_dict, custom_llm_provider),
        custom_llm_provider,
        llm_router,
        user_api_key_dict,
    )


async def model_less_provider_credentials(
    llm_router: Optional["Router"],
    user_api_key_dict: "UserAPIKeyAuth",
    custom_llm_provider: str,
) -> Mapping[str, object] | None:
    """
    Upstream credentials for a provider-scoped call that names no model
    (e.g. GET /v1/files).

    The team's own deployments for the provider win, picked the way
    ``model_less_team_deployment`` picks them, so a restricted key none of them
    passes gets None rather than another deployment's key. Without a team
    deployment for the provider, any deployment the caller is granted for it
    answers. None means the caller falls back to environment credentials.
    """
    if llm_router is None:
        return None
    team_deployments: Final = _team_provider_deployments(llm_router, user_api_key_dict, custom_llm_provider)
    if not team_deployments:
        return _accessible_provider_credentials(llm_router, user_api_key_dict, custom_llm_provider)
    team_deployment: Final = await _model_less_pick(
        team_deployments, custom_llm_provider, llm_router, user_api_key_dict
    )
    return None if team_deployment is None else team_deployment.credentials


_A_MODEL_NO_LIST_NAMES: Final = "~~~~"


async def caller_has_a_model_limit(llm_router: Optional["Router"], user_api_key_dict: "UserAPIKeyAuth") -> bool:
    from litellm.proxy.auth.user_api_key_auth import is_model_allowed_for_key

    return not await is_model_allowed_for_key(_A_MODEL_NO_LIST_NAMES, user_api_key_dict, llm_router)


def _aliases_of(llm_router: "Router", user_api_key_dict: "UserAPIKeyAuth") -> Mapping[str, str]:
    from litellm.proxy.auth.auth_checks import key_model_aliases_for_auth_check

    router_aliases: Final = {
        alias: target if isinstance(target, str) else target["model"]
        for alias, target in llm_router.registry().aliases().items()
    }
    return MappingProxyType(
        {
            **router_aliases,
            **(user_api_key_dict.team_model_aliases or {}),
            **(key_model_aliases_for_auth_check(user_api_key_dict) or {}),
        }
    )


def _expanded(llm_router: "Router", team_id: str | None, models: Sequence[str]) -> tuple[str, ...]:
    from litellm.proxy._types import SpecialModelNames
    from litellm.proxy.auth.model_checks import get_team_models

    if not models or frozenset(models) & {SpecialModelNames.all_proxy_models.value, "*"}:
        return ()
    registry: Final = llm_router.registry()
    return tuple(
        get_team_models(
            team_models=list(models),
            proxy_model_list=registry.names(team_id=team_id),
            model_access_groups=registry.access_groups(),
            include_model_access_groups=True,
        )
    )


async def _personal_key_owner_models(user_api_key_dict: "UserAPIKeyAuth") -> tuple[str, ...]:
    from litellm.proxy.auth.auth_checks import get_user_object
    from litellm.proxy.auth.resolvers.grants import RestrictedModelGrant, read_user_model_grant
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    if user_api_key_dict.team_id is not None or user_api_key_dict.user_id is None:
        return ()
    try:
        owner: Final = await get_user_object(
            user_id=user_api_key_dict.user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            parent_otel_span=user_api_key_dict.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
        )
    except Exception:  # noqa: BLE001  # an unreadable owner only skips the narrowing, the full check still runs
        return ()
    grant: Final = read_user_model_grant(owner)
    return grant.models if isinstance(grant, RestrictedModelGrant) else ()


async def _key_access_group_models(user_api_key_dict: "UserAPIKeyAuth") -> tuple[str, ...]:
    from litellm.proxy.auth.auth_checks import get_access_group_tables
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    groups: Final = await get_access_group_tables(
        user_api_key_dict.access_group_ids or (), prisma_client, user_api_key_cache, proxy_logging_obj
    )
    return tuple(itertools.chain.from_iterable(group.access_model_names for group in groups))


async def _team_access_group_models(user_api_key_dict: "UserAPIKeyAuth") -> tuple[str, ...]:
    from litellm.proxy.auth.auth_checks import get_access_group_tables, get_team_object
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    if user_api_key_dict.team_id is None:
        return ()
    try:
        team: Final = await get_team_object(
            team_id=user_api_key_dict.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    except Exception:  # noqa: BLE001  # an unreadable team adds no grant, the full check still runs on what is left
        return ()
    groups: Final = await get_access_group_tables(
        team.access_group_ids or (), prisma_client, user_api_key_cache, proxy_logging_obj
    )
    return tuple(itertools.chain.from_iterable(group.access_model_names for group in groups))


async def _agent_ceiling_models(user_api_key_dict: "UserAPIKeyAuth") -> tuple[str, ...] | None:
    from litellm.proxy.agent_endpoints.auth.agent_access_groups import resolve_agent_access_group_ceiling

    if not user_api_key_dict.agent_id:
        return None
    try:
        ceiling: Final = await resolve_agent_access_group_ceiling(user_api_key_dict.agent_id)
    except Exception:  # noqa: BLE001  # an unreadable ceiling only skips the narrowing, the full check still runs
        return None
    return None if ceiling is None else tuple(ceiling.models)


async def _team_member_models(user_api_key_dict: "UserAPIKeyAuth") -> tuple[str, ...]:
    from litellm.proxy.auth.auth_checks import get_team_membership
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    if user_api_key_dict.team_id is None or user_api_key_dict.user_id is None:
        return ()
    try:
        membership: Final = await get_team_membership(
            user_id=user_api_key_dict.user_id,
            team_id=user_api_key_dict.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    except Exception:  # noqa: BLE001  # an unreadable membership only skips the narrowing, the full check still runs
        return ()
    budget: Final = None if membership is None else membership.litellm_budget_table
    return tuple(budget.allowed_models) if budget is not None and budget.allowed_models else ()


async def _personal_key_teams_models(
    llm_router: "Router", user_api_key_dict: "UserAPIKeyAuth"
) -> tuple[str, ...] | None:
    from litellm.proxy._types import UI_TEAM_ID
    from litellm.proxy.auth.auth_checks import get_team_object, get_user_object, personal_key_team_model_access_applies
    from litellm.proxy.auth.resolvers.grants import RestrictedModelGrant, UnrestrictedModelGrant, read_user_model_grant
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    if not personal_key_team_model_access_applies(user_api_key_dict) or user_api_key_dict.user_id is None:
        return None
    try:
        owner: Final = await get_user_object(
            user_id=user_api_key_dict.user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            proxy_logging_obj=proxy_logging_obj,
        )
        teams: Final = await asyncio.gather(
            *(
                get_team_object(
                    team_id=team_id,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    proxy_logging_obj=proxy_logging_obj,
                )
                for team_id in dict.fromkeys(owner.teams if owner is not None else ())
            )
        )
    except Exception:  # noqa: BLE001  # an unreadable owner or team only skips the narrowing, the full check still runs
        return None
    team_lists: Final = tuple(_expanded(llm_router, team.team_id, tuple(team.models)) for team in teams)
    on_the_dashboard: Final = user_api_key_dict.dashboard_session_origin is not None or (
        user_api_key_dict.team_id == UI_TEAM_ID
    )
    owner_grant: Final = read_user_model_grant(owner) if on_the_dashboard else None
    owner_list: Final = (
        _expanded(llm_router, None, owner_grant.models) if isinstance(owner_grant, RestrictedModelGrant) else ()
    )
    grants_every_model: Final = (
        any(not team_list for team_list in team_lists)
        or isinstance(owner_grant, UnrestrictedModelGrant)
        or (isinstance(owner_grant, RestrictedModelGrant) and not owner_list)
    )
    return None if grants_every_model else tuple(itertools.chain(*team_lists, owner_list))


async def _list_the_caller_is_held_to(
    llm_router: "Router", user_api_key_dict: "UserAPIKeyAuth"
) -> tuple[str, ...] | None:
    from litellm.proxy._types import UI_TEAM_ID

    if user_api_key_dict.dashboard_session_origin is not None or user_api_key_dict.team_id == UI_TEAM_ID:
        return await _personal_key_teams_models(llm_router, user_api_key_dict)
    agent_models: Final = await _agent_ceiling_models(user_api_key_dict)
    if agent_models is not None:
        return _expanded(llm_router, user_api_key_dict.team_id, agent_models) or (None if agent_models else ())
    held: Final = (
        _key_model_allowlist(llm_router, user_api_key_dict)
        or _expanded(llm_router, user_api_key_dict.team_id, tuple(user_api_key_dict.team_models or ()))
        or _expanded(llm_router, None, await _personal_key_owner_models(user_api_key_dict))
        or _expanded(llm_router, user_api_key_dict.team_id, await _project_models(user_api_key_dict))
        or _expanded(llm_router, user_api_key_dict.team_id, await _team_member_models(user_api_key_dict))
    )
    if not held:
        return await _personal_key_teams_models(llm_router, user_api_key_dict)
    granted_by_groups: Final = (
        *await _key_access_group_models(user_api_key_dict),
        *await _team_access_group_models(user_api_key_dict),
    )
    expanded_group_grants: Final = _expanded(llm_router, user_api_key_dict.team_id, granted_by_groups)
    if granted_by_groups and not expanded_group_grants:
        return None
    return (*held, *expanded_group_grants)


class _DeploymentParams(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    model: str = ""
    litellm_credential_name: str | None = None


class _DeploymentInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str | None = None
    team_public_model_name: str | None = None


class _DeploymentNames(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    model_name: str
    litellm_params: _DeploymentParams = _DeploymentParams()
    model_info: _DeploymentInfo = _DeploymentInfo()


_DEPLOYMENTS: Final = TypeAdapter(tuple[_DeploymentNames, ...])


def _names_of(deployment: _DeploymentNames) -> tuple[str, ...]:
    return tuple(
        name
        for name in (
            deployment.model_name,
            deployment.model_info.team_public_model_name,
            deployment.litellm_params.model,
            deployment.model_info.id,
        )
        if name
    )


def _group_identifier_pairs(deployments: Sequence[_DeploymentNames]) -> Iterator[tuple[str, str]]:
    for deployment in deployments:
        names = _names_of(deployment)
        for group in {deployment.model_name, deployment.model_info.team_public_model_name or deployment.model_name}:
            yield from ((group, name) for name in names)


_RegistryVersion: TypeAlias = tuple[int, int]
_identifiers_by_registry_version: Final[dict[_RegistryVersion, Mapping[str, frozenset[str]]]] = {}  # mutable-ok: cache


def _identifiers_by_group(llm_router: "Router") -> Mapping[str, frozenset[str]]:
    version: Final = (id(llm_router), llm_router.registry().version)
    cached: Final = _identifiers_by_registry_version.get(version)
    if cached is not None:
        return cached
    pairs: Final = sorted(_group_identifier_pairs(_DEPLOYMENTS.validate_python(llm_router.registry().all() or ())))
    identifiers: Final = MappingProxyType(
        {
            group: frozenset(name for _, name in grouped)
            for group, grouped in itertools.groupby(pairs, key=lambda pair: pair[0])
        }
    )
    _identifiers_by_registry_version.clear()
    _identifiers_by_registry_version[version] = identifiers
    return identifiers


def _names_the_caller_may_reach(
    names: Sequence[str],
    allowlist: Sequence[str] | None,
    aliases: Mapping[str, str],
    identifiers_by_group: Mapping[str, frozenset[str]],
) -> Iterator[str]:
    if allowlist is None:
        return iter(names)

    def reachable_by(name: str) -> tuple[str, ...]:
        return (
            *identifiers_by_group.get(name, (name,)),
            *(alias for alias, aliased in aliases.items() if aliased == name),
        )

    return (name for name in names if "*" in name or _key_reaches_any(reachable_by(name), allowlist))


def _proxy_provider_api_base(custom_llm_provider: str) -> str | None:
    if custom_llm_provider == "openai":
        return resolve_openai_compatible_api_base(None)
    return get_secret_str(f"{custom_llm_provider.upper()}_API_BASE")


def _is_same_endpoint(api_base: object, proxy_provider_api_base: str | None) -> bool:
    if not api_base:
        return True
    return (
        isinstance(api_base, str)
        and proxy_provider_api_base is not None
        and api_base.rstrip("/") == proxy_provider_api_base.rstrip("/")
    )


def _key_fingerprint(api_key: object) -> bytes | None:
    if api_key is None:
        return None
    return hashlib.sha256(api_key.encode()).digest() if isinstance(api_key, str) else b"not a plain key"


@dataclass(frozen=True, slots=True)
class _Account:
    api_base: object
    api_key_fingerprint: bytes | None

    @classmethod
    def of(cls, credentials: Mapping[str, object]) -> "_Account":
        return cls(credentials.get("api_base"), _key_fingerprint(credentials.get("api_key")))


@dataclass(frozen=True, slots=True)
class _Served:
    deployment: _DeploymentNames
    model_id: str
    account: _Account | None


def _served(
    registry: "RouterRegistry", deployment: _DeploymentNames, team_id: str | None, custom_llm_provider: str
) -> _Served | None:
    model_id: Final = deployment.model_info.id
    if model_id is None:
        return None
    if deployment.litellm_params.litellm_credential_name is not None:
        return _Served(deployment, model_id, None)
    credentials: Final = _provider_credentials(registry, model_id, team_id, custom_llm_provider)
    return None if credentials is None else _Served(deployment, model_id, _Account.of(credentials))


_ServedKey: TypeAlias = tuple[int, int, str | None, str, str]
_served_by_registry_version: Final[dict[_ServedKey, tuple[_Served, ...] | None]] = {}  # mutable-ok: cache


def _served_by(
    registry: "RouterRegistry",
    registry_version: _RegistryVersion,
    model_name: str,
    team_id: str | None,
    custom_llm_provider: str,
) -> tuple[_Served, ...] | None:
    key: Final = (*registry_version, team_id, custom_llm_provider, model_name)
    if key in _served_by_registry_version:
        return _served_by_registry_version[key]
    listed: Final = _DEPLOYMENTS.validate_python(registry.deployments(model_name, source="all", team_id=team_id) or ())
    served: Final = (
        tuple(
            each
            for deployment in listed
            if (each := _served(registry, deployment, team_id, custom_llm_provider)) is not None
        )
        if listed
        else None
    )
    oldest: Final = next(iter(_served_by_registry_version), None)
    if oldest is not None and (
        oldest[:2] != registry_version or len(_served_by_registry_version) >= MODEL_INFO_CACHE_SIZE
    ):
        _served_by_registry_version.clear()
    _served_by_registry_version[key] = served
    return served


def _names_reaching(
    model_name: str,
    deployment: _DeploymentNames | None,
    aliases: Mapping[str, str],
    identifiers_by_group: Mapping[str, frozenset[str]],
) -> tuple[str, ...]:
    own_names: Final = identifiers_by_group.get(model_name, ()) if deployment is None else _names_of(deployment)
    return (model_name, *(alias for alias, target in aliases.items() if target == model_name), *own_names)


class _Preference(IntEnum):
    PROXY_ACCOUNT = 0
    TEAM_DEPLOYMENT = 1
    PROVIDER_ENDPOINT = 2
    OTHER_ENDPOINT = 3


@dataclass(frozen=True, slots=True)
class _ReadWhenPicked:
    model_id: str


@dataclass(frozen=True, slots=True)
class _Candidate:
    names: tuple[str, ...]
    preference: _Preference
    credentials: Mapping[str, object] | _ReadWhenPicked


@dataclass(frozen=True, slots=True)
class _ProxyAccount:
    api_key_fingerprint: bytes | None
    api_base: str | None

    def preference(self, account: _Account, from_the_team: bool) -> _Preference:
        on_the_providers_own_endpoint: Final = _is_same_endpoint(account.api_base, self.api_base)
        if on_the_providers_own_endpoint and account.api_key_fingerprint in (None, self.api_key_fingerprint):
            return _Preference.PROXY_ACCOUNT
        if from_the_team:
            return _Preference.TEAM_DEPLOYMENT
        return _Preference.PROVIDER_ENDPOINT if on_the_providers_own_endpoint else _Preference.OTHER_ENDPOINT


@dataclass(frozen=True, slots=True)
class _Walk:
    registry: "RouterRegistry"
    registry_version: _RegistryVersion
    team_id: str | None
    custom_llm_provider: str
    aliases: Mapping[str, str]
    identifiers_by_group: Mapping[str, frozenset[str]]

    def read(self, model_id: str) -> Mapping[str, object] | None:
        return _provider_credentials(self.registry, model_id, self.team_id, self.custom_llm_provider)

    def _candidate(self, names: tuple[str, ...], served: _Served, proxy_account: _ProxyAccount) -> _Candidate | None:
        if served.account is not None:
            return _Candidate(
                names, proxy_account.preference(served.account, from_the_team=False), _ReadWhenPicked(served.model_id)
            )
        credentials: Final = self.read(served.model_id)
        if credentials is None:
            return None
        return _Candidate(names, proxy_account.preference(_Account.of(credentials), from_the_team=False), credentials)

    def _group_candidates(self, model_name: str, proxy_account: _ProxyAccount) -> Iterator[_Candidate]:
        served: Final = _served_by(
            self.registry, self.registry_version, model_name, self.team_id, self.custom_llm_provider
        )
        if served is not None:
            yield from (
                candidate
                for each in served
                if (
                    candidate := self._candidate(
                        _names_reaching(model_name, each.deployment, self.aliases, self.identifiers_by_group),
                        each,
                        proxy_account,
                    )
                )
                is not None
            )
            return
        group_credentials: Final = self.read(model_name)
        if group_credentials is not None:
            yield _Candidate(
                _names_reaching(model_name, None, self.aliases, self.identifiers_by_group),
                proxy_account.preference(_Account.of(group_credentials), from_the_team=False),
                group_credentials,
            )

    def candidates(
        self, team_deployments: Sequence[TeamProviderDeployment], model_names: Iterator[str]
    ) -> Iterator[_Candidate]:
        proxy_account: Final = _ProxyAccount(
            _key_fingerprint(get_secret_str(f"{self.custom_llm_provider.upper()}_API_KEY")),
            _proxy_provider_api_base(self.custom_llm_provider),
        )
        yield from (
            _Candidate(
                _names_reaching(deployment.public_model_name, None, self.aliases, self.identifiers_by_group),
                proxy_account.preference(_Account.of(deployment.credentials), from_the_team=True),
                deployment.credentials,
            )
            for deployment in team_deployments
        )
        for model_name in model_names:
            yield from self._group_candidates(model_name, proxy_account)


async def _first_usable(
    candidates: Iterator[_Candidate],
    caller_may_use: Callable[[Sequence[str]], Awaitable[bool]],
    read: Callable[[str], Mapping[str, object] | None],
) -> Mapping[str, object] | None:
    def credentials_of(candidate: _Candidate) -> Mapping[str, object] | None:
        if isinstance(candidate.credentials, _ReadWhenPicked):
            return read(candidate.credentials.model_id)
        return candidate.credentials

    walked: Final = itertools.tee(candidates)
    for candidate in walked[0]:
        if (
            candidate.preference is _Preference.PROXY_ACCOUNT
            and await caller_may_use(candidate.names)
            and (credentials := credentials_of(candidate)) is not None
        ):
            return credentials
    off_the_proxys_account: Final = sorted(
        (candidate for candidate in walked[1] if candidate.preference is not _Preference.PROXY_ACCOUNT),
        key=lambda candidate: candidate.preference,
    )
    for candidate in off_the_proxys_account:
        if await caller_may_use(candidate.names) and (credentials := credentials_of(candidate)) is not None:
            return credentials
    return None


async def provider_credentials_the_caller_may_use(
    llm_router: Optional["Router"],
    user_api_key_dict: "UserAPIKeyAuth",
    custom_llm_provider: str,
) -> Mapping[str, object] | None:
    from litellm.proxy.auth.user_api_key_auth import is_model_allowed_for_key

    if llm_router is None:
        return None
    aliases: Final = _aliases_of(llm_router, user_api_key_dict)

    async def caller_may_use_wildcard_by(pattern: str, allowlist: Sequence[str] | None) -> bool:
        models_the_list_names_under_it: Final = (
            ()
            if allowlist is None
            else _models_the_key_reaches_deployment_by(pattern, allowlist, allowlist, custom_llm_provider)
        )
        for listed_model in models_the_list_names_under_it:
            if await is_model_allowed_for_key(listed_model, user_api_key_dict, llm_router):
                return True
        key_model: Final = await model_the_caller_may_use_team_deployment_by(
            pattern, custom_llm_provider, llm_router, user_api_key_dict
        )
        return key_model is not None and await is_model_allowed_for_key(key_model, user_api_key_dict, llm_router)

    async def caller_may_use_by(name: str, allowlist: Sequence[str] | None) -> bool:
        if "*" in name:
            return await caller_may_use_wildcard_by(name, allowlist)
        return await is_model_allowed_for_key(name, user_api_key_dict, llm_router)

    identifiers_by_group: Final = _identifiers_by_group(llm_router)
    registry: Final = llm_router.registry()
    team_id: Final = user_api_key_dict.team_id
    allowlist: Final = await _list_the_caller_is_held_to(llm_router, user_api_key_dict)

    async def caller_may_use(names: Sequence[str]) -> bool:
        for name in dict.fromkeys(names):
            if await caller_may_use_by(name, allowlist):
                return True
        return False

    walk: Final = _Walk(
        registry, (id(llm_router), registry.version), team_id, custom_llm_provider, aliases, identifiers_by_group
    )
    candidate_names: Final = _names_the_caller_may_reach(
        tuple(dict.fromkeys(registry.names(team_id=team_id))), allowlist, aliases, identifiers_by_group
    )
    return await _first_usable(
        walk.candidates(
            _team_provider_deployments(llm_router, user_api_key_dict, custom_llm_provider), candidate_names
        ),
        caller_may_use,
        walk.read,
    )


async def team_deployment_as_the_caller_reaches_it(
    deployment: TeamProviderDeployment | None,
    custom_llm_provider: str,
    llm_router: Optional["Router"],
    user_api_key_dict: "UserAPIKeyAuth",
) -> TeamProviderDeployment | None:
    if deployment is None:
        return None
    model: Final = await model_the_caller_may_use_team_deployment_by(
        deployment.public_model_name, custom_llm_provider, llm_router, user_api_key_dict
    )
    return None if model is None else replace(deployment, public_model_name=model)


async def caller_may_use_team_model(
    public_model_name: str,
    custom_llm_provider: str,
    llm_router: Optional["Router"],
    user_api_key_dict: "UserAPIKeyAuth",
) -> bool:
    return (
        await model_the_caller_may_use_team_deployment_by(
            public_model_name, custom_llm_provider, llm_router, user_api_key_dict
        )
        is not None
    )


async def model_the_caller_may_use_team_deployment_by(
    public_model_name: str,
    custom_llm_provider: str,
    llm_router: Optional["Router"],
    user_api_key_dict: "UserAPIKeyAuth",
) -> str | None:
    key_model_allowlist: Final = () if llm_router is None else _key_model_allowlist(llm_router, user_api_key_dict)
    models: Final = (
        itertools.chain(
            _models_the_key_reaches_deployment_by(
                public_model_name,
                key_model_allowlist,
                (*(user_api_key_dict.team_models or ()), *await _project_models(user_api_key_dict)),
                custom_llm_provider,
            ),
            () if _key_reaches(public_model_name, key_model_allowlist) else (public_model_name,),
        )
        if key_model_allowlist
        else (public_model_name,)
    )
    for model in models:
        if await caller_may_use_model(model, llm_router, user_api_key_dict):
            return model
    return None


async def _project_models(user_api_key_dict: "UserAPIKeyAuth") -> tuple[str, ...]:
    from litellm.proxy.auth.auth_checks import get_project_object
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    if user_api_key_dict.project_id is None:
        return ()
    project: Final = await get_project_object(
        project_id=user_api_key_dict.project_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    return () if project is None else tuple(project.models)


async def caller_may_use_model(
    model: str,
    llm_router: Optional["Router"],
    user_api_key_dict: "UserAPIKeyAuth",
) -> bool:
    try:
        await authorize_model_for_key(model, llm_router, user_api_key_dict)
    except ProxyException:
        return False
    return True


async def _model_less_pick(
    team_deployments: Sequence[TeamProviderDeployment],
    custom_llm_provider: str,
    llm_router: "Router",
    user_api_key_dict: "UserAPIKeyAuth",
) -> TeamProviderDeployment | None:
    if not _key_model_allowlist(llm_router, user_api_key_dict):
        return next(iter(team_deployments), None)
    return await _first_team_deployment_the_caller_may_use(
        team_deployments, custom_llm_provider, llm_router, user_api_key_dict
    )


async def _first_team_deployment_the_caller_may_use(
    team_deployments: Sequence[TeamProviderDeployment],
    custom_llm_provider: str,
    llm_router: "Router",
    user_api_key_dict: "UserAPIKeyAuth",
) -> TeamProviderDeployment | None:
    for deployment in team_deployments:
        if await caller_may_use_team_model(
            deployment.public_model_name, custom_llm_provider, llm_router, user_api_key_dict
        ):
            return deployment
    return None


async def get_authorized_credentials_for_model(
    llm_router: Optional["Router"],
    model_id: str,
    user_api_key_dict: "UserAPIKeyAuth",
    operation_context: str = "file operation",
) -> dict:  # mutable-ok: same contract as get_credentials_for_model, callers merge it into request data
    """``get_credentials_for_model`` gated by ``authorize_model_for_key``."""
    await authorize_model_for_key(model_id=model_id, llm_router=llm_router, user_api_key_dict=user_api_key_dict)
    return get_credentials_for_model(
        llm_router=llm_router,
        model_id=model_id,
        operation_context=operation_context,
    )


def batch_row_model_for_deployment(deployment_model: str, custom_llm_provider: str) -> str:
    return get_llm_provider(model=deployment_model, custom_llm_provider=custom_llm_provider)[0]


def _deployment_drop_params(llm_router: "Router", model_id: str) -> bool | str | None:
    deployment: Final = llm_router.registry().credentials(model_id, form="deployment")
    return deployment.litellm_params.drop_params if deployment is not None else None


def _as_drop_params(drop_params: object) -> Mapping[str, bool | str]:
    return MappingProxyType({"drop_params": drop_params} if isinstance(drop_params, (bool, str)) else {})


def router_default_drop_params(
    llm_router: Optional["Router"], request: Mapping[str, object]
) -> Mapping[str, bool | str]:
    if llm_router is None or request.get("drop_params") is not None:
        return MappingProxyType({})
    return _as_drop_params(RoutingContext(llm_router).default_litellm_params().get("drop_params"))


def configured_drop_params(
    llm_router: Optional["Router"], model_id: str, request: Mapping[str, object]
) -> Mapping[str, bool | str]:
    router_default: Final = router_default_drop_params(llm_router, request)
    if llm_router is None or request.get("drop_params") is not None or router_default:
        return router_default
    return _as_drop_params(_deployment_drop_params(llm_router, model_id))


def _key_model_allowlist(llm_router: "Router", user_api_key_dict: "UserAPIKeyAuth") -> tuple[str, ...]:
    from litellm.proxy._types import SpecialModelNames
    from litellm.proxy.auth.model_checks import get_key_models

    raw_key_models: Final = user_api_key_dict.models or []
    sentinel_values: Final = {
        SpecialModelNames.all_proxy_models.value,
        SpecialModelNames.all_team_models.value,
    }
    if not raw_key_models or set(raw_key_models) & sentinel_values:
        return ()
    registry: Final = llm_router.registry()
    return tuple(
        dict.fromkeys(
            get_key_models(
                user_api_key_dict=user_api_key_dict,
                proxy_model_list=registry.names(team_id=user_api_key_dict.team_id),
                model_access_groups=registry.access_groups(),
            )
        )
    )


def _key_reaches(model: str, key_model_allowlist: Sequence[str]) -> bool:
    from litellm.proxy.auth.auth_checks import model_matches_any_wildcard_pattern_in_list

    return model in key_model_allowlist or model_matches_any_wildcard_pattern_in_list(
        model=model, allowed_model_list=key_model_allowlist
    )


@functools.lru_cache(maxsize=MODEL_INFO_CACHE_SIZE)
def _reached_by_provider_prefix(model: str, patterns: tuple[str, ...], _model_cost_version: "ModelCostVersion") -> bool:
    from litellm.proxy.auth.auth_checks import model_matches_any_wildcard_pattern_in_list

    return model_matches_any_wildcard_pattern_in_list(model=model, allowed_model_list=patterns)


def _key_reaches_any(models: Sequence[str], key_model_allowlist: Sequence[str]) -> bool:
    from litellm.litellm_core_utils.model_cost_table import model_cost_version
    from litellm.proxy.auth.auth_checks import is_model_allowed_by_pattern

    patterns: Final = tuple(pattern for pattern in key_model_allowlist if "*" in pattern)
    if any(
        model in key_model_allowlist or any(is_model_allowed_by_pattern(model, pattern) for pattern in patterns)
        for model in models
    ):
        return True
    if not patterns:
        return False
    cost_map_version: Final = model_cost_version(apply_due_prices=False)
    return any(_reached_by_provider_prefix(model, patterns, cost_map_version) for model in models)


def _models_the_key_names_for(public_model_name: str, key_model_allowlist: Sequence[str]) -> tuple[str, ...]:
    from litellm.proxy.auth.auth_checks import model_matches_any_wildcard_pattern_in_list

    key_models_under_the_deployment: Final = tuple(
        key_model
        for key_model in key_model_allowlist
        if "*" not in key_model
        and key_model != public_model_name
        and model_matches_any_wildcard_pattern_in_list(model=key_model, allowed_model_list=(public_model_name,))
    )
    if _key_reaches(public_model_name, key_model_allowlist):
        return (public_model_name, *key_models_under_the_deployment)
    return key_models_under_the_deployment


def _models_the_key_reaches_deployment_by(
    public_model_name: str,
    key_model_allowlist: Sequence[str],
    allowed_models: Sequence[str],
    custom_llm_provider: str,
) -> Iterator[str]:
    named: Final = _models_the_key_names_for(public_model_name, key_model_allowlist)
    yield from named
    if "*" not in public_model_name:
        return
    yield from (
        model
        for model in _models_only_wildcards_reach(
            public_model_name, key_model_allowlist, allowed_models, custom_llm_provider
        )
        if model not in named
    )


def _models_only_wildcards_reach(
    public_model_name: str,
    key_model_allowlist: Sequence[str],
    allowed_models: Sequence[str],
    custom_llm_provider: str,
) -> tuple[str, ...]:
    from litellm.proxy.auth.auth_checks import model_matches_any_wildcard_pattern_in_list

    key_patterns: Final = tuple(model for model in key_model_allowlist if "*" in model)
    allowed_patterns: Final = tuple(model for model in allowed_models if "*" in model)
    allowed_models_under_the_deployment: Final = (
        model
        for model in allowed_models
        if "*" not in model
        and model_matches_any_wildcard_pattern_in_list(model=model, allowed_model_list=key_patterns)
        and model_matches_any_wildcard_pattern_in_list(model=model, allowed_model_list=(public_model_name,))
    )
    known_models_both_wildcards_reach: Final = itertools.chain.from_iterable(
        _models_both_wildcards_reach(key_pattern, public_model_name, allowed_patterns, custom_llm_provider)
        for key_pattern in key_patterns
    )
    return tuple(dict.fromkeys(itertools.chain(allowed_models_under_the_deployment, known_models_both_wildcards_reach)))


def _spelled_like(model: str, pattern: str, custom_llm_provider: str) -> bool:
    return fnmatch.fnmatchcase(model, pattern) or fnmatch.fnmatchcase(f"{custom_llm_provider}/{model}", pattern)


def _models_both_wildcards_reach(
    key_pattern: str, public_model_name: str, allowed_patterns: Sequence[str], custom_llm_provider: str
) -> Iterator[str]:
    import litellm
    from litellm.proxy.auth.auth_checks import model_matches_any_wildcard_pattern_in_list

    def _reached_by_both(model: str) -> bool:
        return model_matches_any_wildcard_pattern_in_list(
            model=model, allowed_model_list=(key_pattern,)
        ) and model_matches_any_wildcard_pattern_in_list(model=model, allowed_model_list=(public_model_name,))

    known_models_spelled_like_both: Final = sorted(
        model
        for model in litellm.models_by_provider.get(custom_llm_provider, ())
        if _spelled_like(model, key_pattern, custom_llm_provider)
        and _spelled_like(model, public_model_name, custom_llm_provider)
    )
    first_known_model_per_allowed_pattern: Final = (
        next(
            (
                model
                for model in known_models_spelled_like_both
                if _spelled_like(model, allowed_pattern, custom_llm_provider) and _reached_by_both(model)
            ),
            None,
        )
        for allowed_pattern in (*allowed_patterns, "*")
    )
    return itertools.chain(
        (model for model in first_known_model_per_allowed_pattern if model is not None),
        (model for model in (key_pattern.replace("*", ""),) if _reached_by_both(model)),
    )


_CONFIG_FILE_RANK: Final = datetime.min.replace(tzinfo=timezone.utc)
_UNKNOWN_CREATION_TIME: Final = datetime.max.replace(tzinfo=timezone.utc)


class _SupportsGet(Protocol):
    def get(self, key: str, /) -> object: ...


class _KeyReach(IntEnum):
    NAMED = 0
    SHARED = 1


def _team_deployment_rank(model_info: _SupportsGet, deployment_id: str) -> tuple[datetime, str]:
    if model_info.get("db_model") is not True:
        return _CONFIG_FILE_RANK, ""
    created_at: Final = model_info.get("created_at")
    if not isinstance(created_at, datetime):
        return _UNKNOWN_CREATION_TIME, deployment_id
    return (created_at if created_at.tzinfo else created_at.replace(tzinfo=timezone.utc)), deployment_id


@dataclass(frozen=True, slots=True)
class _TeamDeploymentOrder:
    key_reach: _KeyReach
    rank: tuple[datetime, str]
    deployment_id: str
    public_model_name: str


def _by_team_deployment_rank(order: _TeamDeploymentOrder) -> tuple[_KeyReach, datetime, str]:
    return order.key_reach, *order.rank


def _provider_credentials(
    registry: "RouterRegistry", model_id: str, team_id: str | None, custom_llm_provider: str
) -> Mapping[str, object] | None:
    credentials: Final = as_str_mapping(registry.credentials(model_id, form="with_provider", team_id=team_id))
    if credentials is None or credentials.get("custom_llm_provider") != custom_llm_provider:
        return None
    return MappingProxyType({key: value for key, value in credentials.items() if key != "model"})


def _team_provider_deployments(
    llm_router: "Router",
    user_api_key_dict: "UserAPIKeyAuth",
    custom_llm_provider: str,
) -> tuple[TeamProviderDeployment, ...]:
    team_id: Final = user_api_key_dict.team_id
    if team_id is None:
        return ()
    registry: Final = llm_router.registry()
    key_model_allowlist: Final = _key_model_allowlist(llm_router, user_api_key_dict)
    team_models: Final = user_api_key_dict.team_models or ()

    @functools.cache
    def _key_reach(public_model_name: str) -> _KeyReach | None:
        if not key_model_allowlist or _models_the_key_names_for(public_model_name, key_model_allowlist):
            return _KeyReach.NAMED
        shared_model: Final = next(
            _models_the_key_reaches_deployment_by(
                public_model_name, key_model_allowlist, team_models, custom_llm_provider
            ),
            None,
        )
        return None if shared_model is None else _KeyReach.SHARED

    def _usable_team_deployment_order(deployment: object) -> _TeamDeploymentOrder | None:
        model_info: Final = require_attributes(subscript(deployment, "model_info"), _SupportsGet, "get")
        if model_info.get("team_id") != team_id:
            return None
        public_model_name: Final = model_info.get("team_public_model_name") or require_attributes(
            deployment, _SupportsGet, "get"
        ).get("model_name")
        deployment_id: Final = model_info.get("id")
        if not isinstance(public_model_name, str) or not isinstance(deployment_id, str):
            return None
        key_reach: Final = _key_reach(public_model_name)
        if key_reach is None:
            return None
        return _TeamDeploymentOrder(
            key_reach, _team_deployment_rank(model_info, deployment_id), deployment_id, public_model_name
        )

    # Deployments the key's own allowlist names come before ones it reaches only through a model
    # both wildcards cover. Within each, config file deployments win, kept in file order by the
    # stable sort, then DB ones oldest first, then by lowest id, so adding a deployment never moves
    # the team off the one it already uses, and every worker picks the same one in any DB load or
    # edit order.
    team_deployment_orders: Final = sorted(
        (
            order
            for deployment in iter_items(registry.all() or [])
            if (order := _usable_team_deployment_order(deployment)) is not None
        ),
        key=_by_team_deployment_rank,
    )
    return tuple(
        TeamProviderDeployment(order.deployment_id, order.public_model_name, credentials)
        for order in team_deployment_orders
        if (credentials := _provider_credentials(registry, order.deployment_id, team_id, custom_llm_provider))
        is not None
    )


def _accessible_provider_credentials(
    llm_router: "Router",
    user_api_key_dict: "UserAPIKeyAuth",
    custom_llm_provider: str,
) -> Mapping[str, object] | None:
    from litellm.proxy._types import SpecialModelNames
    from litellm.proxy.auth.auth_checks import is_model_allowed_by_pattern
    from litellm.proxy.auth.model_checks import get_complete_model_list

    team_id: Final = user_api_key_dict.team_id
    team_models: Final = user_api_key_dict.team_models or []
    registry: Final = llm_router.registry()
    proxy_model_list: Final = registry.names(team_id=team_id)

    # The key's effective allowlist (sentinels and access groups already
    # expanded by get_key_models) wins when set, so the team list is left out
    # of get_complete_model_list's key and team intersection; otherwise the
    # team's allowlist applies. The all-proxy-models sentinel isn't expanded by
    # get_complete_model_list, so normalize it to an empty allowlist, which
    # defers to the team-scoped proxy model list. A team or key with a
    # restricted allowlist (e.g. anthropic only) therefore never resolves
    # another provider's key.
    grants_all_models: Final = SpecialModelNames.all_proxy_models.value in team_models
    key_allowlist: Final = list(_key_model_allowlist(llm_router, user_api_key_dict))
    effective_team_models: Final = [] if grants_all_models or key_allowlist else team_models

    granted_models: Final = get_complete_model_list(
        key_models=key_allowlist,
        team_models=effective_team_models,
        proxy_model_list=proxy_model_list,
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=True,
        llm_router=llm_router,
        model_access_groups=registry.access_groups(),
        include_model_access_groups=True,
        team_id=team_id,
        expand_wildcard_routes=False,
    )
    deployments_granted_by_wildcard: Final = (
        model_name
        for model_name in proxy_model_list
        if any(
            is_model_allowed_by_pattern(model=model_name, allowed_model_pattern=granted) for granted in granted_models
        )
    )
    return next(
        (
            credentials
            for model_id in dict.fromkeys(itertools.chain(granted_models, deployments_granted_by_wildcard))
            if (credentials := _provider_credentials(registry, model_id, team_id, custom_llm_provider)) is not None
        ),
        None,
    )


HTTP_HEADER_VALUE: Final = re.compile(r"[\x21-\x7e]+(?:[ \t]+[\x21-\x7e]+)*")


def _non_blank_string(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _request_api_key(data: Mapping[str, object]) -> str | None:
    from fastapi import HTTPException

    import litellm

    api_key: Final = _non_blank_string(data.get("api_key"))
    if api_key is None or HTTP_HEADER_VALUE.fullmatch(api_key):
        return api_key
    if data.get("drop_params") is True or litellm.drop_params is True:
        return None
    raise HTTPException(
        status_code=400,
        detail={
            "error": "The request's provider api_key is not a valid HTTP header value. Remove surrounding "
            "whitespace and non-ASCII characters, or set drop_params to send the request without it."
        },
    )


def carries_explicit_credentials(data: Mapping[str, object]) -> bool:
    return any(_non_blank_string(data.get(key)) is not None for key in EXPLICIT_CREDENTIAL_KEYS)


def explicit_request_credentials(data: Mapping[str, object]) -> Mapping[str, str]:
    api_key: Final = _request_api_key(data)
    if api_key is None:
        return MappingProxyType({})
    api_base: Final = _non_blank_string(data.get("api_base"))
    if api_base is None:
        return MappingProxyType({"api_key": api_key})
    return MappingProxyType({"api_key": api_key, "api_base": api_base})


async def apply_team_provider_credentials(
    data: dict,  # mutable-ok: credentials are merged into the request payload in place, same contract as prepare_data_with_credentials
    llm_router: Optional["Router"],
    user_api_key_dict: "UserAPIKeyAuth",
    custom_llm_provider: str,
    *,
    keep_request_buckets: bool = False,
) -> None:
    """
    Resolve credentials for a provider-only request (no model pinned) via
    ``model_less_provider_credentials`` and merge them into ``data`` in-place.
    Leaves ``data`` untouched when no authorized deployment matches, so the
    caller falls back to environment-variable credentials exactly as before.
    An ``api_key`` the request carries itself (a provider key forwarded with
    ``forward_llm_provider_auth_headers``) replaces the deployment's, and the
    request's ``api_base`` replaces the deployment's only alongside that key.
    """
    credentials: Final = await model_less_provider_credentials(llm_router, user_api_key_dict, custom_llm_provider)
    if credentials is None:
        return
    prepare_data_with_credentials(
        data=data,
        credentials={**credentials, **explicit_request_credentials(data)},
        keep_request_buckets=keep_request_buckets,
    )


def add_deployment_model_info(
    data: dict,
    llm_router: Optional["Router"],
    model_id: str,
) -> None:
    """
    Stamp the resolved deployment's `model_info` onto a direct (non-router) batch call
    (in-place), the way the router does for routed calls, so the completed batch is
    priced by its deployment id instead of the published model rate.
    """
    model_info: Final = resolved_deployment_model_info(llm_router, model_id)
    if model_info is None:
        return
    data["litellm_metadata"] = {
        **(data.get("litellm_metadata") or {}),
        "model_info": model_info,
    }


def resolved_deployment_model_info(llm_router: Optional["Router"], model_id: str) -> Mapping[str, object] | None:
    deployment: Final = (
        llm_router.registry().credentials(model_id, form="deployment") if llm_router is not None else None
    )
    return deployment.model_info.model_dump() if deployment is not None else None


_REQUEST_FIELDS: Final = TypeAdapter(Mapping[str, object])
_NO_REQUEST_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})


def prepare_data_with_credentials(
    data: dict,
    credentials: dict,
    file_id: str | None = None,
    *,
    keep_request_buckets: bool = False,
) -> None:
    """
    Update data dictionary with model credentials (in-place).

    Args:
        data: Data dictionary to update
        credentials: Credentials from router
        file_id: Optional original file_id to set (for decoded file IDs)
        keep_request_buckets: Keep an S3 bucket the request already carries over the deployment's. Only
            file upload and batch create set it, after checking the bucket against the caller's allowlist.
            Reads keep the deployment's bucket so a request cannot widen which buckets a file id may point at.
    """
    request_fields: Final = _REQUEST_FIELDS.validate_python(data) if keep_request_buckets else _NO_REQUEST_FIELDS
    request_buckets: Final = MappingProxyType(
        {
            key: request_fields[key]
            for key in REQUEST_S3_BUCKET_PARAMS
            if key in request_fields and not is_blank_credential(request_fields[key])
        }
    )
    data.update({**credentials, **request_buckets})
    data.pop("custom_llm_provider", None)

    if file_id is not None:
        data["file_id"] = file_id


async def handle_model_based_routing(
    file_id: str,
    request: "Request",  # FastAPI Request object
    llm_router: Optional["Router"],  # Router instance
    data: dict[str, object],
    user_api_key_dict: "UserAPIKeyAuth",
    check_file_id_encoding: bool = True,
    resolves_managed_file_ids: bool = False,
) -> tuple[bool, str | None, str | None, dict | None]:
    """
    Orchestrate model-based credential routing for file operations.

    The model name comes from the caller (embedded in the file id, or a header, query
    param or body field), so it is authorized against the caller's key, team, org and
    project grants before any deployment credentials are resolved.

    A LiteLLM managed file id is not model-routed when this proxy resolves managed file ids
    itself, since its managed files hook maps it to the provider file id of each deployment
    it lives on. A proxy without that hook, like one with no database chained to another
    LiteLLM proxy, still forwards the id to the named model, which may own it.

    Args:
        file_id: File ID (may contain embedded model info)
        request: FastAPI request object
        llm_router: LiteLLM Router instance
        data: Request data dictionary
        user_api_key_dict: The authenticated caller
        check_file_id_encoding: Whether to check for embedded model in file_id
        resolves_managed_file_ids: Whether this proxy's managed files hook is loaded

    Returns:
        Tuple of (should_use_model_routing, model_used, original_file_id, credentials)
        - should_use_model_routing: True if model-based routing should be used
        - model_used: The model name being used
        - original_file_id: Decoded file ID (if it was encoded)
        - credentials: Model credentials dict

    Raises:
        HTTPException: If router unavailable or model not found
        ProxyException: If the caller is not allowed to use the model
    """
    if resolves_managed_file_ids and is_base64_encoded_unified_file_id(file_id):
        return False, None, None, None

    model_from_id, model_from_param = extract_model_from_sources(
        file_id=file_id,
        request=request,
        data=data,
    )

    # Priority 1: Model embedded in file_id
    if check_file_id_encoding and model_from_id is not None:
        credentials = await get_authorized_credentials_for_model(
            llm_router=llm_router,
            model_id=model_from_id,
            user_api_key_dict=user_api_key_dict,
            operation_context="file operation (file created with model)",
        )
        original_file_id: Final = get_original_file_id(file_id)
        return True, model_from_id, original_file_id, credentials

    # Priority 2: Model from header/query/body
    elif model_from_param is not None:
        credentials = await get_authorized_credentials_for_model(
            llm_router=llm_router,
            model_id=model_from_param,
            user_api_key_dict=user_api_key_dict,
            operation_context="file operation",
        )
        return True, model_from_param, None, credentials

    # No model-based routing needed
    return False, None, None, None


# ============================================================================
#                    MIME TYPE DETECTION AND NORMALIZATION
# ============================================================================


# Gemini-supported image MIME types
GEMINI_SUPPORTED_IMAGE_TYPES: Final = {
    "image/png",
    "image/jpeg",
    "image/webp",
}

# Gemini-supported video MIME types
GEMINI_SUPPORTED_VIDEO_TYPES: Final = {
    "video/3gpp",
    "video/wmv",
    "video/webm",
    "video/mp4",
    "video/mpg",
    "video/mpegps",
    "video/mpeg",
    "video/quicktime",
    "video/x-flv",
}

# Gemini-supported audio MIME types
GEMINI_SUPPORTED_AUDIO_TYPES: Final = {
    "audio/webm",
    "audio/wav",
    "audio/pcm",
    "audio/opus",
    "audio/mp4",
    "audio/mpga",
    "audio/mpeg",
    "audio/m4a",
    "audio/mp3",
    "audio/flac",
    "audio/aac",
}

# Gemini-supported document MIME types
GEMINI_SUPPORTED_DOCUMENT_TYPES: Final = {
    "text/plain",
    "application/pdf",
}

# Mapping of common file extensions to MIME types
# This extends Python's mimetypes with custom mappings
EXTENSION_TO_MIME_TYPE: Final = {
    ".jpg": "image/jpeg",  # Normalize jpg to jpeg
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".pdf": "application/pdf",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
}


def detect_content_type_from_filename(filename: str) -> str:
    """
    Detect content type from filename using extension.

    Uses Python's mimetypes module with custom overrides for common cases.
    Normalizes jpg to jpeg for consistency.
    """
    if not filename:
        return "application/octet-stream"

    # Try custom mapping first
    filename_lower: Final = filename.lower()
    for ext, mime_type in EXTENSION_TO_MIME_TYPE.items():
        if filename_lower.endswith(ext):
            return mime_type

    # Fall back to Python's mimetypes
    mime_type_guess, _ = mimetypes.guess_type(filename)
    if mime_type_guess is not None:
        return mime_type_guess

    return "application/octet-stream"


def normalize_mime_type_for_provider(mime_type: str, provider: str | None = None) -> str:
    """
    Normalize MIME type for specific provider requirements.

    Currently handles:
    - Gemini: Normalizes image/jpg to image/jpeg

    Args:
        mime_type: Original MIME type
        provider: Provider name (e.g., "gemini", "vertex_ai")

    Returns:
        str: Normalized MIME type
    """
    normalized = mime_type.lower().strip()

    # Gemini/Vertex AI requires image/jpeg, not image/jpg
    if provider and ("gemini" in provider.lower() or "vertex_ai" in provider.lower()):
        if normalized == "image/jpg":
            normalized = "image/jpeg"

    # General normalization: always normalize jpg to jpeg
    if normalized == "image/jpg":
        normalized = "image/jpeg"

    return normalized


_DECODED_JSON: Final = TypeAdapter(object)


def get_content_type_from_file_object(file_object: object) -> str:
    """
    Determine content type from file object (from database or API response).

    Extracts filename from file object and uses detect_content_type_from_filename.
    Falls back to default if file object is invalid or filename not found.

    Args:
        file_object: File object dictionary (can be None)

    Returns:
        str: MIME type (defaults to "application/octet-stream" if cannot be determined)
    """
    if not file_object:
        return "application/octet-stream"

    if not isinstance(file_object, str):
        return _content_type_from_decoded_file_object(file_object)

    import json

    try:
        decoded_file_object: Final = _DECODED_JSON.validate_python(json.loads(file_object))
    except json.JSONDecodeError:
        return "application/octet-stream"
    return _content_type_from_decoded_file_object(decoded_file_object)


def _content_type_from_decoded_file_object(file_object: object) -> str:
    if not isinstance(file_object, dict):
        return "application/octet-stream"

    # Try to get filename
    filename: Final = file_object.get("filename", "")
    if filename:
        return detect_content_type_from_filename(filename)

    return "application/octet-stream"


# ============================================================================
#                    REQUEST PARAMETER EXTRACTION
# ============================================================================


@dataclass
class FileCreationParams:
    """
    Structured parameters extracted from file creation requests.

    Attributes:
        target_storage: Storage backend name (e.g., "azure_storage", "default")
        target_model_names: List of model names for managed files
        model: Model parameter for multi-account routing
    """

    target_storage: str = "default"
    target_model_names: list[str] = field(default_factory=list)
    model: str | None = None

    def __post_init__(self):
        """Normalize and validate parameters after initialization."""
        if self.target_model_names is None:
            self.target_model_names = []

        # Normalize target_storage
        if not self.target_storage:
            self.target_storage = "default"

        # Strip whitespace from model names
        self.target_model_names = [name.strip() for name in self.target_model_names if name.strip()]


async def extract_file_creation_params(
    request: "Request",
    request_body: dict[str, object] | None = None,
    target_model_names_form: str | None = None,
    target_storage_form: str | None = None,
) -> FileCreationParams:
    """
    Extract file creation parameters from request.

    Args:
        request: FastAPI request object
        request_body: Optional pre-parsed request body
        target_model_names_form: target_model_names from form field (comma-separated string)
        target_storage_form: target_storage from form field (defaults to "default")

    Returns:
        FileCreationParams: Structured parameters extracted from the request
    """
    from litellm.proxy.common_utils.http_parsing_utils import read_request_body

    if request_body is None:
        request_body = await read_request_body(request=request) or {}

    # Extract target_storage (simplified - just use form parameter)
    target_storage: Final = _extract_target_storage_simple(target_storage_form)

    # Extract target_model_names from the form field, then fall back to the raw form
    target_model_names = _extract_target_model_names_simple(target_model_names_form)
    if not target_model_names:
        target_model_names = await _extract_target_model_names_from_form(request)

    # Extract model parameter
    model: Final = _extract_model_param(request, request_body)

    return FileCreationParams(
        target_storage=target_storage,
        target_model_names=target_model_names,
        model=model,
    )


def _extract_target_storage_simple(target_storage_form: str | None = None) -> str:
    """
    Extract target_storage parameter from form field.

    Args:
        target_storage_form: target_storage from form field

    Returns:
        str: Target storage backend name, or "default"
    """
    if target_storage_form:
        return target_storage_form.strip()
    return "default"


def _extract_target_model_names_simple(
    target_model_names_form: str | None = None,
) -> list[str]:
    """
    Extract target_model_names parameter from form field.
    """
    if not target_model_names_form:
        return []

    # Parse comma-separated string into list
    if isinstance(target_model_names_form, str):
        return [name.strip() for name in target_model_names_form.split(",") if name.strip()]
    elif isinstance(target_model_names_form, list):
        return [str(name).strip() for name in target_model_names_form if name]

    return []


def _is_target_model_names_key(key: str) -> bool:
    return key == "target_model_names" or (key.startswith("target_model_names[") and key.endswith("]"))


async def _extract_target_model_names_from_form(request: "Request") -> list[str]:
    """
    Collect target_model_names from the raw multipart form.

    Reads ``request.form()`` directly instead of the parsed request body, which is
    built via ``dict(form_data)`` and keeps only the last value for repeated keys.
    The OpenAI SDK sends a list ``extra_body`` as repeated ``target_model_names[]``
    fields, so reading the form preserves every value instead of truncating to one.
    Indexed keys like ``target_model_names[0]`` are handled the same way.
    """
    form_data: Final = await request.form()

    names: Final[list[str]] = []
    for key, value in form_data.multi_items():
        if _is_target_model_names_key(key) and isinstance(value, str):
            names.extend(_extract_target_model_names_simple(value))

    seen: Final[set[str]] = set()
    result: Final[list[str]] = []
    for name in names:
        if name and name not in seen:
            seen.add(name)
            result.append(name)
    return result


def validate_managed_files_requirement(
    target_model_names: list[str],
    model: str | None = None,
) -> None:
    """
    Enforce proxy-level managed files when litellm.require_managed_files is enabled.

    Raises:
        HTTPException: 400 if the upload would bypass the managed-files flow, i.e.
            target_model_names is missing or a model parameter routes the request
            through the direct provider path instead of the managed-files hook.
    """
    from fastapi import HTTPException

    import litellm

    if litellm.require_managed_files is not True:
        return

    if not target_model_names:
        raise HTTPException(
            status_code=400,
            detail=(
                "target_model_names is required when require_managed_files is enabled "
                "in litellm_settings. Provide one or more model aliases via the "
                "target_model_names form field (e.g. target_model_names=my-model-alias)."
            ),
        )

    if model:
        raise HTTPException(
            status_code=400,
            detail=(
                "model is not allowed when require_managed_files is enabled in "
                "litellm_settings. Uploads must go through managed files using "
                "target_model_names instead of the model parameter."
            ),
        )


async def validate_managed_id_requirement(
    resource_id: str | None,
    resource_kind: Literal["file", "batch", "fine-tuning job"],
    user_api_key_dict: "UserAPIKeyAuth",
    managed_files_obj: object | None,
) -> None:
    """
    Enforce proxy-level managed resources on every route that accepts a provider-issued id
    when ``litellm.require_managed_files`` is enabled, and authenticate managed ids against
    the caller's stored ownership record.

    Ownership is only recorded for LiteLLM managed ids, so a raw provider id is forwarded to the
    provider under shared credentials without any tenant check; knowing another tenant's provider
    id would be enough to read, reuse, or destroy the object behind it.

    Raises:
        HTTPException: 400 for a raw id, 403 for an inaccessible managed id, or 500 when
            ownership validation is unavailable.
    """
    from fastapi import HTTPException

    import litellm

    if litellm.require_managed_files is not True:
        return

    if not resource_id:
        return

    if not is_base64_encoded_unified_file_id(resource_id):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Raw provider {resource_kind} ids cannot be used when require_managed_files is enabled in "
                f"litellm_settings. Use the LiteLLM managed {resource_kind} id returned when the "
                f"{resource_kind} was created."
            ),
        )

    await authorize_managed_resource_id(resource_id, resource_kind, user_api_key_dict, managed_files_obj)


async def authorize_managed_resource_id(
    resource_id: str,
    resource_kind: Literal["file", "batch", "fine-tuning job"],
    user_api_key_dict: "UserAPIKeyAuth",
    managed_files_obj: object | None,
) -> None:
    from fastapi import HTTPException

    if not isinstance(managed_files_obj, ManagedResourceAccessChecker):
        raise HTTPException(
            status_code=500,
            detail="Managed resource ownership validation is unavailable.",
        )

    can_access: Final = (
        await managed_files_obj.can_user_call_unified_file_id(resource_id, user_api_key_dict)
        if resource_kind == "file"
        else await managed_files_obj.can_user_call_unified_object_id(resource_id, user_api_key_dict)
    )
    if can_access:
        return

    raise HTTPException(
        status_code=403,
        detail=f"The caller does not have access to this managed {resource_kind} id.",
    )


def _extract_model_param(request: "Request", request_body: dict) -> str | None:
    """
    Extract model parameter from request.

    Priority:
    1. request_body.model
    2. Query parameter (?model=)
    3. Header (x-litellm-model)
    """
    return request_body.get("model") or request.query_params.get("model") or request.headers.get("x-litellm-model")


# ============================================================================
#                    BATCH DATABASE OPERATIONS
# ============================================================================


def _batch_response_model_id_candidates(
    response: object,
    unified_batch_id: str | Literal[False] | None,
) -> tuple[str, ...]:
    response_id: Final = getattr(response, "id", None)
    decoded_response_id: Final = (
        is_base64_encoded_unified_file_id(response_id) if isinstance(response_id, str) else False
    )
    return tuple(
        candidate
        for candidate in (
            unified_batch_id if isinstance(unified_batch_id, str) else None,
            decoded_response_id or None,
            response_id
            if isinstance(response_id, str)
            and not decoded_response_id
            and response_id.startswith(SpecialEnums.LITELM_MANAGED_FILE_ID_PREFIX.value)
            else None,
        )
        if candidate
    )


def _model_id_for_batch_response(
    response: "LiteLLMBatch",
    unified_batch_id: str | Literal[False] | None,
) -> str | None:
    hidden_params: Final = getattr(response, "_hidden_params", None) or {}
    model_id: Final = hidden_params.get("model_id")
    if model_id:
        return model_id
    return next(
        (
            candidate_model_id
            for candidate in _batch_response_model_id_candidates(response, unified_batch_id)
            if (candidate_model_id := get_model_id_from_unified_batch_id(candidate))
        ),
        None,
    )


def _model_name_for_batch_response(response: "LiteLLMBatch") -> str | None:
    hidden_params: Final = getattr(response, "_hidden_params", None) or {}
    unified_file_id: Final = hidden_params.get("unified_file_id")
    return resolve_managed_output_file_model_name(
        unified_input_file_id=unified_file_id
        if isinstance(unified_file_id, str)
        else getattr(response, "input_file_id", None),
        fallback_model_name=hidden_params.get("model_name"),
    )


def _batch_owner_auth_from_db_object(db_batch_object: object) -> "UserAPIKeyAuth | None":
    from litellm.proxy._types import UserAPIKeyAuth

    created_by: Final = getattr(db_batch_object, "created_by", None)
    if not isinstance(created_by, str) or not created_by:
        return None
    raw_team_id: Final = getattr(db_batch_object, "team_id", None)
    return UserAPIKeyAuth(user_id=created_by, team_id=raw_team_id if isinstance(raw_team_id, str) else None)


async def resolve_input_file_id_to_unified(response: "LiteLLMBatch", prisma_client: "PrismaClient | None") -> None:
    """
    If the batch response contains a raw provider input_file_id (not already a
    unified ID), look up the corresponding unified file ID from the managed file
    table and replace it in-place.
    """
    if (
        hasattr(response, "input_file_id")
        and response.input_file_id
        and not is_base64_encoded_unified_file_id(response.input_file_id)
        and prisma_client
    ):
        try:
            managed_file: Final = await ManagedFileRepository(prisma_client).table.find_first(
                where={"flat_model_file_ids": {"has": response.input_file_id}}
            )
            if managed_file:
                response.input_file_id = managed_file.unified_file_id
        except Exception:
            pass


async def resolve_output_file_ids_to_unified(response: "LiteLLMBatch", prisma_client: "PrismaClient | None") -> None:
    """
    If the batch response contains raw provider output_file_id or error_file_id
    (not already unified IDs), look up the corresponding unified file IDs from
    the managed file table and replace them in-place.
    """
    if not prisma_client:
        return
    for attr in ("output_file_id", "error_file_id"):
        raw_id = attribute_or_none(response, attr)
        if not raw_id or is_base64_encoded_unified_file_id(raw_id):
            continue
        try:
            managed_file = await ManagedFileRepository(prisma_client).table.find_first(
                where={"flat_model_file_ids": {"has": raw_id}}
            )
            if managed_file:
                setattr(response, attr, managed_file.unified_file_id)
        except Exception:
            pass


async def map_raw_file_ids_to_unified(
    raw_file_ids: frozenset[str], prisma_client: "PrismaClient | None"
) -> Mapping[str, str]:
    if not raw_file_ids or not prisma_client:
        return MappingProxyType({})
    managed_files: Final = await ManagedFileRepository(prisma_client).table.find_many(
        where={"flat_model_file_ids": {"hasSome": sorted(raw_file_ids)}}
    )
    return MappingProxyType(
        {
            raw_id: managed_file.unified_file_id
            for managed_file in managed_files
            for raw_id in managed_file.flat_model_file_ids
            if raw_id in raw_file_ids
        }
    )


def apply_unified_file_ids(response: "LiteLLMBatch", unified_id_by_raw_id: Mapping[str, str]) -> None:
    for file_attr, raw_id in (
        ("input_file_id", getattr(response, "input_file_id", None)),
        ("output_file_id", getattr(response, "output_file_id", None)),
        ("error_file_id", getattr(response, "error_file_id", None)),
    ):
        if isinstance(raw_id, str) and raw_id in unified_id_by_raw_id:
            setattr(response, file_attr, unified_id_by_raw_id[raw_id])


async def ensure_batch_response_managed_file_ids(
    response: "LiteLLMBatch",
    managed_files_obj: object | None,
    prisma_client: "PrismaClient | None",
    verbose_proxy_logger: logging.Logger,
    user_api_key_dict: "UserAPIKeyAuth | None" = None,
    db_batch_object: object | None = None,
    unified_batch_id: str | Literal[False] | None = None,
    *,
    fetch_provider_details: bool = True,
) -> None:
    """Normalize batch file IDs and register output and error file metadata."""
    await resolve_input_file_id_to_unified(response, prisma_client)
    await resolve_output_file_ids_to_unified(response, prisma_client)

    if not isinstance(managed_files_obj, ManagedBatchOutputFileWriter):
        return

    model_id: Final = _model_id_for_batch_response(response, unified_batch_id)
    if not model_id:
        return

    model_name: Final = _model_name_for_batch_response(response)

    owner_auth: Final = _batch_owner_auth_from_db_object(db_batch_object) if db_batch_object is not None else None
    effective_auth: Final = owner_auth if owner_auth is not None else user_api_key_dict
    if effective_auth is None:
        return

    for file_attr, raw_file_id in (
        ("output_file_id", response.output_file_id),
        ("error_file_id", response.error_file_id),
    ):
        if not raw_file_id or is_base64_encoded_unified_file_id(raw_file_id):
            continue
        try:
            new_unified_file_id = managed_files_obj.get_unified_output_file_id(
                output_file_id=raw_file_id,
                model_id=model_id,
                model_name=model_name,
            )
            await managed_files_obj.store_batch_output_file(
                unified_file_id=new_unified_file_id,
                provider_file_id=raw_file_id,
                model_id=model_id,
                model_name=model_name,
                owner=effective_auth,
                litellm_parent_otel_span=effective_auth.parent_otel_span,
                size_bytes=None,
                fetch_provider_details=fetch_provider_details,
            )
            setattr(response, file_attr, new_unified_file_id)
            verbose_proxy_logger.debug("Converted batch %s %r to managed ID before DB write", file_attr, raw_file_id)
        except Exception as e:
            verbose_proxy_logger.warning(
                "Failed to convert batch %s=%r to managed ID before DB write: %s", file_attr, raw_file_id, e
            )


async def get_batch_from_database(
    batch_id: str,
    unified_batch_id: str | Literal[False],
    managed_files_obj: object | None,
    prisma_client: "PrismaClient | None",
    verbose_proxy_logger: logging.Logger,
):
    """
    Try to retrieve batch object from ManagedObjectTable for consistent state.

    Args:
        batch_id: The batch ID (may be unified/encoded)
        unified_batch_id: Result from _is_base64_encoded_unified_file_id()
        managed_files_obj: The managed_files proxy hook object
        prisma_client: Prisma database client
        verbose_proxy_logger: Logger instance

    Returns:
        Tuple of (db_batch_object, response_batch)
        - db_batch_object: Raw database object (or None)
        - response_batch: Parsed LiteLLMBatch object (or None)
    """
    import json

    from litellm.types.utils import LiteLLMBatch

    if managed_files_obj is None or not unified_batch_id:
        return None, None

    try:
        if not prisma_client:
            return None, None

        db_batch_object: Final = await ManagedObjectRepository(prisma_client).table.find_first(
            where={"unified_object_id": batch_id}
        )

        if not db_batch_object or not db_batch_object.file_object:
            return None, None

        # Parse the batch object from database
        file_object: Final = cast(  # cast-ok: prisma types the Json column as str; reads return the decoded value
            "Mapping[str, object] | str", db_batch_object.file_object
        )
        batch_data: Final = json.loads(file_object) if isinstance(file_object, str) else file_object
        response: Final = LiteLLMBatch.model_validate(batch_data)
        response.id = batch_id

        # The stored batch object may have raw provider file IDs. Register any missing
        # managed-file rows and normalize output/error IDs before returning.
        await ensure_batch_response_managed_file_ids(
            response=response,
            managed_files_obj=managed_files_obj,
            prisma_client=prisma_client,
            verbose_proxy_logger=verbose_proxy_logger,
            db_batch_object=db_batch_object,
            unified_batch_id=unified_batch_id,
        )

        verbose_proxy_logger.debug(
            "Retrieved batch %s from ManagedObjectTable with status=%s", batch_id, response.status
        )

        return db_batch_object, response

    except Exception as e:
        verbose_proxy_logger.warning(
            "Failed to retrieve batch from ManagedObjectTable: %s, falling back to provider", e
        )
        return None, None


class _BatchCostJobScheduler(Protocol):
    def get_job(self, job_id: str, /) -> object: ...


def batch_cost_poller_is_active() -> bool:
    """
    Whether the CheckBatchCost poller will account for a managed batch's cost itself.

    False whenever the poller cannot be relied on: polling disabled by config, the job
    absent from the scheduler because the enterprise import failed, or the poller not
    yet having confirmed that the batch_processed column exists. That last condition
    matters because the poller needs the column both to find outstanding batches and to
    mark them accounted; without it the poller falls back to a query that excludes
    terminal statuses, so a batch the retrieve path has already marked complete becomes
    invisible to it. Defaulting to False until the poller confirms support keeps the
    retrieve path accounting in exactly the cases the poller would drop the batch.
    """
    return _active_batch_cost_poller() is not None


def _active_batch_cost_poller() -> object | None:
    from litellm.constants import PROXY_BATCH_POLLING_ENABLED

    if not PROXY_BATCH_POLLING_ENABLED:
        return None
    try:
        import litellm.proxy.proxy_server as proxy_server_module

        scheduler: Final[_BatchCostJobScheduler | None] = getattr(proxy_server_module, "scheduler", None)
        if scheduler is None:
            return None
        job: Final = scheduler.get_job("check_batch_cost_job")
        if job is None:
            return None
        poller: Final[object] = getattr(getattr(job, "func", None), "__self__", None)
        return poller if getattr(poller, "batch_processed_support_confirmed", False) is True else None
    except Exception:  # noqa: BLE001  # scheduler backends raise varied types from get_job; an unreadable scheduler means the poller cannot be relied on
        return None


@runtime_checkable
class _UnmanagedBatchCostPoller(Protocol):
    @property
    def tracks_unmanaged_batch_cost(self) -> bool: ...

    def owns_unmanaged_batch_cost(self, job: "LiteLLM_ManagedObjectTable", /) -> bool: ...


async def batch_cost_poller_owns_unmanaged_batch(batch_id: str, prisma_client: "PrismaClient | None") -> bool:
    poller: Final = _active_batch_cost_poller()
    if prisma_client is None or not isinstance(poller, _UnmanagedBatchCostPoller):
        return False
    if not poller.tracks_unmanaged_batch_cost:
        return False
    try:
        batch_row: Final = await ManagedObjectRepository(prisma_client).table.find_first(
            where={"unified_object_id": batch_id, "file_purpose": "batch"}
        )
    except Exception as e:  # noqa: BLE001  # prisma raises its own hierarchy; an unreadable row leaves the retrieve to bill the batch as before
        verbose_proxy_logger.warning("Could not read unmanaged batch %s, so its retrieve bills it: %s", batch_id, e)
        return False
    return batch_row is not None and poller.owns_unmanaged_batch_cost(batch_row)


class _CostRowBreakdown(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_cost: float | None = None
    output_cost: float | None = None


class _CostRowMetadata(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    usage_object: Mapping[str, object] | None = None
    batch_successful_requests: int | None = None
    batch_failed_requests: int | None = None


def _charge_held_by_cost_row(cost_row: "LiteLLM_SpendLogs") -> RecordedBatchCost | None:
    row_metadata: Final = _CostRowMetadata.model_validate(cost_row.metadata or {})
    surcharges: Final = row_metadata.model_extra or {}
    cost_breakdown: Final = _CostRowBreakdown.model_validate(surcharges.get("cost_breakdown") or {})
    batch_cost: Final = (
        cost_row.spend
        - customer_margin_share_of_spend(surcharges, cost_row.spend)
        - guardrail_share_of_spend(surcharges, cost_row.spend)
    )
    if batch_cost <= 0:
        return None
    return RecordedBatchCost(
        cost=batch_cost,
        model=cost_row.model,
        prompt_tokens=cost_row.prompt_tokens,
        completion_tokens=cost_row.completion_tokens,
        total_tokens=cost_row.total_tokens,
        usage_object=row_metadata.usage_object or None,
        successful_requests=row_metadata.batch_successful_requests,
        failed_requests=row_metadata.batch_failed_requests,
        prompt_cost=cost_breakdown.input_cost,
        completion_cost=cost_breakdown.output_cost,
    )


async def recorded_unmanaged_batch_cost(
    batch_id: str, prisma_client: "PrismaClient | None", team_id: str | None
) -> RecordedBatchCost | None:
    if prisma_client is None:
        return None
    try:
        cost_row: Final = await SpendLogsRepository(prisma_client).table.find_unique(
            where={"request_id": f"{batch_id}{BATCH_COST_REQUEST_ID_SUFFIX}"}
        )
    except Exception as e:  # noqa: BLE001  # prisma raises its own hierarchy; an unreadable row leaves the retrieve to price the batch as before
        verbose_proxy_logger.warning(
            "Could not read the batch cost row, so its retrieve prices it (%s)", type(e).__name__
        )
        return None
    if cost_row is None or cost_row.call_type != CallTypes.aretrieve_batch.value or cost_row.status != "success":
        return None
    if cost_row.model == "" or cost_row.total_tokens <= 0:
        return None
    if (cost_row.team_id or None) != (team_id or None):
        return None
    try:
        return _charge_held_by_cost_row(cost_row)
    except ValidationError as e:
        verbose_proxy_logger.warning(
            "Could not read the cost row metadata of batch %s, so its retrieve prices it (%d validation errors)",
            batch_id,
            e.error_count(),
        )
        return None


def created_batch_endpoint(provider_batch: "LiteLLMBatch", stored_batch: "LiteLLMBatch | None") -> str:
    if stored_batch is None or not stored_batch.endpoint:
        return provider_batch.endpoint
    provider_named_the_endpoint: Final = provider_batch.endpoint not in ("", "/v1/chat/completions")
    return provider_batch.endpoint if provider_named_the_endpoint else stored_batch.endpoint


def _completed_batch_safe_to_retire(response: "LiteLLMBatch") -> bool:
    """Whether a "completed" batch may be retired from cost recovery.

    ``batch_processed=True`` is the sole re-pickup gate for CheckBatchCost's
    cost-recovery poller, so setting it retires the batch permanently. A batch can
    reach ``status="completed"`` while ``output_file_id`` is still ``None`` (the
    provider response briefly lags before the output id populates). Retiring in that
    window loses the spend record forever. Retire only once we can prove there is
    nothing left to recover: the output file has actually arrived, or the provider
    reported a positive total with zero successful request lines, proving it
    enumerated the batch and none succeeded. A zero or unknown total means counts
    are unreported, so stay eligible and let the next poller pass revisit it. (#37713)
    """
    return batch_cost_is_final(response)


async def update_batch_in_database(
    batch_id: str,
    unified_batch_id: str | Literal[False],
    response: "LiteLLMBatch",
    managed_files_obj: object | None,
    prisma_client: "PrismaClient | None",
    verbose_proxy_logger: logging.Logger,
    db_batch_object: "LiteLLM_ManagedObjectTable | None" = None,
    operation: str = "update",
    user_api_key_dict: "UserAPIKeyAuth | None" = None,
    poller_owns_accounting: bool | None = None,
):
    """
    Update batch status and object in ManagedObjectTable.

    Args:
        batch_id: The batch ID (unified/encoded)
        unified_batch_id: Result from _is_base64_encoded_unified_file_id()
        response: The batch response object with updated state
        managed_files_obj: The managed_files proxy hook object
        prisma_client: Prisma database client
        verbose_proxy_logger: Logger instance
        db_batch_object: Optional existing database object; fetched by unified_object_id when omitted
        operation: Description of operation ("update", "cancel", etc.)
        user_api_key_dict: Optional auth context for creating managed file IDs
        poller_owns_accounting: Whether the caller already decided that the cost poller
            owns this batch's accounting. Callers that suppress their own inline
            accounting must pass the same decision they acted on, because re-deciding
            here can observe a poller that became usable in between and leave the batch
            unmarked after it was already accounted for, billing it twice. Left None by
            callers that record no cost themselves.
    """
    import litellm.utils

    if managed_files_obj is None or not unified_batch_id:
        return

    try:
        if not prisma_client:
            return

        effective_db_batch_object: Final = (
            db_batch_object
            if db_batch_object is not None
            else await ManagedObjectRepository(prisma_client).table.find_first(where={"unified_object_id": batch_id})
        )

        # Always normalize the response's file IDs to unified managed IDs
        # (mutates in place) so the caller returns unified IDs to the user
        # even when we skip the DB update below for an unchanged status.
        await ensure_batch_response_managed_file_ids(
            response=response,
            managed_files_obj=managed_files_obj,
            prisma_client=prisma_client,
            verbose_proxy_logger=verbose_proxy_logger,
            user_api_key_dict=user_api_key_dict,
            db_batch_object=effective_db_batch_object,
            unified_batch_id=unified_batch_id,
        )

        # Only update if status has changed (when db_batch_object is provided)
        if effective_db_batch_object and response.status == effective_db_batch_object.status:
            return

        if effective_db_batch_object:
            verbose_proxy_logger.info(
                "Updating batch %s status from %s to %s", batch_id, effective_db_batch_object.status, response.status
            )
        else:
            verbose_proxy_logger.info("Updating batch %s status to %s after %s", batch_id, response.status, operation)

        # Normalize status for database storage
        db_status: Final = response.status if response.status != "completed" else "complete"

        poller_owns: Final = batch_cost_poller_is_active() if poller_owns_accounting is None else poller_owns_accounting
        keep_stored_status: Final = poller_owns and db_status in UNPOLLED_BATCH_STATUSES

        update_data: Final[dict[str, object]] = {
            **({} if keep_stored_status else {"status": db_status}),
            "file_object": response.model_dump_json(),
            "updated_at": litellm.utils.get_utc_datetime(),
        }

        if db_status == "complete" and not poller_owns and _completed_batch_safe_to_retire(response):
            update_data["batch_processed"] = True

        try:
            await ManagedObjectRepository(prisma_client).table.update(
                where={"unified_object_id": batch_id},
                data=update_data,
            )
        except Exception as col_err:
            # If the batch_processed column doesn't exist (old schema),
            # retry without it so the status update still succeeds.
            err_str: Final = str(col_err).lower()
            if "batch_processed" in err_str and update_data.get("batch_processed") is not None:
                verbose_proxy_logger.warning(
                    "batch_processed column not found, retrying update without it: %s", col_err
                )
                update_data.pop("batch_processed", None)
                await ManagedObjectRepository(prisma_client).table.update(
                    where={"unified_object_id": batch_id},
                    data=update_data,
                )
            else:
                raise
    except Exception as e:
        verbose_proxy_logger.error("Failed to update batch status in ManagedObjectTable: %s", e)
