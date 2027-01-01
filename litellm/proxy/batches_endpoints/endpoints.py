######################################################################

#                          /v1/batches Endpoints


######################################################################
import asyncio
import os
from collections.abc import Mapping, MutableMapping
from datetime import datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol, cast

from fastapi import APIRouter, Depends, HTTPException, Path, Request, Response
from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.batches.batch_utils import RecordedBatchCost
from litellm.batches.main import CancelBatchRequest, RetrieveBatchRequest
from litellm.constants import (
    BATCH_COST_REPORTED_ELSEWHERE_METADATA_KEY,
    BATCH_COST_SETTLED_UNDER_METADATA_KEY,
    UNMANAGED_BATCH_BILLED_BY_COST_POLLER_METADATA_KEY,
)
from litellm.litellm_core_utils.core_helpers import attribute_or_none, has_attributes, int_of, iter_items
from litellm.litellm_core_utils.hidden_params import get_hidden_params, set_hidden_param
from litellm.llms.bedrock.batches.handler import bedrock_batch_job_region, is_bedrock_batch_job_arn
from litellm.llms.openai.workload_identity import resolve_openai_workload_identity_config
from litellm.proxy._types import *
from litellm.proxy.auth.auth_utils import enforce_team_s3_bucket_allowlist
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.batches_endpoints.common_utils import validate_batch_list_limit
from litellm.proxy.batches_endpoints.litellm_executed_batches import (
    LITELLM_EXECUTED_BATCH_UPLOAD_GUIDANCE,
    LiteLLMExecutedBatchRunner,
    ManagedBatchStore,
    batch_error,
    executed_batch_runner_lost,
    litellm_executed_provider_for,
    resolve_litellm_executed_provider,
)
from litellm.proxy.common_request_processing import (
    ProxyBaseLLMRequestProcessing,
    log_llm_api_exception,
    request_litellm_call_id,
)
from litellm.proxy.common_utils.callback_utils import sanitize_openai_provider_metadata
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    read_request_body,
)
from litellm.proxy.common_utils.openai_endpoint_utils import (
    get_custom_llm_provider_from_request_headers,
    get_custom_llm_provider_from_request_query,
)
from litellm.proxy.common_utils.openai_error_payload import with_notice_when_the_file_or_batch_create_may_exist
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
from litellm.proxy.openai_files_endpoints.common_utils import (  # noqa: F401  # legacy module exports
    BATCH_CREATE_HIDDEN_PARAM,
    BATCH_CREATE_MODEL_HIDDEN_PARAM,
    BATCH_CREATE_PROVIDER_HIDDEN_PARAM,
    _is_base64_encoded_unified_file_id,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    add_deployment_model_info,
    apply_team_provider_credentials,
    authorize_model_for_key,
    batch_charged_under_any_id,
    batch_cost_already_charged,
    batch_cost_poller_is_active,
    batch_cost_poller_owns_unmanaged_batch,
    cost_poller_accounts_for_managed_batch,
    created_batch_endpoint,
    decode_model_from_file_id,
    encode_batch_response_ids,
    encode_file_id_with_model,
    ensure_batch_response_managed_file_ids,
    get_authorized_credentials_for_model,
    get_batch_from_database,
    get_batch_id_from_unified_batch_id,
    get_model_id_from_unified_batch_id,
    get_models_from_unified_file_id,
    get_original_file_id,
    is_base64_encoded_unified_file_id,
    is_litellm_executed_batch,
    keep_batch_create_receipt,
    managed_batch_counterpart_id,
    model_encoded_id_batch_was_created_as,
    model_names_served_for_provider,
    prepare_data_with_credentials,
    recorded_unmanaged_batch_cost,
    update_batch_in_database,
    validate_managed_id_requirement,
)
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.batch_attribution import request_tags_from_request_data
from litellm.proxy.route_llm_request import raise_if_required_body_param_missing
from litellm.proxy.utils import PrismaClient, ProxyLogging, handle_exception_on_proxy, is_known_model
from litellm.repositories.managed_batch_repository import ManagedBatchRepository
from litellm.repositories.managed_file_repository import ManagedFileRepository
from litellm.router import Router
from litellm.types.llms.openai import LiteLLMBatchCreateRequest
from litellm.types.utils import CallTypes, LiteLLMBatch, LLMResponseTypes

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ManagedObjectTable

router: Final = APIRouter()
_REQUEST_BODY_ADAPTER: Final = TypeAdapter(Mapping[str, object])
_JSON_VALUE_ADAPTER: Final = TypeAdapter(object)


class _UserBatchLister(Protocol):
    async def list_user_batches(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        limit: int | None = None,
        after: str | None = None,
        provider: str | None = None,
        target_model_names: str | None = None,
        llm_router: Router | None = None,
    ) -> Mapping[str, object]: ...


def _hidden_param_string(hidden_params: Mapping[str, object], key: str) -> str:
    value: Final = hidden_params.get(key)
    return value if isinstance(value, str) else ""


def _require_batch_response(response: LLMResponseTypes) -> LiteLLMBatch:
    if not isinstance(response, LiteLLMBatch):
        raise TypeError("Batch endpoint received a non-batch response")
    return response


def _litellm_executed_batch_runner(llm_router: Router, proxy_logging_obj: ProxyLogging) -> LiteLLMExecutedBatchRunner:
    from litellm.proxy.proxy_server import general_settings, prisma_client

    managed_files: Final = proxy_logging_obj.get_proxy_hook("managed_files")
    if prisma_client is None or not isinstance(managed_files, ManagedBatchStore):
        raise batch_error(
            400,
            "LiteLLM-executed batches need a database: set DATABASE_URL so LiteLLM can keep the batch and its files",
        )
    return LiteLLMExecutedBatchRunner(
        llm_router=llm_router,
        prisma_client=prisma_client,
        managed_files=managed_files,
        batches=ManagedBatchRepository(prisma_client),
        proxy_logging_obj=proxy_logging_obj,
        general_settings=general_settings,
    )


async def _batch_from_database(
    batch_id: str,
    unified_batch_id: str | Literal[False],
    executed_batch: bool,
    managed_files_obj: object,
    prisma_client: PrismaClient | None,
    llm_router: Router | None,
    proxy_logging_obj: ProxyLogging,
    user_api_key_dict: UserAPIKeyAuth,
) -> tuple["LiteLLM_ManagedObjectTable | None", LiteLLMBatch | None]:
    row, batch = await get_batch_from_database(
        batch_id=batch_id,
        unified_batch_id=unified_batch_id,
        managed_files_obj=managed_files_obj,
        prisma_client=prisma_client,
        verbose_proxy_logger=verbose_proxy_logger,
    )
    updated_at: Final[object] = getattr(row, "updated_at", None)
    if not executed_batch or batch is None or llm_router is None or not isinstance(updated_at, datetime):
        return row, batch
    if not executed_batch_runner_lost(batch.status, updated_at):
        return row, batch
    runner: Final = _litellm_executed_batch_runner(llm_router, proxy_logging_obj)
    return row, await runner.fail_abandoned(batch, user_api_key_dict)


async def _raise_when_input_file_must_be_managed(model: str, credentials: Mapping[str, object]) -> None:
    if await litellm_executed_provider_for(credentials) is None:
        return
    raise batch_error(
        400,
        f"Batches for {model} run inside LiteLLM, so the input file must be a LiteLLM managed file: "
        f"{LITELLM_EXECUTED_BATCH_UPLOAD_GUIDANCE}",
    )


def _raise_when_routing_headers_disagree(request: Request, body_model: object) -> None:
    if (isinstance(body_model, str) and body_model) or request.query_params.get("model"):
        return
    if len(frozenset(request.headers.getlist("x-litellm-model"))) < 2:
        return
    raise batch_error(400, "Send one x-litellm-model header. This request has several naming different models")


def _litellm_metadata_of(data: MutableMapping[str, object]) -> MutableMapping[str, object]:
    """The request's litellm_metadata mapping, created on the request when it carries none.

    The success handler reads this mapping, so a flag or a model group set here has to live
    inside it rather than beside it.
    """
    existing: Final = data.get("litellm_metadata")
    if isinstance(existing, MutableMapping):
        return existing
    created: Final[dict[str, object]] = {}  # mutable-ok: the logging layer copies and extends this mapping
    data["litellm_metadata"] = created  # rebind-ok: the success handler reads the request's own mapping
    return created


async def _batch_cost_reported_elsewhere(
    batch_id: str,
    unified_batch_id: str | Literal[False],
    model_from_id: str | None,
    managed_counterpart_id: str | None,
    requested_provider: str | None,
    llm_router: Router | None,
    prisma_client: PrismaClient | None,
) -> bool:
    if model_from_id is not None:
        return await _model_encoded_batch_cost_reported_elsewhere(batch_id, prisma_client)
    counterpart_ids: Final = () if managed_counterpart_id is None else (managed_counterpart_id,)
    if unified_batch_id:
        return await batch_cost_already_charged(batch_id, counterpart_ids, prisma_client)
    if managed_counterpart_id is not None and await cost_poller_accounts_for_managed_batch(batch_id, prisma_client):
        return True
    return await batch_charged_under_any_id(
        batch_id,
        managed_counterpart_id,
        model_names_served_for_provider(llm_router, requested_provider),
        prisma_client,
    )


async def _managed_counterpart_of_read(
    batch_id: str,
    unified_batch_id: str | Literal[False],
    model_from_id: str | None,
    accounting_provider: str | None,
    llm_router: Router | None,
    prisma_client: PrismaClient | None,
) -> str | None:
    if model_from_id is not None:
        return None
    managed_batch_id: Final = await managed_batch_counterpart_id(batch_id, unified_batch_id, prisma_client)
    if managed_batch_id is not None or unified_batch_id:
        return managed_batch_id
    return await model_encoded_id_batch_was_created_as(
        batch_id, model_names_served_for_provider(llm_router, accounting_provider), prisma_client
    )


def _batch_cost_row_metadata(
    batch_id: str,
    unified_batch_id: str | Literal[False],
    managed_counterpart_id: str | None,
    raw_reads_rebuild_model_encoded_id: bool,
) -> Mapping[str, object]:
    proxy_batch_id: Final = (
        batch_id if unified_batch_id or raw_reads_rebuild_model_encoded_id else managed_counterpart_id
    )
    if _deployment_of_managed_batch(proxy_batch_id) is None:
        return MappingProxyType({})
    return MappingProxyType({BATCH_COST_SETTLED_UNDER_METADATA_KEY: proxy_batch_id})


def _deployment_of_managed_batch(managed_batch_id: str | None) -> str | None:
    if managed_batch_id is None:
        return None
    unified_batch_id: Final = is_base64_encoded_unified_file_id(managed_batch_id)
    if unified_batch_id:
        return get_model_id_from_unified_batch_id(unified_batch_id)
    return decode_model_from_file_id(managed_batch_id)


async def _model_encoded_batch_cost_reported_elsewhere(batch_id: str, prisma_client: PrismaClient | None) -> bool:
    raw_batch_id: Final = get_original_file_id(batch_id)
    if await cost_poller_accounts_for_managed_batch(raw_batch_id, prisma_client):
        return True
    return await batch_cost_already_charged(batch_id, (raw_batch_id,), prisma_client)


def _model_encoded_batch_for_client(
    provider_batch: LiteLLMBatch, model_from_id: str, raw_reads_rebuild_its_id: bool
) -> LiteLLMBatch:
    client_batch: Final = provider_batch if raw_reads_rebuild_its_id else provider_batch.model_copy()
    encode_batch_response_ids(client_batch, model=model_from_id)
    return client_batch


def _requested_provider(value: object) -> str | None:
    if value is None or isinstance(value, str):
        return value
    raise batch_error(400, f"custom_llm_provider must be a string, got {type(value).__name__}")


async def _batch_accounting_metadata(
    batch_id: str, unified_batch_id: str | Literal[False], prisma_client: PrismaClient | None
) -> Mapping[str, object]:
    poller_owns_unmanaged_batch: Final = not unified_batch_id and await batch_cost_poller_owns_unmanaged_batch(
        batch_id, prisma_client
    )
    if poller_owns_unmanaged_batch:
        return {"batch_ignore_default_logging": True, UNMANAGED_BATCH_BILLED_BY_COST_POLLER_METADATA_KEY: True}
    if unified_batch_id:
        return {"batch_ignore_default_logging": True} if batch_cost_poller_is_active() else {}
    return {}


async def _batch_read_accounting(
    batch_id: str,
    unified_batch_id: str | Literal[False],
    model_from_id: str | None,
    managed_counterpart_id: str | None,
    accounting_provider: str | None,
    team_id: str | None,
    llm_router: Router | None,
    prisma_client: PrismaClient | None,
) -> tuple[Mapping[str, object], RecordedBatchCost | None]:
    accounting_metadata: Final = await _batch_accounting_metadata(batch_id, unified_batch_id, prisma_client)
    if accounting_metadata:
        return accounting_metadata, None
    recorded_cost: Final = (
        None if unified_batch_id else await recorded_unmanaged_batch_cost(batch_id, prisma_client, team_id)
    )
    read_settles_under_its_own_id: Final = _deployment_of_managed_batch(managed_counterpart_id) is None
    if recorded_cost is not None and read_settles_under_its_own_id:
        return accounting_metadata, recorded_cost
    if await _batch_cost_reported_elsewhere(
        batch_id,
        unified_batch_id,
        model_from_id,
        managed_counterpart_id,
        accounting_provider,
        llm_router,
        prisma_client,
    ):
        return MappingProxyType({BATCH_COST_REPORTED_ELSEWHERE_METADATA_KEY: True}), None
    return accounting_metadata, None


def _raise_not_found_when_openai_fallback_unservable(
    requested_provider: "str | None",
    data: Mapping[str, object],
    not_found_message: str,
) -> None:
    if requested_provider is not None:
        return
    if data.get("api_key") or litellm.api_key or litellm.openai_key or os.getenv("OPENAI_API_KEY"):
        return
    if resolve_openai_workload_identity_config(api_key=None, api_base=None, litellm_params=data) is not None:
        return
    raise ProxyException(
        message=not_found_message,
        type="invalid_request_error",
        param=None,
        code=404,
    )


async def _resolve_managed_input_file_storage_url(input_file_id: str) -> "str | None":
    """Resolve a managed (unified) input_file_id to its backend storage_url.

    Provider batch handlers (e.g. Vertex AI, which parses a `publishers/`
    segment out of the file URI) need a real storage location; the opaque
    unified token crashes them. Returns None whenever a storage_url cannot be
    produced (no database, lookup error, no managed-file row, or a row without
    a storage_url yet) so callers fall back to dispatching the original id,
    which the managed-files deployment hook still maps. This adds resolution
    without changing behavior on any path that did not resolve before.
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return None
    try:
        db_file = await ManagedFileRepository(prisma_client).table.find_first(where={"unified_file_id": input_file_id})
    except Exception as e:
        verbose_proxy_logger.warning("create_batch: managed file lookup failed for %s: %s", input_file_id, e)
        return None
    if db_file is None:
        return None
    return db_file.storage_url or None


async def _create_provider_batch_for_managed_file(
    llm_router: Router,
    create_batch_data: LiteLLMBatchCreateRequest,
    input_file_id: str,
    unified_file_id: str,
) -> LiteLLMBatch:
    resolved_storage_url: Final = await _resolve_managed_input_file_storage_url(input_file_id)
    request: Final[LiteLLMBatchCreateRequest] = {
        **create_batch_data,
        "input_file_id": resolved_storage_url or input_file_id,
        "disable_fallbacks": True,
    }
    response: Final = await llm_router.acreate_batch(**request)
    response.input_file_id = input_file_id
    set_hidden_param(response, "unified_file_id", unified_file_id)
    return response


@router.post(
    "/{provider}/v1/batches",
    dependencies=[Depends(user_api_key_auth)],
    tags=["batch"],
)
@router.post(
    "/v1/batches",
    dependencies=[Depends(user_api_key_auth)],
    tags=["batch"],
)
@router.post(
    "/batches",
    dependencies=[Depends(user_api_key_auth)],
    tags=["batch"],
)
async def create_batch(
    request: Request,
    fastapi_response: Response,
    provider: str | None = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Create large batches of API requests for asynchronous processing.
    This is the equivalent of POST https://api.openai.com/v1/batch
    Supports Identical Params as: https://platform.openai.com/docs/api-reference/batch

    Example Curl
    ```
    curl http://localhost:4000/v1/batches \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
        -H "Content-Type: application/json" \
        -d '{
            "input_file_id": "file-abc123",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h"
    }'
    ```
    """
    from litellm.proxy.proxy_server import (
        disable_spend_logs,
        general_settings,
        general_settings_view,
        llm_router,
        prisma_client,
        proxy_config,
        proxy_logging_obj,
        version,
    )

    data: dict = {}
    try:
        data = await read_request_body(request=request)  # rebind-ok: pre-existing rebinding on a rename-only line
        enforce_team_s3_bucket_allowlist(
            request_body=_REQUEST_BODY_ADAPTER.validate_python(data),
            general_settings=general_settings_view(),
            llm_router=llm_router,
            team_metadata=user_api_key_dict.team_metadata,
            team_id=user_api_key_dict.team_id,
            admits_stored_credential_name=user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN,
        )
        _raise_when_routing_headers_disagree(request, data.get("model"))
        verbose_proxy_logger.debug(
            "Request received by LiteLLM:\n%s",
            json.dumps(data, indent=4),
        )
        # Resolved even with no response cache yet, so rows stay partitioned if caching starts mid-batch.
        cache_partition: Final = LiteLLMProxyRequestSetup.get_configured_exact_cache_partition(
            user_api_key_dict, proxy_config
        )
        base_llm_response_processor: Final = ProxyBaseLLMRequestProcessing(data=data)
        (
            data,
            litellm_logging_obj,
        ) = await base_llm_response_processor.common_processing_pre_call_logic(
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_logging_obj=proxy_logging_obj,
            proxy_config=proxy_config,
            route_type="acreate_batch",
        )
        data["metadata"] = sanitize_openai_provider_metadata(data.get("metadata"))

        raise_if_required_body_param_missing(route_type="acreate_batch", data=data, llm_router=llm_router)

        ## check if model is a loadbalanced model
        router_model: str | None = None
        is_router_model = False
        if litellm.enable_loadbalancing_on_batch_endpoints is True:
            router_model = data.get("model", None)
            is_router_model = is_known_model(model=router_model, llm_router=llm_router)

        requested_provider_value: Final[object] = (
            provider
            or data.pop("custom_llm_provider", None)
            or get_custom_llm_provider_from_request_headers(request=request)
        )
        _create_batch_data: Final = LiteLLMBatchCreateRequest(**data)

        # Apply team-level batch output expiry enforcement
        team_metadata: Final = user_api_key_dict.team_metadata or {}
        enforced_batch_expiry: Final = team_metadata.get("enforced_batch_output_expires_after")
        if enforced_batch_expiry is not None:
            if "anchor" not in enforced_batch_expiry or "seconds" not in enforced_batch_expiry:
                raise HTTPException(
                    status_code=500,
                    detail={
                        "error": "Server configuration error: team metadata field 'enforced_batch_output_expires_after' is malformed - must contain 'anchor' and 'seconds' keys. Contact your team or proxy admin to fix this setting.",
                    },
                )
            if enforced_batch_expiry["anchor"] != "created_at":
                raise HTTPException(
                    status_code=500,
                    detail={
                        "error": f"Server configuration error: team metadata field 'enforced_batch_output_expires_after' has invalid anchor '{enforced_batch_expiry['anchor']}' - must be 'created_at'. Contact your team or proxy admin to fix this setting.",
                    },
                )
            _create_batch_data["output_expires_after"] = {
                "anchor": "created_at",
                "seconds": int_of(_JSON_VALUE_ADAPTER.validate_python(enforced_batch_expiry["seconds"])),
            }

        input_file_id: Final = _create_batch_data.get("input_file_id", None)
        await validate_managed_id_requirement(
            resource_id=input_file_id,
            resource_kind="file",
            user_api_key_dict=user_api_key_dict,
            managed_files_obj=proxy_logging_obj.get_proxy_hook("managed_files"),
        )
        unified_file_id: str | Literal[False] = False

        model_from_file_id = None
        if input_file_id:
            model_from_file_id = decode_model_from_file_id(input_file_id)
            unified_file_id = (  # rebind-ok: pre-existing rebinding on a rename-only line
                is_base64_encoded_unified_file_id(input_file_id)
            )

        # SCENARIO 1: File ID is encoded with model info
        if model_from_file_id is not None and input_file_id:
            credentials = await get_authorized_credentials_for_model(
                llm_router=llm_router,
                model_id=model_from_file_id,
                user_api_key_dict=user_api_key_dict,
                operation_context="batch creation (file created with model)",
            )

            original_file_id: Final = get_original_file_id(input_file_id)
            _create_batch_data["input_file_id"] = original_file_id
            prepare_data_with_credentials(
                data=_create_batch_data,
                credentials=credentials,
                keep_request_buckets=True,
            )

            # Create batch using model credentials
            response = await litellm.acreate_batch(
                custom_llm_provider=credentials["custom_llm_provider"],
                **_create_batch_data,
            )
            set_hidden_param(response, BATCH_CREATE_MODEL_HIDDEN_PARAM, model_from_file_id)

            # Encode the batch ID and related file IDs with model information
            if response and hasattr(response, "id") and response.id:
                original_batch_id: Final = response.id
                encoded_batch_id: Final = encode_file_id_with_model(
                    file_id=original_batch_id,
                    model=model_from_file_id,
                    id_type="batch",
                )
                response.id = encoded_batch_id

                if hasattr(response, "output_file_id") and response.output_file_id:
                    response.output_file_id = encode_file_id_with_model(
                        file_id=response.output_file_id, model=model_from_file_id
                    )

                if hasattr(response, "error_file_id") and response.error_file_id:
                    response.error_file_id = encode_file_id_with_model(
                        file_id=response.error_file_id, model=model_from_file_id
                    )

                verbose_proxy_logger.debug(
                    "Created batch using model: %s, original_batch_id: %s, encoded: %s",
                    model_from_file_id,
                    original_batch_id,
                    encoded_batch_id,
                )

            response.input_file_id = input_file_id

        elif litellm.enable_loadbalancing_on_batch_endpoints is True and is_router_model and router_model is not None:
            if llm_router is None:
                raise HTTPException(
                    status_code=500,
                    detail={"error": "LLM Router not initialized. Ensure models added to proxy."},
                )

            response = await llm_router.acreate_batch(**_create_batch_data)
        elif (
            unified_file_id and input_file_id
        ):  # litellm_proxy:application/octet-stream;unified_id,c4843482-b176-4901-8292-7523fd0f2c6e;target_model_names,gpt-4o-mini
            target_model_names: Final = get_models_from_unified_file_id(unified_file_id)
            ## EXPECTS 1 MODEL
            if len(target_model_names) != 1:
                raise HTTPException(
                    status_code=400,
                    detail={"error": f"Expected 1 model, got {len(target_model_names)}"},
                )
            model: Final = target_model_names[0]
            await authorize_model_for_key(model_id=model, llm_router=llm_router, user_api_key_dict=user_api_key_dict)
            _create_batch_data["model"] = model

            if llm_router is None:
                raise HTTPException(
                    status_code=500,
                    detail={"error": "LLM Router not initialized. Ensure models added to proxy."},
                )

            executed_provider: Final = await resolve_litellm_executed_provider(
                llm_router, model, user_api_key_dict.team_id
            )
            response = (
                await _litellm_executed_batch_runner(llm_router, proxy_logging_obj).create(
                    create_request=_create_batch_data,
                    unified_input_file_id=input_file_id,
                    model=model,
                    provider=executed_provider,
                    user_api_key_dict=user_api_key_dict,
                    request_tags=request_tags_from_request_data(_create_batch_data),
                    cache_partition=cache_partition,
                )
                if executed_provider is not None
                else await _create_provider_batch_for_managed_file(
                    llm_router, _create_batch_data, input_file_id, unified_file_id
                )
            )
        else:
            # Check if model specified via header/query/body param
            model_param: Final = (
                _create_batch_data.get("model")
                or request.query_params.get("model")
                or request.headers.get("x-litellm-model")
            )

            # SCENARIO 2 & 3: Model from header/query OR custom_llm_provider fallback
            if model_param:
                # SCENARIO 2: Use model-based routing from header/query/body
                credentials = await get_authorized_credentials_for_model(
                    llm_router=llm_router,
                    model_id=model_param,
                    user_api_key_dict=user_api_key_dict,
                    operation_context="batch creation",
                )
                await _raise_when_input_file_must_be_managed(model_param, credentials)

                prepare_data_with_credentials(
                    data=_create_batch_data,
                    credentials=credentials,
                    keep_request_buckets=True,
                )

                # Create batch using model credentials
                response = await litellm.acreate_batch(
                    custom_llm_provider=credentials["custom_llm_provider"],
                    **_create_batch_data,
                )

                encode_batch_response_ids(response, model=model_param)
                set_hidden_param(response, BATCH_CREATE_MODEL_HIDDEN_PARAM, model_param)

                verbose_proxy_logger.debug("Created batch using model: %s", model_param)
            else:
                # SCENARIO 3: Fallback to custom_llm_provider (uses env variables)
                requested_provider: Final = _requested_provider(requested_provider_value)
                custom_llm_provider: Final = requested_provider or "openai"
                await apply_team_provider_credentials(
                    data=cast(dict, _create_batch_data),  # cast-ok: TypedDict is a dict at runtime
                    llm_router=llm_router,
                    user_api_key_dict=user_api_key_dict,
                    custom_llm_provider=custom_llm_provider,
                    keep_request_buckets=True,
                )
                _raise_not_found_when_openai_fallback_unservable(
                    requested_provider=requested_provider,
                    data=_create_batch_data,
                    not_found_message=f"No such File object: {input_file_id}",
                )
                response = await litellm.acreate_batch(
                    custom_llm_provider=custom_llm_provider,
                    **_create_batch_data,
                )
                set_hidden_param(response, BATCH_CREATE_PROVIDER_HIDDEN_PARAM, custom_llm_provider)

        set_hidden_param(response, BATCH_CREATE_HIDDEN_PARAM, True)
        if disable_spend_logs and decode_model_from_file_id(response.id) is not None:
            await keep_batch_create_receipt(response.id, prisma_client)

        ### CALL HOOKS ### - modify outgoing data
        response = await proxy_logging_obj.post_call_success_hook(
            data=data, user_api_key_dict=user_api_key_dict, response=response
        )

        ### ALERTING ###
        asyncio.create_task(
            proxy_logging_obj.update_request_status(litellm_call_id=data.get("litellm_call_id", ""), status="success")
        )

        ### RESPONSE HEADERS ###
        hidden_params: Final = get_hidden_params(response) or {}
        model_id: Final = _hidden_param_string(hidden_params, "model_id")
        cache_key: Final = _hidden_param_string(hidden_params, "cache_key")
        api_base: Final = _hidden_param_string(hidden_params, "api_base")

        fastapi_response.headers.update(
            ProxyBaseLLMRequestProcessing.get_custom_headers(
                user_api_key_dict=user_api_key_dict,
                model_id=model_id,
                cache_key=cache_key,
                api_base=api_base,
                version=version,
                model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
                request_data=data,
            )
        )

        return response
    except Exception as e:
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data=data,
            dispatched_call_type=CallTypes.acreate_batch.value,
        )
        litellm_call_id: Final = request_litellm_call_id(data)
        log_llm_api_exception(e, litellm_call_id)
        raise with_notice_when_the_file_or_batch_create_may_exist(
            handle_exception_on_proxy(e, litellm_call_id),
            e,
            "batch",
            proxy_logging_obj.get_proxy_hook("managed_files"),
            user_api_key_dict,
        )


@router.get(
    "/{provider}/v1/batches/{batch_id:path}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["batch"],
)
@router.get(
    "/v1/batches/{batch_id:path}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["batch"],
)
@router.get(
    "/batches/{batch_id:path}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["batch"],
)
async def retrieve_batch(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    provider: str | None = None,
    batch_id: str = Path(title="Batch ID to retrieve", description="The ID of the batch to retrieve"),
):
    """
    Retrieves a batch.
    This is the equivalent of GET https://api.openai.com/v1/batches/{batch_id}
    Supports Identical Params as: https://platform.openai.com/docs/api-reference/batch/retrieve

    Example Curl
    ```
    curl http://localhost:4000/v1/batches/batch_abc123 \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
    -H "Content-Type: application/json" \

    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        version,
    )

    data: dict = {}
    try:
        await validate_managed_id_requirement(
            resource_id=batch_id,
            resource_kind="batch",
            user_api_key_dict=user_api_key_dict,
            managed_files_obj=proxy_logging_obj.get_proxy_hook("managed_files"),
        )
        model_from_id: Final = decode_model_from_file_id(batch_id)
        _retrieve_batch_request: Final = RetrieveBatchRequest(
            batch_id=batch_id,
        )

        data = cast(dict, _retrieve_batch_request)
        unified_batch_id: Final = is_base64_encoded_unified_file_id(batch_id)

        base_llm_response_processor: Final = ProxyBaseLLMRequestProcessing(data=data)
        (
            data,
            litellm_logging_obj,
        ) = await base_llm_response_processor.common_processing_pre_call_logic(
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_logging_obj=proxy_logging_obj,
            proxy_config=proxy_config,
            route_type="aretrieve_batch",
        )

        unified_model_id: Final = get_model_id_from_unified_batch_id(unified_batch_id) if unified_batch_id else None
        if unified_model_id is not None:
            resolved_unified_model: Final = (
                llm_router.registry().resolve(unified_model_id, kind="from_id") if llm_router is not None else None
            )
            await authorize_model_for_key(
                model_id=resolved_unified_model or unified_model_id,
                llm_router=llm_router,
                user_api_key_dict=user_api_key_dict,
            )

        # FIX: First, try to read from ManagedObjectTable for consistent state
        managed_files_obj: Final = proxy_logging_obj.get_proxy_hook("managed_files")
        from litellm.proxy.proxy_server import prisma_client

        executed_batch: Final = isinstance(unified_batch_id, str) and is_litellm_executed_batch(unified_batch_id)
        db_batch_object, response = await _batch_from_database(
            batch_id=batch_id,
            unified_batch_id=unified_batch_id,
            executed_batch=executed_batch,
            managed_files_obj=managed_files_obj,
            prisma_client=prisma_client,
            llm_router=llm_router,
            proxy_logging_obj=proxy_logging_obj,
            user_api_key_dict=user_api_key_dict,
        )
        stored_batch: Final = response

        if executed_batch and response is None:
            raise batch_error(404, f"No batch found with id '{batch_id}'.")

        bedrock_batch_job: Final = is_bedrock_batch_job_arn(batch_id)
        named_provider: Final = (
            provider
            or get_custom_llm_provider_from_request_headers(request=request)
            or get_custom_llm_provider_from_request_query(request=request)
        )
        requested_provider: Final = named_provider or ("bedrock" if bedrock_batch_job else None)
        accounting_provider: Final = "bedrock" if bedrock_batch_job else requested_provider
        managed_counterpart_id: Final = await _managed_counterpart_of_read(
            batch_id, unified_batch_id, model_from_id, accounting_provider, llm_router, prisma_client
        )
        accounting_metadata, recorded_cost = await _batch_read_accounting(
            batch_id,
            unified_batch_id,
            model_from_id,
            managed_counterpart_id,
            accounting_provider,
            user_api_key_dict.team_id,
            llm_router,
            prisma_client,
        )
        raw_reads_rebuild_model_encoded_id: Final = model_from_id is not None and model_from_id in (
            model_names_served_for_provider(llm_router, None)
        )
        read_metadata: Final = {
            **accounting_metadata,
            **_batch_cost_row_metadata(
                batch_id, unified_batch_id, managed_counterpart_id, raw_reads_rebuild_model_encoded_id
            ),
        }
        if read_metadata:
            _litellm_metadata_of(data).update(read_metadata)
        if recorded_cost is not None:
            # Set on the logging object, not in request metadata, which every logging callback receives
            litellm_logging_obj.recorded_batch_cost = recorded_cost
        poller_owns_accounting: Final = accounting_metadata.get("batch_ignore_default_logging") is True

        # If batch is in a terminal state, return immediately.
        # Include "complete" (DB-normalized form of "completed").
        if response is not None and (
            response.status in ("completed", "complete", "failed", "cancelled", "expired") or executed_batch
        ):
            # Call hooks and return
            response = await proxy_logging_obj.post_call_success_hook(
                data=data, user_api_key_dict=user_api_key_dict, response=response
            )

            # The DB may store raw provider file IDs (before hooks translate them).
            # Register any missing managed-file rows and return unified IDs.
            if unified_batch_id:
                terminal_batch_response: Final = _require_batch_response(response)
                await ensure_batch_response_managed_file_ids(
                    response=terminal_batch_response,
                    managed_files_obj=managed_files_obj,
                    prisma_client=prisma_client,
                    verbose_proxy_logger=verbose_proxy_logger,
                    db_batch_object=db_batch_object,
                    unified_batch_id=unified_batch_id,
                )

            asyncio.create_task(
                proxy_logging_obj.update_request_status(
                    litellm_call_id=data.get("litellm_call_id", ""), status="success"
                )
            )

            hidden_params = get_hidden_params(response) or {}
            model_id = _hidden_param_string(hidden_params, "model_id")
            cache_key = _hidden_param_string(hidden_params, "cache_key")
            api_base = _hidden_param_string(hidden_params, "api_base")

            fastapi_response.headers.update(
                ProxyBaseLLMRequestProcessing.get_custom_headers(
                    user_api_key_dict=user_api_key_dict,
                    model_id=model_id,
                    cache_key=cache_key,
                    api_base=api_base,
                    version=version,
                    model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
                    request_data=data,
                )
            )

            return response

        # If batch is still processing, sync with provider to get latest state
        if response is not None:
            verbose_proxy_logger.debug(
                "Batch %s is in non-terminal state %s, syncing with provider", batch_id, response.status
            )

        # Retrieve from provider (for non-terminal states or if DB lookup failed)
        # SCENARIO 1: Batch ID is encoded with model info
        if model_from_id is not None:
            credentials: Final = await get_authorized_credentials_for_model(
                llm_router=llm_router,
                model_id=model_from_id,
                user_api_key_dict=user_api_key_dict,
                operation_context="batch retrieval (batch created with model)",
            )

            original_batch_id: Final = get_original_file_id(batch_id)
            prepare_data_with_credentials(
                data=data,
                credentials=credentials,
                file_id=original_batch_id,  # Sets data["batch_id"] = original_batch_id
            )
            # Fix: The helper sets "file_id" but we need "batch_id"
            data["batch_id"] = data.pop("file_id", original_batch_id)
            # Provider-config providers (e.g. bedrock) require `model` in kwargs
            # so litellm.aretrieve_batch can load BedrockBatchesConfig. Without
            # it the call falls into the legacy provider switch and 400s.
            data["model"] = model_from_id
            add_deployment_model_info(data=data, llm_router=llm_router, model_id=model_from_id)
            _litellm_metadata_of(data).setdefault("model_group", model_from_id)

            # Retrieve batch using model credentials
            response = _model_encoded_batch_for_client(
                await litellm.aretrieve_batch(
                    custom_llm_provider=credentials["custom_llm_provider"],
                    **data,
                ),
                model_from_id,
                raw_reads_rebuild_its_id=raw_reads_rebuild_model_encoded_id,
            )

            verbose_proxy_logger.debug(
                "Retrieved batch using model: %s, original_id: %s", model_from_id, original_batch_id
            )

        elif litellm.enable_loadbalancing_on_batch_endpoints is True or unified_batch_id:
            if llm_router is None:
                raise HTTPException(
                    status_code=500,
                    detail={"error": "LLM Router not initialized. Ensure models added to proxy."},
                )

            response = await llm_router.aretrieve_batch(**data)
            set_hidden_param(response, "unified_batch_id", unified_batch_id)
            if unified_batch_id:
                model_id_from_batch: Final = get_model_id_from_unified_batch_id(unified_batch_id)
                if model_id_from_batch:
                    set_hidden_param(response, "model_id", model_id_from_batch)

        # SCENARIO 3: Fallback to custom_llm_provider (uses env variables)
        else:
            custom_llm_provider: Final = requested_provider or "openai"
            await apply_team_provider_credentials(
                data=data,
                llm_router=llm_router,
                user_api_key_dict=user_api_key_dict,
                custom_llm_provider=custom_llm_provider,
                only_for_aws_region=bedrock_batch_job_region(batch_id) if named_provider is None else None,
            )
            add_deployment_model_info(
                data=data, llm_router=llm_router, model_id=_deployment_of_managed_batch(managed_counterpart_id)
            )
            _raise_not_found_when_openai_fallback_unservable(
                requested_provider=requested_provider,
                data=data,
                not_found_message=f"No batch found with id '{batch_id}'.",
            )
            response = await litellm.aretrieve_batch(
                custom_llm_provider=custom_llm_provider,
                **data,
            )

        response.endpoint = created_batch_endpoint(response, stored_batch)

        # FIX: Update the database with the latest state from provider
        await update_batch_in_database(
            batch_id=batch_id,
            unified_batch_id=unified_batch_id,
            response=response,
            managed_files_obj=managed_files_obj,
            prisma_client=prisma_client,
            verbose_proxy_logger=verbose_proxy_logger,
            db_batch_object=db_batch_object,
            operation="retrieve",
            poller_owns_accounting=poller_owns_accounting,
        )

        ### CALL HOOKS ### - modify outgoing data
        response = await proxy_logging_obj.post_call_success_hook(
            data=data, user_api_key_dict=user_api_key_dict, response=response
        )

        # Fix: bug_feb14_batch_retrieve_returns_raw_input_file_id
        # Register any missing managed-file rows and return unified IDs.
        if unified_batch_id:
            retrieved_batch_response: Final = _require_batch_response(response)
            await ensure_batch_response_managed_file_ids(
                response=retrieved_batch_response,
                managed_files_obj=managed_files_obj,
                prisma_client=prisma_client,
                verbose_proxy_logger=verbose_proxy_logger,
                db_batch_object=db_batch_object,
                unified_batch_id=unified_batch_id,
            )

        ### ALERTING ###
        asyncio.create_task(
            proxy_logging_obj.update_request_status(litellm_call_id=data.get("litellm_call_id", ""), status="success")
        )

        ### RESPONSE HEADERS ###
        hidden_params = get_hidden_params(response) or {}
        model_id = _hidden_param_string(hidden_params, "model_id")
        cache_key = _hidden_param_string(hidden_params, "cache_key")
        api_base = _hidden_param_string(hidden_params, "api_base")

        fastapi_response.headers.update(
            ProxyBaseLLMRequestProcessing.get_custom_headers(
                user_api_key_dict=user_api_key_dict,
                model_id=model_id,
                cache_key=cache_key,
                api_base=api_base,
                version=version,
                model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
                request_data=data,
            )
        )

        return response
    except Exception as e:
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data=data,
            dispatched_call_type=CallTypes.aretrieve_batch.value,
        )
        litellm_call_id: Final = request_litellm_call_id(data)
        log_llm_api_exception(e, litellm_call_id)
        raise handle_exception_on_proxy(e, litellm_call_id)


@router.get(
    "/{provider}/v1/batches",
    dependencies=[Depends(user_api_key_auth)],
    tags=["batch"],
)
@router.get(
    "/v1/batches",
    dependencies=[Depends(user_api_key_auth)],
    tags=["batch"],
)
@router.get(
    "/batches",
    dependencies=[Depends(user_api_key_auth)],
    tags=["batch"],
)
async def list_batches(
    request: Request,
    fastapi_response: Response,
    provider: str | None = None,
    limit: int | None = None,
    after: str | None = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    target_model_names: str | None = None,
):
    """
    Lists 
    This is the equivalent of GET https://api.openai.com/v1/batches/
    Supports Identical Params as: https://platform.openai.com/docs/api-reference/batch/list

    Example Curl
    ```
    curl http://localhost:4000/v1/batches?limit=2 \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
    -H "Content-Type: application/json" \

    ```
    """
    validate_batch_list_limit(limit)
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        version,
    )

    verbose_proxy_logger.debug("GET /v1/batches after=%s limit=%s", after, limit)
    data: Mapping[str, object] = MappingProxyType({})
    try:
        if llm_router is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.no_llm_router.value},
            )

        # Include original request and headers in the data
        data = await read_request_body(request=request)  # rebind-ok: pre-existing rebinding on a rename-only line
        base_llm_response_processor: Final = ProxyBaseLLMRequestProcessing(data=data)
        (
            data,
            litellm_logging_obj,
        ) = await base_llm_response_processor.common_processing_pre_call_logic(
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_logging_obj=proxy_logging_obj,
            proxy_config=proxy_config,
            route_type="alist_batches",
        )

        # Try to use managed objects table for listing batches (returns encoded IDs).
        managed_files_obj: Final = proxy_logging_obj.get_proxy_hook("managed_files")
        if managed_files_obj is not None and has_attributes(managed_files_obj, _UserBatchLister, "list_user_batches"):
            verbose_proxy_logger.debug("Using managed objects table for batch listing")
            response = await managed_files_obj.list_user_batches(
                user_api_key_dict=user_api_key_dict,
                limit=limit,
                after=after,
                provider=provider,
                target_model_names=target_model_names,
                llm_router=llm_router,
            )
        elif model_param := (
            data.get("model") or request.query_params.get("model") or request.headers.get("x-litellm-model")
        ):
            # SCENARIO 2: Use model-based routing from header/query/body
            credentials: Final = await get_authorized_credentials_for_model(
                llm_router=llm_router,
                model_id=model_param,
                user_api_key_dict=user_api_key_dict,
                operation_context="batch listing",
            )

            prepare_data_with_credentials(data=data, credentials=credentials)

            response = await litellm.alist_batches(
                custom_llm_provider=credentials["custom_llm_provider"],
                after=after,
                limit=limit,
                **data,
            )

            # Encode batch IDs in the list response so clients can use
            # them for retrieve/cancel/file downloads through the proxy.
            response_data: Final = attribute_or_none(response, "data")
            if response_data:
                for batch in iter_items(response_data):
                    encode_batch_response_ids(batch, model=model_param)

            verbose_proxy_logger.debug("Listed batches using model: %s", model_param)

        # SCENARIO 2 (alternative): target_model_names based routing
        elif target_model_names or data.get("target_model_names", None):
            target_model_names = target_model_names or data.get("target_model_names", None)
            if target_model_names is None:
                raise ValueError("target_model_names is required for this routing scenario")
            model: Final = target_model_names.split(",")[0]
            data.pop("model", None)
            response = await llm_router.alist_batches(
                model=model,
                after=after,
                limit=limit,
                **data,
            )

        # SCENARIO 3: Fallback to custom_llm_provider (uses env variables)
        else:
            custom_llm_provider: Final = (
                provider
                or get_custom_llm_provider_from_request_headers(request=request)
                or get_custom_llm_provider_from_request_query(request=request)
                or "openai"
            )
            await apply_team_provider_credentials(
                data=data,
                llm_router=llm_router,
                user_api_key_dict=user_api_key_dict,
                custom_llm_provider=custom_llm_provider,
            )
            response = await litellm.alist_batches(
                custom_llm_provider=custom_llm_provider,
                after=after,
                limit=limit,
                **data,
            )

        ## POST CALL HOOKS ###
        _response: Final = await proxy_logging_obj.post_call_success_hook(
            data=data,
            user_api_key_dict=user_api_key_dict,
            response=response,
        )
        if _response is not None and type(response) is type(_response):
            response = _response

        ### RESPONSE HEADERS ###
        hidden_params: Final = get_hidden_params(response) or {}
        model_id: Final = _hidden_param_string(hidden_params, "model_id")
        cache_key: Final = _hidden_param_string(hidden_params, "cache_key")
        api_base: Final = _hidden_param_string(hidden_params, "api_base")

        fastapi_response.headers.update(
            ProxyBaseLLMRequestProcessing.get_custom_headers(
                user_api_key_dict=user_api_key_dict,
                model_id=model_id,
                cache_key=cache_key,
                api_base=api_base,
                version=version,
                model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
            )
        )

        return response
    except Exception as e:
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data={**data, "after": after, "limit": limit},
            dispatched_call_type="alist_batches",
        )
        litellm_call_id: Final = request_litellm_call_id(data)
        log_llm_api_exception(e, litellm_call_id)
        raise handle_exception_on_proxy(e, litellm_call_id)


@router.post(
    "/{provider}/v1/batches/{batch_id:path}/cancel",
    dependencies=[Depends(user_api_key_auth)],
    tags=["batch"],
)
@router.post(
    "/v1/batches/{batch_id:path}/cancel",
    dependencies=[Depends(user_api_key_auth)],
    tags=["batch"],
)
@router.post(
    "/batches/{batch_id:path}/cancel",
    dependencies=[Depends(user_api_key_auth)],
    tags=["batch"],
)
async def cancel_batch(
    request: Request,
    batch_id: str,
    fastapi_response: Response,
    provider: str | None = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Cancel a batch.
    This is the equivalent of POST https://api.openai.com/v1/batches/{batch_id}/cancel

    Supports Identical Params as: https://platform.openai.com/docs/api-reference/batch/cancel

    Example Curl
    ```
    curl http://localhost:4000/v1/batches/batch_abc123/cancel \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
        -H "Content-Type: application/json" \
        -X POST

    ```
    """
    from litellm.proxy.proxy_server import (
        add_litellm_data_to_request,
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        version,
    )

    data: dict = {}
    try:
        await validate_managed_id_requirement(
            resource_id=batch_id,
            resource_kind="batch",
            user_api_key_dict=user_api_key_dict,
            managed_files_obj=proxy_logging_obj.get_proxy_hook("managed_files"),
        )

        # Check for encoded batch ID with model info
        model_from_id: Final = decode_model_from_file_id(batch_id)

        # Create CancelBatchRequest with batch_id to enable ownership checking
        _cancel_batch_request: Final = CancelBatchRequest(
            batch_id=batch_id,
        )
        data = cast(dict, _cancel_batch_request)

        unified_batch_id: Final = is_base64_encoded_unified_file_id(batch_id)

        base_llm_response_processor: Final = ProxyBaseLLMRequestProcessing(data=data)
        (
            data,
            litellm_logging_obj,
        ) = await base_llm_response_processor.common_processing_pre_call_logic(
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_logging_obj=proxy_logging_obj,
            proxy_config=proxy_config,
            route_type="acancel_batch",
        )

        # Include original request and headers in the data
        data = await add_litellm_data_to_request(
            data=data,
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_config=proxy_config,
        )

        unified_model_id: Final = get_model_id_from_unified_batch_id(unified_batch_id) if unified_batch_id else None
        if unified_model_id is not None:
            resolved_unified_model: Final = (
                llm_router.registry().resolve(unified_model_id, kind="from_id") if llm_router is not None else None
            )
            await authorize_model_for_key(
                model_id=resolved_unified_model or unified_model_id,
                llm_router=llm_router,
                user_api_key_dict=user_api_key_dict,
            )

        # SCENARIO 1: Batch ID is encoded with model info
        if model_from_id is not None:
            credentials: Final = await get_authorized_credentials_for_model(
                llm_router=llm_router,
                model_id=model_from_id,
                user_api_key_dict=user_api_key_dict,
                operation_context="batch cancellation (batch created with model)",
            )

            original_batch_id: Final = get_original_file_id(batch_id)
            prepare_data_with_credentials(
                data=data,
                credentials=credentials,
                file_id=original_batch_id,
            )
            # Fix: The helper sets "file_id" but we need "batch_id"
            data["batch_id"] = data.pop("file_id", original_batch_id)

            # Cancel batch using model credentials
            response = await litellm.acancel_batch(
                custom_llm_provider=credentials["custom_llm_provider"],
                **data,
            )

            encode_batch_response_ids(response, model=model_from_id)

            verbose_proxy_logger.debug(
                "Cancelled batch using model: %s, original_id: %s", model_from_id, original_batch_id
            )

        # SCENARIO 2: target_model_names based routing
        elif unified_batch_id and is_litellm_executed_batch(unified_batch_id):
            if llm_router is None:
                raise batch_error(500, "LLM Router not initialized. Ensure models added to proxy.")
            response = await _litellm_executed_batch_runner(  # rebind-ok: each cancel path sets the route's response
                llm_router, proxy_logging_obj
            ).cancel(batch_id, user_api_key_dict)
        elif unified_batch_id:
            if llm_router is None:
                raise HTTPException(
                    status_code=500,
                    detail={"error": "LLM Router not initialized. Ensure models added to proxy."},
                )

            model_id_from_batch: Final = get_model_id_from_unified_batch_id(unified_batch_id)
            if model_id_from_batch is None:
                raise HTTPException(
                    status_code=400,
                    detail={"error": "Invalid LiteLLM managed batch ID. Missing model_id."},
                )
            data["model"] = model_id_from_batch
            data["batch_id"] = get_batch_id_from_unified_batch_id(unified_batch_id)
            response = await llm_router.acancel_batch(**data)
            set_hidden_param(response, "unified_batch_id", unified_batch_id)

            if not (get_hidden_params(response) or {}).get("model_id") and data.get("model"):
                set_hidden_param(response, "model_id", data["model"])

        # SCENARIO 3: Fallback to custom_llm_provider (uses env variables)
        else:
            body_custom_llm_provider = data.pop("custom_llm_provider", None)
            requested_provider: Final = (
                provider
                or body_custom_llm_provider
                or get_custom_llm_provider_from_request_headers(request=request)
                or get_custom_llm_provider_from_request_query(request=request)
            )
            custom_llm_provider: Final = requested_provider or "openai"
            # Extract batch_id from data to avoid "multiple values for keyword argument" error
            # data was cast from CancelBatchRequest which already contains batch_id
            data.pop("batch_id", None)
            await apply_team_provider_credentials(
                data=data,
                llm_router=llm_router,
                user_api_key_dict=user_api_key_dict,
                custom_llm_provider=custom_llm_provider,
            )
            _raise_not_found_when_openai_fallback_unservable(
                requested_provider=requested_provider,
                data=data,
                not_found_message=f"No batch found with id '{batch_id}'.",
            )
            _cancel_batch_data: Final = CancelBatchRequest(batch_id=batch_id, **data)
            response = await litellm.acancel_batch(
                custom_llm_provider=custom_llm_provider,
                **_cancel_batch_data,
            )

        # FIX: Update the database with the new cancelled state
        managed_files_obj: Final = proxy_logging_obj.get_proxy_hook("managed_files")
        from litellm.proxy.proxy_server import prisma_client

        db_batch_object, stored_batch = await get_batch_from_database(
            batch_id=batch_id,
            unified_batch_id=unified_batch_id,
            managed_files_obj=managed_files_obj,
            prisma_client=prisma_client,
            verbose_proxy_logger=verbose_proxy_logger,
        )
        response.endpoint = created_batch_endpoint(response, stored_batch)
        accounting_metadata: Final = await _batch_accounting_metadata(batch_id, unified_batch_id, prisma_client)
        if accounting_metadata:
            request_data: Final = cast("MutableMapping[str, object]", data)  # cast-ok: the request body is untyped
            _litellm_metadata_of(request_data).update(accounting_metadata)
        poller_owns_accounting: Final = accounting_metadata.get("batch_ignore_default_logging") is True
        await update_batch_in_database(
            batch_id=batch_id,
            unified_batch_id=unified_batch_id,
            response=response,
            managed_files_obj=managed_files_obj,
            prisma_client=prisma_client,
            verbose_proxy_logger=verbose_proxy_logger,
            db_batch_object=db_batch_object,
            operation="cancel",
            user_api_key_dict=user_api_key_dict,
            poller_owns_accounting=poller_owns_accounting,
        )

        ### CALL HOOKS ### - modify outgoing data
        response = await proxy_logging_obj.post_call_success_hook(
            data=data, user_api_key_dict=user_api_key_dict, response=response
        )

        ### ALERTING ###
        asyncio.create_task(
            proxy_logging_obj.update_request_status(litellm_call_id=data.get("litellm_call_id", ""), status="success")
        )

        ### RESPONSE HEADERS ###
        hidden_params: Final = get_hidden_params(response) or {}
        model_id: Final = _hidden_param_string(hidden_params, "model_id")
        cache_key: Final = _hidden_param_string(hidden_params, "cache_key")
        api_base: Final = _hidden_param_string(hidden_params, "api_base")

        fastapi_response.headers.update(
            ProxyBaseLLMRequestProcessing.get_custom_headers(
                user_api_key_dict=user_api_key_dict,
                model_id=model_id,
                cache_key=cache_key,
                api_base=api_base,
                version=version,
                model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
                request_data=data,
            )
        )

        return response
    except Exception as e:
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data=data,
            dispatched_call_type=CallTypes.acancel_batch.value,
        )
        litellm_call_id: Final = request_litellm_call_id(data)
        log_llm_api_exception(e, litellm_call_id)
        raise handle_exception_on_proxy(e, litellm_call_id)


######################################################################

#            END OF  /v1/batches Endpoints Implementation

######################################################################
