######################################################################

#                          /v1/files Endpoints

# Equivalent of https://platform.openai.com/docs/api-reference/files
######################################################################

import asyncio
import functools
import io
import itertools
import tempfile
import traceback
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import (
    IO,
    Any,
    BinaryIO,
    Final,
    NoReturn,
    Protocol,
    TypedDict,
    cast,
    get_args,
)

import httpx
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.exceptions import RequestValidationError
from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly

import litellm
from litellm import CreateFileRequest, get_secret_str
from litellm._logging import verbose_proxy_logger
from litellm.constants import ANTHROPIC_DEFAULT_FILE_LIST_LIMIT
from litellm.integrations.custom_guardrail import guardrail_entry_names
from litellm.litellm_core_utils.batch_utils import rewrite_rows_naming_model, should_replace_model_in_jsonl
from litellm.litellm_core_utils.cloud_storage_security import (
    is_managed_cloud_storage_uri,
)
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    get_or_create_metadata_bucket,
    has_attributes,
    int_of,
)
from litellm.llms.base_llm.files.litellm_db_storage_backend import LITELLM_DB_STORAGE_BACKEND_NAME
from litellm.llms.base_llm.files.transformation import BaseFileEndpoints, FileListModelScope
from litellm.llms.base_llm.managed_resources.isolation import build_list_page
from litellm.proxy._types import *
from litellm.proxy.auth.auth_checks import (
    get_team_object,
    requests_guardrail_modification,
    require_guardrail_modification_permission,
)
from litellm.proxy.auth.auth_utils import enforce_team_s3_bucket_allowlist
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.batches_endpoints.litellm_executed_batches import (
    litellm_executed_provider_of,
    resolve_litellm_executed_provider,
)
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    extract_nested_form_metadata,
    read_request_body,
)
from litellm.proxy.common_utils.openai_endpoint_utils import (
    get_custom_llm_provider_from_request_body,
    get_custom_llm_provider_from_request_headers,
    get_custom_llm_provider_from_request_query,
)
from litellm.proxy.common_utils.openai_error_payload import (
    error_status_code,
    openai_error_param,
    openai_error_type,
    relayable_raised_headers,
    with_notice_when_the_create_may_exist,
)
from litellm.proxy.openai_files_endpoints.batch_file_validation import (
    BATCH_LINE_SHAPE,
    PASSTHROUGH_BATCH_LINE_SHAPE,
    check_batch_file_upload,
    raise_batch_file_validation_failure,
)
from litellm.proxy.openai_files_endpoints.batch_guardrails import (
    EMPTY_MAPPING,
    REWRITE_SPOOL_BYTES,
    BatchScanResult,
    raise_nothing_to_submit,
    raise_public,
    rewrite_batch_input_file,
    scan_batch_input_file,
)
from litellm.proxy.openai_files_endpoints.common_utils import (  # noqa: F401  # legacy module exports
    ProviderCredentialSelection,
    _is_base64_encoded_unified_file_id,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    apply_provider_credential_selection,
    apply_team_provider_credentials,
    authorize_model_for_key,
    batch_row_model_for_deployment,
    configured_drop_params,
    encode_file_id_with_model,
    extract_file_creation_params,
    get_authorized_credentials_for_model,
    handle_model_based_routing,
    is_base64_encoded_unified_file_id,
    model_less_provider_selection,
    prepare_data_with_credentials,
    provider_upload_model_id,
    router_default_drop_params,
    validate_file_list_limit,
    validate_managed_files_requirement,
    validate_managed_id_requirement,
)
from litellm.proxy.openai_files_endpoints.file_usage_caps import (
    batch_file_record_limit,
    enforce_batch_file_upload_limit,
    enforce_file_download_limit,
)
from litellm.proxy.openai_files_endpoints.general_upload_validation import (
    MB,
    check_allowed_extension,
    check_blocked_extension,
    check_unsafe_filename,
    check_upload_file_size,
    coerce_optional_int_setting,
    coerce_optional_str_list_setting,
    raise_upload_validation_failure,
)
from litellm.proxy.utils import PrismaClient, ProxyLogging, is_known_model
from litellm.repositories.managed_file_repository import ManagedFileRepository
from litellm.router import Router
from litellm.types.llms.openai import (
    CREATE_FILE_REQUESTS_PURPOSE,
    FileExpiresAfter,
    FileListPage,
    FileTypes,
    OpenAIFileObject,
    OpenAIFilesPurpose,
)
from litellm.types.passthrough_endpoints.managed_id_rewriter import ManagedFileIdForgetter, ManagedFileIdWriter
from litellm.types.proxy.auth.user_api_key_auth import user_api_key_has_admin_view
from litellm.types.router import Deployment
from litellm.types.utils import LlmProviders

router: Final = APIRouter()


def _names_a_litellm_executed_provider(llm_router: Router, candidate: str, team_id: str | None) -> bool:
    credentials: Final = llm_router.registry().credentials(candidate, form="with_provider", team_id=team_id)
    return credentials is not None and litellm_executed_provider_of(credentials) is not None


async def _litellm_executed_batch_input_model(
    llm_router: Router | None,
    purpose: OpenAIFilesPurpose,
    model: str | None,
    target_model_names_list: Sequence[str],
    user_api_key_dict: UserAPIKeyAuth,
    explicit_storage: str | None,
) -> str | None:
    if llm_router is None:
        return None
    candidates: Final = (model,) if model is not None else tuple(target_model_names_list)
    team_id: Final = user_api_key_dict.team_id
    await asyncio.gather(
        *(
            authorize_model_for_key(model_id=candidate, llm_router=llm_router, user_api_key_dict=user_api_key_dict)
            for candidate in candidates
            if _names_a_litellm_executed_provider(llm_router, candidate, team_id)
        )
    )
    if explicit_storage is not None:
        return None
    providers: Final = await asyncio.gather(
        *(resolve_litellm_executed_provider(llm_router, candidate, team_id) for candidate in candidates)
    )
    executed: Final = tuple(
        candidate for candidate, provider in zip(candidates, providers, strict=True) if provider is not None
    )
    if not executed:
        return None
    if purpose != "batch":
        raise ProxyException(
            message=(
                f"The server behind {', '.join(executed)} has no Files API, so LiteLLM keeps only batch input "
                f"files for it and runs the batch itself: upload with purpose=batch; got purpose={purpose}"
            ),
            type="invalid_request_error",
            param="purpose",
            code=400,
        )
    if len(candidates) == 1:
        return executed[0]
    raise ProxyException(
        message=(
            f"LiteLLM runs batches for {', '.join(executed)} itself and keeps their input files, so a batch "
            f"input file can target only that one model; got target_model_names={', '.join(candidates)}"
        ),
        type="invalid_request_error",
        param="target_model_names",
        code=400,
    )


_MAX_BATCH_FILE_SIZE_MB_ADAPTER: Final[TypeAdapter[int | None]] = TypeAdapter(int | None)
_LISTED_FILES_ADAPTER: Final = TypeAdapter(list[OpenAIFileObject])
_REQUEST_BODY_ADAPTER: Final = TypeAdapter(Mapping[str, object])
_JSON_VALUE_ADAPTER: Final = TypeAdapter(object)


class _CarriesPrismaClient(Protocol):
    @property
    def prisma_client(self) -> PrismaClient: ...


class UploadedFileInfo(TypedDict):
    filename: ReadOnly[str | None]
    content_type: ReadOnly[str | None]
    size: ReadOnly[int | None]


files_config = None


def set_files_config(config: object):
    global files_config
    if config is None:
        return

    if not isinstance(config, list):
        raise ValueError("invalid files config, expected a list is not a list")

    for element in config:
        if isinstance(element, dict):
            for key, value in element.items():
                if isinstance(value, str) and value.startswith("os.environ/"):
                    element[key] = get_secret_str(value)

    files_config = config


def get_files_provider_config(
    custom_llm_provider: str,
):
    global files_config
    if custom_llm_provider == "vertex_ai":
        return None
    if files_config is None:
        raise ValueError("files_settings is not set, set it on your config.yaml file.")
    for setting in files_config:
        if setting.get("custom_llm_provider") == custom_llm_provider:
            return setting
    return None


def _deployment_provider(llm_router: Router, model_id: str, team_id: str | None) -> str | None:
    credentials: Final = llm_router.registry().credentials(model_id, form="with_provider", team_id=team_id)
    return None if credentials is None else credentials.get("custom_llm_provider")


def _resolves_to_vertex_deployments_only(llm_router: Router | None, model_name: str, team_id: str | None) -> bool:
    if llm_router is None or _deployment_provider(llm_router, model_name, team_id) != "vertex_ai":
        return False
    return all(
        _deployment_provider(llm_router, str(deployment["model_info"]["id"]), team_id) == "vertex_ai"
        for deployment in llm_router.registry().deployments(model_name, team_id=team_id) or ()
        if "id" in deployment.get("model_info", {})
    )


def _validate_passthrough_upload(
    *,
    purpose: str,
    target_model_names: Sequence[str],
    model: str | None,
    target_storage: str | None,
    llm_router: Router | None,
    team_id: str | None,
) -> None:
    if purpose != "batch":
        raise ProxyException(
            message=(
                "`passthrough` uploads the file bytes unchanged for a native Vertex batch, "
                f"so purpose must be 'batch', got '{purpose}'."
            ),
            type="invalid_request_error",
            param="passthrough",
            code=400,
        )
    if target_storage and target_storage != "default":
        raise ProxyException(
            message=(
                "`passthrough` writes the native batch file to the Vertex AI deployment's GCS bucket, "
                f"so it cannot be combined with target_storage='{target_storage}'."
            ),
            type="invalid_request_error",
            param="target_storage",
            code=400,
        )
    named_deployments: Final = (
        *(("target_model_names", name) for name in target_model_names),
        *((("model", model),) if model else ()),
    )
    if not named_deployments:
        raise ProxyException(
            message=(
                "`passthrough` needs the Vertex AI deployment that will run the batch, "
                "since native rows carry no model: pass `target_model_names` or `model`."
            ),
            type="invalid_request_error",
            param="target_model_names",
            code=400,
        )
    offending: Final = next(
        (
            (param, name)
            for param, name in named_deployments
            if not _resolves_to_vertex_deployments_only(llm_router, name, team_id)
        ),
        None,
    )
    if offending is None:
        return
    param, name = offending
    raise ProxyException(
        message=(
            f"`passthrough` is only supported for Vertex AI deployments; '{name}' does not resolve "
            "to vertex_ai deployments only."
        ),
        type="invalid_request_error",
        param=param,
        code=400,
    )


async def _scan_batch_upload(
    *,
    file_source: bytes | BinaryIO,
    purpose: str,
    passthrough: bool,
    request_metadata: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    proxy_logging_obj: ProxyLogging,
) -> BatchScanResult | None:
    """Guardrail the records of a batch input file, or None when this upload has nothing to scan."""
    if (
        purpose != "batch"
        or isinstance(file_source, bytes)
        or not proxy_logging_obj.has_pre_call_guardrails(request_metadata)
    ):
        return None
    if passthrough:
        raise ProxyException(
            message=(
                "Batch guardrails cannot scan native Vertex batch rows, so a `passthrough` upload is refused "
                "when the key, team, or request has pre-call guardrails configured. "
                "The file was not forwarded to the provider."
            ),
            type="invalid_request_error",
            param="passthrough",
            code=400,
        )
    outcome: Final = await scan_batch_input_file(
        file_source=file_source,
        request_metadata=request_metadata,
        user_api_key_dict=user_api_key_dict,
        proxy_logging_obj=proxy_logging_obj,
    )
    if not isinstance(outcome, BatchScanResult):
        raise_public(outcome)
    if outcome.changes and outcome.submitted_records == 0:
        raise_nothing_to_submit()
    return outcome


MAX_FILE_UPLOAD_TARGET_MODELS: Final = 32
MAX_FILE_UPLOAD_GUARDRAILS: Final = 32
MAX_FILE_UPLOAD_GUARDRAIL_NAME_CHARS: Final = 128
MAX_FILE_UPLOAD_GUARDRAILS_TOTAL_CHARS: Final = 2048
_OBJECT_SEQUENCE_ADAPTER: Final = TypeAdapter(Sequence[object])
_STR_MAPPING_ADAPTER: Final = TypeAdapter(Mapping[str, str])


def _enforce_target_model_limit(targets: Sequence[str]) -> None:
    if len(targets) > MAX_FILE_UPLOAD_TARGET_MODELS:
        raise ProxyException(
            message=(
                f"target_model_names supports at most {MAX_FILE_UPLOAD_TARGET_MODELS} models per file upload; "
                f"got {len(targets)}."
            ),
            type="invalid_request_error",
            param="target_model_names",
            code=400,
        )


async def _authorize_upload_selectors(
    model: str | None,
    target_model_names: Sequence[str],
    llm_router: Router | None,
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    selectors: Final = tuple(dict.fromkeys((*((model,) if model is not None else ()), *target_model_names)))
    await asyncio.gather(
        *(
            authorize_model_for_key(model_id=selector, llm_router=llm_router, user_api_key_dict=user_api_key_dict)
            for selector in selectors
        )
    )


@dataclass(frozen=True, slots=True)
class AdmittedProviderDestination:
    selection: ProviderCredentialSelection | None


async def _provider_selection_for_dispatch(
    admitted_destination: AdmittedProviderDestination | None,
    *,
    pre_approved: bool,
    llm_router: Router | None,
    user_api_key_dict: UserAPIKeyAuth,
    custom_llm_provider: str,
) -> ProviderCredentialSelection | None:
    live_selection: Final = await model_less_provider_selection(llm_router, user_api_key_dict, custom_llm_provider)
    if admitted_destination is None and not pre_approved:
        return live_selection
    if admitted_destination is not None and live_selection == admitted_destination.selection:
        return live_selection
    raise ProxyException(
        message=(
            "The provider deployment this upload would use changed after pre-call hooks approved it, because it "
            "was removed, blocked, or had its credentials changed, or because a different deployment now applies; "
            "retry the upload or pass the destination model explicitly in `model`."
        ),
        type="invalid_request_error",
        param="model",
        code=400,
    )


def _resolve_credential_upload_model_name(
    selector: str,
    llm_router: Router | None,
    team_id: str | None,
    *,
    use_team_credentials: bool = False,
) -> str:
    if llm_router is None:
        return selector
    registry: Final = llm_router.registry()
    by_id: Final = registry.deployment(selector)
    if by_id is not None:
        return by_id.model_name
    matched: Final = (
        registry.credentials(selector, form="deployment", team_id=team_id)
        if use_team_credentials
        else registry.credentials(selector, form="deployment")
    )
    if matched is not None and "*" not in matched.model_name:
        return matched.model_name
    return selector


def _raise_reserved_litellm_db_storage_error() -> NoReturn:
    raise ProxyException(
        message=(
            f"target_storage={LITELLM_DB_STORAGE_BACKEND_NAME} is not a storage a caller can pick: LiteLLM "
            "chooses it on its own for the batch input files of a model whose batches it runs itself, so "
            "upload with purpose=batch and name that model instead of target_storage"
        ),
        type="invalid_request_error",
        param="target_storage",
        code=400,
    )


def _resolve_router_upload_model_name(
    selector: str,
    llm_router: Router | None,
    team_id: str | None,
    *,
    is_executed_batch_target: bool = False,
) -> str:
    if llm_router is None:
        return selector
    if is_executed_batch_target:
        return _resolve_credential_upload_model_name(
            selector,
            llm_router,
            team_id,
            use_team_credentials=True,
        )
    registry: Final = llm_router.registry()
    by_id: Final = registry.deployment(selector)
    if by_id is not None:
        return by_id.model_name
    routed: Final = registry.resolve(selector, kind="group")
    routed_by_id: Final = registry.deployment(routed)
    if routed_by_id is not None:
        return routed_by_id.model_name
    matched: Final = registry.credentials(routed, form="deployment", team_id=team_id)
    if matched is not None and "*" not in matched.model_name:
        return matched.model_name
    return routed


async def _upload_team_object(user_api_key_dict: UserAPIKeyAuth) -> LiteLLM_TeamTable | None:
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    team_id: Final = user_api_key_dict.team_id
    team_meta: Final = as_str_mapping(user_api_key_dict.team_metadata)
    team_from_key: Final = (
        LiteLLM_TeamTable(
            team_id=team_id or "",
            metadata=dict(team_meta) if team_meta is not None else None,
        )
        if team_id is not None or team_meta is not None
        else None
    )
    if team_id is None or team_id == UI_TEAM_ID:
        return team_from_key if team_meta is not None else None
    if prisma_client is None:
        return team_from_key
    try:
        return await get_team_object(
            team_id=team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=user_api_key_dict.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
        )
    except HTTPException as exc:
        if exc.status_code == 404:
            return team_from_key
        raise


async def _enforce_multipart_guardrail_permissions(
    raw_metadata: Mapping[str, object] | None,
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    if not raw_metadata:
        return
    if (
        "policies" in raw_metadata
        or "guardrail_config" in raw_metadata
        or requests_guardrail_modification({"litellm_metadata": raw_metadata})
    ):
        require_guardrail_modification_permission(await _upload_team_object(user_api_key_dict))


def _raise_multipart_guardrail_bounds_error() -> NoReturn:
    raise ProxyException(
        message=(
            f"Multipart litellm_metadata[guardrails] supports at most {MAX_FILE_UPLOAD_GUARDRAILS} "
            f"guardrail names ({MAX_FILE_UPLOAD_GUARDRAILS_TOTAL_CHARS} characters total)."
        ),
        type="invalid_request_error",
        param="litellm_metadata",
        code=400,
    )


def _validate_multipart_guardrail_bounds(names: tuple[str, ...]) -> Sequence[str] | None:
    if not names:
        return None
    total_chars: Final = sum(len(name) for name in names)
    if (
        len(names) > MAX_FILE_UPLOAD_GUARDRAILS
        or total_chars > MAX_FILE_UPLOAD_GUARDRAILS_TOTAL_CHARS
        or any(len(name) > MAX_FILE_UPLOAD_GUARDRAIL_NAME_CHARS for name in names)
    ):
        _raise_multipart_guardrail_bounds_error()
    return list(names)


def _sanitize_multipart_guardrails(raw_guardrails: object) -> Sequence[str] | None:
    if isinstance(raw_guardrails, str):
        if len(raw_guardrails) > MAX_FILE_UPLOAD_GUARDRAILS_TOTAL_CHARS:
            _raise_multipart_guardrail_bounds_error()
        names: Final = tuple(part.strip() for part in raw_guardrails.split(","))
        cleaned: Final = tuple(dict.fromkeys(name for name in names if name))
        return _validate_multipart_guardrail_bounds(cleaned)
    mapping_guardrails: Final = as_str_mapping(raw_guardrails)
    if mapping_guardrails is not None:
        if not mapping_guardrails:
            return None
        if len(mapping_guardrails) > MAX_FILE_UPLOAD_GUARDRAILS:
            _raise_multipart_guardrail_bounds_error()
        try:
            indexed: Final = _STR_MAPPING_ADAPTER.validate_python(mapping_guardrails, strict=True)
        except ValidationError as exc:
            raise ProxyException(
                message="Multipart litellm_metadata[guardrails] only accepts guardrail names, not guardrail settings.",
                type="invalid_request_error",
                param="litellm_metadata",
                code=400,
            ) from exc
        if not all(key.isdigit() and len(key) <= 6 for key in indexed):
            raise ProxyException(
                message="Multipart litellm_metadata[guardrails] only accepts guardrail names, not guardrail settings.",
                type="invalid_request_error",
                param="litellm_metadata",
                code=400,
            )
        ordered: Final = tuple(indexed[key].strip() for key in sorted(indexed, key=int))
        deduped: Final = tuple(dict.fromkeys(name for name in ordered if name))
        return _validate_multipart_guardrail_bounds(deduped)
    raise ProxyException(
        message="Multipart litellm_metadata[guardrails] only accepts guardrail names, not guardrail settings.",
        type="invalid_request_error",
        param="litellm_metadata",
        code=400,
    )


def _sanitize_multipart_litellm_metadata(
    raw_metadata: Mapping[str, object] | None,
) -> Mapping[str, object] | None:
    if not raw_metadata:
        return raw_metadata
    if "guardrail_config" in raw_metadata:
        raise ProxyException(
            message="Multipart litellm_metadata[guardrails] only accepts guardrail names, not guardrail settings.",
            type="invalid_request_error",
            param="litellm_metadata",
            code=400,
        )
    if "guardrails" not in raw_metadata:
        return raw_metadata
    without_guardrails: Final = {key: value for key, value in raw_metadata.items() if key != "guardrails"}
    guardrail_names: Final = _sanitize_multipart_guardrails(raw_metadata.get("guardrails"))
    if guardrail_names is not None:
        return {**without_guardrails, "guardrails": list(guardrail_names)}
    return without_guardrails


def _normalized_guardrail_entry(entry: object) -> object | None:
    if isinstance(entry, str):
        return entry if entry else None
    mapping_entry: Final = as_str_mapping(entry)
    if mapping_entry is None:
        return None
    entry_dict: Final = dict(mapping_entry)
    try:
        return entry_dict if guardrail_entry_names(entry_dict) else None
    except ValidationError:
        return None


def _validated_guardrail_entries(raw_entries: object) -> tuple[object, ...]:
    if raw_entries is None or isinstance(raw_entries, (bytes, bytearray)):
        return ()
    if isinstance(raw_entries, str):
        return (raw_entries,) if raw_entries else ()
    if as_str_mapping(raw_entries) is not None:
        return ()
    try:
        candidates: Final = _OBJECT_SEQUENCE_ADAPTER.validate_python(raw_entries, strict=True)
    except ValidationError:
        return ()
    normalized: Final = tuple(_normalized_guardrail_entry(item) for item in candidates)
    return tuple(item for item in normalized if item is not None)


def _settings_names_for_entry(entry: object) -> frozenset[str]:
    mapping_entry: Final = as_str_mapping(entry)
    if mapping_entry is None:
        return frozenset()
    return frozenset(guardrail_entry_names(dict(mapping_entry)))


def _merge_validated_guardrail_lists(
    primary_entries: tuple[object, ...],
    secondary_entries: tuple[object, ...],
) -> Sequence[object]:
    all_entries: Final = (*primary_entries, *secondary_entries)
    if not all_entries:
        return ()
    settings_per_entry: Final = tuple(_settings_names_for_entry(entry) for entry in all_entries)
    named_with_settings: Final = frozenset[str]().union(*settings_per_entry)
    seen_plain: Final = set[str]()
    seen_settings: Final = set[str]()
    merged: Final = list[object]()
    for entry, entry_settings in zip(all_entries, settings_per_entry):
        if isinstance(entry, str):
            if entry in named_with_settings or entry in seen_plain:
                continue
            seen_plain.add(entry)
            merged.append(entry)
        elif entry_settings and not (entry_settings <= seen_settings):
            seen_settings.update(entry_settings)
            merged.append(entry)
    return tuple(merged)


def _merge_upload_request_metadata(
    litellm_meta: Mapping[str, object] | None,
    hook_meta: Mapping[str, object] | None,
) -> Mapping[str, object]:
    if not litellm_meta and not hook_meta:
        return EMPTY_MAPPING
    primary: Final = litellm_meta or EMPTY_MAPPING
    secondary: Final = hook_meta or EMPTY_MAPPING
    merged: Final = {**secondary, **primary}
    combined_guardrails: Final = _merge_validated_guardrail_lists(
        _validated_guardrail_entries(primary.get("guardrails")),
        _validated_guardrail_entries(secondary.get("guardrails")),
    )
    if combined_guardrails:
        return {**merged, "guardrails": list(combined_guardrails)}
    if "guardrails" in merged:
        return {key: value for key, value in merged.items() if key != "guardrails"}
    return merged


def _selector_field_changed(
    request_view: Mapping[str, object],
    *,
    field_name: str,
    expected_value: str | None,
) -> bool:
    has_field: Final = field_name in request_view
    actual_value: Final = request_view.get(field_name)
    if expected_value is None:
        return has_field and actual_value is not None
    return (not has_field) or actual_value != expected_value


def _target_list_field_changed(
    request_view: Mapping[str, object],
    *,
    field_name: str,
    expected_values: tuple[str, ...],
) -> bool:
    has_field: Final = field_name in request_view
    actual_values: Final = request_view.get(field_name)
    expected_list: Final = list(expected_values)
    if not expected_values:
        return has_field and actual_values is not None and actual_values != expected_list
    return (not has_field) or actual_values != expected_list


def _verify_hook_selectors_unchanged(
    raw_data: object,
    *,
    expected_model: str | None,
    expected_requested_model: str | None,
    expected_targets: tuple[str, ...],
    expected_requested_targets: tuple[str, ...],
    expected_target_storage: str | None,
) -> Mapping[str, object]:
    request_view: Final = as_str_mapping(raw_data)
    if request_view is None:
        return EMPTY_MAPPING
    if _selector_field_changed(request_view, field_name="model", expected_value=expected_model) or (
        _selector_field_changed(request_view, field_name="requested_model", expected_value=expected_requested_model)
    ):
        raise ProxyException(
            message=(
                "Pre-call hooks on /v1/files cannot rewrite `model` or `requested_model`; "
                "return an error or raise an exception to reject the upload instead."
            ),
            type="invalid_request_error",
            param="model",
            code=400,
        )

    if _target_list_field_changed(
        request_view, field_name="target_model_names", expected_values=expected_targets
    ) or _target_list_field_changed(
        request_view, field_name="requested_target_model_names", expected_values=expected_requested_targets
    ):
        raise ProxyException(
            message=(
                "Pre-call hooks on /v1/files cannot rewrite `target_model_names` or `requested_target_model_names`; "
                "return an error or raise an exception to reject the upload instead."
            ),
            type="invalid_request_error",
            param="target_model_names",
            code=400,
        )

    if _selector_field_changed(request_view, field_name="target_storage", expected_value=expected_target_storage):
        raise ProxyException(
            message=(
                "Pre-call hooks on /v1/files cannot rewrite `target_storage`; "
                "return an error or raise an exception to reject the upload instead."
            ),
            type="invalid_request_error",
            param="target_storage",
            code=400,
        )

    return _merge_upload_request_metadata(
        as_str_mapping(request_view.get("litellm_metadata")),
        as_str_mapping(request_view.get("metadata")),
    )


_FIRST_RECORD_CHUNK_BYTES: Final = 64 * 1024
_MAX_FIRST_RECORD_BYTES: Final = 2 * 1024 * 1024
_MAX_FIRST_RECORD_SCAN_BYTES: Final = _MAX_FIRST_RECORD_BYTES * 8


@dataclass(frozen=True, slots=True)
class _FirstRecordScanLimitExceeded:
    pass


_FIRST_RECORD_SCAN_LIMIT_EXCEEDED: Final = _FirstRecordScanLimitExceeded()


def _first_nonblank_line_from_stream(
    stream: BinaryIO,
) -> bytes | _FirstRecordScanLimitExceeded | None:
    stream.seek(0)
    try:
        pending: Final = bytearray()
        scanned_bytes = 0
        while True:
            part = stream.readline(_FIRST_RECORD_CHUNK_BYTES)
            if not part:
                return bytes(pending) if pending.strip() else None
            scanned_bytes += len(part)
            if scanned_bytes > _MAX_FIRST_RECORD_SCAN_BYTES or len(pending) + len(part) > _MAX_FIRST_RECORD_BYTES:
                return _FIRST_RECORD_SCAN_LIMIT_EXCEEDED
            pending.extend(part)
            if part.endswith(b"\n"):
                if pending.strip():
                    return bytes(pending)
                pending.clear()
    finally:
        stream.seek(0)


def _first_nonblank_line(
    file_source: bytes | bytearray | BinaryIO,
) -> bytes | _FirstRecordScanLimitExceeded | None:
    if isinstance(file_source, (bytes, bytearray)):
        return _first_nonblank_line_from_stream(io.BytesIO(file_source))
    return _first_nonblank_line_from_stream(file_source)


def get_first_json_object(file_source: bytes | BinaryIO) -> dict | None:
    """
    The first record, used to pick a deployment when batch load balancing is on.

    Read the way the upload validation reads it, since a file it accepted must not lose its
    routing here: blank lines are not records and are skipped, and the line is parsed as bytes so
    the json module sniffs the encoding rather than rejecting a leading byte order mark. Either
    difference makes this return None, which silently sends the batch to the default provider.
    """
    try:
        first_record: Final = _first_nonblank_line(file_source)
        if not isinstance(first_record, bytes):
            return None
        return json.loads(first_record)
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError, OSError, ValueError):
        return None


def _read_first_json_object_strict(file_source: bytes | BinaryIO) -> Mapping[str, object] | None:
    first_record: Final = _first_nonblank_line(file_source)
    if isinstance(first_record, _FirstRecordScanLimitExceeded):
        raise ProxyException(
            message=(
                "Batch upload first record exceeds the model-inference scan limit; "
                "pass an explicit `model` or `target_model_names` parameter for this upload."
            ),
            type="invalid_request_error",
            param="model",
            code=400,
        )
    if first_record is None:
        return None
    try:
        return as_str_mapping(_JSON_VALUE_ADAPTER.validate_python(json.loads(first_record)))
    except (ValidationError, json.JSONDecodeError, UnicodeDecodeError, RecursionError, OSError, ValueError):
        return None


def get_model_from_json_obj(json_object: Mapping[str, object]) -> str | None:
    """
    The model a record names, or None when it does not name one readably.

    The upload validation only checks that `body` is present, not that it is an object, so a
    record can carry a string there and reach this. Returning None sends the upload down the
    default-provider branch, which is what a record with no resolvable model already did.
    """
    body: Final = json_object.get("body")
    return body.get("model") if isinstance(body, dict) else None


def _extract_legacy_batch_router_model(
    file_source: bytes | BinaryIO,
    llm_router: Router | None,
) -> tuple[str | None, bool]:
    json_obj: Final = _read_first_json_object_strict(file_source)
    if json_obj is None:
        return None, False
    candidate_model: Final = get_model_from_json_obj(json_object=json_obj)
    if not isinstance(candidate_model, str) or not is_known_model(model=candidate_model, llm_router=llm_router):
        return None, False
    return candidate_model, True


def _rewrite_alias_rows_to_deployment_model(
    file: FileTypes, alias: str, deployment_model: str, provider: str, spool: IO[bytes]
) -> FileTypes:
    rewritten: Final = rewrite_rows_naming_model(
        file_content=file,
        model=alias,
        new_model=batch_row_model_for_deployment(deployment_model, provider),
        output_file=spool,
    )
    if rewritten is not spool:
        return file
    if isinstance(file, tuple):
        return (file[0], spool, file[2] if len(file) > 2 else None)
    return ("modified_file.jsonl", spool, "application/jsonl")


async def _deprecated_loadbalanced_create_file(
    llm_router: Router | None,
    router_model: str,
    _create_file_request: CreateFileRequest,
) -> OpenAIFileObject:
    if llm_router is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "LLM Router not initialized. Ensure models added to proxy."},
        )

    response: Final = await llm_router.acreate_file(model=router_model, **_create_file_request)
    return response


async def _with_recorded_owner(
    response: OpenAIFileObject,
    provider_file_id: str,
    model_key: str,
    proxy_logging_obj: ProxyLogging,
    user_api_key_dict: UserAPIKeyAuth,
) -> OpenAIFileObject:
    managed_files_obj: Final = proxy_logging_obj.get_proxy_hook("managed_files")
    if isinstance(managed_files_obj, ManagedFileIdWriter):
        await managed_files_obj.store_unified_file_id(
            file_id=response.id,
            file_object=response,
            litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
            model_mappings={model_key: provider_file_id},
            user_api_key_dict=user_api_key_dict,
        )
    return response


async def _forget_recorded_owner(
    proxy_logging_obj: ProxyLogging, file_id: str, user_api_key_dict: UserAPIKeyAuth
) -> None:
    managed_files_obj: Final = proxy_logging_obj.get_proxy_hook("managed_files")
    if isinstance(managed_files_obj, ManagedFileIdForgetter):
        await managed_files_obj.forget_unified_file_id(
            file_id=file_id, litellm_parent_otel_span=user_api_key_dict.parent_otel_span
        )


async def route_create_file(
    llm_router: Router | None,
    _create_file_request: CreateFileRequest,
    purpose: OpenAIFilesPurpose,
    proxy_logging_obj: ProxyLogging,
    user_api_key_dict: UserAPIKeyAuth,
    target_model_names_list: list[str],
    is_router_model: bool,
    router_model: str | None,
    custom_llm_provider: str,
    model: str | None = None,
    target_storage: str | None = "default",
    *,
    approved_model: str | None = None,
    approved_targets: tuple[str, ...] | None = None,
    admitted_provider_destination: AdmittedProviderDestination | None = None,
) -> OpenAIFileObject:
    """
    Route file creation request to the appropriate provider.

    Priority:
    1. If target_storage is specified and not "default" -> use storage backend
    2. If model parameter provided -> use model credentials and encode ID
    3. If target_model_names_list -> managed files (requires DB, supports loadbalancing)
    4. If enable_loadbalancing_on_batch_endpoints -> deprecated loadbalancing
    5. Else -> use custom_llm_provider with files_settings

    Callers that already authorized the selectors and showed the destination to pre-call hooks pass
    `approved_targets`, plus `admitted_provider_destination` for a provider-only upload. The provider
    branch then forwards only if the live router still selects that exact deployment with the same
    credentials, and rejects the upload otherwise.
    """

    explicit_storage: Final = target_storage if target_storage and target_storage != "default" else None
    if explicit_storage == LITELLM_DB_STORAGE_BACKEND_NAME:
        _raise_reserved_litellm_db_storage_error()
    if approved_targets is None:
        await _authorize_upload_selectors(model, target_model_names_list, llm_router, user_api_key_dict)
    executed_model: Final = await _litellm_executed_batch_input_model(
        llm_router, purpose, model, target_model_names_list, user_api_key_dict, explicit_storage
    )
    storage: Final = explicit_storage or (LITELLM_DB_STORAGE_BACKEND_NAME if executed_model is not None else None)
    if storage is not None:
        from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
            extract_file_data,
        )
        from litellm.proxy.openai_files_endpoints.storage_backend_service import (
            StorageBackendFileService,
        )
        from litellm.proxy.proxy_server import prisma_client

        return await StorageBackendFileService.upload_file_to_storage_backend(
            file_data=extract_file_data(_create_file_request["file"]),
            target_storage=storage,
            target_model_names=(executed_model,) if executed_model is not None else target_model_names_list,
            purpose=purpose,
            proxy_logging_obj=proxy_logging_obj,
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
        )

    # NEW: Handle model-based routing (no DB required)
    if model is not None:
        actual_model: Final = _resolve_credential_upload_model_name(
            model,
            llm_router,
            user_api_key_dict.team_id,
            use_team_credentials=False,
        )
        if approved_model is not None and actual_model != approved_model:
            raise ProxyException(
                message=(
                    f"Model '{model}' resolved to '{actual_model}' after upstream Files API capability check, "
                    f"which differs from hook-evaluated destination '{approved_model}'."
                ),
                type="invalid_request_error",
                param="model",
                code=400,
            )
        # Get credentials from model_list via router
        credentials: Final = await get_authorized_credentials_for_model(
            llm_router=llm_router,
            model_id=model,
            user_api_key_dict=user_api_key_dict,
            operation_context="file upload",
        )

        # Merge credentials into the request
        prepare_data_with_credentials(
            data=_create_file_request,
            credentials={**credentials, **configured_drop_params(llm_router, model, _create_file_request)},
            keep_request_buckets=True,
        )

        with tempfile.SpooledTemporaryFile(max_size=REWRITE_SPOOL_BYTES) as rewrite_spool:
            upload_request: Final[CreateFileRequest] = (
                {
                    **_create_file_request,
                    "file": await asyncio.to_thread(
                        _rewrite_alias_rows_to_deployment_model,
                        _create_file_request["file"],
                        model,
                        credentials["model"],
                        credentials["custom_llm_provider"],
                        rewrite_spool,
                    ),
                }
                if should_replace_model_in_jsonl(
                    purpose=purpose, passthrough=_create_file_request.get("passthrough") is True
                )
                else _create_file_request
            )

            # Create the file with model credentials
            routed_upload: Final[OpenAIFileObject] = await litellm.acreate_file(
                **upload_request,
                custom_llm_provider=credentials["custom_llm_provider"],
            )

        provider_file_id: Final = routed_upload.id
        routed_upload.id = encode_file_id_with_model(file_id=provider_file_id, model=model)
        return await _with_recorded_owner(routed_upload, provider_file_id, model, proxy_logging_obj, user_api_key_dict)

    # Handle managed files (supports loadbalancing via llm_router.acreate_file)
    # Priority: Check for managed files BEFORE deprecated loadbalancing
    if target_model_names_list:
        if approved_targets is not None:
            actual_targets: Final = tuple(
                dict.fromkeys(
                    _resolve_router_upload_model_name(
                        target,
                        llm_router,
                        user_api_key_dict.team_id,
                        is_executed_batch_target=False,
                    )
                    for target in target_model_names_list
                )
            )
            if actual_targets != approved_targets:
                raise ProxyException(
                    message=(
                        "Target model routing destination changed after upstream Files API capability check; "
                        "pass the destination model group explicitly in `target_model_names`."
                    ),
                    type="invalid_request_error",
                    param="target_model_names",
                    code=400,
                )
        managed_files_obj: Final = proxy_logging_obj.get_proxy_hook("managed_files")
        if managed_files_obj is None:
            raise ProxyException(
                message="Managed files hook not found",
                type=ProxyErrorTypes.internal_server_error.value,
                param=None,
                code=500,
            )
        if llm_router is None:
            raise ProxyException(
                message="LLM Router not found",
                type=ProxyErrorTypes.internal_server_error.value,
                param=None,
                code=500,
            )
        if not isinstance(managed_files_obj, BaseFileEndpoints):
            raise ProxyException(
                message="Managed files hook is not a BaseFileEndpoints",
                type=ProxyErrorTypes.internal_server_error.value,
                param=None,
                code=500,
            )
        # Managed files internally calls llm_router.acreate_file() which includes loadbalancing
        return await managed_files_obj.acreate_file(
            llm_router=llm_router,
            create_file_request=_create_file_request,
            target_model_names_list=target_model_names_list,
            litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
            user_api_key_dict=user_api_key_dict,
        )
    # EXISTING: Deprecated loadbalancing approach (for backwards compatibility when not using managed files)
    use_legacy_batch_loadbalancing: Final = (
        purpose == "batch" and litellm.enable_loadbalancing_on_batch_endpoints is True
    )
    if use_legacy_batch_loadbalancing and is_router_model and router_model is not None:
        loadbalanced_file: Final = await _deprecated_loadbalanced_create_file(
            llm_router=llm_router,
            router_model=router_model,
            _create_file_request=_create_file_request,
        )
        return await _with_recorded_owner(
            loadbalanced_file, loadbalanced_file.id, router_model, proxy_logging_obj, user_api_key_dict
        )
    provider_selection: Final = await _provider_selection_for_dispatch(
        admitted_provider_destination,
        pre_approved=approved_targets is not None,
        llm_router=llm_router,
        user_api_key_dict=user_api_key_dict,
        custom_llm_provider=custom_llm_provider,
    )
    apply_provider_credential_selection(
        data=cast(dict, _create_file_request),  # cast-ok: TypedDict is a plain dict at runtime; merged in place
        selection=provider_selection,
        keep_request_buckets=True,
    )
    llm_provider_config: Final = get_files_provider_config(custom_llm_provider=custom_llm_provider)
    if llm_provider_config is not None:
        _create_file_request.update(llm_provider_config)
    _create_file_request.pop("custom_llm_provider", None)
    provider_upload_request: Final = cast(  # cast-ok: files_settings and router defaults add undeclared keys
        CreateFileRequest, {**_create_file_request, **router_default_drop_params(llm_router, _create_file_request)}
    )
    provider_file: Final[OpenAIFileObject] = await litellm.acreate_file(
        **provider_upload_request, custom_llm_provider=custom_llm_provider
    )
    return await _with_recorded_owner(
        provider_file,
        provider_file.id,
        provider_upload_model_id(custom_llm_provider),
        proxy_logging_obj,
        user_api_key_dict,
    )


async def _upload_provider(request: Request, provider: str | None) -> str:
    return (
        provider
        or get_custom_llm_provider_from_request_headers(request=request)
        or get_custom_llm_provider_from_request_query(request=request)
        or await get_custom_llm_provider_from_request_body(request=request)
        or "openai"
    )


async def _upload_purpose(
    request: Request,
    provider: str | None = None,
    purpose: str | None = Form(default=None),
) -> str:
    if purpose is not None:
        return purpose
    if await _upload_provider(request, provider) == LlmProviders.ANTHROPIC.value:
        return "messages"
    raise RequestValidationError(
        [{"type": "missing", "loc": ("body", "purpose"), "msg": "Field required", "input": None}]
    )


@router.post(
    "/{provider}/v1/files",
    dependencies=[Depends(user_api_key_auth)],
    tags=["files"],
)
@router.post(
    "/v1/files",
    dependencies=[Depends(user_api_key_auth)],
    tags=["files"],
)
@router.post(
    "/files",
    dependencies=[Depends(user_api_key_auth)],
    tags=["files"],
)
async def create_file(
    request: Request,
    fastapi_response: Response,
    purpose: str = Depends(_upload_purpose),
    target_model_names: str = Form(default=""),
    target_storage: str = Form(default="default"),
    provider: str | None = None,
    custom_llm_provider: str = Form(default="openai"),
    file: UploadFile = File(...),
    litellm_metadata: str | None = Form(default=None),
    passthrough: bool = Form(default=False),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Upload a file that can be used across - Assistants API, Batch API 
    This is the equivalent of POST https://api.openai.com/v1/files

    Supports Identical Params as: https://platform.openai.com/docs/api-reference/files/create

    Pre-call hooks (`call_type="acreate_file"`) receive `purpose`, `file`, explicit
    `target_storage` overrides, destination-resolved `model` and `target_model_names`, and the
    raw caller selectors in `requested_model` and `requested_target_model_names`. A provider-only
    upload that forwards with a configured deployment's credentials exposes that deployment's
    model name in `model`. Selectors and `target_storage` are read-only in upload hooks: hooks may
    inspect them and return an error or raise an exception to reject the upload, while mutating
    them is rejected with HTTP 400.

    Example Curl
    ```
    curl http://localhost:4000/v1/files \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
        -F purpose="batch" \
        -F file="@mydata.jsonl"
        -F expires_after[anchor]="created_at" \
        -F expires_after[seconds]=2592000
    ```
    """
    from litellm.proxy.proxy_server import (
        add_litellm_data_to_request,
        general_settings,
        general_settings_view,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        version,
    )

    data: dict = {}
    # Spools this request owns. Starlette owns the upload handle; anything the guardrail scan
    # opens is ours, and a batch upload that fails after the scan would otherwise hold the
    # descriptor and its disk blocks until the collector runs.
    spools: Final[list[BinaryIO]] = []  # mutable-ok: filled as the scan opens handles
    try:
        unsafe_filename_failure: Final = check_unsafe_filename(file.filename)
        if unsafe_filename_failure is not None:
            raise_upload_validation_failure(unsafe_filename_failure)

        max_file_size_mb: Final = coerce_optional_int_setting(general_settings.get("max_file_size_mb"))

        # Batch uploads can be gigabytes. Starlette has already spooled the upload
        # to disk, so stream from that handle instead of reading it into memory.
        # Other uploads stay in-memory bytes, bounded to max_file_size_mb (plus one
        # byte, to still tell "exactly at the limit" from "over it") when it is set,
        # so an oversized upload cannot be read to completion before it is rejected.
        file_source: bytes | BinaryIO
        if purpose == "batch":
            await file.seek(0)
            file_source = file.file
        elif max_file_size_mb is not None and max_file_size_mb > 0:
            file_source = await file.read(max_file_size_mb * MB + 1)
        else:
            file_source = await file.read()
        custom_llm_provider = await _upload_provider(request, provider)

        # Extract file creation parameters using utility function
        request_body: Final = await read_request_body(request=request) or {}
        validated_request_body: Final = _REQUEST_BODY_ADAPTER.validate_python(request_body)
        enforce_team_s3_bucket_allowlist(
            request_body=validated_request_body,
            general_settings=general_settings_view(),
            llm_router=llm_router,
            team_metadata=user_api_key_dict.team_metadata,
            team_id=user_api_key_dict.team_id,
        )
        file_params: Final = await extract_file_creation_params(
            request=request,
            request_body=request_body,
            target_model_names_form=target_model_names,
            target_storage_form=target_storage,
        )

        target_storage = file_params.target_storage
        target_model_names_list: Final = file_params.target_model_names
        model_param: Final = file_params.model

        _enforce_target_model_limit(target_model_names_list)
        validate_managed_files_requirement(target_model_names=target_model_names_list, model=model_param)
        await _authorize_upload_selectors(model_param, target_model_names_list, llm_router, user_api_key_dict)

        # Prepare the data for forwarding

        valid_purposes: Final = get_args(OpenAIFilesPurpose)
        if purpose not in valid_purposes:
            raise ProxyException(
                message=f"Invalid purpose: {purpose}. Must be one of: {valid_purposes}",
                type="invalid_request_error",
                param="purpose",
                code=400,
            )
        # Cast purpose to OpenAIFilesPurpose type
        purpose = cast(OpenAIFilesPurpose, purpose)

        general_size_failure: Final = check_upload_file_size(file_source, max_file_size_mb)
        if general_size_failure is not None:
            raise_upload_validation_failure(general_size_failure)

        allowed_extensions: Final = coerce_optional_str_list_setting(general_settings.get("allowed_file_extensions"))
        allowed_extension_failure: Final = check_allowed_extension(file.filename, allowed_extensions)
        if allowed_extension_failure is not None:
            raise_upload_validation_failure(allowed_extension_failure)

        blocked_extensions: Final = coerce_optional_str_list_setting(general_settings.get("blocked_file_extensions"))
        blocked_extension_failure: Final = check_blocked_extension(file.filename, blocked_extensions)
        if blocked_extension_failure is not None:
            raise_upload_validation_failure(blocked_extension_failure)

        if passthrough:
            _validate_passthrough_upload(
                purpose=purpose,
                target_model_names=target_model_names_list,
                model=model_param,
                target_storage=target_storage,
                llm_router=llm_router,
                team_id=user_api_key_dict.team_id,
            )

        if purpose == "batch":
            batch_file_failure: Final = await asyncio.to_thread(
                check_batch_file_upload,
                file.filename,
                file_source,
                _MAX_BATCH_FILE_SIZE_MB_ADAPTER.validate_python(general_settings.get("max_batch_file_size_mb")),
                PASSTHROUGH_BATCH_LINE_SHAPE if passthrough else BATCH_LINE_SHAPE,
                batch_file_record_limit(user_api_key_dict, general_settings_view()),
            )
            if batch_file_failure is not None:
                raise_batch_file_validation_failure(batch_file_failure)

        data = {"passthrough": True} if passthrough else {}

        # Parse expires_after if provided
        expires_after: FileExpiresAfter | None = None
        form_data_raw: Final = await request.form()
        form_data_dict: Final[Mapping[str, object]] = dict(form_data_raw)
        raw_litellm_metadata: Final = extract_nested_form_metadata(form_data=form_data_dict, prefix="litellm_metadata[")
        await _enforce_multipart_guardrail_permissions(raw_litellm_metadata, user_api_key_dict)
        extracted_litellm_metadata: Final[Mapping[str, object] | None] = _sanitize_multipart_litellm_metadata(
            raw_litellm_metadata
        )
        expires_after_anchor: Final = form_data_raw.get("expires_after[anchor]")
        expires_after_seconds_str: Final = form_data_raw.get("expires_after[seconds]")

        # Add litellm_metadata to data if provided (from form field)
        if extracted_litellm_metadata is not None:
            data["litellm_metadata"] = extracted_litellm_metadata
        if isinstance(s3_bucket_name := form_data_raw.get("s3_bucket_name"), str) and s3_bucket_name:
            data["s3_bucket_name"] = s3_bucket_name

        if expires_after_anchor is not None or expires_after_seconds_str is not None:
            if expires_after_anchor is None or expires_after_seconds_str is None:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": "Both expires_after[anchor] and expires_after[seconds] must be provided if expires_after is specified",
                    },
                )

            # Validate expires_after[anchor] is a string (not UploadFile)
            if isinstance(expires_after_anchor, UploadFile):
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": "expires_after[anchor] must be a string, not a file upload",
                    },
                )

            # Validate expires_after[seconds] is a string (not UploadFile)
            # Use positive isinstance check for proper type narrowing (matches codebase pattern)
            if not isinstance(expires_after_seconds_str, str):
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": "expires_after[seconds] must be a string, not a file upload",
                    },
                )
            # After this check, mypy knows expires_after_seconds_str is str
            expires_after_seconds_str_validated: Final[str] = expires_after_seconds_str

            # Validate anchor is "created_at"
            if expires_after_anchor != "created_at":
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": f"expires_after[anchor] must be 'created_at', got '{expires_after_anchor}'",
                    },
                )

            # Convert seconds to int
            try:
                expires_after_seconds: Final = int(expires_after_seconds_str_validated)
            except (ValueError, TypeError) as e:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": f"expires_after[seconds] must be a valid integer, got '{expires_after_seconds_str}': {e}",
                    },
                )

            # Use literal "created_at" (not variable) for TypedDict to satisfy Literal type
            expires_after = FileExpiresAfter(
                anchor="created_at",  # Literal, not expires_after_anchor variable
                seconds=expires_after_seconds,
            )

        if purpose == "batch":
            await enforce_batch_file_upload_limit(
                proxy_logging_obj.file_usage_cache, user_api_key_dict, general_settings_view()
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

        uploaded_file_info: Final[UploadedFileInfo] = {
            "filename": file.filename,
            "content_type": file.content_type,
            "size": file.size,
        }
        explicit_storage: Final = target_storage if target_storage and target_storage != "default" else None
        if explicit_storage == LITELLM_DB_STORAGE_BACKEND_NAME:
            _raise_reserved_litellm_db_storage_error()
        expected_hook_targets: Final = tuple(target_model_names_list)
        uses_legacy_batch_router: Final = (
            purpose == "batch"
            and litellm.enable_loadbalancing_on_batch_endpoints is True
            and model_param is None
            and not expected_hook_targets
            and explicit_storage is None
        )
        legacy_router_target: Final = (
            await asyncio.to_thread(_extract_legacy_batch_router_model, file_source, llm_router)
            if uses_legacy_batch_router
            else (None, False)
        )
        router_model: Final = legacy_router_target[0]
        is_router_model: Final = legacy_router_target[1]
        if is_router_model and router_model is not None:
            await authorize_model_for_key(
                model_id=router_model,
                llm_router=llm_router,
                user_api_key_dict=user_api_key_dict,
            )
        hook_requested_model: Final = (
            model_param if model_param is not None else (router_model if is_router_model else None)
        )
        uses_provider_route: Final = (
            explicit_storage is None and model_param is None and not expected_hook_targets and not is_router_model
        )
        provider_selection: Final = (
            await model_less_provider_selection(llm_router, user_api_key_dict, custom_llm_provider)
            if uses_provider_route
            else None
        )
        uses_executed_batch_storage: Final = purpose == "batch" and explicit_storage is None
        expected_resolved_targets: Final = (
            tuple(
                dict.fromkeys(
                    _resolve_router_upload_model_name(
                        target,
                        llm_router,
                        user_api_key_dict.team_id,
                        is_executed_batch_target=(
                            uses_executed_batch_storage
                            and model_param is None
                            and llm_router is not None
                            and _names_a_litellm_executed_provider(llm_router, target, user_api_key_dict.team_id)
                        ),
                    )
                    for target in expected_hook_targets
                )
            )
            if expected_hook_targets
            else ()
        )
        expected_resolved_model: Final = (
            None
            if explicit_storage is not None
            else (
                _resolve_credential_upload_model_name(
                    model_param,
                    llm_router,
                    user_api_key_dict.team_id,
                    use_team_credentials=(
                        uses_executed_batch_storage
                        and llm_router is not None
                        and _names_a_litellm_executed_provider(llm_router, model_param, user_api_key_dict.team_id)
                    ),
                )
                if model_param is not None
                else (
                    _resolve_router_upload_model_name(hook_requested_model, llm_router, user_api_key_dict.team_id)
                    if hook_requested_model is not None
                    else (provider_selection.model_name if provider_selection is not None else None)
                )
            )
        )
        data["purpose"] = purpose
        data["file"] = uploaded_file_info
        if explicit_storage is not None:
            data["target_storage"] = explicit_storage
        if expected_hook_targets:
            data["target_model_names"] = list(expected_resolved_targets)
            data["requested_target_model_names"] = list(expected_hook_targets)
        if expected_resolved_model is not None:
            data["model"] = expected_resolved_model
        if hook_requested_model is not None:
            data["requested_model"] = hook_requested_model
        hooked_data: Final = await proxy_logging_obj.pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            data=data,
            call_type="acreate_file",
        )
        data = hooked_data if hooked_data is not None else data
        request_metadata: Final = _verify_hook_selectors_unchanged(
            data,
            expected_model=expected_resolved_model,
            expected_requested_model=hook_requested_model,
            expected_targets=expected_resolved_targets,
            expected_requested_targets=expected_hook_targets,
            expected_target_storage=explicit_storage,
        )
        for hook_key in (
            (
                "purpose",
                "file",
                "target_storage",
                "target_model_names",
                "requested_target_model_names",
                "model",
                "requested_model",
            )
            if passthrough
            else (
                "purpose",
                "file",
                "target_storage",
                "target_model_names",
                "requested_target_model_names",
                "model",
                "requested_model",
                "passthrough",
            )
        ):
            data.pop(hook_key, None)
        if passthrough:
            data["passthrough"] = True

        # /v1/files stores its proxy metadata under litellm_metadata, not metadata
        scan_result: Final = await _scan_batch_upload(
            file_source=file_source,
            purpose=purpose,
            passthrough=passthrough,
            request_metadata=request_metadata,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
        )
        if scan_result is not None and scan_result.changes:
            # The caller sees this in the response; a proxy admin needs it server side too,
            # and it has to land before the post-call hook for logging callbacks to pick it up.
            get_or_create_metadata_bucket(data)[1]["batch_guardrail"] = scan_result.report().model_dump()
            verbose_proxy_logger.warning(
                "batch guardrails changed %s of %s records in %s: %s",
                len(scan_result.changes),
                scan_result.scanned_records,
                file.filename,
                scan_result.summary(),
            )

        # Prepare the file data according to FileTypes
        if scan_result is not None:
            spools.append(scan_result.redactions)
        upload_source: Final = (
            await asyncio.to_thread(rewrite_batch_input_file, file_source, scan_result)
            if scan_result is not None and scan_result.changes
            else file_source
        )
        if upload_source is not file_source:
            spools.append(upload_source)
            if uses_legacy_batch_router:
                surviving_router_target: Final = await asyncio.to_thread(
                    _extract_legacy_batch_router_model, upload_source, llm_router
                )
                if surviving_router_target != legacy_router_target:
                    raise ProxyException(
                        message=(
                            "Batch guardrail filtering changed the upload route derived from the first surviving "
                            "record; pass an explicit `model` or `target_model_names` parameter for this upload."
                        ),
                        type="invalid_request_error",
                        param="model",
                        code=400,
                    )
        file_data: Final = (file.filename, upload_source, file.content_type)

        # Apply team-level file expiry enforcement
        team_metadata: Final = user_api_key_dict.team_metadata or {}
        enforced_file_expiry: Final = team_metadata.get("enforced_file_expires_after")
        if enforced_file_expiry is not None:
            if "anchor" not in enforced_file_expiry or "seconds" not in enforced_file_expiry:
                raise HTTPException(
                    status_code=500,
                    detail={
                        "error": "Server configuration error: team metadata field 'enforced_file_expires_after' is malformed - must contain 'anchor' and 'seconds' keys. Contact your team or proxy admin to fix this setting.",
                    },
                )
            if enforced_file_expiry["anchor"] != "created_at":
                raise HTTPException(
                    status_code=500,
                    detail={
                        "error": f"Server configuration error: team metadata field 'enforced_file_expires_after' has invalid anchor '{enforced_file_expiry['anchor']}' - must be 'created_at'. Contact your team or proxy admin to fix this setting.",
                    },
                )
            expires_after = FileExpiresAfter(
                anchor="created_at",
                seconds=int_of(_JSON_VALUE_ADAPTER.validate_python(enforced_file_expiry["seconds"])),
            )

        verbose_proxy_logger.debug("create_file expires_after: %s", expires_after)

        _create_file_request: Final = CreateFileRequest(
            file=file_data,
            purpose=cast(CREATE_FILE_REQUESTS_PURPOSE, purpose),
            expires_after=expires_after,
            **data,
        )

        response = await route_create_file(
            llm_router=llm_router,
            _create_file_request=_create_file_request,
            purpose=purpose,
            proxy_logging_obj=proxy_logging_obj,
            user_api_key_dict=user_api_key_dict,
            target_model_names_list=target_model_names_list,
            is_router_model=is_router_model,
            router_model=router_model,
            custom_llm_provider=custom_llm_provider,
            model=model_param,
            target_storage=target_storage,
            approved_model=expected_resolved_model,
            approved_targets=expected_resolved_targets,
            admitted_provider_destination=(
                AdmittedProviderDestination(provider_selection) if uses_provider_route else None
            ),
        )

        if response is None:
            raise HTTPException(
                status_code=500,
                detail={"error": "Failed to create file. Please try again."},
            )
        ### ALERTING ###
        asyncio.create_task(
            proxy_logging_obj.update_request_status(litellm_call_id=data.get("litellm_call_id", ""), status="success")
        )

        ## POST CALL HOOKS ###
        _response: Final = await proxy_logging_obj.post_call_success_hook(
            data=data, user_api_key_dict=user_api_key_dict, response=response
        )
        if _response is not None and isinstance(_response, OpenAIFileObject):
            response = _response

        if scan_result is not None and scan_result.changes:
            response.litellm_batch_guardrail = scan_result.report()

        ### RESPONSE HEADERS ###
        hidden_params: Final = getattr(response, "_hidden_params", {}) or {}
        model_id: Final = hidden_params.get("model_id", None) or ""
        cache_key: Final = hidden_params.get("cache_key", None) or ""
        api_base: Final = hidden_params.get("api_base", None) or ""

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
            request_data=data,
            dispatched_call_type=CallTypes.acreate_file.value,
        )
        verbose_proxy_logger.exception("litellm.proxy.proxy_server.create_file(): Exception occured - %s", e)
        if isinstance(e, ProxyException):
            raise e
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "message", str(e.detail)),
                type=openai_error_type(e, error_status_code(e, status.HTTP_400_BAD_REQUEST)),
                param=openai_error_param(e),
                headers=relayable_raised_headers(e),
                code=error_status_code(e, status.HTTP_400_BAD_REQUEST),
            )
        else:
            error_msg: Final = f"{e}"
            raise with_notice_when_the_create_may_exist(
                ProxyException(
                    message=getattr(e, "message", error_msg),
                    type=openai_error_type(e, error_status_code(e, 500)),
                    param=openai_error_param(e),
                    code=error_status_code(e, 500),
                ),
                e,
                "file",
            )
    finally:
        for spool in spools:
            spool.close()


@router.get(
    "/{provider}/v1/files/{file_id:path}/content",
    dependencies=[Depends(user_api_key_auth)],
    tags=["files"],
)
@router.get(
    "/v1/files/{file_id:path}/content",
    dependencies=[Depends(user_api_key_auth)],
    tags=["files"],
)
@router.get(
    "/files/{file_id:path}/content",
    dependencies=[Depends(user_api_key_auth)],
    tags=["files"],
)
async def get_file_content(
    request: Request,
    fastapi_response: Response,
    file_id: str,
    provider: str | None = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Returns information about a specific file. that can be used across - Assistants API, Batch API 
    This is the equivalent of GET https://api.openai.com/v1/files/{file_id}/content

    Supports Identical Params as: https://platform.openai.com/docs/api-reference/files/retrieve-contents

    Example Curl
    ```
    curl http://localhost:4000/v1/files/file-abc123/content \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY"

    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        general_settings_view,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        version,
    )

    data: dict = {"file_id": file_id}
    try:
        await validate_managed_id_requirement(
            resource_id=file_id,
            resource_kind="file",
            user_api_key_dict=user_api_key_dict,
            managed_files_obj=proxy_logging_obj.get_proxy_hook("managed_files"),
        )
        await enforce_file_download_limit(
            proxy_logging_obj.file_usage_cache, user_api_key_dict, general_settings_view(), file_id
        )

        # Include original request and headers in the data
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
            route_type="afile_content",
        )

        custom_llm_provider: Final = (
            provider
            or get_custom_llm_provider_from_request_headers(request=request)
            or get_custom_llm_provider_from_request_query(request=request)
            or await get_custom_llm_provider_from_request_body(request=request)
            or "openai"
        )

        ## check if file_id is a litellm managed file
        is_base64_unified_file_id: Final = is_base64_encoded_unified_file_id(file_id)
        if is_base64_unified_file_id:
            managed_files_obj: Final = proxy_logging_obj.get_proxy_hook("managed_files")
            if managed_files_obj is None:
                raise ProxyException(
                    message="Managed files hook not found",
                    type=ProxyErrorTypes.internal_server_error.value,
                    param=None,
                    code=500,
                )
            if llm_router is None:
                raise ProxyException(
                    message="LLM Router not found",
                    type=ProxyErrorTypes.internal_server_error.value,
                    param=None,
                    code=500,
                )
            if not isinstance(managed_files_obj, BaseFileEndpoints):
                raise ProxyException(
                    message="Managed files hook is not a BaseFileEndpoints",
                    type=ProxyErrorTypes.internal_server_error.value,
                    param=None,
                    code=500,
                )

            # Check if file is stored in a storage backend (check DB)
            if (
                has_attributes(managed_files_obj, _CarriesPrismaClient, "prisma_client")
                and managed_files_obj.prisma_client
            ):
                prisma_client: Final = managed_files_obj.prisma_client
                db_file: Final = await ManagedFileRepository(prisma_client).table.find_first(
                    where={"unified_file_id": file_id}
                )
                if db_file and db_file.storage_backend and db_file.storage_url:
                    # File is stored in a storage backend, download it
                    from litellm.llms.base_llm.files.storage_backend_factory import (
                        get_storage_backend,
                    )

                    storage_backend_name: Final = db_file.storage_backend
                    storage_url: Final = db_file.storage_url

                    try:
                        # Get storage backend (uses same env vars as callback)
                        storage_backend: Final = get_storage_backend(storage_backend_name, prisma_client=prisma_client)
                        file_content: Final = await storage_backend.download_file(storage_url)

                        # Return file content
                        from fastapi.responses import Response as FastAPIResponse

                        return FastAPIResponse(
                            content=file_content,
                            media_type="application/octet-stream",
                        )
                    except ValueError as e:
                        raise ProxyException(
                            message=f"Storage backend error: {e}",
                            type="invalid_request_error",
                            param="file_id",
                            code=400,
                        )

            model: Final = cast(str | None, data.get("model"))
            if model:
                response = await llm_router.afile_content(
                    **{
                        "model": model,
                        "file_id": file_id,
                        **data,
                    }
                )

            else:
                response = await managed_files_obj.afile_content(
                    **{
                        "file_id": file_id,
                        "litellm_parent_otel_span": user_api_key_dict.parent_otel_span,
                        "llm_router": llm_router,
                        **data,
                    }
                )
        else:
            if is_managed_cloud_storage_uri(file_id) and user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
                raise HTTPException(
                    status_code=403,
                    detail="Raw cloud storage file ids can only be retrieved by a proxy admin key. Use the LiteLLM managed file id returned when the file was created.",
                )
            # Check for model-based credential routing
            (
                should_route,
                model_used,
                original_file_id,
                credentials,
            ) = await handle_model_based_routing(
                file_id=file_id,
                request=request,
                llm_router=llm_router,
                data=data,
                user_api_key_dict=user_api_key_dict,
                check_file_id_encoding=True,
            )

            if not should_route:
                await apply_team_provider_credentials(
                    data=data,
                    llm_router=llm_router,
                    user_api_key_dict=user_api_key_dict,
                    custom_llm_provider=custom_llm_provider,
                )

            from litellm.proxy.openai_files_endpoints.file_content_streaming_handler import (
                FileContentStreamingHandler,
            )

            (
                resolved_custom_llm_provider,
                resolved_file_id,
                resolved_streaming_data,
            ) = FileContentStreamingHandler.resolve_streaming_request_params(
                custom_llm_provider=custom_llm_provider,
                file_id=file_id,
                data=data,
                should_route=should_route,
                original_file_id=original_file_id,
                credentials=credentials,
            )

            if FileContentStreamingHandler.should_stream_file_content(
                custom_llm_provider=resolved_custom_llm_provider,
            ):
                verbose_proxy_logger.debug(
                    "Using streaming file content helper for custom_llm_provider=%s, original_file_id=%s, file_id=%s, model_used=%s",
                    resolved_custom_llm_provider,
                    original_file_id,
                    resolved_file_id,
                    model_used,
                )
                return await FileContentStreamingHandler.get_streaming_file_content_response(
                    custom_llm_provider=resolved_custom_llm_provider,
                    file_id=resolved_file_id,
                    data=resolved_streaming_data,
                    proxy_logging_obj=proxy_logging_obj,
                    user_api_key_dict=user_api_key_dict,
                    version=version,
                )

            if should_route and credentials is not None:
                # Use model-based routing with credentials from config
                prepare_data_with_credentials(
                    data=data,
                    credentials=credentials,
                    file_id=original_file_id,  # Use decoded file ID if from encoded ID
                )
                response = await litellm.afile_content(
                    custom_llm_provider=credentials["custom_llm_provider"],
                    **data,
                )

                verbose_proxy_logger.debug(
                    f"Retrieved file content using model: {model_used}"
                    + (f", file_id: {file_id} -> {original_file_id}" if original_file_id else "")
                )
            else:
                # Fallback to default behavior (uses env variables or provider-based routing)
                response = await litellm.afile_content(
                    **{
                        "custom_llm_provider": custom_llm_provider,
                        "file_id": file_id,
                        **data,
                    }
                )

        ### ALERTING ###
        asyncio.create_task(
            proxy_logging_obj.update_request_status(litellm_call_id=data.get("litellm_call_id", ""), status="success")
        )

        ### RESPONSE HEADERS ###
        hidden_params: Final = getattr(response, "_hidden_params", {}) or {}
        model_id: Final = hidden_params.get("model_id", None) or ""
        cache_key: Final = hidden_params.get("cache_key", None) or ""
        api_base: Final = hidden_params.get("api_base", None) or ""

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
        httpx_response: Final[httpx.Response | None] = getattr(response, "response", None)
        if httpx_response is None:
            raise ValueError(f"Invalid response - response.response is None - got {response}")

        return Response(
            content=httpx_response.content,
            status_code=httpx_response.status_code,
            headers=httpx_response.headers,
        )

    except Exception as e:
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data=data,
            dispatched_call_type=CallTypes.afile_content.value,
        )
        verbose_proxy_logger.exception("litellm.proxy.proxy_server.retrieve_file_content(): Exception occured - %s", e)
        verbose_proxy_logger.debug(traceback.format_exc())
        if isinstance(e, ProxyException):
            raise e
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "message", str(e.detail)),
                type=openai_error_type(e, error_status_code(e, status.HTTP_400_BAD_REQUEST)),
                param=openai_error_param(e),
                headers=relayable_raised_headers(e),
                code=error_status_code(e, status.HTTP_400_BAD_REQUEST),
            )
        else:
            error_msg: Final = f"{e}"
            raise ProxyException(
                message=getattr(e, "message", error_msg),
                type=openai_error_type(e, error_status_code(e, 500)),
                param=openai_error_param(e),
                code=error_status_code(e, 500),
            )


@router.get(
    "/{provider}/v1/files/{file_id:path}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["files"],
)
@router.get(
    "/v1/files/{file_id:path}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["files"],
)
@router.get(
    "/files/{file_id:path}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["files"],
)
async def get_file(
    request: Request,
    fastapi_response: Response,
    file_id: str,
    provider: str | None = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Returns information about a specific file. that can be used across - Assistants API, Batch API 
    This is the equivalent of GET https://api.openai.com/v1/files/{file_id}

    Supports Identical Params as: https://platform.openai.com/docs/api-reference/files/retrieve

    Example Curl
    ```
    curl http://localhost:4000/v1/files/file-abc123 \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY"

    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        proxy_config,
        proxy_logging_obj,
        version,
    )

    data: dict = {"file_id": file_id}
    try:
        await validate_managed_id_requirement(
            resource_id=file_id,
            resource_kind="file",
            user_api_key_dict=user_api_key_dict,
            managed_files_obj=proxy_logging_obj.get_proxy_hook("managed_files"),
        )

        custom_llm_provider: Final = (
            provider
            or get_custom_llm_provider_from_request_headers(request=request)
            or get_custom_llm_provider_from_request_query(request=request)
            or await get_custom_llm_provider_from_request_body(request=request)
            or "openai"
        )

        # Include original request and headers in the data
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
            route_type="afile_retrieve",
        )

        ## Check for model-based credential routing
        from litellm.proxy.proxy_server import llm_router

        (
            should_route,
            model_used,
            original_file_id,
            credentials,
        ) = await handle_model_based_routing(
            file_id=file_id,
            request=request,
            llm_router=llm_router,
            data=data,
            user_api_key_dict=user_api_key_dict,
            check_file_id_encoding=True,
            resolves_managed_file_ids=proxy_logging_obj.get_proxy_hook("managed_files") is not None,
        )

        if should_route and credentials is not None:
            # Use model-based routing with credentials from config
            prepare_data_with_credentials(
                data=data,
                credentials=credentials,
                file_id=original_file_id,
            )

            response = await litellm.afile_retrieve(
                custom_llm_provider=credentials["custom_llm_provider"],
                **data,
            )

            # Keep the encoded ID in response if it was originally encoded
            if original_file_id and response and hasattr(response, "id") and response.id:
                response.id = file_id

            verbose_proxy_logger.debug(
                f"Retrieved file using model: {model_used}"
                + (f", original_id: {original_file_id}" if original_file_id else "")
            )

        ## EXISTING: check if file_id is a litellm managed file
        elif is_base64_encoded_unified_file_id(file_id):
            managed_files_obj: Final = proxy_logging_obj.get_proxy_hook("managed_files")
            if managed_files_obj is None:
                raise ProxyException(
                    message="Managed files hook not found",
                    type=ProxyErrorTypes.internal_server_error.value,
                    param=None,
                    code=500,
                )
            if not isinstance(managed_files_obj, BaseFileEndpoints):
                raise ProxyException(
                    message="Managed files hook is not a BaseFileEndpoints",
                    type=ProxyErrorTypes.internal_server_error.value,
                    param=None,
                    code=500,
                )
            response = await managed_files_obj.afile_retrieve(
                file_id=file_id,
                litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
                llm_router=llm_router,
            )
        else:
            # Remove file_id from data to avoid "multiple values for keyword argument" error
            # data was initialized with {"file_id": file_id}
            data.pop("file_id", None)
            await apply_team_provider_credentials(
                data=data,
                llm_router=llm_router,
                user_api_key_dict=user_api_key_dict,
                custom_llm_provider=custom_llm_provider,
            )
            response = await litellm.afile_retrieve(
                custom_llm_provider=custom_llm_provider,
                file_id=file_id,
                **data,
            )

        ### ALERTING ###
        asyncio.create_task(
            proxy_logging_obj.update_request_status(litellm_call_id=data.get("litellm_call_id", ""), status="success")
        )

        ### RESPONSE HEADERS ###
        hidden_params: Final = getattr(response, "_hidden_params", {}) or {}
        model_id: Final = hidden_params.get("model_id", None) or ""
        cache_key: Final = hidden_params.get("cache_key", None) or ""
        api_base: Final = hidden_params.get("api_base", None) or ""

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
            request_data=data,
            dispatched_call_type=CallTypes.afile_retrieve.value,
        )
        verbose_proxy_logger.error("litellm.proxy.proxy_server.retrieve_file(): Exception occured - %s", e)
        verbose_proxy_logger.debug(traceback.format_exc())
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "message", str(e.detail)),
                type=openai_error_type(e, error_status_code(e, status.HTTP_400_BAD_REQUEST)),
                param=openai_error_param(e),
                headers=relayable_raised_headers(e),
                code=error_status_code(e, status.HTTP_400_BAD_REQUEST),
            )
        else:
            error_msg: Final = f"{e}"
            raise ProxyException(
                message=getattr(e, "message", error_msg),
                type=openai_error_type(e, error_status_code(e, 500)),
                param=openai_error_param(e),
                code=error_status_code(e, 500),
            )


@router.delete(
    "/{provider}/v1/files/{file_id:path}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["files"],
)
@router.delete(
    "/v1/files/{file_id:path}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["files"],
)
@router.delete(
    "/files/{file_id:path}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["files"],
)
async def delete_file(
    request: Request,
    fastapi_response: Response,
    file_id: str,
    provider: str | None = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Deletes a specified file. that can be used across - Assistants API, Batch API 
    This is the equivalent of DELETE https://api.openai.com/v1/files/{file_id}

    Supports Identical Params as: https://platform.openai.com/docs/api-reference/files/delete

    Example Curl
    ```
    curl http://localhost:4000/v1/files/file-abc123 \
    -X DELETE \
    -H "Authorization: Bearer $OPENAI_API_KEY"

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

    data: dict = {"file_id": file_id}
    try:
        await validate_managed_id_requirement(
            resource_id=file_id,
            resource_kind="file",
            user_api_key_dict=user_api_key_dict,
            managed_files_obj=proxy_logging_obj.get_proxy_hook("managed_files"),
        )
        if is_managed_cloud_storage_uri(file_id) and user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
            raise HTTPException(
                status_code=403,
                detail="Raw cloud storage file ids can only be deleted by a proxy admin key. Use the LiteLLM managed file id returned when the file was created.",
            )

        custom_llm_provider: Final = (
            provider
            or get_custom_llm_provider_from_request_headers(request=request)
            or get_custom_llm_provider_from_request_query(request=request)
            or await get_custom_llm_provider_from_request_body(request=request)
            or "openai"
        )

        # Call common_processing_pre_call_logic to trigger permission checks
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
            route_type="afile_delete",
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

        # Check for model-based credential routing
        (
            should_route,
            model_used,
            original_file_id,
            credentials,
        ) = await handle_model_based_routing(
            file_id=file_id,
            request=request,
            llm_router=llm_router,
            data=data,
            user_api_key_dict=user_api_key_dict,
            check_file_id_encoding=True,
            resolves_managed_file_ids=proxy_logging_obj.get_proxy_hook("managed_files") is not None,
        )

        if should_route and credentials is not None:
            # Use model-based routing with credentials from config
            prepare_data_with_credentials(
                data=data,
                credentials=credentials,
                file_id=original_file_id,
            )

            response = await litellm.afile_delete(
                custom_llm_provider=credentials["custom_llm_provider"],
                **data,
            )
            await _forget_recorded_owner(proxy_logging_obj, file_id, user_api_key_dict)

            verbose_proxy_logger.debug(
                f"Deleted file using model: {model_used}"
                + (f", original_id: {original_file_id}" if original_file_id else "")
            )

        ## EXISTING: check if file_id is a litellm managed file
        elif is_base64_encoded_unified_file_id(file_id):
            managed_files_obj: Final = proxy_logging_obj.get_proxy_hook("managed_files")
            if managed_files_obj is None:
                raise ProxyException(
                    message="Managed files hook not found",
                    type=ProxyErrorTypes.internal_server_error.value,
                    param=None,
                    code=500,
                )
            if llm_router is None:
                raise ProxyException(
                    message="LLM Router not found",
                    type=ProxyErrorTypes.internal_server_error.value,
                    param=None,
                    code=500,
                )
            if not isinstance(managed_files_obj, BaseFileEndpoints):
                raise ProxyException(
                    message="Managed files hook is not a BaseFileEndpoints",
                    type=ProxyErrorTypes.internal_server_error.value,
                    param=None,
                    code=500,
                )

            # Remove file_id from data to avoid duplicate keyword argument
            data_without_file_id: Final = {k: v for k, v in data.items() if k != "file_id"}
            response = await managed_files_obj.afile_delete(
                file_id=file_id,
                litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
                llm_router=llm_router,
                **data_without_file_id,
            )
        else:
            data.pop("file_id", None)
            await apply_team_provider_credentials(
                data=data,
                llm_router=llm_router,
                user_api_key_dict=user_api_key_dict,
                custom_llm_provider=custom_llm_provider,
            )
            response = await litellm.afile_delete(
                custom_llm_provider=custom_llm_provider,
                file_id=file_id,
                **data,
            )
            await _forget_recorded_owner(proxy_logging_obj, file_id, user_api_key_dict)

        ### ALERTING ###
        asyncio.create_task(
            proxy_logging_obj.update_request_status(litellm_call_id=data.get("litellm_call_id", ""), status="success")
        )

        ### RESPONSE HEADERS ###
        hidden_params: Final = getattr(response, "_hidden_params", {}) or {}
        model_id: Final = hidden_params.get("model_id", None) or ""
        cache_key: Final = hidden_params.get("cache_key", None) or ""
        api_base: Final = hidden_params.get("api_base", None) or ""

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
            request_data=data,
            dispatched_call_type=CallTypes.afile_delete.value,
        )
        verbose_proxy_logger.exception("litellm.proxy.proxy_server.delete_file(): Exception occured - %s", e)
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "message", str(e.detail)),
                type=openai_error_type(e, error_status_code(e, status.HTTP_400_BAD_REQUEST)),
                param=openai_error_param(e),
                headers=relayable_raised_headers(e),
                code=error_status_code(e, status.HTTP_400_BAD_REQUEST),
            )
        else:
            error_msg: Final = f"{e}"
            raise ProxyException(
                message=getattr(e, "message", error_msg),
                type=openai_error_type(e, error_status_code(e, 500)),
                param=openai_error_param(e),
                code=error_status_code(e, 500),
            )


def _as_file_list_page(response: object) -> object:
    if not isinstance(response, list):
        return response
    page: Final = build_list_page(_LISTED_FILES_ADAPTER.validate_python(response))
    return FileListPage.model_validate(page)


async def _list_owned_managed_files(
    managed_files_obj: BaseFileEndpoints,
    user_api_key_dict: UserAPIKeyAuth,
    purpose: str | None,
    limit: int | None,
    after: str | None,
    before: str | None,
    model_scope: FileListModelScope | None,
) -> FileListPage:
    return await managed_files_obj.afile_list(
        purpose=purpose,
        litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
        user_api_key_dict=user_api_key_dict,
        limit=limit,
        after=after,
        before=before,
        model_scope=model_scope,
    )


@dataclass(frozen=True, slots=True)
class _UnscopedFileList:
    status_code: int
    detail: str


@dataclass(frozen=True, slots=True)
class _ListedFiles:
    model_scope: FileListModelScope | None
    custom_llm_provider: str | None


def _raise_unscoped_file_list(failure: _UnscopedFileList) -> NoReturn:
    raise HTTPException(status_code=failure.status_code, detail=failure.detail)


def _single_target_model_name(target_model_names: str) -> str | _UnscopedFileList:
    target_model_names_list: Final = target_model_names.split(",")
    if len(target_model_names_list) != 1:
        return _UnscopedFileList(
            status_code=400,
            detail="target_model_names on list files must be a list of one model name. Example: ['gpt-4o']",
        )
    return target_model_names_list[0]


async def _requested_custom_llm_provider(request: Request, provider: str | None) -> str | None:
    return (
        provider
        or get_custom_llm_provider_from_request_headers(request=request)
        or get_custom_llm_provider_from_request_query(request=request)
        or await get_custom_llm_provider_from_request_body(request=request)
    )


def _default_file_list_limit(custom_llm_provider: str | None) -> int | None:
    return ANTHROPIC_DEFAULT_FILE_LIST_LIMIT if custom_llm_provider == LlmProviders.ANTHROPIC.value else None


def _deployment_model_mapping_keys(deployment: Deployment) -> frozenset[str]:
    return frozenset(key for key in (deployment.model_name, deployment.model_info.id) if key is not None)


def _model_mapping_keys(deployments: Iterable[Deployment]) -> frozenset[str]:
    return frozenset(itertools.chain.from_iterable(map(_deployment_model_mapping_keys, deployments)))


def _deployments_serving_model(llm_router: Router, model: str) -> tuple[Deployment, ...]:
    deployment: Final = llm_router.registry().deployment(model) if llm_router.registry().has_deployment(model) else None
    if deployment is not None:
        return (deployment,)
    return tuple(Deployment.model_validate(listed) for listed in llm_router.registry().deployments(model) or ())


def _resolved_deployment_provider(deployment: Deployment) -> str | None:
    try:
        return litellm.get_llm_provider(
            model=deployment.litellm_params.model,
            custom_llm_provider=deployment.litellm_params.custom_llm_provider,
        )[1]
    except litellm.BadRequestError:
        return None


def _deployments_on_provider(llm_router: Router | None, custom_llm_provider: str) -> Iterator[Deployment]:
    if llm_router is None:
        return iter(())
    return (
        deployment
        for deployment_id in llm_router.registry().names(kind="ids")
        if (deployment := llm_router.registry().deployment(deployment_id)) is not None
        and _resolved_deployment_provider(deployment) == custom_llm_provider
    )


def _routed_model_name_on_provider(
    llm_router: Router, custom_llm_provider: str, provider_model_names: frozenset[str], model_name: str
) -> bool:
    if model_name in llm_router.registry().names(kind="group_set"):
        return model_name in provider_model_names
    return llm_router.registry().patterns().routes_to_provider(model_name, custom_llm_provider)


def _stored_model_name_routes_to_provider(
    llm_router: Router, custom_llm_provider: str, provider_model_names: frozenset[str], model_name: str
) -> bool:
    routing_group: Final = llm_router.registry().routing_group(model_name)
    routed_model_names: Final = (
        tuple(routing_group.models) if routing_group is not None else (llm_router.registry().resolve(model_name),)
    )
    return any(
        _routed_model_name_on_provider(llm_router, custom_llm_provider, provider_model_names, routed_model_name)
        for routed_model_name in routed_model_names
    )


def _files_on_provider(llm_router: Router | None, custom_llm_provider: str) -> _ListedFiles | _UnscopedFileList:
    from litellm.proxy.pass_through_endpoints.managed_id_rewriter import passthrough_file_model_id

    if custom_llm_provider not in litellm.provider_list:
        return _UnscopedFileList(status_code=400, detail=f"Unknown provider '{custom_llm_provider}' for listing files.")
    passthrough_model_id: Final = passthrough_file_model_id(custom_llm_provider)
    deployments: Final = tuple(_deployments_on_provider(llm_router, custom_llm_provider))
    model_mapping_keys: Final = _model_mapping_keys(deployments) | frozenset(
        key for key in (provider_upload_model_id(custom_llm_provider), passthrough_model_id) if key is not None
    )
    if llm_router is None:
        return _ListedFiles(FileListModelScope(model_mapping_keys), custom_llm_provider)

    @functools.lru_cache(maxsize=256)
    def routes_uploaded_model_name(model: str) -> bool:
        deployment: Final = llm_router.registry().credentials(model, form="deployment")
        return deployment is not None and _resolved_deployment_provider(deployment) == custom_llm_provider

    return _ListedFiles(
        FileListModelScope(
            model_mapping_keys,
            routes_stored_model_name=functools.partial(
                _stored_model_name_routes_to_provider,
                llm_router,
                custom_llm_provider,
                frozenset(deployment.model_name for deployment in deployments),
            ),
            routes_uploaded_model_name=(
                routes_uploaded_model_name if any("*" in deployment.model_name for deployment in deployments) else None
            ),
        ),
        custom_llm_provider,
    )


def _files_serving_model(llm_router: Router, model: str) -> _ListedFiles:
    deployments: Final = _deployments_serving_model(llm_router, model)
    providers: Final = frozenset(map(_resolved_deployment_provider, deployments))
    return _ListedFiles(
        FileListModelScope(_model_mapping_keys(deployments)), next(iter(providers)) if len(providers) == 1 else None
    )


async def _listed_files(
    llm_router: Router | None,
    user_api_key_dict: UserAPIKeyAuth,
    custom_llm_provider: str | None,
    target_model_names: str | None,
    routed_model: str | None,
) -> _ListedFiles | _UnscopedFileList:
    if routed_model is not None and llm_router is not None:
        return _files_serving_model(llm_router, routed_model)
    if target_model_names:
        target_model_name: Final = _single_target_model_name(target_model_names)
        if isinstance(target_model_name, _UnscopedFileList):
            return target_model_name
        if llm_router is None:
            return _UnscopedFileList(
                status_code=500, detail="LLM Router not initialized. Ensure models added to proxy."
            )
        await get_authorized_credentials_for_model(
            llm_router=llm_router,
            model_id=target_model_name,
            user_api_key_dict=user_api_key_dict,
            operation_context="file list",
        )
        return _files_serving_model(llm_router, target_model_name)
    if custom_llm_provider is None:
        return _ListedFiles(None, None)
    return _files_on_provider(llm_router, custom_llm_provider)


@router.get(
    "/{provider}/v1/files",
    dependencies=[Depends(user_api_key_auth)],
    tags=["files"],
)
@router.get(
    "/v1/files",
    dependencies=[Depends(user_api_key_auth)],
    tags=["files"],
)
@router.get(
    "/files",
    dependencies=[Depends(user_api_key_auth)],
    tags=["files"],
)
async def list_files(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    provider: str | None = None,
    target_model_names: str | None = None,
    purpose: str | None = None,
    limit: int | None = None,
    after: str | None = None,
    after_id: str | None = None,
    before_id: str | None = None,
):
    """
    Returns information about a specific file. that can be used across - Assistants API, Batch API 
    This is the equivalent of GET https://api.openai.com/v1/files/

    Supports Identical Params as: https://platform.openai.com/docs/api-reference/files/list

    Example Curl
    ```
    curl http://localhost:4000/v1/files\
        -H "Authorization: Bearer $LITELLM_MASTER_KEY"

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
        validate_file_list_limit(limit)

        # Include original request and headers in the data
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
            route_type=CallTypes.afile_list.value,
        )

        response: Any | None = None
        owned_files_hook: Final = proxy_logging_obj.get_proxy_hook("managed_files")
        # Check for model-based credential routing (no file_id encoding check for list)
        should_route, model_used, _, credentials = await handle_model_based_routing(
            file_id="",  # No file_id for list endpoint
            request=request,
            llm_router=llm_router,
            data=data,
            user_api_key_dict=user_api_key_dict,
            check_file_id_encoding=False,
        )
        requested_provider: Final = await _requested_custom_llm_provider(request=request, provider=provider)
        lists_a_provider_account: Final = should_route or bool(target_model_names) or requested_provider is not None
        list_owned_files_only: Final = not user_api_key_has_admin_view(user_api_key_dict) and (
            litellm.require_managed_files is True
            or (lists_a_provider_account and isinstance(owned_files_hook, BaseFileEndpoints))
        )

        if list_owned_files_only:
            if after and after_id and after != after_id:
                raise HTTPException(
                    status_code=400,
                    detail="Pass the list cursor as either 'after' or 'after_id', not both with different ids.",
                )
            if not isinstance(owned_files_hook, BaseFileEndpoints):
                raise HTTPException(
                    status_code=500,
                    detail="Managed file listing is unavailable, so require_managed_files cannot scope the list to the caller.",
                )
            listed_files: Final = await _listed_files(
                llm_router=llm_router,
                user_api_key_dict=user_api_key_dict,
                custom_llm_provider=requested_provider,
                target_model_names=target_model_names,
                routed_model=model_used if should_route else None,
            )
            if isinstance(listed_files, _UnscopedFileList):
                _raise_unscoped_file_list(listed_files)
            response = await _list_owned_managed_files(  # rebind-ok: each dispatch branch binds response
                managed_files_obj=owned_files_hook,
                user_api_key_dict=user_api_key_dict,
                purpose=purpose,
                limit=limit if limit is not None else _default_file_list_limit(listed_files.custom_llm_provider),
                after=after or after_id,
                before=before_id,
                model_scope=listed_files.model_scope,
            )
        elif should_route and credentials is not None:
            # Use model-based routing with credentials from config
            prepare_data_with_credentials(data=data, credentials=credentials)
            routed_listing: Final = await litellm.afile_list(
                custom_llm_provider=credentials["custom_llm_provider"],
                purpose=purpose,
                **data,
            )

            verbose_proxy_logger.debug("Listed files using model: %s", model_used)
            response = _as_file_list_page(routed_listing)

        elif target_model_names and isinstance(target_model_names, str):
            target_model_name: Final = _single_target_model_name(target_model_names)
            if isinstance(target_model_name, _UnscopedFileList):
                _raise_unscoped_file_list(target_model_name)
            if llm_router is None:
                raise HTTPException(
                    status_code=500,
                    detail="LLM Router not initialized. Ensure models added to proxy.",
                )
            credentials = await get_authorized_credentials_for_model(
                llm_router=llm_router,
                model_id=target_model_name,
                user_api_key_dict=user_api_key_dict,
                operation_context="file list",
            )
            prepare_data_with_credentials(data=data, credentials=credentials)
            response = _as_file_list_page(
                await litellm.afile_list(
                    custom_llm_provider=credentials["custom_llm_provider"],
                    purpose=purpose,
                    **data,
                )
            )
        else:
            custom_llm_provider: Final = requested_provider
            managed_files_obj: Final = proxy_logging_obj.get_proxy_hook("managed_files")
            if custom_llm_provider is None and isinstance(managed_files_obj, BaseFileEndpoints):
                response = await _list_owned_managed_files(  # rebind-ok: each dispatch branch binds response
                    managed_files_obj=managed_files_obj,
                    user_api_key_dict=user_api_key_dict,
                    purpose=purpose,
                    limit=limit,
                    after=after,
                    before=None,
                    model_scope=None,
                )
            else:
                resolved_custom_llm_provider: Final = custom_llm_provider or "openai"
                await apply_team_provider_credentials(
                    data=data,
                    llm_router=llm_router,
                    user_api_key_dict=user_api_key_dict,
                    custom_llm_provider=resolved_custom_llm_provider,
                )

                response = _as_file_list_page(
                    await litellm.afile_list(
                        custom_llm_provider=resolved_custom_llm_provider,
                        purpose=purpose,
                        **data,
                    )
                )

        if response is None:
            raise HTTPException(
                status_code=500,
                detail="Either 'provider' or 'target_model_names' must be provided e.g. `?target_model_names=gpt-4o`",
            )

        ## POST CALL HOOKS ###
        _response: Final = await proxy_logging_obj.post_call_success_hook(
            data=data, user_api_key_dict=user_api_key_dict, response=response
        )
        if _response is not None and isinstance(_response, OpenAIFileObject):
            response = _response

        ### ALERTING ###
        asyncio.create_task(
            proxy_logging_obj.update_request_status(litellm_call_id=data.get("litellm_call_id", ""), status="success")
        )

        ### RESPONSE HEADERS ###
        hidden_params: Final = getattr(response, "_hidden_params", {}) or {}
        model_id: Final = hidden_params.get("model_id", None) or ""
        cache_key: Final = hidden_params.get("cache_key", None) or ""
        api_base: Final = hidden_params.get("api_base", None) or ""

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
            request_data=data,
            dispatched_call_type=CallTypes.afile_list.value,
        )
        verbose_proxy_logger.error("litellm.proxy.proxy_server.list_files(): Exception occured - %s", e)
        verbose_proxy_logger.debug(traceback.format_exc())
        if isinstance(e, ProxyException):
            raise
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "message", str(e.detail)),
                type=openai_error_type(e, error_status_code(e, status.HTTP_400_BAD_REQUEST)),
                param=openai_error_param(e),
                headers=relayable_raised_headers(e),
                code=error_status_code(e, status.HTTP_400_BAD_REQUEST),
            )
        else:
            error_msg: Final = f"{e}"
            raise ProxyException(
                message=getattr(e, "message", error_msg),
                type=openai_error_type(e, error_status_code(e, 500)),
                param=openai_error_param(e),
                code=error_status_code(e, 500),
            )
