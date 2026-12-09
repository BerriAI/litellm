import asyncio
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from hashlib import sha256
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

import anyio
import httpx
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import Receive, Scope, Send

from litellm.cost.generation_3d import generation_3d_output_rate
from litellm.exceptions import BadRequestError
from litellm.generation_3d import (
    acreate_3d_generation,
    adelete_3d_generation,
    aget_3d_generation,
    download_3d_generation,
    validate_3d_generation,
)
from litellm.litellm_core_utils.access_windows import filter_reserved_deployments
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.internal_call_metadata import MODEL_ACCESS_GROUP_METADATA_KEY
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.routing_common_utils import team_may_use_deployment
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    decrypt_if_encrypted_with,
    derive_key_from_salt_key,
    encrypt_value_helper,
    get_salt_key,
)
from litellm.proxy.common_utils.fips import fips_mode_active
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
from litellm.proxy.openai_files_endpoints.common_utils import authorize_model_for_key
from litellm.proxy.route_llm_request import request_logging_obj
from litellm.proxy.spend_tracking.cost_finalization import finalize_proxy_response_cost
from litellm.secret_managers.main import get_secret_str
from litellm.types.generation_3d import (
    GENERATION_3D_OUTPUT_RATE,
    GENERATION_3D_SETTLEMENT_ID,
    Detail3D,
    Generation3D,
    Generation3DId,
    OutputFormat3D,
)
from litellm.types.router import Deployment, LiteLLM_Params, RouterRateLimitError
from litellm.utils import dispatch_success_logging

if TYPE_CHECKING:
    from litellm.router import Router

Route3D: TypeAlias = Literal[
    "acreate_3d_generation", "aget_3d_generation", "aget_3d_generation_content", "adelete_3d_generation"
]
ProxyKey: TypeAlias = Annotated[
    UserAPIKeyAuth,
    Depends(user_api_key_auth),  # pyright: ignore[reportArgumentType]  # tracer obscures the dependency type
]
_AUDIENCE: Final = "litellm.3d.generation"
_TOKEN_LIMITS: Final = frozenset({"itpm", "otpm"})
_JOB_ID_KEY_LABEL: Final = b"litellm/3d-generation/job-id/v1"
_SPEND_ATTRIBUTION_FIELDS: Final = frozenset(
    {
        "user_api_key_user_id",
        "user_api_key_team_id",
        "user_api_key_org_id",
        "user_api_key_project_id",
        "user_api_key_end_user_id",
        "user_api_key_customer_member_id",
        "user_api_key_customer_team_id",
        "user_api_key_customer_org_id",
        "user_api_key_customer_budget_scopes",
        "user_api_key_customer_hierarchy",
        "user_api_key_app_id",
        "user_api_key_app_group_id",
    }
)
_MEDIA_TYPES: Final = MappingProxyType(
    {
        "glb": "model/gltf-binary",
        "obj": "model/obj",
        "usd": "application/octet-stream",
        "usdz": "model/vnd.usdz+zip",
        "stl": "model/stl",
        "fbx": "application/octet-stream",
    }
)
_downloading_owners: Final[set[str]] = set()  # mutable-ok: keys with a download in flight, shared by requests
_MAX_DELIVERIES: Final = 4
router: Final = APIRouter(prefix="/v1/3d/generations", tags=["3D generation"])


class _ModelDownload(Response):
    """Holds its key's download slot until the model is sent or the client disconnects."""

    def __init__(self, content: bytes, output_format: OutputFormat3D, owner: str) -> None:
        super().__init__(
            content=content,
            media_type=_MEDIA_TYPES[output_format],
            headers={"Content-Disposition": f'attachment; filename="model.{output_format}"'},
        )
        self._owner: Final = owner

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            _downloading_owners.discard(self._owner)


class Create3DRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    image: str | None = None
    prompt: str | None = None
    output_format: OutputFormat3D = "glb"
    detail: Detail3D = "medium"
    extra_body: Mapping[str, object] | None = None


class _JobToken(BaseModel):
    model_config = ConfigDict(frozen=True)

    aud: Literal["litellm.3d.generation"]
    id: str
    owner: str
    deployment: str
    model: str
    attribution: Mapping[str, object] | None = None
    output_rate: float | None = None


def _spend_attribution(auth: UserAPIKeyAuth) -> Mapping[str, object]:
    identity: Final = LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(auth)
    return MappingProxyType(
        {
            **{field: value for field, value in identity.items() if field in _SPEND_ATTRIBUTION_FIELDS},
            MODEL_ACCESS_GROUP_METADATA_KEY: tuple(auth.matched_model_access_groups or ()),
            "agent_id": auth.invoked_agent_id or auth.agent_id,
            **LiteLLMProxyRequestSetup.proxy_stamped_agent_fields(auth),
        }
    )


def _signature_context(auth: UserAPIKeyAuth | None) -> tuple[str, str]:
    from litellm.proxy.proxy_server import master_key

    encryption_secret: Final = get_salt_key()
    if not isinstance(encryption_secret, str) or not all(
        isinstance(key, str) and key.strip() for key in (master_key, encryption_secret)
    ):
        raise HTTPException(status_code=503, detail="A proxy master key is required for 3D generation")
    job_id_key: Final = (
        derive_key_from_salt_key(_JOB_ID_KEY_LABEL, b"")
        if fips_mode_active()
        else HKDF(algorithm=SHA256(), length=32, salt=None, info=_JOB_ID_KEY_LABEL)
        .derive(encryption_secret.encode())
        .hex()
    )
    owner: Final = auth.token if auth else None
    if not owner:
        raise HTTPException(status_code=403, detail="3D generation requires an authenticated proxy key")
    return job_id_key, sha256(owner.encode()).hexdigest()


def _job_token(generation_id: str, auth: UserAPIKeyAuth | None) -> _JobToken:
    secret, owner = _signature_context(auth)
    try:
        if len(generation_id) > 8192:
            raise ValueError("Invalid ID length")
        payload: Final = _JobToken.model_validate_json(decrypt_if_encrypted_with(generation_id, secret) or "")
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="3D generation not found") from exc
    if payload.owner != owner:
        raise HTTPException(status_code=404, detail="3D generation not found")
    return payload


async def _healthy_deployment_ids(llm_router: "Router", job: _JobToken, data: Mapping[str, object]) -> frozenset[str]:
    try:
        eligible: Final = await llm_router.select(job.model, dict(data), kind="healthy")
    except (BadRequestError, RouterRateLimitError):
        return frozenset()
    candidates: Final = (eligible,) if isinstance(eligible, Mapping) else eligible
    return frozenset(
        deployment_id
        for deployment_id in (Deployment.model_validate(candidate).model_info.id for candidate in candidates)
        if deployment_id
    )


async def _serves_existing_jobs(
    llm_router: "Router", job: _JobToken, active: Deployment, team_id: str | None, data: Mapping[str, object]
) -> bool:
    if job.deployment in await _healthy_deployment_ids(llm_router, job, data):
        return True
    open_to_team: Final = filter_reserved_deployments(
        (active.model_dump(),), team_id, datetime.now(timezone.utc)
    ).deployments
    if llm_router.health().is_blocked(active) or not open_to_team:
        return False
    if not team_may_use_deployment(active.model_info.team_id, team_id):
        return False
    # A cooldown only stops new submissions. The job already runs upstream, so its owner can still reach it.
    return bool(await llm_router.health().cooldowns.async_get_active_cooldowns([job.deployment], None))


def _without_token_limits(deployment: Mapping[str, object]) -> dict[str, object]:  # mutable-ok: the router's type
    return {
        key: {name: limit for name, limit in section.items() if name not in _TOKEN_LIMITS}
        if (section := as_str_mapping(value)) is not None
        else value
        for key, value in deployment.items()
        if key not in _TOKEN_LIMITS
    }


def _secret(value: str | None) -> str | None:
    if value and value.startswith("os.environ/"):
        return get_secret_str(value.removeprefix("os.environ/"))
    return value


def _validated_output_rate(params: Create3DRequest, deployment: Deployment) -> float:
    settings: Final = deployment.litellm_params
    output_rate: Final = (
        deployment.model_info.output_cost_per_token
        if deployment.model_info.output_cost_per_token is not None
        else settings.output_cost_per_token
    )
    resolved_rate: Final = generation_3d_output_rate(settings.model, output_rate)
    if resolved_rate is None:
        raise HTTPException(
            status_code=400,
            detail="Set output_cost_per_token on this 3D generation deployment, LiteLLM has no price for its model",
        )
    if (params.extra_body or {}).keys() & {
        "api_key",
        "api_base",
        "client",
        "timeout",
        "model",
        "image",
        "prompt",
        "detail",
        "output_format",
    }:
        raise HTTPException(status_code=400, detail="extra_body cannot override unified fields or provider credentials")
    validate_3d_generation(
        settings.model,
        image=params.image,
        prompt=params.prompt,
        output_format=params.output_format,
        detail=params.detail,
        **(params.extra_body or {}),
    )
    return resolved_rate


def _timeout(settings: LiteLLM_Params) -> float | httpx.Timeout:
    configured: Final = settings.timeout
    return configured if isinstance(configured, (int, float, httpx.Timeout)) else 60


async def _run_3d(
    route: Route3D,
    data: Mapping[str, object],
    llm_router: "Router | None",
    auth: UserAPIKeyAuth | None,
    log_result: Callable[[Generation3D, _JobToken | None], None],
) -> Generation3D | Response:
    secret, owner = _signature_context(auth)
    if llm_router is None or auth is None:
        raise HTTPException(status_code=503, detail="Configure a 3D generation model on the proxy")
    if route == "acreate_3d_generation":
        params: Final = Create3DRequest.model_validate(
            {key: data[key] for key in Create3DRequest.model_fields if key in data}
        )
        await authorize_model_for_key(params.model, llm_router, auth)
        selected: Final = as_str_mapping(await llm_router.select(params.model, dict(data)))
        if selected is None:
            raise HTTPException(status_code=404, detail="3D generation model not found")
        deployment: Final = Deployment.model_validate(selected)
        deployment_id: Final = deployment.model_info.id
        if not deployment_id:
            raise HTTPException(status_code=503, detail="The 3D generation deployment has no ID")
        if llm_router.health().is_blocked(deployment):
            raise HTTPException(status_code=503, detail="The 3D generation deployment is unavailable")
        settings: Final = deployment.litellm_params
        output_rate: Final = _validated_output_rate(params, deployment)
        with llm_router.health().deployment_slot(selected, data):
            await llm_router.async_routing_strategy_pre_call_checks(
                deployment=_without_token_limits(selected), parent_otel_span=None
            )
            response: Final = await acreate_3d_generation(
                settings.model,
                image=params.image,
                prompt=params.prompt,
                output_format=params.output_format,
                detail=params.detail,
                api_key=_secret(settings.api_key),
                api_base=_secret(settings.api_base),
                timeout=_timeout(settings),
                client=None,
                **(params.extra_body or {}),
            )
        job_token: Final = _JobToken(
            aud=_AUDIENCE,
            id=response.id,
            owner=owner,
            deployment=deployment_id,
            model=params.model,
            attribution=_spend_attribution(auth),
            output_rate=output_rate,
        )
        return response.model_copy(
            update={"id": encrypt_value_helper(job_token.model_dump_json(), new_encryption_key=secret)}
        )
    generation_id: Final = data.get("generation_id")
    if not isinstance(generation_id, str):
        raise HTTPException(status_code=404, detail="3D generation not found")
    job: Final = _job_token(generation_id, auth)
    await authorize_model_for_key(job.model, llm_router, auth)
    active: Final = llm_router.registry().deployment(job.deployment)
    upstream: Final = Generation3DId.decode(job.id)
    if active is None or active.litellm_params.model != f"{upstream.provider}/{upstream.model}":
        raise HTTPException(status_code=404, detail="3D generation deployment not found")
    if not await _serves_existing_jobs(llm_router, job, active, auth.team_id if auth else None, data):
        raise HTTPException(status_code=404, detail="3D generation deployment not found")
    api_key: Final = _secret(active.litellm_params.api_key)
    api_base: Final = _secret(active.litellm_params.api_base)
    timeout: Final = _timeout(active.litellm_params)
    match route:
        case "aget_3d_generation_content":
            return _ModelDownload(
                await download_3d_generation(
                    job.id,
                    api_key=api_key,
                    api_base=api_base,
                    timeout=timeout,
                    on_complete=lambda status: log_result(status.model_copy(update={"id": generation_id}), job),
                ),
                upstream.output_format,
                owner,
            )
        case "aget_3d_generation":
            status: Final = await aget_3d_generation(job.id, api_key=api_key, api_base=api_base, timeout=timeout)
            response_status: Final = status.model_copy(update={"id": generation_id})
            log_result(response_status, job)
            return response_status
        case "adelete_3d_generation":
            cancelled: Final = await adelete_3d_generation(job.id, api_key=api_key, api_base=api_base, timeout=timeout)
            return cancelled.model_copy(update={"id": generation_id})


async def _settle_completed_job(logging: object) -> None:
    """A finished job is owed even when its file could not be delivered, so its parked success log is sent now."""
    if not isinstance(logging, Logging) or logging.deferred_success_result is None:
        return
    settle: Final = logging.enqueue_deferred_logging
    if settle is None:
        return
    logging.enqueue_deferred_logging = None  # rebind-ok: the parked log is sent once
    with anyio.CancelScope(shield=True):
        _ = await finalize_proxy_response_cost(logging, logging.deferred_success_result[0])
    settle()
    logging.prepared_cost = None  # rebind-ok: the success log carries the charge, so the failure row must not


async def dispatch_3d(
    route: Route3D, data: Mapping[str, object], llm_router: "Router | None", auth: UserAPIKeyAuth | None
) -> Generation3D | Response:
    def log_result(result: Generation3D, job: _JobToken | None = None) -> None:
        logging: Final = request_logging_obj(data, route)
        provider, _, _ = result.model.partition("/")
        attribution: Final[Mapping[str, object]] = (
            {**job.attribution, "user_api_key_auth": None} if job is not None and job.attribution is not None else {}
        )
        deployment_metadata: Final[Mapping[str, object]] = (
            {"model_info": {"id": job.deployment}, "model_group": job.model} if job is not None else {}
        )
        request: Final = {
            **data,
            **{
                bucket: {**(as_str_mapping(data.get(bucket)) or {}), **deployment_metadata, **attribution}
                for bucket in ("metadata", "litellm_metadata")
                if bucket in data or (bucket == "metadata" and "litellm_metadata" not in data)
            },
        }
        logging.update_from_kwargs(
            request,
            model=result.model,
            custom_llm_provider=provider,
        )
        if job is not None and result.status == "completed":
            logging.model_call_details[GENERATION_3D_OUTPUT_RATE] = job.output_rate
            upstream: Final = Generation3DId.decode(job.id)
            item: Final = f"{job.deployment}:{upstream.upstream_id}"
            logging.model_call_details[GENERATION_3D_SETTLEMENT_ID] = sha256(item.encode()).hexdigest()
        dispatch_success_logging(
            logging,
            result,
            logging.start_time,
            datetime.now(logging.start_time.tzinfo),
            False,
            False,
        )

    try:
        result: Final = await _run_3d(route, data, llm_router, auth, log_result)
    except (Exception, asyncio.CancelledError):
        await _settle_completed_job(data.get("litellm_logging_obj"))
        raise
    if isinstance(result, Generation3D) and route != "aget_3d_generation":
        log_result(result)
    return result


async def _process(
    request: Request, response: Response, auth: UserAPIKeyAuth, route: Route3D, data: Mapping[str, object]
) -> object:
    from litellm.proxy import proxy_server

    processor: Final = ProxyBaseLLMRequestProcessing(data=dict(data))
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=response,
            user_api_key_dict=auth,
            route_type=route,
            proxy_logging_obj=proxy_server.proxy_logging_obj,
            general_settings=proxy_server.general_settings,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # legacy proxy settings are untyped
            proxy_config=proxy_server.proxy_config,
            llm_router=proxy_server.llm_router,
            version=proxy_server.version,
        )
    except Exception as exc:  # noqa: BLE001  # proxy failure hooks translate all provider errors
        await processor.handle_llm_api_exception(
            e=exc,
            user_api_key_dict=auth,
            proxy_logging_obj=proxy_server.proxy_logging_obj,
            version=proxy_server.version,
        )


@router.post("", response_model=Generation3D)
async def create_generation(body: Create3DRequest, request: Request, response: Response, auth: ProxyKey) -> object:
    """Submit an image-to-3D or text-to-3D generation."""
    return await _process(request, response, auth, "acreate_3d_generation", body.model_dump())


async def _process_existing(
    generation_id: str, request: Request, response: Response, auth: UserAPIKeyAuth, route: Route3D
) -> object:
    job: Final = _job_token(generation_id, auth)
    return await _process(request, response, auth, route, {"generation_id": generation_id, "model": job.model})


@router.get("/{generation_id}", response_model=Generation3D)
async def get_generation(generation_id: str, request: Request, response: Response, auth: ProxyKey) -> object:
    """Get the status and usage of a 3D generation."""
    return await _process_existing(generation_id, request, response, auth, "aget_3d_generation")


@router.get("/{generation_id}/content", response_class=Response)
async def get_generation_content(generation_id: str, request: Request, response: Response, auth: ProxyKey) -> object:
    """Download the model file of a completed 3D generation."""
    _, owner = _signature_context(auth)
    if owner in _downloading_owners:
        raise HTTPException(status_code=429, detail="This key already has a 3D download in progress")
    if len(_downloading_owners) >= _MAX_DELIVERIES:
        raise HTTPException(status_code=429, detail="Too many 3D downloads are in progress, retry shortly")
    _downloading_owners.add(owner)
    try:
        download: Final = await _process_existing(generation_id, request, response, auth, "aget_3d_generation_content")
    except BaseException:
        _downloading_owners.discard(owner)
        raise
    if not isinstance(download, _ModelDownload):
        _downloading_owners.discard(owner)
    return download


@router.delete("/{generation_id}", response_model=Generation3D)
async def delete_generation(generation_id: str, request: Request, response: Response, auth: ProxyKey) -> object:
    """Cancel a queued generation or delete a finished one."""
    return await _process_existing(generation_id, request, response, auth, "adelete_3d_generation")
