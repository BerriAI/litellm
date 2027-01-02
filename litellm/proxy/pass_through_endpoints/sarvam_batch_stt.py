from collections.abc import Mapping
from typing import Final

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, HttpUrl, JsonValue, TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.pass_through_endpoints.sarvam_admin import AdminKey, ResourceID, sarvam_admin_request
from litellm.secret_managers.main import get_secret_str

_PATH: Final = "/speech-to-text/job/v1"
_FILES_BODY: Final = {
    "requestBody": {
        "required": True,
        "content": {
            "application/json": {
                "schema": {
                    "type": "object",
                    "required": ["job_id", "files"],
                    "properties": {
                        "job_id": {"type": "string"},
                        "files": {"type": "array", "items": {"type": "string"}},
                    },
                }
            }
        },
    }
}
_CREATE_BODY: Final = {
    "requestBody": {
        "required": True,
        "content": {
            "application/json": {
                "schema": {
                    "type": "object",
                    "properties": {
                        "job_parameters": {"type": "object", "additionalProperties": True},
                        "callback": {
                            "type": "object",
                            "properties": {
                                "url": {"type": "string", "format": "uri"},
                                "auth_token": {"type": "string", "writeOnly": True},
                            },
                        },
                    },
                }
            }
        },
    }
}
_START_BODY: Final = {
    "requestBody": {"required": False, "content": {"application/json": {"schema": {"type": "object"}}}}
}
router: Final = APIRouter(prefix=f"/sarvam{_PATH}", tags=["Sarvam"])


_JOB_INPUT: Final = TypeAdapter(Mapping[str, JsonValue])


def _check_callback(body: bytes) -> None:
    if not body:
        return
    try:
        payload: Final = _JOB_INPUT.validate_json(body)
        if "callback" not in payload:
            return
        callback: Final = as_str_mapping(payload["callback"]) or {}
        destination: Final = callback.get("url")
        if isinstance(destination, str) and destination == get_secret_str("SARVAM_BATCH_CALLBACK_URL"):
            url: Final = HttpUrl(destination)
            if url.scheme == "https" and url.username is None and url.password is None:
                return
    except ValidationError:
        raise HTTPException(status_code=400, detail="Invalid job request or callback URL.") from None
    raise HTTPException(status_code=403, detail="Use the HTTPS callback URL configured by the proxy administrator.")


class _JobState(BaseModel):
    model_config = ConfigDict(frozen=True)
    job_id: str
    job_state: str


async def _job_response(request: Request, path: str, key: str) -> Response:
    if request.method == "POST":
        _check_callback(await request.body())
    response: Final = await sarvam_admin_request(request, path, key)
    if response.status_code < 300:
        try:
            job: Final = _JobState.model_validate_json(bytes(response.body))
        except ValidationError:
            return response
        verbose_proxy_logger.info("Sarvam transcription job %s is %s", job.job_id, job.job_state)
    return response


@router.post(
    "",
    summary="Create sarvam transcription job",
    status_code=202,
    description="Create a transcription job in the configured Sarvam account.",
    response_model=dict[str, object],
    openapi_extra=_CREATE_BODY,
)
async def create_sarvam_transcription_job(request: Request, key: AdminKey) -> Response:
    return await _job_response(request, _PATH, key)


@router.post(
    "/upload-files",
    summary="Get sarvam upload urls",
    description="Request signed storage URLs for the input file names in a batch job.",
    response_model=dict[str, object],
    openapi_extra=_FILES_BODY,
)
async def get_sarvam_upload_urls(request: Request, key: AdminKey) -> Response:
    return await sarvam_admin_request(request, _PATH + "/upload-files", key)


@router.post(
    "/{job_id}/start",
    summary="Start sarvam transcription job",
    description="Start processing the files already uploaded to this job.",
    response_model=dict[str, object],
    openapi_extra=_START_BODY,
)
async def start_sarvam_transcription_job(request: Request, key: AdminKey, job_id: ResourceID) -> Response:
    return await _job_response(request, f"{_PATH}/{job_id}/start", key)


@router.get(
    "/{job_id}/status",
    summary="Get sarvam transcription job status",
    description="Return the current state and per-file results for this job.",
    response_model=dict[str, object],
)
async def get_sarvam_transcription_job_status(request: Request, key: AdminKey, job_id: ResourceID) -> Response:
    return await _job_response(request, f"{_PATH}/{job_id}/status", key)


@router.post(
    "/download-files",
    summary="Get sarvam download urls",
    description="Request signed URLs for the output file names in a completed job.",
    response_model=dict[str, object],
    openapi_extra=_FILES_BODY,
)
async def get_sarvam_download_urls(request: Request, key: AdminKey) -> Response:
    return await sarvam_admin_request(request, _PATH + "/download-files", key)
