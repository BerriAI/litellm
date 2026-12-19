from typing import Final

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.datastructures import UploadFile

from litellm.proxy.common_utils.http_parsing_utils import safe_get_request_parsed_body
from litellm.proxy.pass_through_endpoints.sarvam_admin import AdminKey, ResourceID, sarvam_admin_request

_PATH: Final = "/text-to-speech/pronunciation-dictionary"
_UPLOAD_BODY: Final = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {"file": {"type": "string", "format": "binary"}},
                },
                "encoding": {"file": {"contentType": "application/json"}},
            }
        },
    }
}
_DICT_QUERY: Final = {
    "parameters": [{"name": "dict_id", "in": "query", "required": True, "schema": {"type": "string"}}]
}
router: Final = APIRouter(prefix=f"/sarvam{_PATH}", tags=["Sarvam"])


async def _upload_dictionary(request: Request, key: str) -> Response:
    cached: Final = safe_get_request_parsed_body(request)
    form: Final = cached if cached is not None else await request.form()
    upload: Final = form.get("file")
    if not isinstance(upload, UploadFile):
        raise HTTPException(status_code=400, detail="Upload the pronunciation dictionary in the file field.")
    return await sarvam_admin_request(request, _PATH, key, upload=upload)


@router.post(
    "",
    summary="Create sarvam dictionary",
    description="Upload a JSON pronunciation dictionary to the configured Sarvam account.",
    response_model=dict[str, object],
    openapi_extra=_UPLOAD_BODY,
)
async def create_sarvam_dictionary(request: Request, key: AdminKey) -> Response:
    return await _upload_dictionary(request, key)


@router.get(
    "",
    summary="List sarvam dictionaries",
    description="List the pronunciation dictionaries in the configured Sarvam account.",
    response_model=dict[str, object],
)
async def list_sarvam_dictionaries(request: Request, key: AdminKey) -> Response:
    return await sarvam_admin_request(request, _PATH, key)


@router.get(
    "/{dict_id}",
    summary="Get sarvam dictionary",
    description="Read the pronunciation entries for one dictionary.",
    response_model=dict[str, object],
)
async def get_sarvam_dictionary(request: Request, key: AdminKey, dict_id: ResourceID) -> Response:
    return await sarvam_admin_request(request, f"{_PATH}/{dict_id}", key)


@router.put(
    "",
    summary="Update sarvam dictionary",
    description="Update pronunciation entries in the dictionary selected by dict_id.",
    response_model=dict[str, object],
    openapi_extra={**_DICT_QUERY, **_UPLOAD_BODY},
)
async def update_sarvam_dictionary(request: Request, key: AdminKey) -> Response:
    return await _upload_dictionary(request, key)


@router.delete(
    "",
    summary="Delete sarvam dictionary",
    description="Delete the dictionary selected by dict_id and return the provider result.",
    response_model=dict[str, object],
    openapi_extra=_DICT_QUERY,
)
async def delete_sarvam_dictionary(request: Request, key: AdminKey) -> Response:
    return await sarvam_admin_request(request, _PATH, key)
