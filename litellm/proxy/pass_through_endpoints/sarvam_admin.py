from typing import Annotated, Final, TypeAlias

import httpx
from fastapi import Depends, HTTPException, Path, Request, Response
from starlette.datastructures import UploadFile

import litellm
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.resource_ownership import is_proxy_admin
from litellm.secret_managers.main import get_secret_str


def sarvam_admin_key(identity: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> str:
    if not is_proxy_admin(identity):
        raise HTTPException(status_code=403, detail="This operation requires a proxy administrator.")
    key: Final = get_secret_str("SARVAM_API_KEY")
    if not key:
        raise HTTPException(status_code=503, detail="Configure SARVAM_API_KEY on the proxy.")
    return key


AdminKey: TypeAlias = Annotated[str, Depends(sarvam_admin_key)]
ResourceID: TypeAlias = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]+$")]


async def sarvam_admin_request(request: Request, path: str, key: str, *, upload: UploadFile | None = None) -> Response:
    client: Final = litellm.module_level_aclient.client
    forwarded: Final = ("content-type", "content-length") if upload is None else ()
    headers: Final = {
        "api-subscription-key": key,
        **{name: request.headers[name] for name in forwarded if name in request.headers},
    }
    try:
        result: Final = await client.request(
            request.method,
            f"https://api.sarvam.ai{path}",
            params=tuple(request.query_params.multi_items()),
            headers=headers,
            content=request.stream() if upload is None and request.method in ("POST", "PUT") else None,
            files={"file": (upload.filename, upload.file, upload.content_type)} if upload is not None else None,
            follow_redirects=False,
        )
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Sarvam timed out.") from None
    except httpx.RequestError:
        raise HTTPException(status_code=502, detail="Could not reach Sarvam.") from None
    return Response(
        result.content,
        status_code=result.status_code,
        headers={
            "cache-control": "no-store",
            **{
                name: result.headers[name]
                for name in ("content-type", "retry-after", "x-request-id")
                if name in result.headers
            },
        },
    )
