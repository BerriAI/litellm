from datetime import date, datetime, timedelta, timezone
from itertools import groupby
from typing import Annotated, Final
from zlib import MAX_WBITS, decompressobj, error

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.params import Depends as Dependency
from google.protobuf.message import DecodeError
from pydantic import ValidationError

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.http_parsing_utils import safe_set_request_parsed_body

from .otel import ClaudeCodeOTelSource
from .service import PullResult, external_usage_settings, pull_external_usage
from .sources import Usage
from .store import write_daily_usage

router: Final = APIRouter(prefix="/external-usage", tags=["external usage"])
_MAX_BODY: Final = 4 * 1024 * 1024
_PROTOBUF: Final = "application/x-protobuf"
_JSON: Final = "application/json"
_AUTH: Final = Dependency(user_api_key_auth)  # pyright: ignore[reportArgumentType]  # auth decorator preserves callable


async def _skip_otel_body_parsing(request: Request) -> None:
    safe_set_request_parsed_body(request=request, parsed_body={})


def _require_admin(auth: UserAPIKeyAuth) -> None:
    if auth.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="External usage requires a proxy admin")


@router.post(
    "/pull",
    include_in_schema=False,
    summary="Pull daily usage from configured coding tool admin APIs",
    description="Refreshes completed UTC days in the configured lookback window. Requires a proxy admin key.",
)
async def pull_usage(auth: Annotated[UserAPIKeyAuth, _AUTH]) -> tuple[PullResult, ...]:
    from litellm.proxy.proxy_server import general_settings_view, prisma_client

    _require_admin(auth)
    settings: Final = external_usage_settings(general_settings_view())
    if not settings.admin_sources:
        raise HTTPException(status_code=404, detail="No external usage admin sources configured")
    if prisma_client is None:
        raise HTTPException(status_code=503, detail="External usage requires a database")
    return await pull_external_usage(prisma_client, settings)


async def _read_otel_body(request: Request) -> bytes:
    encoding: Final = request.headers.get("content-encoding", "identity").lower()
    if encoding not in ("gzip", "identity"):
        raise HTTPException(status_code=415, detail="Unsupported OTLP content encoding")
    chunks: Final = bytearray()
    async for chunk in request.stream():
        if len(chunks) + len(chunk) > _MAX_BODY:
            raise HTTPException(status_code=413, detail="OTLP payload too large")
        chunks.extend(chunk)
    if encoding == "identity":
        return bytes(chunks)
    decoder: Final = decompressobj(wbits=MAX_WBITS + 16)
    body: Final = decoder.decompress(chunks, max_length=_MAX_BODY + 1)
    if len(body) > _MAX_BODY:
        raise HTTPException(status_code=413, detail="OTLP payload too large")
    if not decoder.eof or decoder.unused_data:
        raise HTTPException(status_code=400, detail="Invalid gzip payload")
    return body


@router.post(
    "/v1/logs",
    include_in_schema=False,
    dependencies=(Depends(_skip_otel_body_parsing),),
    summary="Receive Claude Code OTLP logs",
    description="Accepts OTLP/HTTP from a trusted collector with a proxy admin key.",
)
async def receive_logs(request: Request, auth: Annotated[UserAPIKeyAuth, _AUTH]) -> Response:
    from litellm.proxy.proxy_server import general_settings_view, prisma_client

    _require_admin(auth)
    settings: Final = external_usage_settings(general_settings_view())
    if not settings.claude_code_otel:
        raise HTTPException(status_code=404, detail="Claude Code OTLP source is not configured")
    if prisma_client is None:
        raise HTTPException(status_code=503, detail="External usage requires a database")
    content_type: Final = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type not in (_PROTOBUF, _JSON):
        raise HTTPException(status_code=415, detail="Unsupported OTLP content type")
    protobuf: Final = content_type == _PROTOBUF
    today: Final = datetime.now(timezone.utc).date()
    oldest: Final = today - timedelta(days=settings.lookback_days)
    try:
        body: Final = await _read_otel_body(request)
        rows: Final = sorted(ClaudeCodeOTelSource().parse(body, protobuf=protobuf), key=_usage_day)
    except (DecodeError, ValidationError, error):
        raise HTTPException(status_code=400, detail="Invalid OTLP payload") from None
    for day, values in groupby(rows, key=_usage_day):
        if oldest <= day <= today:
            await write_daily_usage(
                prisma_client,
                "claude_code",
                day,
                tuple(row for _, row in values),
                user_mapping=settings.user_mapping,
                provisional=True,
            )
    return Response(content=b"" if protobuf else b"{}", media_type=content_type)


def _usage_day(row: tuple[date, Usage]) -> date:
    return row[0]
