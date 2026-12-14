import os
import secrets
from collections.abc import Mapping
from typing import Annotated, Final
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .contracts import Name, Source
from .inventory import Inventory


def create_app(store: Inventory, token: str, view_token: str | None = None) -> FastAPI:
    if len(token) < 32 or not token.isascii():
        raise ValueError("discovery requires a separate admin token of at least 32 ASCII characters")

    def authorize(authorization: Annotated[str | None, Header()] = None) -> None:
        if not secrets.compare_digest((authorization or "").encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "discovery administrator required")

    api: Final = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app: Final = APIRouter(dependencies=[Depends(authorize)])

    @api.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": "invalid discovery request"}, status_code=422)

    @api.exception_handler(psycopg.OperationalError)
    async def _unavailable(request: Request, exc: psycopg.OperationalError) -> JSONResponse:
        return JSONResponse({"detail": "discovery database unavailable"}, status_code=503)

    @api.exception_handler(ValueError)
    async def _conflict(request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse({"detail": "source ownership, scope or state conflict"}, status_code=409)

    @api.get("/ready")
    def _ready() -> Mapping[str, object]:
        if not store.ready():
            raise HTTPException(503, "no recent discovery batch")
        return {"ready": True}

    _sources(app, store)
    _resources(app, store)
    api.include_router(app)
    if view_token:
        if len(view_token) < 32 or not view_token.isascii() or view_token == token:
            raise ValueError("set an independent discovery viewer token of at least 32 ASCII characters")
        _viewer(api, store, view_token)
    return api


def _sources(app: APIRouter, store: Inventory) -> None:
    @app.get("/v1/discovery/sources")
    def _sources(
        limit: int = Query(100, ge=1, le=100), offset: int = Query(0, ge=0, le=9223372036854775807)
    ) -> Mapping[str, object]:
        return {"data": store.sources(limit=limit, offset=offset)}

    @app.get("/v1/discovery/sources/{name}")
    def _source(name: Name) -> Mapping[str, object]:
        rows: Final = store.sources(name)
        if not rows:
            raise HTTPException(404, "unknown discovery source")
        return rows[0]

    @app.put("/v1/discovery/sources/{name}")
    def _configure(name: Name, definition: Source) -> Mapping[str, object]:
        return store.put(name, definition)

    @app.put("/v1/discovery/sources/{name}/retirement")
    def _retirement(name: Name, retired: bool, expected_revision: int = Query(ge=1)) -> Mapping[str, object]:
        installation: Final = os.getenv("DISCOVERY_INSTALLATION")
        if not installation:
            raise HTTPException(409, "installation required")
        store.set_retired(name, UUID(installation), expected_revision, retired)
        return {"retired": retired, "revision": expected_revision + 1}

    @app.delete("/v1/discovery/sources/{name}")
    def _delete(name: Name) -> Mapping[str, object]:
        store.delete(name)
        return {"deleted": name}

    @app.post("/v1/discovery/sources/{name}/sync", status_code=202)
    def _sync(name: Name) -> Mapping[str, object]:
        store.sync(name)
        return {"queued": name}


def _resources(app: APIRouter, store: Inventory) -> None:
    @app.get("/v1/discovery/sources/{name}/runs")
    def _runs(name: Name) -> Mapping[str, object]:
        return {"data": store.runs(name)}

    @app.get("/v1/discovery/resources")
    def _resources(
        limit: int = Query(100, ge=1, le=100),
        offset: int = Query(0, ge=0, le=9223372036854775807),
        generation: UUID | None = None,
    ) -> Mapping[str, object]:
        if offset and generation is None:
            raise HTTPException(409, "restart inventory traversal at offset zero")
        try:
            current, rows = store.resource_page(limit, offset, generation)
        except ValueError:
            raise HTTPException(409, "inventory changed, restart at offset zero") from None
        return {"data": rows, "generation": current}


def _viewer(api: FastAPI, store: Inventory, view_token: str) -> None:
    @api.get("/v1/discovery/inventory")
    def _inventory(
        source: Name,
        authorization: Annotated[str | None, Header()] = None,
        offset: int = Query(0, ge=0, le=9223372036854775807),
    ) -> JSONResponse:
        if not secrets.compare_digest((authorization or "").encode(), f"Bearer {view_token}".encode()):
            raise HTTPException(401, "discovery viewer required")
        data: Final = store.snapshot(source, offset)
        if data is None:
            raise HTTPException(404, "unknown discovery source")
        return JSONResponse(jsonable_encoder(data), headers={"Cache-Control": "no-store"})
