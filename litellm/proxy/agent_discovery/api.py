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
from pydantic import ValidationError

from .contracts import Name, Source
from .inventory import Inventory
from .store import DiscoveryConflictError


def create_app(store: Inventory, token: str, view_token: str | None = None) -> FastAPI:
    if len(token) < 32 or not token.isascii():
        raise ValueError("discovery requires a separate admin token of at least 32 ASCII characters")

    def authorize(authorization: Annotated[str | None, Header()] = None) -> None:
        if not secrets.compare_digest((authorization or "").encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "discovery administrator required")

    api: Final = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app: Final = APIRouter(dependencies=[Depends(authorize)])

    async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": "invalid discovery request"}, status_code=422)

    api.exception_handler(RequestValidationError)(_invalid)

    async def _unavailable(request: Request, exc: psycopg.OperationalError) -> JSONResponse:
        return JSONResponse({"detail": "discovery database unavailable"}, status_code=503)

    api.exception_handler(psycopg.OperationalError)(_unavailable)

    async def _invalid_data(request: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse({"detail": "invalid stored discovery data"}, status_code=500)

    api.exception_handler(ValidationError)(_invalid_data)

    async def _conflict(request: Request, exc: DiscoveryConflictError) -> JSONResponse:
        return JSONResponse({"detail": "source ownership, scope or state conflict"}, status_code=409)

    api.exception_handler(DiscoveryConflictError)(_conflict)

    def _ready() -> Mapping[str, object]:
        if not store.ready():
            raise HTTPException(503, "no recent discovery batch")
        return {"ready": True}

    api.get("/ready")(_ready)

    _sources(app, store)
    _resources(app, store)
    api.include_router(app)
    if view_token:
        if len(view_token) < 32 or not view_token.isascii() or view_token == token:
            raise ValueError("set an independent discovery viewer token of at least 32 ASCII characters")
        _viewer(api, store, view_token)
    return api


def _sources(app: APIRouter, store: Inventory) -> None:
    def _sources(
        limit: int = Query(100, ge=1, le=100),
        offset: int = Query(0, ge=0, le=9223372036854775807),
        generation: UUID | None = None,
    ) -> Mapping[str, object]:
        if offset and generation is None:
            raise HTTPException(409, "restart source traversal at offset zero")
        try:
            current, rows = store.source_page(limit, offset, generation if offset else None)
        except DiscoveryConflictError:
            raise HTTPException(409, "sources changed, restart at offset zero") from None
        return {"data": rows, "generation": current}

    app.get("/v1/discovery/sources")(_sources)

    def _source(name: Name) -> Mapping[str, object]:
        rows: Final = store.sources(name)
        if not rows:
            raise HTTPException(404, "unknown discovery source")
        return rows[0]

    app.get("/v1/discovery/sources/{name}")(_source)

    def _configure(
        name: Name, definition: Source, expected_revision: int | None = Query(None, ge=0)
    ) -> Mapping[str, object]:
        return store.put(name, definition, expected_revision, create_only=expected_revision is None)

    app.put("/v1/discovery/sources/{name}")(_configure)

    def _retirement(name: Name, retired: bool, expected_revision: int = Query(ge=1)) -> Mapping[str, object]:
        installation: Final = os.getenv("DISCOVERY_INSTALLATION")
        if not installation:
            raise HTTPException(409, "installation required")
        try:
            owner: Final = UUID(installation)
        except ValueError:
            raise HTTPException(503, "invalid installation configuration") from None
        store.set_retired(name, owner, expected_revision, retired)
        return {"retired": retired, "revision": expected_revision + 1}

    app.put("/v1/discovery/sources/{name}/retirement")(_retirement)

    def _delete(name: Name, expected_revision: int = Query(ge=1)) -> Mapping[str, object]:
        store.delete(name, expected_revision)
        return {"deleted": name}

    app.delete("/v1/discovery/sources/{name}")(_delete)

    def _sync(name: Name) -> Mapping[str, object]:
        store.sync(name)
        return {"queued": name}

    app.post("/v1/discovery/sources/{name}/sync", status_code=202)(_sync)


def _resources(app: APIRouter, store: Inventory) -> None:
    def _runs(name: Name) -> Mapping[str, object]:
        return {"data": store.runs(name)}

    app.get("/v1/discovery/sources/{name}/runs")(_runs)

    def _resources(
        limit: int = Query(100, ge=1, le=100),
        offset: int = Query(0, ge=0, le=9223372036854775807),
        generation: UUID | None = None,
    ) -> Mapping[str, object]:
        if offset and generation is None:
            raise HTTPException(409, "restart inventory traversal at offset zero")
        try:
            current, rows = store.resource_page(limit, offset, generation if offset else None)
        except DiscoveryConflictError:
            raise HTTPException(409, "inventory changed, restart at offset zero") from None
        return {"data": rows, "generation": current}

    app.get("/v1/discovery/resources")(_resources)


def _viewer(api: FastAPI, store: Inventory, view_token: str) -> None:
    def _inventory(
        source: Name,
        authorization: Annotated[str | None, Header()] = None,
        offset: int = Query(0, ge=0, le=9223372036854775807),
        generation: UUID | None = None,
    ) -> JSONResponse:
        if not secrets.compare_digest((authorization or "").encode(), f"Bearer {view_token}".encode()):
            raise HTTPException(401, "discovery viewer required")
        data: Final = store.snapshot(source, offset)
        if data is None:
            raise HTTPException(404, "unknown discovery source")
        if offset and (generation is None or generation != data["active_scan"]):
            raise HTTPException(409, "inventory changed, restart at offset zero")
        return JSONResponse(jsonable_encoder(data), headers={"Cache-Control": "no-store"})

    api.get("/v1/discovery/inventory")(_inventory)
