import os
import secrets
from collections.abc import Mapping
from typing import Annotated, Final, Literal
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

    def register_error(error: type[Exception], status: int, detail: str) -> None:
        async def respond(request: Request, exc: Exception) -> JSONResponse:
            return JSONResponse({"detail": detail}, status_code=status)

        api.add_exception_handler(error, respond)

    register_error(RequestValidationError, 422, "invalid discovery request")
    register_error(psycopg.OperationalError, 503, "discovery database unavailable")
    register_error(ValidationError, 500, "invalid stored discovery data")
    register_error(DiscoveryConflictError, 409, "source ownership, scope or state conflict")

    def _ready() -> Mapping[str, object]:
        if not store.ready():
            raise HTTPException(503, "no recent discovery batch")
        return {"ready": True}

    api.get("/ready")(_ready)

    _collection(app, store, "sources")
    _sources(app, store)
    _collection(app, store, "resources")
    api.include_router(app)
    if view_token:
        if len(view_token) < 32 or not view_token.isascii() or view_token == token:
            raise ValueError("set an independent discovery viewer token of at least 32 ASCII characters")
        _viewer(api, store, view_token)
    return api


def _collection(app: APIRouter, store: Inventory, name: Literal["sources", "resources"]) -> None:
    def _page(
        limit: int = Query(100, ge=1, le=100),
        offset: int = Query(0, ge=0, le=9223372036854775807),
        generation: UUID | None = None,
    ) -> Mapping[str, object]:
        if offset and generation is None:
            subject: Final = "source" if name == "sources" else "inventory"
            raise HTTPException(409, f"restart {subject} traversal at offset zero")
        read: Final = store.source_page if name == "sources" else store.resource_page
        try:
            current, rows = read(limit, offset, generation if offset else None)
        except DiscoveryConflictError:
            changed: Final = "sources" if name == "sources" else "inventory"
            raise HTTPException(409, f"{changed} changed, restart at offset zero") from None
        return {"data": rows, "generation": current}

    app.get(f"/v1/discovery/{name}", name=f"_{name}")(_page)


def _sources(app: APIRouter, store: Inventory) -> None:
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

    def _runs(name: Name) -> Mapping[str, object]:
        return {"data": store.runs(name)}

    app.get("/v1/discovery/sources/{name}/runs")(_runs)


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
