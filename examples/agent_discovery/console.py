"""An operator console separate from the read-only inventory."""

import asyncio
import json
import logging
import os
import time
import uuid
from pathlib import Path

import boto3
import httpx
from botocore.config import Config
from catalog import PREFIX, PRODUCTS, ROLES
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/assets", StaticFiles(directory="assets"))
REGION = "us-east-1"
ARNS = json.loads(Path("runtimes.json").read_text())
MANAGED = frozenset(("stock", "freight"))
EXPIRES = int(os.environ["EXPIRES"])
GATEWAY = "http://127.0.0.1:4872"
HEADERS = {"Authorization": "Bearer " + os.environ["LITELLM_MASTER_KEY"]}
worker = "http://127.0.0.1:4874/v1/discovery/sources/shrey-demo-aws/sync"
slots = asyncio.Semaphore(2)
session_pin = os.environ["CONSOLE_NONCE"]


@app.middleware("http")
async def boundary(request: Request, call_next):
    if request.url.hostname not in ("127.0.0.1", "localhost", "::1") or time.time() >= EXPIRES:
        return JSONResponse({"detail": "Console unavailable"}, status_code=403)
    if request.method == "POST" and (
        request.headers.get("x-demo-session") != session_pin
        or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
    ):
        return JSONResponse({"detail": "Reopen the console"}, status_code=403)
    response = await call_next(request)
    response.headers.update(
        {
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
        }
    )
    return response


@app.get("/")
def home():
    return FileResponse("assets/index.html")


def classify(snapshot, registry):
    found = {row["id"]: row for row in snapshot["agents"]}
    expected = {"bedrock/agentcore/" + ARNS[r]: PREFIX + r for r in MANAGED}
    actual = {
        entry.get("litellm_params", {}).get("model"): entry["agent_name"]
        for entry in registry
        if entry.get("enabled", True) and entry.get("litellm_params")
    }
    consistent = (
        len(registry) == len(expected)
        and actual == expected
        and snapshot["active_scan"]
        and not snapshot["stale"]
        and not snapshot["last_error"]
        and snapshot["total"] == len(found)
    )
    rows = []
    for role, (title, description, server, question) in ROLES.items():
        key = ARNS[role].rsplit("/", 1)[1]
        runtime = found.get(key)
        match = consistent and runtime and runtime["version"] and runtime["name"] == key.rsplit("-", 1)[0]
        state = ("Governed" if role in MANAGED else "Ungoverned") if match else "Unknown"
        rows.append(
            dict(
                key=role,
                title=title,
                description=description,
                question=question,
                server=PREFIX + server,
                id=key,
                version=runtime["version"] if runtime else None,
                state=state,
                route=PREFIX + role if state == "Governed" else None,
            )
        )
    return rows


async def current():
    async with httpx.AsyncClient(base_url=GATEWAY, headers=HEADERS, timeout=10, trust_env=False) as c:
        inventory, registry = await asyncio.gather(c.get("/v1/agents/discovery/inventory"), c.get("/v1/agents"))
        snap = inventory.raise_for_status().json()["inventory"]
        rows = classify(snap, registry.raise_for_status().json())
    return dict(
        agents=rows,
        published=snap["published_at"],
        scan=snap["active_scan"],
        stale=snap["stale"],
        scanning=snap["scanning"],
        expires=EXPIRES,
        products={k: v[0] for k, v in PRODUCTS.items()},
        nonce=session_pin,
    )


@app.get("/api/inventory")
async def status():
    try:
        return await current()
    except Exception:
        raise HTTPException(503, "Waiting for the discovery worker and gateway") from None


@app.post("/api/refresh")
async def sync():
    async with httpx.AsyncClient(timeout=10, trust_env=False) as client:
        response = await client.post(worker, headers={"Authorization": "Bearer " + os.environ["DISCOVERY_ADMIN_TOKEN"]})
        if response.status_code not in (202, 409):
            raise HTTPException(503, "Worker unavailable")
        return {"queued": response.status_code == 202}


class Order(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    sku: str
    quantity: int = Field(ge=1, le=500)
    days: int = Field(ge=1, le=7)
    discount: int = Field(ge=0, le=50)


def direct(role, body, context):
    with boto3.client(
        "bedrock-agentcore",
        region_name=REGION,
        config=Config(connect_timeout=5, read_timeout=130, retries={"total_max_attempts": 1}),
    ) as client:
        reply = client.invoke_agent_runtime(
            agentRuntimeArn=ARNS[role],
            runtimeSessionId=context,
            qualifier="DEFAULT",
            contentType="application/json",
            accept="application/json",
            payload=json.dumps(body).encode(),
        )
        stream = reply["response"]
        try:
            return json.loads(stream.read(65536))
        finally:
            stream.close()


def charge_slot():
    # One supervisor, one HTTP process, persistent, bounded admission before any inference.
    runs = Path("admissions")
    runs.mkdir(exist_ok=True)
    for idx in range(120):
        try:
            (runs / str(idx)).touch(exist_ok=False)
            return
        except FileExistsError:
            continue
    raise HTTPException(429, "This demo has used all 120 invocation slots")


@app.post("/api/run/{role}")
async def run(role: str, order: Order):
    if role not in ROLES or order.sku not in PRODUCTS:
        raise HTTPException(422, "Select a demo agent and product")
    if slots.locked():
        raise HTTPException(429, "Two agents are already running")
    async with slots:
        snapshot = await status()
        row = next(x for x in snapshot["agents"] if x["key"] == role)
        if row["state"] == "Unknown":
            raise HTTPException(409, "Wait for a current inventory and registry match")
        charge_slot()
        start = time.monotonic()
        context = str(uuid.uuid4())
        body = {
            "jsonrpc": "2.0",
            "method": "message/send",
            "id": uuid.uuid4().hex,
            "params": {
                "message": {
                    "kind": "message",
                    "role": "user",
                    "contextId": context,
                    "messageId": uuid.uuid4().hex,
                    "parts": [{"kind": "text", "text": order.model_dump_json()}],
                }
            },
        }
        try:
            if role in MANAGED:
                async with httpx.AsyncClient(timeout=130, trust_env=False) as c:
                    response = await c.post(GATEWAY + "/a2a/" + row["route"], headers=HEADERS, json=body)
                    result = response.raise_for_status().json()
                path = "LiteLLM → AgentCore"
            else:
                result = await asyncio.to_thread(direct, role, body, context)
                path = "Direct → AgentCore"
            message = result["result"]
            if "message" in message:
                message = message["message"]
            report = json.loads(message["parts"][0]["text"])
            if (
                report["role"] != role
                or report["server"] != row["server"]
                or len(report["trace"]) != 2
                or len(report["requestIds"]) != 2
                or report["tokens"] <= 0
            ):
                raise ValueError("Run evidence incomplete")
            return dict(
                report, elapsed=round(time.monotonic() - start, 2), path=path, runtime=row["id"], call=body["id"]
            )
        except Exception as exc:
            logging.warning("Run failed for %s (%s)", role, type(exc).__name__)
            raise HTTPException(502, "Invocation failed. Check runtime health and model access.") from None
