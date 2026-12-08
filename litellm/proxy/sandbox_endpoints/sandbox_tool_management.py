"""
CRUD endpoints for sandbox tools. A sandbox tool is a name an app can ask for on /v1/sandboxes,
mapped to a sandbox provider, its credentials, and the tools to fall back to when creation fails.
"""

from collections.abc import Mapping, Sequence
from typing import Final

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.sandbox_endpoints.sandbox_tool_registry import (
    SandboxTool,
    SandboxToolLiteLLMParams,
    add_sandbox_tool_to_db,
    delete_sandbox_tool_from_db,
    get_all_sandbox_tools_from_db,
    update_sandbox_tool_in_db,
)
from litellm.proxy.utils import PrismaClient
from litellm.sandbox.sandbox_tools import list_sandbox_tools, register_db_sandbox_tools
from litellm.types.utils import SandboxProviders

router: Final = APIRouter()

_TEST_SANDBOX_TIMEOUT_SECONDS: Final = 300
_MASKED_API_KEY: Final = "****"


def _prisma_client() -> PrismaClient:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Database not connected")
    return prisma_client


async def reload_sandbox_tools_from_db(prisma_client: PrismaClient) -> None:
    register_db_sandbox_tools(await get_all_sandbox_tools_from_db(prisma_client))


def _masked(tool: SandboxTool) -> Mapping[str, object]:
    params: Final = tool["litellm_params"]
    return {**tool, "litellm_params": {**params, "api_key": _MASKED_API_KEY if params.get("api_key") else None}}


class SandboxToolRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    sandbox_tool: SandboxTool


class TestSandboxToolConnectionRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    litellm_params: SandboxToolLiteLLMParams
    sandbox_tool_id: str | None = None


@router.get("/sandbox_tools/list", tags=["Sandbox Tools"], dependencies=[Depends(user_api_key_auth)])
async def list_sandbox_tools_endpoint() -> Mapping[str, Sequence[Mapping[str, object]]]:
    """List every sandbox tool, from the DB and from config.yaml. API keys are never returned."""
    from litellm.proxy.proxy_server import prisma_client

    db_tools: Final = () if prisma_client is None else await get_all_sandbox_tools_from_db(prisma_client)
    db_names: Final = {tool["sandbox_tool_name"] for tool in db_tools}
    config_tools: Final = [
        {
            "sandbox_tool_name": name,
            "litellm_params": {
                "sandbox_provider": tool["sandbox_provider"],
                "api_base": tool["api_base"],
                "api_key": _MASKED_API_KEY if tool["api_key"] else None,
                "fallbacks": tool["fallbacks"],
            },
            "is_from_config": True,
        }
        for name, tool in list_sandbox_tools().items()
        if name not in db_names
    ]
    return {"sandbox_tools": [*({**_masked(tool), "is_from_config": False} for tool in db_tools), *config_tools]}


@router.post("/sandbox_tools", tags=["Sandbox Tools"], dependencies=[Depends(user_api_key_auth)])
async def create_sandbox_tool(request: SandboxToolRequest) -> Mapping[str, object]:
    """Connect a sandbox provider under a name apps can use on /v1/sandboxes."""
    prisma_client: Final = _prisma_client()
    _validate_provider(request.sandbox_tool["litellm_params"]["sandbox_provider"])
    if request.sandbox_tool["sandbox_tool_name"] in list_sandbox_tools():
        raise HTTPException(status_code=409, detail="A sandbox tool with this name already exists")
    created: Final = await add_sandbox_tool_to_db(request.sandbox_tool, prisma_client)
    if created is None:
        raise HTTPException(status_code=500, detail="Sandbox tool could not be stored")
    await reload_sandbox_tools_from_db(prisma_client)
    return _masked(created)


@router.put("/sandbox_tools/{sandbox_tool_id}", tags=["Sandbox Tools"], dependencies=[Depends(user_api_key_auth)])
async def update_sandbox_tool(sandbox_tool_id: str, request: SandboxToolRequest) -> Mapping[str, object]:
    """Update a sandbox tool. Leave `api_key` out to keep the stored key."""
    prisma_client: Final = _prisma_client()
    params: Final = request.sandbox_tool["litellm_params"]
    _validate_provider(params["sandbox_provider"])
    existing: Final = next(
        (t for t in await get_all_sandbox_tools_from_db(prisma_client) if t.get("sandbox_tool_id") == sandbox_tool_id),
        None,
    )
    if existing is None:
        raise HTTPException(status_code=404, detail="Sandbox tool not found")
    submitted_key: Final = params.get("api_key")
    kept_key: Final = (
        existing["litellm_params"].get("api_key") if submitted_key in (None, "", _MASKED_API_KEY) else submitted_key
    )
    updated: Final = await update_sandbox_tool_in_db(
        sandbox_tool_id,
        {**request.sandbox_tool, "litellm_params": {**params, "api_key": kept_key}},
        prisma_client,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Sandbox tool not found")
    await reload_sandbox_tools_from_db(prisma_client)
    return _masked(updated)


@router.delete("/sandbox_tools/{sandbox_tool_id}", tags=["Sandbox Tools"], dependencies=[Depends(user_api_key_auth)])
async def delete_sandbox_tool(sandbox_tool_id: str) -> Mapping[str, str]:
    prisma_client: Final = _prisma_client()
    if not await delete_sandbox_tool_from_db(sandbox_tool_id, prisma_client):
        raise HTTPException(status_code=404, detail="Sandbox tool not found")
    await reload_sandbox_tools_from_db(prisma_client)
    return {"message": f"Sandbox tool {sandbox_tool_id} deleted"}


@router.post("/sandbox_tools/test_connection", tags=["Sandbox Tools"], dependencies=[Depends(user_api_key_auth)])
async def test_sandbox_tool_connection(request: TestSandboxToolConnectionRequest) -> Mapping[str, object]:
    """Create a sandbox with these credentials, run one line of code in it, and delete it.

    With `sandbox_tool_id` and no `api_key`, the key stored for that tool is used.
    """
    params: Final = request.litellm_params
    _validate_provider(params["sandbox_provider"])
    api_key: Final = params.get("api_key") or await _stored_api_key(request.sandbox_tool_id)
    try:
        result: Final = await litellm.acode_interpreter_tool(
            provider=params["sandbox_provider"],
            code="print(21 * 2)",
            timeout=_TEST_SANDBOX_TIMEOUT_SECONDS,
            api_key=api_key,
            api_base=params.get("api_base"),
        )
    except Exception as e:  # noqa: BLE001  # whatever the provider raised is the test result shown to the admin
        verbose_proxy_logger.debug("sandbox test_connection failed: %s", type(e).__name__)
        return {"status": "error", "message": str(e), "error_type": type(e).__name__}
    return {"status": "success", "stdout": result.stdout, "stderr": result.stderr}


async def _stored_api_key(sandbox_tool_id: str | None) -> str | None:
    if sandbox_tool_id is None:
        return None
    stored: Final = await get_all_sandbox_tools_from_db(_prisma_client())
    return next(
        (tool["litellm_params"].get("api_key") for tool in stored if tool.get("sandbox_tool_id") == sandbox_tool_id),
        None,
    )


@router.get("/sandbox_tools/ui/available_providers", tags=["Sandbox Tools"], dependencies=[Depends(user_api_key_auth)])
async def get_available_sandbox_providers() -> Mapping[str, Sequence[Mapping[str, str]]]:
    return {
        "providers": [
            {"provider_name": provider.value, "ui_friendly_name": _UI_NAMES.get(provider.value, provider.value.title())}
            for provider in SandboxProviders
        ]
    }


_UI_NAMES: Final = {"e2b": "E2B", "opensandbox": "OpenSandbox"}


def _validate_provider(provider: str) -> None:
    if provider not in {p.value for p in SandboxProviders}:
        raise HTTPException(status_code=400, detail=f"Unsupported sandbox provider: {provider}")
