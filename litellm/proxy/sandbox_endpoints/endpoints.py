"""
Sandbox endpoints: create a sandbox on a connected provider, run code in it, read its cost, and delete it.

The sandbox id handed to the caller is an encrypted token holding the provider's handle and the key that
created it, so the proxy keeps no sandbox state and one key cannot reach another key's sandbox.
"""

import base64
from collections.abc import Mapping
from typing import (
    Annotated,
    Final,
    cast,  # noqa: TID251  # add_litellm_data_to_request is untyped
)

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.llms.base_llm.sandbox.transformation import CodeExecutionResult, ContainerHandle, SandboxCost
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper
from litellm.sandbox.main import adelete_sandbox_with_cost
from litellm.sandbox.sandbox_tools import ResolvedSandboxTool, resolve_sandbox_tool, sandbox_tool_with_fallbacks

router: Final = APIRouter()


class CreateSandboxRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    sandbox_tool_name: str
    template: str | None = None
    timeout: int | None = None
    allow_internet_access: bool | None = None


class RunCodeRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    language: str | None = None


class SandboxResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    object: str = "sandbox"
    sandbox_tool_name: str
    provider: str
    created_at: float | None = None
    expires_at: float | None = None


class SandboxDeletedResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    object: str = "sandbox.deleted"
    deleted: bool = True
    cost: SandboxCost | None = None


class _SandboxToken(BaseModel):
    model_config = ConfigDict(frozen=True)

    handle: ContainerHandle
    sandbox_tool_name: str
    owner: str
    provider_state: Mapping[str, JsonValue]


_JSON_VALUE: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_PROVIDER_STATE: Final[TypeAdapter[Mapping[str, JsonValue]]] = TypeAdapter(Mapping[str, JsonValue])
_NOT_PROVIDER_STATE: Final = frozenset(
    {"api_key", "response_cost", "additional_headers", "litellm_call_id", "_response_ms"}
)


def _is_provider_state(key: str, value: object) -> bool:
    """What the provider needs to reach the sandbox again (its url, access tokens), never the provider API key or what logging attached."""
    if key in _NOT_PROVIDER_STATE:
        return False
    try:
        _JSON_VALUE.validate_python(value, strict=True)
    except ValidationError:
        return False
    return True


def _owner(user_api_key_dict: UserAPIKeyAuth) -> str:
    owner: Final = user_api_key_dict.token or user_api_key_dict.api_key
    if not owner:
        raise HTTPException(status_code=401, detail="A key is required to use sandboxes")
    return owner


def _encode_sandbox_id(token: _SandboxToken) -> str:
    encrypted: Final = encrypt_value_helper(value=token.model_dump_json())
    return base64.urlsafe_b64encode(encrypted.encode()).decode()


def _decode_sandbox_id(sandbox_id: str, user_api_key_dict: UserAPIKeyAuth) -> _SandboxToken:
    not_found: Final = HTTPException(status_code=404, detail="Sandbox not found")
    try:
        decrypted: Final = decrypt_value_helper(
            base64.urlsafe_b64decode(sandbox_id.encode()).decode(), key="sandbox_id", exception_type="debug"
        )
        token: Final = _SandboxToken.model_validate_json(decrypted or "")
    except (ValueError, ValidationError):
        raise not_found
    is_admin: Final = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
    if token.owner != _owner(user_api_key_dict) and not is_admin:
        raise not_found
    token.handle.hidden_params.update(token.provider_state)
    return token


def _credentials(sandbox_tool_name: str) -> ResolvedSandboxTool:
    tool: Final = resolve_sandbox_tool(sandbox_tool_name)
    if tool is None:
        raise HTTPException(status_code=404, detail=f"Sandbox tool '{sandbox_tool_name}' is no longer connected")
    return tool


async def _logging_metadata(request: Request, user_api_key_dict: UserAPIKeyAuth) -> object:
    """The key, user and team of the caller, so the sandbox call is logged and its cost lands on that key's spend."""
    from litellm.proxy.litellm_pre_call_utils import (
        add_litellm_data_to_request,  # pyright: ignore[reportUnknownVariableType]  # untyped proxy helper
    )
    from litellm.proxy.proxy_server import (
        general_settings,  # pyright: ignore[reportUnknownVariableType]  # untyped proxy global
        proxy_config,
        version,
    )

    data: Final = cast(  # cast-ok: add_litellm_data_to_request is untyped and returns the request dict
        "Mapping[str, object]",
        await add_litellm_data_to_request(
            data={},
            request=request,
            user_api_key_dict=user_api_key_dict,
            proxy_config=proxy_config,
            general_settings=general_settings,  # pyright: ignore[reportUnknownArgumentType]  # untyped proxy global
            version=version,
        ),
    )
    return data.get("metadata") or data.get("litellm_metadata") or {}


def _sandbox_response(token: _SandboxToken) -> SandboxResponse:
    return SandboxResponse(
        id=_encode_sandbox_id(token),
        sandbox_tool_name=token.sandbox_tool_name,
        provider=token.handle.provider,
        created_at=token.handle.created_at,
        expires_at=token.handle.expires_at,
    )


@router.post("/v1/sandboxes", tags=["sandboxes"])
@router.post("/sandboxes", tags=["sandboxes"], include_in_schema=False)
async def create_sandbox(
    body: CreateSandboxRequest,
    request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> SandboxResponse:
    """
    Create a sandbox on the provider behind `sandbox_tool_name`. If that provider fails, each of the
    tool's `fallbacks` is tried in order. The returned `id` is what the other sandbox routes take.
    """
    candidates: Final = sandbox_tool_with_fallbacks(body.sandbox_tool_name)
    if not candidates:
        raise HTTPException(status_code=404, detail=f"Sandbox tool '{body.sandbox_tool_name}' not found")
    metadata: Final = await _logging_metadata(request, user_api_key_dict)
    owner: Final = _owner(user_api_key_dict)
    errors: Final[list[str]] = []  # mutable-ok: collects one failure per provider tried, for the final error
    for name, tool in candidates:
        try:
            handle = await litellm.acreate_sandbox(
                provider=tool["sandbox_provider"],
                template=body.template,
                timeout=body.timeout,
                allow_internet_access=body.allow_internet_access,
                api_key=tool["api_key"],
                api_base=tool["api_base"],
                metadata=metadata,
            )
        except Exception as e:  # noqa: BLE001  # any provider failure must move on to the next fallback
            verbose_proxy_logger.warning("sandbox tool %s failed to create a sandbox: %s", name, type(e).__name__)
            errors.append(f"{name}: {e}")
            continue
        provider_state = _PROVIDER_STATE.validate_python(
            {k: v for k, v in handle.hidden_params.items() if _is_provider_state(k, v)}
        )
        return _sandbox_response(
            _SandboxToken(handle=handle, sandbox_tool_name=name, owner=owner, provider_state=provider_state)
        )
    raise HTTPException(status_code=502, detail={"error": "Every sandbox provider failed", "attempts": errors})


@router.post("/v1/sandboxes/{sandbox_id}/run", tags=["sandboxes"])
@router.post("/sandboxes/{sandbox_id}/run", tags=["sandboxes"], include_in_schema=False)
async def run_code_in_sandbox(
    sandbox_id: str,
    body: RunCodeRequest,
    request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> CodeExecutionResult:
    """Run `code` in the sandbox and return its stdout, stderr, results and error."""
    token: Final = _decode_sandbox_id(sandbox_id, user_api_key_dict)
    tool: Final = _credentials(token.sandbox_tool_name)
    result: Final = await litellm.arun_code(
        provider=token.handle.provider,
        container=token.handle,
        code=body.code,
        api_key=tool["api_key"],
        **({} if body.language is None else {"language": body.language}),
        metadata=await _logging_metadata(request, user_api_key_dict),
    )
    return result


@router.get("/v1/sandboxes/{sandbox_id}/cost", tags=["sandboxes"])
@router.get("/sandboxes/{sandbox_id}/cost", tags=["sandboxes"], include_in_schema=False)
async def get_sandbox_cost(
    sandbox_id: str, user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]
) -> SandboxCost:
    """What the sandbox has cost so far."""
    token: Final = _decode_sandbox_id(sandbox_id, user_api_key_dict)
    tool: Final = _credentials(token.sandbox_tool_name)
    cost: Final = await litellm.asandbox_cost(
        provider=token.handle.provider,
        container=token.handle,
        api_key=tool["api_key"],
        api_base=tool["api_base"],
    )
    return cost


@router.delete("/v1/sandboxes/{sandbox_id}", tags=["sandboxes"])
@router.delete("/sandboxes/{sandbox_id}", tags=["sandboxes"], include_in_schema=False)
async def delete_sandbox(
    sandbox_id: str, request: Request, user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]
) -> SandboxDeletedResponse:
    """Delete the sandbox. Its final cost is returned and written to the calling key's spend."""
    token: Final = _decode_sandbox_id(sandbox_id, user_api_key_dict)
    tool: Final = _credentials(token.sandbox_tool_name)
    deleted: Final = await adelete_sandbox_with_cost(
        provider=token.handle.provider,
        container=token.handle,
        api_key=tool["api_key"],
        api_base=tool["api_base"],
        metadata=await _logging_metadata(request, user_api_key_dict),
    )
    return SandboxDeletedResponse(id=sandbox_id, cost=deleted.final_cost)
